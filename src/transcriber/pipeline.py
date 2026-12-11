"""Сессия встречи: захват двух каналов → VAD → ASR → транскрипт и события.

Каналы: mic (мой голос, спикер «Я») и monitor (системный звук, спикер
«Собеседник»). Каждая реплика сохраняется в JSONL и отдаётся подписчикам
через on_event. WAV-записи каналов остаются на диске для диаризации (фаза 3).
"""

from __future__ import annotations

import json
import queue
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import numpy as np

from .asr import Transcriber
from .capture import (
    AudioKeeper,
    ChannelRecorder,
    RecordingTargets,
    detect_recording_targets,
)
from .terms import load_terms, terms_hint
from .vad import SpeechSegment, SpeechSegmenter

SPEAKER_BY_CHANNEL = {"mic": "Я", "monitor": "Собеседник"}

# Подкаталог внутри recordings/ для удалённых записей (восстановимы).
TRASH_DIR_NAME = ".trash"

EventCallback = Callable[[dict], None]


def read_transcript(path: Path) -> list[dict]:
    """Читает JSONL-транскрипт; битые и частичные строки (живая запись) пропускает."""
    utterances: list[dict] = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                utterances.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return utterances


@dataclass
class Utterance:
    """Одна распознанная реплика."""

    seq: int
    channel: str
    speaker: str
    text: str
    start: float
    end: float
    diarized_speaker: str | None = None


class MeetingSession:
    """Управляет записью встречи: старт/стоп, обработка, хранение транскрипта."""

    def __init__(
        self,
        transcriber: Transcriber | None = None,
        recordings_dir: str | Path = "recordings",
        recording_targets: RecordingTargets | None = None,
        prompt_context_chars: int = 200,
        on_event: EventCallback | None = None,
        segmenter_factory: Callable[[], SpeechSegmenter] | None = None,
        keeper_factory: Callable[[], AudioKeeper] | None = None,
    ) -> None:
        self.transcriber = transcriber or Transcriber()
        self.recordings_dir = Path(recordings_dir)
        self.recording_targets = recording_targets
        self.prompt_context_chars = prompt_context_chars
        self.on_event = on_event or (lambda event: None)
        self.segmenter_factory = segmenter_factory
        self.keeper_factory = keeper_factory

        self._session_id = datetime.now().strftime("%Y%m%d-%H%M%S")
        self._recorders: dict[str, ChannelRecorder] = {}
        self._segmenters: dict[str, SpeechSegmenter] = {}
        self._asr_queue: queue.Queue[tuple[str, SpeechSegment] | None] = queue.Queue()
        self._utterances: list[Utterance] = []
        self._prompt: dict[str, str] = {"mic": "", "monitor": ""}
        self._lock = threading.Lock()
        self._worker: threading.Thread | None = None
        self._running = False
        self._started_at: float | None = None
        self._transcript_path: Path | None = None
        self._keeper: AudioKeeper | None = None
        # Глоссарий терминов для initial_prompt, собирается при старте записи.
        self._terms_hint = ""
        self._targets: dict[str, str] = {}

    # ---------- lifecycle ----------

    def _new_session_id(self) -> str:
        """id записи: дата-время + uuid-суффикс (20261208-140532-a3f9c2d1).

        Дата читаема в имени файла и сортирует записи хронологически; суффикс
        гарантирует уникальность без опоры на содержимое каталога (в том числе
        при параллельных процессах записи). Проверка занятости в recordings
        и корзине оставлена как страховка.
        """
        base = datetime.now().strftime("%Y%m%d-%H%M%S")
        trash = self.recordings_dir / TRASH_DIR_NAME
        for _ in range(100):
            candidate = f"{base}-{uuid.uuid4().hex[:8]}"
            if not (
                (self.recordings_dir / f"{candidate}_transcript.jsonl").exists()
                or (trash / f"{candidate}_transcript.jsonl").exists()
            ):
                return candidate
        raise RuntimeError("Не удалось подобрать уникальный id сессии")

    def start(self) -> None:
        if self._running:
            raise RuntimeError("Сессия уже запущена")
        targets = self.recording_targets or detect_recording_targets()
        self._targets = {"mic": targets.mic, "monitor": targets.monitor}
        self.recordings_dir.mkdir(parents=True, exist_ok=True)
        # Каждая запись — отдельная сессия: новый id, чистые буферы и нумерация
        # реплик с единицы, чтобы логи разных встреч не смешивались.
        self._session_id = self._new_session_id()
        self._utterances = []
        self._prompt = {"mic": "", "monitor": ""}
        self._transcript_path = self.recordings_dir / f"{self._session_id}_transcript.jsonl"
        # Словарь читается на старте: правки в файле применяются к следующей записи.
        self._terms_hint = terms_hint(load_terms(self.recordings_dir))

        self._keeper = self.keeper_factory() if self.keeper_factory else AudioKeeper()
        self._keeper.start()
        for name, target in (("mic", targets.mic), ("monitor", targets.monitor)):
            self._segmenters[name] = (
                self.segmenter_factory() if self.segmenter_factory else SpeechSegmenter()
            )
            recorder = ChannelRecorder(
                target,
                self.recordings_dir / f"{self._session_id}_{name}.wav",
                on_chunk=self._make_chunk_handler(name),
                # Смерть pw-record (устройство пропало/занято) не должна быть
                # молчаливой: канал перестаёт наполняться без всякого сигнала.
                on_error=lambda message, ch=name: self.on_event(
                    {"type": "error", "channel": ch, "message": message}
                ),
            )
            recorder.start()
            self._recorders[name] = recorder

        self._running = True
        self._started_at = time.time()
        self._worker = threading.Thread(target=self._asr_loop, name="asr-worker", daemon=True)
        self._worker.start()
        self.on_event(
            {
                "type": "started",
                "session_id": self._session_id,
                "transcript": str(self._transcript_path),
                "targets": {"mic": targets.mic, "monitor": targets.monitor},
            }
        )

    def stop(self, timeout: float = 180) -> dict:
        """Останавливает запись, дожидается обработки хвоста, возвращает итоги."""
        if not self._running:
            return {}
        self._running = False
        wav_paths: dict[str, str] = {}
        for name, recorder in self._recorders.items():
            recorder.stop()
            wav_paths[name] = str(recorder.out_path)
        if self._keeper is not None:
            self._keeper.stop()
        # Хвостовая реплика, не закрытая VAD к моменту остановки.
        for name, segmenter in self._segmenters.items():
            tail = segmenter.flush()
            if tail is not None:
                self._asr_queue.put((name, tail))
        self._asr_queue.put(None)
        if self._worker is not None:
            self._worker.join(timeout=timeout)
        # Модель Whisper (~3 ГиБ VRAM) больше не нужна: выгружаем, чтобы
        # pyannote/Ollama уместились на 8-гигабайтной карте.
        self.transcriber.unload()
        self.on_event({"type": "stopped", "session_id": self._session_id})
        return {
            "session_id": self._session_id,
            "transcript_path": str(self._transcript_path),
            "wav_paths": wav_paths,
        }

    # ---------- processing ----------

    def _make_chunk_handler(self, channel: str) -> Callable[[np.ndarray], None]:
        def handler(block: np.ndarray) -> None:
            if not self._running:
                return
            segmenter = self._segmenters[channel]
            for segment in segmenter.feed(block):
                self._asr_queue.put((channel, segment))

        return handler

    def _asr_loop(self) -> None:
        while True:
            item = self._asr_queue.get()
            if item is None:
                break
            channel, segment = item
            try:
                # Промпт: глоссарий терминов + контекст прошлых реплик.
                parts = (self._terms_hint, self._prompt[channel])
                prompt = " ".join(part for part in parts if part) or None
                segments = self.transcriber.transcribe(
                    segment.audio, prompt=prompt
                )
            except Exception as exc:  # noqa: BLE001 — ошибка не должна убивать ASR-поток
                self.on_event({"type": "error", "channel": channel, "message": str(exc)})
                continue
            text = " ".join(seg.text for seg in segments).strip()
            if not text:
                continue
            self._add_utterance(channel, text, segment.start, segment.end)

    def _add_utterance(self, channel: str, text: str, start: float, end: float) -> None:
        with self._lock:
            utterance = Utterance(
                seq=len(self._utterances) + 1,
                channel=channel,
                speaker=SPEAKER_BY_CHANNEL[channel],
                text=text,
                start=round(start, 2),
                end=round(end, 2),
            )
            self._utterances.append(utterance)
            self._prompt[channel] = (
                (self._prompt[channel] + " " + text)[-self.prompt_context_chars:].strip()
            )
            if self._transcript_path is not None:
                with open(self._transcript_path, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(asdict(utterance), ensure_ascii=False) + "\n")
        self.on_event(
            {"type": "utterance", "session_id": self._session_id, **asdict(utterance)}
        )

    # ---------- accessors ----------

    def clear_transcript(self) -> None:
        """Сбрасывает реплики текущей сессии (например, после удаления записи)."""
        with self._lock:
            self._utterances = []
            self._prompt = {"mic": "", "monitor": ""}

    def transcript(self) -> list[Utterance]:
        with self._lock:
            return list(self._utterances)

    def status(self) -> dict:
        with self._lock:
            count = len(self._utterances)
        return {
            "running": self._running,
            "elapsed_s": round(time.time() - self._started_at, 1) if self._started_at else 0.0,
            "utterances": count,
            "session_id": self._session_id,
            "targets": dict(self._targets) if self._targets else None,
        }
