"""Обёртка faster-whisper: транскрибация реплик (GPU на Linux, CPU на macOS).

Модель одна, вызовы из одного ASR-потока (см. pipeline), поэтому блокировка
не нужна; для страховки вокруг transcribe() стоит threading.Lock.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np


@dataclass
class TextSegment:
    """Фрагмент текста внутри одной реплики (метки относительно начала аудио)."""

    text: str
    start: float
    end: float
    words: list[dict] = field(default_factory=list)  # {word, start, end}


def detect_device() -> tuple[str, str]:
    """(device, compute_type) по наличию CUDA: NVIDIA → float16, иначе CPU → int8.

    На macOS (Apple Silicon) CUDA нет — faster-whisper идёт через CPU;
    int8 на ARM64 быстрее и экономнее памяти, чем float16.
    """
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda", "float16"
    except ImportError:
        pass  # без torch (моки) — параметры значения не имеют
    return "cpu", "int8"


class Transcriber:
    """Ленивая загрузка модели Whisper; transcribe() принимает float32 [-1,1] 16 кГц.

    device/compute_type=None выбираются автоматически (detect_device) при
    первой загрузке модели; явные значения оставлены для тестов и отладки.
    """

    def __init__(
        self,
        model_size: str = "large-v3",
        device: str | None = None,
        compute_type: str | None = None,
        language: str = "ru",
        beam_size: int = 1,
        model_provider: Callable[[str, str, str], object] | None = None,
    ) -> None:
        self.model_size = model_size
        self.device = device
        self.compute_type = compute_type
        self.language = language
        self.beam_size = beam_size
        self._model_provider = model_provider
        self._model = None
        self._lock = threading.Lock()

    def load(self) -> None:
        if self._model is not None:
            return
        if self.device is None or self.compute_type is None:
            detected_device, detected_compute = detect_device()
            self.device = self.device or detected_device
            self.compute_type = self.compute_type or detected_compute
        if self._model_provider is not None:
            self._model = self._model_provider(self.model_size, self.device, self.compute_type)
        else:
            if self.device == "cuda":
                from transcriber.cuda_setup import preload_nvidia_libs

                preload_nvidia_libs()
            from faster_whisper import WhisperModel

            self._model = WhisperModel(
                self.model_size, device=self.device, compute_type=self.compute_type
            )

    def unload(self) -> None:
        """Сбрасывает модель; VRAM освобождается при следующей сборке мусора."""
        with self._lock:
            if self._model is None:
                return
            self._model = None
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except ImportError:
                pass  # без torch (моки) — достаточно удаления ссылки
            import gc

            gc.collect()

    def transcribe(
        self, audio: np.ndarray, prompt: str | None = None, word_timestamps: bool = False
    ) -> list[TextSegment]:
        """Аудио float32 моно 16 кГц → список сегментов с текстом.

        word_timestamps=True добавляет каждому сегменту слова с таймстемпами
        (офлайн-расшифровка: по ним диаризация точнее сопоставляет спикеров).
        """
        if self._model is None:
            self.load()
        with self._lock:
            segments, _info = self._model.transcribe(
                audio,
                # auto — язык не задан: faster-whisper определяет по аудио.
                language=None if self.language == "auto" else self.language,
                beam_size=self.beam_size,
                temperature=0.0,
                condition_on_previous_text=False,
                vad_filter=False,
                word_timestamps=word_timestamps,
                initial_prompt=(prompt or None),
            )
            rows = []
            for seg in segments:
                if _is_hallucination(seg):
                    continue
                words = []
                if word_timestamps and seg.words:
                    words = [
                        {"word": w.word.strip(), "start": w.start, "end": w.end}
                        for w in seg.words
                    ]
                rows.append(
                    TextSegment(text=seg.text.strip(), start=seg.start, end=seg.end, words=words)
                )
            return rows


# Пороги признаков галлюцинации Whisper (значения faster-whisper по умолчанию).
NO_SPEECH_PROB_MAX = 0.6
COMPRESSION_RATIO_MAX = 2.4


def _is_hallucination(segment) -> bool:
    """Зацикленный сегмент на шуме/тишине: повтор фраз, «консервированный» текст.

    no_speech_prob — уверенность модели в отсутствии речи;
    compression_ratio — сжатие текста zlib'ом, у повторов («Мастер-класс
    «Мастер-класс»…») оно много выше, чем у обычной речи.
    """
    return (
        getattr(segment, "no_speech_prob", 0.0) > NO_SPEECH_PROB_MAX
        or getattr(segment, "compression_ratio", 0.0) > COMPRESSION_RATIO_MAX
    )


def transcribe_with_timing(
    transcriber: Transcriber, audio: np.ndarray, prompt: str | None = None
) -> tuple[list[TextSegment], float]:
    """Транскрибация с замером времени — используется в тестах и smoke-скриптах."""
    t0 = time.time()
    segments = transcriber.transcribe(audio, prompt=prompt)
    return segments, time.time() - t0
