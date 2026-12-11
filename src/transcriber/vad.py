"""Сегментация речи по каналу: Silero VAD + накопление реплик.

Подаёт блоки аудио (int16 или float32, моно 16 кГц) через VADIterator
(silero-vad 6.x, окна по 512 сэмплов) и возвращает готовые реплики:
ndarray float32 и временные метки в секундах от начала потока.

min_speech_ms — собственный фильтр сегментера (в v6 у VADIterator его нет):
реплики короче отсекаются. max_segment_s разбивает длинную непрерывную
речь на части, чтобы Whisper не ждал десятки секунд до тишины.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

WINDOW = 512  # окно Silero VAD при 16 кГц


@dataclass
class SpeechSegment:
    """Реплика: аудио (float32 [-1,1]) и метки в секундах от старта потока."""

    audio: np.ndarray
    start: float
    end: float


def to_float32(block: np.ndarray) -> np.ndarray:
    """int16/float32 → float32 в диапазоне [-1, 1]."""
    if block.dtype == np.int16:
        return block.astype(np.float32) / 32768.0
    return block.astype(np.float32)


def _rms(audio: np.ndarray) -> float:
    """Среднеквадратичный уровень сигнала (float32 [-1,1])."""
    return float(np.sqrt(np.mean(audio.astype(np.float64) ** 2)))


class SpeechSegmenter:
    """VAD-состояние одного канала. Потокобезопасность не требуется:
    вызовы feed() идут из единственного reader-потока канала.
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        threshold: float = 0.5,
        min_speech_ms: int = 250,
        min_silence_ms: int = 350,
        max_segment_s: float = 12.0,
        preroll_ms: int = 300,
        rms_gate: float = 0.01,
        model_loader: Callable[[], object] | None = None,
    ) -> None:
        self.sample_rate = sample_rate
        self.min_speech_samples = int(min_speech_ms * sample_rate / 1000)
        self.max_segment_samples = int(max_segment_s * sample_rate)
        self.preroll_samples = int(preroll_ms * sample_rate / 1000)
        # Сегменты тише порога выбрасываются: мьют на гарнитуре не даёт тишину,
        # а низкоуровневый шум проходит VAD и порождает галлюцинации Whisper.
        self.rms_gate = rms_gate

        if model_loader is None:
            from silero_vad import VADIterator, load_silero_vad

            model = load_silero_vad()
            self._vad = VADIterator(
                model,
                sampling_rate=sample_rate,
                threshold=threshold,
                min_silence_duration_ms=min_silence_ms,
            )
        else:
            self._vad = model_loader()

        self._seen = 0  # всего сэмплов, отданных в VAD
        self._window_buffer = np.zeros(0, dtype=np.float32)
        self._tail = np.zeros(0, dtype=np.float32)  # pre-roll перед началом речи
        self._buffer = np.zeros(0, dtype=np.float32)  # аудио текущей реплики
        self._seg_start = 0.0
        self._in_speech = False

    def feed(self, block: np.ndarray) -> list[SpeechSegment]:
        """Принимает блок моно-аудио, возвращает реплики, завершённые этим блоком."""
        data = to_float32(block)
        self._window_buffer = np.concatenate([self._window_buffer, data])
        out: list[SpeechSegment] = []
        while len(self._window_buffer) >= WINDOW:
            window = self._window_buffer[:WINDOW]
            self._window_buffer = self._window_buffer[WINDOW:]
            segment = self._handle_window(window)
            if segment is not None:
                out.append(segment)
        return [s for s in out if _rms(s.audio) >= self.rms_gate]

    def flush(self) -> SpeechSegment | None:
        """Реплика, не закрытая VAD к концу потока. Обнуляет накопленное."""
        segment = None
        if self._in_speech and len(self._buffer) >= self.min_speech_samples:
            candidate = SpeechSegment(
                audio=self._buffer.copy(),
                start=self._seg_start,
                end=self._seen / self.sample_rate,
            )
            if _rms(candidate.audio) >= self.rms_gate:
                segment = candidate
        self._buffer = np.zeros(0, dtype=np.float32)
        self._in_speech = False
        return segment

    def _handle_window(self, window: np.ndarray) -> SpeechSegment | None:
        window_start = self._seen
        self._seen += len(window)
        event = self._vad(window)

        if self._in_speech:
            self._buffer = np.concatenate([self._buffer, window])
            if len(self._buffer) >= self.max_segment_samples:
                # Форс-выдача длинной речи: реплика отдаётся, новая начинается сразу.
                segment = SpeechSegment(
                    audio=self._buffer.copy(),
                    start=self._seg_start,
                    end=(window_start + len(window)) / self.sample_rate,
                )
                self._buffer = np.zeros(0, dtype=np.float32)
                self._seg_start = (window_start + len(window)) / self.sample_rate
                return segment

        if isinstance(event, dict):
            if "start" in event and not self._in_speech:
                self._in_speech = True
                self._buffer = np.concatenate([self._tail, window])
                self._seg_start = (window_start - len(self._tail)) / self.sample_rate
            elif "end" in event and self._in_speech:
                self._in_speech = False
                if len(self._buffer) >= self.min_speech_samples:
                    return SpeechSegment(
                        audio=self._buffer.copy(),
                        start=self._seg_start,
                        end=(window_start + len(window)) / self.sample_rate,
                    )
                self._buffer = np.zeros(0, dtype=np.float32)

        if self.preroll_samples:
            self._tail = np.concatenate([self._tail, window])[-self.preroll_samples:]
        return None
