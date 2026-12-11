"""Тесты SpeechSegmenter: логика на фейковом VAD и интеграция с реальным Silero.

Тесты с jfk.flac используют реальную модель Silero ( bundled в пакете,
интернета не требует) и работают на CPU.
"""

import itertools

import numpy as np
import soundfile as sf

from transcriber.vad import SpeechSegmenter, to_float32

FIXTURE = "tests/fixtures/jfk.flac"
SR = 16000


class FakeVAD:
    """VAD, выдающий события по номеру окна: scripted-поведение."""

    def __init__(self, script: dict[int, dict]) -> None:
        self.script = script
        self.calls = 0

    def __call__(self, window: np.ndarray):
        event = self.script.get(self.calls)
        self.calls += 1
        return event


def feed_float(segmenter: SpeechSegmenter, audio: np.ndarray, block: int = 1600):
    out = []
    for i in range(0, len(audio), block):
        out.extend(segmenter.feed(audio[i : i + block]))
    return out


def test_to_float32_from_int16():
    block = np.array([0, 16384, -32768], dtype=np.int16)
    data = to_float32(block)
    assert data.dtype == np.float32
    assert abs(data[1] - 0.5) < 1e-3
    assert abs(data[2] + 1.0) < 1e-3


def test_segmenter_start_end_and_preroll():
    # Окно 4 = начало речи, окно 10 = конец. Pre-roll 300 мс (~3 окна).
    vad = FakeVAD({4: {"start": 4 * 512}, 10: {"end": 10 * 512}})
    segmenter = SpeechSegmenter(preroll_ms=300, model_loader=lambda: vad, rms_gate=0.0)
    audio = np.zeros(15 * 512, dtype=np.float32)
    segments = feed_float(segmenter, audio)

    assert len(segments) == 1
    seg = segments[0]
    # Pre-roll не может уйти раньше начала потока: старт clamped в 0.
    assert 0.0 <= seg.start < 1.28
    # Конец — конец окна 10: 5632 сэмплов = 0.352 с.
    assert abs(seg.end - 0.352) < 0.001
    assert len(seg.audio) > 0
    assert seg.audio.dtype == np.float32


def test_segmenter_force_split_long_speech():
    # Речь началась и не заканчивается: max_segment_s=1.0 режет на куски.
    vad = FakeVAD({2: {"start": 2 * 512}})  # "end" никогда не приходит
    segmenter = SpeechSegmenter(max_segment_s=1.0, preroll_ms=0, model_loader=lambda: vad, rms_gate=0.0)
    audio = np.zeros(163840, dtype=np.float32)  # 10.24 c аудио
    segments = feed_float(segmenter, audio)

    assert len(segments) >= 9
    assert all(len(s.audio) <= int(1.0 * SR) + 512 for s in segments)
    # Метки идут последовательно без дыр.
    for prev, cur in itertools.pairwise(segments):
        assert cur.start >= prev.end - 0.001


def test_segmenter_ignores_tiny_bursts():
    vad = FakeVAD({3: {"start": 3 * 512}, 4: {"end": 4 * 512}})
    segmenter = SpeechSegmenter(min_speech_ms=250, preroll_ms=0, model_loader=lambda: vad)
    audio = np.zeros(10 * 512, dtype=np.float32)
    # Реплика из 1 окна (32 мс) < min_speech_ms (250 мс) → отбрасывается.
    segments = feed_float(segmenter, audio)
    assert segments == []


def test_segmenter_flush_trailing_speech():
    # Речь началась и не закончилась к концу потока: flush отдаёт хвост.
    vad = FakeVAD({2: {"start": 2 * 512}})
    segmenter = SpeechSegmenter(min_speech_ms=250, preroll_ms=0, model_loader=lambda: vad, rms_gate=0.0)
    feed_float(segmenter, np.zeros(10 * 512, dtype=np.float32))
    tail = segmenter.flush()
    assert tail is not None
    assert abs(tail.start - 2 * 512 / SR) < 0.01
    assert abs(tail.end - 10 * 512 / SR) < 0.01
    assert len(tail.audio) == 8 * 512
    # Повторный flush — пусто.
    assert segmenter.flush() is None


def test_segmenter_silence_only():
    vad = FakeVAD({})
    segmenter = SpeechSegmenter(model_loader=lambda: vad)
    audio = np.zeros(5 * SR, dtype=np.float32)
    assert feed_float(segmenter, audio) == []


def test_segmenter_rms_gate_drops_quiet_noise():
    """Шум мьюта гарнитуры (RMS ниже порога) не доходит до Whisper."""
    vad = FakeVAD({2: {"start": 2 * 512}, 8: {"end": 8 * 512}})
    segmenter = SpeechSegmenter(preroll_ms=0, model_loader=lambda: vad)
    rng = np.random.default_rng(0)
    quiet = (rng.normal(0, 0.001, size=10 * SR)).astype(np.float32)  # RMS ~0.001
    assert feed_float(segmenter, quiet) == []


def test_segmenter_rms_gate_keeps_speech():
    vad = FakeVAD({2: {"start": 2 * 512}, 10: {"end": 10 * 512}})
    segmenter = SpeechSegmenter(preroll_ms=0, model_loader=lambda: vad)
    rng = np.random.default_rng(0)
    loud = (rng.normal(0, 0.2, size=11 * SR)).astype(np.float32)  # RMS ~0.2
    segments = feed_float(segmenter, loud)
    assert len(segments) == 1
    assert abs(segments[0].end - 0.352) < 0.001  # конец окна 10: 5632 сэмпла


def test_segmenter_rms_gate_flush_quiet_tail():
    """Хвост тише порога не выдаётся и через flush()."""
    vad = FakeVAD({2: {"start": 2 * 512}})
    segmenter = SpeechSegmenter(min_speech_ms=250, preroll_ms=0, model_loader=lambda: vad)
    rng = np.random.default_rng(0)
    feed_float(segmenter, rng.normal(0, 0.001, size=10 * SR).astype(np.float32))
    assert segmenter.flush() is None


def _load_jfk_16k() -> np.ndarray:
    data, sr = sf.read(FIXTURE, dtype="float32", always_2d=True)
    mono = data.mean(axis=1)
    if sr != SR:
        # Линейная передискретизация — достаточно для теста VAD.
        n_out = int(len(mono) * SR / sr)
        mono = np.interp(
            np.linspace(0, len(mono) - 1, n_out), np.arange(len(mono)), mono
        ).astype(np.float32)
    return mono


def test_segmenter_real_silero_on_speech():
    segmenter = SpeechSegmenter()
    audio = _load_jfk_16k()
    segments = feed_float(segmenter, audio)

    assert len(segments) >= 1
    speech = sum(s.end - s.start for s in segments)
    assert speech >= 5.0  # в jfk ~10 с речи с паузами


def test_segmenter_real_silero_on_silence():
    segmenter = SpeechSegmenter()
    audio = np.zeros(5 * SR, dtype=np.float32)
    assert feed_float(segmenter, audio) == []
