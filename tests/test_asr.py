"""Тесты Transcriber: мок-модель для юнитов и реальный GPU-тест (маркер gpu)."""

from dataclasses import dataclass

import numpy as np
import pytest
import soundfile as sf

from transcriber.asr import TextSegment, Transcriber, transcribe_with_timing


@dataclass
class _FakeRaw:
    text: str
    start: float
    end: float


class FakeModel:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    def transcribe(self, audio, language=None, beam_size=None, temperature=None,
                   condition_on_previous_text=None, vad_filter=None, initial_prompt=None,
                   word_timestamps=False):
        self.calls.append(
            {"len": len(audio), "language": language, "prompt": initial_prompt,
             "word_timestamps": word_timestamps}
        )
        return (
            [_FakeRaw(text=f" текст {len(self.calls)} ", start=0.0, end=1.0)],
            None,
        )


def make_provider(calls_store):
    def provider(size, device, compute_type):
        model = FakeModel()
        calls_store.append({"size": size, "device": device, "compute_type": compute_type})
        return model

    return provider


def test_transcriber_wraps_and_strips():
    models = []
    tr = Transcriber(
        model_size="large-v3", device="cuda", compute_type="float16", language="ru",
        model_provider=make_provider(models),
    )
    audio = np.zeros(1600, dtype=np.float32)
    segments = tr.transcribe(audio, prompt="контекст")
    assert len(segments) == 1
    assert segments[0].text == "текст 1"  # без внешних пробелов
    assert segments[0].start == 0.0
    # Провайдер получил параметры модели
    assert models[0] == {"size": "large-v3", "device": "cuda", "compute_type": "float16"}


def test_transcriber_lazy_load_and_reuse():
    models = []
    tr = Transcriber(model_provider=make_provider(models))
    audio = np.zeros(1600, dtype=np.float32)
    tr.transcribe(audio)
    tr.transcribe(audio, prompt="продолжение")
    assert len(models) == 1  # модель не перезагружается
    segs, elapsed = transcribe_with_timing(tr, audio)
    assert len(segs) == 1
    assert elapsed >= 0.0


def test_transcribe_with_timing_returns_segments():
    models = []
    tr = Transcriber(model_provider=make_provider(models))
    segs, _ = transcribe_with_timing(tr, np.zeros(3200, dtype=np.float32))
    assert isinstance(segs[0], TextSegment)


def test_transcriber_filters_hallucination_segments():
    """Повтор фраз и no_speech_prob выше порога выбрасываются (шум мьюта)."""

    @dataclass
    class _Raw:
        text: str
        start: float
        end: float
        no_speech_prob: float = 0.0
        compression_ratio: float = 1.0

    class LoopingModel:
        def transcribe(self, audio, **kwargs):
            return (
                [
                    _Raw(text="Мастер-класс «Мастер-класс» Мастер-класс", start=0.0, end=2.0,
                         compression_ratio=3.5),
                    _Raw(text="реальная речь", start=2.0, end=4.0,
                         compression_ratio=1.2),
                    _Raw(text="тишина", start=4.0, end=5.0, no_speech_prob=0.9),
                ],
                None,
            )

    tr = Transcriber(model_provider=lambda *a: LoopingModel())
    segments = tr.transcribe(np.zeros(1600, dtype=np.float32))
    assert [s.text for s in segments] == ["реальная речь"]


def test_transcriber_unload_and_reload():
    """После unload() модель выгружена, следующий transcribe() грузит заново."""
    models = []
    tr = Transcriber(model_provider=make_provider(models))
    audio = np.zeros(1600, dtype=np.float32)
    tr.transcribe(audio)
    assert tr._model is not None
    tr.unload()
    assert tr._model is None
    tr.transcribe(audio, prompt="снова")
    assert len(models) == 2  # модель перезагрузилась после выгрузки


@pytest.fixture
def jfk_16k_mono() -> np.ndarray:
    data, sr = sf.read("tests/fixtures/jfk.flac", dtype="float32", always_2d=True)
    mono = data.mean(axis=1)
    if sr != 16000:
        n_out = int(len(mono) * 16000 / sr)
        mono = np.interp(
            np.linspace(0, len(mono) - 1, n_out), np.arange(len(mono)), mono
        ).astype(np.float32)
    return mono


@pytest.mark.gpu
@pytest.mark.timeout(180)
def test_transcriber_real_gpu_english(jfk_16k_mono):
    """large-v3 на RTX 5060 (Blackwell) транскрибирует jfk корректно."""
    tr = Transcriber(model_size="large-v3", device="cuda", compute_type="float16", language="en")
    segments, elapsed = transcribe_with_timing(tr, jfk_16k_mono)
    text = " ".join(s.text for s in segments).strip()
    assert "Americans" in text
    # RTF: 11 с аудио должны распознаваться быстрее реального времени.
    assert elapsed < 11.0
    print(f"\nlarge-v3 RTF: {elapsed / 11.0:.3f}")


def test_device_auto_select(monkeypatch):
    """Без явных device/compute_type параметры определяются автоматически."""
    import transcriber.asr as asr_module

    monkeypatch.setattr(asr_module, "detect_device", lambda: ("cpu", "int8"))
    models = []
    tr = Transcriber(model_provider=make_provider(models))
    tr.load()
    assert tr.device == "cpu"
    assert tr.compute_type == "int8"
    assert models[0] == {"size": "large-v3", "device": "cpu", "compute_type": "int8"}
