"""Тесты восстановления WAV-заголовков."""

import struct

import pytest
import soundfile as sf

from transcriber.wavfix import repair_recordings, repair_wav_header


def _make_wav(path, seconds: float = 1.0, rate: int = 16000) -> None:
    import numpy as np

    data = np.zeros((int(seconds * rate), 1), dtype=np.int16)
    sf.write(path, data, rate, subtype="PCM_16")


def _break_header(path, data_size: int = 3200) -> None:
    """Записывает в data-чанк укороченный размер (заголовок «первого блока»)."""
    with open(path, "r+b") as fh:
        fh.seek(40)
        fh.write(struct.pack("<I", data_size))


def test_repair_wav_header_fixes_truncated_header(tmp_path):
    path = tmp_path / "20261201-120312-x_mic.wav"
    _make_wav(path, seconds=5.0)
    _break_header(path, data_size=3200)  # 0.1 с вместо 5 с
    with sf.SoundFile(path) as fh:
        assert fh.frames / fh.samplerate == pytest.approx(0.1, abs=0.01)

    assert repair_wav_header(path) is True
    with sf.SoundFile(path) as fh:
        assert fh.frames / fh.samplerate == pytest.approx(5.0, abs=0.01)


def test_repair_wav_header_valid_file_untouched(tmp_path):
    path = tmp_path / "20261201-120312-x_mic.wav"
    _make_wav(path, seconds=5.0)
    before = path.read_bytes()
    assert repair_wav_header(path) is False
    assert path.read_bytes() == before


def test_repair_wav_header_rejects_non_wav(tmp_path):
    path = tmp_path / "мусор.wav"
    path.write_bytes("это не RIFF".encode())
    assert repair_wav_header(path) is False


def test_repair_recordings_scans_session_wavs(tmp_path):
    broken = tmp_path / "20261201-120312-x_monitor.wav"
    _make_wav(broken, seconds=2.0)
    _break_header(broken, data_size=3200)
    valid = tmp_path / "20261201-120312-x_mic.wav"
    _make_wav(valid, seconds=2.0)
    stranger = tmp_path / "20261201-120312-x_summary.md"
    stranger.write_text("не wav", encoding="utf-8")

    assert repair_recordings(tmp_path) == [broken.name]
    with sf.SoundFile(broken) as fh:
        assert fh.frames / fh.samplerate == pytest.approx(2.0, abs=0.01)
    # Корзина не сканируется (вызывается с конкретным каталогом).


def test_repair_recordings_missing_dir(tmp_path):
    assert repair_recordings(tmp_path / "нет-такого") == []
