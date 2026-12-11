"""Тесты merge_sessions: склейка сессий одной встречи без реального аудио."""

import json
import wave
from pathlib import Path

import pytest

from transcriber.merge import merge_sessions

RATE = 16000


def _write_wav(path: Path, seconds: float, fill: bytes) -> None:
    frames = fill * int(seconds * RATE)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(frames)


@pytest.fixture
def two_sessions(tmp_path: Path) -> list[str]:
    ids = ["20261211-100000-abcd1234", "20261211-101500-ef019283"]
    for i, sid in enumerate(ids):
        _write_wav(tmp_path / f"{sid}_mic.wav", 1.0 + i, b"\x01\x00")
        _write_wav(tmp_path / f"{sid}_monitor.wav", 2.0 + i, b"\x02\x00")
    return ids


def _wav_seconds(path: Path) -> float:
    with wave.open(str(path)) as w:
        assert (w.getnchannels(), w.getsampwidth(), w.getframerate()) == (1, 2, RATE)
        return w.getnframes() / w.getframerate()


def test_merge_concatenates_both_channels(two_sessions, tmp_path):
    merged = merge_sessions(tmp_path, *two_sessions, progress=lambda msg: None)

    mic = tmp_path / f"{merged}_mic.wav"
    monitor = tmp_path / f"{merged}_monitor.wav"
    assert mic.exists() and monitor.exists()
    assert abs(_wav_seconds(mic) - 3.0) < 0.01  # 1.0 + 2.0
    assert abs(_wav_seconds(monitor) - 5.0) < 0.01  # 2.0 + 3.0
    # id от даты-времени первой сессии
    assert merged.startswith("20261211-100000-")


def test_merge_requires_two_sessions(tmp_path):
    with pytest.raises(ValueError):
        merge_sessions(tmp_path, "20261211-100000-abcd1234")


def test_merge_missing_channel(two_sessions, tmp_path):
    (tmp_path / "20261211-101500-ef019283_mic.wav").unlink()
    with pytest.raises(FileNotFoundError):
        merge_sessions(tmp_path, *two_sessions)


def test_merge_rejects_mismatched_format(two_sessions, tmp_path):
    # Чужой wav (32 кГц) вместо записи transcriber.
    (tmp_path / "20261211-101500-ef019283_mic.wav").unlink()
    with wave.open(str(tmp_path / "20261211-101500-ef019283_mic.wav"), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(32000)
        w.writeframes(b"\x00\x00" * 32000)
    with pytest.raises(ValueError, match="Форматы"):
        merge_sessions(tmp_path, *two_sessions)


def _write_transcript(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def test_merge_transcripts_offset_and_renumber(two_sessions, tmp_path):
    _write_transcript(tmp_path / "20261211-100000-abcd1234_transcript.jsonl", [
        {"seq": 1, "channel": "mic", "speaker": "Я", "text": "привет",
         "start": 0.5, "end": 1.2,
         "words": [{"word": "привет", "start": 0.5, "end": 1.2}]},
        {"seq": 2, "channel": "monitor", "speaker": "SPEAKER_00", "text": "здравствуй",
         "start": 2.0, "end": 3.0, "words": []},
    ])
    _write_transcript(tmp_path / "20261211-101500-ef019283_transcript.jsonl", [
        {"seq": 1, "channel": "mic", "speaker": "Я", "text": "продолжаем",
         "start": 1.0, "end": 2.0,
         "words": [{"word": "продолжаем", "start": 1.0, "end": 2.0}]},
    ])
    merged = merge_sessions(tmp_path, *two_sessions, progress=lambda msg: None)
    rows = [
        json.loads(line)
        for line in (tmp_path / f"{merged}_transcript.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert [r["seq"] for r in rows] == [1, 2, 3]
    # Первый кусок — без смещения; второй смещён на длительность монитора
    # первого куска (2 с), а не своего.
    assert rows[0]["start"] == 0.5
    assert rows[2]["start"] == 3.0
    assert rows[2]["words"][0]["start"] == 3.0


def test_merge_moves_sources_to_trash(two_sessions, tmp_path):
    merged = merge_sessions(tmp_path, *two_sessions, progress=lambda msg: None)
    for sid in two_sessions:
        assert not list(tmp_path.glob(f"{sid}_*"))
    trash = tmp_path / ".trash"
    assert len(list(trash.glob("20261211-100000-abcd1234_*"))) == 2
    assert len(list(trash.glob("20261211-101500-ef019283_*"))) == 2
    # Новая сессия осталась на месте, в корзину не попала.
    assert (tmp_path / f"{merged}_monitor.wav").exists()


def test_merge_without_transcripts_is_fine(two_sessions, tmp_path):
    merged = merge_sessions(tmp_path, *two_sessions, progress=lambda msg: None)
    assert not (tmp_path / f"{merged}_transcript.jsonl").exists()
