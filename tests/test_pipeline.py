"""Тесты MeetingSession: фейковые рекордеры/VAD/ASR без устройств и GPU."""

import json
import re
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.fakes import (
    FakeKeeper,
    FakeRecorder,
    FakeSegmenter,
    FakeTranscriber,
    wait_until,
)
from transcriber.capture import RecordingTargets
from transcriber.pipeline import SPEAKER_BY_CHANNEL, MeetingSession


@pytest.fixture
def fake_recordings(tmp_path):
    FakeRecorder.instances = []
    return tmp_path / "recordings"


def _make_session(fake_recordings, total_speech=3, on_event=None):
    return MeetingSession(
        transcriber=FakeTranscriber(),
        recording_targets=RecordingTargets(mic="1", monitor="2"),
        recordings_dir=fake_recordings,
        on_event=on_event,
        segmenter_factory=lambda: FakeSegmenter(total=total_speech),
        keeper_factory=lambda: FakeKeeper(),
    )


def test_session_full_cycle(fake_recordings):
    events: list[dict] = []
    session = _make_session(fake_recordings, on_event=events.append)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr("transcriber.pipeline.ChannelRecorder", FakeRecorder)
        session.start()
        assert wait_until(lambda: len(session.transcript()) >= 6)

    result = session.stop()
    utterances = session.transcript()
    assert len(utterances) == 6

    speakers = {u.channel: u.speaker for u in utterances}
    assert speakers["mic"] == SPEAKER_BY_CHANNEL["mic"] == "Я"
    assert speakers["monitor"] == SPEAKER_BY_CHANNEL["monitor"] == "Собеседник"

    assert sorted(u.seq for u in utterances) == list(range(1, 7))

    types = {e["type"] for e in events}
    assert {"started", "utterance", "stopped"} <= types
    utt_events = [e for e in events if e["type"] == "utterance"]
    assert all("speaker" in e and "text" in e for e in utt_events)
    assert all(e["session_id"] == session.status()["session_id"] for e in utt_events)

    assert set(result["wav_paths"]) == {"mic", "monitor"}
    for path in result["wav_paths"].values():
        assert Path(path).exists()

    transcript_path = Path(result["transcript_path"])
    assert transcript_path.exists()
    lines = transcript_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 6
    parsed = json.loads(lines[0])
    assert parsed["speaker"] in ("Я", "Собеседник")
    assert parsed["text"] == "реплика-1"


def test_session_prompt_context_grows(fake_recordings):
    session = _make_session(fake_recordings)
    transcriber = session.transcriber

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr("transcriber.pipeline.ChannelRecorder", FakeRecorder)
        session.start()
        assert wait_until(lambda: len(session.transcript()) >= 6)
        session.stop()

    prompts = [c["prompt"] for c in transcriber.calls if c["prompt"]]
    assert prompts, "Контекст не передавался в ASR"
    assert any("реплика-1" in p for p in prompts)


def test_session_start_twice_raises(fake_recordings):
    session = _make_session(fake_recordings)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr("transcriber.pipeline.ChannelRecorder", FakeRecorder)
        session.start()
        with pytest.raises(RuntimeError, match="уже запущена"):
            session.start()
        session.stop()


def test_session_stop_twice_returns_empty(fake_recordings):
    session = _make_session(fake_recordings)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr("transcriber.pipeline.ChannelRecorder", FakeRecorder)
        session.start()
        session.stop()
    assert session.stop() == {}


def test_new_session_id_format(tmp_path):
    """id = дата-время + uuid-суффикс из 8 hex-символов."""
    session = _make_session(tmp_path)
    assert re.fullmatch(r"\d{8}-\d{6}-[0-9a-f]{8}", session._new_session_id())


def _fixed_datetime(monkeypatch) -> None:
    fixed = datetime(2026, 1, 1, 12, 0, 0)

    class FixedDatetime(datetime):
        @classmethod
        def now(cls) -> datetime:
            return fixed

    monkeypatch.setattr("transcriber.pipeline.datetime", FixedDatetime)


def _fixed_uuid(monkeypatch, suffixes: list[str]) -> None:
    """Подменяет uuid в pipeline на детерминированную последовательность суффиксов."""
    supply = iter(suffixes)
    fake = SimpleNamespace(uuid4=lambda: SimpleNamespace(hex=next(supply)))
    monkeypatch.setattr("transcriber.pipeline.uuid", fake)


def test_new_session_id_skips_taken_id_in_recordings(tmp_path, monkeypatch):
    """Совпавший суффикс (файл уже есть в recordings) заменяется следующим."""
    _fixed_datetime(monkeypatch)
    _fixed_uuid(monkeypatch, ["aaaaaaaa", "aaaaaaaa", "bbbbbbbb"])
    session = _make_session(tmp_path)

    first = session._new_session_id()
    assert first == "20260101-120000-aaaaaaaa"

    (tmp_path / f"{first}_transcript.jsonl").write_text("", encoding="utf-8")
    assert session._new_session_id() == "20260101-120000-bbbbbbbb"


def test_new_session_id_skips_taken_id_in_trash(tmp_path, monkeypatch):
    """id, занятый удалённой (в корзине) записью, не переиспользуется."""
    _fixed_datetime(monkeypatch)
    _fixed_uuid(monkeypatch, ["aaaaaaaa", "bbbbbbbb"])
    (tmp_path / ".trash").mkdir()
    (tmp_path / ".trash" / "20260101-120000-aaaaaaaa_transcript.jsonl").write_text(
        "", encoding="utf-8"
    )
    session = _make_session(tmp_path)
    assert session._new_session_id() == "20260101-120000-bbbbbbbb"


def test_session_resets_between_recordings(fake_recordings):
    """Логи записей не смешиваются: новая сессия — новый id и чистый транскрипт."""
    session = _make_session(fake_recordings)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr("transcriber.pipeline.ChannelRecorder", FakeRecorder)
        session.start()
        assert wait_until(lambda: len(session.transcript()) >= 6)
        first_id = session.status()["session_id"]
        session.stop()

        session.start()
        assert wait_until(lambda: len(session.transcript()) >= 6)
        second_id = session.status()["session_id"]
        session.stop()

    assert first_id != second_id
    assert len(session.transcript()) == 6
    assert [u.seq for u in session.transcript()] == list(range(1, 7))
    ids = {path.name for path in fake_recordings.glob("*_transcript.jsonl")}
    assert ids == {
        f"{first_id}_transcript.jsonl",
        f"{second_id}_transcript.jsonl",
    }


def test_session_status(fake_recordings):
    session = _make_session(fake_recordings)
    assert session.status()["running"] is False
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr("transcriber.pipeline.ChannelRecorder", FakeRecorder)
        session.start()
        status = session.status()
        assert status["running"] is True
        assert status["utterances"] == 0
        assert wait_until(lambda: session.status()["utterances"] >= 6)
        session.stop()
    assert session.status()["running"] is False
