"""Тесты локальной диаризации: маппинг спикеров, эхо-дедуп, запуск воркера."""

import json
import sys
from pathlib import Path

import pytest

from transcriber.diarize import (
    _worker_command,
    diarize_session,
    map_speakers,
)


class _FakeRunner:
    def __init__(self, payload: dict, returncode: int = 0) -> None:
        self.payload = payload
        self.returncode = returncode
        self.calls: list[tuple] = []

    def __call__(self, cmd, capture_output=True, text=True, timeout=None):
        self.calls.append((cmd, timeout))
        return self._Result(self.returncode, json.dumps(self.payload), "подробности\nboom")

    class _Result:
        def __init__(self, returncode, stdout, stderr) -> None:
            self.returncode = returncode
            self.stdout = stdout
            self.stderr = stderr


def _segments() -> list[dict]:
    return [
        {"start": 0.0, "end": 5.0, "speaker": "SPEAKER_01"},
        {"start": 5.0, "end": 10.0, "speaker": "SPEAKER_00"},
        {"start": 10.0, "end": 15.0, "speaker": "SPEAKER_01"},
    ]


def test_map_speakers_votes_by_words():
    utterances = [
        {"channel": "mic", "speaker": "Я", "text": "моя реплика", "start": 0.0, "end": 2.0,
         "words": [{"word": "моя", "start": 0.5, "end": 1.0}]},
        {"channel": "monitor", "speaker": "SPEAKER_00", "text": "первая", "start": 1.0, "end": 4.0,
         "words": [
             {"word": "а", "start": 1.0, "end": 1.2},
             {"word": "б", "start": 2.0, "end": 2.2},
             {"word": "в", "start": 3.0, "end": 3.2},
         ]},
        {"channel": "monitor", "speaker": "SPEAKER_01", "text": "вторая", "start": 6.0, "end": 9.0,
         "words": [{"word": "г", "start": 6.0, "end": 6.2}]},
        {"channel": "monitor", "speaker": "?", "text": "без слов", "start": 11.0, "end": 13.0,
         "words": []},
    ]
    mapped = map_speakers(utterances, _segments())
    assert [r["speaker"] for r in mapped] == ["Я", "SPEAKER_01", "SPEAKER_00", "SPEAKER_01"]


def test_worker_command_includes_mic_when_present():
    cmd = _worker_command(Path("m.wav"), Path("mic.wav"))
    assert cmd[0] == sys.executable
    assert cmd[1].endswith("diarize_worker.py")
    assert cmd[-1] == "mic.wav"
    assert _worker_command(Path("m.wav"), None)[-1] == "m.wav"


def test_worker_error_raises_with_stderr_tail():
    runner = _FakeRunner({}, returncode=1)
    with pytest.raises(RuntimeError, match="boom"):
        from transcriber.diarize import run_worker
        run_worker(Path("m.wav"), None, runner=runner)


def test_diarize_session_end_to_end(tmp_path):
    ids = "20261211-110050-891b6569"
    rows = [
        {"seq": 1, "channel": "mic", "speaker": "Я", "text": "всем привет",
         "start": 0.0, "end": 2.0, "words": [{"word": "привет", "start": 0.5, "end": 1.5}]},
        {"seq": 2, "channel": "monitor", "speaker": "SPEAKER_00", "text": "всем привет",
         "start": 0.5, "end": 2.5, "words": [{"word": "привет", "start": 1.0, "end": 2.0}]},
        {"seq": 3, "channel": "monitor", "speaker": "SPEAKER_00", "text": "обсудим сканер",
         "start": 6.0, "end": 9.0, "words": [{"word": "сканер", "start": 6.5, "end": 7.5}]},
    ]
    (tmp_path / f"{ids}_transcript.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8"
    )
    (tmp_path / f"{ids}_monitor.wav").write_bytes(b"fake")
    (tmp_path / f"{ids}_mic.wav").write_bytes(b"fake")

    payload = {"segments": _segments(), "embeddings": {}, "mic_embedding": None}
    runner = _FakeRunner(payload)
    progress: list[str] = []
    out = diarize_session(tmp_path, ids, runner=runner, progress=progress.append)

    assert out.name == f"{ids}_diar_transcript.jsonl"
    final = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    # Эхо-реплика (монитор, тот же текст и время, что mic) убрана.
    assert len(final) == 2
    assert final[0]["speaker"] == "Я"
    # Канонические имена по первому появлению среди monitor-реплик.
    assert final[1]["speaker"] == "SPEAKER_00"
    assert [r["seq"] for r in final] == [1, 2]
    # Воркер получил оба wav (mic существует).
    cmd, timeout = runner.calls[0]
    assert cmd[-1].endswith(f"{ids}_mic.wav")
    assert cmd[-2].endswith(f"{ids}_monitor.wav")
    assert timeout == 900
