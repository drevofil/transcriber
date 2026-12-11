"""Тесты веб-сервера: REST, WebSocket, работа с фейковой сессией."""

import asyncio
import json
import os
import time
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from tests.fakes import (
    FakeKeeper,
    FakeRecorder,
    FakeSegmenter,
    FakeTranscriber,
    wait_until,
)
from transcriber.capture import RecordingTargets
from transcriber.importer import MediaImportError
from transcriber.pipeline import MeetingSession
from transcriber.server import (
    Hub,
    create_app,
    list_sessions,
    pump_events,
    read_transcript,
)
from transcriber.summary import SummaryError, load_transcript_for_summary, write_summary


@pytest.fixture
def fake_session():
    FakeRecorder.instances = []
    return MeetingSession(
        transcriber=FakeTranscriber(),
        recording_targets=RecordingTargets(mic="1", monitor="2"),
        recordings_dir="recordings-test",
        segmenter_factory=lambda: FakeSegmenter(total=3),
        keeper_factory=lambda: FakeKeeper(),
    )


@pytest.fixture
def client(fake_session):
    app = create_app(session=fake_session, hub=Hub())
    with TestClient(app) as c:
        yield c, fake_session


@pytest.fixture
def tmp_client(fake_session, tmp_path):
    """Приложение с recordings_dir во временной папке (для файлов рядом с записями)."""
    app = create_app(session=fake_session, hub=Hub(), recordings_dir=tmp_path)
    with TestClient(app) as c:
        yield c, tmp_path


def test_index_serves_html(client):
    c, _ = client
    resp = c.get("/")
    assert resp.status_code == 200
    assert "Transcriber" in resp.text
    assert "btn-start" in resp.text


def test_status_not_running(client):
    c, _ = client
    resp = c.get("/api/status")
    assert resp.status_code == 200
    assert resp.json()["running"] is False


def test_start_stop_flow(client):
    c, session = client
    resp = c.post("/api/start")
    assert resp.status_code == 200
    assert resp.json()["running"] is True

    assert wait_until(lambda: len(session.transcript()) >= 6, timeout=15)

    resp = c.post("/api/stop")
    assert resp.status_code == 200
    data = resp.json()
    assert len(data["utterances"]) == 6
    assert data["utterances"][0]["speaker"] in ("Я", "Собеседник")

    resp = c.get("/api/transcript")
    assert resp.status_code == 200
    assert len(resp.json()["utterances"]) == 6


def test_start_twice_conflict(client):
    c, session = client
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr("transcriber.pipeline.ChannelRecorder", FakeRecorder)
        c.post("/api/start")
        assert wait_until(lambda: session.status()["running"])
        resp = c.post("/api/start")
        assert resp.status_code == 409
        c.post("/api/stop")


def test_stop_without_start_conflict(client):
    c, _ = client
    resp = c.post("/api/stop")
    assert resp.status_code == 409


def test_websocket_receives_events(client):
    c, session = client
    with c.websocket_connect("/ws") as ws, pytest.MonkeyPatch.context() as mp:
        mp.setattr("transcriber.pipeline.ChannelRecorder", FakeRecorder)
        c.post("/api/start")
        assert wait_until(lambda: len(session.transcript()) >= 6, timeout=15)

        events = []
        while len(events) < 6:
            event = ws.receive_json()
            if event["type"] == "utterance":
                events.append(event)
        assert len({e["seq"] for e in events}) == 6

        c.post("/api/stop")
        stopped = ws.receive_json()
        assert stopped["type"] == "stopped"


def _write_session(directory: Path, session_id: str, utterances: list[dict]) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    lines = "".join(json.dumps(u, ensure_ascii=False) + "\n" for u in utterances)
    (directory / f"{session_id}_transcript.jsonl").write_text(lines, encoding="utf-8")


def _write_pcm_wav(path: Path, seconds: float = 0.5) -> None:
    import wave

    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(b"\x00\x00" * int(seconds * 16000))


def test_websocket_disconnect_frees_hub():
    """После закрытия WS клиентом обработчик завершается и хаб освобождается.

    Обратная сторона того же механизма, что чинит остановку сервера:
    зависший обработчик держал бы uvicorn на «Waiting for background tasks».
    """
    session = _session_for("recordings-test")
    hub = Hub()
    app = create_app(session=session, recordings_dir="recordings-test", hub=hub)
    with TestClient(app) as c:
        with c.websocket_connect("/ws"):
            assert wait_until(lambda: hub.active() == 1)
        assert wait_until(lambda: hub.active() == 0)


class FakeWS:
    """Имитация starlette WebSocket: receive() ждёт триггера отключения."""

    def __init__(self) -> None:
        self.sent: list[dict] = []
        self._disconnect = asyncio.Event()

    async def accept(self) -> None:
        pass

    async def send_json(self, event: dict) -> None:
        self.sent.append(event)

    async def receive(self) -> dict:
        await self._disconnect.wait()
        return {"type": "websocket.disconnect", "code": 1000}

    def trigger_disconnect(self) -> None:
        self._disconnect.set()


def test_pump_events_sends_and_stops_on_disconnect():
    async def scenario() -> None:
        ws = FakeWS()
        queue: asyncio.Queue = asyncio.Queue()
        pump = asyncio.create_task(pump_events(ws, queue))

        await queue.put({"type": "utterance", "text": "тест"})
        for _ in range(100):
            if ws.sent:
                break
            await asyncio.sleep(0.01)
        assert ws.sent == [{"type": "utterance", "text": "тест"}]

        ws.trigger_disconnect()
        await asyncio.wait_for(pump, timeout=2)

    asyncio.run(scenario())


def test_pump_events_survives_send_to_closed_socket():
    """Отключившийся клиент не роняет pump: send после disconnect глотается."""

    class ClosingWS(FakeWS):
        async def send_json(self, event: dict) -> None:
            from starlette.websockets import WebSocketDisconnect

            raise WebSocketDisconnect(code=1006)

    async def scenario() -> None:
        ws = ClosingWS()
        queue: asyncio.Queue = asyncio.Queue()
        pump = asyncio.create_task(pump_events(ws, queue))
        await queue.put({"type": "utterance", "text": "в никуда"})
        ws.trigger_disconnect()
        # Не должен упасть: WebSocketDisconnect из sender — штатный выход.
        await asyncio.wait_for(pump, timeout=2)

    asyncio.run(scenario())


def _session_for(recordings_dir) -> MeetingSession:
    return MeetingSession(
        transcriber=FakeTranscriber(),
        recording_targets=RecordingTargets(mic="1", monitor="2"),
        recordings_dir=recordings_dir,
        segmenter_factory=lambda: FakeSegmenter(total=0),
        keeper_factory=lambda: FakeKeeper(),
    )


def _client_for(recordings_dir, *, vault_dir=None) -> TestClient:
    kwargs = {} if vault_dir is None else {"vault_dir": vault_dir}
    return TestClient(
        create_app(session=_session_for(recordings_dir), recordings_dir=recordings_dir, hub=Hub(), **kwargs)
    )


def test_sessions_list_sorted_and_filled(tmp_path):
    _write_session(
        tmp_path,
        "20260101-120000",
        [
            {"seq": 1, "channel": "mic", "speaker": "Я", "text": "первая", "start": 0.0, "end": 1.0},
            {
                "seq": 2,
                "channel": "monitor",
                "speaker": "Собеседник",
                "text": "вторая",
                "start": 1.5,
                "end": 2.5,
            },
        ],
    )
    _write_session(
        tmp_path,
        "20260102-130000",
        [{"seq": 1, "channel": "mic", "speaker": "Я", "text": "одна", "start": 0.0, "end": 30.0}],
    )

    with _client_for(tmp_path) as c:
        resp = c.get("/api/sessions")
        assert resp.status_code == 200
        items = resp.json()["sessions"]
        # Новые записи сверху.
        assert [s["id"] for s in items] == ["20260102-130000", "20260101-120000"]
        assert items[1]["utterances"] == 2
        assert items[1]["duration_s"] == 2.5
        assert all(s["running"] is False for s in items)


def test_session_transcript_endpoint(tmp_path):
    _write_session(
        tmp_path,
        "20260101-120000",
        [{"seq": 1, "channel": "mic", "speaker": "Я", "text": "привет", "start": 0.0, "end": 1.0}],
    )
    with _client_for(tmp_path) as c:
        resp = c.get("/api/sessions/20260101-120000/transcript")
        assert resp.status_code == 200
        data = resp.json()
        assert data["session_id"] == "20260101-120000"
        assert data["utterances"][0]["text"] == "привет"

        # id с суффиксом (повтор в ту же секунду) тоже валиден.
        _write_session(tmp_path, "20260101-120000-1", [])
        resp = c.get("/api/sessions/20260101-120000-1/transcript")
        assert resp.status_code == 200

        # id нового формата (uuid-суффикс) тоже валиден.
        _write_session(tmp_path, "20260102-090000-a1b2c3d4", [])
        resp = c.get("/api/sessions/20260102-090000-a1b2c3d4/transcript")
        assert resp.status_code == 200

        for bad in ("99999999-000000", "no-such-id", "../../etc/passwd"):
            resp = c.get(f"/api/sessions/{bad}/transcript")
            assert resp.status_code == 404


def test_sessions_list_empty_when_no_dir(tmp_path):
    with _client_for(tmp_path / "нет-такого") as c:
        assert c.get("/api/sessions").json() == {"sessions": []}


def test_list_sessions_skips_broken_lines(tmp_path):
    path = tmp_path / "20260101-120000_transcript.jsonl"
    path.write_text('{"seq": 1, "end": 2.0}\n{битая строка\n\n', encoding="utf-8")
    assert read_transcript(path) == [{"seq": 1, "end": 2.0}]
    items = list_sessions(tmp_path)
    assert items[0]["utterances"] == 1


def test_list_sessions_includes_imported(tmp_path):
    """Импортированная запись (без транскрипта) видна в списке."""
    sid = "20261201-120312-a1b2c3d4"
    (tmp_path / f"{sid}_source.json").write_text(
        json.dumps({"id": sid, "imported": True}), encoding="utf-8"
    )
    data = np.zeros((32000, 1), dtype=np.int16)
    sf.write(tmp_path / f"{sid}_monitor.wav", data, 16000, subtype="PCM_16")
    # Без транскрипта: реплик 0, флаг imported, диаризации нет.
    items = list_sessions(tmp_path)
    assert [s["id"] for s in items] == [sid]
    assert items[0]["imported"] is True
    assert items[0]["utterances"] == 0
    assert items[0]["duration_s"] == 2.0

    # После расшифровки: транскрипт появился — реплики видны.
    (tmp_path / f"{sid}_transcript.jsonl").write_text(
        json.dumps({"seq": 1, "end": 5.0}, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    items = list_sessions(tmp_path)
    assert items[0]["imported"] is False  # транскрипт попал в основную ветку
    assert items[0]["utterances"] == 1

    # WAV без source.json — не импортированная запись (не попадает в список).
    os.remove(tmp_path / f"{sid}_source.json")
    os.remove(tmp_path / f"{sid}_transcript.jsonl")
    assert list_sessions(tmp_path) == []


def test_merge_endpoint_glues_sessions(tmp_path):
    ids = ["20260301-090000", "20260301-091000-abc12345"]
    for i, sid in enumerate(ids):
        _write_session(
            tmp_path,
            sid,
            [{"seq": 1, "channel": "mic", "speaker": "Я", "text": f"реплика-{i}",
              "start": 0.0, "end": 1.0}],
        )
        _write_pcm_wav(tmp_path / f"{sid}_mic.wav")
        _write_pcm_wav(tmp_path / f"{sid}_monitor.wav")

    with _client_for(tmp_path) as c:
        resp = c.post("/api/sessions/merge", json={"ids": ids})
        assert resp.status_code == 200
        merged = resp.json()["session_id"]
        assert merged.startswith("20260301-090000-")

        # Список показывает склеенную сессию; оригиналы в корзине.
        live_ids = [s["id"] for s in c.get("/api/sessions").json()["sessions"]]
        assert merged in live_ids
        assert all(sid not in live_ids for sid in ids)

        # Транскрипт склеенной сессии читается, оригиналы в корзине.
        resp = c.get(f"/api/sessions/{merged}/transcript")
        assert resp.status_code == 200
        assert [u["text"] for u in resp.json()["utterances"]] == ["реплика-0", "реплика-1"]
        assert (tmp_path / ".trash" / f"{ids[0]}_mic.wav").exists()

        # Повторный запрос тех же id — ошибка: файлов больше нет.
        resp = c.post("/api/sessions/merge", json={"ids": ids})
        assert resp.status_code == 400


def test_merge_endpoint_validates_ids(tmp_path):
    with _client_for(tmp_path) as c:
        assert c.post("/api/sessions/merge", json={"ids": ["only-one"]}).status_code == 400
        assert c.post("/api/sessions/merge", json={"ids": []}).status_code == 400
        resp = c.post(
            "/api/sessions/merge",
            json={"ids": ["20260301-090000", "не-id"]},
        )
        assert resp.status_code == 404


def test_diarize_endpoint_runs_worker(tmp_path, monkeypatch):
    """POST /diarize запускает воркер в фоне и отдаёт готовый транскрипт."""
    ids = "20260301-090000"
    _write_session(
        tmp_path, ids,
        [{"seq": 1, "channel": "monitor", "speaker": "?", "text": "речь",
          "start": 1.0, "end": 2.0, "words": [{"word": "речь", "start": 1.2, "end": 1.8}]}],
    )
    _write_pcm_wav(tmp_path / f"{ids}_monitor.wav")

    payload = {
        "segments": [{"start": 0.0, "end": 3.0, "speaker": "SPEAKER_07"}],
        "embeddings": {}, "mic_embedding": None,
    }
    import transcriber.diarize as diarize_mod
    monkeypatch.setattr(diarize_mod, "run_worker", lambda *a, **kw: payload)
    # workdir записи подменять не нужно: uv-воркер не запускается (run_worker подменён).

    with _client_for(tmp_path) as c:
        resp = c.post(f"/api/sessions/{ids}/diarize")
        assert resp.status_code == 200
        assert wait_until(lambda: (tmp_path / f"{ids}_diar_transcript.jsonl").exists())

        items = c.get("/api/sessions").json()["sessions"]
        ours = next(s for s in items if s["id"] == ids)
        assert ours["diar"] is True

        resp = c.get(f"/api/sessions/{ids}/diar-transcript")
        assert resp.status_code == 200
        utterances = resp.json()["utterances"]
        assert utterances[0]["speaker"] == "SPEAKER_00"  # каноническое имя


def test_diarize_endpoint_validations(tmp_path, monkeypatch):
    ids = "20260301-090000"
    with _client_for(tmp_path) as c:
        # Нет монитора — 404.
        assert c.post(f"/api/sessions/{ids}/diarize").status_code == 404
        # Монитор есть, живого транскрипта нет — 404.
        _write_pcm_wav(tmp_path / f"{ids}_monitor.wav")
        assert c.post(f"/api/sessions/{ids}/diarize").status_code == 404
        # Не-id — 404.
        assert c.post("/api/sessions/бред/diarize").status_code == 404
        # Транскрипт есть — запускается; повторный запрос пока идёт — 409.
        _write_session(tmp_path, ids, [
            {"seq": 1, "channel": "monitor", "speaker": "?", "text": "р",
             "start": 0.0, "end": 1.0, "words": []},
        ])

        import transcriber.diarize as diarize_mod

        def slow_worker(*a, **kw):
            time.sleep(1.5)
            return {"segments": [], "embeddings": {}, "mic_embedding": None}

        monkeypatch.setattr(diarize_mod, "run_worker", slow_worker)
        assert c.post(f"/api/sessions/{ids}/diarize").status_code == 200
        assert c.post(f"/api/sessions/{ids}/diarize").status_code == 409
        assert wait_until(lambda: (tmp_path / f"{ids}_diar_transcript.jsonl").exists())


def test_speakers_endpoints_roundtrip(tmp_path):
    """GET/POST /speakers: карта по источникам, чистка пустых имён."""
    with _client_for(tmp_path) as c:
        assert c.get("/api/sessions/20260301-090000/speakers").json()["speakers"] == {}

        resp = c.post(
            "/api/sessions/20260301-090000/speakers",
            json={"source": "diar", "map": {"SPEAKER_02": "Марк", "SPEAKER_03": "  "}},
        )
        assert resp.status_code == 200
        data = resp.json()["speakers"]
        assert data["diar"] == {"SPEAKER_02": "Марк"}  # пустое имя отброшено

        # Другая карта того же источника не затирает первую; пост с пустой
        # картой удаляет источник.
        c.post(
            "/api/sessions/20260301-090000/speakers",
            json={"source": "diar", "map": {"SPEAKER_00": "Аня"}},
        )
        c.post(
            "/api/sessions/20260301-090000/speakers",
            json={"source": "diar", "map": {}},
        )
        data = c.get("/api/sessions/20260301-090000/speakers").json()["speakers"]
        assert data == {}

        # Неверный источник — 400.
        assert c.post(
            "/api/sessions/20260301-090000/speakers",
            json={"source": "live", "map": {}},
        ).status_code == 400


def test_speakers_applied_in_summary_source(tmp_path):
    """Карта diar применяется к репликам при выборе источника саммари."""
    ids = "20260301-090000"
    rows = [
        {"seq": 1, "channel": "monitor", "speaker": "SPEAKER_02", "text": "реплика",
         "start": 0.0, "end": 1.0, "words": []},
    ]
    (tmp_path / f"{ids}_diar_transcript.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8"
    )
    (tmp_path / f"{ids}_speakers.json").write_text(
        json.dumps({"diar": {"SPEAKER_02": "Марк"}}, ensure_ascii=False), encoding="utf-8"
    )
    utterances, source = load_transcript_for_summary(tmp_path, ids)
    assert source == "diar"
    assert utterances[0]["speaker"] == "Марк"


def test_delete_moves_files_to_trash(tmp_path):
    _write_session(
        tmp_path,
        "20260101-120000",
        [{"seq": 1, "channel": "mic", "speaker": "Я", "text": "первая", "start": 0.0, "end": 1.0}],
    )
    (tmp_path / "20260101-120000_mic.wav").write_bytes(b"w")
    (tmp_path / "20260101-120000_monitor.wav").write_bytes(b"w")
    # Другая сессия (суффикс) — не должна пострадать.
    (tmp_path / "20260101-120000-1_transcript.jsonl").write_text("", encoding="utf-8")

    with _client_for(tmp_path) as c:
        resp = c.delete("/api/sessions/20260101-120000")
        assert resp.status_code == 200
        assert set(resp.json()["trashed"]) == {
            "20260101-120000_transcript.jsonl",
            "20260101-120000_mic.wav",
            "20260101-120000_monitor.wav",
        }
        # Из recordings исчезла, в корзине лежит.
        assert {p.name for p in tmp_path.iterdir()} == {
            "20260101-120000-1_transcript.jsonl",
            ".trash",
        }
        assert (tmp_path / ".trash" / "20260101-120000_transcript.jsonl").exists()
        trash_ids = [s["id"] for s in c.get("/api/trash").json()["sessions"]]
        assert trash_ids == ["20260101-120000"]

        # Повторное удаление и неизвестный id — 404 (в recordings файлов нет).
        assert c.delete("/api/sessions/20260101-120000").status_code == 404
        assert c.delete("/api/sessions/no-such-id").status_code == 404


def test_restore_session_moves_back(tmp_path):
    _write_session(tmp_path, "20260101-120000", [])
    (tmp_path / "20260101-120000_mic.wav").write_bytes(b"w")
    with _client_for(tmp_path) as c:
        assert c.delete("/api/sessions/20260101-120000").status_code == 200
        assert c.get("/api/sessions").json()["sessions"] == []

        resp = c.post("/api/sessions/20260101-120000/restore")
        assert resp.status_code == 200
        assert set(resp.json()["restored"]) == {
            "20260101-120000_transcript.jsonl",
            "20260101-120000_mic.wav",
        }
        assert not (tmp_path / ".trash" / "20260101-120000_mic.wav").exists()
        assert [s["id"] for s in c.get("/api/sessions").json()["sessions"]] == ["20260101-120000"]
        assert c.get("/api/trash").json()["sessions"] == []

        # Восстановление отсутствующей — 404.
        assert c.post("/api/sessions/20260101-120000/restore").status_code == 404
        assert c.post("/api/sessions/no-such-id/restore").status_code == 404


def test_restore_collision_conflict(tmp_path):
    (tmp_path / ".trash").mkdir()
    (tmp_path / ".trash" / "20260101-120000_transcript.jsonl").write_text("", encoding="utf-8")
    (tmp_path / "20260101-120000_transcript.jsonl").write_text("", encoding="utf-8")
    with _client_for(tmp_path) as c:
        resp = c.post("/api/sessions/20260101-120000/restore")
        assert resp.status_code == 409
        # Ничего не перемещалось.
        assert (tmp_path / ".trash" / "20260101-120000_transcript.jsonl").exists()


def test_clear_trash_removes_files(tmp_path):
    (tmp_path / ".trash").mkdir()
    (tmp_path / ".trash" / "20260101-120000_transcript.jsonl").write_text("", encoding="utf-8")
    (tmp_path / ".trash" / "20260101-120000_mic.wav").write_bytes(b"w")
    (tmp_path / ".trash" / "папка").mkdir()  # каталоги не трогаем
    with _client_for(tmp_path) as c:
        resp = c.delete("/api/trash")
        assert resp.status_code == 200
        assert set(resp.json()["removed"]) == {
            "20260101-120000_transcript.jsonl",
            "20260101-120000_mic.wav",
        }
        assert [p.name for p in (tmp_path / ".trash").iterdir()] == ["папка"]


def test_delete_running_session_conflict(tmp_path):
    _write_session(tmp_path, "20260101-120000", [])
    session = _session_for(tmp_path)
    session._running = True
    session._session_id = "20260101-120000"

    with TestClient(create_app(session=session, recordings_dir=tmp_path, hub=Hub())) as c:
        resp = c.delete("/api/sessions/20260101-120000")
        assert resp.status_code == 409
        assert (tmp_path / "20260101-120000_transcript.jsonl").exists()

        # Другую запись во время идущей встречи удалить можно.
        _write_session(tmp_path, "20260101-110000", [])
        assert c.delete("/api/sessions/20260101-110000").status_code == 200


def test_delete_current_session_clears_memory(tmp_path):
    _write_session(tmp_path, "20260101-120000", [])
    session = _session_for(tmp_path)
    session._session_id = "20260101-120000"
    session._add_utterance("mic", "проверка", 0.0, 1.0)

    with TestClient(create_app(session=session, recordings_dir=tmp_path, hub=Hub())) as c:
        assert c.get("/api/transcript").json()["utterances"]
        assert c.delete("/api/sessions/20260101-120000").status_code == 200
        assert c.get("/api/transcript").json()["utterances"] == []
        assert c.get("/api/status").json()["utterances"] == 0


# ---------- расшифровка (офлайн) ----------

class FakeTranscribe:
    """Подменяет transcribe_session: пишет транскрипт и шлёт прогресс."""

    def __init__(self, delay: float = 0.0, error: Exception | None = None) -> None:
        self.delay = delay
        self.error = error
        self.calls: list[str] = []

    def __call__(self, directory, session_id, *, model_size="large-v3",
                 language="ru", progress=None, **kwargs):
        self.calls.append(session_id)
        if progress:
            progress("модель large-v3…")
        if self.delay:
            time.sleep(self.delay)
        if self.error is not None:
            raise self.error
        out = Path(directory) / f"{session_id}_transcript.jsonl"
        out.write_text(
            json.dumps(
                {
                    "seq": 1,
                    "channel": "monitor",
                    "speaker": "Собеседник",
                    "text": "тест расшифровки",
                    "start": 0.0,
                    "end": 1.0,
                },
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )
        if progress:
            progress("готово: 1 реплик")
        return out


def test_transcribe_end_to_end(tmp_path, monkeypatch):
    fake = FakeTranscribe()
    monkeypatch.setattr("transcriber.server.transcribe_session", fake)
    _write_pcm_wav(tmp_path / "20260101-120000_monitor.wav")

    with _client_for(tmp_path) as c:
        resp = c.post("/api/sessions/20260101-120000/transcribe")
        assert resp.status_code == 200
        assert resp.json() == {"session_id": "20260101-120000", "status": "running"}

        assert wait_until(
            lambda: c.get("/api/sessions/20260101-120000/transcribe").json()["status"] == "done",
            timeout=5,
        )
        job = c.get("/api/sessions/20260101-120000/transcribe").json()
        assert job["output"] == "20260101-120000_transcript.jsonl"
        assert fake.calls == ["20260101-120000"]

        # Список теперь показывает импорт с репликами (транскрипт есть).
        (tmp_path / "20260101-120000_source.json").write_text(
            json.dumps({"id": "20260101-120000", "imported": True}), encoding="utf-8"
        )
        assert c.get("/api/sessions").json()["sessions"][0]["imported"] is False


def test_transcribe_unknown_and_existing_transcript(tmp_path):
    _write_session(tmp_path, "20260101-120000", [])
    _write_pcm_wav(tmp_path / "20260101-120000_monitor.wav")

    with _client_for(tmp_path) as c:
        # Транскрипт уже есть — расшифровка не нужна.
        resp = c.post("/api/sessions/20260101-120000/transcribe")
        assert resp.status_code == 409
        assert "уже есть" in resp.json()["detail"]
        assert c.get("/api/sessions/20260101-120000/transcribe").status_code == 404
        assert c.post("/api/sessions/no-such-id/transcribe").status_code == 404


def test_transcribe_running_session_conflict(tmp_path):
    _write_pcm_wav(tmp_path / "20260101-120000_monitor.wav")
    session = _session_for(tmp_path)
    session._session_id = "20260101-120000"
    session._running = True

    with TestClient(create_app(session=session, recordings_dir=tmp_path, hub=Hub())) as c:
        resp = c.post("/api/sessions/20260101-120000/transcribe")
        assert resp.status_code == 409
        assert "идущую запись" in resp.json()["detail"]


def test_transcribe_error_reported(tmp_path, monkeypatch):
    fake = FakeTranscribe(error=RuntimeError("Воркер диаризации упал: нет модели"))
    monkeypatch.setattr("transcriber.server.transcribe_session", fake)
    _write_pcm_wav(tmp_path / "20260101-120000_monitor.wav")

    with _client_for(tmp_path) as c:
        assert c.post("/api/sessions/20260101-120000/transcribe").status_code == 200
        assert wait_until(
            lambda: c.get("/api/sessions/20260101-120000/transcribe").json()["status"] == "error",
            timeout=5,
        )
        job = c.get("/api/sessions/20260101-120000/transcribe").json()
        assert "упал" in job["error"]
        assert c.get("/api/sessions/20260101-120000/transcript").status_code == 404


def test_index_serves_page():
    with _client_for("recordings-test") as c:
        resp = c.get("/")
        assert resp.status_code == 200
        assert "btn-sum-view" in resp.text
        assert "sum-text" in resp.text


# ---------- саммари ----------

class FakeSummarize:
    """Подменяет summarize_session: пишет {id}_summary.md и возвращает путь."""

    def __init__(self, delay: float = 0.0, error: Exception | None = None) -> None:
        self.delay = delay
        self.error = error
        self.calls: list[str] = []

    def __call__(self, recordings_dir, session_id, *, utterances=None, source=None,
                 summarizer=None, progress=None, check_cancelled=None):
        self.calls.append(session_id)
        if progress:
            progress("источник: diar, реплик: 3")
        if self.delay:
            time.sleep(self.delay)
        if self.error is not None:
            raise self.error
        return write_summary(Path(recordings_dir), session_id, "## Участники\n- Я")


def test_summary_end_to_end(tmp_path, monkeypatch):
    fake = FakeSummarize()
    monkeypatch.setattr("transcriber.server.summarize_session", fake)
    sid = "20260101-120000"
    _write_session(tmp_path, sid, [{"seq": 1, "speaker": "Я", "text": "привет", "start": 0.0, "end": 1.0}])

    with _client_for(tmp_path) as c:
        resp = c.post(f"/api/sessions/{sid}/summarize")
        assert resp.status_code == 200
        assert resp.json()["source"] == "live"  # диаризации нет, взят живой транскрипт

        assert wait_until(
            lambda: c.get(f"/api/sessions/{sid}/summary").json()["status"] == "done",
            timeout=5,
        )
        data = c.get(f"/api/sessions/{sid}/summary").json()
        assert "## Участники" in data["content"]
        assert c.get("/api/sessions").json()["sessions"][0]["summary"] is True
        assert fake.calls == [sid]


def test_summary_prefers_diar_transcript(tmp_path, monkeypatch):
    fake = FakeSummarize()
    monkeypatch.setattr("transcriber.server.summarize_session", fake)
    sid = "20260101-120000"
    _write_session(tmp_path, sid, [])
    (tmp_path / f"{sid}_diar_transcript.jsonl").write_text(
        json.dumps({"seq": 1, "speaker": "SPEAKER_00", "text": "диаризованный", "start": 0.0, "end": 2.0}) + "\n",
        encoding="utf-8",
    )

    with _client_for(tmp_path) as c:
        assert c.post(f"/api/sessions/{sid}/summarize").status_code == 200
        assert wait_until(
            lambda: c.get(f"/api/sessions/{sid}/summary").json()["status"] == "done",
            timeout=5,
        )
        assert c.get(f"/api/sessions/{sid}/summary").json()["source"] == "diar"


def test_summary_unknown_and_absent(tmp_path):
    with _client_for(tmp_path) as c:
        assert c.post("/api/sessions/no-such-id/summarize").status_code == 404
        assert c.get("/api/sessions/no-such-id/summary").status_code == 404
        # id валидный, транскрипта нет — 404 «Транскрипт не найден».
        _write_session(tmp_path, "20260101-120000", [])
        assert c.post("/api/sessions/20260101-120000/summarize").status_code == 404
        assert c.get("/api/sessions/20260101-120000/summary").status_code == 404


def test_summary_double_start_conflict(tmp_path, monkeypatch):
    fake = FakeSummarize(delay=0.3)
    monkeypatch.setattr("transcriber.server.summarize_session", fake)
    sid = "20260101-120000"
    _write_session(tmp_path, sid, [{"seq": 1, "speaker": "Я", "text": "т", "start": 0.0, "end": 1.0}])

    with _client_for(tmp_path) as c:
        assert c.post(f"/api/sessions/{sid}/summarize").status_code == 200
        assert c.post(f"/api/sessions/{sid}/summarize").status_code == 409
        assert wait_until(
            lambda: c.get(f"/api/sessions/{sid}/summary").json()["status"] == "done",
            timeout=5,
        )
        # После завершения перезапуск разрешён.
        assert c.post(f"/api/sessions/{sid}/summarize").status_code == 200
        assert wait_until(
            lambda: c.get(f"/api/sessions/{sid}/summary").json()["status"] == "done",
            timeout=5,
        )


def test_summary_error_reported(tmp_path, monkeypatch):
    fake = FakeSummarize(error=SummaryError("Нет соединения с Ollama"))
    monkeypatch.setattr("transcriber.server.summarize_session", fake)
    sid = "20260101-120000"
    _write_session(tmp_path, sid, [{"seq": 1, "speaker": "Я", "text": "т", "start": 0.0, "end": 1.0}])

    with _client_for(tmp_path) as c:
        assert c.post(f"/api/sessions/{sid}/summarize").status_code == 200
        assert wait_until(
            lambda: c.get(f"/api/sessions/{sid}/summary").json()["status"] == "error",
            timeout=5,
        )
        job = c.get(f"/api/sessions/{sid}/summary").json()
        assert "Нет соединения" in job["error"]
        assert job["content"] is None


def test_summary_from_memory_of_current_session(tmp_path, monkeypatch):
    """Текущая сессия без файлов: реплики берутся из памяти."""
    fake = FakeSummarize()
    monkeypatch.setattr("transcriber.server.summarize_session", fake)
    session = _session_for(tmp_path)
    session._session_id = "20260101-120000"
    session._add_utterance("mic", "реплика из памяти", 0.0, 1.0)

    with TestClient(create_app(session=session, recordings_dir=tmp_path, hub=Hub())) as c:
        resp = c.post("/api/sessions/20260101-120000/summarize")
        assert resp.status_code == 200
        assert resp.json()["source"] == "memory"
        assert wait_until(
            lambda: c.get("/api/sessions/20260101-120000/summary").json()["status"] == "done",
            timeout=5,
        )


# ---------- заметка Obsidian ----------

def test_note_endpoint(tmp_path):
    sid = "20261201-120000"
    _write_session(tmp_path, sid, [{"seq": 1, "speaker": "Я", "text": "т", "start": 0.0, "end": 1.0}])
    vault = tmp_path / "vault"
    with _client_for(tmp_path, vault_dir=vault) as c:
        resp = c.post(f"/api/sessions/{sid}/note")
        assert resp.status_code == 200
        data = resp.json()
        assert data["session_id"] == sid
        note = Path(data["path"])
        assert note.parent == vault
        assert note.name == "Встреча 2026-12-01 12.00.md"
        assert "## Транскрипт" in note.read_text(encoding="utf-8")


def test_note_without_transcript(tmp_path):
    with _client_for(tmp_path, vault_dir=tmp_path / "vault") as c:
        assert c.post("/api/sessions/20260101-120000/note").status_code == 404


# ---------- импорт через сервер ----------

class FakeImport:
    def __init__(self, fail: bool = False, delay: float = 0.0) -> None:
        self.fail = fail
        self.delay = delay
        self.calls: list[str] = []

    def __call__(
        self,
        path,
        recordings_dir,
        *,
        ollama_url,
        vault_dir,
        progress,
        control=None,
        **kwargs,
    ):
        self.calls.append(str(path))

        def check_cancelled() -> None:
            if control is not None:
                control.check()

        if self.delay:
            time.sleep(self.delay)
        check_cancelled()  # отмена нажата до запуска — стоп до создания файлов
        if self.fail:
            raise MediaImportError("битая запись")
        progress("конвертация: часть.webm")
        session_id = "20261201-120312-aaaabbbb"
        directory = Path(recordings_dir)
        (directory / f"{session_id}_source.json").write_text(
            json.dumps({"id": session_id, "imported": True}), encoding="utf-8"
        )
        (directory / f"{session_id}_monitor.wav").write_bytes(b"fake")
        check_cancelled()  # отмена нажата во время импорта
        return session_id


def test_import_endpoint(tmp_path, monkeypatch):
    fake = FakeImport()
    monkeypatch.setattr("transcriber.server.import_and_process", fake)
    source = tmp_path / "встреча"
    source.mkdir()
    with _client_for(tmp_path, vault_dir=tmp_path / "vault") as c:
        resp = c.post("/api/import", json={"path": str(source)})
        assert resp.status_code == 200
        job_id = resp.json()["job_id"]
        assert wait_until(
            lambda: c.get(f"/api/import/{job_id}").json()["status"] == "done",
            timeout=5,
        )
        job = c.get(f"/api/import/{job_id}").json()
        assert job["session_id"] == "20261201-120312-aaaabbbb"
        assert "конвертация" in " ".join(job["progress"])
        assert fake.calls == [str(source)]
        # Импортированная сессия появилась в списке.
        sessions = c.get("/api/sessions").json()["sessions"]
        assert any(s["id"] == "20261201-120312-aaaabbbb" for s in sessions)


def test_import_endpoint_error(tmp_path, monkeypatch):
    fake = FakeImport(fail=True)
    monkeypatch.setattr("transcriber.server.import_and_process", fake)
    with _client_for(tmp_path, vault_dir=tmp_path / "vault") as c:
        resp = c.post("/api/import", json={"path": str(tmp_path)})
        assert resp.status_code == 200
        job_id = resp.json()["job_id"]
        assert wait_until(
            lambda: c.get(f"/api/import/{job_id}").json()["status"] == "error",
            timeout=5,
        )
        assert "битая запись" in c.get(f"/api/import/{job_id}").json()["error"]


def test_import_endpoint_cancel(tmp_path, monkeypatch):
    """Кнопка «Отмена»: событие доходит до потока, статус cancelled, файлов нет."""
    fake = FakeImport(delay=0.3)  # окно, за которое тест успевает нажать отмену
    monkeypatch.setattr("transcriber.server.import_and_process", fake)
    source = tmp_path / "встреча"
    source.mkdir()
    with _client_for(tmp_path, vault_dir=tmp_path / "vault") as c:
        job_id = c.post("/api/import", json={"path": str(source)}).json()["job_id"]
        resp = c.post(f"/api/import/{job_id}/cancel")
        assert resp.status_code == 200
        assert resp.json()["cancel_requested"] is True
        assert wait_until(
            lambda: c.get(f"/api/import/{job_id}").json()["status"] == "cancelled",
            timeout=5,
        )
        # Отменённый импорт не оставил сессии в списке записей.
        sessions = c.get("/api/sessions").json()["sessions"]
        assert not any(s["id"] == "20261201-120312-aaaabbbb" for s in sessions)


def test_import_endpoint_cancel_after_done(tmp_path, monkeypatch):
    """Отмена завершённого импорта ничего не меняет."""
    monkeypatch.setattr("transcriber.server.import_and_process", FakeImport())
    source = tmp_path / "встреча"
    source.mkdir()
    with _client_for(tmp_path, vault_dir=tmp_path / "vault") as c:
        job_id = c.post("/api/import", json={"path": str(source)}).json()["job_id"]
        assert wait_until(
            lambda: c.get(f"/api/import/{job_id}").json()["status"] == "done",
            timeout=5,
        )
        resp = c.post(f"/api/import/{job_id}/cancel")
        assert resp.status_code == 200
        assert resp.json()["status"] == "done"
        assert c.get(f"/api/import/{job_id}").json()["status"] == "done"


def test_import_endpoint_cancel_unknown(tmp_path):
    with _client_for(tmp_path, vault_dir=tmp_path / "vault") as c:
        assert c.post("/api/import/unknown-job/cancel").status_code == 404


def test_import_endpoint_bad_path(tmp_path):
    with _client_for(tmp_path, vault_dir=tmp_path / "vault") as c:
        assert c.post("/api/import", json={"path": ""}).status_code == 400
        assert c.post("/api/import", json={"path": str(tmp_path / "нет")}).status_code == 404
        assert c.get("/api/import/unknown-job").status_code == 404


# ---------- настройки ----------

def test_settings_get_and_update(tmp_path):
    with _client_for(tmp_path, vault_dir=tmp_path / "v1") as c:
        st = c.get("/api/settings").json()
        assert st["model"] == "large-v3"
        assert st["language"] == "ru"
        assert st["vault_dir"].endswith("v1")

        data = c.post(
            "/api/settings",
            json={
                "language": "en",
                "vault_dir": str(tmp_path / "v2"),
            },
        ).json()
        assert data["language"] == "en"
        assert data["vault_dir"].endswith("v2")

        # Смена модели (запись не идёт) подменяет Transcriber целиком.
        data = c.post("/api/settings", json={"model": "large-v3-turbo"}).json()
        assert data["model"] == "large-v3-turbo"
        # auto — валидное значение языка (faster-whisper получает None).
        assert c.post("/api/settings", json={"language": "auto"}).json()["language"] == "auto"


def test_terms_roundtrip(tmp_client):
    """Словарь: сохранение записей в terms.json и чтение обратно."""
    c, directory = tmp_client
    assert c.get("/api/terms").json()["terms"] == []

    entries = [
        {"wrong": "подгресс", "right": "постгрес"},
        {"wrong": "цод", "right": "ЦОД", "note": "центр обработки данных"},
    ]
    resp = c.put("/api/terms", json={"terms": entries})
    assert resp.status_code == 200
    assert resp.json()["terms"] == entries
    saved = json.loads((directory / "terms.json").read_text(encoding="utf-8"))
    assert saved == entries
    assert c.get("/api/terms").json()["terms"] == entries

    # Пустой словарь разрешён — очистка файла.
    resp = c.put("/api/terms", json={"terms": []})
    assert resp.status_code == 200
    assert c.get("/api/terms").json()["terms"] == []

    # Старый формат (объект) тоже принимается.
    resp = c.put("/api/terms", json={"terms": {"подгресс": "постгрес"}})
    assert resp.status_code == 200
    assert resp.json()["terms"] == [{"wrong": "подгресс", "right": "постгрес"}]


def test_terms_validation(tmp_client):
    c, _ = tmp_client
    assert c.put("/api/terms", json={"terms": "нет"}).status_code == 400
    assert c.put("/api/terms", json={"terms": [42]}).status_code == 400
    assert c.put("/api/terms", json={"terms": [{"wrong": "", "right": "пусто"}]}).status_code == 400
    assert c.put("/api/terms", json={"terms": [{"wrong": "а", "right": ""}]}).status_code == 400
    # Самозамена без примечания — брак; с примечанием (глоссарий) — валидна.
    assert c.put("/api/terms", json={"terms": [{"wrong": "да", "right": "ДА"}]}).status_code == 400
    assert c.put(
        "/api/terms",
        json={"terms": [{"wrong": "ЦОД", "right": "ЦОД", "note": "центр обработки данных"}]},
    ).status_code == 200
    # Дубликат по «как услышал».
    resp = c.put(
        "/api/terms",
        json={"terms": [
            {"wrong": "подгресс", "right": "постгрес"},
            {"wrong": "подгресс", "right": "postgres"},
        ]},
    )
    assert resp.status_code == 400
