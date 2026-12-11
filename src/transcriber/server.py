"""Веб-сервер приложения: REST-управление сессией и WebSocket с живым транскриптом."""

from __future__ import annotations

import asyncio
import json
import re
import threading
import uuid
from dataclasses import asdict
from pathlib import Path

import httpx
import soundfile as sf
from fastapi import FastAPI, HTTPException, WebSocket
from fastapi.responses import HTMLResponse
from starlette.websockets import WebSocketDisconnect, WebSocketDisconnected

from .asr import Transcriber
from .diarize import diarize_session
from .importer import (
    ImportCancelled,
    ImportControl,
    MediaImportError,
    import_and_process,
)
from .merge import merge_sessions
from .notes import DEFAULT_VAULT, write_note
from .pipeline import TRASH_DIR_NAME, MeetingSession, read_transcript
from .summary import (
    DEFAULT_BASE_URL as DEFAULT_OLLAMA_URL,
)
from .summary import (
    DEFAULT_MODEL as DEFAULT_OLLAMA_MODEL,
)
from .summary import (
    Summarizer,
    SummaryError,
    load_transcript_for_summary,
    summarize_session,
)
from .terms import load_term_entries, terms_path
from .transcribe import transcribe_session
from .wavfix import repair_recordings

WEB_DIR = Path(__file__).resolve().parents[2] / "web"
INDEX_HTML = WEB_DIR / "index.html"

# id сессии: дата-время + суффикс — счётчик (-1) у старых записей или
# uuid-суффикс (-a3f9c2d1) у новых.
SESSION_ID_RE = re.compile(r"\d{8}-\d{6}(?:-[0-9a-f]+)?")


# Кэш чтения JSONL-транскриптов и длительности WAV. Список записей
# опрашивается часто (WS-события, опрос статуса), и пересобирать все файлы
# на каждый запрос незачем: записи только дописываются или перезаписываются
# целиком, поэтому ключ (mtime_ns, размер) надёжно отслеживает изменения.
_transcript_cache: dict[Path, tuple[int, int, list[dict]]] = {}
_wav_duration_cache: dict[Path, tuple[int, float]] = {}


def _stat_key(path: Path) -> tuple[int, int] | None:
    try:
        stat = path.stat()
    except OSError:
        return None
    return (stat.st_mtime_ns, stat.st_size)


def _read_transcript_cached(path: Path) -> list[dict]:
    """read_transcript с кэшем; удалённый файл отдаёт пустой список."""
    key = _stat_key(path)
    if key is None:
        return []
    cached = _transcript_cache.get(path)
    if cached is not None and (cached[0], cached[1]) == key:
        return cached[2]
    utterances = read_transcript(path)
    _transcript_cache[path] = (key[0], key[1], utterances)
    return utterances


def _wav_duration(path: Path) -> float:
    """Длительность WAV по заголовку, с кэшем по mtime."""
    try:
        stat = path.stat()
    except OSError:
        return 0.0
    cached = _wav_duration_cache.get(path)
    if cached is not None and cached[0] == stat.st_mtime_ns:
        return cached[1]
    try:
        with sf.SoundFile(path) as fh:
            duration = fh.frames / fh.samplerate
    except (sf.LibsndfileError, RuntimeError):
        duration = 0.0
    _wav_duration_cache[path] = (stat.st_mtime_ns, duration)
    return duration


def _scan_sessions(directory: Path) -> list[dict]:
    """Живые транскрипты и импортированные записи; новые сверху; битые строки пропускаются."""
    if not directory.exists():
        return []
    sessions: dict[str, dict] = {}
    for path in directory.glob("*_transcript.jsonl"):
        # Диаризация — не отдельная запись, а артефакт транскрипта сессии.
        if path.name.endswith("_diar_transcript.jsonl"):
            continue
        utterances = _read_transcript_cached(path)
        duration = max((float(u["end"]) for u in utterances if "end" in u), default=0.0)
        session_id = path.name[: -len("_transcript.jsonl")]
        sessions[session_id] = {
            "id": session_id,
            "utterances": len(utterances),
            "duration_s": round(duration, 1),
            "running": False,
            "imported": False,
            "summary": (directory / f"{session_id}_summary.md").exists(),
            "mergeable": (directory / f"{session_id}_mic.wav").exists()
            and (directory / f"{session_id}_monitor.wav").exists(),
            "diar": (directory / f"{session_id}_diar_transcript.jsonl").exists(),
        }
    # Импортированные записи без транскрипта: {id}_source.json + {id}_monitor.wav
    # — реплики появятся после расшифровки (кнопка «Расшифровать»).
    for path in directory.glob("*_source.json"):
        session_id = path.name[: -len("_source.json")]
        if session_id in sessions:
            continue
        wav = directory / f"{session_id}_monitor.wav"
        if not wav.exists():
            continue
        sessions[session_id] = {
            "id": session_id,
            "utterances": 0,
            "duration_s": round(_wav_duration(wav), 1),
            "running": False,
            "imported": True,
            "summary": (directory / f"{session_id}_summary.md").exists(),
            # У импорта нет mic-канала — в склейку живых записей не годится.
            "mergeable": False,
            "diar": (directory / f"{session_id}_diar_transcript.jsonl").exists(),
        }
    return sorted(sessions.values(), key=lambda s: s["id"], reverse=True)


def list_sessions(recordings_dir: str | Path) -> list[dict]:
    """Сохранённые записи; удалённые лежат в корзине (.trash)."""
    return _scan_sessions(Path(recordings_dir))


def list_trash(recordings_dir: str | Path) -> list[dict]:
    """Записи в корзине."""
    return _scan_sessions(Path(recordings_dir) / TRASH_DIR_NAME)


def session_files(directory: Path, session_id: str) -> list[Path]:
    """Все файлы сессии (транскрипт, WAV каналов) внутри каталога."""
    return sorted(directory.glob(f"{session_id}_*"))


class Hub:
    """Рассылка событий сессии подключённым WebSocket-клиентам.

    publish() вызывается из ASR-потока; доставка идёт через
    run_coroutine_threadsafe в очередь каждого клиента.
    """

    def __init__(self) -> None:
        self._queues: dict[WebSocket, asyncio.Queue] = {}
        self._loop: asyncio.AbstractEventLoop | None = None

    def attach_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop

    def register(self, ws: WebSocket) -> asyncio.Queue:
        queue: asyncio.Queue = asyncio.Queue(maxsize=1000)
        self._queues[ws] = queue
        return queue

    def unregister(self, ws: WebSocket) -> None:
        self._queues.pop(ws, None)

    def active(self) -> int:
        """Число подключённых клиентов."""
        return len(self._queues)

    def publish(self, event: dict) -> None:
        if self._loop is None or self._loop.is_closed():
            return
        for queue in list(self._queues.values()):
            asyncio.run_coroutine_threadsafe(queue.put(event), self._loop)


async def pump_events(ws: WebSocket, queue: asyncio.Queue) -> None:
    """Раздаёт события из очереди в WebSocket, пока соединение живо.

    Параллельно читает ASGI-канал сообщений: при остановке сервера uvicorn
    кладёт туда websocket.disconnect. Без этого читателя задача висела бы в
    queue.get() вечно (когда событий нет), и остановка сервера застревала бы
    на «Waiting for background tasks to complete».
    """

    async def sender() -> None:
        while True:
            event = await queue.get()
            await ws.send_json(event)

    async def receiver() -> None:
        try:
            while True:
                message = await ws.receive()
                if message["type"] == "websocket.disconnect":
                    return
        except WebSocketDisconnected:
            return

    sender_task = asyncio.create_task(sender(), name="ws-sender")
    receiver_task = asyncio.create_task(receiver(), name="ws-receiver")
    try:
        await asyncio.wait(
            {sender_task, receiver_task}, return_when=asyncio.FIRST_COMPLETED
        )
    finally:
        for task in (sender_task, receiver_task):
            task.cancel()
        await asyncio.gather(sender_task, receiver_task, return_exceptions=True)
    for task in (sender_task, receiver_task):
        if task.cancelled():
            continue
        exc = task.exception()
        # Отключение клиента — штатный путь выхода, не ошибка.
        if exc is not None and not isinstance(exc, (WebSocketDisconnect, WebSocketDisconnected)):
            raise exc


def create_app(
    session: MeetingSession | None = None,
    model_size: str = "large-v3",
    language: str = "ru",
    recordings_dir: str = "recordings",
    hub: Hub | None = None,
    ollama_url: str = DEFAULT_OLLAMA_URL,
    vault_dir: str | Path = DEFAULT_VAULT,
) -> FastAPI:
    hub = hub or Hub()
    if session is None:
        session = MeetingSession(
            transcriber=Transcriber(model_size=model_size, language=language),
            recordings_dir=recordings_dir,
        )
    # События пайплайна уходят в WebSocket-хаб независимо от того,
    # кто создал сессию (прод или тест).
    session.on_event = hub.publish

    app = FastAPI(title="Transcriber", version="0.1.0")
    app.state.session = session
    app.state.hub = hub
    app.state.ollama_url = ollama_url
    app.state.vault_dir = Path(vault_dir)
    # Задачи саммари: id записи → {status, source, error, output}.
    app.state.summary_jobs = {}
    app.state.diarize_jobs = {}
    # Задачи расшифровки (импорт и записи без транскрипта):
    # id записи → {status, error, output}.
    app.state.transcribe_jobs = {}
    # Задачи импорта: id → {status, progress, error, output, session_id}.
    app.state.import_jobs = {}
    # Управление отменой импорта: id → ImportControl (живёт, пока идёт импорт).
    app.state.import_controls = {}
    # Записи с починенными при старте заголовками.
    app.state.repaired_wavs: list[str] = []

    @app.on_event("startup")
    async def _startup() -> None:
        hub.attach_loop(asyncio.get_running_loop())
        # Записи, оборванные без остановки (заголовок «0.1 с» при полных данных).
        for name in repair_recordings(recordings_dir):
            app.state.repaired_wavs.append(name)

    @app.get("/", response_class=HTMLResponse)
    async def index() -> HTMLResponse:
        return HTMLResponse(INDEX_HTML.read_text(encoding="utf-8"))

    @app.get("/api/status")
    async def status() -> dict:
        return session.status()

    @app.post("/api/start")
    def start() -> dict:
        try:
            session.start()
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return session.status()

    @app.post("/api/stop")
    def stop() -> dict:
        result = session.stop()
        if not result:
            raise HTTPException(status_code=409, detail="Сессия не запущена")
        result["utterances"] = [
            {
                "seq": u.seq,
                "speaker": u.speaker,
                "text": u.text,
                "start": u.start,
                "end": u.end,
            }
            for u in session.transcript()
        ]
        return result

    @app.get("/api/transcript")
    async def transcript() -> dict:
        return {
            "utterances": [
                {
                    "seq": u.seq,
                    "speaker": u.speaker,
                    "text": u.text,
                    "start": u.start,
                    "end": u.end,
                }
                for u in session.transcript()
            ]
        }

    @app.get("/api/sessions")
    async def sessions() -> dict:
        items = list_sessions(recordings_dir)
        current = session.status()
        for item in items:
            item["running"] = current["running"] and item["id"] == current["session_id"]
        return {"sessions": items}

    @app.get("/api/sessions/{session_id}/transcript")
    async def session_transcript(session_id: str) -> dict:
        if not SESSION_ID_RE.fullmatch(session_id):
            raise HTTPException(status_code=404, detail="Запись не найдена")
        path = Path(recordings_dir) / f"{session_id}_transcript.jsonl"
        if not path.exists():
            raise HTTPException(status_code=404, detail="Запись не найдена")
        return {"session_id": session_id, "utterances": read_transcript(path)}

    @app.get("/api/trash")
    async def trash() -> dict:
        return {"sessions": list_trash(recordings_dir)}

    @app.delete("/api/sessions/{session_id}")
    def delete_session(session_id: str) -> dict:
        """Удаляет запись в корзину recordings/.trash (восстановимо)."""
        if not SESSION_ID_RE.fullmatch(session_id):
            raise HTTPException(status_code=404, detail="Запись не найдена")
        current = session.status()
        if current["running"] and session_id == current["session_id"]:
            raise HTTPException(status_code=409, detail="Нельзя удалить идущую запись")
        directory = Path(recordings_dir)
        paths = session_files(directory, session_id)
        if not paths:
            raise HTTPException(status_code=404, detail="Запись не найдена")
        trash = directory / TRASH_DIR_NAME
        targets = [trash / p.name for p in paths]
        if any(t.exists() for t in targets):
            raise HTTPException(status_code=409, detail="В корзине уже есть файлы с этим id")
        trash.mkdir(parents=True, exist_ok=True)
        trashed = []
        for path, target in zip(paths, targets):
            try:
                path.replace(target)
            except OSError as exc:
                raise HTTPException(
                    status_code=500, detail=f"Не удалось переместить {path.name}: {exc}"
                ) from exc
            trashed.append(path.name)
        # Удалили текущую (уже завершённую) сессию — чистим её реплики из памяти,
        # чтобы «живой лог» не показывал удалённую запись после обновления страницы.
        if not current["running"] and session_id == current["session_id"]:
            session.clear_transcript()
        return {"session_id": session_id, "trashed": trashed}

    @app.post("/api/sessions/{session_id}/restore")
    def restore_session(session_id: str) -> dict:
        if not SESSION_ID_RE.fullmatch(session_id):
            raise HTTPException(status_code=404, detail="Запись не найдена")
        directory = Path(recordings_dir)
        paths = session_files(directory / TRASH_DIR_NAME, session_id)
        if not paths:
            raise HTTPException(status_code=404, detail="В корзине нет такой записи")
        targets = [directory / p.name for p in paths]
        if any(t.exists() for t in targets):
            raise HTTPException(status_code=409, detail="Запись с таким id уже существует")
        restored = []
        for path, target in zip(paths, targets):
            try:
                path.replace(target)
            except OSError as exc:
                raise HTTPException(
                    status_code=500, detail=f"Не удалось восстановить {path.name}: {exc}"
                ) from exc
            restored.append(path.name)
        return {"session_id": session_id, "restored": restored}

    @app.post("/api/sessions/merge")
    async def merge_sessions_api(body: dict) -> dict:
        """Склеивает сессии одной встречи: аудио и транскрипты, оригиналы в корзину."""
        ids = body.get("ids")
        if not isinstance(ids, list) or len(ids) < 2:
            raise HTTPException(status_code=400, detail="Нужно минимум две записи")
        for session_id in ids:
            if not isinstance(session_id, str) or not SESSION_ID_RE.fullmatch(session_id):
                raise HTTPException(status_code=404, detail=f"Запись не найдена: {session_id}")
        current = session.status()
        if current["running"] and current["session_id"] in ids:
            raise HTTPException(status_code=409, detail="Нельзя склеивать идущую запись")
        try:
            merged = merge_sessions(Path(recordings_dir), *ids)
        except (ValueError, FileNotFoundError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        hub.publish({"type": "merge_done", "session_id": merged})
        return {"session_id": merged}

    @app.delete("/api/trash")
    def clear_trash() -> dict:
        """Очищает корзину безвозвратно (каталоги внутри не трогает)."""
        trash = Path(recordings_dir) / TRASH_DIR_NAME
        removed: list[str] = []
        if trash.exists():
            for path in sorted(trash.iterdir()):
                if not path.is_file():
                    continue
                try:
                    path.unlink()
                except OSError as exc:
                    raise HTTPException(
                        status_code=500, detail=f"Не удалось удалить {path.name}: {exc}"
                    ) from exc
                removed.append(path.name)
        return {"removed": removed}

    @app.post("/api/sessions/{session_id}/transcribe")
    def start_transcribe(session_id: str) -> dict:
        """Запускает фоновую офлайн-расшифровку записи (импорт без транскрипта)."""
        if not SESSION_ID_RE.fullmatch(session_id):
            raise HTTPException(status_code=404, detail="Запись не найдена")
        directory = Path(recordings_dir)
        if not (directory / f"{session_id}_monitor.wav").exists():
            raise HTTPException(status_code=404, detail="Запись не найдена")
        if (directory / f"{session_id}_transcript.jsonl").exists():
            raise HTTPException(status_code=409, detail="Транскрипт уже есть")
        current = session.status()
        if current["running"] and session_id == current["session_id"]:
            raise HTTPException(status_code=409, detail="Нельзя расшифровывать идущую запись")
        jobs: dict = app.state.transcribe_jobs
        job = jobs.get(session_id)
        if job and job["status"] == "running":
            raise HTTPException(status_code=409, detail="Расшифровка уже идёт")

        job = {"status": "running", "error": None, "output": None}
        jobs[session_id] = job
        model_size = session.transcriber.model_size
        language = session.transcriber.language

        def progress(message: str) -> None:
            hub.publish(
                {"type": "transcribe_progress", "session_id": session_id, "message": message}
            )

        def run() -> None:
            try:
                out_path = transcribe_session(
                    directory,
                    session_id,
                    model_size=model_size,
                    language=language,
                    progress=progress,
                )
                job["output"] = out_path.name
                job["status"] = "done"
                hub.publish({"type": "transcribe_done", "session_id": session_id})
            except (FileNotFoundError, OSError, RuntimeError) as exc:
                job["status"] = "error"
                job["error"] = str(exc)
                hub.publish(
                    {"type": "transcribe_error", "session_id": session_id, "message": str(exc)}
                )

        threading.Thread(target=run, name=f"transcribe-{session_id}", daemon=True).start()
        return {"session_id": session_id, "status": "running"}

    @app.get("/api/sessions/{session_id}/transcribe")
    def transcribe_job_status(session_id: str) -> dict:
        job = app.state.transcribe_jobs.get(session_id)
        if not job:
            raise HTTPException(status_code=404, detail="Расшифровка не запускалась")
        return {"session_id": session_id, **job}

    @app.post("/api/sessions/{session_id}/summarize")
    def start_summary(session_id: str) -> dict:
        """Запускает фоновое саммари записи через локальную Ollama."""
        if not SESSION_ID_RE.fullmatch(session_id):
            raise HTTPException(status_code=404, detail="Запись не найдена")
        directory = Path(recordings_dir)
        # Источник реплик: диаризация, иначе транскрипт сессии; для текущей
        # сессии, у которой файла ещё нет, — реплики из памяти.
        utterances: list[dict] = []
        source = "memory"
        try:
            utterances, source = load_transcript_for_summary(directory, session_id)
        except FileNotFoundError:
            current = session.status()
            if current["running"] or session_id == current["session_id"]:
                utterances = [asdict(u) for u in session.transcript()]
                source = "memory"
        if not utterances:
            raise HTTPException(status_code=404, detail="Транскрипт не найден")
        jobs: dict = app.state.summary_jobs
        job = jobs.get(session_id)
        if job and job["status"] == "running":
            raise HTTPException(status_code=409, detail="Саммари уже готовится")

        job = {"status": "running", "source": source, "error": None, "output": None}
        jobs[session_id] = job

        def run() -> None:
            try:
                with Summarizer(base_url=ollama_url) as summarizer:
                    out_path = summarize_session(
                        directory,
                        session_id,
                        utterances=utterances,
                        source=source,
                        summarizer=summarizer,
                    )
                job["output"] = out_path.name
                job["status"] = "done"
                hub.publish({"type": "summary_done", "session_id": session_id})
                _ollama_unload()
            except (SummaryError, OSError) as exc:
                job["status"] = "error"
                job["error"] = str(exc)
                hub.publish(
                    {"type": "summary_error", "session_id": session_id, "message": str(exc)}
                )

        threading.Thread(target=run, name=f"summary-{session_id}", daemon=True).start()
        return {"session_id": session_id, "status": "running", "source": source}

    @app.post("/api/sessions/{session_id}/diarize")
    def start_diarize(session_id: str) -> dict:
        """Запускает фоновую локальную диаризацию (pyannote из зависимостей проекта)."""
        if not SESSION_ID_RE.fullmatch(session_id):
            raise HTTPException(status_code=404, detail="Запись не найдена")
        directory = Path(recordings_dir)
        if not (directory / f"{session_id}_monitor.wav").exists():
            raise HTTPException(status_code=404, detail="Нет монитора у записи")
        if not (directory / f"{session_id}_transcript.jsonl").exists():
            raise HTTPException(status_code=404, detail="Нет живого транскрипта")
        current = session.status()
        if current["running"] and session_id == current["session_id"]:
            raise HTTPException(status_code=409, detail="Нельзя диаризовать идущую запись")
        jobs: dict = app.state.diarize_jobs
        job = jobs.get(session_id)
        if job and job["status"] == "running":
            raise HTTPException(status_code=409, detail="Диаризация уже идёт")

        job = {"status": "running", "error": None, "output": None}
        jobs[session_id] = job

        def run() -> None:
            try:
                _ollama_unload()
                out_path = diarize_session(
                    directory,
                    session_id,
                    progress=lambda msg: hub.publish(
                        {"type": "diarize_progress", "session_id": session_id, "message": msg}
                    ),
                )
                job["output"] = out_path.name
                job["status"] = "done"
                hub.publish({"type": "diarize_done", "session_id": session_id})
            except Exception as exc:  # noqa: BLE001 — статус ошибки читается из job
                job["status"] = "error"
                job["error"] = str(exc)
                hub.publish(
                    {"type": "diarize_error", "session_id": session_id, "message": str(exc)}
                )

        threading.Thread(target=run, name=f"diarize-{session_id}", daemon=True).start()
        return {"session_id": session_id, "status": "running"}

    def _ollama_unload() -> None:
        """Просит Ollama выгрузить LLM: VRAM нужна Whisper/pyannote.

        Вызывается перед диаризацией и после саммари; без этого Qwen3 (5 ГиБ)
        + pyannote (1.6 ГиБ) не умещаются на 8-гигабайтной карте.
        """
        try:
            httpx.post(
                f"{app.state.ollama_url}/api/chat",
                json={"model": DEFAULT_OLLAMA_MODEL, "keep_alive": 0, "messages": []},
                timeout=10,
            )
        except httpx.HTTPError:
            pass  # без Ollama диаризация всё равно возможна

    @app.get("/api/sessions/{session_id}/speakers")
    def get_speakers(session_id: str) -> dict:
        if not SESSION_ID_RE.fullmatch(session_id):
            raise HTTPException(status_code=404, detail="Запись не найдена")
        path = Path(recordings_dir) / f"{session_id}_speakers.json"
        data: dict = {}
        if path.exists():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                data = {}
        return {"session_id": session_id, "speakers": data if isinstance(data, dict) else {}}

    @app.post("/api/sessions/{session_id}/speakers")
    def set_speakers(session_id: str, body: dict) -> dict:
        """Сохраняет переименование спикеров: {source: {SPEAKER_NN: имя}}."""
        if not SESSION_ID_RE.fullmatch(session_id):
            raise HTTPException(status_code=404, detail="Запись не найдена")
        source = str(body.get("source", "")).strip()
        if source not in ("diar",):
            raise HTTPException(status_code=400, detail="Источник должен быть diar")
        mapping = body.get("map")
        if not isinstance(mapping, dict) or not all(
            isinstance(k, str) and isinstance(v, str) for k, v in mapping.items()
        ):
            raise HTTPException(status_code=400, detail="map должен быть строковым словарём")
        path = Path(recordings_dir) / f"{session_id}_speakers.json"
        data: dict = {}
        if path.exists():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                data = {}
        if not isinstance(data, dict):
            data = {}
        clean = {k: v.strip() for k, v in mapping.items() if v.strip()}
        if clean:
            data[source] = {**(data.get(source) or {}), **clean}
        else:
            data.pop(source, None)
        path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
        return {"session_id": session_id, "speakers": data}

    @app.get("/api/sessions/{session_id}/diar-transcript")
    def get_diar_transcript(session_id: str) -> dict:
        if not SESSION_ID_RE.fullmatch(session_id):
            raise HTTPException(status_code=404, detail="Запись не найдена")
        path = Path(recordings_dir) / f"{session_id}_diar_transcript.jsonl"
        if not path.exists():
            raise HTTPException(status_code=404, detail="Диаризация ещё не готова")
        return {"session_id": session_id, "utterances": read_transcript(path)}

    @app.get("/api/sessions/{session_id}/summary")
    def get_summary(session_id: str) -> dict:
        if not SESSION_ID_RE.fullmatch(session_id):
            raise HTTPException(status_code=404, detail="Запись не найдена")
        job = app.state.summary_jobs.get(session_id)
        path = Path(recordings_dir) / f"{session_id}_summary.md"
        content = path.read_text(encoding="utf-8") if path.exists() else None
        if job is None and content is None:
            raise HTTPException(status_code=404, detail="Саммари не запускалось")
        return {
            "session_id": session_id,
            "status": job["status"] if job else "done",
            "source": job.get("source") if job else None,
            "error": job.get("error") if job else None,
            "content": content,
        }

    @app.post("/api/sessions/{session_id}/note")
    def create_note(session_id: str) -> dict:
        """Пишет заметку встречи в vault Obsidian (синхронно, файл маленький)."""
        if not SESSION_ID_RE.fullmatch(session_id):
            raise HTTPException(status_code=404, detail="Запись не найдена")
        directory = Path(recordings_dir)
        has_transcript = (directory / f"{session_id}_transcript.jsonl").exists()
        if not has_transcript:
            raise HTTPException(status_code=404, detail="Транскрипт не найден")
        try:
            path = write_note(directory, session_id, vault_dir=app.state.vault_dir)
        except OSError as exc:
            raise HTTPException(
                status_code=500, detail=f"Не удалось записать заметку: {exc}"
            ) from exc
        return {"session_id": session_id, "path": str(path)}

    @app.post("/api/import")
    def start_import(body: dict) -> dict:
        """Импорт внешней записи в фоновом потоке: конвертация → расшифровка → диаризация → саммари → заметка."""
        path = str(body.get("path", "")).strip()
        if not path:
            raise HTTPException(status_code=400, detail="Укажите путь к записи")
        source = Path(path)
        if not source.exists():
            raise HTTPException(status_code=404, detail=f"Путь не найден: {path}")

        job_id = uuid.uuid4().hex[:8]
        control = ImportControl()
        job = {
            "status": "running",
            "path": path,
            "progress": [],
            "error": None,
            "session_id": None,
        }
        jobs: dict = app.state.import_jobs
        jobs[job_id] = job
        controls: dict = app.state.import_controls
        controls[job_id] = control

        def progress(message: str) -> None:
            job["progress"].append(message)
            hub.publish(
                {"type": "import_progress", "job_id": job_id, "message": message}
            )

        def run() -> None:
            try:
                session_id = import_and_process(
                    path,
                    recordings_dir,
                    ollama_url=app.state.ollama_url,
                    vault_dir=app.state.vault_dir,
                    model_size=session.transcriber.model_size,
                    language=session.transcriber.language,
                    progress=progress,
                    control=control,
                )
                job["session_id"] = session_id
                job["status"] = "done"
                hub.publish(
                    {"type": "import_done", "job_id": job_id, "session_id": session_id}
                )
            except ImportCancelled:
                job["status"] = "cancelled"
                hub.publish({"type": "import_cancelled", "job_id": job_id})
            except (MediaImportError, FileNotFoundError, OSError, RuntimeError) as exc:
                if control.cancelled:
                    # Сброс соединений abort() выглядит сетевой ошибкой этапа.
                    job["status"] = "cancelled"
                    hub.publish({"type": "import_cancelled", "job_id": job_id})
                else:
                    job["status"] = "error"
                    job["error"] = str(exc)
                    hub.publish(
                        {"type": "import_error", "job_id": job_id, "message": str(exc)}
                    )
            finally:
                controls.pop(job_id, None)

        threading.Thread(target=run, name=f"import-{job_id}", daemon=True).start()
        return {"job_id": job_id, "status": "running"}

    @app.get("/api/import/{job_id}")
    def import_job_status(job_id: str) -> dict:
        job = app.state.import_jobs.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Импорт не запускался")
        return {"job_id": job_id, **job}

    @app.post("/api/import/{job_id}/cancel")
    def cancel_import(job_id: str) -> dict:
        """Отмена импорта: остановка этапов и удаление созданных файлов сессии."""
        control = app.state.import_controls.get(job_id)
        if control is None:
            job = app.state.import_jobs.get(job_id)
            if job is None:
                raise HTTPException(status_code=404, detail="Импорт не запускался")
            # Импорт уже завершился — отменять нечего.
            return {"job_id": job_id, "status": job["status"], "cancel_requested": False}
        control.abort()
        job = app.state.import_jobs.get(job_id)
        if job and job["status"] == "running":
            job["status"] = "cancelling"  # до перехода потока в cancelled
        return {"job_id": job_id, "status": job["status"] if job else "running",
                "cancel_requested": True}

    @app.get("/api/terms")
    def get_terms() -> dict:
        return {
            "terms": load_term_entries(recordings_dir),
            "path": str(terms_path(recordings_dir)),
        }

    @app.put("/api/terms")
    def update_terms(body: dict) -> dict:
        """Пишет словарь в recordings/terms.json; применяется к следующему саммари."""
        raw = body.get("terms")
        if isinstance(raw, dict):
            # Старый формат без примечаний: {"услышанное": "правильное"}.
            raw = [{"wrong": k, "right": v} for k, v in raw.items()]
        if not isinstance(raw, list):
            raise HTTPException(status_code=400, detail="Словарь должен быть списком записей")
        cleaned: list[dict] = []
        seen: set[str] = set()
        for item in raw:
            if not isinstance(item, dict):
                raise HTTPException(status_code=400, detail="Запись словаря — объект")
            wrong = str(item.get("wrong", "")).strip()
            right = str(item.get("right", "")).strip()
            note = str(item.get("note", "")).strip()
            if not wrong or not right:
                raise HTTPException(status_code=400, detail="Пустые слова в словаре")
            if wrong.lower() == right.lower() and not note:
                raise HTTPException(
                    status_code=400,
                    detail=f"«{wrong}» совпадает с заменой; добавьте примечание, "
                    "если это глоссарий без замены",
                )
            if wrong.lower() in seen:
                raise HTTPException(
                    status_code=400, detail=f"Повторная запись «{wrong}»"
                )
            seen.add(wrong.lower())
            entry: dict = {"wrong": wrong, "right": right}
            if note:
                entry["note"] = note
            cleaned.append(entry)
        path = terms_path(recordings_dir)
        try:
            path.write_text(
                json.dumps(cleaned, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
        except OSError as exc:
            raise HTTPException(
                status_code=500, detail=f"Не удалось записать словарь: {exc}"
            ) from exc
        return {"terms": cleaned, "path": str(path)}

    @app.get("/api/settings")
    async def get_settings() -> dict:
        return {
            "model": session.transcriber.model_size,
            "language": session.transcriber.language,
            "vault_dir": str(app.state.vault_dir),
            "recordings_dir": str(recordings_dir),
        }

    @app.post("/api/settings")
    async def update_settings(body: dict) -> dict:
        """Язык и пути применяются сразу; модель — только между записями."""
        if "language" in body:
            session.transcriber.language = str(body["language"]).strip() or "ru"
        if "vault_dir" in body:
            vault = Path(str(body["vault_dir"]).strip())
            if not str(vault):
                raise HTTPException(status_code=400, detail="Пустой путь vault")
            app.state.vault_dir = vault
        if "model" in body:
            model = str(body["model"]).strip()
            if model != session.transcriber.model_size:
                if session.status()["running"]:
                    raise HTTPException(
                        status_code=409, detail="Модель меняется после остановки записи"
                    )
                session.transcriber = Transcriber(
                    model_size=model, language=session.transcriber.language
                )
        return await get_settings()

    @app.websocket("/ws")
    async def websocket_endpoint(ws: WebSocket) -> None:
        queue = hub.register(ws)
        await ws.accept()
        try:
            await pump_events(ws, queue)
        finally:
            hub.unregister(ws)

    return app
