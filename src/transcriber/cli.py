"""Точка входа transcriber.

uv run transcriber serve [--host 127.0.0.1] [--port 8765]
"""

from __future__ import annotations

import argparse

import uvicorn

from .diarize import diarize_session
from .importer import import_and_process
from .merge import merge_sessions
from .notes import DEFAULT_VAULT, write_note
from .server import create_app
from .summary import DEFAULT_BASE_URL as DEFAULT_OLLAMA_URL
from .summary import summarize_session
from .transcribe import transcribe_session


def main() -> None:
    parser = argparse.ArgumentParser(prog="transcriber", description="Локальный транскрибатор встреч")
    sub = parser.add_subparsers(dest="cmd", required=True)

    serve = sub.add_parser("serve", help="запустить веб-сервер")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8765)
    serve.add_argument("--model", default="large-v3", help="модель Whisper (large-v3 | large-v3-turbo)")
    serve.add_argument("--lang", default="ru", help="основной язык встреч")
    serve.add_argument("--dir", default="recordings", help="каталог записей и транскриптов")
    serve.add_argument(
        "--vault", default=str(DEFAULT_VAULT), help="каталог vault Obsidian для заметок"
    )
    serve.add_argument("--reload", action="store_true", help="автоперезапуск (разработка)")

    transcribe_cmd = sub.add_parser(
        "transcribe", help="офлайн-расшифровка записи (для импорта и записей без транскрипта)"
    )
    transcribe_cmd.add_argument("session_id", help="id записи из каталога записей")
    transcribe_cmd.add_argument("--dir", default="recordings", help="каталог записей")
    transcribe_cmd.add_argument("--model", default="large-v3", help="модель Whisper")

    diar_cmd = sub.add_parser("diarize", help="локальная диаризация записи (pyannote)")
    diar_cmd.add_argument("session_id", help="id записи из каталога записей")
    diar_cmd.add_argument("--dir", default="recordings", help="каталог записей")

    summary_cmd = sub.add_parser("summary", help="саммари записи через локальную Ollama")
    summary_cmd.add_argument("session_id", help="id записи из каталога записей")
    summary_cmd.add_argument("--dir", default="recordings", help="каталог записей")
    summary_cmd.add_argument(
        "--ollama-url", default=DEFAULT_OLLAMA_URL, help="адрес локальной Ollama"
    )

    import_cmd = sub.add_parser(
        "import",
        help="импорт внешней записи (файл или каталог частей): конвертация, расшифровка, диаризация, саммари, заметка",
    )
    import_cmd.add_argument("path", help="файл записи или каталог с частями")
    import_cmd.add_argument("--dir", default="recordings", help="каталог записей")
    import_cmd.add_argument("--model", default="large-v3", help="модель Whisper")
    import_cmd.add_argument(
        "--ollama-url", default=DEFAULT_OLLAMA_URL, help="адрес локальной Ollama"
    )
    import_cmd.add_argument(
        "--vault", default=str(DEFAULT_VAULT), help="каталог vault Obsidian"
    )

    note_cmd = sub.add_parser("note", help="заметка встречи в vault Obsidian")
    note_cmd.add_argument("session_id", help="id записи из каталога записей")
    note_cmd.add_argument("--dir", default="recordings", help="каталог записей")
    note_cmd.add_argument(
        "--vault", default=str(DEFAULT_VAULT), help="каталог vault Obsidian"
    )

    merge_cmd = sub.add_parser(
        "merge", help="склеить сессии одной встречи (например, после смены устройства)"
    )
    merge_cmd.add_argument("session_ids", nargs="+", help="id сессий в порядке встречи")
    merge_cmd.add_argument("--dir", default="recordings", help="каталог записей")

    args = parser.parse_args()
    if args.cmd == "serve":
        app = create_app(
            model_size=args.model,
            language=args.lang,
            recordings_dir=args.dir,
            vault_dir=args.vault,
        )
        uvicorn.run(
            app,
            host=args.host,
            port=args.port,
            log_level="info",
            reload=args.reload,
        )
    elif args.cmd == "transcribe":
        try:
            out = transcribe_session(
                args.dir,
                args.session_id,
                model_size=args.model,
                progress=lambda msg: print(msg, flush=True),
            )
        except Exception as exc:  # noqa: BLE001 — понятная ошибка вместо трейсбека
            parser.exit(1, f"Ошибка расшифровки: {exc}\n")
        print(f"Готово: {out}")
    elif args.cmd == "diarize":
        try:
            out = diarize_session(
                args.dir,
                args.session_id,
                progress=lambda msg: print(msg, flush=True),
            )
        except Exception as exc:  # noqa: BLE001 — понятная ошибка вместо трейсбека
            parser.exit(1, f"Ошибка диаризации: {exc}\n")
        print(f"Готово: {out}")
    elif args.cmd == "summary":
        try:
            out = summarize_session(
                args.dir,
                args.session_id,
                progress=lambda msg: print(msg, flush=True),
            )
        except Exception as exc:  # noqa: BLE001 — понятная ошибка вместо трейсбека
            parser.exit(1, f"Ошибка саммари: {exc}\n")
        print(out.read_text(encoding="utf-8"))
    elif args.cmd == "import":
        _run_import(args, parser)
    elif args.cmd == "merge":
        try:
            session_id = merge_sessions(
                args.dir, *args.session_ids, progress=lambda msg: print(msg, flush=True)
            )
        except Exception as exc:  # noqa: BLE001 — понятная ошибка вместо трейсбека
            parser.exit(1, f"Ошибка склейки: {exc}\n")
        print(f"Готово: сессия {session_id}")
    elif args.cmd == "note":
        try:
            out = write_note(args.dir, args.session_id, vault_dir=args.vault)
        except Exception as exc:  # noqa: BLE001 — понятная ошибка вместо трейсбека
            parser.exit(1, f"Ошибка заметки: {exc}\n")
        print(f"Заметка: {out}")


def _run_import(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    """Импорт встречи: конвертация → расшифровка → диаризация → саммари → заметка."""
    try:
        session_id = import_and_process(
            args.path,
            args.dir,
            ollama_url=args.ollama_url,
            vault_dir=args.vault,
            model_size=args.model,
            progress=lambda msg: print(msg, flush=True),
        )
    except Exception as exc:  # noqa: BLE001 — понятная ошибка вместо трейсбека
        parser.exit(1, f"Ошибка импорта: {exc}\n")
    print(f"Готово: запись {session_id}")
