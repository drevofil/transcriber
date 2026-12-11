"""Живая транскрибация в терминале: захват → VAD → ASR (GPU).

Запуск: uv run python scripts/smoke_live.py [--model large-v3] [--lang ru]
Останов: Ctrl+C. Транскрипт и WAV-записи каналов остаются в recordings/.
"""

from __future__ import annotations

import argparse
import sys
import time

from transcriber.asr import Transcriber
from transcriber.pipeline import MeetingSession


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="large-v3")
    parser.add_argument("--lang", default="ru")
    parser.add_argument("--dir", default="recordings")
    parser.add_argument("--duration", type=float, default=0.0,
                        help="Автостоп через N секунд (0 — до Ctrl+C)")
    args = parser.parse_args()

    transcriber = Transcriber(model_size=args.model, language=args.lang)

    def on_event(event: dict) -> None:
        kind = event.get("type")
        if kind == "utterance":
            print(f"[{event['start']:7.2f}] {event['speaker']:11s} {event['text']}")
        elif kind == "error":
            print(f"ОШИБКА [{event.get('channel')}]: {event['message']}", file=sys.stderr)
        elif kind == "started":
            print(f"Запись начата (сессия {event['session_id']}). Ctrl+C — остановить.")
        elif kind == "stopped":
            print("Запись остановлена.")

    session = MeetingSession(
        transcriber=transcriber, recordings_dir=args.dir, on_event=on_event
    )
    session.start()
    try:
        if args.duration > 0:
            time.sleep(args.duration)
        else:
            while True:
                time.sleep(0.5)
    except KeyboardInterrupt:
        pass
    finally:
        result = session.stop()
        if result:
            print("Транскрипт:", result["transcript_path"])
            print("WAV:", result["wav_paths"])
            print(f"Реплик распознано: {len(session.transcript())}")


if __name__ == "__main__":
    main()
