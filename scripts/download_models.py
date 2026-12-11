"""Скачивание моделей Whisper (CTranslate2) в кэш Hugging Face.

Запуск: uv run python scripts/download_models.py large-v3 [large-v3-turbo]
"""

from __future__ import annotations

import argparse

MODELS = {
    "large-v3": "Systran/faster-whisper-large-v3",
    "large-v3-turbo": "Systran/faster-whisper-large-v3-turbo",
    "small": "Systran/faster-whisper-small",
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("models", nargs="+", choices=sorted(MODELS))
    args = parser.parse_args()

    from huggingface_hub import snapshot_download

    for name in args.models:
        print(f"Скачивание {name} ({MODELS[name]})…")
        path = snapshot_download(MODELS[name])
        print(f"OK: {name} -> {path}")


if __name__ == "__main__":
    main()
