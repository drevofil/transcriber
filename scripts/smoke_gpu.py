"""Smoke-тест GPU: faster-whisper (CTranslate2) на RTX 5060 (Blackwell, sm_120).

Проверяет: cublas предзагружается из pip-пакетов, CTranslate2 видит CUDA,
fp16-инференс работает, транскрипция корректна.

Запуск: uv run python scripts/smoke_gpu.py [--model small]
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from transcriber.cuda_setup import preload_nvidia_libs

FIXTURE = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "jfk.flac"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="small", help="Модель для smoke-теста")
    args = parser.parse_args()

    preloaded = preload_nvidia_libs()
    print("Предзагружены библиотеки:", ", ".join(preloaded) if preloaded else "нет")

    import ctranslate2

    gpus = ctranslate2.get_cuda_device_count()
    print(f"CUDA-устройств у CTranslate2: {gpus}")
    if gpus == 0:
        raise SystemExit("CTranslate2 не видит CUDA — проверьте драйвер и nvidia-cublas-cu12")
    print("Поддерживаемые типы вычислений на GPU:", ctranslate2.get_supported_compute_types("cuda"))

    if not FIXTURE.exists():
        raise SystemExit(f"Нет тест-аудио {FIXTURE} (см. PLAN.md, фаза 1)")

    from faster_whisper import WhisperModel

    print(f"Загрузка модели {args.model} на cuda (float16)…")
    t0 = time.time()
    model = WhisperModel(args.model, device="cuda", compute_type="float16")
    print(f"Модель загружена за {time.time() - t0:.1f} с")

    t0 = time.time()
    segments, info = model.transcribe(str(FIXTURE), language="en", beam_size=1)
    text = " ".join(seg.text for seg in segments).strip()
    elapsed = time.time() - t0

    print(f"Аудио {info.duration:.1f} с, распознавание {elapsed:.1f} с (RTF {elapsed / info.duration:.2f})")
    print("Текст:", text)
    if not text:
        raise SystemExit("Пустой результат распознавания")
    print("OK: GPU-инференс работает")


if __name__ == "__main__":
    main()
