"""Smoke-тест захвата: пишет по несколько секунд с микрофона и монитора
системного звука, сохраняет WAV в /tmp/opencode и печатает уровень сигнала.

Мониторный канал проверяйте с реальным звуком: включите любое видео/музыку
на ноутбуке перед запуском (или запустите тон: см. scripts/smoke_tone.py).

Запуск: uv run python scripts/smoke_capture.py [--seconds 3]
"""

from __future__ import annotations

import argparse
import time
import wave
from pathlib import Path

import numpy as np

from transcriber.capture import (
    AudioKeeper,
    ChannelRecorder,
    detect_recording_targets,
    detect_sources,
)

OUT_DIR = Path("/tmp/opencode")


def rms_of(path: Path) -> float:
    with wave.open(str(path)) as wav:
        data = wav.readframes(wav.getnframes())
    if not data:
        return 0.0
    samples = np.frombuffer(data, dtype=np.int16).astype(np.float64)
    return float(np.sqrt(np.mean(samples**2)))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seconds", type=float, default=3.0)
    args = parser.parse_args()

    names = detect_sources()
    targets = detect_recording_targets()
    print(f"Микрофон: {names.mic} (serial {targets.mic})")
    print(f"Монитор : {names.monitor} (serial {targets.monitor})")

    keeper = AudioKeeper()
    keeper.start()
    try:
        for name, target in (("mic", targets.mic), ("monitor", targets.monitor)):
            path = OUT_DIR / f"smoke_{name}.wav"
            print(f"\n>>> Идёт запись {name} ({args.seconds} с): "
                  f"{'говорите' if name == 'mic' else 'включите звук в системе'}…")
            rec = ChannelRecorder(target, path)
            rec.start()
            time.sleep(args.seconds)
            rec.stop()
            level = rms_of(path)
            verdict = "тишина" if level < 50 else "есть сигнал"
            print(f"{name:8s}: {path}  RMS={level:.0f} ({verdict})")
    finally:
        keeper.stop()
    print("Файлы в /tmp/opencode/smoke_*.wav можно послушать или открыть в Audacity.")


if __name__ == "__main__":
    main()
