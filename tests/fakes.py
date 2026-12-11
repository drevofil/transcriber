"""Общие фейки для тестов пайплайна и сервера: без устройств, GPU и сети."""

import threading
import time
from pathlib import Path
from typing import ClassVar

import numpy as np

from transcriber.asr import TextSegment
from transcriber.capture import SAMPLE_RATE
from transcriber.vad import SpeechSegment


def wait_until(predicate, timeout: float = 10.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if predicate():
            return True
        time.sleep(0.05)
    return False


class FakeRecorder:
    """Имитация ChannelRecorder: отдаёт блоки тишины и живёт до stop()."""

    instances: ClassVar[list["FakeRecorder"]] = []

    def __init__(self, source, out_path, rate=SAMPLE_RATE, on_chunk=None, cmd_builder=None, on_error=None):
        self.source = source
        self.out_path = Path(out_path)
        self.rate = rate
        self.on_chunk = on_chunk
        self.on_error = on_error
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        FakeRecorder.instances.append(self)

    def start(self):
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        self.out_path.write_bytes(b"fake")
        zero = np.zeros(1600, dtype=np.int16)

        def loop():
            for _ in range(60):
                if self._stop.is_set():
                    return
                if self.on_chunk is not None:
                    self.on_chunk(zero)
                time.sleep(0.01)

        self._thread = threading.Thread(target=loop, daemon=True)
        self._thread.start()

    def stop(self) -> Path:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2)
        return self.out_path


class FakeKeeper:
    """Заглушка AudioKeeper: ничего не проигрывает."""

    def __init__(self) -> None:
        self.started = False
        self.stopped = False

    def start(self) -> None:
        self.started = True

    def stop(self) -> None:
        self.stopped = True


class FakeSegmenter:
    """Первые total вызовов feed() выдают по одной реплике."""

    def __init__(self, total: int = 3) -> None:
        self.total = total
        self.fed = 0

    def feed(self, block: np.ndarray) -> list[SpeechSegment]:
        self.fed += 1
        if self.fed > self.total:
            return []
        n = self.fed
        return [
            SpeechSegment(audio=np.zeros(1600, dtype=np.float32), start=(n - 1) * 0.1, end=n * 0.1)
        ]

    def flush(self) -> SpeechSegment | None:
        return None


class FakeTranscriber:
    model_size = "large-v3"
    language = "ru"

    def __init__(self) -> None:
        self.calls: list[dict] = []

    def transcribe(self, audio, prompt=None) -> list[TextSegment]:
        self.calls.append({"prompt": prompt})
        n = len(self.calls)
        return [TextSegment(text=f"реплика-{n}", start=0.0, end=0.1)]

    def unload(self) -> None:
        self.unload_calls = getattr(self, "unload_calls", 0) + 1
