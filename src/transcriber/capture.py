"""Захват аудио из PipeWire: микрофон и монитор системного звука.

Особенности этой системы (проверено на PipeWire 1.0.5, Mint 22.3):
- pw-record с pulse-именем монитора молча падает на источник по умолчанию,
  потому что имя монитора существует только в pulse-слое. Поэтому цель записи —
  числовой object.serial узла из pw-dump: микрофона (Audio/Source) и выхода
  (Audio/Sink): захват от узла выхода читает его порты monitor_FL/FR.
- Выход засыпает (SUSPENDED), когда в него ничего не играет, и монитор замолкает.
  AudioKeeper держит тишину в stdin pw-play, не давая выходу уснуть.
- parecord в этой системе не пишет в stdout (буферизация) — не используется.

Формат: моно, 16 кГц, s16 — тот, что ожидает Whisper.
"""

from __future__ import annotations

import json
import queue
import shutil
import subprocess
import threading
import wave
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SAMPLE_RATE = 16000
BLOCK_SAMPLES = 1600  # 100 мс при 16 кГц

ChunkCallback = Callable[[np.ndarray], None]


@dataclass(frozen=True)
class AudioSources:
    """Pulse-имена источников — для отображения пользователю и диагностики."""

    mic: str
    monitor: str

    def validated(self) -> AudioSources:
        available = set(list_sources())
        missing = [name for name in (self.mic, self.monitor) if name not in available]
        if missing:
            raise RuntimeError(
                "Источники не найдены: " + ", ".join(missing)
                + ". Доступны: " + ", ".join(sorted(available))
            )
        return self


@dataclass(frozen=True)
class RecordingTargets:
    """Числовые object.serial узлов PipeWire для pw-record."""

    mic: str
    monitor: str


def _run_pactl(args: list[str]) -> str:
    proc = subprocess.run(
        ["pactl", *args], check=False, capture_output=True, text=True, timeout=10
    )
    if proc.returncode != 0:
        raise RuntimeError(f"pactl {' '.join(args)}: {proc.stderr.strip()}")
    return proc.stdout.strip()


def _run_pwdump() -> str:
    proc = subprocess.run(
        ["pw-dump"], check=False, capture_output=True, text=True, timeout=10
    )
    if proc.returncode != 0:
        raise RuntimeError(f"pw-dump: {proc.stderr.strip()}")
    return proc.stdout


def list_sources() -> list[str]:
    """Все аудиоисточники pulse-слоя (микрофоны, мониторы выходов)."""
    out = _run_pactl(["list", "short", "sources"])
    return [line.split("\t")[1] for line in out.splitlines() if line]


def detect_sources() -> AudioSources:
    """Микрофон по умолчанию и монитор выхода по умолчанию (pulse-имена)."""
    sink = _run_pactl(["get-default-sink"])
    mic = _run_pactl(["get-default-source"])
    sources = list_sources()
    monitor = f"{sink}.monitor"
    if monitor not in sources:
        candidates = [name for name in sources if name.endswith(".monitor")]
        if not candidates:
            raise RuntimeError("Монитор-источник системного звука не найден")
        monitor = candidates[0]
    return AudioSources(mic=mic, monitor=monitor)


def parse_pw_serials(dump_json: str) -> dict[str, str]:
    """Из вывода pw-dump: соответствие node.name → object.serial для узлов ALSA."""
    serials: dict[str, str] = {}
    for obj in json.loads(dump_json):
        if obj.get("type") != "PipeWire:Interface:Node":
            continue
        props = obj.get("info", {}).get("props") or {}
        name = props.get("node.name", "")
        if name.startswith(("alsa_input", "alsa_output")):
            serials[name] = str(props["object.serial"])
    return serials


def detect_recording_targets(dump_json: str | None = None) -> RecordingTargets:
    """Serials узлов: микрофона и выхода по умолчанию.

    Выход выбирается по умолчанию pactl (туда играют встречи), а не «первый
    попавшийся»: в системе может быть несколько выходов (аналог, HDMI).
    """
    try:
        serials = parse_pw_serials(dump_json if dump_json is not None else _run_pwdump())
        sink_name = _run_pactl(["get-default-sink"])
        mic_name = _run_pactl(["get-default-source"])
    except FileNotFoundError as exc:
        raise RuntimeError(
            "Аудиосистема PipeWire не найдена (pactl/pw-dump отсутствуют). "
            "Живая запись работает на Linux с PipeWire; на macOS и Windows "
            "используйте импорт файлов записей."
        ) from exc
    sink, mic = serials.get(sink_name), serials.get(mic_name)
    if not sink or not mic:
        raise RuntimeError(
            f"Узлы умолчаний не найдены в pw-dump (sink={sink_name}:{sink}, "
            f"mic={mic_name}:{mic}). Проверьте, что аудиосистема работает."
        )
    return RecordingTargets(mic=mic, monitor=sink)


def _recorder_cmd(target_serial: str, rate: int, fmt: str) -> list[str]:
    """Команда записи raw s16 моно из узла (по serial) в stdout.

    ВАЖНО: --target принимает serial или node.name, но НЕ pulse-имена
    (у мониторов их нет в PipeWire) — иначе pw-record молча пишет default.
    """
    if not shutil.which("pw-record"):
        raise RuntimeError("pw-record не найден (пакет pipewire-utils)")
    return [
        "pw-record", "--target", target_serial, "--rate", str(rate),
        "--channels", "1", "--format", fmt, "-",
    ]


class AudioKeeper:
    """Тихий нулевой поток в выход через pw-play stdin: не даёт выходу уснуть.

    Тишина в потоке неслышима; живёт, пока сессия пишет монитор. Команда
    проигрывателя подменяется в тестах.
    """

    def __init__(self, player_cmd: list[str] | None = None) -> None:
        self._player_cmd = player_cmd or ["pw-play", "-"]
        self._proc: subprocess.Popen | None = None
        self._writer: threading.Thread | None = None
        self._stopped = threading.Event()

    def start(self) -> None:
        self._stopped.clear()
        self._proc = subprocess.Popen(
            self._player_cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        self._writer = threading.Thread(target=self._write_loop, daemon=True)
        self._writer.start()

    def _write_loop(self) -> None:
        proc = self._proc
        assert proc is not None and proc.stdin is not None
        zero = b"\x00" * 19200  # 0.2 c стерео 48k s16
        try:
            while not self._stopped.is_set():
                proc.stdin.write(zero)
        except (BrokenPipeError, ValueError, OSError):
            pass
        finally:
            try:
                proc.stdin.close()
            except OSError:
                pass  # stdin уже мёртв

    def stop(self) -> None:
        self._stopped.set()
        if self._proc is not None and self._proc.poll() is None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self._proc.kill()
        if self._writer is not None:
            self._writer.join(timeout=3)
        self._proc = None


class ChannelRecorder:
    """Пишет один узел: WAV на диск + блоки int16 в очередь.

    Блоки забираются через read(); на завершение потока read() вернёт None.
    """

    def __init__(
        self,
        target: str,
        out_path: str | Path,
        rate: int = SAMPLE_RATE,
        on_chunk: ChunkCallback | None = None,
        cmd_builder: Callable[[str, int, str], list[str]] = _recorder_cmd,
        on_error: Callable[[str], None] | None = None,
    ) -> None:
        self.target = target
        self.out_path = Path(out_path)
        self.rate = rate
        self.on_chunk = on_chunk
        self._cmd_builder = cmd_builder
        self._on_error = on_error
        self._queue: queue.Queue[np.ndarray | None] = queue.Queue()
        self._proc: subprocess.Popen | None = None
        self._reader: threading.Thread | None = None
        self._wav: wave.Wave_write | None = None
        self._stopped = threading.Event()
        self._error: str | None = None

    def start(self) -> None:
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        # WAV держится открытым всё время записи, поэтому без with.
        self._wav = wave.open(str(self.out_path), "wb")  # noqa: SIM115
        self._wav.setnchannels(1)
        self._wav.setsampwidth(2)
        self._wav.setframerate(self.rate)
        cmd = self._cmd_builder(self.target, self.rate, "s16")
        self._proc = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL
        )
        self._reader = threading.Thread(
            target=self._read_loop, name=f"rec-{self.target}", daemon=True
        )
        self._reader.start()

    @staticmethod
    def _exit_code(proc: subprocess.Popen, timeout: float = 2.0) -> int | None:
        """Код выхода процесса: EOF на stdout не значит, что процесс уже завершился."""
        try:
            return proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            return None

    def _read_loop(self) -> None:
        proc = self._proc
        assert proc is not None and proc.stdout is not None

        def report(message: str) -> None:
            self._error = message
            if self._on_error is not None:
                self._on_error(message)

        nbytes = BLOCK_SAMPLES * 2
        try:
            while not self._stopped.is_set():
                raw = proc.stdout.read(nbytes)
                if not raw:
                    code = self._exit_code(proc)
                    if code not in (0, None) and not self._stopped.is_set():
                        report(f"Процесс записи завершился аварийно (код {code})")
                    break
                if len(raw) < nbytes:
                    rest = proc.stdout.read(nbytes - len(raw))
                    if not rest:
                        code = self._exit_code(proc)
                        if code not in (0, None) and not self._stopped.is_set():
                            report(f"Процесс записи завершился аварийно (код {code})")
                        break
                block = np.frombuffer(raw, dtype=np.int16)
                if self._wav is not None:
                    # writeframes (в отличие от writeframesraw) патчит заголовок
                    # после каждого блока: убитый сервер оставит запись с
                    # корректным заголовком, а не «0.1 с при полных данных».
                    self._wav.writeframes(block.tobytes())
                if self.on_chunk is not None:
                    self.on_chunk(block)
                self._queue.put(block)
        except Exception as exc:  # noqa: BLE001 — ошибка читается через read()
            report(str(exc))
        finally:
            self._queue.put(None)

    def read(self, timeout: float | None = None) -> np.ndarray | None:
        """Очередной блок int16 или None при завершении записи."""
        item = self._queue.get(timeout=timeout)
        if item is None:
            if self._error:
                raise RuntimeError(f"Запись {self.target}: {self._error}")
            return None
        return item

    def stop(self) -> Path:
        """Останавливает запись, закрывает WAV, возвращает путь к файлу."""
        self._stopped.set()
        if self._proc is not None and self._proc.poll() is None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                self._proc.wait(timeout=3)
        if self._reader is not None:
            self._reader.join(timeout=3)
        if self._wav is not None:
            self._wav.close()
            self._wav = None
        if self._error:
            raise RuntimeError(f"Запись {self.target}: {self._error}")
        return self.out_path
