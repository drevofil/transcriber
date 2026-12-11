"""Юнит-тесты capture: разбор pactl и запись в WAV с подменной командой.

Живые проверки устройств помечены маркером audio и не запускаются по умолчанию
(pytest -m audio).
"""

import json
import time
import wave
from pathlib import Path

import numpy as np
import pytest

from transcriber.capture import (
    SAMPLE_RATE,
    AudioKeeper,
    AudioSources,
    ChannelRecorder,
    RecordingTargets,
    detect_recording_targets,
    detect_sources,
    list_sources,
    parse_pw_serials,
)

SOURCES_SHORT = (
    "55\talsa_output.pci-0000_08_00.6.analog-stereo.monitor\tPipeWire\ts32le 2ch 48000Hz\tSUSPENDED\n"
    "56\talsa_input.pci-0000_08_00.6.analog-stereo\tPipeWire\ts32le 2ch 48000Hz\tSUSPENDED\n"
)


def _fake_pactl(monkeypatch, outputs: dict[str, str]) -> None:
    def fake_run(args: list[str]) -> str:
        joined = " ".join(args)
        for key, value in outputs.items():
            if key in joined:
                return value
        raise AssertionError(f"Неожиданный вызов pactl: {joined}")

    monkeypatch.setattr("transcriber.capture._run_pactl", fake_run)


def test_list_sources_parses_short_output(monkeypatch):
    _fake_pactl(monkeypatch, {"list short sources": SOURCES_SHORT})
    assert list_sources() == [
        "alsa_output.pci-0000_08_00.6.analog-stereo.monitor",
        "alsa_input.pci-0000_08_00.6.analog-stereo",
    ]


def test_detect_sources_standard_case(monkeypatch):
    _fake_pactl(
        monkeypatch,
        {
            "list short sources": SOURCES_SHORT,
            "get-default-sink": "alsa_output.pci-0000_08_00.6.analog-stereo",
            "get-default-source": "alsa_input.pci-0000_08_00.6.analog-stereo",
        },
    )
    sources = detect_sources()
    assert sources.mic == "alsa_input.pci-0000_08_00.6.analog-stereo"
    assert sources.monitor == "alsa_output.pci-0000_08_00.6.analog-stereo.monitor"


def test_detect_sources_fallback_any_monitor(monkeypatch):
    other = "48\talsa_output.pci-0000_01_00.1.hdmi-stereo.monitor\tPipeWire\ts32le 2ch 48000Hz\tSUSPENDED\n"
    _fake_pactl(
        monkeypatch,
        {
            "list short sources": other + SOURCES_SHORT,
            "get-default-sink": "alsa_output.pci-0000_08_00.6.analog-stereo",
            "get-default-source": "alsa_input.pci-0000_08_00.6.analog-stereo",
        },
    )
    # Стандартный монитор отсутствует в списке — берётся существующий .monitor.
    del other  # список включает hdmi-монитор
    sources = detect_sources()
    assert sources.monitor.endswith(".monitor")


def test_validated_raises_on_missing(monkeypatch):
    _fake_pactl(monkeypatch, {"list short sources": SOURCES_SHORT})
    with pytest.raises(RuntimeError, match="Источники не найдены"):
        AudioSources(mic="nope", monitor="alsa_output.pci-0000_08_00.6.analog-stereo.monitor").validated()


@pytest.fixture
def sine_raw(tmp_path) -> Path:
    """2 секунды синуса 440 Гц, int16, 16 кГц — как выход pw-record."""
    t = np.arange(SAMPLE_RATE * 2, dtype=np.float64) / SAMPLE_RATE
    data = (np.sin(2 * np.pi * 440.0 * t) * 8000).astype("<i2")
    raw = tmp_path / "sine.raw"
    raw.write_bytes(data.tobytes())
    return raw


def test_recorder_streams_blocks_and_writes_wav(tmp_path, sine_raw):
    sizes: list[int] = []
    # Заглушка: данные, затем поток остаётся открытым до остановки записи.
    cmd = ["sh", "-c", f"cat {sine_raw}; sleep 30"]
    rec = ChannelRecorder(
        "fake.source",
        tmp_path / "out.wav",
        on_chunk=lambda block: sizes.append(len(block)),
        cmd_builder=lambda src, rate, fmt: cmd,
    )
    rec.start()

    blocks = []
    for _ in range(20):  # 20 блоков по 100 мс = 2 с аудио
        block = rec.read(timeout=2)
        assert block is not None
        assert block.dtype == np.int16
        blocks.append(block)
    assert sizes[0] == 1600

    rec.stop()

    assert len(sizes) >= 20
    with wave.open(str(tmp_path / "out.wav")) as wav:
        assert wav.getframerate() == SAMPLE_RATE
        assert wav.getnchannels() == 1
        assert wav.getsampwidth() == 2
        assert wav.getnframes() == sine_raw.stat().st_size // 2


def test_recorder_raises_when_process_dies(tmp_path, sine_raw):
    # 50 сэмплов, затем аварийный выход с кодом 3 — read() должен поднять ошибку.
    rec = ChannelRecorder(
        "fake.source",
        tmp_path / "out.wav",
        cmd_builder=lambda src, rate, fmt: ["sh", "-c", f"head -c 100 {sine_raw}; exit 3"],
    )
    rec.start()
    with pytest.raises(RuntimeError, match="аварийно"):
        while True:
            if rec.read(timeout=2) is None:
                break


def test_recorder_reports_error_via_callback(tmp_path, sine_raw):
    """Смерть pw-record доходит до подписчика (UI), не только в read()."""
    errors: list[str] = []
    rec = ChannelRecorder(
        "fake.source",
        tmp_path / "out.wav",
        on_error=errors.append,
        cmd_builder=lambda src, rate, fmt: ["sh", "-c", f"head -c 100 {sine_raw}; exit 3"],
    )
    rec.start()
    while True:
        try:
            block = rec.read(timeout=2)
        except RuntimeError:
            break  # ошибка уже доставлена в errors через on_error
        if block is None:
            break
    assert len(errors) == 1
    assert "аварийно" in errors[0]


@pytest.mark.audio
@pytest.mark.timeout(30)
def test_real_capture_1s(tmp_path):
    """Живая запись 1 с с реального микрофона и монитора."""
    sources = detect_sources().validated()
    for name, source in (("mic", sources.mic), ("monitor", sources.monitor)):
        path = tmp_path / f"{name}.wav"
        rec = ChannelRecorder(source, path)
        rec.start()
        block = rec.read(timeout=5)
        rec.stop()
        assert block is not None and len(block) > 0
        with wave.open(str(path)) as wav:
            assert wav.getnframes() > SAMPLE_RATE // 2  # хотя бы полсекунды
        data = np.frombuffer(path.read_bytes()[44:], dtype=np.int16)
        print(f"{name}: RMS={np.sqrt(np.mean(data.astype(np.float64) ** 2)):.0f}")


@pytest.mark.timeout(15)
def test_real_pactl_available():
    """pactl отвечает и возвращает источники (десктоп с аудио)."""
    sources = list_sources()
    assert any("monitor" in s for s in sources)
    assert any("input" in s or "mic" in s for s in sources)


DUMP_SAMPLE = json.dumps(
    [
        {
            "type": "PipeWire:Interface:Node",
            "id": 33,
            "info": {
                "props": {
                    "node.name": "alsa_output.pci-0000_08_00.6.analog-stereo",
                    "media.class": "Audio/Sink",
                    "object.serial": 55,
                }
            },
        },
        {
            "type": "PipeWire:Interface:Node",
            "id": 52,
            "info": {
                "props": {
                    "node.name": "alsa_input.pci-0000_08_00.6.analog-stereo",
                    "media.class": "Audio/Source",
                    "object.serial": 56,
                }
            },
        },
        {
            "type": "PipeWire:Interface:Node",
            "id": 90,
            "info": {
                "props": {
                    "node.name": "alsa_output.pci-0000_01_00.1.hdmi-stereo",
                    "media.class": "Audio/Sink",
                    "object.serial": 91,
                }
            },
        },
    ]
)


def test_parse_pw_serials_maps_node_names():
    serials = parse_pw_serials(DUMP_SAMPLE)
    assert serials["alsa_input.pci-0000_08_00.6.analog-stereo"] == "56"
    assert serials["alsa_output.pci-0000_08_00.6.analog-stereo"] == "55"
    assert serials["alsa_output.pci-0000_01_00.1.hdmi-stereo"] == "91"


def test_parse_pw_serials_missing_nodes():
    empty = json.dumps([{"type": "PipeWire:Interface:Node", "id": 1, "info": {"props": {}}}])
    assert parse_pw_serials(empty) == {}


def test_detect_recording_targets(monkeypatch):
    monkeypatch.setattr("transcriber.capture._run_pwdump", lambda: DUMP_SAMPLE)
    monkeypatch.setattr(
        "transcriber.capture._run_pactl",
        lambda args: (
            "alsa_output.pci-0000_08_00.6.analog-stereo"
            if "sink" in " ".join(args)
            else "alsa_input.pci-0000_08_00.6.analog-stereo"
        ),
    )
    targets = detect_recording_targets()
    assert targets == RecordingTargets(mic="56", monitor="55")


def test_detect_recording_targets_raises_without_sink(monkeypatch):
    only_mic = json.dumps(
        [
            {
                "type": "PipeWire:Interface:Node",
                "id": 52,
                "info": {
                    "props": {
                        "node.name": "alsa_input.pci.test",
                        "media.class": "Audio/Source",
                        "object.serial": 56,
                    }
                },
            }
        ]
    )
    monkeypatch.setattr("transcriber.capture._run_pwdump", lambda: only_mic)
    monkeypatch.setattr(
        "transcriber.capture._run_pactl",
        lambda args: (
            "alsa_output.pci.missing" if "sink" in " ".join(args) else "alsa_input.pci.test"
        ),
    )
    with pytest.raises(RuntimeError, match="не найдены в pw-dump"):
        detect_recording_targets()


def test_keeper_streams_silence(tmp_path):
    out = tmp_path / "keeper.bin"
    keeper = AudioKeeper(player_cmd=["sh", "-c", f"cat > {out}"])
    keeper.start()
    size = 0
    for _ in range(50):
        size = out.stat().st_size if out.exists() else 0
        if size >= 19200:
            break
        time.sleep(0.05)
    keeper.stop()
    assert size >= 19200


DUMP_SAMPLE = json.dumps(
    [
        {
            "type": "PipeWire:Interface:Node",
            "id": 33,
            "info": {
                "props": {
                    "node.name": "alsa_output.pci-0000_08_00.6.analog-stereo",
                    "media.class": "Audio/Sink",
                    "object.serial": 55,
                }
            },
        },
        {
            "type": "PipeWire:Interface:Node",
            "id": 52,
            "info": {
                "props": {
                    "node.name": "alsa_input.pci-0000_08_00.6.analog-stereo",
                    "media.class": "Audio/Source",
                    "object.serial": 56,
                }
            },
        },
        {
            "type": "PipeWire:Interface:Node",
            "id": 90,
            "info": {
                "props": {
                    "node.name": "alsa_output.pci-0000_01_00.1.hdmi-stereo",
                    "media.class": "Audio/Sink",
                    "object.serial": 91,
                }
            },
        },
    ]
)


