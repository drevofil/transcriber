"""Тесты импорта внешних записей: сборка частей, конвертация, время из имён."""

import json
import os
import re
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

import av
import numpy as np
import pytest
import soundfile as sf

from transcriber.asr import TextSegment
from transcriber.importer import (
    ImportCancelled,
    ImportControl,
    ImportedPart,
    MediaImportError,
    alignment_warnings,
    collect_media,
    import_and_process,
    import_meeting,
    new_session_id,
    parse_file_datetime,
)
from transcriber.server import SESSION_ID_RE
from transcriber.transcribe import transcribe_session

RATE = 48000
FRAME = 960  # 20 мс @48к — размер кадра libopus


# ---------- синтетика: ogg/opus через PyAV (ffmpeg в системе нет) ----------

def write_ogg(path, freq, seconds=2.0, rate=RATE) -> None:
    """Синтетическая часть встречи: тон freq, стерео 48 кГц, opus в ogg."""
    t = np.arange(int(seconds * rate)) / rate
    wave = (0.3 * np.sin(2 * np.pi * freq * t)).astype(np.float32)
    pts = 0
    with av.open(str(path), "w", format="ogg") as container:
        stream = container.add_stream("libopus", rate=rate, layout="stereo")
        for pos in range(0, len(wave), FRAME):
            chunk = wave[pos : pos + FRAME]
            if len(chunk) < FRAME:
                chunk = np.pad(chunk, (0, FRAME - len(chunk)))
            data = np.vstack([chunk, chunk])  # (2, N) — планарный fltp
            frame = av.AudioFrame.from_ndarray(data, format="fltp", layout="stereo")
            frame.rate = rate
            frame.pts = pts
            pts += data.shape[1]
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode(None):
            container.mux(packet)


def dominant_freq(audio: np.ndarray, rate: int = 16000) -> float:
    """Частота спектрального пика первой секунды записи."""
    segment = audio[:rate].astype(np.float32)
    return float(np.argmax(np.abs(np.fft.rfft(segment))))


# ---------- разбор даты-времени из имён ----------

def test_parse_file_datetime_patterns():
    assert parse_file_datetime("Запись встречи 01.12.2026 12_03_12.webm") == datetime(
        2026, 12, 1, 12, 3, 12
    )
    assert parse_file_datetime("meeting-2026-12-01 12-03-12.ogg") == datetime(
        2026, 12, 1, 12, 3, 12
    )
    assert parse_file_datetime("rec_20261201_120312.wav") == datetime(2026, 12, 1, 12, 3, 12)


def test_parse_file_datetime_unparseable():
    assert parse_file_datetime("встреча без времени.ogg") is None
    assert parse_file_datetime("20261340_999999.wav") is None  # бессмысленные числа


def test_new_session_id_format():
    sid = new_session_id(datetime(2026, 12, 1, 12, 3, 12))
    assert SESSION_ID_RE.fullmatch(sid)
    assert sid.startswith("20261201-120312-")


# ---------- сбор медиафайлов ----------

def test_collect_media_from_directory(tmp_path):
    write_ogg(tmp_path / "b.ogg", 440)
    write_ogg(tmp_path / "a.ogg", 880)
    (tmp_path / "заметки.txt").write_text("не медиа", encoding="utf-8")
    (tmp_path / ".hidden.ogg").write_bytes(b"")
    files = collect_media(tmp_path)
    assert [f.name for f in files] == ["a.ogg", "b.ogg"]  # по имени, скрытые мимо


def test_collect_media_single_file(tmp_path):
    path = tmp_path / "встреча.webm"
    write_ogg(path, 440)
    assert collect_media(path) == [path]


def test_collect_media_errors(tmp_path):
    with pytest.raises(MediaImportError, match="путь не найден"):
        collect_media(tmp_path / "нет-такого")
    empty = tmp_path / "пусто"
    empty.mkdir()
    with pytest.raises(MediaImportError, match="нет медиафайлов"):
        collect_media(empty)
    unknown = tmp_path / "file.xyz"
    unknown.write_bytes(b"data")
    with pytest.raises(MediaImportError, match="неизвестный формат"):
        collect_media(unknown)


# ---------- предупреждения о зазорах и перекрытиях ----------

def _parts(durations: list[float]) -> list[ImportedPart]:
    parts: list[ImportedPart] = []
    offset = 0.0
    for i, duration in enumerate(durations):
        parts.append(
            ImportedPart(path=Path(f"часть{i}.ogg"), start_s=offset, duration_s=duration)
        )
        offset += duration
    return parts


def test_alignment_warning_gap():
    parts = _parts([2.0, 2.0])
    starts = [datetime(2026, 12, 1, 12, 3, 12), datetime(2026, 12, 1, 12, 3, 18)]
    warnings = alignment_warnings(parts, starts)
    assert len(warnings) == 1 and "зазор 4 с" in warnings[0]


def test_alignment_warning_overlap():
    parts = _parts([2.0, 2.0])
    starts = [datetime(2026, 12, 1, 12, 3, 12), datetime(2026, 12, 1, 12, 3, 10)]
    warnings = alignment_warnings(parts, starts)
    assert len(warnings) == 1 and "перекрытие 4 с" in warnings[0]


def test_alignment_no_warning_within_tolerance_and_unparsed():
    # 1.5 с запаса записи браузером — норма; второе имя не разбирается.
    parts = _parts([30.0, 30.0])
    starts = [datetime(2026, 12, 1, 12, 3, 12), None]
    assert alignment_warnings(parts, starts) == []


# ---------- импорт: конвертация и артефакты ----------

def test_import_resamples_and_concatenates(tmp_path):
    meeting = tmp_path / "Запись встречи 01.12.2026"
    meeting.mkdir()
    write_ogg(meeting / "Запись встречи 01.12.2026 12_03_12.ogg", 440, 2.0)
    write_ogg(meeting / "Запись встречи 01.12.2026 12_03_18.ogg", 880, 2.0)
    recordings = tmp_path / "recordings"
    logs: list[str] = []

    result = import_meeting(meeting, recordings, progress=logs.append)
    assert SESSION_ID_RE.fullmatch(result.session_id)
    assert result.session_id.startswith("20261201-120312-")
    assert result.wav.name == f"{result.session_id}_monitor.wav"

    with sf.SoundFile(result.wav) as fh:
        assert fh.samplerate == 16000
        assert fh.channels == 1
        audio = fh.read(dtype="int16")
    duration_s = len(audio) / 16000
    assert abs(duration_s - 4.0) < 0.1
    # Части по порядку (2 с = 32000 сэмплов): первый тон 440 Гц, второй 880 Гц.
    assert abs(dominant_freq(audio[:32000]) - 440) < 10
    assert abs(dominant_freq(audio[32000:64000]) - 880) < 10
    assert any("конвертация" in msg for msg in logs)

    source = json.loads(result.source.read_text(encoding="utf-8"))
    assert source["imported"] is True
    assert source["meeting_name"] == "Запись встречи 01.12.2026"
    assert [f["name"] for f in source["files"]] == [
        "Запись встречи 01.12.2026 12_03_12.ogg",
        "Запись встречи 01.12.2026 12_03_18.ogg",
    ]
    assert [f["start_s"] for f in source["files"]] == [0.0, source["files"][0]["duration_s"]]
    # Зазор 4 с (конец первой части 12_03_14, начало второй 12_03_18).
    assert any("зазор 4 с" in w for w in result.warnings)
    assert source["warnings"] == result.warnings


def test_import_single_file_and_mtime_fallback(tmp_path):
    path = tmp_path / "встреча без времени.ogg"
    write_ogg(path, 440, 1.0)
    os.utime(path, (1700000000, 1700000000))
    result = import_meeting(path, tmp_path / "recordings")
    # mtime в локальной зоне; проверяем формат, а не момент.
    assert re.fullmatch(r"\d{8}-\d{6}-[0-9a-f]{8}", result.session_id)
    assert any("не распознано" in w for w in result.warnings)
    assert result.parts[0].path == path


def test_import_rejects_no_audio_track(tmp_path):
    path = tmp_path / "видео без звука.mp4"
    with av.open(str(path), "w", format="mp4") as container:
        stream = container.add_stream("libx264", rate=10)
        frame = av.VideoFrame.from_ndarray(
            np.zeros((64, 64, 3), dtype=np.uint8), format="rgb24"
        )
        for pts in range(3):
            frame.pts = pts
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode(None):
            container.mux(packet)
    with pytest.raises(MediaImportError, match="нет аудио-дорожки"):
        import_meeting(path, tmp_path / "recordings")


def test_import_rejects_garbage_file(tmp_path):
    path = tmp_path / "мусор.ogg"
    path.write_bytes("это не медиафайл".encode())
    with pytest.raises(MediaImportError, match="не удалось открыть"):
        import_meeting(path, tmp_path / "recordings")


def test_import_failure_removes_partial_wav(tmp_path):
    meeting = tmp_path / "встреча"
    meeting.mkdir()
    write_ogg(meeting / "часть-1.ogg", 440, 1.0)
    (meeting / "часть-2.ogg").write_bytes("битые данные".encode())
    recordings = tmp_path / "recordings"
    with pytest.raises(MediaImportError):
        import_meeting(meeting, recordings)
    assert not list(recordings.glob("*_monitor.wav"))  # недописанный WAV удалён


# ---------- полный путь: импорт → расшифровка → диаризация ----------

def test_transcribe_speakers_only(tmp_path):
    """Офлайн-расшифровка импорта: канал monitor, спикер до диаризации — «Собеседник»."""
    sid = "20261201-120312-a1b2c3d4"
    recordings = tmp_path / "recordings"
    recordings.mkdir()
    sf.write(
        recordings / f"{sid}_monitor.wav",
        np.zeros((32000, 1), dtype=np.int16),
        16000,
        subtype="PCM_16",
    )

    class FakeModel:
        def transcribe(self, audio, **kwargs):
            assert kwargs.get("word_timestamps") is True
            return [
                TextSegment("начнём с плана", 0.2, 0.8),
                TextSegment("согласен", 0.9, 1.0),
            ]

    class FakeTranscriber:
        def __init__(self, **kwargs) -> None:
            self.model = FakeModel()
            self.kwargs = kwargs

        def transcribe(self, audio, prompt=None, word_timestamps=False):
            return self.model.transcribe(audio, word_timestamps=word_timestamps)

        def unload(self) -> None:
            pass

    import transcriber.transcribe as tr_module

    with patch.object(tr_module, "Transcriber", FakeTranscriber):
        out = transcribe_session(recordings, sid)

    utterances = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert [(u["speaker"], u["channel"], u["text"]) for u in utterances] == [
        ("Собеседник", "monitor", "начнём с плана"),
        ("Собеседник", "monitor", "согласен"),
    ]
    assert all(u["seq"] == i + 1 for i, u in enumerate(utterances))

    # Повторная расшифровка не нужна: транскрипт уже есть.
    with pytest.raises(FileExistsError):
        transcribe_session(recordings, sid)


# ---------- отмена импорта ----------

def test_import_meeting_cancelled_during_conversion(tmp_path):
    """Отмена между частями конвертации: недописанный WAV удаляется."""
    meeting = tmp_path / "встреча"
    meeting.mkdir()
    write_ogg(meeting / "Запись встречи 01.12.2026 12_00_00.ogg", 440, 1.0)
    write_ogg(meeting / "Запись встречи 01.12.2026 12_00_02.ogg", 880, 1.0)
    recordings = tmp_path / "recordings"

    calls = 0

    def check_cancelled() -> None:
        nonlocal calls
        calls += 1
        if calls > 2:  # до конвертации и первая часть прошли — потом отмена
            raise ImportCancelled("импорт отменён")

    with pytest.raises(ImportCancelled):
        import_meeting(meeting, recordings, check_cancelled=check_cancelled)
    assert list(recordings.iterdir()) == []  # wav не остался, source.json не писался


def test_import_and_process_cancel_rolls_back_all_files(tmp_path):
    """Отмена после конвертации: удаляются wav и source.json, заметки нет."""
    meeting = tmp_path / "встреча"
    meeting.mkdir()
    write_ogg(meeting / "Запись встречи 01.12.2026 12_00_00.ogg", 440, 1.0)
    recordings = tmp_path / "recordings"
    vault = tmp_path / "vault"

    control = ImportControl()

    def progress(message: str) -> None:
        # Отмена нажимается, когда импорт дошёл до расшифровки:
        # wav и source.json уже есть.
        if message.startswith("модель ") or "faster-whisper" in message:
            control.abort()

    def fake_transcribe(*args, **kwargs):
        control.abort()  # как реальная кнопка «Отмена»
        raise ImportCancelled

    with patch("transcriber.importer.transcribe_session", side_effect=fake_transcribe), \
        pytest.raises(ImportCancelled):
            import_and_process(
                meeting,
                recordings,
                ollama_url="http://ollama.test",  # до сети не доходит
                vault_dir=vault,
                progress=progress,
                control=control,
            )
    assert list(recordings.iterdir()) == []
    assert not vault.exists()  # заметка не писалась


def test_import_control_abort_closes_registered_clients():
    """abort(): событие ставится, зарегистрированные клиенты закрываются."""
    closed: list[str] = []
    control = ImportControl()

    class Client:
        def close(self) -> None:
            closed.append("client")

    control.check()  # нет отмены — ничего не делает
    control.watch(Client())
    assert not control.cancelled
    control.abort()
    assert control.cancelled
    with pytest.raises(ImportCancelled):
        control.check()
    assert closed == ["client"]
