"""Восстановление WAV-заголовков записей.

Сервер, убитый без остановки записи, оставляет заголовок от первого блока
(0.1 с) при полных данных в файле — soundfile читает такую запись укороченной,
расшифровка и диаризация получают обрезанное аудио. Чинилка переписывает
размеры RIFF и data-чанка по фактическому объёму данных; формат PCM 16 бит
не меняется. Запускается при старте сервера; во время записи заголовок теперь
патчится после каждого блока (ChannelRecorder пишет через wave.writeframes).
"""

from __future__ import annotations

import struct
from pathlib import Path

# Виды WAV-записей сессии (кроме них ничего не трогаем).
WAV_SUFFIXES = ("_mic.wav", "_monitor.wav")


def repair_wav_header(path: str | Path) -> bool:
    """Переписывает размеры заголовка PCM WAV по фактическому размеру файла.

    Возвращает True, если заголовок был исправлен. Файл без RIFF/WAVE/data
    или не PCM 16 бит остаётся без изменений (не наша запись).
    """
    path = Path(path)
    with open(path, "rb") as fh:
        head = fh.read(12)
        if len(head) < 12 or head[:4] != b"RIFF" or head[8:12] != b"WAVE":
            return False
        data_offset: int | None = None
        declared_data_size: int | None = None
        audio_format = None
        bits_per_sample = None
        offset = 12
        while True:
            fh.seek(offset)
            header = fh.read(8)
            if len(header) < 8:
                break
            chunk_id, chunk_size = header[:4], struct.unpack("<I", header[4:8])[0]
            body_offset = offset + 8
            if chunk_id == b"fmt " and chunk_size >= 16:
                fmt = fh.read(16)
                audio_format, _channels, _rate = struct.unpack("<HHI", fmt[:8])
                _bytes_rate, _align, bits_per_sample = struct.unpack("<IHH", fmt[8:16])
            elif chunk_id == b"data":
                data_offset = body_offset
                declared_data_size = chunk_size
            offset = body_offset + chunk_size + (chunk_size & 1)
    if data_offset is None or audio_format != 1 or bits_per_sample != 16:
        return False

    file_size = path.stat().st_size
    actual_data_size = max(0, file_size - data_offset)
    if declared_data_size == actual_data_size:
        return False

    with open(path, "r+b") as fh:
        fh.seek(4)
        fh.write(struct.pack("<I", file_size - 8))
        fh.seek(data_offset - 4)
        fh.write(struct.pack("<I", actual_data_size))
    return True


def repair_recordings(directory: str | Path) -> list[str]:
    """Чинит заголовки всех WAV-записей сессий в каталоге; возвращает имена."""
    repaired: list[str] = []
    directory = Path(directory)
    if not directory.exists():
        return repaired
    for path in sorted(directory.iterdir()):
        if not path.is_file() or not path.name.endswith(WAV_SUFFIXES):
            continue
        try:
            if repair_wav_header(path):
                repaired.append(path.name)
        except OSError:
            continue  # занятый/недоступный файл не мешает остальным
    return repaired
