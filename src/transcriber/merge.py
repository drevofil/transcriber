"""Склейка сессий одной встречи: mic/monitor WAV записываются подряд.

Кейс: во время встречи пришлось перезапустить запись (например, сменилось
устройство ввода) — встреча разбилась на две сессии. merge_sessions()
создаёт новую сессию:
- mic = конкатенация mic-каналов, monitor = конкатенация monitor-каналов;
- живой транскрипт = конкатенация транскриптов со сдвигом таймлайна: реплики
  куска k смещаются на суммарную длительность мониторов предыдущих кусков
  (зазоры между сессиями в аудио не существуют — таймлайн сжимается);
- исходные файлы кусков уходят в корзину (recordings/.trash) — склейка
  обратима штатным восстановлением.

После склейки сессия обрабатывается штатно: transcriber diarize / саммари.
"""

from __future__ import annotations

import datetime
import json
import uuid
import wave
from pathlib import Path

from .importer import new_session_id

_CHUNK_FRAMES = 16000 * 10  # 10 с PCM за чтение


def _wav_meta(path: Path) -> tuple[int, int, int]:
    with wave.open(str(path)) as w:
        return w.getnchannels(), w.getsampwidth(), w.getframerate()


def _wav_seconds(path: Path) -> float:
    with wave.open(str(path)) as w:
        return w.getnframes() / w.getframerate()


def _session_start(session_id: str) -> datetime.datetime:
    return datetime.datetime.strptime(session_id[:15], "%Y%m%d-%H%M%S")


def _check_sessions(directory: Path, session_ids: list[str]) -> None:
    if len(session_ids) < 2:
        raise ValueError("Нужно минимум две сессии для склейки")
    reference: tuple[int, int, int] | None = None
    for sid in session_ids:
        for channel in ("mic", "monitor"):
            path = directory / f"{sid}_{channel}.wav"
            if not path.exists():
                raise FileNotFoundError(f"Не найден файл {path.name}")
            meta = _wav_meta(path)
            if reference is None:
                reference = meta
            elif meta != reference:
                raise ValueError(
                    "Форматы WAV различаются: "
                    f"{path.name} {meta} против {reference}. "
                    "Склеиваются только записи transcriber (моно 16 кГц s16)."
                )


def _concat(sources: list[Path], dest: Path) -> None:
    with wave.open(str(dest), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(16000)
        for src in sources:
            with wave.open(str(src)) as w:
                while True:
                    frames = w.readframes(_CHUNK_FRAMES)
                    if not frames:
                        break
                    out.writeframes(frames)


def merge_sessions(directory: str | Path, *session_ids: str, progress=None) -> str:
    """Склеивает сессии в одну (порядок = порядок аргументов), возвращает id.

    Формат всех исходников должен совпадать: моно 16 кГц s16 — стандарт
    записи transcriber. id новой сессии — дата-время первой сессии.
    Живые транскрипты объединяются со сдвигом на суммарную длительность
    предыдущих кусков. Исходные файлы перемещаются в корзину.
    """
    directory = Path(directory)
    progress = progress or (lambda msg: None)
    ids = sorted(set(session_ids))  # сортировка по id = хронологический порядок
    _check_sessions(directory, ids)

    session_id = new_session_id(_session_start(ids[0]))
    for channel in ("mic", "monitor"):
        sources = [directory / f"{sid}_{channel}.wav" for sid in ids]
        dest = directory / f"{session_id}_{channel}.wav"
        progress(f"склейка {channel}: {len(sources)} частей → {dest.name}")
        _concat(sources, dest)

    offsets = _monitor_offsets(directory, ids)
    _merge_transcripts(directory, ids, session_id, offsets, progress)
    _trash_sources(directory, ids, progress)

    progress(f"сессия {session_id}: диаризация — transcriber diarize {session_id}")
    return session_id


def _monitor_offsets(directory: Path, ids: list[str]) -> list[float]:
    """Смещение таймлайна каждого куска = сумма длительностей предыдущих мониторов."""
    offsets, total = [], 0.0
    for sid in ids:
        offsets.append(total)
        total += _wav_seconds(directory / f"{sid}_monitor.wav")
    return offsets


def _merge_transcripts(
    directory: Path,
    ids: list[str],
    session_id: str,
    offsets: list[float],
    progress,
) -> None:
    """Конкатенация живых транскриптов: сдвиг меток, перенумерация seq."""
    rows: list[dict] = []
    seq = 0
    for sid, offset in zip(ids, offsets):
        path = directory / f"{sid}_transcript.jsonl"
        if not path.exists():
            progress(f"{sid}: живого транскрипта нет — пропускаю")
            continue
        for row in (json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line):
            seq += 1
            row["seq"] = seq
            row["start"] = round(row["start"] + offset, 2)
            row["end"] = round(row["end"] + offset, 2)
            for word in row.get("words", []):
                word["start"] = round(word["start"] + offset, 2)
                word["end"] = round(word["end"] + offset, 2)
            rows.append(row)
    if not rows:
        return
    dest = directory / f"{session_id}_transcript.jsonl"
    with dest.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    progress(f"транскрипт: {len(rows)} реплик → {dest.name}")


def _trash_sources(directory: Path, ids: list[str], progress) -> None:
    """Файлы исходных кусков → корзина recordings/.trash (склейка обратима)."""
    trash = directory / ".trash"
    trash.mkdir(exist_ok=True)
    for sid in ids:
        for path in sorted(directory.glob(f"{sid}_*")):
            dest = trash / path.name
            if dest.exists():  # повторная склейка: не затираем прежний мусор
                dest = trash / f"{path.stem}-{uuid.uuid4().hex[:8]}{path.suffix}"
            path.rename(dest)
        progress(f"{sid}: файлы перемещены в корзину")
