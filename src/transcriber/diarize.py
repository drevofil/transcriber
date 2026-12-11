"""Локальная диаризация записи через pyannote.

pyannote диаризует monitor.wav целиком, одним проходом (никакой нарезки на
куски и склейки спикеров между ними), а расшифровка берётся из транскрипта
сессии — живого или офлайн-расшифровки импорта. Сопоставление спикеров тексту
идёт по word-таймстемпам (у офлайн-расшифровки они есть): реплика получает
метку кластера, где прозвучало большинство её слов; без слов — по покрытию
интервала. mic-реплики остаются «Я».

pyannote.audio — в общем окружении проекта. Воркер (diarize_worker.py)
запускается тем же интерпретатором субпроцессом: выход процесса детерминированно
освобождает VRAM диаризации, не дожидаясь сборщика мусора. На выходе JSON:
сегменты (start/end/speaker) и эмбеддинги кластеров.

Эхо моего голоса в мониторе embedding-сравнением не ловится (проверено
на записи: cos эха с mic-эталоном −0.007 — ниже, чем у живых людей: эхо
искажено акустикой и кодеком). Поэтому эхо снимается текстовым дедупом
против mic-канала.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from difflib import SequenceMatcher
from pathlib import Path

from .pipeline import read_transcript

WORKER_SCRIPT = Path(__file__).resolve().parent / "diarize_worker.py"
WORKER_TIMEOUT_S = 900
ECHO_WINDOW_S = 8.0
ECHO_RATIO = 0.8

_normalize_re = re.compile(r"[^\w]+", re.UNICODE)


def _normalize_text(text: str) -> str:
    """Сравнимая форма текста: нижний регистр, без пунктуации, одинарные пробелы."""
    return _normalize_re.sub(" ", text.lower()).strip()


def _seg_words(row: dict) -> list[str]:
    """Нормализованные слова реплики: из word-таймстемпов или из текста."""
    words = [_normalize_text(str(w["word"])) for w in row.get("words") or []]
    words = [w for w in words if w]
    if words:
        return words
    return _normalize_text(str(row.get("text", ""))).split()


def words_ratio(a: dict, b: dict) -> float:
    """Похожесть двух реплик по последовательности слов (0…1).

    Короткая реплика («Угу.»), целиком вошедшая в длинную соседнюю
    (эхо с чуть смещёнными границами), считается совпадением — формальное
    сходство последовательностей низкое, но короткая сторона покрыта целиком.
    """
    wa, wb = _seg_words(a), _seg_words(b)
    if not wa or not wb:
        return 0.0
    if wa == wb:
        return 1.0
    matcher = SequenceMatcher(None, wa, wb)
    ratio = matcher.ratio()
    small = wa if len(wa) <= len(wb) else wb
    covered = sum(block.size for block in matcher.get_matching_blocks()) / len(small)
    if covered >= 0.9:
        return max(ratio, 0.75)
    return ratio


def _overlaps(a: dict, b: dict) -> bool:
    return a["start"] < b["end"] and b["start"] < a["end"]


def _starts_close(a: dict, b: dict, window_s: float) -> bool:
    return abs(a["start"] - b["start"]) <= window_s


def rename_speakers(rows: list[dict]) -> None:
    """Канонические имена SPEAKER_00… по порядку первого появления (на месте)."""
    order: dict[str, str] = {}
    for row in rows:
        speaker = row.get("speaker")
        if speaker and speaker not in order:
            order[speaker] = f"SPEAKER_{len(order):02d}"
    for row in rows:
        speaker = row.get("speaker")
        if speaker:
            row["speaker"] = order[speaker]


def _worker_command(monitor: Path, mic: Path | None) -> list[str]:
    cmd = [sys.executable, str(WORKER_SCRIPT), str(monitor)]
    if mic is not None:
        cmd.append(str(mic))
    return cmd


def run_worker(monitor_wav: Path, mic_wav: Path | None, *, runner=subprocess.run) -> dict:
    """Запускает воркер тем же интерпретатором, возвращает его JSON."""
    cmd = _worker_command(monitor_wav, mic_wav)
    proc = runner(cmd, capture_output=True, text=True, timeout=WORKER_TIMEOUT_S)
    if proc.returncode != 0:
        stderr = (proc.stderr or "").strip().splitlines()
        tail = stderr[-1] if stderr else "нет вывода"
        raise RuntimeError(f"Воркер диаризации упал (код {proc.returncode}): {tail}")
    try:
        return json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Воркер вернул не-JSON: {exc}") from exc


def _cluster_for_words(words: list[dict], segments: list[dict]) -> str | None:
    """Метка кластера с большинством слов (по точке старта слова)."""
    if not words:
        return None
    votes: dict[str, int] = {}
    for word in words:
        t = float(word["start"])
        for seg in segments:
            if seg["start"] <= t <= seg["end"]:
                votes[seg["speaker"]] = votes.get(seg["speaker"], 0) + 1
                break
    if not votes:
        return None
    return max(votes, key=votes.get)


def _cluster_for_interval(start: float, end: float, segments: list[dict]) -> str | None:
    """Кластер с наибольшим покрытием интервала (реплики без word-таймстемпов)."""
    best, best_cov = None, 0.0
    for seg in segments:
        cov = min(end, seg["end"]) - max(start, seg["start"])
        if cov > best_cov:
            best_cov, best = cov, seg["speaker"]
    return best


def map_speakers(
    utterances: list[dict], segments: list[dict]
) -> list[dict]:
    """Транскрипт + сегменты pyannote → реплики со спикерами.

    mic-реплики остаются «Я»; monitor-реплики получают метку кластера по
    голосованию word-таймстемпов (или покрытию интервала). Результат —
    новый список, исходный транскрипт не меняется.
    """
    out: list[dict] = []
    for row in utterances:
        row = dict(row)
        if row.get("channel") == "mic":
            row["speaker"] = "Я"
        else:
            label = _cluster_for_words(row.get("words", []), segments)
            if label is None:
                label = _cluster_for_interval(row["start"], row["end"], segments)
            row["speaker"] = label or "SPEAKER_?"
        out.append(row)
    return out


def _is_echo(row: dict, mic_rows: list[dict]) -> bool:
    """Реплика монитора — эхо: почти совпадает с mic-репликой по времени и тексту."""
    return any(
        _starts_close(mic, row, ECHO_WINDOW_S)
        and _overlaps(mic, row)
        and words_ratio(mic, row) >= ECHO_RATIO
        for mic in mic_rows
    )


def diarize_session(
    recordings_dir: str | Path,
    session_id: str,
    *,
    runner=subprocess.run,
    progress=lambda msg: None,
) -> Path:
    """Диаризует запись локально; пишет {id}_diar_transcript.jsonl."""
    directory = Path(recordings_dir)
    monitor_wav = (directory / f"{session_id}_monitor.wav").resolve()
    if not monitor_wav.exists():
        raise FileNotFoundError(f"Нет записи монитора: {monitor_wav.name}")

    progress("диаризация pyannote…")
    mic_wav = directory / f"{session_id}_mic.wav"
    result = run_worker(
        monitor_wav,
        mic_wav.resolve() if mic_wav.exists() else None,
        runner=runner,
    )
    segments = result["segments"]
    n_speakers = len({s["speaker"] for s in segments})
    progress(f"pyannote: {len(segments)} сегментов, {n_speakers} кластеров")

    transcript_path = directory / f"{session_id}_transcript.jsonl"
    utterances = read_transcript(transcript_path) if transcript_path.exists() else []
    if not utterances:
        raise FileNotFoundError(f"Нет транскрипта записи: {transcript_path.name}")

    rows = map_speakers(utterances, segments)

    # Эхо моего голоса в мониторе: текстовый дедуп против mic-реплик.
    mic_rows = [r for r in rows if r["channel"] == "mic"]
    monitor_rows = [r for r in rows if r["channel"] != "mic"]
    kept_monitor = [r for r in monitor_rows if not _is_echo(r, mic_rows)]
    progress(f"эхо-дедуп: убрано {len(monitor_rows) - len(kept_monitor)} реплик")

    # Канонизация меток; SPEAKER_? (нет попадания в кластеры) не переименовывается.
    rename_speakers([r for r in kept_monitor if r["speaker"] != "SPEAKER_?"])

    final = sorted(mic_rows + kept_monitor, key=lambda r: r["start"])
    out_path = directory / f"{session_id}_diar_transcript.jsonl"
    with out_path.open("w", encoding="utf-8") as fh:
        for seq, row in enumerate(final, start=1):
            row["seq"] = seq
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    progress(f"готово: {len(final)} реплик → {out_path.name}")
    return out_path
