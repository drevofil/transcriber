"""Заметка встречи в vault Obsidian: frontmatter, саммари, транскрипт.

Vault — каталог ~/Obsidian/Встречи (переопределяется флагом --vault). Заметка
называется по дате-времени встречи из id сессии и содержит саммари (если уже
сделано) и полный транскрипт. Источник реплик тот же, что у саммари:
диаризация, иначе транскрипт сессии.
"""

from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path

import soundfile as sf

from .summary import format_transcript, load_transcript_for_summary
from .terms import apply_terms_to_utterances, load_terms

DEFAULT_VAULT = Path.home() / "Obsidian" / "Встречи"

NOTE_TAGS = ["встреча"]

# id сессии: 20261201-120312 или 20261201-120312-a3f9c2d1.
_SESSION_ID_RE = re.compile(r"(\d{8})-(\d{6})(?:-[0-9a-f]+)?")


def session_datetime(session_id: str) -> datetime | None:
    """Дата-время встречи из id сессии; None, если id не разбирается."""
    match = _SESSION_ID_RE.fullmatch(session_id)
    if match is None:
        return None
    digits, clock = match.group(1), match.group(2)
    try:
        return datetime(
            int(digits[:4]),
            int(digits[4:6]),
            int(digits[6:8]),
            int(clock[:2]),
            int(clock[2:4]),
            int(clock[4:6]),
        )
    except ValueError:
        return None


def note_title(session_id: str) -> str:
    """Заголовок заметки: «Встреча 2026-12-01 12:03»."""
    start = session_datetime(session_id)
    if start is None:
        raise ValueError(f"id сессии без даты-времени: {session_id}")
    return f"Встреча {start:%Y-%m-%d %H:%M}"


def note_filename(session_id: str) -> str:
    """Имя файла заметки: «Встреча 2026-12-01 12.03.md» (без двоеточий)."""
    return note_title(session_id).replace(":", ".") + ".md"


def _yaml_value(value: str | int | bool) -> str:
    """Экранирование скаляра для frontmatter (строки только при сомнении)."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, str) and (": " in value or value.startswith(("'", '"', "[", "{"))):
        return "'" + value.replace("'", "''") + "'"
    return str(value)


def frontmatter(fields: dict) -> str:
    """YAML-frontmatter заметки: простые скаляры и списки строк."""
    lines: list[str] = ["---"]
    for key, value in fields.items():
        if isinstance(value, list):
            lines.append(f"{key}:")
            lines.extend(f"  - {_yaml_value(item)}" for item in value)
        else:
            lines.append(f"{key}: {_yaml_value(value)}")
    lines.append("---")
    return "\n".join(lines)


def _wav_duration(directory: Path, session_id: str) -> float | None:
    """Длительность записи (mic, иначе monitor); None, если WAV нет."""
    for name in (f"{session_id}_mic.wav", f"{session_id}_monitor.wav"):
        path = directory / name
        if path.exists():
            try:
                with sf.SoundFile(path) as fh:
                    return fh.frames / fh.samplerate
            except (sf.LibsndfileError, RuntimeError):
                return None
    return None


def write_note(
    recordings_dir: str | Path,
    session_id: str,
    vault_dir: str | Path = DEFAULT_VAULT,
) -> Path:
    """Пишет заметку встречи в vault; возвращает путь файла.

    Реплики берутся из диаризации, иначе из транскрипта сессии (как для
    саммари); саммари вставляется, если файл уже есть. Каталог vault
    создаётся при необходимости.
    """
    start = session_datetime(session_id)
    if start is None:
        raise ValueError(f"id сессии без даты-времени: {session_id}")
    directory = Path(recordings_dir)
    utterances, _source = load_transcript_for_summary(directory, session_id)
    utterances = apply_terms_to_utterances(utterances, load_terms(directory))
    duration_s = _wav_duration(directory, session_id) or max(
        (float(u.get("end", 0.0)) for u in utterances), default=0.0
    )
    speakers = list(
        dict.fromkeys(u.get("speaker") or "" for u in utterances if u.get("speaker"))
    )

    summary_path = directory / f"{session_id}_summary.md"
    if summary_path.exists():
        summary = summary_path.read_text(encoding="utf-8").strip()
    else:
        summary = "_Саммари ещё не подготовлено._"

    imported = (directory / f"{session_id}_source.json").exists()
    fields = {
        "session": session_id,
        "date": f"{start:%Y-%m-%d %H:%M:%S}",
        "duration_min": round(duration_s / 60),
        "speakers": speakers,
        "imported": imported,
        "tags": NOTE_TAGS,
    }
    body = "\n".join(
        [
            f"# {note_title(session_id)}",
            "",
            "## Саммари",
            "",
            summary,
            "",
            "## Транскрипт",
            "",
            format_transcript(utterances),
            "",
        ]
    )
    note = frontmatter(fields) + "\n\n" + body

    vault = Path(vault_dir)
    vault.mkdir(parents=True, exist_ok=True)
    out_path = vault / note_filename(session_id)
    out_path.write_text(note, encoding="utf-8")
    return out_path
