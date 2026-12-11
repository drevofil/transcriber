"""Тесты заметки Obsidian: разбор id, frontmatter, сборка заметки."""

import json
import re
from datetime import datetime

import numpy as np
import pytest
import soundfile as sf

from transcriber.notes import (
    frontmatter,
    note_filename,
    note_title,
    session_datetime,
    write_note,
)

# ---------- разбор id и имена ----------

def test_session_datetime():
    assert session_datetime("20261201-120312-a3f9c2d1") == datetime(2026, 12, 1, 12, 3, 12)
    assert session_datetime("20261208-140532") == datetime(2026, 12, 8, 14, 5, 32)
    assert session_datetime("мусор") is None


def test_note_title_and_filename():
    assert note_title("20261201-120312-a3f9c2d1") == "Встреча 2026-12-01 12:03"
    assert note_filename("20261201-120312-a3f9c2d1") == "Встреча 2026-12-01 12.03.md"
    with pytest.raises(ValueError, match="без даты-времени"):
        note_title("мусор")


# ---------- frontmatter ----------

def test_frontmatter_scalars_and_lists():
    text = frontmatter(
        {
            "session": "20261201-120312-x",
            "duration_min": 77,
            "imported": True,
            "speakers": ["SPEAKER_00", "Я"],
            "tags": ["встреча"],
        }
    )
    assert text == (
        "---\n"
        "session: 20261201-120312-x\n"
        "duration_min: 77\n"
        "imported: true\n"
        "speakers:\n"
        "  - SPEAKER_00\n"
        "  - Я\n"
        "tags:\n"
        "  - встреча\n"
        "---"
    )


def test_frontmatter_escapes_colon():
    text = frontmatter({"title": "Запись: вариант"})
    assert text == '---\ntitle: \'Запись: вариант\'\n---'


# ---------- сборка заметки ----------

def _session_files(tmp_path, session_id: str, *, with_summary: bool) -> None:
    (tmp_path / f"{session_id}_transcript.jsonl").write_text(
        "\n".join(
            json.dumps(u, ensure_ascii=False)
            for u in [
                {"seq": 1, "channel": "mic", "speaker": "Я", "text": "начнём встречу", "start": 0.0, "end": 1.0},
                {
                    "seq": 2,
                    "channel": "monitor",
                    "speaker": "SPEAKER_00",
                    "text": "покажу схему",
                    "start": 5.0,
                    "end": 7.0,
                },
            ]
        ),
        encoding="utf-8",
    )
    data = np.zeros((32000, 1), dtype=np.int16)
    sf.write(tmp_path / f"{session_id}_mic.wav", data, 16000, subtype="PCM_16")
    if with_summary:
        (tmp_path / f"{session_id}_summary.md").write_text(
            "## Участники\n- Я, SPEAKER_00", encoding="utf-8"
        )


def test_write_note_full(tmp_path):
    session_id = "20261201-120312-a3f9c2d1"
    _session_files(tmp_path, session_id, with_summary=True)
    vault = tmp_path / "vault"

    out = write_note(tmp_path, session_id, vault_dir=vault)
    assert out == vault / "Встреча 2026-12-01 12.03.md"
    text = out.read_text(encoding="utf-8")
    # Frontmatter: дата, длительность из WAV (2 с → 0 мин), спикеры по порядку.
    assert "session: 20261201-120312-a3f9c2d1" in text
    assert "date: 2026-12-01 12:03:12" in text
    assert "duration_min: 0" in text
    assert "  - Я" in text and "  - SPEAKER_00" in text
    assert "imported: false" in text
    assert re.search(r"tags:\n  - встреча", text)
    # Тело: заголовок, саммари, транскрипт.
    assert "# Встреча 2026-12-01 12:03" in text
    assert "## Участники\n- Я, SPEAKER_00" in text
    assert "[00:00] Я: начнём встречу" in text
    assert "[00:05] SPEAKER_00: покажу схему" in text


def test_write_note_without_summary(tmp_path):
    session_id = "20261201-120312-a3f9c2d1"
    _session_files(tmp_path, session_id, with_summary=False)
    out = write_note(tmp_path, session_id, vault_dir=tmp_path / "vault")
    text = out.read_text(encoding="utf-8")
    assert "_Саммари ещё не подготовлено._" in text


def test_write_note_duration_falls_back_to_utterances(tmp_path):
    session_id = "20261201-120312-a3f9c2d1"
    (tmp_path / f"{session_id}_transcript.jsonl").write_text(
        json.dumps({"seq": 1, "speaker": "Я", "text": "реплика", "start": 0.0, "end": 125.0}, ensure_ascii=False),
        encoding="utf-8",
    )
    out = write_note(tmp_path, session_id, vault_dir=tmp_path / "vault")
    assert "duration_min: 2" in out.read_text(encoding="utf-8")


def test_write_note_imported_flag(tmp_path):
    session_id = "20261201-120312-a3f9c2d1"
    _session_files(tmp_path, session_id, with_summary=False)
    (tmp_path / f"{session_id}_source.json").write_text(
        json.dumps({"id": session_id, "imported": True}), encoding="utf-8"
    )
    out = write_note(tmp_path, session_id, vault_dir=tmp_path / "vault")
    assert "imported: true" in out.read_text(encoding="utf-8")


def test_write_note_bad_session_id(tmp_path):
    with pytest.raises(ValueError, match="без даты-времени"):
        write_note(tmp_path, "мусор", vault_dir=tmp_path / "vault")
