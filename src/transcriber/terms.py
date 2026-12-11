"""Словарь терминов: исправление типовых ошибок распознавания и глоссарий.

Файл recordings/terms.json — список записей «как услышал → как правильно»,
опционально с примечанием для LLM:

    [
      {"wrong": "подгресс", "right": "постгрес"},
      {"wrong": "цод", "right": "ЦОД", "note": "центр обработки данных"}
    ]

Применение:
- замены работают при саммаризации и заметке (исходный транскрипт не
  изменяется);
- правильные названия подмешиваются в промпт Whisper на время записи;
- примечания уходят только в системный промпт саммари: Whisper — декодер
  аудио, определения в initial_prompt ему бесполезны и вредны.
Старый формат файла (объект «случающееся → правильное») читается как записи
без примечаний.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

TERMS_FILENAME = "terms.json"

# Верхний предел промпта-глоссария: initial_prompt Whisper ~224 токена,
# остальное оставляем контексту прошлых реплик (prompt_context_chars).
HINT_MAX_CHARS = 500

# Латиница в «правильном» слове меняет режим замены (см. apply_terms).
_LATIN_RE = re.compile(r"[a-zA-Z]")


def terms_path(directory: str | Path) -> Path:
    return Path(directory) / TERMS_FILENAME


def _clean_entry(item: dict) -> dict | None:
    """Валидная запись словаря или None.

    Бракуются пустые стороны и самозамена без примечания; самозамена с
    примечанием («ЦОД» → «ЦОД», note: «центр обработки данных») — валидная
    запись: замены не даёт, но попадает в глоссарий саммари.
    """
    wrong = str(item.get("wrong", "")).strip()
    right = str(item.get("right", "")).strip()
    note = str(item.get("note", "")).strip()
    if not wrong or not right:
        return None
    if wrong.lower() == right.lower() and not note:
        return None
    entry: dict = {"wrong": wrong, "right": right}
    if note:
        entry["note"] = note
    return entry


def load_term_entries(directory: str | Path) -> list[dict]:
    """Записи словаря; нет файла, битый JSON или не то содержимое — пустой список."""
    try:
        data = json.loads(terms_path(directory).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    if isinstance(data, dict):
        # Старый формат: {"услышанное": "правильное"}.
        items = [{"wrong": k, "right": v} for k, v in data.items()]
    elif isinstance(data, list):
        items = [item for item in data if isinstance(item, dict)]
    else:
        return []
    entries: list[dict] = []
    seen: set[str] = set()
    for item in items:
        entry = _clean_entry(item)
        if entry is None or entry["wrong"].lower() in seen:
            continue
        seen.add(entry["wrong"].lower())
        entries.append(entry)
    return entries


def load_terms(directory: str | Path) -> dict[str, str]:
    """Пары «услышанное → правильное» из записей (для замен)."""
    return {entry["wrong"]: entry["right"] for entry in load_term_entries(directory)}


def format_glossary(entries: list[dict]) -> str:
    """Блок глоссария для системного промпта саммари; без примечаний — пусто."""
    lines = [
        f"- {entry['right']} — {entry['note']}"
        for entry in entries
        if entry.get("note")
    ]
    return "\n".join(lines)


def terms_hint(terms: dict[str, str]) -> str:
    """Правильные названия одним списком для initial_prompt Whisper.

    Уникальные значения, суммарная длина ограничена HINT_MAX_CHARS.
    """
    if not terms:
        return ""
    words: list[str] = []
    total = len("Глоссарий встречи: .")
    for value in dict.fromkeys(terms.values()):
        chunk = len(value) + (2 if words else 0)
        if total + chunk > HINT_MAX_CHARS:
            break
        words.append(value)
        total += chunk
    if not words:
        return ""
    return f"Глоссарий встречи: {', '.join(words)}."


def _replace_stem(text: str, wrong: str, right: str) -> str:
    """Основа с переносом окончания: «подгресс» → «постгрес» правит
    и «подгрессом», и «подгресса» — все падежи одним правилом."""
    pattern = re.compile(r"(?<!\w)" + re.escape(wrong) + r"([а-яё]*)", re.IGNORECASE)

    def sub(match: re.Match[str]) -> str:
        repl = right + match.group(1).lower()
        # Заглавная в тексте (начало реплики) сохраняется.
        if match.group(0)[0].isupper():
            repl = repl[0].upper() + repl[1:]
        return repl

    return pattern.sub(sub, text)


def _replace_word(text: str, wrong: str, right: str) -> str:
    """Точная замена целого слова: окончание в латиницу не переносится."""
    pattern = re.compile(r"(?<!\w)" + re.escape(wrong) + r"(?!\w)", re.IGNORECASE)
    return pattern.sub(right, text)


def apply_terms(text: str, terms: dict[str, str]) -> str:
    """Замены по границам слов; регистр первой буквы сохраняется.

    Замена кириллицей — по основе с окончанием, латиницей или
    аббревиатурой — точная замена целого слова («в дебизиуме» останется
    без изменений, форму надо внести в словарь отдельной строкой).
    """
    for wrong, right in terms.items():
        if wrong.lower() == right.lower():
            continue  # запись-примечание: замены нет, идёт только в глоссарий
        if _LATIN_RE.search(right):
            text = _replace_word(text, wrong, right)
        else:
            text = _replace_stem(text, wrong, right)
    return text


def apply_terms_to_utterances(
    utterances: list[dict], terms: dict[str, str]
) -> list[dict]:
    """Копии реплик с исправленным текстом; пустой словарь — исходный список."""
    if not terms:
        return utterances
    return [{**u, "text": apply_terms(str(u.get("text", "")), terms)} for u in utterances]
