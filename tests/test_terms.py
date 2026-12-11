"""Тесты словаря терминов: загрузка, замены, промпт-глоссарий, REST."""

import json
from pathlib import Path

from transcriber.terms import (
    apply_terms,
    apply_terms_to_utterances,
    format_glossary,
    load_term_entries,
    load_terms,
    terms_hint,
    terms_path,
)


class TestLoadTerms:
    def test_missing_file(self, tmp_path: Path):
        assert load_terms(tmp_path) == {}

    def test_broken_json(self, tmp_path: Path):
        (tmp_path / "terms.json").write_text("{битый json", encoding="utf-8")
        assert load_terms(tmp_path) == {}

    def test_not_an_object(self, tmp_path: Path):
        (tmp_path / "terms.json").write_text("[]", encoding="utf-8")
        assert load_terms(tmp_path) == {}

    def test_filters_empty_and_self_pairs(self, tmp_path: Path):
        (tmp_path / "terms.json").write_text(
            json.dumps(
                {"подгресс": "постгрес", "": "пусто", "пусто": "", "да": "ДА"}
            ),
            encoding="utf-8",
        )
        assert load_terms(tmp_path) == {"подгресс": "постгрес"}

    def test_entries_list_format(self, tmp_path: Path):
        (tmp_path / "terms.json").write_text(
            json.dumps(
                [
                    {"wrong": "подгресс", "right": "постгрес"},
                    {"wrong": "цод", "right": "ЦОД", "note": "центр обработки данных"},
                ],
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        entries = load_term_entries(tmp_path)
        assert entries[0] == {"wrong": "подгресс", "right": "постгрес"}
        assert entries[1] == {
            "wrong": "цод",
            "right": "ЦОД",
            "note": "центр обработки данных",
        }
        assert load_terms(tmp_path) == {"подгресс": "постгрес", "цод": "ЦОД"}

    def test_self_pair_with_note_is_glossary_only(self, tmp_path: Path):
        (tmp_path / "terms.json").write_text(
            json.dumps(
                [
                    {"wrong": "ЦОД", "right": "ЦОД", "note": "центр обработки данных"},
                    {"wrong": "цод", "right": "ЦОД"},  # самозамена без примечания
                ],
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        entries = load_term_entries(tmp_path)
        assert len(entries) == 1
        assert entries[0]["note"] == "центр обработки данных"

    def test_entries_deduplicated_by_wrong(self, tmp_path: Path):
        (tmp_path / "terms.json").write_text(
            json.dumps(
                [
                    {"wrong": "подгресс", "right": "постгрес"},
                    {"wrong": "подгресс", "right": "postgres"},
                ],
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        entries = load_term_entries(tmp_path)
        assert [e["right"] for e in entries] == ["постгрес"]

    def test_terms_path(self, tmp_path: Path):
        assert terms_path(tmp_path) == tmp_path / "terms.json"


class TestApplyTerms:
    def test_stem_with_suffix(self):
        terms = {"подгресс": "постгрес"}
        assert apply_terms("мы на подгрессом тестируем", terms) == \
            "мы на постгресом тестируем"
        assert apply_terms("в подгрессе нет данных", terms) == \
            "в постгресе нет данных"

    def test_preserves_capital(self):
        assert apply_terms("Подгрессом занимаемся", {"подгресс": "постгрес"}) == \
            "Постгресом занимаемся"

    def test_word_boundary_not_substring(self):
        # «гресс» не должен правиться внутри «прогресса».
        assert apply_terms("прогресс идёт", {"гресс": "прогресс"}) == "прогресс идёт"

    def test_latin_exact_word(self):
        terms = {"дебизиум": "Debezium"}
        assert apply_terms("стрим из дебизиум", terms) == "стрим из Debezium"
        # Окончание в латиницу не переносится: склонение правится отдельной строкой.
        assert apply_terms("в дебизиуме нет", terms) == "в дебизиуме нет"

    def test_latin_word_boundary(self):
        terms = {"дебизиум": "Debezium"}
        assert apply_terms("дебизиумный коннектор", terms) == "дебизиумный коннектор"

    def test_several_rules(self):
        terms = {"подгресс": "постгрес", "эрп": "ERP"}
        assert apply_terms("эрп на подгрессе", terms) == "ERP на постгресе"

    def test_empty_terms_untouched(self):
        assert apply_terms("подгрессом", {}) == "подгрессом"

    def test_self_pair_skipped(self):
        # Запись-примечание (ЦОД → ЦОД) не меняет текст.
        assert apply_terms("в ЦОДе спокойно", {"ЦОД": "ЦОД"}) == "в ЦОДе спокойно"


class TestApplyToUtterances:
    def test_applies_to_text_only(self):
        utterances = [
            {"seq": 1, "speaker": "Я", "text": "подгрессом", "start": 0.0, "end": 1.0}
        ]
        result = apply_terms_to_utterances(utterances, {"подгресс": "постгрес"})
        assert result[0]["text"] == "постгресом"
        assert result[0]["speaker"] == "Я"
        # Исходный список не изменяется.
        assert utterances[0]["text"] == "подгрессом"

    def test_empty_terms_returns_same_list(self):
        utterances = [{"seq": 1, "text": "угу"}]
        assert apply_terms_to_utterances(utterances, {}) is utterances


class TestTermsHint:
    def test_empty(self):
        assert terms_hint({}) == ""

    def test_unique_values(self):
        hint = terms_hint({"подгресс": "постгрес", "постгресс": "постгрес"})
        assert hint == "Глоссарий встречи: постгрес."

    def test_capped(self):
        terms = {f"слово{i}": f"term{i:03d} " + "x" * 20 for i in range(50)}
        hint = terms_hint(terms)
        assert len(hint) <= 500
        assert hint.startswith("Глоссарий встречи:")


class TestFormatGlossary:
    def test_only_entries_with_notes(self):
        entries = [
            {"wrong": "подгресс", "right": "постгрес"},
            {"wrong": "цод", "right": "ЦОД", "note": "центр обработки данных"},
            {"wrong": "склад", "right": "Склад", "note": "продуктовая единица"},
        ]
        assert format_glossary(entries) == (
            "- ЦОД — центр обработки данных\n- Склад — продуктовая единица"
        )

    def test_empty(self):
        assert format_glossary([]) == ""
        assert format_glossary([{"wrong": "а", "right": "б"}]) == ""
