"""Тесты саммари на httpx.MockTransport (без Ollama)."""

import json

import httpx
import pytest

from transcriber.importer import ImportCancelled
from transcriber.summary import (
    NUM_CTX_LARGE,
    NUM_CTX_SMALL,
    Summarizer,
    SummaryError,
    format_transcript,
    num_ctx_for,
    split_transcript_parts,
    summarize_session,
)


def _client(handler) -> Summarizer:
    http = httpx.Client(transport=httpx.MockTransport(handler))
    return Summarizer(base_url="http://ollama.test/", client=http)


def test_format_transcript_with_timestamps():
    utterances = [
        {"speaker": "Я", "text": "начнём", "start": 65.0},
        {"speaker": "SPEAKER_00", "text": "давай", "start": 70.2},
        {"speaker": "Я", "text": "", "start": 71.0},  # пустая реплика пропускается
    ]
    assert format_transcript(utterances) == "[01:05] Я: начнём\n[01:10] SPEAKER_00: давай"


def test_num_ctx_adapts_to_transcript_size():
    short = [{"speaker": "Я", "text": "коротко", "start": 0.0}]
    assert num_ctx_for(short) == NUM_CTX_SMALL
    long_utterances = [
        {"speaker": "Я", "text": "слово " * 5000, "start": 0.0},
    ]
    assert num_ctx_for(long_utterances) == NUM_CTX_LARGE


def _utterance(chars: int, start: float = 0.0) -> dict:
    words = "слово " * (chars // 6)
    return {"speaker": "SPEAKER_00", "text": words.strip(), "start": start}


def test_split_transcript_parts_respects_budget():
    parts = split_transcript_parts([_utterance(20000, start=float(i)) for i in range(6)])
    assert len(parts) > 1
    for part in parts:
        assert len(format_transcript(part)) <= 12000 * 3
    # Порядок реплик сохранён, дублирования нет.
    all_utts = [u for part in parts for u in part]
    assert len(all_utts) == 6
    assert [u["start"] for u in all_utts] == sorted(u["start"] for u in all_utts)


def test_split_transcript_parts_single_part_and_empty_skipped():
    small = [_utterance(100, start=1.0)]
    assert split_transcript_parts(small) == [small]
    assert split_transcript_parts(
        [_utterance(50, start=0.0), {"speaker": "Я", "text": "", "start": 1.0}]
    ) == [[_utterance(50, start=0.0)]]


def test_summarize_session_map_reduce_for_long_transcript(tmp_path):
    """Длинная расшифровка: суммирование по фрагментам + объединение."""
    session_id = "20261201-120312-a1b2c3d4"
    # 3 фрагмента: по одной реплике на фрагмент, каждая ~20k символов.
    utterances = [_utterance(20000, start=float(i) * 60) for i in range(3)]
    calls: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        calls.append(payload)
        system = payload["messages"][0]["content"]
        if "Объедини" in system:
            return httpx.Response(
                200, json={"message": {"role": "assistant", "content": "ИТОГ"}}
            )
        return httpx.Response(
            200,
            json={"message": {"role": "assistant", "content": f"часть-{len(calls)}"}},
        )

    with _client(handler) as summarizer:
        out = summarize_session(
            tmp_path,
            session_id,
            utterances=utterances,
            source="diar",
            summarizer=summarizer,
        )

    assert out.name == f"{session_id}_summary.md"
    assert len(calls) == 4  # 3 фрагмента + объединение
    part_systems = [c["messages"][0]["content"] for c in calls[:3]]
    assert "фрагмент 1 из 3" in part_systems[0]
    assert "фрагмент 3 из 3" in part_systems[2]
    # Фрагменты — контекст 16384; объединение — 8192 (без XL-вытеснения на CPU).
    assert all(c["options"]["num_ctx"] == NUM_CTX_LARGE for c in calls[:3])
    assert calls[3]["options"]["num_ctx"] == NUM_CTX_SMALL
    # В объединение ушли частичные резюме всех фрагментов.
    combine_user = calls[3]["messages"][1]["content"]
    assert "часть-1" in combine_user and "часть-3" in combine_user
    assert out.read_text(encoding="utf-8").strip() == "ИТОГ"


def test_summarize_long_cancelled_between_fragments(tmp_path):
    """Отмена между фрагментами map-reduce: второй запрос не отправляется."""
    session_id = "20261201-120312-a1b2c3d4"
    utterances = [_utterance(20000, start=float(i) * 60) for i in range(3)]
    calls: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(json.loads(request.content))
        return httpx.Response(
            200, json={"message": {"role": "assistant", "content": "часть"}}
        )

    count = 0

    def check_cancelled() -> None:
        nonlocal count
        count += 1
        if count > 2:  # сессия и первый фрагмент прошли — потом отмена
            raise ImportCancelled("импорт отменён")

    with _client(handler) as summarizer, pytest.raises(ImportCancelled):
        summarize_session(
            tmp_path,
            session_id,
            utterances=utterances,
            source="diar",
            summarizer=summarizer,
            check_cancelled=check_cancelled,
        )

    assert len(calls) == 1  # только первый фрагмент
    assert not (tmp_path / f"{session_id}_summary.md").exists()


def test_summarize_session_single_shot_short_transcript(tmp_path):
    session_id = "20261201-120312-a1b2c3d4"
    utterances = [{"speaker": "Я", "text": "обсудим релиз", "start": 0.0}]
    calls: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={"message": {"role": "assistant", "content": "## Участники\n- Я"}},
        )

    with _client(handler) as summarizer:
        out = summarize_session(
            tmp_path,
            session_id,
            utterances=utterances,
            source="diar",
            summarizer=summarizer,
        )
    assert len(calls) == 1  # короткая расшифровка — один запрос
    assert "Участники" in calls[0]["messages"][0]["content"]
    assert out.name == f"{session_id}_summary.md"


def test_summarize_sends_prompt_and_transcript():
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["payload"] = json.loads(request.content)
        return httpx.Response(
            200, json={"message": {"role": "assistant", "content": "## Участники\n- Я"}}
        )

    with _client(handler) as summarizer:
        result = summarizer.summarize(
            [{"speaker": "Я", "text": "обсудим релиз", "start": 0.0}]
        )

    assert result == "## Участники\n- Я"
    assert captured["url"] == "http://ollama.test/api/chat"
    payload = captured["payload"]
    assert payload["model"] == "qwen3:8b"
    assert payload["stream"] is False
    assert payload["think"] is False
    assert payload["options"]["num_ctx"] in (NUM_CTX_SMALL, NUM_CTX_LARGE)
    assert payload["messages"][0]["role"] == "system"
    assert "## Участники" in payload["messages"][0]["content"]
    assert payload["messages"][1]["content"] == "[00:00] Я: обсудим релиз"


def test_summarize_strips_thinking_block():
    def handler(request: httpx.Request) -> httpx.Response:
        content = "\x3cthink\x3eпользователь хочет резюме\x3c/think\x3e\n## Темы\n- релиз"
        return httpx.Response(200, json={"message": {"role": "assistant", "content": content}})

    with _client(handler) as summarizer:
        assert summarizer.summarize([]) == "## Темы\n- релиз"


def test_ollama_errors_are_clear():
    def timeout_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectTimeout("медленный", request=request)

    with _client(timeout_handler) as s, pytest.raises(SummaryError, match="Таймаут"):
        s.summarize([])

    def connect_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    with _client(connect_handler) as s, pytest.raises(SummaryError, match="Нет соединения"):
        s.summarize([])

    def http_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"error": "model not found"})

    with _client(http_handler) as s, pytest.raises(SummaryError) as excinfo:
        s.summarize([])
    assert "500" in str(excinfo.value)
    assert "model not found" in str(excinfo.value)


def test_empty_or_malformed_responses():
    def empty_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"message": {"role": "assistant", "content": ""}})

    with _client(empty_handler) as s, pytest.raises(SummaryError, match="пустое резюме"):
        s.summarize([])

    def malformed_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"done": True})

    with _client(malformed_handler) as s, pytest.raises(SummaryError, match="нет текста"):
        s.summarize([])

    def non_json_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text="<html>oops</html>")

    with _client(non_json_handler) as s, pytest.raises(SummaryError, match="не-JSON"):
        s.summarize([])


def test_summarize_session_applies_terms_and_glossary(tmp_path):
    """Замены правят реплики, примечания попадают в системный промпт глоссарием."""
    session_id = "20261201-120312-a1b2c3d4"
    (tmp_path / "terms.json").write_text(
        json.dumps(
            [
                {"wrong": "подгресс", "right": "постгрес"},
                {"wrong": "кб", "right": "КБ", "note": "конструкторское бюро"},
                {"wrong": "ЦОД", "right": "ЦОД", "note": "центр обработки данных"},
            ],
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    utterances = [{"speaker": "Я", "text": "обсудили подгрессом кб и цод", "start": 0.0}]
    calls: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(json.loads(request.content))
        return httpx.Response(
            200, json={"message": {"role": "assistant", "content": "ИТОГ"}}
        )

    with _client(handler) as summarizer:
        summarize_session(
            tmp_path, session_id, utterances=utterances, summarizer=summarizer
        )

    system = calls[0]["messages"][0]["content"]
    user = calls[0]["messages"][1]["content"]
    # Замена с отличающимся написанием сработала.
    assert "постгресом" in user
    # Пары-глоссарий (самозамена с примечанием) текст не меняют.
    assert "кб" in user and "цод" in user
    assert "Глоссарий" in system
    assert "конструкторское бюро" in system
    assert "центр обработки данных" in system
