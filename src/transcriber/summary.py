"""Саммари встречи: расшифровка → локальный LLM (Ollama).

Расшифровка не покидает машину: POST /api/chat локальной Ollama, модель
qwen3:8b. Резюме структурированное: участники, темы, решения, задачи.
num_ctx задаётся явно: дефолт Ollama (4096) не вмещает транскрипт часовой
встречи.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any, Self

import httpx

from .pipeline import read_transcript
from .terms import apply_terms_to_utterances, format_glossary, load_term_entries

DEFAULT_BASE_URL = "http://127.0.0.1:11434"
DEFAULT_MODEL = "qwen3:8b"

# Часовая встреча — порядка 10–12 тыс. токенов расшифровки. KV-кэш для 16384
# не влезает в 8 ГБ VRAM целиком (ollama уводит четверть слоёв на CPU), поэтому
# контекст выбирается по объёму расшифровки: 8192 полностью на GPU для встреч
# до ~40 мин, 16384 — с частичным offload. Контекст выше 16384 (проверено на
# 77-минутной встрече фазы 4а: 32768 → 4-5 слоёв на GPU) даёт генерацию
# 0.7 токена/с на CPU — саммари не укладывается ни в какой таймаут, поэтому
# длинная расшифровка не «дожимается» большим контекстом, а режется на
# фрагменты (map-reduce): каждый фрагмент суммируется отдельно на обычной
# скорости, частичные резюме объединяются итоговым запросом.
NUM_CTX_SMALL = 8192
NUM_CTX_LARGE = 16384
# Приблизительная оценка: на русский LLM-токен приходится ~3 символа.
_CHARS_PER_TOKEN = 3
# Запас на ответ модели и системный промпт.
_OUTPUT_MARGIN_TOKENS = 2048
# Фрагмент длинной расшифровки: ~12000 токенов, чтобы промпт фрагмента
# (системный промпт + текст) укладывался в 16384 с запасом на ответ.
PART_MAX_CHARS = 12000 * _CHARS_PER_TOKEN


def prompt_tokens_for(utterances: list[dict]) -> int:
    """Оценка числа токенов расшифровки."""
    return len(format_transcript(utterances)) // _CHARS_PER_TOKEN


def fits_single_shot(utterances: list[dict]) -> bool:
    """Расшифровка укладывается в один запрос к Ollama (контекст 16384)."""
    return prompt_tokens_for(utterances) + _OUTPUT_MARGIN_TOKENS <= NUM_CTX_LARGE


def num_ctx_for(utterances: list[dict]) -> int:
    """Контекст Ollama по объёму расшифровки."""
    budget = prompt_tokens_for(utterances) + _OUTPUT_MARGIN_TOKENS
    if budget <= NUM_CTX_SMALL:
        return NUM_CTX_SMALL
    return NUM_CTX_LARGE


REQUEST_TIMEOUT_S = 600.0
CONNECT_TIMEOUT_S = 10.0

# Страховка: qwen3 в ответе может вернуть блок размышлений, который модель
# старых версий выдаёт даже при think: false. Теги в шаблоне записаны через
# escape-последовательности: литеральные теги в исходнике нежизнеспособны.
THINK_TAG_RE = re.compile("\x3cthink\x3e.*?\x3c/think\x3e", re.DOTALL)

SYSTEM_PROMPT = """\
Ты — ассистент для анализа расшифровок совещаний и переговоров.
На основе расшифровки разговора составь структурированное резюме на русском языке.

Формат ответа:

## Участники
- Перечисли всех участников (по меткам спикеров), кратко указав их роль, если она понятна из контекста.

## Темы обсуждения
- Перечисли основные темы, которые обсуждались.

## Ключевые решения
- Перечисли конкретные решения, которые были приняты.

## Задачи и поручения
- Перечисли задачи с указанием ответственного (спикера), если это можно определить.

Если какой-то раздел не применим (например, не было явных решений), напиши «Не выявлено».
Отвечай кратко и по существу. Не выдумывай информацию, которой нет в расшифровке.\
"""

PART_SYSTEM_PROMPT = """\
Ты — ассистент для анализа расшифровок совещаний и переговоров.
Ниже — фрагмент {part} из {total} полной расшифровки встречи. Резюмируй только
этот фрагмент; с фрагментами в целом никаких выводов не делай.

Формат ответа:

## Темы обсуждения
- Основные темы фрагмента.

## Ключевые решения
- Конкретные решения, принятые в фрагменте.

## Задачи и поручения
- Задачи с указанием ответственного (спикера), если это можно определить.

Если раздел не применим, напиши «Не выявлено». Отвечай кратко: 3–7 пунктов на
раздел, без пересказа хода беседы. Не выдумывай информацию.\
"""

COMBINE_SYSTEM_PROMPT = """\
Ты — ассистент для анализа расшифровок совещаний и переговоров.
Ниже — частичные резюме фрагментов одной длинной встречи, по порядку.
Объедини их в единое итоговое резюме встречи.

Формат ответа:

## Участники
- Все участники (по меткам спикеров), кратко указав роль, если она понятна.

## Темы обсуждения
- Основные темы встречи (без повторов между фрагментами).

## Ключевые решения
- Конкретные решения, принятые на встрече.

## Задачи и поручения
- Задачи с указанием ответственного (спикера), если это можно определить.

Убирай дубли между фрагментами, но сохраняй все конкретные решения и задачи.
Если какой-то раздел не применим, напиши «Не выявлено». Не выдумывай
информацию, которой нет в резюме фрагментов.\
"""


class SummaryError(Exception):
    """Ошибка обращения к Ollama: сеть, таймаут или некорректный ответ."""


def load_speaker_map(
    directory: str | Path, session_id: str, source: str
) -> dict[str, str]:
    """Карта спикеров {id}_speakers.json для источника (diar); пусто если нет.

    Файл {"diar": {"SPEAKER_00": "Андрей"}} — карта переименования меток
    диаризации в имена участников.
    """
    path = Path(directory) / f"{session_id}_speakers.json"
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    mapping = data.get(source) if isinstance(data, dict) else None
    return mapping if isinstance(mapping, dict) else {}


def apply_speaker_map(
    utterances: list[dict], mapping: dict[str, str]
) -> list[dict]:
    """Переименовывает спикеров по карте; исходные реплики не меняются."""
    if not mapping:
        return utterances
    for row in utterances:
        speaker = row.get("speaker")
        if speaker in mapping:
            row["speaker"] = mapping[speaker]
    return utterances


def load_transcript_for_summary(directory: str | Path, session_id: str) -> tuple[list[dict], str]:
    """Реплики для саммари: диаризация, иначе транскрипт сессии.

    Диаризация предпочтительнее: спикеры дают LLM контекст. Карта
    переименования спикеров применяется к diar-репликам.
    """
    base = Path(directory)
    for suffix, source in (
        ("_diar_transcript.jsonl", "diar"),
        ("_transcript.jsonl", "live"),
    ):
        path = base / f"{session_id}{suffix}"
        if path.exists():
            utterances = read_transcript(path)
            apply_speaker_map(utterances, load_speaker_map(base, session_id, source))
            return utterances, source
    raise FileNotFoundError(f"нет транскрипта записи {session_id}")


def write_summary(directory: str | Path, session_id: str, content: str) -> Path:
    """Пишет саммари в {id}_summary.md; возвращает путь."""
    out_path = Path(directory) / f"{session_id}_summary.md"
    out_path.write_text(content + "\n", encoding="utf-8")
    return out_path


def summarize_session(
    recordings_dir: str | Path,
    session_id: str,
    *,
    utterances: list[dict] | None = None,
    source: str | None = None,
    term_entries: list[dict] | None = None,
    summarizer: Summarizer | None = None,
    progress: Callable[[str], None] = lambda msg: None,
    check_cancelled: Callable[[], None] = lambda: None,
) -> Path:
    """Саммари сохранённой записи; пишет {id}_summary.md.

    utterances/source передаются, когда реплики уже выбраны вызывающим кодом
    (например, из памяти текущей сессии); иначе берётся лучший файл
    транскрипта. Словарь терминов (recordings/terms.json) применяется к
    репликам до запроса, примечания записей уходят в системный промпт
    глоссарием; term_entries переопределяет файл для тестов. Длинная
    расшифровка (не влезает в контекст 16384) саммаризируется
    по фрагментам (summarize_long). summarizer передаётся тестами
    (MockTransport); иначе создаётся клиент локальной Ollama по умолчанию.
    check_cancelled вызывается до запросов и между фрагментами; возбуждает
    исключение, если импорт отменён.
    """
    directory = Path(recordings_dir)
    if utterances is None:
        utterances, source = load_transcript_for_summary(directory, session_id)
    # Словарь применяется до оценки контекста: замены меняют объём текста.
    if term_entries is None:
        term_entries = load_term_entries(directory)
    terms = {entry["wrong"]: entry["right"] for entry in term_entries}
    utterances = apply_terms_to_utterances(utterances, terms)
    glossary = format_glossary(term_entries)
    progress(f"источник: {source}, реплик: {len(utterances)}")
    owns_summarizer = summarizer is None
    summarizer = summarizer or Summarizer()
    try:
        check_cancelled()
        if fits_single_shot(utterances):
            content = summarizer.summarize(utterances, glossary=glossary)
        else:
            content = summarizer.summarize_long(
                utterances, glossary=glossary, progress=progress, check_cancelled=check_cancelled
            )
    finally:
        if owns_summarizer:
            summarizer.close()
    check_cancelled()  # отмена до записи итогового саммари
    out_path = write_summary(directory, session_id, content)
    progress(f"готово: {out_path.name}")
    return out_path


def format_transcript(utterances: list[dict]) -> str:
    """Транскрипт в текст для LLM: [мм:сс] Спикер: текст."""
    lines = []
    for utterance in utterances:
        seconds = int(float(utterance.get("start", 0.0)))
        stamp = f"{seconds // 60:02d}:{seconds % 60:02d}"
        speaker = utterance.get("speaker") or "?"
        text = str(utterance.get("text", "")).strip()
        if text:
            lines.append(f"[{stamp}] {speaker}: {text}")
    return "\n".join(lines)


def _error_detail(resp: httpx.Response) -> str:
    text = resp.text.strip()
    if not text:
        return "(пустое тело ответа)"
    try:
        parsed = resp.json()
    except json.JSONDecodeError:
        return text[:300]
    if isinstance(parsed, dict):
        for key in ("error", "message", "detail"):
            value = parsed.get(key)
            if isinstance(value, str) and value:
                return value
    return text[:300]


def split_transcript_parts(
    utterances: list[dict], max_chars: int = PART_MAX_CHARS
) -> list[list[dict]]:
    """Режет расшифровку на фрагменты ≤ max_chars по границам реплик.

    Фрагменты идут по порядку, реплики не дублируются; пустые реплики
    пропускаются (в запрос они всё равно не попадают).
    """
    parts: list[list[dict]] = []
    current: list[dict] = []
    current_chars = 0
    for utterance in utterances:
        text = str(utterance.get("text", "")).strip()
        if not text:
            continue
        speaker = utterance.get("speaker") or "?"
        seconds = int(float(utterance.get("start", 0.0)))
        line_chars = len(f"[{seconds // 60:02d}:{seconds % 60:02d}] {speaker}: {text}")
        if current and current_chars + line_chars > max_chars:
            parts.append(current)
            current, current_chars = [], 0
        current.append(utterance)
        current_chars += line_chars
    if current:
        parts.append(current)
    return parts


class Summarizer:
    """Клиент локальной Ollama; один экземпляр переиспользуется."""

    def __init__(
        self,
        base_url: str = DEFAULT_BASE_URL,
        *,
        model: str = DEFAULT_MODEL,
        client: httpx.Client | None = None,
        timeout: float = REQUEST_TIMEOUT_S,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self._owns_client = client is None
        self._client = client or httpx.Client(
            timeout=httpx.Timeout(timeout, connect=CONNECT_TIMEOUT_S)
        )

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def summarize(self, utterances: list[dict], glossary: str = "") -> str:
        """POST /api/chat: системный промпт + расшифровка; возвращает резюме."""
        return self._chat(
            SYSTEM_PROMPT,
            format_transcript(utterances),
            num_ctx_for(utterances),
            glossary=glossary,
        )

    def summarize_long(
        self,
        utterances: list[dict],
        *,
        glossary: str = "",
        progress: Callable[[str], None] = lambda msg: None,
        check_cancelled: Callable[[], None] = lambda: None,
    ) -> str:
        """Иерархическое саммари длинной расшифровки (map-reduce).

        Расшифровка режется на фрагменты ≤ PART_MAX_CHARS; каждый суммируется
        отдельным запросом (контекст 16384, основная скорость на GPU), частичные
        резюме объединяются итоговым запросом. check_cancelled вызывается между
        фрагментами; запросы к Ollama занимают минуты, отменять их надо заранее.
        """
        parts = split_transcript_parts(utterances)
        progress(f"длинная расшифровка: {len(parts)} фрагментов")
        partial: list[str] = []
        for i, part in enumerate(parts, start=1):
            check_cancelled()  # между фрагментами: запрос к Ollama — минуты
            progress(f"фрагмент {i}/{len(parts)}")
            summary = self._chat(
                PART_SYSTEM_PROMPT.format(part=i, total=len(parts)),
                format_transcript(part),
                NUM_CTX_LARGE,
                glossary=glossary,
            )
            partial.append(f"## Фрагмент {i} из {len(parts)}\n\n{summary}")
        check_cancelled()
        progress("объединение фрагментов")
        return self._chat(
            COMBINE_SYSTEM_PROMPT,
            "\n\n".join(partial),
            NUM_CTX_SMALL,
            glossary=glossary,
        )

    def _chat(self, system: str, user: str, num_ctx: int, glossary: str = "") -> str:
        """POST /api/chat с одним запросом; общая обработка ошибок и ответа."""
        if glossary:
            system += (
                "\n\nГлоссарий (имена компаний и аббревиатуры, используй эти"
                f" значения):\n{glossary}"
            )
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "stream": False,
            "think": False,  # qwen3: без блока размышлений в ответе
            "options": {"temperature": 0.3, "num_ctx": num_ctx},
        }
        url = f"{self.base_url}/api/chat"
        try:
            resp = self._client.post(url, json=payload)
        except httpx.TimeoutException as exc:
            raise SummaryError(f"Таймаут Ollama ({url})") from exc
        except httpx.ConnectError as exc:
            raise SummaryError(
                f"Нет соединения с Ollama ({self.base_url}): {exc}"
            ) from exc
        except httpx.RequestError as exc:
            raise SummaryError(f"Ошибка сети при запросе к Ollama: {exc}") from exc

        if not resp.is_success:
            raise SummaryError(f"Ollama ошибка {resp.status_code}: {_error_detail(resp)}")
        try:
            body = resp.json()
        except json.JSONDecodeError as exc:
            raise SummaryError(f"Ollama вернула не-JSON: {resp.text[:200]}") from exc
        try:
            content = str(body["message"]["content"])
        except (KeyError, TypeError) as exc:
            raise SummaryError(f"В ответе Ollama нет текста: {json.dumps(body)[:200]}") from exc
        content = THINK_TAG_RE.sub("", content).strip()
        if not content:
            raise SummaryError("Ollama вернула пустое резюме")
        return content
