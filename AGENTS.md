# AGENTS.md — контекст проекта transcriber

Локальный транскрибатор встреч: захват PipeWire (микрофон + монитор системного
звука) → Silero VAD → faster-whisper (NVIDIA GPU или CPU) → веб-интерфейс
(FastAPI + WS на localhost:8765) → диаризация pyannote (в общем окружении,
воркер субпроцессом) → саммари Ollama Qwen3 8B → заметки Obsidian.
Импорт внешних записей работает без живого захвата (в т.ч. на macOS, CPU).

**Текущее состояние работ и точка продолжения — файл `PLAN.md`.** Читай его
раздел «Состояние» в начале работы.

## Структура

- `src/transcriber/` — код: `capture.py` (pw-record/parecord), `vad.py`
  (Silero), `asr.py` (faster-whisper), `pipeline.py` (MeetingSession),
  `server.py` (REST + WS), `diarize.py` + `diarize_worker.py` (pyannote),
  `transcribe.py` (офлайн-расшифровка), `summary.py` (Ollama), `merge.py`,
  `importer.py`, `notes.py`, `terms.py`, `cuda_setup.py` (cublas).
- `web/index.html` — одностраничный UI.
- `scripts/` — smoke-тесты по частям системы (`smoke_gpu.py`,
  `smoke_capture.py`, `smoke_live.py`, `download_models.py`).
- `tests/` — pytest; общие фейки в `tests/fakes.py`; аудио-фикстура
  `tests/fixtures/jfk.flac`.

## Команды

- `uv sync` — зависимости (uv, не pip). Не запускать параллельно с другим uv.
- `uv run pytest -q` — юнит-тесты; `uv run pytest -m gpu` — реальный GPU-тест.
- `uv run ruff check src scripts tests` — линтер.
- `uv run transcriber serve` — приложение на http://127.0.0.1:8765
- `uv run python scripts/smoke_live.py` — живая транскрибация в терминале (Ctrl+C).

## Ловушки (проверено на этом железе)

- `av` закреплена `>=11,<14.3`: у 14.3+ нет wheels cp312, свежие несовместимы
  с faster-whisper 1.2.1.
- `pw-record` не поддерживает `--file-format`; вывод в `-` — сырые s16-сэмплы.
- Blackwell: INT8 недоступен, только fp16; CTranslate2 ≥ 4.9.1.
- cublas из pip подгружается через `cuda_setup.preload_nvidia_libs()`.
- Гейтированные модели pyannote: HF-токен + принятые условия трёх репозиториев
  (см. README «Доступ к моделям»).
- pytest по умолчанию исключает маркеры `gpu/audio/network/ollama/slow`.

## Соглашения

- Комментарии, UI и документация — на русском, без двуязычных вставок в скобках.
- Каждый модуль сопровождается тестами; тяжёлые тесты — под маркерами.
- Фаза завершается: тесты зелёные → обновлён чек-лист и «Состояние» в PLAN.md →
  git commit.
- Хрупкие знание об окружении добавлять в раздел handoff в PLAN.md.
- Репозиторий — публичный: никаких корпоративных названий, адресов и реальных
  данных встреч в коде, тестах и документации.
