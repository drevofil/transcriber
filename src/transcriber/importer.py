"""Импорт внешних записей встреч в каталог recordings/.

Запись приходит файлом или каталогом файлов-частей («Запись встречи 01.12.2026
12_03_12.webm»): каталог = одна встреча, файлы внутри — части по порядку имён;
одиночный файл — отдельная встреча. ffmpeg в системе нет, конвертация — PyAV:
декод аудио-дорожки → ресемплинг в mono 16 кГц s16 → конкатенация частей в
recordings/{id}_monitor.wav. Дата-время встречи берётся из имени первого файла,
id сессии — дата-время + uuid-суффикс. Дальше сессия обрабатывается как
обычная: расшифровка (транскрипт) → диаризация → саммари → заметка.
Импорт отменяем: точки остановки между частями и этапами, при отмене созданные
файлы сессии удаляются.
"""

from __future__ import annotations

import json
import re
import threading
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import av
import numpy as np
import soundfile as sf

from .diarize import diarize_session
from .notes import write_note
from .summary import Summarizer, SummaryError, summarize_session
from .transcribe import transcribe_session

# Формат записи и диаризации: mono 16 кГц PCM-16 (как канал монитора живой записи).
IMPORT_RATE = 16000

# Медиаформаты внешних записей (браузерные webm/mp4, диктофонные m4a/mp3/wav,
# голосовые ogg/opus, матрёшка mkv, lossless flac).
MEDIA_EXTENSIONS = {".wav", ".flac", ".mp3", ".m4a", ".ogg", ".opus", ".webm", ".mp4", ".mkv"}

# Зазор/перекрытие частей меньше этого — норма записи браузером, не предупреждение.
ALIGNMENT_TOLERANCE_S = 2.0

# Дата-время в имени файла: 01.12.2026 12_03_12 (день первым, время вместо
# двоеточий — подчёркивания/дефисы), 2026-12-01 12_03_12, 20261201_120312.
_DT_PATTERNS = (
    (
        re.compile(
            r"(\d{1,2})[.\-](\d{1,2})[.\-](\d{4})\D+(\d{1,2})[_\-:](\d{1,2})(?:[_\-:](\d{1,2}))?"
        ),
        "day-first",
    ),
    (
        re.compile(
            r"(\d{4})[_\-.](\d{1,2})[_\-.](\d{1,2})\D+(\d{1,2})[_\-:](\d{1,2})(?:[_\-:](\d{1,2}))?"
        ),
        "year-first",
    ),
    (re.compile(r"(\d{8})[_\-](\d{2})(\d{2})(\d{2})"), "compact"),
)


class MediaImportError(Exception):
    """Ошибка импорта: путь не найден, нет медиафайлов или аудио-дорожки."""


class ImportCancelled(Exception):
    """Импорт отменён пользователем: этап остановлен, файлы сессии удалены."""


class ImportControl:
    """Отмена фонового импорта: событие и разрыв HTTP-соединений этапов.

    check() вызывается этапами в точках остановки — между частями конвертации,
    между расшифровкой/диаризацией, фрагментами саммари — и возбуждает
    ImportCancelled, если отмена запрошена. abort() нажимает «Отмена»:
    ставит событие и закрывает зарегистрированные HTTP-клиенты, чтобы долгий
    запрос к Ollama упал сразу, а не после таймаута (сброс соединения выглядит
    сетевой ошибкой и переводится check() в ImportCancelled).
    """

    def __init__(self) -> None:
        self._event = threading.Event()
        self._closers: list[Callable[[], None]] = []

    @property
    def cancelled(self) -> bool:
        return self._event.is_set()

    def check(self) -> None:
        """Точка остановки этапа: возбуждает ImportCancelled при отмене."""
        if self._event.is_set():
            raise ImportCancelled("импорт отменён")

    def watch(self, client: Summarizer) -> None:
        """Регистрирует HTTP-клиент этапа для разрыва соединений в abort()."""
        self._closers.append(client.close)

    def abort(self) -> None:
        """Запрашивает отмену и разрывает соединения зарегистрированных клиентов."""
        self._event.set()
        for closer in self._closers:
            closer()


@dataclass(frozen=True)
class ImportedPart:
    """Часть импортированной встречи в объединённой записи."""

    path: Path  # исходный файл части
    start_s: float  # позиция начала в объединённой записи
    duration_s: float


@dataclass
class ImportResult:
    """Итог импорта: файлы в recordings/ и предупреждения о частях."""

    session_id: str
    wav: Path  # {id}_monitor.wav
    source: Path  # {id}_source.json
    parts: list[ImportedPart]
    warnings: list[str]


def collect_media(path: str | Path) -> list[Path]:
    """Файлы встречи: каталог → медиафайлы по имени, одиночный файл → [файл]."""
    p = Path(path)
    if p.is_dir():
        files = sorted(
            (
                f for f in p.iterdir()
                if f.is_file()
                and not f.name.startswith(".")
                and f.suffix.lower() in MEDIA_EXTENSIONS
            ),
            key=lambda f: f.name,
        )
        if not files:
            formats = ", ".join(sorted(MEDIA_EXTENSIONS))
            raise MediaImportError(f"в каталоге {p} нет медиафайлов ({formats})")
        return files
    if p.is_file():
        if p.suffix.lower() not in MEDIA_EXTENSIONS:
            formats = ", ".join(sorted(MEDIA_EXTENSIONS))
            raise MediaImportError(f"неизвестный формат {p.name} (поддержаны: {formats})")
        return [p]
    raise MediaImportError(f"путь не найден: {p}")


def parse_file_datetime(name: str) -> datetime | None:
    """Дата-время встречи из имени файла; None, если имя не разбирается."""
    for pattern, kind in _DT_PATTERNS:
        match = pattern.search(name)
        if match is None:
            continue
        groups = [int(g) for g in match.groups()]
        try:
            if kind == "compact":  # 20261201_120312
                ymd, hour, minute, second = groups
                return datetime(ymd // 10000, ymd // 100 % 100, ymd % 100, hour, minute, second)
            if kind == "year-first":  # 2026-12-01 12_03_12
                year, month, day, hour, minute, second = groups
                return datetime(year, month, day, hour, minute, second)
            # 01.12.2026 12_03_12 (день первым; если месяц > 12 — месяц первым)
            day, month, year, hour, minute, second = groups
            if month > 12 and day <= 12:
                day, month = month, day
            return datetime(year, month, day, hour, minute, second)
        except ValueError:  # бессмысленные числа — имя не разбирается
            return None
    return None


def new_session_id(start: datetime) -> str:
    """id сессии: дата-время встречи + uuid-суффикс (20261201-120312-a3f9c2d1)."""
    return f"{start:%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:8]}"


def _probe_audio(path: Path) -> None:
    """Проверка, что файл открывается и содержит аудио-дорожку (до долгой конвертации)."""
    try:
        with av.open(str(path)) as container:
            has_audio = bool(container.streams.audio)
    except av.FFmpegError as exc:
        raise MediaImportError(f"не удалось открыть «{path.name}»: {exc}") from exc
    if not has_audio:
        raise MediaImportError(f"нет аудио-дорожки: {path.name}")


def _decode_resampled(path: Path) -> np.ndarray:
    """Аудио-дорожка файла в mono 16 кГц int16 (ресемплинг PyAV)."""
    resampler = av.AudioResampler(format="s16", rate=IMPORT_RATE, layout="mono")
    chunks: list[np.ndarray] = []
    with av.open(str(path)) as container:
        stream = container.streams.audio[0]
        for frame in container.decode(stream):
            for out in resampler.resample(frame):
                chunks.append(out.to_ndarray().reshape(-1))
        # Хвост ресемплера (порядка миллисекунд): иначе уйдёт в следующую часть.
        for out in resampler.resample(None):
            chunks.append(out.to_ndarray().reshape(-1))
    if not chunks:
        raise MediaImportError(f"аудио-дорожка пуста: {path.name}")
    return np.concatenate(chunks) if len(chunks) > 1 else chunks[0]


def alignment_warnings(
    parts: list[ImportedPart], starts: list[datetime | None]
) -> list[str]:
    """Предупреждения о зазорах и перекрытиях частей по времени из имён файлов.

    Части склеиваются подряд; зазор означает потерянные секунды встречи,
    перекрытие — продублированные. Мягкое предупреждение, не ошибка: не все
    имена содержат дату-время, а маленький зазор — норма записи браузером.
    """
    warnings: list[str] = []
    for prev, nxt, t_prev, t_next in zip(parts, parts[1:], starts, starts[1:]):
        if t_prev is None or t_next is None:
            continue
        expected = t_prev + timedelta(seconds=prev.duration_s)
        delta = (t_next - expected).total_seconds()
        if delta > ALIGNMENT_TOLERANCE_S:
            warnings.append(
                f"зазор {delta:.0f} с между «{prev.path.name}» и «{nxt.path.name}»"
            )
        elif delta < -ALIGNMENT_TOLERANCE_S:
            warnings.append(
                f"перекрытие {-delta:.0f} с частей «{prev.path.name}» и «{nxt.path.name}»"
            )
    return warnings


def import_and_process(
    path: str | Path,
    recordings_dir: str | Path,
    *,
    ollama_url: str,
    vault_dir: str | Path,
    model_size: str = "large-v3",
    language: str = "ru",
    progress: Callable[[str], None] = lambda msg: None,
    control: ImportControl | None = None,
) -> str:
    """Полный цикл импорта: конвертация → расшифровка → диаризация → саммари → заметка.

    Возвращает id сессии. Ошибка конвертации, расшифровки или диаризации
    прерывает цикл (исключение наверх); ошибка саммари или заметки — только
    сообщение в progress: расшифровка к этому моменту готова. Отмена
    (control.check возбуждает ImportCancelled в точках остановки) удаляет все
    файлы сессии: wav, source.json, транскрипт, саммари, заметку.
    """
    if control is None:
        control = ImportControl()
    check = control.check
    result = import_meeting(path, recordings_dir, progress=progress, check_cancelled=check)
    session_id = result.session_id
    for warning in result.warnings:
        progress(f"предупреждение: {warning}")
    # Созданные к этому моменту файлы: при отмене на любом этапе удаляются.
    artifacts: list[Path] = [result.wav, result.source]
    try:
        check()  # отмена могла прийти между этапами
        transcript = transcribe_session(
            recordings_dir,
            session_id,
            model_size=model_size,
            language=language,
            progress=progress,
            check_cancelled=check,
        )
        artifacts.append(transcript)

        check()
        diar_out = diarize_session(
            recordings_dir, session_id, progress=progress
        )
        artifacts.append(diar_out)

        try:
            with Summarizer(base_url=ollama_url) as summarizer:
                control.watch(summarizer)
                summary_out = summarize_session(
                    recordings_dir,
                    session_id,
                    summarizer=summarizer,
                    progress=progress,
                    check_cancelled=check,
                )
            artifacts.append(summary_out)
        except SummaryError as exc:
            check()  # сброс соединения abort() выглядит сетевой ошибкой
            progress(f"саммари не удалось (расшифровка готова): {exc}")

        check()  # отмена до заметки
        try:
            note_path = write_note(recordings_dir, session_id, vault_dir=vault_dir)
        except OSError as exc:
            progress(f"заметка не записана: {exc}")
        else:
            artifacts.append(note_path)
            progress(f"заметка: {note_path}")
        check()  # отмена во время записи заметки
    except BaseException:
        try:
            check()
        except ImportCancelled:
            for artifact in artifacts:
                artifact.unlink(missing_ok=True)
            raise
        raise  # не отмена — исходная ошибка этапа наверх, файлы остаются
    return session_id


def import_meeting(
    path: str | Path,
    recordings_dir: str | Path,
    *,
    progress: Callable[[str], None] = lambda msg: None,
    check_cancelled: Callable[[], None] = lambda: None,
) -> ImportResult:
    """Импортирует внешнюю запись; пишет {id}_monitor.wav и {id}_source.json.

    path — файл записи или каталог с частями. Сбой конвертации удаляет
    недописанный WAV; сама конвертация идёт по частям, чтобы держать память
    в пределах одной части. check_cancelled вызывается до конвертации и между
    частями; возбуждает ImportCancelled, если импорт отменён.
    """
    files = collect_media(path)
    progress(f"частей: {len(files)}")
    check_cancelled()  # до долгой работы
    for f in files:
        _probe_audio(f)

    starts = [parse_file_datetime(f.name) for f in files]
    warnings: list[str] = []
    start = starts[0]
    if start is None:
        # Дата-время в имени не разбирается — приближение по времени файла.
        start = datetime.fromtimestamp(files[0].stat().st_mtime)
        warnings.append("дата-время в имени не распознано — id от времени изменения файла")
    session_id = new_session_id(start)

    out_dir = Path(recordings_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    wav_path = out_dir / f"{session_id}_monitor.wav"

    parts: list[ImportedPart] = []
    try:
        with sf.SoundFile(
            wav_path, mode="w", samplerate=IMPORT_RATE, channels=1, subtype="PCM_16"
        ) as out:
            offset_s = 0.0
            for f in files:
                check_cancelled()  # между частями: декод части — секунды
                audio = _decode_resampled(f)
                duration_s = len(audio) / IMPORT_RATE
                parts.append(ImportedPart(path=f, start_s=offset_s, duration_s=duration_s))
                out.write(audio)
                offset_s += duration_s
                progress(f"конвертация: {f.name} ({duration_s:.0f} с)")
    except BaseException:
        wav_path.unlink(missing_ok=True)  # недописанный WAV не оставляем
        raise
    warnings.extend(alignment_warnings(parts, starts))
    progress(f"итог: {offset_s:.0f} с → {wav_path.name}")

    source = {
        "id": session_id,
        "imported": True,
        "source_path": str(path),
        "meeting_name": Path(path).name if Path(path).is_dir() else None,
        "files": [
            {
                "path": str(part.path),
                "name": part.path.name,
                "start_s": round(part.start_s, 3),
                "duration_s": round(part.duration_s, 3),
            }
            for part in parts
        ],
        "starts": [t.isoformat(timespec="seconds") if t else None for t in starts],
        "warnings": warnings,
    }
    source_path = out_dir / f"{session_id}_source.json"
    source_path.write_text(
        json.dumps(source, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return ImportResult(
        session_id=session_id,
        wav=wav_path,
        source=source_path,
        parts=parts,
        warnings=warnings,
    )
