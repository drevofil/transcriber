"""Офлайн-расшифровка WAV записи: faster-whisper по файлу целиком.

Нужна записям без живого транскрипта — импортированным встречам (у них нет
канала mic, вся расшифровка идёт по monitor.wav). Реплики собираются из
сегментов Whisper и пишутся в тот же JSONL-формат, что живой транскрипт:
{seq, channel, speaker, text, start, end, words}. Word-таймстемпы включены:
по ним диаризация точнее сопоставляет спикеров.

Устройство выбирается автоматически: CUDA float16 при наличии GPU (на
Blackwell INT8 недоступен), иначе CPU int8 (macOS и машины без NVIDIA).
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import soundfile as sf

from .asr import Transcriber

SPEAKER_FALLBACK = "Собеседник"


def pick_device() -> tuple[str, str]:
    """(device, compute_type) по наличию CUDA; CPU-путь для macOS и без NVIDIA."""
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda", "float16"
    except ImportError:
        pass  # в тестах torch может отсутствовать — уходит в CPU
    return "cpu", "int8"


def read_wav_float32(path: Path) -> tuple[np.ndarray, int]:
    """WAV в float32 [-1,1]; частота дискретизации возвращается вызывающему."""
    data, rate = sf.read(path, dtype="float32", always_2d=True)
    mono = data.mean(axis=1) if data.shape[1] > 1 else data[:, 0]
    return mono.astype(np.float32, copy=False), rate


def transcribe_session(
    recordings_dir: str | Path,
    session_id: str,
    *,
    model_size: str = "large-v3",
    language: str = "ru",
    transcriber: Transcriber | None = None,
    progress: Callable[[str], None] = lambda msg: None,
    check_cancelled: Callable[[], None] = lambda: None,
) -> Path:
    """Расшифровывает monitor.wav записи; пишет {id}_transcript.jsonl.

    Транскрипт уже есть (живая запись) — перезапись не нужна, поднимается
    FileExistsError. transcriber передаётся тестами (провайдер-мок); иначе
    создаётся с устройством по pick_device() и выгружается после работы.
    """
    directory = Path(recordings_dir)
    wav_path = directory / f"{session_id}_monitor.wav"
    if not wav_path.exists():
        raise FileNotFoundError(f"Нет записи монитора: {wav_path.name}")
    out_path = directory / f"{session_id}_transcript.jsonl"
    if out_path.exists():
        raise FileExistsError(f"Транскрипт уже есть: {out_path.name}")

    audio, _rate = read_wav_float32(wav_path)
    owns_transcriber = transcriber is None
    if transcriber is None:
        device, compute_type = pick_device()
        progress(f"модель {model_size} ({device}, {compute_type})…")
        transcriber = Transcriber(model_size=model_size, device=device, compute_type=compute_type, language=language)
    try:
        check_cancelled()
        progress("расшифровка faster-whisper (word-таймстемпы)…")
        t0 = time.time()
        segments = transcriber.transcribe(audio, word_timestamps=True)
        progress(f"распознано {len(segments)} сегментов за {time.time() - t0:.0f} с")
    finally:
        if owns_transcriber:
            transcriber.unload()
    if not segments:
        raise RuntimeError("расшифровка пуста: сегментов не найдено")

    rows: list[dict] = []
    for seq, seg in enumerate(segments, start=1):
        rows.append(
            {
                "seq": seq,
                "channel": "monitor",
                "speaker": SPEAKER_FALLBACK,
                "text": seg.text,
                "start": round(seg.start, 2),
                "end": round(seg.end, 2),
                "words": seg.words,
            }
        )
    with out_path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    progress(f"готово: {len(rows)} реплик → {out_path.name}")
    return out_path
