# Воркер локальной диаризации: субпроцесс основного приложения (тот же venv,
# pyannote.audio из зависимостей проекта). Отдельный процесс освобождает VRAM
# сразу после завершения, не дожидаясь сборщика мусора.
#
# Вход: monitor.wav (обязательно), mic.wav (опционально — эталон голоса «Я»).
# Выход: JSON на stdout — сегменты (start/end/speaker), эмбеддинги кластеров
# монитора, эталонный эмбеддинг моего голоса (доминирующий кластер mic).
#
# Устройство: CUDA при наличии, иначе CPU (macOS и машины без NVIDIA).
import json
import sys
import wave

import numpy as np
import torch
from pyannote.audio import Pipeline


def load_wav_16k_mono(path: str) -> dict:
    with wave.open(path) as w:
        assert w.getnchannels() == 1 and w.getsampwidth() == 2
        sr = w.getframerate()
        pcm = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
    return {"waveform": torch.from_numpy(pcm.astype(np.float32) / 32768.0).unsqueeze(0),
            "sample_rate": sr}


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def diarize(pipe, wav: str) -> tuple[list[dict], dict[str, np.ndarray]]:
    """Сегменты и эмбеддинги по кластерам (порядок = labels())."""
    out = pipe(load_wav_16k_mono(wav))
    diarization = out.speaker_diarization
    embeddings = out.speaker_embeddings
    segments = [
        {"start": round(turn.start, 2), "end": round(turn.end, 2), "speaker": label}
        for turn, _, label in diarization.itertracks(yield_label=True)
    ]
    labels = list(diarization.labels())
    emb = {label: embeddings[i] for i, label in enumerate(labels)}
    return segments, emb


def dominant_cluster(segments: list[dict]) -> str | None:
    speech: dict[str, float] = {}
    for s in segments:
        speech[s["speaker"]] = speech.get(s["speaker"], 0.0) + (s["end"] - s["start"])
    return max(speech, key=speech.get) if speech else None


def main() -> None:
    monitor_path = sys.argv[1]
    mic_path = sys.argv[2] if len(sys.argv) > 2 else None

    device = pick_device()
    print(f"pyannote: {device}", file=sys.stderr)
    pipe = Pipeline.from_pretrained(
        "pyannote/speaker-diarization-3.1", token=True
    ).to(torch.device(device))

    segments, embeddings = diarize(pipe, monitor_path)

    mic_embedding = None
    if mic_path:
        try:
            mic_segments, mic_emb = diarize(pipe, mic_path)
            dominant = dominant_cluster(mic_segments)
            if dominant is not None:
                mic_embedding = mic_emb[dominant]
        except (wave.Error, AssertionError, RuntimeError) as exc:
            # mic может быть пустым/битым — диаризация монитора всё равно валидна.
            print(f"mic: пропущен ({exc})", file=sys.stderr)

    json.dump(
        {"segments": segments, "embeddings": {k: v.tolist() for k, v in embeddings.items()},
         "mic_embedding": None if mic_embedding is None else mic_embedding.tolist()},
        sys.stdout,
    )


if __name__ == "__main__":
    main()
