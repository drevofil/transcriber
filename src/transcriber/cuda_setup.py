"""Предзагрузка CUDA-библиотек из pip-пакетов NVIDIA для CTranslate2.

CTranslate2 ищет libcublas в системных путях, а pip-пакеты nvidia-*-cu12
кладут библиотеки в site-packages/nvidia/<пакет>/lib. Изменение
LD_LIBRARY_PATH после старта процесса не влияет на dlopen, поэтому
библиотеки предзагружаются через ctypes.CDLL: CTranslate2 видит уже
загруженные объекты и системные пути не нужны.
"""

from __future__ import annotations

import ctypes
import sys
from pathlib import Path

# Паттерны библиотек, нужных CTranslate2 для работы Whisper на GPU.
_LIB_PATTERNS = ("libcublas.so.12*", "libcudnn.so.9*")

_preloaded: list[str] = []


def nvidia_lib_dirs() -> list[Path]:
    """Каталоги lib у pip-пакетов NVIDIA, найденные в sys.path."""
    dirs: list[Path] = []
    for entry in sys.path:
        if not entry:
            continue
        base = Path(entry) / "nvidia"
        if not base.is_dir():
            continue
        for pkg in sorted(base.iterdir()):
            for sub in ("lib", "lib64"):
                candidate = pkg / sub
                if candidate.is_dir():
                    dirs.append(candidate)
    return dirs


def find_lib(directory: Path, pattern: str) -> Path | None:
    """Первый файл по шаблону в отсортированном порядке."""
    found = sorted(directory.glob(pattern))
    return found[0] if found else None


def preload_nvidia_libs() -> list[str]:
    """Загружает cublas/cudnn в процесс. Возвращает имена загруженных.

    Повторные вызовы безопасны: загруженная библиотека не грузится второй раз.
    """
    for directory in nvidia_lib_dirs():
        for pattern in _LIB_PATTERNS:
            lib = find_lib(directory, pattern)
            if lib is None or lib.name in _preloaded:
                continue
            try:
                ctypes.CDLL(str(lib), mode=ctypes.RTLD_GLOBAL)
                _preloaded.append(lib.name)
            except OSError:
                # Библиотека не подходит архитектурой или битая — пробуем другие.
                continue
    return list(_preloaded)
