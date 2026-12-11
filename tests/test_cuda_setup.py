"""Юнит-тесты cuda_setup: поиск каталогов и файлов библиотек NVIDIA."""


from transcriber.cuda_setup import find_lib, nvidia_lib_dirs


def test_nvidia_lib_dirs_finds_pip_layout(tmp_path, monkeypatch):
    libdir = tmp_path / "site-packages" / "nvidia" / "cublas" / "lib"
    libdir.mkdir(parents=True)
    (libdir / "libcublas.so.12").write_bytes(b"")

    monkeypatch.syspath_prepend(str(tmp_path / "site-packages"))

    assert libdir in nvidia_lib_dirs()


def test_nvidia_lib_dirs_skips_missing(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(tmp_path / "empty-site"))
    dirs = [d for d in nvidia_lib_dirs() if str(tmp_path) in str(d)]
    assert dirs == []


def test_find_lib_returns_first_sorted(tmp_path):
    (tmp_path / "libcublas.so.12.2").write_bytes(b"")
    (tmp_path / "libcublas.so.12.8").write_bytes(b"")
    assert find_lib(tmp_path, "libcublas.so.12*") == tmp_path / "libcublas.so.12.2"


def test_find_lib_none(tmp_path):
    assert find_lib(tmp_path, "libcublas.so.12*") is None
