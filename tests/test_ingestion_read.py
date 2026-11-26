"""Bounded reads. Permission coverage that patches os.open is mocked."""
import os
import stat
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from Codepilot import FileReadError, IngestionLimits, read_file


def test_empty_file_returns_an_empty_string(tmp_path):
    path = tmp_path / "empty.py"
    path.write_bytes(b"")
    assert read_file(str(path)) == ""


def test_valid_utf8_is_returned(tmp_path):
    path = tmp_path / "ok.py"
    path.write_bytes(b"def ok():\n    return 1\n")
    assert read_file(str(path)) == "def ok():\n    return 1\n"


def test_invalid_utf8_raises_without_file_contents_in_the_message(tmp_path):
    path = tmp_path / "bad.py"
    path.write_bytes(b"\xff\xfe not-text")
    with pytest.raises(FileReadError) as exc_info:
        read_file(str(path))
    error = exc_info.value
    assert error.reason == "encoding_error"
    assert str(error) == "File is not valid UTF-8."
    assert "not-text" not in str(error)


def test_nul_inside_the_probe_window_is_binary(tmp_path):
    path = tmp_path / "bad.py"
    payload = b"SECRET\x00DATA"
    path.write_bytes(payload)
    with pytest.raises(FileReadError) as exc_info:
        read_file(str(path))
    error = exc_info.value
    assert error.reason == "binary_file"
    assert "SECRET" not in str(error)
    assert "DATA" not in str(error)


def test_nul_at_the_last_probed_byte_is_binary(tmp_path):
    probe = IngestionLimits().binary_probe_bytes
    path = tmp_path / "edge.py"
    path.write_bytes(b"a" * (probe - 1) + b"\x00")
    with pytest.raises(FileReadError) as exc_info:
        read_file(str(path))
    assert exc_info.value.reason == "binary_file"


def test_nul_after_the_probe_window_is_not_treated_as_binary(tmp_path):
    probe = IngestionLimits().binary_probe_bytes
    path = tmp_path / "later.py"
    payload = b"a" * probe + b"\x00" + b"b"
    path.write_bytes(payload)
    text = read_file(str(path))
    assert text == payload.decode("utf-8")
    assert "\x00" in text


@pytest.mark.parametrize("delta", (-1, 0))
def test_file_at_or_just_below_the_default_size_limit_is_read(tmp_path, delta):
    limit = IngestionLimits().max_file_bytes
    path = tmp_path / "sized.py"
    payload = b"a" * (limit + delta)
    path.write_bytes(payload)
    assert read_file(str(path)) == payload.decode("utf-8")


def test_file_one_byte_over_the_default_size_limit_is_not_opened(tmp_path, monkeypatch):
    limit = IngestionLimits().max_file_bytes
    path = tmp_path / "big.py"
    path.write_bytes(b"a" * (limit + 1))
    opened = []
    real_open = os.open

    def tracking(file, flags, *args, **kwargs):
        opened.append(os.path.basename(os.fspath(file)))
        return real_open(file, flags, *args, **kwargs)

    monkeypatch.setattr(os, "open", tracking)
    with pytest.raises(FileReadError) as exc_info:
        read_file(str(path))
    assert exc_info.value.reason == "oversized_file"
    assert opened == []
    assert "aaaa" not in str(exc_info.value)


def test_configured_size_limit_accepts_the_boundary_and_rejects_one_past_it(tmp_path):
    limits = IngestionLimits(
        max_files=10,
        max_directory_depth=2,
        max_file_bytes=8,
        max_total_bytes=100,
        binary_probe_bytes=4,
    )
    under = tmp_path / "under.py"
    exact = tmp_path / "exact.py"
    over = tmp_path / "over.py"
    under.write_bytes(b"a" * 7)
    exact.write_bytes(b"b" * 8)
    over.write_bytes(b"c" * 9)

    assert read_file(str(under), limits=limits) == "a" * 7
    assert read_file(str(exact), limits=limits) == "b" * 8
    with pytest.raises(FileReadError) as exc_info:
        read_file(str(over), limits=limits)
    assert exc_info.value.reason == "oversized_file"


def test_missing_file_raises_file_not_found(tmp_path):
    missing = tmp_path / "gone.py"
    with pytest.raises(FileReadError) as exc_info:
        read_file(str(missing))
    assert exc_info.value.reason == "file_not_found"
    assert str(exc_info.value) == "File not found."


def test_directory_is_not_returned_as_an_empty_file(tmp_path):
    with pytest.raises(FileReadError) as exc_info:
        read_file(str(tmp_path))
    assert exc_info.value.reason == "unsupported_filetype"


def test_real_permission_denied_when_the_os_enforces_it(tmp_path):
    """Uses chmod. Skips when the owner can still read the file."""
    path = tmp_path / "locked.py"
    path.write_text("secret = True\n", encoding="utf-8")
    os.chmod(path, 0)
    try:
        if os.access(path, os.R_OK):
            pytest.skip("this OS still allows the owner to read a mode-0 file")
        with pytest.raises(FileReadError) as exc_info:
            read_file(str(path))
        assert exc_info.value.reason == "permission_denied"
        assert "secret" not in str(exc_info.value)
    finally:
        os.chmod(path, stat.S_IREAD | stat.S_IWRITE)


def test_mocked_permission_denied_on_open(tmp_path, monkeypatch):
    """Mocked os.open. This does not prove an ACL was enforced on disk."""
    path = tmp_path / "locked.py"
    path.write_text("secret = True\n", encoding="utf-8")
    real_open = os.open

    def fake_open(file, flags, *args, **kwargs):
        if os.path.normcase(os.path.abspath(file)) == os.path.normcase(os.path.abspath(path)):
            raise PermissionError(13, "Permission denied", file)
        return real_open(file, flags, *args, **kwargs)

    monkeypatch.setattr(os, "open", fake_open)
    with pytest.raises(FileReadError) as exc_info:
        read_file(str(path))
    error = exc_info.value
    assert error.reason == "permission_denied"
    assert str(error) == "Permission denied."
    assert "secret" not in str(error)


def test_file_removed_before_read_is_file_not_found(tmp_path):
    path = tmp_path / "gone.py"
    path.write_text("def gone():\n    return 1\n", encoding="utf-8")
    path.unlink()
    with pytest.raises(FileReadError) as exc_info:
        read_file(str(path))
    assert exc_info.value.reason == "file_not_found"
    assert "def gone" not in str(exc_info.value)
