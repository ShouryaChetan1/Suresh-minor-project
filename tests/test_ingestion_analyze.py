"""Repository analysis with mixed files and resource caps.

Symbol extraction for a normal module is checked here so the ingestion
changes stay compatible with the existing parser tests.
"""
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import Codepilot
from Codepilot import (
    IngestionLimits,
    analyze_repository,
    inspect_repository,
    read_file,
)


def _limits(**overrides):
    values = {
        "max_files": 20_000,
        "max_directory_depth": 40,
        "max_file_bytes": 1024 * 1024,
        "max_total_bytes": 50 * 1024 * 1024,
        "binary_probe_bytes": 8 * 1024,
    }
    values.update(overrides)
    return IngestionLimits(**values)


def _opened_names(monkeypatch):
    opened = []
    real_open = os.open

    def tracking(file, flags, *args, **kwargs):
        opened.append(Path(os.fspath(file)).name)
        return real_open(file, flags, *args, **kwargs)

    monkeypatch.setattr(os, "open", tracking)
    return opened


def test_symbol_extraction_for_a_normal_module_is_unchanged(tmp_path):
    source = (
        "class AuthService:\n"
        "    def authenticate(self, username):\n"
        "        get_user(username)\n"
    )
    (tmp_path / "auth.py").write_text(source, encoding="utf-8")
    results = analyze_repository(str(tmp_path))
    assert len(results) == 1
    symbols = results[0]["code_structure"]["symbols"]
    assert [(item["kind"], item["qualname"], item["calls"]) for item in symbols] == [
        ("class", "AuthService", []),
        ("method", "AuthService.authenticate", ["get_user"]),
    ]


def test_uppercase_python_extension_is_analyzed(tmp_path):
    (tmp_path / "Widget.PY").write_text("def widget():\n    return 1\n", encoding="utf-8")
    results = analyze_repository(str(tmp_path))
    assert [Path(item["file_path"]).name for item in results] == ["Widget.PY"]
    assert results[0]["code_structure"]["symbols"][0]["name"] == "widget"


def test_mixed_valid_and_invalid_python_records_a_syntax_skip(tmp_path):
    (tmp_path / "good.py").write_text("def ok():\n    return True\n", encoding="utf-8")
    (tmp_path / "bad.py").write_text("def (\n", encoding="utf-8")

    report = inspect_repository(str(tmp_path))
    assert [Path(item["file_path"]).name for item in report.results] == ["good.py"]
    assert any(
        skip.reason == "syntax_error" and Path(skip.path).name == "bad.py"
        for skip in report.skipped
    )
    names = [item["name"] for item in report.results[0]["code_structure"]["symbols"]]
    assert names == ["ok"]


def test_read_failures_do_not_print(tmp_path, capsys):
    (tmp_path / "good.py").write_text("def good():\n    return 1\n", encoding="utf-8")
    (tmp_path / "bad.py").write_bytes(b"\xff\xfe")
    results = analyze_repository(str(tmp_path))
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == ""
    assert [Path(item["file_path"]).name for item in results] == ["good.py"]


def test_one_oversized_file_does_not_drop_valid_files(tmp_path, monkeypatch):
    (tmp_path / "ok.py").write_bytes(b"x=1\n")
    (tmp_path / "big.py").write_bytes(b"a" * 50)
    opened = _opened_names(monkeypatch)
    limits = _limits(max_file_bytes=20, max_total_bytes=10_000)

    report = inspect_repository(str(tmp_path), limits=limits)
    assert [Path(item["file_path"]).name for item in report.results] == ["ok.py"]
    assert any(
        skip.reason == "oversized_file" and Path(skip.path).name == "big.py"
        for skip in report.skipped
    )
    assert "big.py" not in opened
    assert "ok.py" in opened


def test_cumulative_byte_limit_stops_before_later_files_are_opened(tmp_path, monkeypatch):
    small = "def a():\n    return 1\n"
    (tmp_path / "a.py").write_text(small, encoding="utf-8")
    (tmp_path / "b.py").write_bytes(b"x" * 80)
    (tmp_path / "c.py").write_text("def c():\n    return 1\n", encoding="utf-8")
    opened = _opened_names(monkeypatch)
    limits = _limits(
        max_file_bytes=1000,
        max_total_bytes=len(small.encode("utf-8")) + 10,
    )

    report = inspect_repository(str(tmp_path), limits=limits)
    assert [Path(item["file_path"]).name for item in report.results] == ["a.py"]
    reasons = {
        Path(skip.path).name: skip.reason
        for skip in report.skipped
        if Path(skip.path).name in {"b.py", "c.py"}
    }
    assert reasons == {"b.py": "repository_size_limit", "c.py": "repository_size_limit"}
    assert "a.py" in opened
    assert "b.py" not in opened
    assert "c.py" not in opened


def test_file_count_limit_bounds_analysis(tmp_path):
    for name in ("a.py", "b.py", "c.py"):
        (tmp_path / name).write_text(
            f"def {name[0]}():\n    return 1\n",
            encoding="utf-8",
        )
    report = inspect_repository(str(tmp_path), limits=_limits(max_files=2))
    assert _result_names(report) == {"a.py", "b.py"}
    assert report.truncated is True
    assert any(skip.reason == "file_count_limit" for skip in report.skipped)


def _result_names(report):
    return {Path(item["file_path"]).name for item in report.results}


def test_binary_python_file_does_not_stop_valid_files(tmp_path):
    (tmp_path / "ok.py").write_text("def ok():\n    return 1\n", encoding="utf-8")
    (tmp_path / "bad.py").write_bytes(b"\x00\x01\x02")
    report = inspect_repository(str(tmp_path))
    assert _result_names(report) == {"ok.py"}
    assert any(
        skip.reason == "binary_file" and Path(skip.path).name == "bad.py"
        for skip in report.skipped
    )


def test_secret_python_filename_is_not_opened(tmp_path, monkeypatch):
    (tmp_path / "ok.py").write_text("def ok():\n    return 1\n", encoding="utf-8")
    (tmp_path / "id_rsa.py").write_text("SECRET = 'do-not-read'\n", encoding="utf-8")
    opened = _opened_names(monkeypatch)

    report = inspect_repository(str(tmp_path))
    assert _result_names(report) == {"ok.py"}
    assert any(
        skip.reason == "secret_filename" and Path(skip.path).name == "id_rsa.py"
        for skip in report.skipped
    )
    assert "id_rsa.py" not in opened


def test_file_removed_between_discovery_and_read(tmp_path, monkeypatch):
    (tmp_path / "keep.py").write_text("def keep():\n    return 1\n", encoding="utf-8")
    gone = tmp_path / "gone.py"
    gone.write_text("def gone():\n    return 2\n", encoding="utf-8")
    real_read = read_file

    def reading(path, **kwargs):
        if Path(os.fspath(path)).name == "gone.py" and os.path.exists(path):
            os.remove(path)
        return real_read(path, **kwargs)

    monkeypatch.setattr(Codepilot, "read_file", reading)
    report = inspect_repository(str(tmp_path))
    assert _result_names(report) == {"keep.py"}
    assert any(
        skip.reason == "file_not_found" and Path(skip.path).name == "gone.py"
        for skip in report.skipped
    )
