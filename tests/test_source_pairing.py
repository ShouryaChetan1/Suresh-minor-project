"""Retained normalized source stays paired with the analysis result."""
import hashlib
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import Codepilot
from Codepilot import (
    AnalysisResults,
    RepositoryReport,
    analyze_repository,
    inspect_repository,
)


def _digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _names(entries):
    return [Path(item["file_path"]).name for item in entries]


def test_default_inspection_does_not_retain_source(tmp_path):
    source = "def value():\n    return 1\n"
    (tmp_path / "value.py").write_text(source, encoding="utf-8")

    report = inspect_repository(str(tmp_path))
    results = analyze_repository(str(tmp_path))

    assert report.sources == ()
    assert results.sources == ()
    assert set(report.results[0]) == {"file_path", "code_structure"}
    assert set(results[0]) == {"file_path", "code_structure"}
    assert "source_sha256" not in report.results[0]
    assert "source_sha256" not in results[0]


def test_retained_source_matches_its_analyzed_result(tmp_path):
    first = "def alpha():\n    return 1\n"
    second = "def beta():\n    return 2\n"
    (tmp_path / "b.py").write_text(second, encoding="utf-8")
    (tmp_path / "a.py").write_text(first, encoding="utf-8")

    report = inspect_repository(str(tmp_path), retain_source=True)
    results = analyze_repository(str(tmp_path), retain_source=True)

    assert _names(report.results) == ["a.py", "b.py"]
    assert report.sources == (first, second)
    assert results.sources == (first, second)
    for index, text in enumerate((first, second)):
        assert report.results[index]["source_sha256"] == _digest(text)
        assert results[index]["source_sha256"] == _digest(report.sources[index])
        assert report.results[index]["code_structure"]["symbols"][0]["name"] in text


def test_crlf_source_is_normalized_before_hashing(tmp_path):
    raw = b"def value():\r\n    return 1\r\n"
    normalized = "def value():\n    return 1\n"
    (tmp_path / "value.py").write_bytes(raw)

    report = inspect_repository(str(tmp_path), retain_source=True)

    assert report.sources == (normalized,)
    assert report.results[0]["source_sha256"] == _digest(normalized)
    assert report.results[0]["source_sha256"] != hashlib.sha256(raw).hexdigest()


def test_syntax_error_is_skipped_and_not_paired(tmp_path):
    good = "def ok():\n    return True\n"
    (tmp_path / "a_good.py").write_text(good, encoding="utf-8")
    (tmp_path / "b_bad.py").write_text("def (\n", encoding="utf-8")
    (tmp_path / "c_next.py").write_text("def next_value():\n    return 2\n", encoding="utf-8")

    report = inspect_repository(str(tmp_path), retain_source=True)
    plain = inspect_repository(str(tmp_path))

    assert _names(report.results) == ["a_good.py", "c_next.py"]
    assert report.sources == (
        good,
        "def next_value():\n    return 2\n",
    )
    assert len(report.sources) == len(report.results)
    assert any(
        skip.reason == "syntax_error" and Path(skip.path).name == "b_bad.py"
        for skip in report.skipped
    )
    assert report.complete is False
    assert plain.complete is False
    assert [skip.reason for skip in report.skipped if Path(skip.path).name == "b_bad.py"] == [
        skip.reason
        for skip in plain.skipped
        if Path(skip.path).name == "b_bad.py"
    ]


def test_source_order_follows_result_order(tmp_path):
    texts = {
        "m.py": "def middle():\n    return 2\n",
        "a.py": "def first():\n    return 1\n",
        "z.py": "def last():\n    return 3\n",
    }
    for name, text in texts.items():
        (tmp_path / name).write_text(text, encoding="utf-8")

    report = inspect_repository(str(tmp_path), retain_source=True)

    assert _names(report.results) == ["a.py", "m.py", "z.py"]
    assert report.sources == (texts["a.py"], texts["m.py"], texts["z.py"])
    for result, source in zip(report.results, report.sources):
        assert result["source_sha256"] == _digest(source)
        assert result["code_structure"]["symbols"][0]["name"] in source


def test_existing_report_construction_stays_compatible(tmp_path):
    positional = RepositoryReport(
        str(tmp_path),
        (),
        (),
        (),
        False,
        None,
        True,
    )
    assert positional.sources == ()

    keyword = RepositoryReport(
        root=str(tmp_path),
        results=(),
        skipped=(),
        discovered_files=(),
        sources=("def value():\n    return 1\n",),
    )
    assert keyword.sources == ("def value():\n    return 1\n",)

    bare = AnalysisResults([], root=str(tmp_path))
    assert bare.sources == ()
    supplied = AnalysisResults(
        [],
        root=str(tmp_path),
        complete=False,
        truncated=True,
        truncation_reason="max_files",
        sources=["def value():\n    return 1\n"],
    )
    assert supplied.sources == ("def value():\n    return 1\n",)
    assert supplied.complete is False
    assert supplied.truncated is True
    assert supplied.truncation_reason == "max_files"


def test_retain_source_rejects_a_non_boolean():
    with pytest.raises(TypeError, match="retain_source must be a boolean"):
        inspect_repository(".", retain_source=1)
    with pytest.raises(TypeError, match="retain_source must be a boolean"):
        analyze_repository(".", retain_source="yes")


def test_public_reader_is_still_the_only_read(tmp_path, monkeypatch):
    (tmp_path / "value.py").write_text("def value():\n    return 1\n", encoding="utf-8")
    calls = []
    real_read = Codepilot.read_file

    def tracking(path, **kwargs):
        calls.append(Path(os.fspath(path)).name)
        return real_read(path, **kwargs)

    monkeypatch.setattr(Codepilot, "read_file", tracking)
    report = inspect_repository(str(tmp_path), retain_source=True)

    assert calls == ["value.py"]
    assert report.sources == ("def value():\n    return 1\n",)
