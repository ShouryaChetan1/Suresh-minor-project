"""Structured import records from source and repository analysis."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from Codepilot import analyze_repository, extract_imports, inspect_repository


_IMPORT_FIELDS = (
    "import_type",
    "module",
    "symbol",
    "alias",
    "level",
    "lineno",
    "file_path",
)

_SYMBOL_FIELDS = {
    "name",
    "kind",
    "qualname",
    "file_path",
    "start_line",
    "end_line",
    "parameters",
    "calls",
    "call_sites",
    "is_async",
}


def _record(import_type, module, symbol, alias, level, lineno):
    return {
        "import_type": import_type,
        "module": module,
        "symbol": symbol,
        "alias": alias,
        "level": level,
        "lineno": lineno,
        "file_path": None,
    }


def _assert_records(source, expected):
    records = extract_imports(source)
    assert records == expected
    for record in records:
        assert tuple(record) == _IMPORT_FIELDS


def test_plain_import():
    _assert_records(
        "import os",
        [_record("import", "os", None, None, 0, 1)],
    )


def test_multiple_modules_in_one_statement_are_separate_records():
    _assert_records(
        "import os, sys",
        [
            _record("import", "os", None, None, 0, 1),
            _record("import", "sys", None, None, 0, 1),
        ],
    )


def test_import_alias():
    _assert_records(
        "import os as operating_system",
        [_record("import", "os", None, "operating_system", 0, 1)],
    )


def test_from_import_with_multiple_symbols():
    _assert_records(
        "from os.path import join, exists",
        [
            _record("from", "os.path", "join", None, 0, 1),
            _record("from", "os.path", "exists", None, 0, 1),
        ],
    )


def test_from_import_alias():
    _assert_records(
        "from os.path import join as j",
        [_record("from", "os.path", "join", "j", 0, 1)],
    )


def test_relative_import_from_child_module():
    _assert_records(
        "from .models import User",
        [_record("from", "models", "User", None, 1, 1)],
    )


def test_relative_import_from_parent_package():
    _assert_records(
        "from ..services.auth import authenticate",
        [_record("from", "services.auth", "authenticate", None, 2, 1)],
    )


def test_relative_import_of_a_sibling():
    _assert_records(
        "from . import helpers",
        [_record("from", None, "helpers", None, 1, 1)],
    )


def test_star_import_preserves_the_star_symbol():
    _assert_records(
        "from x import *",
        [_record("from", "x", "*", None, 0, 1)],
    )


def test_imports_on_different_lines_keep_source_order_and_line_numbers():
    source = (
        "import os\n"
        "\n"
        "from database import get_user as fetch_user\n"
        "from os.path import join, exists\n"
    )
    _assert_records(
        source,
        [
            _record("import", "os", None, None, 0, 1),
            _record("from", "database", "get_user", "fetch_user", 0, 3),
            _record("from", "os.path", "join", None, 0, 4),
            _record("from", "os.path", "exists", None, 0, 4),
        ],
    )


def test_nested_imports_remain_unextracted():
    source = (
        "import os\n"
        "def load():\n"
        "    import json\n"
        "if True:\n"
        "    from .models import User\n"
    )
    _assert_records(
        source,
        [_record("import", "os", None, None, 0, 1)],
    )


def test_repository_analysis_stores_imports_with_the_file_path(tmp_path):
    source = (
        "import os as operating_system\n"
        "from .models import User\n"
        "\n"
        "def get_user():\n"
        "    return User\n"
    )
    (tmp_path / "pkg.py").write_text(source, encoding="utf-8")

    results = analyze_repository(str(tmp_path))
    assert len(results) == 1
    result = results[0]
    assert Path(result["file_path"]).name == "pkg.py"

    imports = result["code_structure"]["imports"]
    assert imports == [
        {
            "import_type": "import",
            "module": "os",
            "symbol": None,
            "alias": "operating_system",
            "level": 0,
            "lineno": 1,
            "file_path": result["file_path"],
        },
        {
            "import_type": "from",
            "module": "models",
            "symbol": "User",
            "alias": None,
            "level": 1,
            "lineno": 2,
            "file_path": result["file_path"],
        },
    ]
    for record in imports:
        assert tuple(record) == _IMPORT_FIELDS
        assert record["file_path"] == result["file_path"]

    symbols = result["code_structure"]["symbols"]
    assert [symbol["name"] for symbol in symbols] == ["get_user"]
    assert set(symbols[0]) == _SYMBOL_FIELDS
    assert symbols[0]["file_path"] == result["file_path"]


def test_syntax_error_still_skips_only_the_invalid_file(tmp_path):
    (tmp_path / "good.py").write_text("import os\n", encoding="utf-8")
    (tmp_path / "bad.py").write_text("def (\n", encoding="utf-8")

    report = inspect_repository(str(tmp_path))
    assert [Path(item["file_path"]).name for item in report.results] == ["good.py"]
    assert any(
        skip.reason == "syntax_error" and Path(skip.path).name == "bad.py"
        for skip in report.skipped
    )
    stored = report.results[0]["code_structure"]["imports"]
    assert stored == [
        {
            "import_type": "import",
            "module": "os",
            "symbol": None,
            "alias": None,
            "level": 0,
            "lineno": 1,
            "file_path": report.results[0]["file_path"],
        }
    ]

    results = analyze_repository(str(tmp_path))
    assert [Path(item["file_path"]).name for item in results] == ["good.py"]
    assert any(
        skip.reason == "syntax_error" and Path(skip.path).name == "bad.py"
        for skip in results.skipped
    )
