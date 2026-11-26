"""Correctness fixes for truncation, budgets, identity, and reparse points.

These tests use small limits and mocks. A mocked reparse tag or stat result
is not a real junction, symlink, or cloud placeholder.
"""
import os
import stat
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import Codepilot
from Codepilot import (
    FileReadError,
    IngestionLimits,
    RepositoryDiscoveryError,
    _identity_matches,
    _same_directory_snapshot,
    analyze_repository,
    discover_files,
    inspect_repository,
    main,
    read_file,
    scan_repository,
)


def _names(paths):
    return {Path(path).name for path in paths}


def _limits(**overrides):
    values = {
        "max_files": 20_000,
        "max_directory_depth": 40,
        "max_directories": 20_000,
        "max_entries_per_directory": 10_000,
        "max_file_bytes": 1024 * 1024,
        "max_total_bytes": 50 * 1024 * 1024,
        "binary_probe_bytes": 8 * 1024,
    }
    values.update(overrides)
    return IngestionLimits(**values)


def _result_names(report):
    return [Path(item["file_path"]).name for item in report.results]


class _IdStat:
    def __init__(self, ino, size, dev=1):
        self.st_mode = stat.S_IFREG
        self.st_size = size
        self.st_dev = dev
        self.st_ino = ino
        self.st_reparse_tag = 0
        self.st_file_attributes = 0


def _same_path(left, right):
    return os.path.normcase(os.path.abspath(os.fspath(left))) == os.path.normcase(
        os.path.abspath(os.fspath(right))
    )


def test_identity_helper_does_not_treat_a_missing_index_as_a_match():
    assert _identity_matches(_IdStat(5, 1), _IdStat(5, 1)) is True
    assert _identity_matches(_IdStat(5, 1), _IdStat(6, 1)) is False
    assert _identity_matches(_IdStat(5, 1, dev=1), _IdStat(5, 1, dev=2)) is False
    assert _identity_matches(_IdStat(0, 1), _IdStat(0, 1)) is None
    assert _identity_matches(_IdStat(0, 1), _IdStat(5, 1)) is None
    assert _identity_matches(_IdStat(5, 1), _IdStat(0, 1)) is None


class _DirStat:
    def __init__(self, ino, dev=1):
        self.st_mode = stat.S_IFDIR
        self.st_ino = ino
        self.st_dev = dev
        self.st_size = 0
        self.st_reparse_tag = 0
        self.st_file_attributes = 0


def test_directory_snapshot_accepts_only_a_matching_usable_identity():
    assert _same_directory_snapshot(_DirStat(5), _DirStat(5)) is True
    assert _same_directory_snapshot(_DirStat(5), _DirStat(6)) is False
    assert _same_directory_snapshot(_DirStat(5, dev=1), _DirStat(5, dev=2)) is False
    assert _same_directory_snapshot(_DirStat(0), _DirStat(0)) is False
    assert _same_directory_snapshot(_DirStat(0), _DirStat(5)) is False
    assert _same_directory_snapshot(_DirStat(5), _DirStat(0)) is False


def test_real_directory_snapshot_follows_the_filesystem_identity(tmp_path):
    """Usable NTFS indexes still match. A zero index must not."""
    (tmp_path / "keep.py").write_text("x = 1\n", encoding="utf-8")
    before = os.lstat(tmp_path)
    after = os.lstat(tmp_path)
    if _identity_matches(before, after) is True:
        assert _same_directory_snapshot(before, after) is True
        found = discover_files(str(tmp_path))
        assert isinstance(found, list)
        assert _names(found) == {"keep.py"}
        assert found.complete is True
        assert found.truncated is False
    else:
        assert _same_directory_snapshot(before, after) is False
        with pytest.raises(RepositoryDiscoveryError):
            discover_files(str(tmp_path))


def test_unavailable_nested_directory_identity_discards_the_listing(tmp_path, monkeypatch):
    (tmp_path / "keep.py").write_text("x = 1\n", encoding="utf-8")
    nested = tmp_path / "nested"
    nested.mkdir()
    (nested / "hidden.py").write_text("y = 1\n", encoding="utf-8")
    real_lstat = os.lstat
    nested_key = os.path.normcase(os.path.abspath(nested))

    def lstat(path, *args, **kwargs):
        if os.path.normcase(os.path.abspath(path)) == nested_key:
            return _DirStat(0)
        return real_lstat(path, *args, **kwargs)

    monkeypatch.setattr(os, "lstat", lstat)
    found = discover_files(str(tmp_path))
    assert isinstance(found, list)
    assert found.truncated is False
    assert found.truncation_reason is None
    assert found.complete is False
    assert _names(found) == {"keep.py"}
    assert "hidden.py" not in _names(found)
    assert any(
        skip.reason == "filesystem_error" and Path(skip.path).name == "nested"
        for skip in found.skipped
    )


def test_unavailable_root_directory_identity_is_an_error(tmp_path, monkeypatch):
    (tmp_path / "keep.py").write_text("x = 1\n", encoding="utf-8")
    real_lstat = os.lstat
    root_key = os.path.normcase(os.path.abspath(tmp_path))

    def lstat(path, *args, **kwargs):
        if os.path.normcase(os.path.abspath(path)) == root_key:
            return _DirStat(0)
        return real_lstat(path, *args, **kwargs)

    monkeypatch.setattr(os, "lstat", lstat)
    with pytest.raises(RepositoryDiscoveryError) as exc_info:
        discover_files(str(tmp_path))
    assert "cannot be read" in str(exc_info.value)


def _patch_identity(monkeypatch, path, lstat_results, fstat_result):
    real_lstat = os.lstat
    pending = list(lstat_results)

    def lstat(candidate, *args, **kwargs):
        if _same_path(candidate, path):
            return pending.pop(0) if len(pending) > 1 else pending[0]
        return real_lstat(candidate, *args, **kwargs)

    def fstat(_fd):
        return fstat_result

    monkeypatch.setattr(os, "lstat", lstat)
    monkeypatch.setattr(os, "fstat", fstat)


def test_changed_identity_is_rejected_using_the_pre_open_stat(tmp_path, monkeypatch):
    """The opened descriptor must match the stat that authorized the open.

    A second lstat that agrees with fstat must not hide a swap that happened
    before open. This stat pair is mocked.
    """
    path = tmp_path / "file.py"
    payload = b"aa=1\n"
    path.write_bytes(payload)
    _patch_identity(
        monkeypatch,
        path,
        [_IdStat(1, len(payload)), _IdStat(2, len(payload))],
        _IdStat(2, len(payload)),
    )
    reads = []
    real_read = os.read

    def tracking(fd, size):
        reads.append(size)
        return real_read(fd, size)

    monkeypatch.setattr(os, "read", tracking)
    with pytest.raises(FileReadError) as exc_info:
        read_file(str(path))
    error = exc_info.value
    assert error.reason == "filesystem_error"
    assert str(error) == "File changed while it was being opened."
    assert "aa=1" not in str(error)
    assert reads == []


def test_matching_mocked_identity_is_read(tmp_path, monkeypatch):
    """Mocked stat results with the same device and file index."""
    path = tmp_path / "file.py"
    payload = b"aa=1\n"
    path.write_bytes(payload)
    _patch_identity(
        monkeypatch,
        path,
        [_IdStat(5, len(payload))],
        _IdStat(5, len(payload)),
    )
    assert read_file(str(path)) == "aa=1\n"


def test_unavailable_identity_is_not_treated_as_a_match(tmp_path, monkeypatch):
    """Inode 0 is missing identity, not proof that the descriptor matches."""
    path = tmp_path / "file.py"
    payload = b"aa=1\n"
    path.write_bytes(payload)
    _patch_identity(
        monkeypatch,
        path,
        [_IdStat(0, len(payload))],
        _IdStat(0, len(payload)),
    )
    reads = []
    real_read = os.read

    def tracking(fd, size):
        reads.append(size)
        return real_read(fd, size)

    monkeypatch.setattr(os, "read", tracking)
    with pytest.raises(FileReadError) as exc_info:
        read_file(str(path))
    error = exc_info.value
    assert error.reason == "filesystem_error"
    assert str(error) == "File identity could not be verified."
    assert "aa=1" not in str(error)
    assert reads == []
    assert error.charged_bytes == 0


@pytest.mark.parametrize(
    ("payload", "expected"),
    (
        (b"a\nb\n", "a\nb\n"),
        (b"a\r\nb\r\n", "a\nb\n"),
        (b"a\rb\r", "a\nb\n"),
        (b"a\r\nb\rc\n", "a\nb\nc\n"),
    ),
)
def test_read_file_keeps_universal_newlines(tmp_path, payload, expected):
    path = tmp_path / "lines.py"
    path.write_bytes(payload)
    assert read_file(str(path)) == expected


def test_discover_and_analyze_expose_file_count_truncation(tmp_path):
    for name in ("a.py", "b.py", "c.py", "d.py"):
        (tmp_path / name).write_text(f"{name[0]}=1\n", encoding="utf-8")
    limits = _limits(max_files=2)

    found = discover_files(str(tmp_path), limits=limits)
    assert isinstance(found, list)
    assert _names(found) == {"a.py", "b.py"}
    assert found.truncated is True
    assert found.truncation_reason == "file_count_limit"
    omitted = [skip for skip in found.skipped if skip.reason == "file_count_limit"]
    assert [Path(skip.path).name for skip in omitted] == ["c.py", "d.py"]

    results = analyze_repository(str(tmp_path), limits=limits)
    assert isinstance(results, list)
    assert _names(item["file_path"] for item in results) == {"a.py", "b.py"}
    assert results.truncated is True
    assert results.truncation_reason == "file_count_limit"
    assert any(
        skip.reason == "file_count_limit" and Path(skip.path).name == "c.py"
        for skip in results.skipped
    )


def test_complete_scan_is_not_marked_truncated(tmp_path):
    (tmp_path / "keep.py").write_text("x = 1\n", encoding="utf-8")
    nested = tmp_path / "pkg"
    nested.mkdir()
    (nested / "more.py").write_text("y = 1\n", encoding="utf-8")

    found = discover_files(str(tmp_path))
    assert isinstance(found, list)
    assert found == list(found)
    assert found.truncated is False
    assert found.truncation_reason is None
    assert _names(found) == {"keep.py", "more.py"}

    results = analyze_repository(str(tmp_path))
    assert results.truncated is False
    assert results.truncation_reason is None
    assert len(results) == 2


def test_depth_limit_is_visible_on_discover_files(tmp_path):
    (tmp_path / "keep.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "hidden.py").write_text("y = 1\n", encoding="utf-8")

    found = discover_files(str(tmp_path), limits=_limits(max_directory_depth=0))
    assert _names(found) == {"keep.py"}
    assert found.truncated is True
    assert found.truncation_reason == "depth_limit"
    assert any(
        skip.reason == "depth_limit" and Path(skip.path).name == "sub"
        for skip in found.skipped
    )


def test_main_distinguishes_complete_and_incomplete_scans(tmp_path, capsys):
    (tmp_path / "a.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "b.py").write_text("y = 1\n", encoding="utf-8")
    main(str(tmp_path), limits=_limits(max_files=1))
    truncated = capsys.readouterr().out
    assert "Truncated discovery: the scan stopped (file_count_limit)." in truncated
    assert "Truncated analysis: the scan stopped (file_count_limit)." in truncated
    assert "Results do not cover the whole repository." in truncated
    assert "Incomplete discovery" not in truncated
    assert "Incomplete analysis" not in truncated

    only = tmp_path / "only"
    only.mkdir()
    (only / "a.py").write_text("x = 1\n", encoding="utf-8")
    main(str(only), limits=_limits(max_files=10))
    complete = capsys.readouterr().out
    assert "Complete discovery: the scan finished within the configured limits." in complete
    assert "Complete analysis: the scan finished within the configured limits." in complete
    assert "Incomplete" not in complete
    assert "Truncated" not in complete


def test_directory_count_limit_does_not_queue_every_child(tmp_path, monkeypatch):
    (tmp_path / "keep.py").write_text("x = 1\n", encoding="utf-8")
    for name in ("one", "two", "three"):
        folder = tmp_path / name
        folder.mkdir()
        (folder / f"{name}.py").write_text("y = 1\n", encoding="utf-8")

    visits = []
    real_scandir = os.scandir

    def scanning(path):
        visits.append(Path(os.fspath(path)).name.casefold())
        return real_scandir(path)

    monkeypatch.setattr(os, "scandir", scanning)
    report = scan_repository(str(tmp_path), limits=_limits(max_directories=2))
    assert report.truncated is True
    assert report.truncation_reason == "directory_count_limit"
    assert _names(report.files) == {"keep.py", "one.py"}
    assert visits == [tmp_path.name.casefold(), "one"]
    assert any(
        skip.reason == "directory_count_limit" and Path(skip.path).name == "two"
        for skip in report.skipped
    )
    assert any(
        skip.reason == "directory_count_limit" and Path(skip.path).name == "three"
        for skip in report.skipped
    )


def test_file_limit_does_not_walk_later_directories(tmp_path, monkeypatch):
    (tmp_path / "a.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "b.py").write_text("y = 1\n", encoding="utf-8")
    for index in range(12):
        (tmp_path / f"empty{index:02d}").mkdir()

    visits = []
    real_scandir = os.scandir

    def scanning(path):
        visits.append(Path(os.fspath(path)).name.casefold())
        return real_scandir(path)

    monkeypatch.setattr(os, "scandir", scanning)
    report = scan_repository(str(tmp_path), limits=_limits(max_files=1))
    assert visits == [tmp_path.name.casefold()]
    assert report.truncated is True
    assert report.truncation_reason == "file_count_limit"
    assert _names(report.files) == {"a.py"}
    skipped = {
        Path(skip.path).name: skip.reason
        for skip in report.skipped
        if skip.reason == "file_count_limit"
    }
    assert skipped["b.py"] == "file_count_limit"
    assert skipped["empty00"] == "file_count_limit"
    assert skipped["empty11"] == "file_count_limit"


class _CountingScan:
    def __init__(self, scan, counter):
        self._scan = scan
        self._counter = counter

    def __enter__(self):
        self._scan.__enter__()
        return self

    def __exit__(self, exc_type, exc, traceback):
        return self._scan.__exit__(exc_type, exc, traceback)

    def __iter__(self):
        for entry in self._scan:
            self._counter[0] += 1
            yield entry


def test_entry_limit_stops_before_the_whole_listing_is_read(tmp_path, monkeypatch):
    for index in range(6):
        (tmp_path / f"f{index}.py").write_text("x = 1\n", encoding="utf-8")
    counter = [0]
    real_scandir = os.scandir

    def scanning(path):
        return _CountingScan(real_scandir(path), counter)

    monkeypatch.setattr(os, "scandir", scanning)
    report = scan_repository(str(tmp_path), limits=_limits(max_entries_per_directory=2))
    assert counter[0] == 3
    assert len(report.files) == 2
    assert report.truncated is True
    assert report.truncation_reason == "directory_entry_limit"
    assert any(skip.reason == "directory_entry_limit" for skip in report.skipped)


def test_directory_at_the_entry_limit_is_complete(tmp_path):
    (tmp_path / "a.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "b.py").write_text("y = 1\n", encoding="utf-8")
    report = scan_repository(str(tmp_path), limits=_limits(max_entries_per_directory=2))
    assert report.truncated is False
    assert report.truncation_reason is None
    assert _names(report.files) == {"a.py", "b.py"}


def test_negative_directory_limits_are_rejected():
    with pytest.raises(ValueError):
        IngestionLimits(max_directories=-1)
    with pytest.raises(ValueError):
        IngestionLimits(max_entries_per_directory=-1)


def test_oversized_file_does_not_block_a_later_file_that_fits(tmp_path, monkeypatch):
    (tmp_path / "a.py").write_bytes(b"x" * 20)
    (tmp_path / "b.py").write_bytes(b"z\n")
    opened = []
    real_open = os.open

    def tracking(file, flags, *args, **kwargs):
        opened.append(Path(os.fspath(file)).name)
        return real_open(file, flags, *args, **kwargs)

    monkeypatch.setattr(os, "open", tracking)
    report = inspect_repository(
        str(tmp_path),
        limits=_limits(max_file_bytes=4, max_total_bytes=2),
    )
    assert _result_names(report) == ["b.py"]
    assert any(
        skip.reason == "oversized_file" and Path(skip.path).name == "a.py"
        for skip in report.skipped
    )
    assert opened == ["b.py"]


def test_file_that_misses_the_budget_does_not_block_a_smaller_later_file(tmp_path, monkeypatch):
    (tmp_path / "a.py").write_bytes(b"aa=1\n")
    (tmp_path / "b.py").write_bytes(b"bbbbbb")
    (tmp_path / "c.py").write_bytes(b"\n")
    opened = []
    real_open = os.open

    def tracking(file, flags, *args, **kwargs):
        opened.append(Path(os.fspath(file)).name)
        return real_open(file, flags, *args, **kwargs)

    monkeypatch.setattr(os, "open", tracking)
    report = inspect_repository(
        str(tmp_path),
        limits=_limits(max_file_bytes=100, max_total_bytes=10),
    )
    assert _result_names(report) == ["a.py", "c.py"]
    assert any(
        skip.reason == "repository_size_limit" and Path(skip.path).name == "b.py"
        for skip in report.skipped
    )
    assert opened == ["a.py", "c.py"]


def test_binary_file_does_not_consume_the_remaining_budget(tmp_path):
    # The binary file fits in the budget, so it is opened and classified.
    # Charging its bytes would leave too little for the valid file.
    (tmp_path / "a.py").write_bytes(b"\x00ab")
    (tmp_path / "b.py").write_bytes(b"z\n")
    report = inspect_repository(
        str(tmp_path),
        limits=_limits(max_file_bytes=100, max_total_bytes=4, binary_probe_bytes=8),
    )
    assert _result_names(report) == ["b.py"]
    assert any(
        skip.reason == "binary_file" and Path(skip.path).name == "a.py"
        for skip in report.skipped
    )


def test_empty_file_fits_when_the_budget_is_exactly_exhausted(tmp_path):
    (tmp_path / "a.py").write_bytes(b"aa=1\n")
    (tmp_path / "b.py").write_bytes(b"")
    report = inspect_repository(
        str(tmp_path),
        limits=_limits(max_file_bytes=100, max_total_bytes=5),
    )
    assert _result_names(report) == ["a.py", "b.py"]
    assert report.results[1]["code_structure"]["symbols"] == []


def test_empty_file_is_readable_with_no_bytes_remaining(tmp_path, monkeypatch):
    path = tmp_path / "empty.py"
    path.write_bytes(b"")
    assert read_file(str(path), bytes_remaining=0) == ""

    one = tmp_path / "one.py"
    one.write_bytes(b"z")
    opened = []
    real_open = os.open

    def tracking(file, flags, *args, **kwargs):
        opened.append(Path(os.fspath(file)).name)
        return real_open(file, flags, *args, **kwargs)

    monkeypatch.setattr(os, "open", tracking)
    with pytest.raises(FileReadError) as exc_info:
        read_file(str(one), bytes_remaining=0)
    assert exc_info.value.reason == "repository_size_limit"
    assert opened == []


def test_files_exactly_at_and_one_byte_over_the_limits(tmp_path, monkeypatch):
    (tmp_path / "exact.py").write_bytes(b"abcd")
    (tmp_path / "over.py").write_bytes(b"abcde")
    (tmp_path / "later.py").write_bytes(b"z\n")
    opened = []
    real_open = os.open

    def tracking(file, flags, *args, **kwargs):
        opened.append(Path(os.fspath(file)).name)
        return real_open(file, flags, *args, **kwargs)

    monkeypatch.setattr(os, "open", tracking)
    per_file = inspect_repository(
        str(tmp_path),
        limits=_limits(max_file_bytes=4, max_total_bytes=100),
    )
    assert _result_names(per_file) == ["exact.py", "later.py"]
    assert any(
        skip.reason == "oversized_file" and Path(skip.path).name == "over.py"
        for skip in per_file.skipped
    )
    assert "over.py" not in opened

    budget = tmp_path / "budget"
    budget.mkdir()
    (budget / "a.py").write_bytes(b"abcd")
    (budget / "b.py").write_bytes(b"e")
    (budget / "c.py").write_bytes(b"")
    report = inspect_repository(
        str(budget),
        limits=_limits(max_file_bytes=10, max_total_bytes=4),
    )
    assert _result_names(report) == ["a.py", "c.py"]
    assert any(
        skip.reason == "repository_size_limit" and Path(skip.path).name == "b.py"
        for skip in report.skipped
    )


class _Entry:
    def __init__(self, entry, stat_result):
        self._entry = entry
        self.name = entry.name
        self._stat = stat_result

    def is_symlink(self):
        return False

    def stat(self, follow_symlinks=True):
        return self._stat


class _Scan:
    def __init__(self, scan, wrapped_name, stat_result):
        self._scan = scan
        self._wrapped_name = wrapped_name
        self._stat = stat_result

    def __enter__(self):
        self._scan.__enter__()
        return self

    def __exit__(self, exc_type, exc, traceback):
        return self._scan.__exit__(exc_type, exc, traceback)

    def __iter__(self):
        for entry in self._scan:
            if entry.name == self._wrapped_name:
                yield _Entry(entry, self._stat)
            else:
                yield entry


def _patch_reparse(monkeypatch, name, stat_result):
    real_scandir = os.scandir

    def scanning(path):
        return _Scan(real_scandir(path), name, stat_result)

    monkeypatch.setattr(os, "scandir", scanning)


def _watch_realpath(monkeypatch):
    seen = []
    real_realpath = os.path.realpath

    def realpath(path):
        seen.append(os.path.basename(os.path.normpath(os.fspath(path))).casefold())
        return real_realpath(path)

    monkeypatch.setattr(os.path, "realpath", realpath)
    return seen


def test_normal_directory_is_traversed(tmp_path):
    nested = tmp_path / "pkg" / "inner"
    nested.mkdir(parents=True)
    (tmp_path / "keep.py").write_text("x = 1\n", encoding="utf-8")
    (nested / "deep.py").write_text("y = 1\n", encoding="utf-8")
    found = discover_files(str(tmp_path))
    assert found.truncated is False
    assert _names(found) == {"keep.py", "deep.py"}


def test_explicit_safe_reparse_tag_can_be_traversed(tmp_path, monkeypatch):
    """The allowlist is opt-in. This tag is not safe unless the test adds it."""
    clouded = tmp_path / "clouded"
    clouded.mkdir()
    (clouded / "inside.py").write_text("inside = True\n", encoding="utf-8")
    (tmp_path / "keep.py").write_text("keep = True\n", encoding="utf-8")
    attributes = stat.FILE_ATTRIBUTE_DIRECTORY | stat.FILE_ATTRIBUTE_REPARSE_POINT
    monkeypatch.setattr(Codepilot, "_SAFE_DIRECTORY_REPARSE_TAGS", frozenset({0x9000001A}))
    directory_stat = type("_Dir", (), {})()
    directory_stat.st_mode = stat.S_IFDIR
    directory_stat.st_reparse_tag = 0x9000001A
    directory_stat.st_file_attributes = attributes
    directory_stat.st_ino = 7
    directory_stat.st_dev = 1
    directory_stat.st_size = 0
    _patch_reparse(monkeypatch, "clouded", directory_stat)

    found = discover_files(str(tmp_path))
    assert _names(found) == {"keep.py", "inside.py"}


def test_mount_point_tag_stays_rejected_if_placed_in_the_safe_set(tmp_path, monkeypatch):
    directory_attribute = getattr(stat, "FILE_ATTRIBUTE_DIRECTORY", None)
    reparse_attribute = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", None)
    mount_tag = getattr(stat, "IO_REPARSE_TAG_MOUNT_POINT", None)
    if directory_attribute is None or reparse_attribute is None or mount_tag is None:
        pytest.skip(
            "Windows reparse constants are unavailable on this OS: "
            "FILE_ATTRIBUTE_DIRECTORY, FILE_ATTRIBUTE_REPARSE_POINT, "
            "and IO_REPARSE_TAG_MOUNT_POINT"
        )
    linked = tmp_path / "linked"
    linked.mkdir()
    (linked / "secret.py").write_text("secret = True\n", encoding="utf-8")
    (tmp_path / "keep.py").write_text("keep = True\n", encoding="utf-8")
    attributes = directory_attribute | reparse_attribute
    monkeypatch.setattr(
        Codepilot,
        "_SAFE_DIRECTORY_REPARSE_TAGS",
        frozenset({mount_tag}),
    )
    directory_stat = type("_Dir", (), {})()
    directory_stat.st_mode = stat.S_IFDIR
    directory_stat.st_reparse_tag = mount_tag
    directory_stat.st_file_attributes = attributes
    directory_stat.st_ino = 7
    directory_stat.st_dev = 1
    directory_stat.st_size = 0
    seen = _watch_realpath(monkeypatch)
    _patch_reparse(monkeypatch, "linked", directory_stat)

    report = scan_repository(str(tmp_path))
    assert _names(report.files) == {"keep.py"}
    assert any(
        skip.reason == "symlink" and Path(skip.path).name == "linked"
        for skip in report.skipped
    )
    assert "linked" not in seen


def test_mocked_symlink_is_not_passed_to_realpath(tmp_path, monkeypatch):
    (tmp_path / "keep.py").write_text("keep = True\n", encoding="utf-8")
    (tmp_path / "alias.py").write_text("alias = True\n", encoding="utf-8")
    linked = tmp_path / "linked"
    linked.mkdir()
    (linked / "secret.py").write_text("secret = True\n", encoding="utf-8")

    class LinkEntry:
        def __init__(self, entry):
            self._entry = entry
            self.name = entry.name

        def is_symlink(self):
            return self.name in {"alias.py", "linked"}

        def stat(self, follow_symlinks=True):
            raise AssertionError("symlink entry was stat'd")

    class LinkScan:
        def __init__(self, scan):
            self._scan = scan

        def __enter__(self):
            self._scan.__enter__()
            return self

        def __exit__(self, exc_type, exc, traceback):
            return self._scan.__exit__(exc_type, exc, traceback)

        def __iter__(self):
            for entry in self._scan:
                if entry.name in {"alias.py", "linked"}:
                    yield LinkEntry(entry)
                else:
                    yield entry

    real_scandir = os.scandir

    def scanning(path):
        return LinkScan(real_scandir(path))

    monkeypatch.setattr(os, "scandir", scanning)
    seen = _watch_realpath(monkeypatch)
    found = discover_files(str(tmp_path))
    assert _names(found) == {"keep.py"}
    assert "alias.py" not in seen
    assert "linked" not in seen
    assert "secret.py" not in _names(found)


def test_path_that_resolves_outside_the_root_is_not_entered(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "keep.py").write_text("x = 1\n", encoding="utf-8")
    escape = repo / "escape"
    escape.mkdir()
    (escape / "secret.py").write_text("secret = True\n", encoding="utf-8")
    real_realpath = os.path.realpath

    def realpath(path):
        if os.path.basename(os.path.normpath(os.fspath(path))).casefold() == "escape":
            return str(tmp_path / "outside")
        return real_realpath(path)

    monkeypatch.setattr(os.path, "realpath", realpath)
    report = scan_repository(str(repo))
    assert _names(report.files) == {"keep.py"}
    assert "secret.py" not in _names(report.files)
    assert any(
        skip.reason == "outside_root" and Path(skip.path).name == "escape"
        for skip in report.skipped
    )


def test_permission_denied_directory_is_incomplete(tmp_path, monkeypatch, capsys):
    (tmp_path / "ok.py").write_text("x = 1\n", encoding="utf-8")
    blocked = tmp_path / "blocked"
    blocked.mkdir()
    (blocked / "hidden.py").write_text("y = 1\n", encoding="utf-8")
    real_scandir = os.scandir

    def scanning(path):
        if os.path.basename(os.path.normpath(path)).casefold() == "blocked":
            raise PermissionError(13, "Permission denied", path)
        return real_scandir(path)

    monkeypatch.setattr(os, "scandir", scanning)
    found = discover_files(str(tmp_path))
    assert isinstance(found, list)
    assert _names(found) == {"ok.py"}
    assert found.truncated is False
    assert found.complete is False
    assert any(
        skip.reason == "permission_denied" and Path(skip.path).name == "blocked"
        for skip in found.skipped
    )

    results = analyze_repository(str(tmp_path))
    assert isinstance(results, list)
    assert results.truncated is False
    assert results.complete is False

    main(str(tmp_path))
    output = capsys.readouterr().out
    assert "Incomplete discovery: some relevant paths were not inspected." in output
    assert "Incomplete analysis: some relevant paths were not inspected." in output
    assert "Complete discovery" not in output
    assert "Truncated discovery" not in output


def test_filesystem_error_is_incomplete(tmp_path, monkeypatch):
    (tmp_path / "ok.py").write_text("x = 1\n", encoding="utf-8")
    blocked = tmp_path / "blocked"
    blocked.mkdir()
    (blocked / "hidden.py").write_text("y = 1\n", encoding="utf-8")
    real_scandir = os.scandir

    def scanning(path):
        if os.path.basename(os.path.normpath(path)).casefold() == "blocked":
            raise OSError(5, "Input/output error", path)
        return real_scandir(path)

    monkeypatch.setattr(os, "scandir", scanning)
    found = discover_files(str(tmp_path))
    assert found.truncated is False
    assert found.complete is False
    assert _names(found) == {"ok.py"}
    assert any(
        skip.reason == "filesystem_error" and Path(skip.path).name == "blocked"
        for skip in found.skipped
    )

    results = analyze_repository(str(tmp_path))
    assert results.truncated is False
    assert results.complete is False
    assert any(
        skip.reason == "filesystem_error" and Path(skip.path).name == "blocked"
        for skip in results.skipped
    )


def test_failed_file_read_makes_analysis_incomplete(tmp_path, monkeypatch, capsys):
    (tmp_path / "ok.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "locked.py").write_text("y = 1\n", encoding="utf-8")
    real_open = os.open

    def fake_open(file, flags, *args, **kwargs):
        if os.path.basename(os.fspath(file)).casefold() == "locked.py":
            raise OSError(5, "Input/output error", file)
        return real_open(file, flags, *args, **kwargs)

    monkeypatch.setattr(os, "open", fake_open)
    found = discover_files(str(tmp_path))
    assert found.complete is True
    assert found.truncated is False
    assert _names(found) == {"ok.py", "locked.py"}

    results = analyze_repository(str(tmp_path))
    assert isinstance(results, list)
    assert _names(item["file_path"] for item in results) == {"ok.py"}
    assert results.truncated is False
    assert results.complete is False
    assert any(
        skip.reason == "filesystem_error" and Path(skip.path).name == "locked.py"
        for skip in results.skipped
    )

    main(str(tmp_path))
    output = capsys.readouterr().out
    assert "Complete discovery: the scan finished within the configured limits." in output
    assert "Incomplete analysis: some relevant paths were not inspected." in output
    assert "Truncated analysis" not in output


def test_ignored_directory_does_not_make_the_scan_incomplete(tmp_path):
    (tmp_path / "keep.py").write_text("x = 1\n", encoding="utf-8")
    ignored = tmp_path / "node_modules"
    ignored.mkdir()
    (ignored / "skip.js").write_text("skip = True\n", encoding="utf-8")
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "config").write_text("secret\n", encoding="utf-8")

    found = discover_files(str(tmp_path))
    assert found.complete is True
    assert found.truncated is False
    assert _names(found) == {"keep.py"}
    assert any(
        skip.reason == "ignored_directory" and Path(skip.path).name == "node_modules"
        for skip in found.skipped
    )

    results = analyze_repository(str(tmp_path))
    assert results.complete is True
    assert results.truncated is False
    assert len(results) == 1


def test_unsupported_and_secret_files_do_not_make_the_scan_incomplete(tmp_path):
    (tmp_path / "keep.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "notes.txt").write_text("hello\n", encoding="utf-8")
    (tmp_path / "id_rsa").write_text("private\n", encoding="utf-8")
    (tmp_path / ".env").write_text("TOKEN=1\n", encoding="utf-8")

    found = discover_files(str(tmp_path))
    assert found.complete is True
    assert found.truncated is False
    assert _names(found) == {"keep.py", "notes.txt", "id_rsa", ".env"}

    results = analyze_repository(str(tmp_path))
    assert results.complete is True
    assert results.truncated is False
    assert _names(item["file_path"] for item in results) == {"keep.py"}
    reasons = {Path(skip.path).name: skip.reason for skip in results.skipped}
    assert reasons["notes.txt"] == "unsupported_extension"
    assert reasons["id_rsa"] == "secret_filename"
    assert reasons[".env"] == "secret_filename"


def test_resource_limit_is_reported_separately_from_incomplete(tmp_path, capsys):
    (tmp_path / "a.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "b.py").write_text("y = 1\n", encoding="utf-8")
    limits = _limits(max_files=1)

    found = discover_files(str(tmp_path), limits=limits)
    assert isinstance(found, list)
    assert found.truncated is True
    assert found.complete is True
    assert found.truncation_reason == "file_count_limit"

    results = analyze_repository(str(tmp_path), limits=limits)
    assert isinstance(results, list)
    assert results.truncated is True
    assert results.complete is True
    assert results.truncation_reason == "file_count_limit"

    main(str(tmp_path), limits=limits)
    output = capsys.readouterr().out
    assert "Truncated discovery: the scan stopped (file_count_limit)." in output
    assert "Truncated analysis: the scan stopped (file_count_limit)." in output
    assert "Incomplete discovery" not in output
    assert "Incomplete analysis" not in output
    assert "Complete discovery" not in output
    assert "Complete analysis" not in output


def test_successful_scan_reports_complete(tmp_path, capsys):
    (tmp_path / "keep.py").write_text("x = 1\n", encoding="utf-8")
    nested = tmp_path / "pkg"
    nested.mkdir()
    (nested / "more.py").write_text("y = 1\n", encoding="utf-8")

    found = discover_files(str(tmp_path))
    assert isinstance(found, list)
    assert list(found) == list(found)
    assert found.complete is True
    assert found.truncated is False
    assert found.truncation_reason is None
    assert _names(found) == {"keep.py", "more.py"}

    results = analyze_repository(str(tmp_path))
    assert isinstance(results, list)
    assert results.complete is True
    assert results.truncated is False
    assert results.truncation_reason is None
    assert len(results) == 2

    main(str(tmp_path))
    output = capsys.readouterr().out
    assert "Complete discovery: the scan finished within the configured limits." in output
    assert "Complete analysis: the scan finished within the configured limits." in output


def test_unsafe_reparse_point_is_incomplete(tmp_path, monkeypatch):
    clouded = tmp_path / "clouded"
    clouded.mkdir()
    (clouded / "inside.py").write_text("inside = True\n", encoding="utf-8")
    (tmp_path / "keep.py").write_text("keep = True\n", encoding="utf-8")
    attributes = stat.FILE_ATTRIBUTE_DIRECTORY | stat.FILE_ATTRIBUTE_REPARSE_POINT
    directory_stat = type("_Dir", (), {})()
    directory_stat.st_mode = stat.S_IFDIR
    directory_stat.st_reparse_tag = 0x9000001A
    directory_stat.st_file_attributes = attributes
    directory_stat.st_ino = 7
    directory_stat.st_dev = 1
    directory_stat.st_size = 0
    _patch_reparse(monkeypatch, "clouded", directory_stat)

    found = discover_files(str(tmp_path))
    assert found.truncated is False
    assert found.complete is False
    assert _names(found) == {"keep.py"}
    assert any(
        skip.reason == "reparse_point" and Path(skip.path).name == "clouded"
        for skip in found.skipped
    )

    results = analyze_repository(str(tmp_path))
    assert results.truncated is False
    assert results.complete is False


def test_symlink_skip_makes_discovery_incomplete(tmp_path, monkeypatch):
    (tmp_path / "keep.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "alias.py").write_text("y = 1\n", encoding="utf-8")

    class LinkEntry:
        def __init__(self, entry):
            self._entry = entry
            self.name = entry.name

        def is_symlink(self):
            return self.name == "alias.py"

        def stat(self, follow_symlinks=True):
            raise AssertionError("symlink entry was stat'd")

    class LinkScan:
        def __init__(self, scan):
            self._scan = scan

        def __enter__(self):
            self._scan.__enter__()
            return self

        def __exit__(self, exc_type, exc, traceback):
            return self._scan.__exit__(exc_type, exc, traceback)

        def __iter__(self):
            for entry in self._scan:
                if entry.name == "alias.py":
                    yield LinkEntry(entry)
                else:
                    yield entry

    real_scandir = os.scandir

    def scanning(path):
        return LinkScan(real_scandir(path))

    monkeypatch.setattr(os, "scandir", scanning)
    found = discover_files(str(tmp_path))
    assert isinstance(found, list)
    assert found.truncated is False
    assert found.truncation_reason is None
    assert found.complete is False
    assert _names(found) == {"keep.py"}
    assert any(
        skip.reason == "symlink" and Path(skip.path).name == "alias.py"
        for skip in found.skipped
    )


def test_outside_root_path_makes_discovery_incomplete(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "keep.py").write_text("x = 1\n", encoding="utf-8")
    escape = repo / "escape"
    escape.mkdir()
    (escape / "secret.py").write_text("secret = True\n", encoding="utf-8")
    real_realpath = os.path.realpath

    def realpath(path):
        if os.path.basename(os.path.normpath(os.fspath(path))).casefold() == "escape":
            return str(tmp_path / "outside")
        return real_realpath(path)

    monkeypatch.setattr(os.path, "realpath", realpath)
    found = discover_files(str(repo))
    assert isinstance(found, list)
    assert found.truncated is False
    assert found.truncation_reason is None
    assert found.complete is False
    assert _names(found) == {"keep.py"}
    assert any(
        skip.reason == "outside_root" and Path(skip.path).name == "escape"
        for skip in found.skipped
    )


def test_syntax_error_makes_analysis_incomplete(tmp_path):
    (tmp_path / "good.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "bad.py").write_text("def (\n", encoding="utf-8")

    found = discover_files(str(tmp_path))
    assert found.complete is True
    assert found.truncated is False

    results = analyze_repository(str(tmp_path))
    assert isinstance(results, list)
    assert results.truncated is False
    assert results.truncation_reason is None
    assert results.complete is False
    assert _names(item["file_path"] for item in results) == {"good.py"}
    assert any(
        skip.reason == "syntax_error" and Path(skip.path).name == "bad.py"
        for skip in results.skipped
    )


def test_ignored_directories_and_unsupported_files_stay_complete(tmp_path):
    (tmp_path / "keep.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "notes.txt").write_text("hello\n", encoding="utf-8")
    ignored = tmp_path / "node_modules"
    ignored.mkdir()
    (ignored / "skip.js").write_text("skip = True\n", encoding="utf-8")

    found = discover_files(str(tmp_path))
    assert found.complete is True
    assert found.truncated is False
    assert _names(found) == {"keep.py", "notes.txt"}
    assert any(
        skip.reason == "ignored_directory" and Path(skip.path).name == "node_modules"
        for skip in found.skipped
    )

    results = analyze_repository(str(tmp_path))
    assert results.complete is True
    assert results.truncated is False
    assert _names(item["file_path"] for item in results) == {"keep.py"}
    assert any(
        skip.reason == "unsupported_extension" and Path(skip.path).name == "notes.txt"
        for skip in results.skipped
    )
