"""Resource limits, confinement, and link handling for discovery.

Real symlink and junction coverage is marked as such. Tests that patch
directory entries say they are mocked and do not claim the operating
system created a link.
"""
import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from Codepilot import (
    IngestionLimits,
    RepositoryDiscoveryError,
    _is_inside_root,
    discover_files,
    scan_repository,
)


def _names(paths):
    return {Path(path).name for path in paths}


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


def test_default_limits_match_the_milestone():
    limits = IngestionLimits()
    assert limits.max_files == 20_000
    assert limits.max_directory_depth == 40
    assert limits.max_directories == 20_000
    assert limits.max_entries_per_directory == 10_000
    assert limits.max_file_bytes == 1024 * 1024
    assert limits.max_total_bytes == 50 * 1024 * 1024
    assert limits.binary_probe_bytes == 8 * 1024


def test_negative_limits_raise_and_are_not_swallowed():
    with pytest.raises(ValueError):
        IngestionLimits(max_files=-1)


def test_invalid_limits_type_is_not_swallowed(tmp_path):
    with pytest.raises(TypeError):
        discover_files(str(tmp_path), limits="nope")


def test_directory_that_only_shares_an_ignored_prefix_is_kept(tmp_path):
    nested = tmp_path / "environment" / "pkg"
    nested.mkdir(parents=True)
    (nested / "app.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "envfile.py").write_text("y = 1\n", encoding="utf-8")

    found = discover_files(str(tmp_path))
    assert _names(found) == {"app.py", "envfile.py"}


def test_sibling_directory_with_a_shared_name_prefix_is_outside(tmp_path):
    repo = tmp_path / "repo"
    other = tmp_path / "repo2"
    repo.mkdir()
    other.mkdir()
    (repo / "keep.py").write_text("keep = True\n", encoding="utf-8")
    (other / "secret.py").write_text("secret = True\n", encoding="utf-8")

    found = discover_files(str(repo))
    assert _names(found) == {"keep.py"}
    assert not _is_inside_root(str(repo), str(other / "secret.py"))


def test_extended_length_prefix_stays_inside_the_root(tmp_path):
    (tmp_path / "keep.py").write_text("keep = True\n", encoding="utf-8")
    root = str(tmp_path)
    child = str(tmp_path / "keep.py")
    extended_root = "\\\\?\\" + root
    extended_child = "\\\\?\\" + child
    assert _is_inside_root(extended_root, child)
    assert _is_inside_root(root, extended_child)
    assert not _is_inside_root(root, "D:\\outside\\secret.py")


def test_max_directory_depth_keeps_files_at_the_boundary(tmp_path):
    (tmp_path / "keep.py").write_text("def keep():\n    return 1\n", encoding="utf-8")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "mid.py").write_text("def mid():\n    return 1\n", encoding="utf-8")
    (tmp_path / "sub" / "nested").mkdir()
    (tmp_path / "sub" / "nested" / "deep.py").write_text(
        "def deep():\n    return 1\n",
        encoding="utf-8",
    )

    limits = _limits(max_directory_depth=1)
    found = discover_files(str(tmp_path), limits=limits)
    assert _names(found) == {"keep.py", "mid.py"}

    report = scan_repository(str(tmp_path), limits=limits)
    depth_skips = [skip for skip in report.skipped if skip.reason == "depth_limit"]
    assert [Path(skip.path).name for skip in depth_skips] == ["nested"]
    assert "deep.py" not in _names(report.files)


def test_depth_zero_returns_only_root_files(tmp_path):
    (tmp_path / "keep.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "mid.py").write_text("y = 1\n", encoding="utf-8")

    report = scan_repository(str(tmp_path), limits=_limits(max_directory_depth=0))
    assert _names(report.files) == {"keep.py"}
    assert any(
        skip.reason == "depth_limit" and Path(skip.path).name == "sub"
        for skip in report.skipped
    )


def test_max_discovered_files_stops_the_walk(tmp_path):
    for name in ("c.py", "a.py", "b.py"):
        (tmp_path / name).write_text(f"def {name[0]}():\n    return 1\n", encoding="utf-8")

    report = scan_repository(str(tmp_path), limits=_limits(max_files=2))
    assert _names(report.files) == {"a.py", "b.py"}
    assert report.truncated is True
    limited = [skip for skip in report.skipped if skip.reason == "file_count_limit"]
    assert [Path(skip.path).name for skip in limited] == ["c.py"]


class _Stat:
    def __init__(self, mode, tag, attributes, ino=99, dev=1, size=0):
        self.st_mode = mode
        self.st_reparse_tag = tag
        self.st_file_attributes = attributes
        self.st_ino = ino
        self.st_dev = dev
        self.st_size = size


class _Entry:
    def __init__(self, entry, stat_result):
        self._entry = entry
        self.name = entry.name
        self._stat = stat_result

    def is_symlink(self):
        return False

    def stat(self, follow_symlinks=True):
        return self._stat

    def is_dir(self, follow_symlinks=True):
        return True

    def is_file(self, follow_symlinks=True):
        return False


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


def test_mocked_unknown_reparse_directory_is_not_traversed(tmp_path, monkeypatch):
    """Mocked cloud reparse tag. Unknown directory tags are not entered.

    This does not create a real cloud placeholder. realpath is not asked to
    resolve the tagged directory.
    """
    clouded = tmp_path / "clouded"
    clouded.mkdir()
    (clouded / "inside.py").write_text("inside = True\n", encoding="utf-8")
    (tmp_path / "keep.py").write_text("keep = True\n", encoding="utf-8")
    attributes = stat.FILE_ATTRIBUTE_DIRECTORY | stat.FILE_ATTRIBUTE_REPARSE_POINT
    _patch_reparse(
        monkeypatch,
        "clouded",
        _Stat(stat.S_IFDIR, 0x9000001A, attributes),
    )
    real_realpath = os.path.realpath
    seen = []

    def realpath(path):
        seen.append(os.path.basename(os.path.normpath(os.fspath(path))).casefold())
        return real_realpath(path)

    monkeypatch.setattr(os.path, "realpath", realpath)

    report = scan_repository(str(tmp_path))
    assert _names(report.files) == {"keep.py"}
    assert report.truncated is False
    assert any(
        skip.reason == "reparse_point" and Path(skip.path).name == "clouded"
        for skip in report.skipped
    )
    assert "clouded" not in seen
    assert "inside.py" not in _names(report.files)


def test_mocked_junction_tag_is_not_traversed(tmp_path, monkeypatch):
    """Mocked mount-point tag. This does not create a real directory junction."""
    linked = tmp_path / "linked"
    linked.mkdir()
    (linked / "secret.py").write_text("secret = True\n", encoding="utf-8")
    (tmp_path / "keep.py").write_text("keep = True\n", encoding="utf-8")
    attributes = stat.FILE_ATTRIBUTE_DIRECTORY | stat.FILE_ATTRIBUTE_REPARSE_POINT
    _patch_reparse(
        monkeypatch,
        "linked",
        _Stat(stat.S_IFDIR, stat.IO_REPARSE_TAG_MOUNT_POINT, attributes),
    )

    report = scan_repository(str(tmp_path))
    assert _names(report.files) == {"keep.py"}
    assert any(
        skip.reason == "symlink" and Path(skip.path).name == "linked"
        for skip in report.skipped
    )


def test_mocked_directory_reparse_without_a_tag_is_not_traversed(tmp_path, monkeypatch):
    """Mocked missing tag. A real junction is covered in test_ingestion.py."""
    linked = tmp_path / "linked"
    linked.mkdir()
    (linked / "secret.py").write_text("secret = True\n", encoding="utf-8")
    (tmp_path / "keep.py").write_text("keep = True\n", encoding="utf-8")
    attributes = stat.FILE_ATTRIBUTE_DIRECTORY | stat.FILE_ATTRIBUTE_REPARSE_POINT
    _patch_reparse(monkeypatch, "linked", _Stat(stat.S_IFDIR, 0, attributes))

    found = discover_files(str(tmp_path))
    assert _names(found) == {"keep.py"}


class _DeviceEntry:
    name = "nul.py"

    def is_symlink(self):
        raise AssertionError("reserved device name was inspected as a symlink")

    def stat(self, follow_symlinks=True):
        raise AssertionError("reserved device name was stat'd")


class _DeviceScan:
    def __init__(self, scan):
        self._scan = scan
        self._added = False

    def __enter__(self):
        self._scan.__enter__()
        return self

    def __exit__(self, exc_type, exc, traceback):
        return self._scan.__exit__(exc_type, exc, traceback)

    def __iter__(self):
        for entry in self._scan:
            yield entry
        if not self._added:
            self._added = True
            yield _DeviceEntry()


def test_mocked_reserved_device_name_is_not_opened(tmp_path, monkeypatch):
    """Mocked directory entry. This does not create a real DOS device."""
    (tmp_path / "keep.py").write_text("keep = True\n", encoding="utf-8")
    real_scandir = os.scandir

    def scanning(path):
        return _DeviceScan(real_scandir(path))

    monkeypatch.setattr(os, "scandir", scanning)
    report = scan_repository(str(tmp_path))
    assert _names(report.files) == {"keep.py"}
    assert any(
        skip.reason == "unsupported_filetype" and Path(skip.path).name == "nul.py"
        for skip in report.skipped
    )


def test_real_symlink_root_is_rejected_when_the_os_allows_it(tmp_path):
    """Real symlink. Skips when the OS refuses to create one."""
    target = tmp_path / "target"
    target.mkdir()
    (target / "keep.py").write_text("keep = True\n", encoding="utf-8")
    link = tmp_path / "link"
    try:
        os.symlink(target, link, target_is_directory=True)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"symbolic links are not available on this OS: {exc}")

    with pytest.raises(RepositoryDiscoveryError) as exc_info:
        discover_files(str(link))
    assert "not a directory" in str(exc_info.value)


def test_mocked_symlink_root_is_rejected(tmp_path, monkeypatch):
    """Mocked lstat. This does not prove real symlink behavior."""
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "keep.py").write_text("keep = True\n", encoding="utf-8")

    class LinkStat:
        st_mode = stat.S_IFLNK
        st_ino = 1
        st_dev = 1
        st_size = 0
        st_reparse_tag = stat.IO_REPARSE_TAG_SYMLINK
        st_file_attributes = stat.FILE_ATTRIBUTE_REPARSE_POINT

    real_lstat = os.lstat
    repo_key = os.path.normcase(os.path.abspath(repo))

    def lstat(path, *args, **kwargs):
        if os.path.normcase(os.path.abspath(path)) == repo_key:
            return LinkStat()
        return real_lstat(path, *args, **kwargs)

    monkeypatch.setattr(os, "lstat", lstat)
    with pytest.raises(RepositoryDiscoveryError) as exc_info:
        discover_files(str(repo))
    assert "not a directory" in str(exc_info.value)


def test_real_junction_root_is_rejected_when_supported(tmp_path):
    """Real directory junction used as the repository root."""
    target = tmp_path / "target"
    target.mkdir()
    (target / "secret.py").write_text("secret = True\n", encoding="utf-8")
    link = tmp_path / "link"
    completed = subprocess.run(
        ["cmd", "/c", "mklink", "/J", str(link), str(target)],
        capture_output=True,
        text=True,
        check=False,
    )
    mount_tag = getattr(stat, "IO_REPARSE_TAG_MOUNT_POINT", None)
    tag = getattr(os.lstat(link), "st_reparse_tag", None) if os.path.lexists(link) else None
    if completed.returncode != 0 or tag != mount_tag:
        pytest.skip("directory junctions are not available on this OS")
    try:
        with pytest.raises(RepositoryDiscoveryError) as exc_info:
            discover_files(str(link))
        assert "not a directory" in str(exc_info.value)
    finally:
        os.rmdir(link)
