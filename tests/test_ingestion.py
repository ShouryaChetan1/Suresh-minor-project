import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from Codepilot import RepositoryDiscoveryError, discover_files


IGNORED_DIRECTORY_NAMES = (
    ".git",
    "node_modules",
    "__pycache__",
    ".venv",
    "venv",
    "env",
    "dist",
    "build",
    ".pytest_cache",
    ".tox",
    ".mypy_cache",
    ".next",
    "coverage",
    "vendor",
    "target",
)


def _names(paths):
    return {Path(path).name for path in paths}


def _assert_inside(root, paths):
    root_key = os.path.normcase(os.path.normpath(os.path.realpath(root)))
    assert paths, "expected at least one discovered path"
    for path in paths:
        assert isinstance(path, str)
        assert ".." not in Path(path).parts
        lexical = os.path.normcase(os.path.abspath(path))
        resolved = os.path.normcase(os.path.normpath(os.path.realpath(path)))
        assert os.path.commonpath((root_key, lexical)) == root_key
        assert os.path.commonpath((root_key, resolved)) == root_key


def _remove_link(path):
    if not os.path.lexists(path):
        return
    try:
        os.unlink(path)
    except OSError:
        os.rmdir(path)


def test_nested_source_files_are_discovered(tmp_path):
    (tmp_path / "README.md").write_text("# notes\n", encoding="utf-8")
    nested = tmp_path / "src" / "pkg" / "impl"
    nested.mkdir(parents=True)
    (tmp_path / "src" / "app.py").write_text("def app():\n    return 1\n", encoding="utf-8")
    (nested / "worker.py").write_text("def work():\n    return 2\n", encoding="utf-8")
    (nested / "notes.txt").write_text("notes\n", encoding="utf-8")
    spaced = tmp_path / "my project" / "模块"
    spaced.mkdir(parents=True)
    (spaced / "view.js").write_text("export const n = 1;\n", encoding="utf-8")

    found = discover_files(str(tmp_path))
    assert _names(found) == {"README.md", "app.py", "worker.py", "notes.txt", "view.js"}
    _assert_inside(tmp_path, found)


@pytest.mark.parametrize("directory_name", IGNORED_DIRECTORY_NAMES)
def test_ignored_directories_are_excluded_including_when_nested(tmp_path, directory_name):
    (tmp_path / "keep.py").write_text("keep = True\n", encoding="utf-8")
    (tmp_path / "pkg" / "sub").mkdir(parents=True)
    (tmp_path / "pkg" / "sub" / "stay.py").write_text("stay = True\n", encoding="utf-8")

    top_hidden = tmp_path / directory_name / "skip.py"
    top_hidden.parent.mkdir()
    top_hidden.write_text("skip = True\n", encoding="utf-8")

    nested_hidden = tmp_path / "pkg" / "sub" / directory_name / "deeper" / "skip.py"
    nested_hidden.parent.mkdir(parents=True)
    nested_hidden.write_text("skip = True\n", encoding="utf-8")

    found = discover_files(str(tmp_path))
    assert _names(found) == {"keep.py", "stay.py"}
    _assert_inside(tmp_path, found)


def test_ignored_directory_names_are_case_insensitive(tmp_path):
    (tmp_path / "keep.py").write_text("keep = True\n", encoding="utf-8")
    for folder in (".GIT", "NoDe_MoDuLeS"):
        hidden = tmp_path / "nested" / folder / "skip.py"
        hidden.parent.mkdir(parents=True)
        hidden.write_text("skip = True\n", encoding="utf-8")

    found = discover_files(str(tmp_path))
    assert _names(found) == {"keep.py"}


def test_file_with_an_ignored_directory_name_is_discovered(tmp_path):
    (tmp_path / "build").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "app.py").write_text("y = 2\n", encoding="utf-8")

    found = discover_files(str(tmp_path))
    assert _names(found) == {"build", "app.py"}


def test_empty_directories_are_handled(tmp_path):
    (tmp_path / "empty").mkdir()
    (tmp_path / "empty" / "nested_empty").mkdir()
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "main.py").write_text("x = 1\n", encoding="utf-8")

    found = discover_files(str(tmp_path))
    assert _names(found) == {"main.py"}
    _assert_inside(tmp_path, found)


def test_empty_repository_returns_empty_list(tmp_path):
    assert discover_files(str(tmp_path)) == []


def test_missing_repository_path_raises(tmp_path):
    missing = tmp_path / "no-such-repo"
    with pytest.raises(RepositoryDiscoveryError) as exc_info:
        discover_files(str(missing))
    message = str(exc_info.value)
    assert "does not exist" in message
    assert str(missing) in message


def test_file_repository_path_raises(tmp_path):
    path = tmp_path / "not_a_repo.py"
    path.write_text("x = 1\n", encoding="utf-8")
    with pytest.raises(RepositoryDiscoveryError) as exc_info:
        discover_files(str(path))
    message = str(exc_info.value)
    assert "not a directory" in message
    assert str(path) in message


def test_symlinked_files_are_skipped(tmp_path):
    outside = tmp_path / "outside.py"
    outside.write_text("secret = True\n", encoding="utf-8")
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "keep.py").write_text("keep = True\n", encoding="utf-8")
    inside = repo / "real.py"
    inside.write_text("real = True\n", encoding="utf-8")
    external_link = repo / "alias.py"
    internal_link = repo / "real_link.py"
    try:
        try:
            os.symlink(outside, external_link)
            os.symlink(inside, internal_link)
        except (OSError, NotImplementedError) as exc:
            pytest.skip(f"symbolic links are not available on this OS: {exc}")
        found = discover_files(str(repo))
    finally:
        _remove_link(external_link)
        _remove_link(internal_link)

    assert _names(found) == {"keep.py", "real.py"}
    _assert_inside(repo, found)


def test_symlinked_directories_are_skipped(tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.py").write_text("secret = True\n", encoding="utf-8")
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "keep.py").write_text("keep = True\n", encoding="utf-8")
    real = repo / "real"
    real.mkdir()
    (real / "inside.py").write_text("inside = True\n", encoding="utf-8")
    external_link = repo / "linked"
    internal_link = repo / "alias"
    try:
        try:
            os.symlink(outside, external_link, target_is_directory=True)
            os.symlink(real, internal_link, target_is_directory=True)
        except (OSError, NotImplementedError) as exc:
            pytest.skip(f"symbolic links are not available on this OS: {exc}")
        found = discover_files(str(repo))
    finally:
        _remove_link(external_link)
        _remove_link(internal_link)

    assert _names(found) == {"keep.py", "inside.py"}
    assert all("linked" not in Path(path).parts for path in found)
    assert all("alias" not in Path(path).parts for path in found)
    _assert_inside(repo, found)


class _SymlinkEntryProxy:
    def __init__(self, entry, symlink_names):
        self._entry = entry
        self.name = entry.name
        self._symlink_names = symlink_names

    def is_symlink(self):
        if self.name in self._symlink_names:
            return True
        return self._entry.is_symlink()

    def stat(self, follow_symlinks=True):
        return self._entry.stat(follow_symlinks=follow_symlinks)

    def is_dir(self, follow_symlinks=True):
        return self._entry.is_dir(follow_symlinks=follow_symlinks)

    def is_file(self, follow_symlinks=True):
        return self._entry.is_file(follow_symlinks=follow_symlinks)


class _SymlinkScanProxy:
    def __init__(self, scan, symlink_names):
        self._scan = scan
        self._symlink_names = symlink_names

    def __enter__(self):
        self._scan.__enter__()
        return self

    def __exit__(self, exc_type, exc, traceback):
        return self._scan.__exit__(exc_type, exc, traceback)

    def __iter__(self):
        for entry in self._scan:
            yield _SymlinkEntryProxy(entry, self._symlink_names)


def test_entries_reported_as_symlinks_are_not_followed(tmp_path, monkeypatch):
    """Cover the symlink branch when the OS cannot create real links."""
    (tmp_path / "keep.py").write_text("keep = True\n", encoding="utf-8")
    (tmp_path / "alias.py").write_text("alias = True\n", encoding="utf-8")
    linked = tmp_path / "linked"
    linked.mkdir()
    (linked / "secret.py").write_text("secret = True\n", encoding="utf-8")

    real_scandir = os.scandir

    def scanning(path):
        return _SymlinkScanProxy(real_scandir(path), {"alias.py", "linked"})

    monkeypatch.setattr(os, "scandir", scanning)
    found = discover_files(str(tmp_path))
    assert _names(found) == {"keep.py"}
    _assert_inside(tmp_path, found)


def _junction_tag(path):
    info = os.lstat(path)
    return getattr(info, "st_reparse_tag", None)


def _create_junction(link, target):
    completed = subprocess.run(
        ["cmd", "/c", "mklink", "/J", str(link), str(target)],
        capture_output=True,
        text=True,
        check=False,
    )
    mount_tag = getattr(stat, "IO_REPARSE_TAG_MOUNT_POINT", None)
    if completed.returncode != 0 or not os.path.lexists(link) or _junction_tag(link) != mount_tag:
        pytest.skip(
            "directory junctions are not available on this OS: "
            + (completed.stderr or completed.stdout or "mklink failed").strip()
        )


def test_directory_junctions_are_not_traversed(tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.py").write_text("secret = True\n", encoding="utf-8")
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "keep.py").write_text("keep = True\n", encoding="utf-8")
    real = repo / "real"
    real.mkdir()
    (real / "inside.py").write_text("inside = True\n", encoding="utf-8")
    external = repo / "linked"
    internal = repo / "alias"
    try:
        _create_junction(external, outside)
        _create_junction(internal, real)
        found = discover_files(str(repo))
    finally:
        _remove_link(external)
        _remove_link(internal)

    assert _names(found) == {"keep.py", "inside.py"}
    assert all("linked" not in Path(path).parts for path in found)
    assert all("alias" not in Path(path).parts for path in found)
    assert "secret.py" not in _names(found)
    _assert_inside(repo, found)


def test_permission_error_in_one_directory_does_not_abort_scan(tmp_path, monkeypatch):
    (tmp_path / "ok.py").write_text("ok = True\n", encoding="utf-8")
    blocked = tmp_path / "blocked"
    blocked.mkdir()
    (blocked / "hidden.py").write_text("hidden = True\n", encoding="utf-8")
    nested = tmp_path / "nested"
    nested.mkdir()
    (nested / "seen.py").write_text("seen = True\n", encoding="utf-8")

    real_scandir = os.scandir

    def scanning(path):
        if os.path.basename(os.path.normpath(path)).casefold() == "blocked":
            raise PermissionError(13, "Permission denied", path)
        return real_scandir(path)

    monkeypatch.setattr(os, "scandir", scanning)
    found = discover_files(str(tmp_path))
    assert _names(found) == {"ok.py", "seen.py"}
    _assert_inside(tmp_path, found)


class _EntryProxy:
    def __init__(self, entry, failing_name):
        self._entry = entry
        self.name = entry.name
        self._failing_name = failing_name

    def is_symlink(self):
        if self.name == self._failing_name:
            raise OSError("cannot inspect directory entry")
        return self._entry.is_symlink()

    def stat(self, follow_symlinks=True):
        return self._entry.stat(follow_symlinks=follow_symlinks)

    def is_dir(self, follow_symlinks=True):
        return self._entry.is_dir(follow_symlinks=follow_symlinks)

    def is_file(self, follow_symlinks=True):
        return self._entry.is_file(follow_symlinks=follow_symlinks)


class _ScanProxy:
    def __init__(self, scan, failing_name):
        self._scan = scan
        self._failing_name = failing_name

    def __enter__(self):
        self._scan.__enter__()
        return self

    def __exit__(self, exc_type, exc, traceback):
        return self._scan.__exit__(exc_type, exc, traceback)

    def __iter__(self):
        for entry in self._scan:
            yield _EntryProxy(entry, self._failing_name)


def test_per_entry_oserror_does_not_abort_scan(tmp_path, monkeypatch):
    (tmp_path / "ok.py").write_text("ok = True\n", encoding="utf-8")
    (tmp_path / "bad.py").write_text("bad = True\n", encoding="utf-8")
    nested = tmp_path / "nested"
    nested.mkdir()
    (nested / "seen.py").write_text("seen = True\n", encoding="utf-8")

    real_scandir = os.scandir

    def scanning(path):
        return _ScanProxy(real_scandir(path), "bad.py")

    monkeypatch.setattr(os, "scandir", scanning)
    found = discover_files(str(tmp_path))
    assert _names(found) == {"ok.py", "seen.py"}
    _assert_inside(tmp_path, found)


def test_discovered_paths_stay_inside_repository_root(tmp_path):
    repo = tmp_path / "repo"
    nested = repo / "a" / "b"
    nested.mkdir(parents=True)
    (repo / "top.txt").write_text("top\n", encoding="utf-8")
    (nested / "deep.py").write_text("deep = True\n", encoding="utf-8")
    outside = tmp_path / "outside.py"
    outside.write_text("outside = True\n", encoding="utf-8")

    noncanonical = os.path.join(str(repo), "..", repo.name)
    found = discover_files(noncanonical)
    assert _names(found) == {"top.txt", "deep.py"}
    _assert_inside(repo, found)
    assert all(os.path.normcase(os.path.realpath(outside)) != os.path.normcase(os.path.realpath(path)) for path in found)
