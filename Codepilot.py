"""CodePilot AI — Python repository analysis prototype.

In scope for this milestone:
- Top-level functions and classes
- Methods on those classes
- async def at module level and as class methods
- Duplicate definitions kept as separate symbols
- Calls: ast.Name and recursive ast.Attribute chains only

Deferred:
- Nested functions and nested classes (not indexed; calls inside them
  are not attached to the enclosing symbol)
- Advanced parameter metadata (*args, annotations, defaults, etc.)
- Cross-file resolution, import wiring, embeddings
- .gitignore support, content-based secret scanning, and GitHub ingestion

Repository ingestion is bounded by IngestionLimits. Filename and extension
filtering skips well-known secret filenames, key and certificate extensions,
and lockfiles. It does not read file contents and does not guarantee that a
repository contains no secrets.

Discovery limits cover files, directories, depth, and entries per directory.
A scan that hits one of those limits is reported as truncated. Permission
errors, filesystem errors, unsafe reparse points, symlinks, paths outside
the root, failed file reads, and syntax errors are reported as incomplete.
Neither is a successful full scan.

Symlinks, directory junctions, and directory reparse points are not followed
unless the reparse tag is in the explicit safe set. That set is empty.
Python 3.11 on Windows has no O_NOFOLLOW and cannot open a directory by a
file descriptor for scandir. Before a file is read, the pre-open lstat
identity is compared with fstat of the opened descriptor. A missing file
index is not treated as a match: the read is refused, and a directory
listing is discarded. These checks narrow races. They are not perfect
TOCTOU protection.

read_file keeps the original universal-newline behavior of
open(path, encoding="utf-8").
"""
import os
import stat
import ast
import sys
import hashlib
import keyword
from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType


source_code = """
class AuthService:
    def authenticate(self, username, password):
        user = get_user(username)

        if verify_password(password, user.password):
            save_user(user)

    def logout(self, username):
        delete_session(username)
"""


class RepositoryDiscoveryError(Exception):
    """The repository root cannot be scanned."""


class FileReadError(Exception):
    """A single file could not be returned as text.

    ``reason`` is a stable skip code. The message does not include file
    contents. ``charged_bytes`` is always 0: a rejected read does not consume
    the cumulative source budget. An empty file is not an error.
    """

    def __init__(self, reason, message, path=None, charged_bytes=0):
        super().__init__(message)
        self.reason = reason
        self.path = path
        self.charged_bytes = 0


@dataclass(frozen=True)
class IngestionLimits:
    """Resource caps for discovery and reading.

    A file of size ``max_file_bytes`` is allowed. One byte more is
    ``oversized_file`` and is not read or charged against the budget.
    ``max_total_bytes`` is the sum of UTF-8 bytes in Python text that was
    accepted. A file whose on-disk size is larger than the bytes still
    available is skipped with ``repository_size_limit`` and does not reduce
    the budget. Later
    files are still examined, including a smaller file that fits. Binary
    files and other rejected reads are not charged. An empty file occupies
    no bytes, so it still fits when the budget is already exhausted.

    Discovery keeps at most ``max_files`` regular files, visits at most
    ``max_directories`` directories, and does not enter a directory deeper
    than ``max_directory_depth`` (depth 0 is the root). One directory
    contributes at most ``max_entries_per_directory`` classified entries.
    Reaching any of these limits marks the scan truncated and records why.
    Directories are not queued past the directory cap. After the file cap
    is reached, directories that have not been visited are not walked.

    Binary detection inspects only the first ``binary_probe_bytes`` of a
    file that is already under the size cap. A NUL byte after that window
    is not treated as binary.
    """

    max_files: int = 20_000
    max_directory_depth: int = 40
    max_directories: int = 20_000
    max_entries_per_directory: int = 10_000
    max_file_bytes: int = 1024 * 1024
    max_total_bytes: int = 50 * 1024 * 1024
    binary_probe_bytes: int = 8 * 1024

    def __post_init__(self):
        integer_fields = (
            "max_files",
            "max_directory_depth",
            "max_directories",
            "max_entries_per_directory",
            "max_file_bytes",
            "max_total_bytes",
            "binary_probe_bytes",
        )
        for name in integer_fields:
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        if self.binary_probe_bytes < 1:
            raise ValueError("binary_probe_bytes must be at least 1")


@dataclass(frozen=True)
class IngestionSkip:
    path: str
    reason: str


@dataclass(frozen=True)
class DiscoveryResult:
    root: str
    files: tuple
    skipped: tuple
    truncated: bool = False
    truncation_reason: str | None = None
    complete: bool = True


@dataclass(frozen=True)
class RepositoryReport:
    """Analyzed Python files and the skips from one repository inspection.

    ``sources`` is empty unless inspection was asked to retain source.
    When it is retained, ``sources[i]`` is the normalized text parsed for
    ``results[i]``. A syntax error does not add an entry.
    """

    root: str
    results: tuple
    skipped: tuple
    discovered_files: tuple
    truncated: bool = False
    truncation_reason: str | None = None
    complete: bool = True
    sources: tuple = ()


# Skips that mean relevant content was not inspected. Configured resource
# limits stay on ``truncated`` and are not in this set. Intentional policy
# skips — ignored directories, unsupported extensions, secret filenames, and
# other filters — are not in this set either.
_INCOMPLETE_SKIP_REASONS = frozenset({
    "permission_denied",
    "filesystem_error",
    "reparse_point",
    "symlink",
    "outside_root",
    "file_not_found",
    "encoding_error",
    "syntax_error",
})


def _is_complete_inspection(skipped):
    """True when every relevant path was inspected or structurally analyzed."""
    return not any(skip.reason in _INCOMPLETE_SKIP_REASONS for skip in skipped)


class DiscoveredFiles(list):
    """File paths from discovery, plus whether that discovery finished.

    Equality, indexing, and iteration match a plain list so existing callers
    keep working. ``truncated`` is true when a configured limit omitted part
    of the tree. ``truncation_reason`` is the first such limit. ``complete``
    is true only when every relevant path was inspected. It is false when a
    permission error, filesystem error, unsafe reparse point, symlink, or
    path outside the root skipped relevant content. Ignored directories and
    other policy skips do not clear it, and a resource limit does not clear
    it by itself. ``skipped``
    lists entries that were seen and left out.
    """

    def __init__(
        self,
        files,
        *,
        root,
        skipped=(),
        truncated=False,
        truncation_reason=None,
        complete=True,
    ):
        super().__init__(files)
        self.root = root
        self.skipped = tuple(skipped)
        self.truncated = bool(truncated)
        self.truncation_reason = truncation_reason
        self.complete = bool(complete)


class AnalysisResults(list):
    """Analysis dictionaries, plus whether the repository scan finished.

    The list contains the same dictionaries ``analyze_repository`` has
    always returned. ``truncated`` and ``truncation_reason`` come from
    discovery. ``complete`` is false when discovery or a file read skipped
    relevant content, or a Python file could not be structurally analyzed.
    ``skipped`` includes discovery skips and
    per-file read skips. ``sources`` is empty unless source was retained,
    and then ``sources[i]`` belongs to the result at that index.
    """

    def __init__(
        self,
        results,
        *,
        root,
        skipped=(),
        discovered_files=(),
        truncated=False,
        truncation_reason=None,
        complete=True,
        sources=(),
    ):
        super().__init__(results)
        self.root = root
        self.skipped = tuple(skipped)
        self.discovered_files = tuple(discovered_files)
        self.truncated = bool(truncated)
        self.truncation_reason = truncation_reason
        self.complete = bool(complete)
        self.sources = tuple(sources)


DEFAULT_INGESTION_LIMITS = IngestionLimits()

# Directory names skipped at every level. Compared with str.casefold().
_IGNORED_DIRECTORY_NAMES = frozenset(
    name.casefold()
    for name in (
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
)

_SUPPORTED_EXTENSIONS = frozenset({
    ".py",
    ".js",
    ".ts",
    ".tsx",
    ".md",
    ".json",
    ".yaml",
    ".yml",
})

# Extensions that are not useful source. Secret extensions are separate so
# a key file is reported as secret_filename rather than merely unsupported.
_UNSUPPORTED_EXTENSIONS = frozenset({
    ".db",
    ".sqlite",
    ".sqlite3",
    ".exe",
    ".dll",
    ".so",
    ".dylib",
    ".zip",
    ".tar",
    ".gz",
    ".rar",
    ".7z",
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".webp",
    ".ico",
    ".mp4",
    ".mov",
    ".avi",
    ".mp3",
    ".wav",
    ".doc",
    ".docx",
    ".ppt",
    ".pptx",
})

_SECRET_EXTENSIONS = frozenset({
    ".pem",
    ".key",
    ".crt",
    ".cer",
    ".der",
    ".p12",
    ".pfx",
    ".kdbx",
    ".keystore",
    ".jks",
})

_SECRET_EXACT_NAMES = frozenset({
    ".npmrc",
    ".pypirc",
    ".netrc",
    ".pgpass",
    ".htpasswd",
    ".s3cfg",
    ".boto",
    "credentials.json",
    "credentials.yaml",
    "credentials.yml",
    "client_secret.json",
    "client_secrets.json",
    "service-account.json",
    "service_account.json",
    "serviceaccount.json",
    "application_default_credentials.json",
    "secrets.json",
    "secrets.yaml",
    "secrets.yml",
    "kubeconfig",
    "terraform.tfvars",
    "terraform.tfvars.json",
})

_PRIVATE_KEY_NAMES = (
    "id_rsa",
    "id_dsa",
    "id_ecdsa",
    "id_ed25519",
)

_IGNORED_FILENAMES = frozenset({
    "package-lock.json",
    "yarn.lock",
    "pnpm-lock.yaml",
    "composer.lock",
    "gemfile.lock",
    "poetry.lock",
    "cargo.lock",
    "pipfile.lock",
    "npm-shrinkwrap.json",
    "packages.lock.json",
    "bun.lock",
    ".ds_store",
    "thumbs.db",
})

_WINDOWS_RESERVED_BASENAMES = frozenset(
    ["con", "prn", "aux", "nul"]
    + [f"com{index}" for index in range(1, 10)]
    + [f"lpt{index}" for index in range(1, 10)]
)

_SYMLINK_OR_MOUNT_TAGS = frozenset(
    tag
    for tag in (
        getattr(stat, "IO_REPARSE_TAG_SYMLINK", None),
        getattr(stat, "IO_REPARSE_TAG_MOUNT_POINT", None),
    )
    if tag
)

# Directory reparse tags that are safe to enter. Empty on purpose: a tag is
# followed only after it has been identified as non-redirecting. Cloud
# placeholders and unrecognized filters are not safe. Symlink and mount-point
# tags are rejected before this set is consulted, so they cannot be allowed
# by adding them here.
_SAFE_DIRECTORY_REPARSE_TAGS = frozenset()

_READ_CHUNK = 64 * 1024


def _coerce_limits(limits):
    if limits is None:
        return DEFAULT_INGESTION_LIMITS
    if not isinstance(limits, IngestionLimits):
        raise TypeError("limits must be an IngestionLimits instance or None")
    return limits


def _is_safe_entry_name(name):
    if not isinstance(name, str) or name in ("", ".", ".."):
        return False
    if "\x00" in name or os.path.isabs(name):
        return False
    if os.sep in name:
        return False
    if os.altsep and os.altsep in name:
        return False
    return True


def _is_reserved_windows_name(name):
    """True for DOS device names such as NUL, CON, and COM1.

    On Windows, ``NUL.py`` still addresses the NUL device. Those names are
    refused before they are opened. Other platforms do not reserve them.
    """
    if os.name != "nt" or not isinstance(name, str) or name == "":
        return False
    base = name.split(".", 1)[0].casefold()
    return base in _WINDOWS_RESERVED_BASENAMES


def _has_windows_trailing_dot_or_space(name):
    # Windows ignores a trailing dot or space, so ``file.py.`` can alias
    # ``file.py``. Refuse the ambiguous form instead of opening it.
    return os.name == "nt" and (name.endswith(".") or name.endswith(" "))


def _reparse_rejection_reason(info):
    """Return why a directory entry must not be followed, or None.

    Symlinks and mount-point junctions return ``symlink``. A directory
    reparse point whose tag is missing, unknown, or not listed in
    ``_SAFE_DIRECTORY_REPARSE_TAGS`` returns ``reparse_point``. Ordinary
    directories and regular files return None. This does not call
    ``realpath``.
    """
    mode = getattr(info, "st_mode", 0) or 0
    if stat.S_ISLNK(mode):
        return "symlink"

    tag = getattr(info, "st_reparse_tag", 0) or 0
    if tag in _SYMLINK_OR_MOUNT_TAGS:
        return "symlink"

    if not stat.S_ISDIR(mode):
        return None
    if tag in _SAFE_DIRECTORY_REPARSE_TAGS and tag != 0:
        return None

    attributes = getattr(info, "st_file_attributes", 0) or 0
    reparse_bit = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)
    if tag != 0:
        return "reparse_point"
    if reparse_bit and (attributes & reparse_bit):
        return "reparse_point"
    return None


def _is_symlink_or_junction(info):
    """True when the entry is a symlink or mount-point junction."""
    return _reparse_rejection_reason(info) == "symlink"


def _without_extended_prefix(path):
    if path.startswith("\\\\?\\UNC\\"):
        return "\\\\" + path[len("\\\\?\\UNC\\"):]
    if path.startswith("\\\\?\\"):
        return path[len("\\\\?\\"):]
    return path


def _comparison_key(path):
    text = _without_extended_prefix(os.fspath(path))
    return os.path.normcase(os.path.normpath(os.path.abspath(text)))


def _is_within_directory(root, candidate):
    """Component-boundary check.

    ``os.path.commonpath`` raises ValueError when one path uses the ``\\\\?\\``
    prefix and the other does not, which previously rejected every file in
    that tree. A separator-bounded prefix also rejects a sibling whose name
    merely starts with the root name (``repo`` versus ``repo2``).
    """
    root_key = _comparison_key(root)
    candidate_key = _comparison_key(candidate)
    if candidate_key == root_key:
        return True
    prefix = root_key if root_key.endswith(os.sep) else root_key + os.sep
    return candidate_key.startswith(prefix)


def _is_inside_root(root, candidate):
    try:
        if not _is_within_directory(root, candidate):
            return False
        return _is_within_directory(os.path.realpath(root), os.path.realpath(candidate))
    except ValueError:
        return False


def _same_path(left, right):
    return os.path.normcase(os.path.normpath(left)) == os.path.normcase(os.path.normpath(right))


def _file_identity(info):
    """Return ``(st_dev, st_ino)`` when both can identify a file.

    A missing index is reported as None. An inode of 0 is the usual "not
    available" value and is not a real identity. None does not mean the
    file matched.
    """
    dev = getattr(info, "st_dev", None)
    ino = getattr(info, "st_ino", None)
    if isinstance(dev, bool) or not isinstance(dev, int):
        return None
    if isinstance(ino, bool) or not isinstance(ino, int) or ino <= 0:
        return None
    return (dev, ino)


def _identity_matches(before, after):
    """True or False when both identities exist, otherwise None.

    None means the platform did not provide enough information to decide.
    Callers must not treat None as a match.
    """
    left = _file_identity(before)
    right = _file_identity(after)
    if left is None or right is None:
        return None
    return left == right


def _same_directory_snapshot(before, after):
    """True only when both stats are the same directory and the identity is usable.

    A missing file index is not a match. On Windows, Python 3.11 ``os.lstat``
    already reports the volume serial as ``st_dev`` and the file index as
    ``st_ino`` when the filesystem has one (NTFS does; FAT and some network
    redirects report 0). ``os.open`` cannot open a directory, so there is no
    directory descriptor to ``fstat``. The 128-bit file ID is the same index
    family and is not available when ``st_ino`` is 0. Timestamps are not an
    identity. An unverified listing is rejected.
    """
    if _reparse_rejection_reason(before) or _reparse_rejection_reason(after):
        return False
    if not stat.S_ISDIR(before.st_mode) or not stat.S_ISDIR(after.st_mode):
        return False
    return _identity_matches(before, after) is True


def _validated_repository_root(repo_path):
    if isinstance(repo_path, os.PathLike):
        repo_path = os.fspath(repo_path)
    if not isinstance(repo_path, str) or repo_path.strip() == "":
        if isinstance(repo_path, str):
            raise RepositoryDiscoveryError("Repository path does not exist.")
        raise RepositoryDiscoveryError(
            "Repository path must be a path to an existing directory."
        )

    try:
        if not os.path.lexists(repo_path):
            raise RepositoryDiscoveryError(
                f"Repository path does not exist: {repo_path}"
            )
        info = os.lstat(repo_path)
    except RepositoryDiscoveryError:
        raise
    except (OSError, ValueError) as exc:
        raise RepositoryDiscoveryError(
            f"Repository path cannot be accessed: {repo_path}"
        ) from exc

    # Refuse a symlink, junction, or unknown directory reparse root before
    # realpath. Ancestor links inside the caller's path are still resolved
    # once below so the walk has one physical root to confine against.
    if _reparse_rejection_reason(info) or not stat.S_ISDIR(info.st_mode):
        raise RepositoryDiscoveryError(
            f"Repository path is not a directory: {repo_path}"
        )

    try:
        resolved = os.path.normpath(os.path.realpath(repo_path))
        resolved_info = os.lstat(resolved)
    except (OSError, ValueError) as exc:
        raise RepositoryDiscoveryError(
            f"Repository path cannot be accessed: {repo_path}"
        ) from exc

    if (
        not os.path.exists(resolved)
        or _reparse_rejection_reason(resolved_info)
        or not stat.S_ISDIR(resolved_info.st_mode)
    ):
        raise RepositoryDiscoveryError(
            f"Repository path is not a directory: {repo_path}"
        )
    return resolved


def _entry_display(directory, entry):
    name = getattr(entry, "name", "")
    if _is_safe_entry_name(name):
        return os.path.normpath(os.path.join(directory, name))
    return directory


def _classify_entry(root, directory, entry, depth, limits):
    name = entry.name
    if not _is_safe_entry_name(name):
        return ("skip", directory, "unsupported_filetype")

    path = os.path.normpath(os.path.join(directory, name))
    if _is_reserved_windows_name(name) or _has_windows_trailing_dot_or_space(name):
        return ("skip", path, "unsupported_filetype")
    if entry.is_symlink():
        return ("skip", path, "symlink")

    info = entry.stat(follow_symlinks=False)
    rejection = _reparse_rejection_reason(info)
    if rejection is not None:
        # The entry is already known to be unsafe. Do not realpath it.
        return ("skip", path, rejection)
    if not _is_inside_root(root, path):
        return ("skip", path, "outside_root")

    if stat.S_ISDIR(info.st_mode):
        if name.casefold() in _IGNORED_DIRECTORY_NAMES:
            return ("skip", path, "ignored_directory")
        if depth + 1 > limits.max_directory_depth:
            return ("skip", path, "depth_limit")
        return ("directory", path, None)
    if stat.S_ISREG(info.st_mode):
        return ("file", path, None)
    return ("skip", path, "unsupported_filetype")


def _scan_one_directory(root, directory, depth, limits):
    """Classify up to ``max_entries_per_directory`` entries.

    Iteration stops once that many entries have been classified and another
    directory record is still waiting. That one extra record is not stat'd
    or followed. It exists only so a directory that continues past the cap
    is reported as incomplete instead of looking finished. The directory
    handle is closed when iteration stops, so the rest of a huge listing is
    not read into memory.
    """
    found = []
    examined = 0
    entry_limit_hit = False
    scan = os.scandir(directory)
    with scan:
        for entry in scan:
            if examined >= limits.max_entries_per_directory:
                entry_limit_hit = True
                break
            examined += 1
            try:
                found.append(_classify_entry(root, directory, entry, depth, limits))
            except PermissionError:
                found.append(("skip", _entry_display(directory, entry), "permission_denied"))
            except OSError:
                found.append(("skip", _entry_display(directory, entry), "filesystem_error"))
    found.sort(key=lambda item: (os.path.basename(item[1]).casefold(), item[1]))
    return found, entry_limit_hit


def _remember_limit(reasons, reason):
    if reason not in reasons:
        reasons.append(reason)


def _discard_unvisited(pending, skipped, reason):
    while pending:
        directory, _depth = pending.popleft()
        skipped.append(IngestionSkip(directory, reason))


def scan_repository(repo_path, *, limits=None):
    """Scan ``repo_path`` without following links or unknown reparse points.

    Returns a DiscoveryResult. ``files`` are absolute paths of regular files
    under the canonical root, before extension filtering. ``skipped`` records
    why other entries were left out. ``truncated`` is true when a discovery
    limit omitted part of the tree. ``truncation_reason`` is the first such
    limit. ``complete`` is false when a permission error, filesystem error,
    unsafe reparse point, symlink, or path outside the root left relevant
    content uninspected. Configured limits and intentional policy skips do
    not clear ``complete``.

    The walk visits at most ``max_directories`` directories and classifies
    at most ``max_entries_per_directory`` entries in each one. It does not
    queue directories past the directory cap. After ``max_files`` regular
    files have been kept, later files already seen are recorded as
    ``file_count_limit`` and directories that have not been visited are not
    walked.

    Visited directories are keyed by their normalized path. A file index of
    0 is not used as proof that a directory stayed the same.

    Residual race: the directory is stat'd, listed, then stat'd again. If
    those snapshots differ, or the file index is missing, the listing is
    discarded. A replacement that is undone before the second stat is not
    detected. Entries already known to
    be unsafe reparse points are not passed to realpath. Other child paths
    are checked with a non-following stat and a resolved-path confinement
    test.
    """
    limits = _coerce_limits(limits)
    root = _validated_repository_root(repo_path)
    files = []
    skipped = []
    pending = deque([(root, 0)])
    visited = set()
    reasons = []
    directories_visited = 0

    while pending:
        directory, depth = pending.popleft()
        directory = os.path.normpath(directory)
        visited_key = _comparison_key(directory)
        if visited_key in visited:
            continue
        if directories_visited >= limits.max_directories:
            _remember_limit(reasons, "directory_count_limit")
            skipped.append(IngestionSkip(directory, "directory_count_limit"))
            _discard_unvisited(pending, skipped, "directory_count_limit")
            break
        visited.add(visited_key)
        directories_visited += 1
        is_root = _same_path(directory, root)

        try:
            before = os.lstat(directory)
        except PermissionError as exc:
            if is_root:
                raise RepositoryDiscoveryError(
                    f"Repository path cannot be read: {repo_path}"
                ) from exc
            skipped.append(IngestionSkip(directory, "permission_denied"))
            continue
        except OSError as exc:
            if is_root:
                raise RepositoryDiscoveryError(
                    f"Repository path cannot be read: {repo_path}"
                ) from exc
            skipped.append(IngestionSkip(directory, "filesystem_error"))
            continue

        rejection = _reparse_rejection_reason(before)
        if rejection or not stat.S_ISDIR(before.st_mode):
            if is_root:
                raise RepositoryDiscoveryError(
                    f"Repository path is not a directory: {repo_path}"
                )
            skipped.append(IngestionSkip(directory, rejection or "filesystem_error"))
            continue
        try:
            inside = _is_inside_root(root, directory)
        except OSError as exc:
            if is_root:
                raise RepositoryDiscoveryError(
                    f"Repository path cannot be read: {repo_path}"
                ) from exc
            skipped.append(IngestionSkip(directory, "filesystem_error"))
            continue
        if not inside:
            if is_root:
                raise RepositoryDiscoveryError(
                    f"Repository path cannot be read: {repo_path}"
                )
            skipped.append(IngestionSkip(directory, "outside_root"))
            continue

        try:
            batch, entry_limited = _scan_one_directory(root, directory, depth, limits)
        except PermissionError as exc:
            if is_root:
                raise RepositoryDiscoveryError(
                    f"Repository path cannot be read: {repo_path}"
                ) from exc
            skipped.append(IngestionSkip(directory, "permission_denied"))
            continue
        except OSError as exc:
            if is_root:
                raise RepositoryDiscoveryError(
                    f"Repository path cannot be read: {repo_path}"
                ) from exc
            skipped.append(IngestionSkip(directory, "filesystem_error"))
            continue

        try:
            after = os.lstat(directory)
        except OSError as exc:
            if is_root:
                raise RepositoryDiscoveryError(
                    f"Repository path cannot be read: {repo_path}"
                ) from exc
            skipped.append(IngestionSkip(directory, "filesystem_error"))
            continue
        if not _same_directory_snapshot(before, after):
            if is_root:
                raise RepositoryDiscoveryError(
                    f"Repository path cannot be read: {repo_path}"
                )
            skipped.append(IngestionSkip(directory, "filesystem_error"))
            continue

        if entry_limited:
            _remember_limit(reasons, "directory_entry_limit")
            skipped.append(IngestionSkip(directory, "directory_entry_limit"))

        child_dirs = []
        file_limit_hit = False
        for kind, path, reason in batch:
            if kind == "skip":
                if reason == "depth_limit":
                    _remember_limit(reasons, "depth_limit")
                skipped.append(IngestionSkip(path, reason))
                continue
            if kind == "directory":
                child_dirs.append((path, depth + 1))
                continue
            if len(files) >= limits.max_files:
                skipped.append(IngestionSkip(path, "file_count_limit"))
                _remember_limit(reasons, "file_count_limit")
                file_limit_hit = True
                continue
            files.append(path)
        # Once the file cap is full, do not walk directories that are still
        # queued. That includes empty directories. The scan is truncated
        # because those directories were not examined.
        if file_limit_hit or (len(files) >= limits.max_files and (child_dirs or pending)):
            _remember_limit(reasons, "file_count_limit")
            for path, _depth in child_dirs:
                skipped.append(IngestionSkip(path, "file_count_limit"))
            _discard_unvisited(pending, skipped, "file_count_limit")
            break

        for path, child_depth in child_dirs:
            if directories_visited + len(pending) >= limits.max_directories:
                skipped.append(IngestionSkip(path, "directory_count_limit"))
                _remember_limit(reasons, "directory_count_limit")
                continue
            pending.append((path, child_depth))

    reason = reasons[0] if reasons else None
    return DiscoveryResult(
        root,
        tuple(files),
        tuple(skipped),
        bool(reasons),
        reason,
        _is_complete_inspection(skipped),
    )


def discover_files(repo_path, *, limits=None):
    """Return regular file paths under the resolved repository root.

    The return value is a list, and it also carries ``root``, ``skipped``,
    ``truncated``, ``truncation_reason``, and ``complete``. ``truncated``
    means a discovery limit omitted part of the tree. ``complete`` is false
    when relevant content was skipped because of a permission error,
    filesystem error, unsafe reparse point, symlink, or path outside the root.

    The root must exist and be a real directory. Symbolic links, directory
    junctions, and unknown directory reparse points are not followed.
    Ignored directory names are skipped at every level, case-insensitively.
    A failure on one nested directory does not abort the walk. An unusable
    root raises RepositoryDiscoveryError.

    Extension filtering is left to filter_files(). Limits default to
    IngestionLimits.
    """
    discovery = scan_repository(repo_path, limits=limits)
    return DiscoveredFiles(
        discovery.files,
        root=discovery.root,
        skipped=discovery.skipped,
        truncated=discovery.truncated,
        truncation_reason=discovery.truncation_reason,
        complete=discovery.complete,
    )


def _is_env_file(name):
    return (
        name == ".env"
        or name.startswith(".env.")
        or name.endswith(".env")
        or ".env." in name
        or name == ".envrc"
        or name.startswith(".envrc.")
    )


def _is_private_key_name(name):
    if name.endswith(".pub"):
        return False
    for key in _PRIVATE_KEY_NAMES:
        if name == key or name.startswith(key + "."):
            return True
    return False


def _is_secret_filename(path):
    name = os.path.basename(path).casefold()
    parent = os.path.basename(os.path.dirname(path)).casefold()
    extension = os.path.splitext(name)[1].casefold()
    if _is_env_file(name) or _is_private_key_name(name):
        return True
    if name in _SECRET_EXACT_NAMES or extension in _SECRET_EXTENSIONS:
        return True
    if parent == ".aws" and name in {"credentials", "config"}:
        return True
    if parent == ".kube" and name == "config":
        return True
    if parent == ".docker" and name == "config.json":
        return True
    if parent == ".azure" and name in {
        "accesstokens.json",
        "azureprofile.json",
        "msal_token_cache.json",
        "clouds.config",
    }:
        return True
    return False


def file_skip_reason(path):
    """Return why ``path`` is excluded, or None if it may be kept.

    Comparisons are case-insensitive. Secret filenames are decided before
    the supported-extension allowlist, so ``credentials.json`` and ``id_rsa``
    are excluded even though one has a supported extension and the other has
    none. This is a name check only. A ``.py`` file that contains a token is
    not detected here.
    """
    if not isinstance(path, str):
        raise TypeError("file path must be a string")
    name = os.path.basename(path).casefold()
    if _is_secret_filename(path):
        return "secret_filename"
    if name in _IGNORED_FILENAMES:
        return "ignored_filename"
    extension = os.path.splitext(name)[1].casefold()
    if extension in _SUPPORTED_EXTENSIONS:
        return None
    return "unsupported_extension"


def filter_files(files):
    """Return supported source paths, excluding secrets and lockfiles.

    Extension checks are case-insensitive and match the policy used by
    repository analysis. The result preserves input order.
    """
    kept = []
    for file in files:
        if file_skip_reason(file) is None:
            kept.append(file)
    return kept


def _is_python_path(path):
    return os.path.splitext(path)[1].casefold() == ".py"


def _read_some(fd, nbytes):
    if nbytes <= 0:
        return b""
    chunks = []
    remaining = nbytes
    while remaining > 0:
        block = os.read(fd, min(remaining, _READ_CHUNK))
        if not block:
            break
        chunks.append(block)
        remaining -= len(block)
    return b"".join(chunks)


def _read_limited(fd, size, probe_bytes):
    probe_n = min(size, probe_bytes)
    probe = _read_some(fd, probe_n)
    if b"\x00" in probe:
        raise FileReadError("binary_file", "File looks like binary content.")
    rest = _read_some(fd, size - len(probe))
    return probe + rest


def _universal_newlines(text):
    """Translate newlines the way open(path, encoding="utf-8") does.

    The original reader used text mode, which turns ``\\r\\n``, ``\\r``, and
    ``\\n`` into ``\\n``. Byte-preserving CRLF would change that behavior.
    """
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _read_file_contents(filepath, *, limits=None, bytes_remaining=None):
    """Return ``(text, accepted_bytes)`` or raise FileReadError.

    ``accepted_bytes`` is the number of on-disk bytes decoded, before
    newline translation. Repository analysis charges the UTF-8 size of the
    accepted text instead, which is smaller when ``\\r`` bytes were
    translated away. Rejected reads raise and consume nothing.
    """
    limits = _coerce_limits(limits)
    if bytes_remaining is None:
        bytes_remaining = limits.max_file_bytes
    elif isinstance(bytes_remaining, bool) or not isinstance(bytes_remaining, int) or bytes_remaining < 0:
        raise ValueError("bytes_remaining must be a non-negative integer")

    if isinstance(filepath, os.PathLike):
        path = os.fspath(filepath)
    else:
        path = filepath
    if not isinstance(path, str) or path.strip() == "":
        raise FileReadError("filesystem_error", "File could not be read.", path if isinstance(path, str) else None)

    if _is_reserved_windows_name(os.path.basename(path)):
        raise FileReadError("unsupported_filetype", "Refusing to open a reserved device name.", path)

    try:
        info = os.lstat(path)
    except FileNotFoundError as exc:
        raise FileReadError("file_not_found", "File not found.", path) from exc
    except PermissionError as exc:
        raise FileReadError("permission_denied", "Permission denied.", path) from exc
    except OSError as exc:
        raise FileReadError("filesystem_error", "File could not be read.", path) from exc

    rejection = _reparse_rejection_reason(info)
    if rejection == "symlink":
        raise FileReadError("symlink", "Refusing to follow a link.", path)
    if rejection == "reparse_point":
        raise FileReadError("reparse_point", "Refusing to follow a reparse point.", path)
    if not stat.S_ISREG(info.st_mode):
        raise FileReadError("unsupported_filetype", "File is not a regular file.", path)
    if info.st_size > limits.max_file_bytes:
        raise FileReadError("oversized_file", "File exceeds the size limit.", path)
    if info.st_size > bytes_remaining:
        raise FileReadError("repository_size_limit", "Repository source byte limit reached.", path)

    flags = os.O_RDONLY
    if hasattr(os, "O_BINARY"):
        flags |= os.O_BINARY
    # Windows CPython 3.11 has no O_NOFOLLOW. Where the flag exists, a symlink
    # swapped in before open fails here instead of being followed. That is
    # still not complete TOCTOU protection.
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    try:
        fd = os.open(path, flags)
    except FileNotFoundError as exc:
        raise FileReadError("file_not_found", "File not found.", path) from exc
    except PermissionError as exc:
        raise FileReadError("permission_denied", "Permission denied.", path) from exc
    except OSError as exc:
        raise FileReadError("filesystem_error", "File could not be read.", path) from exc

    try:
        try:
            current = os.fstat(fd)
        except FileNotFoundError as exc:
            raise FileReadError("file_not_found", "File not found.", path) from exc
        except PermissionError as exc:
            raise FileReadError("permission_denied", "Permission denied.", path) from exc
        except OSError as exc:
            raise FileReadError("filesystem_error", "File could not be read.", path) from exc

        if not stat.S_ISREG(current.st_mode):
            raise FileReadError("filesystem_error", "File changed while it was being opened.", path)
        # Compare the stat that authorized this open with the descriptor
        # that was actually opened. A later lstat can see a different file
        # than the descriptor and must not be used for this decision.
        match = _identity_matches(info, current)
        if match is None:
            raise FileReadError("filesystem_error", "File identity could not be verified.", path)
        if match is False:
            raise FileReadError("filesystem_error", "File changed while it was being opened.", path)
        if current.st_size > limits.max_file_bytes:
            raise FileReadError("oversized_file", "File exceeds the size limit.", path)
        if current.st_size > bytes_remaining:
            raise FileReadError("repository_size_limit", "Repository source byte limit reached.", path)

        try:
            data = _read_limited(fd, current.st_size, limits.binary_probe_bytes)
        except FileReadError as exc:
            exc.path = path
            raise
        except OSError as exc:
            raise FileReadError("filesystem_error", "File could not be read.", path) from exc
    finally:
        os.close(fd)

    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise FileReadError("encoding_error", "File is not valid UTF-8.", path) from exc
    return _universal_newlines(text), len(data)


def read_file(filepath, *, limits=None, bytes_remaining=None):
    """Return UTF-8 text from a regular file.

    Newlines match the original reader: ``\\r\\n``, lone ``\\r``, and ``\\n``
    all become ``\\n``. Size is checked with lstat before the file is opened.
    An empty file returns an empty string, including when no source bytes
    remain in the caller's budget. Failures raise FileReadError and never
    return an empty string in their place. Symlinks and junctions are not
    followed.

    The pre-open lstat identity is compared with fstat of the opened
    descriptor. The read is refused when those identities differ and when
    the platform does not provide a usable file index. Windows Python 3.11
    has no O_NOFOLLOW, so this is not perfect TOCTOU protection. A missing
    file index is not treated as a match.
    """
    text, _accepted_bytes = _read_file_contents(
        filepath,
        limits=limits,
        bytes_remaining=bytes_remaining,
    )
    return text


_SKIP_NESTED = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)


def _call_name(func_node):
    if isinstance(func_node, ast.Name):
        return func_node.id
    if isinstance(func_node, ast.Attribute):
        prefix = _call_name(func_node.value)
        if prefix is None:
            return None
        return prefix + "." + func_node.attr
    return None


def _iter_owned_nodes(fn_node):
    def walk(node):
        if isinstance(node, _SKIP_NESTED):
            return
        yield node
        for child in ast.iter_child_nodes(node):
            yield from walk(child)

    for stmt in fn_node.body:
        yield from walk(stmt)


def _location_value(value):
    """Return a non-negative AST offset, or ``None`` when it is unusable.

    ``bool`` is rejected. The integer is not rewritten: ``col_offset`` is a
    UTF-8 byte offset, not a Unicode character index.
    """
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def _captured_call_site(node):
    """Return the raw AST location of one captured call.

    ``line`` is ``lineno``, counting from 1. ``column`` is ``col_offset``,
    the 0-based UTF-8 byte offset of the first byte of the call expression.
    It is the start of the callee, including a receiver such as ``user`` in
    ``user.save()``. Python does not report a character column. A missing
    or unusable value is ``None``.
    """
    return {
        "line": _location_value(getattr(node, "lineno", None)),
        "column": _location_value(getattr(node, "col_offset", None)),
    }


def _extract_calls(fn_node):
    """Return callee strings and one site dict per kept call.

    The lists stay aligned. A call that is not kept, including a callee
    rooted in another call, adds neither a string nor a site. ``column``
    stores the raw ``col_offset`` byte offset.
    """
    calls = []
    call_sites = []

    def visit(node):
        if isinstance(node, _SKIP_NESTED):
            return
        if isinstance(node, ast.Call):
            name = _call_name(node.func)
            if name is not None:
                calls.append(name)
                call_sites.append(_captured_call_site(node))
            for arg in node.args:
                visit(arg)
            for keyword in node.keywords:
                visit(keyword.value)
            return
        for child in ast.iter_child_nodes(node):
            visit(child)

    for stmt in fn_node.body:
        visit(stmt)
    return calls, call_sites


def _parameters(fn_node):
    parameters = []
    for para in fn_node.args.args:
        parameters.append(para.arg)
    return parameters


def _end_line(node):
    end = getattr(node, "end_lineno", None)
    if end is None:
        return node.lineno
    return end


def _make_symbol(name, kind, qualname, node, parameters, calls, call_sites, is_async):
    return {
        "name": name,
        "kind": kind,
        "qualname": qualname,
        "file_path": None,
        "start_line": node.lineno,
        "end_line": _end_line(node),
        "parameters": parameters,
        "calls": calls,
        "call_sites": call_sites,
        "is_async": is_async,
    }


def parse_code(source_code):
    parsed_code = ast.parse(source_code)
    symbols = []
    func_types = (ast.FunctionDef, ast.AsyncFunctionDef)

    for node in parsed_code.body:
        if isinstance(node, ast.ClassDef):
            symbols.append(_make_symbol(
                node.name, "class", node.name, node, [], [], [], False
            ))
            for child in node.body:
                if isinstance(child, func_types):
                    calls, call_sites = _extract_calls(child)
                    symbols.append(_make_symbol(
                        child.name,
                        "method",
                        node.name + "." + child.name,
                        child,
                        _parameters(child),
                        calls,
                        call_sites,
                        isinstance(child, ast.AsyncFunctionDef),
                    ))
        elif isinstance(node, func_types):
            calls, call_sites = _extract_calls(node)
            symbols.append(_make_symbol(
                node.name,
                "function",
                node.name,
                node,
                _parameters(node),
                calls,
                call_sites,
                isinstance(node, ast.AsyncFunctionDef),
            ))

    return {"symbols": symbols}


def _import_record(import_type, module, symbol, alias, level, lineno):
    return {
        "import_type": import_type,
        "module": module,
        "symbol": symbol,
        "alias": alias,
        "level": level,
        "lineno": lineno,
        "file_path": None,
    }


def extract_imports(source_code):
    parsed_code = ast.parse(source_code)
    imports = []

    for node in parsed_code.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.append(_import_record(
                    "import",
                    alias.name,
                    None,
                    alias.asname,
                    0,
                    node.lineno,
                ))
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                imports.append(_import_record(
                    "from",
                    node.module,
                    alias.name,
                    alias.asname,
                    node.level,
                    node.lineno,
                ))

    return imports



def extract_relationships(source_code):
    parsed_code = ast.parse(source_code)
    relationships = []

    for node in parsed_code.body:

        if isinstance(node, ast.FunctionDef):
            caller = node.name

            for child in ast.walk(node):

                if isinstance(child, ast.Call):

                    if isinstance(child.func, ast.Name):
                        called = child.func.id

                        relationship = {
                            "caller": caller,
                            "called": called
                        }

                        relationships.append(relationship)

    return relationships


# result = extract_relationships(source_code)

# print('\n')
# for relationship in result:
#     print(relationship)
    
    
    
def _analyzed_source(file_path, source_code):
    try:
        structured_data = parse_code(source_code)
        imports = extract_imports(source_code)
    except (SyntaxError, ValueError):
        return None

    for symbol in structured_data["symbols"]:
        symbol["file_path"] = file_path

    for record in imports:
        record["file_path"] = file_path
    structured_data["imports"] = imports

    return {
        "file_path": file_path,
        "code_structure": structured_data,
    }


def analyze_file(file_path, *, limits=None):
    try:
        source_code = read_file(file_path, limits=limits)
    except FileReadError:
        return None
    return _analyzed_source(file_path, source_code)


def _normalized_source_sha256(source):
    """SHA-256 hex digest of normalized source text encoded as UTF-8."""
    return hashlib.sha256(source.encode("utf-8")).hexdigest()


def inspect_repository(repo_path, *, limits=None, retain_source=False):
    """Analyze Python files and record why other paths were skipped.

    ``results`` has the same dictionaries ``analyze_repository`` returns.
    Non-Python files that pass the extension filter are not parsed and are
    not reported as failures. Secret names, lockfiles, and unsupported
    extensions are skipped before they are opened.

    The cumulative byte cap counts UTF-8 bytes of Python text that was
    accepted. A file whose on-disk size does not fit is skipped, and later
    files are still examined. Oversized files, binary files, and other
    rejected reads do not consume the budget. ``truncated`` is copied from
    discovery so a limit cannot look like a finished walk. ``complete`` is
    false when discovery or a file read left relevant content uninspected,
    or a Python file could not be structurally analyzed.

    ``retain_source`` defaults to false. Results then keep their existing
    keys, and ``sources`` is empty. When it is true, each successful result
    gains ``source_sha256``, and ``sources[i]`` is the normalized string
    ``read_file`` returned for ``results[i]``. That string is kept from the
    read that was parsed. A syntax error is still skipped and is not paired.
    """
    if not isinstance(retain_source, bool):
        raise TypeError("retain_source must be a boolean")
    limits = _coerce_limits(limits)
    discovery = scan_repository(repo_path, limits=limits)
    skipped = list(discovery.skipped)
    python_files = []
    for path in discovery.files:
        reason = file_skip_reason(path)
        if reason is not None:
            skipped.append(IngestionSkip(path, reason))
            continue
        if _is_python_path(path):
            python_files.append(path)

    results = []
    sources = []
    total = 0
    for path in python_files:
        try:
            # Call the public reader so a replacement of read_file is honored.
            # The charge is the UTF-8 size of the text that was accepted.
            # Universal-newline translation can make that smaller than the
            # on-disk size. The size check before open still uses the
            # on-disk size, so a file that does not fit is not opened.
            source = read_file(
                path,
                limits=limits,
                bytes_remaining=limits.max_total_bytes - total,
            )
        except FileReadError as exc:
            skipped.append(IngestionSkip(path, exc.reason))
            continue

        total += len(source.encode("utf-8"))
        analyzed = _analyzed_source(path, source)
        if analyzed is None:
            skipped.append(IngestionSkip(path, "syntax_error"))
            continue
        if retain_source:
            analyzed["source_sha256"] = _normalized_source_sha256(source)
            sources.append(source)
        results.append(analyzed)

    return RepositoryReport(
        discovery.root,
        tuple(results),
        tuple(skipped),
        discovery.files,
        discovery.truncated,
        discovery.truncation_reason,
        _is_complete_inspection(skipped),
        tuple(sources),
    )


def analyze_repository(repo_path, *, limits=None, retain_source=False):
    """Return analyzed files and whether the repository scan finished.

    The return value is a list of the same dictionaries as before. It also
    carries ``root``, ``skipped``, ``discovered_files``, ``truncated``,
    ``truncation_reason``, ``complete``, and ``sources``. ``truncated``
    means a discovery limit did not cover the whole tree. ``complete`` is
    false when relevant content was skipped because of a permission error,
    filesystem error, unsafe reparse point, symlink, path outside the root,
    or failed file read, and when a Python file could not be structurally
    analyzed.

    ``sources`` follows ``inspect_repository``. It is empty unless
    ``retain_source`` is true, and then it pairs with the list entries.
    """
    report = inspect_repository(
        repo_path,
        limits=limits,
        retain_source=retain_source,
    )
    return AnalysisResults(
        report.results,
        root=report.root,
        skipped=report.skipped,
        discovered_files=report.discovered_files,
        truncated=report.truncated,
        truncation_reason=report.truncation_reason,
        complete=report.complete,
        sources=report.sources,
    )



def _unknown_call_site():
    return {"line": None, "column": None}


def _independent_call_site(site):
    """Return a new site dict, or an unknown site when ``site`` is unusable.

    A usable site is a mapping whose ``line`` and ``column`` are each
    ``None`` or a non-negative integer. One illegal field clears the whole
    occurrence. The returned dict is not the input.
    """
    if not isinstance(site, Mapping):
        return _unknown_call_site()
    line = site.get("line")
    column = site.get("column")
    if line is not None and _location_value(line) is None:
        return _unknown_call_site()
    if column is not None and _location_value(column) is None:
        return _unknown_call_site()
    return {
        "line": None if line is None else _location_value(line),
        "column": None if column is None else _location_value(column),
    }


def _aligned_call_sites(calls, call_sites):
    """Return one new site dict per call string.

    A missing list, a non-list, or a different length yields an unknown
    site for every call. Sites are read by index only after the lengths
    match, so a short list cannot attach its first site to the wrong call.
    """
    count = len(calls)
    if (
        isinstance(call_sites, (str, bytes))
        or not isinstance(call_sites, (list, tuple))
        or len(call_sites) != count
    ):
        return [_unknown_call_site() for _ in range(count)]
    return [_independent_call_site(call_sites[index]) for index in range(count)]


def _symbol_record(symbol):
    """Return a snapshot of one parser symbol.

    ``parameters``, ``calls``, and ``call_sites`` are new lists. Each site
    dict is new. ``file_path`` is copied as stored, including ``None``.
    The original symbol dict is not changed. A missing or misaligned
    ``call_sites`` becomes one unknown site per call. ``calls`` stays a
    list of callee strings.
    """
    return {
        "name": symbol["name"],
        "kind": symbol["kind"],
        "qualname": symbol["qualname"],
        "file_path": symbol["file_path"],
        "start_line": symbol["start_line"],
        "end_line": symbol["end_line"],
        "parameters": list(symbol["parameters"]),
        "calls": list(symbol["calls"]),
        "call_sites": _aligned_call_sites(symbol["calls"], symbol.get("call_sites")),
        "is_async": symbol["is_async"],
    }


def _iter_symbol_records(results):
    """Yield symbol records in repository encounter order.

    Reads ``result["code_structure"]["symbols"]`` only. Does not parse
    source and does not touch the filesystem.
    """
    for result in results:
        symbols = result["code_structure"]["symbols"]
        for symbol in symbols:
            yield _symbol_record(symbol)


class SymbolIndex:
    """In-memory repository symbol index.

    ``symbols`` is every record in encounter order. ``by_name`` and
    ``by_qualname`` map each key to a list of those same record dicts,
    also in encounter order. Duplicate bare names and duplicate qualified
    names stay separate records.

    Mutability: ``lookup_name`` and ``lookup_qualname`` return a new tuple
    of the matching records. That tuple protects the collection structure
    only. Item assignment and resizing are not available on it, and a new
    tuple built from the result does not change ``symbols``, ``by_name``,
    or ``by_qualname``. The records inside the tuple are ordinary dicts,
    shared with all three views. Mutating a record, including the lists in
    ``parameters``, ``calls``, and ``call_sites``, and the dicts inside
    ``call_sites``, is visible through ``symbols``,
    ``by_name``, ``by_qualname``, and later lookups. The index is not
    deeply immutable. The lists stored on ``by_name`` and ``by_qualname``
    are ordinary lists; appending to one of those lists changes the index.
    A tuple already returned does not gain that new record.
    """

    def __init__(self, symbols, by_name, by_qualname):
        self.symbols = symbols
        self.by_name = by_name
        self.by_qualname = by_qualname

    def lookup_name(self, name):
        """Return records for a bare name, in encounter order.

        An unknown name returns ``()``. The tuple protects this collection
        only. The dicts inside it are the live index records and can be
        mutated; those changes are visible through every view of the index.
        """
        return tuple(self.by_name.get(name, ()))

    def lookup_qualname(self, qualname):
        """Return records for a qualified name, in encounter order.

        An unknown qualified name returns ``()``. The tuple protects this
        collection only. The dicts inside it are the live index records and
        can be mutated; those changes are visible through every view of the
        index.
        """
        return tuple(self.by_qualname.get(qualname, ()))


def build_definition_index(results):
    """Return a name-keyed dict of symbol records, in encounter order.

    Each record contains all ten symbol fields. Duplicate names are
    separate records. This builds only the bare-name map. Qualified-name
    lookup is ``build_symbol_index``. An empty input returns ``{}``.
    """
    definition_index = {}
    for record in _iter_symbol_records(results):
        name = record["name"]
        if name not in definition_index:
            definition_index[name] = []
        definition_index[name].append(record)
    return definition_index


def build_symbol_index(results):
    """Return a repository symbol index for ``results``.

    Records come from ``_iter_symbol_records``. Each record dict is stored
    in ``symbols``, ``by_name``, and ``by_qualname``. Call names stay
    unresolved strings.
    """
    by_name = {}
    by_qualname = {}
    symbols = []
    for record in _iter_symbol_records(results):
        symbols.append(record)
        name = record["name"]
        if name not in by_name:
            by_name[name] = []
        by_name[name].append(record)
        qualname = record["qualname"]
        if qualname not in by_qualname:
            by_qualname[qualname] = []
        by_qualname[qualname].append(record)
    return SymbolIndex(tuple(symbols), by_name, by_qualname)


def _calculation_path(path):
    """Return a normalized absolute path, without consulting the cwd.

    Extended ``\\\\?\\`` prefixes are removed for the calculation only.
    A relative path returns ``None`` so it cannot become absolute by
    attaching the process working directory.
    """
    if not isinstance(path, str):
        return None
    text = _without_extended_prefix(path)
    if not os.path.isabs(text):
        return None
    return os.path.normpath(text)


def _relative_inside_root(root_norm, file_norm):
    """Return the file's relative path when it is strictly inside ``root_norm``.

    Both arguments are already ``normpath`` results. The prefix test uses
    ``normcase`` so Windows containment is case-insensitive. The returned
    text is sliced from ``file_norm``, so the file's own casing is kept.
    ``normcase`` does not change string length. A sibling whose name only
    starts with the root name (``repo`` versus ``repo2``) is outside.
    """
    root_key = os.path.normcase(root_norm)
    file_key = os.path.normcase(file_norm)
    if root_key.endswith(os.sep):
        prefix = root_key
    else:
        prefix = root_key + os.sep
    if file_key == root_key or not file_key.startswith(prefix):
        return None
    # ``normcase`` preserves length, so this slice keeps ``file_norm`` casing.
    return file_norm[len(prefix):]


def _module_record(file_path, module, package, kind, status, reason):
    return {
        "file_path": file_path,
        "module": module,
        "package": package,
        "kind": kind,
        "status": status,
        "reason": reason,
    }


def _is_importable_component(name):
    return name.isidentifier() and not keyword.iskeyword(name)


def _path_identity(file_path):
    """Identity of a path for duplicate-module comparison.

    Normalization and case-folding happen here and nowhere in the stored
    ``file_path``. Spellings that locate the same path are one identity.
    """
    calculated = _calculation_path(file_path)
    if calculated is None:
        return ("raw", file_path)
    return ("abs", os.path.normcase(calculated))


def module_facts_for_path(root, file_path):
    """Return one module record for ``file_path`` relative to ``root``.

    The record always contains ``file_path``, ``module``, ``package``,
    ``kind``, ``status``, and ``reason``. ``file_path`` is the caller's
    original string. Normalized paths are used only to decide containment
    and the relative components.

    The repository root is the only import root. Directory segments are
    package segments even when ``__init__.py`` is absent. A nested
    ``__init__.py`` is that package's module, and its package name is the
    package itself. A top-level module has package ``""``. ``__init__.py``
    directly in ``root`` is unimportable: the path entry is not a package.
    A relative ``file_path`` is outside the root. This does not call
    ``abspath`` and does not read the process working directory.

    A single path is ``unique``. Ambiguity across several files is decided
    by ``build_module_index``.
    """
    if not isinstance(file_path, str):
        raise TypeError("file path must be a string")
    if not isinstance(root, str):
        raise TypeError("repository root must be a string")

    def outside():
        return _module_record(file_path, None, None, None, "unscoped", "outside_root")

    def unimportable(reason):
        return _module_record(file_path, None, None, None, "unimportable", reason)

    root_norm = _calculation_path(root)
    file_norm = _calculation_path(file_path)
    if root_norm is None or file_norm is None:
        return outside()
    relative = _relative_inside_root(root_norm, file_norm)
    if relative is None:
        return outside()

    parts = relative.split(os.sep)
    if not parts or any(part in ("", ".", "..") for part in parts):
        return outside()

    filename = parts[-1]
    stem, extension = os.path.splitext(filename)
    if extension.casefold() != ".py":
        return unimportable("invalid_identifier")

    parents = parts[:-1]
    if stem == "__init__":
        if not parents:
            return unimportable("repository_root_init")
        components = parents
        kind = "package"
    else:
        components = parents + [stem]
        kind = "module"

    if any(not _is_importable_component(component) for component in components):
        return unimportable("invalid_identifier")

    module = ".".join(components)
    if kind == "package":
        package = module
    elif len(components) == 1:
        package = ""
    else:
        package = ".".join(components[:-1])
    return _module_record(file_path, module, package, kind, "unique", None)


class ModuleIndex:
    """In-memory map from repository files to Python module names.

    ``modules`` is every record in result order. ``by_module`` maps an
    importable module name to those same record dicts, also in result
    order. Unscoped and unimportable records stay in ``modules`` only.

    ``lookup_module`` returns a new tuple. An unknown name returns ``()``.
    The dicts inside the tuple are the live index records.
    """

    def __init__(self, modules, by_module):
        self.modules = modules
        self.by_module = by_module

    def lookup_module(self, module):
        """Return records for ``module``, in result order.

        An unknown module name returns ``()``.
        """
        return tuple(self.by_module.get(module, ()))


def build_module_index(results, root):
    """Return a module index for analysis ``results`` under ``root``.

    Each result contributes ``result["file_path"]`` in list order. Symbol
    lists, import lists, and call strings are not read. Repeated rows are
    preserved. A module name is ``ambiguous`` only when its records have
    more than one distinct normalized path. Two rows that spell the same
    path, including a non-normalized spelling, stay ``unique``.
    """
    records = []
    for result in results:
        records.append(module_facts_for_path(root, result["file_path"]))

    grouped = {}
    for record in records:
        module = record["module"]
        if module is None:
            continue
        if module not in grouped:
            grouped[module] = []
        grouped[module].append(record)

    for group in grouped.values():
        identities = []
        for record in group:
            identity = _path_identity(record["file_path"])
            if identity not in identities:
                identities.append(identity)
        if len(identities) > 1:
            for record in group:
                record["status"] = "ambiguous"

    by_module = {}
    for record in records:
        module = record["module"]
        if module is None:
            continue
        if module not in by_module:
            by_module[module] = []
        by_module[module].append(record)
    return ModuleIndex(tuple(records), by_module)


def resolve_relative_module(package, module, level):
    """Return ``(absolute_module, reason)`` from package metadata only.

    ``package`` is the importing module's ``ModuleIndex`` package string.
    ``""`` means a top-level module. ``None`` means the importer has no
    package metadata. ``level`` is the number of leading dots. The function
    does not read the filesystem and does not derive a package from a path.
    Level 0 is absolute: the statement module is returned unchanged.
    """
    if isinstance(level, bool) or not isinstance(level, int) or level < 1:
        return module, None
    if package is None:
        return None, "importer_package_unknown"
    if package == "":
        return None, "no_parent_package"
    parts = package.split(".")
    if level > len(parts):
        return None, "beyond_package"
    base = ".".join(parts[:len(parts) - (level - 1)])
    if module:
        return base + "." + module, None
    return base, None


def _child_prefixes(module_index):
    """Return module names that have at least one indexed descendant."""
    prefixes = set()
    for record in module_index.modules:
        name = record["module"]
        if not name:
            continue
        parts = name.split(".")
        for index in range(1, len(parts)):
            prefixes.add(".".join(parts[:index]))
    return prefixes


def _importer_context(file_path, module_index):
    """Return package metadata for one importing file.

    Matching uses path identity. The stored path string is not replaced.
    Repeated rows with the same module, package, and kind share one
    context. Rows whose metadata differ are a conflict.
    """
    if not isinstance(file_path, str):
        return {"found": False, "conflict": False, "module": None, "package": None}
    identity = _path_identity(file_path)
    matches = []
    for record in module_index.modules:
        if not isinstance(record["file_path"], str):
            continue
        if _path_identity(record["file_path"]) == identity:
            matches.append(record)
    if not matches:
        return {"found": False, "conflict": False, "module": None, "package": None}
    first = (matches[0]["module"], matches[0]["package"], matches[0]["kind"])
    for record in matches[1:]:
        meta = (record["module"], record["package"], record["kind"])
        if meta != first:
            return {"found": True, "conflict": True, "module": None, "package": None}
    return {
        "found": True,
        "conflict": False,
        "module": matches[0]["module"],
        "package": matches[0]["package"],
    }


def _is_unshadowed_stdlib(top_level, module_index, child_prefixes):
    """True when ``top_level`` is a stdlib name with no repository module."""
    names = getattr(sys, "stdlib_module_names", None)
    if not names or top_level not in names:
        return False
    if module_index.lookup_module(top_level):
        return False
    if top_level in child_prefixes:
        return False
    return True


def _module_candidate(record):
    return {
        "candidate_kind": "module",
        "module": record["module"],
        "file_path": record["file_path"],
        "kind": record["kind"],
        "name": None,
        "qualname": None,
        "start_line": None,
        "end_line": None,
    }


def _namespace_candidate(module_name):
    return {
        "candidate_kind": "module",
        "module": module_name,
        "file_path": None,
        "kind": "namespace",
        "name": None,
        "qualname": None,
        "start_line": None,
        "end_line": None,
    }


def _symbol_candidate(symbol, module_name):
    return {
        "candidate_kind": "symbol",
        "module": module_name,
        "file_path": symbol["file_path"],
        "kind": symbol["kind"],
        "name": symbol["name"],
        "qualname": symbol["qualname"],
        "start_line": symbol["start_line"],
        "end_line": symbol["end_line"],
    }


def _module_level_symbol_map(symbol_index):
    """Map ``(path identity, bare name)`` to module-level functions and classes.

    A method has a dotted qualname and is omitted. Symbols in other files
    stay under their own path identity.
    """
    grouped = {}
    for symbol in symbol_index.symbols:
        if symbol["kind"] not in ("function", "class"):
            continue
        if symbol["qualname"] != symbol["name"]:
            continue
        file_path = symbol["file_path"]
        if not isinstance(file_path, str):
            continue
        key = (_path_identity(file_path), symbol["name"])
        if key not in grouped:
            grouped[key] = []
        grouped[key].append(symbol)
    return grouped


def _symbols_in_file(symbol_map, file_path, name, module_name):
    if not isinstance(file_path, str):
        return []
    matches = symbol_map.get((_path_identity(file_path), name), ())
    return [_symbol_candidate(symbol, module_name) for symbol in matches]


def _classify_module(module_name, module_index, child_prefixes):
    """Classify one absolute module name.

    An exact record wins. Several distinct exact paths stay ambiguous.
    A namespace is inferred only when the exact lookup is empty and a
    descendant module is indexed. A regular module file is never rewritten
    as a namespace because those descendants exist.
    """
    exact = module_index.lookup_module(module_name)
    if exact:
        identities = []
        for record in exact:
            identity = _path_identity(record["file_path"])
            if identity not in identities:
                identities.append(identity)
        if len(identities) > 1 or any(record["status"] == "ambiguous" for record in exact):
            return {
                "state": "ambiguous",
                "candidates": [_module_candidate(record) for record in exact],
            }
        return {"state": "exact", "record": exact[0]}
    if module_name in child_prefixes:
        return {"state": "namespace", "name": module_name}
    return {"state": "missing"}


def _binding_shell(
    import_record,
    importer_module,
    importer_package,
    local_name,
):
    return {
        "importer_file": import_record["file_path"],
        "importer_module": importer_module,
        "importer_package": importer_package,
        "lineno": import_record["lineno"],
        "import_type": import_record["import_type"],
        "statement_module": import_record["module"],
        "statement_symbol": import_record["symbol"],
        "statement_alias": import_record["alias"],
        "level": import_record["level"],
        "local_name": local_name,
        "imported_module": None,
        "imported_file": None,
        "bound_module": None,
        "attribute_path": [],
        "binding_kind": None,
        "status": "unresolved",
        "reason": None,
        "evidence": None,
        "target_file": None,
        "target_symbol": None,
        "target_qualname": None,
        "target_kind": None,
        "candidates": [],
    }


def _local_name(import_record):
    if import_record["import_type"] == "import":
        if import_record["alias"]:
            return import_record["alias"]
        module = import_record["module"] or ""
        head = module.split(".", 1)[0]
        return head or None
    if import_record["symbol"] == "*":
        return None
    if import_record["alias"]:
        return import_record["alias"]
    return import_record["symbol"]


def _attribute_path(import_record, absolute_module):
    if import_record["import_type"] != "import" or import_record["alias"]:
        return []
    if not absolute_module:
        return []
    return absolute_module.split(".")[1:]


def _fail(shell, *, status, reason, evidence, imported_module, attribute_path, candidates):
    shell["status"] = status
    shell["reason"] = reason
    shell["evidence"] = evidence
    shell["imported_module"] = imported_module
    shell["attribute_path"] = list(attribute_path)
    shell["candidates"] = list(candidates)
    return shell


def _step_file(step):
    if step["namespace"]:
        return None
    return step["record"]["file_path"]


def _step_candidate(step):
    if step["namespace"]:
        return _namespace_candidate(step["name"])
    return _module_candidate(step["record"])


def _walk_module_chain(absolute_module, module_index, child_prefixes):
    """Classify every prefix of ``absolute_module`` from the left.

    A regular module file ends the walk when another component remains.
    Symbols are not consulted. The first ambiguous or missing prefix stops
    the walk.
    """
    parts = absolute_module.split(".")
    top = parts[0]
    steps = []
    for index, part in enumerate(parts):
        prefix = ".".join(parts[:index + 1])
        classified = _classify_module(prefix, module_index, child_prefixes)
        if classified["state"] == "ambiguous":
            return {
                "ok": False,
                "status": "ambiguous",
                "reason": "ambiguous_module",
                "evidence": None,
                "candidates": classified["candidates"],
            }
        if classified["state"] == "missing":
            if index == 0 and _is_unshadowed_stdlib(top, module_index, child_prefixes):
                return {
                    "ok": False,
                    "status": "external",
                    "reason": None,
                    "evidence": "stdlib_module_names",
                    "candidates": [],
                }
            if index == 0:
                return {
                    "ok": False,
                    "status": "unresolved",
                    "reason": "not_in_repository",
                    "evidence": None,
                    "candidates": [],
                }
            return {
                "ok": False,
                "status": "unresolved",
                "reason": "submodule_not_found",
                "evidence": None,
                "candidates": [],
            }
        if classified["state"] == "namespace":
            steps.append({"namespace": True, "name": prefix, "record": None})
            continue
        record = classified["record"]
        is_last = index == len(parts) - 1
        if not is_last and record["kind"] == "module":
            return {
                "ok": False,
                "status": "unresolved",
                "reason": "submodule_not_found",
                "evidence": None,
                "candidates": [],
            }
        steps.append({"namespace": False, "name": prefix, "record": record})
    evidence = "unique_module"
    if any(step["namespace"] for step in steps):
        evidence = "namespace_package_inferred_from_child"
    return {"ok": True, "steps": steps, "evidence": evidence}


def _apply_module_target(shell, candidate, *, binding_kind, bound_module, evidence, imported_file):
    shell["status"] = "resolved"
    shell["reason"] = None
    shell["evidence"] = evidence
    shell["binding_kind"] = binding_kind
    shell["bound_module"] = bound_module
    shell["imported_file"] = imported_file
    shell["target_file"] = candidate["file_path"]
    shell["target_symbol"] = None
    shell["target_qualname"] = None
    shell["target_kind"] = candidate["kind"]
    shell["candidates"] = [candidate]
    return shell


def _apply_symbol_target(shell, candidate, evidence, imported_file):
    shell["status"] = "resolved"
    shell["reason"] = None
    shell["evidence"] = evidence
    shell["binding_kind"] = "imported_symbol"
    shell["bound_module"] = None
    shell["imported_file"] = imported_file
    shell["target_file"] = candidate["file_path"]
    shell["target_symbol"] = candidate["name"]
    shell["target_qualname"] = candidate["qualname"]
    shell["target_kind"] = candidate["kind"]
    shell["candidates"] = [candidate]
    return shell


def _submodule_candidates(module_name, module_index, child_prefixes):
    classified = _classify_module(module_name, module_index, child_prefixes)
    if classified["state"] == "missing":
        return []
    if classified["state"] == "namespace":
        return [_namespace_candidate(module_name)]
    if classified["state"] == "ambiguous":
        return classified["candidates"]
    return [_module_candidate(classified["record"])]


def _resolve_from_name(
    shell,
    final_step,
    absolute_module,
    imported_name,
    module_index,
    child_prefixes,
    symbol_map,
):
    imported_file = _step_file(final_step)
    shell["imported_file"] = imported_file
    if final_step["namespace"] or final_step["record"]["kind"] == "package":
        module_candidates = _submodule_candidates(
            absolute_module + "." + imported_name,
            module_index,
            child_prefixes,
        )
    else:
        module_candidates = []
    if final_step["namespace"]:
        symbol_candidates = []
    else:
        symbol_candidates = _symbols_in_file(
            symbol_map,
            final_step["record"]["file_path"],
            imported_name,
            absolute_module,
        )
    if module_candidates and symbol_candidates:
        shell["status"] = "ambiguous"
        shell["reason"] = "ambiguous_submodule_or_symbol"
        shell["candidates"] = module_candidates + symbol_candidates
        return shell
    if len(module_candidates) > 1:
        shell["status"] = "ambiguous"
        shell["reason"] = "ambiguous_module"
        shell["candidates"] = module_candidates
        return shell
    if len(module_candidates) == 1:
        candidate = module_candidates[0]
        return _apply_module_target(
            shell,
            candidate,
            binding_kind="imported_module",
            bound_module=candidate["module"],
            evidence="unique_submodule",
            imported_file=imported_file,
        )
    if len(symbol_candidates) > 1:
        shell["status"] = "ambiguous"
        shell["reason"] = "ambiguous_symbol"
        shell["candidates"] = symbol_candidates
        return shell
    if len(symbol_candidates) == 1:
        return _apply_symbol_target(
            shell,
            symbol_candidates[0],
            "unique_symbol_in_target_file",
            imported_file,
        )
    shell["status"] = "unresolved"
    shell["reason"] = "name_not_found"
    return shell


def _binding_for_import(
    import_record,
    module_index,
    child_prefixes,
    symbol_map,
):
    context = _importer_context(import_record["file_path"], module_index)
    if context["found"] and not context["conflict"]:
        importer_module = context["module"]
        importer_package = context["package"]
    else:
        importer_module = None
        importer_package = None
    local_name = _local_name(import_record)
    shell = _binding_shell(
        import_record,
        importer_module,
        importer_package,
        local_name,
    )
    level = import_record["level"]
    if level >= 1:
        if context["conflict"]:
            return _fail(
                shell,
                status="unresolved",
                reason="importer_package_conflict",
                evidence=None,
                imported_module=None,
                attribute_path=[],
                candidates=[],
            )
        package = context["package"] if context["found"] else None
        absolute, reason = resolve_relative_module(
            package,
            import_record["module"],
            level,
        )
        if reason is not None:
            return _fail(
                shell,
                status="unresolved",
                reason=reason,
                evidence=None,
                imported_module=None,
                attribute_path=[],
                candidates=[],
            )
    else:
        absolute = import_record["module"]
    if not absolute:
        return _fail(
            shell,
            status="unresolved",
            reason="not_in_repository",
            evidence=None,
            imported_module=None,
            attribute_path=[],
            candidates=[],
        )

    attribute_path = _attribute_path(import_record, absolute)
    shell["imported_module"] = absolute
    shell["attribute_path"] = attribute_path
    walked = _walk_module_chain(absolute, module_index, child_prefixes)
    if not walked["ok"]:
        if import_record["symbol"] == "*" and walked["status"] == "external":
            return _fail(
                shell,
                status="unsupported",
                reason="star_import",
                evidence=None,
                imported_module=absolute,
                attribute_path=[],
                candidates=[],
            )
        return _fail(
            shell,
            status=walked["status"],
            reason=walked["reason"],
            evidence=walked["evidence"],
            imported_module=absolute,
            attribute_path=attribute_path,
            candidates=walked["candidates"],
        )

    final = walked["steps"][-1]
    if import_record["symbol"] == "*":
        shell["imported_file"] = _step_file(final)
        return _fail(
            shell,
            status="unsupported",
            reason="star_import",
            evidence=None,
            imported_module=absolute,
            attribute_path=[],
            candidates=[],
        )

    if import_record["import_type"] == "import":
        chosen = final if import_record["alias"] else walked["steps"][0]
        candidate = _step_candidate(chosen)
        bound_module = final["name"] if import_record["alias"] else walked["steps"][0]["name"]
        return _apply_module_target(
            shell,
            candidate,
            binding_kind="imported_module",
            bound_module=bound_module,
            evidence=walked["evidence"],
            imported_file=_step_file(final),
        )

    return _resolve_from_name(
        shell,
        final,
        absolute,
        import_record["symbol"],
        module_index,
        child_prefixes,
        symbol_map,
    )


class ImportBindingIndex:
    """Import records joined to modules and module-level symbols.

    ``bindings`` keeps every import in result order and source order.
    ``by_file`` and ``by_local_name`` hold those same dicts. A star import
    has no local name and appears only in ``bindings`` and ``by_file``.
    Duplicate local names stay in encounter order with no selected winner.

    ``lookup_file`` and ``lookup_local_name`` return a new tuple. A missing
    key returns ``()``.
    """

    def __init__(self, bindings, by_file, by_local_name):
        self.bindings = bindings
        self.by_file = by_file
        self.by_local_name = by_local_name

    def lookup_file(self, file_path):
        """Return bindings imported by ``file_path``, in encounter order."""
        return tuple(self.by_file.get(file_path, ()))

    def lookup_local_name(self, file_path, local_name):
        """Return bindings of one local name in one file, in encounter order."""
        return tuple(self.by_local_name.get((file_path, local_name), ()))


def build_import_binding_index(results, module_index, symbol_index):
    """Return import bindings for analysis ``results``.

    Reads ``code_structure["imports"]`` only. Relative packages come from
    ``module_index`` metadata. Symbols are taken from the exact target
    file. Existing records are not mutated, and no winner is chosen among
    duplicate local names or ambiguous candidates.
    """
    child_prefixes = _child_prefixes(module_index)
    symbol_map = _module_level_symbol_map(symbol_index)
    bindings = []
    for result in results:
        for import_record in result["code_structure"]["imports"]:
            bindings.append(_binding_for_import(
                import_record,
                module_index,
                child_prefixes,
                symbol_map,
            ))
    by_file = {}
    by_local_name = {}
    for binding in bindings:
        importer_file = binding["importer_file"]
        if importer_file not in by_file:
            by_file[importer_file] = []
        by_file[importer_file].append(binding)
        local_name = binding["local_name"]
        if local_name is None:
            continue
        key = (importer_file, local_name)
        if key not in by_local_name:
            by_local_name[key] = []
        by_local_name[key].append(binding)
    return ImportBindingIndex(tuple(bindings), by_file, by_local_name)


def _builtin_call_names():
    """Return callable names defined by the ``builtins`` module."""
    import builtins

    names = set()
    for name in dir(builtins):
        try:
            value = getattr(builtins, name)
        except Exception:
            continue
        if callable(value):
            names.add(name)
    return frozenset(names)


def _call_candidate(
    file_path,
    module,
    name,
    qualname,
    kind,
    start_line,
    end_line,
):
    return {
        "file_path": file_path,
        "module": module,
        "name": name,
        "qualname": qualname,
        "kind": kind,
        "start_line": start_line,
        "end_line": end_line,
    }


def _copy_call_candidate(candidate):
    return _call_candidate(
        candidate["file_path"],
        candidate["module"],
        candidate["name"],
        candidate["qualname"],
        candidate["kind"],
        candidate["start_line"],
        candidate["end_line"],
    )


def _candidate_key(candidate):
    return (
        candidate["file_path"],
        candidate["module"],
        candidate["name"],
        candidate["qualname"],
        candidate["kind"],
        candidate["start_line"],
        candidate["end_line"],
    )


def _unique_candidates(candidates):
    """Copy candidates and keep the first copy of each definition."""
    chosen = []
    seen = set()
    for candidate in candidates:
        copied = _copy_call_candidate(candidate)
        key = _candidate_key(copied)
        if key in seen:
            continue
        seen.add(key)
        chosen.append(copied)
    return chosen


def _module_names_by_identity(module_index):
    """Map a file identity to its module name when every row agrees."""
    grouped = {}
    for record in module_index.modules:
        file_path = record["file_path"]
        if not isinstance(file_path, str):
            continue
        key = _path_identity(file_path)
        if key not in grouped:
            grouped[key] = []
        module_name = record["module"]
        if module_name not in grouped[key]:
            grouped[key].append(module_name)
    agreed = {}
    for key, names in grouped.items():
        if len(names) == 1:
            agreed[key] = names[0]
    return agreed


def _definition_candidate(symbol, context, fallback_module=None):
    module_name = fallback_module
    file_path = symbol["file_path"]
    if isinstance(file_path, str):
        module_name = context["module_names"].get(
            _path_identity(file_path),
            fallback_module,
        )
    return _call_candidate(
        file_path,
        module_name,
        symbol["name"],
        symbol["qualname"],
        symbol["kind"],
        symbol["start_line"],
        symbol["end_line"],
    )


def _candidate_from_stored(candidate, context):
    module_name = candidate["module"]
    file_path = candidate["file_path"]
    if module_name is None and isinstance(file_path, str):
        module_name = context["module_names"].get(_path_identity(file_path))
    return _call_candidate(
        file_path,
        module_name,
        candidate["name"],
        candidate["qualname"],
        candidate["kind"],
        candidate["start_line"],
        candidate["end_line"],
    )


def _call_context(symbol_index, module_index, import_binding_index):
    methods = {}
    classes = {}
    for symbol in symbol_index.symbols:
        file_path = symbol["file_path"]
        if not isinstance(file_path, str):
            continue
        identity = _path_identity(file_path)
        if symbol["kind"] == "method":
            methods.setdefault((identity, symbol["qualname"]), []).append(symbol)
        elif symbol["kind"] == "class" and symbol["qualname"] == symbol["name"]:
            classes.setdefault((identity, symbol["qualname"]), []).append(symbol)
    return {
        "symbol_map": _module_level_symbol_map(symbol_index),
        "methods": methods,
        "classes": classes,
        "module_names": _module_names_by_identity(module_index),
        "module_index": module_index,
        "child_prefixes": _child_prefixes(module_index),
        "bindings": import_binding_index,
        "builtins": _builtin_call_names(),
    }


def _locals_named(context, file_path, name):
    if not isinstance(file_path, str):
        return []
    matches = context["symbol_map"].get((_path_identity(file_path), name), ())
    return list(matches)


def _methods_named(context, file_path, qualname):
    if not isinstance(file_path, str):
        return []
    matches = context["methods"].get((_path_identity(file_path), qualname), ())
    return list(matches)


def _bindings_named(context, file_path, name):
    if not isinstance(file_path, str):
        return []
    return list(context["bindings"].lookup_local_name(file_path, name))


def _unresolved(reason):
    return {
        "status": "unresolved",
        "reason": reason,
        "binding_kind": None,
        "candidates": [],
    }


def _resolved(binding_kind, candidate):
    return {
        "status": "resolved",
        "reason": None,
        "binding_kind": binding_kind,
        "candidates": [_copy_call_candidate(candidate)],
    }


def _ambiguous(candidates):
    return {
        "status": "ambiguous",
        "reason": "ambiguous_binding",
        "binding_kind": None,
        "candidates": _unique_candidates(candidates),
    }


def _builtin_outcome():
    return {
        "status": "builtin",
        "reason": None,
        "binding_kind": "builtin",
        "candidates": [],
    }


def _external_outcome():
    return {
        "status": "external",
        "reason": "external_dependency",
        "binding_kind": "external",
        "candidates": [],
    }


def _same_target(candidates):
    if not candidates:
        return None
    first = _candidate_key(candidates[0])
    for candidate in candidates[1:]:
        if _candidate_key(candidate) != first:
            return None
    return _copy_call_candidate(candidates[0])


def _combine_outcomes(outcomes):
    """Agree on one target, or keep every plausible candidate."""
    if len(outcomes) == 1:
        return outcomes[0]
    if outcomes and all(item["status"] == "external" for item in outcomes):
        return _external_outcome()
    resolved = [item for item in outcomes if item["status"] == "resolved"]
    if resolved and len(resolved) == len(outcomes):
        agreed = _same_target([item["candidates"][0] for item in resolved])
        if agreed is not None:
            return _resolved(resolved[0]["binding_kind"], agreed)
    collected = []
    for item in outcomes:
        collected.extend(item["candidates"])
    unique = _unique_candidates(collected)
    if unique or any(item["status"] == "ambiguous" for item in outcomes):
        return _ambiguous(unique)
    if any(item["status"] == "external" for item in outcomes):
        return _ambiguous(unique)
    reasons = {item["reason"] for item in outcomes}
    if len(reasons) == 1:
        return _unresolved(reasons.pop())
    return _unresolved("name_not_found")


def _binding_symbol_candidates(binding, context):
    candidates = []
    for candidate in binding["candidates"]:
        if candidate.get("candidate_kind") == "symbol":
            candidates.append(_candidate_from_stored(candidate, context))
    return candidates


def _bare_from_binding(binding, context):
    status = binding["status"]
    if status == "external":
        return _external_outcome()
    if status == "unsupported":
        return _unresolved("unsupported_call_pattern")
    if status == "resolved" and binding["binding_kind"] == "imported_symbol":
        candidates = _binding_symbol_candidates(binding, context)
        if len(candidates) == 1:
            return _resolved("imported_symbol", candidates[0])
        if len(candidates) > 1:
            return _ambiguous(candidates)
        return _unresolved("name_not_found")
    if status == "resolved" and binding["binding_kind"] == "imported_module":
        return _unresolved("unsupported_call_pattern")
    if status == "ambiguous":
        stored = [
            _candidate_from_stored(candidate, context)
            for candidate in binding["candidates"]
        ]
        return _ambiguous(stored)
    return _unresolved("name_not_found")


def _resolve_bare(symbol, name, context):
    parameters = symbol.get("parameters") or []
    if name in parameters:
        return _unresolved("local_shadowing")
    local = _locals_named(context, symbol["file_path"], name)
    bindings = _bindings_named(context, symbol["file_path"], name)
    if local and bindings:
        outcomes = [
            _resolved("module_level", _definition_candidate(item, context))
            for item in local
        ]
        outcomes.extend(
            _bare_from_binding(binding, context) for binding in bindings
        )
        return _combine_outcomes(outcomes)
    if len(local) == 1:
        return _resolved(
            "module_level",
            _definition_candidate(local[0], context),
        )
    if len(local) > 1:
        return _ambiguous([
            _definition_candidate(item, context) for item in local
        ])
    if bindings:
        return _combine_outcomes([
            _bare_from_binding(binding, context) for binding in bindings
        ])
    if name in context["builtins"]:
        return _builtin_outcome()
    return _unresolved("name_not_found")


def _class_method_outcome(
    file_path,
    class_qualname,
    method_name,
    context,
    binding_kind,
    missing_reason,
):
    if not isinstance(class_qualname, str) or not class_qualname:
        return _unresolved(missing_reason)
    qualname = class_qualname + "." + method_name
    methods = _methods_named(context, file_path, qualname)
    if len(methods) == 1:
        return _resolved(binding_kind, _definition_candidate(methods[0], context))
    if len(methods) > 1:
        return _ambiguous([
            _definition_candidate(method, context) for method in methods
        ])
    return _unresolved(missing_reason)


def _resolve_direct_method(symbol, attrs, context):
    if len(attrs) != 1:
        return _unresolved("unsupported_call_pattern")
    qualname = symbol.get("qualname")
    file_path = symbol.get("file_path")
    if not isinstance(qualname, str) or "." not in qualname:
        return _unresolved("unknown_receiver")
    if not isinstance(file_path, str):
        return _unresolved("unknown_receiver")
    class_name = qualname.rsplit(".", 1)[0]
    classes = context["classes"].get((_path_identity(file_path), class_name), ())
    if not classes:
        return _unresolved("unknown_receiver")
    return _class_method_outcome(
        file_path,
        class_name,
        attrs[0],
        context,
        "direct_method",
        "inheritance_not_supported",
    )


def _attribute_on_local_symbol(symbol, attrs, context):
    if symbol["kind"] == "class":
        if len(attrs) != 1:
            return _unresolved("unsupported_call_pattern")
        return _class_method_outcome(
            symbol["file_path"],
            symbol["qualname"],
            attrs[0],
            context,
            "class_method",
            "name_not_found",
        )
    return _unresolved("unknown_receiver")


def _locate_module(module_name, context):
    classified = _classify_module(
        module_name,
        context["module_index"],
        context["child_prefixes"],
    )
    if classified["state"] == "exact":
        return {
            "state": "found",
            "file_path": classified["record"]["file_path"],
            "namespace": False,
            "candidates": [_module_candidate(classified["record"])],
        }
    if classified["state"] == "namespace":
        return {
            "state": "found",
            "file_path": None,
            "namespace": True,
            "candidates": [_namespace_candidate(module_name)],
        }
    if classified["state"] == "ambiguous":
        return {"state": "ambiguous", "candidates": classified["candidates"]}
    return {"state": "missing", "candidates": []}


def _resolve_module_attributes(module_name, attrs, context):
    """Walk submodule attributes, then one module-level function or class."""
    if not module_name or not attrs:
        return _unresolved("name_not_found")
    located = _locate_module(module_name, context)
    if located["state"] == "ambiguous":
        return _ambiguous([
            _candidate_from_stored(candidate, context)
            for candidate in located["candidates"]
        ])
    if located["state"] == "missing":
        return _unresolved("name_not_found")
    current_name = module_name
    current_file = located["file_path"]
    namespace = located["namespace"]
    for index, attr in enumerate(attrs):
        last = index == len(attrs) - 1
        if last:
            symbols = []
            if not namespace and isinstance(current_file, str):
                symbols = _locals_named(context, current_file, attr)
            child = _locate_module(current_name + "." + attr, context)
            symbol_candidates = [
                _definition_candidate(
                    symbol,
                    context,
                    fallback_module=current_name,
                )
                for symbol in symbols
            ]
            module_candidates = [
                _candidate_from_stored(candidate, context)
                for candidate in child.get("candidates", ())
            ]
            if symbol_candidates and module_candidates:
                return _ambiguous(symbol_candidates + module_candidates)
            if len(symbol_candidates) == 1:
                return _resolved("imported_module", symbol_candidates[0])
            if len(symbol_candidates) > 1:
                return _ambiguous(symbol_candidates)
            if child["state"] == "found":
                return _unresolved("unsupported_call_pattern")
            if module_candidates:
                return _ambiguous(module_candidates)
            return _unresolved("name_not_found")
        next_name = current_name + "." + attr
        child = _locate_module(next_name, context)
        if child["state"] == "ambiguous":
            return _ambiguous([
                _candidate_from_stored(candidate, context)
                for candidate in child["candidates"]
            ])
        if child["state"] == "missing":
            if namespace or not isinstance(current_file, str):
                return _unresolved("name_not_found")
            symbols = _locals_named(context, current_file, attr)
            if len(symbols) > 1:
                return _ambiguous([
                    _definition_candidate(symbol, context) for symbol in symbols
                ])
            if len(symbols) == 1:
                return _unresolved("unknown_receiver")
            return _unresolved("name_not_found")
        current_name = next_name
        current_file = child["file_path"]
        namespace = child["namespace"]
    return _unresolved("name_not_found")


def _attribute_from_binding(binding, attrs, context):
    status = binding["status"]
    if status == "external":
        return _external_outcome()
    if status == "unsupported":
        return _unresolved("unsupported_call_pattern")
    if status == "resolved" and binding["binding_kind"] == "imported_symbol":
        if binding["target_kind"] == "class":
            if len(attrs) != 1:
                return _unresolved("unsupported_call_pattern")
            return _class_method_outcome(
                binding["target_file"],
                binding["target_qualname"],
                attrs[0],
                context,
                "class_method",
                "name_not_found",
            )
        return _unresolved("unknown_receiver")
    if status == "resolved" and binding["binding_kind"] == "imported_module":
        return _resolve_module_attributes(binding["bound_module"], attrs, context)
    if status == "ambiguous":
        collected = []
        for candidate in binding["candidates"]:
            if (
                candidate.get("candidate_kind") == "symbol"
                and candidate.get("kind") == "class"
                and len(attrs) == 1
            ):
                item = _class_method_outcome(
                    candidate.get("file_path"),
                    candidate.get("qualname"),
                    attrs[0],
                    context,
                    "class_method",
                    "name_not_found",
                )
                collected.extend(item["candidates"])
            else:
                collected.append(_candidate_from_stored(candidate, context))
        return _ambiguous(collected)
    return _unresolved("name_not_found")


def _binding_call_category(binding):
    """Return the call category one import binding can support.

    ``None`` means this binding does not show whether the receiver is a
    module or an object. An external ``import`` binds a module. An external
    ``from`` import binds a name inside that module, which is not enough to
    classify an attribute call.
    """
    status = binding["status"]
    if status == "resolved" and binding["binding_kind"] == "imported_module":
        return "module_qualified"
    if status == "resolved" and binding["binding_kind"] == "imported_symbol":
        if binding["target_kind"] == "class":
            return "object_instance"
        return None
    if status == "external" and binding["import_type"] == "import":
        return "module_qualified"
    if status != "ambiguous":
        return None
    found = set()
    for candidate in binding["candidates"]:
        if candidate.get("candidate_kind") == "module":
            found.add("module_qualified")
        elif candidate.get("kind") == "class":
            found.add("object_instance")
        else:
            found.add(None)
    if found == {"module_qualified"}:
        return "module_qualified"
    if found == {"object_instance"}:
        return "object_instance"
    return None


def _call_type(symbol, call_name, context):
    """Classify a call only from positive receiver evidence.

    ``bare`` is a name with no dot. ``module_qualified`` requires an
    imported-module binding or an external ``import``. ``object_instance``
    requires ``self`` or ``cls`` on a method, or a class binding with no
    competing module evidence. A parameter does not establish a runtime
    type, and an unrecognized name is not an instance. Those stay ``None``,
    as do ``super.flush``, attributes of functions and builtins, unresolved
    receivers, and any conflict between module and class evidence.
    """
    if not isinstance(call_name, str) or "." not in call_name:
        if isinstance(call_name, str) and call_name:
            return "bare"
        return None
    parts = call_name.split(".")
    if any(not part.isidentifier() for part in parts):
        return None
    receiver = parts[0]
    if receiver == "super":
        return None
    if receiver in ("self", "cls") and symbol.get("kind") == "method":
        return "object_instance"
    parameters = symbol.get("parameters") or []
    if receiver in parameters:
        return None
    local = _locals_named(context, symbol["file_path"], receiver)
    bindings = _bindings_named(context, symbol["file_path"], receiver)
    if not local and not bindings:
        return None
    categories = set()
    for item in local:
        if item["kind"] == "class":
            categories.add("object_instance")
        else:
            categories.add(None)
    for binding in bindings:
        categories.add(_binding_call_category(binding))
    if None in categories or len(categories) != 1:
        return None
    return categories.pop()


def _resolve_attribute(symbol, call_name, context):
    parts = call_name.split(".")
    if any(not part.isidentifier() for part in parts):
        return _unresolved("unsupported_call_pattern")
    receiver = parts[0]
    attrs = parts[1:]
    if receiver == "super":
        return _unresolved("unsupported_call_pattern")
    if receiver in ("self", "cls") and symbol.get("kind") == "method":
        return _resolve_direct_method(symbol, attrs, context)
    parameters = symbol.get("parameters") or []
    if receiver in parameters:
        return _unresolved("unknown_receiver")
    local = _locals_named(context, symbol["file_path"], receiver)
    bindings = _bindings_named(context, symbol["file_path"], receiver)
    if local or bindings:
        outcomes = [
            _attribute_on_local_symbol(item, attrs, context) for item in local
        ]
        outcomes.extend(
            _attribute_from_binding(binding, attrs, context)
            for binding in bindings
        )
        return _combine_outcomes(outcomes)
    return _unresolved("unknown_receiver")


def _resolve_occurrence(symbol, call_name, context):
    if not isinstance(call_name, str) or call_name == "":
        return _unresolved("unsupported_call_pattern"), None
    if "." in call_name:
        outcome = _resolve_attribute(symbol, call_name, context)
    else:
        outcome = _resolve_bare(symbol, call_name, context)
    return outcome, _call_type(symbol, call_name, context)


def _resolution_record(symbol, call_name, call_type, outcome, call_line, call_column):
    candidates = [_copy_call_candidate(item) for item in outcome["candidates"]]
    target_file = None
    target_name = None
    target_qualname = None
    target_kind = None
    if outcome["status"] == "resolved" and len(candidates) == 1:
        chosen = candidates[0]
        target_file = chosen["file_path"]
        target_name = chosen["name"]
        target_qualname = chosen["qualname"]
        target_kind = chosen["kind"]
    expression = call_name if isinstance(call_name, str) else None
    caller_start = symbol.get("start_line")
    caller_end = symbol.get("end_line")
    return {
        "caller_file": symbol["file_path"],
        "caller_name": symbol["name"],
        "caller_qualname": symbol["qualname"],
        "caller_kind": symbol["kind"],
        "caller_start_line": caller_start if _is_int(caller_start) else None,
        "caller_end_line": caller_end if _is_int(caller_end) else None,
        "call_name": call_name,
        "call_expression": expression,
        "call_line": call_line,
        "call_column": call_column,
        "call_type": call_type,
        "status": outcome["status"],
        "reason": outcome["reason"],
        "binding_kind": outcome["binding_kind"],
        "target_file": target_file,
        "target_name": target_name,
        "target_qualname": target_qualname,
        "target_kind": target_kind,
        "candidates": candidates,
    }


class CallResolutionIndex:
    """One resolution record for every captured call, in encounter order.

    ``calls`` is that sequence. ``by_file`` and ``by_caller`` hold the same
    record dicts. The caller key is ``(caller_file, caller_qualname)``.
    ``caller_start_line`` and ``caller_end_line`` are that caller symbol's
    source span, so duplicate qualified names stay distinct.
    ``lookup_file`` and ``lookup_caller`` return a new tuple. A missing key
    returns ``()``.

    Candidate dicts are copies. They are not the symbol or import-binding
    records. A resolved call has one internal target and ``reason is None``.
    Ambiguous calls keep every plausible candidate and do not choose one.
    Builtin and external calls have no internal target.

    ``call_expression`` is the callee string stored by the parser. It is
    not the source expression: parentheses and arguments are absent.
    ``call_line`` is the call's ``lineno``. ``call_column`` is the raw
    ``col_offset`` UTF-8 byte offset, or ``None`` when the site is unknown.
    ``call_type`` is ``bare``, ``module_qualified``, or ``object_instance``
    only when positive evidence identifies that category. A parameter or an
    unrecognized receiver is ``None``.
    """

    def __init__(self, calls, by_file, by_caller):
        self.calls = calls
        self.by_file = by_file
        self.by_caller = by_caller

    def lookup_file(self, file_path):
        """Return call records in ``file_path``, in encounter order."""
        return tuple(self.by_file.get(file_path, ()))

    def lookup_caller(self, file_path, caller_qualname):
        """Return calls made by one caller, in encounter order."""
        return tuple(self.by_caller.get((file_path, caller_qualname), ()))


def build_call_resolution_index(
    results,
    symbol_index,
    module_index,
    import_binding_index,
):
    """Resolve captured calls when the existing indexes identify one target.

    Occurrences come from each symbol's ``calls`` list, in result order and
    source order. Repeated strings stay separate. Definitions come from
    ``symbol_index``. Module relationships come from ``module_index``.
    Imported names come from ``import_binding_index`` and keep aliases.

    A bare name uses a same-file module-level function or class, then one
    import binding, then a Python builtin. A parameter hides those. A dotted
    call resolves through an imported module, a unique class, or a direct
    ``self`` or ``cls`` method. A matching function name in another file is
    not evidence. Inheritance, assignment, nested scope, and ``super()``
    are not inferred. ``dynamic_reassignment`` is reserved until assignment
    facts exist. Existing records are not mutated.

    ``call_expression`` copies the parser's callee string, such as
    ``database.get_user``. The source text ``database.get_user(1)`` is not
    available. ``call_line`` and ``call_column`` come from the parallel
    ``call_sites`` list. A missing list, a non-list, or a different length
    stores an unknown location on every call from that symbol. One bad
    site clears only that occurrence. Sites are paired by index after the
    lengths match. ``call_column`` is the raw UTF-8 byte offset.
    ``call_type`` is conservative. ``bare`` has no dot.
    ``module_qualified`` requires a resolved imported module, a binding
    whose candidates are all modules, or an external ``import``.
    ``object_instance`` requires ``self`` or ``cls`` on a method, or a
    confirmed class binding. A parameter name and an unrecognized name do
    not imply an instance. ``None`` also covers ``super.flush``, attributes
    of functions and builtins, unresolved receivers, and conflicting module
    and class evidence. ``super().flush()`` is absent: the parser drops a
    callee rooted in a call.
    """
    context = _call_context(symbol_index, module_index, import_binding_index)
    calls = []
    by_file = {}
    by_caller = {}
    for result in results:
        for symbol in result["code_structure"]["symbols"]:
            call_names = symbol["calls"]
            sites = _aligned_call_sites(call_names, symbol.get("call_sites"))
            for index, call_name in enumerate(call_names):
                outcome, call_type = _resolve_occurrence(symbol, call_name, context)
                site = sites[index]
                record = _resolution_record(
                    symbol,
                    call_name,
                    call_type,
                    outcome,
                    site["line"],
                    site["column"],
                )
                calls.append(record)
                caller_file = record["caller_file"]
                if caller_file not in by_file:
                    by_file[caller_file] = []
                by_file[caller_file].append(record)
                caller_key = (caller_file, record["caller_qualname"])
                if caller_key not in by_caller:
                    by_caller[caller_key] = []
                by_caller[caller_key].append(record)
    return CallResolutionIndex(tuple(calls), by_file, by_caller)


# Repository dependency graph.
#
# Node ids, first occurrence keeps this spelling:
#   file:{relative_posix}
#   module:{dotted_name}
#   module:{dotted_name}#{relative_posix}   when one name maps to several files
#   {kind}:{relative_posix}:{qualname}:{start_line}:{end_line}
# A later node with the same natural id gets ~2, ~3, and so on.
# Edge ids are {relationship}::{source}=>{target}.
# Namespace packages are module nodes with metadata classification "namespace".
# OWNS is the direct file-to-symbol relationship. DEFINES and CONTAINS_CLASS
# stay module organization. IMPORTS is file-to-module. BINDS is file-to-symbol.
# Call evidence line is the call lineno. call_column in the locator is the
# raw col_offset UTF-8 byte offset. Both are None when the site is unknown.

_GRAPH_NODE_TYPES = ("file", "module", "class", "function", "method")
_GRAPH_SCHEMA_VERSION = 1
_GRAPH_BUILDER_VERSION = "2c.4a.1"
_GRAPH_RELATIONSHIPS = (
    "CONTAINS",
    "OWNS",
    "DEFINES",
    "CONTAINS_CLASS",
    "HAS_METHOD",
    "IMPORTS",
    "BINDS",
    "CALLS",
    "CALLS_METHOD",
    "CONTAINS_MODULE",
)
_EVIDENCE_SOURCES = frozenset({
    "symbol_index",
    "module_index",
    "import_binding_index",
    "call_resolution_index",
    "analysis_results",
})
_EVIDENCE_KINDS = frozenset({"file", "module", "symbol", "binding", "call"})
_MODULE_STATUSES = frozenset({"unique", "ambiguous", "unscoped", "unimportable"})
_BINDING_STATUSES = frozenset({
    "resolved",
    "ambiguous",
    "unresolved",
    "external",
    "unsupported",
})
_CALL_STATUSES = frozenset({
    "resolved",
    "ambiguous",
    "unresolved",
    "external",
    "builtin",
})
_ANALYSIS_INCOMPLETE_WARNINGS = frozenset({
    "missing_index",
    "malformed_record",
    "unmapped_target",
    "path_outside_root",
    "missing_ownership",
    "missing_method_owner",
})
_WARNING_SEVERITY = {
    "malformed_record": "error",
    "path_outside_root": "error",
    "missing_ownership": "error",
    "missing_method_owner": "error",
    "unmapped_target": "error",
    "missing_index": "warning",
    "module_identity_conflict": "warning",
}
_WARNING_SOURCE = {
    "file": "analysis_results",
    "symbol": "symbol_index",
    "module": "module_index",
    "binding": "import_binding_index",
    "call": "call_resolution_index",
}


class GraphConstructionError(ValueError):
    """A supplied graph input cannot be used in strict mode."""


def _is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


_GRAPH_RECORDS = ()


def _check_scalar(value, field, kind):
    """Reject a value that does not match a declared scalar field."""
    if kind == "str":
        if type(value) is str:
            return
        raise TypeError(f"{field} must be a string")
    if kind == "str?":
        if value is None or type(value) is str:
            return
        raise TypeError(f"{field} must be a string or None")
    if kind == "int":
        if type(value) is int:
            return
        raise TypeError(f"{field} must be an integer")
    if kind == "int?":
        if value is None or type(value) is int:
            return
        raise TypeError(f"{field} must be an integer or None")
    if kind == "bool":
        if type(value) is bool:
            return
        raise TypeError(f"{field} must be a boolean")
    raise TypeError(f"unknown scalar contract: {kind}")


def _freeze(value):
    """Return a recursively immutable copy of a supported graph value.

    Scalars are returned as themselves. Lists and tuples become tuples.
    Sets become frozensets. Mappings become ``MappingProxyType`` and their
    keys must be strings, the only JSON object keys. A graph record is
    kept only when its exact type is in ``_GRAPH_RECORDS``. A subclass is
    rejected even when it is frozen. Any other object is rejected,
    including one that merely implements ``to_dict``. The original
    container is not reused.
    """
    if value is None or type(value) is str:
        return value
    if type(value) is bool:
        return value
    if type(value) is int:
        return value
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(item) for item in value)
    if isinstance(value, (set, frozenset)):
        frozen_items = [_freeze(item) for item in value]
        try:
            return frozenset(frozen_items)
        except TypeError:
            raise TypeError("unsupported graph value: set") from None
    if isinstance(value, Mapping):
        frozen = {}
        for key, item in list(value.items()):
            if type(key) is not str:
                raise TypeError(
                    f"unsupported mapping key: {type(key).__name__}"
                )
            frozen[key] = _freeze(item)
        return MappingProxyType(frozen)
    if type(value) in _GRAPH_RECORDS:
        return value
    raise TypeError(f"unsupported graph value: {type(value).__name__}")


def _plain(value):
    """Return a JSON-compatible copy of a frozen graph value.

    Scalars must be the exact ``str``, ``bool``, or ``int`` type. A
    subclass is not serialized, even when JSON would accept it.
    """
    if value is None or type(value) is str or type(value) is bool:
        return value
    if type(value) is int:
        return value
    if isinstance(value, Mapping):
        plain = {}
        for key, item in value.items():
            if type(key) is not str:
                raise TypeError(
                    f"unsupported mapping key: {type(key).__name__}"
                )
            plain[key] = _plain(item)
        return plain
    if isinstance(value, tuple):
        return [_plain(item) for item in value]
    if isinstance(value, frozenset):
        return sorted(
            (_plain(item) for item in value),
            key=_plain_sort_key,
        )
    if type(value) in _GRAPH_RECORDS:
        return value.to_dict()
    raise TypeError(f"unsupported graph value: {type(value).__name__}")


def _plain_sort_key(value):
    """Order a JSON value without depending on set iteration order."""
    if value is None:
        return (0, "")
    if type(value) is bool:
        return (1, value)
    if type(value) is int:
        return (2, value)
    if type(value) is str:
        return (3, value)
    if isinstance(value, list):
        return (4, tuple(_plain_sort_key(item) for item in value))
    if isinstance(value, dict):
        return (
            5,
            tuple((key, _plain_sort_key(value[key])) for key in sorted(value)),
        )
    raise TypeError(f"unsupported graph value: {type(value).__name__}")


def _as_record_tuple(values, record_type, label):
    """Copy ``values`` into a tuple of ``record_type`` instances.

    Strings, bytes, and mappings are not treated as sequences of records.
    """
    if isinstance(values, (str, bytes)) or isinstance(values, Mapping):
        raise TypeError(
            f"{label} must be a sequence of {record_type.__name__}"
        )
    try:
        items = tuple(values)
    except TypeError:
        raise TypeError(
            f"{label} must be a sequence of {record_type.__name__}"
        ) from None
    for item in items:
        if type(item) is not record_type:
            raise TypeError(
                f"{label} element must be a {record_type.__name__}"
            )
    return items


def _edge_index(mapping, label):
    """Copy an adjacency mapping into a proxy of edge tuples.

    Keys must be exact strings. A mutable or custom hashable key is not
    retained.
    """
    if not isinstance(mapping, Mapping):
        raise TypeError(f"{label} must be a mapping")
    frozen = {}
    for key, value in list(mapping.items()):
        if type(key) is not str:
            raise TypeError(f"unsupported mapping key: {type(key).__name__}")
        frozen[key] = _as_record_tuple(value, GraphEdge, label)
    return MappingProxyType(frozen)


@dataclass(frozen=True)
class EvidenceReference:
    """Stable pointer into one analysis index.

    ``occurrence`` is the zero-based position in that index's encounter
    order. ``line`` is an import line when the binding recorded one, and
    the call ``lineno`` when the resolution record has a call site. The
    call's ``col_offset`` is ``call_column`` in the locator: a 0-based
    UTF-8 byte offset, not a character index. An unknown call site keeps
    ``line`` and ``call_column`` as ``None``.
    """

    source: str
    record_kind: str
    occurrence: int
    locator: object
    line: int | None = None

    def __post_init__(self):
        _check_scalar(self.source, "source", "str")
        _check_scalar(self.record_kind, "record_kind", "str")
        _check_scalar(self.occurrence, "occurrence", "int")
        _check_scalar(self.line, "line", "int?")
        object.__setattr__(self, "locator", _freeze(self.locator))

    def to_dict(self):
        return {
            "source": self.source,
            "record_kind": self.record_kind,
            "occurrence": self.occurrence,
            "locator": _plain(self.locator),
            "line": self.line,
        }


@dataclass(frozen=True)
class GraphNode:
    """One file, module, class, function, or method.

    ``file_path`` is repository-relative POSIX text. It is ``None`` for an
    inferred namespace package. ``metadata`` is a mapping proxy.
    """

    node_id: str
    node_type: str
    name: str | None
    file_path: str | None
    module: str | None
    qualname: str | None
    start_line: int | None
    end_line: int | None
    metadata: object = None

    def __post_init__(self):
        _check_scalar(self.node_id, "node_id", "str")
        _check_scalar(self.node_type, "node_type", "str")
        _check_scalar(self.name, "name", "str?")
        _check_scalar(self.file_path, "file_path", "str?")
        _check_scalar(self.module, "module", "str?")
        _check_scalar(self.qualname, "qualname", "str?")
        _check_scalar(self.start_line, "start_line", "int?")
        _check_scalar(self.end_line, "end_line", "int?")
        metadata = {} if self.metadata is None else self.metadata
        object.__setattr__(self, "metadata", _freeze(metadata))

    def to_dict(self):
        return {
            "node_id": self.node_id,
            "node_type": self.node_type,
            "name": self.name,
            "file_path": self.file_path,
            "module": self.module,
            "qualname": self.qualname,
            "start_line": self.start_line,
            "end_line": self.end_line,
            "metadata": _plain(self.metadata),
        }


@dataclass(frozen=True)
class GraphEdge:
    """One confirmed internal relationship.

    Repeated occurrences share this record. ``evidence`` keeps every
    supporting index record in encounter order.
    """

    edge_id: str
    source_node_id: str
    relationship: str
    target_node_id: str
    evidence: object = ()
    metadata: object = None

    def __post_init__(self):
        _check_scalar(self.edge_id, "edge_id", "str")
        _check_scalar(self.source_node_id, "source_node_id", "str")
        _check_scalar(self.relationship, "relationship", "str")
        _check_scalar(self.target_node_id, "target_node_id", "str")
        object.__setattr__(
            self,
            "evidence",
            _as_record_tuple(self.evidence, EvidenceReference, "evidence"),
        )
        metadata = {} if self.metadata is None else self.metadata
        object.__setattr__(self, "metadata", _freeze(metadata))

    def to_dict(self):
        return {
            "edge_id": self.edge_id,
            "source_node_id": self.source_node_id,
            "relationship": self.relationship,
            "target_node_id": self.target_node_id,
            "evidence": [item.to_dict() for item in self.evidence],
            "metadata": _plain(self.metadata),
        }


def _locator_scalar(value):
    """True for a JSON scalar that can be stored in a candidate locator."""
    return (
        value is None
        or type(value) is str
        or type(value) is bool
        or type(value) is int
    )


def _candidate_locator_problem(locator):
    """Return why ``locator`` is not a candidate locator, or ``None``.

    A locator is a mapping of exact strings to JSON scalars. Nested lists,
    tuples, mappings, and other containers are not part of the schema.
    """
    if not isinstance(locator, Mapping):
        return "candidate locator must be a mapping"
    for key, value in locator.items():
        if type(key) is not str:
            return "candidate locator key must be a string"
        if not _locator_scalar(value):
            return "candidate locator values must be JSON scalars"
    return None


@dataclass(frozen=True)
class RelationshipCandidate:
    """One candidate that was not selected as a confirmed endpoint.

    ``locator`` is a mapping of strings to JSON scalars: ``None``, ``str``,
    ``bool``, or ``int``. Nested containers are rejected.
    """

    node_id: str | None
    candidate_type: str
    locator: object

    def __post_init__(self):
        _check_scalar(self.node_id, "node_id", "str?")
        _check_scalar(self.candidate_type, "candidate_type", "str")
        locator = _freeze(self.locator)
        problem = _candidate_locator_problem(locator)
        if problem is not None:
            raise TypeError(problem)
        object.__setattr__(self, "locator", locator)

    def to_dict(self):
        return {
            "node_id": self.node_id,
            "candidate_type": self.candidate_type,
            "locator": _plain(self.locator),
        }


@dataclass(frozen=True)
class AmbiguousRelationship:
    """A relationship whose candidates were all preserved."""

    relationship_id: str
    relationship: str | None
    source_node_id: str | None
    candidates: object
    reason: str | None
    evidence: object = ()
    metadata: object = None

    def __post_init__(self):
        _check_scalar(self.relationship_id, "relationship_id", "str")
        _check_scalar(self.relationship, "relationship", "str?")
        _check_scalar(self.source_node_id, "source_node_id", "str?")
        _check_scalar(self.reason, "reason", "str?")
        object.__setattr__(
            self,
            "candidates",
            _as_record_tuple(
                self.candidates,
                RelationshipCandidate,
                "candidates",
            ),
        )
        object.__setattr__(
            self,
            "evidence",
            _as_record_tuple(self.evidence, EvidenceReference, "evidence"),
        )
        metadata = {} if self.metadata is None else self.metadata
        object.__setattr__(self, "metadata", _freeze(metadata))

    def to_dict(self):
        return {
            "relationship_id": self.relationship_id,
            "relationship": self.relationship,
            "source_node_id": self.source_node_id,
            "candidates": [item.to_dict() for item in self.candidates],
            "reason": self.reason,
            "evidence": [item.to_dict() for item in self.evidence],
            "metadata": _plain(self.metadata),
        }


@dataclass(frozen=True)
class UnresolvedRelationship:
    """A relationship the existing resolver could not confirm."""

    relationship_id: str
    relationship: str | None
    reason: str | None
    source_node_id: str | None
    evidence: object = ()
    metadata: object = None

    def __post_init__(self):
        _check_scalar(self.relationship_id, "relationship_id", "str")
        _check_scalar(self.relationship, "relationship", "str?")
        _check_scalar(self.reason, "reason", "str?")
        _check_scalar(self.source_node_id, "source_node_id", "str?")
        object.__setattr__(
            self,
            "evidence",
            _as_record_tuple(self.evidence, EvidenceReference, "evidence"),
        )
        metadata = {} if self.metadata is None else self.metadata
        object.__setattr__(self, "metadata", _freeze(metadata))

    def to_dict(self):
        return {
            "relationship_id": self.relationship_id,
            "relationship": self.relationship,
            "reason": self.reason,
            "source_node_id": self.source_node_id,
            "evidence": [item.to_dict() for item in self.evidence],
            "metadata": _plain(self.metadata),
        }


@dataclass(frozen=True)
class ExternalDependency:
    """A dependency the resolver classified as outside the repository.

    ``is_stdlib`` is true only when the binding evidence is
    ``stdlib_module_names``. An external record without that evidence stays
    false.
    """

    dependency_id: str
    name: str | None
    imported_symbol: str | None
    alias: str | None
    source_file: str | None
    line: int | None
    is_stdlib: bool
    evidence: object = ()
    metadata: object = None

    def __post_init__(self):
        _check_scalar(self.dependency_id, "dependency_id", "str")
        _check_scalar(self.name, "name", "str?")
        _check_scalar(self.imported_symbol, "imported_symbol", "str?")
        _check_scalar(self.alias, "alias", "str?")
        _check_scalar(self.source_file, "source_file", "str?")
        _check_scalar(self.line, "line", "int?")
        _check_scalar(self.is_stdlib, "is_stdlib", "bool")
        object.__setattr__(
            self,
            "evidence",
            _as_record_tuple(self.evidence, EvidenceReference, "evidence"),
        )
        metadata = {} if self.metadata is None else self.metadata
        object.__setattr__(self, "metadata", _freeze(metadata))

    def to_dict(self):
        return {
            "dependency_id": self.dependency_id,
            "name": self.name,
            "imported_symbol": self.imported_symbol,
            "alias": self.alias,
            "source_file": self.source_file,
            "line": self.line,
            "is_stdlib": self.is_stdlib,
            "evidence": [item.to_dict() for item in self.evidence],
            "metadata": _plain(self.metadata),
        }


@dataclass(frozen=True)
class GraphWarning:
    """A construction warning. The graph is not repaired to hide it.

    ``severity`` is ``error`` when a supplied record or required ownership
    was dropped, and ``warning`` when an optional stage is absent.
    ``provenance`` identifies the index and encounter index. It does not
    use a Python object id.
    """

    warning_id: str
    code: str
    severity: str
    message: str
    provenance: object = None
    context: object = None

    def __post_init__(self):
        _check_scalar(self.warning_id, "warning_id", "str")
        _check_scalar(self.code, "code", "str")
        _check_scalar(self.severity, "severity", "str")
        _check_scalar(self.message, "message", "str")
        provenance = {} if self.provenance is None else self.provenance
        context = {} if self.context is None else self.context
        object.__setattr__(self, "provenance", _freeze(provenance))
        object.__setattr__(self, "context", _freeze(context))

    def to_dict(self):
        return {
            "warning_id": self.warning_id,
            "code": self.code,
            "severity": self.severity,
            "message": self.message,
            "provenance": _plain(self.provenance),
            "context": _plain(self.context),
        }


@dataclass(frozen=True)
class GraphMetadata:
    """Completeness flags and which optional indexes were supplied.

    ``analysis_complete`` describes graph construction. ``repository_complete``
    and ``truncated`` are copied from repository ingestion when those
    attributes exist. Builtin calls are kept here so they stay traceable
    without becoming dependency edges.
    """

    repository_root: str
    validation_mode: str
    analysis_complete: bool
    repository_complete: bool
    truncated: bool
    indexes: object
    builtin_calls: object = ()
    schema_version: int = _GRAPH_SCHEMA_VERSION
    builder_version: str = _GRAPH_BUILDER_VERSION

    def __post_init__(self):
        _check_scalar(self.repository_root, "repository_root", "str")
        _check_scalar(self.validation_mode, "validation_mode", "str")
        _check_scalar(self.analysis_complete, "analysis_complete", "bool")
        _check_scalar(self.repository_complete, "repository_complete", "bool")
        _check_scalar(self.truncated, "truncated", "bool")
        _check_scalar(self.schema_version, "schema_version", "int")
        _check_scalar(self.builder_version, "builder_version", "str")
        object.__setattr__(self, "indexes", _freeze(self.indexes))
        object.__setattr__(
            self,
            "builtin_calls",
            _as_record_tuple(
                self.builtin_calls,
                EvidenceReference,
                "builtin_calls",
            ),
        )

    def to_dict(self):
        """Return the stable serialized identity of this metadata.

        The absolute repository root is omitted. Node and edge paths are
        already repository-relative, so a machine-specific root is not
        part of the serialized graph.
        """
        return {
            "schema_version": self.schema_version,
            "builder_version": self.builder_version,
            "validation_mode": self.validation_mode,
            "analysis_complete": self.analysis_complete,
            "repository_complete": self.repository_complete,
            "truncated": self.truncated,
            "indexes": _plain(self.indexes),
            "builtin_calls": [item.to_dict() for item in self.builtin_calls],
        }


@dataclass(frozen=True)
class GraphStatistics:
    """Counts derived from the collections stored on the graph."""

    node_count: int
    edge_count: int
    nodes_by_type: object
    edges_by_relationship: object
    ambiguous_count: int
    unresolved_count: int
    external_count: int
    warning_count: int
    stdlib_external_count: int
    builtin_call_count: int

    def __post_init__(self):
        _check_scalar(self.node_count, "node_count", "int")
        _check_scalar(self.edge_count, "edge_count", "int")
        _check_scalar(self.ambiguous_count, "ambiguous_count", "int")
        _check_scalar(self.unresolved_count, "unresolved_count", "int")
        _check_scalar(self.external_count, "external_count", "int")
        _check_scalar(self.warning_count, "warning_count", "int")
        _check_scalar(self.stdlib_external_count, "stdlib_external_count", "int")
        _check_scalar(self.builtin_call_count, "builtin_call_count", "int")
        object.__setattr__(self, "nodes_by_type", _freeze(self.nodes_by_type))
        object.__setattr__(
            self,
            "edges_by_relationship",
            _freeze(self.edges_by_relationship),
        )

    def to_dict(self):
        return {
            "node_count": self.node_count,
            "edge_count": self.edge_count,
            "nodes_by_type": _plain(self.nodes_by_type),
            "edges_by_relationship": _plain(self.edges_by_relationship),
            "ambiguous_count": self.ambiguous_count,
            "unresolved_count": self.unresolved_count,
            "external_count": self.external_count,
            "warning_count": self.warning_count,
            "stdlib_external_count": self.stdlib_external_count,
            "builtin_call_count": self.builtin_call_count,
        }


@dataclass(frozen=True)
class GraphValidationProblem:
    """One integrity problem. ``validate`` does not repair it."""

    code: str
    message: str

    def __post_init__(self):
        _check_scalar(self.code, "code", "str")
        _check_scalar(self.message, "message", "str")

    def to_dict(self):
        return {"code": self.code, "message": self.message}


_GRAPH_RECORDS = (
    EvidenceReference,
    GraphNode,
    GraphEdge,
    RelationshipCandidate,
    AmbiguousRelationship,
    UnresolvedRelationship,
    ExternalDependency,
    GraphWarning,
    GraphMetadata,
    GraphStatistics,
    GraphValidationProblem,
)


class RepositoryGraph:
    """Immutable repository graph and its adjacency indexes.

    ``incoming`` and ``outgoing`` hold the same edge objects stored in
    ``edges``. ``nodes_by_id`` and ``edges_by_id`` are mapping proxies used
    by the lookups. The first record wins when an id is duplicated.
    Lookups that name a missing id return ``None`` for a single record and
    ``()`` for a collection. Public attributes cannot be reassigned after
    initialization.
    """

    __slots__ = (
        "nodes",
        "edges",
        "incoming",
        "outgoing",
        "ambiguous",
        "unresolved",
        "external",
        "warnings",
        "metadata",
        "statistics",
        "nodes_by_id",
        "edges_by_id",
        "_sealed",
    )

    def __setattr__(self, name, value):
        if getattr(self, "_sealed", False):
            raise AttributeError(f"cannot reassign {name}")
        object.__setattr__(self, name, value)

    def __init__(
        self,
        nodes,
        edges,
        incoming,
        outgoing,
        ambiguous,
        unresolved,
        external,
        warnings,
        metadata,
        statistics,
    ):
        self.nodes = _as_record_tuple(nodes, GraphNode, "nodes")
        self.edges = _as_record_tuple(edges, GraphEdge, "edges")
        self.incoming = _edge_index(incoming, "incoming")
        self.outgoing = _edge_index(outgoing, "outgoing")
        self.ambiguous = _as_record_tuple(
            ambiguous,
            AmbiguousRelationship,
            "ambiguous",
        )
        self.unresolved = _as_record_tuple(
            unresolved,
            UnresolvedRelationship,
            "unresolved",
        )
        self.external = _as_record_tuple(
            external,
            ExternalDependency,
            "external",
        )
        self.warnings = _as_record_tuple(warnings, GraphWarning, "warnings")
        if type(metadata) is not GraphMetadata:
            raise TypeError("metadata must be a GraphMetadata")
        if type(statistics) is not GraphStatistics:
            raise TypeError("statistics must be a GraphStatistics")
        self.metadata = metadata
        self.statistics = statistics
        nodes_by_id = {}
        for node in self.nodes:
            if node.node_id not in nodes_by_id:
                nodes_by_id[node.node_id] = node
        edges_by_id = {}
        for edge in self.edges:
            if edge.edge_id not in edges_by_id:
                edges_by_id[edge.edge_id] = edge
        self.nodes_by_id = MappingProxyType(nodes_by_id)
        self.edges_by_id = MappingProxyType(edges_by_id)
        self._sealed = True

    def get_node(self, node_id):
        """Return the node for ``node_id``, or ``None``."""
        return self.nodes_by_id.get(node_id)

    def get_edge(self, edge_id):
        """Return the edge for ``edge_id``, or ``None``."""
        return self.edges_by_id.get(edge_id)

    def get_outgoing(self, node_id):
        """Return outgoing edges in graph order, or ``()``."""
        return self.outgoing.get(node_id, ())

    def get_incoming(self, node_id):
        """Return incoming edges in graph order, or ``()``."""
        return self.incoming.get(node_id, ())

    def validate(self):
        """Return integrity problems in a fixed check order.

        The graph is left unchanged. Empty means the stored collections
        agree with each other.
        """
        problems = []
        node_ids = [node.node_id for node in self.nodes]
        node_id_set = set(node_ids)
        for edge in self.edges:
            if edge.source_node_id not in node_id_set or edge.target_node_id not in node_id_set:
                problems.append(GraphValidationProblem(
                    "missing_edge_endpoint",
                    f"edge {edge.edge_id} references a node that is not in the graph",
                ))

        seen_nodes = set()
        for node_id in node_ids:
            if node_id in seen_nodes:
                problems.append(GraphValidationProblem(
                    "duplicate_node_id",
                    f"node id {node_id} is used more than once",
                ))
            seen_nodes.add(node_id)

        seen_edges = set()
        for edge in self.edges:
            if edge.edge_id in seen_edges:
                problems.append(GraphValidationProblem(
                    "duplicate_edge_id",
                    f"edge id {edge.edge_id} is used more than once",
                ))
            seen_edges.add(edge.edge_id)

        seen_logical = set()
        for edge in self.edges:
            logical = (edge.source_node_id, edge.relationship, edge.target_node_id)
            if logical in seen_logical:
                problems.append(GraphValidationProblem(
                    "duplicate_logical_edge",
                    f"logical edge {logical[1]} from {logical[0]} to {logical[2]} is repeated",
                ))
            seen_logical.add(logical)

        canonical_in = {}
        canonical_out = {}
        by_edge_id = {}
        for edge in self.edges:
            canonical_out.setdefault(edge.source_node_id, []).append(edge)
            canonical_in.setdefault(edge.target_node_id, []).append(edge)
            if edge.edge_id not in by_edge_id:
                by_edge_id[edge.edge_id] = edge

        problems.extend(_index_problems(
            "incoming",
            self.incoming,
            canonical_in,
            by_edge_id,
        ))
        problems.extend(_index_problems(
            "outgoing",
            self.outgoing,
            canonical_out,
            by_edge_id,
        ))

        for item in self.ambiguous:
            identities = []
            malformed = False
            for index, candidate in enumerate(item.candidates):
                if _candidate_locator_problem(candidate.locator) is not None:
                    malformed = True
                    problems.append(GraphValidationProblem(
                        "candidate_locator",
                        f"{item.relationship_id} candidate {index} has a malformed locator",
                    ))
                    continue
                identities.append(_candidate_identity(candidate))
            if malformed:
                continue
            if len(set(identities)) < 2 and not _ambiguous_group_is_distinct(
                self.ambiguous,
                item,
            ):
                problems.append(GraphValidationProblem(
                    "ambiguous_candidates",
                    f"{item.relationship_id} has fewer than two distinct candidates",
                ))

        for evidence in _iter_evidence(self):
            problems.extend(_evidence_problems(evidence))

        expected = _statistics_from_graph(self)
        if self.statistics.to_dict() != expected.to_dict():
            problems.append(GraphValidationProblem(
                "statistics_mismatch",
                "statistics do not match the stored graph collections",
            ))
        return tuple(problems)

    def to_dict(self):
        """Return a JSON-compatible copy of the graph."""
        return {
            "nodes": [node.to_dict() for node in self.nodes],
            "edges": [edge.to_dict() for edge in self.edges],
            "incoming": {
                key: [edge.to_dict() for edge in edges]
                for key, edges in self.incoming.items()
            },
            "outgoing": {
                key: [edge.to_dict() for edge in edges]
                for key, edges in self.outgoing.items()
            },
            "ambiguous": [item.to_dict() for item in self.ambiguous],
            "unresolved": [item.to_dict() for item in self.unresolved],
            "external": [item.to_dict() for item in self.external],
            "warnings": [item.to_dict() for item in self.warnings],
            "metadata": self.metadata.to_dict(),
            "statistics": self.statistics.to_dict(),
        }


_MODULE_CANDIDATE_TYPES = frozenset({"module", "package", "namespace"})
_SYMBOL_CANDIDATE_TYPES = frozenset({"function", "class", "method", "symbol"})


def _ambiguous_evidence_key(item):
    """Return the binding occurrence used to group split import records.

    The key is the first evidence item's source, record kind, and
    occurrence. A record with no evidence does not join a group.
    """
    if not item.evidence:
        return None
    evidence = item.evidence[0]
    return (evidence.source, evidence.record_kind, evidence.occurrence)


def _evidence_identity(evidence):
    """Return a hashable identity for one evidence reference."""
    locator = evidence.locator
    if not isinstance(locator, Mapping):
        return None
    return (
        evidence.source,
        evidence.record_kind,
        evidence.occurrence,
        evidence.line,
        tuple(sorted(locator.items())),
    )


def _candidates_match_kind(candidates, kinds):
    """True when every candidate has one of ``kinds`` and the list is non-empty."""
    return bool(candidates) and all(
        candidate.candidate_type in kinds for candidate in candidates
    )


def _ambiguous_group_is_distinct(items, item):
    """True only for one valid split-import pair.

    A record with fewer than two distinct candidates is acceptable only
    when exactly two records share its binding occurrence: one
    ``IMPORTS`` record whose candidates are modules, and one ``BINDS``
    record whose candidates are symbols. Both must name the same
    non-null importer, carry the same evidence identity, and use
    distinct candidate identities. Every other one-candidate record
    stays invalid.
    """
    key = _ambiguous_evidence_key(item)
    if key is None or item.source_node_id is None:
        return False
    group = [other for other in items if _ambiguous_evidence_key(other) == key]
    if len(group) != 2:
        return False
    first, second = group
    if first.source_node_id is None or first.source_node_id != second.source_node_id:
        return False
    if len(first.evidence) != 1 or len(second.evidence) != 1:
        return False
    first_evidence = _evidence_identity(first.evidence[0])
    second_evidence = _evidence_identity(second.evidence[0])
    if first_evidence is None or first_evidence != second_evidence:
        return False
    roles = {record.relationship: record for record in group}
    if set(roles) != {"IMPORTS", "BINDS"}:
        return False
    if not _candidates_match_kind(roles["IMPORTS"].candidates, _MODULE_CANDIDATE_TYPES):
        return False
    if not _candidates_match_kind(roles["BINDS"].candidates, _SYMBOL_CANDIDATE_TYPES):
        return False
    identities = []
    for record in group:
        for candidate in record.candidates:
            identity = _candidate_identity(candidate)
            if identity is None:
                return False
            identities.append(identity)
    return len(identities) >= 2 and len(set(identities)) == len(identities)


def _candidate_identity(candidate):
    """Return a hashable identity, or ``None`` when the locator is malformed.

    Keys are sorted so the identity does not depend on mapping order.
    Values stay JSON scalars, which can be placed in a set.
    """
    if _candidate_locator_problem(candidate.locator) is not None:
        return None
    locator = tuple(sorted(candidate.locator.items()))
    return (candidate.node_id, candidate.candidate_type, locator)


def _index_problems(name, stored, expected, by_edge_id):
    """Compare one adjacency index with the edges it should contain."""
    problems = []
    mismatch_code = "incoming_mismatch" if name == "incoming" else "outgoing_mismatch"
    if list(stored) != list(expected):
        problems.append(GraphValidationProblem(
            mismatch_code,
            f"{name} keys do not match the edges stored on the graph",
        ))
        return problems
    for key, expected_edges in expected.items():
        actual = stored.get(key, ())
        if [edge.edge_id for edge in actual] != [edge.edge_id for edge in expected_edges]:
            problems.append(GraphValidationProblem(
                mismatch_code,
                f"{name} edges for {key} do not match the graph edge order",
            ))
            continue
        for edge in actual:
            canonical = by_edge_id.get(edge.edge_id)
            if canonical is None or edge is not canonical:
                problems.append(GraphValidationProblem(
                    "index_identity",
                    f"{name} for {key} does not reference the stored edge {edge.edge_id}",
                ))
    return problems


def _iter_evidence(graph):
    for edge in graph.edges:
        yield from edge.evidence
    for item in graph.ambiguous:
        yield from item.evidence
    for item in graph.unresolved:
        yield from item.evidence
    for item in graph.external:
        yield from item.evidence
    builtin_calls = getattr(graph.metadata, "builtin_calls", ())
    yield from builtin_calls


def _evidence_value_ok(value):
    if value is None or isinstance(value, str) or isinstance(value, bool):
        return True
    if isinstance(value, int):
        return True
    if isinstance(value, Mapping):
        return all(
            isinstance(key, str) and _evidence_value_ok(item)
            for key, item in value.items()
        )
    if isinstance(value, (tuple, frozenset)):
        return all(_evidence_value_ok(item) for item in value)
    return False


def _evidence_problems(evidence):
    if not isinstance(evidence, EvidenceReference):
        return [GraphValidationProblem(
            "evidence_schema",
            "evidence is not an EvidenceReference",
        )]
    problems = []
    if evidence.source not in _EVIDENCE_SOURCES:
        problems.append(GraphValidationProblem(
            "evidence_schema",
            f"evidence source {evidence.source!r} is not a known index",
        ))
    if evidence.record_kind not in _EVIDENCE_KINDS:
        problems.append(GraphValidationProblem(
            "evidence_schema",
            f"evidence record kind {evidence.record_kind!r} is not a known kind",
        ))
    if not _is_int(evidence.occurrence) or evidence.occurrence < 0:
        problems.append(GraphValidationProblem(
            "evidence_schema",
            "evidence occurrence must be a non-negative integer",
        ))
    if not isinstance(evidence.locator, Mapping) or not _evidence_value_ok(evidence.locator):
        problems.append(GraphValidationProblem(
            "evidence_schema",
            "evidence locator must be a mapping of JSON scalars",
        ))
    if evidence.line is not None and (not _is_int(evidence.line) or evidence.line < 0):
        problems.append(GraphValidationProblem(
            "evidence_schema",
            "evidence line must be a non-negative integer or None",
        ))
    return problems


def _count_map(keys, values):
    counts = {key: 0 for key in keys}
    for value in values:
        counts[value] = counts.get(value, 0) + 1
    return counts


def _statistics_from_graph(graph):
    nodes_by_type = _count_map(
        _GRAPH_NODE_TYPES,
        [node.node_type for node in graph.nodes],
    )
    edges_by_relationship = _count_map(
        _GRAPH_RELATIONSHIPS,
        [edge.relationship for edge in graph.edges],
    )
    builtin_calls = getattr(graph.metadata, "builtin_calls", ())
    return GraphStatistics(
        node_count=len(graph.nodes),
        edge_count=len(graph.edges),
        nodes_by_type=nodes_by_type,
        edges_by_relationship=edges_by_relationship,
        ambiguous_count=len(graph.ambiguous),
        unresolved_count=len(graph.unresolved),
        external_count=len(graph.external),
        warning_count=len(graph.warnings),
        stdlib_external_count=sum(1 for item in graph.external if item.is_stdlib),
        builtin_call_count=len(tuple(builtin_calls)),
    )


def _graph_relative_path(root, file_path):
    """Return repository-relative POSIX text, or ``None`` when it is outside.

    Absolute paths use the existing containment helper. Relative paths are
    accepted only when they do not escape the root. Casing is preserved.
    """
    if not isinstance(file_path, str) or file_path.strip() == "":
        return None
    root_norm = _calculation_path(root)
    file_norm = _calculation_path(file_path)
    if file_norm is not None:
        if root_norm is None:
            return None
        relative = _relative_inside_root(root_norm, file_norm)
        if relative is None:
            return None
        return relative.replace("\\", "/")
    if os.path.isabs(file_path):
        return None
    text = file_path.replace("\\", "/")
    parts = text.split("/")
    if not parts or any(part in ("", ".", "..") for part in parts):
        return None
    return "/".join(parts)


def _path_key(relative):
    """Identity key for a repository-relative path. Stored text is unchanged."""
    return os.path.normcase(relative)


def _fingerprint_path(root, original, relative):
    calculated = _calculation_path(original) if isinstance(original, str) else None
    if calculated is not None:
        return calculated
    root_norm = _calculation_path(root)
    if root_norm is None:
        return None
    return os.path.normpath(os.path.join(root_norm, *relative.split("/")))


def _file_content_metadata(absolute_path):
    """Return sha256, size, and modified_at for one verified regular file.

    The pre-open ``lstat`` identity is compared with ``fstat`` of the opened
    descriptor. A second ``fstat`` after the read must still name that file
    and report the same size and timestamp. Symlinks are not opened. A
    missing file, an identity that cannot be checked, or a change during
    the read yields null fields. No SHA-256 is returned unless those checks
    succeed. ``modified_at`` is ``st_mtime_ns`` from the verified descriptor.
    """
    unavailable = {"sha256": None, "size": None, "modified_at": None}
    if not isinstance(absolute_path, str):
        return unavailable
    try:
        info = os.lstat(absolute_path)
    except OSError:
        return unavailable
    if _is_symlink_or_junction(info) or not stat.S_ISREG(info.st_mode):
        return unavailable
    flags = os.O_RDONLY
    if hasattr(os, "O_BINARY"):
        flags |= os.O_BINARY
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    try:
        descriptor = os.open(absolute_path, flags)
    except OSError:
        return unavailable
    try:
        try:
            opened = os.fstat(descriptor)
        except OSError:
            return unavailable
        if not stat.S_ISREG(opened.st_mode):
            return unavailable
        if _identity_matches(info, opened) is not True:
            return unavailable
        hasher = hashlib.sha256()
        total = 0
        while True:
            try:
                chunk = os.read(descriptor, 1024 * 1024)
            except OSError:
                return unavailable
            if not chunk:
                break
            hasher.update(chunk)
            total += len(chunk)
        try:
            finished = os.fstat(descriptor)
        except OSError:
            return unavailable
        if not stat.S_ISREG(finished.st_mode):
            return unavailable
        if _identity_matches(opened, finished) is not True:
            return unavailable
        if finished.st_size != opened.st_size or finished.st_size != total:
            return unavailable
        opened_ns = getattr(opened, "st_mtime_ns", None)
        finished_ns = getattr(finished, "st_mtime_ns", None)
        if opened_ns != finished_ns:
            return unavailable
        modified_at = opened_ns if _is_int(opened_ns) else None
        return {
            "sha256": hasher.hexdigest(),
            "size": finished.st_size,
            "modified_at": modified_at,
        }
    finally:
        os.close(descriptor)


def _optional_text(record, key):
    if not isinstance(record, Mapping) or key not in record:
        return None, None
    value = record[key]
    if value is None or isinstance(value, str):
        return value, None
    return None, f"{key} must be a string or None"


def _optional_line(record, key):
    if not isinstance(record, Mapping) or key not in record or record[key] is None:
        return None, None
    value = record[key]
    if _is_int(value) and value >= 0:
        return value, None
    return None, f"{key} must be a non-negative integer or None"


def _reject(warnings, mode, code, message, context, fatal):
    if fatal and mode == "strict":
        raise GraphConstructionError(message)
    warnings.append((code, message, context))


def _index_records(index, attribute):
    if index is None:
        return None
    if not hasattr(index, attribute):
        return False
    records = getattr(index, attribute)
    if isinstance(records, (str, bytes)) or not hasattr(records, "__iter__"):
        return False
    return records


def _evidence(source, record_kind, occurrence, line, **locator):
    return EvidenceReference(
        source=source,
        record_kind=record_kind,
        occurrence=occurrence,
        locator=locator,
        line=line,
    )


def _allocate_id(used, natural_id):
    if natural_id not in used:
        used.add(natural_id)
        return natural_id
    number = 2
    while True:
        candidate = f"{natural_id}~{number}"
        if candidate not in used:
            used.add(candidate)
            return candidate
        number += 1


class _EdgeAccumulator:
    """Collect logical edges and append later evidence onto the first one."""

    def __init__(self):
        self._order = []
        self._pending = {}

    def add(self, source, relationship, target, evidence, metadata):
        key = (source, relationship, target)
        current = self._pending.get(key)
        if current is None:
            self._order.append(key)
            self._pending[key] = {
                "evidence": [evidence],
                "metadata": metadata,
            }
            return
        current["evidence"].append(evidence)

    def freeze(self):
        edges = []
        used = set()
        for source, relationship, target in self._order:
            pending = self._pending[(source, relationship, target)]
            natural = f"{relationship}::{source}=>{target}"
            edge_id = _allocate_id(used, natural)
            edges.append(GraphEdge(
                edge_id=edge_id,
                source_node_id=source,
                relationship=relationship,
                target_node_id=target,
                evidence=tuple(pending["evidence"]),
                metadata=pending["metadata"],
            ))
        return edges


def _parent_module_name(module_name):
    if not isinstance(module_name, str) or "." not in module_name:
        return None
    return module_name.rsplit(".", 1)[0]


def _package_directory(parent):
    """Return the directory of a package ``__init__.py``, or ``None``."""
    path = parent.get("file_path")
    if not isinstance(path, str):
        return None
    if path == "__init__.py":
        return ""
    suffix = "/__init__.py"
    if path.endswith(suffix):
        return path[: -len(suffix)]
    return None


def _parent_contains_child(parent, child):
    """True when a package directory or namespace is the child's parent.

    A regular module file is not a container. An ambiguous module name
    contributes an edge only for the parent whose path actually contains
    the child. A namespace has no file; the dotted name is the evidence.
    """
    classification = parent.get("classification")
    if classification == "namespace":
        return True
    if classification != "package":
        return False
    parent_dir = _package_directory(parent)
    if parent_dir is None:
        return False
    child_path = child.get("file_path")
    if child_path is None or parent_dir == "":
        return True
    return child_path == parent_dir or child_path.startswith(parent_dir + "/")


def _group_evidence(group, inferred_child=None):
    evidence = []
    for occurrence in group["occurrences"]:
        locator = {
            "file_path": group["file_path"],
            "module": group["module"],
            "kind": group["kind"],
            "status": group["status"],
        }
        if inferred_child is not None:
            locator["inferred_child"] = inferred_child
        evidence.append(_evidence(
            "module_index",
            "module",
            occurrence,
            None,
            **locator,
        ))
    return evidence


def _child_module_evidence(child):
    """Evidence for a containment edge, using real module-index rows only."""
    if child.get("file_path") is not None:
        return _group_evidence(child)
    evidence = []
    for source in child.get("source_records", ()):
        evidence.extend(_group_evidence(source, inferred_child=child["module"]))
    return evidence


def _resolved_call_relationship(target_kind):
    if target_kind == "method":
        return "CALLS_METHOD"
    return "CALLS"


def _unresolved_call_relationship(call_type, call_name):
    if call_type == "object_instance":
        return "CALLS_METHOD"
    if call_type in ("bare", "module_qualified"):
        return "CALLS"
    if call_type is None and isinstance(call_name, str) and "." in call_name:
        return "CALLS"
    return None


def _candidate_type(candidate):
    kind = candidate.get("kind")
    if isinstance(kind, str) and kind:
        return kind
    candidate_kind = candidate.get("candidate_kind")
    if isinstance(candidate_kind, str) and candidate_kind:
        return candidate_kind
    return "unknown"


def _candidate_locator(candidate, relative):
    return {
        "file_path": relative,
        "module": candidate.get("module") if isinstance(candidate.get("module"), str) else None,
        "name": candidate.get("name") if isinstance(candidate.get("name"), str) else None,
        "qualname": candidate.get("qualname") if isinstance(candidate.get("qualname"), str) else None,
        "kind": candidate.get("kind") if isinstance(candidate.get("kind"), str) else None,
        "start_line": candidate.get("start_line") if _is_int(candidate.get("start_line")) else None,
        "end_line": candidate.get("end_line") if _is_int(candidate.get("end_line")) else None,
    }


def _parse_result(record):
    if not isinstance(record, Mapping):
        return None, "analysis result must be a mapping"
    file_path = record.get("file_path")
    if not isinstance(file_path, str) or file_path.strip() == "":
        return None, "file_path must be a non-empty string"
    return {"file_path": file_path}, None


def _parse_symbol(record):
    if not isinstance(record, Mapping):
        return None, "symbol must be a mapping"
    name, name_error = _optional_text(record, "name")
    if name_error or not isinstance(name, str) or name == "":
        return None, "name must be a non-empty string"
    kind = record.get("kind")
    if kind not in ("function", "class", "method"):
        return None, "kind must be function, class, or method"
    qualname, qualname_error = _optional_text(record, "qualname")
    if qualname_error or not isinstance(qualname, str) or qualname == "":
        return None, "qualname must be a non-empty string"
    file_path = record.get("file_path")
    if not isinstance(file_path, str) or file_path.strip() == "":
        return None, "file_path must be a non-empty string"
    start_line, start_error = _optional_line(record, "start_line")
    if start_error or start_line is None:
        return None, "start_line must be a non-negative integer"
    end_line, end_error = _optional_line(record, "end_line")
    if end_error or end_line is None:
        return None, "end_line must be a non-negative integer"
    if "parameters" in record and record["parameters"] is not None:
        parameters = record["parameters"]
        if not isinstance(parameters, (list, tuple)) or not all(isinstance(item, str) for item in parameters):
            return None, "parameters must be a sequence of strings"
        parameter_value = tuple(parameters)
    else:
        parameter_value = None
    if "is_async" in record and record["is_async"] is not None:
        if not isinstance(record["is_async"], bool):
            return None, "is_async must be a boolean"
        is_async = record["is_async"]
    else:
        is_async = None
    return {
        "name": name,
        "kind": kind,
        "qualname": qualname,
        "file_path": file_path,
        "start_line": start_line,
        "end_line": end_line,
        "parameters": parameter_value,
        "is_async": is_async,
    }, None


def _parse_module(record):
    if not isinstance(record, Mapping):
        return None, "module record must be a mapping"
    status = record.get("status")
    if status not in _MODULE_STATUSES:
        return None, "status must be unique, ambiguous, unscoped, or unimportable"
    file_path = record.get("file_path")
    if not isinstance(file_path, str) or file_path.strip() == "":
        return None, "file_path must be a non-empty string"
    module_name = record.get("module")
    if status in ("unique", "ambiguous"):
        if not isinstance(module_name, str) or module_name == "":
            return None, "module must be a non-empty string"
        kind = record.get("kind")
        if kind not in ("module", "package"):
            return None, "kind must be module or package"
    else:
        if module_name is not None and not isinstance(module_name, str):
            return None, "module must be a string or None"
        kind = record.get("kind")
        if kind is not None and not isinstance(kind, str):
            return None, "kind must be a string or None"
    package = record.get("package")
    if package is not None and not isinstance(package, str):
        return None, "package must be a string or None"
    reason = record.get("reason")
    if reason is not None and not isinstance(reason, str):
        return None, "reason must be a string or None"
    return {
        "file_path": file_path,
        "module": module_name,
        "package": package,
        "kind": kind,
        "status": status,
        "reason": reason,
    }, None


def _parse_candidate_list(record, minimum):
    candidates = record.get("candidates")
    if not isinstance(candidates, (list, tuple)):
        return None, "candidates must be a sequence"
    parsed = []
    for candidate in candidates:
        if not isinstance(candidate, Mapping):
            return None, "candidate must be a mapping"
        parsed.append(candidate)
    if len(parsed) < minimum:
        return None, f"candidates must contain at least {minimum} items"
    return parsed, None


def _parse_binding(record):
    if not isinstance(record, Mapping):
        return None, "binding must be a mapping"
    status = record.get("status")
    if status not in _BINDING_STATUSES:
        return None, "status is missing or unknown"
    importer_file, importer_error = _optional_text(record, "importer_file")
    if importer_error:
        return None, importer_error
    if importer_file is not None and importer_file.strip() == "":
        return None, "importer_file must be a non-empty string or None"
    lineno, line_error = _optional_line(record, "lineno")
    if line_error:
        return None, line_error
    minimum = 1 if status == "resolved" else 2 if status == "ambiguous" else 0
    candidates, candidate_error = _parse_candidate_list(record, minimum)
    if candidate_error and (status in ("resolved", "ambiguous") or "candidates" in record):
        if status in ("resolved", "ambiguous") or not isinstance(record.get("candidates", ()), (list, tuple)):
            return None, candidate_error
    if candidates is None:
        candidates = []
    text_fields = {}
    for key in (
        "import_type",
        "statement_module",
        "statement_symbol",
        "statement_alias",
        "binding_kind",
        "reason",
        "evidence",
        "imported_module",
        "bound_module",
        "imported_file",
        "local_name",
    ):
        value, error = _optional_text(record, key)
        if error:
            return None, error
        text_fields[key] = value
    level, level_error = _optional_line(record, "level")
    if level_error:
        return None, level_error
    return {
        "status": status,
        "importer_file": importer_file,
        "lineno": lineno,
        "level": level,
        "candidates": candidates,
        **text_fields,
    }, None


def _parse_call(record):
    if not isinstance(record, Mapping):
        return None, "call record must be a mapping"
    status = record.get("status")
    if status not in _CALL_STATUSES:
        return None, "status is missing or unknown"
    caller_file, file_error = _optional_text(record, "caller_file")
    if file_error or not isinstance(caller_file, str) or caller_file.strip() == "":
        return None, "caller_file must be a non-empty string"
    caller_qualname, qualname_error = _optional_text(record, "caller_qualname")
    if qualname_error or not isinstance(caller_qualname, str) or caller_qualname == "":
        return None, "caller_qualname must be a non-empty string"
    caller_kind = record.get("caller_kind")
    if caller_kind not in ("function", "method", "class"):
        return None, "caller_kind must be function, method, or class"
    call_name, name_error = _optional_text(record, "call_name")
    if name_error or not isinstance(call_name, str):
        return None, "call_name must be a string"
    call_expression, expression_error = _optional_text(record, "call_expression")
    if expression_error:
        return None, expression_error
    call_line, call_line_error = _optional_line(record, "call_line")
    if call_line_error:
        return None, call_line_error
    call_column, call_column_error = _optional_line(record, "call_column")
    if call_column_error:
        return None, call_column_error
    call_type, type_error = _optional_text(record, "call_type")
    if type_error:
        return None, type_error
    reason, reason_error = _optional_text(record, "reason")
    if reason_error:
        return None, reason_error
    binding_kind, binding_error = _optional_text(record, "binding_kind")
    if binding_error:
        return None, binding_error
    caller_start_line, start_error = _optional_line(record, "caller_start_line")
    if start_error:
        return None, start_error
    caller_end_line, end_error = _optional_line(record, "caller_end_line")
    if end_error:
        return None, end_error
    minimum = 1 if status == "resolved" else 2 if status == "ambiguous" else 0
    if status in ("resolved", "ambiguous") or "candidates" in record:
        candidates, candidate_error = _parse_candidate_list(record, minimum)
        if candidate_error:
            return None, candidate_error
    else:
        candidates = []
    return {
        "status": status,
        "caller_file": caller_file,
        "caller_qualname": caller_qualname,
        "caller_kind": caller_kind,
        "call_name": call_name,
        "call_expression": call_expression,
        "call_line": call_line,
        "call_column": call_column,
        "call_type": call_type,
        "reason": reason,
        "binding_kind": binding_kind,
        "caller_start_line": caller_start_line,
        "caller_end_line": caller_end_line,
        "candidates": candidates,
    }, None


def _symbol_metadata(parsed):
    metadata = {}
    if parsed["is_async"] is not None:
        metadata["is_async"] = parsed["is_async"]
    if parsed["parameters"] is not None:
        metadata["parameters"] = parsed["parameters"]
    return metadata


def _find_symbols(symbols_by_location, relative, kind, qualname, start_line, end_line):
    key = (_path_key(relative), kind, qualname, start_line, end_line)
    return tuple(symbols_by_location.get(key, ()))


def _find_callers(symbols_by_caller, relative, kind, qualname, start_line, end_line):
    """Return caller nodes for one file, kind, qualified name, and source span.

    The span distinguishes duplicate definitions. A record without a span
    matches only when the qualified name is already unique. Several matches
    are returned only when each one has that same span.
    """
    key = (_path_key(relative), kind, qualname)
    matches = tuple(symbols_by_caller.get(key, ()))
    if _is_int(start_line) and _is_int(end_line):
        return tuple(
            node for node in matches
            if node["start_line"] == start_line and node["end_line"] == end_line
        )
    if len(matches) == 1:
        return matches
    return ()


def _module_nodes_named(modules_by_name, module_name):
    return tuple(modules_by_name.get(module_name, ()))


def _modules_for_file(modules_by_file, relative):
    return tuple(modules_by_file.get(_path_key(relative), ()))


def _binding_evidence(parsed, occurrence, relative):
    return _evidence(
        "import_binding_index",
        "binding",
        occurrence,
        parsed["lineno"],
        importer_file=relative,
        import_type=parsed["import_type"],
        statement_module=parsed["statement_module"],
        statement_symbol=parsed["statement_symbol"],
        statement_alias=parsed["statement_alias"],
        status=parsed["status"],
        reason=parsed["reason"],
        binding_kind=parsed["binding_kind"],
    )


def _call_evidence(parsed, occurrence, relative):
    return _evidence(
        "call_resolution_index",
        "call",
        occurrence,
        parsed["call_line"],
        caller_file=relative,
        caller_qualname=parsed["caller_qualname"],
        caller_kind=parsed["caller_kind"],
        call_name=parsed["call_name"],
        call_expression=parsed["call_expression"],
        call_type=parsed["call_type"],
        call_column=parsed["call_column"],
        status=parsed["status"],
        reason=parsed["reason"],
        binding_kind=parsed["binding_kind"],
    )


def _relationship_candidates(candidates, root, nodes_by_symbol, modules_by_name):
    built = []
    for candidate in candidates:
        original = candidate.get("file_path")
        relative = _graph_relative_path(root, original) if isinstance(original, str) else None
        locator = _candidate_locator(candidate, relative)
        candidate_type = _candidate_type(candidate)
        node_id = None
        if candidate.get("candidate_kind") == "symbol" or candidate.get("kind") in ("function", "class", "method"):
            if relative is not None and _is_int(candidate.get("start_line")) and _is_int(candidate.get("end_line")):
                matches = _find_symbols(
                    nodes_by_symbol,
                    relative,
                    candidate.get("kind"),
                    candidate.get("qualname"),
                    candidate.get("start_line"),
                    candidate.get("end_line"),
                )
                if len(matches) == 1:
                    node_id = matches[0]["node_id"]
        else:
            module_name = candidate.get("module") if isinstance(candidate.get("module"), str) else None
            named = _module_nodes_named(modules_by_name, module_name) if module_name else ()
            if relative is None:
                namespaces = [
                    node for node in named
                    if node.get("classification") == "namespace"
                ]
                if len(namespaces) == 1:
                    node_id = namespaces[0]["node_id"]
            else:
                matches = [
                    node for node in named
                    if node["file_path"] is not None and _path_key(node["file_path"]) == _path_key(relative)
                ]
                if len(matches) == 1:
                    node_id = matches[0]["node_id"]
                elif len(named) == 1 and named[0]["file_path"] is None:
                    node_id = named[0]["node_id"]
        built.append(RelationshipCandidate(
            node_id=node_id,
            candidate_type=candidate_type,
            locator=locator,
        ))
    return tuple(built)


def _warning_provenance(code, context):
    """Build index provenance from the warning context.

    ``index`` is an encounter index for a record and a stage name for a
    missing optional index. The returned mapping contains only those facts.
    """
    record_kind = context.get("record_kind")
    if not isinstance(record_kind, str):
        record_kind = None
    occurrence = context.get("index")
    if code == "missing_index" and isinstance(occurrence, str):
        return {
            "source": occurrence,
            "record_kind": None,
            "occurrence": None,
        }
    if isinstance(occurrence, bool) or not isinstance(occurrence, int):
        occurrence = None
    return {
        "source": _WARNING_SOURCE.get(record_kind),
        "record_kind": record_kind,
        "occurrence": occurrence,
    }


def _finish_warnings(warnings):
    counts = {}
    finished = []
    for code, message, context in warnings:
        counts[code] = counts.get(code, 0) + 1
        finished.append(GraphWarning(
            warning_id=f"warning:{code}:{counts[code]}",
            code=code,
            severity=_WARNING_SEVERITY.get(code, "warning"),
            message=message,
            provenance=_warning_provenance(code, context),
            context=context,
        ))
    return tuple(finished)


def _adjacency(edges):
    incoming = {}
    outgoing = {}
    for edge in edges:
        outgoing.setdefault(edge.source_node_id, []).append(edge)
        incoming.setdefault(edge.target_node_id, []).append(edge)
    return incoming, outgoing


def build_repository_graph(
    results,
    symbol_index=None,
    module_index=None,
    import_binding_index=None,
    call_resolution_index=None,
    *,
    repository_root,
    validation_mode="best_effort",
):
    """Build an immutable dependency graph from existing analysis indexes.

    ``repository_root`` is required. Optional indexes that are omitted produce
    warnings and leave ``analysis_complete`` false. They do not raise in
    strict mode. Confirmed internal relationships become edges. Ambiguous,
    unresolved, and external results stay in their own collections. This
    function does not resolve imports or calls again and does not walk edges.
    """
    if not isinstance(repository_root, str) or repository_root.strip() == "":
        raise GraphConstructionError("repository_root must be a non-empty string")
    if validation_mode not in ("best_effort", "strict"):
        raise GraphConstructionError(
            "validation_mode must be 'best_effort' or 'strict'"
        )
    if results is None or isinstance(results, (str, bytes)) or not hasattr(results, "__iter__"):
        raise GraphConstructionError("results must be a sequence of analysis records")

    repository_complete = True
    truncated = False
    if hasattr(results, "complete"):
        repository_complete = bool(results.complete)
    if hasattr(results, "truncated"):
        truncated = bool(results.truncated)
    result_list = list(results)

    warnings = []
    mode = validation_mode
    used_ids = set()
    file_nodes = []
    files_by_key = {}
    symbol_nodes = []
    symbols_by_location = {}
    symbols_by_caller = {}
    module_groups = []
    namespace_nodes = []
    modules_by_name = {}
    modules_by_file = {}
    builtin_calls = []
    ambiguous = []
    unresolved = []
    external = []
    edges = _EdgeAccumulator()

    def warn(code, message, fatal, **context):
        _reject(warnings, mode, code, message, context, fatal)

    def take_records(index, attribute, label):
        if index is None:
            warn(
                "missing_index",
                f"{label} was not supplied",
                False,
                index=label,
            )
            return []
        records = _index_records(index, attribute)
        if records is False:
            warn(
                "malformed_record",
                f"{label} has no {attribute} sequence",
                True,
                index=label,
            )
            return []
        return records

    parsed_results = []
    for index, record in enumerate(result_list):
        parsed, error = _parse_result(record)
        if error:
            warn(
                "malformed_record",
                f"results[{index}] is malformed: {error}",
                True,
                index=index,
                record_kind="file",
            )
            continue
        relative = _graph_relative_path(repository_root, parsed["file_path"])
        if relative is None:
            warn(
                "path_outside_root",
                f"results[{index}] is outside the repository root",
                True,
                index=index,
                record_kind="file",
            )
            continue
        parsed_results.append((index, parsed["file_path"], relative))

    for index, original, relative in parsed_results:
        key = _path_key(relative)
        existing = files_by_key.get(key)
        if existing is not None:
            existing["occurrences"].append(index)
            continue
        absolute = _fingerprint_path(repository_root, original, relative)
        metadata = _file_content_metadata(absolute)
        node = {
            "node_id": _allocate_id(used_ids, f"file:{relative}"),
            "node_type": "file",
            "name": relative.rsplit("/", 1)[-1],
            "file_path": relative,
            "module": None,
            "qualname": None,
            "start_line": None,
            "end_line": None,
            "metadata": metadata,
            "occurrences": [index],
            "path_key": key,
        }
        files_by_key[key] = node
        file_nodes.append(node)

    symbol_records = take_records(symbol_index, "symbols", "symbol_index")
    for index, record in enumerate(symbol_records):
        parsed, error = _parse_symbol(record)
        if error:
            warn(
                "malformed_record",
                f"symbol_index.symbols[{index}] is malformed: {error}",
                True,
                index=index,
                record_kind="symbol",
            )
            continue
        relative = _graph_relative_path(repository_root, parsed["file_path"])
        if relative is None:
            warn(
                "path_outside_root",
                f"symbol_index.symbols[{index}] is outside the repository root",
                True,
                index=index,
                record_kind="symbol",
            )
            continue
        natural = (
            f"{parsed['kind']}:{relative}:{parsed['qualname']}:"
            f"{parsed['start_line']}:{parsed['end_line']}"
        )
        node = {
            "node_id": _allocate_id(used_ids, natural),
            "node_type": parsed["kind"],
            "name": parsed["name"],
            "file_path": relative,
            "module": None,
            "qualname": parsed["qualname"],
            "start_line": parsed["start_line"],
            "end_line": parsed["end_line"],
            "metadata": _symbol_metadata(parsed),
            "occurrence": index,
            "path_key": _path_key(relative),
        }
        symbol_nodes.append(node)
        location = (
            node["path_key"],
            parsed["kind"],
            parsed["qualname"],
            parsed["start_line"],
            parsed["end_line"],
        )
        symbols_by_location.setdefault(location, []).append(node)
        caller = (node["path_key"], parsed["kind"], parsed["qualname"])
        symbols_by_caller.setdefault(caller, []).append(node)

    module_records = take_records(module_index, "modules", "module_index")
    groups_by_key = {}
    for index, record in enumerate(module_records):
        parsed, error = _parse_module(record)
        if error:
            warn(
                "malformed_record",
                f"module_index.modules[{index}] is malformed: {error}",
                True,
                index=index,
                record_kind="module",
            )
            continue
        if parsed["status"] not in ("unique", "ambiguous"):
            relative = _graph_relative_path(repository_root, parsed["file_path"])
            if parsed["status"] == "unscoped" or relative is None:
                warn(
                    "path_outside_root",
                    f"module_index.modules[{index}] is outside the repository root",
                    True,
                    index=index,
                    record_kind="module",
                )
            continue
        relative = _graph_relative_path(repository_root, parsed["file_path"])
        if relative is None:
            warn(
                "path_outside_root",
                f"module_index.modules[{index}] is outside the repository root",
                True,
                index=index,
                record_kind="module",
            )
            continue
        group_key = (parsed["module"], _path_key(relative))
        group = groups_by_key.get(group_key)
        if group is None:
            group = {
                "module": parsed["module"],
                "file_path": relative,
                "path_key": _path_key(relative),
                "kind": parsed["kind"],
                "status": parsed["status"],
                "package": parsed["package"],
                "reason": parsed["reason"],
                "occurrences": [index],
            }
            groups_by_key[group_key] = group
            module_groups.append(group)
            continue
        group["occurrences"].append(index)
        if group["status"] != parsed["status"]:
            group["status"] = parsed["status"]

    groups_by_module_name = {}
    for group in module_groups:
        groups_by_module_name.setdefault(group["module"], []).append(group)
    for module_name, groups in groups_by_module_name.items():
        if len(groups) > 1 and all(group["status"] == "unique" for group in groups):
            warn(
                "module_identity_conflict",
                f"module {module_name} has unique records on more than one path",
                False,
                module=module_name,
                record_kind="module",
            )
        for group in groups:
            if len(groups) == 1:
                natural = f"module:{module_name}"
            else:
                natural = f"module:{module_name}#{group['file_path']}"
            group["node_id"] = _allocate_id(used_ids, natural)
            group["classification"] = "package" if group["kind"] == "package" else "module"
            group["node_type"] = "module"

    concrete_names = set(groups_by_module_name)
    for group in module_groups:
        parts = group["module"].split(".")
        for length in range(1, len(parts)):
            prefix = ".".join(parts[:length])
            existing = next(
                (node for node in namespace_nodes if node["module"] == prefix),
                None,
            )
            if prefix in concrete_names:
                continue
            if existing is not None:
                if group not in existing["source_records"]:
                    existing["source_records"].append(group)
                continue
            node = {
                "node_id": _allocate_id(used_ids, f"module:{prefix}"),
                "node_type": "module",
                "name": prefix,
                "file_path": None,
                "module": prefix,
                "qualname": prefix,
                "start_line": None,
                "end_line": None,
                "metadata": {
                    "classification": "namespace",
                    "status": "inferred",
                    "package": prefix,
                    "reason": None,
                },
                "occurrences": [],
                "source_records": [group],
                "path_key": None,
                "classification": "namespace",
            }
            namespace_nodes.append(node)

    def register_module(node):
        modules_by_name.setdefault(node["module"], []).append(node)
        if node["file_path"] is not None:
            modules_by_file.setdefault(node["path_key"], []).append(node)

    for node in namespace_nodes:
        register_module(node)
    for group in module_groups:
        register_module(group)

    for symbol in symbol_nodes:
        owners = [
            node for node in _modules_for_file(modules_by_file, symbol["file_path"])
            if node.get("classification") != "namespace"
        ]
        names = []
        for owner in owners:
            if owner["module"] not in names:
                names.append(owner["module"])
        if len(names) == 1:
            symbol["module"] = names[0]

    for index, original, relative in parsed_results:
        file_node = files_by_key[_path_key(relative)]
        for module_node in _modules_for_file(modules_by_file, relative):
            if module_node.get("classification") == "namespace":
                continue
            edges.add(
                file_node["node_id"],
                "CONTAINS",
                module_node["node_id"],
                _evidence(
                    "analysis_results",
                    "file",
                    index,
                    None,
                    file_path=file_node["file_path"],
                ),
                {},
            )
    for module_node in module_groups:
        file_node = files_by_key.get(module_node["path_key"])
        if file_node is None:
            warn(
                "unmapped_target",
                f"module {module_node['module']} has no file node",
                False,
                module=module_node["module"],
                record_kind="module",
            )
            continue
        for occurrence in module_node["occurrences"]:
            edges.add(
                file_node["node_id"],
                "CONTAINS",
                module_node["node_id"],
                _evidence(
                    "module_index",
                    "module",
                    occurrence,
                    None,
                    file_path=module_node["file_path"],
                    module=module_node["module"],
                    kind=module_node["kind"],
                    status=module_node["status"],
                ),
                {},
            )

    module_like = namespace_nodes + module_groups
    for child in module_like:
        parent_name = _parent_module_name(child["module"])
        if parent_name is None:
            continue
        parents = _module_nodes_named(modules_by_name, parent_name)
        structural_parents = [
            parent for parent in parents
            if _parent_contains_child(parent, child)
        ]
        child_evidence = _child_module_evidence(child)
        if not child_evidence:
            continue
        if len(structural_parents) == 1:
            for evidence in child_evidence:
                edges.add(
                    structural_parents[0]["node_id"],
                    "CONTAINS_MODULE",
                    child["node_id"],
                    evidence,
                    {},
                )
            continue
        if len(structural_parents) > 1:
            ambiguous.append(AmbiguousRelationship(
                relationship_id=f"ambiguous:CONTAINS_MODULE:{child['node_id']}",
                relationship="CONTAINS_MODULE",
                source_node_id=None,
                candidates=tuple(
                    RelationshipCandidate(
                        node_id=parent["node_id"],
                        candidate_type=parent.get("classification") or "module",
                        locator={
                            "file_path": parent["file_path"],
                            "module": parent["module"],
                            "kind": parent.get("classification"),
                        },
                    )
                    for parent in structural_parents
                ),
                reason="ambiguous_module",
                evidence=tuple(child_evidence),
                metadata={"child_node_id": child["node_id"]},
            ))

    for symbol in symbol_nodes:
        owners = [
            node for node in _modules_for_file(modules_by_file, symbol["file_path"])
            if node.get("classification") != "namespace"
        ]
        if symbol["node_type"] not in ("function", "class"):
            continue
        relationship = "DEFINES" if symbol["node_type"] == "function" else "CONTAINS_CLASS"
        evidence = _evidence(
            "symbol_index",
            "symbol",
            symbol["occurrence"],
            symbol["start_line"],
            file_path=symbol["file_path"],
            name=symbol["name"],
            qualname=symbol["qualname"],
            kind=symbol["node_type"],
            start_line=symbol["start_line"],
            end_line=symbol["end_line"],
        )
        file_node = files_by_key.get(symbol["path_key"])
        if file_node is None:
            warn(
                "missing_ownership",
                f"symbol {symbol['qualname']} has no source file node",
                False,
                index=symbol["occurrence"],
                record_kind="symbol",
                qualname=symbol["qualname"],
            )
        else:
            edges.add(
                file_node["node_id"],
                "OWNS",
                symbol["node_id"],
                evidence,
                {},
            )
        if len(owners) == 1:
            edges.add(owners[0]["node_id"], relationship, symbol["node_id"], evidence, {})
            continue
        if len(owners) > 1:
            ambiguous.append(AmbiguousRelationship(
                relationship_id=f"ambiguous:{relationship}:{symbol['node_id']}",
                relationship=relationship,
                source_node_id=None,
                candidates=tuple(
                    RelationshipCandidate(
                        node_id=owner["node_id"],
                        candidate_type=owner.get("classification") or "module",
                        locator={
                            "file_path": owner["file_path"],
                            "module": owner["module"],
                            "kind": owner.get("classification"),
                        },
                    )
                    for owner in owners
                ),
                reason="ambiguous_module",
                evidence=(evidence,),
                metadata={"symbol_node_id": symbol["node_id"]},
            ))

    classes_by_file = {}
    for symbol in symbol_nodes:
        if symbol["node_type"] == "class":
            classes_by_file.setdefault(symbol["path_key"], []).append(symbol)
    for symbol in symbol_nodes:
        if symbol["node_type"] != "method":
            continue
        owners = []
        for owner in classes_by_file.get(symbol["path_key"], ()):
            expected = owner["qualname"] + "." + symbol["name"]
            if symbol["qualname"] == expected:
                owners.append(owner)
        selected, chosen = _select_method_owners(owners, symbol)
        evidence = _evidence(
            "symbol_index",
            "symbol",
            symbol["occurrence"],
            symbol["start_line"],
            file_path=symbol["file_path"],
            name=symbol["name"],
            qualname=symbol["qualname"],
            kind="method",
            start_line=symbol["start_line"],
            end_line=symbol["end_line"],
        )
        if selected == "one":
            edges.add(chosen["node_id"], "HAS_METHOD", symbol["node_id"], evidence, {})
            continue
        if selected == "many":
            ambiguous.append(AmbiguousRelationship(
                relationship_id=f"ambiguous:HAS_METHOD:{symbol['node_id']}",
                relationship="HAS_METHOD",
                source_node_id=None,
                candidates=tuple(
                    RelationshipCandidate(
                        node_id=owner["node_id"],
                        candidate_type="class",
                        locator={
                            "file_path": owner["file_path"],
                            "qualname": owner["qualname"],
                            "start_line": owner["start_line"],
                            "end_line": owner["end_line"],
                        },
                    )
                    for owner in chosen
                ),
                reason="ambiguous_class",
                evidence=(evidence,),
                metadata={"method_node_id": symbol["node_id"]},
            ))
            continue
        unresolved.append(UnresolvedRelationship(
            relationship_id=f"unresolved:HAS_METHOD:{symbol['node_id']}",
            relationship="HAS_METHOD",
            reason="owner_span_mismatch",
            source_node_id=None,
            evidence=(evidence,),
            metadata={
                "status": "unresolved",
                "method_node_id": symbol["node_id"],
            },
        ))
        warn(
            "missing_method_owner",
            f"method {symbol['qualname']} is outside every matching class span",
            False,
            index=symbol["occurrence"],
            record_kind="symbol",
            qualname=symbol["qualname"],
        )

    binding_records = take_records(
        import_binding_index,
        "bindings",
        "import_binding_index",
    )
    for index, record in enumerate(binding_records):
        parsed, error = _parse_binding(record)
        if error:
            warn(
                "malformed_record",
                f"import_binding_index.bindings[{index}] is malformed: {error}",
                True,
                index=index,
                record_kind="binding",
            )
            continue
        relative = None
        if isinstance(parsed["importer_file"], str):
            relative = _graph_relative_path(repository_root, parsed["importer_file"])
            if relative is None:
                warn(
                    "path_outside_root",
                    f"import_binding_index.bindings[{index}] is outside the repository root",
                    True,
                    index=index,
                    record_kind="binding",
                )
                continue
        file_node = files_by_key.get(_path_key(relative)) if relative is not None else None
        source_id = file_node["node_id"] if file_node is not None else None
        evidence = _binding_evidence(parsed, index, relative)
        if parsed["status"] == "resolved":
            _add_resolved_import(
                parsed,
                source_id,
                evidence,
                repository_root,
                symbols_by_location,
                modules_by_name,
                edges,
                ambiguous,
                warn,
                index,
            )
            continue
        if parsed["status"] == "ambiguous":
            _add_ambiguous_import(
                parsed,
                source_id,
                evidence,
                repository_root,
                symbols_by_location,
                modules_by_name,
                edges,
                ambiguous,
                warn,
                index,
            )
            continue
        if parsed["status"] == "external":
            name = parsed["imported_module"]
            if name is None:
                name = parsed["statement_module"]
            external.append(ExternalDependency(
                dependency_id=f"external:import:{index}",
                name=name,
                imported_symbol=parsed["statement_symbol"],
                alias=parsed["statement_alias"],
                source_file=relative,
                line=parsed["lineno"],
                is_stdlib=parsed["evidence"] == "stdlib_module_names",
                evidence=(evidence,),
                metadata={
                    "origin": "import",
                    "status": "external",
                    "binding_kind": parsed["binding_kind"],
                    "reason": parsed["reason"],
                },
            ))
            continue
        unresolved.append(UnresolvedRelationship(
            relationship_id=f"unresolved:IMPORTS:{index}",
            relationship="IMPORTS",
            reason=parsed["reason"],
            source_node_id=source_id,
            evidence=(evidence,),
            metadata={
                "status": parsed["status"],
                **_import_relationship_metadata(parsed, repository_root),
            },
        ))

    call_records = take_records(
        call_resolution_index,
        "calls",
        "call_resolution_index",
    )
    for index, record in enumerate(call_records):
        parsed, error = _parse_call(record)
        if error:
            warn(
                "malformed_record",
                f"call_resolution_index.calls[{index}] is malformed: {error}",
                True,
                index=index,
                record_kind="call",
            )
            continue
        relative = _graph_relative_path(repository_root, parsed["caller_file"])
        if relative is None:
            warn(
                "path_outside_root",
                f"call_resolution_index.calls[{index}] is outside the repository root",
                True,
                index=index,
                record_kind="call",
            )
            continue
        evidence = _call_evidence(parsed, index, relative)
        if parsed["status"] == "builtin":
            builtin_calls.append(evidence)
            continue
        callers = ()
        if relative is not None:
            callers = _find_callers(
                symbols_by_caller,
                relative,
                parsed["caller_kind"],
                parsed["caller_qualname"],
                parsed["caller_start_line"],
                parsed["caller_end_line"],
            )
        if parsed["status"] == "external":
            external.append(ExternalDependency(
                dependency_id=f"external:call:{index}",
                name=parsed["call_name"],
                imported_symbol=None,
                alias=None,
                source_file=relative,
                line=None,
                is_stdlib=False,
                evidence=(evidence,),
                metadata={
                    "origin": "call",
                    "status": "external",
                    "reason": parsed["reason"],
                    "call_name": parsed["call_name"],
                    "call_expression": parsed["call_expression"],
                },
            ))
            continue
        if parsed["status"] == "unresolved":
            source_id = callers[0]["node_id"] if len(callers) == 1 else None
            unresolved.append(UnresolvedRelationship(
                relationship_id=f"unresolved:call:{index}",
                relationship=_unresolved_call_relationship(
                    parsed["call_type"],
                    parsed["call_name"],
                ),
                reason=parsed["reason"],
                source_node_id=source_id,
                evidence=(evidence,),
                metadata={
                    "status": "unresolved",
                    "call_name": parsed["call_name"],
                    "call_expression": parsed["call_expression"],
                    "call_type": parsed["call_type"],
                    "caller_node_ids": tuple(caller["node_id"] for caller in callers),
                },
            ))
            continue
        if parsed["status"] == "ambiguous":
            source_id = callers[0]["node_id"] if len(callers) == 1 else None
            candidates = _relationship_candidates(
                parsed["candidates"],
                repository_root,
                symbols_by_location,
                modules_by_name,
            )
            metadata = {
                "status": parsed["status"],
                "call_name": parsed["call_name"],
                "call_expression": parsed["call_expression"],
                "call_type": parsed["call_type"],
            }
            if len(callers) != 1:
                metadata["caller_node_ids"] = tuple(
                    caller["node_id"] for caller in callers
                )
            ambiguous.append(AmbiguousRelationship(
                relationship_id=f"ambiguous:call:{index}",
                relationship=_unresolved_call_relationship(
                    parsed["call_type"],
                    parsed["call_name"],
                ),
                source_node_id=source_id,
                candidates=candidates,
                reason=parsed["reason"],
                evidence=(evidence,),
                metadata=metadata,
            ))
            continue
        target = _single_target(
            parsed["candidates"][0],
            repository_root,
            symbols_by_location,
            modules_by_name,
        )
        if len(callers) == 1 and target is not None and not isinstance(target, tuple):
            edges.add(
                callers[0]["node_id"],
                _resolved_call_relationship(target["node_type"]),
                target["node_id"],
                evidence,
                {
                    "binding_kind": parsed["binding_kind"],
                    "call_name": parsed["call_name"],
                    "call_type": parsed["call_type"],
                },
            )
            continue
        if isinstance(target, tuple):
            ambiguous.append(AmbiguousRelationship(
                relationship_id=f"ambiguous:call:{index}",
                relationship=_resolved_call_relationship(
                    parsed["candidates"][0].get("kind")
                ),
                source_node_id=callers[0]["node_id"] if len(callers) == 1 else None,
                candidates=_relationship_candidates(
                    parsed["candidates"],
                    repository_root,
                    symbols_by_location,
                    modules_by_name,
                ),
                reason=parsed["reason"],
                evidence=(evidence,),
                metadata={
                    "status": parsed["status"],
                    "call_name": parsed["call_name"],
                    "call_expression": parsed["call_expression"],
                    "call_type": parsed["call_type"],
                    "caller_node_ids": tuple(caller["node_id"] for caller in callers),
                },
            ))
            continue
        if len(callers) > 1 and target is not None:
            ambiguous.append(AmbiguousRelationship(
                relationship_id=f"ambiguous:call:{index}",
                relationship=_resolved_call_relationship(target["node_type"]),
                source_node_id=None,
                candidates=tuple(
                    RelationshipCandidate(
                        node_id=caller["node_id"],
                        candidate_type=caller["node_type"],
                        locator={
                            "file_path": caller["file_path"],
                            "qualname": caller["qualname"],
                            "kind": caller["node_type"],
                            "start_line": caller["start_line"],
                            "end_line": caller["end_line"],
                            "role": "caller",
                        },
                    )
                    for caller in callers
                ),
                reason=parsed["reason"],
                evidence=(evidence,),
                metadata={
                    "status": parsed["status"],
                    "call_name": parsed["call_name"],
                    "call_expression": parsed["call_expression"],
                    "call_type": parsed["call_type"],
                    "target_node_id": target["node_id"],
                    "caller_node_ids": tuple(caller["node_id"] for caller in callers),
                },
            ))
            continue
        warn(
            "unmapped_target",
            f"call_resolution_index.calls[{index}] does not match one internal node",
            False,
            index=index,
            record_kind="call",
        )

    finished_warnings = _finish_warnings(warnings)
    analysis_complete = not any(
        warning.code in _ANALYSIS_INCOMPLETE_WARNINGS
        for warning in finished_warnings
    )
    nodes = _freeze_nodes(file_nodes, namespace_nodes, module_groups, symbol_nodes)
    frozen_edges = edges.freeze()
    incoming, outgoing = _adjacency(frozen_edges)
    indexes = {
        "symbol_index": symbol_index is not None,
        "module_index": module_index is not None,
        "import_binding_index": import_binding_index is not None,
        "call_resolution_index": call_resolution_index is not None,
    }
    metadata = GraphMetadata(
        repository_root=repository_root,
        validation_mode=validation_mode,
        analysis_complete=analysis_complete,
        repository_complete=repository_complete,
        truncated=truncated,
        indexes=indexes,
        builtin_calls=tuple(builtin_calls),
    )
    graph = RepositoryGraph(
        nodes,
        frozen_edges,
        incoming,
        outgoing,
        ambiguous,
        unresolved,
        external,
        finished_warnings,
        metadata,
        GraphStatistics(
            node_count=0,
            edge_count=0,
            nodes_by_type={},
            edges_by_relationship={},
            ambiguous_count=0,
            unresolved_count=0,
            external_count=0,
            warning_count=0,
            stdlib_external_count=0,
            builtin_call_count=0,
        ),
    )
    statistics = _statistics_from_graph(graph)
    return RepositoryGraph(
        nodes,
        frozen_edges,
        incoming,
        outgoing,
        ambiguous,
        unresolved,
        external,
        finished_warnings,
        metadata,
        statistics,
    )


def _freeze_nodes(file_nodes, namespace_nodes, module_groups, symbol_nodes):
    frozen = []
    for node in file_nodes:
        frozen.append(_node_from_mapping(node))
    for node in namespace_nodes:
        frozen.append(_node_from_mapping(node))
    for node in module_groups:
        frozen.append(GraphNode(
            node_id=node["node_id"],
            node_type="module",
            name=node["module"],
            file_path=node["file_path"],
            module=node["module"],
            qualname=node["module"],
            start_line=None,
            end_line=None,
            metadata={
                "classification": node["classification"],
                "status": node["status"],
                "package": node["package"],
                "reason": node["reason"],
            },
        ))
    for node in symbol_nodes:
        frozen.append(_node_from_mapping(node))
    return tuple(frozen)


def _node_from_mapping(node):
    return GraphNode(
        node_id=node["node_id"],
        node_type=node["node_type"],
        name=node["name"],
        file_path=node["file_path"],
        module=node["module"],
        qualname=node["qualname"],
        start_line=node["start_line"],
        end_line=node["end_line"],
        metadata=node["metadata"],
    )


def _select_method_owners(owners, method):
    """Choose classes whose source span fully contains the method.

    Ownership requires the method to start at or after the class and end
    at or before the class. A method that starts inside a class and
    continues past it is not an owner. No full span match returns
    ``("none", ())`` and does not fall back to the rejected classes.
    Several fully containing classes stay ambiguous.
    """
    if not owners or not _span_known(method):
        return "none", ()
    spanned = [
        owner for owner in owners
        if _span_known(owner)
        and owner["start_line"] <= method["start_line"]
        and method["end_line"] <= owner["end_line"]
    ]
    if len(spanned) == 1:
        return "one", spanned[0]
    if len(spanned) > 1:
        return "many", tuple(spanned)
    return "none", ()


def _span_known(node):
    return _is_int(node["start_line"]) and _is_int(node["end_line"])


def _single_target(candidate, root, symbols_by_location, modules_by_name):
    """Return one node, a tuple when several match, or ``None``."""
    if not isinstance(candidate, Mapping):
        return None
    kind = candidate.get("kind")
    original = candidate.get("file_path")
    relative = _graph_relative_path(root, original) if isinstance(original, str) else None
    if kind in ("function", "class", "method"):
        if relative is None or not isinstance(candidate.get("qualname"), str):
            return None
        if not _is_int(candidate.get("start_line")) or not _is_int(candidate.get("end_line")):
            return None
        matches = _find_symbols(
            symbols_by_location,
            relative,
            kind,
            candidate["qualname"],
            candidate["start_line"],
            candidate["end_line"],
        )
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            return tuple(matches)
        return None
    module_name = candidate.get("module")
    if not isinstance(module_name, str):
        return None
    named = _module_nodes_named(modules_by_name, module_name)
    if relative is None:
        namespaces = [
            node for node in named
            if node.get("classification") == "namespace"
        ]
        if len(namespaces) == 1:
            return namespaces[0]
        if len(namespaces) > 1:
            return tuple(namespaces)
        return None
    matches = [
        node for node in named
        if node["file_path"] is not None and _path_key(node["file_path"]) == _path_key(relative)
    ]
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        return tuple(matches)
    return None


def _module_target_for_symbol(candidate, symbol_node, modules_by_name):
    """Return the module node a resolved symbol import depends on.

    One module node is returned when the candidate's module name and the
    symbol file identify it. Several matches are returned as a tuple so the
    caller can keep every candidate. ``None`` means no module node matches.
    """
    module_name = candidate.get("module") if isinstance(candidate, Mapping) else None
    if not isinstance(module_name, str) or module_name == "":
        module_name = symbol_node.get("module")
    if not isinstance(module_name, str) or module_name == "":
        return None
    named = _module_nodes_named(modules_by_name, module_name)
    relative = symbol_node.get("file_path")
    if relative is None:
        namespaces = [
            node for node in named
            if node.get("classification") == "namespace"
        ]
        if len(namespaces) == 1:
            return namespaces[0]
        if len(namespaces) > 1:
            return tuple(namespaces)
        return None
    matches = [
        node for node in named
        if node.get("file_path") is not None
        and _path_key(node["file_path"]) == _path_key(relative)
    ]
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        return tuple(matches)
    return None


def _import_candidate_is_symbol(candidate):
    if candidate.get("candidate_kind") == "symbol":
        return True
    return candidate.get("kind") in ("function", "class", "method")


def _unique_named_module(modules_by_name, module_name):
    if not isinstance(module_name, str) or module_name == "":
        return None
    named = _module_nodes_named(modules_by_name, module_name)
    if len(named) == 1:
        return named[0]
    return None


def _import_relationship_metadata(parsed, repository_root):
    """Return the import roles stored on one binding.

    ``imported_file`` is repository-relative. An absolute binding path
    outside the root is omitted. The mapping does not choose an endpoint.
    """
    imported_file = parsed.get("imported_file")
    if isinstance(imported_file, str):
        imported_file = _graph_relative_path(repository_root, imported_file)
    return {
        "binding_kind": parsed.get("binding_kind"),
        "imported_module": parsed.get("imported_module"),
        "bound_module": parsed.get("bound_module"),
        "local_name": parsed.get("local_name"),
        "imported_file": imported_file,
        "statement_symbol": parsed.get("statement_symbol"),
        "level": parsed.get("level"),
    }


def _add_ambiguous_import(
    parsed,
    source_id,
    evidence,
    root,
    symbols_by_location,
    modules_by_name,
    edges,
    ambiguous,
    warn,
    index,
):
    """Record an ambiguous import without collapsing modules and symbols.

    A unique imported module stays a confirmed ``IMPORTS`` edge. Symbol
    candidates stay ``BINDS``. Module candidates that are not that unique
    module stay ``IMPORTS``. Every record from this binding shares
    ``_import_relationship_metadata``. The binding evidence is copied onto
    each record.
    """
    metadata = _import_relationship_metadata(parsed, root)
    symbol_records = []
    module_records = []
    for candidate in parsed["candidates"]:
        if _import_candidate_is_symbol(candidate):
            symbol_records.append(candidate)
        else:
            module_records.append(candidate)
    symbol_candidates = _relationship_candidates(
        symbol_records,
        root,
        symbols_by_location,
        modules_by_name,
    )
    module_candidates = _relationship_candidates(
        module_records,
        root,
        symbols_by_location,
        modules_by_name,
    )
    module_node = _unique_named_module(modules_by_name, parsed["imported_module"])
    if symbol_records and module_node is not None:
        if source_id is None:
            warn(
                "unmapped_target",
                f"import_binding_index.bindings[{index}] has no importer file node",
                False,
                index=index,
                record_kind="binding",
            )
        else:
            edges.add(
                source_id,
                "IMPORTS",
                module_node["node_id"],
                evidence,
                metadata,
            )
    elif symbol_records and not module_records and parsed["imported_module"]:
        warn(
            "unmapped_target",
            f"import_binding_index.bindings[{index}] has no module node for its symbol",
            False,
            index=index,
            record_kind="binding",
        )
    remaining_modules = []
    for candidate in module_candidates:
        if (
            module_node is not None
            and symbol_records
            and candidate.node_id == module_node["node_id"]
        ):
            continue
        remaining_modules.append(candidate)
    if remaining_modules:
        ambiguous.append(AmbiguousRelationship(
            relationship_id=f"ambiguous:IMPORTS:{index}",
            relationship="IMPORTS",
            source_node_id=source_id,
            candidates=tuple(remaining_modules),
            reason=parsed["reason"],
            evidence=(evidence,),
            metadata=metadata,
        ))
    if symbol_candidates:
        ambiguous.append(AmbiguousRelationship(
            relationship_id=f"ambiguous:BINDS:{index}",
            relationship="BINDS",
            source_node_id=source_id,
            candidates=symbol_candidates,
            reason=parsed["reason"],
            evidence=(evidence,),
            metadata=metadata,
        ))


def _add_resolved_import(
    parsed,
    source_id,
    evidence,
    root,
    symbols_by_location,
    modules_by_name,
    edges,
    ambiguous,
    warn,
    index,
):
    if source_id is None:
        warn(
            "unmapped_target",
            f"import_binding_index.bindings[{index}] has no importer file node",
            False,
            index=index,
            record_kind="binding",
        )
        return
    candidate = parsed["candidates"][0]
    target = _single_target(candidate, root, symbols_by_location, modules_by_name)
    if target is None or isinstance(target, tuple):
        warn(
            "unmapped_target",
            f"import_binding_index.bindings[{index}] does not match one internal node",
            False,
            index=index,
            record_kind="binding",
        )
        return
    metadata = _import_relationship_metadata(parsed, root)
    if target["node_type"] == "module":
        edges.add(source_id, "IMPORTS", target["node_id"], evidence, metadata)
        return
    edges.add(source_id, "BINDS", target["node_id"], evidence, metadata)
    module_target = _module_target_for_symbol(candidate, target, modules_by_name)
    if module_target is None:
        warn(
            "unmapped_target",
            f"import_binding_index.bindings[{index}] has no module node for its symbol",
            False,
            index=index,
            record_kind="binding",
        )
        return
    if isinstance(module_target, tuple):
        ambiguous.append(AmbiguousRelationship(
            relationship_id=f"ambiguous:IMPORTS:{index}",
            relationship="IMPORTS",
            source_node_id=source_id,
            candidates=tuple(
                RelationshipCandidate(
                    node_id=node["node_id"],
                    candidate_type=node.get("classification") or "module",
                    locator={
                        "file_path": node.get("file_path"),
                        "module": node.get("module"),
                        "kind": node.get("classification"),
                    },
                )
                for node in module_target
            ),
            reason="ambiguous_module",
            evidence=(evidence,),
            metadata={
                **_import_relationship_metadata(parsed, root),
                "symbol_node_id": target["node_id"],
            },
        ))
        return
    edges.add(source_id, "IMPORTS", module_target["node_id"], evidence, metadata)


def _format_scan_status(kind, truncated, reason, complete):
    """Distinguish a finished scan, an error skip, and a resource limit.

    A configured limit is truncated even when no path failed to be read.
    Permission errors, filesystem errors, unsafe reparse points, symlinks,
    paths outside the root, failed reads, and syntax errors are incomplete.
    When both happen, both are reported.
    """
    if truncated and not complete:
        why = reason if reason else "unspecified_limit"
        return (
            f"Truncated {kind}: the scan stopped ({why}). "
            f"Incomplete {kind}: some relevant paths were not inspected. "
            "Results do not cover the whole repository."
        )
    if truncated:
        why = reason if reason else "unspecified_limit"
        return (
            f"Truncated {kind}: the scan stopped ({why}). "
            "Results do not cover the whole repository."
        )
    if not complete:
        return (
            f"Incomplete {kind}: some relevant paths were not inspected. "
            "Results do not cover the whole repository."
        )
    return f"Complete {kind}: the scan finished within the configured limits."


def main(repo_path, *, limits=None):
    files = discover_files(repo_path, limits=limits)
    print(_format_scan_status(
        "discovery",
        files.truncated,
        files.truncation_reason,
        files.complete,
    ))
    print(files)

    print('\t')
    print(f"filtered files : {filter_files(files)}")

    print(parse_code(source_code))

    results = analyze_repository(repo_path, limits=limits)
    print(_format_scan_status(
        "analysis",
        results.truncated,
        results.truncation_reason,
        results.complete,
    ))
    print("Files analyzed:", len(results))

    # for result in results:
    #     print("\nFile:", result["file_path"])
    #     print("Code structure:", result["code_structure"])

    definition_index = build_definition_index(results)
    print(definition_index)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("Usage: python Codepilot.py <repo_path>")
    main(sys.argv[1])
