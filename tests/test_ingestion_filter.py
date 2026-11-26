"""Filename and extension filtering.

These tests lock the name check. They also show that a secret string inside
an ordinary Python file is not detected.
"""
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from Codepilot import analyze_repository, file_skip_reason, filter_files


SUPPORTED = (
    "app.py",
    "APP.PY",
    "widget.JS",
    "types.TS",
    "view.TSX",
    "README.MD",
    "note.JSON",
    "config.YAML",
    "config.YML",
    ".hidden.py",
    "credentials.py",
    "secrets.py",
    "environment.py",
    "config.py",
)

UNSUPPORTED = (
    "notes.txt",
    "app.exe",
    "APP.EXE",
    "image.PNG",
    "data.db",
    "archive.zip",
)

SECRET_NAMES = (
    ".env",
    ".ENV",
    ".env.local",
    ".env.production",
    ".Env.Production.Local",
    "prod.env",
    "prod.env.local",
    ".envrc",
    ".npmrc",
    ".pypirc",
    ".netrc",
    ".pgpass",
    "id_rsa",
    "id_ed25519",
    "id_rsa.pem",
    "ID_RSA.PY",
    "credentials.json",
    "Credentials.JSON",
    "client_secret.json",
    "client_secrets.json",
    "service-account.json",
    "application_default_credentials.json",
    "secrets.yaml",
    "kubeconfig",
    "server.pem",
    "server.KEY",
    "cert.crt",
    "store.p12",
)

LOCKFILES = (
    "package-lock.json",
    "Package-Lock.JSON",
    "yarn.lock",
    "pnpm-lock.yaml",
    "composer.lock",
    "Gemfile.lock",
    "poetry.lock",
    "Cargo.lock",
    "Pipfile.lock",
    ".DS_Store",
    "Thumbs.db",
)


@pytest.mark.parametrize("name", SUPPORTED)
def test_supported_and_hidden_source_names_are_kept(name):
    path = str(Path("src") / name)
    assert file_skip_reason(path) is None
    assert filter_files([path]) == [path]


@pytest.mark.parametrize("name", UNSUPPORTED)
def test_unsupported_extensions_are_excluded_case_insensitively(name):
    path = str(Path("src") / name)
    assert file_skip_reason(path) == "unsupported_extension"
    assert filter_files([path]) == []


@pytest.mark.parametrize("name", SECRET_NAMES)
def test_secret_filenames_are_excluded_without_reading_contents(name):
    path = str(Path("src") / name)
    assert file_skip_reason(path) == "secret_filename"


@pytest.mark.parametrize("name", LOCKFILES)
def test_lockfiles_and_junk_names_are_ignored(name):
    path = str(Path("src") / name)
    assert file_skip_reason(path) == "ignored_filename"


def test_filter_preserves_order_and_drops_secrets_and_lockfiles():
    paths = [
        "src/app.py",
        "src/.env",
        "src/README.MD",
        "src/package-lock.json",
        "src/notes.txt",
        "src/id_rsa",
    ]
    assert filter_files(paths) == ["src/app.py", "src/README.MD"]


def test_public_key_is_not_labeled_as_a_secret_filename():
    path = str(Path(".ssh") / "id_rsa.pub")
    assert file_skip_reason(path) == "unsupported_extension"


def test_aws_credential_paths_are_secret_and_plain_credentials_py_is_not():
    assert file_skip_reason(os.path.join("repo", ".aws", "credentials")) == "secret_filename"
    assert file_skip_reason(os.path.join("repo", ".aws", "config")) == "secret_filename"
    assert file_skip_reason(os.path.join("repo", "src", "credentials.py")) is None
    assert file_skip_reason(os.path.join("repo", "src", "credentials")) == "unsupported_extension"


def test_python_source_containing_a_secret_string_is_still_ingested(tmp_path):
    path = tmp_path / "settings.py"
    path.write_text('API_KEY = "super-secret-value"\n', encoding="utf-8")

    assert filter_files([str(path)]) == [str(path)]
    results = analyze_repository(str(tmp_path))
    assert len(results) == 1
    assert results[0]["code_structure"]["symbols"] == []
