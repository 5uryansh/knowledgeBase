from __future__ import annotations

import io
import threading
from pathlib import Path

import pytest

from knowledgebase import sidecar


def test_user_data_dir_per_os(monkeypatch, tmp_path):
    assert sidecar.user_data_dir(platform="win32", env={"LOCALAPPDATA": str(tmp_path / "Local")}) == (
        tmp_path / "Local" / "knowledgeBase"
    )
    assert sidecar.user_data_dir(platform="linux", env={"XDG_DATA_HOME": str(tmp_path / "xdg")}) == (
        tmp_path / "xdg" / "knowledgeBase"
    )
    darwin = sidecar.user_data_dir(platform="darwin", env={})
    assert darwin.name == "knowledgeBase" and "Application Support" in str(darwin)


def test_configure_environment_creates_per_user_dirs(tmp_path):
    env: dict[str, str] = {}
    args = sidecar.parse_args(["--data-dir", str(tmp_path / "kb")])
    paths = sidecar.configure_environment(args, env=env)
    assert paths["app_dir"] == tmp_path / "kb" / "app"
    assert paths["vault_dir"] == tmp_path / "kb" / "vault"
    assert paths["app_dir"].is_dir() and paths["vault_dir"].is_dir()
    assert env["KB_APP_DIR"] == str(paths["app_dir"])
    assert env["KB_VAULT_DIR"] == str(paths["vault_dir"])


def test_configure_environment_respects_existing_vault_override(tmp_path):
    custom_vault = tmp_path / "my-obsidian-vault"
    env = {"KB_VAULT_DIR": str(custom_vault)}
    args = sidecar.parse_args(["--data-dir", str(tmp_path / "kb")])
    sidecar.configure_environment(args, env=env)
    assert env["KB_VAULT_DIR"] == str(custom_vault)
    assert env["KB_APP_DIR"] == str(tmp_path / "kb" / "app")


def test_build_cli_args_forwards_flags(tmp_path):
    args = sidecar.parse_args([
        "--host", "127.0.0.1",
        "--port", "3005",
        "--vault", str(tmp_path / "v"),
        "--embedder", "wordllama",
        "--entities", "spacy",
    ])
    assert sidecar.build_cli_args(args) == [
        "serve", "--host", "127.0.0.1", "--port", "3005",
        "--vault", str(tmp_path / "v"),
        "--embedder", "wordllama",
        "--entities", "spacy",
    ]


def test_stdin_watchdog_fires_on_eof():
    fired = threading.Event()
    stream = io.StringIO("")
    thread = sidecar.start_stdin_watchdog(stream=stream, on_eof=fired.set)
    thread.join(timeout=2)
    assert fired.is_set()


def test_health_includes_app_identifier(demo_vault):
    fastapi = pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from knowledgebase.server.app import create_app

    client = TestClient(create_app(demo_vault / "indexes", embedder="none"))
    data = client.get("/api/health").json()
    assert data["app"] == "knowledgebase"
    assert data["status"] == "ok"
    assert data["indexed"] is True
