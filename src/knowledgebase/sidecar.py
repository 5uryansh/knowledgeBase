"""Sidecar entry point for the desktop app (auto-launched local backend on port 3001).

Sets writable per-user default folders (so frozen ``.exe``/``.dmg`` builds never
try to write inside ``Program Files`` or ``/Applications``) and optionally exits
when its parent process closes stdin (prevents orphaned servers on crash).
"""
from __future__ import annotations

import argparse
import os
import sys
import threading
from pathlib import Path
from typing import Sequence

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 3001


def user_data_dir(app_name: str = "knowledgeBase", platform: str | None = None, env: dict[str, str] | None = None) -> Path:
    """Return the OS-appropriate writable per-user data directory."""
    plat = platform or sys.platform
    environ = env if env is not None else os.environ
    if plat == "win32":
        base = environ.get("LOCALAPPDATA") or environ.get("APPDATA")
        return Path(base) / app_name if base else Path.home() / "AppData" / "Local" / app_name
    if plat == "darwin":
        return Path.home() / "Library" / "Application Support" / app_name
    xdg = environ.get("XDG_DATA_HOME")
    return Path(xdg) / app_name if xdg else Path.home() / ".local" / "share" / app_name


def default_paths(data_dir: Path | None = None) -> dict[str, Path]:
    base = Path(data_dir) if data_dir is not None else user_data_dir()
    return {"app_dir": base / "app", "vault_dir": base / "vault"}


def start_stdin_watchdog(stream=None, on_eof=None) -> threading.Thread:
    """Terminate cleanly if the desktop shell closes stdin (including on crash)."""
    target = stream if stream is not None else sys.stdin
    exit_fn = on_eof if on_eof is not None else (lambda: os._exit(0))

    def _watch() -> None:
        if target is None or target.closed:
            return
        try:
            while target.read(1):
                pass
        except (OSError, ValueError):
            pass
        exit_fn()

    thread = threading.Thread(target=_watch, name="kb-stdin-watchdog", daemon=True)
    thread.start()
    return thread


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(prog="kb-backend", description="Desktop sidecar server for knowledgeBase.")
    ap.add_argument("--host", default=DEFAULT_HOST)
    ap.add_argument("--port", type=int, default=DEFAULT_PORT)
    ap.add_argument("--data-dir", type=Path, default=None, help="Override base directory for app state and vault.")
    ap.add_argument("--vault", type=Path, default=None, help="Override vault directory.")
    ap.add_argument("--watch-stdin", action="store_true", help="Exit when stdin reaches EOF (parent exited).")
    ap.add_argument("--embedder", default=None)
    ap.add_argument("--entities", default=None)
    return ap.parse_args(argv)


def build_cli_args(args: argparse.Namespace) -> list[str]:
    cli_args = ["serve", "--host", args.host, "--port", str(args.port)]
    if args.vault is not None:
        cli_args.extend(["--vault", str(args.vault)])
    if args.embedder:
        cli_args.extend(["--embedder", args.embedder])
    if args.entities:
        cli_args.extend(["--entities", args.entities])
    return cli_args


def configure_environment(args: argparse.Namespace, env: dict[str, str] | None = None) -> dict[str, Path]:
    environ = env if env is not None else os.environ
    paths = default_paths(args.data_dir)
    if args.data_dir is not None:
        environ["KB_APP_DIR"] = str(paths["app_dir"])
        if args.vault is None:
            environ.setdefault("KB_VAULT_DIR", str(paths["vault_dir"]))
    else:
        environ.setdefault("KB_APP_DIR", str(paths["app_dir"]))
        if args.vault is None:
            environ.setdefault("KB_VAULT_DIR", str(paths["vault_dir"]))
    paths["app_dir"].mkdir(parents=True, exist_ok=True)
    if args.vault is None:
        paths["vault_dir"].mkdir(parents=True, exist_ok=True)
    return paths


def main(argv: Sequence[str] | None = None) -> int:
    from knowledgebase.cli import main as cli_main

    args = parse_args(argv)
    configure_environment(args)
    if args.watch_stdin:
        start_stdin_watchdog()
    return cli_main(build_cli_args(args))


if __name__ == "__main__":
    sys.exit(main())
