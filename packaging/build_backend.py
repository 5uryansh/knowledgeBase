"""Build the standalone ``kb-backend`` sidecar binary for Tauri ``externalBin``.

Usage (inside a Python env with ``pip install -e ".[lite]" pyinstaller`` and
``python -m spacy download en_core_web_sm``):

    python packaging/build_backend.py
    python packaging/build_backend.py --target x86_64-pc-windows-msvc

Output:
    desktop/src-tauri/binaries/kb-backend-<target-triple>[.exe]
"""
from __future__ import annotations

import argparse
import platform
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ENTRY = ROOT / "packaging" / "kb_backend.py"
BINARIES_DIR = ROOT / "desktop" / "src-tauri" / "binaries"

# Keep the lite desktop installer small: exclude optional ML stacks if installed locally.
EXCLUDES = [
    "torch",
    "torchvision",
    "torchaudio",
    "triton",
    "transformers",
    "sentence_transformers",
    "gliner",
    "faiss",
    "google.genai",
    "pytest",
    "tkinter",
    "matplotlib",
]

COLLECT_ALL = [
    "en_core_web_sm",
    "wordllama",
    "wordfreq",
]

COLLECT_DATA = [
    "knowledgebase",
    "yake",
]

HIDDEN_IMPORTS = [
    "uvicorn.logging",
    "uvicorn.loops.auto",
    "uvicorn.protocols.http.auto",
    "uvicorn.protocols.websockets.auto",
    "uvicorn.lifespan.on",
]


def detect_target_triple() -> str:
    """Return the Rust host target triple (using ``rustc -vV`` when available)."""
    try:
        out = subprocess.check_output(["rustc", "-vV"], text=True, stderr=subprocess.DEVNULL)
        for line in out.splitlines():
            if line.startswith("host: "):
                return line.split("host: ", 1)[1].strip()
    except (OSError, subprocess.CalledProcessError):
        pass

    machine = platform.machine().lower()
    arch = {"amd64": "x86_64", "x86_64": "x86_64", "arm64": "aarch64", "aarch64": "aarch64"}.get(machine, machine)
    if sys.platform == "win32":
        return f"{arch}-pc-windows-msvc"
    if sys.platform == "darwin":
        return f"{arch}-apple-darwin"
    return f"{arch}-unknown-linux-gnu"


def build(target: str, clean: bool = True) -> Path:
    exe_suffix = ".exe" if "windows" in target else ""
    dist_dir = ROOT / "packaging" / "dist"
    work_dir = ROOT / "packaging" / "build"
    spec_dir = ROOT / "packaging" / "build"

    cmd = [
        sys.executable, "-m", "PyInstaller",
        "--onefile",
        "--noconfirm",
        "--name", "kb-backend",
        "--distpath", str(dist_dir),
        "--workpath", str(work_dir),
        "--specpath", str(spec_dir),
        "--paths", str(ROOT / "src"),
    ]
    if clean:
        cmd.append("--clean")
    for mod in EXCLUDES:
        cmd.extend(["--exclude-module", mod])
    for pkg in COLLECT_ALL:
        cmd.extend(["--collect-all", pkg])
    for pkg in COLLECT_DATA:
        cmd.extend(["--collect-data", pkg])
    for imp in HIDDEN_IMPORTS:
        cmd.extend(["--hidden-import", imp])
    cmd.append(str(ENTRY))

    print("Running:", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, cwd=ROOT)

    built = dist_dir / f"kb-backend{exe_suffix}"
    if not built.exists():
        raise FileNotFoundError(f"Expected built sidecar at {built}")

    BINARIES_DIR.mkdir(parents=True, exist_ok=True)
    dest = BINARIES_DIR / f"kb-backend-{target}{exe_suffix}"
    shutil.copy2(built, dest)
    if not exe_suffix:
        dest.chmod(dest.stat().st_mode | 0o755)
    print(f"Copied sidecar to {dest} ({dest.stat().st_size / (1024 * 1024):.1f} MB)")
    return dest


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target", default=None, help="Rust target triple (auto-detected if omitted).")
    ap.add_argument("--no-clean", action="store_true", help="Reuse PyInstaller cache.")
    args = ap.parse_args()
    build(args.target or detect_target_triple(), clean=not args.no_clean)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
