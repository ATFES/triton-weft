"""PEP 440 monotonic content/git version provider for weft-core."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
import re
import subprocess
from typing import Any, Mapping

__all__ = ["dynamic_metadata"]


def _content_digest(root: Path) -> str:
    digest = hashlib.sha256()
    skip_dirs = {"__pycache__", ".local", ".git", "build", "dist"}
    skip_sfx = {".pyc", ".pyo", ".so", ".a", ".o"}
    for item in sorted(root.rglob("*")):
        rel = item.relative_to(root)
        if any(p in skip_dirs or p.endswith(".egg-info") for p in rel.parts) or item.suffix in skip_sfx:
            continue
        if item.is_file():
            digest.update(rel.as_posix().encode("utf-8") + b"\0")
            digest.update(item.read_bytes() + b"\0")
    return digest.hexdigest()[:8]


def dynamic_metadata(
    field: str,
    settings: Mapping[str, Any],
    _project: Mapping[str, Any] | None = None,
) -> str:
    if field != "version":
        raise ValueError(f"Unsupported dynamic metadata field: {field!r}")
    base = str((settings or {}).get("version", "0.2.0")).strip()
    root = Path(__file__).resolve().parents[1]
    pkg_info = root / "PKG-INFO"
    if not (root / ".git").exists() and pkg_info.is_file():
        m = re.search(r"(?m)^Version:\s*(\S+)\s*$", pkg_info.read_text(encoding="utf-8", errors="replace"))
        if m:
            return m.group(1)
    try:
        top = subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "--show-toplevel"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        if top:
            count = subprocess.check_output(
                ["git", "-C", str(root), "rev-list", "--count", "HEAD"],
                stderr=subprocess.DEVNULL,
                text=True,
            ).strip()
            sha = subprocess.check_output(
                ["git", "-C", str(root), "rev-parse", "--short=8", "HEAD"],
                stderr=subprocess.DEVNULL,
                text=True,
            ).strip()
            diff = subprocess.check_output(
                ["git", "-C", str(root), "diff", "--no-ext-diff", "--binary", "HEAD", "--", "."],
                stderr=subprocess.DEVNULL,
            )
            untracked = subprocess.check_output(
                ["git", "-C", str(root), "ls-files", "--others", "--exclude-standard", "-z", "--", "."],
                stderr=subprocess.DEVNULL,
            )
            dirty = ""
            if diff or untracked:
                h = hashlib.sha256(diff)
                for raw in sorted(set(untracked.split(b"\0")) - {b""}):
                    p = root / os.fsdecode(raw)
                    h.update(raw + b"\0")
                    if p.is_file():
                        h.update(p.read_bytes())
                dirty = f".d{h.hexdigest()[:8]}"
            if count.isdigit() and sha:
                return f"{base}+{count}.g{sha}{dirty}"
    except Exception:
        pass
    return f"{base}+sdist.{_content_digest(root)}"
