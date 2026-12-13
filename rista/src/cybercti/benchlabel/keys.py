"""API keys: read one variable from the project .env inside the process, never logged.

The .env is a shell script (it also loads modules), so it is never sourced or evaluated here:
only lines of the form ``[export ]NAME=value`` are read, and only the requested NAME.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

DEFAULT_ENV_FILE = Path("$PROJECT_DIR/workspace/CyberCTI/.env")
_LINE = re.compile(r"^\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=(.*)$")
_KEY_SHAPES = (
    re.compile(r"\bsk-[A-Za-z0-9_\-]{8,}"),
    re.compile(r"\b(?:Bearer|Api-Key|Token)\s+[A-Za-z0-9_\-\.]{12,}", re.IGNORECASE),
    re.compile(r"\b[A-Za-z0-9_\-]{32,}\b"),
)
_loaded: set[str] = set()


class KeyMissing(RuntimeError):
    """The requested key is not in the .env file."""


def read_key(name: str, env_file: str | Path | None = None) -> str:
    """Value of one variable in the .env file. The environment is not read, so a key cannot
    leak in from a parent shell; the value is kept only for redaction."""
    path = Path(env_file or os.environ.get("BENCHLABEL_ENV_FILE") or DEFAULT_ENV_FILE)
    value = None
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            m = _LINE.match(line)
            if m and m.group(1) == name:
                v = m.group(2).strip()
                if len(v) >= 2 and v[0] == v[-1] and v[0] in "'\"":
                    v = v[1:-1]
                value = v
                break  # the first definition, as the sbatch scripts and the Hub token reader take it
    if not value:
        raise KeyMissing(f"{name} is not set in {path}")
    _loaded.add(value)
    return value


def redact(text: str | None) -> str:
    """Text with every loaded key and every key-shaped string replaced."""
    if not text:
        return text or ""
    out = str(text)
    for v in _loaded:
        if v:
            out = out.replace(v, "<redacted>")
            if len(v) > 12:
                out = out.replace(v[:12], "<redacted>")
    for pat in _KEY_SHAPES:
        out = pat.sub("<redacted>", out)
    return out
