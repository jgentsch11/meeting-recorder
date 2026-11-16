"""Minimal KEY=VALUE env-file reader (stdlib, no python-dotenv).

Format, one assignment per line:
    # comment
    KEY=value
    export KEY=value
    KEY="double quoted, \\" and \\\\ escapes, # kept"
    KEY='single quoted, literal'
    KEY=value   # trailing comment (unquoted values only, needs a space before #)
    KEY=            (empty: apply_env removes KEY from the environment)

Malformed lines are skipped with a warning naming the line number only;
values are never logged.
"""

from __future__ import annotations

import logging
import os
import re
import stat
from collections.abc import MutableMapping
from pathlib import Path

log = logging.getLogger(__name__)

_KEY = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def _unquote(raw: str) -> str | None:
    """Return the value for the text after '=', or None if it is malformed."""
    raw = raw.strip()
    if not raw:
        return ""
    q = raw[0]
    if q == "'":
        end = raw.find("'", 1)
        if end < 0:
            return None
        rest = raw[end + 1 :].strip()
        return raw[1:end] if not rest or rest.startswith("#") else None
    if q == '"':
        out: list[str] = []
        i = 1
        while i < len(raw):
            c = raw[i]
            if c == "\\" and i + 1 < len(raw):
                nxt = raw[i + 1]
                out.append({"n": "\n", "t": "\t"}.get(nxt, nxt) if nxt in 'nt"\\' else c + nxt)
                i += 2
                continue
            if c == '"':
                rest = raw[i + 1 :].strip()
                return "".join(out) if not rest or rest.startswith("#") else None
            out.append(c)
            i += 1
        return None
    # unquoted: drop a trailing " # comment"
    m = re.search(r"\s#", raw)
    return (raw[: m.start()] if m else raw).strip()


def parse_env(text: str, *, source: str = "env file") -> dict[str, str]:
    values: dict[str, str] = {}
    for lineno, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("export ") or stripped.startswith("export\t"):
            stripped = stripped[len("export") :].lstrip()
        key, sep, raw = stripped.partition("=")
        key = key.strip()
        if not sep or not _KEY.fullmatch(key):
            log.warning("%s line %d: not KEY=VALUE, ignored", source, lineno)
            continue
        value = _unquote(raw)
        if value is None:
            log.warning("%s line %d (%s): bad quoting, ignored", source, lineno, key)
            continue
        values[key] = value
    return values


def check_permissions(path: Path) -> str | None:
    """Warning text if the file is readable/writable by anyone but its owner."""
    try:
        mode = stat.S_IMODE(path.stat().st_mode)
    except OSError:
        return None
    if mode & 0o177:
        return f"{path} has permissions {mode:03o}; run: chmod 600 '{path}'"
    return None


def load_env_file(path: Path) -> dict[str, str]:
    """Parse `path`; a missing file gives {}. Warns (never fails) on loose permissions."""
    path = Path(path).expanduser()
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        log.info("%s not found; using the process environment only", path)
        return {}
    except (OSError, UnicodeDecodeError) as exc:
        log.warning("cannot read %s: %s", path, exc.__class__.__name__)
        return {}
    warning = check_permissions(path)
    if warning:
        log.warning(warning)
    values = parse_env(text, source=path.name)
    log.info("read %d variable(s) from %s: %s", len(values), path, ", ".join(sorted(values)))
    return values


def apply_env(values: dict[str, str], environ: MutableMapping[str, str] | None = None) -> None:
    """Apply over the environment; an empty value removes the key."""
    env = os.environ if environ is None else environ
    for key, value in values.items():
        if value == "":
            env.pop(key, None)
        else:
            env[key] = value
