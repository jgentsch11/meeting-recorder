"""Template discovery: templates/*.md with optional flat front matter.

Stdlib only. Never raises for a bad file; it is returned with valid=False.
"""

from dataclasses import dataclass
from pathlib import Path

DEFAULT_ORDER = 1000
_TRUE = {"true", "yes", "on", "1"}


@dataclass(frozen=True)
class Template:
    name: str
    path: Path
    order: int = DEFAULT_ORDER
    description: str = ""
    valid: bool = True
    error: str = ""
    # Everything after the front matter, stripped. Sent as <instructions>.
    body: str = ""
    # Front matter `competitor_scan: true`: check the output against
    # templates/_competitors.txt after a summary.
    competitor_scan: bool = False

    @property
    def slug(self) -> str:
        """File stem, used for summary-<slug>.md."""
        return self.path.stem


def humanise(stem: str) -> str:
    words = stem.replace("_", " ").replace("-", " ").split()
    return " ".join(w[:1].upper() + w[1:] for w in words) or stem


def parse_front_matter(text: str) -> tuple[dict[str, str], str]:
    """Return (fields, body). Raises ValueError if front matter is unclosed."""
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        return {}, text
    for i, line in enumerate(lines[1:], start=1):
        if line.strip() == "---":
            fields: dict[str, str] = {}
            for raw in lines[1:i]:
                if not raw.strip() or raw.lstrip().startswith("#"):
                    continue
                key, sep, value = raw.partition(":")
                if not sep:
                    continue
                value = value.strip()
                if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
                    value = value[1:-1]
                fields[key.strip().lower()] = value
            return fields, "\n".join(lines[i + 1 :])
    raise ValueError("front matter not closed with ---")


def load_template(path: Path) -> Template:
    fallback = humanise(path.stem)
    try:
        fields, body = parse_front_matter(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        return Template(name=fallback, path=path, valid=False, error=str(exc))
    try:
        order = int(fields.get("order", DEFAULT_ORDER))
    except ValueError:
        order = DEFAULT_ORDER
    return Template(
        name=fields.get("name") or fallback,
        path=path,
        order=order,
        description=fields.get("description", ""),
        body=body.strip(),
        competitor_scan=fields.get("competitor_scan", "").strip().lower() in _TRUE,
    )


def scan_templates(directory: Path) -> list[Template]:
    try:
        paths = [
            p
            for p in directory.glob("*.md")
            if not p.name.startswith(("_", ".")) and p.is_file()
        ]
    except OSError:
        return []
    templates = [load_template(p) for p in paths]
    return sorted(templates, key=lambda t: (t.order, t.name.lower()))


def find_template(query: str, directory: Path) -> Template | None:
    """Look up a template by display name, file stem or path (case-insensitive).

    Returns invalid templates too (check .valid); None when nothing matches.
    """
    candidate = Path(query).expanduser()
    if candidate.suffix == ".md" and candidate.is_file():
        return load_template(candidate)
    wanted = query.strip().casefold()
    for t in scan_templates(directory):
        if wanted in (t.name.casefold(), t.slug.casefold(), t.path.name.casefold()):
            return t
    return None
