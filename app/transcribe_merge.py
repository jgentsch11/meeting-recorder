"""Speaker merge, echo removal, paragraphing and transcript.md formatting."""

from __future__ import annotations

import difflib
import logging
from dataclasses import dataclass, replace
from datetime import datetime
from typing import Iterable, Sequence

from app.transcribe_filters import normalize

log = logging.getLogger("app.transcribe")

ME, THEM = "Me", "Them"


@dataclass(frozen=True)
class Segment:
    speaker: str
    start: float
    end: float
    text: str


def offset_segments(result: dict, offset: float, chunk_end: float | None = None) -> list[dict]:
    """Shift Whisper segment and word times from chunk-relative to meeting
    time. Times are clamped to the chunk end when given."""
    out = []
    for seg in result.get("segments", []):
        s = dict(seg)
        s["start"] = round(seg["start"] + offset, 3)
        s["end"] = round(seg["end"] + offset, 3)
        if chunk_end is not None:
            s["end"] = min(s["end"], chunk_end)
            s["start"] = min(s["start"], s["end"])
        if seg.get("words"):
            s["words"] = [
                {**w, "start": round(w["start"] + offset, 3), "end": round(w["end"] + offset, 3)}
                for w in seg["words"]
            ]
        out.append(s)
    return out


# --- echo removal ------------------------------------------------------------


def _similarity(me: str, them: str) -> float:
    a, b = normalize(me).split(), normalize(them).split()
    if not a or not b:
        return 0.0
    return difflib.SequenceMatcher(None, a, b, autojunk=False).ratio()


def _coverage(me: str, them: str) -> float:
    """Share of Me's words found, in order, in the Them text."""
    a, b = normalize(me).split(), normalize(them).split()
    if len(a) < 3 or not b:
        return 0.0
    sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
    return sum(m.size for m in sm.get_matching_blocks()) / len(a)


def remove_echo(
    me: Sequence[Segment],
    them: Sequence[Segment],
    *,
    window: float = 2.0,
    min_ratio: float = 0.6,
) -> list[Segment]:
    """Drop Me segments that are the far side leaking into the mic.

    A Me segment is an echo when Them text within +-`window` seconds of it
    matches at `min_ratio` or more: either one Them segment by difflib ratio,
    or the Them text of the whole window by word coverage (echo and original
    are often segmented differently).
    """
    kept = []
    for m in me:
        near = [t for t in them if t.start <= m.end + window and t.end >= m.start - window]
        if not near:
            kept.append(m)
            continue
        best = max(_similarity(m.text, t.text) for t in near)
        best = max(best, _coverage(m.text, " ".join(t.text for t in near)))
        if best >= min_ratio:
            log.info(
                "echo drop [%.2f-%.2f] ratio=%.2f: %r", m.start, m.end, best, m.text[:80]
            )
            continue
        kept.append(m)
    return kept


# --- merge and paragraphs ----------------------------------------------------


def merge_speakers(me: Iterable[Segment], them: Iterable[Segment]) -> list[Segment]:
    return sorted([*me, *them], key=lambda s: (s.start, s.end, s.speaker))


def paragraphs(
    segments: Sequence[Segment], *, max_gap: float = 3.0, max_len: float = 60.0
) -> list[Segment]:
    """Join consecutive same-speaker segments when the gap is under
    `max_gap` and the paragraph stays under `max_len` seconds."""
    out: list[Segment] = []
    for seg in segments:
        if (
            out
            and out[-1].speaker == seg.speaker
            and seg.start - out[-1].end < max_gap
            and max(seg.end, out[-1].end) - out[-1].start < max_len
        ):
            prev = out[-1]
            out[-1] = replace(
                prev, end=max(prev.end, seg.end), text=f"{prev.text} {seg.text}".strip()
            )
        else:
            out.append(seg)
    return out


# --- formatting ----------------------------------------------------------------


def fmt_clock(seconds: float) -> str:
    s = int(max(0, seconds))
    return f"{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}"


def fmt_duration(seconds: float) -> str:
    s = int(round(max(0, seconds)))
    h, m, sec = s // 3600, s % 3600 // 60, s % 60
    return f"{h}:{m:02d}:{sec:02d}" if h else f"{m}:{sec:02d}"


NO_SPEECH = "_No speech detected._"


def format_transcript(
    paras: Sequence[Segment],
    *,
    started: datetime,
    duration: float,
    model: str,
) -> str:
    lines = [
        f"# Meeting {started:%Y-%m-%d %H:%M} ({fmt_duration(duration)})",
        "",
        f"_Transcribed locally with {model}._",
        "",
    ]
    if not paras:
        lines += [NO_SPEECH, ""]
    for p in paras:
        lines += [f"**[{fmt_clock(p.start)}] {p.speaker}:** {p.text}", ""]
    return "\n".join(lines)


def count_segment_lines(markdown: str) -> int:
    return sum(1 for line in markdown.splitlines() if line.startswith("**["))
