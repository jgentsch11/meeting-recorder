"""Pure data model of the menu-bar icon and menu. No AppKit, so it is testable.

app.__main__ turns the entries into NSMenuItems; everything that decides what
the menu shows (and in which order) lives here.
"""

from __future__ import annotations

import enum
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

from app import jobstate as js
from app.state import State


class IconState(enum.Enum):
    IDLE = "idle"
    STARTING = "starting"
    RECORDING = "recording"
    PROCESSING = "processing"
    AWAITING = "awaiting"
    FAILED = "failed"


# (SF Symbol candidates in order of preference, accessibility description).
# The app falls back along the list, then to the text, if a lookup gives nil.
ICONS = {
    IconState.IDLE: (("mic",), "Idle"),
    IconState.STARTING: (("ellipsis.circle",), "Starting"),
    IconState.RECORDING: (("record.circle.fill",), "Recording"),
    IconState.PROCESSING: (("hourglass",), "Processing"),
    IconState.AWAITING: (("list.bullet.clipboard", "text.badge.plus", "doc.text"),
                         "Pick a template"),
    IconState.FAILED: (("exclamationmark.triangle", "exclamationmark.circle"), "Job failed"),
}

# State.PROCESSING only covers the helper finalizing its WAVs after Stop;
# transcription and summaries run in the pipeline, alongside new recordings.
STATUS_TEXT = {
    State.IDLE: "Idle — press {hk} to record",
    State.STARTING: "Starting recorder… press {hk} to cancel",
    State.RECORDING: "Recording… press {hk} to stop",
    State.PROCESSING: "Finishing recording…",
}


def icon_state(recorder: State, job_busy: bool, awaiting: int, last_failed: bool) -> IconState:
    """recording > starting > processing > failed > awaiting template > idle."""
    if recorder is State.RECORDING:
        return IconState.RECORDING
    if recorder is State.STARTING:
        return IconState.STARTING
    if recorder is State.PROCESSING or job_busy:
        return IconState.PROCESSING
    if last_failed:
        return IconState.FAILED
    if awaiting > 0:
        return IconState.AWAITING
    return IconState.IDLE


def is_awaiting(m) -> bool:
    """Transcribed, no template chosen, nothing running or queued for it."""
    return (m.stage == js.AWAITING_TEMPLATE and not m.template
            and not m.running and not m.queued)


def awaiting_meetings(meetings: Sequence) -> list:
    return [m for m in meetings if is_awaiting(m)]


def status_text(recorder: State, icon: IconState, awaiting: int, hotkey: str,
                hotkey_ok: bool = True) -> str:
    if icon is IconState.AWAITING:
        noun = "meeting" if awaiting == 1 else "meetings"
        text = f"{awaiting} {noun} ready: pick a template"
    elif icon is IconState.FAILED:
        text = "Last job failed (details below)"
    else:
        text = STATUS_TEXT[recorder].format(hk=hotkey)
    if not hotkey_ok:
        text += " (hotkey unavailable)"
    return text


def short_time(label: str) -> str:
    """'2026-11-15 11:47 (2)' -> '11:47 (2)'; other labels unchanged."""
    date, sep, rest = label.partition(" ")
    return rest if sep and len(date) == 10 and date[4] == "-" else label


@dataclass
class Entry:
    """One menu line. kind: 'item', 'separator' or 'submenu'.

    action is the selector name without colon ('templateChosen', 'retry', ...);
    payload is the item's representedObject. Disabled items with no action are
    headers / info lines."""

    kind: str
    title: str = ""
    action: str | None = None
    payload: object = None
    enabled: bool = True
    tooltip: str | None = None
    checked: bool | None = None
    children: list["Entry"] = field(default_factory=list)


SEPARATOR = "separator"


def info(title: str, tooltip: str | None = None) -> Entry:
    return Entry("item", title, enabled=False, tooltip=tooltip)


def sep() -> Entry:
    return Entry(SEPARATOR)


def template_entries(templates, kind: str, target: str, chosen: str | None = None) -> list[Entry]:
    if not templates:
        return [info("  (no templates found)")]
    out = []
    for t in templates:
        if t.valid:
            checked = bool(chosen) and os.path.realpath(chosen) == os.path.realpath(t.path)
            out.append(Entry("item", f"  {t.name}", "templateChosen", [kind, target, str(t.path)],
                             tooltip=t.description or None, checked=checked))
        else:
            out.append(Entry("item", f"  {t.name} (invalid)", enabled=False, tooltip=t.error))
    return out


def open_entry(folder: str) -> Entry:
    return Entry("item", "Open folder", "openFolder", folder)


def skip_entry(folder) -> Entry:
    return Entry("item", "Skip summary", "skipSummary", str(folder),
                 tooltip="Keep the transcript, no summary")


def _has_notes(m) -> bool:
    return bool(m.notes_folder) and os.path.isdir(m.notes_folder)


def awaiting_section(awaiting: Sequence, templates) -> list[Entry]:
    """Awaiting meetings, shown first. One: flattened; several: a submenu each."""
    if not awaiting:
        return []
    out: list[Entry] = []
    if len(awaiting) == 1:
        m = awaiting[0]
        out.append(info(f"Summarize {short_time(m.label)} meeting with:"))
        out += template_entries(templates, "pending", str(m.folder), chosen=m.template)
        out.append(skip_entry(m.folder))
        if _has_notes(m):
            out.append(open_entry(m.notes_folder))
    else:
        for m in awaiting:
            out.append(meeting_entry(m, templates, skip=True))
    out.append(sep())
    return out


def meeting_entry(m, templates, skip: bool = False) -> Entry:
    """Submenu for a meeting awaiting a template or in progress."""
    children: list[Entry] = []
    if m.error:
        children.append(info(m.error))
    children.append(info("Summarize with:"))
    children += template_entries(templates, "pending", str(m.folder), chosen=m.template)
    if skip:
        children.append(sep())
        children.append(skip_entry(m.folder))
    if _has_notes(m):
        children.append(sep())
        children.append(open_entry(m.notes_folder))
    return Entry("submenu", f"{m.label} — {m.status_text()}", tooltip=m.error or None,
                 children=children)


def recent_entry(folder: Path, templates) -> Entry:
    again = Entry("submenu", "Summarize again with…",
                  children=template_entries(templates, "again", str(folder)))
    return Entry("submenu", f"  {js.meeting_label(folder.name)}",
                 children=[again, open_entry(str(folder))])


def build_menu(*, recorder: State, hotkey: str, hotkey_ok: bool, job_busy: bool,
               last_failed: bool, meetings: Sequence, current=None, messages=(),
               templates=(), recent: Sequence[Path] = ()) -> list[Entry]:
    awaiting = awaiting_meetings(meetings)
    icon = icon_state(recorder, job_busy, len(awaiting), last_failed)
    out = [info(status_text(recorder, icon, len(awaiting), hotkey, hotkey_ok))]
    out += awaiting_section(awaiting, templates)  # right under the status line
    if current is not None:
        out.append(info(f"{current.label}: {current.status_text()}"))
    for message in messages:
        if message:
            out.append(info(message))

    titles = {
        State.IDLE: "Start Recording",
        State.STARTING: "Cancel Recording",
        State.RECORDING: "Stop Recording",
        State.PROCESSING: "Finishing recording…",
    }
    out.append(Entry("item", titles[recorder], "toggleRecording",
                     enabled=recorder is not State.PROCESSING))

    others = [m for m in meetings if not is_awaiting(m)]
    if others:
        out.append(sep())
        out += [meeting_entry(m, templates) for m in others]
        for m in others:
            if m.failed and not m.running and not m.queued:
                what = "transcription" if m.stage == js.TRANSCRIBE_FAILED else "summary"
                out.append(Entry("item", f"Retry {what} ({m.label})", "retry", str(m.folder)))

    if recent:
        out.append(sep())
        out.append(info("Recent meetings"))
        out += [recent_entry(f, templates) for f in recent]

    out.append(sep())
    out.append(Entry("item", "Quit", "quit"))
    return out
