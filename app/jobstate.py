"""Per-meeting job state (job.json) and working-folder bookkeeping. Stdlib only.

The recording working folder (RECORDINGS_DIR/<YYYY-MM-DD_HHMM>[-N]/) holds the
audio until it is transcribed, then only job.json until the meeting is done.
Both the app and the job process update job.json, always through
update_state(), which merges under an flock and replaces the file atomically.
The job owns `stage`, `notes_folder`, `transcript`, `summaries`, `error`; the
app sets `template` (and records crashes or interrupted runs when no job runs).

Stages:
    queued             recorded, waiting for transcription
    transcribing
    transcribe_failed  audio kept; Retry
    awaiting_template  transcript saved, audio deleted, no template chosen
    summarizing
    summary_failed     transcript kept; Retry (template kept)
    done               summary written; the working folder can be removed
"""

from __future__ import annotations

import datetime as _dt
import fcntl
import json
import logging
import os
import re
import tempfile
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Callable, Iterator

log = logging.getLogger("app.jobstate")

JOB_FILE = "job.json"
LOCK_FILE = ".job.lock"
CAPTURE_FILE = "capture.json"
AUDIO_NAMES = ("me.wav", "them.wav")
# Small files the pipeline itself leaves behind; removed with the folder.
DISPOSABLE = (JOB_FILE, LOCK_FILE, CAPTURE_FILE, "partial.jsonl", ".transcribe.lock", "signals.log")
NOTES_SUFFIX = "_meeting"
WAV_HEADER_BYTES = 44

QUEUED = "queued"
TRANSCRIBING = "transcribing"
TRANSCRIBE_FAILED = "transcribe_failed"
AWAITING_TEMPLATE = "awaiting_template"
SUMMARIZING = "summarizing"
SUMMARY_FAILED = "summary_failed"
DONE = "done"
STAGES = (QUEUED, TRANSCRIBING, TRANSCRIBE_FAILED, AWAITING_TEMPLATE, SUMMARIZING,
          SUMMARY_FAILED, DONE)
FAILED = (TRANSCRIBE_FAILED, SUMMARY_FAILED)


@dataclass
class JobState:
    stage: str = QUEUED
    template: str | None = None  # template to run next (None once it ran)
    last_template: str | None = None
    notes_folder: str | None = None
    transcript: str | None = None
    summaries: list[str] = field(default_factory=list)
    error: str | None = None  # short menu text of the last failure
    updated: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: object) -> "JobState":
        if not isinstance(data, dict):
            raise ValueError("job.json is not an object")
        known = {f.name for f in fields(cls)}
        kw = {k: v for k, v in data.items() if k in known}
        for key in ("template", "last_template", "notes_folder", "transcript", "error", "updated"):
            if kw.get(key) is not None and not isinstance(kw[key], str):
                kw[key] = str(kw[key])
        if kw.get("stage") not in STAGES:
            kw["stage"] = QUEUED
        summaries = kw.get("summaries")
        kw["summaries"] = [str(s) for s in summaries] if isinstance(summaries, list) else []
        return cls(**kw)

    @property
    def transcript_ok(self) -> bool:
        return bool(self.transcript) and Path(self.transcript).is_file()


# --- job.json ---------------------------------------------------------------------


def read_state(folder: Path) -> JobState | None:
    """job.json of `folder`, or None if there is none. A corrupt file gives a
    fresh JobState (logged), so the meeting is still resumable."""
    path = Path(folder) / JOB_FILE
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    except OSError as exc:
        log.warning("cannot read %s: %s", path, exc)
        return JobState()
    try:
        return JobState.from_dict(json.loads(text))
    except (ValueError, TypeError) as exc:
        log.warning("corrupt %s (%s); starting from a fresh state", path, exc)
        return JobState()


def _write(folder: Path, state: JobState) -> None:
    state.updated = _dt.datetime.now().astimezone().isoformat(timespec="seconds")
    fd, tmp = tempfile.mkstemp(prefix=f".{JOB_FILE}.", suffix=".tmp", dir=folder)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(state.to_dict(), f, indent=2)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, Path(folder) / JOB_FILE)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


@contextmanager
def _locked(folder: Path) -> Iterator[None]:
    fd = os.open(Path(folder) / LOCK_FILE, os.O_CREAT | os.O_RDWR, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)  # releases the flock


def update_state(folder: Path, mutate: Callable[[JobState], None] | None = None,
                 **changes) -> JobState:
    """Read-modify-write job.json under an exclusive lock; returns the result."""
    folder = Path(folder)
    with _locked(folder):
        state = read_state(folder) or JobState()
        for key, value in changes.items():
            if not hasattr(state, key):
                raise AttributeError(key)
            setattr(state, key, value)
        if mutate is not None:
            mutate(state)
        _write(folder, state)
        return state


# --- working folders --------------------------------------------------------------


def audio_files(folder: Path) -> list[Path]:
    """Every WAV/PCM file in the folder (audio is never deleted by cleanup)."""
    try:
        return sorted(p for p in Path(folder).iterdir()
                      if p.is_file() and p.suffix.lower() in (".wav", ".pcm"))
    except OSError:
        return []


def has_audio(folder: Path) -> bool:
    return bool(audio_files(folder))


def capture_status(folder: Path) -> str | None:
    try:
        data = json.loads((Path(folder) / CAPTURE_FILE).read_text(encoding="utf-8"))
        status = data.get("status")
        return status if isinstance(status, str) else None
    except (OSError, ValueError, AttributeError):
        return None


def repair_wav_headers(folder: Path) -> list[str]:
    """After a helper crash the RIFF/data sizes may lag the file length (see
    helper/README.md). Rewrite them from the file size; returns fixed names."""
    fixed = []
    for name in AUDIO_NAMES:
        path = Path(folder) / name
        try:
            size = path.stat().st_size
            if size < WAV_HEADER_BYTES:
                continue
            with open(path, "r+b") as f:
                head = f.read(WAV_HEADER_BYTES)
                if head[:4] != b"RIFF" or head[36:40] != b"data":
                    continue
                data_size = size - WAV_HEADER_BYTES
                data_size -= data_size % 2  # whole int16 samples
                riff = (data_size + 36).to_bytes(4, "little")
                data = data_size.to_bytes(4, "little")
                if head[4:8] == riff and head[40:44] == data:
                    continue
                f.seek(4)
                f.write(riff)
                f.seek(40)
                f.write(data)
                f.flush()
                os.fsync(f.fileno())
            fixed.append(name)
        except OSError as exc:
            log.warning("cannot repair %s: %s", path, exc)
    if fixed:
        log.warning("repaired WAV header(s) in %s: %s", folder, ", ".join(fixed))
    return fixed


def cleanup_working_folder(folder: Path) -> bool:
    """Remove a finished or empty working folder. Never touches a folder that
    still holds audio; leaves unknown files (and then the folder) alone."""
    folder = Path(folder)
    if has_audio(folder):
        log.warning("not cleaning %s: it still holds audio", folder)
        return False
    for name in DISPOSABLE:
        try:
            (folder / name).unlink()
        except FileNotFoundError:
            pass
        except OSError as exc:
            log.warning("cannot remove %s: %s", folder / name, exc)
    for stray in folder.glob(f".{JOB_FILE}.*.tmp"):
        stray.unlink(missing_ok=True)
    try:
        folder.rmdir()
    except OSError:
        log.info("left %s in place (it holds other files)", folder)
        return False
    log.info("removed working folder %s", folder)
    return True


_NAME_RE = re.compile(r"(?P<date>\d{4}-\d{2}-\d{2})_(?P<h>\d{2})(?P<m>\d{2})(?:_meeting)?(?:-(?P<n>\d+))?$")


def meeting_label(name: str) -> str:
    """'2026-11-15_1400-2' -> '2026-11-15 14:00 (2)'; other names unchanged."""
    m = _NAME_RE.match(name)
    if not m:
        return name
    label = f"{m['date']} {m['h']}:{m['m']}"
    return f"{label} ({m['n']})" if m["n"] else label


def allocate_notes_folder(root: Path, start: _dt.datetime) -> Path:
    """Create root/YYYY-MM-DD_HHMM_meeting, or -2, -3 ... on a clash."""
    root = Path(root).expanduser()
    root.mkdir(parents=True, exist_ok=True)
    base = start.strftime("%Y-%m-%d_%H%M") + NOTES_SUFFIX
    n = 1
    while True:
        folder = root / (base if n == 1 else f"{base}-{n}")
        try:
            folder.mkdir()
            return folder
        except FileExistsError:
            n += 1


def is_notes_folder_name(name: str) -> bool:
    m = _NAME_RE.match(name)
    return bool(m) and NOTES_SUFFIX in name


# --- launch-time resume -----------------------------------------------------------

TRANSCRIBE = "transcribe"  # audio present, no verified transcript yet: queue it
RETRY = "retry"  # transcript saved, summary failed or interrupted
AWAITING = "awaiting"  # transcript saved, no template chosen
SUMMARIZE = "summarize"  # transcript saved and a template chosen, not yet run
CLEANUP = "cleanup"  # empty or finished: remove the folder
WAIT = "wait"  # a helper may still be finalizing this recording


@dataclass(frozen=True)
class Resume:
    folder: Path
    action: str
    state: JobState | None


def classify(folder: Path, *, now: float | None = None,
             fresh_seconds: float = 30.0) -> Resume:
    """Decide what to do with a working folder found at launch."""
    folder = Path(folder)
    state = read_state(folder)
    audio = audio_files(folder)
    if audio:
        if capture_status(folder) == "recording":
            newest = max((p.stat().st_mtime for p in audio if p.exists()), default=0.0)
            if (now if now is not None else time.time()) - newest < fresh_seconds:
                return Resume(folder, WAIT, state)
        return Resume(folder, TRANSCRIBE, state)
    if state is None or not state.transcript_ok:
        return Resume(folder, CLEANUP, state)
    if state.stage in (SUMMARY_FAILED, SUMMARIZING):
        return Resume(folder, RETRY, state)
    if state.template:
        return Resume(folder, SUMMARIZE, state)
    if state.summaries or state.stage == DONE:
        return Resume(folder, CLEANUP, state)
    return Resume(folder, AWAITING, state)
