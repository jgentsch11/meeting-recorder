"""Recorder (drives the Swift helper) and the processing-job interface.

HelperRecorder launches helper/build/rec as a subprocess, reads its stderr
status lines on a reader thread, and reports what happens through a single
callback, on_event(RecorderEvent). The callback runs on a background thread;
the app hops to the main thread itself (AppHelper.callAfter).

Events, per recording (event.folder identifies the recording):
    started   helper printed "started"; capture is running
    warning   a helper warning worth showing (message), or message=None to
              clear an earlier one (audio resumed)
    failed    helper never started, failed to start in time, or exited
              unexpectedly; audio already on disk is kept
    stopped   stop() finished; ok=True when me.wav and them.wav exist and
              hold audio, so the folder can go to the processing job

No method blocks on the helper except stop(wait=True).

Processing is done by app.job (one process per meeting) driven by
app.pipeline; StubJob is the step-1 fake, kept for tests.
"""

from __future__ import annotations

import datetime as _dt
import json
import logging
import os
import signal
import subprocess
import sys
import threading
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from app import config

log = logging.getLogger("app.recorder")
helper_log = logging.getLogger("app.recorder.helper")

WAV_HEADER_BYTES = 44
TRACKS = ("me.wav", "them.wav")


class RecorderError(Exception):
    """Raised synchronously by start(); str() is short enough for the menu."""


@dataclass(frozen=True)
class RecorderEvent:
    kind: str  # "started" | "warning" | "failed" | "stopped"
    folder: Path
    message: str | None = None
    ok: bool = False
    returncode: int | None = None
    escalation: str | None = None  # signal that finally ended the helper


# --- helper status lines ------------------------------------------------------


@dataclass(frozen=True)
class StatusLine:
    kind: str
    detail: str
    fields: dict[str, str]


def parse_status_line(line: str) -> StatusLine:
    """Parse `kind[: detail] key=value ...` (values may be "quoted")."""
    line = line.strip()
    kind, sep, rest = line.partition(": ")
    if not sep:
        return StatusLine(kind=line, detail="", fields={})
    detail_words: list[str] = []
    fields: dict[str, str] = {}
    i, n = 0, len(rest)
    while i < n:
        while i < n and rest[i] == " ":
            i += 1
        if i >= n:
            break
        start = i
        eq = -1
        while i < n and rest[i] != " ":
            if rest[i] == "=" and eq < 0:
                eq = i
            if rest[i] == '"' and eq >= 0 and i == eq + 1:
                close = rest.find('"', i + 1)
                i = n if close < 0 else close
            i += 1
        token = rest[start:i]
        if eq > start:
            key, value = token[: eq - start], token[eq - start + 1 :]
            if len(value) >= 2 and value[0] == value[-1] == '"':
                value = value[1:-1]
            fields[key] = value
        else:
            detail_words.append(token)
    return StatusLine(kind=kind, detail=" ".join(detail_words), fields=fields)


def _shorten(text: str, limit: int = 60) -> str:
    return text if len(text) <= limit else text[: limit - 1] + "…"


def menu_warning(status: StatusLine) -> str | None:
    """Short menu text for a helper line, or None if it is not worth showing."""
    track = status.fields.get("track")
    if status.kind == "silent":
        who = {"them": "System audio", "me": "Microphone"}.get(track or "", "Audio")
        if "permission?" in status.detail:
            return f"{who} silent — permission?"
        return f"{who} silent"
    if status.kind == "permission":
        return "Waiting for permission…"
    if status.kind == "warning":
        return _shorten(f"Warning: {status.detail}" if status.detail else "Warning")
    if status.kind == "error":
        return _shorten(f"Capture error: {status.detail}" if status.detail else "Capture error")
    return None


# --- working folders ------------------------------------------------------------


def create_recording_folder(root: Path, now: _dt.datetime | None = None) -> Path:
    """Create root/<YYYY-MM-DD_HHMM>, or -2, -3 ... if that already exists."""
    root.mkdir(parents=True, exist_ok=True)
    base = (now or _dt.datetime.now()).strftime("%Y-%m-%d_%H%M")
    n = 1
    while True:
        folder = root / (base if n == 1 else f"{base}-{n}")
        try:
            folder.mkdir()
            return folder
        except FileExistsError:
            n += 1


def track_problems(folder: Path) -> list[str]:
    """Empty if me.wav and them.wav exist and hold more than a WAV header."""
    problems = []
    for name in TRACKS:
        path = folder / name
        try:
            size = path.stat().st_size
        except FileNotFoundError:
            problems.append(f"{name} missing")
            continue
        except OSError as exc:
            problems.append(f"{name}: {exc.strerror or exc}")
            continue
        if size <= WAV_HEADER_BYTES:
            problems.append(f"{name} empty")
    return problems


@dataclass(frozen=True)
class Leftover:
    folder: Path
    tracks: tuple[str, ...]
    capture_status: str | None  # "recording" means the helper never finished


def find_leftovers(root: Path) -> list[Leftover]:
    """Recording folders that still hold audio (e.g. after a crash)."""
    try:
        folders = sorted(p for p in root.iterdir() if p.is_dir())
    except OSError:
        return []
    found = []
    for folder in folders:
        tracks = tuple(name for name in TRACKS if (folder / name).exists())
        if not tracks:
            continue
        status = None
        try:
            status = json.loads((folder / "capture.json").read_text()).get("status")
        except (OSError, ValueError, AttributeError):
            pass
        found.append(Leftover(folder=folder, tracks=tracks, capture_status=status))
    return found


# --- recorder ---------------------------------------------------------------------


EventCallback = Callable[[RecorderEvent], None]


class _Session:
    """One helper run. All mutable fields are guarded by HelperRecorder._lock."""

    def __init__(self, folder: Path, proc: subprocess.Popen) -> None:
        self.folder = folder
        self.proc = proc
        self.started = threading.Event()
        self.stopping = False
        self.done = threading.Event()  # set once the final event was sent
        self.reader: threading.Thread | None = None
        self.finalizer: threading.Thread | None = None
        self.tail: deque[str] = deque(maxlen=20)


class HelperRecorder:
    def __init__(
        self,
        on_event: EventCallback,
        *,
        helper: Path | None = None,
        recordings_dir: Path | None = None,
        start_timeout: float | None = None,
        stop_timeout: float | None = None,
        term_timeout: float | None = None,
        clock: Callable[[], _dt.datetime] | None = None,
    ) -> None:
        self._on_event = on_event
        self._helper = helper
        self._recordings_dir = recordings_dir
        self.start_timeout = config.HELPER_START_TIMEOUT if start_timeout is None else start_timeout
        self.stop_timeout = config.HELPER_STOP_TIMEOUT if stop_timeout is None else stop_timeout
        self.term_timeout = config.HELPER_TERM_TIMEOUT if term_timeout is None else term_timeout
        self._clock = clock or _dt.datetime.now
        self._lock = threading.Lock()
        self._session: _Session | None = None

    # --- public -------------------------------------------------------------

    @property
    def active(self) -> bool:
        """True while a helper process is running or being finalized."""
        with self._lock:
            return self._session is not None

    @property
    def folder(self) -> Path | None:
        with self._lock:
            return self._session.folder if self._session else None

    def start(self) -> Path:
        """Launch the helper. Returns the working folder at once; "started"
        arrives later as an event. Raises RecorderError if it cannot launch."""
        with self._lock:
            if self._session is not None:
                raise RecorderError("Already recording")
            helper = self._helper or config.helper_path()
            if not helper.is_file():
                log.error("helper not found at %s (set %s to override)", helper, config.HELPER_ENV_VAR)
                raise RecorderError("Recorder helper not found")
            if not os.access(helper, os.X_OK):
                log.error("helper at %s is not executable", helper)
                raise RecorderError("Recorder helper not executable")
            root = self._recordings_dir or config.RECORDINGS_DIR
            try:
                folder = create_recording_folder(root, self._clock())
            except OSError as exc:
                log.error("cannot create recording folder under %s: %s", root, exc)
                raise RecorderError("Cannot create recording folder") from exc
            # --parent-pid: the helper finalizes and exits if the app dies.
            cmd = [str(helper), "--out", str(folder), "--parent-pid", str(os.getpid())]
            try:
                proc = subprocess.Popen(
                    cmd,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    bufsize=1,
                    # Own process group: a Ctrl-C in the launching terminal must
                    # not stop the capture behind the app's back.
                    start_new_session=True,
                )
            except OSError as exc:
                log.error("cannot launch helper %s: %s", helper, exc)
                _remove_if_empty(folder)
                raise RecorderError("Recorder helper failed to launch") from exc
            session = _Session(folder, proc)
            self._session = session
            log.info("helper pid %d launched: %s", proc.pid, " ".join(cmd))
            session.reader = threading.Thread(
                target=self._read, args=(session,), name="rec-stderr", daemon=True
            )
            session.reader.start()
            threading.Thread(
                target=self._watch_start, args=(session,), name="rec-start-watch", daemon=True
            ).start()
            return folder

    def stop(self, wait: bool = False, timeout: float | None = None) -> None:
        """Ask the helper to finalize (SIGINT, then SIGTERM, then SIGKILL).
        A "stopped" event follows. With wait=True, block until it was sent."""
        with self._lock:
            session = self._session
            if session is None:
                return
            if not session.stopping:
                session.stopping = True
                session.finalizer = threading.Thread(
                    target=self._finalize,
                    args=(session, "stop requested"),
                    name="rec-finalize",
                    daemon=True,
                )
                session.finalizer.start()
        if wait:
            session.done.wait(timeout)

    # --- threads ------------------------------------------------------------

    def _read(self, session: _Session) -> None:
        proc = session.proc
        assert proc.stderr is not None
        for raw in proc.stderr:
            line = raw.rstrip("\n")
            if not line:
                continue
            session.tail.append(line)
            helper_log.info("[%d] %s", proc.pid, line)
            status = parse_status_line(line)
            with self._lock:
                stopping = session.stopping
            if status.kind == "started":
                session.started.set()
                if not stopping:
                    log.info("helper started recording into %s", session.folder)
                    self._emit(RecorderEvent("started", session.folder))
            elif status.kind == "audio_resumed":
                if not stopping:
                    self._emit(RecorderEvent("warning", session.folder, None))
            else:
                text = menu_warning(status)
                if text and not stopping:
                    self._emit(RecorderEvent("warning", session.folder, text))
        proc.stderr.close()
        rc = proc.wait()
        with self._lock:
            unexpected = not session.stopping
            if unexpected:
                session.stopping = True  # nothing else may finalize this run
        if not unexpected:
            return  # _finalize reports the outcome
        if session.started.is_set():
            log.error(
                "helper pid %d exited unexpectedly (code %s) while recording; audio kept in %s; last lines: %s",
                proc.pid, rc, session.folder, list(session.tail),
            )
            message = f"Recording stopped unexpectedly (code {rc})"
        else:
            log.error(
                "helper pid %d exited before starting (code %s); last lines: %s",
                proc.pid, rc, list(session.tail),
            )
            message = f"Recorder failed to start (code {rc})"
        _remove_if_empty(session.folder)
        self._finish(session, RecorderEvent("failed", session.folder, message, returncode=rc))

    def _watch_start(self, session: _Session) -> None:
        if session.started.wait(self.start_timeout):
            return
        with self._lock:
            if session.stopping:
                return
            session.stopping = True
        log.error(
            "helper pid %d did not report started within %.1f s; stopping it",
            session.proc.pid, self.start_timeout,
        )
        rc, escalation = self._terminate(session)
        _remove_if_empty(session.folder)
        self._finish(
            session,
            RecorderEvent(
                "failed", session.folder, "Recorder did not start",
                returncode=rc, escalation=escalation,
            ),
        )

    def _finalize(self, session: _Session, why: str) -> None:
        log.info("stopping helper pid %d (%s)", session.proc.pid, why)
        rc, escalation = self._terminate(session)
        problems = track_problems(session.folder)
        ok = not problems
        if rc == 3:
            log.warning("helper stop timed out internally; WAV headers may need repair (check_tracks.py --repair)")
        if ok:
            log.info("recording finalized in %s (code %s, %s)", session.folder, rc, escalation)
            message = None
        else:
            log.error(
                "recording in %s unusable (code %s, %s): %s; last lines: %s",
                session.folder, rc, escalation, ", ".join(problems), list(session.tail),
            )
            message = "Recording failed: " + ", ".join(problems)
            if not session.started.is_set():
                _remove_if_empty(session.folder)
        self._finish(
            session,
            RecorderEvent(
                "stopped", session.folder, message,
                ok=ok, returncode=rc, escalation=escalation,
            ),
        )

    def _terminate(self, session: _Session) -> tuple[int | None, str]:
        """SIGINT, wait; SIGTERM, wait; SIGKILL. Returns (returncode, signal used)."""
        proc = session.proc
        steps = (
            (signal.SIGINT, self.stop_timeout),
            (signal.SIGTERM, self.term_timeout),
            (signal.SIGKILL, None),
        )
        used = "none"
        for sig, timeout in steps:
            if proc.poll() is not None:
                break
            used = sig.name
            if sig is not signal.SIGINT:
                log.warning("helper pid %d still running; sending %s", proc.pid, sig.name)
            try:
                proc.send_signal(sig)
            except ProcessLookupError:
                break
            try:
                proc.wait(timeout)
                break
            except subprocess.TimeoutExpired:
                continue
        rc = proc.wait()
        # Let the reader drain the last status lines ("stopped").
        if session.reader is not None and session.reader is not threading.current_thread():
            session.reader.join(5)
        log.info("helper pid %d exited with code %s (last signal: %s)", proc.pid, rc, used)
        return rc, used

    # --- helpers ------------------------------------------------------------

    def _finish(self, session: _Session, event: RecorderEvent) -> None:
        with self._lock:
            if self._session is session:
                self._session = None
        self._emit(event)
        session.done.set()

    def _emit(self, event: RecorderEvent) -> None:
        try:
            self._on_event(event)
        except Exception:
            log.exception("recorder event handler failed for %s", event.kind)


def _remove_if_empty(folder: Path) -> None:
    """Drop a working folder only if nothing was written to it."""
    try:
        folder.rmdir()
    except OSError:
        pass


# --- processing job ---------------------------------------------------------------


class StubJob:
    """Fake processing job: a subprocess that sleeps, then reports done.

    Takes the recording folder so the real job (app.job) can drop in; the fake
    neither reads nor deletes anything in it.

    on_done(returncode) is called from a background thread; the caller must
    hop to the main thread itself.
    """

    def __init__(self, seconds: float, folder: Path | None = None) -> None:
        self.seconds = seconds
        self.folder = folder
        self._proc: subprocess.Popen | None = None

    def start(self, on_done: Callable[[int], None]) -> None:
        self._proc = subprocess.Popen(
            [sys.executable, "-c", f"import time; time.sleep({float(self.seconds)!r})"],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        log.info(
            "stub job: started pid %d (%.1f s) for %s", self._proc.pid, self.seconds, self.folder
        )
        proc = self._proc

        def wait() -> None:
            rc = proc.wait()
            log.info("stub job: pid %d exited %d", proc.pid, rc)
            on_done(rc)

        threading.Thread(target=wait, name="stub-job-wait", daemon=True).start()

    def terminate(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            self._proc.terminate()
