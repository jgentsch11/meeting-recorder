"""App-side processing queue: one job process at a time, meetings queue up.

Pure Python (no AppKit), thread-safe. The app calls it from background
threads and gets told about changes through `on_change()`, which it forwards
to the main thread with AppHelper.callAfter. The heavy work happens in
`python -m app.job` processes started by a launcher:

    launcher(folder, template, on_event, on_exit) -> handle with .terminate(timeout)

on_event(dict) receives the job's JSON lines, on_exit(returncode) is called
once, after the last event. SubprocessLauncher is the real one; tests inject
an in-process launcher with fake stages.
"""

from __future__ import annotations

import json
import logging
import os
import signal
import subprocess
import threading
import time
from collections import deque
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Callable, Iterable, Protocol

from app import config
from app import jobstate as js

log = logging.getLogger("app.pipeline")
job_log = logging.getLogger("app.job.proc")


class JobHandle(Protocol):
    def terminate(self, timeout: float) -> None: ...


Launcher = Callable[[Path, "str | None", Callable[[dict], None], Callable[[int], None]], JobHandle]


@dataclass
class Meeting:
    folder: Path
    label: str
    stage: str
    template: str | None = None
    notes_folder: str | None = None
    transcript: str | None = None
    summaries: list[str] = field(default_factory=list)
    error: str | None = None
    fraction: float | None = None
    running: bool = False
    queued: bool = False

    @property
    def failed(self) -> bool:
        return self.stage in js.FAILED

    def status_text(self) -> str:
        """Short text for the menu, e.g. 'Transcribing 42%'."""
        if self.stage == js.TRANSCRIBING and self.running:
            pct = f" {int((self.fraction or 0) * 100)}%"
            return f"Transcribing{pct}"
        if self.stage == js.SUMMARIZING and self.running:
            return "Summarizing…"
        if self.stage == js.TRANSCRIBE_FAILED:
            return "Transcription failed"
        if self.stage == js.SUMMARY_FAILED:
            return "Summary failed"
        if self.stage in (js.QUEUED, js.TRANSCRIBING):
            return "Waiting to transcribe"
        if self.template and (self.queued or self.running):
            return "Summary queued"
        if self.stage == js.DONE:
            return "Done"
        return "Choose a template"


def _template_name(path: str | None) -> str:
    return Path(path).stem if path else ""


class Pipeline:
    def __init__(
        self,
        recordings_dir: Path,
        launcher: Launcher,
        *,
        notes_root: Callable[[], Path] | None = None,
        on_change: Callable[[], None] | None = None,
        fresh_seconds: float = config.FRESH_RECORDING_SECONDS,
    ) -> None:
        self.recordings_dir = Path(recordings_dir)
        self._launcher = launcher
        self._notes_root = notes_root or config.notes_dir
        self._on_change = on_change or (lambda: None)
        self.fresh_seconds = fresh_seconds
        self._lock = threading.RLock()
        self._meetings: dict[Path, Meeting] = {}
        self._queue: deque[Path] = deque()
        self._current: Path | None = None
        self._handle: JobHandle | None = None
        self._closed = False
        self._idle = threading.Event()
        self._idle.set()
        self.last_message: str | None = None  # e.g. the last summary warning
        # A job ended failed and the user has not looked at the menu since.
        self.failure_unseen = False

    # --- views ------------------------------------------------------------------

    def snapshot(self) -> list[Meeting]:
        with self._lock:
            return [replace(m, summaries=list(m.summaries))
                    for _, m in sorted(self._meetings.items(), key=lambda kv: kv[0].name)]

    @property
    def busy(self) -> bool:
        with self._lock:
            return self._current is not None or bool(self._queue)

    @property
    def running(self) -> bool:
        with self._lock:
            return self._current is not None

    def current(self) -> Meeting | None:
        with self._lock:
            m = self._meetings.get(self._current) if self._current else None
            return replace(m) if m else None

    def recent_finished(self, limit: int = 5) -> list[Path]:
        """Newest notes folders with a transcript and no unfinished meeting."""
        root = self._notes_root()
        with self._lock:
            active = {Path(m.notes_folder) for m in self._meetings.values() if m.notes_folder}
        try:
            names = sorted((p for p in root.iterdir()
                            if p.is_dir() and js.is_notes_folder_name(p.name)),
                           key=lambda p: p.name, reverse=True)
        except OSError:
            return []
        out = []
        for p in names:
            if p not in active and (p / "transcript.md").is_file():
                out.append(p)
                if len(out) >= limit:
                    break
        return out

    # --- actions (any thread) ---------------------------------------------------------

    def add_recording(self, folder: Path) -> None:
        """A recording stopped: queue its transcription at once."""
        folder = Path(folder)
        state = js.update_state(folder, stage=js.QUEUED, error=None)
        with self._lock:
            self._register(folder, state)
            self._enqueue(folder)
        log.info("queued %s for transcription", folder.name)
        self._changed()
        self._pump()

    def choose_template(self, folder: Path, template: str) -> None:
        """Record the template; the summary runs once the transcript exists."""
        folder = Path(folder)
        state = js.update_state(folder, template=str(template))
        with self._lock:
            m = self._register(folder, state)
            log.info("template %s chosen for %s (stage %s)", _template_name(template),
                     folder.name, m.stage)
            if folder == self._current:
                pass  # the job re-reads job.json after transcribing / summarizing
            elif m.stage in (js.AWAITING_TEMPLATE, js.DONE, js.SUMMARY_FAILED) and state.transcript_ok:
                m.error = None
                self._enqueue(folder)
        self._changed()
        self._pump()

    def summarize_again(self, notes_folder: Path, template: str) -> None:
        """Summarize a finished meeting with another template. A working folder
        is re-created for it, so it goes through the same job and state file."""
        notes_folder = Path(notes_folder)
        with self._lock:
            existing = next((f for f, m in self._meetings.items()
                             if m.notes_folder and Path(m.notes_folder) == notes_folder), None)
        if existing is not None:
            self.choose_template(existing, template)
            return
        transcript = notes_folder / "transcript.md"
        if not transcript.is_file():
            self.last_message = "Transcript missing: cannot summarize"
            self._changed()
            return
        folder = self.recordings_dir / notes_folder.name
        folder.mkdir(parents=True, exist_ok=True)
        summaries = sorted(str(p) for p in notes_folder.glob("summary*.md"))
        js.update_state(folder, stage=js.AWAITING_TEMPLATE, notes_folder=str(notes_folder),
                        transcript=str(transcript), summaries=summaries, error=None)
        self.choose_template(folder, template)

    def acknowledge_failure(self) -> None:
        """The user opened the menu: drop the 'last job failed' icon state."""
        if self.failure_unseen:
            self.failure_unseen = False
            self._changed()

    def skip_summary(self, folder: Path) -> bool:
        """Finish an awaiting meeting without a summary: the transcript stays in
        its notes folder, the working folder is removed. False if not awaiting."""
        folder = Path(folder)
        skipped = []

        def mutate(state: js.JobState) -> None:
            # Re-checked under the job.json lock: a template may just have been picked.
            if state.stage == js.AWAITING_TEMPLATE and not state.template:
                state.stage = js.DONE
                state.error = None
                skipped.append(True)

        with self._lock:
            m = self._meetings.get(folder)
            if (m is None or folder == self._current or m.queued or m.template
                    or m.stage != js.AWAITING_TEMPLATE):
                return False
            js.update_state(folder, mutate)
            if not skipped:
                return False
            self._meetings.pop(folder, None)
        log.info("summary skipped for %s", folder.name)
        js.cleanup_working_folder(folder)
        self._changed()
        return True

    def retry(self, folder: Path) -> None:
        folder = Path(folder)
        self.failure_unseen = False
        with self._lock:
            m = self._meetings.get(folder)
            if m is None or folder == self._current:
                return
            m.error = None
            m.stage = js.QUEUED if m.stage == js.TRANSCRIBE_FAILED else js.SUMMARIZING
            self._enqueue(folder)
        log.info("retry %s", folder.name)
        self._changed()
        self._pump()

    def resume(self, exclude: Callable[[], Iterable[Path]] = lambda: ()) -> list[js.Resume]:
        """Launch-time scan of the working folders (run off the main thread)."""
        try:
            folders = sorted(p for p in self.recordings_dir.iterdir() if p.is_dir())
        except OSError:
            return []
        done: list[js.Resume] = []
        deadline = time.monotonic() + self.fresh_seconds
        pending = folders
        while pending:
            waiting = []
            for folder in pending:
                if folder in set(exclude()):
                    continue
                r = js.classify(folder, fresh_seconds=self.fresh_seconds)
                if r.action == js.WAIT and time.monotonic() < deadline:
                    waiting.append(folder)
                    continue
                if r.action == js.WAIT:
                    r = js.Resume(folder, js.TRANSCRIBE, r.state)
                self._apply_resume(r)
                done.append(r)
            pending = waiting
            if pending:
                log.info("waiting for %d recording(s) still being finalized", len(pending))
                time.sleep(1.0)
        self._changed()
        self._pump()
        return done

    def shutdown(self, timeout: float = config.JOB_TERM_TIMEOUT) -> None:
        """Stop accepting work and terminate the running job (it resumes on
        the next launch). Blocks until the job process has exited."""
        with self._lock:
            self._closed = True
            self._queue.clear()
            handle, current = self._handle, self._current
        if handle is not None:
            log.info("terminating job for %s", current.name if current else "?")
            handle.terminate(timeout)
            self._idle.wait(timeout + 5)

    def wait_idle(self, timeout: float | None = None) -> bool:
        """Tests: wait until no job runs and the queue is empty."""
        end = None if timeout is None else time.monotonic() + timeout
        while True:
            with self._lock:
                if self._current is None and not self._queue and self._idle.is_set():
                    return True
            if end is not None and time.monotonic() > end:
                return False
            time.sleep(0.01)

    # --- internals ------------------------------------------------------------------

    def _changed(self) -> None:
        try:
            self._on_change()
        except Exception:  # noqa: BLE001
            log.exception("on_change failed")

    def _register(self, folder: Path, state: js.JobState) -> Meeting:
        m = self._meetings.get(folder)
        if m is None:
            m = Meeting(folder, js.meeting_label(folder.name), state.stage)
            self._meetings[folder] = m
        m.stage = state.stage
        m.template = state.template
        m.notes_folder = state.notes_folder
        m.transcript = state.transcript
        m.summaries = list(state.summaries)
        m.error = state.error
        return m

    def _enqueue(self, folder: Path) -> None:
        if self._closed or folder == self._current or folder in self._queue:
            return
        self._queue.append(folder)
        self._meetings[folder].queued = True

    def _apply_resume(self, r: js.Resume) -> None:
        with self._lock:
            if r.folder in self._meetings:
                return  # already known (recorded after launch): leave it alone
        log.info("resume %s: %s (stage %s)", r.folder.name, r.action,
                 r.state.stage if r.state else "-")
        if r.action == js.CLEANUP:
            js.cleanup_working_folder(r.folder)
            return
        if r.action == js.TRANSCRIBE:
            state = js.update_state(r.folder, stage=js.QUEUED, error=None)
            with self._lock:
                self._register(r.folder, state)
                self._enqueue(r.folder)
            return
        if r.action in (js.RETRY, js.SUMMARIZE):
            state = js.update_state(
                r.folder, stage=js.SUMMARY_FAILED,
                error=(r.state.error if r.state and r.state.stage == js.SUMMARY_FAILED
                       else None) or "Summary interrupted")
        else:  # AWAITING
            state = r.state or js.JobState(stage=js.AWAITING_TEMPLATE)
        with self._lock:
            self._register(r.folder, state)

    def _pump(self) -> None:
        with self._lock:
            if self._closed or self._current is not None or not self._queue:
                return
            folder = self._queue.popleft()
            m = self._meetings[folder]
            m.queued = False
            m.running = True
            m.fraction = None
            self._current = folder
            self._idle.clear()
            template = m.template
        log.info("starting job for %s", folder.name)
        try:
            handle = self._launcher(folder, template, lambda ev: self._on_event(folder, ev),
                                    lambda rc: self._on_exit(folder, rc))
        except Exception:  # noqa: BLE001
            log.exception("cannot start job for %s", folder)
            self._on_exit(folder, -1, launch_failed=True)
            return
        with self._lock:
            if self._current == folder:
                self._handle = handle
        self._changed()

    def _on_event(self, folder: Path, ev: dict) -> None:
        with self._lock:
            m = self._meetings.get(folder)
            if m is None:
                return
            stage = ev.get("stage")
            if stage in js.STAGES:
                m.stage = stage
            kind = ev.get("event")
            if kind == "progress":
                try:
                    m.fraction = float(ev.get("fraction") or 0.0)
                except (TypeError, ValueError):
                    pass
            elif kind == "error":
                m.error = str(ev.get("error") or "Failed: see the log")
            elif kind == "output":
                if ev.get("notes_folder"):
                    m.notes_folder = str(ev["notes_folder"])
                if ev.get("kind") == "transcript":
                    m.transcript = ev.get("path")
                elif ev.get("kind") == "summary":
                    m.summaries.append(str(ev.get("path")))
                    warnings = ev.get("warnings") or []
                    if warnings:
                        self.last_message = f"{m.label}: {warnings[0]}"
            elif kind == "stage" and ev.get("notes_folder"):
                m.notes_folder = str(ev["notes_folder"])
        self._changed()

    def _on_exit(self, folder: Path, rc: int, *, launch_failed: bool = False) -> None:
        with self._lock:
            closed = self._closed
            m = self._meetings.get(folder)
        log.info("job for %s exited with code %s", folder.name, rc)
        state = js.read_state(folder) or js.JobState()
        if not closed and state.stage in (js.QUEUED, js.TRANSCRIBING, js.SUMMARIZING):
            # The job died without recording an outcome (crash, kill, no launch).
            failed = js.SUMMARY_FAILED if state.stage == js.SUMMARIZING else js.TRANSCRIBE_FAILED
            what = "Job could not start" if launch_failed else f"Job crashed (code {rc})"
            state = js.update_state(folder, stage=failed, error=f"{what}: see the log")
        if not closed and state.stage in js.FAILED:
            self.failure_unseen = True
        finished = state.stage == js.DONE and not state.template and not js.has_audio(folder)
        if finished:
            js.cleanup_working_folder(folder)
        with self._lock:
            self._current = None
            self._handle = None
            if m is not None:
                m.running = False
                self._register(folder, state)
                if finished:
                    self._meetings.pop(folder, None)
                elif not closed and not m.failed and state.transcript_ok and state.template:
                    self._enqueue(folder)  # a template was picked as the job ended
            self._idle.set()
        self._changed()
        self._pump()


# --- real launcher ------------------------------------------------------------------


class SubprocessJob:
    def __init__(self, proc: subprocess.Popen) -> None:
        self.proc = proc

    def terminate(self, timeout: float) -> None:
        proc = self.proc
        if proc.poll() is not None:
            return
        try:
            proc.send_signal(signal.SIGTERM)
            proc.wait(timeout)
        except subprocess.TimeoutExpired:
            log.warning("job pid %d ignored SIGTERM; killing it", proc.pid)
            proc.kill()
            proc.wait()
        except ProcessLookupError:
            pass


class SubprocessLauncher:
    """Runs `python -m app.job FOLDER [--template T] --parent-pid PID` (in the
    .app: `<bundle executable> --job FOLDER ...`, see config.job_command)."""

    def __init__(self, python: str | None = None, extra_env: dict[str, str] | None = None,
                 extra_args: list[str] | None = None) -> None:
        self.command = [python, "-m", "app.job"] if python else config.job_command()
        self.extra_env = extra_env or {}
        self.extra_args = extra_args or []

    def __call__(self, folder: Path, template: str | None,
                 on_event: Callable[[dict], None], on_exit: Callable[[int], None]) -> SubprocessJob:
        cmd = [*self.command, str(folder), "--parent-pid", str(os.getpid()),
               *self.extra_args]
        if template:
            cmd += ["--template", template]
        env = dict(os.environ)
        env["PYTHONPATH"] = os.pathsep.join(
            [str(config.PROJECT_ROOT), *filter(None, [env.get("PYTHONPATH")])])
        env.setdefault("PYTHONUNBUFFERED", "1")
        env.setdefault("TQDM_DISABLE", "1")
        env.update(self.extra_env)
        proc = subprocess.Popen(
            cmd, cwd=str(config.PROJECT_ROOT), env=env,
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, encoding="utf-8", errors="replace", bufsize=1,
            start_new_session=True,  # a terminal Ctrl-C must not kill it behind our back
        )
        log.info("job pid %d: %s", proc.pid, " ".join(cmd))

        def read_stdout() -> None:
            assert proc.stdout is not None
            for line in proc.stdout:
                line = line.strip()
                if not line:
                    continue
                try:
                    event = json.loads(line)
                except ValueError:
                    job_log.warning("[%d] non-protocol stdout: %s", proc.pid, line[:200])
                    continue
                if isinstance(event, dict):
                    try:
                        on_event(event)
                    except Exception:  # noqa: BLE001
                        log.exception("job event handler failed")

        def read_stderr() -> None:
            assert proc.stderr is not None
            for line in proc.stderr:
                line = line.rstrip()
                if line:
                    job_log.info("[%d] %s", proc.pid, line[:2000])

        out = threading.Thread(target=read_stdout, name="job-stdout", daemon=True)
        err = threading.Thread(target=read_stderr, name="job-stderr", daemon=True)
        out.start()
        err.start()

        def wait() -> None:
            rc = proc.wait()
            out.join(10)
            err.join(10)
            on_exit(rc)

        threading.Thread(target=wait, name="job-wait", daemon=True).start()
        return SubprocessJob(proc)

