"""Per-meeting worker process: transcribe, then summarize once a template is chosen.

    python -m app.job RECORDING_FOLDER [--template FILE] [--notes-dir DIR] [--parent-pid PID]

Run by the app as a separate process per meeting, so MLX memory is released
when it exits. Progress and results go to stdout as JSON lines (the only
thing ever written to stdout); logging goes to stderr, which the app copies
into its log. State is persisted in RECORDING_FOLDER/job.json (app.jobstate).

    {"event": "stage",    "stage": S}
    {"event": "progress", "stage": "transcribing", "fraction": 0.42, "message": "..."}
    {"event": "output",   "stage": S, "kind": "transcript"|"summary", "path": P, "notes_folder": N, ...}
    {"event": "error",    "stage": "transcribe_failed"|"summary_failed", "error": MENU_TEXT}
    {"event": "exit",     "stage": S, "code": RC, "notes_folder": N, "transcript": P,
                          "summaries": [...], "error": MENU_TEXT|null}

Exit codes: 0 finished (done or awaiting a template), 1 a stage failed,
2 usage error, 143 terminated (SIGTERM or the parent exited; resumable).

Audio is deleted only by transcribe_meeting(), after the transcript has been
written and verified. MEETING_RECORDER_FAKE_STAGES swaps in fake stages for
tests (see _fake_stages); it never loads a model or calls AWS.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import signal
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Sequence, TextIO

from app import config
from app import jobstate as js

log = logging.getLogger("app.job")

FAKE_ENV_VAR = "MEETING_RECORDER_FAKE_STAGES"
EXIT_OK, EXIT_FAILED, EXIT_USAGE, EXIT_TERMINATED = 0, 1, 2, 143

Emit = Callable[[dict], None]
TranscribeFn = Callable[[Path, Path, Callable[[float, str], None]], Path]
SummarizeFn = Callable[[Path, str, Path], Any]  # returns an object with .path, .warnings


class JobTerminated(BaseException):
    """Raised from the SIGTERM handler. BaseException so that no stage's
    `except Exception` (e.g. summarize's error mapping) swallows it."""


# --- default stages ---------------------------------------------------------------


def real_transcribe(folder: Path, out_dir: Path, progress: Callable[[float, str], None]) -> Path:
    from app.transcribe import transcribe_meeting  # heavy: numpy, mlx on first chunk

    return transcribe_meeting(folder, out_dir, progress_callback=progress)


def real_summarize(transcript: Path, template: str, out_dir: Path) -> Any:
    from app.summarize import summarize_meeting

    return summarize_meeting(transcript, template, out_dir)


def transcribe_menu_text(exc: BaseException) -> str:
    name = exc.__class__.__name__
    if name == "FolderLocked":
        return "Transcription already running elsewhere"
    if name == "WavFormatError":
        return "Audio unreadable: audio kept, see the log"
    if isinstance(exc, MemoryError):
        return "Out of memory transcribing: audio kept"
    if isinstance(exc, OSError):
        return "Disk error transcribing: audio kept, see the log"
    return "Transcription failed: audio kept, see the log"


def meeting_start(folder: Path) -> datetime:
    try:
        from app.transcribe import meeting_start as _start

        return _start(folder, [folder / n for n in js.AUDIO_NAMES])
    except Exception:  # noqa: BLE001 - naming must never fail the job
        log.warning("could not determine start time of %s; using now", folder, exc_info=True)
        return datetime.now()


# --- orchestration ----------------------------------------------------------------


def _notes_folder(folder: Path, state: js.JobState, notes_root: Path) -> Path:
    """The meeting's notes folder, allocated (and created) on first use."""
    if state.notes_folder:
        path = Path(state.notes_folder)
        path.mkdir(parents=True, exist_ok=True)
        return path
    path = js.allocate_notes_folder(notes_root, meeting_start(folder))
    js.update_state(folder, notes_folder=str(path))
    log.info("notes folder for %s: %s", folder.name, path)
    return path


def _rmdir_if_empty(path: Path) -> None:
    try:
        path.rmdir()
    except OSError:
        pass


def run_job(
    folder: str | Path,
    template: str | None = None,
    *,
    notes_root: str | Path | None = None,
    transcribe_fn: TranscribeFn | None = None,
    summarize_fn: SummarizeFn | None = None,
    emit: Emit | None = None,
) -> int:
    """Bring one meeting as far as it can go; returns the exit code."""
    folder = Path(folder)
    transcribe_fn = transcribe_fn or real_transcribe
    summarize_fn = summarize_fn or real_summarize
    send = emit or (lambda event: None)
    root = Path(notes_root).expanduser() if notes_root else config.notes_dir()

    def event(name: str, stage: str, /, **fields: Any) -> None:
        send({"event": name, "stage": stage, **fields})

    def finish(code: int) -> int:
        s = js.read_state(folder) or js.JobState()
        event("exit", s.stage, code=code, notes_folder=s.notes_folder, transcript=s.transcript,
              summaries=s.summaries, error=s.error)
        return code

    if not folder.is_dir():
        log.error("no such recording folder: %s", folder)
        send({"event": "exit", "stage": js.TRANSCRIBE_FAILED, "code": EXIT_USAGE,
              "error": "Recording folder missing", "notes_folder": None, "transcript": None,
              "summaries": []})
        return EXIT_USAGE

    state = js.update_state(folder, **({"template": template} if template else {}))

    # --- stage 1: transcript (resumes from partial.jsonl) ---------------------------
    if js.has_audio(folder) or not state.transcript_ok:
        if not js.has_audio(folder):
            state = js.update_state(folder, stage=js.TRANSCRIBE_FAILED,
                                    error="No audio and no transcript")
            event("error", state.stage, error=state.error)
            return finish(EXIT_FAILED)
        if js.capture_status(folder) == "recording":
            js.repair_wav_headers(folder)  # helper crashed before finalizing
        notes: Path | None = None
        try:
            notes = _notes_folder(folder, state, root)
            js.update_state(folder, stage=js.TRANSCRIBING, error=None)
            event("stage", js.TRANSCRIBING, notes_folder=str(notes))

            def progress(fraction: float, message: str) -> None:
                event("progress", js.TRANSCRIBING, fraction=round(float(fraction), 4),
                      message=message)

            transcript = Path(transcribe_fn(folder, notes, progress))
        except JobTerminated:
            log.warning("terminated while transcribing %s; it resumes next time", folder)
            js.update_state(folder, stage=js.QUEUED)
            return finish(EXIT_TERMINATED)
        except Exception as exc:  # noqa: BLE001 - every failure becomes a menu line
            log.exception("transcription of %s failed; audio kept", folder)
            if notes is not None:
                _rmdir_if_empty(notes)
            state = js.update_state(folder, stage=js.TRANSCRIBE_FAILED,
                                    error=transcribe_menu_text(exc))
            event("error", state.stage, error=state.error)
            return finish(EXIT_FAILED)
        if js.has_audio(folder):
            log.warning("audio still present after transcription of %s", folder)
        state = js.update_state(folder, transcript=str(transcript),
                                stage=js.AWAITING_TEMPLATE, error=None)
        event("output", state.stage, kind="transcript", path=str(transcript),
              notes_folder=state.notes_folder)

    # --- stage 2: summary, for as long as a template is waiting ------------------
    transcript = Path(state.transcript)
    notes = Path(state.notes_folder) if state.notes_folder else transcript.parent
    while True:
        state = js.read_state(folder) or js.JobState()  # the app may have set one
        chosen = state.template
        if not chosen:
            stage = js.DONE if state.summaries else js.AWAITING_TEMPLATE
            if state.stage != stage:
                state = js.update_state(folder, stage=stage)
            event("stage", stage)
            return finish(EXIT_OK)
        js.update_state(folder, stage=js.SUMMARIZING, error=None)
        event("stage", js.SUMMARIZING, template=chosen)
        try:
            result = summarize_fn(transcript, chosen, notes)
        except JobTerminated:
            log.warning("terminated while summarizing %s", folder)
            js.update_state(folder, stage=js.SUMMARY_FAILED, error="Summary interrupted")
            return finish(EXIT_TERMINATED)
        except Exception as exc:  # noqa: BLE001
            text = getattr(exc, "menu_text", None) or "Summary failed: see the log"
            log.error("summary of %s with %s failed: %s", folder, chosen, exc,
                      exc_info=not hasattr(exc, "menu_text"))
            state = js.update_state(folder, stage=js.SUMMARY_FAILED, error=text)
            event("error", state.stage, error=text)
            return finish(EXIT_FAILED)
        path = str(result.path)
        warnings = list(getattr(result, "warnings", []) or [])

        def record(s: js.JobState) -> None:
            if path not in s.summaries:
                s.summaries.append(path)
            s.last_template = chosen
            if s.template == chosen:  # a different pick meanwhile runs next
                s.template = None
            s.stage = js.DONE
            s.error = warnings[0] if warnings else None

        state = js.update_state(folder, record)
        event("output", state.stage, kind="summary", path=path, template=chosen,
              warnings=warnings, notes_folder=str(notes))


# --- fake stages (tests) ----------------------------------------------------------


def _fake_stages(spec: str) -> tuple[TranscribeFn, SummarizeFn]:
    """MEETING_RECORDER_FAKE_STAGES = comma list of: ok, transcribe_fail,
    summary_fail, slow. The fake transcription runs the real
    transcribe_meeting (so the verified-delete path is the real one) with an
    energy VAD and a canned Whisper; the fake summary writes summary.md."""
    flags = {f.strip() for f in spec.split(",") if f.strip()}
    delay = 2.0 if "slow" in flags else 0.0

    def transcribe(folder: Path, out_dir: Path, progress: Callable[[float, str], None]) -> Path:
        import numpy as np

        from app.transcribe import transcribe_meeting
        from app.transcribe_audio import FRAME_SAMPLES

        def vad(audio):
            n = -(-len(audio) // FRAME_SAMPLES)
            buf = np.zeros(n * FRAME_SAMPLES, np.float32)
            buf[: len(audio)] = audio
            rms = np.sqrt((buf.reshape(n, FRAME_SAMPLES) ** 2).mean(axis=1))
            return [0.95 if r > 0.01 else 0.02 for r in rms]

        calls = []

        def whisper(audio, *, model, initial_prompt):
            calls.append(1)
            if delay:
                time.sleep(delay)
            if "transcribe_fail" in flags:
                raise RuntimeError("fake Whisper failure")
            dur = len(audio) / 16000
            return {"segments": [{"start": 0.1, "end": max(0.2, dur - 0.1),
                                  "text": f" fake chunk {len(calls)}",
                                  "no_speech_prob": 0.01, "avg_logprob": -0.2}]}

        return transcribe_meeting(folder, out_dir, progress_callback=progress,
                                  vocabulary_path=None, transcriber=whisper, vad=vad)

    def summarize(transcript: Path, template: str, out_dir: Path) -> Any:
        if delay:
            time.sleep(delay)
        if "summary_fail" in flags:
            from app.summarize import SummaryError

            raise SummaryError("Fake Bedrock failure: retry later", "fake")
        path = Path(out_dir) / "summary.md"
        path.write_text(f"# Fake summary\n\n> Template: {Path(template).name}\n", encoding="utf-8")
        return SimpleNamespace(path=path, warnings=[])

    return transcribe, summarize


# --- process entry point ----------------------------------------------------------


def _protocol_stream() -> TextIO:
    """A private copy of stdout for the JSON lines; fd 1 then points at
    stderr, so nothing a library prints can corrupt the protocol."""
    sys.stdout.flush()
    out = os.fdopen(os.dup(1), "w", encoding="utf-8", buffering=1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    return out


def _watch_parent(pid: int) -> None:
    def loop() -> None:
        while True:
            time.sleep(1.0)
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                log.warning("parent pid %d exited; stopping", pid)
                os.kill(os.getpid(), signal.SIGTERM)
                return
            except PermissionError:
                pass

    threading.Thread(target=loop, name="parent-watch", daemon=True).start()


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m app.job", description=__doc__.split("\n\n")[0])
    p.add_argument("folder", help="recording working folder (me.wav, them.wav, job.json)")
    p.add_argument("--template", help="template file to summarize with")
    p.add_argument("--notes-dir", help="notes root (default: NOTES_DIR from settings.env)")
    p.add_argument("--parent-pid", type=int, help="stop cleanly if this process exits")
    args = p.parse_args(argv)

    logging.basicConfig(level=logging.INFO, stream=sys.stderr,
                        format="%(levelname)s %(name)s: %(message)s")
    proto = _protocol_stream()
    lock = threading.Lock()

    def emit(event: dict) -> None:
        line = json.dumps(event, ensure_ascii=False)
        with lock:
            try:
                proto.write(line + "\n")
                proto.flush()
            except (BrokenPipeError, OSError, ValueError):
                pass  # parent gone: keep working, job.json still records state

    def on_term(signum, frame):
        signal.signal(signal.SIGTERM, signal.SIG_IGN)  # one JobTerminated only
        raise JobTerminated()

    signal.signal(signal.SIGTERM, on_term)
    signal.signal(signal.SIGPIPE, signal.SIG_IGN)
    if args.parent_pid:
        _watch_parent(args.parent_pid)

    kwargs: dict[str, Any] = {}
    fake = os.environ.get(FAKE_ENV_VAR, "").strip()
    if fake:
        log.warning("%s=%s: using fake stages", FAKE_ENV_VAR, fake)
        kwargs["transcribe_fn"], kwargs["summarize_fn"] = _fake_stages(fake)
    log.info("job pid %d for %s", os.getpid(), args.folder)
    try:
        return run_job(args.folder, args.template, notes_root=args.notes_dir, emit=emit, **kwargs)
    except JobTerminated:
        return EXIT_TERMINATED
    except Exception:  # noqa: BLE001
        log.exception("job crashed")
        return EXIT_FAILED


if __name__ == "__main__":
    sys.exit(main())
