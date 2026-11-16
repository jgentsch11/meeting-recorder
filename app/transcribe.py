"""Step 3: local transcription of a recorded meeting folder.

    python -m app.transcribe FOLDER [--out DIR] [--model large-v3|turbo|REPO] [--keep-audio]
    python -m app.transcribe --me me.wav --them them.wav --out out/ --keep-audio

FOLDER holds me.wav and them.wav (16 kHz mono int16, same t0). The result is
FOLDER/transcript.md (or DIR/transcript.md). Audio is deleted only after the
transcript is written, fsynced, re-read and verified. Exit code is non-zero on
any failure, and the audio is then kept.

The app calls `transcribe_meeting()` from its job process.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sys
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Callable, Iterator, Protocol, Sequence

import numpy as np

from app import config
from app import transcribe_audio as ta
from app import transcribe_filters as tf
from app import transcribe_merge as tm
from app.transcribe_audio import Span

log = logging.getLogger("app.transcribe")

PROJECT_ROOT = config.PROJECT_ROOT
VOCABULARY_FILE = config.VOCABULARY_FILE

ME_WAV, THEM_WAV = "me.wav", "them.wav"
PARTIAL_FILE = "partial.jsonl"
CAPTURE_FILE = "capture.json"
LOCK_FILE = ".transcribe.lock"
TRANSCRIPT_FILE = "transcript.md"

DEFAULT_MODEL = "mlx-community/whisper-large-v3-mlx"
MODEL_ALIASES = {
    "large-v3": DEFAULT_MODEL,
    "turbo": "mlx-community/whisper-large-v3-turbo",
    "large-v3-turbo": "mlx-community/whisper-large-v3-turbo",
}

WHISPER_OPTIONS = dict(
    language="en",
    word_timestamps=True,
    temperature=(0.0, 0.2, 0.4, 0.6, 0.8, 1.0),
    condition_on_previous_text=False,
    compression_ratio_threshold=2.4,
    logprob_threshold=-1.0,
    no_speech_threshold=0.6,
    hallucination_silence_threshold=2.0,
)

# A track with at least this much VAD speech must yield some Whisper output,
# otherwise something is wrong and the audio is kept.
MIN_SPEECH_FOR_OUTPUT = 10.0

ProgressCallback = Callable[[float, str], None]


class Transcriber(Protocol):
    def __call__(self, audio: np.ndarray, *, model: str, initial_prompt: str | None) -> dict: ...


class TranscriptionError(RuntimeError):
    pass


class FolderLocked(TranscriptionError):
    pass


def resolve_model(name: str | None) -> str:
    if not name:
        return DEFAULT_MODEL
    return MODEL_ALIASES.get(name, name)


def whisper_transcriber(audio: np.ndarray, *, model: str, initial_prompt: str | None) -> dict:
    import mlx_whisper  # heavy import, only in the job process

    return mlx_whisper.transcribe(
        audio, path_or_hf_repo=model, initial_prompt=initial_prompt, **WHISPER_OPTIONS
    )


# --- lock ----------------------------------------------------------------------


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


@contextmanager
def folder_lock(folder: Path) -> Iterator[None]:
    """Exclusive per-folder lock file holding the owner's pid. A lock left by
    a dead process is taken over."""
    path = folder / LOCK_FILE
    for _ in range(2):
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        except FileExistsError:
            try:
                pid = int(path.read_text().strip() or 0)
            except (OSError, ValueError):
                pid = 0
            if pid and pid != os.getpid() and _pid_alive(pid):
                raise FolderLocked(f"{folder} is being transcribed by pid {pid}")
            log.warning("removing stale lock %s (pid %s)", path, pid)
            path.unlink(missing_ok=True)
            continue
        with os.fdopen(fd, "w") as f:
            f.write(str(os.getpid()))
        break
    else:
        raise FolderLocked(f"could not take lock {path}")
    try:
        yield
    finally:
        path.unlink(missing_ok=True)


# --- resume store ------------------------------------------------------------


class PartialStore:
    """Append-only JSONL of finished chunks. One line per chunk; a truncated
    last line (crash mid-write) is ignored."""

    def __init__(self, path: Path):
        self.path = path
        self.done: dict[tuple, list[dict]] = {}
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                try:
                    rec = json.loads(line)
                    self.done[self.key(rec["model"], rec["track"], rec["start"], rec["end"])] = rec[
                        "segments"
                    ]
                except (ValueError, KeyError, TypeError):
                    log.warning("skipping unreadable line in %s", path.name)

    @staticmethod
    def key(model: str, track: str, start: float, end: float) -> tuple:
        return (model, track, round(start, 2), round(end, 2))

    def get(self, model: str, track: str, span: Span) -> list[dict] | None:
        return self.done.get(self.key(model, track, span.start, span.end))

    def append(self, model: str, track: str, span: Span, segments: list[dict]) -> None:
        rec = {"model": model, "track": track, "start": span.start, "end": span.end,
               "segments": segments}
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())
        self.done[self.key(model, track, span.start, span.end)] = segments


# --- per-track work -------------------------------------------------------------


def _overlap(start: float, end: float, spans: Sequence[Span]) -> float:
    return sum(max(0.0, min(end, s.end) - max(start, s.start)) for s in spans)


def segments_from_raw(
    speaker: str,
    raw: Sequence[dict],
    speech: Sequence[Span],
    vocab: tf.Vocabulary,
    prompt: str | None,
) -> list[tm.Segment]:
    """Apply the post-filters to offset Whisper segments of one track."""
    out = []
    for seg in raw:
        text = seg.get("text", "")
        why = None
        if tf.is_hallucination(text):
            why = "hallucination"
        elif tf.is_prompt_echo(text, prompt):
            why = "prompt echo"
        elif tf.is_low_confidence_silence(seg, _overlap(seg["start"], seg["end"], speech)):
            why = "low confidence / outside speech"
        if why:
            log.info("%s drop [%.2f-%.2f] %s: %r", speaker, seg["start"], seg["end"], why, text[:80])
            continue
        cleaned = tf.clean_text(text, vocab)
        if not tm.normalize(cleaned):
            continue
        words = seg.get("words") or []
        start = words[0]["start"] if words else seg["start"]
        end = words[-1]["end"] if words else seg["end"]
        out.append(tm.Segment(speaker, round(start, 3), round(max(end, start), 3), cleaned))
    return out


class _Track:
    def __init__(self, name: str, speaker: str, path: Path | None):
        self.name, self.speaker, self.path = name, speaker, path
        self.audio = np.zeros(0, dtype=np.float32)
        self.speech: list[Span] = []
        self.chunks: list[Span] = []
        self.raw: list[dict] = []

    @property
    def duration(self) -> float:
        return len(self.audio) / ta.SAMPLE_RATE


# --- writing and deleting -----------------------------------------------------


def write_verified(path: Path, content: str, expected_segments: int) -> None:
    """temp file + fsync + os.replace, then re-read and check."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(content)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    try:
        dfd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(dfd)
        finally:
            os.close(dfd)
    except OSError:
        pass
    back = path.read_text(encoding="utf-8")
    if not back.strip() or back != content:
        raise TranscriptionError(f"{path} did not read back as written")
    if not back.startswith("# Meeting"):
        raise TranscriptionError(f"{path} has no header")
    found = tm.count_segment_lines(back)
    if found != expected_segments:
        raise TranscriptionError(f"{path}: expected {expected_segments} segments, found {found}")
    if expected_segments == 0 and tm.NO_SPEECH not in back:
        raise TranscriptionError(f"{path}: empty transcript without no-speech marker")


def delete_working_files(paths: Sequence[Path]) -> None:
    """Permanent delete (not Trash): no audio is kept once transcribed."""
    for p in paths:
        try:
            p.unlink()
            log.info("deleted %s", p)
        except FileNotFoundError:
            pass


def meeting_start(folder: Path, audio_paths: Sequence[Path]) -> datetime:
    """Recording start: capture.json, else the folder name, else file time."""
    cap = folder / CAPTURE_FILE
    if cap.exists():
        try:
            data = json.loads(cap.read_text(encoding="utf-8"))
            for key in ("started_at", "start", "start_time", "started"):
                if isinstance(data.get(key), str):
                    return datetime.fromisoformat(data[key]).astimezone().replace(tzinfo=None)
                if isinstance(data.get(key), (int, float)):
                    return datetime.fromtimestamp(data[key])
        except (ValueError, OSError, AttributeError):
            log.warning("could not read start time from %s", cap)
    m = re.search(r"(\d{4}-\d{2}-\d{2})[_ T](\d{2})(\d{2})", folder.name)
    if m:
        return datetime.strptime(f"{m[1]} {m[2]}{m[3]}", "%Y-%m-%d %H%M")
    mtimes = [p.stat().st_mtime for p in audio_paths if p.exists()]
    return datetime.fromtimestamp(min(mtimes)) if mtimes else datetime.now()


# --- main entry point -----------------------------------------------------------


def transcribe_meeting(
    folder: str | Path | None = None,
    out_dir: str | Path | None = None,
    model: str | None = DEFAULT_MODEL,
    keep_audio: bool = False,
    progress_callback: ProgressCallback | None = None,
    *,
    me_path: str | Path | None = None,
    them_path: str | Path | None = None,
    vocabulary_path: str | Path | None = VOCABULARY_FILE,
    transcriber: Transcriber | None = None,
    vad: Callable[[np.ndarray], Sequence[float]] | None = None,
) -> Path:
    """Transcribe one meeting and return the path of transcript.md.

    `folder` holds me.wav/them.wav and is where partial.jsonl and the lock
    live; `me_path`/`them_path` override the file locations (folder then
    defaults to the parent of the first one). `progress_callback(fraction,
    message)` gets chunks-done / chunks-total. `transcriber` and `vad` are
    injectable for tests. Raises on any failure; audio is then kept.
    """
    model = resolve_model(model)
    transcriber = transcriber or whisper_transcriber
    vad = vad or ta.silero_probabilities
    report = progress_callback or (lambda f, m: None)

    if folder is None:
        given = me_path or them_path
        if given is None:
            raise TranscriptionError("need a folder or --me/--them")
        folder = Path(given).parent
    folder = Path(folder)
    out_dir = Path(out_dir) if out_dir else folder
    tracks = [
        _Track("me", tm.ME, Path(me_path) if me_path else folder / ME_WAV),
        _Track("them", tm.THEM, Path(them_path) if them_path else folder / THEM_WAV),
    ]
    present = [t for t in tracks if t.path.exists()]
    if not present:
        raise TranscriptionError(f"no {ME_WAV} or {THEM_WAV} in {folder}")
    for t in tracks:
        if not t.path.exists():
            log.warning("%s missing, treating the %s track as silent", t.path, t.speaker)

    with folder_lock(folder):
        t0 = time.monotonic()
        report(0.0, "loading audio")
        for t in present:
            t.audio = ta.load_wav(t.path)  # validates every file before any work
        duration = max(t.duration for t in tracks)
        if any(abs(t.duration - duration) > 1.0 for t in present):
            log.warning("track lengths differ: %s",
                        {t.name: round(t.duration, 2) for t in present})

        report(0.0, "detecting speech")
        for t in present:
            probs = list(vad(t.audio))
            t.speech = ta.speech_segments(probs, total_seconds=t.duration)
            t.chunks = ta.plan_chunks(t.speech, probs=probs)
            log.info("%s: %.1f s audio, %.1f s speech, %d segments, %d chunks",
                     t.name, t.duration, sum(s.duration for s in t.speech),
                     len(t.speech), len(t.chunks))

        vocab = tf.load_vocabulary(vocabulary_path)
        prompt = tf.build_prompt(vocab)
        store = PartialStore(folder / PARTIAL_FILE)
        total = sum(len(t.chunks) for t in tracks)
        done = 0
        for t in tracks:  # sequential: one model in memory, one track at a time
            for span in t.chunks:
                segs = store.get(model, t.name, span)
                if segs is None:
                    result = transcriber(ta.slice_audio(t.audio, span), model=model,
                                         initial_prompt=prompt)
                    segs = tm.offset_segments(result, span.start, span.end)
                    store.append(model, t.name, span, segs)
                else:
                    log.info("%s chunk %.1f-%.1f resumed from %s", t.name, span.start,
                             span.end, PARTIAL_FILE)
                t.raw.extend(segs)
                done += 1
                report(done / total, f"transcribing {t.speaker} {done}/{total}")
            speech_s = sum(s.duration for s in t.speech)
            if speech_s >= MIN_SPEECH_FOR_OUTPUT and not t.raw:
                raise TranscriptionError(
                    f"{t.name}: {speech_s:.0f} s of speech but Whisper returned nothing")

        me_segs, them_segs = (
            segments_from_raw(t.speaker, t.raw, t.speech, vocab, prompt) for t in tracks
        )
        me_segs = tm.remove_echo(me_segs, them_segs)
        paras = tm.paragraphs(tm.merge_speakers(me_segs, them_segs))
        if total == 0:
            log.info("no speech detected in %s", folder)
        content = tm.format_transcript(
            paras, started=meeting_start(folder, [t.path for t in present]),
            duration=duration, model=model)
        out_path = out_dir / TRANSCRIPT_FILE
        write_verified(out_path, content, expected_segments=len(paras))
        log.info("wrote %s (%d paragraphs) in %.1f s for %.1f s audio",
                 out_path, len(paras), time.monotonic() - t0, duration)

        if keep_audio:
            log.info("--keep-audio: leaving audio and working files in place")
        else:
            delete_working_files(
                [t.path for t in tracks] + [folder / PARTIAL_FILE, folder / CAPTURE_FILE])
        report(1.0, "done")
        return out_path


# --- CLI ------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m app.transcribe", description=__doc__.split("\n\n")[0])
    p.add_argument("folder", nargs="?", help="meeting folder with me.wav and them.wav")
    p.add_argument("--me", help="path to the mic track (default FOLDER/me.wav)")
    p.add_argument("--them", help="path to the system-audio track (default FOLDER/them.wav)")
    p.add_argument("--out", help="directory for transcript.md (default: the input folder)")
    p.add_argument("--model", default="large-v3",
                   help="large-v3 (default), turbo, or a Hugging Face repo id / local path")
    p.add_argument("--vocabulary", default=str(VOCABULARY_FILE), help="vocabulary file")
    p.add_argument("--keep-audio", action="store_true", help="do not delete the audio")
    p.add_argument("-q", "--quiet", action="store_true", help="only log warnings")
    args = p.parse_args(argv)
    if not (args.folder or args.me or args.them):
        p.error("give a FOLDER or --me/--them")

    logging.basicConfig(level=logging.WARNING if args.quiet else logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s", stream=sys.stderr)

    def progress(fraction: float, message: str) -> None:
        log.info("progress %3.0f%% %s", fraction * 100, message)

    try:
        out = transcribe_meeting(args.folder, args.out, args.model, args.keep_audio, progress,
                                 me_path=args.me, them_path=args.them,
                                 vocabulary_path=args.vocabulary)
    except FolderLocked as e:
        log.error("%s", e)
        return 3
    except Exception:
        log.exception("transcription failed; audio kept")
        return 1
    print(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
