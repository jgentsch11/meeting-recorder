"""Paths and settings. Pure stdlib so tests can import it without AppKit."""

import os
import sys
from pathlib import Path

from app import envfile

APP_NAME = "MeetingRecorder"
BUNDLE_ID = "local.meetingrecorder.app"

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TEMPLATES_DIR = PROJECT_ROOT / "templates"
COMPETITORS_FILE = TEMPLATES_DIR / "_competitors.txt"
VOCABULARY_FILE = PROJECT_ROOT / "vocabulary.txt"

LOG_DIR = Path.home() / "Library" / "Logs" / APP_NAME
LOG_FILE = LOG_DIR / "app.log"

# Global hotkey. Names refer to quickmachotkey.constants (Carbon names), so
# changing the combo needs no other code change.
HOTKEY_KEY = "kVK_ANSI_R"
HOTKEY_MODIFIERS = ("controlKey", "optionKey")
HOTKEY_DISPLAY = "⌃⌥R"  # ⌃⌥R, shown in the menu

# Step 1 stub: how long the fake processing job runs (StubJob, tests only).
STUB_JOB_SECONDS = 20

# --- recording (step 2) ------------------------------------------------------

APP_SUPPORT_DIR = Path.home() / "Library" / "Application Support" / APP_NAME
# One working folder per recording: RECORDINGS_DIR/<YYYY-MM-DD_HHMM>[-N]/
RECORDINGS_DIR = APP_SUPPORT_DIR / "recordings"
# Held (flock) by the running app so a second launch exits at once.
INSTANCE_LOCK_FILE = APP_SUPPORT_DIR / "app.lock"

# Bedrock settings and credentials (read by app.summarize on every summary).
BEDROCK_ENV_FILE = APP_SUPPORT_DIR / "bedrock.env"
# App settings that are not secrets, e.g. NOTES_DIR=~/Notes/Meetings.
SETTINGS_ENV_FILE = APP_SUPPORT_DIR / "settings.env"
NOTES_DIR_VAR = "NOTES_DIR"
DEFAULT_NOTES_DIR = Path.home() / "Documents" / "MeetingNotes"

# --- processing job (app.job) -------------------------------------------------
# After SIGTERM, wait this long for the job process before SIGKILL.
JOB_TERM_TIMEOUT = 10.0
# A crashed helper leaves capture.json at status "recording". If its WAVs were
# written to this recently, the helper may still be finalizing: wait.
FRESH_RECORDING_SECONDS = 30.0

# Swift capture helper. A bundled app can relocate it with this env var.
HELPER_ENV_VAR = "MEETING_RECORDER_HELPER"
DEFAULT_HELPER_PATH = PROJECT_ROOT / "helper" / "build" / "rec"

# How long to wait for the helper's "started" line. The first run can sit on
# the microphone permission prompt (the helper waits up to 120 s for it).
HELPER_START_TIMEOUT = 150.0
# After SIGINT the helper finalizes both WAVs; its own hard deadline is 15 s.
HELPER_STOP_TIMEOUT = 20.0
# After SIGTERM, wait this long before SIGKILL.
HELPER_TERM_TIMEOUT = 5.0


# --- app bundle (step 5, scripts/build_app.sh) ----------------------------------
# dist/MeetingRecorder.app is a py2app alias-mode bundle: its main executable
# embeds the Homebrew Python framework in-process and runs this repo's code
# with the project venv, so templates/ and vocabulary.txt stay in the repo.
BUNDLE_HELPER_RELPATH = Path("Helpers") / "rec"  # relative to Contents/
# The bundle entry point runs app.job when its first argument is this.
BUNDLE_JOB_ARG = "--job"


def bundle_contents() -> Path | None:
    """Contents/ of the .app this process runs in (py2app sets sys.frozen and
    RESOURCEPATH), or None when run as `python -m app`."""
    if getattr(sys, "frozen", None) != "macosx_app":
        return None
    resources = os.environ.get("RESOURCEPATH")
    return Path(resources).parent if resources else None


def job_command() -> list[str]:
    """argv prefix that starts the per-meeting worker (app.job). In the bundle
    it is the bundle's own executable (sys.executable is the bare interpreter
    there, without the venv); in development `python -m app.job`."""
    contents = bundle_contents()
    if contents is not None:
        exe = os.environ.get("EXECUTABLEPATH") or str(contents / "MacOS" / APP_NAME)
        return [exe, BUNDLE_JOB_ARG]
    return [sys.executable, "-m", "app.job"]


def helper_path() -> Path:
    """Resolved at call time so the env var can be set after import.
    Order: env var, the copy inside the .app, helper/build/rec."""
    override = os.environ.get(HELPER_ENV_VAR)
    if override:
        return Path(override).expanduser()
    contents = bundle_contents()
    if contents is not None and (contents / BUNDLE_HELPER_RELPATH).is_file():
        return contents / BUNDLE_HELPER_RELPATH
    return DEFAULT_HELPER_PATH


_settings_cache: dict[Path, tuple[float, dict[str, str]]] = {}


def settings(path: Path | None = None) -> dict[str, str]:
    """settings.env as a dict ({} if missing). Re-read only when it changes."""
    path = Path(path or SETTINGS_ENV_FILE)
    try:
        mtime = path.stat().st_mtime
    except OSError:
        return {}
    cached = _settings_cache.get(path)
    if cached is None or cached[0] != mtime:
        cached = (mtime, envfile.load_env_file(path))
        _settings_cache[path] = cached
    return dict(cached[1])


def notes_dir(settings_path: Path | None = None) -> Path:
    """Root of the per-meeting notes folders: NOTES_DIR from settings.env,
    else ~/Documents/MeetingNotes. Created lazily by the job, not here."""
    value = settings(settings_path).get(NOTES_DIR_VAR, "").strip()
    return Path(value).expanduser() if value else DEFAULT_NOTES_DIR
