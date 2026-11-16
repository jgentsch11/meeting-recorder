"""Entry point of dist/MeetingRecorder.app (py2app, alias mode).

    MeetingRecorder                         the menu-bar app (same as `python -m app`)
    MeetingRecorder --diagnose-statusitem   see app/__main__.py
    MeetingRecorder --job FOLDER [...]      the per-meeting worker (`python -m app.job`)
    MeetingRecorder --check-imports         import the worker's heavy modules, print versions

The bundle's main executable embeds Python in-process, so macOS sees the app
as local.meetingrecorder.app (its own menu-bar identity). Worker processes are
the same executable with --job; they never touch AppKit, so they get neither a
status item nor a Dock icon.
"""

import sys
from pathlib import Path

# Alias mode runs this file from the repo; the repo root holds the `app` package.
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def check_imports() -> int:
    import importlib.metadata as md

    import boto3  # noqa: F401
    import mlx.core as mx
    import mlx_whisper  # noqa: F401
    import silero_vad_lite  # noqa: F401

    import app.job  # noqa: F401
    import app.transcribe  # noqa: F401

    for dist in ("mlx", "mlx-whisper", "silero-vad-lite", "boto3"):
        print(f"{dist} {md.version(dist)}")
    print(f"mlx default device {mx.default_device()}")
    print(f"executable {sys.executable} frozen={getattr(sys, 'frozen', None)}")
    print(f"AppKit loaded: {'AppKit' in sys.modules}")
    return 0


def run() -> None:
    args = sys.argv[1:]
    if args[:1] == ["--job"]:
        from app.job import main as job_main

        sys.exit(job_main(args[1:]))
    if args[:1] == ["--check-imports"]:
        sys.exit(check_imports())
    from app.__main__ import main as app_main

    app_main(args)


run()
