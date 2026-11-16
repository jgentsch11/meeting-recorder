"""py2app configuration for dist/MeetingRecorder.app. Run via scripts/build_app.sh."""

import sys
from pathlib import Path

from setuptools import setup

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from app import config  # noqa: E402

MIC = ("Records your side of the meeting for a local transcript. "
       "Audio is deleted after transcription.")
AUDIO_CAPTURE = ("Records the other side of the meeting (system audio) for a local "
                 "transcript. Audio is deleted after transcription.")

setup(
    name=config.APP_NAME,
    version="0.1.0",
    app=[str(ROOT / "scripts" / "macos_app_main.py")],
    packages=[],
    py_modules=[],
    options={
        "py2app": {
            "alias": True,
            "argv_emulation": False,
            "plist": {
                "CFBundleIdentifier": config.BUNDLE_ID,
                "CFBundleName": config.APP_NAME,
                "CFBundleDisplayName": "Meeting Recorder",
                "CFBundleShortVersionString": "0.1.0",
                "CFBundleVersion": "1",
                "LSUIElement": True,
                "NSHighResolutionCapable": True,
                "NSMicrophoneUsageDescription": MIC,
                "NSAudioCaptureUsageDescription": AUDIO_CAPTURE,
            },
        }
    },
)
