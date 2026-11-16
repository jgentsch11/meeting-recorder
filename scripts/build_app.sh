#!/bin/sh
# Builds dist/MeetingRecorder.app (py2app alias mode) with the rec helper inside.
#
#   scripts/build_app.sh                          # ad-hoc signature
#   CODESIGN_IDENTITY="MeetingRecorder Local" scripts/build_app.sh
#
# Alias mode: the bundle runs this repo's code with .venv, so keep the repo and
# .venv where they are (rebuild after moving them or after `uv` recreates .venv).
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd)
IDENTITY=${CODESIGN_IDENTITY:--}
APP="$ROOT/dist/MeetingRecorder.app"
BUILD="$ROOT/build/py2app"

"$ROOT/helper/build.sh"

rm -rf "$APP" "$BUILD"
mkdir -p "$BUILD"
# Run from an empty folder so setuptools does not auto-discover the repo.
(cd "$BUILD" && uv run --project "$ROOT" python "$ROOT/scripts/py2app_setup.py" -q \
    py2app --dist-dir "$ROOT/dist" --bdist-base "$BUILD")

mkdir -p "$APP/Contents/Helpers"
cp "$ROOT/helper/build/rec" "$APP/Contents/Helpers/rec"

# Helper first, keeping its own identifier (its Info.plist is embedded in the
# binary), then the bundle. No --options runtime: the hardened runtime's
# library validation would refuse the venv's unsigned extension modules.
codesign --force --sign "$IDENTITY" --identifier local.meetingrecorder.rec \
    "$APP/Contents/Helpers/rec"
codesign --force --deep --sign "$IDENTITY" "$APP"
# Not --strict: alias mode links to .venv and the Python framework outside the bundle.
codesign --verify "$APP"

echo "built $APP (signed with: $IDENTITY)"
codesign -dv "$APP" 2>&1 | grep -E '^(Identifier|Signature|Authority)=' || true
