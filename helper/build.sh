#!/bin/sh
# Builds helper/build/rec with the Info.plist embedded in __TEXT,__info_plist.
set -eu
cd "$(dirname "$0")"
mkdir -p build
plutil -lint Info.plist >/dev/null
swiftc -O \
  -framework CoreAudio -framework AudioToolbox -framework AVFoundation \
  -Xlinker -sectcreate -Xlinker __TEXT -Xlinker __info_plist -Xlinker Info.plist \
  rec.swift -o build/rec
# Ad-hoc re-sign so the signature binds the embedded Info.plist and the bundle id.
# (Step 5 replaces this with a stable self-signed identity so TCC grants survive rebuilds.)
codesign --force --sign - --identifier local.meetingrecorder.rec build/rec
echo "built $(pwd)/build/rec"
