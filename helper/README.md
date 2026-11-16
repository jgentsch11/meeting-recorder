# rec: mic + system-audio capture helper

`rec --out <dir> [--seconds N] [--overwrite] [--tap-only] [--parent-pid PID]` records until SIGINT/SIGTERM (or N seconds, or until process PID exits) and writes:

- `me.wav`: microphone (AVAudioEngine input tap, voice processing off)
- `them.wav`: system audio (Core Audio process tap of everything except `rec`, then a private aggregate device, then an IOProc)
- `capture.json`: `started_at` (wall-clock time of t0, the instant sample 0 of both WAVs corresponds to, ISO 8601 with local offset, e.g. `2026-11-15T21:15:07.277-05:00`), `duration_s` (padded track length; 0 while recording), `parent_pid`, t0 host time and `t0_unix`, first-sample host time and offset per track, sample counts, lead/tail padding, segments (one per build or rebuild), events (gaps, rebuilds, silence, errors), exit status. It is written as `status: "recording"` at start and rewritten on stop.

Both WAVs are 16 kHz mono 16-bit PCM, aligned to the same t0 and padded to the same length. Gaps (rebuilds, device switches, a late first sample) are filled with zeros, so the timeline stays continuous.

Status lines go to stderr, one per line, as `kind[: detail] key=value ...`: `started`, `stopped`, `error`, `warning`, `source`, `gap`, `rebuild`, `watchdog`, `parent_exited`, `silent` (`silent: permission? track=them ...`), `audio_resumed`, `permission`. Exit codes: 0 clean stop, 1 runtime error, 2 usage error, 3 stop timed out. SIGPIPE is ignored.

## Build

```sh
./build.sh          # -> build/rec (swiftc -O, Info.plist embedded in __TEXT,__info_plist, ad-hoc signed)
```

Self-test, with no audio devices and no permission prompts. It pushes synthetic buffers through the same ring buffer, converter and WAV writer path:

```sh
./build/rec --selftest --out /tmp/rec-selftest && python3 check_tracks.py /tmp/rec-selftest
./build/rec --selftest-crash --out /tmp/rec-crash; python3 check_tracks.py /tmp/rec-crash --repair
# parent watch: with --parent-pid the selftest runs in real time (9 s); the parent exits at 3 s
sleep 3 & ./build/rec --selftest --parent-pid $! --out /tmp/rec-parent && python3 check_tracks.py /tmp/rec-parent
```

The last one should end with `stop_reason=parent_exited` and both tracks at about 3.0 s.

## Manual capture test (PLAN.md step 2)

Run these from your own Terminal. The permission prompts are attributed to Terminal during development.

1. `rm -rf /tmp/t && ./build/rec --out /tmp/t --seconds 60` while a YouTube video plays. Speak, and clap once at 10 s.
2. `afinfo /tmp/t/me.wav; afinfo /tmp/t/them.wav`: both should be 16 kHz mono, with durations within about 50 ms.
3. `python3 check_tracks.py /tmp/t`: the per-second RMS should show the video only in `them.wav` and your voice in `me.wav`, with the clap near 10 s in `me.wav`.
4. Repeat with the video paused for 10 s mid-run. `them.wav` should show about 10 seconds at -120 dBFS (zeros), not a shorter file.
5. Connect or disconnect AirPods mid-run (or switch the output and input devices in Control Center). stderr and `capture.json` should show `rebuild` and `gap` events, and both files should continue.
6. `tccutil reset AudioCapture`, run again, and deny the prompt. After 20 s, stderr should show `silent: permission? track=them`. One rebuild is attempted at 60 s, then one every 10 min while the track stays silent.
7. Real test: a 30-minute Zoom or Teams call, plus a browser-based call.

Stop early with Ctrl-C (SIGINT). The parent sends SIGINT and waits for `stopped`.

Parent watch: with `--parent-pid PID` (the app passes its own pid), `rec` watches PID with a kqueue process-exit source and, if it exits (for example the app was force-killed), stops through the same path as SIGINT: both WAV headers and `capture.json` are finalized with `stop_reason: "parent_exited"`, `status: "clean"`, exit 0, and a `parent_exited: pid=N` status line. If PID is already gone at startup, it stops immediately the same way. Without the flag nothing changes.

## Permissions

- Reset for testing: `tccutil reset Microphone` and `tccutil reset AudioCapture`.
- If System Audio Recording is denied, the tap delivers silence with no error. The watchdog is the only signal.
- If Microphone is denied, `rec` logs `warning: microphone permission denied` and records zeros to `me.wav`.

## Crash recovery

Samples are streamed to disk as they arrive. The WAV header is written with placeholder sizes, refreshed every 2 s and fixed on a clean stop. After a crash or `kill -9`, the files contain all audio up to the crash, but the header sizes may lag or be 0. Repair them with:

```sh
python3 check_tracks.py <dir> --repair
```

This rewrites the RIFF and data sizes from the file length. The header is always 44 bytes, so the manual alternative is: data size = file size - 44, RIFF size = file size - 8, both little-endian uint32 at byte offsets 40 and 4. `capture.json` still says `"status": "recording"` after a crash.

## Design notes

- Startup order: mic permission check, t0, mic engine start, 0.5 s pause, then tap, aggregate, IOProc and `AudioDeviceStart`. Teardown runs in reverse: `AudioDeviceStop`, destroy the IOProc, destroy the aggregate, destroy the tap.
- The IOProc and the mic tap only downmix into a preallocated lock-free ring. A writer queue drains it every 50 ms, converts with `AVAudioConverter` (one per segment) and writes to disk.
- Aggregate layout: like AudioCap, the default output device is the main sub-device with a drift-compensated tap. If that device also has input streams (such as AirPods in call mode), or `--tap-only` is given, a tap-only aggregate is used instead, so the headset mic cannot leak into `them.wav`.
- Rebuild triggers: default output changes (system side), default input changes and `AVAudioEngineConfigurationChange` (mic side), no callbacks for 5 s (backoff 10 s to 300 s), and system-track silence (60 s, then every 10 min). Failed builds retry with backoff from 5 s to 120 s.
