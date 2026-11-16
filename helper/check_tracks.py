#!/usr/bin/env python3
"""Inspect the recordings made by rec (stdlib only).

usage: check_tracks.py <dir> [--repair] [--quiet]
       check_tracks.py file.wav [file.wav ...] [--repair]

For each WAV: sample rate, channels, sample width, duration and per-second RMS
(dBFS). Flags an all-zero track, a header whose sizes do not match the file
(crash / unclean stop), wrong format (must be 16 kHz mono 16-bit) and a
me/them duration mismatch over 50 ms. --repair rewrites the RIFF and data sizes
from the actual file length. Exit 1 if any problem was found (after repair,
header mismatches no longer count).
"""
import array
import json
import math
import os
import struct
import sys
import wave


def scan_header(path):
    """Return (data_offset, declared_data_size, actual_data_size) or raise."""
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        riff = f.read(12)
        if len(riff) < 12 or riff[:4] != b"RIFF" or riff[8:12] != b"WAVE":
            raise ValueError("not a RIFF/WAVE file")
        pos = 12
        while pos + 8 <= size:
            f.seek(pos)
            cid, csize = struct.unpack("<4sI", f.read(8))
            if cid == b"data":
                return pos + 8, csize, size - (pos + 8)
            pos += 8 + csize + (csize & 1)
    raise ValueError("no data chunk")


def repair(path):
    off, declared, actual = scan_header(path)
    actual -= actual % 2  # whole 16-bit samples only
    with open(path, "r+b") as f:
        f.seek(4)
        f.write(struct.pack("<I", off - 8 + actual))
        f.seek(off - 4)
        f.write(struct.pack("<I", actual))
    return declared, actual


def dbfs(rms):
    return -120.0 if rms <= 0 else max(-120.0, 20 * math.log10(rms / 32768.0))


def check(path, do_repair, quiet):
    problems = []
    name = os.path.basename(path)
    try:
        off, declared, actual = scan_header(path)
    except (OSError, ValueError, struct.error) as e:
        print(f"{name}: unreadable: {e}")
        return None, [f"{name}: unreadable"]
    if declared != actual:
        msg = f"header data size {declared} != file data size {actual} (unclean stop?)"
        if do_repair:
            repair(path)
            print(f"{name}: repaired: {msg}")
        else:
            print(f"{name}: WARNING {msg}; run with --repair")
            problems.append(f"{name}: header mismatch")
    with wave.open(path, "rb") as w:
        rate, ch, width, n = w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getnframes()
        raw = w.readframes(n)
    dur = n / rate if rate else 0.0
    print(f"{name}: {rate} Hz, {ch} ch, {width * 8}-bit, {n} samples, {dur:.3f} s")
    if (rate, ch, width) != (16000, 1, 2):
        problems.append(f"{name}: expected 16000 Hz mono 16-bit")
        return dur, problems
    samples = array.array("h")
    samples.frombytes(raw[: len(raw) - len(raw) % 2])
    if sys.byteorder == "big":
        samples.byteswap()
    peak = max((abs(s) for s in samples), default=0)
    if peak == 0:
        print(f"{name}: ALL ZERO (no audio captured; permission?)")
        problems.append(f"{name}: all-zero")
    per_sec = []
    for start in range(0, len(samples), rate):
        chunk = samples[start:start + rate]
        rms = math.sqrt(sum(s * s for s in chunk) / len(chunk)) if chunk else 0.0
        per_sec.append(rms)
    silent = sum(1 for r in per_sec if r == 0)
    print(f"{name}: peak {dbfs(peak):.1f} dBFS, {silent}/{len(per_sec)} seconds exactly zero")
    if not quiet:
        print(f"{name}: per-second RMS dBFS (-120 = digital silence):")
        for i in range(0, len(per_sec), 10):
            row = " ".join(f"{dbfs(r):6.1f}" for r in per_sec[i:i + 10])
            print(f"  {i:5d}s {row}")
    return dur, problems


def main(argv):
    flags = {a for a in argv if a.startswith("--")}
    paths = [a for a in argv if not a.startswith("--")]
    unknown = flags - {"--repair", "--quiet", "--help"}
    if not paths or "--help" in flags or unknown:
        print(__doc__.strip())
        return 0 if "--help" in flags else 2
    sidecar = None
    if len(paths) == 1 and os.path.isdir(paths[0]):
        d = paths[0]
        sidecar = os.path.join(d, "capture.json")
        paths = [os.path.join(d, f) for f in ("me.wav", "them.wav")]
    problems, durs = [], {}
    for p in paths:
        if not os.path.exists(p):
            print(f"{os.path.basename(p)}: missing")
            problems.append(f"{p}: missing")
            continue
        dur, probs = check(p, "--repair" in flags, "--quiet" in flags)
        problems += probs
        if dur is not None:
            durs[os.path.basename(p)] = dur
    if "me.wav" in durs and "them.wav" in durs:
        diff = abs(durs["me.wav"] - durs["them.wav"]) * 1000
        print(f"duration difference me/them: {diff:.0f} ms")
        if diff > 50:
            problems.append(f"duration difference {diff:.0f} ms > 50 ms")
    if sidecar and os.path.exists(sidecar):
        try:
            with open(sidecar) as f:
                cap = json.load(f)
            print(f"capture.json: status={cap.get('status')} exit_code={cap.get('exit_code')} "
                  f"stop_reason={cap.get('stop_reason')} rebuilds={cap.get('rebuilds')}")
            print(f"  started_at={cap.get('started_at')} duration_s={cap.get('duration_s')} "
                  f"parent_pid={cap.get('parent_pid')}")
            for tname, t in sorted(cap.get("tracks", {}).items()):
                off = t.get("first_sample_offset_s")
                off_s = f"{off:.3f}" if isinstance(off, (int, float)) else off
                print(f"  {tname}: samples={t.get('samples')} first_sample_offset_s={off_s} "
                      f"lead_pad={t.get('lead_pad_samples')} tail_pad={t.get('tail_pad_samples')} "
                      f"segments={len(t.get('segments', []))}")
            for e in cap.get("events", []):
                if e.get("type") in ("gap", "rebuild", "silent", "error", "warning", "watchdog", "audio_resumed", "parent_exited"):
                    extra = " ".join(f"{k}={v}" for k, v in sorted(e.items()) if k not in ("type", "t_s"))
                    print(f"  [{e.get('t_s', 0):8.3f}s] {e['type']}: {extra}")
        except (OSError, ValueError) as e:
            print(f"capture.json: unreadable: {e}")
    elif sidecar:
        print("capture.json: missing")
    for p in problems:
        print(f"PROBLEM: {p}")
    print("OK" if not problems else "FAIL")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
