"""Build a synthetic two-track meeting with macOS `say` and `afconvert`.

    uv run python tests/fixtures/make_fixture.py OUT_DIR [--echo] [--echo-gain 0.2]

Writes OUT_DIR/me.wav, OUT_DIR/them.wav (16 kHz mono int16, shared t0) and
OUT_DIR/script.json (speaker, start, end, text per line) for checking the
transcript. --echo mixes the Them track quietly into me.wav, as happens when
a call plays on speakers. Audio is generated, never committed (*.wav is
git-ignored); write it to a temp dir.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
import wave
from pathlib import Path

import numpy as np

RATE = 16_000
VOICES = {"Me": "Samantha", "Them": "Daniel"}

# (speaker, silence before the line in seconds, text)
SCRIPT = [
    ("Them", 1.5, "Hi, thanks for joining. We wanted to talk about protecting our file servers."),
    ("Me", 1.0, "Sure. I work on Cohesity Gaia, so I can show you how search works on backed up data."),
    ("Them", 1.2, "Today we back up everything with DataProtect, around four hundred terabytes."),
    ("Me", 0.8, "Great. Gaia can index those DataProtect backups and answer questions with citations."),
    ("Them", 1.0, "Let me check something with my team, one moment."),
    # long silent stretch: nothing may be transcribed here
    ("Them", 25.0, "Okay, we are back. Does Gaia run on premises, or only as a service?"),
    ("Me", 1.0, "Both. Cohesity supports SaaS, hybrid, and air gapped deployments."),
    ("Them", 0.9, "That is useful. Can you send us a short summary after the call?"),
    ("Me", 0.8, "Yes, I will send the summary and a demo plan by Friday."),
]


def synth(text: str, voice: str, workdir: Path, idx: int) -> np.ndarray:
    aiff = workdir / f"line{idx}.aiff"
    wav = workdir / f"line{idx}.wav"
    subprocess.run(["say", "-v", voice, "-o", str(aiff), text], check=True)
    subprocess.run(
        ["afconvert", "-f", "WAVE", "-d", "LEI16@16000", "-c", "1", str(aiff), str(wav)],
        check=True,
    )
    with wave.open(str(wav), "rb") as w:
        assert (w.getframerate(), w.getnchannels(), w.getsampwidth()) == (RATE, 1, 2)
        return np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32)


def write_wav(path: Path, samples: np.ndarray) -> None:
    pcm = np.clip(samples, -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(pcm.tobytes())


def build(out: Path, echo: bool = False, echo_gain: float = 0.2) -> list[dict]:
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        clips = [synth(text, VOICES[spk], Path(tmp), i) for i, (spk, _, text) in enumerate(SCRIPT)]
    lines, t = [], 0.0
    for (spk, gap, text), clip in zip(SCRIPT, clips):
        t += gap
        lines.append({"speaker": spk, "start": round(t, 2),
                      "end": round(t + len(clip) / RATE, 2), "text": text})
        t += len(clip) / RATE
    total = int((t + 2.0) * RATE)
    tracks = {"Me": np.zeros(total, np.float32), "Them": np.zeros(total, np.float32)}
    for line, clip in zip(lines, clips):
        a = int(line["start"] * RATE)
        tracks[line["speaker"]][a : a + len(clip)] += clip
    if echo:
        delay = int(0.06 * RATE)  # speaker -> mic path
        tracks["Me"][delay:] += echo_gain * tracks["Them"][:-delay]
    write_wav(out / "me.wav", tracks["Me"])
    write_wav(out / "them.wav", tracks["Them"])
    (out / "script.json").write_text(json.dumps(lines, indent=2))
    return lines


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--echo", action="store_true")
    p.add_argument("--echo-gain", type=float, default=0.2)
    a = p.parse_args()
    lines = build(a.out, a.echo, a.echo_gain)
    print(f"{a.out}: {len(lines)} lines, {lines[-1]['end'] + 2:.1f} s")


if __name__ == "__main__":
    main()
