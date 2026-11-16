"""Audio side of transcription: WAV loading, voice activity detection, chunking.

Pure numpy + stdlib, except `silero_probabilities`, which imports
silero-vad-lite lazily so the rest stays testable without it.
"""

from __future__ import annotations

import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

SAMPLE_RATE = 16_000
FRAME_SAMPLES = 512  # silero window at 16 kHz
FRAME_SECONDS = FRAME_SAMPLES / SAMPLE_RATE  # 0.032 s


class WavFormatError(ValueError):
    """The WAV file is not 16 kHz mono int16."""


def load_wav(path: str | Path) -> np.ndarray:
    """Load a 16 kHz mono int16 WAV as float32 in [-1, 1].

    Anything else is rejected: Whisper silently accepts wrong rates and
    produces garbage, so failing loudly here is the only protection.
    """
    path = Path(path)
    try:
        with wave.open(str(path), "rb") as w:
            rate, channels, width = w.getframerate(), w.getnchannels(), w.getsampwidth()
            if (rate, channels, width) != (SAMPLE_RATE, 1, 2):
                raise WavFormatError(
                    f"{path.name}: expected 16000 Hz mono 16-bit PCM, got "
                    f"{rate} Hz, {channels} channel(s), {8 * width}-bit"
                )
            raw = w.readframes(w.getnframes())
    except (wave.Error, EOFError) as e:
        raise WavFormatError(f"{path.name}: not a PCM WAV file ({e or "truncated"})") from e
    return np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0


def silero_probabilities(audio: np.ndarray) -> list[float]:
    """Speech probability per 32 ms frame (last partial frame zero-padded)."""
    from silero_vad_lite import SileroVAD

    vad = SileroVAD(SAMPLE_RATE)
    n_frames = -(-len(audio) // FRAME_SAMPLES)
    buf = np.zeros(n_frames * FRAME_SAMPLES, dtype=np.float32)
    buf[: len(audio)] = audio
    probs = []
    for i in range(n_frames):
        frame = buf[i * FRAME_SAMPLES : (i + 1) * FRAME_SAMPLES]  # writable view
        probs.append(float(vad.process(memoryview(frame.data))))
    return probs


@dataclass(frozen=True)
class Span:
    start: float  # seconds
    end: float

    @property
    def duration(self) -> float:
        return self.end - self.start


def speech_segments(
    probs: Sequence[float],
    *,
    frame_seconds: float = FRAME_SECONDS,
    total_seconds: float | None = None,
    threshold: float = 0.5,
    release: float = 0.35,
    min_speech: float = 0.25,
    min_silence: float = 0.5,
    pad: float = 0.2,
) -> list[Span]:
    """Hysteresis over per-frame probabilities, ported from silero's
    get_speech_timestamps: start when prob >= threshold, end only after prob
    stays below `release` for `min_silence`; drop segments shorter than
    `min_speech`; pad each side by `pad` (splitting the gap when two padded
    segments would touch)."""
    total = total_seconds if total_seconds is not None else len(probs) * frame_seconds
    out: list[list[float]] = []
    triggered = False
    start = 0.0
    temp_end: float | None = None
    for i, p in enumerate(probs):
        t = i * frame_seconds
        if p >= threshold and temp_end is not None:
            temp_end = None
        if p >= threshold and not triggered:
            triggered, start = True, t
            continue
        if triggered and p < release:
            if temp_end is None:
                temp_end = t
            if t - temp_end < min_silence:
                continue
            if temp_end - start >= min_speech:
                out.append([start, temp_end])
            triggered, temp_end = False, None
    if triggered and total - start >= min_speech:
        out.append([start, total])

    for i, seg in enumerate(out):
        if i == 0:
            seg[0] = max(0.0, seg[0] - pad)
        if i + 1 < len(out):
            gap = out[i + 1][0] - seg[1]
            if gap < 2 * pad:
                seg[1] += gap / 2
                out[i + 1][0] -= gap / 2
            else:
                seg[1] = min(total, seg[1] + pad)
                out[i + 1][0] = max(0.0, out[i + 1][0] - pad)
        else:
            seg[1] = min(total, seg[1] + pad)
    return [Span(round(s, 3), round(e, 3)) for s, e in out]


def _split_long(
    span: Span, max_len: float, probs: Sequence[float] | None, frame_seconds: float
) -> list[Span]:
    """Split one continuous speech span longer than max_len at the quietest
    frame in the second half of each window (hard cut if no probs)."""
    pieces = []
    s = span.start
    while span.end - s > max_len:
        cut = s + max_len
        if probs:
            lo = int((s + max_len / 2) / frame_seconds)
            hi = min(int(cut / frame_seconds), len(probs))
            if hi > lo:
                window = probs[lo:hi]
                cut = (lo + min(range(len(window)), key=window.__getitem__)) * frame_seconds
                cut += frame_seconds / 2
        pieces.append(Span(round(s, 3), round(cut, 3)))
        s = cut
    pieces.append(Span(round(s, 3), span.end))
    return pieces


def plan_chunks(
    segments: Sequence[Span],
    *,
    max_len: float = 30.0,
    force_split_gap: float = 4.0,
    probs: Sequence[float] | None = None,
    frame_seconds: float = FRAME_SECONDS,
) -> list[Span]:
    """Group speech segments into chunks of at most `max_len` seconds.

    A group that is too long is split at its largest silence, recursively
    (Handy's approach). Silences >= `force_split_gap` always split, so
    Whisper never sees a long silent stretch (its favourite place to
    hallucinate). Each chunk spans first-segment start to last-segment end;
    the cut therefore falls inside the silence and the padded edges of the
    neighbouring segments stay intact.
    """
    flat: list[Span] = []
    for seg in segments:
        if seg.duration > max_len:
            flat.extend(_split_long(seg, max_len, probs, frame_seconds))
        else:
            flat.append(seg)

    groups: list[list[Span]] = []
    current: list[Span] = []
    for seg in flat:
        if current and seg.start - current[-1].end >= force_split_gap:
            groups.append(current)
            current = []
        current.append(seg)
    if current:
        groups.append(current)

    chunks: list[Span] = []

    def split(group: list[Span]) -> None:
        if group[-1].end - group[0].start <= max_len or len(group) == 1:
            chunks.append(Span(group[0].start, group[-1].end))
            return
        gaps = [group[i + 1].start - group[i].end for i in range(len(group) - 1)]
        k = max(range(len(gaps)), key=gaps.__getitem__)
        split(group[: k + 1])
        split(group[k + 1 :])

    for g in groups:
        split(g)
    return chunks


def slice_audio(audio: np.ndarray, span: Span) -> np.ndarray:
    a = max(0, int(round(span.start * SAMPLE_RATE)))
    b = min(len(audio), int(round(span.end * SAMPLE_RATE)))
    return np.ascontiguousarray(audio[a:b], dtype=np.float32)
