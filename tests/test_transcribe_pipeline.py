"""Offline tests of transcribe_meeting with a fake VAD and a fake Whisper:
resume, the delete-only-after-verified rule, failure paths, lock, CLI."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
import wave
from pathlib import Path
from unittest import mock

import numpy as np

from app import transcribe as tr
from app.transcribe_audio import FRAME_SAMPLES

RATE = 16000


def write_track(path, bursts, seconds=40.0):
    """Tone bursts [(start, end), ...] on a silent track."""
    a = np.zeros(int(seconds * RATE), dtype=np.float32)
    for s, e in bursts:
        n = int((e - s) * RATE)
        a[int(s * RATE) : int(s * RATE) + n] = 0.3 * np.sin(np.arange(n) * 0.1)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes((a * 32767).astype("<i2").tobytes())


def energy_vad(audio):
    n = -(-len(audio) // FRAME_SAMPLES)
    buf = np.zeros(n * FRAME_SAMPLES, np.float32)
    buf[: len(audio)] = audio
    rms = np.sqrt((buf.reshape(n, FRAME_SAMPLES) ** 2).mean(axis=1))
    return [0.95 if r > 0.01 else 0.02 for r in rms]


class FakeWhisper:
    """Returns one segment per chunk; optionally fails on call number `fail_on`."""

    def __init__(self, fail_on=None, texts=None):
        self.calls = 0
        self.fail_on = fail_on
        self.prompts = []
        self.texts = texts

    def __call__(self, audio, *, model, initial_prompt):
        self.calls += 1
        self.prompts.append(initial_prompt)
        if self.fail_on == self.calls:
            raise RuntimeError("simulated Whisper crash")
        dur = len(audio) / RATE
        text = self.texts.pop(0) if self.texts else f" chunk number {self.calls} about cohesiti"
        return {"segments": [{"start": 0.1, "end": dur - 0.1, "text": text,
                              "no_speech_prob": 0.01, "avg_logprob": -0.2,
                              "words": [{"word": " chunk", "start": 0.25, "end": 0.6}]}]}


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        self.vocab = self.dir / "vocab.txt"
        self.vocab.write_text("Cohesity\n")
        write_track(self.dir / "me.wav", [(2, 5), (20, 24)])
        write_track(self.dir / "them.wav", [(6, 10), (12, 15), (30, 33)])
        (self.dir / "capture.json").write_text(json.dumps({"started_at": "2026-11-15T14:00:00"}))

    def run_job(self, whisper, **kw):
        kw.setdefault("vocabulary_path", self.vocab)
        return tr.transcribe_meeting(self.dir, transcriber=whisper, vad=energy_vad, **kw)

    def audio_present(self):
        return (self.dir / "me.wav").exists() and (self.dir / "them.wav").exists()

    def test_success_writes_transcript_then_deletes(self):
        progress = []
        w = FakeWhisper()
        out = self.run_job(w, progress_callback=lambda f, m: progress.append(f))
        md = out.read_text()
        self.assertEqual(out, self.dir / "transcript.md")
        self.assertTrue(md.startswith("# Meeting 2026-11-15 14:00 (0:40)"))
        self.assertIn("Cohesity", md)  # vocabulary correction applied
        # first word start + chunk offset: me burst at 2 s, VAD pad 0.2 -> 1.8 + 0.25
        self.assertIn("**[00:00:02] Me:**", md)
        self.assertIn("**[00:00:06] Them:**", md)
        self.assertEqual(w.prompts[0], "Glossary: Cohesity.")
        self.assertTrue(all(p == w.prompts[0] for p in w.prompts))  # prompt on every chunk
        self.assertEqual(w.calls, 4)  # me: 2 chunks; them: (6-10,12-15) + 30-33
        self.assertEqual(progress[-1], 1.0)
        self.assertEqual(progress, sorted(progress))
        self.assertIn(0.5, progress)
        self.assertFalse(self.audio_present())
        for name in ("partial.jsonl", "capture.json", ".transcribe.lock"):
            self.assertFalse((self.dir / name).exists(), name)

    def test_keep_audio_and_out_dir(self):
        out_dir = self.dir / "elsewhere"
        out = self.run_job(FakeWhisper(), out_dir=out_dir, keep_audio=True)
        self.assertEqual(out, out_dir / "transcript.md")
        self.assertTrue(out.exists())
        self.assertTrue(self.audio_present())
        self.assertFalse((self.dir / "transcript.md").exists())

    def test_transcriber_failure_keeps_audio_and_resumes(self):
        with self.assertRaises(RuntimeError):
            self.run_job(FakeWhisper(fail_on=3))
        self.assertTrue(self.audio_present())
        self.assertFalse((self.dir / "transcript.md").exists())
        self.assertFalse((self.dir / ".transcribe.lock").exists())
        lines = (self.dir / "partial.jsonl").read_text().splitlines()
        self.assertEqual(len(lines), 2)
        # simulate a crash mid-write of the next line
        with open(self.dir / "partial.jsonl", "a") as f:
            f.write('{"model": "x", "tra')
        w = FakeWhisper()
        self.run_job(w)
        self.assertEqual(w.calls, 2)  # only the two chunks not in partial.jsonl
        self.assertFalse(self.audio_present())

    def test_partial_from_other_model_is_ignored(self):
        with self.assertRaises(RuntimeError):
            self.run_job(FakeWhisper(fail_on=3), model="turbo")
        w = FakeWhisper()
        self.run_job(w, model="large-v3")
        self.assertEqual(w.calls, 4)

    def test_verify_failure_keeps_audio(self):
        # the file is written, but reading it back returns something else
        real_read = Path.read_text

        def lying_read(self, *a, **kw):
            return "" if self.name == "transcript.md" else real_read(self, *a, **kw)

        with mock.patch.object(Path, "read_text", lying_read):
            with self.assertRaises(tr.TranscriptionError):
                self.run_job(FakeWhisper())
        self.assertTrue(self.audio_present())

    def test_write_verified_checks_segment_count(self):
        p = self.dir / "t.md"
        with self.assertRaises(tr.TranscriptionError):
            tr.write_verified(p, "# Meeting x\n\n**[00:00:01] Me:** hi\n", expected_segments=2)
        with self.assertRaises(tr.TranscriptionError):
            tr.write_verified(p, "# Meeting x\n", expected_segments=0)  # no marker
        with self.assertRaises(tr.TranscriptionError):
            tr.write_verified(p, "hello\n", expected_segments=0)
        tr.write_verified(p, "# Meeting x\n\n**[00:00:01] Me:** hi\n", expected_segments=1)
        self.assertEqual([x.name for x in self.dir.iterdir() if x.name.startswith(".t.md")], [])

    def test_whisper_silent_on_real_speech_is_an_error(self):
        write_track(self.dir / "me.wav", [(1, 15)])
        empty = lambda audio, **kw: {"segments": []}
        with self.assertRaises(tr.TranscriptionError):
            self.run_job(empty)
        self.assertTrue(self.audio_present())

    def test_post_filters_applied(self):
        # me chunks: a hallucination and a prompt echo; them chunks: real text
        texts = [" Thank you for watching!", " Glossary: Cohesity.",
                 " Hello from the far side.", " Hello from the far side again."]
        out = self.run_job(FakeWhisper(texts=texts), keep_audio=True)
        md = out.read_text()
        self.assertNotIn("watching", md)
        self.assertNotIn("Glossary", md)
        self.assertEqual(md.count("Them:**"), 2)
        self.assertNotIn("Me:**", md)

    def test_no_speech_is_success(self):
        write_track(self.dir / "me.wav", [])
        write_track(self.dir / "them.wav", [])
        w = FakeWhisper()
        progress = []
        out = self.run_job(w, progress_callback=lambda f, m: progress.append(f))
        self.assertIn("No speech detected", out.read_text())
        self.assertEqual(w.calls, 0)
        self.assertEqual(progress[-1], 1.0)
        self.assertFalse(self.audio_present())

    def test_bad_format_keeps_audio(self):
        with wave.open(str(self.dir / "them.wav"), "wb") as w:
            w.setnchannels(2)
            w.setsampwidth(2)
            w.setframerate(44100)
            w.writeframes(bytes(400))
        with self.assertRaises(tr.ta.WavFormatError):
            self.run_job(FakeWhisper())
        self.assertTrue(self.audio_present())

    def test_lock_held_by_live_process(self):
        (self.dir / ".transcribe.lock").write_text(str(os.getppid()))
        with self.assertRaises(tr.FolderLocked):
            self.run_job(FakeWhisper())
        self.assertTrue(self.audio_present())
        self.assertTrue((self.dir / ".transcribe.lock").exists())

    def test_stale_lock_is_taken_over(self):
        dead = subprocess.Popen([sys.executable, "-c", "pass"])
        dead.wait()
        (self.dir / ".transcribe.lock").write_text(str(dead.pid))
        self.run_job(FakeWhisper())
        self.assertFalse((self.dir / ".transcribe.lock").exists())

    def test_me_them_paths(self):
        other = self.dir / "sub"
        other.mkdir()
        os.rename(self.dir / "me.wav", other / "mic.wav")
        out = tr.transcribe_meeting(
            None, self.dir / "out", "large-v3", True, me_path=other / "mic.wav",
            them_path=self.dir / "them.wav", vocabulary_path=None,
            transcriber=FakeWhisper(), vad=energy_vad)
        self.assertIn("Me:**", out.read_text())
        self.assertTrue((other / "partial.jsonl").exists())  # folder = parent of --me

    def test_cli_failure_exit_code(self):
        (self.dir / "me.wav").write_bytes(b"garbage")
        code = tr.main([str(self.dir), "-q"])
        self.assertEqual(code, 1)
        self.assertTrue(self.audio_present())

    def test_model_aliases(self):
        self.assertEqual(tr.resolve_model("large-v3"), "mlx-community/whisper-large-v3-mlx")
        self.assertEqual(tr.resolve_model("turbo"), "mlx-community/whisper-large-v3-turbo")
        self.assertEqual(tr.resolve_model("me/custom"), "me/custom")
        self.assertEqual(tr.resolve_model(None), tr.DEFAULT_MODEL)


if __name__ == "__main__":
    unittest.main()
