"""Offline tests for step 3 (no model, no network): pieces of the pipeline."""

import tempfile
import unittest
import wave
from datetime import datetime
from pathlib import Path

import numpy as np

from app import transcribe_audio as ta
from app import transcribe_filters as tf
from app import transcribe_merge as tm
from app.transcribe_audio import Span
from app.transcribe_merge import ME, THEM, Segment


def write_wav(path, samples, rate=16000, channels=1, width=2):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(width)
        w.setframerate(rate)
        if width == 2:
            w.writeframes(np.asarray(samples, dtype="<i2").tobytes())
        else:
            w.writeframes(bytes(len(samples) * width * channels))


class WavTests(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())

    def test_loads_float32(self):
        p = self.dir / "ok.wav"
        write_wav(p, [0, 16384, -32768, 32767])
        a = ta.load_wav(p)
        self.assertEqual(a.dtype, np.float32)
        np.testing.assert_allclose(a, [0, 0.5, -1.0, 32767 / 32768])

    def test_rejects_wrong_formats(self):
        cases = {
            "rate.wav": dict(rate=44100),
            "stereo.wav": dict(channels=2),
            "8bit.wav": dict(width=1),
            "24bit.wav": dict(width=3),
        }
        for name, kw in cases.items():
            p = self.dir / name
            write_wav(p, [0] * 10, **kw)
            with self.assertRaises(ta.WavFormatError, msg=name) as cm:
                ta.load_wav(p)
            self.assertIn("16000 Hz mono 16-bit", str(cm.exception))

    def test_rejects_non_wav(self):
        p = self.dir / "junk.wav"
        p.write_bytes(b"not a wav file at all")
        with self.assertRaises(ta.WavFormatError):
            ta.load_wav(p)


F = 0.032  # frame seconds


def probs(*runs):
    """probs((0.0, 10), (0.9, 20)) -> 10 frames of 0.0 then 20 of 0.9."""
    out = []
    for value, n in runs:
        out += [value] * n
    return out


class HysteresisTests(unittest.TestCase):
    def seg(self, p, **kw):
        return ta.speech_segments(p, frame_seconds=F, pad=kw.pop("pad", 0.0), **kw)

    def test_single_segment(self):
        p = probs((0.0, 10), (0.9, 20), (0.0, 30))
        self.assertEqual(self.seg(p), [Span(round(10 * F, 3), round(30 * F, 3))])

    def test_release_band_keeps_speech_going(self):
        # 0.4 is under threshold but above release: still speech
        p = probs((0.9, 10), (0.4, 40), (0.9, 10), (0.0, 30))
        self.assertEqual(len(self.seg(p)), 1)
        self.assertAlmostEqual(self.seg(p)[0].end, 60 * F, places=3)

    def test_short_silence_bridged_long_silence_splits(self):
        bridged = probs((0.9, 20), (0.1, 10), (0.9, 20), (0.0, 30))  # 320 ms gap
        self.assertEqual(len(self.seg(bridged)), 1)
        split = probs((0.9, 20), (0.1, 20), (0.9, 20), (0.0, 30))  # 640 ms gap
        self.assertEqual(len(self.seg(split)), 2)

    def test_min_speech_drops_blips(self):
        p = probs((0.0, 10), (0.9, 5), (0.0, 40))  # 160 ms blip
        self.assertEqual(self.seg(p), [])

    def test_trailing_speech_runs_to_end(self):
        p = probs((0.0, 10), (0.9, 20))
        self.assertEqual(self.seg(p, total_seconds=1.0), [Span(0.32, 1.0)])

    def test_padding_and_gap_splitting(self):
        p = probs((0.0, 20), (0.9, 20), (0.1, 20), (0.9, 20), (0.0, 50))
        a, b = self.seg(p, pad=0.2)
        self.assertAlmostEqual(a.start, 20 * F - 0.2, places=3)
        # gap 0.64 s >= 2*pad: both sides padded by 0.2
        self.assertAlmostEqual(a.end, 40 * F + 0.2, places=3)
        self.assertAlmostEqual(b.start, 60 * F - 0.2, places=3)
        self.assertAlmostEqual(b.end, 80 * F + 0.2, places=3)

    def test_padding_clamped_to_audio(self):
        p = probs((0.9, 20), (0.0, 20))
        (s,) = self.seg(p, pad=0.2, total_seconds=40 * F)
        self.assertEqual(s.start, 0.0)


class ChunkTests(unittest.TestCase):
    def test_short_group_is_one_chunk(self):
        segs = [Span(0, 5), Span(6, 10), Span(11, 20)]
        self.assertEqual(ta.plan_chunks(segs), [Span(0, 20)])

    def test_splits_at_largest_silence(self):
        segs = [Span(0, 10), Span(10.5, 18), Span(21, 28), Span(28.5, 36)]
        # span 36 s > 30; largest gap is 18 -> 21
        self.assertEqual(ta.plan_chunks(segs), [Span(0, 18), Span(21, 36)])

    def test_long_silence_always_splits(self):
        segs = [Span(0, 3), Span(30, 33)]
        self.assertEqual(ta.plan_chunks(segs), [Span(0, 3), Span(30, 33)])

    def test_chunks_never_exceed_max(self):
        segs = [Span(i * 4.0, i * 4.0 + 3.5) for i in range(30)]  # 0.5 s gaps
        chunks = ta.plan_chunks(segs)
        self.assertTrue(all(c.duration <= 30 for c in chunks))
        self.assertEqual(chunks[0].start, 0)
        self.assertEqual(chunks[-1].end, segs[-1].end)

    def test_long_continuous_speech_cut_at_quietest_frame(self):
        p = [0.9] * int(70 / F)
        quiet = int(25 / F)
        p[quiet] = 0.2
        chunks = ta.plan_chunks([Span(0, 70)], probs=p)
        self.assertAlmostEqual(chunks[0].end, quiet * F + F / 2, places=2)
        self.assertTrue(all(c.duration <= 30 for c in chunks))
        self.assertEqual(chunks[-1].end, 70)

    def test_slice_audio(self):
        a = np.arange(16000 * 3, dtype=np.float32)
        s = ta.slice_audio(a, Span(1.0, 2.5))
        self.assertEqual(len(s), 24000)
        self.assertEqual(s[0], 16000)


class OffsetTests(unittest.TestCase):
    def test_offsets_segments_and_words(self):
        result = {"segments": [{"start": 1.0, "end": 2.5, "text": " hi",
                                "words": [{"word": " hi", "start": 1.1, "end": 1.4}]}]}
        (s,) = tm.offset_segments(result, 100.0)
        self.assertEqual((s["start"], s["end"]), (101.0, 102.5))
        self.assertEqual((s["words"][0]["start"], s["words"][0]["end"]), (101.1, 101.4))
        self.assertEqual(result["segments"][0]["start"], 1.0)  # input untouched

    def test_clamps_to_chunk_end(self):
        (s,) = tm.offset_segments({"segments": [{"start": 29, "end": 31, "text": "x"}]}, 10, 40)
        self.assertEqual(s["end"], 40)


VOCAB = tf.parse_vocabulary(
    "# product names\nCohesity: Kohesity\nGaia: Gaya   # alias\nDataProtect\n\nCohesity\n"
)


class FilterTests(unittest.TestCase):
    def test_vocabulary_parse_and_prompt(self):
        self.assertEqual(VOCAB.terms, ["Cohesity", "Gaia", "DataProtect"])
        self.assertEqual(VOCAB.aliases, {"kohesity": "Cohesity", "gaya": "Gaia"})
        self.assertEqual(tf.build_prompt(VOCAB), "Glossary: Cohesity, Gaia, DataProtect.")
        self.assertIsNone(tf.build_prompt(tf.Vocabulary()))
        self.assertIsNone(tf.build_prompt(tf.load_vocabulary("/nonexistent/vocab.txt")))

    def test_prompt_is_capped(self):
        v = tf.Vocabulary(terms=[f"Term{i:04d}" for i in range(500)])
        self.assertLessEqual(len(tf.build_prompt(v)), tf.PROMPT_MAX_CHARS + 20)

    def test_hallucinations(self):
        for t in ["Thank you for watching!", " Thanks for watching.", "[Music]", "(applause)",
                  "♪ ♪", "...", "", "Subtitles by the Amara.org community", "you"]:
            self.assertTrue(tf.is_hallucination(t), t)
        for t in ["Thank you.", "Thanks, that was helpful.", "You said Friday?"]:
            self.assertFalse(tf.is_hallucination(t), t)

    def test_collapse_repeats(self):
        self.assertEqual(tf.collapse_repeats("I I I think so"), "I think so")
        self.assertEqual(tf.collapse_repeats("no, no, we are fine"), "no, no, we are fine")
        self.assertEqual(tf.collapse_repeats("go on. go on. go on. go on."), "go on.")
        self.assertEqual(
            tf.collapse_repeats("and then we and then we and then we left"), "and then we left")
        self.assertEqual(tf.collapse_repeats("one two three"), "one two three")

    def test_prompt_echo(self):
        prompt = tf.build_prompt(VOCAB)
        self.assertTrue(tf.is_prompt_echo("Glossary: Cohesity, Gaia, DataProtect.", prompt))
        self.assertTrue(tf.is_prompt_echo("Cohesity, Gaia, DataProtect", prompt))
        self.assertFalse(tf.is_prompt_echo("We use Cohesity for backups.", prompt))
        self.assertFalse(tf.is_prompt_echo("Gaia", prompt))
        self.assertFalse(tf.is_prompt_echo("anything", None))

    def test_low_confidence_silence(self):
        seg = {"start": 0, "end": 2, "no_speech_prob": 0.9, "avg_logprob": -1.5}
        self.assertTrue(tf.is_low_confidence_silence(seg))
        ok = {"start": 0, "end": 2, "no_speech_prob": 0.9, "avg_logprob": -0.3}
        self.assertFalse(tf.is_low_confidence_silence(ok))
        self.assertTrue(tf.is_low_confidence_silence(ok, speech_overlap=0.1))  # 5% in speech
        self.assertFalse(tf.is_low_confidence_silence(ok, speech_overlap=1.5))

    def test_vocabulary_correction(self):
        c = lambda s: tf.correct_vocabulary(s, VOCAB)
        self.assertEqual(c("We moved to Cohesiti last year."), "We moved to Cohesity last year.")
        self.assertEqual(c("cohesity, gaia and dataprotect"), "Cohesity, Gaia and DataProtect")
        self.assertEqual(c("We use Data Protect today."), "We use DataProtect today.")
        self.assertEqual(c("Kohesity's tools"), "Cohesity's tools")
        self.assertEqual(c("Ask Gaya about it"), "Ask Gaia about it")
        # real words are left alone
        self.assertEqual(c("the gala and the data we protect"), "the gala and the data we protect")
        self.assertEqual(c("a cohesive plan"), "a cohesive plan")
        self.assertEqual(c("data, protect it"), "data, protect it")

    def test_clean_text(self):
        self.assertEqual(tf.clean_text("  the the the cohesiti  demo ", VOCAB), "the Cohesity demo")


def seg(speaker, start, end, text):
    return Segment(speaker, start, end, text)


class MergeTests(unittest.TestCase):
    def test_echo_dropped_and_logged(self):
        them = [seg(THEM, 10.0, 14.0, "We back up four hundred terabytes with DataProtect.")]
        me = [
            seg(ME, 10.3, 14.2, "we back up 400 terabytes with DataProtect"),  # echo
            seg(ME, 15.0, 17.0, "Great, that is a lot of data."),
            seg(ME, 30.0, 33.0, "We back up four hundred terabytes with DataProtect."),  # too late
        ]
        with self.assertLogs("app.transcribe", "INFO") as logs:
            kept = tm.remove_echo(me, them)
        self.assertEqual([m.start for m in kept], [15.0, 30.0])
        self.assertIn("echo drop", logs.output[0])

    def test_echo_matches_differently_segmented_them_text(self):
        them = [seg(THEM, 0.0, 9.0, "Hi everyone thanks for joining today we want to talk "
                                    "about protecting our file servers in the data center")]
        me = [seg(ME, 6.0, 9.5, "protecting our file servers in the data centre")]
        self.assertEqual(tm.remove_echo(me, them), [])

    def test_window_is_two_seconds(self):
        them = [seg(THEM, 10.0, 12.0, "one moment please")]
        self.assertEqual(len(tm.remove_echo([seg(ME, 13.9, 15.0, "one moment please")], them)), 0)
        self.assertEqual(len(tm.remove_echo([seg(ME, 14.5, 15.5, "one moment please")], them)), 1)

    def test_merge_and_paragraphs(self):
        me = [seg(ME, 0.0, 2.0, "Hello."), seg(ME, 3.0, 5.0, "Can you hear me?")]
        them = [seg(THEM, 6.0, 8.0, "Yes."), seg(THEM, 12.0, 13.0, "Go ahead.")]
        paras = tm.paragraphs(tm.merge_speakers(me, them))
        self.assertEqual(
            [(p.speaker, p.start, p.text) for p in paras],
            [(ME, 0.0, "Hello. Can you hear me?"), (THEM, 6.0, "Yes."), (THEM, 12.0, "Go ahead.")],
        )

    def test_paragraph_length_limit(self):
        segs = [seg(ME, i * 10.0, i * 10.0 + 9.0, f"s{i}") for i in range(8)]
        paras = tm.paragraphs(segs)
        self.assertTrue(all(p.end - p.start < 60 for p in paras))
        self.assertEqual(" ".join(p.text for p in paras), " ".join(f"s{i}" for i in range(8)))
        self.assertEqual(len(paras), 2)

    def test_interleaved_speakers_sorted(self):
        merged = tm.merge_speakers([seg(ME, 5, 6, "b")], [seg(THEM, 1, 2, "a"), seg(THEM, 7, 8, "c")])
        self.assertEqual([s.text for s in merged], ["a", "b", "c"])


class FormatTests(unittest.TestCase):
    def test_format(self):
        md = tm.format_transcript(
            [seg(ME, 3.4, 5, "Hi."), seg(THEM, 3661.0, 3663, "Hello.")],
            started=datetime(2026, 11, 15, 14, 0), duration=3130, model="m/x")
        self.assertTrue(md.startswith("# Meeting 2026-11-15 14:00 (52:10)\n"))
        self.assertIn("\n**[00:00:03] Me:** Hi.\n\n**[01:01:01] Them:** Hello.\n", md)
        self.assertIn("m/x", md)
        self.assertEqual(tm.count_segment_lines(md), 2)

    def test_durations(self):
        self.assertEqual(tm.fmt_duration(59.6), "1:00")
        self.assertEqual(tm.fmt_duration(3725), "1:02:05")
        self.assertEqual(tm.fmt_clock(3725.9), "01:02:05")

    def test_no_speech(self):
        md = tm.format_transcript([], started=datetime(2026, 1, 2, 3, 4), duration=5, model="m")
        self.assertIn(tm.NO_SPEECH, md)
        self.assertEqual(tm.count_segment_lines(md), 0)


if __name__ == "__main__":
    unittest.main()
