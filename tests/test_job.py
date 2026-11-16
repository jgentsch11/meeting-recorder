"""Job orchestration (app.job, app.jobstate, app.pipeline) with fake stages.

Offline: no model, no AWS, no capture helper. The process-level tests run
`python -m app.job` with MEETING_RECORDER_FAKE_STAGES, which drives the real
transcribe_meeting with a fake VAD and a fake Whisper.
"""

import datetime as dt
import json
import logging
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import wave
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from app import config
from app import job as jobmod
from app import jobstate as js
from app.pipeline import Pipeline, SubprocessLauncher

logging.getLogger("app").addHandler(logging.NullHandler())

RATE = 16000
TEMPLATE = str(config.TEMPLATES_DIR / "general-meeting.md")
OTHER_TEMPLATE = str(config.TEMPLATES_DIR / "cohesity-gaia-discovery.md")


def write_track(path, bursts, seconds=12.0):
    a = np.zeros(int(seconds * RATE), dtype=np.float32)
    for s, e in bursts:
        n = int((e - s) * RATE)
        a[int(s * RATE): int(s * RATE) + n] = 0.3 * np.sin(np.arange(n) * 0.1)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes((a * 32767).astype("<i2").tobytes())


def make_recording(root, name="2026-11-15_1400", audio=True):
    folder = Path(root) / name
    folder.mkdir(parents=True)
    if audio:
        write_track(folder / "me.wav", [(1, 3)])
        write_track(folder / "them.wav", [(5, 8)])
        start = dt.datetime.strptime(name[:15], "%Y-%m-%d_%H%M")
        (folder / "capture.json").write_text(json.dumps(
            {"started_at": start.isoformat(), "status": "clean"}))
    return folder


class FakeStages:
    """Injected transcribe/summarize: mimic the real contracts (transcript
    written to out_dir, audio deleted only on success; summary or SummaryError)."""

    def __init__(self, *, transcribe_error=None, summary_error=None, during_transcribe=None,
                 gate=None):
        self.transcribe_error = transcribe_error
        self.summary_error = summary_error
        self.during_transcribe = during_transcribe
        self.gate = gate
        self.transcribed = []
        self.summarized = []
        self.active = 0
        self.max_active = 0
        self._lock = threading.Lock()

    def transcribe(self, folder, out_dir, progress):
        with self._lock:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        try:
            progress(0.0, "loading audio")
            if self.gate is not None:
                self.gate.wait(10)
            if self.during_transcribe:
                self.during_transcribe(folder)
            progress(0.5, "transcribing Me 1/2")
            if self.transcribe_error:
                raise self.transcribe_error
            out = Path(out_dir) / "transcript.md"
            out.write_text("# Meeting 2026-11-15 14:00 (0:12)\n\n**[00:00:01] Me:** hi\n")
            for name in ("me.wav", "them.wav", "partial.jsonl", "capture.json"):
                (Path(folder) / name).unlink(missing_ok=True)
            progress(1.0, "done")
            self.transcribed.append(Path(folder).name)
            return out
        finally:
            with self._lock:
                self.active -= 1

    def summarize(self, transcript, template, out_dir):
        if self.summary_error:
            raise self.summary_error
        path = Path(out_dir) / "summary.md"  # like summarize.output_path_for
        if path.exists() and Path(template).name not in path.read_text():
            path = Path(out_dir) / f"summary-{Path(template).stem}.md"
        path.write_text(f"# Summary\n\n> Template: {Path(template).name}\n")
        self.summarized.append((Path(transcript), Path(template).name))
        return SimpleNamespace(path=path, warnings=[])


class TempDirs(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.recordings = self.tmp / "recordings"
        self.recordings.mkdir()
        self.notes = self.tmp / "notes"

    def run_job(self, folder, fakes, template=None):
        events = []
        rc = jobmod.run_job(folder, template, notes_root=self.notes,
                            transcribe_fn=fakes.transcribe, summarize_fn=fakes.summarize,
                            emit=events.append)
        return rc, events


class RunJobTests(TempDirs):
    def test_transcript_then_template(self):
        folder = make_recording(self.recordings)
        fakes = FakeStages()
        rc, events = self.run_job(folder, fakes)
        self.assertEqual(rc, 0)
        state = js.read_state(folder)
        self.assertEqual(state.stage, js.AWAITING_TEMPLATE)
        notes = self.notes / "2026-11-15_1400_meeting"
        self.assertEqual(state.notes_folder, str(notes))
        self.assertTrue((notes / "transcript.md").is_file())
        self.assertFalse(js.has_audio(folder))
        self.assertEqual(fakes.summarized, [])
        self.assertEqual(events[-1]["event"], "exit")
        self.assertEqual(events[-1]["stage"], js.AWAITING_TEMPLATE)
        self.assertIn(0.5, [e["fraction"] for e in events if e["event"] == "progress"])

        # later the user picks a template: a second job run summarizes only
        js.update_state(folder, template=TEMPLATE)
        rc, events = self.run_job(folder, fakes)
        self.assertEqual(rc, 0)
        self.assertEqual(fakes.transcribed, [folder.name])  # not transcribed twice
        state = js.read_state(folder)
        self.assertEqual(state.stage, js.DONE)
        self.assertIsNone(state.template)
        self.assertEqual(state.last_template, TEMPLATE)
        self.assertEqual(state.summaries, [str(notes / "summary.md")])
        outputs = [e for e in events if e["event"] == "output"]
        self.assertEqual(outputs[0]["kind"], "summary")

    def test_template_chosen_first(self):
        folder = make_recording(self.recordings)
        fakes = FakeStages()
        rc, events = self.run_job(folder, fakes, template=TEMPLATE)
        self.assertEqual(rc, 0)
        state = js.read_state(folder)
        self.assertEqual(state.stage, js.DONE)
        self.assertEqual(len(fakes.summarized), 1)
        kinds = [e.get("kind") for e in events if e["event"] == "output"]
        self.assertEqual(kinds, ["transcript", "summary"])
        stages = [e["stage"] for e in events if e["event"] == "stage"]
        self.assertEqual(stages, [js.TRANSCRIBING, js.SUMMARIZING, js.DONE])

    def test_template_picked_during_transcription_runs_right_after(self):
        folder = make_recording(self.recordings)
        fakes = FakeStages(during_transcribe=lambda f: js.update_state(f, template=TEMPLATE))
        rc, _ = self.run_job(folder, fakes)
        self.assertEqual(rc, 0)
        self.assertEqual(js.read_state(folder).stage, js.DONE)
        self.assertEqual(len(fakes.summarized), 1)

    def test_no_template(self):
        folder = make_recording(self.recordings)
        rc, events = self.run_job(folder, FakeStages())
        self.assertEqual(rc, 0)
        state = js.read_state(folder)
        self.assertEqual(state.stage, js.AWAITING_TEMPLATE)
        self.assertTrue(state.transcript_ok)
        self.assertFalse(js.has_audio(folder))
        self.assertEqual(js.classify(folder).action, js.AWAITING)

    def test_summary_failure_keeps_transcript_and_menu_text(self):
        from app.summarize import SummaryError

        folder = make_recording(self.recordings)
        err = SummaryError("AWS credentials expired or invalid: refresh bedrock.env", "x")
        rc, events = self.run_job(folder, FakeStages(summary_error=err), template=TEMPLATE)
        self.assertEqual(rc, 1)
        state = js.read_state(folder)
        self.assertEqual(state.stage, js.SUMMARY_FAILED)
        self.assertEqual(state.error, err.menu_text)
        self.assertEqual(state.template, TEMPLATE)  # kept for Retry
        self.assertTrue(state.transcript_ok)
        errors = [e for e in events if e["event"] == "error"]
        self.assertEqual(errors[0]["error"], err.menu_text)
        self.assertEqual(events[-1]["error"], err.menu_text)
        # Retry with credentials fixed
        rc, _ = self.run_job(folder, FakeStages())
        self.assertEqual(rc, 0)
        self.assertEqual(js.read_state(folder).stage, js.DONE)
        self.assertIsNone(js.read_state(folder).error)

    def test_transcription_failure_keeps_audio(self):
        folder = make_recording(self.recordings)
        rc, events = self.run_job(folder, FakeStages(transcribe_error=RuntimeError("boom")),
                                  template=TEMPLATE)
        self.assertEqual(rc, 1)
        self.assertTrue((folder / "me.wav").exists() and (folder / "them.wav").exists())
        state = js.read_state(folder)
        self.assertEqual(state.stage, js.TRANSCRIBE_FAILED)
        self.assertIn("audio kept", state.error)
        self.assertEqual(state.template, TEMPLATE)
        self.assertFalse((self.notes / "2026-11-15_1400_meeting").exists())  # empty: removed
        self.assertEqual(js.classify(folder).action, js.TRANSCRIBE)
        # retry reuses the recorded notes folder name
        rc, _ = self.run_job(folder, FakeStages())
        self.assertEqual(rc, 0)
        self.assertEqual(js.read_state(folder).notes_folder,
                         str(self.notes / "2026-11-15_1400_meeting"))

    def test_missing_folder_is_usage_error(self):
        events = []
        rc = jobmod.run_job(self.tmp / "nope", emit=events.append, notes_root=self.notes)
        self.assertEqual(rc, 2)
        self.assertEqual(events[-1]["event"], "exit")


class JobStateTests(TempDirs):
    def test_round_trip_and_merge(self):
        folder = make_recording(self.recordings, audio=False)
        self.assertIsNone(js.read_state(folder))
        js.update_state(folder, stage=js.TRANSCRIBING, notes_folder="/n")
        js.update_state(folder, template=TEMPLATE)  # app's write merges, not clobbers
        state = js.read_state(folder)
        self.assertEqual((state.stage, state.notes_folder, state.template),
                         (js.TRANSCRIBING, "/n", TEMPLATE))
        raw = json.loads((folder / "job.json").read_text())
        self.assertEqual(js.JobState.from_dict(raw), state)
        self.assertEqual(set(raw), {"stage", "template", "last_template", "notes_folder",
                                    "transcript", "summaries", "error", "updated"})

    def test_corrupt_or_odd_job_json(self):
        folder = make_recording(self.recordings, audio=False)
        (folder / "job.json").write_text("{not json")
        self.assertEqual(js.read_state(folder), js.JobState())
        (folder / "job.json").write_text(json.dumps({"stage": "bogus", "summaries": "x",
                                                     "extra": 1}))
        state = js.read_state(folder)
        self.assertEqual((state.stage, state.summaries), (js.QUEUED, []))

    def test_notes_folder_naming_and_clash(self):
        start = dt.datetime(2026, 11, 15, 14, 0)
        names = [js.allocate_notes_folder(self.notes, start).name for _ in range(3)]
        self.assertEqual(names, ["2026-11-15_1400_meeting", "2026-11-15_1400_meeting-2",
                                 "2026-11-15_1400_meeting-3"])
        self.assertTrue(all(js.is_notes_folder_name(n) for n in names))
        self.assertFalse(js.is_notes_folder_name("2026-11-15_1400"))
        self.assertEqual(js.meeting_label("2026-11-15_1400-2"), "2026-11-15 14:00 (2)")
        self.assertEqual(js.meeting_label("2026-11-15_1400_meeting"), "2026-11-15 14:00")

    def test_notes_dir_setting(self):
        settings = self.tmp / "settings.env"
        self.assertEqual(config.notes_dir(settings), config.DEFAULT_NOTES_DIR)
        self.assertEqual(config.DEFAULT_NOTES_DIR, Path.home() / "Documents" / "MeetingNotes")
        settings.write_text("NOTES_DIR=~/Elsewhere/Notes\n")
        self.assertEqual(config.notes_dir(settings), Path.home() / "Elsewhere" / "Notes")
        self.assertNotEqual(config.SETTINGS_ENV_FILE, config.BEDROCK_ENV_FILE)

    def test_repair_wav_headers(self):
        folder = make_recording(self.recordings)
        path = folder / "me.wav"
        good = path.read_bytes()
        broken = bytearray(good)
        broken[4:8] = b"\0\0\0\0"
        broken[40:44] = b"\0\0\0\0"
        path.write_bytes(bytes(broken))
        self.assertEqual(js.repair_wav_headers(folder), ["me.wav"])
        self.assertEqual(path.read_bytes(), good)
        self.assertEqual(js.repair_wav_headers(folder), [])


class ResumeTests(TempDirs):
    def setUp(self):
        super().setUp()
        self.launched = []

    def pipeline(self, fakes=None, **kw):
        fakes = fakes or FakeStages()
        launcher = InProcessLauncher(fakes, self.notes, self.launched)
        return Pipeline(self.recordings, launcher, notes_root=lambda: self.notes, **kw), fakes

    def test_launch_classification(self):
        audio_new = make_recording(self.recordings, "2026-11-10_0900")
        audio_failed = make_recording(self.recordings, "2026-11-10_1000")
        js.update_state(audio_failed, stage=js.TRANSCRIBE_FAILED, error="x")
        notes = self.notes / "2026-11-10_1100_meeting"
        notes.mkdir(parents=True)
        (notes / "transcript.md").write_text("# Meeting\n")
        failed = make_recording(self.recordings, "2026-11-10_1100", audio=False)
        js.update_state(failed, stage=js.SUMMARY_FAILED, error="Bedrock busy",
                        transcript=str(notes / "transcript.md"), template=TEMPLATE)
        interrupted = make_recording(self.recordings, "2026-11-10_1101", audio=False)
        js.update_state(interrupted, stage=js.SUMMARIZING,
                        transcript=str(notes / "transcript.md"), template=TEMPLATE)
        awaiting = make_recording(self.recordings, "2026-11-10_1200", audio=False)
        js.update_state(awaiting, stage=js.AWAITING_TEMPLATE,
                        transcript=str(notes / "transcript.md"))
        done = make_recording(self.recordings, "2026-11-10_1300", audio=False)
        js.update_state(done, stage=js.DONE, transcript=str(notes / "transcript.md"),
                        summaries=[str(notes / "summary.md")])
        empty = make_recording(self.recordings, "2026-11-10_1400", audio=False)
        (empty / "capture.json").write_text("{}")
        crashed = make_recording(self.recordings, "2026-11-10_1500")
        (crashed / "capture.json").write_text(json.dumps({"status": "recording"}))
        old = time.time() - 3600
        for p in crashed.iterdir():
            os.utime(p, (old, old))
        fresh = make_recording(self.recordings, "2026-11-10_1600")
        (fresh / "capture.json").write_text(json.dumps({"status": "recording"}))
        unknown_with_audio = make_recording(self.recordings, "2026-11-10_1700", audio=False)
        (unknown_with_audio / "stray.wav").write_bytes(b"RIFF")

        actions = {f.name: js.classify(f).action for f in sorted(self.recordings.iterdir())}
        self.assertEqual(actions, {
            "2026-11-10_0900": js.TRANSCRIBE,
            "2026-11-10_1000": js.TRANSCRIBE,
            "2026-11-10_1100": js.RETRY,
            "2026-11-10_1101": js.RETRY,
            "2026-11-10_1200": js.AWAITING,
            "2026-11-10_1300": js.CLEANUP,
            "2026-11-10_1400": js.CLEANUP,
            "2026-11-10_1500": js.TRANSCRIBE,
            "2026-11-10_1600": js.WAIT,
            "2026-11-10_1700": js.TRANSCRIBE,
        })

        # resume, with the fresh one excluded as "being recorded" and a gate so
        # nothing finishes while we look at the queue
        gate = threading.Event()
        p, fakes = self.pipeline(FakeStages(gate=gate))
        p.resume(exclude=lambda: [fresh])
        self.assertFalse(done.exists())
        self.assertFalse(empty.exists())
        self.assertTrue(unknown_with_audio.exists())
        by_name = {m.folder.name: m for m in p.snapshot()}
        self.assertEqual(by_name["2026-11-10_1100"].stage, js.SUMMARY_FAILED)
        self.assertEqual(by_name["2026-11-10_1100"].error, "Bedrock busy")
        self.assertEqual(by_name["2026-11-10_1101"].error, "Summary interrupted")
        self.assertEqual(by_name["2026-11-10_1200"].status_text(), "Choose a template")
        self.assertNotIn("2026-11-10_1600", by_name)
        self.assertTrue(p.busy)
        gate.set()
        self.assertTrue(p.wait_idle(10))
        self.assertEqual(self.launched[:2], ["2026-11-10_0900", "2026-11-10_1000"])
        self.assertIn("2026-11-10_1500", fakes.transcribed)
        self.assertEqual(fakes.summarized, [])  # failed/interrupted summaries wait for Retry

    def test_queue_two_meetings_one_at_a_time(self):
        gate = threading.Event()
        p, fakes = self.pipeline(FakeStages(gate=gate))
        a = make_recording(self.recordings, "2026-11-15_1400")
        b = make_recording(self.recordings, "2026-11-15_1500")
        p.add_recording(a)
        p.add_recording(b)
        self.assertEqual(p.current().folder, a)
        by_name = {m.folder.name: m for m in p.snapshot()}
        self.assertTrue(by_name["2026-11-15_1500"].queued)
        p.choose_template(b, TEMPLATE)  # picked while still queued
        gate.set()
        self.assertTrue(p.wait_idle(10))
        self.assertEqual(fakes.max_active, 1)
        self.assertEqual(fakes.transcribed, [a.name, b.name])
        self.assertEqual(len(fakes.summarized), 1)
        self.assertFalse(b.exists())  # done: working folder cleaned up
        snap = {m.folder.name: m for m in p.snapshot()}
        self.assertEqual(list(snap), [a.name])
        self.assertEqual(snap[a.name].stage, js.AWAITING_TEMPLATE)
        self.assertEqual(p.recent_finished(), [self.notes / "2026-11-15_1500_meeting"])

        # template for the awaiting meeting, then "summarize again" for it
        p.choose_template(a, TEMPLATE)
        self.assertTrue(p.wait_idle(10))
        self.assertFalse(a.exists())
        notes_a = self.notes / "2026-11-15_1400_meeting"
        self.assertEqual(p.recent_finished()[:2], [self.notes / "2026-11-15_1500_meeting", notes_a])
        p.summarize_again(notes_a, OTHER_TEMPLATE)
        self.assertTrue(p.wait_idle(10))
        self.assertTrue((notes_a / "summary.md").exists())
        self.assertTrue((notes_a / "summary-cohesity-gaia-discovery.md").exists())
        self.assertEqual(p.snapshot(), [])
        self.assertEqual(list(self.recordings.iterdir()), [])

    def test_failure_then_retry(self):
        p, fakes = self.pipeline(FakeStages(transcribe_error=RuntimeError("boom")))
        a = make_recording(self.recordings)
        p.add_recording(a)
        self.assertTrue(p.wait_idle(10))
        (m,) = p.snapshot()
        self.assertTrue(m.failed)
        self.assertIn("audio kept", m.error)
        self.assertTrue(js.has_audio(a))
        fakes.transcribe_error = None
        p.retry(a)
        self.assertTrue(p.wait_idle(10))
        (m,) = p.snapshot()
        self.assertEqual(m.stage, js.AWAITING_TEMPLATE)
        self.assertIsNone(m.error)

    def test_crashed_job_is_marked_failed(self):
        a = make_recording(self.recordings)

        def crashing(folder, template, on_event, on_exit):
            threading.Thread(target=on_exit, args=(-9,)).start()
            return SimpleNamespace(terminate=lambda timeout: None)

        p = Pipeline(self.recordings, crashing, notes_root=lambda: self.notes)
        p.add_recording(a)
        self.assertTrue(p.wait_idle(10))
        state = js.read_state(a)
        self.assertEqual(state.stage, js.TRANSCRIBE_FAILED)
        self.assertIn("crashed", state.error)
        self.assertTrue(js.has_audio(a))


class InProcessLauncher:
    """Runs run_job on a thread with the fake stages (no subprocess)."""

    def __init__(self, fakes, notes, launched):
        self.fakes, self.notes, self.launched = fakes, notes, launched

    def __call__(self, folder, template, on_event, on_exit):
        self.launched.append(folder.name)

        def run():
            rc = -1
            try:
                rc = jobmod.run_job(folder, template, notes_root=self.notes,
                                    transcribe_fn=self.fakes.transcribe,
                                    summarize_fn=self.fakes.summarize, emit=on_event)
            finally:
                on_exit(rc)

        threading.Thread(target=run, daemon=True).start()
        return SimpleNamespace(terminate=lambda timeout: None)


class ProcessProtocolTests(TempDirs):
    """`python -m app.job` as the app runs it, with fake stages."""

    def run_cli(self, folder, fake, *extra):
        env = dict(os.environ, **{jobmod.FAKE_ENV_VAR: fake})
        proc = subprocess.run(
            [sys.executable, "-m", "app.job", str(folder), "--notes-dir", str(self.notes), *extra],
            cwd=config.PROJECT_ROOT, env=env, capture_output=True, text=True, timeout=120)
        events = [json.loads(line) for line in proc.stdout.splitlines()]
        return proc, events

    def test_success_protocol(self):
        folder = make_recording(self.recordings)
        proc, events = self.run_cli(folder, "ok", "--template", TEMPLATE)
        self.assertEqual(proc.returncode, 0, proc.stderr[-2000:])
        for e in events:
            self.assertIn(e["event"], {"stage", "progress", "output", "error", "exit"})
            self.assertIn(e["stage"], js.STAGES)
        progress = [e for e in events if e["event"] == "progress"]
        self.assertTrue(progress)
        self.assertEqual(progress[-1]["fraction"], 1.0)
        self.assertTrue(all(0.0 <= e["fraction"] <= 1.0 for e in progress))
        outputs = [e for e in events if e["event"] == "output"]
        notes = self.notes / "2026-11-15_1400_meeting"
        self.assertEqual([(o["kind"], o["path"]) for o in outputs],
                         [("transcript", str(notes / "transcript.md")),
                          ("summary", str(notes / "summary.md"))])
        last = events[-1]
        self.assertEqual((last["event"], last["stage"], last["code"]), ("exit", js.DONE, 0))
        self.assertIn("fake chunk", (notes / "transcript.md").read_text())
        # the real transcribe_meeting deleted the audio after verifying
        self.assertFalse(js.has_audio(folder))
        self.assertFalse((folder / "partial.jsonl").exists())
        self.assertEqual(js.read_state(folder).stage, js.DONE)

    def test_failure_protocol(self):
        folder = make_recording(self.recordings)
        proc, events = self.run_cli(folder, "transcribe_fail")
        self.assertEqual(proc.returncode, 1)
        self.assertEqual(events[-1]["stage"], js.TRANSCRIBE_FAILED)
        self.assertTrue(js.has_audio(folder))
        err = [e for e in events if e["event"] == "error"]
        self.assertEqual(err[0]["error"], "Transcription failed: audio kept, see the log")

        proc, events = self.run_cli(folder, "summary_fail", "--template", TEMPLATE)
        self.assertEqual(proc.returncode, 1)
        self.assertEqual(events[-1]["stage"], js.SUMMARY_FAILED)
        self.assertEqual(events[-1]["error"], "Fake Bedrock failure: retry later")
        self.assertFalse(js.has_audio(folder))
        self.assertTrue(js.read_state(folder).transcript_ok)

    def test_sigterm_mid_transcription_is_resumable(self):
        folder = make_recording(self.recordings)
        events = []
        done = threading.Event()
        launcher = SubprocessLauncher(
            extra_env={jobmod.FAKE_ENV_VAR: "ok,slow"},
            extra_args=["--notes-dir", str(self.notes)])
        handle = launcher(folder, None, events.append, lambda rc: (events.append(rc), done.set()))
        deadline = time.monotonic() + 60
        while not any(isinstance(e, dict) and e.get("message", "").startswith("transcribing")
                      for e in events) and time.monotonic() < deadline:
            time.sleep(0.05)
        handle.terminate(10)
        self.assertTrue(done.wait(20))
        self.assertEqual(events[-1], 143)
        self.assertEqual(js.read_state(folder).stage, js.QUEUED)
        self.assertTrue(js.has_audio(folder))
        self.assertTrue((folder / "partial.jsonl").exists())
        self.assertFalse((folder / ".transcribe.lock").exists())
        self.assertEqual(js.classify(folder).action, js.TRANSCRIBE)

    def test_parent_exit_stops_job(self):
        folder = make_recording(self.recordings)
        parent = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(1.5)"])
        env = dict(os.environ, **{jobmod.FAKE_ENV_VAR: "ok,slow"})
        proc = subprocess.run(
            [sys.executable, "-m", "app.job", str(folder), "--notes-dir", str(self.notes),
             "--parent-pid", str(parent.pid)],
            cwd=config.PROJECT_ROOT, env=env, capture_output=True, text=True, timeout=60)
        parent.wait()
        # either it was stopped (143) or, on a fast machine, it finished first
        self.assertIn(proc.returncode, (0, 143), proc.stderr[-2000:])
        if proc.returncode == 143:
            self.assertTrue(js.has_audio(folder))


if __name__ == "__main__":
    unittest.main()
