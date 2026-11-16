"""Icon state, menu model, skip summary and the single-instance guard. No AppKit."""

import logging
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace

from app import jobstate as js
from app import menumodel as mm
from app.pipeline import Meeting, Pipeline
from app.single_instance import acquire_instance_lock, release_instance_lock
from app.state import State
from tests.test_job import FakeStages, InProcessLauncher, TEMPLATE, make_recording

logging.getLogger("app").addHandler(logging.NullHandler())

TEMPLATES = [
    SimpleNamespace(name="General", path="/t/general.md", valid=True, description="d", error=None),
    SimpleNamespace(name="Discovery", path="/t/discovery.md", valid=True, description="", error=None),
    SimpleNamespace(name="Broken", path="/t/broken.md", valid=False, description="", error="bad"),
]


def awaiting(name, **kw):
    return Meeting(Path("/rec") / name, js.meeting_label(name), js.AWAITING_TEMPLATE, **kw)


def titles(entries):
    return [e.title if e.kind != mm.SEPARATOR else "---" for e in entries]


class IconStateTests(unittest.TestCase):
    def test_priority(self):
        f = mm.icon_state
        I = mm.IconState
        self.assertIs(f(State.IDLE, False, 0, False), I.IDLE)
        self.assertIs(f(State.IDLE, False, 2, False), I.AWAITING)
        self.assertIs(f(State.IDLE, False, 2, True), I.FAILED)
        self.assertIs(f(State.IDLE, False, 0, True), I.FAILED)
        self.assertIs(f(State.IDLE, True, 2, True), I.PROCESSING)
        self.assertIs(f(State.PROCESSING, False, 1, True), I.PROCESSING)
        self.assertIs(f(State.STARTING, True, 1, True), I.STARTING)
        self.assertIs(f(State.RECORDING, True, 1, True), I.RECORDING)
        self.assertIs(f(State.RECORDING, False, 0, False), I.RECORDING)

    def test_every_state_has_an_icon(self):
        for s in mm.IconState:
            symbols, desc = mm.ICONS[s]
            self.assertTrue(symbols and desc)

    def test_awaiting_excludes_queued_running_or_chosen(self):
        ms = [awaiting("2026-11-15_1147"),
              awaiting("2026-11-15_1200", queued=True),
              awaiting("2026-11-15_1300", running=True),
              awaiting("2026-11-15_1400", template=TEMPLATE),
              Meeting(Path("/rec/x"), "x", js.SUMMARY_FAILED)]
        self.assertEqual([m.folder.name for m in mm.awaiting_meetings(ms)], ["2026-11-15_1147"])


class MenuModelTests(unittest.TestCase):
    def build(self, meetings, **kw):
        args = dict(recorder=State.IDLE, hotkey="⌃⌥R", hotkey_ok=True, job_busy=False,
                    last_failed=False, meetings=meetings, templates=TEMPLATES)
        args.update(kw)
        return mm.build_menu(**args)

    def test_no_awaiting(self):
        menu = self.build([])
        self.assertEqual(titles(menu), ["Idle — press ⌃⌥R to record", "Start Recording",
                                        "---", "Quit"])
        self.assertFalse(menu[0].enabled)

    def test_one_awaiting_is_flattened_first(self):
        m = awaiting("2026-11-15_1147")
        menu = self.build([m], messages=("Recording cancelled",))
        self.assertEqual(titles(menu), [
            "1 meeting ready: pick a template",
            "Summarize 11:47 meeting with:",
            "  General", "  Discovery", "  Broken (invalid)",
            "Skip summary",
            "---",
            "Recording cancelled",
            "Start Recording", "---", "Quit"])
        header = menu[1]
        self.assertFalse(header.enabled)
        self.assertIsNone(header.action)
        general = menu[2]
        self.assertEqual(general.kind, "item")  # no submenu
        self.assertEqual(general.action, "templateChosen")
        self.assertEqual(general.payload, ["pending", str(m.folder), "/t/general.md"])
        self.assertFalse(menu[4].enabled)
        skip = menu[5]
        self.assertEqual((skip.action, skip.payload), ("skipSummary", str(m.folder)))

    def test_two_awaiting_use_submenus(self):
        a, b = awaiting("2026-11-15_1147"), awaiting("2026-11-15_1300-2")
        running = Meeting(Path("/rec/2026-11-15_1400"), "2026-11-15 14:00", js.TRANSCRIBING,
                          running=True, fraction=0.5)
        menu = self.build([a, b, running], job_busy=True, current=running)
        self.assertEqual(titles(menu), [
            "Idle — press ⌃⌥R to record",  # processing outranks awaiting
            "2026-11-15 11:47 — Choose a template",
            "2026-11-15 13:00 (2) — Choose a template",
            "---",
            "2026-11-15 14:00: Transcribing 50%",
            "Start Recording",
            "---",
            "2026-11-15 14:00 — Transcribing 50%",
            "---", "Quit"])
        sub = menu[1]
        self.assertEqual(sub.kind, "submenu")
        self.assertEqual(titles(sub.children), [
            "Summarize with:", "  General", "  Discovery", "  Broken (invalid)",
            "---", "Skip summary"])
        self.assertEqual(sub.children[-1].payload, str(a.folder))
        # the in-progress meeting has no Skip
        self.assertNotIn("Skip summary", titles(menu[7].children))

    def test_status_line_two_ready_and_failed(self):
        ms = [awaiting("2026-11-15_1147"), awaiting("2026-11-15_1300")]
        self.assertEqual(self.build(ms)[0].title, "2 meetings ready: pick a template")
        self.assertEqual(self.build(ms, last_failed=True)[0].title,
                         "Last job failed (details below)")
        self.assertEqual(self.build(ms, recorder=State.RECORDING)[0].title,
                         "Recording… press ⌃⌥R to stop")
        self.assertTrue(self.build([], hotkey_ok=False)[0].title.endswith("(hotkey unavailable)"))

    def test_failed_meeting_gets_retry(self):
        f = Meeting(Path("/rec/2026-11-15_0900"), "2026-11-15 09:00", js.SUMMARY_FAILED,
                    error="Bedrock busy", template=TEMPLATE)
        menu = self.build([f])
        retry = [e for e in menu if e.action == "retry"]
        self.assertEqual([(e.title, e.payload) for e in retry],
                         [("Retry summary (2026-11-15 09:00)", str(f.folder))])

    def test_short_time(self):
        self.assertEqual(mm.short_time("2026-11-15 11:47"), "11:47")
        self.assertEqual(mm.short_time("2026-11-15 11:47 (2)"), "11:47 (2)")
        self.assertEqual(mm.short_time("odd name"), "odd name")


class SkipSummaryTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.recordings, self.notes = root / "recordings", root / "notes"
        self.recordings.mkdir()
        self.notes.mkdir()
        self.changes = 0

    def pipeline(self, fakes=None):
        def changed():
            self.changes += 1
        return Pipeline(self.recordings, InProcessLauncher(fakes or FakeStages(), self.notes, []),
                        notes_root=lambda: self.notes, on_change=changed)

    def test_skip_keeps_transcript_and_removes_working_folder(self):
        p = self.pipeline()
        a = make_recording(self.recordings, "2026-11-15_1147")
        p.add_recording(a)
        self.assertTrue(p.wait_idle(10))
        (m,) = p.snapshot()
        self.assertTrue(mm.is_awaiting(m))
        transcript = Path(m.transcript)
        before = self.changes
        self.assertTrue(p.skip_summary(a))
        self.assertGreater(self.changes, before)
        self.assertFalse(a.exists())
        self.assertTrue(transcript.is_file())
        self.assertEqual(p.snapshot(), [])
        self.assertEqual(p.recent_finished(), [transcript.parent])
        self.assertFalse(p.skip_summary(a))  # unknown now: no-op

    def test_skip_refused_when_not_awaiting(self):
        gate = threading.Event()
        p = self.pipeline(FakeStages(gate=gate))
        a = make_recording(self.recordings, "2026-11-15_1147")
        p.add_recording(a)
        self.assertFalse(p.skip_summary(a))  # running
        gate.set()
        self.assertTrue(p.wait_idle(10))
        js.update_state(a, template=TEMPLATE)  # picked on disk, not yet in memory
        self.assertFalse(p.skip_summary(a))
        self.assertTrue(a.exists())

    def test_failure_flag_until_seen_or_retry(self):
        fakes = FakeStages(transcribe_error=RuntimeError("boom"))
        p = self.pipeline(fakes)
        a = make_recording(self.recordings, "2026-11-15_1147")
        p.add_recording(a)
        self.assertTrue(p.wait_idle(10))
        self.assertTrue(p.failure_unseen)
        p.acknowledge_failure()
        self.assertFalse(p.failure_unseen)
        p.retry(a)  # fails again
        self.assertTrue(p.wait_idle(10))
        self.assertTrue(p.failure_unseen)
        fakes.transcribe_error = None
        p.retry(a)
        self.assertTrue(p.wait_idle(10))
        self.assertFalse(p.failure_unseen)


HOLD_CHILD = """
import sys
from app.single_instance import acquire_instance_lock
fd = acquire_instance_lock(sys.argv[1])
sys.exit(0 if fd is not None else 3)
"""


class SingleInstanceTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.lock = Path(tmp.name) / "sub" / "app.lock"

    def try_in_child(self):
        root = Path(__file__).resolve().parent.parent
        return subprocess.run([sys.executable, "-c", HOLD_CHILD, str(self.lock)],
                              cwd=root, timeout=30).returncode

    def test_second_acquisition_fails_while_held(self):
        fd = acquire_instance_lock(self.lock)
        self.assertIsNotNone(fd)
        try:
            self.assertEqual(self.try_in_child(), 3)
        finally:
            release_instance_lock(fd)
        self.assertEqual(self.try_in_child(), 0)

    def test_child_processes_do_not_inherit_the_lock(self):
        fd = acquire_instance_lock(self.lock)
        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
        try:
            release_instance_lock(fd)
            self.assertEqual(self.try_in_child(), 0)
        finally:
            child.kill()
            child.wait()


if __name__ == "__main__":
    unittest.main()
