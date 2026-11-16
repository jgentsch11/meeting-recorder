"""HelperRecorder tests against a fake helper (never the real capture helper)."""

import datetime as dt
import json
import logging
import os
import queue
import stat
import sys
import tempfile
import textwrap
import time
import unittest
from pathlib import Path

from app import config

logging.getLogger("app").addHandler(logging.NullHandler())  # keep test output quiet
from app.recorder import (
    HelperRecorder,
    RecorderError,
    StubJob,
    create_recording_folder,
    find_leftovers,
    menu_warning,
    parse_status_line,
    track_problems,
)

# Mimics helper/build/rec: `--out DIR`, stderr status lines, WAVs on SIGINT.
# FAKE_REC_MODE selects a failure mode; every received signal is appended to
# DIR/signals.log so tests can see the escalation.
FAKE_HELPER = textwrap.dedent(
    """\
    #!{python}
    import os, signal, sys, time, wave

    mode = os.environ.get("FAKE_REC_MODE", "normal")
    out = sys.argv[sys.argv.index("--out") + 1]

    def say(line):
        sys.stderr.write(line + "\\n")
        sys.stderr.flush()

    def note(name):
        with open(os.path.join(out, "signals.log"), "a") as f:
            f.write(name + "\\n")

    started = False

    def write_wavs():
        for name in ("me.wav", "them.wav"):
            with wave.open(os.path.join(out, name), "wb") as w:
                w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000)
                # Like rec: stopped before capture began -> header-only files.
                w.writeframes(b"\\x00\\x01" * 1600 if started else b"")

    def on_signal(signum, frame):
        name = signal.Signals(signum).name
        note(name)
        if mode == "ignore_sigint" and name == "SIGINT":
            return
        if mode == "ignore_all":
            return
        if mode != "no_wavs":
            write_wavs()
        say("stopped: reason=" + name + " exit=0")
        sys.exit(0)

    signal.signal(signal.SIGINT, on_signal)
    signal.signal(signal.SIGTERM, on_signal)

    if mode == "exit_early":
        say("error: no capture source could be started")
        sys.exit(1)
    if mode == "never_start":
        say("permission: requesting microphone access")
    else:
        say("source: mic device=Fake rate=48000")
        started = True
        say("started: out=" + out + " mic=ok system=ok mic_permission=authorized")
    if mode == "warn":
        say('silent: permission? track=them silent_s=20 hint="grant System Audio Recording"')
    if mode == "crash":
        time.sleep(0.3)
        with open(os.path.join(out, "me.wav"), "wb") as f:
            f.write(b"RIFF" + b"\\x00" * 100)
        os._exit(9)
    while True:
        time.sleep(0.05)
    """
).format(python=sys.executable)

TIMEOUT = 10


class RecorderTestCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.helper = self.tmp / "bin" / "rec"
        self.helper.parent.mkdir()
        self.helper.write_text(FAKE_HELPER)
        self.helper.chmod(self.helper.stat().st_mode | stat.S_IXUSR)
        self.root = self.tmp / "recordings"
        self.events = queue.Queue()
        self._old_mode = os.environ.get("FAKE_REC_MODE")
        self.recorders = []

    def tearDown(self):
        for r in self.recorders:
            r.stop(wait=True, timeout=TIMEOUT)
        if self._old_mode is None:
            os.environ.pop("FAKE_REC_MODE", None)
        else:
            os.environ["FAKE_REC_MODE"] = self._old_mode
        self._tmp.cleanup()

    def make(self, mode="normal", **kw):
        os.environ["FAKE_REC_MODE"] = mode
        kw.setdefault("helper", self.helper)
        kw.setdefault("start_timeout", 5)
        kw.setdefault("stop_timeout", 2)
        kw.setdefault("term_timeout", 1)
        r = HelperRecorder(self.events.put, recordings_dir=self.root, **kw)
        self.recorders.append(r)
        return r

    def next_event(self, kind=None, timeout=TIMEOUT):
        """Next event, skipping warnings unless a warning is asked for."""
        deadline = time.monotonic() + timeout
        while True:
            ev = self.events.get(timeout=max(0.01, deadline - time.monotonic()))
            if kind is None or ev.kind == kind or ev.kind != "warning":
                if kind is not None:
                    self.assertEqual(ev.kind, kind, ev)
                return ev

    def signals(self, folder):
        path = folder / "signals.log"
        return path.read_text().split() if path.exists() else []


class StartStopTests(RecorderTestCase):
    def test_start_and_clean_stop(self):
        clock = lambda: dt.datetime(2026, 11, 15, 14, 5)
        r = self.make(clock=clock)
        folder = r.start()
        self.assertEqual(folder, self.root / "2026-11-15_1405")
        self.assertTrue(folder.is_dir())
        ev = self.next_event("started")
        self.assertEqual(ev.folder, folder)
        self.assertTrue(r.active)

        r.stop()
        ev = self.next_event("stopped")
        self.assertTrue(ev.ok, ev)
        self.assertIsNone(ev.message)
        self.assertEqual(ev.returncode, 0)
        self.assertEqual(ev.escalation, "SIGINT")
        self.assertEqual(self.signals(folder), ["SIGINT"])
        self.assertEqual(track_problems(folder), [])
        self.assertFalse(r.active)
        # Audio is never deleted by the recorder.
        self.assertTrue((folder / "me.wav").exists())
        self.assertTrue((folder / "them.wav").exists())

    def test_stop_wait_blocks_until_finalized(self):
        r = self.make()
        folder = r.start()
        self.next_event("started")
        r.stop(wait=True, timeout=TIMEOUT)
        self.assertFalse(r.active)
        self.assertEqual(track_problems(folder), [])

    def test_second_start_rejected_while_active(self):
        r = self.make()
        r.start()
        with self.assertRaises(RecorderError):
            r.start()

    def test_can_record_again_after_stop(self):
        clock = lambda: dt.datetime(2026, 11, 15, 9, 0)
        r = self.make(clock=clock)
        first = r.start()
        self.next_event("started")
        r.stop(wait=True, timeout=TIMEOUT)
        second = r.start()
        self.assertEqual(second.name, "2026-11-15_0900-2")
        self.assertNotEqual(first, second)
        self.assertTrue(self.next_event("stopped").ok)  # first run
        self.assertEqual(self.next_event("started").folder, second)

    def test_cancel_before_started(self):
        r = self.make(mode="never_start")
        folder = r.start()
        ev = self.next_event("warning")  # helper is up, stuck before "started"
        self.assertEqual(ev.message, "Waiting for permission…")
        r.stop()
        ev = self.next_event("stopped")
        self.assertFalse(ev.ok)
        self.assertEqual(ev.message, "Recording failed: me.wav empty, them.wav empty")
        self.assertEqual(self.signals(folder), ["SIGINT"])

    def test_warning_is_surfaced(self):
        r = self.make(mode="warn")
        r.start()
        self.next_event("started")
        ev = self.next_event("warning")
        self.assertEqual(ev.message, "System audio silent — permission?")

    def test_helper_stops_without_wavs(self):
        r = self.make(mode="no_wavs")
        r.start()
        self.next_event("started")
        r.stop()
        ev = self.next_event("stopped")
        self.assertFalse(ev.ok)
        self.assertEqual(ev.message, "Recording failed: me.wav missing, them.wav missing")


class FailureTests(RecorderTestCase):
    def test_missing_binary(self):
        r = self.make(helper=self.tmp / "nope" / "rec")
        with self.assertLogs("app.recorder", "ERROR"):
            with self.assertRaises(RecorderError) as cm:
                r.start()
        self.assertEqual(str(cm.exception), "Recorder helper not found")
        self.assertFalse(r.active)
        self.assertFalse(self.root.exists() and any(self.root.iterdir()))
        self.assertTrue(self.events.empty())

    def test_not_executable(self):
        self.helper.chmod(0o644)
        r = self.make()
        with self.assertLogs("app.recorder", "ERROR"):
            with self.assertRaises(RecorderError):
                r.start()

    def test_env_var_overrides_helper_path(self):
        old = os.environ.get(config.HELPER_ENV_VAR)
        os.environ[config.HELPER_ENV_VAR] = str(self.helper)
        try:
            self.assertEqual(config.helper_path(), self.helper)
            r = self.make(helper=None)
            r.start()
            self.next_event("started")
        finally:
            if old is None:
                os.environ.pop(config.HELPER_ENV_VAR, None)
            else:
                os.environ[config.HELPER_ENV_VAR] = old

    def test_exits_before_starting(self):
        r = self.make(mode="exit_early")
        folder = r.start()
        ev = self.next_event("failed")
        self.assertEqual(ev.returncode, 1)
        self.assertEqual(ev.message, "Recorder failed to start (code 1)")
        self.assertFalse(r.active)
        self.assertFalse(folder.exists())  # empty folder removed

    def test_never_starts_times_out(self):
        r = self.make(mode="never_start", start_timeout=0.5)
        folder = r.start()
        self.next_event("warning")
        ev = self.next_event("failed")
        self.assertEqual(ev.message, "Recorder did not start")
        self.assertEqual(ev.escalation, "SIGINT")
        self.assertFalse(r.active)
        self.assertEqual(self.signals(folder), ["SIGINT"])

    def test_crash_mid_recording(self):
        r = self.make(mode="crash")
        folder = r.start()
        self.next_event("started")
        ev = self.next_event("failed")
        self.assertEqual(ev.returncode, 9)
        self.assertEqual(ev.message, "Recording stopped unexpectedly (code 9)")
        self.assertFalse(r.active)
        self.assertTrue((folder / "me.wav").exists())  # partial audio kept
        r.stop()  # harmless after the fact
        self.assertTrue(self.events.empty())

    def test_stop_escalates_to_sigterm(self):
        r = self.make(mode="ignore_sigint", stop_timeout=0.5)
        folder = r.start()
        self.next_event("started")
        r.stop()
        ev = self.next_event("stopped")
        self.assertEqual(ev.escalation, "SIGTERM")
        self.assertTrue(ev.ok, ev)
        self.assertEqual(self.signals(folder), ["SIGINT", "SIGTERM"])

    def test_stop_escalates_to_sigkill(self):
        r = self.make(mode="ignore_all", stop_timeout=0.3, term_timeout=0.3)
        folder = r.start()
        self.next_event("started")
        r.stop()
        ev = self.next_event("stopped")
        self.assertEqual(ev.escalation, "SIGKILL")
        self.assertEqual(ev.returncode, -9)
        self.assertFalse(ev.ok)
        self.assertEqual(self.signals(folder), ["SIGINT", "SIGTERM"])


class HelperFunctionTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_parse_status_line(self):
        s = parse_status_line('silent: permission? track=them silent_s=20 hint="grant it now"')
        self.assertEqual(s.kind, "silent")
        self.assertEqual(s.detail, "permission?")
        self.assertEqual(s.fields, {"track": "them", "silent_s": "20", "hint": "grant it now"})
        self.assertEqual(parse_status_line("started").kind, "started")
        s = parse_status_line("warning: microphone permission denied; me.wav will be silent mic_permission=denied")
        self.assertEqual(s.detail, "microphone permission denied; me.wav will be silent")
        self.assertEqual(s.fields, {"mic_permission": "denied"})

    def test_menu_warning(self):
        self.assertEqual(
            menu_warning(parse_status_line("silent: all-zero audio track=me silent_s=20")),
            "Microphone silent",
        )
        self.assertIsNone(menu_warning(parse_status_line("gap: track=them frames=10")))
        long = menu_warning(parse_status_line("warning: " + "x" * 200))
        self.assertLessEqual(len(long), 60)

    def test_folder_names_and_clash(self):
        now = dt.datetime(2026, 1, 2, 3, 4)
        names = [create_recording_folder(self.root, now).name for _ in range(3)]
        self.assertEqual(names, ["2026-01-02_0304", "2026-01-02_0304-2", "2026-01-02_0304-3"])

    def test_track_problems(self):
        (self.root / "me.wav").write_bytes(b"\0" * 44)
        self.assertEqual(track_problems(self.root), ["me.wav empty", "them.wav missing"])

    def test_find_leftovers(self):
        crashed = self.root / "2026-01-01_1000"
        crashed.mkdir()
        (crashed / "me.wav").write_bytes(b"\0" * 100)
        (crashed / "capture.json").write_text(json.dumps({"status": "recording"}))
        (self.root / "2026-01-01_1100").mkdir()  # no audio: not a leftover
        found = find_leftovers(self.root)
        self.assertEqual([f.folder for f in found], [crashed])
        self.assertEqual(found[0].tracks, ("me.wav",))
        self.assertEqual(found[0].capture_status, "recording")
        self.assertEqual(find_leftovers(self.root / "missing"), [])

    def test_stub_job_keeps_folder(self):
        job = StubJob(0.1, self.root)
        self.assertEqual(job.folder, self.root)


if __name__ == "__main__":
    unittest.main()
