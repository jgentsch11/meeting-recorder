import threading
import unittest

from app.recorder import StubJob
from app.state import InvalidTransition, State, StateMachine


class StateMachineTests(unittest.TestCase):
    def test_full_cycle_and_listener(self):
        m = StateMachine()
        seen = []
        m.add_listener(lambda old, new: seen.append((old, new)))
        with self.assertLogs("app.state", "INFO") as logs:
            m.transition(State.STARTING)
            m.transition(State.RECORDING)
            m.transition(State.PROCESSING)
            m.transition(State.IDLE)
        self.assertEqual(m.state, State.IDLE)
        self.assertEqual(
            seen,
            [
                (State.IDLE, State.STARTING),
                (State.STARTING, State.RECORDING),
                (State.RECORDING, State.PROCESSING),
                (State.PROCESSING, State.IDLE),
            ],
        )
        self.assertIn("state idle->starting", logs.output[0])
        self.assertIn("state processing->idle", logs.output[3])

    def test_invalid_transitions(self):
        m = StateMachine()
        for bad in (State.IDLE, State.RECORDING, State.PROCESSING):
            with self.assertRaises(InvalidTransition):
                m.transition(bad)
        self.assertEqual(m.state, State.IDLE)
        m.transition(State.STARTING)
        with self.assertRaises(InvalidTransition):
            m.transition(State.PROCESSING)
        m.transition(State.RECORDING)
        self.assertFalse(m.can(State.STARTING))
        self.assertTrue(m.can(State.PROCESSING))
        self.assertTrue(m.can(State.IDLE))  # helper died mid-recording
        m.transition(State.PROCESSING)
        self.assertFalse(m.can(State.RECORDING))

    def test_start_failure_returns_to_idle(self):
        m = StateMachine()
        m.transition(State.STARTING)
        m.transition(State.IDLE)
        self.assertEqual(m.state, State.IDLE)


class StubJobTests(unittest.TestCase):
    def test_job_reports_done(self):
        done = threading.Event()
        codes = []

        def on_done(rc):
            codes.append(rc)
            done.set()

        StubJob(0.1).start(on_done)
        self.assertTrue(done.wait(10))
        self.assertEqual(codes, [0])


if __name__ == "__main__":
    unittest.main()
