"""Recording state machine.

    idle -> starting -> recording -> processing -> idle
    starting -> idle   (helper failed to start, or start cancelled)
    recording -> idle  (helper exited unexpectedly)

Pure Python, no AppKit. The caller is responsible for running it on the main
thread (the app does this via AppHelper.callAfter).
"""

import enum
import logging
from typing import Callable

log = logging.getLogger("app.state")


class State(enum.Enum):
    IDLE = "idle"
    STARTING = "starting"
    RECORDING = "recording"
    PROCESSING = "processing"


ALLOWED = {
    State.IDLE: {State.STARTING},
    State.STARTING: {State.RECORDING, State.IDLE},
    State.RECORDING: {State.PROCESSING, State.IDLE},
    State.PROCESSING: {State.IDLE},
}


class InvalidTransition(Exception):
    pass


Listener = Callable[[State, State], None]


class StateMachine:
    def __init__(self) -> None:
        self.state = State.IDLE
        self._listeners: list[Listener] = []

    def add_listener(self, listener: Listener) -> None:
        self._listeners.append(listener)

    def transition(self, new: State) -> None:
        old = self.state
        if new not in ALLOWED[old]:
            raise InvalidTransition(f"{old.value}->{new.value}")
        self.state = new
        log.info("state %s->%s", old.value, new.value)
        for listener in self._listeners:
            listener(old, new)

    def can(self, new: State) -> bool:
        return new in ALLOWED[self.state]
