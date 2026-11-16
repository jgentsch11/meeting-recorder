"""Global hotkey via Carbon RegisterEventHotKey (quickmachotkey).

quickmachotkey's own register() discards the OSStatus, so this module calls
RegisterEventHotKey itself through quickmachotkey's installed dispatcher and
logs the result.
"""

import logging
from typing import Callable

import quickmachotkey
from quickmachotkey import constants
from quickmachotkey._MinimalHIToolbox import (
    GetEventDispatcherTarget,
    RegisterEventHotKey,
    UnregisterEventHotKey,
)

from app import config

log = logging.getLogger("app.hotkey")


class HotKey:
    def __init__(self, handler: Callable[[], None]) -> None:
        self._handler = handler
        self._ref = None
        quickmachotkey.registrationCounter += 1
        self._id = quickmachotkey.registrationCounter
        quickmachotkey.hotKeyHandlers[self._id] = self._fire

    def _fire(self) -> None:
        try:
            self._handler()
        except Exception:
            log.exception("hotkey handler failed")

    def register(self) -> bool:
        vkey = getattr(constants, config.HOTKEY_KEY)
        mods = quickmachotkey.mask(
            *(getattr(constants, m) for m in config.HOTKEY_MODIFIERS)
        )
        status, ref = RegisterEventHotKey(
            vkey,
            mods,
            (quickmachotkey._QMHK, self._id),
            GetEventDispatcherTarget(),
            0,
            None,
        )
        if status != 0:
            log.error(
                "hotkey %s registration failed, OSStatus %d", config.HOTKEY_DISPLAY, status
            )
            return False
        self._ref = ref
        log.info(
            "hotkey %s registered (key=%s mods=%s)",
            config.HOTKEY_DISPLAY,
            config.HOTKEY_KEY,
            "+".join(config.HOTKEY_MODIFIERS),
        )
        return True

    def unregister(self) -> None:
        if self._ref is not None:
            UnregisterEventHotKey(self._ref)
            self._ref = None
            log.info("hotkey unregistered")
