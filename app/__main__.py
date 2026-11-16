"""Menu-bar shell. Run with: uv run python -m app

`--diagnose-statusitem`: show only the status item for 3 s, print where macOS
put it (JSON on stdout and in the log), exit 0 if it is on screen, else 1.
Takes no instance lock and registers no hotkey, so it runs beside the app.
"""

import os
import signal
import sys
import threading
from pathlib import Path

import objc
from AppKit import (
    NSApplication,
    NSApplicationActivationPolicyAccessory,
    NSImage,
    NSMenu,
    NSMenuItem,
    NSOffState,
    NSOnState,
    NSStatusBar,
    NSTerminateLater,
    NSTerminateNow,
    NSVariableStatusItemLength,
    NSWindowOcclusionStateVisible,
    NSWorkspace,
)
from Foundation import NSURL, NSObject, NSTimer
from PyObjCTools import AppHelper, MachSignals

from app import config
from app.applog import setup_logging
from app import menumodel
from app.hotkey import HotKey
from app.pipeline import Pipeline, SubprocessLauncher
from app.recorder import HelperRecorder, RecorderError, track_problems
from app.state import State, StateMachine
from app.single_instance import acquire_instance_lock
from app.templates import scan_templates

log = setup_logging()

RECENT_LIMIT = 5


def background(fn, *args):
    """Run file and process work off the main thread."""

    def run():
        try:
            fn(*args)
        except Exception:
            log.exception("background task %s failed", getattr(fn, "__name__", fn))

    threading.Thread(target=run, name="app-bg", daemon=True).start()


class AppController(NSObject):
    def init(self):
        self = objc.super(AppController, self).init()
        if self is None:
            return None
        self.machine = StateMachine()
        self.machine.add_listener(self.onStateChange)
        self.recorder = HelperRecorder(self.onRecorderEvent)
        self.pipeline = Pipeline(
            config.RECORDINGS_DIR, SubprocessLauncher(), on_change=self.onPipelineChange
        )
        self.statusMessage = None  # short error/warning shown under the status
        self.terminating = False  # quit is waiting for the helper / job
        self.quitWaits = set()
        self.hotkey = None
        self.hotkeyOK = False
        self.statusItem = None
        return self

    # --- lifecycle -------------------------------------------------------

    def applicationDidFinishLaunching_(self, notification):
        self.statusItem = NSStatusBar.systemStatusBar().statusItemWithLength_(
            NSVariableStatusItemLength
        )
        menu = NSMenu.alloc().init()
        menu.setAutoenablesItems_(False)
        menu.setDelegate_(self)
        self.statusItem.setMenu_(menu)
        self.refreshIcon()

        self.hotkey = HotKey(self.onHotkey)
        self.hotkeyOK = self.hotkey.register()
        # Resume unfinished meetings; never touch the folder being recorded.
        background(self.pipeline.resume, self.activeRecordingFolders)
        log.info("started")

    @objc.python_method
    def activeRecordingFolders(self):
        folder = self.recorder.folder
        return [folder] if folder is not None else []

    def applicationShouldTerminate_(self, sender):
        if self.terminating:
            return NSTerminateLater
        waits = set()
        if self.recorder.active:
            # Finalize the WAV headers first; the recording resumes on next launch.
            log.info("quit requested while recording; stopping helper first")
            waits.add("recorder")
        if self.pipeline.running:
            log.info("quit requested while a job runs; terminating it (resumes on next launch)")
            waits.add("job")
        if not waits:
            self.pipeline.shutdown()  # nothing runs: just stop accepting work
            return NSTerminateNow
        self.terminating = True
        self.quitWaits = waits
        if "recorder" in waits:
            self.recorder.stop()
        if "job" in waits:
            background(self.shutdownPipeline)
        return NSTerminateLater

    @objc.python_method
    def shutdownPipeline(self):
        self.pipeline.shutdown()
        AppHelper.callAfter(self.quitStepDone, "job")

    @objc.python_method
    def quitStepDone(self, what):
        if what not in self.quitWaits:
            return
        self.quitWaits.discard(what)
        if not self.quitWaits:
            NSApplication.sharedApplication().replyToApplicationShouldTerminate_(True)

    def applicationWillTerminate_(self, notification):
        if self.hotkey is not None:
            self.hotkey.unregister()
        if self.recorder.active:  # safety net; normally stopped in ShouldTerminate
            self.recorder.stop(wait=True, timeout=config.HELPER_STOP_TIMEOUT + config.HELPER_TERM_TIMEOUT + 5)
        if self.pipeline.running:  # safety net, same
            self.pipeline.shutdown()
        log.info("exiting")

    # --- state -----------------------------------------------------------

    @objc.python_method
    def onStateChange(self, old, new):
        AppHelper.callAfter(self.refreshIcon)

    @objc.python_method
    def onPipelineChange(self):
        # Called from pipeline / job reader threads.
        AppHelper.callAfter(self.refreshIcon)

    @objc.python_method
    def iconState(self):
        meetings = self.pipeline.snapshot()
        return menumodel.icon_state(
            self.machine.state, self.pipeline.busy,
            len(menumodel.awaiting_meetings(meetings)), self.pipeline.failure_unseen)

    def refreshIcon(self):
        if self.statusItem is None:
            return
        symbols, desc = menumodel.ICONS[self.iconState()]
        button = self.statusItem.button()
        image = None
        for symbol in symbols:
            image = NSImage.imageWithSystemSymbolName_accessibilityDescription_(symbol, desc)
            if image is not None:
                break
            log.warning("SF Symbol %r unavailable", symbol)
        if image is not None:
            image.setTemplate_(True)
            button.setImage_(image)
            button.setTitle_("")
        else:
            button.setImage_(None)
            button.setTitle_(desc)
        button.setToolTip_(f"Meeting Recorder: {desc}")

    @objc.python_method
    def onHotkey(self):
        log.info("hotkey pressed")
        AppHelper.callAfter(self.toggle)

    def toggle(self):
        state = self.machine.state
        if self.terminating:
            log.info("toggle ignored while quitting")
        elif state is State.IDLE:
            self.statusMessage = None
            try:
                folder = self.recorder.start()
            except RecorderError as exc:
                self.statusMessage = str(exc)
                return
            log.info("recording folder %s", folder)
            self.machine.transition(State.STARTING)
        elif state is State.STARTING:
            log.info("start cancelled by user")
            self.recorder.stop()
        elif state is State.RECORDING:
            self.recorder.stop()
            self.statusMessage = None
            self.machine.transition(State.PROCESSING)
        else:
            log.info("toggle ignored while %s", state.value)

    # --- recorder events (background thread -> main thread) --------------

    @objc.python_method
    def onRecorderEvent(self, event):
        AppHelper.callAfter(self.handleRecorderEvent, event)

    @objc.python_method
    def handleRecorderEvent(self, event):
        state = self.machine.state
        log.info("recorder event %s in state %s: %s", event.kind, state.value, event.message)
        if event.kind == "started":
            if state is State.STARTING:
                self.machine.transition(State.RECORDING)
        elif event.kind == "warning":
            if state in (State.STARTING, State.RECORDING):
                self.statusMessage = event.message
        elif event.kind == "failed":
            self.statusMessage = event.message
            if state in (State.STARTING, State.RECORDING):
                self.machine.transition(State.IDLE)
            # The helper died mid-recording: transcribe what reached the disk.
            if state is State.RECORDING and not self.terminating and event.folder.is_dir() \
                    and not track_problems(event.folder):
                background(self.pipeline.add_recording, event.folder)
        elif event.kind == "stopped":
            if state is State.PROCESSING and event.ok and not self.terminating:
                background(self.pipeline.add_recording, event.folder)
                self.machine.transition(State.IDLE)
            elif state is State.STARTING:
                self.statusMessage = "Recording cancelled"
                self.machine.transition(State.IDLE)
            else:
                if not event.ok:
                    self.statusMessage = event.message
                if state is not State.IDLE:
                    self.machine.transition(State.IDLE)
        if self.terminating and event.kind in ("stopped", "failed"):
            self.quitStepDone("recorder")

    # --- menu ------------------------------------------------------------

    def menuNeedsUpdate_(self, menu):
        # Build the model first: it still shows the failure state the user is
        # now looking at; the icon drops it right after.
        entries = menumodel.build_menu(
            recorder=self.machine.state,
            hotkey=config.HOTKEY_DISPLAY,
            hotkey_ok=self.hotkeyOK,
            job_busy=self.pipeline.busy,
            last_failed=self.pipeline.failure_unseen,
            meetings=self.pipeline.snapshot(),
            current=self.pipeline.current(),
            messages=(self.statusMessage, self.pipeline.last_message),
            templates=scan_templates(config.TEMPLATES_DIR),
            recent=self.pipeline.recent_finished(RECENT_LIMIT),
        )
        menu.removeAllItems()
        self.fillMenu(menu, entries)
        if self.pipeline.failure_unseen:
            self.pipeline.acknowledge_failure()  # on_change refreshes the icon

    @objc.python_method
    def fillMenu(self, menu, entries):
        for entry in entries:
            menu.addItem_(self.menuItem(entry))

    @objc.python_method
    def menuItem(self, entry):
        """NSMenuItem for a menumodel.Entry."""
        if entry.kind == menumodel.SEPARATOR:
            return NSMenuItem.separatorItem()
        action = f"{entry.action}:" if entry.action else None
        item = self.makeItem(entry.title, action, enabled=entry.enabled)
        if entry.payload is not None:
            item.setRepresentedObject_(entry.payload)
        if entry.tooltip:
            item.setToolTip_(entry.tooltip)
        if entry.checked is not None:
            item.setState_(NSOnState if entry.checked else NSOffState)
        if entry.kind == "submenu":
            sub = NSMenu.alloc().init()
            sub.setAutoenablesItems_(False)
            self.fillMenu(sub, entry.children)
            item.setSubmenu_(sub)
        return item

    @objc.python_method
    def makeItem(self, title, action, enabled=True):
        item = NSMenuItem.alloc().initWithTitle_action_keyEquivalent_(
            title, action, ""
        )
        if action is not None:
            item.setTarget_(self)
        item.setEnabled_(enabled)
        return item

    def toggleRecording_(self, sender):
        self.toggle()

    def templateChosen_(self, sender):
        kind, target, template = list(sender.representedObject())
        log.info("template chosen: %s for %s (%s)", template, target, kind)
        if self.terminating:
            return
        if kind == "again":
            background(self.pipeline.summarize_again, Path(target), template)
        else:
            background(self.pipeline.choose_template, Path(target), template)

    def skipSummary_(self, sender):
        folder = str(sender.representedObject())
        log.info("skip summary requested for %s", folder)
        if not self.terminating:
            background(self.pipeline.skip_summary, Path(folder))

    def retry_(self, sender):
        folder = sender.representedObject()
        log.info("retry requested for %s", folder)
        if not self.terminating:
            background(self.pipeline.retry, Path(folder))

    def openFolder_(self, sender):
        folder = str(sender.representedObject())
        # User-initiated: reveal the notes folder in Finder.
        NSWorkspace.sharedWorkspace().openURL_(NSURL.fileURLWithPath_(folder))

    def quit_(self, sender):
        NSApplication.sharedApplication().terminate_(None)


def unexpected_error_alert() -> bool:
    # Called by AppHelper.runEventLoop on an unhandled exception. Log it and
    # keep running; returning True suppresses PyObjC's alert panel.
    log.exception("unhandled exception in event loop")
    return True


class StatusItemDiagnosis(NSObject):
    """--diagnose-statusitem: is the status item hosted in the menu bar?"""

    def applicationDidFinishLaunching_(self, notification):
        self.item = NSStatusBar.systemStatusBar().statusItemWithLength_(
            NSVariableStatusItemLength)
        image = NSImage.imageWithSystemSymbolName_accessibilityDescription_(
            "mic", "Meeting Recorder")
        image.setTemplate_(True)
        self.item.button().setImage_(image)
        NSTimer.scheduledTimerWithTimeInterval_target_selector_userInfo_repeats_(
            3.0, self, "report:", None, False)

    def report_(self, timer):
        import json

        window = self.item.button().window()
        frame, screen = window.frame(), window.screen()
        top = screen.frame().origin.y + screen.frame().size.height if screen else None
        occluded = not (window.occlusionState() & NSWindowOcclusionStateVisible)
        visible = bool(screen is not None and not occluded
                       and abs(frame.origin.y + frame.size.height - top) < 2)
        result = {
            "visible": visible,
            "frame": [frame.origin.x, frame.origin.y, frame.size.width, frame.size.height],
            "screen": screen.localizedName() if screen else None,
            "screen_top": top,
            "occlusion_visible": not occluded,
            "pid": os.getpid(),
            "bundle": str(config.bundle_contents() or ""),
        }
        line = json.dumps(result)
        log.info("diagnose-statusitem: %s", line)
        print(line, flush=True)
        NSStatusBar.systemStatusBar().removeStatusItem_(self.item)
        os._exit(0 if visible else 1)


def diagnose_statusitem() -> None:
    app = NSApplication.sharedApplication()
    app.setActivationPolicy_(NSApplicationActivationPolicyAccessory)
    delegate = StatusItemDiagnosis.alloc().init()
    app.setDelegate_(delegate)
    app.run()


_instance_lock_fd = None  # held (never closed) for the process lifetime


def main(argv: list[str] | None = None) -> None:
    global _instance_lock_fd
    argv = sys.argv[1:] if argv is None else argv
    if "--diagnose-statusitem" in argv:
        diagnose_statusitem()
        return
    # Before any UI or hotkey setup: a second instance exits quietly.
    _instance_lock_fd = acquire_instance_lock(config.INSTANCE_LOCK_FILE)
    if _instance_lock_fd is None:
        log.info("another instance holds %s; exiting (pid %d)",
                 config.INSTANCE_LOCK_FILE, os.getpid())
        print("Meeting Recorder is already running", file=sys.stderr)
        sys.exit(0)
    log.info("starting (pid %d)", os.getpid())
    app = NSApplication.sharedApplication()
    app.setActivationPolicy_(NSApplicationActivationPolicyAccessory)
    controller = AppController.alloc().init()
    app.setDelegate_(controller)
    MachSignals.signal(
        signal.SIGTERM, lambda signum: app.terminate_(None)
    )
    AppHelper.runEventLoop(
        unexpectedErrorAlert=unexpected_error_alert, installInterrupt=True
    )


if __name__ == "__main__":
    main()
