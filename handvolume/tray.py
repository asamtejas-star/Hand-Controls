"""System tray icon, plus a single-instance guard (Windows).

The tray runs on its own thread and only sets flags; the main loop reads them.
"""
from __future__ import annotations

import sys
import threading
from pathlib import Path

from PIL import Image

if getattr(sys, "frozen", False):
    ASSETS = Path(sys._MEIPASS) / "assets"
else:
    ASSETS = Path(__file__).resolve().parent.parent / "assets"

_SHOW_EVENT = "Local\\HandVolume.Show"
_MUTEX = "Local\\HandVolume.Running"


class Tray:
    def __init__(self, is_enabled, get_devices=lambda: [], get_device=lambda: None,
                 is_recording=lambda: False) -> None:
        """get_devices() -> [(id, name)] of playback devices (kept up to date by the main
        loop); get_device() -> the chosen id, or None for the Windows default."""
        import pystray
        self._is_enabled = is_enabled
        self._get_devices = get_devices
        self._get_device = get_device
        self.show_requested = threading.Event()
        self.toggle_requested = threading.Event()
        self.quit_requested = threading.Event()
        self.device_requested = threading.Event()
        self.record_requested = threading.Event()
        self.requested_device = None  # id to switch to (None = Windows default)
        menu = pystray.Menu(
            pystray.MenuItem("Show window", lambda: self.show_requested.set(), default=True),
            pystray.MenuItem("Pause gestures", lambda: self.toggle_requested.set(),
                             checked=lambda item: not self._is_enabled()),
            pystray.MenuItem("Volume device", pystray.Menu(self._device_items)),
            pystray.MenuItem(lambda item: "Stop recording" if is_recording() else "Record a clip",
                             lambda: self.record_requested.set()),
            pystray.Menu.SEPARATOR,
            pystray.MenuItem("Quit", lambda: self.quit_requested.set()),
        )
        self._icon = pystray.Icon("HandVolume", Image.open(ASSETS / "icon.png"),
                                  "Hand Controls", menu)
        threading.Thread(target=self._icon.run, daemon=True).start()

    def _device_items(self):
        import pystray

        def item(label, dev_id):
            return pystray.MenuItem(label, lambda: self._choose(dev_id), radio=True,
                                    checked=lambda _: self._get_device() == dev_id)

        yield item("Windows default", None)
        yield pystray.Menu.SEPARATOR
        for dev_id, name in self._get_devices():
            yield item(name, dev_id)

    def _choose(self, dev_id) -> None:
        self.requested_device = dev_id
        self.device_requested.set()

    def refresh(self) -> None:
        self._icon.update_menu()

    def notify(self, text: str) -> None:
        try:
            self._icon.notify(text, "Hand Controls")
        except Exception:
            pass

    def stop(self) -> None:
        try:
            self._icon.stop()
        except Exception:
            pass


class SingleInstance:
    """First copy owns a named mutex; later copies ask it to show its window and exit."""

    def __init__(self) -> None:
        self.first = True
        self._event = None
        if sys.platform != "win32":
            return
        import ctypes
        k32 = ctypes.windll.kernel32
        k32.CreateMutexW.restype = ctypes.c_void_p
        k32.CreateEventW.restype = ctypes.c_void_p
        self._k32 = k32
        self._mutex = k32.CreateMutexW(None, False, _MUTEX)
        self.first = k32.GetLastError() != 183  # ERROR_ALREADY_EXISTS
        self._event = k32.CreateEventW(None, False, False, _SHOW_EVENT)  # auto-reset

    def wake_other(self) -> None:
        if self._event:
            self._k32.SetEvent(ctypes_handle(self._event))

    def show_requested(self) -> bool:
        if not self._event:
            return False
        return self._k32.WaitForSingleObject(ctypes_handle(self._event), 0) == 0


def ctypes_handle(h):
    import ctypes
    return ctypes.c_void_p(h)
