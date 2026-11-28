"""System volume + media-key control.

Windows: exact master volume via pycaw (Core Audio), media keys via user32.
Anything else / pycaw failure: falls back to a no-op dummy so the rest of
the app still runs (useful for development and tests).
"""
from __future__ import annotations

import math
import sys
from typing import List, Optional, Tuple


class VolumeBackend:
    name = "dummy"

    def __init__(self) -> None:
        self._level = 0.5
        self._muted = False
        self.device_id: Optional[str] = None  # None = whatever Windows uses as default

    # which output device the volume controls
    def list_devices(self) -> List[Tuple[str, str]]:
        """(id, name) of the playback devices that are switched on and plugged in."""
        return []

    def set_device(self, device_id: Optional[str]) -> None:
        self.device_id = device_id

    def device_name(self) -> str:
        return "Windows default"

    def get(self) -> float:
        return self._level

    def set(self, level: float) -> None:
        self._level = min(1.0, max(0.0, level))

    def is_muted(self) -> bool:
        return self._muted

    def set_muted(self, muted: bool) -> None:
        self._muted = muted

    # media keys
    def play_pause(self) -> None: ...
    def next_track(self) -> None: ...
    def prev_track(self) -> None: ...

    # helpers
    def step(self, delta: float) -> float:
        """Move to the next multiple of |delta| (e.g. 2% steps: 4 -> 6 -> 8; an odd 5 -> 6).
        Works in whole percents so float drift can't make Windows show 5 instead of 6."""
        if delta > 0 and self.is_muted():
            self.set_muted(False)  # turning it up unmutes, like a car
        step = max(1, round(abs(delta) * 100))
        pct = round(self.get() * 100)  # whole percent, as Windows shows it
        if delta > 0:
            new = (pct // step + 1) * step
        else:
            new = (-(-pct // step) - 1) * step  # ceil division, then one step down
        new = min(100, max(0, new))
        # tiny nudge up so both rounding and truncation display the intended integer
        self.set(1.0 if new >= 100 else 0.0 if new <= 0 else new / 100 + 0.0005)
        return new / 100

    def toggle_mute(self) -> bool:
        self.set_muted(not self.is_muted())
        return self.is_muted()


class WindowsVolume(VolumeBackend):
    name = "windows"

    VK_MEDIA_NEXT_TRACK = 0xB0
    VK_MEDIA_PREV_TRACK = 0xB1
    VK_MEDIA_PLAY_PAUSE = 0xB3
    KEYEVENTF_EXTENDEDKEY = 0x1
    KEYEVENTF_KEYUP = 0x2

    def __init__(self, device_id: Optional[str] = None) -> None:
        import ctypes
        import comtypes  # noqa: F401  (initialises COM on this thread)

        self._user32 = ctypes.windll.user32
        self._ep = None
        self._dev_name = "Windows default"
        self.device_id = device_id
        self._endpoint()  # fail fast if no audio device

    def list_devices(self) -> List[Tuple[str, str]]:
        from pycaw.pycaw import AudioUtilities
        RENDER, ACTIVE = 0, 1  # playback devices that are enabled and plugged in
        out = []
        for d in AudioUtilities.GetAllDevices(RENDER, ACTIVE):
            try:
                out.append((d.id, d.FriendlyName or d.id))
            except Exception:
                pass
        return sorted(out, key=lambda x: x[1].lower())

    def set_device(self, device_id: Optional[str]) -> None:
        self.device_id = device_id
        self._ep = None
        self._endpoint()

    def device_name(self) -> str:
        return self._dev_name

    def _device(self):
        """The chosen device, or the Windows default when none is chosen or the chosen
        one is unplugged / switched off."""
        from pycaw.pycaw import AudioUtilities
        if self.device_id:
            try:
                dev = AudioUtilities.GetDeviceEnumerator().GetDevice(self.device_id)
                if dev is not None and dev.GetState() == 1:  # active
                    d = AudioUtilities.CreateDevice(dev)
                    self._dev_name = d.FriendlyName or "Chosen device"
                    return d
            except Exception:
                pass
        d = AudioUtilities.GetSpeakers()
        name = getattr(d, "FriendlyName", None) or "speakers"
        self._dev_name = f"Windows default ({name})" if not self.device_id else f"{name} (chosen device not found)"
        return d

    def _endpoint(self):
        if self._ep is None:
            dev = self._device()
            ep = getattr(dev, "EndpointVolume", None)
            if ep is None:  # older pycaw
                from ctypes import POINTER, cast
                from comtypes import CLSCTX_ALL
                from pycaw.pycaw import IAudioEndpointVolume

                iface = dev.Activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None)
                ep = cast(iface, POINTER(IAudioEndpointVolume))
            self._ep = ep
        return self._ep

    def _call(self, fn):
        # Default device can change (headphones plugged in) — retry once with a fresh handle.
        try:
            return fn(self._endpoint())
        except Exception:
            self._ep = None
            return fn(self._endpoint())

    def get(self) -> float:
        return float(self._call(lambda e: e.GetMasterVolumeLevelScalar()))

    def set(self, level: float) -> None:
        level = min(1.0, max(0.0, level))
        self._call(lambda e: e.SetMasterVolumeLevelScalar(level, None))

    def is_muted(self) -> bool:
        return bool(self._call(lambda e: e.GetMute()))

    def set_muted(self, muted: bool) -> None:
        self._call(lambda e: e.SetMute(int(muted), None))

    def _key(self, vk: int) -> None:
        self._user32.keybd_event(vk, 0, self.KEYEVENTF_EXTENDEDKEY, 0)
        self._user32.keybd_event(vk, 0, self.KEYEVENTF_EXTENDEDKEY | self.KEYEVENTF_KEYUP, 0)

    def play_pause(self) -> None:
        self._key(self.VK_MEDIA_PLAY_PAUSE)

    def next_track(self) -> None:
        self._key(self.VK_MEDIA_NEXT_TRACK)

    def prev_track(self) -> None:
        self._key(self.VK_MEDIA_PREV_TRACK)


def create_backend(dry_run: bool = False, device_id: Optional[str] = None) -> VolumeBackend:
    if dry_run or sys.platform != "win32":
        return VolumeBackend()
    try:
        return WindowsVolume(device_id)
    except Exception as exc:  # pragma: no cover
        print(f"[volume] Windows audio unavailable ({exc}); using dummy backend")
        return VolumeBackend()
