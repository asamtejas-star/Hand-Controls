"""Main loop: camera -> hand tracker -> gesture recognizer -> system volume."""
from __future__ import annotations

import argparse
import sys
import threading
import time

import cv2

from . import settings
from .gestures import EventType, GestureConfig, GestureState
from .multihand import MultiHand
from .tracker import FaceGuard, HandTracker
from .osd import G_NEXT, G_PLAY_PAUSE, G_PREV, OSD
from .recorder import MAX_SECONDS, Recorder, clips_folder
from .tray import SingleInstance, Tray
from .ui import Overlay
from .volume import create_backend

WINDOW = "Hand Controls"


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Control system volume with hand gestures.")
    p.add_argument("--camera", type=int, default=0, help="camera index (default 0)")
    p.add_argument("--width", type=int, default=960)
    p.add_argument("--height", type=int, default=540)
    p.add_argument("--step", type=float, default=2.0, help="volume change per step, in %% (default 2)")
    p.add_argument("--deg-per-step", type=float, default=30.0,
                   help="degrees of circling per volume step (default 30)")
    p.add_argument("--no-preview", action="store_true", help="run headless, no window")
    p.add_argument("--dry-run", action="store_true", help="don't touch real system volume")
    return p.parse_args(argv)


def open_camera(index: int, width: int, height: int):
    backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
    cap = cv2.VideoCapture(index, backend)
    if not cap.isOpened():
        cap = cv2.VideoCapture(index)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, 30)  # ask for full speed; webcams drop to ~15 fps in dim light otherwise
    return cap


class CameraReader:
    """Reads the camera on its own thread, so getting the next picture (some webcams
    only send full 1080p, ~5-16 ms of work a frame to unpack) overlaps with tracking the
    last one instead of adding to it."""

    def __init__(self, cap, width: int) -> None:
        self.cap, self.width = cap, width
        self._cond = threading.Condition()
        self._frame, self._t, self._seq, self._ok = None, 0.0, 0, True
        self._stop = False
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._stop:
            ok, frame = self.cap.read()
            t = time.monotonic()
            if ok:
                if frame.shape[1] > self.width:  # some cameras ignore the requested size
                    scale = self.width / frame.shape[1]
                    frame = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
                frame = cv2.flip(frame, 1)  # mirror so movements match what you see
            with self._cond:
                self._ok, self._frame, self._t = ok, frame, t
                self._seq += 1
                self._cond.notify_all()
            if not ok:
                return

    def read(self, last_seq: int, timeout: float = 3.0):
        """The next picture after last_seq: (ok, frame, time taken, seq)."""
        with self._cond:
            self._cond.wait_for(lambda: self._seq != last_seq or not self._ok, timeout)
            if self._seq == last_seq:
                return False, None, 0.0, last_seq
            return self._ok, self._frame, self._t, self._seq

    def stop(self) -> None:
        self._stop = True
        self._thread.join(timeout=2.0)


def _raise_priority() -> None:
    """Above normal priority (Windows): a game or recorder keeping the processor busy
    otherwise starves the hand tracking and the frame rate drops."""
    if sys.platform != "win32":
        return
    try:
        import ctypes
        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = ctypes.c_void_p  # a handle: a plain int gets cut short on 64-bit
        k32.SetPriorityClass.argtypes = (ctypes.c_void_p, ctypes.c_uint32)
        k32.SetPriorityClass(k32.GetCurrentProcess(), 0x8000)  # ABOVE_NORMAL_PRIORITY_CLASS
    except Exception:
        pass


def _set_window_icon(title: str) -> None:
    """Give the preview window the exe's icon (Windows, packaged build only)."""
    if sys.platform != "win32" or not getattr(sys, "frozen", False):
        return
    try:
        import ctypes
        user32, shell32 = ctypes.windll.user32, ctypes.windll.shell32
        hwnd = user32.FindWindowW("Main HighGUI class", title)
        large, small = ctypes.c_void_p(), ctypes.c_void_p()
        if hwnd and shell32.ExtractIconExW(sys.executable, 0, ctypes.byref(large),
                                           ctypes.byref(small), 1):
            user32.SendMessageW(hwnd, 0x0080, 1, large)  # WM_SETICON, ICON_BIG
            user32.SendMessageW(hwnd, 0x0080, 0, small)  # ICON_SMALL
    except Exception:
        pass


def _bring_to_front(title: str) -> None:
    if sys.platform == "win32":
        import ctypes
        hwnd = ctypes.windll.user32.FindWindowW("Main HighGUI class", title)
        if hwnd:
            ctypes.windll.user32.ShowWindow(hwnd, 9)  # SW_RESTORE
            ctypes.windll.user32.SetForegroundWindow(hwnd)


def _safe_devices(volume):
    try:
        return volume.list_devices()
    except Exception as exc:
        print(f"[volume] couldn't list devices: {exc}")
        return []


def main(argv=None) -> int:
    args = parse_args(argv)
    instance = SingleInstance()
    if not instance.first and not args.no_preview:
        instance.wake_other()  # already running (maybe in the tray): show that one
        return 0
    cfg = GestureConfig(degrees_per_step=args.deg_per_step)
    multi = MultiHand(cfg)  # one gesture recognizer per hand in view
    prefs = settings.load()
    volume = create_backend(dry_run=args.dry_run, device_id=prefs.get("volume_device"))
    devices = _safe_devices(volume)  # playback devices for the tray menu, refreshed every few seconds
    devices_t = time.monotonic()
    tracker = HandTracker()
    face = FaceGuard()
    overlay = Overlay(fist_mute=cfg.fist_mute)
    osd = OSD()
    step = args.step / 100.0

    cap = open_camera(args.camera, args.width, args.height)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera {args.camera}. "
                           "Is another app using it, or is camera access blocked in Windows privacy settings?")

    _raise_priority()
    reader = CameraReader(cap, args.width)
    seq = 0
    print(f"Hand Controls running (audio backend: {volume.name}). "
          + ("Ctrl+C to quit." if args.no_preview else "Press q in the window to quit."))

    enabled = True
    window_ready = False
    visible = not args.no_preview  # window shown (False = hidden in the tray)
    told_about_tray = False
    recorder = Recorder()
    record_toggle = False
    tray = None if args.no_preview else Tray(lambda: enabled, lambda: devices, lambda: volume.device_id,
                                             is_recording=lambda: recorder.active)
    t0 = time.monotonic()
    fps, last = 0.0, t0
    try:
        while True:
            ok, frame, now, seq = reader.read(seq)
            if not ok:
                print("Camera read failed")
                break
            h, w = frame.shape[:2]
            work_start = time.perf_counter()

            ts_ms = int((now - t0) * 1000)
            hands = tracker.process_all(frame, ts_ms)
            face.update(frame, ts_ms, now, hands)  # after the hands: a hand can be mistaken for a face
            # each hand has its own recognizer; the same gesture from both hands only counts once
            hand_on_face = [face.hand_on_face(x) for x in hands]
            events = multi.update(hands, hand_on_face, now)
            work_ms = (time.perf_counter() - work_start) * 1000  # tracking + gestures, for clips
            main_slot = multi.primary()
            hand = main_slot.hand if main_slot else None
            state = main_slot.state if main_slot else GestureState()

            # clip recording (R key / tray): the clean camera picture plus what was tracked
            if record_toggle or (tray is not None and tray.record_requested.is_set()):
                record_toggle = False
                if tray is not None:
                    tray.record_requested.clear()
                if recorder.active:
                    path = recorder.stop()
                    overlay.toast("Clip saved", 2.0)
                    print(f"saved {path}.json / .mp4")
                    if tray is not None:
                        tray.notify(f"Clip saved to {clips_folder()}")
                else:
                    recorder.start(now, (w, h))
                    overlay.toast("Recording  ·  press R to stop", 1.5)
                if tray is not None:
                    tray.refresh()
            if recorder.active:
                recorder.add(now, frame, fps, face.box, hands, hand_on_face,
                             {id(s.hand): s.order for s in multi.slots if s.hand is not None}, events,
                             work_ms=work_ms)
                if recorder.elapsed(now) > MAX_SECONDS:
                    record_toggle = True  # stop next frame (long clips are hard to send anyway)

            if tray is not None:
                if tray.quit_requested.is_set():
                    break
                if tray.toggle_requested.is_set():
                    tray.toggle_requested.clear()
                    enabled = not enabled
                    tray.refresh()
                if tray.device_requested.is_set():  # picked in the tray's "Volume device" menu
                    tray.device_requested.clear()
                    try:
                        volume.set_device(tray.requested_device)
                        settings.save({"volume_device": volume.device_id})
                        osd.volume(volume.get(), volume.is_muted())
                        tray.notify(f"Volume now controls: {volume.device_name()}")
                    except Exception as exc:
                        print(f"[volume] couldn't switch device: {exc}")
                    tray.refresh()
                if now - devices_t > 5.0:  # devices plugged in / unplugged
                    devices_t = now
                    fresh = _safe_devices(volume)
                    if fresh != devices:
                        devices = fresh
                        volume.set_device(volume.device_id)  # chosen one may be back (or gone)
                        tray.refresh()
                if tray.show_requested.is_set() or instance.show_requested():
                    tray.show_requested.clear()
                    if visible:
                        _bring_to_front(WINDOW)
                    visible = True

            if enabled:
                for ev in events:
                    # each action pops up at the bottom of the screen, window open or not
                    if ev == EventType.VOLUME_UP:
                        osd.volume(volume.step(+step), volume.is_muted())
                    elif ev == EventType.VOLUME_DOWN:
                        osd.volume(volume.step(-step), volume.is_muted())
                    elif ev == EventType.MUTE_TOGGLE:
                        volume.toggle_mute()
                        osd.volume(volume.get(), volume.is_muted())
                    elif ev == EventType.PLAY_PAUSE:
                        volume.play_pause(); osd.message(G_PLAY_PAUSE, "Play / Pause")
                    elif ev == EventType.NEXT_TRACK:
                        volume.next_track(); osd.message(G_NEXT, "Next track")
                    elif ev == EventType.PREV_TRACK:
                        volume.prev_track(); osd.message(G_PREV, "Previous track")
                    if args.no_preview:
                        print(ev.value)

            dt = now - last
            last = now
            if dt > 0:
                fps = 0.9 * fps + 0.1 * (1.0 / dt)

            if visible:
                aspect = w / h
                to_px = lambda p: (int(p[0] / aspect * w), int(p[1] * h))
                others = [(s.hand, s.state) for s in multi.slots
                          if s.hand is not None and s is not main_slot]
                overlay.draw(frame, hand, state, volume.get(), volume.is_muted(),
                             enabled, fps, cfg.degrees_per_step, to_px,
                             others=others + [x for x in hands if x is not hand
                                              and all(x is not o for o, _ in others)],
                             dial_zone=cfg.dial_deadzone_deg,
                             recording=recorder.elapsed(now) if recorder.active else None)
                if not window_ready:
                    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
                    cv2.resizeWindow(WINDOW, w, h)
                cv2.imshow(WINDOW, frame)
                if not window_ready:
                    _set_window_icon(WINDOW)
                    _bring_to_front(WINDOW)
                    window_ready = True
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord(" "):
                    enabled = not enabled
                    tray.refresh()
                if key in (ord("r"), ord("R")):
                    record_toggle = True  # start / stop a clip (handled next frame)
                if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    # closed with X: hide to the tray, keep listening for gestures
                    cv2.destroyAllWindows()
                    visible = window_ready = False
                    if not told_about_tray:
                        tray.notify("Still running in the tray. Right-click the icon to quit.")
                        told_about_tray = True
    except KeyboardInterrupt:
        pass
    finally:
        if recorder.active:  # quitting mid-recording still saves the clip
            recorder.stop()
        reader.stop()
        cap.release()
        tracker.close()
        face.close()
        cv2.destroyAllWindows()
        osd.close()
        if tray is not None:
            tray.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
