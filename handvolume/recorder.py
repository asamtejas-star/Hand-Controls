"""Clip recording (R key or the tray menu), for tuning gestures on real movements.

Each recording saves two files in Documents\\Hand Controls clips:
  clip-<time>.mp4   the camera picture (mirrored, as the app sees it, no overlay)
  clip-<time>.json  per frame: time, fps, face box, every hand's landmarks and
                    which gesture events fired, so the clip can be replayed
                    through the recognizer in tests.
Nothing leaves the PC.
"""
from __future__ import annotations

import json
import os
import queue
import threading
import time
from typing import List, Optional

import cv2

MAX_SECONDS = 120.0  # stop by itself if left running


def clips_folder() -> str:
    home = os.path.expanduser("~")
    docs = os.path.join(home, "Documents")
    return os.path.join(docs if os.path.isdir(docs) else home, "Hand Controls clips")


class Recorder:
    def __init__(self) -> None:
        self.rows: Optional[List[dict]] = None
        self.started = 0.0
        self._video = None
        self._base = ""

    @property
    def active(self) -> bool:
        return self.rows is not None

    def elapsed(self, now: float) -> float:
        return now - self.started if self.active else 0.0

    def start(self, now: float, frame_size) -> None:
        folder = clips_folder()
        os.makedirs(folder, exist_ok=True)
        self._base = os.path.join(folder, time.strftime("clip-%Y%m%d-%H%M%S"))
        w, h = frame_size
        self._video = cv2.VideoWriter(self._base + ".mp4", cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (w, h))
        if not self._video.isOpened():
            self._video = None  # no video codec: still keep the landmark data
        else:
            # encode on a background thread: doing it in the main loop dropped the
            # app from ~30 to ~18 fps while recording, which made the clips untypical
            self._queue = queue.Queue(maxsize=90)
            self._writer = threading.Thread(target=self._write_frames, args=(self._video, self._queue), daemon=True)
            self._writer.start()
        self.rows = []
        self.started = now

    @staticmethod
    def _write_frames(video, q) -> None:
        while True:
            frame = q.get()
            if frame is None:
                return
            video.write(frame)

    def add(self, now: float, frame, fps: float, face_box, hands, on_face, slot_of, events,
            work_ms: float = None) -> None:
        """frame: the clean camera picture (before the overlay is drawn on it). work_ms: time
        spent tracking this frame (a low fps with a small work_ms = the camera is slow)."""
        if not self.active:
            return
        if self._video is not None:
            try:
                self._queue.put_nowait(frame.copy())
            except queue.Full:
                pass  # encoder fell behind: skip a video frame rather than slow the app down
        self.rows.append({
            "t": round(now - self.started, 4),
            "fps": round(fps, 1),
            "work_ms": round(work_ms, 1) if work_ms is not None else None,
            "light": int(frame[::16, ::16].mean()),  # dim rooms make webcams drop frames
            "face": list(face_box) if face_box else None,
            "events": [e.value for e in events],
            "hands": [{"lm": [[round(v, 5) for v in p] for p in x.points],
                       "px": [list(p) for p in x.pixels],
                       "world": [[round(v, 5) for v in p] for p in x.world] if x.world else None,
                       "hand": x.handedness,
                       "on_face": bool(f),
                       "slot": slot_of.get(id(x))}
                      for x, f in zip(hands, on_face)],
        })

    def stop(self) -> str:
        """Save and return the path (without extension)."""
        if self._video is not None:
            self._queue.put(None)      # let the encoder finish what's queued
            self._writer.join(timeout=10)
            self._video.release()
            self._video = None
        with open(self._base + ".json", "w") as f:
            json.dump(self.rows, f, separators=(",", ":"))
        self.rows = None
        return self._base
