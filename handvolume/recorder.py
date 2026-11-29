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
        self.rows = []
        self.started = now

    def add(self, now: float, frame, fps: float, face_box, hands, on_face, slot_of, events) -> None:
        """frame: the clean camera picture (before the overlay is drawn on it)."""
        if not self.active:
            return
        if self._video is not None:
            self._video.write(frame)
        self.rows.append({
            "t": round(now - self.started, 4),
            "fps": round(fps, 1),
            "face": list(face_box) if face_box else None,
            "events": [e.value for e in events],
            "hands": [{"lm": [[round(v, 5) for v in p] for p in x.points],
                       "px": [list(p) for p in x.pixels],
                       "hand": x.handedness,
                       "on_face": bool(f),
                       "slot": slot_of.get(id(x))}
                      for x, f in zip(hands, on_face)],
        })

    def stop(self) -> str:
        """Save and return the path (without extension)."""
        if self._video is not None:
            self._video.release()
            self._video = None
        with open(self._base + ".json", "w") as f:
            json.dump(self.rows, f, separators=(",", ":"))
        self.rows = None
        return self._base
