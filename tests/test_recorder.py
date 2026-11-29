import json

import cv2
import numpy as np

from handvolume import recorder as rec_mod
from handvolume.gestures import EventType
from handvolume.recorder import Recorder
from handvolume.tracker import HandObservation


def test_recording_saves_video_and_replayable_landmarks(tmp_path, monkeypatch):
    monkeypatch.setattr(rec_mod, "clips_folder", lambda: str(tmp_path))
    r = Recorder()
    assert not r.active
    r.start(10.0, (160, 90))
    pts = [(0.5 + i * 0.01, 0.5) for i in range(21)]
    hand = HandObservation([(80 + i, 45) for i in range(21)], pts, "Right", 0.9)
    for k in range(15):
        frame = np.full((90, 160, 3), k * 10, np.uint8)
        r.add(10.0 + k / 30, frame, 30.0, (10, 10, 40, 40), [hand], [False], {id(hand): 0},
              [EventType.NEXT_TRACK] if k == 7 else [])
    assert r.active and abs(r.elapsed(10.5) - 0.5) < 1e-9
    base = r.stop()
    assert not r.active

    rows = json.loads(open(base + ".json").read())
    assert len(rows) == 15 and rows[0]["t"] == 0.0
    assert rows[7]["events"] == ["next_track"]
    h0 = rows[0]["hands"][0]
    assert h0["hand"] == "Right" and h0["slot"] == 0 and len(h0["lm"]) == 21 and not h0["on_face"]

    cap = cv2.VideoCapture(base + ".mp4")
    n = 0
    while cap.read()[0]:
        n += 1
    assert n == 15
