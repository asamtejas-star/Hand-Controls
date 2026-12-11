"""Hand landmark detection using the MediaPipe Tasks HandLandmarker."""
from __future__ import annotations

import math
import os
import sys
import urllib.request
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python import vision

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/latest/hand_landmarker.task"
)
FACE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_detector/"
    "blaze_face_short_range/float16/latest/blaze_face_short_range.tflite"
)
if getattr(sys, "frozen", False):  # running as a PyInstaller exe: models are bundled
    MODEL_DIR = Path(sys._MEIPASS) / "models"
else:
    MODEL_DIR = Path(__file__).resolve().parent.parent / "models"
DEFAULT_MODEL = MODEL_DIR / "hand_landmarker.task"
FACE_MODEL = MODEL_DIR / "blaze_face_short_range.tflite"

# Bone connections for drawing (pairs of landmark indices)
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]


@dataclass
class HandObservation:
    pixels: List[Tuple[int, int]]          # landmark positions in frame pixels (for drawing)
    points: List[Tuple[float, float]]      # aspect-corrected units (1.0 == frame height) for gestures
    handedness: str
    score: float
    # 3D joint positions in metres, centred on the hand (MediaPipe "world" landmarks).
    # Recorded for telling hand shapes apart that look alike flat on camera
    # (an OK-sign pinch vs holding a phone); not used by gestures yet.
    world: Optional[List[Tuple[float, float, float]]] = None


def ensure_model(path: Path = DEFAULT_MODEL, url: str = MODEL_URL) -> Path:
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[tracker] downloading model to {path} ...")
    tmp = path.with_suffix(".part")
    urllib.request.urlretrieve(url, tmp)
    os.replace(tmp, path)
    return path


class HandTracker:
    def __init__(self, model_path: Optional[Path] = None, min_confidence: float = 0.6,
                 num_hands: int = 2):
        model = ensure_model(Path(model_path) if model_path else DEFAULT_MODEL)
        options = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model)),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=num_hands,
            min_hand_detection_confidence=min_confidence,
            min_hand_presence_confidence=min_confidence,
            min_tracking_confidence=0.5,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)
        self._last_ts = -1

    def process_all(self, frame_bgr, timestamp_ms: int) -> List[HandObservation]:
        h, w = frame_bgr.shape[:2]
        ts = max(int(timestamp_ms), self._last_ts + 1)  # must be strictly increasing
        self._last_ts = ts
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect_for_video(image, ts)
        aspect = w / h
        hands = []
        for k, lms in enumerate(result.hand_landmarks or []):
            pixels = [(int(l.x * w), int(l.y * h)) for l in lms]
            points = [(l.x * aspect, l.y) for l in lms]
            handed, score = "unknown", 0.0
            if result.handedness and k < len(result.handedness) and result.handedness[k]:
                cat = result.handedness[k][0]
                # On our mirrored frames MediaPipe's label comes out swapped (verified on
                # recorded video: a right hand is reported as "Left"), so flip it back.
                handed = {"Left": "Right", "Right": "Left"}.get(cat.category_name, cat.category_name)
                score = cat.score
            world = None
            if result.hand_world_landmarks and k < len(result.hand_world_landmarks):
                world = [(l.x, l.y, l.z) for l in result.hand_world_landmarks[k]]
            hands.append(HandObservation(pixels, points, handed, score, world))
        return hands

    def process(self, frame_bgr, timestamp_ms: int) -> Optional[HandObservation]:
        hands = self.process_all(frame_bgr, timestamp_ms)
        return hands[0] if hands else None

    def close(self) -> None:
        self._landmarker.close()


def head_zone(box: Tuple[int, int, int, int]) -> List[Tuple[float, float, float, float]]:
    """The whole head as two boxes (x0, y0, x1, y1 in pixels), grown from the
    detected face box: wide at the top for hair, temples and ears, narrow lower
    down so it only covers the cheeks, jaw and just below the chin. A hand held
    up beside the chin, at the same distance as the face, was being ignored
    when the zone was one big box."""
    x, y, w, h = box
    upper = (x - 0.5 * w, y - 1.0 * h, x + 1.5 * w, y + 0.55 * h)   # hair, temples, ears
    lower = (x - 0.15 * w, y + 0.55 * h, x + 1.15 * w, y + 1.15 * h)  # cheeks, jaw, chin
    return [upper, lower]


def head_overlap(box: Tuple[int, int, int, int], pixels: List[Tuple[int, int]]) -> float:
    """Fraction of the hand's landmarks inside the head zone."""
    zones = head_zone(box)
    inside = lambda px, py: any(x0 <= px <= x1 and y0 <= py <= y1 for x0, y0, x1, y1 in zones)
    return sum(1 for px, py in pixels if inside(px, py)) / len(pixels)


def hand_size_px(pixels: List[Tuple[int, int]]) -> float:
    """Hand length in pixels: the longest of wrist->index/middle/pinky knuckle,
    so a tilted hand isn't measured too small."""
    w = pixels[0]
    d = lambda i: ((pixels[i][0] - w[0]) ** 2 + (pixels[i][1] - w[1]) ** 2) ** 0.5
    return max(d(9), d(5), d(17) * 1.1)


def touching_head(overlap: float, hand_px: float, face_w: float,
                  overlap_min: float = 0.4, in_front_ratio: float = 0.75) -> bool:
    """A hand overlapping the head counts as *touching* it only when it looks
    small next to the face, i.e. it's about as far from the camera as the face.
    A hand held up in front of the face is closer to the camera and looks
    bigger (measured on recorded video: 0.78-1.06 face widths), so it still works."""
    return overlap >= overlap_min and hand_px / max(face_w, 1.0) < in_front_ratio


def fingertips_on_head(box: Tuple[int, int, int, int], pixels: List[Tuple[int, int]],
                       reach: float = 1.2) -> bool:
    """Thumb and index tips both on the head, out to the ears: touching the face,
    fiddling with an earbud or glasses. Most of the hand can hang below or beside
    the head then (only 10-38% of it inside the head zone in the user's 2026-11-29
    earbud clip, where the tips sat 0.93-1.32 face widths from the face's left
    edge). A pinch held up beside the head for the volume sits further out
    (1.22-1.6), so `reach` stops at 1.2 face widths either side."""
    x, y, w, h = box
    on_head = lambda px, py: x - (reach - 1) * w <= px <= x + reach * w and y - 0.3 * h <= py <= y + 1.0 * h
    # under the chin, as when resting the chin on the hand: tips 1.0-1.3 face heights
    # down, within the face's width (2026-11-30 clip). Pinches held beside the head
    # are further out to the side, so they're not affected.
    under_chin = lambda px, py: x - 0.1 * w <= px <= x + 1.1 * w and y + 1.0 * h <= py <= y + 1.4 * h
    # each tip in either place: fingers on the chin with the thumb tucked below it
    # put one tip in each (2026-11-30 clip)
    return all(on_head(*pixels[i]) or under_chin(*pixels[i]) for i in (4, 8))


COVERING_FACE = 2  # hand_touching_head's answer when the hand is firmly on the face or body


def hand_touching_head(box: Tuple[int, int, int, int], face_w: float, pixels: List[Tuple[int, int]],
                       overlap_min: float = 0.4, in_front_ratio: float = 0.75,
                       tips_extra_ratio: float = 0.05, shoulder_ratio: float = 0.8,
                       covering_min: float = 0.5) -> int:
    """Most of the hand over the head, or its fingertips on it, at the face's distance.
    Fingertips on the head get a slightly looser distance test: resting the chin on
    the hand measured 0.68-0.76 (hand / face size), right on the 0.75 line.
    0 = not touching; 1 = touching; COVERING_FACE = firmly there: most of the hand over
    the face, or on the shoulder. A flick doesn't end like that: it's the hand going
    back to the face (2026-12-03 clip, winding up for the next usher) or down to rest."""
    ratio = hand_size_px(pixels) / max(face_w, 1.0)
    overlap = head_overlap(box, pixels)
    touching = ((ratio < in_front_ratio and overlap >= overlap_min)
                or (ratio < in_front_ratio + tips_extra_ratio and fingertips_on_head(box, pixels))
                or (ratio < shoulder_ratio and on_shoulder(box, pixels, ratio))
                or (ratio < in_front_ratio and resting_on_lower_face(box, pixels, side=0.25, top_min=0.7))
                or (ratio < 1.0 and resting_on_lower_face(box, pixels))
                or (ratio < shoulder_ratio and on_neck(box, pixels)))
    if not touching:
        return 0
    # firmly on the body: over the face or on the shoulder (a hand at the chin may be
    # held out in front of it: a flick passing there still counts, new-angle clip 11.0 s)
    firm = overlap >= covering_min or (ratio < shoulder_ratio and on_shoulder(box, pixels, ratio))
    return COVERING_FACE if firm else 1


def on_shoulder(box: Tuple[int, int, int, int], pixels: List[Tuple[int, int]],
                ratio: float = 0.7, ratio_min: float = 0.63) -> bool:
    """Thumb and index at the shoulder: beside the face, chin level or below, with the
    wrist hanging well below them. Used with the size test: on the shoulder the hand is
    at the body's distance (0.55-0.77 x face width, 2026-12-01 clip), while a pinch held
    up there for the volume is out toward the camera (0.83-0.95).
    ratio: hand / face size. A pinch held low out to the side, arm stretched sideways and
    back, is further from the camera than the shoulder: 0.53-0.56 (2026-12-01 21:13 clip)
    against 0.70-0.77 for the pinch on the shoulder, so thumb and index together need
    ratio_min. An open hand there still counts at any size: a hand holding a phone low
    and swinging out as you shift in the chair isn't a flick (2026-12-01 17:54 clip, 0.4)."""
    x, y, w, h = box
    tx, ty = (pixels[4][0] + pixels[8][0]) / 2, (pixels[4][1] + pixels[8][1]) / 2
    u, v = (tx - (x + w / 2)) / w, (ty - y) / h
    wv = (pixels[0][1] - y) / h
    gap = math.dist(pixels[4], pixels[8]) / max(math.dist(pixels[0], pixels[9]), 1.0)
    if v >= 0.85 and 0.7 <= abs(u) <= 1.6 and wv >= 1.5 and (ratio >= ratio_min or gap >= 0.5):
        return True
    # head turned away from that shoulder: the face box moves off, so the shoulder sits
    # further out to the side and higher against the face (2026-12-01 clip: 1.6-1.8 face
    # widths out, fingers 0.6-0.9 down, wrist 1.36). No real pinch in the clips sits there.
    # Only with the thumb and index together: an open hand there is starting a flick.
    return v >= 0.55 and 1.4 <= abs(u) <= 2.4 and wv >= 1.25 and gap < 0.5


def on_neck(box: Tuple[int, int, int, int], pixels: List[Tuple[int, int]],
            out_min: float = 0.3) -> bool:
    """Thumb and index on the side of the neck: beside the face at jaw / neck height, the
    wrist lower and further in, so the fingers point out to the side (2026-12-10 clip,
    head tilted down: fingers 0.98-1.26 face widths out, 0.85-0.97 down, wrist 0.45-0.56
    face widths further in). A pinch held up beside the face for the volume comes in
    from outside: the wrist further out than the fingers in every real one (0.35-1.13)."""
    x, y, w, h = box
    cx = x + w / 2
    tx, ty = (pixels[4][0] + pixels[8][0]) / 2, (pixels[4][1] + pixels[8][1]) / 2
    u, v = (tx - cx) / w, (ty - y) / h
    side = 1 if u > 0 else -1
    out = (tx - pixels[0][0]) * side / w  # how far the fingers are out past the wrist
    wv = (pixels[0][1] - y) / h
    return 0.6 <= abs(u) <= 1.6 and 0.7 <= v <= 1.3 and wv >= 1.15 and out >= out_min


def resting_on_lower_face(box: Tuple[int, int, int, int], pixels: List[Tuple[int, int]],
                          side: float = 0.0, top_min: float = 0.5) -> bool:
    """Hand coming up from below onto the mouth or chin: the wrist below the chin and
    the highest fingertip at mouth/chin level, within the face's width. The size test
    can't tell this from a hand held out in front: with the head turned the face looks
    smaller and the hand measured 0.77-0.92 (2026-11-30 clip). A gesture shown to the
    camera points up, past the mouth.
    side: how far past the face box's sides (in face widths) still counts. With the head
    turned in profile, a hand fidgeting under the jaw sits just behind the face box
    (fingertips 0.07-0.15 past it while it read as a pinch, 2026-12-01 clip, at chin
    level: 0.75-0.9 down). Only used for a hand at the face's distance, with top_min 0.7:
    real pinches held beside the face sit further out (0.27+) and higher (2026-11-30)."""
    x, y, w, h = box
    top = min((4, 8, 12, 16, 20), key=lambda i: pixels[i][1])
    tu, tv = (pixels[top][0] - x) / w, (pixels[top][1] - y) / h
    return (pixels[0][1] - y) / h > 1.2 and top_min <= tv <= 1.15 and -0.1 - side <= tu <= 1.1 + side


def box_is_a_hand(box, hands_px, min_inside: float = 0.7) -> bool:
    """The face detector sometimes boxes a hand held beside the head as a face. Such a
    box holds 71-100% of that hand's landmarks; a real face box held at most 67%, with
    a hand resting on the face (recorded clips, 2026-11-29/30)."""
    x, y, w, h = box
    return any(sum(1 for a, b in px if x <= a <= x + w and y <= b <= y + h) >= min_inside * len(px)
               for px in hands_px)


def pick_face_box(boxes, current, face_w, max_jump: float = 0.75, hands_px=()):
    """Which detection is the face. The detector sometimes takes a pinching hand held
    beside the head for a face (2026-11-30 clip: the box jumped between the face and
    the hand every few frames, and the hand flickered between "on the face" and not).
    So follow the face already being tracked: the detection nearest it, and none if
    they're all more than `max_jump` face widths away. With no face yet, the biggest."""
    boxes = [b for b in boxes if not box_is_a_hand(b, hands_px)]
    if not boxes:
        return None
    if current is None:
        return max(boxes, key=lambda b: b[2] * b[3])
    cx, cy = current[0] + current[2] / 2, current[1] + current[3] / 2
    dist = lambda b: ((b[0] + b[2] / 2 - cx) ** 2 + (b[1] + b[3] / 2 - cy) ** 2) ** 0.5
    near = min(boxes, key=dist)
    return near if dist(near) <= max_jump * (face_w or current[2]) else None


class FaceGuard:
    """Detects the face so a hand touching the head can be ignored.

    "Touching" = overlapping the head zone (face, hair, temples, chin) AND at
    about the face's distance from the camera (see touching_head). A hand held
    in front of the face is closer to the camera, so all gestures still work.
    The face's normal size is taken from moments when nothing covers it,
    because a hand over the face makes the detector's box swell to include it.
    The last face box is remembered while a hand covers the face.
    """

    def __init__(self, overlap_min: float = 0.4, remember_s: float = 1.5,
                 min_confidence: float = 0.5, in_front_ratio: float = 0.75):
        model = ensure_model(FACE_MODEL, FACE_MODEL_URL)
        options = vision.FaceDetectorOptions(
            base_options=BaseOptions(model_asset_path=str(model)),
            running_mode=vision.RunningMode.VIDEO,
            min_detection_confidence=min_confidence,
        )
        self._detector = vision.FaceDetector.create_from_options(options)
        self.overlap_min = overlap_min
        self.remember_s = remember_s
        self.box: Optional[Tuple[int, int, int, int]] = None  # x, y, w, h in pixels
        self._box_t = -1e9
        self._now = 0.0
        self._last_ts = -1
        self.last_overlap: float = 0.0
        self.last_ratio: Optional[float] = None
        self.in_front_ratio = in_front_ratio
        self._widths = deque(maxlen=90)  # recent face widths (~3 s)
        self._far_run = 0  # frames in a row where only something far from the face was detected

    @property
    def face_width(self) -> Optional[float]:
        """Normal face width: a low percentile of recent widths, since a hand
        over the face only ever makes the detected box bigger."""
        if not self._widths:
            return None
        s = sorted(self._widths)
        return s[len(s) // 4]

    def update(self, frame_bgr, timestamp_ms: int, now_s: float, hands=()) -> None:
        """hands: this frame's HandObservations, so a hand mistaken for a face is skipped."""
        ts = max(int(timestamp_ms), self._last_ts + 1)
        self._last_ts = ts
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        result = self._detector.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts)
        self._now = now_s
        boxes = [(d.bounding_box.origin_x, d.bounding_box.origin_y, d.bounding_box.width, d.bounding_box.height)
                 for d in (result.detections or [])]
        recent = self.box if now_s - self._box_t <= self.remember_s else None
        hands_px = [h.pixels for h in hands]
        boxes = [b for b in boxes if not box_is_a_hand(b, hands_px)]
        b = pick_face_box(boxes, recent, self.face_width)
        # Only something far away looks like a face. For a frame or two that's a hand
        # mistaken for one; if it lasts, the face really is there (or the box being
        # followed was the mistake, e.g. the app started on such a frame): switch.
        self._far_run = self._far_run + 1 if (b is None and boxes) else 0
        if self._far_run >= 10:
            b = pick_face_box(boxes, None, None)
            self._far_run = 0
        if b is not None:
            self._widths.append(b[2])
            fw = self.face_width
            # a box swollen by a hand over the face would misplace the head zone: keep the last good one
            if self.box is None or b[2] <= 1.15 * fw:
                self.box = b
            self._box_t = now_s
        elif boxes:
            pass  # only something far from the face looked like a face: keep the face where it was
        elif now_s - self._box_t > self.remember_s:
            # Only forget the face once nothing is covering it: a hand on the face
            # hides it from the detector, so it keeps the box alive (see hand_on_face).
            self.box = None

    def hand_on_face(self, hand: "HandObservation") -> int:
        self.last_overlap, self.last_ratio = 0.0, None
        if self.box is None:
            return False
        self.last_overlap = head_overlap(self.box, hand.pixels)
        if self.last_overlap >= self.overlap_min:
            self._box_t = self._now  # face is hidden behind the hand, not gone
        fw = self.face_width or self.box[2]
        hp = hand_size_px(hand.pixels)
        self.last_ratio = hp / fw
        return hand_touching_head(self.box, fw, hand.pixels, self.overlap_min, self.in_front_ratio)

    def close(self) -> None:
        self._detector.close()


def choose_hand(hands: List[HandObservation], on_face: List[bool],
                last_pos: Optional[Tuple[float, float]]):
    """Pick which hand drives the gestures.

    Prefers hands that are NOT on the face. Among those, stays with the hand
    nearest to the one used last frame. If every hand is on the face, uses one
    anyway (still gestures are then ignored, flicks still work).

    Returns (hand, hand_on_face, switched) or (None, False, False). `switched`
    is True when the chosen hand isn't the one that was being followed, so the
    caller can reset gesture progress.
    """
    if not hands:
        return None, False, False
    centre = lambda h: h.points[9]  # middle-finger knuckle

    def nearest(pool):
        if last_pos is None:
            return pool[0]
        return min(pool, key=lambda h: (centre(h)[0] - last_pos[0]) ** 2 + (centre(h)[1] - last_pos[1]) ** 2)

    off_face = [h for h, f in zip(hands, on_face) if not f]
    chosen = nearest(off_face or hands)
    switched = False
    if last_pos is not None:
        c = centre(chosen)
        jump = ((c[0] - last_pos[0]) ** 2 + (c[1] - last_pos[1]) ** 2) ** 0.5
        # a different hand, or the followed hand vanished and this one is far away
        # (0.5 is above what a fast flick covers across a blurred, dropped frame)
        switched = nearest(hands) is not chosen or jump > 0.5
    return chosen, on_face[hands.index(chosen)], switched
