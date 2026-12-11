"""Gesture recognition — pure logic, no camera or OS dependencies.

Input: 21 hand landmarks per frame as (x, y) in *aspect-corrected* units
(x scaled by width/height so distances are isotropic; y grows downward,
1.0 == frame height), plus a timestamp in seconds.

Gestures (modelled on BMW gesture control):
  * POINT + draw circles clockwise        -> volume up (one step per N degrees)
  * POINT + draw circles counter-clockwise -> volume down
  * PALM  + fast horizontal swipe          -> next / previous track
  * FIST  held                             -> toggle mute
  * PEACE (two fingers together) held      -> play / pause (a spread V does nothing)
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Deque, List, Optional, Sequence, Tuple

Point = Tuple[float, float]

# MediaPipe landmark indices
WRIST = 0
THUMB_TIP = 4
INDEX_MCP, INDEX_PIP, INDEX_TIP = 5, 6, 8
MIDDLE_MCP, MIDDLE_PIP, MIDDLE_TIP = 9, 10, 12
RING_MCP, RING_PIP, RING_TIP = 13, 14, 16
PINKY_MCP, PINKY_PIP, PINKY_TIP = 17, 18, 20


class Pose(str, Enum):
    NONE = "none"      # no hand
    POINT = "point"    # index only
    PEACE = "peace"    # index + middle
    PALM = "palm"      # all four fingers
    FIST = "fist"      # no fingers
    PINCH = "pinch"    # thumb touching index fingertip
    OTHER = "other"


class EventType(str, Enum):
    VOLUME_UP = "volume_up"
    VOLUME_DOWN = "volume_down"
    MUTE_TOGGLE = "mute_toggle"
    PLAY_PAUSE = "play_pause"
    NEXT_TRACK = "next_track"
    PREV_TRACK = "prev_track"


@dataclass
class GestureConfig:
    # rotation
    degrees_per_step: float = 30.0      # how much circling = one volume step
    engage_deg: float = 90.0            # net turning (same direction, last engage_window_s) before any step
    engage_window_s: float = 1.0
    # Fast circling blurs the finger so it looks curled for a few frames. Measured on a
    # recorded clip of the user circling: these two together took registered circling
    # from 44 to 84 steps at normal speed and from 1 to 43 when circling fast, with no
    # wrong-direction steps and no stray volume changes in the other recorded clips.
    point_sticky_s: float = 0.25        # keep "pointing" through fist-looking (blurred) frames this long
    use_blurred_tip: bool = True        # ...and keep following the fingertip on those frames
    keep_progress_on_glitch: bool = False  # (tried; made no difference on the recording)
    min_step_scale: float = 0.12        # fingertip travel (x hand size) before sampling a new point
    max_turn_deg: float = 75.0          # reject sharper turns (jitter / back-and-forth)
    rotation_idle_reset_s: float = 0.45 # forget partial rotation after finger stops this long
    smoothing: float = 0.5              # EMA factor for fingertip (1 = no smoothing)
    # holds
    pinch_step_scale: float = 0.10      # pinch slider: hand travel (x hand size) per volume step
    pinch_touch: float = 0.16           # thumb-index tip distance (x hand size) to count as touching
    pinch_release: float = 0.24         # ...and to count as let go once pinching
    pinch_opening: float = 0.08         # gap this much above the pinch's tightest = fingers letting go: slider pauses
    pinch_opening_window_s: float = 0.6 # ...compared with the tightest in this last moment
    pinch_firm: float = 0.20            # ...when that was firmly touching
    ok_pinch_touch: float = 0.20        # same, made as an OK sign (other three fingers straight up)
    pinch_max_speed: float = 3.0        # pinch moving faster than this (hand sizes/s) = hand dropping, not a drag
    pinch_speed_window_s: float = 0.1   # ...measured over about this long
    # pinch seen side-on (looks like pointing): thumb-index gap to start, and to let go.
    # Was 0.40 / 0.44, but a "C" with a visible gap between thumb and index measured
    # 0.33-0.39 (2026-11-30 clip) and moved the volume 38 times. Real side-on pinches
    # dip lower when they close: at 0.30 / 0.36 the real clip keeps 61 of 65 steps.
    side_pinch_touch: float = 0.30
    side_pinch_release: float = 0.36
    # dial: open "claw" hand twisted like a knob (tuned on recorded video)
    circle_volume: bool = False         # pointing finger drawing circles (switched off: pinch only)
    claw_dial: bool = False             # wide-claw dial (switched off)
    finger_tilt: bool = False           # straight finger tilted right/left, held (switched off)
    fist_mute: bool = False             # hold a fist to mute / unmute (switched off 2026-12-01)
    # finger tilt settings (only used when finger_tilt is on)
    tilt_deadzone_deg: float = 15.0     # within this of straight up nothing happens
    tilt_full_deg: float = 45.0         # at/after this tilt the volume changes at full speed
    tilt_slow_interval_s: float = 0.20  # time per 2% step just past the dead zone
    tilt_fast_interval_s: float = 0.06  # ...and at full tilt
    tilt_start_delay_s: float = 0.3     # finger must be held this long before anything happens
    dial_enter_spread: float = 2.0      # fingertip spread / knuckle width to start (usher hand: <= 1.8)
    dial_stay_spread: float = 1.6       # ...and to keep going once started
    dial_deadzone_deg: float = 15.0     # middle zone either side of straight up (reset zone)
    dial_step_deg: float = 6.0          # twist per volume step; first step at deadzone + one step (21 deg)
    dial_volume_steps: int = 2          # 2% volume steps per dial step (2 = 4% per step)
    dial_move_reset_scale: float = 0.25 # hand moving this much (x hand size) in one frame pauses the dial
    hold_s: float = 0.2
    flick_exit_speed: float = 7.0       # hand vanishing while moving sideways this fast (hand lengths/s, last step) = flick
    flick_exit_avg_speed: float = 2.5   # ...and at least this fast over the last 0.15 s
    flick_after_face_s: float = 0.2     # a flick starting from the hand touching the face (or this soon after) doesn't count
    # The face only blocks a gesture that started on it (2026-12-08, the user: "gestures
    # started off my face shouldnt be blocked when i enter the face zone while doing them").
    # Off: blocked whenever the hand is on the face, as before.
    # A hand this small (wrist to middle knuckle, x picture height) belongs to someone up
    # off the seat, away from the camera: ignored. 2026-12-08 clip, standing at the back
    # of the room holding a paper, skipped 4 times at 0.035-0.081; the smallest real
    # gesture in all the clips is 0.109 (the far camera-angle clip).
    min_hand_scale: float = 0.09
    min_hand_scale_window_s: float = 0.3  # judged on the middle size over this long: a flick blurs
                                          # the hand tiny for a frame or two (new-angle clip, 4.53 s)
    face_blocks_started_only: bool = True
    face_start_window_s: float = 0.2    # on the face this recently when the gesture formed = started on it
    face_start_settle_s: float = 0.3    # ...or within this long after (the face check flickers: the 2026-12-01
                                        # shoulder clip's pinch formed one frame before it read as on the shoulder)
    # A sideways move ending with the hand over the face / on the shoulder isn't a skip
    # (taken as winding up for the next flick). Off (2026-12-08, the user: flicks shouldn't
    # be blocked by the face at all, only dropping the hand stops them).
    flick_landing_guard: bool = False
    face_linger_s: float = 0.0          # still gestures stay ignored this long after the hand was on the face (user: no delay)
    hold_still_scale: float = 0.25      # fingertips may move this much against the palm (x hand size) during a hold
    fumble_window_s: float = 1.5        # shape readings changing this many times within this long...
    fumble_changes: int = 10            # ...= fingers busy with something held: a fist / two fingers formed then doesn't count
    hold_rearm_s: float = 0.5           # the same still gesture back within this long (only loosened between) doesn't fire again
    # Two fingers only play / pause when clearly made: index or middle reaching out (the
    # user's real holds: 1.97-2.05 hand sizes from the wrist, ring / pinky 0.45-0.70). A
    # relaxed hand, fingers loosely curled, read as two fingers and paused the music
    # (2026-12-03 clip: 1.59-1.66, ring / pinky 1.06-1.28).
    two_fingers_reach: float = 1.8
    two_fingers_fold: float = 0.95
    hold_open_reach: float = 1.3        # ...a fingertip this far from the wrist (x hand size) = the hand opened in between
    hold_jerk_scale: float = 0.2        # ...and the palm may change speed this much per frame (x hand size)
    knuckles_min: float = 0.25          # how squarely the front of the fist must face the camera for mute
    # swipe / "usher" flick (tuned on recorded video)
    swipe_window_s: float = 0.25        # (was 0.35: only fast swipes count, slower moves are ignored)
    swipe_min_dist_scale: float = 1.4   # horizontal travel (x hand size) within the window
    swipe_max_slope: float = 0.6        # |dy| / |dx|
    swipe_cooldown_s: float = 0.7
    dropout_grace_s: float = 0.2        # keep gesture state through tracking gaps this short
    # A flick that starts with the hand on the face (taking it away after coughing into
    # it, scratching) didn't count. Switched off 2026-12-01: only the pinch and the
    # two-finger pause are blocked by the face.
    flick_face_guard: bool = False
    # Skipping is moving the hand sideways fast: right = next, left = previous (the user's
    # 2026-12-03 clips). It counts whatever shape the hand is in mid-flick except a pinch
    # or a fist: flipping the hand up from under the chin reads as "other" or two fingers.
    flick_any_shape: bool = True
    # Right after an outward skip, flicking back in (toward the body: the right hand to
    # the left) needs a harder flick. That's the hand swinging back to the chin to flip out
    # again: as fast as a real flick back (up to 1.92 hand lengths in the window against
    # 1.63-1.95, 2026-12-03 clips), but always 0.6-1.1 s after the skip.
    flick_inward_min_dist_scale: float = 2.1
    flick_swing_back_s: float = 1.3
    flick_swing_back_both: bool = True  # ...also outward right after a back skip
    # (Older: only outward counts at all. Switched off 2026-12-03.)
    flick_outward_only: bool = False
    # Turning the hand at the wrist used to skip as well. Switched off 2026-12-03.
    flick_roll: bool = False
    flick_roll_deg: float = 55.0        # wrist flick: open hand turning at least this much...
                                        # (real flicks measured 61-67 deg; raising/lowering the hand 52-56)
    # ...ending no further round than this from upright. Real wrist flicks end 27-48 deg
    # over; dropping the hand by tipping it forward reads as a fast turn that ends with
    # the fingers pointing down (137 deg, 2026-12-01 21:18 clip)
    flick_roll_end_max: float = 100.0
    flick_roll_speed: float = 460.0     # ...at least this fast (deg/s) counts as an usher
                                        # (user's real flicks 555-1100 deg/s; other movement up to ~345)
    flick_roll_span_s: float = 0.25     # ...measured over at most this long (covers slow / dim-room cameras)
    flick_roll_gap_credit: float = 0.5  # fraction of one frame gap taken off the measured time
    holding_frames: int = 5             # 'holding something' must last this many frames to cancel a flick
    flick_after_appear_s: float = 0.0   # no wait after the hand comes into view (user asked; was 0.4)
    flick_after_shape_s: float = 0.3    # ...or since it last made another gesture (opening up from two fingers)
    flick_glitch_jump: float = 1.5      # palm jumping this far (x hand size) in one frame = tracking glitch
    flick_glitch_scale: float = 0.6     # hand size changing by this factor in one frame = glitch / turned edge-on
    flick_glitch_roll: float = 20.0     # ...unless the hand also turned this much (a flick, 2026-11-27 video)
    flick_max_rise: float = 0.6         # wrist moving up/down more than this (x hand size) within...
    flick_rise_window_s: float = 0.5    # ...this time = dropping / raising the hand, not flicking
                                        # (user's clips: real flicks 0.06-0.51, drops and pick-ups 0.57-3.5;`n                                        #  a big diagonal usher dips 0.62 but moves 1.3 sideways)
    flick_after_rise_s: float = 0.25    # ...and no flick for this long after that
    flick_rise_vs_side: float = 0.6     # ...unless it moved sideways more than this many times as far
    flick_max_side: float = 4.6         # sideways travel (x hand size) in that window beyond any real flick
    # pose
    pose_stable_frames: int = 3
    extend_ratio: float = 1.12
    fist_curl_ratio: float = 1.0        # fist only if every fingertip is closer to the wrist than its knuckle x this
    point_bend_ratio: float = 0.98      # bent index still "points" if tip reaches this x its middle joint...
    point_dominance: float = 1.15       # ...and sticks out this much further than the other fingertips


@dataclass
class GestureState:
    """Snapshot for UI/debug."""
    pose: Pose = Pose.NONE
    fingertip: Optional[Point] = None
    rotation_deg: float = 0.0           # partial rotation toward next step (signed, + = clockwise)
    hold_progress: float = 0.0          # 0..1 for FIST/PEACE holds
    hand_scale: float = 0.0
    knuckles: Optional[bool] = None     # front of fist facing camera? (None = unknown)
    on_face: bool = False               # hand is over the face (still gestures ignored)
    dial_on: bool = False               # claw-hand dial is gripped
    dial_deg: float = 0.0               # twist from straight up (+ = clockwise)
    dial_roll: float = 0.0              # hand's actual angle (0 = straight up, + = clockwise)
    dial_ref: float = 0.0               # zero point (always straight up)


def _dist(a: Point, b: Point) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _extended(lm: Sequence[Point], tip: int, pip: int, ratio: float) -> bool:
    return _dist(lm[WRIST], lm[tip]) > _dist(lm[WRIST], lm[pip]) * ratio


def _tightly_curled(lm: Sequence[Point], tip: int, mcp: int, curl_ratio: float) -> bool:
    # In a real fist the fingertip folds back to (or behind) its knuckle;
    # relaxed, slightly bent fingers still reach well past the knuckle.
    return _dist(lm[WRIST], lm[tip]) < _dist(lm[WRIST], lm[mcp]) * curl_ratio


def _bent_point(lm: Sequence[Point], point_ratio: float, dominance: float) -> bool:
    """Index finger out but slightly bent: tip at least about level with its middle
    joint, and clearly sticking out further than every other fingertip."""
    w = lm[WRIST]
    idx_tip = _dist(w, lm[INDEX_TIP])
    if idx_tip < _dist(w, lm[INDEX_PIP]) * point_ratio:
        return False
    others = max(_dist(w, lm[t]) for t in (MIDDLE_TIP, RING_TIP, PINKY_TIP))
    return idx_tip > others * dominance


def _two_up(lm: Sequence[Point], point_ratio: float, dominance: float) -> bool:
    """Index + middle up, spread (V) or held together. When the two are pressed
    together the tracker often sees one as a bit bent, so use the loose test:
    both tips at least level with their middle joints, about the same height,
    and both clearly above the ring and pinky fingertips."""
    w = lm[WRIST]
    i, m = _dist(w, lm[INDEX_TIP]), _dist(w, lm[MIDDLE_TIP])
    if i < _dist(w, lm[INDEX_PIP]) * point_ratio or m < _dist(w, lm[MIDDLE_PIP]) * point_ratio:
        return False
    others = max(_dist(w, lm[RING_TIP]), _dist(w, lm[PINKY_TIP]))
    return min(i, m) > others * dominance and min(i, m) > 0.85 * max(i, m)


def _pinch(lm: Sequence[Point], touch: float = 0.16) -> bool:
    """Thumb tip really touching the index fingertip (other fingers don't matter).
    `touch` is the max tip-to-tip distance as a fraction of hand size.
    The index tip must reach out to the thumb (past its knuckle): in a fist the
    thumb also sits near the index finger, but the fingertip is tucked into the palm."""
    s = hand_scale(lm)
    if _dist(lm[THUMB_TIP], lm[INDEX_TIP]) > touch * s:
        return False
    return not _tightly_curled(lm, INDEX_TIP, INDEX_MCP, 1.0)


def _ok_pinch(lm: Sequence[Point], touch: float = 0.20, min_reach: float = 1.6) -> bool:
    """Pinch made as an OK sign: thumb on the index tip, the other three fingers
    straight up. The tracker sees those tips a bit apart (0.11-0.19 x hand size in
    the user's 2026-11-29 clip, pressed firmly), so allow a little more gap, but only
    with the middle finger reaching fully out: round a phone the fingers stay bent
    (middle tip 1.0-1.3 hand sizes from the wrist; the OK sign 1.7-1.8)."""
    s = hand_scale(lm)
    if _dist(lm[THUMB_TIP], lm[INDEX_TIP]) > touch * s:
        return False
    if _dist(lm[WRIST], lm[MIDDLE_TIP]) < min_reach * s:
        return False
    return all(_extended(lm, t, p, 1.12) for t, p in ((MIDDLE_TIP, MIDDLE_PIP), (RING_TIP, RING_PIP), (PINKY_TIP, PINKY_PIP)))


def fingers_together(lm: Sequence[Point], max_gap: float = 1.4) -> bool:
    """Index and middle fingertips held together rather than spread in a V: the gap
    between the tips, relative to the gap between their knuckles. The user's real
    sign measured 0.78-0.88 (up to ~1.2 from far away); a V is about 2 or more."""
    return _dist(lm[INDEX_TIP], lm[MIDDLE_TIP]) <= max_gap * max(_dist(lm[INDEX_MCP], lm[MIDDLE_MCP]), 1e-6)


def classify_pose(lm: Sequence[Point], ratio: float = 1.12, curl_ratio: float = 1.0,
                  point_ratio: float = 0.98, point_dominance: float = 1.15,
                  pinch_touch: float = 0.16, point_pinch: float = 0.30,
                  ok_touch: float = 0.20, pinch_reach: float = 0.5) -> Pose:
    """point_pinch: a hand that looks like it's pointing but has the thumb this close
    (x hand size) to the index fingertip is a pinch seen side-on. With the hand turned
    sideways the tracker spreads the touching tips apart (0.24-0.42 in the user's
    2026-11-29 clips), while real pointing kept the thumb 0.44+ away.
    pinch_reach: in a pinch the index fingertip reaches out to the thumb, at least this
    far (x hand size) from its knuckle. A fist facing the camera has the thumb lying on
    the curled index finger, its tip tucked in close: 0.30-0.41 in the user's 2026-11-30
    new-angle clip, where real pinches were 0.59+."""
    reaches = _dist(lm[INDEX_TIP], lm[INDEX_MCP]) >= pinch_reach * hand_scale(lm)
    if reaches and (_pinch(lm, pinch_touch) or _ok_pinch(lm, ok_touch)):
        return Pose.PINCH
    side_pinch = lambda: _dist(lm[THUMB_TIP], lm[INDEX_TIP]) < point_pinch * hand_scale(lm)
    idx = _extended(lm, INDEX_TIP, INDEX_PIP, ratio)
    mid = _extended(lm, MIDDLE_TIP, MIDDLE_PIP, ratio)
    ring = _extended(lm, RING_TIP, RING_PIP, ratio)
    pinky = _extended(lm, PINKY_TIP, PINKY_PIP, ratio)
    n = idx + mid + ring + pinky
    two_up = not ring and not pinky and (_two_up(lm, point_ratio, point_dominance) or (idx and mid))
    if two_up:
        # only two fingers held together count; a V does nothing
        return Pose.PEACE if fingers_together(lm) else Pose.OTHER
    if n == 0:
        tight = all(_tightly_curled(lm, tip, mcp, curl_ratio) for tip, mcp in (
            (INDEX_TIP, INDEX_MCP), (MIDDLE_TIP, MIDDLE_MCP), (RING_TIP, RING_MCP), (PINKY_TIP, PINKY_MCP)))
        if tight:
            return Pose.FIST
        if _bent_point(lm, point_ratio, point_dominance):
            # pointing with a slightly bent index finger (or a side-on pinch)
            return Pose.PINCH if side_pinch() else Pose.POINT
        return Pose.OTHER  # relaxed hand isn't a fist
    if n == 4:
        return Pose.PALM
    if idx and not mid and not ring and not pinky:
        return Pose.PINCH if side_pinch() else Pose.POINT
    return Pose.OTHER


def hand_scale(lm: Sequence[Point]) -> float:
    return max(_dist(lm[WRIST], lm[MIDDLE_MCP]), 1e-6)


def front_facing(lm: Sequence[Point], handedness: Optional[str], min_ratio: float = 0.25) -> Optional[bool]:
    """True when the front (palm side, curled fingers) of the hand clearly faces the camera.

    Uses the winding of wrist -> index knuckle -> pinky knuckle. On a mirrored
    image, a right hand showing its palm winds one way and its back the other;
    a left hand is the opposite. Side-on hands give a value near zero and don't
    count, and neither does the back of the hand. Returns None if handedness is unknown.
    """
    if handedness not in ("Left", "Right"):
        return None
    w, a, b = lm[WRIST], lm[INDEX_MCP], lm[PINKY_MCP]
    cross = ((a[0] - w[0]) * (b[1] - w[1]) - (a[1] - w[1]) * (b[0] - w[0])) / hand_scale(lm) ** 2
    if handedness == "Left":
        cross = -cross
    return cross > min_ratio  # positive = palm toward camera, negative = back toward camera


def finger_spread(lm: Sequence[Point]) -> float:
    """How far apart the fingertips are, relative to the knuckle width.
    A wide claw (dial grip) is ~2-2.7; a flatter open hand ~1.2-1.8."""
    return _dist(lm[INDEX_TIP], lm[PINKY_TIP]) / max(_dist(lm[INDEX_MCP], lm[PINKY_MCP]), 1e-6)


def hand_roll(lm: Sequence[Point]) -> float:
    """Hand twist in degrees: 0 = palm pointing straight up on screen, + = turned
    clockwise. Measured along the whole palm (wrist to the middle of the index and
    pinky knuckles), not from any single finger."""
    w = lm[WRIST]
    m = ((lm[INDEX_MCP][0] + lm[PINKY_MCP][0]) / 2, (lm[INDEX_MCP][1] + lm[PINKY_MCP][1]) / 2)
    return _wrap_deg(math.degrees(math.atan2(m[1] - w[1], m[0] - w[0])) + 90.0)


def finger_tilt(lm: Sequence[Point]) -> float:
    """Index finger direction in degrees: 0 = straight up, + = tilted right (clockwise) on screen."""
    b, t = lm[INDEX_MCP], lm[INDEX_TIP]
    return _wrap_deg(math.degrees(math.atan2(t[1] - b[1], t[0] - b[0])) + 90.0)


def _wrap_deg(a: float) -> float:
    return (a + 180.0) % 360.0 - 180.0


def palm_center(lm: Sequence[Point]) -> Point:
    ids = (WRIST, INDEX_MCP, MIDDLE_MCP, RING_MCP, PINKY_MCP)
    return (sum(lm[i][0] for i in ids) / 5.0, sum(lm[i][1] for i in ids) / 5.0)


class RotationTracker:
    """Measures how far a point has turned by summing the signed turning
    angle between consecutive path segments. Segments are sampled by
    distance, not time, so frame rate and jitter matter less. In y-down
    image coordinates a positive angle is clockwise on screen."""

    def __init__(self, cfg: GestureConfig):
        self.cfg = cfg
        self.reset()

    def reset(self) -> None:
        self.anchors: Deque[Point] = deque(maxlen=3)
        self.accum = 0.0
        self.last_anchor_t = 0.0
        self.recent: Deque[Tuple[float, float]] = deque()  # (t, turn) for the engage check

    def net_recent(self, t: float) -> float:
        while self.recent and t - self.recent[0][0] > self.cfg.engage_window_s:
            self.recent.popleft()
        return sum(a for _, a in self.recent)

    def update(self, p: Point, t: float, scale: float) -> int:
        """Returns the number of volume steps (+ clockwise, - counter-clockwise)."""
        cfg = self.cfg
        if self.anchors and t - self.last_anchor_t > cfg.rotation_idle_reset_s:
            self.reset()
        if not self.anchors:
            self.anchors.append(p)
            self.last_anchor_t = t
            return 0
        if _dist(p, self.anchors[-1]) < cfg.min_step_scale * scale:
            return 0
        self.anchors.append(p)
        self.last_anchor_t = t
        if len(self.anchors) < 3:
            return 0
        a, b, c = self.anchors
        v1 = (b[0] - a[0], b[1] - a[1])
        v2 = (c[0] - b[0], c[1] - b[1])
        turn = math.degrees(math.atan2(v1[0] * v2[1] - v1[1] * v2[0],
                                       v1[0] * v2[0] + v1[1] * v2[1]))
        if abs(turn) > cfg.max_turn_deg:
            # sharp reversal: treat as noise, restart from here
            if not cfg.keep_progress_on_glitch:
                self.accum = 0.0
            self.anchors.clear()
            self.anchors.append(c)
            return 0
        self.accum += turn
        self.recent.append((t, turn))
        net = self.net_recent(t)
        steps = 0
        while abs(self.accum) >= cfg.degrees_per_step:
            s = 1 if self.accum > 0 else -1
            # Only step once there's a committed circle in this direction (at least
            # engage_deg of net turning recently). A curve while lowering the hand,
            # or a wobble against the way you were circling, is held back instead.
            if s * net < cfg.engage_deg:
                # Not committed yet: a dead zone, not a queue. Cap the build-up just
                # under one step so engaging gives one step, not a burst of held ones.
                self.accum = s * min(abs(self.accum), cfg.degrees_per_step * 0.99)
                break
            steps += s
            self.accum -= s * cfg.degrees_per_step
        return steps



class GestureRecognizer:
    def __init__(self, cfg: Optional[GestureConfig] = None):
        self.cfg = cfg or GestureConfig()
        self.rotation = RotationTracker(self.cfg)
        self.state = GestureState()
        self._pose = Pose.NONE
        self._cand = Pose.NONE
        self._cand_count = 0
        self._smooth_tip: Optional[Point] = None
        self._hold_start: Optional[float] = None
        self._hold_fired = False
        self._raw_changes: Deque[float] = deque()  # recent times the raw shape reading changed
        self._last_raw: Optional[Pose] = None
        self._fumbled = False  # current shape formed while the fingers were fumbling with something
        self._fired_pose: Optional[Pose] = None  # still gesture that last fired (fist / two fingers)
        self._fired_seen_t = -1e9                # ...last seen at
        self._palm_hist: Deque[Tuple[float, Point, float, bool, float]] = deque()  # (t, palm centre, scale, on face, roll)
        self._last_swipe_t = -1e9
        self._last_skip_dir = 0
        self._last_seen_t = -1e9
        self._frame_dt = 1 / 30.0  # running average time between frames
        self._appear_t: Optional[float] = None  # when the current hand came into view
        self._last_on_face_t = -1e9
        self._pose_from_face = False  # the current gesture formed with the hand on the face
        self._pose_start_t = -1e9
        self._sizes: Deque[Tuple[float, float]] = deque()  # (t, hand scale) lately
        self._pinch_gaps: Deque[Tuple[float, float]] = deque()  # recent (t, thumb-index gap) in this pinch
        self._handed: Optional[str] = None  # "Left" / "Right" (mirrored picture), once known
        self._handed_new: Optional[str] = None
        self._handed_run = 0
        self._last_shape_t = -1e9  # last time the hand really made a fist / two fingers / point / pinch
        self._shape_run = 0        # consecutive frames read as one of those
        self._holding_run = 0      # consecutive frames flagged as holding something
        self._wrist_hist: Deque[Tuple[float, float, float, float]] = deque()  # (t, wrist x, wrist y, hand size)
        self._face_times: Deque[float] = deque()  # recent frames with the hand on the face
        self._rise_t = -1e9        # last time the hand was seen moving up or down
        self._pending_steps = 0
        self._last_point_raw_t = -1e9
        self._hold_anchor: Optional[Tuple[Point, Point]] = None
        self._hold_palms: Deque[Point] = deque(maxlen=2)  # last palm centres, to spot shaking
        self._pinch_anchor: Optional[float] = None
        self._pinch_speed_hist: Deque[Tuple[float, float]] = deque()  # (t, pinch height) for its speed
        self._dial_on = False
        self._dial_up = 0      # steps already given for the current clockwise twist
        self._dial_down = 0    # ...and counter-clockwise
        self._last_palm: Optional[Point] = None
        self._dial_roll = 0.0
        self._tilt_start: Optional[float] = None   # when the straight finger was raised
        self._tilt_next: Optional[float] = None    # when the next tilt step is due
        self._tilt_deg: Optional[float] = None     # current finger tilt (None = not tilting)

    # -- pose debouncing -------------------------------------------------
    def _stable_pose(self, raw: Pose) -> Pose:
        if raw == self._cand:
            self._cand_count += 1
        else:
            self._cand, self._cand_count = raw, 1
        if self._cand_count >= self.cfg.pose_stable_frames or raw == Pose.NONE:
            self._pose = self._cand
        return self._pose

    def update(self, lm: Optional[Sequence[Point]], t: float,
               handedness: Optional[str] = None, on_face: bool = False,
               holding: bool = False) -> List[EventType]:
        """handedness: "Left"/"Right" from the tracker (mirrored image). When given,
        mute requires the knuckles to face the camera; when None, any fist mutes.
        holding: the hand is holding something (or resting at the bottom / edge of the
        picture): nothing it does counts, flicks included."""
        cfg = self.cfg
        events: List[EventType] = []
        if handedness in ("Left", "Right"):
            # the tracker can call a blurred hand the other one for a frame, right as it
            # flicks (2026-12-03 clip, 4.44 s): only believe a change that holds
            self._handed_run = self._handed_run + 1 if handedness == self._handed_new else 1
            self._handed_new = handedness
            if self._handed is None or self._handed_run >= 5:
                self._handed = handedness

        sz = self._sizes
        if lm is not None:
            sz.append((t, hand_scale(lm)))
        while sz and t - sz[0][0] > cfg.min_hand_scale_window_s:
            sz.popleft()
        if lm is not None and sorted(v for _, v in sz)[len(sz) // 2] < cfg.min_hand_scale:
            # off the seat, too far from the camera: as if the hand weren't there (no
            # grace, so it can't flick on the way out either)
            pose = self._stable_pose(Pose.NONE)
            self._reset_motion()
            self._last_seen_t = -1e9
            self.state = GestureState(pose=pose)
            return events
        if lm is None:
            # Fast movements blur and the tracker can drop a few frames:
            # ride through short gaps instead of throwing away gesture progress.
            if t - self._last_seen_t <= cfg.dropout_grace_s:
                events.extend(self._check_exit_flick())
                return events
            pose = self._stable_pose(Pose.NONE)
            self._reset_motion()
            self.state = GestureState(pose=pose)
            return events
        if self._appear_t is None or t - self._last_seen_t > cfg.dropout_grace_s:
            self._appear_t = t  # hand (re)appeared, e.g. lifted into view
        gap = t - self._last_seen_t
        if 0 < gap < 0.2:  # typical time between camera frames (30 fps ~0.033, dim room ~0.067)
            self._frame_dt = 0.9 * self._frame_dt + 0.1 * gap
        self._last_seen_t = t

        prev_pose = self._pose
        # pinch needs the fingertips really touching to start, and lets go only
        # once they clearly separate (so a wobbly pinch doesn't flicker)
        pinching = self._pose == Pose.PINCH
        touch = cfg.pinch_release if pinching else cfg.pinch_touch
        side = cfg.side_pinch_release if pinching else cfg.side_pinch_touch
        raw_pose = classify_pose(lm, cfg.extend_ratio, cfg.fist_curl_ratio,
                                 cfg.point_bend_ratio, cfg.point_dominance, touch, side,
                                 cfg.pinch_release if pinching else cfg.ok_pinch_touch)
        if raw_pose == Pose.POINT:
            self._last_point_raw_t = t
        # Fingers fumbling with something held (scrolling a phone) make the reading jump
        # between shapes many times a second; a deliberate gesture forms in a few changes.
        if raw_pose != self._last_raw:
            self._raw_changes.append(t)
            self._last_raw = raw_pose
        while self._raw_changes and t - self._raw_changes[0] > cfg.fumble_window_s:
            self._raw_changes.popleft()
        # Mid-flick the hand blurs and is misread for a frame or two (as a pinch, a
        # point, or a grip). Only readings that last count as a real change.
        self._shape_run = self._shape_run + 1 if raw_pose in (Pose.FIST, Pose.PEACE, Pose.POINT, Pose.PINCH) else 0
        if self._shape_run >= cfg.pose_stable_frames:
            self._last_shape_t = t
        self._holding_run = self._holding_run + 1 if holding else 0
        # The face check flickers while a hand rests on the face (it sits right at the
        # edge of the head zone, or of the face-distance size test), and a single
        # missed frame was enough to let a 0.2 s two-finger hold pause the music.
        # So once on the face, still gestures stay ignored until it's clearly left.
        if on_face:
            self._last_on_face_t = t
            self._face_times.append(t)
        while self._face_times and t - self._face_times[0] > 1.0:
            self._face_times.popleft()
        # Fast circling blurs the finger so it can look curled (read as a fist) for
        # several frames. While pointing, ride through such frames for a moment
        # instead of treating them as a change of gesture.
        sticky = (self._pose == Pose.POINT and raw_pose in (Pose.FIST, Pose.OTHER)
                  and t - self._last_point_raw_t <= cfg.point_sticky_s)
        pose = self._stable_pose(Pose.POINT if sticky else raw_pose)
        scale = hand_scale(lm)

        if self._fired_pose is not None and raw_pose != self._fired_pose and max(
                _dist(lm[WRIST], lm[i]) for i in (INDEX_TIP, MIDDLE_TIP, RING_TIP, PINKY_TIP)) >= cfg.hold_open_reach * scale:
            self._fired_pose = None  # hand opened up (loosened fists: 1.03-1.11, opened 1.25-1.51)
        if pose != prev_pose:
            # Rotation progress is deliberately kept: a brief misread of the
            # pointing finger shouldn't throw away a half-drawn circle. The
            # rotation tracker forgets it on its own after a short idle time.
            self._hold_start = None
            # a fist / two fingers formed straight out of that fumbling doesn't count (2026-12-01
            # clip: two fingers lifted off a phone held in the same hand paused the music, after
            # 19-20 shape changes in 1.5 s; deliberate fists / two fingers in all clips: 1-6)
            self._fumbled = len(self._raw_changes) >= cfg.fumble_changes
            # A fist (or two fingers) that loosens for a moment and closes again is the same
            # gesture, not a second one (2026-11-30 new-angle clip: a fist relaxed for 0.4 s
            # mid-hold and muted twice). Only a short loosening with no other gesture; opening
            # the hand in between (fingers reaching out) makes the next fist a new one.
            if pose not in (Pose.OTHER, self._fired_pose):
                self._fired_pose = None
            self._hold_fired = pose == self._fired_pose and t - self._fired_seen_t <= cfg.hold_rearm_s
            self._pending_steps = 0  # don't let queued steps leak into a different gesture
            self._pose_from_face = t - self._last_on_face_t <= cfg.face_start_window_s
            self._pose_start_t = t
        elif on_face and t - self._pose_start_t <= cfg.face_start_settle_s:
            self._pose_from_face = True
        if cfg.face_blocks_started_only:
            # a gesture brought onto the face carries on; one that started there is blocked
            # while the hand is on the face (and works once it's taken off, as before)
            face_block = self._pose_from_face and (on_face or t - self._last_on_face_t <= cfg.face_linger_s)
        else:
            face_block = on_face or t - self._last_on_face_t <= cfg.face_linger_s
        ignore_still = face_block or holding
        if self._hold_fired and pose == self._fired_pose:
            self._fired_seen_t = t

        # smoothed fingertip
        tip = lm[INDEX_TIP]
        # this frame doesn't look like pointing (with use_blurred_tip, still follow the fingertip)
        misread = pose == Pose.POINT and raw_pose != Pose.POINT and not cfg.use_blurred_tip
        if self._smooth_tip is None:
            self._smooth_tip = tip
        elif not misread:
            a = cfg.smoothing
            st = self._smooth_tip
            self._smooth_tip = (st[0] + a * (tip[0] - st[0]), st[1] + a * (tip[1] - st[1]))

        hold_progress = 0.0
        knuckles = front_facing(lm, handedness, cfg.knuckles_min)

        if pose != Pose.PINCH:
            self._pinch_anchor = None
            self._pinch_speed_hist.clear()
            self._pinch_gaps.clear()

        if ignore_still and pose in (Pose.FIST, Pose.PEACE, Pose.POINT, Pose.PINCH):
            # hand resting on / touching the face: ignore still gestures (flicks still work)
            self._hold_start = None
            self.rotation.reset()
            self._pending_steps = 0
            self._pinch_anchor = None

        elif pose == Pose.PINCH:
            # Slider: while pinched, moving the hand up/down changes the volume
            # one step per pinch_step_scale hand sizes. The anchor moves with each
            # step, so jitter must cover a whole step to cause one.
            # how fast the pinch is moving, tracked on every frame of it (a blurred frame
            # mid-drop isn't read as a pinch, and must not reset the measurement)
            y = (lm[THUMB_TIP][1] + lm[INDEX_TIP][1] + lm[MIDDLE_TIP][1]) / 3.0
            ph = self._pinch_speed_hist
            ph.append((t, y))
            while len(ph) > 2 and t - ph[1][0] >= cfg.pinch_speed_window_s:
                ph.popleft()  # keep the newest sample at least a window old
            speed = abs(y - ph[0][1]) / max(scale, 1e-6) / max(t - ph[0][0], 1e-3) if len(ph) > 1 else 0.0
            dropping = speed > cfg.pinch_max_speed
            if dropping:
                # the hand is dropping (or being lifted) out of the pinch, not dragging the
                # slider: deliberate drags were <= ~2 hand sizes/s, dropping it 3.4-18 (2026-11-29 clip)
                self._pinch_anchor = y
                self._pending_steps = 0
            # fingers opening (about to drop the hand): pause the slider. In the user's
            # 2026-11-29 clip the hand started falling a split second before it was fast
            # enough to count as dropping, while the thumb and index were already pulling
            # apart (gap 0.13 -> 0.22-0.33), and that fired 3-4 steps down every drop.
            # The anchor is kept, so if the fingers close again nothing is lost.
            gap = _dist(lm[THUMB_TIP], lm[INDEX_TIP]) / max(scale, 1e-6)
            pg = self._pinch_gaps
            while pg and t - pg[0][0] > cfg.pinch_opening_window_s:
                pg.popleft()  # compare with the recent tightest only: seen side-on the gap drifts
            tightest = min((g for _, g in pg), default=None)
            # only for a pinch seen touching: side-on the tracker never shows the tips
            # together (0.24-0.42) and the gap wobbles as the hand turns
            opening = tightest is not None and tightest <= cfg.pinch_firm and gap > tightest + cfg.pinch_opening
            if raw_pose == Pose.PINCH:
                pg.append((t, gap))
            if opening:
                self._pending_steps = 0
            if raw_pose == Pose.PINCH and not dropping and not opening:
                step = cfg.pinch_step_scale * scale
                if self._pinch_anchor is None:
                    self._pinch_anchor = y
                while self._pinch_anchor - y >= step:   # hand moved up (y shrinks)
                    self._pending_steps += 1
                    self._pinch_anchor -= step
                while y - self._pinch_anchor >= step:   # hand moved down
                    self._pending_steps -= 1
                    self._pinch_anchor += step
            self._emit_pending(events)

        elif pose == Pose.FIST and not cfg.fist_mute:
            self._hold_start = None  # mute switched off: a fist does nothing

        elif pose in (Pose.FIST, Pose.PEACE) and knuckles is False:
            # fist turned sideways or showing its back (e.g. resting chin on it): ignore.
            # Same for two fingers: shown to the camera palm first (0.56-0.59 in the user's
            # clips); resting along the cheek they show their back (-0.60/-0.69, 2026-12-01)
            self._hold_start = None

        elif pose == Pose.PEACE and not (
                max(_dist(lm[WRIST], lm[i]) for i in (INDEX_TIP, MIDDLE_TIP)) >= cfg.two_fingers_reach * scale
                and max(_dist(lm[WRIST], lm[i]) for i in (RING_TIP, PINKY_TIP)) <= cfg.two_fingers_fold * scale):
            self._hold_start = None  # a relaxed hand, not a clear two-finger sign

        elif pose == Pose.POINT and cfg.circle_volume:
            if not misread:
                self._pending_steps += self.rotation.update(self._smooth_tip, t, scale)
            self._emit_pending(events)

        elif pose == Pose.POINT and cfg.finger_tilt:
            self._update_tilt(lm, raw_pose, t, events)

        elif pose in (Pose.FIST, Pose.PEACE):
            # Hold must be still: fingertips moving around (itching, scratching)
            # keep restarting the timer, so it never completes. Measured against the palm:
            # the fingers fidgeting restarts it, the whole hand still drifting into place
            # (arm raised, nothing to rest on) doesn't (2026-11-30 new-angle clip: a fist
            # rising slowly took 1.7 s to mute). Shaking or scratching does: the palm
            # jerking back and forth (that clip's fists: at most 0.10 hand size per frame^2).
            pc = palm_center(lm)
            tips = tuple((p[0] - pc[0], p[1] - pc[1]) for p in (lm[INDEX_TIP], lm[MIDDLE_TIP]))
            pp = self._hold_palms
            jerk = len(pp) == 2 and _dist((pc[0] - 2 * pp[1][0] + pp[0][0], pc[1] - 2 * pp[1][1] + pp[0][1]),
                                          (0.0, 0.0)) > cfg.hold_jerk_scale * scale
            pp.append(pc)
            if self._hold_start is not None and self._hold_anchor is not None and (jerk or max(
                    _dist(a, b) for a, b in zip(tips, self._hold_anchor)) > cfg.hold_still_scale * scale):
                if not self._hold_fired:
                    self._hold_start = None
            if self._hold_start is None:
                self._hold_start = t
                self._hold_anchor = tips
            hold_progress = min(1.0, (t - self._hold_start) / cfg.hold_s)
            if self._fumbled:
                self._hold_start, hold_progress = None, 0.0
            elif hold_progress >= 1.0 and not self._hold_fired:
                self._hold_fired = True
                self._fired_pose, self._fired_seen_t = pose, t
                events.append(EventType.MUTE_TOGGLE if pose == Pose.FIST else EventType.PLAY_PAUSE)

        if pose != Pose.POINT or face_block:
            self._tilt_start = self._tilt_next = None
            self._tilt_deg = None
        if cfg.claw_dial:
            self._update_dial(lm, raw_pose, scale, face_block, t, events)

        # "Usher" flick: open hand moves quickly sideways. Uses the raw (undebounced)
        # pose so it reacts on the first frames after a blur dropout.
        wh = self._wrist_hist
        wh.append((t, lm[0][0], lm[0][1], scale))
        while wh and t - wh[0][0] > cfg.flick_rise_window_s:
            wh.popleft()
        if self._holding_run >= cfg.holding_frames:
            self._palm_hist.clear()  # a hand holding something never flicks
            self._appear_t = None    # ...and counts as "just appeared" once it's usable again
        elif raw_pose == Pose.PALM or (cfg.flick_any_shape and raw_pose not in (Pose.FIST, Pose.PINCH, Pose.NONE)):
            # (a brief grip reading mid-flick is just blur)
            events.extend(self._check_flick(palm_center(lm), t, scale, on_face, hand_roll(lm)))

        self.state = GestureState(
            pose=pose,
            fingertip=self._smooth_tip,
            rotation_deg=self.rotation.accum if pose == Pose.POINT and cfg.circle_volume else 0.0,
            hold_progress=hold_progress,
            hand_scale=scale,
            knuckles=knuckles,
            on_face=ignore_still or (self._fumbled and pose in (Pose.FIST, Pose.PEACE)),  # drawn greyed out
            dial_on=self._dial_on or self._tilt_deg is not None,
            dial_deg=self._tilt_deg if self._tilt_deg is not None else (self._dial_roll if self._dial_on else 0.0),
            dial_roll=self._tilt_deg if self._tilt_deg is not None else hand_roll(lm),
            dial_ref=0.0,
        )
        return events

    def _moving_up_or_down(self, scale: float) -> bool:
        """True while the wrist is travelling up or down (dropping the hand or lifting it
        back up), and for a short while after."""
        if not self._wrist_hist:
            return False
        cfg = self.cfg
        t = self._wrist_hist[-1][0]
        xs = [h[1] for h in self._wrist_hist]
        ys = [h[2] for h in self._wrist_hist]
        # measured in the hand's usual size over the window, not this frame's: a flick
        # blurs the hand and it can read a quarter of its size for a frame, which made a
        # small dip look like a big drop (2026-11-30 new-angle clip, 4.5 s)
        sizes = sorted(h[3] for h in self._wrist_hist)
        scale = max(scale, sizes[len(sizes) // 2])
        up_down = (max(ys) - min(ys)) / max(scale, 1e-6)
        sideways = (max(xs) - min(xs)) / max(scale, 1e-6)
        # a big sideways usher can dip a little too; only mostly-vertical travel counts
        # (and sideways jumps far bigger than any real flick are the tracker losing the hand)
        if (up_down > cfg.flick_max_rise and up_down > cfg.flick_rise_vs_side * sideways) \
                or sideways > cfg.flick_max_side:
            self._rise_t = t
        return t - self._rise_t < cfg.flick_after_rise_s

    def _check_flick(self, c: Point, t: float, scale: float, on_face: bool = False,
                     roll: float = 0.0) -> List[EventType]:
        """Usher: an open hand either moving quickly sideways, or flicked round at the
        wrist (a fast rotation). Right / clockwise = next, left / counter-clockwise = previous."""
        cfg = self.cfg
        hist = self._palm_hist
        if hist and t - hist[-1][0] < 0.1:
            pc, ps, pr = hist[-1][1], hist[-1][2], hist[-1][4]
            ratio = scale / max(ps, 1e-6)
            # A wrist flick turns the hand edge-on, so it shrinks / grows in the picture
            # too: a size change only counts as a glitch when the hand isn't turning.
            turning = abs(_wrap_deg(roll - pr)) >= cfg.flick_glitch_roll
            if _dist(c, pc) > cfg.flick_glitch_jump * max(ps, scale) or (not turning and (
                    ratio < cfg.flick_glitch_scale or ratio > 1 / cfg.flick_glitch_scale)):
                # tracking jumped (another hand, a glitch) or the hand turned edge-on:
                # nothing before this frame can be compared with it, nor can the frame itself
                hist.clear()
                return []
        hist.append((t, c, scale, on_face, roll))
        while hist and t - hist[0][0] > cfg.swipe_window_s:
            hist.popleft()
        if t - self._last_swipe_t <= cfg.swipe_cooldown_s or len(hist) < 2:
            return []
        appeared = self._appear_t if self._appear_t is not None else t
        if t - appeared < cfg.flick_after_appear_s or t - self._last_shape_t < cfg.flick_after_shape_s \
                or self._moving_up_or_down(scale):
            return []  # just lifted into view, opened up from another gesture, or dropping / raising the hand
        if cfg.flick_face_guard and all(h[3] for h in hist):
            # the whole movement happened over the face (scratching, rubbing): not a flick
            return []
        ref_scale = sorted(h[2] for h in hist)[len(hist) // 2]
        # Measure from the far end of the motion in the window (where the
        # flick started), not just the oldest sample, so a wind-up doesn't hide it.
        lo = min(hist, key=lambda h: h[1][0])
        hi = max(hist, key=lambda h: h[1][0])
        # A movement that starts from the hand touching the face is the hand being taken
        # away (after coughing into it, resting the chin on it, ...), not a flick. A flick
        # started with the hand held up in front of the face isn't touching it, so works.
        left_face = self._started_on_face
        for start, direction in ((lo, 1), (hi, -1)):
            if not self._outward(direction):
                continue
            # the hand swinging back after a skip, either way: after a back skip the hand
            # returns outward to where it started (2026-12-10 clip: 1.42-1.49), which undid it
            swing_back = (self._last_skip_dir == -direction and t - self._last_swipe_t <= cfg.flick_swing_back_s
                          and (cfg.flick_swing_back_both or not self._outward(direction, strict=True)))
            need = cfg.flick_inward_min_dist_scale if swing_back else cfg.swipe_min_dist_scale
            dx = (c[0] - start[1][0]) * direction
            dy = c[1] - start[1][1]
            if start[0] < t and dx >= need * ref_scale \
                    and abs(dy) <= cfg.swipe_max_slope * dx and not left_face(start[0]) \
                    and (on_face < 2 if cfg.flick_landing_guard else not (on_face >= 2 and start[3] >= 2)):
                # guard on: covering the face at the end = the hand going back to it (a wind-up).
                # Off: only the hand moving about while covering the face from start to end
                # isn't a flick (2026-12-01 two-finger clip, 1.27 s); passing onto it is.
                return self._skip(direction, t)
        # Wrist flick: the hand turned a lot in a very short time (tuned on a recorded
        # clip: ~60-70 degrees in 0.1 s; slow deliberate twists stay well under this).
        # Judged by speed (degrees per second) across however many frames the turn spans,
        # so it works the same when the camera slows to 15 fps in a dim room: there the
        # whole flick can fall between two frames 0.07-0.13 s apart.
        # The turn happened somewhere between the frames, so part of one frame gap is
        # credited back: with sparse frames the plain average reads too slow.
        credit = cfg.flick_roll_gap_credit * self._frame_dt
        best = 0.0
        # (and none ending with the hand over the face: winding up for the next flick back
        # to the face turned the hand too, 2026-12-03 clip, 2.3 s; a flick passing beside
        # the face on its way still counts, 2026-11-30 new-angle clip, 11.0 s)
        for h in (hist if abs(roll) <= cfg.flick_roll_end_max
                  and (on_face < 2 or not cfg.flick_landing_guard) else ()):
            dt = t - h[0]
            if 0 < dt <= cfg.flick_roll_span_s:
                turned = _wrap_deg(roll - h[4])
                speed = abs(turned) / max(dt - credit, 0.02)
                if abs(turned) >= cfg.flick_roll_deg and speed >= cfg.flick_roll_speed \
                        and abs(turned) > abs(best) and not left_face(h[0]):
                    best = turned
        if best and cfg.flick_roll:
            return self._skip(1 if best > 0 else -1, t)
        return []

    def _check_exit_flick(self) -> List[EventType]:
        """A big flick carries the hand out of the picture (or blurs it away) before the
        tracker sees much of it: in the user's 2026-11-30 clip only 2-3 frames, about a
        third of a hand length, then nothing. So when the hand vanishes while moving fast
        sideways, that counts as the flick. Measured on the frames just before it went:
        the user's flicks 7.4 and 13.5 hand lengths/s on the last step; moving a phone
        about, the fastest non-flick that vanished, 5.9-6.3."""
        cfg, hist = self.cfg, self._palm_hist
        if len(hist) < 2 or hist[-1][0] != self._last_seen_t:
            return []  # the hand wasn't an open hand when it went (or already handled)
        t = hist[-1][0]
        # (no "just made another shape" or "raising the hand" hold-off here: a big flick's
        # wind-up lifts the hand and can briefly look like pointing; the fast sideways
        # last step is what counts)
        if t - self._last_swipe_t <= cfg.swipe_cooldown_s:
            return []
        recent = [h for h in hist if t - h[0] <= 0.15]
        a, b, c = recent[0], hist[-2], hist[-1]
        if len(recent) < 2 or c[0] - a[0] < 0.04 or c[0] - b[0] > 0.1:
            return []
        s = sorted(h[2] for h in recent)[len(recent) // 2]
        vx = (c[1][0] - a[1][0]) / (c[0] - a[0]) / s
        vy = (c[1][1] - a[1][1]) / (c[0] - a[0]) / s
        last = (c[1][0] - b[1][0]) / (c[0] - b[0]) / s
        if abs(last) < cfg.flick_exit_speed or abs(vx) < cfg.flick_exit_avg_speed                 or abs(vy) > 0.5 * abs(vx) or (last > 0) != (vx > 0):
            return []
        if self._started_on_face(a[0]) or not self._outward(1 if vx > 0 else -1, strict=True):
            return []
        return self._skip(1 if vx > 0 else -1, t)

    def _outward(self, direction: int, strict: bool = False) -> bool:
        """Moving away from the body: the right hand to the right of the (mirrored)
        picture, the left hand to the left. Unknown hand: either way. Without strict, any
        direction passes unless flick_outward_only is on."""
        if (not self.cfg.flick_outward_only and not strict) or self._handed is None:
            return True
        return direction == (1 if self._handed == "Right" else -1)

    def _started_on_face(self, start_t: float) -> bool:
        """The hand was touching the face when a movement started (or just before).
        Touching it only later in the movement doesn't count: a flick can pass in front
        of the face on its way (2026-11-30 new-angle clip, 10.9 s)."""
        if not self.cfg.flick_face_guard:
            return False
        lo = start_t - self.cfg.flick_after_face_s
        return any(lo <= ft <= start_t + 1e-6 for ft in self._face_times)

    def _skip(self, direction: int, t: float) -> List[EventType]:
        """direction: +1 = moving right / turning clockwise on screen (next), -1 = left /
        counter-clockwise (previous)."""
        self._palm_hist.clear()
        self._last_swipe_t = t
        self._last_skip_dir = direction
        return [EventType.NEXT_TRACK if direction > 0 else EventType.PREV_TRACK]

    def _update_tilt(self, lm, raw_pose: Pose, t: float, events: List[EventType]) -> None:
        """Straight index finger pointing up. Tilted right of straight up the volume keeps
        going up, tilted left it keeps going down, faster the further it's tilted."""
        cfg = self.cfg
        straight = raw_pose == Pose.POINT and _extended(lm, INDEX_TIP, INDEX_PIP, cfg.extend_ratio)
        if not straight:
            # bent finger (or a misread frame): pause, but don't restart the hold timer
            self._tilt_next = None
            self._tilt_deg = None
            return
        self._tilt_deg = finger_tilt(lm)
        if self._tilt_start is None:
            self._tilt_start = t
        if t - self._tilt_start < cfg.tilt_start_delay_s:
            return  # just raised the finger: wait so moving into position doesn't count
        a = abs(self._tilt_deg)
        if a < cfg.tilt_deadzone_deg:
            self._tilt_next = None
            return
        frac = min(1.0, (a - cfg.tilt_deadzone_deg) / max(cfg.tilt_full_deg - cfg.tilt_deadzone_deg, 1e-6))
        interval = cfg.tilt_slow_interval_s + (cfg.tilt_fast_interval_s - cfg.tilt_slow_interval_s) * frac
        if self._tilt_next is None or t >= self._tilt_next:
            events.append(EventType.VOLUME_UP if self._tilt_deg > 0 else EventType.VOLUME_DOWN)
            base = t if self._tilt_next is None else self._tilt_next
            self._tilt_next = max(base + interval, t + 0.5 * interval)

    def _update_dial(self, lm, raw_pose: Pose, scale: float, on_face: bool, t: float,
                     events: List[EventType]) -> None:
        """Wide open claw hand twisted like a knob. Zero is always fingers straight up
        on screen: twisted right of that = louder, left = quieter. Works as a ratchet:
        only twisting further away from upright changes the volume; coming back to
        the middle does nothing, so you can twist, return, and twist again."""
        cfg = self.cfg
        palm = palm_center(lm)
        moving = self._last_palm is not None and _dist(palm, self._last_palm) > cfg.dial_move_reset_scale * scale
        self._last_palm = palm
        spread = finger_spread(lm)
        open_hand = raw_pose == Pose.PALM or (self._dial_on and raw_pose == Pose.OTHER)
        need = cfg.dial_stay_spread if self._dial_on else cfg.dial_enter_spread
        if not open_hand or on_face or spread < need:
            self._dial_on = False
            return
        roll = hand_roll(lm)
        self._dial_roll = roll
        beyond = abs(roll) - cfg.dial_deadzone_deg
        # steps "owed" at this angle; the first one needs a full step past the middle zone,
        # so overshooting the middle a little on the way back doesn't count
        target = int(beyond // cfg.dial_step_deg) if beyond >= 0 else 0
        if moving or not self._dial_on:
            # New grip (or the hand moved fast, e.g. a flick): start counting from
            # wherever the hand is now, so grabbing the dial while already tilted
            # (or after the grip slipped mid-twist) doesn't change anything by itself.
            self._dial_on = True
            self._dial_up = target if roll > 0 else 0
            self._dial_down = target if roll < 0 else 0
            return
        if beyond < 0:
            self._dial_up = self._dial_down = 0  # back in the middle: ratchet resets
        elif roll > 0:
            self._dial_down = 0
            if target > self._dial_up:
                self._pending_steps += (target - self._dial_up) * cfg.dial_volume_steps
                self._dial_up = target
        else:
            self._dial_up = 0
            if target > self._dial_down:
                self._pending_steps -= (target - self._dial_down) * cfg.dial_volume_steps
                self._dial_down = target
        self._emit_pending(events)

    def _emit_pending(self, events: List[EventType]) -> None:
        # one step per frame, so a burst becomes a quick run instead of a jump
        if self._pending_steps:
            s = 1 if self._pending_steps > 0 else -1
            self._pending_steps -= s
            events.append(EventType.VOLUME_UP if s > 0 else EventType.VOLUME_DOWN)

    def reset(self) -> None:
        """Forget everything about the current hand (e.g. switching to the other hand).
        The track-skip cooldown is kept so a switch can't double-skip."""
        self._reset_motion()
        self._pose = self._cand = Pose.NONE
        self._cand_count = 0
        self._appear_t = None
        self._wrist_hist.clear()
        self.state = GestureState()

    def _reset_motion(self) -> None:
        self.rotation.reset()
        self._hold_start = None
        self._hold_fired = False
        self._palm_hist.clear()
        self._smooth_tip = None
        self._pending_steps = 0
        self._dial_on = False
        self._last_palm = None
        self._tilt_start = self._tilt_next = self._tilt_deg = None
