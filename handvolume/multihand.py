"""Both hands at once.

Each hand in view gets its own GestureRecognizer, so the two hands can do
different things at the same time (pinch the volume with one while flicking
tracks with the other). Two hands doing the *same* kind of thing never both
count: whichever hand started it first wins, and the other is ignored until it
does something else. Muting is ignored while the volume is actually changing
(holding a pinch still, or having just finished, doesn't block it).

Kinds of thing ("activities"):
  volume  - pinch slider (or the optional dial / tilt / circle modes)
  mute    - fist
  play    - two fingers together
  track   - flicks / swipes (a hand counts as busy with tracks for a moment
            after each skip)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

from .gestures import EventType, GestureConfig, GestureRecognizer, GestureState, Pose

EVENT_ACTIVITY: Dict[EventType, str] = {
    EventType.VOLUME_UP: "volume", EventType.VOLUME_DOWN: "volume",
    EventType.MUTE_TOGGLE: "mute", EventType.PLAY_PAUSE: "play",
    EventType.NEXT_TRACK: "track", EventType.PREV_TRACK: "track",
}
POSE_ACTIVITY: Dict[Pose, str] = {Pose.FIST: "mute", Pose.PEACE: "play", Pose.PINCH: "volume"}


@dataclass
class HandSlot:
    """One hand being followed from frame to frame."""
    rec: GestureRecognizer
    order: int                       # creation order: breaks ties (older hand wins)
    pos: Tuple[float, float]         # middle knuckle, gesture units
    last_seen: float
    hand: object = None              # HandObservation this frame, or None
    handed: Optional[str] = None     # "Left" / "Right" as last seen
    on_face: bool = False
    activity: Optional[str] = None   # what it's busy with right now
    since: float = 0.0               # ...since when
    last_event_t: float = -1e9
    last_event_activity: Optional[str] = None
    last_volume_t: float = -1e9      # last volume step this hand made
    events: List[EventType] = field(default_factory=list)  # accepted this frame

    @property
    def state(self) -> GestureState:
        return self.rec.state


class MultiHand:
    def __init__(self, cfg: Optional[GestureConfig] = None, match_dist: float = 0.5,
                 match_gap_dist: float = 1.0,
                 forget_s: float = 1.0, busy_after_event_s: float = 0.8,
                 volume_changing_s: float = 0.25,
                 make_recognizer: Optional[Callable[[], GestureRecognizer]] = None) -> None:
        """match_dist: how far (frame heights) a hand may move between frames and still be
        the same hand. forget_s: how long a hand can be out of view before it's forgotten.
        busy_after_event_s: a hand that just did something counts as busy with it this long."""
        self.cfg = cfg
        self.match_dist = match_dist
        # A hand blurred out of view by a fast flick comes back further away than a hand
        # moves between two frames (2026-12-10 clip: 0.52 after 0.17 s). Missing since the
        # last frame and the same hand (left / right): still the same one up to this far.
        self.match_gap_dist = match_gap_dist
        self._prev_now = -1e9
        self.forget_s = forget_s
        self.busy_after_event_s = busy_after_event_s
        self.volume_changing_s = volume_changing_s
        self._make = make_recognizer or (lambda: GestureRecognizer(cfg))
        self.slots: List[HandSlot] = []
        self._order = 0

    # --------------------------------------------------------------- matching
    def _match(self, hands, now: float) -> Dict[int, int]:
        """hand index -> slot index, nearest first, each used once."""
        pairs = []
        for hi, h in enumerate(hands):
            for si, s in enumerate(self.slots):
                d = ((h.points[9][0] - s.pos[0]) ** 2 + (h.points[9][1] - s.pos[1]) ** 2) ** 0.5
                gone = s.last_seen < self._prev_now and s.handed is not None and s.handed == h.handedness
                if d <= (self.match_gap_dist if gone else self.match_dist):
                    pairs.append((d, hi, si))
        out, used_h, used_s = {}, set(), set()
        for d, hi, si in sorted(pairs):
            if hi not in used_h and si not in used_s:
                out[hi] = si
                used_h.add(hi)
                used_s.add(si)
        return out

    # ----------------------------------------------------------------- update
    def update(self, hands, on_face: List[bool], now: float) -> List[EventType]:
        """Feed this frame's hands (HandObservation list) and which are on the face.
        Returns the events to act on, duplicates already removed."""
        match = self._match(hands, now)
        for s in self.slots:
            s.hand = None
            s.events = []
        for hi, h in enumerate(hands):
            if hi in match:
                s = self.slots[match[hi]]
            else:  # a hand that wasn't here before (or jumped too far to be the same one)
                s = HandSlot(self._make(), self._order, h.points[9], now)
                self._order += 1
                self.slots.append(s)
            s.hand, s.on_face, s.pos, s.last_seen = h, on_face[hi], h.points[9], now
            s.handed = h.handedness

        raw: Dict[int, List[EventType]] = {}
        for s in self.slots:
            if s.hand is not None:
                raw[id(s)] = s.rec.update(s.hand.points, now, s.hand.handedness, s.on_face)
            else:
                raw[id(s)] = s.rec.update(None, now)  # dropout grace / forgetting
        self.slots = [s for s in self.slots if s.hand is not None or now - s.last_seen <= self.forget_s]
        self._prev_now = now

        # what is each hand busy with now?
        for s in self.slots:
            act = None
            evs = raw.get(id(s), [])
            if evs:
                act = EVENT_ACTIVITY[evs[-1]]
            elif now - s.last_event_t < self.busy_after_event_s:
                act = s.last_event_activity
            elif s.hand is not None and not s.on_face:
                act = POSE_ACTIVITY.get(s.state.pose)
                if s.state.dial_on:
                    act = "volume"
            if act != s.activity:
                s.activity, s.since = act, now

        # keep an event only if no other hand was busy with the same thing first
        out: List[EventType] = []
        # the volume is changing right now: a step this frame or within the last moment
        # (steps come a few frames apart while the hand moves). Just holding a pinch still,
        # or having finished changing it, doesn't block muting.
        changing = any(EVENT_ACTIVITY[e] == "volume" for evs in raw.values() for e in evs) or any(
            now - o.last_volume_t < self.volume_changing_s for o in self.slots)
        for s in self.slots:
            for ev in raw.get(id(s), []):
                act = EVENT_ACTIVITY[ev]
                if any(o is not s and o.activity == act and (o.since, o.order) < (s.since, s.order)
                       for o in self.slots):
                    continue  # the other hand got there first
                if act == "mute" and changing:
                    continue  # no muting while the volume is changing
                if act == "volume":
                    s.last_volume_t = now
                s.events.append(ev)
                s.last_event_t, s.last_event_activity = now, act
                out.append(ev)
        return out

    # --------------------------------------------------------------------- UI
    def primary(self) -> Optional[HandSlot]:
        """The hand to show the hint / rings for: the one that's busy with something
        (longest first), else one that's in view and not on the face."""
        seen = [s for s in self.slots if s.hand is not None]
        if not seen:
            return None
        busy = [s for s in seen if s.activity]
        if busy:
            return min(busy, key=lambda s: (s.since, s.order))
        free = [s for s in seen if not s.on_face]
        return min(free or seen, key=lambda s: s.order)

    def reset(self) -> None:
        self.slots = []
