"""Replays hand tracking recorded from the user's own webcam clips.

The landmarks were extracted once from short videos (the videos themselves aren't
kept) and are replayed through the gesture recognizer, so these tests check the
behaviour on real hand movement, blur and tracking glitches, not just synthetic hands.
"""
import json
from pathlib import Path

from handvolume.gestures import EventType, GestureConfig, GestureRecognizer

DATA = Path(__file__).parent / "data"
OLD_FLICKS = GestureConfig(flick_roll=True, flick_any_shape=False, flick_outward_only=False)  # the old skips, switched off
SWAP = {"Left": "Right", "Right": "Left"}  # labels were saved before the tracker's left/right fix
VOLUME = (EventType.VOLUME_UP, EventType.VOLUME_DOWN)


def replay(name, cfg=None):
    rows = json.loads((DATA / f"{name}.json").read_text())
    rec = GestureRecognizer(cfg)
    events = []
    for r in rows:
        lm = [tuple(p) for p in r["lm"]] if "lm" in r else None
        for e in rec.update(lm, r["t"], SWAP.get(r.get("hand")) if lm else None):
            events.append((r["t"], e))
    return events


def test_circling_clip_registers_normal_and_fast_circles():
    """~8.7 clockwise loops at normal speed (0-4.6 s), then ~6.5 fast loops with heavy
    motion blur. Before the blur handling this gave 44 and 1 steps."""
    ev = replay("circling_clip", GestureConfig(circle_volume=True))   # circling is optional now
    normal = sum(1 for t, e in ev if t <= 4.6 and e == EventType.VOLUME_UP)
    fast = sum(1 for t, e in ev if t > 4.6 and e == EventType.VOLUME_UP)
    assert normal >= 75
    assert fast >= 35
    assert not any(e == EventType.VOLUME_DOWN for _, e in ev)


def test_usher_clip_skips_next_then_previous_only():
    ev = replay("usher_clip", OLD_FLICKS)
    assert [e for _, e in ev] == [EventType.NEXT_TRACK, EventType.PREV_TRACK]


def test_claw_clip_changes_nothing_with_claw_dial_off():
    assert not any(e in VOLUME for _, e in replay("claw_clip"))


def test_circling_clip_changes_nothing_by_default():
    """Circling is switched off (pinch is the only volume gesture)."""
    assert not any(e in VOLUME for _, e in replay("circling_clip"))


def test_wrist_flick_clip_skips_next_then_previous_only():
    """Second usher style: the open hand flicked round at the wrist (clockwise = next,
    then counter-clockwise = previous) with little sideways movement."""
    ev = replay("usher_wrist_flick_clip", OLD_FLICKS)
    assert [e for _, e in ev] == [EventType.NEXT_TRACK, EventType.PREV_TRACK]


def test_no_track_skips_in_clips_without_ushers():
    for clip in ("claw_clip", "circling_clip"):
        assert not any(e in (EventType.NEXT_TRACK, EventType.PREV_TRACK) for _, e in replay(clip))
