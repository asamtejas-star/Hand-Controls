"""Replays of clips recorded in the app on 2026-11-27: dropping the hand and picking
it back up must not skip tracks, while real wrist flicks still do."""
import json
from pathlib import Path

from handvolume.gestures import EventType, GestureConfig, GestureRecognizer

MUTE_ON = GestureConfig(fist_mute=True)
OLD_FLICKS = GestureConfig(fist_mute=True, flick_roll=True, flick_any_shape=False, flick_outward_only=False)  # the old skips, switched off

DATA = Path(__file__).parent / "data"
NEXT, PREV = EventType.NEXT_TRACK, EventType.PREV_TRACK


def track_events(name, cfg=MUTE_ON):
    rec = GestureRecognizer(cfg)
    out = []
    for r in json.loads((DATA / f"{name}.json").read_text()):
        if "lm" not in r:
            # a big flick can be counted the moment the hand leaves the picture
            out += [e for e in rec.update(None, r["t"]) if e in (NEXT, PREV)]
            continue
        out += [e for e in rec.update([tuple(p) for p in r["lm"]], r["t"], r["hand"], r["on_face"])
                if e in (NEXT, PREV)]
    return out


def test_dropping_and_raising_the_hand_never_skips():
    for name in ("phone_clip", "two_fingers_clip", "mixed_clip", "fist_clip", "showing_phone_clip"):
        assert track_events(name) == [], name


def test_far_clip_has_no_drop_skips():
    # 13.4 s was the hand being raised; 14.1 s looks like a flick right after it (unclear)
    assert track_events("far_mixed_clip") in ([], [NEXT])


def test_all_real_wrist_flicks_still_change_tracks():
    assert track_events("wrist_flicks_clip", OLD_FLICKS) == [NEXT, PREV, PREV, PREV, NEXT, NEXT, PREV, NEXT]


def test_left_hand_flicks_follow_screen_direction():
    # 2026-11-27 video, left hand: fingers flicked out to the left (previous), then in
    # toward the face, i.e. to the right (next). The user chose screen direction for both hands.
    assert track_events("left_hand_flicks_clip", OLD_FLICKS) == [PREV, NEXT]


def track_events_at(name, keep, cfg=OLD_FLICKS):
    """Like track_events, but keeping only every `keep`-th frame: a camera running at
    30 / keep fps, as webcams do in a dim room."""
    rec = GestureRecognizer(cfg)
    out = []
    for k, r in enumerate(json.loads((DATA / f"{name}.json").read_text())):
        if k % keep:
            continue
        lm = [tuple(p) for p in r["lm"]] if "lm" in r else None
        out += [e for e in rec.update(lm, r["t"], r.get("hand") if lm else None, r.get("on_face", False))
                if e in (NEXT, PREV)]
    return out


def test_flicks_still_work_when_the_camera_slows_to_15_fps():
    # before speed-based flicks, 15 fps missed both left-hand flicks and half the others
    assert track_events_at("left_hand_flicks_clip", 2) == [PREV, NEXT]
    got = track_events_at("wrist_flicks_clip", 2)
    assert len(got) >= 7 and got[:5] == [NEXT, PREV, PREV, PREV, NEXT]
