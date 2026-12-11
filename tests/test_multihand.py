"""Two hands at once: different gestures both count, the same gesture only once
(whichever hand started it first)."""
import json
from pathlib import Path

from handvolume.gestures import EventType, GestureConfig, GestureRecognizer

MUTE_ON = GestureConfig(fist_mute=True)
OLD_FLICKS = GestureConfig(fist_mute=True, flick_roll=True, flick_any_shape=False, flick_outward_only=False)  # the old skips, switched off
from handvolume.multihand import MultiHand
from handvolume.tracker import HandObservation

from test_gestures import FPS, make_hand, make_two_together, open_hand_at, shift

DATA = Path(__file__).parent / "data"
PLAY, MUTE = EventType.PLAY_PAUSE, EventType.MUTE_TOGGLE
NEXT, PREV = EventType.NEXT_TRACK, EventType.PREV_TRACK


def obs(points, handed="unknown"):
    return HandObservation([(int(x * 540), int(y * 540)) for x, y in points], points, handed, 1.0)


def run_two(frames_a, frames_b, start_b=0, cfg=MUTE_ON):
    """Hand A on the left of the picture, hand B on the right (B appears at frame start_b)."""
    m = MultiHand(cfg)
    events = []
    for i in range(max(len(frames_a), start_b + len(frames_b))):
        hands = []
        if i < len(frames_a):
            hands.append(obs(shift(frames_a[i], -0.5, 0)))
        if start_b <= i < start_b + len(frames_b):
            hands.append(obs(shift(frames_b[i - start_b], 0.5, 0)))
        events += m.update(hands, [False] * len(hands), i / FPS)
    return events


def test_both_hands_two_fingers_plays_or_pauses_once():
    two = [make_two_together()] * (2 * FPS)
    assert run_two(two, two) == [PLAY]
    assert run_two(two, two, start_b=5) == [PLAY]  # the later hand is the one ignored


def test_different_gestures_from_each_hand_both_count():
    fist = [make_hand(set())] * (2 * FPS)
    two = [make_two_together()] * (2 * FPS)
    assert sorted(run_two(fist, two), key=lambda e: e.value) == sorted([MUTE, PLAY], key=lambda e: e.value)


def test_flick_with_one_hand_while_the_other_just_rests():
    rest = [open_hand_at(0)] * 30
    flick = [open_hand_at(-30)] * 15 + [open_hand_at(-30 + 20 * k) for k in range(1, 4)] + [open_hand_at(30)] * 12
    assert run_two(rest, flick, cfg=OLD_FLICKS) == [NEXT]


def test_both_hands_flicking_together_skips_once():
    flick = [open_hand_at(-30)] * 15 + [open_hand_at(-30 + 20 * k) for k in range(1, 4)] + [open_hand_at(30)] * 12
    assert run_two(flick, flick, cfg=OLD_FLICKS) == [NEXT]


def test_fist_with_one_hand_while_flicking_with_the_other():
    fist = [make_hand(set())] * (2 * FPS)
    flick = [open_hand_at(-30)] * 15 + [open_hand_at(-30 + 20 * k) for k in range(1, 4)] + [open_hand_at(30)] * 12
    got = run_two(fist, flick, cfg=OLD_FLICKS)
    assert NEXT in got and MUTE in got and len(got) == 2


def test_no_mute_while_the_other_hand_adjusts_volume():
    from test_gestures import make_pinch
    base = make_pinch()
    # pinch moving up for 2 s; a fist is made and held while it's moving
    pinch = [base] * 5 + [shift(base, 0, -0.3 * k / 60) for k in range(61)]
    fist = [make_hand(set())] * 50
    got = run_two(pinch, fist, start_b=10)
    assert MUTE not in got and EventType.VOLUME_UP in got


def test_mute_works_while_holding_a_pinch_still():
    # only an actual volume change blocks muting (user, 2026-11-28)
    pinch = [make_pinch_still()] * (2 * FPS)
    fist = [make_hand(set())] * (2 * FPS)
    assert run_two(pinch, fist) == [MUTE]


def test_mute_works_right_after_the_volume_stops_changing():
    from test_gestures import make_pinch
    base = make_pinch()
    pinch = [base] * 5 + [shift(base, 0, -0.1 * k / 10) for k in range(11)] + [shift(base, 0, -0.1)] * 60
    fist = [make_hand(set())] * 20   # fist made after the pinch stopped moving
    got = run_two(pinch, fist, start_b=20)
    assert EventType.VOLUME_UP in got and got[-1] == MUTE


def make_pinch_still():
    from test_gestures import make_pinch
    return make_pinch()


def test_mute_still_works_once_the_volume_hand_is_gone():
    fist = [make_hand(set())] * (2 * FPS)
    assert run_two([], fist) == [MUTE]


def _replay(name, use_multi):
    old = name.startswith("usher") or name in ("circling_clip", "claw_clip")
    swap = {"Left": "Right", "Right": "Left"}
    m, rec, out = MultiHand(MUTE_ON), GestureRecognizer(MUTE_ON), []
    for r in json.loads((DATA / f"{name}.json").read_text()):
        lm = [tuple(p) for p in r["lm"]] if r.get("lm") else None
        hand = (swap.get(r.get("hand")) if old else r.get("hand")) if lm else None
        if use_multi:
            hands = [HandObservation([tuple(p) for p in r["px"]] if r.get("px") else [(0, 0)] * 21, lm,
                                     hand or "unknown", 1.0)] if lm else []
            out += m.update(hands, [r.get("on_face", False)] * len(hands), r["t"])
        else:
            out += rec.update(lm, r["t"], hand, r.get("on_face", False))
    return out


def test_one_hand_clips_behave_exactly_as_before():
    for f in sorted(DATA.glob("*.json")):
        if "hands" in json.loads(f.read_text())[0]:
            continue  # two-hand recordings have no one-hand version to compare with
        assert _replay(f.stem, True) == _replay(f.stem, False), f.stem


def test_side_on_pinch_changes_the_volume():
    # 2026-11-29 clip: pinch held with the hand turned sideways, moved up and down.
    # It was read as pointing the whole time and the volume never changed.
    rows = json.loads((DATA / "side_pinch_clip.json").read_text())
    m, got = MultiHand(MUTE_ON), []
    for r in rows:
        hands = [HandObservation([tuple(p) for p in h["px"]], [tuple(p) for p in h["lm"]], h["hand"], 1.0)
                 for h in r["hands"]]
        got += m.update(hands, [h["on_face"] for h in r["hands"]], r["t"])
    assert got.count(EventType.VOLUME_UP) >= 10 and got.count(EventType.VOLUME_DOWN) >= 10
    assert set(got) <= {EventType.VOLUME_UP, EventType.VOLUME_DOWN}


def test_ok_sign_pinch_changes_the_volume_smoothly():
    # 2026-11-29 clip: thumb pressed on the index tip, other three fingers straight
    # up, held then moved up and down. The tracker put the tips right on the edge of
    # the touch limit, so the pinch kept dropping out.
    rows = json.loads((DATA / "ok_sign_clip.json").read_text())
    m, got, pinch_frames = MultiHand(MUTE_ON), [], 0
    for r in rows:
        hands = [HandObservation([tuple(p) for p in h["px"]], [tuple(p) for p in h["lm"]], h["hand"], 1.0)
                 for h in r["hands"]]
        got += m.update(hands, [h["on_face"] for h in r["hands"]], r["t"])
        p = m.primary()
        pinch_frames += bool(hands) and p is not None and p.rec.state.pose.name == "PINCH"
    assert got.count(EventType.VOLUME_UP) >= 9 and got.count(EventType.VOLUME_DOWN) >= 8
    assert set(got) <= {EventType.VOLUME_UP, EventType.VOLUME_DOWN}
    assert pinch_frames >= 70


def test_two_fingers_work_once_the_hand_has_left_the_face():
    rec, got = GestureRecognizer(MUTE_ON), []
    two = make_two_together()
    for i in range(FPS):
        got += rec.update(two, i / FPS, None, True)
    for i in range(FPS, 3 * FPS):
        got += rec.update(two, i / FPS, None, False)
    assert got == [PLAY]


def _replay_with_face_check(name, cfg=MUTE_ON):
    """Replay a recorded clip, working out 'on the face' again with the current rules
    (the face width is a low percentile of recent face boxes, as in FaceGuard)."""
    from collections import deque
    from handvolume.tracker import hand_touching_head
    widths, m, got = deque(maxlen=90), MultiHand(cfg), []
    for r in json.loads((DATA / f"{name}.json").read_text()):
        if r["face"]:
            widths.append(r["face"][2])
        hands = [HandObservation([tuple(p) for p in h["px"]], [tuple(p) for p in h["lm"]], h["hand"], 1.0)
                 for h in r["hands"]]
        fw = sorted(widths)[len(widths) // 4] if widths else None
        on_face = [bool(r["face"]) and hand_touching_head(r["face"], fw, h.pixels) for h in hands]
        got += m.update(hands, on_face, r["t"])
    return got


def test_fiddling_with_an_earbud_barely_touches_the_volume():
    # 2026-11-29 clip: adjusting an earbud for 18 s; thumb and index meet at the ear
    # with the rest of the hand hanging below it. It changed the volume 34 times.
    # (Still 12: the face check drops out now and then, and there's no delay after
    # leaving the face, which the user asked for on 2026-11-30.)
    assert len(_replay_with_face_check("earbud_touch_clip")) <= 12


def test_pinch_held_beside_the_face_still_changes_the_volume():
    got = _replay_with_face_check("pinch_beside_face_clip")
    assert got.count(EventType.VOLUME_UP) >= 13 and got.count(EventType.VOLUME_DOWN) >= 7


def test_dropping_the_hand_out_of_a_pinch_doesnt_turn_the_volume_down():
    # same clip: five pinches dragged up or down, the hand dropped after the 2nd and
    # the last. Each drop turned the volume down 3-4 steps as the fingers came apart.
    from collections import deque
    from handvolume.tracker import hand_touching_head
    widths, m, steps = deque(maxlen=90), MultiHand(MUTE_ON), []
    for r in json.loads((DATA / "pinch_beside_face_clip.json").read_text()):
        if r["face"]:
            widths.append(r["face"][2])
        hands = [HandObservation([tuple(p) for p in h["px"]], [tuple(p) for p in h["lm"]], h["hand"], 1.0)
                 for h in r["hands"]]
        fw = sorted(widths)[len(widths) // 4] if widths else None
        on_face = [bool(r["face"]) and hand_touching_head(r["face"], fw, h.pixels) for h in hands]
        steps += [r["t"] for _ in m.update(hands, on_face, r["t"])]
    assert not [t for t in steps if 3.8 < t < 4.2 or 8.85 < t < 9.3]  # drops start ~3.8 s and ~8.9 s


def test_resting_the_chin_on_the_hand_does_nothing():
    # 2026-11-30 clip: chin resting on the hand, thumb and index tucked under it (a
    # pinch shape just below the chin). It turned the volume up once. (The other
    # hand passing in front of the face as a fist can still mute.)
    got = _replay_with_face_check("chin_rest_clip")
    assert not [e for e in got if e in (EventType.VOLUME_UP, EventType.VOLUME_DOWN)]


def test_two_fingers_resting_on_the_chin_dont_pause():
    # 2026-11-30 clip: index and middle fingers resting on the chin (the two-finger
    # sign), thumb tucked under it. Half the hand is over the head, so the face check
    # flickered, and with no delay after leaving the face that paused the music.
    assert _replay_with_face_check("fingers_on_chin_clip") == []


def test_hand_resting_on_the_mouth_counts_as_on_the_face():
    # 2026-11-30 clip: head turned to the side, hand resting on the mouth and chin.
    # The turned face looks smaller, so by size the hand seemed held out in front
    # (0.77-0.92) and only 17 of 226 frames counted as on the face.
    from collections import deque
    from handvolume.tracker import hand_touching_head
    widths, on, total = deque(maxlen=90), 0, 0
    for r in json.loads((DATA / "hand_on_mouth_clip.json").read_text()):
        widths.append(r["face"][2])
        fw = sorted(widths)[len(widths) // 4]
        for h in r["hands"]:
            total += 1
            on += hand_touching_head(r["face"], fw, [tuple(p) for p in h["px"]])
    assert on >= 0.75 * total
    assert _replay_with_face_check("hand_on_mouth_clip") == []


def test_taking_the_hand_away_from_the_face_after_coughing_doesnt_skip():
    # 2026-11-30 clip: cough into the elbow, hand rested on the chin, then swept off
    # the face to the shoulder. The sweep read as a flick right and skipped the track.
    # (the face blocking flicks is switched off now: this checks it still works when on)
    assert _replay_with_face_check("cough_clip", GestureConfig(fist_mute=True, flick_face_guard=True, flick_roll=True,
                                                                flick_any_shape=False, flick_outward_only=False)) == []


def test_big_flick_that_carries_the_hand_out_of_the_picture_skips():
    # 2026-11-30 clip: twice, a wind-up toward the face then a big flick to the right
    # that blurs the hand away / takes it out of the picture after 2-3 frames.
    assert _replay_with_face_check("flick_off_screen_clip") == [NEXT, NEXT]


def test_thumb_and_index_held_apart_dont_change_the_volume():
    # 2026-11-30 clip: a "C" shape, thumb and index curved toward each other with a
    # visible gap, moved up and down. It read as a side-on pinch and moved the volume
    # 38 times.
    got = _replay_with_face_check("finger_gap_clip")
    assert not [e for e in got if e in (EventType.VOLUME_UP, EventType.VOLUME_DOWN)]


def test_face_detector_mistaking_the_hand_for_a_face_is_ignored():
    # 2026-11-30 clip: a pinch held beside the head. Every few frames the face detector
    # boxed the hand instead of the face, so the hand flickered "on the face" (greyed
    # out) and the pinch was ignored for the first 0.8 s.
    from collections import deque
    from handvolume.tracker import hand_touching_head, pick_face_box
    widths, box, flagged, far = deque(maxlen=90), None, 0, 0
    for r in json.loads((DATA / "face_jumps_to_hand_clip.json").read_text()):
        fw = sorted(widths)[len(widths) // 4] if widths else None
        boxes = [tuple(r["face"])] if r["face"] else []
        b = pick_face_box(boxes, box, fw, hands_px=[[tuple(p) for p in h["px"]] for h in r["hands"]])
        far = far + 1 if (b is None and boxes) else 0   # as FaceGuard.update
        if far >= 10:
            b, far = pick_face_box(boxes, None, None), 0
        if b is not None:
            box = b
            widths.append(b[2])
        if box is None:
            continue  # no face yet (the first frame's only "face" was the hand)
        fw = sorted(widths)[len(widths) // 4]
        flagged += sum(bool(hand_touching_head(box, fw, [tuple(p) for p in h["px"]])) for h in r["hands"])
    # before the fix: 7 frames in the first 0.8 s. (1 now: the hand dropping at the
    # shoulder's height at 4.05 s counts as on the shoulder, which is harmless.)
    assert flagged <= 1


def test_pick_face_box_follows_the_tracked_face():
    from handvolume.tracker import pick_face_box
    face, hand = (370, 220, 200, 200), (690, 210, 205, 205)
    assert pick_face_box([face, hand], None, None) == hand          # no face yet: the biggest
    assert pick_face_box([face, hand], face, 200) == face           # following the face
    assert pick_face_box([hand], face, 200) is None                 # only the hand: ignore it
    assert pick_face_box([(380, 225, 198, 198)], face, 200) == (380, 225, 198, 198)  # face moved a bit
    hand_px = [(700 + 9 * (i % 5), 260 + 8 * (i // 5)) for i in range(21)]  # a hand inside `hand`
    assert pick_face_box([face, hand], None, None, hands_px=[hand_px]) == face  # the box round a hand isn't a face


def _replay_timed(name, cfg=MUTE_ON):
    """Like _replay_with_face_check, but with the time of each event."""
    from collections import deque
    from handvolume.tracker import hand_touching_head
    widths, m, got = deque(maxlen=90), MultiHand(cfg), []
    for r in json.loads((DATA / f"{name}.json").read_text()):
        if r["face"]:
            widths.append(r["face"][2])
        hands = [HandObservation([tuple(p) for p in h["px"]], [tuple(p) for p in h["lm"]], h["hand"], 1.0)
                 for h in r["hands"]]
        fw = sorted(widths)[len(widths) // 4] if widths else None
        on_face = [bool(r["face"]) and hand_touching_head(r["face"], fw, h.pixels) for h in hands]
        got += [(r["t"], e) for e in m.update(hands, on_face, r["t"])]
    return got


def test_new_camera_angle_clip():
    # 2026-11-30: camera further back, hands beside the face. Flicks with each hand,
    # pinches, then fist / pinch / fist, open, fist (mute, unmute).
    got = _replay_timed("new_angle_clip", OLD_FLICKS)  # recorded with the old skips
    N, P = EventType.NEXT_TRACK, EventType.PREV_TRACK
    # a flick blurred the hand to a quarter of its size for a frame (4.5 s), and a wrist
    # flick passed in front of the face on its way (11.0 s): both count now
    assert [e for _, e in got if e in (N, P)] == [P, N, P, P, P, N, N, P]
    # a fist rising slowly into place mutes straight away (was 1.7 s late); loosening it
    # for a moment doesn't mute again, opening the hand in between does
    mutes = [t for t, e in got if e == EventType.MUTE_TOGGLE]
    # (17.7: the fist starts low, at the shoulder's height and distance, for a moment)
    assert len(mutes) == 3 and mutes[0] < 17.8
    # the thumb lying on the curled index finger of that fist isn't a pinch
    assert not [t for t, e in got if 17.2 < t < 18.5 and e in (EventType.VOLUME_UP, EventType.VOLUME_DOWN)]
    assert sum(e == EventType.VOLUME_UP for _, e in got) >= 35


def test_two_fingers_lifted_off_a_held_phone_dont_play_pause():
    # 2026-12-01: scrolling a phone held in one hand, twice lifting two fingers off it
    # (3.6 s, 5.8 s) - both paused the music. Then the free hand made two fingers on
    # purpose (9.9 s), which still should.
    got = _replay_timed("phone_scroll_clip")
    assert [round(t) for t, e in got if e == EventType.PLAY_PAUSE] == [10]


def test_pinching_at_the_shoulder_does_nothing():
    # 2026-12-01: thumb and index together at the shoulder, wrist hanging below. It
    # changed the volume 5 times. A pinch held up there for the volume is out toward
    # the camera, so it looks bigger next to the face (new_angle_clip, 14.4-16.8 s).
    assert _replay_with_face_check("shoulder_clip") == []


def test_two_fingers_resting_on_the_cheek_dont_play_pause():
    # 2026-12-01: index and middle finger resting along the cheek and jaw, back of the
    # hand to the camera. Paused the music twice. Two fingers now follow the fist's
    # rule: only shown palm first.
    assert _replay_with_face_check("two_fingers_on_cheek_clip") == []


def test_hand_on_the_other_shoulder_with_the_head_turned_does_nothing():
    # 2026-12-01: thumb and index at the shoulder with the head turned the other way,
    # so the shoulder sits far out from the face box. The volume went up 4 times as
    # the hand moved up the shoulder toward the neck.
    assert _replay_with_face_check("shoulder_head_turned_clip") == []


def test_hand_fidgeting_under_the_jaw_with_the_head_turned_does_nothing():
    # 2026-12-01: head turned in profile, a hand fidgeting under the jaw, just behind
    # the face box; thumb and index touching for a moment raised the volume once
    got = _replay_timed("hand_under_jaw_clip")
    assert [e for _, e in got if e in (EventType.VOLUME_UP, EventType.VOLUME_DOWN)] == []


def test_pinch_held_low_out_to_the_side_isnt_the_shoulder():
    # 2026-12-01: pinching down, up, down with the arm out to the side, hand dropping to
    # shoulder height but well away from it. The bottom of each sweep counted as resting
    # on the shoulder and was ignored (11 steps down, 6 up). The hand is further from
    # the camera than one on the shoulder: it looks smaller next to the face.
    got = _replay_timed("low_side_pinch_clip")
    ups = sum(e == EventType.VOLUME_UP for _, e in got)
    downs = sum(e == EventType.VOLUME_DOWN for _, e in got)
    assert downs >= 17 and ups >= 8


def test_ushering_from_in_front_of_the_face_skips():
    # 2026-12-03: two ushers to the right, each starting with the hand over the face.
    # They were ignored (a flick had to start off the face), and winding the hand back
    # to the face in between turned it and read as a wrist flick back.
    assert [e for _, e in _replay_timed("usher_from_face_clip")] == [NEXT, NEXT]


def test_lowering_the_hand_doesnt_skip():
    # 2026-12-01: an open hand tipped forward and dropped; it looked like a fast turn
    # ending with the fingers pointing down, and skipped to the next track.
    assert _replay_timed("hand_dropped_clip") == []


def test_right_hand_ushering_out_from_the_face_skips_next():
    # 2026-12-03, how the user wants to skip: the right hand, from in front of the face,
    # ushered out to the right, four times
    assert [e for _, e in _replay_timed("skip_usher_from_face_clip")] == [NEXT] * 4


def test_right_hand_flipped_out_from_under_the_chin_skips_next():
    # 2026-12-03: the hand flat under the chin, flipped up and out to the right, three
    # times. Mid-flip it reads as "other" or two fingers, not an open palm, and swinging
    # it back in to the chin each time is just as fast, so straight after a next going
    # back needs a much harder flick. (The first swing, 0.98 s, comes before any next:
    # the hand starts out on the right, so it counts as previous.)
    assert [e for _, e in _replay_timed("skip_flip_from_chin_clip")] == [PREV] + [NEXT] * 3



def test_right_hand_flicked_back_in_skips_previous():
    # 2026-12-03: the right hand upright on the right, flicked back in and down to the
    # left under the chin, twice
    assert [e for _, e in _replay_timed("skip_back_flick_clip")] == [PREV, PREV]


def test_relaxed_curled_hand_doesnt_pause():
    # 2026-12-03: the left hand skipped next and previous, then came back in relaxed with
    # the fingers loosely curled; that read as two fingers held still and paused the music
    events = [e for _, e in _replay_timed("relaxed_hand_not_pause_clip")]
    assert EventType.PLAY_PAUSE not in events
    assert events == [NEXT, PREV]


def test_standing_up_away_from_the_seat_does_nothing():
    # 2026-12-08: got up and stood at the back of the room holding a paper; the small
    # far-away hands skipped tracks 4 times
    assert [e for _, e in _replay_timed("standing_off_seat_clip")] == []


def test_back_flick_that_blurs_away_mid_picture_skips_previous():
    # 2026-12-10: the right hand swept back across the chest twice; it blurred out of view
    # for 0.15 s each time and came back 2 hand sizes over. Each time it then swung back
    # out to the right, which isn't a next.
    assert [e for _, e in _replay_timed("back_flick_blurred_clip")] == [PREV, PREV]


def _touching_frames(name):
    from collections import deque
    from handvolume.tracker import hand_touching_head
    widths, on, n = deque(maxlen=90), 0, 0
    for r in json.loads((DATA / f"{name}.json").read_text()):
        if r["face"]:
            widths.append(r["face"][2])
        fw = sorted(widths)[len(widths) // 4] if widths else None
        for h in r["hands"]:
            n += 1
            on += bool(r["face"]) and hand_touching_head(r["face"], fw, h["px"]) > 0
    return on, n


def test_pinching_the_side_of_the_neck_counts_as_touching():
    # 2026-12-10: thumb and index on the side of the neck, head tilted down; it read as
    # a live pinch (the wrist sat in under the chin, too high for the shoulder zone)
    on, n = _touching_frames("neck_pinch_clip")
    assert on == n
    assert _replay_with_face_check("neck_pinch_clip") == []


def test_pinch_held_low_out_to_the_side_isnt_the_neck():
    from handvolume.tracker import on_neck
    for r in json.loads((DATA / "low_side_pinch_clip.json").read_text()):
        for h in r["hands"]:
            assert not (r["face"] and on_neck(r["face"], h["px"]))
