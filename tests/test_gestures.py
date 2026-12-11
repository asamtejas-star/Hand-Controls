import math
import random

from handvolume.gestures import EventType, GestureConfig, GestureRecognizer, Pose, classify_pose


def tilting():
    """Recognizer with the (now optional) finger tilt turned on and circling off."""
    return GestureRecognizer(GestureConfig(finger_tilt=True, circle_volume=False))


def clawdial():
    """Recognizer with the (now optional) wide-claw dial turned on."""
    return GestureRecognizer(GestureConfig(claw_dial=True))


def circling():
    """Recognizer with the (now optional) pointing-finger circle volume turned on."""
    return GestureRecognizer(GestureConfig(circle_volume=True))

FPS = 30

# the fist mute is switched off in the app; the tests keep checking it with it on
MUTE_ON = GestureConfig(fist_mute=True)
# the face blocking flicks is switched off too; its tests turn it back on
FACE_GUARD = GestureConfig(fist_mute=True, flick_face_guard=True)
# the old skips (wrist turn, either hand either way, open palm only) are switched off;
# their tests turn them back on
OLD_FLICKS = GestureConfig(fist_mute=True, flick_roll=True, flick_any_shape=False, flick_outward_only=False)


def make_hand(extended, ox=0.8, oy=0.7):
    """Synthetic 21-point hand. `extended` = set of fingers {'i','m','r','p'}.
    Wrist at (ox, oy); fingers point up (negative y). Units ~ frame height."""
    pts = [(0.0, 0.0)] * 21
    pts[0] = (0.0, 0.0)
    for k in range(1, 5):  # thumb
        pts[k] = (-0.05 * k, -0.03 * k)
    fingers = {"i": (5, -0.06), "m": (9, -0.02), "r": (13, 0.02), "p": (17, 0.06)}
    for name, (base, x) in fingers.items():
        pts[base] = (x, -0.20)          # MCP
        pts[base + 1] = (x, -0.27)      # PIP
        if name in extended:
            pts[base + 2] = (x, -0.32)
            pts[base + 3] = (x, -0.37)  # tip far from wrist
        else:
            pts[base + 2] = (x, -0.22)
            pts[base + 3] = (x, -0.17)  # curled: tip closer than PIP
    return [(ox + x, oy + y) for x, y in pts]


def shift(hand, dx, dy):
    return [(x + dx, y + dy) for x, y in hand]


def run(rec, frames):
    events = []
    for i, lm in enumerate(frames):
        events += rec.update(lm, i / FPS)
    return events


def circle_frames(clockwise=True, loops=2.0, radius=0.08, seconds_per_loop=1.0, noise=0.0, seed=0):
    rng = random.Random(seed)
    base = make_hand({"i"})
    n = int(loops * seconds_per_loop * FPS)
    sign = 1 if clockwise else -1  # y-down: increasing angle is clockwise on screen
    out = []
    for k in range(n):
        a = sign * 2 * math.pi * k / (seconds_per_loop * FPS)
        dx = radius * math.cos(a) + rng.gauss(0, noise)
        dy = radius * math.sin(a) + rng.gauss(0, noise)
        out.append(shift(base, dx, dy))
    return out


def test_pose_classification():
    assert classify_pose(make_hand({"i"})) == Pose.POINT
    assert classify_pose(make_hand({"i", "m"})) == Pose.PEACE
    assert classify_pose(make_hand({"i", "m", "r", "p"})) == Pose.PALM
    assert classify_pose(make_hand(set())) == Pose.FIST


def test_clockwise_circles_raise_volume():
    ev = run(circling(), circle_frames(clockwise=True, loops=2))
    assert set(ev) == {EventType.VOLUME_UP}
    assert 18 <= len(ev) <= 24  # ~12 steps per loop at 30 deg/step


def test_counter_clockwise_circles_lower_volume():
    ev = run(circling(), circle_frames(clockwise=False, loops=2))
    assert set(ev) == {EventType.VOLUME_DOWN}
    assert 18 <= len(ev) <= 24


def test_noisy_circles_still_work():
    ev = run(circling(), circle_frames(clockwise=True, loops=2, noise=0.004))
    assert ev.count(EventType.VOLUME_UP) >= 15
    assert ev.count(EventType.VOLUME_DOWN) <= 2


def test_still_pointing_finger_with_jitter_does_nothing():
    rng = random.Random(1)
    base = make_hand({"i"})
    frames = [shift(base, rng.gauss(0, 0.003), rng.gauss(0, 0.003)) for _ in range(FPS * 3)]
    assert run(circling(), frames) == []


def test_straight_line_does_nothing():
    base = make_hand({"i"})
    frames = [shift(base, -0.3 + 0.6 * k / FPS, 0) for k in range(FPS)]
    assert run(circling(), frames) == []


def test_back_and_forth_does_nothing():
    base = make_hand({"i"})
    frames = [shift(base, 0.1 * math.sin(2 * math.pi * k / 15), 0) for k in range(FPS * 3)]
    assert run(circling(), frames) == []


def test_palm_swipes():
    base = make_hand({"i", "m", "r", "p"}, ox=0.3)
    right = [shift(base, 0.9 * k / 8, 0) for k in range(9)]
    assert run(GestureRecognizer(MUTE_ON), [base] * 5 + right) == [EventType.NEXT_TRACK]
    base = make_hand({"i", "m", "r", "p"}, ox=1.3)
    left = [shift(base, -0.9 * k / 8, 0) for k in range(9)]
    assert run(GestureRecognizer(MUTE_ON), [base] * 5 + left) == [EventType.PREV_TRACK]


def test_slow_palm_drift_is_not_a_swipe():
    base = make_hand({"i", "m", "r", "p"}, ox=0.3)
    frames = [shift(base, 0.6 * k / (FPS * 3), 0) for k in range(FPS * 3)]
    assert run(GestureRecognizer(MUTE_ON), frames) == []


def test_fist_hold_mutes_once():
    frames = [make_hand(set())] * (FPS * 3)
    assert run(GestureRecognizer(MUTE_ON), frames) == [EventType.MUTE_TOGGLE]


def test_peace_hold_play_pause():
    frames = [make_hand({"i", "m"})] * (FPS * 2)
    assert run(GestureRecognizer(MUTE_ON), frames) == [EventType.PLAY_PAUSE]


def test_quick_fist_flash_does_nothing():
    # ~0.13 s of fist, e.g. passing through it while changing gestures
    frames = [make_hand({"i", "m", "r", "p"})] * 10 + [make_hand(set())] * 4 + [make_hand({"i", "m", "r", "p"})] * 10
    assert run(GestureRecognizer(MUTE_ON), frames) == []


def test_hand_lost_resets():
    rec = circling()
    frames = circle_frames(loops=0.4) + [None] * 10 + circle_frames(loops=0.4)
    ev = run(rec, frames)
    assert EventType.VOLUME_DOWN not in ev


# --- front-of-fist requirement for mute ---------------------------------------
# make_hand() puts the index knuckle left of the pinky on screen: that's a right
# hand showing its front/palm side (mirrored view). Mirroring it shows the back.

def mirror_x(hand):
    cx = hand[0][0]
    return [(2 * cx - x, y) for x, y in hand]


def edge_on(hand):
    """Squash x toward the wrist: hand seen side-on (e.g. chin resting on fist)."""
    cx = hand[0][0]
    return [(cx + 0.15 * (x - cx), y) for x, y in hand]


def run_handed(frames, handedness):
    rec = GestureRecognizer(MUTE_ON)
    return [e for i, lm in enumerate(frames) for e in rec.update(lm, i / FPS, handedness)]


def test_right_fist_front_to_camera_mutes():
    assert run_handed([make_hand(set())] * FPS, "Right") == [EventType.MUTE_TOGGLE]


def test_right_fist_back_to_camera_ignored():
    assert run_handed([mirror_x(make_hand(set()))] * FPS * 2, "Right") == []


def test_left_hand_is_opposite():
    assert run_handed([mirror_x(make_hand(set()))] * FPS, "Left") == [EventType.MUTE_TOGGLE]
    assert run_handed([make_hand(set())] * FPS * 2, "Left") == []


def test_side_on_fist_ignored_either_hand():
    for hand in ("Right", "Left"):
        assert run_handed([edge_on(make_hand(set()))] * FPS * 2, hand) == []
        assert run_handed([edge_on(mirror_x(make_hand(set())))] * FPS * 2, hand) == []


def test_two_fingers_need_the_palm_to_the_camera_like_the_fist():
    # (user, 2026-12-01: two fingers resting along the cheek showed their back and
    # paused the music; make them follow the fist's rules)
    assert run_handed([make_hand({"i", "m"})] * FPS, "Right") == [EventType.PLAY_PAUSE]
    assert run_handed([mirror_x(make_hand({"i", "m"}))] * FPS * 2, "Right") == []
    assert run_handed([mirror_x(make_hand({"i", "m"}))] * FPS, "Left") == [EventType.PLAY_PAUSE]
    assert run_handed([make_hand({"i", "m"})] * FPS * 2, "Left") == []


# --- usher flick, tuned on recorded video --------------------------------------

def test_flick_survives_tracking_dropout():
    """Fast flicks blur; the tracker can lose the hand for a couple of frames mid-move."""
    base = make_hand({"i", "m", "r", "p"}, ox=1.3)
    frames = [base] * 10 + [shift(base, -0.15, 0.01), shift(base, -0.3, 0.02), None, None,
                            shift(base, -0.65, 0.04), shift(base, -0.7, 0.04)] + [shift(base, -0.7, 0.04)] * 10
    assert run(GestureRecognizer(MUTE_ON), frames) == [EventType.PREV_TRACK]


def test_flick_after_wind_up_the_other_way():
    """Small move left (wind-up) then a fast flick right should be 'next', once."""
    base = make_hand({"i", "m", "r", "p"}, ox=0.8)
    wind = [shift(base, -0.02 * k, 0) for k in range(4)]
    flick = [shift(base, -0.06 + 0.12 * k, 0.01 * k) for k in range(7)]
    assert run(GestureRecognizer(MUTE_ON), [base] * 5 + wind + flick + [flick[-1]] * 10) == [EventType.NEXT_TRACK]


def test_slow_return_after_flick_does_not_trigger_opposite():
    base = make_hand({"i", "m", "r", "p"}, ox=0.6)
    flick = [shift(base, 0.12 * k, 0) for k in range(7)]
    back = [shift(base, 0.72 - 0.35 * k / FPS, 0) for k in range(FPS)]  # slow drift back
    assert run(GestureRecognizer(MUTE_ON), [base] * 5 + flick + back) == [EventType.NEXT_TRACK]


# --- relaxed hand must not count as a fist --------------------------------------

def make_relaxed(ox=0.8, oy=0.7):
    """Fingers gently bent: not straight, but tips still well past the knuckles."""
    hand = make_hand(set(), ox, oy)
    for base, x in ((5, -0.06), (9, -0.02), (13, 0.02), (17, 0.06)):
        hand[base + 2] = (ox + x, oy - 0.27)
        hand[base + 3] = (ox + x, oy - 0.25)
    return hand


def test_relaxed_hand_is_not_a_fist():
    assert classify_pose(make_relaxed()) == Pose.OTHER


def test_relaxed_hand_does_not_mute():
    assert run_handed([make_relaxed()] * FPS * 2, "Right") == []
    assert run(GestureRecognizer(MUTE_ON), [make_relaxed()] * FPS * 2) == []


def test_partly_closed_hand_does_not_mute():
    """Three fingers curled, one still loose -> not a fist."""
    hand = make_hand(set())
    hand[19], hand[20] = (hand[17][0], hand[0][1] - 0.27), (hand[17][0], hand[0][1] - 0.25)
    assert classify_pose(hand) == Pose.OTHER


# --- hand on face ---------------------------------------------------------------

def run_on_face(frames, on_face=True, handedness="Right", rec=None):
    rec = rec or GestureRecognizer(MUTE_ON)
    return [e for i, lm in enumerate(frames) for e in rec.update(lm, i / FPS, handedness, on_face)]


def test_fist_on_face_does_not_mute():
    assert run_on_face([make_hand(set())] * FPS * 2) == []
    assert run_on_face([make_hand(set())] * FPS, on_face=False) == [EventType.MUTE_TOGGLE]


def test_two_fingers_on_face_ignored():
    assert run_on_face([make_hand({"i", "m"})] * FPS * 2) == []


def test_pointing_on_face_ignored():
    assert run_on_face(circle_frames(loops=1), rec=circling()) == []


def test_flick_entirely_over_face_ignored():
    base = make_hand({"i", "m", "r", "p"}, ox=0.3)
    right = [shift(base, 0.9 * k / 8, 0) for k in range(9)]
    assert run_on_face([base] * 5 + right, rec=GestureRecognizer(FACE_GUARD)) == []
    assert run_on_face([base] * 5 + right) == [EventType.NEXT_TRACK]  # guard off: flicks work



# --- bent pointing finger, steady steps -----------------------------------------

def make_bent_point(ox=0.8, oy=0.7):
    """Index out but slightly bent: tip only a little past its middle joint."""
    hand = make_hand(set(), ox, oy)
    hand[7], hand[8] = (ox - 0.06, oy - 0.29), (ox - 0.07, oy - 0.30)
    return hand


def test_bent_index_counts_as_pointing():
    assert classify_pose(make_bent_point()) == Pose.POINT


def test_relaxed_hand_still_not_pointing():
    assert classify_pose(make_relaxed()) == Pose.OTHER


def test_bent_finger_circles_change_volume():
    base = make_bent_point()
    frames = [shift(base, 0.08 * math.cos(2 * math.pi * k / FPS), 0.08 * math.sin(2 * math.pi * k / FPS))
              for k in range(2 * FPS)]
    ev = run(circling(), frames)
    assert ev.count(EventType.VOLUME_UP) >= 18 and EventType.VOLUME_DOWN not in ev


def blurred(frame):
    """What fast circling looks like to the tracker (from a recorded clip): the finger
    reads as curled, so the frame isn't classed as pointing, but the fingertip itself
    is still tracked on the circle."""
    f = list(frame)
    tx, ty = f[8]
    f[6], f[7] = (tx, ty - 0.02), (tx, ty - 0.01)   # middle joints look further out than the tip
    return f


def test_blurred_frames_are_not_pointing():
    assert classify_pose(blurred(make_hand({"i"}))) != Pose.POINT


def test_circle_survives_blurred_frames():
    """Runs of blurred frames (finger looks curled) mid-circle shouldn't stop or reset it."""
    frames = circle_frames(clockwise=True, loops=2)
    for start in range(10, len(frames), 12):
        for k in range(start, min(start + 6, len(frames))):
            frames[k] = blurred(frames[k])
    rec_ev = run(circling(), frames)
    assert rec_ev.count(EventType.VOLUME_UP) >= 16
    assert EventType.VOLUME_DOWN not in rec_ev


def test_at_most_one_step_per_frame():
    rec = circling()
    for i, lm in enumerate(circle_frames(clockwise=True, loops=2, seconds_per_loop=0.5)):
        assert len(rec.update(lm, i / FPS)) <= 1


def test_two_fingers_side_on_ignored_like_the_fist():
    v = make_hand({"i", "m"})
    for hand in ("Right", "Left"):
        for shape in (edge_on(v), edge_on(mirror_x(v))):
            assert run_handed([shape] * FPS * 2, hand) == []


# --- two fingers together ----------------------------------------------------------

def make_two_together(middle_bent=False, ox=0.8, oy=0.7):
    """Index + middle up and pressed together (not a V)."""
    hand = make_hand({"i", "m"}, ox, oy)
    hand[7], hand[8] = (ox - 0.045, oy - 0.32), (ox - 0.04, oy - 0.37)
    if middle_bent:  # tracker often reads the pressed-together middle finger as slightly bent
        hand[11], hand[12] = (ox - 0.03, oy - 0.29), (ox - 0.035, oy - 0.33)
    else:
        hand[11], hand[12] = (ox - 0.03, oy - 0.32), (ox - 0.035, oy - 0.37)
    return hand


def test_two_fingers_together_is_play_pause_pose():
    assert classify_pose(make_two_together()) == Pose.PEACE
    assert classify_pose(make_two_together(middle_bent=True)) == Pose.PEACE


def test_two_fingers_together_play_pause():
    assert run(GestureRecognizer(MUTE_ON), [make_two_together(middle_bent=True)] * FPS) == [EventType.PLAY_PAUSE]
    assert run_handed([make_two_together()] * FPS, "Right") == [EventType.PLAY_PAUSE]


def make_v(ox=0.8, oy=0.7):
    """Index + middle up and spread apart in a V."""
    hand = make_hand({"i", "m"}, ox, oy)
    hand[7], hand[8] = (ox - 0.09, oy - 0.32), (ox - 0.11, oy - 0.37)
    hand[11], hand[12] = (ox + 0.01, oy - 0.32), (ox + 0.03, oy - 0.37)
    return hand


def test_v_does_nothing():
    # the user only wants the two fingers held together to play / pause
    assert classify_pose(make_v()) != Pose.PEACE
    assert run(GestureRecognizer(MUTE_ON), [make_v()] * (2 * FPS)) == []


def test_pointing_not_mistaken_for_two_fingers():
    assert classify_pose(make_hand({"i"})) == Pose.POINT
    assert classify_pose(make_bent_point()) == Pose.POINT


def test_scratching_face_never_flicks():
    """Fast sideways rubbing entirely over the face is not a track skip."""
    base = make_hand({"i", "m", "r", "p"}, ox=0.8)
    frames = [shift(base, 0.35 * (1 if (k // 6) % 2 else -1) * ((k % 6) / 6), 0) for k in range(FPS * 3)]
    assert run_on_face(frames, rec=GestureRecognizer(FACE_GUARD)) == []


def test_hand_taken_away_from_the_face_is_not_a_flick():
    # 2026-11-30: sweeping the hand off the face after coughing into it skipped the
    # track. A movement that starts with the hand touching the face doesn't count.
    base = make_hand({"i", "m", "r", "p"}, ox=0.8)
    flick = [shift(base, 0.12 * k, 0) for k in range(8)]
    rec = GestureRecognizer(FACE_GUARD)
    events = []
    for i, lm in enumerate([base] * 5 + flick):
        events += rec.update(lm, i / FPS, "Right", on_face=i < 9)  # leaves the face partway
    assert events == []


def test_flick_started_in_front_of_the_face_counts():
    # held up in front of the face is not touching it (see touching_head), so it works
    base = make_hand({"i", "m", "r", "p"}, ox=0.8)
    flick = [shift(base, 0.12 * k, 0) for k in range(8)]
    rec = GestureRecognizer(MUTE_ON)
    events = []
    for i, lm in enumerate([base] * 5 + flick):
        events += rec.update(lm, i / FPS, "Right", on_face=False)
    assert events == [EventType.NEXT_TRACK]


# --- holds must be still (itching shouldn't pause/mute) ---------------------------

def test_itching_two_fingers_does_not_play_pause():
    base = make_two_together()
    frames = [shift(base, 0.07 * ((k // 2) % 2), -0.06 * ((k // 2) % 2)) for k in range(FPS * 3)]
    assert run(GestureRecognizer(MUTE_ON), frames) == []


def test_itching_fist_does_not_mute():
    base = make_hand(set())
    frames = [shift(base, 0.07 * ((k // 2) % 2), 0) for k in range(FPS * 3)]
    assert run(GestureRecognizer(MUTE_ON), frames) == []


def test_steady_hold_with_tiny_tremor_still_triggers():
    rng = random.Random(5)
    base = make_two_together()
    frames = [shift(base, rng.gauss(0, 0.004), rng.gauss(0, 0.004)) for _ in range(FPS)]
    assert run(GestureRecognizer(MUTE_ON), frames) == [EventType.PLAY_PAUSE]


# --- lowering the hand shouldn't change the volume -------------------------------

def arc_frames(start_hand, cx, cy, r, a0, a1, n):
    """Move the hand along an arc of a big circle (e.g. the arm swinging down)."""
    out = []
    for k in range(n):
        a = a0 + (a1 - a0) * k / (n - 1)
        out.append(shift(start_hand, cx + r * math.cos(a), cy + r * math.sin(a)))
    return out


def test_dropping_hand_after_circling_does_not_lower_volume():
    circle = circle_frames(clockwise=True, loops=1)
    # swing down and away, curving the other way (counter-clockwise on screen)
    # hand swings DOWN while curving counter-clockwise (against the circling)
    drop = arc_frames(make_hand({"i"}), 0.08 + 0.3, 0.0, 0.3, math.pi, math.pi - math.radians(80), 14)
    ev = run(circling(), circle + drop)
    assert EventType.VOLUME_DOWN not in ev
    assert ev.count(EventType.VOLUME_UP) >= 8


def test_single_curve_without_a_circle_does_nothing():
    swing = arc_frames(make_hand({"i"}), 0.0, -0.35, 0.35, math.radians(20), math.radians(100), 15)
    assert run(circling(), swing) == []
    swing = arc_frames(make_hand({"i"}), 0.0, -0.35, 0.35, math.radians(100), math.radians(20), 15)
    assert run(circling(), swing) == []


def test_deliberate_reversal_still_works():
    up = circle_frames(clockwise=True, loops=1)
    down = circle_frames(clockwise=False, loops=1.5)
    ev = run(circling(), up + down)
    assert ev.count(EventType.VOLUME_DOWN) >= 6



# --- pinch slider -------------------------------------------------------------------

def make_pinch(ox=0.8, oy=0.7):
    """Thumb tip pressed against the index and middle fingertips, out in front of the palm."""
    hand = make_hand(set(), ox, oy)
    # (index reaching out to the thumb, about 0.7 hand sizes from its knuckle as in real pinches)
    hand[6] = (ox - 0.07, oy - 0.37)                                        # index bent over at the tip
    hand[7], hand[8] = (ox - 0.045, oy - 0.33), (ox - 0.03, oy - 0.33)     # index reaching to thumb
    hand[11], hand[12] = (ox - 0.02, oy - 0.33), (ox - 0.015, oy - 0.33)  # middle reaching to thumb
    hand[3], hand[4] = (ox - 0.06, oy - 0.26), (ox - 0.035, oy - 0.325)   # thumb tip meets them
    return hand


def test_pinch_pose():
    assert classify_pose(make_pinch()) == Pose.PINCH


def test_fist_with_thumb_over_fingers_is_not_pinch():
    fist = make_hand(set())
    fist[4] = (fist[8][0] + 0.01, fist[8][1])  # thumb tip right next to the tucked fingertips
    assert classify_pose(fist) == Pose.FIST


def test_pinch_move_up_raises_volume():
    base = make_pinch()
    frames = [base] * 5 + [shift(base, 0, -0.2 * k / 20) for k in range(21)] + [shift(base, 0, -0.2)] * 10
    ev = run(GestureRecognizer(MUTE_ON), frames)
    assert 8 <= ev.count(EventType.VOLUME_UP) <= 10 and EventType.VOLUME_DOWN not in ev


def test_pinch_move_down_lowers_volume():
    base = make_pinch()
    frames = [base] * 5 + [shift(base, 0, 0.2 * k / 20) for k in range(21)] + [shift(base, 0, 0.2)] * 10
    ev = run(GestureRecognizer(MUTE_ON), frames)
    assert 8 <= ev.count(EventType.VOLUME_DOWN) <= 10 and EventType.VOLUME_UP not in ev


def test_pinch_held_still_with_tremor_does_nothing():
    rng = random.Random(2)
    base = make_pinch()
    assert run(GestureRecognizer(MUTE_ON), [shift(base, rng.gauss(0, 0.003), rng.gauss(0, 0.003)) for _ in range(FPS * 3)]) == []


def test_release_pinch_then_drop_hand_does_nothing():
    base = make_pinch()
    released = make_relaxed()
    frames = [base] * 10 + [shift(released, 0, 0.3 * k / 15) for k in range(16)]
    assert run(GestureRecognizer(MUTE_ON), frames) == []


def test_pinch_on_face_ignored():
    base = make_pinch()
    frames = [base] * 5 + [shift(base, 0, -0.2 * k / 20) for k in range(21)]
    assert run_on_face(frames) == []


# --- no burst when a circle starts ---------------------------------------------------

def test_steps_are_evenly_spaced_from_the_start():
    """At one loop per second a 30-degree step comes every ~2.5 frames. The first
    steps must not arrive as a burst on back-to-back frames."""
    rec = circling()
    step_frames = [i for i, lm in enumerate(circle_frames(clockwise=True, loops=1.5, seconds_per_loop=1.0))
                   if rec.update(lm, i / FPS)]
    assert len(step_frames) >= 10
    gaps = [b - a for a, b in zip(step_frames, step_frames[1:])]
    assert min(gaps[:4]) >= 2, f"burst at start: steps on frames {step_frames[:6]}"


# --- dial: wide claw hand twisted like a knob ------------------------------------------

def rotate_about_wrist(hand, deg):
    """Rotate a hand around its wrist; + = clockwise on screen (y points down)."""
    a = math.radians(deg)
    wx, wy = hand[0]
    out = []
    for x, y in hand:
        dx, dy = x - wx, y - wy
        out.append((wx + dx * math.cos(a) - dy * math.sin(a), wy + dx * math.sin(a) + dy * math.cos(a)))
    return out


def make_claw(roll=0.0, spread=0.16, ox=0.8, oy=0.7):
    """Open hand with fingertips fanned out wide (the dial grip)."""
    hand = make_hand({"i", "m", "r", "p"}, ox, oy)
    for (base, sx) in ((5, -spread), (9, -spread / 3), (13, spread / 3), (17, spread)):
        hand[base + 2] = (ox + sx * 0.7, oy - 0.32)
        hand[base + 3] = (ox + sx, oy - 0.37)
    return rotate_about_wrist(hand, roll)


def twist(frm, to, frames, **kw):
    return [make_claw(frm + (to - frm) * k / (frames - 1), **kw) for k in range(frames)]


def test_claw_is_open_hand_with_wide_spread():
    from handvolume.gestures import finger_spread
    assert classify_pose(make_claw()) == Pose.PALM
    assert finger_spread(make_claw()) >= 2.0
    assert finger_spread(make_hand({"i", "m", "r", "p"})) < 1.6


def test_dial_clockwise_turns_volume_up():
    ev = run(clawdial(), twist(0, 0, 10) + twist(0, 60, 12) + twist(60, 60, 15))
    assert 10 <= ev.count(EventType.VOLUME_UP) <= 14 and EventType.VOLUME_DOWN not in ev  # 4% per dial step


def test_dial_counter_clockwise_turns_volume_down():
    ev = run(clawdial(), twist(0, 0, 10) + twist(0, -60, 12) + twist(-60, -60, 15))
    assert 10 <= ev.count(EventType.VOLUME_DOWN) <= 14 and EventType.VOLUME_UP not in ev


def test_dial_ratchet_turning_back_does_nothing():
    """Twist right, come back to upright, twist right again: two lots of 'up', no 'down'."""
    frames = twist(0, 0, 10) + twist(0, 50, 10) + twist(50, 0, 15) + twist(0, 0, 10) + twist(0, 50, 10) + twist(50, 50, 10)
    ev = run(clawdial(), frames)
    assert EventType.VOLUME_DOWN not in ev
    assert ev.count(EventType.VOLUME_UP) >= 8


def test_dial_slow_settling_drift_does_nothing():
    """Hand drifting ~20 degrees just after gripping (settling in, as recorded) isn't a twist."""
    assert run(clawdial(), twist(0, -20, FPS // 2) + twist(-20, -20, 15)) == []


def test_dial_slow_deliberate_turn_counts():
    """After settling, even a slow turn (~30 deg/s) should change the volume."""
    ev = run(clawdial(), twist(0, 0, FPS) + twist(0, 60, 2 * FPS))
    assert ev.count(EventType.VOLUME_UP) >= 5 and EventType.VOLUME_DOWN not in ev


def test_dial_grip_slipping_mid_twist_does_not_reverse():
    """Twisted far left the fingers can look less spread and the grip slips for a moment.
    Turning back to upright afterwards must not count as an 'up' twist."""
    frames = (twist(0, 0, FPS) + twist(0, -60, 10)
              + [make_claw(-60, spread=0.07)] * 5          # spread dips below the cutoff
              + twist(-60, -60, 5) + twist(-60, 0, 12) + twist(0, 0, 10))
    ev = run(clawdial(), frames)
    assert EventType.VOLUME_UP not in ev
    assert ev.count(EventType.VOLUME_DOWN) >= 5


def test_flat_open_hand_tilting_does_not_change_volume():
    """The usher hand (fingers together-ish) tilting must not act as a dial."""
    flat = make_hand({"i", "m", "r", "p"})
    frames = [rotate_about_wrist(flat, 60 * k / 11) for k in range(12)] + [rotate_about_wrist(flat, 60)] * 10
    ev = run(GestureRecognizer(MUTE_ON), frames)
    assert EventType.VOLUME_UP not in ev and EventType.VOLUME_DOWN not in ev


def test_dial_paused_while_hand_moves_fast():
    """Claw hand swept sideways fast while tilting (flick-like) shouldn't change volume."""
    frames = [shift(make_claw(60 * k / 7), 0.15 * k, 0) for k in range(8)]
    ev = run(clawdial(), twist(0, 0, 10) + frames)
    assert EventType.VOLUME_UP not in ev and EventType.VOLUME_DOWN not in ev


def test_dial_on_face_ignored():
    assert run_on_face(twist(0, 0, 10) + twist(0, 60, 12)) == []


# --- pinch is thumb + index only; long holds on the dial ------------------------------

def make_thumb_index_pinch(ox=0.8, oy=0.7):
    """Thumb tip on the index fingertip; middle/ring/pinky just relaxed or curled."""
    hand = make_hand(set(), ox, oy)
    hand[6] = (ox - 0.075, oy - 0.37)  # index bent over at the tip, reaching to the thumb
    hand[7], hand[8] = (ox - 0.05, oy - 0.33), (ox - 0.035, oy - 0.33)
    hand[3], hand[4] = (ox - 0.07, oy - 0.26), (ox - 0.04, oy - 0.325)
    return hand


def test_thumb_index_pinch_is_pinch():
    assert classify_pose(make_thumb_index_pinch()) == Pose.PINCH


def test_thumb_index_pinch_slides_volume():
    base = make_thumb_index_pinch()
    frames = [base] * 5 + [shift(base, 0, -0.2 * k / 20) for k in range(21)] + [shift(base, 0, -0.2)] * 10
    ev = run(GestureRecognizer(MUTE_ON), frames)
    assert ev.count(EventType.VOLUME_UP) >= 8 and EventType.VOLUME_DOWN not in ev


def test_two_fingers_up_is_never_pinch():
    assert classify_pose(make_two_together()) == Pose.PEACE
    assert classify_pose(make_two_together(middle_bent=True)) == Pose.PEACE
    assert classify_pose(make_hand({"i", "m"})) == Pose.PEACE


def test_dial_long_hold_with_slipped_grip_then_back_to_middle():
    """Twist right, hold there 2.5 s with the grip slipping, then turn back to the
    middle: the return must not lower the volume."""
    frames = (twist(0, 0, FPS) + twist(0, 60, 10)
              + [make_claw(60, spread=0.07)] * int(2.5 * FPS)
              + twist(60, 0, 12) + twist(0, 0, 10))
    ev = run(clawdial(), frames)
    assert EventType.VOLUME_DOWN not in ev
    assert ev.count(EventType.VOLUME_UP) >= 5


# --- dial: zero is straight up; wide middle zone ---------------------------------------

def test_dial_overshooting_middle_on_return_does_nothing():
    """Twist right, swing back past the middle by ~20 degrees: no volume down."""
    frames = twist(0, 0, 10) + twist(0, 60, 12) + twist(60, -20, 12) + twist(-20, -20, 10) + twist(-20, 0, 8)
    ev = run(clawdial(), frames)
    assert EventType.VOLUME_DOWN not in ev and ev.count(EventType.VOLUME_UP) >= 5


def test_dial_gripping_while_tilted_changes_nothing_until_twisted_further():
    ev = run(clawdial(), twist(-45, -45, 20))
    assert ev == []
    ev = run(clawdial(), twist(-45, -45, 10) + twist(-45, -65, 8) + twist(-65, -65, 5))
    assert 4 <= ev.count(EventType.VOLUME_DOWN) <= 8 and EventType.VOLUME_UP not in ev


def test_dial_up_is_straight_up_even_if_resting_hand_leans():
    """Hand resting tilted 15 degrees left, then turned to 45 degrees right of
    straight up: that's 'louder', measured from straight up, not from the rest angle."""
    ev = run(clawdial(), twist(-15, -15, 10) + twist(-15, 45, 15) + twist(45, 45, 8))
    assert ev.count(EventType.VOLUME_UP) == 10 and EventType.VOLUME_DOWN not in ev   # (45-15)//6 dial steps x 2




# --- pinch: fingers must really touch -------------------------------------------------

def pinch_with_gap(gap, ox=0.8, oy=0.7):
    """Thumb-index pinch with the thumb tip `gap` away from the index tip (hand size ~0.2)."""
    hand = make_thumb_index_pinch(ox, oy)
    ix, iy = hand[8]
    hand[4] = (ix - gap, iy)
    return hand


def test_pinch_needs_fingers_really_touching():
    assert classify_pose(pinch_with_gap(0.01)) == Pose.PINCH        # touching (~0.05 hand sizes)
    assert classify_pose(pinch_with_gap(0.05)) != Pose.PINCH        # visible gap (~0.25 hand sizes)


def test_pinch_with_gap_does_not_slide_volume():
    base = pinch_with_gap(0.05)
    frames = [base] * 5 + [shift(base, 0, -0.2 * k / 20) for k in range(21)]
    assert run(GestureRecognizer(MUTE_ON), frames) == []


def test_wobbly_pinch_stays_pinched():
    """Once pinching, a slight opening (0.2 hand sizes) doesn't let go mid-slide."""
    frames = [pinch_with_gap(0.01)] * 5 + [shift(pinch_with_gap(0.01 if k % 3 else 0.04), 0, -0.2 * k / 20) for k in range(21)]
    frames += [shift(pinch_with_gap(0.01), 0, -0.2)] * 10
    ev = run(GestureRecognizer(MUTE_ON), frames)
    assert ev.count(EventType.VOLUME_UP) >= 8 and EventType.VOLUME_DOWN not in ev



# --- finger tilt: straight index finger, tilt right = louder, left = quieter ----------

def finger_at(deg, ox=0.8, oy=0.7):
    """Straight index finger pointing up, whole hand tilted `deg` degrees (+ = right)."""
    return rotate_about_wrist(make_hand({"i"}, ox, oy), deg)


def tilt_run(deg, seconds, rec=None):
    rec = rec or tilting()
    frames = [finger_at(deg)] * int(seconds * FPS)
    return [e for i, f in enumerate(frames) for e in rec.update(f, i / FPS)]


def test_finger_straight_up_does_nothing():
    assert tilt_run(0, 2) == []
    assert tilt_run(10, 2) == []     # inside the middle zone


def test_finger_tilted_right_keeps_turning_volume_up():
    ev = tilt_run(30, 2)
    assert ev.count(EventType.VOLUME_UP) >= 5 and EventType.VOLUME_DOWN not in ev


def test_finger_tilted_left_keeps_turning_volume_down():
    ev = tilt_run(-30, 2)
    assert ev.count(EventType.VOLUME_DOWN) >= 5 and EventType.VOLUME_UP not in ev


def test_further_tilt_is_faster():
    slow = tilt_run(20, 2).count(EventType.VOLUME_UP)
    mid = tilt_run(32, 2).count(EventType.VOLUME_UP)
    fast = tilt_run(55, 2).count(EventType.VOLUME_UP)
    assert slow < mid < fast
    assert fast >= 15          # ~10 steps/s at full tilt, after the 0.3 s start delay


def test_bent_finger_tilted_does_nothing():
    frames = [rotate_about_wrist(make_bent_point(), 40)] * (2 * FPS)
    assert run(tilting(), frames) == []


def test_quick_point_while_moving_hand_does_nothing():
    """Finger only up for 0.2 s (e.g. on the way somewhere): shorter than the start delay."""
    frames = [finger_at(40)] * 6 + [make_relaxed()] * 10
    assert run(tilting(), frames) == []


def test_open_hand_or_claw_tilted_does_nothing():
    assert run(tilting(), [rotate_about_wrist(make_hand({"i", "m", "r", "p"}), 40)] * (2 * FPS)) == []
    assert run(tilting(), [make_claw(40)] * (2 * FPS)) == []


def test_back_to_straight_up_stops():
    rec = tilting()
    frames = [finger_at(40)] * FPS + [finger_at(0)] * (2 * FPS)
    ev = [(i, e) for i, f in enumerate(frames) for e in rec.update(f, i / FPS)]
    assert ev and all(i < FPS + 2 for i, _ in ev)


def test_finger_tilt_on_face_ignored():
    assert run_on_face([finger_at(40)] * (2 * FPS), rec=tilting()) == []


def test_only_pinch_changes_volume_by_default():
    assert run(GestureRecognizer(MUTE_ON), circle_frames(clockwise=True, loops=2)) == []      # circling off
    assert run(GestureRecognizer(MUTE_ON), [finger_at(40)] * (2 * FPS)) == []                 # tilt off
    assert run(GestureRecognizer(MUTE_ON), twist(0, 0, 10) + twist(0, 60, 12)) == []          # claw dial off
    base = make_thumb_index_pinch()
    ev = run(GestureRecognizer(MUTE_ON), [base] * 5 + [shift(base, 0, -0.2 * k / 20) for k in range(21)] + [shift(base, 0, -0.2)] * 10)
    assert ev.count(EventType.VOLUME_UP) >= 8                                          # pinch on




# --- wrist flick: open hand turned quickly at the wrist ---------------------------------

def open_hand_at(deg):
    return rotate_about_wrist(make_hand({"i", "m", "r", "p"}), deg)


def test_quick_clockwise_wrist_flick_is_next():
    frames = [open_hand_at(-30)] * 15 + [open_hand_at(-30 + 20 * k) for k in range(1, 4)] + [open_hand_at(30)] * 8
    assert run(GestureRecognizer(OLD_FLICKS), frames) == [EventType.NEXT_TRACK]
    assert run(GestureRecognizer(), frames) == []  # switched off


def test_quick_counter_clockwise_wrist_flick_is_previous():
    frames = [open_hand_at(10)] * 15 + [open_hand_at(10 - 25 * k) for k in range(1, 4)] + [open_hand_at(-65)] * 8
    assert run(GestureRecognizer(OLD_FLICKS), frames) == [EventType.PREV_TRACK]


def test_medium_speed_turn_is_not_a_flick():
    # 60 deg in 0.2 s (300 deg/s): a twist, not a flick (the user's flicks are 555+ deg/s)
    frames = [open_hand_at(-30)] * 15 + [open_hand_at(-30 + 10 * k) for k in range(1, 7)] + [open_hand_at(30)] * 8
    assert run(GestureRecognizer(MUTE_ON), frames) == []


def test_slow_wrist_turn_is_not_a_flick():
    frames = [open_hand_at(-30 + 60 * k / 14) for k in range(15)] + [open_hand_at(30)] * 8   # 60 deg in 0.5 s
    assert run(GestureRecognizer(MUTE_ON), frames) == []


def test_one_flick_skips_only_once():
    """A flick that both turns and moves sideways must not skip twice."""
    frames = [open_hand_at(-30)] * 8 + [shift(open_hand_at(-30 + 20 * k), 0.12 * k, 0) for k in range(1, 6)] + [shift(open_hand_at(70), 0.6, 0)] * 10
    assert run(GestureRecognizer(MUTE_ON), frames) == [EventType.NEXT_TRACK]


def test_wrist_flick_over_face_ignored():
    frames = [open_hand_at(-30)] * 15 + [open_hand_at(-30 + 20 * k) for k in range(1, 4)] + [open_hand_at(30)] * 8
    assert run_on_face(frames, rec=GestureRecognizer(FACE_GUARD)) == []


def test_fist_mute_is_switched_off_by_default():
    assert run(GestureRecognizer(), [make_hand(set())] * (FPS * 3)) == []
    assert run(GestureRecognizer(), [make_hand({"i", "m"})] * (FPS * 2)) == [EventType.PLAY_PAUSE]


def test_flicking_back_in_needs_a_harder_flick_right_after_a_skip():
    # right hand: out to the right is next, back in to the left is previous. Swinging the
    # hand back to the chin straight after a next is as fast as a flick back, so for a
    # moment after one, going back needs a much harder flick. Left hand mirrored.
    base = make_hand({"i", "m", "r", "p"}, ox=0.8)
    move = lambda v, start=base: [start] * 5 + [shift(start, v * k, 0) for k in range(10)]
    assert run_handed(move(0.06), "Right") == [EventType.NEXT_TRACK]
    assert run_handed(move(-0.06), "Right") == [EventType.PREV_TRACK]   # no skip before it
    out = move(0.06)
    swing = [out[-1]] * 10 + move(-0.06, out[-1])  # after the cooldown, within the swing-back time
    assert run_handed(out + swing, "Right") == [EventType.NEXT_TRACK]   # swing back: nothing
    hard = [out[-1]] * 10 + move(-0.12, out[-1])  # (after the cooldown between skips)
    assert run_handed(out + hard, "Right") == [EventType.NEXT_TRACK, EventType.PREV_TRACK]
    left = lambda frames: [mirror_x(f) for f in frames]
    assert run_handed(left(move(-0.06)), "Left") == [EventType.PREV_TRACK]
    assert run_handed(left(move(-0.06)) + left(move(0.06, move(-0.06)[-1])), "Left") == [EventType.PREV_TRACK]


def test_pinch_started_off_the_face_keeps_working_on_it():
    # 2026-12-08: the face only blocks a gesture that started on it
    base = make_pinch()
    frames = [base] * 5 + [shift(base, 0, -0.2 * k / 20) for k in range(21)]
    rec, events = GestureRecognizer(MUTE_ON), []
    for i, lm in enumerate(frames):
        events += rec.update(lm, i / FPS, "Right", on_face=i >= 15)  # moved onto the face partway
    assert events == run(GestureRecognizer(MUTE_ON), frames)  # same as off the face


def test_two_fingers_started_on_the_face_stay_ignored_there():
    assert run_on_face([make_two_together()] * FPS * 2) == []


def test_flick_onto_the_face_still_skips():
    base = make_hand({"i", "m", "r", "p"}, ox=0.3)
    right = [shift(base, 0.9 * k / 8, 0) for k in range(9)]
    rec, events = GestureRecognizer(), []
    for i, lm in enumerate([base] * 5 + right):
        events += rec.update(lm, i / FPS, "Right", on_face=2 if i >= 8 else 0)  # lands covering the face
    assert events == [EventType.NEXT_TRACK]


def _vanish_back(land_dx):
    """Right hand moving fast left (inward), blurring away, back 0.17 s later land_dx over
    (2026-12-10 clip): judged from where the move started to where the hand lands."""
    base = make_hand({"i", "m", "r", "p"}, ox=1.3)
    # speeding up, only 0.6 hand sizes seen before it blurs away (like the real clip)
    frames = [base] * 10 + [shift(base, -d, 0) for d in (0.005, 0.015, 0.035, 0.07, 0.12)] + [None] * 4
    frames += [shift(base, -0.12 + land_dx, 0)] * 5
    rec, events = GestureRecognizer(), []
    for i, lm in enumerate(frames):
        events += rec.update(lm, i / FPS, "Right")
    return events


def test_back_flick_that_blurs_away_counts_when_the_hand_lands_further_over():
    assert _vanish_back(-0.4) == [EventType.PREV_TRACK]
    assert _vanish_back(0.0) == []  # just blurred in place
