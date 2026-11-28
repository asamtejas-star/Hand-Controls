from handvolume.tracker import HandObservation, choose_hand


def hand_at(x, y, label="Right"):
    pts = [(x, y)] * 21
    return HandObservation(pixels=[(0, 0)] * 21, points=pts, handedness=label, score=0.9)


def test_prefers_hand_off_face():
    on, off = hand_at(0.8, 0.4), hand_at(1.4, 0.6, "Left")
    chosen, on_face, _ = choose_hand([on, off], [True, False], None)
    assert chosen is off and on_face is False


def test_switching_to_other_hand_when_followed_hand_touches_face():
    a, b = hand_at(0.8, 0.4), hand_at(1.4, 0.6, "Left")
    chosen, _, switched = choose_hand([a, b], [False, False], (0.82, 0.41))
    assert chosen is a and not switched          # keeps following hand a
    chosen, _, switched = choose_hand([a, b], [True, False], (0.82, 0.41))
    assert chosen is b and switched              # a went onto the face -> b, reset gestures


def test_only_hand_on_face_is_still_used():
    a = hand_at(0.8, 0.4)
    chosen, on_face, switched = choose_hand([a], [True], (0.8, 0.4))
    assert chosen is a and on_face and not switched


def test_followed_hand_gone_far_away_other_counts_as_switch():
    b = hand_at(1.5, 0.6, "Left")
    _, _, switched = choose_hand([b], [False], (0.6, 0.4))
    assert switched


def test_fast_flick_with_dropped_frame_is_not_a_switch():
    a = hand_at(0.77, 0.72)  # moved ~0.32 since last seen (as in the recorded flick)
    _, _, switched = choose_hand([a], [False], (1.08, 0.65))
    assert not switched


def test_no_hands():
    assert choose_hand([], [], (0.5, 0.5)) == (None, False, False)


from handvolume.tracker import head_overlap

FACE = (330, 162, 180, 180)  # x, y, w, h in pixels, as seen in the recorded video


def test_side_of_head_above_ear_counts_as_head():
    fingers_at_temple = [(560 + k, 110 + k) for k in range(21)]  # right of face, above its top
    assert head_overlap(FACE, fingers_at_temple) == 1.0


def test_hand_up_beside_the_chin_is_not_head():
    # from the user's screenshot (2026-11-27): fingertips just past the side of the
    # face at chin height, palm and wrist further out and down; it was greyed out
    hand = [(545 + 10 * k, 320 + 8 * k) for k in range(21)]
    assert head_overlap(FACE, hand) < 0.2


def test_hand_on_cheek_and_chin_is_head():
    hand = [(400 + 4 * k, 280 + 3 * k) for k in range(21)]
    assert head_overlap(FACE, hand) == 1.0


def test_hand_well_off_to_the_side_is_not_head():
    hand = [(800 + k, 300 + k) for k in range(21)]
    assert head_overlap(FACE, hand) == 0.0


from handvolume.tracker import touching_head

FACE_W = 175  # normal face width in pixels in the recorded video


def test_hand_in_front_of_face_is_not_touching():
    # recorded: hand held up in front of the face measured 0.78-1.06 face widths
    for ratio in (0.78, 0.83, 0.9, 1.06):
        assert not touching_head(overlap=0.9, hand_px=ratio * FACE_W, face_w=FACE_W)


def test_hand_at_face_distance_is_touching():
    for ratio in (0.55, 0.65, 0.72):
        assert touching_head(overlap=0.9, hand_px=ratio * FACE_W, face_w=FACE_W)


def test_small_hand_away_from_head_is_not_touching():
    assert not touching_head(overlap=0.1, hand_px=0.6 * FACE_W, face_w=FACE_W)
