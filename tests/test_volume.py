from handvolume.volume import VolumeBackend


def walk(start, delta, n):
    v = VolumeBackend()
    v.set(start)
    return [round(v.step(delta) * 100) for _ in range(n)]


def test_two_percent_steps_stay_even():
    assert walk(0.02, 0.02, 4) == [4, 6, 8, 10]
    assert walk(0.10, -0.02, 4) == [8, 6, 4, 2]


def test_odd_start_snaps_to_even():
    assert walk(0.05, 0.02, 3) == [6, 8, 10]
    assert walk(0.05, -0.02, 2) == [4, 2]


def test_float_drift_does_not_skip():
    v = VolumeBackend()
    v.set(0.0399999)  # what Windows may hand back for "4%"
    assert round(v.step(0.02) * 100) == 6
    v.set(0.0600001)
    assert round(v.step(-0.02) * 100) == 4


def test_clamps():
    assert walk(0.99, 0.02, 2) == [100, 100]
    assert walk(0.01, -0.02, 2) == [0, 0]
