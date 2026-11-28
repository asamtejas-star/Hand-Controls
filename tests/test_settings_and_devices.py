from handvolume import settings
from handvolume.volume import VolumeBackend


def test_settings_round_trip(tmp_path, monkeypatch):
    monkeypatch.setenv("APPDATA", str(tmp_path))
    assert settings.load() == {}
    settings.save({"volume_device": "{0.0.0.00000000}.{abc}"})
    settings.save({"other": 1})
    assert settings.load() == {"volume_device": "{0.0.0.00000000}.{abc}", "other": 1}
    settings.save({"volume_device": None})
    assert settings.load()["volume_device"] is None


def test_unreadable_settings_file_is_ignored(tmp_path, monkeypatch):
    monkeypatch.setenv("APPDATA", str(tmp_path))
    (tmp_path / "Hand Volume").mkdir()
    (tmp_path / "Hand Volume" / "settings.json").write_text("{not json")
    assert settings.load() == {}


def test_dummy_backend_remembers_chosen_device():
    v = VolumeBackend()
    assert v.device_id is None and v.list_devices() == []
    v.set_device("x")
    assert v.device_id == "x"
