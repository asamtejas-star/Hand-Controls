"""Small settings file that survives restarts and reinstalls:
%APPDATA%\\Hand Volume\\settings.json"""
from __future__ import annotations

import json
import os
from pathlib import Path


def _path() -> Path:
    base = os.environ.get("APPDATA") or str(Path.home())
    return Path(base) / "Hand Volume" / "settings.json"


def load() -> dict:
    try:
        return json.loads(_path().read_text(encoding="utf-8"))
    except Exception:
        return {}


def save(values: dict) -> None:
    try:
        p = _path()
        p.parent.mkdir(parents=True, exist_ok=True)
        data = load()
        data.update(values)
        p.write_text(json.dumps(data, indent=2), encoding="utf-8")
    except Exception as exc:  # never let a settings problem stop the app
        print(f"[settings] couldn't save: {exc}")
