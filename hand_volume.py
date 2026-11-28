"""Entry point for the packaged executable (PyInstaller)."""
import sys
import traceback

from handvolume.app import main


def _popup(message: str) -> None:
    if sys.platform == "win32":
        import ctypes
        ctypes.windll.user32.MessageBoxW(None, message, "Hand Volume", 0x10)
    else:
        print(message, file=sys.stderr)


if __name__ == "__main__":
    try:
        code = main()
    except Exception as exc:
        if sys.stderr:
            traceback.print_exc()
        _popup(f"Hand Volume stopped:\n\n{exc}")
        code = 1
    sys.exit(code)
