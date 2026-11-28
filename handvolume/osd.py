"""On-screen popup at the bottom of the screen, like Windows' own volume flyout.

A borderless, always-on-top, click-through window that never takes focus.
It is drawn with Pillow and shown with per-pixel alpha (UpdateLayeredWindow),
on its own thread, so it works whether the preview window is open or hidden
in the tray. On non-Windows systems every call does nothing.
"""
from __future__ import annotations

import sys
import threading
import time
from typing import Optional

import numpy as np
from PIL import Image, ImageDraw, ImageFont

SHOW_SECONDS = 1.6
FADE_SECONDS = 0.25

# Segoe Fluent Icons / MDL2 glyphs
G_VOL0, G_VOL1, G_VOL2, G_VOL3 = "\uE992", "\uE993", "\uE994", "\uE995"
G_MUTE = "\uE74F"
G_PLAY_PAUSE = "\uE768"
G_NEXT = "\uE893"
G_PREV = "\uE892"


def _font(names, size):
    for name in names:
        try:
            return ImageFont.truetype(f"C:/Windows/Fonts/{name}", size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def _light_theme() -> bool:
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER,
                            r"Software\Microsoft\Windows\CurrentVersion\Themes\Personalize") as k:
            return winreg.QueryValueEx(k, "SystemUsesLightTheme")[0] == 1
    except OSError:
        return False


class OSD:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._pending: Optional[tuple] = None
        self._running = sys.platform == "win32"
        if self._running:
            threading.Thread(target=self._run, daemon=True, name="osd").start()

    # ----------------------------------------------------------- public API
    def volume(self, level: float, muted: bool) -> None:
        if muted:
            self._post(G_MUTE, None, "Muted")
        else:
            glyph = G_VOL0 if level <= 0 else G_VOL1 if level < 0.34 else G_VOL2 if level < 0.67 else G_VOL3
            self._post(glyph, level, f"{round(level * 100)}")

    def message(self, glyph: str, text: str) -> None:
        self._post(glyph, None, text)

    def close(self) -> None:
        self._running = False

    def _post(self, glyph, level, text) -> None:
        if self._running:
            with self._lock:
                self._pending = (glyph, level, text)

    # ------------------------------------------------------------- drawing
    def _render(self, glyph, level, text, scale: float) -> Image.Image:
        s = lambda v: int(round(v * scale))
        light = _light_theme()
        bg = (249, 249, 249, 245) if light else (32, 32, 32, 245)
        bg = bg[:3] + (255,)  # solid card
        # Pillow replaces pixels rather than blending them, so a see-through colour
        # would punch a see-through hole in the card: mix these onto the card colour.
        over = lambda c: tuple(round(c[i] * c[3] / 255 + bg[i] * (1 - c[3] / 255)) for i in range(3)) + (255,)
        border = over((0, 0, 0, 25) if light else (255, 255, 255, 22))
        fg = (26, 26, 26, 255) if light else (255, 255, 255, 255)
        track = over((0, 0, 0, 70) if light else (255, 255, 255, 60))
        accent = (0, 95, 184, 255) if light else (76, 194, 255, 255)

        icons = _font(["SegoeIcons.ttf", "segmdl2.ttf"], s(18))
        f_text = _font(["segoeui.ttf"], s(14))
        f_num = _font(["seguisb.ttf", "segoeuib.ttf", "segoeui.ttf"], s(14))

        h = s(48)
        pad = s(18)
        if level is not None:
            w = s(260)
        else:
            tw = f_text.getbbox(text)[2]
            w = pad + s(20) + s(14) + tw + pad + s(4)
        sh = s(16)  # room for the soft shadow
        img = Image.new("RGBA", (w + 2 * sh, h + 2 * sh), (0, 0, 0, 0))

        # soft shadow
        shadow = Image.new("RGBA", img.size, (0, 0, 0, 0))
        ImageDraw.Draw(shadow).rounded_rectangle((sh, sh + s(3), sh + w, sh + h + s(3)),
                                                 radius=s(8), fill=(0, 0, 0, 90))
        from PIL import ImageFilter
        img = Image.alpha_composite(img, shadow.filter(ImageFilter.GaussianBlur(s(8))))

        d = ImageDraw.Draw(img)
        x0, y0 = sh, sh
        d.rounded_rectangle((x0, y0, x0 + w, y0 + h), radius=s(8), fill=bg, outline=border, width=1)
        cy = y0 + h // 2
        d.text((x0 + pad + s(10), cy), glyph, font=icons, fill=fg, anchor="mm")
        if level is not None:
            bx0 = x0 + pad + s(20) + s(16)
            bx1 = x0 + w - pad - s(32)
            th = s(4)
            d.rounded_rectangle((bx0, cy - th // 2, bx1, cy + th // 2), radius=th // 2, fill=track)
            fx = bx0 + int((bx1 - bx0) * max(0.0, min(1.0, level)))
            if fx > bx0:
                d.rounded_rectangle((bx0, cy - th // 2, fx, cy + th // 2), radius=th // 2, fill=accent)
            r = s(9)  # thumb, like the Windows slider
            d.ellipse((fx - r, cy - r, fx + r, cy + r), fill=bg, outline=border)
            d.ellipse((fx - s(5), cy - s(5), fx + s(5), cy + s(5)), fill=accent)
            d.text((x0 + w - pad, cy), text, font=f_num, fill=fg, anchor="rm")
        else:
            d.text((x0 + pad + s(20) + s(14), cy), text, font=f_text, fill=fg, anchor="lm")
        return img

    # ------------------------------------------------------- window thread
    def _run(self) -> None:
        try:
            self._loop()
        except Exception:
            self._running = False

    def _loop(self) -> None:
        import ctypes
        from ctypes import wintypes as wt

        user32, gdi32, k32 = ctypes.windll.user32, ctypes.windll.gdi32, ctypes.windll.kernel32
        LRESULT = ctypes.c_ssize_t
        WNDPROC = ctypes.WINFUNCTYPE(LRESULT, wt.HWND, wt.UINT, wt.WPARAM, wt.LPARAM)
        user32.DefWindowProcW.argtypes = [wt.HWND, wt.UINT, wt.WPARAM, wt.LPARAM]
        user32.DefWindowProcW.restype = LRESULT
        user32.CreateWindowExW.restype = wt.HWND
        user32.CreateWindowExW.argtypes = [wt.DWORD, wt.LPCWSTR, wt.LPCWSTR, wt.DWORD, ctypes.c_int,
                                           ctypes.c_int, ctypes.c_int, ctypes.c_int, wt.HWND,
                                           wt.HMENU, wt.HINSTANCE, wt.LPVOID]
        user32.GetDC.restype = wt.HDC
        gdi32.CreateCompatibleDC.restype = wt.HDC
        gdi32.CreateDIBSection.restype = wt.HBITMAP
        gdi32.SelectObject.restype = wt.HGDIOBJ
        gdi32.SelectObject.argtypes = [wt.HDC, wt.HGDIOBJ]
        gdi32.DeleteObject.argtypes = [wt.HGDIOBJ]
        gdi32.CreateCompatibleDC.argtypes = [wt.HDC]
        gdi32.CreateDIBSection.argtypes = [wt.HDC, ctypes.c_void_p, wt.UINT,
                                           ctypes.POINTER(ctypes.c_void_p), wt.HANDLE, wt.DWORD]
        user32.UpdateLayeredWindow.argtypes = [wt.HWND, wt.HDC, ctypes.c_void_p, ctypes.c_void_p,
                                               wt.HDC, ctypes.c_void_p, wt.COLORREF,
                                               ctypes.c_void_p, wt.DWORD]
        user32.ShowWindow.argtypes = [wt.HWND, ctypes.c_int]
        user32.SetWindowPos.argtypes = [wt.HWND, wt.HWND, ctypes.c_int, ctypes.c_int,
                                        ctypes.c_int, ctypes.c_int, wt.UINT]
        user32.GetDpiForWindow.argtypes = [wt.HWND]
        user32.DestroyWindow.argtypes = [wt.HWND]
        k32.GetModuleHandleW.restype = wt.HMODULE

        # this thread's windows are DPI aware: sharp text at any display scaling
        try:
            user32.SetThreadDpiAwarenessContext(ctypes.c_void_p(-4))  # per-monitor v2
        except Exception:
            pass

        class WNDCLASSW(ctypes.Structure):
            _fields_ = [("style", wt.UINT), ("lpfnWndProc", WNDPROC), ("cbClsExtra", ctypes.c_int),
                        ("cbWndExtra", ctypes.c_int), ("hInstance", wt.HINSTANCE), ("hIcon", wt.HICON),
                        ("hCursor", wt.HANDLE), ("hbrBackground", wt.HBRUSH),
                        ("lpszMenuName", wt.LPCWSTR), ("lpszClassName", wt.LPCWSTR)]

        class BLENDFUNCTION(ctypes.Structure):
            _fields_ = [("BlendOp", ctypes.c_ubyte), ("BlendFlags", ctypes.c_ubyte),
                        ("SourceConstantAlpha", ctypes.c_ubyte), ("AlphaFormat", ctypes.c_ubyte)]

        class BITMAPINFOHEADER(ctypes.Structure):
            _fields_ = [("biSize", wt.DWORD), ("biWidth", wt.LONG), ("biHeight", wt.LONG),
                        ("biPlanes", wt.WORD), ("biBitCount", wt.WORD), ("biCompression", wt.DWORD),
                        ("biSizeImage", wt.DWORD), ("biXPelsPerMeter", wt.LONG),
                        ("biYPelsPerMeter", wt.LONG), ("biClrUsed", wt.DWORD), ("biClrImportant", wt.DWORD)]

        proc = WNDPROC(lambda h, m, w, l: user32.DefWindowProcW(h, m, w, l))
        hinst = k32.GetModuleHandleW(None)
        wc = WNDCLASSW(lpfnWndProc=proc, hInstance=hinst, lpszClassName="HandVolumeOSD")
        user32.RegisterClassW(ctypes.byref(wc))
        ex = 0x00080000 | 0x00000008 | 0x00000080 | 0x08000000 | 0x00000020
        # LAYERED | TOPMOST | TOOLWINDOW | NOACTIVATE | TRANSPARENT (click-through)
        hwnd = user32.CreateWindowExW(ex, "HandVolumeOSD", "Hand Volume OSD", 0x80000000,  # WS_POPUP
                                      0, 0, 1, 1, None, None, hinst, None)
        screen_dc = user32.GetDC(None)
        mem_dc = gdi32.CreateCompatibleDC(screen_dc)

        bitmap = None
        size = (0, 0)
        pos = wt.POINT(0, 0)
        shown_at = None
        msg = wt.MSG()

        def push(alpha: int) -> None:
            blend = BLENDFUNCTION(0, 0, alpha, 1)  # AC_SRC_OVER, AC_SRC_ALPHA
            user32.UpdateLayeredWindow(hwnd, screen_dc, ctypes.byref(pos),
                                       ctypes.byref(wt.SIZE(*size)), mem_dc,
                                       ctypes.byref(wt.POINT(0, 0)), 0, ctypes.byref(blend), 2)

        while self._running:
            while user32.PeekMessageW(ctypes.byref(msg), None, 0, 0, 1):
                user32.TranslateMessage(ctypes.byref(msg))
                user32.DispatchMessageW(ctypes.byref(msg))

            with self._lock:
                job, self._pending = self._pending, None
            if job is not None:
                try:
                    dpi = user32.GetDpiForWindow(hwnd) or 96
                except Exception:
                    dpi = 96
                img = self._render(*job, scale=dpi / 96)
                a = np.asarray(img).astype(np.uint16)
                rgb = (a[..., :3] * a[..., 3:4] // 255).astype(np.uint8)  # premultiply
                bgra = np.dstack([rgb[..., 2], rgb[..., 1], rgb[..., 0], a[..., 3].astype(np.uint8)])
                bgra = np.ascontiguousarray(bgra)
                size = (img.width, img.height)

                bmi = BITMAPINFOHEADER(ctypes.sizeof(BITMAPINFOHEADER), size[0], -size[1], 1, 32, 0)
                bits = ctypes.c_void_p()
                new_bmp = gdi32.CreateDIBSection(screen_dc, ctypes.byref(bmi), 0,
                                                 ctypes.byref(bits), None, 0)
                ctypes.memmove(bits, bgra.ctypes.data, bgra.nbytes)
                gdi32.SelectObject(mem_dc, new_bmp)
                if bitmap:
                    gdi32.DeleteObject(bitmap)
                bitmap = new_bmp

                # bottom centre of the work area (just above the taskbar)
                work = wt.RECT()
                user32.SystemParametersInfoW(0x0030, 0, ctypes.byref(work), 0)  # SPI_GETWORKAREA
                pos = wt.POINT((work.left + work.right - size[0]) // 2,
                               work.bottom - size[1] - int(24 * dpi / 96) + int(16 * dpi / 96))
                push(255)
                user32.ShowWindow(hwnd, 4)  # SW_SHOWNOACTIVATE
                user32.SetWindowPos(hwnd, wt.HWND(-1), 0, 0, 0, 0, 0x0001 | 0x0002 | 0x0010)
                shown_at = time.monotonic()

            if shown_at is not None:
                age = time.monotonic() - shown_at
                if age > SHOW_SECONDS + FADE_SECONDS:
                    user32.ShowWindow(hwnd, 0)  # SW_HIDE
                    shown_at = None
                elif age > SHOW_SECONDS:
                    push(int(255 * (1 - (age - SHOW_SECONDS) / FADE_SECONDS)))
            time.sleep(0.015)

        user32.DestroyWindow(hwnd)
