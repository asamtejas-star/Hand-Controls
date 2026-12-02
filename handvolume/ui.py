"""Preview overlay: hand skeleton, volume panel, status pill, hints and toasts.

Hand/gesture marks are drawn with OpenCV; the interface chrome (rounded,
translucent panels and Segoe UI text) is drawn with Pillow on one layer.
"""
from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .gestures import GestureState, Pose
from .tracker import HAND_CONNECTIONS, HandObservation

# OpenCV colours (BGR)
ACCENT = (255, 132, 10)     # #0A84FF
WHITE = (245, 245, 245)
DIM = (130, 130, 130)
UP = (89, 199, 52)          # #34C759
DOWN = (58, 69, 255)        # #FF453A

# Pillow colours (RGBA)
PANEL = (16, 16, 18, 175)
TEXT = (255, 255, 255, 255)
SUBTLE = (255, 255, 255, 150)
TRACK = (255, 255, 255, 45)
P_ACCENT = (10, 132, 255, 255)
P_MUTED = (142, 142, 147, 255)
P_GREEN = (52, 199, 89, 255)
P_AMBER = (255, 159, 10, 255)

POSE_HINT = {
    Pose.NONE: "Show your hand to the camera",
    Pose.POINT: "",
    Pose.PALM: "Flick left or right to change track",
    Pose.FIST: "Hold to mute",
    Pose.PEACE: "Hold to play or pause",
    Pose.PINCH: "Move up or down to change volume",
    Pose.OTHER: "",
}


def _font(size: int, bold: bool = False):
    fonts = Path("C:/Windows/Fonts")
    names = ["seguisb.ttf", "segoeuib.ttf"] if bold else ["segoeui.ttf"]
    for name in names + ["arial.ttf"]:
        try:
            return ImageFont.truetype(str(fonts / name), size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


class Overlay:
    def __init__(self, fist_mute: bool = True) -> None:
        self.fist_mute = fist_mute  # False: a fist does nothing, so no "hold to mute" hint
        self._toast = ""
        self._toast_start = 0.0
        self._toast_until = 0.0
        self._f_small = _font(13)
        self._f_body = _font(15)
        self._f_label = _font(15, bold=True)
        self._f_value = _font(18, bold=True)
        self._f_toast = _font(22, bold=True)

    def toast(self, text: str, seconds: float = 1.2) -> None:
        self._toast = text
        self._toast_start = time.monotonic()
        self._toast_until = self._toast_start + seconds

    # ------------------------------------------------------------------ hand
    @staticmethod
    def _draw_skeleton(frame, hand, state):
        ignored = state.on_face  # hand on face: drawn greyed out
        line = DIM if ignored else WHITE
        dot = DIM if ignored else ACCENT
        for a, b in HAND_CONNECTIONS:
            cv2.line(frame, hand.pixels[a], hand.pixels[b], line, 2, cv2.LINE_AA)
        for p in hand.pixels:
            cv2.circle(frame, p, 4, dot, -1, cv2.LINE_AA)
            cv2.circle(frame, p, 4, line, 1, cv2.LINE_AA)

    @staticmethod
    def _draw_hold_ring(frame, hand, state):
        """Hold progress ring for mute / play-pause."""
        if state.pose in (Pose.FIST, Pose.PEACE) and state.hold_progress > 0 and hand is not None:
            cx, cy = hand.pixels[9]
            cv2.circle(frame, (cx, cy), 48, (60, 60, 60), 4, cv2.LINE_AA)
            cv2.ellipse(frame, (cx, cy), (48, 48), 0, -90, -90 + 360 * state.hold_progress,
                        ACCENT, 4, cv2.LINE_AA)

    def _draw_hand_marks(self, frame, hand, state, deg_per_step, to_pixels, others, dial_zone):
        for o in others:
            if isinstance(o, tuple):  # (hand, its own gesture state): the other hand, also active
                self._draw_skeleton(frame, o[0], o[1])
                self._draw_hold_ring(frame, o[0], o[1])
            else:  # a hand that isn't being followed
                for a, b in HAND_CONNECTIONS:
                    cv2.line(frame, o.pixels[a], o.pixels[b], DIM, 1, cv2.LINE_AA)

        if hand is not None:
            self._draw_skeleton(frame, hand, state)

        # dial gauge (switched-off claw / finger-tilt modes)
        if state.dial_on and hand is not None:
            cx, cy = hand.pixels[9]
            r = 55
            cv2.circle(frame, (cx, cy), r, DIM, 2, cv2.LINE_AA)
            cv2.ellipse(frame, (cx, cy), (r, r), 0, -90 + state.dial_ref - dial_zone,
                        -90 + state.dial_ref + dial_zone, WHITE, 5, cv2.LINE_AA)
            a = math.radians(state.dial_roll - 90)
            color = UP if state.dial_deg > 0 else DOWN if state.dial_deg < 0 else WHITE
            cv2.line(frame, (cx, cy), (int(cx + r * math.cos(a)), int(cy + r * math.sin(a))),
                     color, 4, cv2.LINE_AA)

        # rotation ring around the fingertip (switched-off circling mode)
        if state.pose == Pose.POINT and state.fingertip is not None and state.rotation_deg:
            cx, cy = to_pixels(state.fingertip)
            r = 34
            cv2.circle(frame, (cx, cy), r, DIM, 2, cv2.LINE_AA)
            frac = state.rotation_deg / deg_per_step
            if abs(frac) > 0.02:
                cv2.ellipse(frame, (cx, cy), (r, r), 0, -90, -90 + 360 * frac,
                            UP if frac > 0 else DOWN, 5, cv2.LINE_AA)

        self._draw_hold_ring(frame, hand, state)

    # ---------------------------------------------------------------- chrome
    def _pill(self, d: ImageDraw.ImageDraw, box, fill=PANEL):
        x0, y0, x1, y1 = box
        d.rounded_rectangle(box, radius=min((y1 - y0) // 2, (x1 - x0) // 2), fill=fill)

    def _text_size(self, d, text, font):
        l, t, r, b = d.textbbox((0, 0), text, font=font)
        return r - l, b - t, l, t

    def _status(self, d, enabled: bool):
        label = "Active" if enabled else "Paused"
        keys = "Space to " + ("pause" if enabled else "resume") + "  ·  R to record  ·  Close to hide in tray"
        lw, _, _, _ = self._text_size(d, label, self._f_label)
        kw, _, _, _ = self._text_size(d, keys, self._f_small)
        x, y, h = 16, 16, 34
        w = 14 + 10 + 8 + lw + 14 + kw + 16
        self._pill(d, (x, y, x + w, y + h))
        cy = y + h // 2
        d.ellipse((x + 14, cy - 5, x + 24, cy + 5), fill=P_GREEN if enabled else P_AMBER)
        d.text((x + 32, cy), label, font=self._f_label, fill=TEXT, anchor="lm")
        d.text((x + 32 + lw + 14, cy), keys, font=self._f_small, fill=SUBTLE, anchor="lm")

    def _fps(self, d, w: int, fps: float):
        """Frames per second, top right. Amber below 20: flicks are harder to catch
        when the camera slows down (dim room)."""
        text = f"{round(fps)} fps"
        tw, _, _, _ = self._text_size(d, text, self._f_label)
        x1, y, h = w - 16, 16, 34
        x0 = x1 - (14 + 10 + 8 + tw + 14)
        self._pill(d, (x0, y, x1, y + h))
        cy = y + h // 2
        d.ellipse((x0 + 14, cy - 5, x0 + 24, cy + 5), fill=P_GREEN if fps >= 20 else P_AMBER)
        d.text((x0 + 32, cy), text, font=self._f_label, fill=TEXT, anchor="lm")
        return x0

    def _rec(self, d, x_right: int, seconds: float):
        """Red 'REC 0:07' pill while a clip is being recorded."""
        text = f"REC  {int(seconds) // 60}:{int(seconds) % 60:02d}"
        tw, _, _, _ = self._text_size(d, text, self._f_label)
        x1, y, h = x_right - 8, 16, 34
        x0 = x1 - (14 + 10 + 8 + tw + 14)
        self._pill(d, (x0, y, x1, y + h))
        cy = y + h // 2
        if int(seconds * 2) % 2 == 0:  # blinking dot
            d.ellipse((x0 + 14, cy - 5, x0 + 24, cy + 5), fill=(255, 69, 58, 255))
        d.text((x0 + 32, cy), text, font=self._f_label, fill=TEXT, anchor="lm")

    def _volume(self, d, w: int, h: int, volume: float, muted: bool):
        pw = 58
        ph = int(min(340, h * 0.62))
        x0 = w - 16 - pw
        y0 = (h - ph) // 2
        d.rounded_rectangle((x0, y0, x0 + pw, y0 + ph), radius=18, fill=PANEL)

        tw = 10
        tx = x0 + (pw - tw) // 2
        ty0, ty1 = y0 + 18, y0 + ph - 52
        d.rounded_rectangle((tx, ty0, tx + tw, ty1), radius=tw // 2, fill=TRACK)
        fill_h = int((ty1 - ty0) * max(0.0, min(1.0, volume)))
        if fill_h >= tw:
            d.rounded_rectangle((tx, ty1 - fill_h, tx + tw, ty1), radius=tw // 2,
                                fill=P_MUTED if muted else P_ACCENT)

        cx = x0 + pw // 2
        if muted:
            d.text((cx, y0 + ph - 27), "Muted", font=self._f_small, fill=SUBTLE, anchor="mm")
        else:
            d.text((cx, y0 + ph - 27), f"{round(volume * 100)}", font=self._f_value,
                   fill=TEXT, anchor="mm")

    def _hint(self, d, w: int, h: int, text: str):
        tw, _, _, _ = self._text_size(d, text, self._f_body)
        bw, bh = tw + 36, 36
        x0 = (w - bw) // 2
        y0 = h - 16 - bh
        self._pill(d, (x0, y0, x0 + bw, y0 + bh))
        d.text((w // 2, y0 + bh // 2), text, font=self._f_body, fill=TEXT, anchor="mm")

    def _draw_toast(self, d, w: int):
        now = time.monotonic()
        if not self._toast or now >= self._toast_until:
            return
        # quick fade in, fade out over the last 0.3 s
        a = min(1.0, (now - self._toast_start) / 0.08, (self._toast_until - now) / 0.3)
        tw, _, _, _ = self._text_size(d, self._toast, self._f_toast)
        bw, bh = tw + 48, 52
        x0 = (w - bw) // 2
        y0 = 64
        self._pill(d, (x0, y0, x0 + bw, y0 + bh), fill=(16, 16, 18, int(200 * a)))
        d.text((w // 2, y0 + bh // 2), self._toast, font=self._f_toast,
               fill=(255, 255, 255, int(255 * a)), anchor="mm")

    @staticmethod
    def _hint_for(state: GestureState) -> str:
        hint = POSE_HINT.get(state.pose, "")
        if state.dial_on:
            hint = "Tilt right for louder, left for quieter"
        if state.on_face and state.pose in (Pose.FIST, Pose.PEACE, Pose.POINT, Pose.PINCH):
            hint = "Hand is on your face, so it's ignored"
        elif state.pose == Pose.FIST and state.knuckles is False:
            hint = "Turn the front of your fist to the camera to mute"
        return hint

    # ------------------------------------------------------------------ main
    def draw(self, frame, hand: Optional[HandObservation], state: GestureState,
             volume: float, muted: bool, enabled: bool, fps: float, deg_per_step: float,
             to_pixels, others=(), debug: str = "", dial_zone: float = 20.0,
             recording: Optional[float] = None) -> None:
        """recording: seconds recorded so far while a clip is being recorded, else None."""
        h, w = frame.shape[:2]
        self._draw_hand_marks(frame, hand, state, deg_per_step, to_pixels, others, dial_zone)

        if not enabled:  # dim the picture while paused
            frame[:] = (frame * 0.55).astype(np.uint8)

        layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        d = ImageDraw.Draw(layer)
        self._status(d, enabled)
        fps_x0 = self._fps(d, w, fps)
        if recording is not None:
            self._rec(d, fps_x0, recording)
        self._volume(d, w, h, volume, muted)
        hint = self._hint_for(state) if enabled else "Gestures are paused"
        if enabled and state.pose == Pose.FIST and not self.fist_mute:
            hint = ""
        if hint:
            self._hint(d, w, h, hint)
        self._draw_toast(d, w)

        base = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).convert("RGBA")
        out = Image.alpha_composite(base, layer).convert("RGB")
        frame[:] = cv2.cvtColor(np.asarray(out), cv2.COLOR_RGB2BGR)
