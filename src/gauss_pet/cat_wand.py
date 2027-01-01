"""Lightweight 220x220 click-through feather cat-wand overlay with realistic spring-pendulum physics."""

from __future__ import annotations

import ctypes
import math

from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QColor, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QWidget

from .win_window import set_click_through

VK_ESCAPE = 0x1B


def is_escape_key_pressed() -> bool:
    """Lightweight non-hooking Win32 poll for Escape key (only polled while wand is active)."""
    try:
        return bool(ctypes.windll.user32.GetAsyncKeyState(VK_ESCAPE) & 0x8000)
    except Exception:
        return False


class CatWandOverlay(QWidget):
    """Tiny click-through wooden feather teaser wand that follows the cursor with pendulum physics.

    Zero CPU when hidden; <0.3% CPU while active. Never modifies global Windows system cursors.
    """

    BOX_SIZE = 220
    ANCHOR_X = 110.0
    ANCHOR_Y = 56.0
    STRING_LEN = 62.0

    def __init__(self) -> None:
        super().__init__(
            None,
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
            | Qt.WindowType.WindowDoesNotAcceptFocus
            | Qt.WindowType.WindowTransparentForInput,
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.resize(self.BOX_SIZE, self.BOX_SIZE)

        self._active = False
        self._cursor_x = 0.0
        self._cursor_y = 0.0
        self._bob_x = 0.0
        self._bob_y = 0.0
        self._bob_vx = 0.0
        self._bob_vy = 0.0
        self._cursor_speed = 0.0
        self._bat_flash = 0.0

    @property
    def active(self) -> bool:
        return self._active

    def set_active(self, active: bool, cursor_x: float = 0.0, cursor_y: float = 0.0) -> None:
        self._active = bool(active)
        if self._active:
            self._cursor_x = float(cursor_x)
            self._cursor_y = float(cursor_y)
            self._bob_x = self._cursor_x
            self._bob_y = self._cursor_y + self.STRING_LEN
            self._bob_vx = 0.0
            self._bob_vy = 0.0
            self._cursor_speed = 0.0
            self._bat_flash = 0.0
            self.move(int(round(self._cursor_x - self.ANCHOR_X)), int(round(self._cursor_y - self.ANCHOR_Y)))
            self.show()
            set_click_through(int(self.winId()), True)
            self.update()
        else:
            self.hide()

    def tip_global_pos(self) -> tuple[float, float]:
        """Return the dangling feather tip's current global screen coordinates."""
        return self._bob_x, self._bob_y

    def cursor_speed(self) -> float:
        return self._cursor_speed

    def apply_bat_impulse(self, impulse_vx: float, impulse_vy: float) -> None:
        """Apply a realistic physical swat impulse when Gauss's paw hits the dangling feather!"""
        self._bob_vx += float(impulse_vx)
        self._bob_vy += float(impulse_vy)
        self._bat_flash = 0.28

    def step_physics(self, cursor_x: float, cursor_y: float, dt: float) -> tuple[float, float, float]:
        """Advance spring-pendulum feather physics; returns (tip_x, tip_y, wiggle_speed_px_s)."""
        if not self._active:
            return self._bob_x, self._bob_y, 0.0

        dt = max(0.005, min(0.06, float(dt)))
        dx_c = float(cursor_x) - self._cursor_x
        dy_c = float(cursor_y) - self._cursor_y
        inst_speed = math.hypot(dx_c, dy_c) / dt
        self._cursor_speed = self._cursor_speed * 0.65 + inst_speed * 0.35
        self._cursor_x = float(cursor_x)
        self._cursor_y = float(cursor_y)

        if self._bat_flash > 0.0:
            self._bat_flash = max(0.0, self._bat_flash - dt)

        tip_ax = self._cursor_x - 8.0
        tip_ay = self._cursor_y + 6.0
        target_x = tip_ax
        target_y = tip_ay + self.STRING_LEN
        stiffness = 78.0
        damping = 5.8
        ax = -(self._bob_x - target_x) * stiffness - self._bob_vx * damping
        ay = -(self._bob_y - target_y) * stiffness - self._bob_vy * damping + 120.0

        self._bob_vx = max(-1400.0, min(1400.0, self._bob_vx + ax * dt))
        self._bob_vy = max(-1400.0, min(1400.0, self._bob_vy + ay * dt))
        self._bob_x += self._bob_vx * dt
        self._bob_y += self._bob_vy * dt

        rx = self._bob_x - tip_ax
        ry = self._bob_y - tip_ay
        dist = math.hypot(rx, ry)
        max_len = 86.0
        if dist > max_len and dist > 1e-3:
            scale = max_len / dist
            self._bob_x = tip_ax + rx * scale
            self._bob_y = tip_ay + ry * scale

        nx = int(round(self._cursor_x - self.ANCHOR_X))
        ny = int(round(self._cursor_y - self.ANCHOR_Y))
        if nx != self.x() or ny != self.y():
            self.move(nx, ny)
        self.update()
        return self._bob_x, self._bob_y, self._cursor_speed

    def paintEvent(self, event) -> None:  # noqa: ANN001
        if not self._active:
            return
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        ax, ay = self.ANCHOR_X, self.ANCHOR_Y
        tip_ax, tip_ay = ax - 8.0, ay + 6.0
        bx = self.ANCHOR_X + (self._bob_x - self._cursor_x)
        by = self.ANCHOR_Y + (self._bob_y - self._cursor_y)

        mid_x = 0.5 * (tip_ax + bx) - (bx - tip_ax) * 0.12
        mid_y = 0.5 * (tip_ay + by) + 10.0
        string_path = QPainterPath()
        string_path.moveTo(tip_ax, tip_ay)
        string_path.quadTo(mid_x, mid_y, bx, by)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(QColor(42, 36, 32, 125), 2.6, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        p.drawPath(string_path)
        p.setPen(QPen(QColor(228, 214, 194, 220), 1.4, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        p.drawPath(string_path)

        p.setPen(QPen(QColor("#8B5A2B"), 4.2, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        p.drawLine(QPointF(ax + 48.0, ay - 34.0), QPointF(tip_ax, tip_ay))
        p.setPen(QPen(QColor("#D4A373"), 1.6, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        p.drawLine(QPointF(ax + 46.0, ay - 33.0), QPointF(tip_ax + 3.0, tip_ay - 2.0))

        angle_rad = math.atan2(by - tip_ay, bx - tip_ax)
        angle_deg = math.degrees(angle_rad) - 90.0

        p.save()
        p.translate(bx, by)
        p.rotate(angle_deg)

        feathers = [
            (-16.0, 26.0, 7.5, QColor("#E76F51")),
            (16.0, 25.0, 7.0, QColor("#F4A261")),
            (0.0, 31.0, 8.5, QColor("#FBF7F0")),
        ]
        for rot, length, width, col in feathers:
            p.save()
            p.rotate(rot)
            fp = QPainterPath()
            fp.moveTo(0.0, 2.0)
            fp.cubicTo(-width, length * 0.35, -width * 0.7, length * 0.85, 0.0, length)
            fp.cubicTo(width * 0.7, length * 0.85, width, length * 0.35, 0.0, 2.0)
            fp.closeSubpath()
            p.setPen(QPen(QColor(60, 52, 46, 95), 0.9))
            p.setBrush(col)
            p.drawPath(fp)
            p.setPen(QPen(QColor(255, 255, 255, 160), 0.9))
            p.drawLine(QPointF(0.0, 3.0), QPointF(0.0, length * 0.82))
            p.restore()

        p.setPen(QPen(QColor("#A16207"), 1.1))
        p.setBrush(QColor("#FACC15"))
        p.drawEllipse(QPointF(0.0, 0.0), 4.8, 4.8)
        p.setPen(QPen(QColor("#713F12"), 1.2))
        p.drawLine(QPointF(-2.6, 1.5), QPointF(2.6, 1.5))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(255, 255, 255, 210))
        p.drawEllipse(QPointF(-1.5, -1.6), 1.3, 1.1)

        if self._bat_flash > 0.0:
            alpha = int(min(255, (self._bat_flash / 0.28) * 240))
            p.setPen(QPen(QColor(251, 146, 60, alpha), 1.8, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            for k in range(6):
                ang = math.radians(k * 60.0 + 15.0)
                p.drawLine(
                    QPointF(math.cos(ang) * 9.0, math.sin(ang) * 9.0),
                    QPointF(math.cos(ang) * 16.0, math.sin(ang) * 16.0),
                )

        p.restore()
        p.end()
