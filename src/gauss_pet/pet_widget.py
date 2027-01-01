"""Frameless transparent real-cat desktop pet widget (pure standalone edition)."""

from __future__ import annotations

import time
from typing import Optional

from PySide6.QtCore import QPoint, QPointF, Qt, QTimer, Signal
from PySide6.QtGui import (
    QAction,
    QActionGroup,
    QColor,
    QCursor,
    QFont,
    QGuiApplication,
    QImage,
    QPainter,
)
from PySide6.QtWidgets import QMenu, QWidget

from .animation_pack import SpriteAnimationPack
from .autostart import is_autostart_enabled, set_autostart_enabled
from .cat_wand import CatWandOverlay, is_escape_key_pressed
from .config import PetConfig
from .pet_behavior import PET_SIZE_MAP, Bounds, PetBehaviorController
from .win_window import (
    find_perchable_window_at,
    get_window_rect,
    is_foreground_fullscreen,
    set_click_through,
)


class GaussPetWindow(QWidget):
    """Realistic fluffy tuxedo cat desktop pet with smooth transitions & Win32 window awareness."""

    config_changed = Signal()
    hide_pet_requested = Signal()
    quit_requested = Signal()

    def __init__(self, config: PetConfig) -> None:
        super().__init__(
            None,
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
            | Qt.WindowType.WindowDoesNotAcceptFocus,
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self.setMouseTracking(True)

        self._config = config
        self.pack = SpriteAnimationPack()

        self._sprite_px = PET_SIZE_MAP.get(config.pet_size, 260)
        self.resize(self._sprite_px, self._sprite_px)

        screen_bounds = self._get_work_area_bounds()
        self.behavior = PetBehaviorController(
            clip_specs=self.pack.get_clip_specs_for_behavior(),
            screen_bounds=screen_bounds,
            sprite_px=self._sprite_px,
            roam_enabled=config.pet_roam_enabled,
        )

        if config.pet_x is not None and config.pet_y is not None:
            if (
                screen_bounds.left - 80 <= config.pet_x <= screen_bounds.right - 20
                and screen_bounds.top <= config.pet_y <= screen_bounds.bottom
            ):
                self.behavior.x = float(config.pet_x)
                self.behavior.y = float(
                    self.behavior.floor_y() if config.pet_snap_to_taskbar else config.pet_y
                )

        self._perch_hwnd: Optional[int] = None
        self._hidden_for_fullscreen = False
        self._user_visible = bool(config.pet_enabled)
        self._wand = CatWandOverlay()
        self._esc_was_down = False
        self._blend_buf_a: Optional[QImage] = None
        self._blend_buf_b: Optional[QImage] = None

        self._press_global: Optional[QPoint] = None
        self._drag_offset: QPoint = QPoint(0, 0)
        self._drag_moved = False
        self._last_move_pos: Optional[QPointF] = None
        self._last_move_time: float = time.monotonic()
        self._last_drag_x: float = 0.0
        self._last_drag_t: float = 0.0
        self._throw_vx: float = 0.0

        self._last_tick = time.monotonic()
        self._anim_timer = QTimer(self)
        self._anim_timer.setInterval(33)
        self._anim_timer.timeout.connect(self._on_tick)

        self._env_timer = QTimer(self)
        self._env_timer.setInterval(700)
        self._env_timer.timeout.connect(self._on_env_check)

        self._perch_timer = QTimer(self)
        self._perch_timer.setInterval(120)
        self._perch_timer.timeout.connect(self._on_perch_track)

        self.move(int(round(self.behavior.x)), int(round(self.behavior.y)))

        if self._user_visible:
            self.show()
            self._apply_click_through(config.pet_click_through)
            self._anim_timer.start()
        self._env_timer.start()
        self._perch_timer.start()

    def _get_work_area_bounds(self) -> Bounds:
        screen = QGuiApplication.primaryScreen()
        if screen is None:
            return Bounds(0, 0, 1920, 1040)
        avail = screen.availableGeometry()
        return Bounds(avail.left(), avail.top(), avail.right() + 1, avail.bottom() + 1)

    def _ignored_hwnds(self) -> list[int]:
        hwnds = [int(self.winId())]
        if self._wand.active:
            try:
                hwnds.append(int(self._wand.winId()))
            except Exception:
                pass
        return hwnds

    def _apply_click_through(self, enabled: bool) -> None:
        set_click_through(int(self.winId()), enabled)

    # ---- Public Controls ----

    def set_pet_visible(self, visible: bool) -> None:
        self._user_visible = bool(visible)
        self._config.pet_enabled = self._user_visible
        if self._user_visible and not self._hidden_for_fullscreen:
            self.show()
            self._apply_click_through(self._config.pet_click_through)
            self._last_tick = time.monotonic()
            self._anim_timer.start()
        else:
            if self._wand.active:
                self.set_wand_active(False)
            self._anim_timer.stop()
            self.hide()
        self.config_changed.emit()

    @property
    def wand_active(self) -> bool:
        return self._wand.active

    def set_wand_active(self, active: bool) -> None:
        want = bool(active)
        if want and (not self._user_visible or self._hidden_for_fullscreen):
            want = False
        cpos = QCursor.pos()
        self._wand.set_active(want, cpos.x(), cpos.y())
        self.behavior.set_wand_active(want)
        self._esc_was_down = is_escape_key_pressed() if want else False

    def toggle_wand(self) -> None:
        self.set_wand_active(not self._wand.active)

    def set_click_through_mode(self, enabled: bool) -> None:
        self._config.pet_click_through = bool(enabled)
        self._apply_click_through(self._config.pet_click_through)
        self.config_changed.emit()

    def set_pet_size(self, size_key: str) -> None:
        if size_key not in PET_SIZE_MAP:
            return
        self._config.pet_size = size_key
        self._sprite_px = PET_SIZE_MAP[size_key]
        self.resize(self._sprite_px, self._sprite_px)
        self.pack.clear_scaled_cache()
        self.behavior.update_screen_bounds(self._get_work_area_bounds(), sprite_px=self._sprite_px)
        self.move(int(round(self.behavior.x)), int(round(self.behavior.y)))
        self.config_changed.emit()

    def set_roam_enabled(self, checked: bool) -> None:
        self._config.pet_roam_enabled = bool(checked)
        self.behavior.roam_enabled = bool(checked)
        if not checked and self.behavior.state == "walk_loop":
            self.behavior.request_state("idle_sit")
        self.config_changed.emit()

    def set_perch_enabled(self, checked: bool) -> None:
        self._config.pet_perch_enabled = bool(checked)
        if not checked and self._perch_hwnd is not None:
            self._perch_hwnd = None
            self.behavior.set_perch(None)
        self.config_changed.emit()

    def set_fullscreen_autohide(self, checked: bool) -> None:
        self._config.pet_fullscreen_autohide = bool(checked)
        self.config_changed.emit()

    def persist_position(self) -> None:
        self._config.pet_x = int(round(self.behavior.x))
        self._config.pet_y = int(round(self.behavior.y))
        self.config_changed.emit()

    def shutdown(self) -> None:
        if self._wand.active:
            self.set_wand_active(False)
        self._wand.close()
        self._anim_timer.stop()
        self._env_timer.stop()
        self._perch_timer.stop()
        self.hide()
        self.close()

    # ---- Timers ----

    def _on_tick(self) -> None:
        now = time.monotonic()
        dt = now - self._last_tick
        self._last_tick = now

        if self._wand.active:
            esc_down = is_escape_key_pressed()
            esc_triggered = esc_down and not self._esc_was_down
            self._esc_was_down = esc_down
            if esc_triggered or self.behavior._wand_idle_seconds >= 60.0:
                self.set_wand_active(False)
            else:
                cpos = QCursor.pos()
                tip_x, tip_y, speed = self._wand.step_physics(cpos.x(), cpos.y(), dt)
                bat = self.behavior.update_wand(tip_x, tip_y, speed, dt)
                if bat is not None:
                    self._wand.apply_bat_impulse(bat[0], bat[1])

        self.behavior.step(dt)
        nx, ny = int(round(self.behavior.x)), int(round(self.behavior.y))
        if nx != self.x() or ny != self.y():
            self.move(nx, ny)
        self.update()

    def _on_env_check(self) -> None:
        bounds = self._get_work_area_bounds()
        if bounds != self.behavior.screen:
            self.behavior.update_screen_bounds(bounds)

        if not self._user_visible:
            return

        if self._config.pet_fullscreen_autohide:
            fs = is_foreground_fullscreen(self._ignored_hwnds())
            if fs and not self._hidden_for_fullscreen:
                self._hidden_for_fullscreen = True
                if self._wand.active:
                    self.set_wand_active(False)
                self._anim_timer.stop()
                self.hide()
            elif not fs and self._hidden_for_fullscreen:
                self._hidden_for_fullscreen = False
                self.show()
                self._apply_click_through(self._config.pet_click_through)
                self._last_tick = time.monotonic()
                self._anim_timer.start()
        elif self._hidden_for_fullscreen:
            self._hidden_for_fullscreen = False
            self.show()
            self._anim_timer.start()

    def _on_perch_track(self) -> None:
        if self._perch_hwnd is None or self.behavior.dragging:
            return
        wrect = get_window_rect(self._perch_hwnd)
        if wrect is None or wrect.top < 70:
            self._perch_hwnd = None
            self.behavior.set_perch(None)
            return
        new_bounds = Bounds(wrect.left, wrect.top, wrect.right, wrect.bottom)
        old = self.behavior.perch_bounds
        if old is not None and (old.left != new_bounds.left or old.top != new_bounds.top):
            self.behavior.x += new_bounds.left - old.left
            self.behavior.perch_bounds = new_bounds
            left, right = self.behavior.horizontal_limits()
            self.behavior.x = max(left, min(right, self.behavior.x))
            self.behavior.y = self.behavior.floor_y()

    # ---- Paint ----

    def _ensure_blend_buffers(self, dpr: float) -> tuple[QImage, QImage]:
        pw = max(1, int(round(self.width() * dpr)))
        ph = max(1, int(round(self.height() * dpr)))
        if (
            self._blend_buf_a is None
            or self._blend_buf_b is None
            or self._blend_buf_a.width() != pw
            or self._blend_buf_a.height() != ph
        ):
            self._blend_buf_a = QImage(pw, ph, QImage.Format.Format_ARGB32_Premultiplied)
            self._blend_buf_b = QImage(pw, ph, QImage.Format.Format_ARGB32_Premultiplied)
        self._blend_buf_a.setDevicePixelRatio(dpr)
        self._blend_buf_b.setDevicePixelRatio(dpr)
        return self._blend_buf_a, self._blend_buf_b

    def paintEvent(self, event) -> None:  # noqa: ANN001
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)

        sx, sy, bob_y = self.behavior.current_scale_factors()
        pitch_deg = self.behavior.current_pitch_deg()
        dpr = max(1.0, float(self.devicePixelRatioF()))
        cx = self.width() / 2.0
        by = self.height() - 4.0
        py_rot = self.height() * (155.0 / 260.0)

        def _draw_clip_on(
            painter: QPainter,
            clip_name: str,
            frame_idx: int,
            facing_right: bool,
            rot_deg: float = 0.0,
        ) -> None:
            pix = self.pack.get_pixmap(
                clip_name=clip_name,
                frame_index=frame_idx,
                facing_right=facing_right,
                sprite_px=self._sprite_px,
                dpr=dpr,
            )
            if pix is None:
                return
            painter.save()
            if abs(rot_deg) > 0.2:
                painter.translate(cx, py_rot)
                painter.rotate(rot_deg)
                painter.translate(-cx, -py_rot)
            painter.translate(cx, by + bob_y)
            painter.scale(sx, sy)
            painter.translate(-cx, -by)
            painter.drawPixmap(0, 0, self.width(), self.height(), pix)
            painter.restore()

        if self.behavior.prev_state and self.behavior.state_fade < 1.0:
            f = max(0.0, min(1.0, self.behavior.state_fade))
            eased = f * f * (3.0 - 2.0 * f)
            a_cur = max(0, min(255, int(round(eased * 255.0))))
            a_prev = 255 - a_cur
            if a_prev <= 0:
                _draw_clip_on(
                    p,
                    self.behavior.render_clip_name,
                    self.behavior.frame_index,
                    self.behavior.facing_right,
                    rot_deg=pitch_deg,
                )
            elif a_cur <= 0:
                _draw_clip_on(
                    p,
                    self.behavior.prev_state,
                    self.behavior.prev_frame_index,
                    self.behavior.prev_facing_right,
                    rot_deg=0.0,
                )
            else:
                buf_a, buf_b = self._ensure_blend_buffers(dpr)
                buf_a.fill(0)
                pa = QPainter(buf_a)
                pa.setRenderHint(QPainter.RenderHint.Antialiasing, True)
                pa.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
                _draw_clip_on(
                    pa,
                    self.behavior.prev_state,
                    self.behavior.prev_frame_index,
                    self.behavior.prev_facing_right,
                    rot_deg=0.0,
                )
                pa.setCompositionMode(QPainter.CompositionMode.CompositionMode_DestinationIn)
                pa.fillRect(0, 0, self.width() + 2, self.height() + 2, QColor(0, 0, 0, a_prev))
                pa.end()

                buf_b.fill(0)
                pb = QPainter(buf_b)
                pb.setRenderHint(QPainter.RenderHint.Antialiasing, True)
                pb.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
                _draw_clip_on(
                    pb,
                    self.behavior.render_clip_name,
                    self.behavior.frame_index,
                    self.behavior.facing_right,
                    rot_deg=pitch_deg,
                )
                pb.setCompositionMode(QPainter.CompositionMode.CompositionMode_DestinationIn)
                pb.fillRect(0, 0, self.width() + 2, self.height() + 2, QColor(0, 0, 0, a_cur))
                pb.end()

                pm = QPainter(buf_a)
                pm.setCompositionMode(QPainter.CompositionMode.CompositionMode_Plus)
                pm.drawImage(0, 0, buf_b)
                pm.end()

                p.drawImage(0, 0, buf_a)
        else:
            _draw_clip_on(
                p,
                self.behavior.render_clip_name,
                self.behavior.frame_index,
                self.behavior.facing_right,
                rot_deg=pitch_deg,
            )

        for pt in self.behavior.particles:
            ratio = pt.age / max(0.01, pt.lifetime)
            alpha = max(0.0, 1.0 - ratio * ratio)
            p.save()
            p.setOpacity(alpha)
            if pt.kind == "heart":
                f = QFont("Segoe UI Symbol", 12)
                f.setBold(True)
                p.setFont(f)
                p.setPen(QColor("#F97316"))
                p.drawText(QPointF(pt.x, pt.y), "♥")
            else:
                f = QFont("Microsoft YaHei UI", 10)
                f.setBold(True)
                p.setFont(f)
                p.setPen(QColor("#64748B"))
                p.drawText(QPointF(pt.x, pt.y), "zZz")
            p.restore()

        p.end()

    # ---- Shared Menu Builder (Pet Right-Click & System Tray Stay 100% Synced) ----

    def populate_menu(self, menu: QMenu, include_show_toggle: bool = False) -> None:
        menu.clear()

        if include_show_toggle:
            vis_act = QAction("隐藏高斯到托盘" if self._user_visible else "在桌面显示高斯", menu)
            vis_act.triggered.connect(lambda: self.set_pet_visible(not self._user_visible))
            menu.addAction(vis_act)
            menu.addSeparator()

        action_menu = menu.addMenu("换个动作")
        action_choices = [
            ("idle_sit", "乖乖端坐"),
            ("groom", "抬爪舔毛"),
            ("loaf_loop", "揣手大吐司"),
            ("bagel_loop", "团成贝果卷睡"),
            ("belly_loop", "翻肚皮摊睡"),
            ("stretch_yawn", "大伸懒腰打哈欠"),
            ("scratch_ear", "抬后腿挠耳朵"),
            ("walk_loop", "起来溜达一圈"),
            ("meow_alert", "竖耳喵一下"),
        ]
        for state_key, label in action_choices:
            if self.pack.has_clip(state_key):
                act = QAction(label, action_menu)
                act.triggered.connect(lambda _c=False, k=state_key: self.behavior.command_action(k))
                action_menu.addAction(act)

        feed_act = QAction("投喂猫粮", menu)
        feed_act.triggered.connect(self.behavior.trigger_feed)
        menu.addAction(feed_act)

        wand_act = QAction("收起逗猫棒（或按 Esc）" if self._wand.active else "拿出逗猫棒", menu)
        wand_act.setEnabled(self._user_visible and not self._hidden_for_fullscreen)
        wand_act.triggered.connect(self.toggle_wand)
        menu.addAction(wand_act)

        size_menu = menu.addMenu("体型大小")
        size_group = QActionGroup(size_menu)
        for key, label in (("small", "小巧"), ("medium", "中等（推荐）"), ("large", "大只")):
            act = QAction(label, size_menu, checkable=True)
            act.setChecked(self._config.pet_size == key)
            act.triggered.connect(lambda _c=False, k=key: self.set_pet_size(k))
            size_group.addAction(act)
            size_menu.addAction(act)

        menu.addSeparator()

        roam_act = QAction("允许沿任务栏溜达", menu, checkable=True)
        roam_act.setChecked(self._config.pet_roam_enabled)
        roam_act.triggered.connect(self.set_roam_enabled)
        menu.addAction(roam_act)

        perch_act = QAction("允许拖到应用窗口顶边停靠", menu, checkable=True)
        perch_act.setChecked(self._config.pet_perch_enabled)
        perch_act.triggered.connect(self.set_perch_enabled)
        menu.addAction(perch_act)

        fs_act = QAction("全屏看视频/玩游戏时自动隐身", menu, checkable=True)
        fs_act.setChecked(self._config.pet_fullscreen_autohide)
        fs_act.triggered.connect(self.set_fullscreen_autohide)
        menu.addAction(fs_act)

        ct_act = QAction("防误触模式（鼠标穿透，托盘可解除）", menu, checkable=True)
        ct_act.setChecked(self._config.pet_click_through)
        ct_act.triggered.connect(self.set_click_through_mode)
        menu.addAction(ct_act)

        auto_act = QAction("开机自动启动", menu, checkable=True)
        auto_act.setChecked(is_autostart_enabled())
        auto_act.triggered.connect(lambda checked: set_autostart_enabled(bool(checked)))
        menu.addAction(auto_act)

        menu.addSeparator()

        if not include_show_toggle:
            hide_act = QAction("暂时隐藏到托盘", menu)
            hide_act.triggered.connect(self.hide_pet_requested.emit)
            menu.addAction(hide_act)

        quit_act = QAction("彻底退出", menu)
        quit_act.triggered.connect(self.quit_requested.emit)
        menu.addAction(quit_act)

    # ---- Mouse Events ----

    def enterEvent(self, event) -> None:  # noqa: ANN001
        self._last_move_pos = None
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:  # noqa: ANN001
        self._last_move_pos = None
        super().leaveEvent(event)

    def mousePressEvent(self, event) -> None:  # noqa: ANN001
        if event.button() == Qt.MouseButton.LeftButton:
            self._press_global = event.globalPosition().toPoint()
            self._drag_offset = self._press_global - self.frameGeometry().topLeft()
            self._drag_moved = False
            self._last_drag_x = float(self.x())
            self._last_drag_t = time.monotonic()
            self._throw_vx = 0.0
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:  # noqa: ANN001
        now = time.monotonic()
        if event.buttons() & Qt.MouseButton.LeftButton and self._press_global is not None:
            cur = event.globalPosition().toPoint()
            if not self._drag_moved and (cur - self._press_global).manhattanLength() >= 6:
                self._drag_moved = True
                self._perch_hwnd = None
                self.behavior.start_drag()
            if self._drag_moved:
                target = cur - self._drag_offset
                self.behavior.update_drag_position(float(target.x()), float(target.y()))
                self.move(target)
                dt = max(0.005, now - self._last_drag_t)
                self._throw_vx = (self.behavior.x - self._last_drag_x) / dt
                self._last_drag_x = self.behavior.x
                self._last_drag_t = now
            event.accept()
            return

        pos = event.position()
        if self._last_move_pos is not None:
            dt = now - self._last_move_time
            self.behavior.on_mouse_stroke(
                pos.x() - self._last_move_pos.x(),
                pos.y() - self._last_move_pos.y(),
                dt,
            )
        self._last_move_pos = pos
        self._last_move_time = now
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:  # noqa: ANN001
        if event.button() == Qt.MouseButton.LeftButton:
            if self._drag_moved:
                perched = False
                if self._config.pet_perch_enabled:
                    cx = int(round(self.behavior.x + self._sprite_px / 2))
                    feet_y = int(round(self.behavior.y + self._sprite_px - 8))
                    win_rect = find_perchable_window_at(cx, feet_y, ignore_hwnds=self._ignored_hwnds())
                    if win_rect is not None:
                        self._perch_hwnd = win_rect.hwnd
                        self.behavior.dragging = False
                        self.behavior.set_perch(
                            Bounds(win_rect.left, win_rect.top, win_rect.right, win_rect.bottom),
                            preserve_state=not self.behavior.lifted_during_drag,
                        )
                        perched = True
                if not perched:
                    self._perch_hwnd = None
                    self.behavior.end_drag(
                        throw_vx=self._throw_vx,
                        snap_to_taskbar=self._config.pet_snap_to_taskbar,
                    )
                self.persist_position()
            else:
                self.behavior.on_click_pet()
            self._press_global = None
            self._drag_moved = False
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def contextMenuEvent(self, event) -> None:  # noqa: ANN001
        menu = QMenu(self)
        self.populate_menu(menu, include_show_toggle=False)
        menu.exec(event.globalPos())
