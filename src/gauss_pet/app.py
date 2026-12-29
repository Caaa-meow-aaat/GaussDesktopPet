"""Main entry point for GaussDesktopPet (single-instance app + minimal system tray icon)."""

from __future__ import annotations

import argparse
import sys

from PySide6.QtCore import QTimer
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import QApplication, QMenu, QSystemTrayIcon

from .config import ASSETS_DIR, load_config, save_config
from .pet_widget import GaussPetWindow
from .win_window import acquire_single_instance_mutex, release_single_instance_mutex


def _load_app_icon() -> QIcon:
    for fname in ("gauss_icon.ico", "gauss_icon.png"):
        fp = ASSETS_DIR / fname
        if fp.is_file():
            return QIcon(str(fp))
    return QIcon()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="高斯桌宠 (GaussDesktopPet)")
    parser.add_argument(
        "--smoke-test-ms",
        type=int,
        default=0,
        help=argparse.SUPPRESS,
    )
    args = parser.parse_args(argv)

    mutex_handle = None
    if args.smoke_test_ms <= 0:
        mutex_handle = acquire_single_instance_mutex()
        if mutex_handle is None:
            return 0

    app = QApplication(sys.argv[:1])
    app.setQuitOnLastWindowClosed(False)
    app.setApplicationName("高斯桌宠")
    icon = _load_app_icon()
    if not icon.isNull():
        app.setWindowIcon(icon)

    config = load_config()
    pet = GaussPetWindow(config=config)
    pet.config_changed.connect(lambda: save_config(config))

    tray = QSystemTrayIcon(icon, app)
    tray.setToolTip("高斯桌宠 — 右键互动或设置")
    tray_menu = QMenu()
    tray_menu.aboutToShow.connect(lambda: pet.populate_menu(tray_menu, include_show_toggle=True))
    tray.setContextMenu(tray_menu)

    def _on_tray_activated(reason: QSystemTrayIcon.ActivationReason) -> None:
        if reason in (
            QSystemTrayIcon.ActivationReason.Trigger,
            QSystemTrayIcon.ActivationReason.DoubleClick,
        ):
            pet.set_pet_visible(not pet._user_visible)

    def _quit_app() -> None:
        save_config(config)
        tray.hide()
        pet.shutdown()
        app.quit()

    tray.activated.connect(_on_tray_activated)
    pet.hide_pet_requested.connect(lambda: pet.set_pet_visible(False))
    pet.quit_requested.connect(_quit_app)
    tray.show()

    if args.smoke_test_ms > 0:
        QTimer.singleShot(args.smoke_test_ms, _quit_app)

    try:
        return app.exec()
    finally:
        release_single_instance_mutex(mutex_handle)


if __name__ == "__main__":
    raise SystemExit(main())
