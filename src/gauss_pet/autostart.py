"""Windows user-level autostart helper via HKCU Run registry key (zero admin privileges required)."""

from __future__ import annotations

import sys
from pathlib import Path

RUN_KEY_PATH = r"Software\Microsoft\Windows\CurrentVersion\Run"
APP_VALUE_NAME = "GaussDesktopPet"


def build_autostart_command() -> str:
    """Build the command line registered for Windows user sign-in autostart."""
    if getattr(sys, "frozen", False):
        return f'"{Path(sys.executable).resolve()}"'
    exe = Path(sys.executable).resolve()
    pythonw = exe.with_name("pythonw.exe")
    runner = pythonw if pythonw.is_file() else exe
    return f'"{runner}" -m gauss_pet'


def is_autostart_enabled(value_name: str = APP_VALUE_NAME) -> bool:
    """Return True if the HKCU Run entry is currently registered."""
    if sys.platform != "win32":
        return False
    try:
        import winreg

        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, RUN_KEY_PATH, 0, winreg.KEY_READ) as key:
            val, _ = winreg.QueryValueEx(key, value_name)
            return bool(str(val).strip())
    except OSError:
        return False


def set_autostart_enabled(enabled: bool, value_name: str = APP_VALUE_NAME) -> bool:
    """Enable or disable Windows sign-in autostart cleanly under HKCU."""
    if sys.platform != "win32":
        return False
    try:
        import winreg

        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, RUN_KEY_PATH, 0, winreg.KEY_SET_VALUE) as key:
            if enabled:
                winreg.SetValueEx(key, value_name, 0, winreg.REG_SZ, build_autostart_command())
            else:
                try:
                    winreg.DeleteValue(key, value_name)
                except FileNotFoundError:
                    pass
        return True
    except OSError:
        return False
