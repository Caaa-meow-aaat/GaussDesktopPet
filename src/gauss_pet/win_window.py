"""Zero-dependency Windows Win32 window & single-instance helpers."""

from __future__ import annotations

import ctypes
from ctypes import wintypes
from dataclasses import dataclass
from typing import Iterable, Optional

user32 = ctypes.windll.user32
kernel32 = ctypes.windll.kernel32

GWL_EXSTYLE = -20
WS_EX_TRANSPARENT = 0x00000020
WS_EX_LAYERED = 0x00080000
WS_EX_TOOLWINDOW = 0x00000080

MONITOR_DEFAULTTONEAREST = 2
ERROR_ALREADY_EXISTS = 183

IGNORED_CLASSES = frozenset(
    {
        "Progman",
        "WorkerW",
        "Shell_TrayWnd",
        "Shell_SecondaryTrayWnd",
        "NotifyIconOverflowWindow",
        "Windows.UI.Core.CoreWindow",
        "TopLevelWindowForOverflowXamlIsland",
        "Xaml_WindowedPopupClass",
    }
)


class RECT(ctypes.Structure):
    _fields_ = [
        ("left", wintypes.LONG),
        ("top", wintypes.LONG),
        ("right", wintypes.LONG),
        ("bottom", wintypes.LONG),
    ]


class MONITORINFO(ctypes.Structure):
    _fields_ = [
        ("cbSize", wintypes.DWORD),
        ("rcMonitor", RECT),
        ("rcWork", RECT),
        ("dwFlags", wintypes.DWORD),
    ]


@dataclass(frozen=True)
class WindowRect:
    hwnd: int
    left: int
    top: int
    right: int
    bottom: int
    title: str = ""


def acquire_single_instance_mutex(name: str = "Local\\GaussDesktopPet_SingleInstance") -> Optional[int]:
    """Return mutex handle if this is the sole running instance, else None."""
    try:
        handle = kernel32.CreateMutexW(None, False, name)
        if not handle:
            return None
        if kernel32.GetLastError() == ERROR_ALREADY_EXISTS:
            kernel32.CloseHandle(handle)
            return None
        return int(handle)
    except Exception:
        return None


def release_single_instance_mutex(handle: Optional[int]) -> None:
    if handle:
        try:
            kernel32.CloseHandle(wintypes.HANDLE(handle))
        except Exception:
            pass


def _get_class_name(hwnd: int) -> str:
    buf = ctypes.create_unicode_buffer(256)
    user32.GetClassNameW(wintypes.HWND(hwnd), buf, 256)
    return buf.value


def _get_window_title(hwnd: int) -> str:
    length = user32.GetWindowTextLengthW(wintypes.HWND(hwnd))
    if length <= 0:
        return ""
    buf = ctypes.create_unicode_buffer(length + 1)
    user32.GetWindowTextW(wintypes.HWND(hwnd), buf, length + 1)
    return buf.value


def get_window_rect(hwnd: int) -> Optional[WindowRect]:
    if not hwnd:
        return None
    h = wintypes.HWND(hwnd)
    if not user32.IsWindow(h) or not user32.IsWindowVisible(h) or user32.IsIconic(h):
        return None
    rect = RECT()
    if not user32.GetWindowRect(h, ctypes.byref(rect)):
        return None
    if rect.right <= rect.left or rect.bottom <= rect.top:
        return None
    return WindowRect(
        hwnd=hwnd,
        left=int(rect.left),
        top=int(rect.top),
        right=int(rect.right),
        bottom=int(rect.bottom),
        title=_get_window_title(hwnd),
    )


def is_foreground_fullscreen(ignore_hwnds: Iterable[int] = ()) -> bool:
    """Detect whether the current foreground window covers its entire monitor (game/video/PPT)."""
    try:
        hwnd = int(user32.GetForegroundWindow())
        if not hwnd or hwnd in set(ignore_hwnds):
            return False
        if not user32.IsWindowVisible(wintypes.HWND(hwnd)) or user32.IsIconic(wintypes.HWND(hwnd)):
            return False

        if _get_class_name(hwnd) in IGNORED_CLASSES:
            return False

        rect = RECT()
        if not user32.GetWindowRect(wintypes.HWND(hwnd), ctypes.byref(rect)):
            return False

        hmon = user32.MonitorFromWindow(wintypes.HWND(hwnd), MONITOR_DEFAULTTONEAREST)
        if not hmon:
            return False
        mi = MONITORINFO()
        mi.cbSize = ctypes.sizeof(MONITORINFO)
        if not user32.GetMonitorInfoW(wintypes.HMONITOR(hmon), ctypes.byref(mi)):
            return False

        mon = mi.rcMonitor
        tol = 4
        return bool(
            rect.left <= mon.left + tol
            and rect.top <= mon.top + tol
            and rect.right >= mon.right - tol
            and rect.bottom >= mon.bottom - tol
        )
    except Exception:
        return False


def find_perchable_window_at(
    anchor_x: int,
    feet_y: int,
    ignore_hwnds: Iterable[int] = (),
    snap_distance: int = 48,
) -> Optional[WindowRect]:
    """Find the top-most visible non-maximized window whose top edge is near (anchor_x, feet_y)."""
    ignored = set(int(h) for h in ignore_hwnds if h)
    found: list[WindowRect] = []
    WNDENUMPROC = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

    def _callback(hwnd_val: int, _lparam: int) -> bool:
        if hwnd_val in ignored:
            return True
        h = wintypes.HWND(hwnd_val)
        if not user32.IsWindowVisible(h) or user32.IsIconic(h):
            return True
        if int(user32.GetWindowLongW(h, GWL_EXSTYLE)) & WS_EX_TOOLWINDOW:
            return True
        if _get_class_name(hwnd_val) in IGNORED_CLASSES:
            return True
        title = _get_window_title(hwnd_val)
        if not title:
            return True

        rect = RECT()
        if not user32.GetWindowRect(h, ctypes.byref(rect)):
            return True
        if (rect.right - rect.left) < 220 or (rect.bottom - rect.top) < 140 or rect.top < 80:
            return True

        if rect.left + 20 <= anchor_x <= rect.right - 20 and abs(feet_y - rect.top) <= snap_distance:
            found.append(
                WindowRect(
                    hwnd=int(hwnd_val),
                    left=int(rect.left),
                    top=int(rect.top),
                    right=int(rect.right),
                    bottom=int(rect.bottom),
                    title=title,
                )
            )
            return False
        return True

    try:
        user32.EnumWindows(WNDENUMPROC(_callback), 0)
    except Exception:
        return None
    return found[0] if found else None


def set_click_through(hwnd: int, enabled: bool) -> bool:
    """Toggle OS-level mouse click-through (`WS_EX_TRANSPARENT`) on a layered window."""
    if not hwnd:
        return False
    try:
        h = wintypes.HWND(hwnd)
        ex_style = int(user32.GetWindowLongW(h, GWL_EXSTYLE))
        new_style = (ex_style | WS_EX_LAYERED | WS_EX_TRANSPARENT) if enabled else (ex_style & ~WS_EX_TRANSPARENT)
        user32.SetWindowLongW(h, GWL_EXSTYLE, new_style)
        return True
    except Exception:
        return False
