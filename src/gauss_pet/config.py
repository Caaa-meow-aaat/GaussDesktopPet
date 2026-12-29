"""Lightweight configuration and PyInstaller-safe asset path resolution."""

from __future__ import annotations

import json
import os
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional


def get_assets_dir() -> Path:
    """Resolve bundled assets directory both in source checkouts and PyInstaller frozen builds."""
    if getattr(sys, "frozen", False):
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            cand = Path(meipass) / "assets"
            if cand.is_dir():
                return cand
        exe_dir = Path(sys.executable).resolve().parent
        for cand in (exe_dir / "_internal" / "assets", exe_dir / "assets"):
            if cand.is_dir():
                return cand
    return Path(__file__).resolve().parents[2] / "assets"


def get_config_path() -> Path:
    """Store user config under %LOCALAPPDATA% so frozen green folders stay clean & read-only safe."""
    local_app_data = os.environ.get("LOCALAPPDATA")
    if local_app_data:
        return Path(local_app_data) / "GaussDesktopPet" / "config.json"
    return Path.home() / ".gauss_desktop_pet" / "config.json"


ASSETS_DIR = get_assets_dir()
PET_V2_DIR = ASSETS_DIR / "pet_v2"
CONFIG_PATH = get_config_path()


@dataclass
class PetConfig:
    """Persistent user preferences for Gauss Desktop Pet."""

    pet_enabled: bool = True
    pet_size: str = "medium"  # "small" | "medium" | "large"
    pet_roam_enabled: bool = True
    pet_perch_enabled: bool = True
    pet_snap_to_taskbar: bool = True
    pet_fullscreen_autohide: bool = True
    pet_click_through: bool = False
    pet_x: Optional[int] = None
    pet_y: Optional[int] = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_config(path: Optional[Path] = None) -> PetConfig:
    target = path or get_config_path()
    cfg = PetConfig()
    if not target.exists():
        return cfg
    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return cfg
    if not isinstance(raw, dict):
        return cfg
    valid_fields = set(asdict(cfg).keys())
    for key, value in raw.items():
        if key in valid_fields:
            setattr(cfg, key, value)
    return cfg


def save_config(cfg: PetConfig, path: Optional[Path] = None) -> None:
    target = path or get_config_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(cfg.to_dict(), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
