"""Unit tests for standalone GaussDesktopPet."""

from __future__ import annotations

import json
import random
from pathlib import Path

import pytest
from PIL import Image, ImageSequence

from gauss_pet.animation_pack import SpriteAnimationPack
from gauss_pet.autostart import build_autostart_command, is_autostart_enabled, set_autostart_enabled
from gauss_pet.config import PET_V2_DIR, PetConfig, load_config, save_config
from gauss_pet.pet_behavior import (
    LIFT_THRESHOLD_PX,
    PET_STATE_COOLDOWN_SEC,
    Bounds,
    PetBehaviorController,
    plan_transition_queue,
)


def _full_clip_specs() -> dict[str, dict]:
    return {
        "idle_sit": {"frame_count": 60, "fps": 9.0, "loop_mode": "loop", "facing": "left"},
        "groom": {"frame_count": 90, "fps": 11.0, "loop_mode": "once", "facing": "left"},
        "sit_to_belly": {"frame_count": 80, "fps": 16.5, "loop_mode": "once", "facing": "left"},
        "belly_loop": {"frame_count": 60, "fps": 9.5, "loop_mode": "loop", "facing": "left"},
        "belly_to_sit": {"frame_count": 80, "fps": 16.5, "loop_mode": "once", "facing": "left"},
        "sit_to_bagel": {"frame_count": 64, "fps": 15.5, "loop_mode": "once", "facing": "left"},
        "bagel_loop": {"frame_count": 62, "fps": 9.0, "loop_mode": "loop", "facing": "left"},
        "bagel_to_sit": {"frame_count": 64, "fps": 15.5, "loop_mode": "once", "facing": "left"},
        "sit_to_stand": {"frame_count": 53, "fps": 18.0, "loop_mode": "once", "facing": "left"},
        "walk_loop": {"frame_count": 30, "fps": 11.5, "loop_mode": "loop", "facing": "left"},
        "stand_to_sit": {"frame_count": 53, "fps": 18.0, "loop_mode": "once", "facing": "left"},
        "drag_dangle": {"frame_count": 60, "fps": 10.0, "loop_mode": "pingpong", "facing": "left"},
        "fall_air": {"frame_count": 5, "fps": 10.0, "loop_mode": "pingpong", "facing": "left"},
        "land_to_sit": {"frame_count": 33, "fps": 28.0, "loop_mode": "once", "facing": "left"},
        "meow_alert": {"frame_count": 60, "fps": 12.0, "loop_mode": "loop", "facing": "left"},
        "eat": {"frame_count": 65, "fps": 13.5, "loop_mode": "loop", "facing": "left"},
        "stretch_yawn": {"frame_count": 73, "fps": 12.5, "loop_mode": "once", "facing": "left"},
        "scratch_ear": {"frame_count": 69, "fps": 13.0, "loop_mode": "once", "facing": "left"},
    }


def _make_controller(sprite_px: int = 260) -> PetBehaviorController:
    return PetBehaviorController(
        clip_specs=_full_clip_specs(),
        screen_bounds=Bounds(0, 0, 1920, 1040),
        sprite_px=sprite_px,
        roam_enabled=True,
        rng=random.Random(42),
    )


def test_transitions_and_adaptive_crossfade() -> None:
    avail = set(_full_clip_specs().keys())
    assert plan_transition_queue("idle_sit", "bagel_loop", avail) == ["sit_to_bagel", "bagel_loop"]
    assert plan_transition_queue("bagel_loop", "walk_loop", avail) == ["bagel_to_sit", "sit_to_stand", "walk_loop"]

    ctrl = _make_controller()
    ctrl.command_action("bagel_loop")
    assert ctrl.state == "sit_to_bagel"
    assert ctrl.state_fade == 0.0
    for _ in range(70):
        ctrl.step(0.1)
    assert ctrl.state == "bagel_loop"
    assert ctrl.resting_still is True


def test_petting_anti_jitter_and_sleep_safety() -> None:
    ctrl = _make_controller()
    switches = 0
    last = ctrl.state
    for _ in range(40):
        ctrl.on_mouse_stroke(35.0, 0.0, 0.05)
        ctrl.step(0.05)
        if ctrl.state != last:
            switches += 1
            last = ctrl.state
    assert switches <= 1
    assert ctrl._pet_state_cooldown > PET_STATE_COOLDOWN_SEC - 3.0

    ctrl2 = _make_controller()
    ctrl2.request_state("bagel_loop", immediate=True)
    for _ in range(30):
        ctrl2.on_mouse_stroke(40.0, 0.0, 0.05)
        ctrl2.on_click_pet()
        ctrl2.step(0.05)
        assert ctrl2.state == "bagel_loop"


def test_grounded_drag_preserves_sleep_and_lift_drops_snappily() -> None:
    ctrl = _make_controller()
    fy = ctrl.floor_y()
    ctrl.y = fy
    ctrl.request_state("belly_loop", immediate=True)
    ctrl.state_timer = 150.0

    ctrl.start_drag()
    ctrl.update_drag_position(ctrl.x - 100.0, fy - 10.0)
    ctrl.end_drag(snap_to_taskbar=True)
    assert ctrl.state == "belly_loop"
    assert ctrl.state_timer == pytest.approx(150.0)

    ctrl.start_drag()
    ctrl.update_drag_position(ctrl.x, fy - (LIFT_THRESHOLD_PX + 260.0))
    assert ctrl.state == "drag_dangle"
    ctrl.end_drag(snap_to_taskbar=True)
    assert ctrl.falling is True
    assert ctrl.state == "fall_air"

    elapsed = 0.0
    land_at = None
    for _ in range(80):
        ctrl.step(0.03)
        elapsed += 0.03
        if ctrl.state == "land_to_sit" and land_at is None:
            land_at = elapsed
    assert land_at is not None and land_at < 0.65
    assert ctrl.state == "idle_sit"


def test_feed_smoothly_finishes_with_groom_then_sit() -> None:
    ctrl = _make_controller()
    ctrl.trigger_feed()
    assert ctrl.state == "eat"
    assert ctrl._fade_duration >= 0.40
    saw_groom = False
    saw_sit = False
    for _ in range(180):
        ctrl.step(0.1)
        if ctrl.state == "groom":
            saw_groom = True
        if saw_groom and ctrl.state == "idle_sit":
            saw_sit = True
    assert saw_groom is True
    assert saw_sit is True
    assert ctrl.state in ("idle_sit", "sit_to_bagel", "sit_to_belly", "bagel_loop", "belly_loop")


def test_config_roundtrip_and_autostart_registry(tmp_path: Path) -> None:
    cfg_path = tmp_path / "config.json"
    cfg = PetConfig(pet_size="large", pet_roam_enabled=False)
    save_config(cfg, cfg_path)
    loaded = load_config(cfg_path)
    assert loaded.pet_size == "large"
    assert loaded.pet_roam_enabled is False

    # Test HKCU autostart toggle using an isolated test registry key name (cleaned up immediately!)
    test_val = "GaussDesktopPet_UnitTest_Temp"
    assert "gauss_pet" in build_autostart_command().lower() or ".exe" in build_autostart_command().lower()
    try:
        assert set_autostart_enabled(True, value_name=test_val) is True
        assert is_autostart_enabled(value_name=test_val) is True
        assert set_autostart_enabled(False, value_name=test_val) is True
        assert is_autostart_enabled(value_name=test_val) is False
    finally:
        set_autostart_enabled(False, value_name=test_val)


def test_bundled_21_clip_pack_clean_and_metadata_free() -> None:
    pack = SpriteAnimationPack(v2_dir=PET_V2_DIR)
    assert len(pack.clip_names) == 21
    for cname in (
        "idle_sit",
        "eat",
        "loaf_loop",
        "sit_to_loaf",
        "loaf_to_sit",
        "bagel_loop",
        "belly_loop",
        "stretch_yawn",
        "scratch_ear",
        "walk_loop",
    ):
        assert pack.has_clip(cname)

    # Privacy check: zero EXIF / XMP / GPS metadata in any bundled asset!
    for img_path in list(PET_V2_DIR.glob("*.webp")) + [PET_V2_DIR.parent / "gauss_icon.png"]:
        with Image.open(img_path) as im:
            info = im.info or {}
            assert "exif" not in info, f"EXIF found in {img_path.name}"
            assert "xmp" not in info, f"XMP found in {img_path.name}"
            assert len(list(ImageSequence.Iterator(im))) >= 1


def test_feline_circadian_clock_and_loaf_alert_rest() -> None:
    specs = dict(_full_clip_specs())
    specs["sit_to_loaf"] = {"frame_count": 60, "fps": 14.0, "loop_mode": "once", "facing": "left"}
    specs["loaf_loop"] = {"frame_count": 60, "fps": 9.0, "loop_mode": "loop", "facing": "left"}
    specs["loaf_to_sit"] = {"frame_count": 60, "fps": 14.0, "loop_mode": "once", "facing": "left"}

    ctrl_pm = PetBehaviorController(specs, Bounds(0, 0, 1920, 1040), rng=random.Random(1), clock_fn=lambda: 14)
    ctrl_night = PetBehaviorController(specs, Bounds(0, 0, 1920, 1040), rng=random.Random(1), clock_fn=lambda: 2)
    assert ctrl_pm._circadian_phase() == "afternoon_nap"
    assert ctrl_night._circadian_phase() == "deep_night"

    night_poses = [ctrl_night._choose_sleep_pose() for _ in range(200)]
    pm_poses = [ctrl_pm._choose_sleep_pose() for _ in range(200)]
    assert night_poses.count("bagel_loop") > night_poses.count("belly_loop")
    assert pm_poses.count("belly_loop") > pm_poses.count("bagel_loop")

    ctrl_pm.request_state("loaf_loop", immediate=True)
    for _ in range(60):
        ctrl_pm.step(0.1)
    assert not any(p.kind == "zzz" for p in ctrl_pm.particles)

