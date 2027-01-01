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
        "sit_to_loaf": {"frame_count": 50, "fps": 14.5, "loop_mode": "once", "facing": "left"},
        "loaf_loop": {"frame_count": 60, "fps": 9.0, "loop_mode": "loop", "facing": "left"},
        "loaf_to_sit": {"frame_count": 50, "fps": 14.5, "loop_mode": "once", "facing": "left"},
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


def _make_controller(specs: dict[str, dict] | None = None, sprite_px: int = 260) -> PetBehaviorController:
    return PetBehaviorController(
        clip_specs=specs or _full_clip_specs(),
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
    assert 14.0 <= ctrl.eat_remaining <= 18.0
    assert ctrl._fade_duration >= 0.40
    saw_groom = False
    saw_sit = False
    for _ in range(300):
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


def test_bundled_28_clip_pack_clean_and_metadata_free() -> None:
    pack = SpriteAnimationPack(v2_dir=PET_V2_DIR)
    assert len(pack.clip_names) == 28
    for cname in (
        "idle_sit",
        "eat",
        "pounce",
        "watch_up",
        "sit_to_ambush",
        "ambush_loop",
        "ambush_to_sit",
        "ambush_pounce",
        "paw_swat",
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


def test_cat_wand_always_engages_with_longer_sleepy_observe_than_awake() -> None:
    specs = _full_clip_specs()
    sleepy_watches: list[float] = []
    awake_watches: list[float] = []

    for seed in range(60):
        cs = PetBehaviorController(specs, Bounds(0, 0, 1920, 1040), rng=random.Random(seed))
        cs.request_state("bagel_loop", immediate=True)
        cs.set_wand_active(True)
        tx = cs.x + cs.sprite_px * 0.5 - 180.0
        ty = cs.y + cs.sprite_px * 0.45
        for _ in range(20):
            cs.update_wand(tx, ty, 240.0, 0.05)
            cs.step(0.05)
            if cs.wand_phase == "sleepy_watch":
                break
        assert cs.wand_phase == "sleepy_watch"
        assert cs._wand_will_pounce is True
        sleepy_watches.append(cs._wand_watch_timer)

        saw_loaf = False
        for _ in range(300):
            cs.update_wand(tx, ty, 180.0, 0.05)
            cs.step(0.05)
            if cs.state == "loaf_loop":
                saw_loaf = True
            if cs.wand_phase != "sleepy_watch":
                break
        assert saw_loaf is True
        assert cs.wand_phase in ("stalk_chase", "probing_watch", "ambush_hold", "butt_wiggle", "pounce_arc")

        ca = PetBehaviorController(specs, Bounds(0, 0, 1920, 1040), rng=random.Random(seed))
        ca.request_state("idle_sit", immediate=True)
        ca.set_wand_active(True)
        for _ in range(20):
            ca.update_wand(tx, ty, 240.0, 0.05)
            ca.step(0.05)
            if ca.wand_phase == "awake_watch":
                break
        assert ca.wand_phase == "awake_watch"
        assert ca._wand_will_pounce is True
        awake_watches.append(ca._wand_watch_timer)

    assert sum(sleepy_watches) / len(sleepy_watches) > sum(awake_watches) / len(awake_watches) + 1.0


def test_cat_wand_chase_butt_wiggle_pounce_bat_and_fatigue_rest() -> None:
    ctrl = _make_controller()
    ctrl.x = 1200.0
    ctrl.y = ctrl.floor_y()
    ctrl.request_state("idle_sit", immediate=True)
    ctrl.set_wand_active(True)
    base_walk = ctrl.walk_speed_px_per_sec()

    saw_chase = False
    saw_wiggle = False
    min_wiggle_sy = 1.0
    max_wiggle_bob = 0.0
    saw_pounce = False
    saw_bat = False
    saw_land = False
    pounce_count = 0
    prev_phase = ctrl.wand_phase

    for i in range(6000):
        cat_cx = ctrl.x + ctrl.sprite_px * 0.5
        if ctrl.wand_phase in ("idle", "awake_watch"):
            tx = max(100.0, cat_cx - 900.0)
        elif ctrl.wand_phase == "stalk_chase":
            tx = max(100.0, cat_cx - 500.0)
        else:
            tx = ctrl.x + ctrl.sprite_px * (0.62 if ctrl.facing_right else 0.38)
        ty = ctrl.floor_y() + ctrl.sprite_px * 0.42 + (12.0 if i % 2 == 0 else -12.0)

        bat = ctrl.update_wand(tx, ty, 280.0, 0.03)
        if bat is not None:
            saw_bat = True
            assert abs(bat[0]) > 100.0
            assert bat[1] < -100.0

        if ctrl.wand_phase == "stalk_chase":
            saw_chase = True
            assert ctrl.walk_speed_px_per_sec() > base_walk * 1.4
        elif ctrl.wand_phase == "butt_wiggle":
            saw_wiggle = True
            sx, sy, bob_y = ctrl.current_scale_factors()
            assert 0.95 <= sx <= 1.05
            min_wiggle_sy = min(min_wiggle_sy, sy)
            max_wiggle_bob = max(max_wiggle_bob, bob_y)
        elif ctrl.wand_phase == "pounce_arc":
            saw_pounce = True
            if prev_phase != "pounce_arc":
                pounce_count += 1
        prev_phase = ctrl.wand_phase

        ctrl.step(0.03)
        if ctrl.state == "land_to_sit":
            saw_land = True
        if ctrl.tired_cooldown > 0.0 and ctrl.wand_phase == "idle" and ctrl.y >= ctrl.floor_y() - 1.0:
            break

    assert saw_chase is True
    assert saw_wiggle is True
    assert min_wiggle_sy < 0.97 and max_wiggle_bob >= 1.5
    assert saw_pounce is True
    assert saw_bat is True
    assert saw_land is True
    assert 9 <= pounce_count <= 20
    assert 40.0 <= ctrl.tired_cooldown <= 80.0
    assert ctrl.play_stamina <= 0.25

    for _ in range(60):
        ctrl.update_wand(ctrl.x + 80.0, ctrl.y + 80.0, 350.0, 0.05)
        ctrl.step(0.05)
    assert ctrl.wand_phase == "idle"


def test_cat_wand_real_pounce_clip_synchronized_arc_and_zero_double_land() -> None:
    specs = dict(_full_clip_specs())
    specs["pounce"] = {"frame_count": 54, "fps": 26.0, "loop_mode": "once", "facing": "left"}
    ctrl = _make_controller(specs=specs)
    fy = ctrl.floor_y()
    ctrl.x = 1200.0
    ctrl.y = fy
    ctrl.request_state("idle_sit", immediate=True)
    ctrl.set_wand_active(True)

    saw_real_pounce = False
    saw_air_lift = False
    saw_bat = False
    saw_land_to_sit = False
    saw_smooth_end_blend = False
    pounce_count = 0
    prev_state = ctrl.state

    for i in range(8000):
        cat_cx = ctrl.x + ctrl.sprite_px * 0.5
        if ctrl.wand_phase in ("idle", "awake_watch"):
            tx = cat_cx - 320.0
        elif ctrl.wand_phase in ("stalk_chase", "probing_watch"):
            tx = cat_cx - 180.0
        else:
            tx = ctrl.x + ctrl.sprite_px * (0.80 if ctrl.facing_right else 0.20)
        ty = fy + ctrl.sprite_px * 0.30 + (8.0 if i % 2 == 0 else -8.0)

        bat = ctrl.update_wand(tx, ty, 280.0, 0.03)
        if bat is not None:
            saw_bat = True
            assert abs(bat[0]) > 200.0 and bat[1] < -200.0

        ctrl.step(0.03)
        if ctrl.state == "pounce":
            saw_real_pounce = True
            assert ctrl._pounce_sync_clip is True
            if prev_state != "pounce":
                pounce_count += 1
            if ctrl.y < fy - 12.0:
                saw_air_lift = True
            if ctrl._pounce_clip_progress() > 0.49:
                assert ctrl.y == pytest.approx(fy)
        if ctrl.state == "land_to_sit":
            saw_land_to_sit = True
        if prev_state == "pounce" and ctrl.state == "idle_sit":
            assert ctrl._fade_duration >= 0.35
            saw_smooth_end_blend = True
        prev_state = ctrl.state

        if ctrl.tired_cooldown > 0.0 and ctrl.wand_phase == "idle":
            break

    assert saw_real_pounce is True
    assert saw_air_lift is True
    assert saw_bat is True
    assert saw_land_to_sit is False
    assert saw_smooth_end_blend is True
    assert 9 <= pounce_count <= 20
    assert 40.0 <= ctrl.tired_cooldown <= 80.0


def test_cat_wand_live_eye_ear_gaze_tracking_without_body_movement() -> None:
    specs = _full_clip_specs()
    c_sit = PetBehaviorController(specs, Bounds(0, 0, 1920, 1040), rng=random.Random(10))
    c_sit.x = 900.0
    c_sit.y = c_sit.floor_y()
    c_sit.facing_right = False
    c_sit.request_state("idle_sit", immediate=True)
    c_sit.set_wand_active(True)
    x0 = c_sit.x

    for _ in range(15):
        c_sit.update_wand(c_sit.x + 130.0, c_sit.y + 80.0, 220.0, 0.05)
        c_sit.step(0.05)
    assert c_sit.wand_phase == "awake_watch"
    c_sit._wand_watch_timer = 10.0

    def _scrub_to(dx_off: float, dy_off: float) -> int:
        cx = c_sit.x + c_sit.sprite_px * 0.50
        cy = c_sit.y + c_sit.sprite_px * 0.66
        for _ in range(30):
            c_sit.update_wand(cx + dx_off, cy + dy_off, 180.0, 0.05)
            c_sit.step(0.05)
            assert c_sit.x == pytest.approx(x0)
            assert c_sit.facing_right is False
            assert 13 <= c_sit.frame_index <= 46
        return c_sit.frame_index

    assert _scrub_to(+360.0, 0.0) <= 17
    assert 20 <= _scrub_to(0.0, 0.0) <= 26
    assert 34 <= _scrub_to(-320.0, -140.0) <= 42
    assert _scrub_to(-440.0, 0.0) >= 41

    c_loaf = PetBehaviorController(specs, Bounds(0, 0, 1920, 1040), rng=random.Random(10))
    c_loaf.x = 1200.0
    c_loaf.y = c_loaf.floor_y()
    c_loaf.facing_right = False
    c_loaf.request_state("loaf_loop", immediate=True)
    c_loaf.set_wand_active(True)
    c_loaf.wand_phase = "sleepy_watch"
    c_loaf._wand_watch_timer = 10.0

    cx = c_loaf.x + c_loaf.sprite_px * 0.50
    cy = c_loaf.y + c_loaf.sprite_px * 0.66
    for _ in range(25):
        c_loaf.update_wand(cx - 30.0, cy, 120.0, 0.05)
        c_loaf.step(0.05)
        assert 23 <= c_loaf.frame_index <= 45
    f_near = c_loaf.frame_index
    for _ in range(30):
        c_loaf.update_wand(cx - 500.0, cy - 120.0, 180.0, 0.05)
        c_loaf.step(0.05)
        assert 23 <= c_loaf.frame_index <= 45
    assert f_near <= 28 and c_loaf.frame_index >= 40


def test_cat_wand_full_screen_trigger_and_multi_hop_closing_approach() -> None:
    specs = dict(_full_clip_specs())
    specs["pounce"] = {"frame_count": 54, "fps": 26.0, "loop_mode": "once", "facing": "left"}
    ctrl = _make_controller(specs=specs)
    fy = ctrl.floor_y()
    ctrl.x = 1580.0
    ctrl.y = fy
    ctrl.facing_right = False
    ctrl.request_state("idle_sit", immediate=True)
    ctrl.set_wand_active(True)

    target_x = 260.0
    target_y = fy + ctrl.sprite_px * 0.34
    start_x = ctrl.x

    pounce_xs: list[float] = []
    saw_watch = False
    saw_sit_to_loaf = False
    saw_bat = False
    prev_state = ctrl.state

    for i in range(4200):
        tx = target_x + (14.0 if i % 2 == 0 else -14.0)
        ty = target_y + (8.0 if i % 3 == 0 else -8.0)
        bat = ctrl.update_wand(tx, ty, 240.0, 0.03)
        if bat is not None:
            saw_bat = True
        ctrl.step(0.03)

        if ctrl.wand_phase == "awake_watch":
            saw_watch = True
        if ctrl.state == "sit_to_loaf":
            saw_sit_to_loaf = True
        if ctrl.state == "pounce" and prev_state != "pounce":
            pounce_xs.append(ctrl.x)
        assert not (prev_state == "walk_loop" and ctrl.state == "loaf_loop")
        prev_state = ctrl.state
        if saw_bat:
            break

    assert saw_watch is True
    assert saw_sit_to_loaf is True
    assert len(pounce_xs) >= 2
    assert start_x - ctrl.x >= 700.0
    assert saw_bat is True


def test_cat_wand_stow_mid_pounce_hands_off_to_gravity() -> None:
    ctrl = _make_controller()
    fy = ctrl.floor_y()
    ctrl.y = fy - 120.0
    ctrl.wand_active = True
    ctrl.wand_phase = "pounce_arc"
    ctrl.vx = -220.0
    ctrl.vy = -120.0

    ctrl.set_wand_active(False)
    assert ctrl.wand_phase == "idle"
    assert ctrl.falling is True

    for _ in range(120):
        ctrl.step(0.03)
    assert ctrl.falling is False
    assert ctrl.y == pytest.approx(fy)


def test_v8_real_gauss_observe_ambush_pounce_paw_swat_zero_loaf() -> None:
    specs = dict(_full_clip_specs())
    specs["watch_up"] = {"frame_count": 108, "fps": 12.0, "loop_mode": "loop", "facing": "left"}
    specs["sit_to_ambush"] = {"frame_count": 56, "fps": 22.0, "loop_mode": "once", "facing": "left"}
    specs["ambush_loop"] = {"frame_count": 37, "fps": 9.0, "loop_mode": "pingpong", "facing": "left"}
    specs["ambush_to_sit"] = {"frame_count": 56, "fps": 22.0, "loop_mode": "once", "facing": "left"}
    specs["ambush_pounce"] = {"frame_count": 77, "fps": 30.0, "loop_mode": "once", "facing": "left"}
    specs["paw_swat"] = {"frame_count": 67, "fps": 24.0, "loop_mode": "once", "facing": "left"}

    c_watch = PetBehaviorController(specs, Bounds(0, 0, 1920, 1040), rng=random.Random(7))
    c_watch.x = 900.0
    c_watch.y = c_watch.floor_y()
    c_watch.facing_right = False
    c_watch.request_state("idle_sit", immediate=True)
    c_watch.set_wand_active(True)
    x0 = c_watch.x
    for _ in range(15):
        c_watch.update_wand(x0 + 130.0, c_watch.y + 40.0, 220.0, 0.05)
        c_watch.step(0.05)
    assert c_watch.wand_phase == "awake_watch" and c_watch.state == "watch_up"
    c_watch._wand_watch_timer = 15.0

    cx = c_watch.x + c_watch.sprite_px * 0.50
    cy = c_watch.y + c_watch.sprite_px * 0.66
    for _ in range(35):
        c_watch.update_wand(cx, cy - 220.0, 150.0, 0.05)
        c_watch.step(0.05)
        assert c_watch.x == pytest.approx(x0) and c_watch.facing_right is False
    assert 40 <= c_watch.frame_index <= 60
    for _ in range(35):
        c_watch.update_wand(cx + 380.0, cy, 150.0, 0.05)
        c_watch.step(0.05)
    assert c_watch.frame_index >= 75

    seen_states: set[str] = set()
    swat_bats = 0
    pounce_bats = 0
    for seed in range(10):
        ctrl = PetBehaviorController(specs, Bounds(0, 0, 1920, 1040), rng=random.Random(seed))
        fy = ctrl.floor_y()
        ctrl.x = 1200.0
        ctrl.y = fy
        ctrl.facing_right = False
        ctrl.request_state("idle_sit", immediate=True)
        ctrl.set_wand_active(True)

        for i in range(1800):
            torso_x, floor_feet_y = ctrl._torso_pos()
            side = 1.0 if ctrl.facing_right else -1.0
            if ctrl.wand_phase in ("idle", "awake_watch", "ambush_hold", "direct_spring"):
                tx = torso_x + side * 195.0
                ty = floor_feet_y - 115.0 + (8.0 if i % 2 == 0 else -8.0)
            elif ctrl.wand_phase == "pounce_arc":
                tx = ctrl._last_wand_tip_x
                ty = floor_feet_y - 115.0
            else:
                tx = torso_x + side * 72.0
                ty = floor_feet_y - 100.0 + (6.0 if i % 2 == 0 else -6.0)
            bat = ctrl.update_wand(tx, ty, 240.0, 0.03)
            if bat is not None:
                if ctrl.state == "paw_swat":
                    swat_bats += 1
                else:
                    pounce_bats += 1
            ctrl.step(0.03)
            seen_states.add(ctrl.state)
            if "ambush_loop" in seen_states and "paw_swat" in seen_states and pounce_bats >= 1 and swat_bats >= 1:
                break
        if "ambush_loop" in seen_states and "paw_swat" in seen_states and pounce_bats >= 1 and swat_bats >= 1:
            break

    assert "watch_up" in seen_states
    assert "sit_to_ambush" in seen_states
    assert "ambush_loop" in seen_states
    assert "ambush_pounce" in seen_states
    assert "paw_swat" in seen_states
    assert "loaf_loop" not in seen_states
    assert "sit_to_loaf" not in seen_states
    assert "land_to_sit" not in seen_states
    assert pounce_bats >= 1 and swat_bats >= 1


def test_lively_idle_and_sleep_fidget_intervals() -> None:
    ctrl = _make_controller()
    ctrl.request_state("idle_sit", immediate=True)
    assert ctrl.fidget_cooldown <= 10.5
    ctrl.request_state("loaf_loop", immediate=True)
    assert ctrl.fidget_cooldown <= 15.5
    ctrl.request_state("bagel_loop", immediate=True)
    assert ctrl.fidget_cooldown <= 30.5


def _v9_full_specs() -> dict[str, dict]:
    specs = dict(_full_clip_specs())
    specs["watch_up"] = {"frame_count": 108, "fps": 12.0, "loop_mode": "loop", "facing": "left"}
    specs["sit_to_ambush"] = {"frame_count": 56, "fps": 22.0, "loop_mode": "once", "facing": "left"}
    specs["ambush_loop"] = {"frame_count": 37, "fps": 9.0, "loop_mode": "pingpong", "facing": "left"}
    specs["ambush_to_sit"] = {"frame_count": 56, "fps": 22.0, "loop_mode": "once", "facing": "left"}
    specs["ambush_pounce"] = {"frame_count": 77, "fps": 30.0, "loop_mode": "once", "facing": "left"}
    specs["paw_swat"] = {"frame_count": 67, "fps": 24.0, "loop_mode": "once", "facing": "left"}
    return specs


def test_v9_far_distance_continuous_bounding_hops_without_situp() -> None:
    ctrl = _make_controller(specs=_v9_full_specs())
    fy = ctrl.floor_y()
    ctrl.x = 1580.0
    ctrl.y = fy
    ctrl.facing_right = False
    ctrl.request_state("idle_sit", immediate=True)
    ctrl.set_wand_active(True)

    target_x = 220.0
    target_y = fy + ctrl.sprite_px * 0.34
    start_x = ctrl.x

    seen_walk = False
    in_pounce_chain = False
    chain_hops = 0
    situp_breaks_during_far = 0
    saw_bat = False
    prev_state = ctrl.state
    prev_frame = ctrl.frame_index

    for i in range(2500):
        tx = target_x + (10.0 if i % 2 == 0 else -10.0)
        ty = target_y + (6.0 if i % 3 == 0 else -6.0)
        bat = ctrl.update_wand(tx, ty, 240.0, 0.03)
        if bat is not None:
            saw_bat = True
        ctrl.step(0.03)

        if ctrl.state == "walk_loop":
            seen_walk = True
        if ctrl.state == "ambush_pounce":
            if prev_state != "ambush_pounce":
                in_pounce_chain = True
            elif prev_frame >= 38 and ctrl.frame_index <= 12:
                chain_hops += 1
                assert ctrl.prev_state == "ambush_pounce"
                assert ctrl.state_fade < 1.0
        elif in_pounce_chain and abs((ctrl.x + ctrl.sprite_px * 0.5) - target_x) > 260.0:
            situp_breaks_during_far += 1
        prev_state = ctrl.state
        prev_frame = ctrl.frame_index
        if saw_bat:
            break

    assert seen_walk is False
    assert chain_hops >= 3
    assert situp_breaks_during_far == 0
    assert start_x - ctrl.x >= 900.0
    assert saw_bat is True


def test_v9_high_air_repeated_jump_attempts() -> None:
    ctrl = _make_controller(specs=_v9_full_specs())
    fy = ctrl.floor_y()
    ctrl.x = 900.0
    ctrl.y = fy
    ctrl.facing_right = False
    ctrl.request_state("idle_sit", immediate=True)
    ctrl.set_wand_active(True)

    high_x = ctrl.x + ctrl.sprite_px * 0.50 - 90.0
    high_y = fy - 180.0

    max_rise = 0.0
    chain_high_hops = 0
    saw_breather_recover = False
    saw_second_burst_ambush = False
    saw_paw_swat = False
    prev_state = ctrl.state
    prev_frame = ctrl.frame_index

    for i in range(1800):
        tx = high_x + (12.0 if i % 2 == 0 else -12.0)
        ty = high_y + (6.0 if i % 3 == 0 else -6.0)
        ctrl.update_wand(tx, ty, 220.0, 0.03)
        ctrl.step(0.03)

        if ctrl.state == "ambush_pounce":
            max_rise = max(max_rise, ctrl._pounce_extra_rise)
            if prev_state == "ambush_pounce" and prev_frame >= 38 and ctrl.frame_index <= 12:
                chain_high_hops += 1
        if chain_high_hops >= 1 and ctrl.wand_phase == "recover":
            saw_breather_recover = True
            assert ctrl._wand_watch_timer <= 0.75
        if saw_breather_recover and ctrl.state == "sit_to_ambush":
            saw_second_burst_ambush = True
        if ctrl.state == "paw_swat":
            saw_paw_swat = True
        prev_state = ctrl.state
        prev_frame = ctrl.frame_index
        if saw_second_burst_ambush:
            break

    assert 100.0 <= max_rise <= 115.0
    assert chain_high_hops >= 1
    assert saw_breather_recover is True
    assert saw_second_burst_ambush is True
    assert saw_paw_swat is False


def test_v9_fast_wand_frenzy_rapid_direction_switches_and_swat_combos() -> None:
    ctrl_calm = _make_controller(specs=_v9_full_specs())
    fy = ctrl_calm.floor_y()
    ctrl_calm.x = 900.0
    ctrl_calm.y = fy
    ctrl_calm.set_wand_active(True)
    for i in range(40):
        ctrl_calm.update_wand(900.0 - i * 12.0, fy + 100.0, 460.0, 0.03)
        ctrl_calm.step(0.03)
    assert ctrl_calm._is_wand_frenzy() is False

    ctrl = _make_controller(specs=_v9_full_specs())
    ctrl.x = 900.0
    ctrl.y = fy
    ctrl.facing_right = False
    ctrl.request_state("idle_sit", immediate=True)
    ctrl.set_wand_active(True)

    frenzy_seen = False
    facing_flips = 0
    fast_swat_chains = 0
    bats = 0
    prev_facing = ctrl.facing_right
    prev_state = ctrl.state
    prev_frame = ctrl.frame_index

    for i in range(1200):
        side = 1.0 if ((i // 14) % 2 == 0) else -1.0
        torso_x, floor_feet_y = ctrl._torso_pos()
        tx = torso_x + side * 78.0 + (12.0 if i % 2 == 0 else -12.0)
        ty = floor_feet_y - 104.0
        bat = ctrl.update_wand(tx, ty, 960.0, 0.03)
        if bat is not None:
            bats += 1
        ctrl.step(0.03)

        if ctrl._is_wand_frenzy():
            frenzy_seen = True
        if ctrl.facing_right != prev_facing:
            facing_flips += 1
            if ctrl.state == "paw_swat":
                assert ctrl._fade_duration <= 0.11
        if ctrl.state == "paw_swat":
            if prev_state == "paw_swat" and prev_frame >= 33 and ctrl.frame_index <= 10:
                fast_swat_chains += 1
        prev_facing = ctrl.facing_right
        prev_state = ctrl.state
        prev_frame = ctrl.frame_index
        if fast_swat_chains >= 2 and facing_flips >= 2 and bats >= 2:
            break

    assert frenzy_seen is True
    assert fast_swat_chains >= 2
    assert facing_flips >= 2
    assert bats >= 2

    ctrl2 = _make_controller(specs=_v9_full_specs())
    ctrl2.x = 900.0
    ctrl2.y = fy
    ctrl2.facing_right = False
    ctrl2.request_state("idle_sit", immediate=True)
    ctrl2.set_wand_active(True)
    pounce_flips = 0
    prev_f2 = ctrl2.facing_right
    for i in range(1100):
        cat_cx = ctrl2.x + ctrl2.sprite_px * 0.50
        opp = -1.0 if ctrl2.facing_right else 1.0
        tx = max(120.0, min(1800.0, cat_cx + opp * 380.0 + (18.0 if i % 2 == 0 else -18.0)))
        ty = fy + ctrl2.sprite_px * 0.42
        ctrl2.update_wand(tx, ty, 980.0, 0.03)
        ctrl2.step(0.03)
        if ctrl2.state == "ambush_pounce" and ctrl2.facing_right != prev_f2:
            pounce_flips += 1
            assert ctrl2._fade_duration <= 0.11
        prev_f2 = ctrl2.facing_right
        if pounce_flips >= 2:
            break
    assert pounce_flips >= 2


def test_v9_rich_idle_variety_never_repeats_and_stays_silent() -> None:
    ctrl = _make_controller(specs=_v9_full_specs())
    ctrl.request_state("idle_sit", immediate=True)
    ctrl.state_timer = 9999.0

    seen_ids: list[str] = []
    seen_render_clips: set[str] = set()
    prev_id = ""
    for _ in range(3600):
        ctrl.step(0.05)
        assert ctrl.state == "idle_sit"
        if ctrl.render_clip_name == "meow_alert":
            assert ctrl.frame_index <= 18
        if ctrl.render_clip_name == "groom":
            assert ctrl.frame_index <= 21
        cur_id = ctrl._sub_clip_id
        if cur_id and cur_id != prev_id:
            seen_ids.append(cur_id)
            seen_render_clips.add(ctrl.render_clip_name)
        prev_id = cur_id

    assert len(seen_ids) >= 8
    assert len(set(seen_ids)) >= 4
    assert len(seen_render_clips) >= 3
    for a, b in zip(seen_ids, seen_ids[1:]):
        assert a != b

    ctrl.request_state("loaf_loop", immediate=True)
    ctrl.state_timer = 9999.0
    loaf_ids: list[str] = []
    prev_id = ""
    for _ in range(3600):
        ctrl.step(0.05)
        assert ctrl.state == "loaf_loop"
        cur_id = ctrl._sub_clip_id
        if cur_id and cur_id != prev_id:
            loaf_ids.append(cur_id)
        prev_id = cur_id
    assert len(set(loaf_ids)) >= 2
    for a, b in zip(loaf_ids, loaf_ids[1:]):
        assert a != b

    ctrl.request_state("bagel_loop", immediate=True)
    ctrl.state_timer = 9999.0
    sleep_ids: list[str] = []
    prev_id = ""
    for _ in range(4800):
        ctrl.step(0.05)
        assert ctrl.state == "bagel_loop"
        cur_id = ctrl._sub_clip_id
        if cur_id and cur_id != prev_id:
            sleep_ids.append(cur_id)
        prev_id = cur_id
    assert len(set(sleep_ids)) >= 2


def test_v10_true_contact_no_air_punching_and_teasing_whiff() -> None:
    specs = _v9_full_specs()
    ctrl = _make_controller(specs=specs)
    fy = ctrl.floor_y()
    ctrl.x = 1000.0
    ctrl.y = fy
    ctrl.facing_right = False
    ctrl.request_state("idle_sit", immediate=True)
    ctrl.set_wand_active(True)

    torso_x, floor_feet_y = ctrl._torso_pos()
    target_x = torso_x - 195.0
    target_y = floor_feet_y - 110.0

    saw_paw_swat = False
    min_peak_paw_err = 999.0
    for i in range(600):
        ctrl.update_wand(target_x + (6.0 if i % 2 == 0 else -6.0), target_y, 200.0, 0.03)
        ctrl.step(0.03)
        if ctrl.state == "paw_swat":
            saw_paw_swat = True
        if ctrl.state == "ambush_pounce" and 22 <= ctrl.frame_index <= 26:
            paw_x = ctrl.x + 14.0
            min_peak_paw_err = min(min_peak_paw_err, abs(paw_x - target_x))
        if ctrl.state == "ambush_pounce" and ctrl.frame_index >= 35:
            break
    assert saw_paw_swat is False
    assert min_peak_paw_err <= 35.0

    ctrl2 = _make_controller(specs=specs)
    ctrl2.x = 1000.0
    ctrl2.y = fy
    ctrl2.facing_right = False
    ctrl2.set_wand_active(True)
    ctrl2.wand_phase = "paw_swat_play"
    ctrl2._enter_clip("paw_swat", blend_duration=0.0)
    bats = 0
    for _ in range(80):
        bat = ctrl2.update_wand(ctrl2.x + 88.0 - 125.0, fy + 150.0, 260.0, 0.03)
        if bat is not None:
            bats += 1
        ctrl2.step(0.03)
        if ctrl2.state != "paw_swat":
            break
    assert bats == 0


def test_v10_grounded_pounce_zero_floating_glass_shelf() -> None:
    specs = _v9_full_specs()
    c_low = _make_controller(specs=specs)
    fy = c_low.floor_y()
    c_low.x = 1000.0
    c_low.y = fy
    c_low.facing_right = False
    c_low.set_wand_active(True)
    torso_x, floor_feet_y = c_low._torso_pos()
    c_low._last_wand_tip_x = torso_x - 210.0
    c_low._last_wand_tip_y = floor_feet_y - 100.0
    c_low._launch_ambush_pounce(-210.0, c_low._last_wand_tip_y, dy=-80.0, start_frame=0)
    assert c_low._pounce_extra_rise == pytest.approx(0.0)
    for _ in range(90):
        c_low.step(0.03)
        assert c_low.y == pytest.approx(fy)
        if c_low.state != "ambush_pounce":
            break

    c_hi = _make_controller(specs=specs)
    c_hi.x = 1000.0
    c_hi.y = fy
    c_hi.facing_right = False
    c_hi.set_wand_active(True)
    c_hi._last_wand_tip_x = torso_x - 180.0
    c_hi._last_wand_tip_y = floor_feet_y - 240.0
    c_hi._launch_ambush_pounce(-180.0, c_hi._last_wand_tip_y, dy=-220.0, start_frame=0)
    assert 80.0 <= c_hi._pounce_extra_rise <= 115.0
    saw_air_lift = False
    for _ in range(90):
        c_hi.step(0.03)
        if c_hi.state == "ambush_pounce":
            if c_hi.frame_index <= 16 or c_hi.frame_index >= 33:
                assert c_hi.y == pytest.approx(fy)
            if 22 <= c_hi.frame_index <= 27 and c_hi.y < fy - 40.0:
                saw_air_lift = True
        else:
            break
    assert saw_air_lift is True


def test_v10_watch_up_straight_lift_shortcuts_without_sideways_neck_roll() -> None:
    specs = _v9_full_specs()
    c = PetBehaviorController(specs, Bounds(0, 0, 1920, 1040), rng=random.Random(3))
    c.x = 900.0
    c.y = c.floor_y()
    c.facing_right = False
    c.set_wand_active(True)
    c.wand_phase = "awake_watch"
    c._wand_watch_timer = 15.0
    c._enter_clip("watch_up", blend_duration=0.0)
    assert c.frame_index == 0

    eye_x, eye_y = c._eye_pos()
    for _ in range(12):
        c.update_wand(eye_x, eye_y - 210.0, 200.0, 0.03)
        c.step(0.03)
        assert not (15 <= c.frame_index <= 30)
    assert 44 <= c.frame_index <= 56

    for _ in range(8):
        c.update_wand(eye_x, eye_y - 210.0, 60.0, 0.03)
        c.step(0.03)
    for _ in range(12):
        c.update_wand(eye_x, eye_y, 200.0, 0.03)
        c.step(0.03)
        assert not (15 <= c.frame_index <= 30) and not (75 <= c.frame_index <= 95)
    assert c.frame_index <= 6 or c.frame_index >= 101


def test_v10_prey_motion_freeze_hair_trigger_and_non_ambush_mix() -> None:
    specs = _v9_full_specs()
    c = PetBehaviorController(specs, Bounds(0, 0, 1920, 1040), rng=random.Random(11))
    fy = c.floor_y()
    c.x = 1000.0
    c.y = fy
    c.facing_right = False
    c.set_wand_active(True)
    c.wand_phase = "ambush_hold"
    c._wand_watch_timer = 1.0
    c._enter_clip("ambush_loop", blend_duration=0.0)
    tx, ty = c.x - 140.0, fy + 140.0

    for _ in range(100):
        c.update_wand(tx, ty, 0.0, 0.03)
        c.step(0.03)
        assert c.state == "ambush_loop" and c.wand_phase == "ambush_hold"

    launched = False
    for k in range(6):
        c.update_wand(tx - k * 4.0, ty, 140.0, 0.03)
        c.step(0.03)
        if c.state == "ambush_pounce":
            launched = True
            break
    assert launched is True

    direct_count = 0
    ambush_count = 0
    for seed in range(30):
        cm = PetBehaviorController(specs, Bounds(0, 0, 1920, 1040), rng=random.Random(seed))
        cm.x = 1000.0
        cm.y = fy
        cm.facing_right = False
        cm.set_wand_active(True)
        cm._last_wand_tip_x = cm.x - 120.0
        cm._last_wand_tip_y = fy + 120.0
        cm._decide_next_hunt_move(-220.0, -50.0, from_recover=(seed % 2 == 0))
        if cm.wand_phase == "direct_spring":
            direct_count += 1
        elif cm.wand_phase == "ambush_hold":
            ambush_count += 1
    assert direct_count >= 8 and ambush_count >= 5


def test_v11_overhead_wand_triggers_steep_upward_pitched_jump_not_sideways_hop() -> None:
    specs = _v9_full_specs()
    for side_sign, expect_right in ((-1.0, False), (1.0, True)):
        c = _make_controller(specs=specs)
        fy = c.floor_y()
        c.x = 900.0
        c.y = fy
        c.facing_right = not expect_right
        c.set_wand_active(True)
        center_x = c.x + 130.0
        floor_feet_y = fy + 244.0
        c._last_wand_tip_x = center_x + side_sign * 25.0
        c._last_wand_tip_y = floor_feet_y - 245.0
        c._launch_ambush_pounce(side_sign * 25.0, c._last_wand_tip_y, dy=-220.0, start_frame=0)

        assert c.facing_right is expect_right
        assert c._pounce_peak_pitch >= 24.0
        assert abs(c._pounce_dx_total) <= 45.0

        max_abs_pitch = 0.0
        hit_overhead = False
        for _ in range(90):
            bat = c.update_wand(c._last_wand_tip_x, c._last_wand_tip_y, 200.0, 0.025)
            if bat is not None:
                hit_overhead = True
            c.step(0.025)
            if c.state == "ambush_pounce":
                deg = c.current_pitch_deg()
                if c.frame_index <= 13 or c.frame_index >= 34:
                    assert deg == pytest.approx(0.0)
                if 22 <= c.frame_index <= 26:
                    max_abs_pitch = max(max_abs_pitch, abs(deg))
                    if expect_right:
                        assert deg < -15.0
                    else:
                        assert deg > 15.0
            else:
                break
        assert max_abs_pitch >= 22.0
        assert hit_overhead is True


def test_v11_strike_facing_always_matches_wand_side_even_at_close_offsets() -> None:
    specs = _v9_full_specs()
    for init_right, dx_off, expect_right in ((True, -35.0, False), (False, +35.0, True)):
        c = _make_controller(specs=specs)
        fy = c.floor_y()
        c.x = 900.0
        c.y = fy
        c.facing_right = init_right
        c._wand_flip_cooldown = 0.25
        c.set_wand_active(True)
        c._last_wand_tip_x = c.x + 130.0 + dx_off
        c._last_wand_tip_y = fy + 244.0 - 100.0
        c._decide_next_hunt_move(dx_off, -60.0, from_recover=True)
        assert c.state == "paw_swat"
        assert c.facing_right is expect_right

    c2 = _make_controller(specs=specs)
    fy = c2.floor_y()
    c2.x = 900.0
    c2.y = fy
    c2.facing_right = False
    c2.set_wand_active(True)
    c2.wand_phase = "paw_swat_play"
    c2._enter_clip("paw_swat", blend_duration=0.0)
    for _ in range(45):
        c2.update_wand(c2.x + 130.0 + 50.0, fy + 140.0, 200.0, 0.03)
        c2.step(0.03)
        if c2.frame_index >= 28:
            break
    assert c2.facing_right is True


def test_v11_flicker_free_crossfade_preserves_full_alpha_and_pre_flip_facing() -> None:
    specs = _v9_full_specs()
    c = _make_controller(specs=specs)
    fy = c.floor_y()
    c.x = 900.0
    c.y = fy
    c.facing_right = False
    c.set_wand_active(True)
    c._enter_clip("watch_up", blend_duration=0.0)
    c._last_wand_tip_x = c.x + 130.0 + 45.0
    c._last_wand_tip_y = fy + 244.0 - 100.0
    c._decide_next_hunt_move(+45.0, -60.0, from_recover=True)
    assert c.state == "paw_swat"
    assert c.facing_right is True
    assert c.prev_state == "watch_up"
    assert c.prev_facing_right is False

    from PySide6.QtGui import QImage
    from PySide6.QtWidgets import QApplication
    from gauss_pet.pet_widget import GaussPetWindow

    app = QApplication.instance() or QApplication([])
    _ = app
    cfg = PetConfig(pet_enabled=False)
    win = GaussPetWindow(cfg)
    try:
        win.behavior.state = "watch_up"
        win.behavior.frame_index = 0
        win.behavior.facing_right = False
        win.behavior.prev_state = "idle_sit"
        win.behavior.prev_frame_index = 0
        win.behavior.prev_facing_right = False
        win.behavior.state_fade = 0.5

        out = QImage(win.width(), win.height(), QImage.Format.Format_ARGB32_Premultiplied)
        out.fill(0)
        win.render(out)
        alpha = out.pixelColor(142, 195).alpha()
        assert alpha == 255, f"Crossfade alpha dip flicker detected! Got alpha={alpha} instead of 255"
    finally:
        win.shutdown()





