"""Pure realistic cat behavior engine (no audio/listener, no human speech bubbles, silky transitions)."""

from __future__ import annotations

import math
import random
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Callable, Optional

PET_SIZE_MAP: dict[str, int] = {
    "small": 200,
    "medium": 260,
    "large": 330,
}

# Must lift Gauss >= 36px off the taskbar/window before waking her into mid-air dangling & drop landing
LIFT_THRESHOLD_PX = 36.0

# Snappy desktop gravity paired with 28fps touchdown landing recovery
DROP_GRAVITY_PX_S2 = 2200.0
DROP_TERMINAL_VY = 1050.0
DROP_INITIAL_VY = 160.0

# Petting anti-jitter cooldowns
PET_STATE_COOLDOWN_SEC = 20.0
PET_HEART_COOLDOWN_SEC = 1.6

DIRECTED_EDGES: dict[str, list[tuple[str, Optional[str]]]] = {
    "idle_sit": [
        ("groom", None),
        ("meow_alert", None),
        ("eat", "sit_to_eat"),
        ("watch_up", None),
        ("paw_swat", None),
        ("ambush_loop", "sit_to_ambush"),
        ("ambush_pounce", "sit_to_ambush"),
        ("pounce", None),
        ("stretch_yawn", None),
        ("scratch_ear", None),
        ("belly_loop", "sit_to_belly"),
        ("bagel_loop", "sit_to_bagel"),
        ("loaf_loop", "sit_to_loaf"),
        ("walk_loop", "sit_to_stand"),
    ],
    "watch_up": [
        ("idle_sit", None),
        ("paw_swat", None),
        ("ambush_loop", "sit_to_ambush"),
        ("walk_loop", "sit_to_stand"),
        ("belly_loop", "sit_to_belly"),
        ("bagel_loop", "sit_to_bagel"),
        ("loaf_loop", "sit_to_loaf"),
    ],
    "paw_swat": [("idle_sit", None), ("watch_up", None)],
    "ambush_loop": [
        ("idle_sit", "ambush_to_sit"),
        ("watch_up", "ambush_to_sit"),
        ("ambush_pounce", None),
    ],
    "ambush_pounce": [("idle_sit", None), ("watch_up", None)],
    "groom": [("idle_sit", None)],
    "meow_alert": [("idle_sit", None)],
    "pounce": [("idle_sit", None)],
    "eat": [("idle_sit", "eat_to_sit"), ("groom", "eat_to_sit")],
    "stretch_yawn": [("idle_sit", None)],
    "scratch_ear": [("idle_sit", None)],
    "belly_loop": [("idle_sit", "belly_to_sit")],
    "bagel_loop": [("idle_sit", "bagel_to_sit")],
    "loaf_loop": [("idle_sit", "loaf_to_sit")],
    "walk_loop": [("idle_sit", "stand_to_sit")],
    "drag_dangle": [
        ("fall_air", None),
        ("idle_sit", None),
    ],
    "fall_air": [("idle_sit", "land_to_sit")],
}

TRANSITION_CLIPS = frozenset(
    {
        "sit_to_belly",
        "belly_to_sit",
        "sit_to_bagel",
        "bagel_to_sit",
        "sit_to_loaf",
        "loaf_to_sit",
        "sit_to_ambush",
        "ambush_to_sit",
        "sit_to_stand",
        "stand_to_sit",
        "sit_to_eat",
        "eat_to_sit",
        "land_to_sit",
    }
)

DEEP_SLEEP_STATES = frozenset({"belly_loop", "bagel_loop"})
ALERT_REST_STATES = frozenset({"loaf_loop"})
SLEEP_STATES = DEEP_SLEEP_STATES | ALERT_REST_STATES
ONE_SHOT_ACTIONS = frozenset({"groom", "stretch_yawn", "scratch_ear", "meow_alert"})


@dataclass
class FloatingParticle:
    kind: str  # "heart" | "zzz"
    x: float
    y: float
    vx: float
    vy: float
    age: float = 0.0
    lifetime: float = 1.6


@dataclass
class Bounds:
    left: int
    top: int
    right: int
    bottom: int


def plan_transition_queue(
    current_state: str,
    target_state: str,
    available_clips: set[str],
) -> list[str]:
    """Compute shortest clip sequence (including bridge transitions) from current to target state."""
    if target_state not in available_clips:
        return []
    if current_state == target_state:
        return [target_state]

    start = current_state if current_state in DIRECTED_EDGES else "idle_sit"
    if start not in DIRECTED_EDGES:
        return [target_state]

    queue: deque[tuple[str, list[str]]] = deque([(start, [])])
    visited: set[str] = {start}
    while queue:
        node, path = queue.popleft()
        for nxt, bridge in DIRECTED_EDGES.get(node, []):
            if nxt in visited:
                continue
            step_clips = list(path)
            if bridge and bridge in available_clips:
                step_clips.append(bridge)
            if nxt == target_state:
                step_clips.append(target_state)
                return step_clips
            if nxt in available_clips or nxt == "idle_sit":
                visited.add(nxt)
                queue.append((nxt, step_clips))

    return [target_state]


class PetBehaviorController:
    """Chill real-cat daily rhythm, seamless adaptive crossfades, sleep-safe drag, and anti-jitter petting."""

    def __init__(
        self,
        clip_specs: dict[str, dict[str, Any]],
        screen_bounds: Bounds,
        sprite_px: int = 260,
        roam_enabled: bool = True,
        rng: Optional[random.Random] = None,
        clock_fn: Optional[Callable[[], int]] = None,
    ) -> None:
        self.clip_specs: dict[str, dict[str, Any]] = dict(clip_specs) or {
            "idle_sit": {"frame_count": 1, "fps": 9.0, "loop_mode": "loop", "facing": "left"}
        }
        self.screen = screen_bounds
        self.sprite_px = int(sprite_px)
        self.roam_enabled = bool(roam_enabled)
        self.rng = rng or random.Random()
        self._clock_fn: Callable[[], int] = clock_fn or (lambda: datetime.now().hour)

        self.x: float = float(max(screen_bounds.left + 20, screen_bounds.right - sprite_px - 24))
        self.y: float = float(screen_bounds.bottom - sprite_px + 16)
        self.vx: float = 0.0
        self.vy: float = 0.0

        self.state: str = self._pick_valid("idle_sit")
        self.prev_state: Optional[str] = None
        self.prev_frame_index: int = 0
        self.prev_facing_right: bool = False
        self.state_fade: float = 1.0
        self._fade_duration: float = 0.14
        self._transition_queue: deque[str] = deque()
        self.clip_time: float = 0.0
        self.frame_index: int = 0
        self.facing_right: bool = False

        self._walk_ramp: float = 0.0
        self._walk_stopping: bool = False
        self._walk_stop_elapsed: float = 0.0
        self._walk_stop_target: Optional[str] = None

        self.resting_still: bool = True
        self.fidget_cooldown: float = self.rng.uniform(4.0, 10.0)
        self.playing_fidget_cycle: bool = False
        self._just_woke_up: bool = False
        self._recently_petted: bool = False
        self._just_ate: bool = False
        self._just_walked: bool = False
        self._relocate_to_sleep: bool = False

        self.state_timer: float = self.rng.uniform(30.0, 65.0)
        self.eat_remaining: float = 0.0
        self.feed_bowl_remaining: float = 0.0

        self.dragging: bool = False
        self.lifted_during_drag: bool = False
        self.max_drag_lift_px: float = 0.0
        self._drag_started_sleeping: bool = False
        self.falling: bool = False

        self.perch_bounds: Optional[Bounds] = None

        self.breath_phase: float = 0.0
        self.spring_squash: float = 0.0
        self.spring_vel: float = 0.0

        self._stroke_accum: float = 0.0
        self._stroke_decay_timer: float = 0.0
        self._happy_streak: int = 0
        self._pet_state_cooldown: float = 0.0
        self._pet_heart_cooldown: float = 0.0

        self.wand_active: bool = False
        self.wand_phase: str = "idle"
        self.play_stamina: float = 1.0
        self.tired_cooldown: float = 0.0
        self._wand_ignore_cooldown: float = 0.0
        self._wand_will_pounce: bool = False
        self._wand_watch_timer: float = 0.0
        self._wand_interest: float = 0.0
        self._wand_idle_seconds: float = 0.0
        self._wand_still_chase_seconds: float = 0.0
        self._pounce_batted: bool = False
        self._pounce_sync_clip: bool = False
        self._pounce_is_probe: bool = False
        self._pounce_base_x: float = 0.0
        self._pounce_dx_total: float = 0.0
        self._pounce_extra_rise: float = 0.0
        self._butt_wiggle_phase: float = 0.0
        self._butt_wiggle_elapsed: float = 0.0
        self._wand_flip_cooldown: float = 0.0
        self._gaze_frame_f: float = 24.0
        self._gaze_wiggle_t: float = 0.0
        self._watch_ring_u: float = 0.0
        self._swat_hit_1: bool = False
        self._swat_hit_2: bool = False
        self._stalk_burst_timer: float = 0.0
        self._play_speed_mult: float = 1.0
        self._pending_tired_rest: bool = False

        self.particles: list[FloatingParticle] = []
        self._zzz_timer: float = 0.0

    @property
    def available_clips(self) -> set[str]:
        return set(self.clip_specs.keys())

    def _pick_valid(self, preferred: str, fallback: str = "idle_sit") -> str:
        if preferred in self.clip_specs:
            return preferred
        if fallback in self.clip_specs:
            return fallback
        return next(iter(self.clip_specs))

    def _clip_meta(self, clip_name: str) -> dict[str, Any]:
        return self.clip_specs.get(
            clip_name,
            {"frame_count": 1, "fps": 12.0, "loop_mode": "loop", "facing": "left"},
        )

    def _is_multi_frame(self, clip_name: str) -> bool:
        return int(self._clip_meta(clip_name).get("frame_count", 1)) > 1

    def _blend_duration_for(self, from_state: str, to_state: str) -> float:
        if from_state == "fall_air" and to_state == "land_to_sit":
            return 0.06
        if from_state == "ambush_loop" and to_state == "ambush_pounce":
            return 0.06
        if from_state == "ambush_pounce" and to_state in ("idle_sit", "watch_up"):
            return 0.14
        if from_state in ("idle_sit", "watch_up", "paw_swat") and to_state in ("idle_sit", "watch_up", "paw_swat", "sit_to_ambush"):
            return 0.11
        if from_state == "loaf_loop" and to_state == "pounce":
            return 0.08
        if from_state == "pounce" and to_state == "idle_sit":
            return 0.38
        if to_state in ("fall_air", "drag_dangle"):
            return 0.09
        if (to_state == "eat" and "sit_to_eat" not in self.clip_specs) or (
            from_state == "eat" and "eat_to_sit" not in self.clip_specs
        ):
            return 0.45
        if from_state in TRANSITION_CLIPS or to_state in TRANSITION_CLIPS:
            return 0.13
        return 0.14

    def _enter_clip(self, clip_name: str, blend_duration: Optional[float] = None) -> None:
        resolved = self._pick_valid(clip_name)
        if resolved == self.state:
            return
        prev = self.state
        was_deep_sleep = prev in DEEP_SLEEP_STATES or prev in ("belly_to_sit", "bagel_to_sit")
        was_walk = prev in ("walk_loop", "stand_to_sit")
        dur = self._blend_duration_for(prev, resolved) if blend_duration is None else max(0.0, float(blend_duration))
        if dur > 0.005:
            self.prev_state = prev
            self.prev_frame_index = self.frame_index
            self.prev_facing_right = self.facing_right
            self.state_fade = 0.0
            self._fade_duration = dur
        else:
            self.prev_state = None
            self.prev_facing_right = self.facing_right
            self.state_fade = 1.0
            self._fade_duration = 0.14

        self.state = resolved
        self.clip_time = 0.0
        fc_res = int(self._clip_meta(resolved).get("frame_count", 1))
        if self.wand_active and self.wand_phase != "idle" and resolved == "watch_up" and fc_res >= 20:
            self._watch_ring_u = 0.0
            self.frame_index = 0
        elif self.wand_active and self.wand_phase != "idle" and resolved == "loaf_loop" and fc_res >= 26:
            self._gaze_frame_f = 24.0
            self.frame_index = 24
        elif self.wand_active and self.wand_phase != "idle" and resolved == "idle_sit" and fc_res >= 25:
            self._gaze_frame_f = 23.0
            self.frame_index = 23
        else:
            self.frame_index = 0

        if resolved == "walk_loop":
            self._walk_ramp = 0.0
            self._walk_stopping = False
            self._walk_stop_elapsed = 0.0
            self._walk_stop_target = None
        else:
            self._walk_stopping = False
            self._walk_stop_elapsed = 0.0
            self._walk_stop_target = None

        if resolved in SLEEP_STATES:
            self.resting_still = True
            self.playing_fidget_cycle = False
            self.fidget_cooldown = (
                self.rng.uniform(14.0, 30.0) if resolved in DEEP_SLEEP_STATES else self.rng.uniform(7.0, 15.0)
            )
        elif resolved == "idle_sit":
            self.resting_still = True
            self.playing_fidget_cycle = False
            self.fidget_cooldown = self.rng.uniform(4.0, 10.0)
            if was_deep_sleep:
                self._just_woke_up = True
            if was_walk:
                self._just_walked = True
        else:
            self.resting_still = False
            self.playing_fidget_cycle = False

    def _begin_planned_transition(self, target_state: str, blend_duration: Optional[float] = None) -> None:
        resolved = self._pick_valid(target_state)
        self._transition_queue.clear()
        plan = plan_transition_queue(self.state, resolved, self.available_clips)
        if not plan:
            self._enter_clip(resolved, blend_duration=blend_duration)
            return
        first = plan[0]
        for rest in plan[1:]:
            self._transition_queue.append(rest)
        self._enter_clip(first, blend_duration=blend_duration)

    def request_state(self, target_state: str, immediate: bool = False) -> None:
        resolved = self._pick_valid(target_state)
        if immediate:
            self._walk_stopping = False
            self._walk_stop_target = None
            self._transition_queue.clear()
            self._enter_clip(resolved, blend_duration=0.12)
            return

        if (
            self.state == "walk_loop"
            and resolved != "walk_loop"
            and "stand_to_sit" in self.clip_specs
            and self._is_multi_frame("walk_loop")
        ):
            self._walk_stopping = True
            self._walk_stop_elapsed = 0.0
            self._walk_stop_target = resolved
            return

        self._walk_stopping = False
        self._walk_stop_target = None
        self._begin_planned_transition(resolved)

    def floor_y(self) -> float:
        pad = int(round(self.sprite_px * (16.0 / 260.0)))
        if self.perch_bounds is not None:
            return float(self.perch_bounds.top - self.sprite_px + pad)
        return float(self.screen.bottom - self.sprite_px + pad)

    def horizontal_limits(self) -> tuple[float, float]:
        margin = int(round(self.sprite_px * 0.12))
        if self.perch_bounds is not None:
            left = float(self.perch_bounds.left - margin)
            right = float(max(left, self.perch_bounds.right - self.sprite_px + margin))
            return left, right
        left = float(self.screen.left - margin)
        right = float(max(left, self.screen.right - self.sprite_px + margin))
        return left, right

    def update_screen_bounds(self, bounds: Bounds, sprite_px: Optional[int] = None) -> None:
        self.screen = bounds
        if sprite_px is not None:
            old_bottom = self.y + self.sprite_px
            self.sprite_px = int(sprite_px)
            self.y = old_bottom - self.sprite_px
        self._clamp_to_surface()

    def _clamp_to_surface(self) -> None:
        left, right = self.horizontal_limits()
        self.x = max(left, min(right, self.x))
        if not self.dragging and not self.falling:
            self.y = self.floor_y()

    def set_perch(self, bounds: Optional[Bounds], preserve_state: bool = False) -> None:
        if bounds is None and self.perch_bounds is not None:
            self.perch_bounds = None
            if self.y < self.floor_y() - LIFT_THRESHOLD_PX:
                self.falling = True
                self.vy = DROP_INITIAL_VY
                self._transition_queue.clear()
                self._enter_clip(self._pick_valid("fall_air", "idle_sit"), blend_duration=0.09)
            else:
                self.y = self.floor_y()
            return
        self.perch_bounds = bounds
        if bounds is not None:
            self.falling = False
            self.vy = 0.0
            left, right = self.horizontal_limits()
            self.x = max(left, min(right, self.x))
            self.y = self.floor_y()
            if not (preserve_state and self.state in SLEEP_STATES):
                self._settle_quietly_on_surface()

    def _circadian_phase(self) -> str:
        """Real feline crepuscular rhythm: active dawn/dusk, sleepy afternoon & deep night."""
        hour = int(self._clock_fn()) % 24
        if (6 <= hour < 10) or (17 <= hour < 22):
            return "crepuscular"
        if 12 <= hour < 17:
            return "afternoon_nap"
        if hour >= 23 or hour < 6:
            return "deep_night"
        return "calm"

    def _choose_sleep_pose(self) -> str:
        phase = self._circadian_phase()
        if phase == "deep_night":
            weighted = [("bagel_loop", 0.72), ("belly_loop", 0.28)]
        elif phase == "afternoon_nap":
            weighted = [("belly_loop", 0.62), ("bagel_loop", 0.38)]
        else:
            weighted = [("bagel_loop", 0.55), ("belly_loop", 0.45)]
        avail = [(s, w) for s, w in weighted if s in self.clip_specs]
        if not avail:
            return self._pick_valid("loaf_loop", "idle_sit")
        poses, weights = zip(*avail)
        return self.rng.choices(poses, weights=weights, k=1)[0]

    def trigger_feed(self) -> None:
        self.wand_phase = "idle"
        self._pounce_sync_clip = False
        self._play_speed_mult = 1.0
        self.eat_remaining = self.rng.uniform(14.0, 18.0)
        if "eat" in self.clip_specs:
            self.feed_bowl_remaining = 0.0
            self.request_state("eat")
        else:
            self.feed_bowl_remaining = self.eat_remaining
            self.request_state("groom" if "groom" in self.clip_specs else "idle_sit")
        self.spawn_particles("heart", count=2)

    # ---- Real-Cat Feather Wand Play & Stamina System ----

    def set_wand_active(self, active: bool) -> None:
        self.wand_active = bool(active)
        self._wand_idle_seconds = 0.0
        self._wand_interest = 0.0
        self._wand_still_chase_seconds = 0.0
        if not self.wand_active:
            was_pounce = self.wand_phase == "pounce_arc"
            was_chase = self.wand_phase == "stalk_chase"
            self.wand_phase = "idle"
            self._pounce_sync_clip = False
            self._play_speed_mult = 1.0
            self._pending_tired_rest = False
            if was_pounce and self.y < self.floor_y() - 4.0:
                self.falling = True
                if self.state in ("pounce", "ambush_pounce"):
                    self._enter_clip(self._pick_valid("fall_air", "drag_dangle"), blend_duration=0.09)
            elif self.state in ("ambush_loop", "sit_to_ambush"):
                self.request_state("idle_sit")
            elif self.state == "watch_up":
                self._enter_clip(self._pick_valid("idle_sit"), blend_duration=0.14)
            elif was_chase and self.state == "walk_loop":
                self.request_state("idle_sit")

    def _face_wand_smoothly(self, dx: float, deadzone: float = 48.0, blend: bool = True) -> None:
        if abs(dx) <= deadzone or self._wand_flip_cooldown > 0.0:
            return
        want_right = dx > 0.0
        if want_right != self.facing_right:
            if blend and self.state_fade >= 0.85:
                self.prev_state = self.state
                self.prev_frame_index = self.frame_index
                self.prev_facing_right = self.facing_right
                self.state_fade = 0.0
                self._fade_duration = 0.16
            self.facing_right = want_right
            self._wand_flip_cooldown = 0.28

    def _wand_detect_range(self) -> float:
        return max(2400.0, float(self.screen.right - self.screen.left) * 1.25)

    def _has_real_ambush_kit(self) -> bool:
        return (
            "ambush_loop" in self.clip_specs
            and "sit_to_ambush" in self.clip_specs
            and "ambush_pounce" in self.clip_specs
        )

    def _gaze_tracking_active(self) -> bool:
        return (
            self.wand_active
            and self.wand_phase in ("sleepy_watch", "awake_watch", "probing_watch", "recover", "butt_wiggle")
            and self.state in ("watch_up", "loaf_loop", "idle_sit")
            and not self._transition_queue
        )

    def _update_watch_gaze(self, dx: float, dy: float, speed_px_s: float, dt: float) -> None:
        if not self._gaze_tracking_active():
            return
        fc = int(self._clip_meta(self.state).get("frame_count", 1))
        if fc < 20:
            return

        self._gaze_wiggle_t += dt * (5.2 if speed_px_s >= 42.0 else 1.8)

        if self.state == "watch_up":
            rel_dx = -dx if self.facing_right else dx
            up_ratio = max(0.0, min(1.0, (-dy - 25.0) / 220.0))
            side = max(-1.0, min(1.0, rel_dx / 380.0))

            if up_ratio >= 0.24:
                target_u = (0.46 + side * 0.13) if side <= 0.0 else (0.46 + side * 0.17)
            else:
                if side < -0.12:
                    target_u = (-side) * 0.22
                elif side > 0.12:
                    target_u = 1.0 - side * 0.20
                else:
                    target_u = 0.0

            if speed_px_s >= 35.0:
                target_u = (target_u + math.sin(self._gaze_wiggle_t) * 0.014) % 1.0
            delta = (target_u - self._watch_ring_u + 0.5) % 1.0 - 0.5
            max_step = 0.40 * dt
            self._watch_ring_u = (self._watch_ring_u + max(-max_step, min(max_step, delta))) % 1.0
            self.frame_index = max(0, min(fc - 1, int(round(self._watch_ring_u * (fc - 1)))))
            return

        if self.state == "idle_sit":
            rel_dx = -dx if self.facing_right else dx
            is_high = dy < -45.0
            if rel_dx > 48.0:
                t = min(1.0, (rel_dx - 48.0) / 380.0)
                target = 23.0 - 9.0 * t
            elif rel_dx >= -48.0:
                target = 26.0 if is_high else 23.0
            else:
                t = min(1.0, (-rel_dx - 48.0) / 420.0)
                target = (27.0 + 12.0 * t) if is_high else (27.0 + 18.0 * t)

            if speed_px_s >= 42.0:
                target += math.sin(self._gaze_wiggle_t) * 1.1
            target = max(13.0, min(float(min(46, fc - 1)), target))
            if self._gaze_frame_f < 12.0 or self._gaze_frame_f > 48.0:
                self._gaze_frame_f = 23.0
            max_step = 26.0 * dt
            self._gaze_frame_f += max(-max_step, min(max_step, target - self._gaze_frame_f))
            self.frame_index = max(0, min(fc - 1, int(round(self._gaze_frame_f))))
            return

        if self.state == "loaf_loop":
            if self.wand_phase == "butt_wiggle":
                target = 24.0
                max_step = 34.0 * dt
            else:
                self._face_wand_smoothly(dx, deadzone=75.0)
                fwd = abs(dx)
                elev = max(0.0, -dy)
                t_side = min(1.0, max(0.0, (fwd - 38.0) / 480.0))
                t_up = min(1.0, elev / 260.0) * 0.25
                target = 24.0 + 20.0 * min(1.0, t_side * 0.85 + t_up)
                if speed_px_s >= 42.0:
                    target += math.sin(self._gaze_wiggle_t) * 1.4
                max_step = 24.0 * dt

            target = max(23.0, min(float(min(45, fc - 1)), target))
            if self._gaze_frame_f < 22.0 or self._gaze_frame_f > 47.0:
                self._gaze_frame_f = 24.0
            self._gaze_frame_f += max(-max_step, min(max_step, target - self._gaze_frame_f))
            self.frame_index = max(0, min(fc - 1, int(round(self._gaze_frame_f))))

    def _begin_ambush_or_crouch(self, dx: float, is_followup: bool = False) -> None:
        self._play_speed_mult = 1.0
        self._face_wand_smoothly(dx, deadzone=46.0)
        if self._has_real_ambush_kit():
            self.wand_phase = "ambush_hold"
            self._wand_watch_timer = self.rng.uniform(0.55, 1.05) if is_followup else self.rng.uniform(1.15, 2.15)
            if self.state != "ambush_loop":
                self.request_state("ambush_loop")
        else:
            self.wand_phase = "probing_watch"
            self._wand_watch_timer = self.rng.uniform(0.35, 0.65)
            crouch = "loaf_loop" if "loaf_loop" in self.clip_specs else "idle_sit"
            if self.state != crouch:
                self.request_state(crouch)

    def _launch_ambush_pounce(self, dx: float, tip_y: float) -> None:
        self.wand_phase = "pounce_arc"
        self._pounce_batted = False
        self._play_speed_mult = 1.0
        is_probe = abs(dx) > 260.0
        self._pounce_is_probe = is_probe
        stamina_cost = self.rng.uniform(0.11, 0.14) if is_probe else self.rng.uniform(0.16, 0.20)
        self.play_stamina = max(0.0, self.play_stamina - stamina_cost)
        self._transition_queue.clear()

        self._pounce_sync_clip = True
        leap_dir = 1.0 if self.facing_right else -1.0
        self._pounce_base_x = self.x
        if is_probe:
            leap_dist = max(210.0, min(320.0, abs(dx) * 0.74))
            paw_floor_y = self.floor_y() + self.sprite_px * 0.42
            self._pounce_extra_rise = max(26.0, min(85.0, (paw_floor_y - float(tip_y)) * 0.50))
        else:
            leap_dist = max(95.0, min(235.0, abs(dx) * 0.92))
            paw_floor_y = self.floor_y() + self.sprite_px * 0.42
            self._pounce_extra_rise = max(22.0, min(145.0, paw_floor_y - float(tip_y) - 18.0))
        left, right = self.horizontal_limits()
        target_x = max(left, min(right, self.x + leap_dir * leap_dist))
        self._pounce_dx_total = target_x - self.x
        self.vx = 0.0
        self.vy = 0.0
        self.impulse_bounce(0.04)
        self._enter_clip("ambush_pounce", blend_duration=0.06)

    def _decide_next_hunt_move(self, dx: float, dy: float = 0.0, from_recover: bool = False, just_watched_in_loaf: bool = False) -> None:
        _ = dy
        if from_recover and abs(dx) <= 220.0 and "paw_swat" in self.clip_specs and self._is_multi_frame("paw_swat"):
            self._face_wand_smoothly(dx, deadzone=42.0)
            self.wand_phase = "paw_swat_play"
            self._swat_hit_1 = False
            self._swat_hit_2 = False
            self._play_speed_mult = 1.0
            self.play_stamina = max(0.0, self.play_stamina - self.rng.uniform(0.13, 0.17))
            self._transition_queue.clear()
            self._enter_clip("paw_swat", blend_duration=0.11)
            return

        if abs(dx) > 840.0 and self.roam_enabled and "walk_loop" in self.clip_specs:
            self.wand_phase = "stalk_chase"
            self._play_speed_mult = 1.65
            self._stalk_burst_timer = self.rng.uniform(1.2, 1.9)
            self._wand_still_chase_seconds = 0.0
            self._face_wand_smoothly(dx, deadzone=48.0)
            self.request_state("walk_loop")
            return

        if not self._has_real_ambush_kit() and just_watched_in_loaf and self.state == "loaf_loop" and not self._transition_queue:
            self._face_wand_smoothly(dx, deadzone=48.0)
            self.wand_phase = "butt_wiggle"
            self._wand_watch_timer = self.rng.uniform(0.36, 0.52)
            self._butt_wiggle_phase = 0.0
            self._butt_wiggle_elapsed = 0.0
            self._play_speed_mult = 1.0
            return

        self._begin_ambush_or_crouch(dx, is_followup=from_recover)

    def _pounce_clip_progress(self) -> float:
        cname = "ambush_pounce" if self.state == "ambush_pounce" else "pounce"
        meta = self._clip_meta(cname)
        fc = max(2, int(meta.get("frame_count", 77 if cname == "ambush_pounce" else 54)))
        fps = max(1.0, float(meta.get("fps", 30.0 if cname == "ambush_pounce" else 26.0)))
        return max(0.0, min(1.0, (self.clip_time * fps) / float(fc - 1)))

    def _paw_swat_progress(self) -> float:
        meta = self._clip_meta("paw_swat")
        fc = max(2, int(meta.get("frame_count", 67)))
        fps = max(1.0, float(meta.get("fps", 24.0)))
        return max(0.0, min(1.0, (self.clip_time * fps) / float(fc - 1)))

    def _enter_tired_rest(self, after_landing: bool = False) -> None:
        self.tired_cooldown = self.rng.uniform(90.0, 150.0)
        self.wand_phase = "idle"
        self._play_speed_mult = 1.0
        self._wand_interest = 0.0
        if after_landing:
            self._pending_tired_rest = True
            return
        self._pending_tired_rest = False
        rest_pose = "loaf_loop" if ("loaf_loop" in self.clip_specs and self.rng.random() < 0.45) else self._choose_sleep_pose()
        self.request_state(rest_pose)
        self.state_timer = self.rng.uniform(140.0, 300.0)

    def update_wand(
        self,
        tip_x: float,
        tip_y: float,
        speed_px_s: float,
        dt: float,
    ) -> Optional[tuple[float, float]]:
        """Update cat-wand interaction FSM; returns (bat_vx, bat_vy) impulse when Gauss swats the feather!"""
        if not self.wand_active or self.dragging or self.falling or self.eat_remaining > 0.0:
            return None

        dt = max(0.005, min(0.1, float(dt)))
        if speed_px_s < 18.0:
            self._wand_idle_seconds += dt
        else:
            self._wand_idle_seconds = 0.0

        cat_cx = self.x + self.sprite_px * 0.50
        cat_cy = self.y + self.sprite_px * 0.66
        dx = float(tip_x) - cat_cx
        dy = float(tip_y) - cat_cy
        dist = math.hypot(dx, dy)
        detect_range = self._wand_detect_range()

        if self.wand_phase == "paw_swat_play":
            if self.state == "paw_swat":
                u = self._paw_swat_progress()
                paw_x = self.x + self.sprite_px * (0.68 if self.facing_right else 0.32)
                paw_y = self.y + self.sprite_px * 0.44
                d_paw = math.hypot(float(tip_x) - paw_x, float(tip_y) - paw_y)
                bat_dir = 1.0 if self.facing_right else -1.0
                if not self._swat_hit_1 and 0.18 <= u <= 0.30 and d_paw <= 175.0:
                    self._swat_hit_1 = True
                    self.spawn_particles("heart", count=1)
                    return (bat_dir * 340.0, -320.0)
                if not self._swat_hit_2 and 0.42 <= u <= 0.56 and d_paw <= 185.0:
                    self._swat_hit_2 = True
                    self.spawn_particles("heart", count=2)
                    return (bat_dir * 420.0, -360.0)
            return None

        if self.wand_phase == "pounce_arc":
            if not self._pounce_batted:
                if self._pounce_sync_clip and self.state in ("ambush_pounce", "pounce"):
                    u = self._pounce_clip_progress()
                    air_lo, air_hi = (0.20, 0.44) if self.state == "ambush_pounce" else (0.16, 0.45)
                    peak_lo, peak_hi = (0.25, 0.38) if self.state == "ambush_pounce" else (0.26, 0.38)
                    if air_lo <= u <= air_hi:
                        paw_x = self.x + self.sprite_px * (0.82 if self.facing_right else 0.18)
                        paw_y = self.y + self.sprite_px * 0.42
                        d_paw = math.hypot(float(tip_x) - paw_x, float(tip_y) - paw_y)
                        reach = 140.0 if (peak_lo <= u <= peak_hi) else 106.0
                        if d_paw <= reach:
                            self._pounce_batted = True
                            self.spawn_particles("heart", count=2)
                            bat_dir = 1.0 if self.facing_right else -1.0
                            return (bat_dir * 460.0, -350.0)
                else:
                    paw_x = self.x + self.sprite_px * (0.64 if self.facing_right else 0.36)
                    paw_y = self.y + self.sprite_px * 0.54
                    if math.hypot(float(tip_x) - paw_x, float(tip_y) - paw_y) <= 92.0:
                        self._pounce_batted = True
                        self.spawn_particles("heart", count=2)
                        bat_dir = 1.0 if self.facing_right else -1.0
                        return (bat_dir * 420.0 + self.vx * 0.45, -340.0)
            return None

        if self.wand_phase == "recover":
            self._update_watch_gaze(dx, dy, speed_px_s, dt)
            if not self._transition_queue and not self._walk_stopping and self.state not in TRANSITION_CLIPS:
                self._wand_watch_timer -= dt
                if self._wand_watch_timer <= 0.0:
                    if self.play_stamina <= 0.15:
                        self._enter_tired_rest(after_landing=False)
                    elif dist <= detect_range and self._wand_idle_seconds < 5.0:
                        self._decide_next_hunt_move(dx, dy, from_recover=True, just_watched_in_loaf=False)
                    else:
                        self.wand_phase = "idle"
                        self._play_speed_mult = 1.0
                        if self.state == "watch_up":
                            self._enter_clip(self._pick_valid("idle_sit"), blend_duration=0.14)
            return None

        if self.wand_phase == "idle":
            if self.tired_cooldown > 0.0 or self._wand_ignore_cooldown > 0.0 or self.play_stamina <= 0.20:
                self._wand_interest = 0.0
                return None
            if dist <= detect_range and speed_px_s >= 32.0:
                self._wand_interest += dt * min(2.8, speed_px_s / 110.0)
            else:
                self._wand_interest = max(0.0, self._wand_interest - dt * 0.40)

            if self._wand_interest >= 0.36:
                self._wand_interest = 0.0
                has_watch_up = "watch_up" in self.clip_specs and self._is_multi_frame("watch_up")
                if self.state in DEEP_SLEEP_STATES:
                    self._face_wand_smoothly(dx, deadzone=42.0, blend=False)
                    self.wand_phase = "sleepy_watch"
                    self._wand_will_pounce = self.rng.random() >= 0.40
                    self._wand_watch_timer = (
                        self.rng.uniform(4.2, 6.4) if self._wand_will_pounce else self.rng.uniform(3.0, 4.4)
                    )
                    if has_watch_up:
                        self.request_state("watch_up")
                    else:
                        watch_pose = "loaf_loop" if "loaf_loop" in self.clip_specs else "idle_sit"
                        self.request_state(watch_pose)
                else:
                    self.wand_phase = "awake_watch"
                    self._wand_will_pounce = self.rng.random() < 0.88
                    self._wand_watch_timer = (
                        self.rng.uniform(2.6, 4.4) if self._wand_will_pounce else self.rng.uniform(1.8, 2.8)
                    )
                    if has_watch_up:
                        if self.state == "idle_sit":
                            self._enter_clip("watch_up", blend_duration=0.10)
                        else:
                            self.request_state("watch_up")
                    else:
                        if self.state == "walk_loop":
                            self.request_state("idle_sit")
                        elif self.state not in ("idle_sit", "loaf_loop"):
                            self.request_state("idle_sit")
                        else:
                            fc = int(self._clip_meta(self.state).get("frame_count", 1))
                            if self.state == "idle_sit" and fc >= 25:
                                self._gaze_frame_f = 23.0
                            elif self.state == "loaf_loop" and fc >= 26:
                                self._gaze_frame_f = 24.0
            return None

        if self.wand_phase in ("sleepy_watch", "awake_watch"):
            self._update_watch_gaze(dx, dy, speed_px_s, dt)
            if not self._transition_queue and not self._walk_stopping and self.state in ("watch_up", "loaf_loop", "idle_sit"):
                self._wand_watch_timer -= dt
                if self._wand_watch_timer <= 0.0:
                    if not self._wand_will_pounce:
                        if self.wand_phase == "sleepy_watch":
                            self._wand_ignore_cooldown = self.rng.uniform(25.0, 40.0)
                            self.wand_phase = "idle"
                            self.request_state(self._choose_sleep_pose())
                        else:
                            self._wand_ignore_cooldown = self.rng.uniform(15.0, 25.0)
                            self.wand_phase = "idle"
                            if self.state == "watch_up":
                                self._enter_clip(self._pick_valid("idle_sit"), blend_duration=0.14)
                    else:
                        self._decide_next_hunt_move(
                            dx,
                            dy,
                            from_recover=False,
                            just_watched_in_loaf=(self.state == "loaf_loop"),
                        )
            return None

        if self.wand_phase == "stalk_chase":
            self.play_stamina = max(0.0, self.play_stamina - 0.020 * dt)
            if self.play_stamina <= 0.14:
                self._enter_tired_rest(after_landing=False)
                return None

            if speed_px_s < 20.0:
                self._wand_still_chase_seconds += dt
            else:
                self._wand_still_chase_seconds = 0.0
            if self._wand_still_chase_seconds >= 5.0:
                self.wand_phase = "idle"
                self._play_speed_mult = 1.0
                if self.state == "walk_loop":
                    self.request_state("idle_sit")
                return None

            self._face_wand_smoothly(dx, deadzone=48.0)
            if not self._transition_queue and self.state == "walk_loop":
                self._stalk_burst_timer -= dt

            if (
                (abs(dx) <= 680.0 or self._stalk_burst_timer <= 0.0)
                and not self._transition_queue
                and not self._walk_stopping
                and self.state not in TRANSITION_CLIPS
            ):
                self._begin_ambush_or_crouch(dx, is_followup=True)
            elif self.state != "walk_loop" and not self._transition_queue and not self._walk_stopping:
                self._play_speed_mult = 1.65
                self.request_state("walk_loop")
            return None

        if self.wand_phase == "ambush_hold":
            if self.state == "ambush_loop" and not self._transition_queue and not self._walk_stopping:
                self._face_wand_smoothly(dx, deadzone=70.0)
                self._wand_watch_timer -= dt
                if self._wand_watch_timer <= 0.0:
                    if self.play_stamina <= 0.14:
                        self._enter_tired_rest(after_landing=False)
                    elif self._wand_idle_seconds >= 5.0:
                        self.wand_phase = "idle"
                        self.request_state("idle_sit")
                    else:
                        self._face_wand_smoothly(dx, deadzone=44.0)
                        self._launch_ambush_pounce(dx, tip_y)
            return None

        if self.wand_phase == "probing_watch":
            self._update_watch_gaze(dx, dy, speed_px_s, dt)
            crouch = "loaf_loop" if "loaf_loop" in self.clip_specs else "idle_sit"
            if self.state == crouch and not self._transition_queue and not self._walk_stopping:
                self._wand_watch_timer -= dt
                if self._wand_watch_timer <= 0.0:
                    if self.play_stamina <= 0.14:
                        self._enter_tired_rest(after_landing=False)
                    elif self._wand_idle_seconds >= 5.0:
                        self.wand_phase = "idle"
                    else:
                        self._face_wand_smoothly(dx, deadzone=44.0)
                        self.wand_phase = "butt_wiggle"
                        self._wand_watch_timer = self.rng.uniform(0.34, 0.50)
                        self._butt_wiggle_phase = 0.0
                        self._butt_wiggle_elapsed = 0.0
                        self._play_speed_mult = 1.0
            return None

        if self.wand_phase == "butt_wiggle":
            self._butt_wiggle_elapsed += dt
            self._butt_wiggle_phase += dt * 26.0
            self._update_watch_gaze(dx, dy, speed_px_s, dt)
            self._face_wand_smoothly(dx, deadzone=44.0)
            self._wand_watch_timer -= dt
            if self._wand_watch_timer <= 0.0:
                self.wand_phase = "pounce_arc"
                self._pounce_batted = False
                self._play_speed_mult = 1.0
                is_probe = abs(dx) > 260.0
                self._pounce_is_probe = is_probe
                stamina_cost = self.rng.uniform(0.11, 0.14) if is_probe else self.rng.uniform(0.17, 0.21)
                self.play_stamina = max(0.0, self.play_stamina - stamina_cost)
                self._transition_queue.clear()

                if "pounce" in self.clip_specs and self._is_multi_frame("pounce"):
                    self._pounce_sync_clip = True
                    leap_dir = 1.0 if self.facing_right else -1.0
                    self._pounce_base_x = self.x
                    if is_probe:
                        leap_dist = max(210.0, min(310.0, abs(dx) * 0.72))
                        paw_floor_y = self.floor_y() + self.sprite_px * 0.44
                        self._pounce_extra_rise = max(26.0, min(80.0, (paw_floor_y - float(tip_y)) * 0.50))
                    else:
                        leap_dist = max(95.0, min(230.0, abs(dx) * 0.92))
                        paw_floor_y = self.floor_y() + self.sprite_px * 0.44
                        self._pounce_extra_rise = max(20.0, min(140.0, paw_floor_y - float(tip_y) - 20.0))
                    left, right = self.horizontal_limits()
                    target_x = max(left, min(right, self.x + leap_dir * leap_dist))
                    self._pounce_dx_total = target_x - self.x
                    self.vx = 0.0
                    self.vy = 0.0
                    self.impulse_bounce(0.04)
                    self._enter_clip("pounce", blend_duration=0.08)
                else:
                    self._pounce_sync_clip = False
                    leap_dir = 1.0 if self.facing_right else -1.0
                    self.vx = leap_dir * (420.0 if is_probe else max(180.0, min(500.0, abs(dx) * 2.4)))
                    rise_px = 95.0 if is_probe else max(55.0, min(215.0, (self.floor_y() + self.sprite_px * 0.54) - float(tip_y)))
                    self.vy = -max(380.0, min(660.0, math.sqrt(2.0 * 2100.0 * rise_px)))
                    self._enter_clip(self._pick_valid("fall_air", "drag_dangle"), blend_duration=0.08)
            return None

        return None

    def command_action(self, target_state: str) -> None:
        self.eat_remaining = 0.0
        self.feed_bowl_remaining = 0.0
        self.wand_phase = "idle"
        self._pounce_sync_clip = False
        self._play_speed_mult = 1.0
        if target_state == "walk_loop":
            left, right = self.horizontal_limits()
            mid = 0.5 * (left + right)
            self.facing_right = self.x < mid
            self.state_timer = self.rng.uniform(7.0, 12.0)
        elif target_state in ONE_SHOT_ACTIONS:
            self.state_timer = 10.0
        elif target_state in SLEEP_STATES:
            self.state_timer = self.rng.uniform(140.0, 320.0)
        else:
            self.state_timer = self.rng.uniform(35.0, 75.0)
        self.request_state(target_state)
        if target_state == "idle_sit" and self.state == "idle_sit":
            self.resting_still = False
            self.playing_fidget_cycle = True

    def _can_pet_switch_state(self) -> bool:
        return (
            self._pet_state_cooldown <= 0.0
            and self.eat_remaining <= 0.0
            and not self._transition_queue
            and not self._walk_stopping
            and self.state in ("idle_sit", "walk_loop")
        )

    def on_click_pet(self) -> None:
        self._happy_streak += 1
        self._recently_petted = True
        self.impulse_bounce(0.06)
        if self._pet_heart_cooldown <= 0.0:
            self.spawn_particles("heart", count=1)
            self._pet_heart_cooldown = 0.55
        if self._happy_streak >= 3:
            self._happy_streak = 0
            if self._can_pet_switch_state():
                self._pet_state_cooldown = PET_STATE_COOLDOWN_SEC
                if self.roam_enabled and "walk_loop" in self.clip_specs and self.rng.random() < 0.15:
                    self.state_timer = self.rng.uniform(3.0, 5.0)
                    self.request_state("walk_loop")
                else:
                    self.state_timer = self.rng.uniform(120.0, 260.0)
                    self.request_state(self._choose_sleep_pose())

    def on_mouse_stroke(self, dx: float, dy: float, dt: float) -> bool:
        if self.dragging or dt <= 0.001:
            return False
        dist = math.hypot(dx, dy)
        speed = dist / dt
        if 40.0 <= speed <= 1100.0 and dist >= 3.0:
            self._stroke_accum += dist
            self._stroke_decay_timer = 0.9
            self.spring_vel += 0.22
            if self._stroke_accum >= 280.0:
                self._stroke_accum = 0.0
                self._recently_petted = True
                self.impulse_bounce(0.06)
                if self._pet_heart_cooldown <= 0.0:
                    self.spawn_particles("heart", count=2)
                    self._pet_heart_cooldown = PET_HEART_COOLDOWN_SEC
                if self._can_pet_switch_state():
                    self._pet_state_cooldown = PET_STATE_COOLDOWN_SEC
                    target = self._choose_sleep_pose() if self.rng.random() < 0.70 else "groom"
                    self.request_state(target)
                    self.state_timer = self.rng.uniform(90.0, 240.0) if target in SLEEP_STATES else 10.0
                return True
        return False

    def start_drag(self) -> None:
        self.dragging = True
        self.lifted_during_drag = False
        self.max_drag_lift_px = 0.0
        self._drag_started_sleeping = self.state in SLEEP_STATES
        self.falling = False
        self.wand_phase = "idle"
        self._pounce_sync_clip = False
        self._play_speed_mult = 1.0
        self.perch_bounds = None
        self.vx = 0.0
        self.vy = 0.0
        self._walk_stopping = False
        self._walk_stop_target = None
        if not self._drag_started_sleeping:
            self._transition_queue.clear()

    def update_drag_position(self, x: float, y: float) -> None:
        self.x = float(x)
        self.y = float(y)
        lift_px = max(0.0, self.floor_y() - self.y)
        if lift_px > self.max_drag_lift_px:
            self.max_drag_lift_px = lift_px
        if lift_px >= LIFT_THRESHOLD_PX and not self.lifted_during_drag:
            self.lifted_during_drag = True
            self._transition_queue.clear()
            self._enter_clip(self._pick_valid("drag_dangle", "fall_air"), blend_duration=0.10)

    def end_drag(self, throw_vx: float = 0.0, snap_to_taskbar: bool = True) -> None:
        self.dragging = False
        cur_lift = self.floor_y() - self.y

        if not self.lifted_during_drag and cur_lift < LIFT_THRESHOLD_PX:
            self.falling = False
            self.vx = 0.0
            self.vy = 0.0
            if snap_to_taskbar:
                self.y = self.floor_y()
            left, right = self.horizontal_limits()
            self.x = max(left, min(right, self.x))
            if self._drag_started_sleeping or self.state in SLEEP_STATES:
                return
            if self.state == "walk_loop":
                self._settle_quietly_on_surface()
            return

        if snap_to_taskbar and cur_lift >= 28.0:
            self.falling = True
            self.vx = max(-260.0, min(260.0, throw_vx * 0.25))
            self.vy = DROP_INITIAL_VY
            self._transition_queue.clear()
            self._enter_clip(self._pick_valid("fall_air", "drag_dangle"), blend_duration=0.09)
            return

        self.falling = False
        self.vx = 0.0
        self.vy = 0.0
        if snap_to_taskbar:
            self.y = self.floor_y()
        self._settle_quietly_on_surface()

    def _settle_quietly_on_surface(self) -> None:
        self._transition_queue.clear()
        self._enter_clip(self._pick_valid("idle_sit"), blend_duration=0.14)
        self.state_timer = self.rng.uniform(25.0, 65.0)

    def _trigger_landing_sequence(self) -> None:
        self._transition_queue.clear()
        self.impulse_bounce(-0.04)
        if "land_to_sit" in self.clip_specs:
            self._enter_clip("land_to_sit", blend_duration=0.06)
            self._transition_queue.append(self._pick_valid("idle_sit"))
        else:
            self._enter_clip(self._pick_valid("idle_sit"), blend_duration=0.12)
        self.state_timer = self.rng.uniform(25.0, 65.0)

    def impulse_bounce(self, delta: float) -> None:
        self.spring_squash = max(-0.08, min(0.08, self.spring_squash + delta * 0.5))

    def spawn_particles(self, kind: str, count: int = 2) -> None:
        for _ in range(count):
            px = self.sprite_px * (0.36 + self.rng.random() * 0.28)
            py = self.sprite_px * (0.44 + self.rng.random() * 0.10)
            vx = (self.rng.random() - 0.5) * 24.0
            vy = -(24.0 + self.rng.random() * 20.0)
            life = 1.5 + self.rng.random() * 0.6
            self.particles.append(FloatingParticle(kind=kind, x=px, y=py, vx=vx, vy=vy, lifetime=life))
        if len(self.particles) > 16:
            self.particles = self.particles[-16:]

    def walk_speed_px_per_sec(self) -> float:
        meta = self._clip_meta("walk_loop")
        play_fps = float(meta.get("fps", 11.5)) * (self._play_speed_mult if self.wand_phase == "stalk_chase" else 1.0)
        px_per_frame = 3.73 * (self.sprite_px / 260.0)
        return px_per_frame * play_fps

    def _advance_clip_frame(self, dt: float) -> bool:
        meta = self._clip_meta(self.state)
        fc = int(meta.get("frame_count", 1))
        fps = max(1.0, float(meta.get("fps", 12.0)))
        if self.state == "walk_loop" and self.wand_phase == "stalk_chase":
            fps *= self._play_speed_mult
        elif self.wand_phase != "idle":
            if self.state in ("sit_to_ambush", "ambush_to_sit"):
                fps *= 1.35
            elif self.state in ("sit_to_loaf", "loaf_to_sit"):
                fps *= 2.50
            elif self.state in ("sit_to_stand", "stand_to_sit"):
                fps *= 1.65
            elif self.state in ("bagel_to_sit", "belly_to_sit"):
                fps *= 1.25
        mode = str(meta.get("loop_mode", "loop"))

        if fc <= 1:
            self.frame_index = 0
            if self.state in TRANSITION_CLIPS:
                self.clip_time += dt
                return self.clip_time >= 0.20
            return False

        if self.state == "watch_up" and self._gaze_tracking_active():
            return False

        if self.state in SLEEP_STATES or self.state == "idle_sit":
            if self._gaze_tracking_active():
                return False
            if self.resting_still and not self.playing_fidget_cycle:
                self.frame_index = 0
                self.fidget_cooldown -= dt
                if self.fidget_cooldown <= 0.0:
                    self.resting_still = False
                    self.playing_fidget_cycle = True
                    self.clip_time = 0.0
                return False

            self.clip_time += dt
            raw_frame = int(self.clip_time * fps)
            if raw_frame >= fc:
                self.frame_index = 0
                self.clip_time = 0.0
                self.playing_fidget_cycle = False
                self.resting_still = True
                if self.state in DEEP_SLEEP_STATES:
                    self.fidget_cooldown = self.rng.uniform(16.0, 38.0)
                elif self.state in ALERT_REST_STATES:
                    self.fidget_cooldown = self.rng.uniform(9.0, 20.0)
                else:
                    self.fidget_cooldown = self.rng.uniform(5.5, 14.0)
                return False
            self.frame_index = raw_frame
            return False

        if self.state == "eat" and 0.0 < self.eat_remaining < 0.55:
            slow_factor = 0.40 + 0.60 * (self.eat_remaining / 0.55)
            self.clip_time += dt * slow_factor
        else:
            self.clip_time += dt
        raw_frame = int(self.clip_time * fps)

        if mode == "once" or self.state in ONE_SHOT_ACTIONS:
            eff_fc = min(fc, 44) if (self.state == "sit_to_loaf" and self.wand_phase != "idle" and fc >= 48) else fc
            if raw_frame >= eff_fc:
                self.frame_index = eff_fc - 1
                return True
            self.frame_index = raw_frame
            return False

        if mode == "pingpong":
            span = max(1, 2 * fc - 2)
            pos = raw_frame % span
            self.frame_index = pos if pos < fc else span - pos
            return False

        self.frame_index = raw_frame % fc
        return False

    def step(self, dt: float) -> None:
        dt = max(0.005, min(0.1, float(dt)))

        if self.state_fade < 1.0:
            self.state_fade = min(1.0, self.state_fade + dt / max(0.02, self._fade_duration))
            if self.state_fade >= 1.0:
                self.prev_state = None

        if self._stroke_decay_timer > 0.0:
            self._stroke_decay_timer -= dt
            if self._stroke_decay_timer <= 0.0:
                self._stroke_accum = 0.0

        if self._pet_state_cooldown > 0.0:
            self._pet_state_cooldown = max(0.0, self._pet_state_cooldown - dt)

        if self._pet_heart_cooldown > 0.0:
            self._pet_heart_cooldown = max(0.0, self._pet_heart_cooldown - dt)

        if self.tired_cooldown > 0.0:
            self.tired_cooldown = max(0.0, self.tired_cooldown - dt)

        if self._wand_ignore_cooldown > 0.0:
            self._wand_ignore_cooldown = max(0.0, self._wand_ignore_cooldown - dt)

        if self._wand_flip_cooldown > 0.0:
            self._wand_flip_cooldown = max(0.0, self._wand_flip_cooldown - dt)

        if self.wand_phase in ("idle", "sleepy_watch", "awake_watch"):
            self.play_stamina = min(1.0, self.play_stamina + 0.009 * dt)

        if self.feed_bowl_remaining > 0.0:
            self.feed_bowl_remaining = max(0.0, self.feed_bowl_remaining - dt)

        accel = -150.0 * self.spring_squash - 15.0 * self.spring_vel
        self.spring_vel += accel * dt
        self.spring_squash += self.spring_vel * dt
        if abs(self.spring_squash) < 0.0005 and abs(self.spring_vel) < 0.001:
            self.spring_squash = 0.0
            self.spring_vel = 0.0

        if self.state in DEEP_SLEEP_STATES:
            breath_speed = 1.36
        elif self.state in ALERT_REST_STATES:
            breath_speed = 1.65
        else:
            breath_speed = 1.85
        self.breath_phase = (self.breath_phase + dt * breath_speed) % (2.0 * math.pi)

        alive: list[FloatingParticle] = []
        for pt in self.particles:
            pt.age += dt
            if pt.age < pt.lifetime:
                pt.x += pt.vx * dt
                pt.y += pt.vy * dt
                alive.append(pt)
        self.particles = alive

        if self.state in DEEP_SLEEP_STATES and not self.lifted_during_drag:
            self._zzz_timer += dt
            if self._zzz_timer >= 3.8:
                self._zzz_timer = 0.0
                self.spawn_particles("zzz", count=1)
        else:
            self._zzz_timer = 0.0

        clip_done = self._advance_clip_frame(dt)
        if clip_done:
            if self.state == "paw_swat":
                if self.wand_phase == "paw_swat_play" and self.wand_active:
                    recover_clip = "watch_up" if ("watch_up" in self.clip_specs and self._is_multi_frame("watch_up")) else "idle_sit"
                    self._enter_clip(self._pick_valid(recover_clip), blend_duration=0.11)
                    self.wand_phase = "recover"
                    self._wand_watch_timer = 0.45 if self.play_stamina <= 0.15 else self.rng.uniform(0.45, 0.85)
                    return
                self._enter_clip(self._pick_valid("idle_sit"), blend_duration=0.12)
            elif self.state in ("ambush_pounce", "pounce") and self.wand_phase == "pounce_arc" and self._pounce_sync_clip:
                self.y = self.floor_y()
                self._pounce_sync_clip = False
                if self.state == "ambush_pounce" and "watch_up" in self.clip_specs and self._is_multi_frame("watch_up"):
                    self._enter_clip("watch_up", blend_duration=0.14)
                else:
                    blend = 0.14 if self.state == "ambush_pounce" else 0.38
                    self._enter_clip(self._pick_valid("idle_sit"), blend_duration=blend)
                self.wand_phase = "recover"
                self._wand_watch_timer = 0.50 if self.play_stamina <= 0.15 else self.rng.uniform(0.55, 0.95)
                return
            elif self.state in ("ambush_pounce", "pounce"):
                self.y = self.floor_y()
                self._pounce_sync_clip = False
                blend = 0.14 if self.state == "ambush_pounce" else 0.38
                self._enter_clip(self._pick_valid("idle_sit"), blend_duration=blend)
            elif self._transition_queue:
                nxt = self._transition_queue.popleft()
                self._enter_clip(nxt)
            elif self._pending_tired_rest:
                self._enter_tired_rest(after_landing=False)
            elif self.state in ONE_SHOT_ACTIONS or self.state in TRANSITION_CLIPS:
                self._enter_clip(self._pick_valid("idle_sit"))

        if self.wand_phase == "pounce_arc" and not self.dragging:
            if self._pounce_sync_clip and self.state in ("ambush_pounce", "pounce"):
                u = self._pounce_clip_progress()
                air_s, air_e, skid_e = (0.17, 0.44, 0.54) if self.state == "ambush_pounce" else (0.11, 0.47, 0.57)
                if u < air_s:
                    horiz = 0.06 * (u / air_s)
                    lift = 0.0
                elif u <= air_e:
                    au = (u - air_s) / (air_e - air_s)
                    horiz = 0.06 + 0.84 * (1.0 - (1.0 - au) ** 1.35)
                    lift = self._pounce_extra_rise * 4.0 * au * (1.0 - au)
                elif u <= skid_e:
                    su = (u - air_e) / (skid_e - air_e)
                    horiz = 0.90 + 0.10 * (1.0 - (1.0 - su) ** 2)
                    lift = 0.0
                else:
                    horiz = 1.0
                    lift = 0.0
                left, right = self.horizontal_limits()
                self.x = max(left, min(right, self._pounce_base_x + self._pounce_dx_total * horiz))
                self.y = self.floor_y() - lift
                return

            self.vy = min(DROP_TERMINAL_VY, self.vy + 2100.0 * dt)
            self.x += self.vx * dt
            self.y += self.vy * dt
            left, right = self.horizontal_limits()
            if self.x < left:
                self.x = left
                self.vx = abs(self.vx) * 0.35
            elif self.x > right:
                self.x = right
                self.vx = -abs(self.vx) * 0.35

            target_y = self.floor_y()
            if self.y >= target_y:
                self.y = target_y
                self.vy = 0.0
                self.vx = 0.0
                self._trigger_landing_sequence()
                if self.play_stamina <= 0.15:
                    self._enter_tired_rest(after_landing=True)
                else:
                    self.wand_phase = "recover"
                    self._wand_watch_timer = self.rng.uniform(0.55, 0.90)
            return

        if self.falling and not self.dragging:
            self.vy = min(DROP_TERMINAL_VY, self.vy + DROP_GRAVITY_PX_S2 * dt)
            self.x += self.vx * dt
            self.y += self.vy * dt
            left, right = self.horizontal_limits()
            if self.x < left:
                self.x = left
                self.vx = abs(self.vx) * 0.35
            elif self.x > right:
                self.x = right
                self.vx = -abs(self.vx) * 0.35

            target_y = self.floor_y()
            if self.y >= target_y:
                self.y = target_y
                self.vy = 0.0
                self.vx = 0.0
                self.falling = False
                self._trigger_landing_sequence()
            return

        if self.dragging:
            return

        if self.eat_remaining > 0.0:
            self.eat_remaining = max(0.0, self.eat_remaining - dt)
            if self.eat_remaining <= 0.0:
                self.feed_bowl_remaining = 0.0
                self._just_ate = True
                if "groom" in self.clip_specs and self.state == "eat":
                    self.request_state("groom")
                    self.state_timer = self.rng.uniform(4.0, 8.0)
                else:
                    self.request_state("idle_sit")
                    self.state_timer = self.rng.uniform(4.0, 9.0)
            return

        if self.state == "walk_loop":
            fc = max(1, int(self._clip_meta("walk_loop").get("frame_count", 1)))
            if self._walk_stopping:
                self._walk_stop_elapsed += dt
                decel_factor = max(0.12, 1.0 - self._walk_stop_elapsed / 0.30)
                speed = self.walk_speed_px_per_sec() * decel_factor
                direction = 1.0 if self.facing_right else -1.0
                self.x += direction * speed * dt
                left, right = self.horizontal_limits()
                self.x = max(left, min(right, self.x))

                near_neutral = self.frame_index <= 2 or self.frame_index >= max(0, fc - 2)
                if near_neutral or self._walk_stop_elapsed >= 0.38:
                    target = self._walk_stop_target or "idle_sit"
                    self._walk_stopping = False
                    self._walk_stop_target = None
                    self._begin_planned_transition(target, blend_duration=0.13)
                return

            self._walk_ramp = min(1.0, self._walk_ramp + dt / 0.24)
            speed = self.walk_speed_px_per_sec() * self._walk_ramp
            direction = 1.0 if self.facing_right else -1.0
            self.x += direction * speed * dt
            left, right = self.horizontal_limits()
            if self.x <= left:
                self.x = left
                self.facing_right = True
            elif self.x >= right:
                self.x = right
                self.facing_right = False

        if self._transition_queue or self.state in TRANSITION_CLIPS or self.state in ONE_SHOT_ACTIONS:
            return

        if self.wand_phase != "idle":
            return

        if self.playing_fidget_cycle and self.state_timer <= 0.30:
            return

        self.state_timer -= dt
        if self.state_timer <= 0.0:
            self._choose_next_cat_state()

    def _sample_wide_duration(self, low: float, high: float) -> float:
        u = self.rng.random()
        skewed = u * u
        return low + (high - low) * skewed

    def _choose_next_cat_state(self) -> None:
        if self._relocate_to_sleep:
            self._relocate_to_sleep = False
            self._just_walked = False
            self.request_state(self._choose_sleep_pose())
            self.state_timer = self._sample_wide_duration(210.0, 560.0)
            return

        if self._just_ate:
            self._just_ate = False
            if self.rng.random() < 0.75:
                self.request_state(self._choose_sleep_pose())
                self.state_timer = self._sample_wide_duration(240.0, 600.0)
                return

        if self._just_woke_up:
            self._just_woke_up = False
            roll = self.rng.random()
            if "stretch_yawn" in self.clip_specs and roll < 0.50:
                self.request_state("stretch_yawn")
                self.state_timer = self.rng.uniform(8.0, 14.0)
                return
            if "groom" in self.clip_specs and roll < 0.72:
                self.request_state("groom")
                self.state_timer = self.rng.uniform(9.0, 14.0)
                return
            if self.roam_enabled and "walk_loop" in self.clip_specs and roll < 0.90:
                self._relocate_to_sleep = True
                self._pick_walk_direction()
                self.request_state("walk_loop")
                self.state_timer = self.rng.uniform(3.5, 5.5)
                return

        if self._just_walked:
            self._just_walked = False
            if "scratch_ear" in self.clip_specs and self.rng.random() < 0.12:
                self.request_state("scratch_ear")
                self.state_timer = self.rng.uniform(7.0, 10.0)
                return

        if self._recently_petted:
            self._recently_petted = False
            if "groom" in self.clip_specs and self.rng.random() < 0.40:
                self.request_state("groom")
                self.state_timer = self.rng.uniform(9.0, 14.0)
                return

        phase = self._circadian_phase()
        sleep_pose = self._choose_sleep_pose()
        if phase == "crepuscular":
            candidates = [
                (sleep_pose, 0.50, 120.0, 360.0),
                ("idle_sit", 0.19, 35.0, 95.0),
                ("loaf_loop", 0.10, 70.0, 220.0),
                ("groom", 0.08, 9.0, 14.0),
                ("scratch_ear", 0.015, 7.0, 10.0),
                ("walk_loop", 0.13, 5.0, 13.0),
            ]
        elif phase == "afternoon_nap":
            candidates = [
                (sleep_pose, 0.76, 240.0, 720.0),
                ("idle_sit", 0.09, 30.0, 80.0),
                ("loaf_loop", 0.09, 90.0, 260.0),
                ("groom", 0.05, 9.0, 14.0),
                ("scratch_ear", 0.01, 7.0, 10.0),
                ("walk_loop", 0.05, 4.0, 9.0),
            ]
        elif phase == "deep_night":
            candidates = [
                (sleep_pose, 0.84, 300.0, 840.0),
                ("idle_sit", 0.06, 25.0, 70.0),
                ("loaf_loop", 0.06, 90.0, 240.0),
                ("groom", 0.03, 9.0, 14.0),
                ("scratch_ear", 0.005, 7.0, 10.0),
                ("walk_loop", 0.03, 4.0, 8.0),
            ]
        else:
            candidates = [
                (sleep_pose, 0.65, 180.0, 480.0),
                ("idle_sit", 0.14, 30.0, 85.0),
                ("loaf_loop", 0.09, 80.0, 240.0),
                ("groom", 0.06, 9.0, 14.0),
                ("scratch_ear", 0.015, 7.0, 10.0),
                ("walk_loop", 0.08, 5.0, 11.0),
            ]

        filtered = [
            c
            for c in candidates
            if c[0] in self.clip_specs and (c[0] != "walk_loop" or self.roam_enabled)
        ]
        if not filtered:
            self.state_timer = 45.0
            return

        weights = [c[1] for c in filtered]
        target, _w, t_min, t_max = self.rng.choices(filtered, weights=weights, k=1)[0]
        if target == "walk_loop":
            self._pick_walk_direction()
        self.request_state(target)
        self.state_timer = self._sample_wide_duration(t_min, t_max)

    def _pick_walk_direction(self) -> None:
        left, right = self.horizontal_limits()
        if self.x < left + 140:
            self.facing_right = True
        elif self.x > right - 140:
            self.facing_right = False
        else:
            self.facing_right = bool(self.rng.getrandbits(1))

    def current_scale_factors(self) -> tuple[float, float, float]:
        if self.wand_phase == "butt_wiggle":
            env = min(1.0, (self._butt_wiggle_elapsed + 0.04) / 0.14)
            wiggle = math.sin(self._butt_wiggle_phase) * env
            sx = 1.0 + wiggle * 0.036
            sy = 1.0 - (0.04 + abs(wiggle) * 0.020) * env
            return sx, sy, 2.0 * env
        still_or_single = self.resting_still or (not self._is_multi_frame(self.state))
        if still_or_single:
            if self.state in DEEP_SLEEP_STATES:
                amp = 0.017
            elif self.state in ALERT_REST_STATES:
                amp = 0.013
            else:
                amp = 0.011
            breath = math.sin(self.breath_phase) * amp
        else:
            breath = 0.0
        sy = 1.0 + breath - self.spring_squash
        sx = 1.0 - breath * 0.35 + self.spring_squash * 0.40
        return sx, sy, 0.0
