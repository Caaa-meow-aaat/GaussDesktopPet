"""Lightweight multi-frame transparent WebP animation pack loader (2-clip LRU, low RAM)."""

from __future__ import annotations

import json
import logging
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from PIL import Image, ImageSequence
from PySide6.QtGui import QImage, QPixmap

from .config import ASSETS_DIR, PET_V2_DIR

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class AnimationClipMeta:
    name: str
    file: str
    fps: float = 12.0
    loop_mode: str = "loop"  # "loop" | "once" | "pingpong"
    facing: str = "left"     # "left" | "right" | "front"
    label_zh: str = ""
    reverse_of: Optional[str] = None
    source_dir: Path = PET_V2_DIR


def _pil_rgba_to_qpixmap(img: Image.Image) -> QPixmap:
    rgba = img if img.mode == "RGBA" else img.convert("RGBA")
    data = rgba.tobytes("raw", "RGBA")
    qimg = QImage(data, rgba.width, rgba.height, rgba.width * 4, QImage.Format.Format_RGBA8888)
    return QPixmap.fromImage(qimg)


class SpriteAnimationPack:
    """Loads calibrated RGBA WebP clips transiently on cache miss to keep RAM minimal."""

    def __init__(self, v2_dir: Path = PET_V2_DIR) -> None:
        self.v2_dir = v2_dir
        self._clips: dict[str, AnimationClipMeta] = {}
        self._scaled_cache: OrderedDict[tuple[str, bool, int, float], list[QPixmap]] = OrderedDict()
        self._frame_counts: dict[str, int] = {}
        self._max_cached_scaled = 2
        self.reload()

    def reload(self) -> None:
        self._clips.clear()
        self._scaled_cache.clear()
        self._frame_counts.clear()

        manifest_path = self.v2_dir / "manifest.json"
        if manifest_path.is_file():
            try:
                raw = json.loads(manifest_path.read_text(encoding="utf-8"))
                for clip_name, meta in raw.get("clips", {}).items():
                    file_name = str(meta.get("file", ""))
                    reverse_of = meta.get("reverse_of")
                    if file_name and (self.v2_dir / file_name).is_file():
                        self._clips[clip_name] = AnimationClipMeta(
                            name=clip_name,
                            file=file_name,
                            fps=float(meta.get("fps", 12.0)),
                            loop_mode=str(meta.get("loop_mode", "loop")),
                            facing=str(meta.get("facing", "left")),
                            label_zh=str(meta.get("label_zh", clip_name)),
                            reverse_of=None,
                            source_dir=self.v2_dir,
                        )
                    elif reverse_of:
                        self._clips[clip_name] = AnimationClipMeta(
                            name=clip_name,
                            file="",
                            fps=float(meta.get("fps", 12.0)),
                            loop_mode=str(meta.get("loop_mode", "once")),
                            facing=str(meta.get("facing", "left")),
                            label_zh=str(meta.get("label_zh", clip_name)),
                            reverse_of=str(reverse_of),
                            source_dir=self.v2_dir,
                        )
            except (OSError, json.JSONDecodeError) as exc:
                logger.warning("Failed to load animation manifest: %s", exc)

        to_remove = [
            name for name, c in self._clips.items() if c.reverse_of and c.reverse_of not in self._clips
        ]
        for name in to_remove:
            del self._clips[name]

        for name in list(self._clips.keys()):
            self._frame_counts[name] = self._probe_frame_count(name)

        if not any(fc > 0 for fc in self._frame_counts.values()):
            fallback = ASSETS_DIR / "gauss_icon.png"
            if fallback.is_file():
                self._clips["idle_sit"] = AnimationClipMeta(
                    name="idle_sit",
                    file=fallback.name,
                    fps=1.0,
                    loop_mode="loop",
                    facing="front",
                    label_zh="乖乖端坐",
                    source_dir=fallback.parent,
                )
                self._frame_counts["idle_sit"] = 1

    def _probe_frame_count(self, clip_name: str) -> int:
        meta = self._clips.get(clip_name)
        if meta is None:
            return 0
        if meta.reverse_of:
            return self._probe_frame_count(meta.reverse_of)
        path = meta.source_dir / meta.file
        if not path.is_file():
            return 0
        try:
            with Image.open(path) as img:
                return int(getattr(img, "n_frames", 1))
        except Exception:
            return 0

    def _load_pil_frames_transient(self, clip_name: str) -> list[Image.Image]:
        meta = self._clips.get(clip_name)
        if meta is None:
            return []
        if meta.reverse_of:
            base = self._load_pil_frames_transient(meta.reverse_of)
            base.reverse()
            return base
        path = meta.source_dir / meta.file
        if not path.is_file():
            return []
        frames: list[Image.Image] = []
        with Image.open(path) as img:
            for frame in ImageSequence.Iterator(img):
                frames.append(frame.convert("RGBA").copy())
        self._frame_counts[clip_name] = len(frames)
        return frames

    @property
    def clip_names(self) -> list[str]:
        return list(self._clips.keys())

    def has_clip(self, clip_name: str) -> bool:
        return clip_name in self._clips and self._frame_counts.get(clip_name, 0) > 0

    def frame_count(self, clip_name: str) -> int:
        return self._frame_counts.get(clip_name, 0)

    def get_clip_specs_for_behavior(self) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for name, meta in self._clips.items():
            fc = self.frame_count(name)
            if fc <= 0:
                continue
            out[name] = {
                "frame_count": fc,
                "fps": meta.fps,
                "loop_mode": meta.loop_mode,
                "facing": meta.facing,
                "label_zh": meta.label_zh,
            }
        return out

    def clear_scaled_cache(self) -> None:
        self._scaled_cache.clear()

    def get_pixmap(
        self,
        clip_name: str,
        frame_index: int,
        facing_right: bool,
        sprite_px: int,
        dpr: float = 1.0,
    ) -> Optional[QPixmap]:
        meta = self._clips.get(clip_name)
        if meta is None:
            clip_name = "idle_sit" if "idle_sit" in self._clips else next(iter(self._clips), "")
            meta = self._clips.get(clip_name)
            if meta is None:
                return None

        if meta.facing == "left":
            flip = facing_right
        elif meta.facing == "right":
            flip = not facing_right
        else:
            flip = False

        dpr_key = round(max(1.0, float(dpr)), 2)
        cache_key = (clip_name, flip, int(sprite_px), dpr_key)
        pix_list = self._scaled_cache.get(cache_key)
        if pix_list is not None:
            self._scaled_cache.move_to_end(cache_key)
        else:
            raw_list = self._load_pil_frames_transient(clip_name)
            if not raw_list:
                return None
            req_target = max(32, int(round(sprite_px * dpr_key)))
            pix_list = []
            for pil_frame in raw_list:
                work = pil_frame
                src_max = max(work.width, work.height)
                target = min(src_max, req_target)
                if target < src_max:
                    work = work.copy()
                    work.thumbnail((target, target), Image.Resampling.LANCZOS)
                if flip:
                    work = work.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
                pix_list.append(_pil_rgba_to_qpixmap(work))
            del raw_list
            self._scaled_cache[cache_key] = pix_list
            while len(self._scaled_cache) > self._max_cached_scaled:
                self._scaled_cache.popitem(last=False)

        if not pix_list:
            return None
        idx = max(0, min(len(pix_list) - 1, int(frame_index)))
        return pix_list[idx]
