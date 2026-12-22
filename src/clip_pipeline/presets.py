"""Mask coordinate and subtitle render preset loader."""

from __future__ import annotations

import sys
from dataclasses import dataclass, replace
from pathlib import Path

MaskRect = tuple[int, int, int, int]

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "config" / "mask_presets.yaml"


@dataclass(frozen=True)
class AspectStyle:
    tag: str
    font_size: int
    margin_v: int
    scale_width: int | None = None
    scale_height: int | None = None


@dataclass(frozen=True)
class RenderConfig:
    mask_presets: dict[str, MaskRect | None]
    blur_radius: int
    blur_power: int
    font_name: str
    primary_colour: str
    outline_colour: str
    border_style: int
    outline: int
    shadow: int
    alignment: int
    aspects: dict[str, AspectStyle]
    font_name_windows: str | None = None

    def resolved_font_name(self, platform: str | None = None) -> str:
        target_platform = platform or sys.platform
        if target_platform == "win32" and self.font_name_windows:
            return self.font_name_windows
        return self.font_name

    def with_font_name(self, font_name: str) -> RenderConfig:
        return replace(self, font_name=font_name, font_name_windows=font_name)

    @property
    def base_subtitle_style(self) -> str:
        return (
            f"FontName={self.resolved_font_name()},"
            f"PrimaryColour={self.primary_colour},"
            f"OutlineColour={self.outline_colour},"
            f"BorderStyle={self.border_style},"
            f"Outline={self.outline},"
            f"Shadow={self.shadow},"
            f"Alignment={self.alignment}"
        )


def default_render_config() -> RenderConfig:
    return RenderConfig(
        mask_presets={
            "なし": None,
            "IIDX": (1636, 36, 284, 664),
            "DDR": None,
        },
        blur_radius=20,
        blur_power=5,
        font_name="Noto Sans CJK JP",
        font_name_windows=None,
        primary_colour="&H00FFFFFF",
        outline_colour="&H00000000",
        border_style=1,
        outline=2,
        shadow=1,
        alignment=2,
        aspects={
            "16:9": AspectStyle(tag="16x9", font_size=20, margin_v=24),
            "9:16": AspectStyle(tag="9x16", font_size=14, margin_v=60, scale_width=1080, scale_height=1920),
        },
    )


def load_render_config(path: Path | None = None) -> RenderConfig:
    target = path or DEFAULT_CONFIG_PATH
    if not target.is_file():
        return default_render_config()

    import yaml

    raw = yaml.safe_load(target.read_text(encoding="utf-8")) or {}
    fallback = default_render_config()

    raw_masks = raw.get("mask_presets") or {}
    mask_presets: dict[str, MaskRect | None] = {}
    for key, val in raw_masks.items():
        if val is None:
            mask_presets[str(key)] = None
        else:
            if len(val) != 4:
                raise ValueError(f"mask_presets.{key} must have 4 integers [x, y, w, h]: {val}")
            mask_presets[str(key)] = (int(val[0]), int(val[1]), int(val[2]), int(val[3]))
    if not mask_presets:
        mask_presets = fallback.mask_presets

    blur = raw.get("blur") or {}
    sub = raw.get("subtitles") or {}
    raw_aspects = sub.get("aspects") or {}
    aspects: dict[str, AspectStyle] = {}
    for aspect_key, cfg in raw_aspects.items():
        aspects[str(aspect_key)] = AspectStyle(
            tag=str(cfg["tag"]),
            font_size=int(cfg["font_size"]),
            margin_v=int(cfg["margin_v"]),
            scale_width=int(cfg["scale_width"]) if cfg.get("scale_width") is not None else None,
            scale_height=int(cfg["scale_height"]) if cfg.get("scale_height") is not None else None,
        )
    if not aspects:
        aspects = fallback.aspects

    raw_win_font = sub.get("font_name_windows", fallback.font_name_windows)
    font_name_windows = str(raw_win_font) if raw_win_font else None

    return RenderConfig(
        mask_presets=mask_presets,
        blur_radius=int(blur.get("luma_radius", fallback.blur_radius)),
        blur_power=int(blur.get("luma_power", fallback.blur_power)),
        font_name=str(sub.get("font_name", fallback.font_name)),
        font_name_windows=font_name_windows,
        primary_colour=str(sub.get("primary_colour", fallback.primary_colour)),
        outline_colour=str(sub.get("outline_colour", fallback.outline_colour)),
        border_style=int(sub.get("border_style", fallback.border_style)),
        outline=int(sub.get("outline", fallback.outline)),
        shadow=int(sub.get("shadow", fallback.shadow)),
        alignment=int(sub.get("alignment", fallback.alignment)),
        aspects=aspects,
    )
