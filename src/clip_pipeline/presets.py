"""Mask coordinate and subtitle render preset loader."""

from __future__ import annotations

import sys
from dataclasses import dataclass, field, replace
from pathlib import Path

MaskRect = tuple[int, int, int, int]

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "config" / "mask_presets.yaml"
DEFAULT_FONTS_DIR = Path(__file__).resolve().parents[2] / "fonts"


@dataclass(frozen=True)
class OverlayStyle:
    anchor: str
    x: int
    y: int
    max_width: int
    font_size: int
    padding_x: int
    padding_y: int
    font_name: str = "Rounded Mplus 1c ExtraBold"
    bold: int = 0
    start_sec: float = 0.3
    duration_sec: float = 4.0
    fade_in_ms: int = 150
    fade_out_ms: int = 250
    text_colour: str = "&H00FFFFFF"
    text_outline_colour: str = "&H001E0F09"
    text_outline: float = 2.5
    text_shadow: float = 1.5
    box_fill_colour: str = "&H2824120B"
    box_border_colour: str = "&H52F8BD38"
    box_border: float = 2.0
    box_shadow_y: int = 6
    box_shadow_colour: str = "&H74000000"
    accent_mode: str = "left"
    accent_colour: str = "&H00EED322"
    accent_thickness: int = 8
    corner_radius: int = 16
    y_nudge: int = 0
    boxed: bool = True
    max_height: int | None = None

    def __post_init__(self) -> None:
        if self.anchor not in {"top_left", "top_center"}:
            raise ValueError("overlay anchor must be top_left or top_center")
        if self.accent_mode not in {"left", "top", "bottom", "none"}:
            raise ValueError("overlay accent_mode must be left, top, bottom or none")

    @property
    def start_ms(self) -> int:
        return round(self.start_sec * 1000)

    @property
    def end_ms(self) -> int:
        return round((self.start_sec + self.duration_sec) * 1000)


def _title_style(
    anchor: str, x: int, y: int, max_width: int, font_size: int, padding_x: int, padding_y: int,
) -> OverlayStyle:
    return OverlayStyle(
        anchor, x, y, max_width, font_size, padding_x, padding_y,
        fade_in_ms=250, fade_out_ms=0, text_outline=2.0, box_fill_colour="&H3824120B",
        box_border_colour="&H66F8BD38", box_border=1.5, box_shadow_y=4,
        box_shadow_colour="&H78000000", accent_thickness=5, corner_radius=12,
    )


@dataclass(frozen=True)
class AspectStyle:
    tag: str
    font_size: int
    margin_v: int
    scale_width: int | None = None
    scale_height: int | None = None
    play_res_x: int = 1920
    play_res_y: int = 1080
    margin_h: int = 60
    intro_telop: OverlayStyle = OverlayStyle("top_center", 960, 88, 1560, 76, 40, 24)
    persistent_title: OverlayStyle = field(default_factory=lambda: _title_style("top_left", 48, 28, 1080, 56, 24, 13))
    split_intro_y: int = 424


@dataclass(frozen=True)
class VerticalLayout:
    full_crop: MaskRect | None = None
    top_crop: MaskRect | None = None
    bottom_crop: MaskRect | None = None

    @property
    def supports_split(self) -> bool:
        return self.top_crop is not None and self.bottom_crop is not None


@dataclass(frozen=True)
class SubtitleStyle:
    name: str
    font_name: str
    tags: tuple[str, ...] = ()
    bold: int = 0
    size_ratio: float = 1.0
    primary_colour: str = "&H00FFFFFF"
    outline_colour: str = "&H00000000"
    back_colour: str = "&H80000000"
    border_style: int = 1
    outline: int = 6
    shadow: int = 2
    alignment: int = 2


@dataclass(frozen=True)
class SoundEffectPreset:
    name: str
    tags: tuple[str, ...]
    file: str
    volume_db: float = -10.0


def _default_sound_effects() -> dict[str, SoundEffectPreset]:
    return {
        "pop": SoundEffectPreset("pop", ("ポップ", "pop"), "pop", -4.0),
        "whoosh": SoundEffectPreset("whoosh", ("シュッ", "whoosh"), "whoosh", -10.0),
    }


def _default_subtitle_styles() -> dict[str, SubtitleStyle]:
    return {
        "default": SubtitleStyle("Default", "Rounded Mplus 1c ExtraBold"),
        "shout": SubtitleStyle(
            "Shout", "Dela Gothic One", tags=("叫び", "shout"), size_ratio=1.35,
            outline_colour="&H001818D8", outline=9, shadow=3,
        ),
        "whisper": SubtitleStyle(
            "Whisper", "Shippori Mincho", tags=("小声", "whisper"), bold=-1, size_ratio=0.85,
            primary_colour="&H00FFF4E0", outline_colour="&H0048200D", outline=6, shadow=2,
        ),
        "highlight": SubtitleStyle(
            "Highlight", "RocknRoll One", tags=("強調", "highlight"), size_ratio=1.15,
            primary_colour="&H0000E5FF",
        ),
    }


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
    styles: dict[str, SubtitleStyle] = field(default_factory=dict)
    fonts_dir: Path | None = None
    normalize_punctuation: bool = True
    config_path: Path | None = field(default=None, repr=False, compare=False)
    se_dir: Path | None = None
    sound_effects: dict[str, SoundEffectPreset] = field(default_factory=_default_sound_effects)
    auto_cut_whoosh: bool = False
    auto_intro_pop: bool = True
    vertical_layouts: dict[str, VerticalLayout] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.styles:
            styles = _default_subtitle_styles()
            styles["default"] = replace(
                styles["default"],
                font_name=self.font_name,
                primary_colour=self.primary_colour,
                outline_colour=self.outline_colour,
                border_style=self.border_style,
                outline=self.outline,
                shadow=self.shadow,
                alignment=self.alignment,
            )
            object.__setattr__(self, "styles", styles)

    def resolved_font_name(self, platform: str | None = None) -> str:
        target_platform = platform or sys.platform
        if target_platform == "win32" and self.font_name_windows:
            return self.font_name_windows
        return self.font_name

    def with_font_name(self, font_name: str) -> RenderConfig:
        styles = {key: replace(style, font_name=font_name) for key, style in self.styles.items()}
        return replace(self, font_name=font_name, font_name_windows=font_name, styles=styles)

    def resolved_fonts_dir(self, config_path: Path | None = None) -> Path:
        return self._resolve_asset_dir(self.fonts_dir, config_path) if self.fonts_dir else DEFAULT_FONTS_DIR

    def resolved_se_dir(self, config_path: Path | None = None) -> Path:
        return self._resolve_asset_dir(self.se_dir or Path("se"), config_path)

    def _resolve_asset_dir(self, directory: Path, config_path: Path | None) -> Path:
        if directory.is_absolute():
            return directory
        parent = (config_path or self.config_path or DEFAULT_CONFIG_PATH).resolve().parent
        # Repository and Pi configs live under config/, while staged configs sit beside fonts/.
        root = parent.parent if parent.name == "config" else parent
        return (root / directory).resolve()

    @property
    def base_subtitle_style(self) -> str:
        style = self.styles["default"]
        return (
            f"FontName={self.resolved_font_name()},"
            f"PrimaryColour={self.primary_colour},"
            f"OutlineColour={self.outline_colour},"
            f"BackColour={style.back_colour},"
            f"Bold={style.bold},"
            f"BorderStyle={self.border_style},"
            f"Outline={self.outline},"
            f"Shadow={self.shadow},"
            f"Alignment={self.alignment}"
        )


def default_render_config() -> RenderConfig:
    styles = _default_subtitle_styles()
    default = styles["default"]
    return RenderConfig(
        mask_presets={
            "なし": None,
            "IIDX": (1636, 36, 284, 664),
            "DDR": None,
        },
        blur_radius=20,
        blur_power=5,
        font_name=default.font_name,
        primary_colour=default.primary_colour,
        outline_colour=default.outline_colour,
        border_style=default.border_style,
        outline=default.outline,
        shadow=default.shadow,
        alignment=default.alignment,
        aspects={
            "16:9": AspectStyle(tag="16x9", font_size=106, margin_v=54),
            "9:16": AspectStyle(
                tag="9x16", font_size=76, margin_v=430, margin_h=150,
                play_res_x=1080, play_res_y=1920, scale_width=1080, scale_height=1920,
                intro_telop=OverlayStyle("top_center", 540, 688, 840, 48, 32, 14),
                persistent_title=replace(
                    _title_style("top_center", 540, 280, 900, 112, 8, 0), fade_in_ms=0,
                    text_outline_colour="&H00000000", text_outline=5, text_shadow=2,
                    boxed=False, max_height=120,
                ),
            ),
        },
        styles=styles,
        fonts_dir=Path("fonts"),
        se_dir=Path("se"),
    )


def _load_subtitle_style(raw: dict, fallback: SubtitleStyle) -> SubtitleStyle:
    return replace(
        fallback,
        tags=tuple(str(tag) for tag in raw.get("tags", fallback.tags)),
        font_name=str(raw.get("font_name", fallback.font_name)),
        bold=int(raw.get("bold", fallback.bold)),
        size_ratio=float(raw.get("size_ratio", fallback.size_ratio)),
        primary_colour=str(raw.get("primary_colour", fallback.primary_colour)),
        outline_colour=str(raw.get("outline_colour", fallback.outline_colour)),
        back_colour=str(raw.get("back_colour", fallback.back_colour)),
        border_style=int(raw.get("border_style", fallback.border_style)),
        outline=int(raw.get("outline", fallback.outline)),
        shadow=int(raw.get("shadow", fallback.shadow)),
        alignment=int(raw.get("alignment", fallback.alignment)),
    )


def _load_vertical_layout(raw: dict, key: str) -> VerticalLayout:
    crops = {}
    for name in ("full_crop", "top_crop", "bottom_crop"):
        rect = raw.get(name)
        if rect is None:
            continue
        if not isinstance(rect, list) or len(rect) != 4 or any(type(value) is not int for value in rect):
            raise ValueError(f"vertical_layouts.{key}.{name} must have 4 integers [x, y, w, h]")
        x, y, w, h = rect
        if min(x, y) < 0 or min(w, h) <= 0 or x + w > 1920 or y + h > 1080:
            raise ValueError(f"vertical_layouts.{key}.{name} must fit within 1920x1080")
        crops[name] = (x, y, w, h)
    return VerticalLayout(**crops)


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
    raw_styles = sub.get("styles") or {}
    # Older YAML files define the default subtitle style directly under subtitles.
    raw_styles = raw_styles | {"default": sub | (raw_styles.get("default") or {})}
    styles = {
        key: _load_subtitle_style(raw_styles.get(key) or {}, style)
        for key, style in fallback.styles.items()
    }
    default = styles["default"]

    raw_aspects = sub.get("aspects") or {}
    aspects: dict[str, AspectStyle] = {}
    for aspect_key, cfg in raw_aspects.items():
        aspect_default = fallback.aspects.get(aspect_key, fallback.aspects["16:9"])
        aspects[str(aspect_key)] = replace(
            aspect_default,
            tag=str(cfg.get("tag", aspect_default.tag)),
            font_size=int(cfg.get("font_size", aspect_default.font_size)),
            margin_v=int(cfg.get("margin_v", aspect_default.margin_v)),
            scale_width=int(cfg["scale_width"]) if cfg.get("scale_width") is not None else None,
            scale_height=int(cfg["scale_height"]) if cfg.get("scale_height") is not None else None,
            play_res_x=int(cfg.get("play_res_x", aspect_default.play_res_x)),
            play_res_y=int(cfg.get("play_res_y", aspect_default.play_res_y)),
            margin_h=int(cfg.get("margin_h", aspect_default.margin_h)),
            split_intro_y=int(cfg.get("split_intro_y", aspect_default.split_intro_y)),
        )
    raw_overlays = sub.get("overlays") or {}
    for aspect_key, aspect in (aspects or fallback.aspects).items():
        layout = raw_aspects.get(aspect_key) or {}
        overlays = {
            key: replace(getattr(aspect, key), **((raw_overlays.get(key) or {}) | (layout.get(key) or {})))
            for key in ("intro_telop", "persistent_title")
        }
        aspects[aspect_key] = replace(aspect, **overlays)

    raw_win_font = sub.get("font_name_windows", fallback.font_name_windows)
    font_name_windows = str(raw_win_font) if raw_win_font else None

    se = raw.get("sound_effects") or {}
    raw_effects = se.get("presets") or {}
    auto_cut_whoosh = se.get("auto_cut_whoosh", fallback.auto_cut_whoosh)
    if not isinstance(auto_cut_whoosh, bool):
        raise TypeError("sound_effects.auto_cut_whoosh must be a boolean")
    auto_intro_pop = se.get("auto_intro_pop", fallback.auto_intro_pop)
    if not isinstance(auto_intro_pop, bool):
        raise TypeError("sound_effects.auto_intro_pop must be a boolean")
    sound_effects = {}
    for key, base in fallback.sound_effects.items():
        preset = raw_effects.get(key) or {}
        sound_effects[key] = replace(
            base,
            tags=tuple(str(tag) for tag in preset.get("tags", base.tags)),
            file=str(preset.get("file", base.file)),
            volume_db=float(preset.get("volume_db", base.volume_db)),
        )

    return RenderConfig(
        mask_presets=mask_presets,
        blur_radius=int(blur.get("luma_radius", fallback.blur_radius)),
        blur_power=int(blur.get("luma_power", fallback.blur_power)),
        font_name=default.font_name,
        font_name_windows=font_name_windows,
        primary_colour=default.primary_colour,
        outline_colour=default.outline_colour,
        border_style=default.border_style,
        outline=default.outline,
        shadow=default.shadow,
        alignment=default.alignment,
        aspects=aspects,
        styles=styles,
        fonts_dir=Path(sub["fonts_dir"]) if sub.get("fonts_dir") else None,
        normalize_punctuation=sub.get("normalize_punctuation", fallback.normalize_punctuation),
        config_path=target.resolve(),
        se_dir=Path(se["se_dir"]) if se.get("se_dir") else fallback.se_dir,
        sound_effects=sound_effects,
        auto_cut_whoosh=auto_cut_whoosh,
        auto_intro_pop=auto_intro_pop,
        vertical_layouts={
            str(key): _load_vertical_layout(layout, str(key))
            for key, layout in (raw.get("vertical_layouts") or {}).items()
        },
    )
