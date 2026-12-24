"""Convert SubRip cues into styled ASS subtitles for libass."""

from __future__ import annotations

import re
from bisect import bisect_right
from collections.abc import Sequence
from dataclasses import replace
from itertools import accumulate
from math import ceil
from pathlib import Path
from unicodedata import combining, east_asian_width

from clip_pipeline.cuts import TimeRange, shift_cues
from clip_pipeline.presets import AspectStyle, OverlayStyle, RenderConfig, SubtitleStyle
from clip_pipeline.se import extract_cue_tags
from clip_pipeline.srt import SrtCue, extract_style_tag, parse_srt

__all__ = [
    "SrtCue", "convert_srt_file_to_ass", "extract_style_tag", "normalize_subtitle_text", "parse_srt", "srt_to_ass",
]

def normalize_subtitle_text(text: str) -> str:
    lines = []
    for line in text.splitlines():
        line = re.sub(r"[。、 ]+", " ", line).strip(" ")
        if line:
            lines.append(line)
    return "\n".join(lines)


def _ass_time(milliseconds: int) -> str:
    seconds, centiseconds = divmod((milliseconds + 5) // 10, 100)
    minutes, seconds = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours}:{minutes:02d}:{seconds:02d}.{centiseconds:02d}"


def _style_line(style: SubtitleStyle, aspect: AspectStyle, font_name: str) -> str:
    font_size = round(aspect.font_size * style.size_ratio)
    return (
        f"Style: {style.name},{font_name},{font_size},{style.primary_colour},&H000000FF,"
        f"{style.outline_colour},{style.back_colour},{style.bold},0,0,0,100,100,0,0,"
        f"{style.border_style},{style.outline},{style.shadow},{style.alignment},"
        f"{aspect.margin_h},{aspect.margin_h},{aspect.margin_v},1"
    )


def _glyph_width(char: str) -> float:
    # Estimated advance in units of the Mplus Fontsize as rendered by libass.
    if combining(char):
        return 0.0
    if east_asian_width(char) in {"F", "W", "A"}:
        return 0.715
    if char in "MWmw@%&":
        return 0.68
    if char in "Iil.,:!|'":
        return 0.27
    if char.isupper() or char.isdigit():
        return 0.48
    return 0.38


def _wrap_overlay(text: str, width: float, font_size: int) -> list[tuple[str, float]]:
    lines = []
    for paragraph in text.strip().expandtabs(4).splitlines():
        paragraph = paragraph.strip()
        if not paragraph:
            lines.append(("", 0.0))
            continue
        advances = list(accumulate((_glyph_width(char) * font_size for char in paragraph), initial=0.0))
        start = 0
        while start < len(paragraph):
            total = advances[-1] - advances[start]
            if total <= width:
                lines.append((paragraph[start:], total))
                break
            limit = bisect_right(advances, advances[start] + width, lo=start + 1) - 1
            ideal_width = total / ceil(total / width)
            breaks = [
                i for i in range(start + 1, limit + 1)
                if advances[i] - advances[start] >= ideal_width * 0.85
                and (paragraph[i].isspace() or paragraph[i - 1] in "、。！？!?・")
            ]
            cut = min(
                breaks or range(start + 1, limit + 1),
                key=lambda i: abs(advances[i] - advances[start] - ideal_width),
            )
            line = paragraph[start:cut].rstrip()
            lines.append((line, advances[start + len(line)] - advances[start]))
            start = cut
            while start < len(paragraph) and paragraph[start].isspace():
                start += 1
    return lines


def _rounded_box(x: float, y: float, w: float, h: float, radius: float) -> str:
    r = min(radius, w / 2, h / 2)
    k = r * 0.55228475
    right, bottom = x + w, y + h
    # Each b command draws one 90° arc.
    path = (
        ("m", x + r, y), ("l", right - r, y),
        ("b", right - r + k, y, right, y + r - k, right, y + r),
        ("l", right, bottom - r),
        ("b", right, bottom - r + k, right - r + k, bottom, right - r, bottom),
        ("l", x + r, bottom),
        ("b", x + r - k, bottom, x, bottom - r + k, x, bottom - r),
        ("l", x, y + r),
        ("b", x, y + r - k, x + r - k, y, x + r, y),
    )
    return " ".join(f"{op} " + " ".join(f"{p:.2f}".rstrip("0").rstrip(".") for p in points) for op, *points in path)


def _colour(channel: int, colour: str) -> str:
    alpha, bgr = colour[2:4], colour[-6:]
    return rf"\{channel}c&H{bgr}&\{channel}a&H{alpha}&"


def _escape_overlay(text: str) -> str:
    # A word joiner keeps literal backslashes from forming ASS hard spaces or line breaks.
    return text.replace("\\", "\\\u2060").replace("{", r"\{").replace("}", r"\}")


def _overlay_dialogues(
    name: str, text: str, style: OverlayStyle, start_ms: int, end_ms: int, fade_in: int, fade_out: int,
    *, auto_wrap: bool = True,
) -> list[str]:
    fs = style.font_size
    accent = style.accent_mode if style.boxed and style.accent_thickness > 0 else "none"
    thickness = style.accent_thickness
    left_extra = thickness + round(style.corner_radius * 0.85) if accent == "left" else 0
    top_extra = 2 * thickness + 2 if accent == "top" else 0
    bottom_extra = 2 * thickness + 2 if accent == "bottom" else 0
    horizontal_padding = 2 * style.padding_x + left_extra
    available_width = style.max_width - horizontal_padding
    if available_width < fs:
        raise ValueError("overlay max_width must allow for its text and padding")
    span = f"{_ass_time(start_ms)},{_ass_time(end_ms)},{name},,0,0,0,,"
    fade = rf"\fad({fade_in},{fade_out})" if fade_in or fade_out else ""
    if not style.boxed:
        band_height = style.max_height or fs
        available_height = band_height - 2 * (style.text_outline + style.text_shadow)
        if auto_wrap:
            lines = _wrap_overlay(text, available_width, fs)
            while fs > 1 and (len(lines) - 0.15) * fs > max(1, available_height):
                fs -= 1
                lines = _wrap_overlay(text, available_width, fs)
            title_lines = [line for line, _ in lines]
        else:
            # Keep authored line breaks and fit the widest line and the whole title.
            title_lines = [line.strip() for line in text.strip().expandtabs(4).splitlines()]
            widest = max(sum(_glyph_width(char) for char in line) for line in title_lines)
            width_limit = int(available_width / widest) if widest else fs
            height_limit = int(available_height / (len(title_lines) - 0.15))
            fs = max(1, min(fs, width_limit, height_limit))
        cx = style.x if style.anchor == "top_center" else style.x + style.max_width / 2
        cy = style.y + band_height / 2 + style.y_nudge
        size = rf"\fs{fs}" if fs != style.font_size else ""
        escaped = r"\N".join(_escape_overlay(line) for line in title_lines)
        return [rf"Dialogue: 2,{span}{{\q2\an5\pos({cx:g},{cy:g}){size}{fade}}}{escaped}"]

    lines = _wrap_overlay(text, available_width, fs)
    w = min(style.max_width, ceil(max(width for _, width in lines)) + horizontal_padding)
    text_height = (len(lines) - 1 + 0.70) * fs
    h = ceil(text_height) + 2 * style.padding_y + top_extra + bottom_extra
    x = style.x - w / 2 if style.anchor == "top_center" else style.x
    y = style.y
    cx = x + (w + left_extra) / 2
    cy = y + style.padding_y + top_extra + text_height / 2 + style.y_nudge
    drawing = r"\an7\pos(0,0)\p1"
    box_tags = (
        f"{_colour(1, style.box_fill_colour)}{_colour(3, style.box_border_colour)}"
        rf"\bord{style.box_border:g}\xshad0\yshad{style.box_shadow_y}\blur1.5"
        f"{_colour(4, style.box_shadow_colour)}"
    )
    box = _rounded_box(x, y, w, h, style.corner_radius)
    events = [f"Dialogue: 1,{span}{{{drawing}{fade}{box_tags}}}{box}"]
    if accent != "none":
        inset = 2 * thickness
        if accent == "left":
            end_gap = max(inset, style.corner_radius - 1)
            bar = _rounded_box(x + inset, y + end_gap, thickness, h - 2 * end_gap, thickness / 2)
        else:
            bar_y = y + inset if accent == "top" else y + h - inset - thickness
            bar = _rounded_box(x + inset, bar_y, w - 2 * inset, thickness, thickness / 2)
        colour = _colour(1, style.accent_colour)
        events.append(rf"Dialogue: 1,{span}{{{drawing}{fade}\bord0\shad0{colour}}}{bar}")
    escaped = r"\N".join(_escape_overlay(line) for line, _ in lines)
    events.append(rf"Dialogue: 2,{span}{{\q2\an5\pos({cx:g},{cy:g}){fade}}}{escaped}")
    return events


def srt_to_ass(
    srt_text: str,
    *,
    config: RenderConfig,
    aspect: str = "16:9",
    normalize_punctuation: bool | None = None,
    cut_ranges: Sequence[TimeRange] | None = None,
    enable_se: bool = True,
    intro_text: str = "",
    title_text: str = "",
    edited_duration_ms: int = 0,
    split_intro: bool = False,
) -> str:
    aspect_key = aspect or "16:9"
    if aspect_key not in config.aspects:
        raise ValueError(
            f"未対応の出力比率です（{', '.join(config.aspects)} を指定）: {aspect_key}"
        )
    aspect_cfg = config.aspects[aspect_key]
    if normalize_punctuation is None:
        normalize_punctuation = config.normalize_punctuation

    lines = [
        "[Script Info]",
        "ScriptType: v4.00+",
        f"PlayResX: {aspect_cfg.play_res_x}",
        f"PlayResY: {aspect_cfg.play_res_y}",
        "WrapStyle: 0",
        "ScaledBorderAndShadow: yes",
        "",
        "[V4+ Styles]",
        (
            "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
            "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, "
            "Shadow, Alignment, MarginL, MarginR, MarginV, Encoding"
        ),
    ]
    for key, style in config.styles.items():
        font_name = config.resolved_font_name() if key == "default" else style.font_name
        lines.append(_style_line(style, aspect_cfg, font_name))
    intro, title = aspect_cfg.intro_telop, aspect_cfg.persistent_title
    if aspect_key == "9:16" and split_intro:
        intro = replace(intro, y=aspect_cfg.split_intro_y)
    intro_end = min(intro.end_ms, edited_duration_ms) if intro_text.strip() else 0
    overlays = []
    if intro_end > intro.start_ms:
        fade_limit = (intro_end - intro.start_ms) // 3
        overlays.append(("IntroTelop", intro_text, intro, intro.start_ms, intro_end,
                         min(intro.fade_in_ms, fade_limit), min(intro.fade_out_ms, fade_limit)))
    title_start = 0 if aspect_key == "9:16" else intro_end
    if title_text.strip() and edited_duration_ms > title_start:
        # Round up to an ASS centisecond so the title covers the final frame.
        title_end = edited_duration_ms + 4 if aspect_key == "9:16" else edited_duration_ms
        overlays.append(("PersistentTitle", title_text, title, title_start, title_end,
                         title.fade_in_ms if title_start else 0, 0))
    for name, _, style, *_ in overlays:
        lines.append(
            f"Style: {name},{style.font_name},{style.font_size},{style.text_colour},&H000000FF,"
            f"{style.text_outline_colour},&H80000000,{style.bold},0,0,0,100,100,0,0,"
            f"1,{style.text_outline:g},{style.text_shadow:g},5,0,0,0,1"
        )
    lines.extend([
        "",
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ])
    for cue in parse_srt(srt_text):
        style_key, text, _ = extract_cue_tags(cue.text, config, enable_se=enable_se)
        if cut_ranges:
            shifted = shift_cues([cue], cut_ranges)
            if not shifted:
                continue
            cue = shifted[0]
        if normalize_punctuation:
            text = normalize_subtitle_text(text)
        if not text.strip():
            continue
        escaped = text.replace("{", r"\{").replace("}", r"\}").replace("\n", r"\N")
        style_name = config.styles[style_key].name
        lines.append(
            f"Dialogue: 0,{_ass_time(cue.start_ms)},{_ass_time(cue.end_ms)},{style_name},,0,0,0,,{escaped}"
        )
    for overlay in overlays:
        lines.extend(_overlay_dialogues(*overlay, auto_wrap=aspect_key != "9:16" or overlay[0] != "PersistentTitle"))
    return "\n".join(lines) + "\n"


def convert_srt_file_to_ass(
    srt_path: Path,
    ass_path: Path,
    *,
    config: RenderConfig,
    aspect: str = "16:9",
    normalize_punctuation: bool | None = None,
    cut_ranges: Sequence[TimeRange] | None = None,
    enable_se: bool = True,
) -> None:
    ass = srt_to_ass(
        srt_path.read_text(encoding="utf-8-sig"),
        config=config,
        aspect=aspect,
        normalize_punctuation=normalize_punctuation,
        cut_ranges=cut_ranges,
        enable_se=enable_se,
    )
    ass_path.write_text(ass, encoding="utf-8", newline="\n")
