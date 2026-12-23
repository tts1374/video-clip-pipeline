"""Convert SubRip cues into styled ASS subtitles for libass."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from clip_pipeline.cuts import TimeRange, shift_cues
from clip_pipeline.presets import AspectStyle, RenderConfig, SubtitleStyle

_SRT_TIME = r"\d+:\d{2}:\d{2}[,.]\d{3}"
_SRT_HEADER = re.compile(
    rf"^(?:[ \t]*\d+[ \t]*\n)?[ \t]*(?P<start>{_SRT_TIME})[ \t]*-->[ \t]*"
    rf"(?P<end>{_SRT_TIME})(?:[ \t]+[^\n]*)?(?:\n|$)",
    re.MULTILINE,
)
_STYLE_TAG = re.compile(r"^\[([^[\]\r\n]+)\][ \t\r\n]*")


@dataclass(frozen=True)
class SrtCue:
    start_ms: int
    end_ms: int
    text: str


def _srt_time_ms(timestamp: str) -> int:
    hours, minutes, seconds, millis = map(int, re.split(r"[:,.]", timestamp))
    return ((hours * 60 + minutes) * 60 + seconds) * 1000 + millis


def parse_srt(srt_text: str) -> list[SrtCue]:
    text = srt_text.removeprefix("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    headers = list(_SRT_HEADER.finditer(text))
    cue_ends = [header.start() for header in headers[1:]] + [len(text)]
    cues = []
    for header, end in zip(headers, cue_ends):
        lines = text[header.end():end].split("\n")
        while lines and not lines[-1].strip(" \t"):
            lines.pop()
        cues.append(SrtCue(
            start_ms=_srt_time_ms(header["start"]),
            end_ms=_srt_time_ms(header["end"]),
            text="\n".join(lines),
        ))
    return cues


def extract_style_tag(text: str, config: RenderConfig) -> tuple[str, str]:
    match = _STYLE_TAG.match(text)
    if match:
        tag = match[1].casefold()
        for key, style in config.styles.items():
            if any(tag == alias.casefold() for alias in style.tags):
                return key, text[match.end():]
    return "default", text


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


def srt_to_ass(
    srt_text: str,
    *,
    config: RenderConfig,
    aspect: str = "16:9",
    normalize_punctuation: bool | None = None,
    cut_ranges: Sequence[TimeRange] | None = None,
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
    lines.extend([
        "",
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ])
    cues = parse_srt(srt_text)
    if cut_ranges:
        cues = shift_cues(cues, cut_ranges)
    for cue in cues:
        style_key, text = extract_style_tag(cue.text, config)
        if normalize_punctuation:
            text = normalize_subtitle_text(text)
        if not text.strip():
            continue
        escaped = text.replace("{", r"\{").replace("}", r"\}").replace("\n", r"\N")
        style_name = config.styles[style_key].name
        lines.append(
            f"Dialogue: 0,{_ass_time(cue.start_ms)},{_ass_time(cue.end_ms)},{style_name},,0,0,0,,{escaped}"
        )
    return "\n".join(lines) + "\n"


def convert_srt_file_to_ass(
    srt_path: Path,
    ass_path: Path,
    *,
    config: RenderConfig,
    aspect: str = "16:9",
    normalize_punctuation: bool | None = None,
    cut_ranges: Sequence[TimeRange] | None = None,
) -> None:
    ass = srt_to_ass(
        srt_path.read_text(encoding="utf-8-sig"),
        config=config,
        aspect=aspect,
        normalize_punctuation=normalize_punctuation,
        cut_ranges=cut_ranges,
    )
    ass_path.write_text(ass, encoding="utf-8", newline="\n")
