"""SubRip subtitle parsing and formatting."""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

from clip_pipeline.presets import RenderConfig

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



def format_srt_time(seconds: float) -> str:
    ms = round(max(0.0, seconds) * 1000)
    hours, rem = divmod(ms, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, millis = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def segments_to_srt(segments: Iterable[tuple[float, float, str]]) -> str:
    blocks: list[str] = []
    idx = 0
    for start_sec, end_sec, raw_text in segments:
        text = raw_text.strip()
        if not text:
            continue
        idx += 1
        blocks.append(
            f"{idx}\n"
            f"{format_srt_time(start_sec)} --> {format_srt_time(end_sec)}\n"
            f"{text}\n"
        )
    return "\n".join(blocks)
