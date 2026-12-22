"""SRT subtitle formatting utilities."""

from __future__ import annotations

from collections.abc import Iterable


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
