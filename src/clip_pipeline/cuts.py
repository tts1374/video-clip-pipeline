"""Parse dead-air cuts and map clip-relative times onto the edited timeline."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from clip_pipeline.srt import SrtCue

_TIMESTAMP = r"(?:[0-9]+:){0,2}[0-9]+(?:[.,][0-9]{1,3})?"
_SEPARATORS = re.compile(r"[\s,、;]*")
# Match a whole range before consuming separators because commas can also be decimal marks.
_CUT_RANGE = re.compile(
    rf"({_TIMESTAMP})[^\S\r\n]*[-~〜–—][^\S\r\n]*({_TIMESTAMP})"
    r"[^\S\r\n]*(?=[,、;\r\n]|$)"
)


@dataclass(frozen=True)
class TimeRange:
    start_ms: int
    end_ms: int

    @property
    def start_sec(self) -> float:
        return self.start_ms / 1000

    @property
    def end_sec(self) -> float:
        return self.end_ms / 1000

    @property
    def duration_ms(self) -> int:
        return self.end_ms - self.start_ms


SplitRanges = Sequence[TimeRange] | Literal["all"]


def parse_timestamp_ms(raw: str) -> int:
    timestamp = raw.strip().replace(",", ".")
    if not re.fullmatch(_TIMESTAMP, timestamp):
        raise ValueError(f"時刻の形式が正しくありません: {raw!r}")
    whole, _, fraction = timestamp.partition(".")
    fields = [int(field) for field in whole.split(":")]
    if any(field >= 60 for field in fields[1:]):
        raise ValueError(f"時刻の分または秒が範囲外です: {raw!r}")
    seconds = 0
    for field in fields:
        seconds = seconds * 60 + field
    return seconds * 1000 + int(fraction.ljust(3, "0"))


def merge_cut_ranges(ranges: Sequence[TimeRange]) -> list[TimeRange]:
    merged: list[TimeRange] = []
    for cut in sorted(ranges, key=lambda cut: (cut.start_ms, cut.end_ms)):
        if merged and cut.start_ms <= merged[-1].end_ms:
            previous = merged[-1]
            merged[-1] = TimeRange(previous.start_ms, max(previous.end_ms, cut.end_ms))
        else:
            merged.append(cut)
    return merged


def _parse_ranges(spec: str | None, label: str) -> list[TimeRange]:
    spec = spec or ""
    ranges = []
    cursor = 0
    while (cursor := _SEPARATORS.match(spec, cursor).end()) < len(spec):
        match = _CUT_RANGE.match(spec, cursor)
        if match is None:
            raise ValueError(f"{label}の形式が正しくありません: {spec[cursor:]!r}")
        start, end = map(parse_timestamp_ms, match.groups())
        if start >= end:
            raise ValueError(f"{label}の終了時刻は開始時刻より後にしてください: {match[0]!r}")
        ranges.append(TimeRange(start, end))
        cursor = match.end()
    return merge_cut_ranges(ranges)


def parse_cut_ranges(spec: str | None) -> list[TimeRange]:
    return _parse_ranges(spec, "カット区間")


def parse_split_ranges(spec: str | None) -> SplitRanges:
    if (spec or "").strip().lower() in {"all", "00:00-end"}:
        return "all"
    return _parse_ranges(spec, "2分割区間")


def compute_keep_ranges(
    cuts: Sequence[TimeRange], duration_ms: int | None = None,
) -> list[tuple[int, int | None]]:
    if not cuts:
        return [(0, duration_ms)]
    if duration_ms is not None:
        if duration_ms <= 0:
            raise ValueError("動画の長さは 0 より大きい必要があります")
        for cut in cuts:
            if cut.start_ms >= duration_ms:
                raise ValueError(f"カット区間の開始時刻が動画の長さ以上です: {cut.start_sec:.3f} 秒")

    keeps: list[tuple[int, int | None]] = []
    cursor = 0
    for cut in merge_cut_ranges(cuts):
        if cursor < cut.start_ms:
            keeps.append((cursor, cut.start_ms))
        cursor = cut.end_ms if duration_ms is None else min(cut.end_ms, duration_ms)
    if duration_ms is None or cursor < duration_ms:
        keeps.append((cursor, duration_ms))
    if not keeps:
        raise ValueError("カット区間により動画全体が削除されるため処理できません")
    return keeps


def _shift_merged_timestamp_ms(ts_ms: int, cuts: Sequence[TimeRange]) -> int:
    removed_ms = 0
    for cut in cuts:
        if ts_ms <= cut.start_ms:
            break
        removed_ms += min(ts_ms, cut.end_ms) - cut.start_ms
    return ts_ms - removed_ms


def shift_timestamp_ms(ts_ms: int, cuts: Sequence[TimeRange]) -> int:
    return _shift_merged_timestamp_ms(ts_ms, merge_cut_ranges(cuts))


def shift_split_ranges(
    ranges: SplitRanges, cuts: Sequence[TimeRange], duration_ms: int | None,
) -> SplitRanges:
    if ranges == "all":
        return ranges
    merged_cuts = merge_cut_ranges(cuts)
    shifted = []
    for time_range in ranges:
        start, end = time_range.start_ms, time_range.end_ms
        if duration_ms is not None:
            end = min(end, duration_ms)
        if start < end:
            start = _shift_merged_timestamp_ms(start, merged_cuts)
            end = _shift_merged_timestamp_ms(end, merged_cuts)
            if start < end:
                shifted.append(TimeRange(start, end))
    return merge_cut_ranges(shifted)


def shift_cues(
    cues: Sequence[SrtCue], cuts: Sequence[TimeRange], *, min_duration_ms: int = 50,
) -> list[SrtCue]:
    merged = merge_cut_ranges(cuts)
    shifted = []
    for cue in cues:
        start = _shift_merged_timestamp_ms(cue.start_ms, merged)
        end = _shift_merged_timestamp_ms(cue.end_ms, merged)
        if end - start >= min_duration_ms:
            shifted.append(replace(cue, start_ms=start, end_ms=end))
    return shifted
