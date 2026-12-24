"""Parse SRT sound-effect tags and place their audio on the edited timeline."""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import accumulate
from pathlib import Path

from clip_pipeline.cuts import (
    TimeRange,
    compute_keep_ranges,
    merge_cut_ranges,
    shift_cues,
    shift_timestamp_ms,
)
from clip_pipeline.presets import RenderConfig, SoundEffectPreset
from clip_pipeline.srt import extract_style_tag, parse_srt

SUPPORTED_SE_EXTENSIONS = (".wav", ".mp3", ".m4a", ".ogg", ".flac")
_WHOOSH_DEDUP_WINDOW_MS = 100
_SE_TAG = re.compile(r"^\[se[:：]([^\[\]\r\n]*)\]\s*", re.IGNORECASE)
logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SoundEffectCue:
    time_ms: int
    preset_key: str


@dataclass(frozen=True)
class SoundEffectEvent:
    time_ms: int
    preset_key: str
    file_path: Path
    volume_db: float


def extract_cue_tags(
    text: str, config: RenderConfig, *, enable_se: bool = True,
) -> tuple[str, str, tuple[str, ...]]:
    remaining = text.lstrip()
    style_key = None
    effects = []
    found_se = False
    while remaining:
        match = _SE_TAG.match(remaining)
        if match:
            found_se = True
            if enable_se:
                name = match[1].strip()
                effects.append(_preset_key(name, config))
            remaining = remaining[match.end():]
            continue
        key, stripped = extract_style_tag(remaining, config)
        if stripped == remaining:
            break
        if style_key is None:
            style_key = key
        remaining = stripped

    if not found_se:
        # Untagged and style-only SRTs retain the legacy single-style extraction.
        style_key, remaining = extract_style_tag(text, config)
    return style_key or "default", remaining, tuple(effects)


def _preset_key(name: str, config: RenderConfig) -> str:
    if not name:
        raise ValueError("効果音タグ [se:...] の名前が空です")
    folded = name.casefold()
    for key in config.sound_effects:
        if key.casefold() == folded:
            return key
    for key, preset in config.sound_effects.items():
        if any(tag.casefold() == folded for tag in preset.tags):
            return key
    raise ValueError(f"未定義の効果音タグです: [se:{name}]")


def extract_se_cues(
    srt_text: str,
    config: RenderConfig,
    *,
    cut_ranges: Sequence[TimeRange] | None = None,
    min_duration_ms: int = 50,
) -> list[SoundEffectCue]:
    cuts = merge_cut_ranges(cut_ranges or ())
    effects = []
    for cue in parse_srt(srt_text):
        _, text, preset_keys = extract_cue_tags(cue.text, config)
        if not preset_keys:
            continue
        time_ms = cue.start_ms
        if cuts and text.strip():
            shifted = shift_cues([cue], cuts, min_duration_ms=min_duration_ms)
            if not shifted:
                continue
            time_ms = shifted[0].start_ms
        elif cuts:
            if any(cut.start_ms <= time_ms < cut.end_ms for cut in cuts):
                continue
            time_ms = shift_timestamp_ms(time_ms, cuts)
        effects.extend(SoundEffectCue(time_ms, key) for key in preset_keys)
    return effects


def resolve_se_file(preset: SoundEffectPreset, se_dir: Path) -> Path:
    name = preset.file
    if name in {"", ".", ".."} or any(char in name for char in "/\\:\0"):
        raise ValueError(f"効果音 {preset.name} にはファイル名だけを指定してください: {name!r}")

    path = se_dir / name
    if path.suffix:
        if path.suffix.lower() not in SUPPORTED_SE_EXTENSIONS:
            raise ValueError(f"効果音 {preset.name} の拡張子に対応していません: {path.suffix}")
        candidates = [path]
    else:
        candidates = [se_dir / f"{name}{extension}" for extension in SUPPORTED_SE_EXTENSIONS]
    for candidate in candidates:
        if not candidate.is_symlink() and candidate.is_file():
            return candidate
    expected = f"{se_dir.name or '.'}/{name}"
    if not path.suffix:
        extensions = "/".join(SUPPORTED_SE_EXTENSIONS)
        expected += f" [{extensions}]"
    raise FileNotFoundError(f"効果音 {preset.name} のファイルが見つかりません ({expected})")


def resolve_se_events(
    cues: Sequence[SoundEffectCue],
    config: RenderConfig,
    se_dir: Path,
    *,
    cut_ranges: Sequence[TimeRange] | None = None,
    duration_ms: int | None = None,
    estimate_cut_whoosh: bool = False,
    intro_text: str = "",
    aspect: str = "16:9",
) -> list[SoundEffectEvent]:
    auto_whoosh = config.auto_cut_whoosh and (duration_ms is not None or estimate_cut_whoosh)
    auto_pop = config.auto_intro_pop and bool(intro_text.strip())
    if not cues and not auto_pop and not (auto_whoosh and cut_ranges):
        return []
    keeps = compute_keep_ranges(cut_ranges, duration_ms) if cut_ranges else []
    effective_duration_ms = duration_ms
    if duration_ms is not None and keeps:
        effective_duration_ms = sum(end - start for start, end in keeps if end is not None)

    events = []
    files: dict[str, Path] = {}
    for cue in cues:
        if effective_duration_ms is not None and cue.time_ms >= effective_duration_ms:
            continue
        preset = config.sound_effects[cue.preset_key]
        if cue.preset_key not in files:
            files[cue.preset_key] = resolve_se_file(preset, se_dir)
        events.append(SoundEffectEvent(cue.time_ms, cue.preset_key, files[cue.preset_key], preset.volume_db))

    if auto_pop and (pop := config.sound_effects.get("pop")) is not None:
        intro = config.aspects[aspect].intro_telop
        start_ms = intro.start_ms
        if intro.end_ms > start_ms and (effective_duration_ms is None or start_ms < effective_duration_ms):
            try:
                path = files.get("pop") or resolve_se_file(pop, se_dir)
            except FileNotFoundError as exc:
                logger.warning("冒頭テロップの自動効果音をスキップ: %s", exc)
            else:
                events.append(SoundEffectEvent(start_ms, "pop", path, pop.volume_db))

    if not auto_whoosh or len(keeps) < 2 or (whoosh := config.sound_effects.get("whoosh")) is None:
        return events

    # The end of each retained segment except the last is a join on the edited timeline.
    manual_times = [event.time_ms for event in events if event.preset_key == "whoosh"]
    joins = accumulate(end - start for start, end in keeps[:-1] if end is not None)
    auto_times = [
        join_ms for join_ms in joins
        if all(abs(join_ms - time_ms) > _WHOOSH_DEDUP_WINDOW_MS for time_ms in manual_times)
    ]
    if auto_times:
        try:
            path = files.get("whoosh") or resolve_se_file(whoosh, se_dir)
        except FileNotFoundError as exc:
            logger.warning("カット境界の自動効果音をスキップ: %s", exc)
        else:
            events.extend(SoundEffectEvent(time_ms, "whoosh", path, whoosh.volume_db) for time_ms in auto_times)
    return events
