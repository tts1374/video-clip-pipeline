"""FFmpeg command construction for subtitle burn-in, mask blur, and aspect conversion."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

from clip_pipeline.cuts import (
    SplitRanges,
    TimeRange,
    compute_keep_ranges,
    shift_split_ranges,
)
from clip_pipeline.presets import (
    MaskRect,
    RenderConfig,
    VerticalLayout,
    default_render_config,
    load_render_config,
)
from clip_pipeline.se import SoundEffectEvent

CUT_AUDIO_FADE_SEC = 0.015


def escape_ffmpeg_filter_path(path: str | Path) -> str:
    """Escape a path inside single quotes in an FFmpeg filtergraph."""
    normalized = str(path).replace("\\", "/")
    # An apostrophe needs escaping in both the filtergraph and the filter option.
    return (
        normalized.replace(":", r"\:")
        .replace("'", r"\'\''")
        .replace("[", r"\[")
        .replace("]", r"\]")
    )


def _cut_filters(
    keeps: Sequence[tuple[int, int | None]], has_audio: bool, audio_fade_sec: float,
) -> tuple[list[str], str, str]:
    filters = []
    concat_inputs = []
    for i, (start_ms, end_ms) in enumerate(keeps):
        trim = f"start={start_ms / 1000:.3f}"
        if end_ms is not None:
            trim += f":end={end_ms / 1000:.3f}"
        video = f"[v_seg_{i}]"
        filters.append(f"[0:v]trim={trim},setpts=PTS-STARTPTS{video}")
        concat_inputs.append(video)
        if has_audio:
            audio = f"[a_seg_{i}]"
            chain = f"[0:a]atrim={trim},asetpts=PTS-STARTPTS"
            seg_dur = None if end_ms is None else (end_ms - start_ms) / 1000
            fade = audio_fade_sec if seg_dur is None else min(audio_fade_sec, seg_dur / 2)
            if fade > 0:
                # An odd millisecond keep can need a half-millisecond fade.
                fade_time = f"{fade:.4f}".removesuffix("0")
                if i > 0:
                    chain += f",afade=t=in:st=0:d={fade_time}"
                if i < len(keeps) - 1 and seg_dur is not None:
                    fade_start = f"{seg_dur - fade:.4f}".removesuffix("0")
                    chain += f",afade=t=out:st={fade_start}:d={fade_time}"
            filters.append(chain + audio)
            concat_inputs.append(audio)

    audio_out = "[a_seg_0]" if has_audio else ""
    if len(keeps) == 1:
        return filters, "[v_seg_0]", audio_out

    audio_out = "[a_cut]" if has_audio else ""
    filters.append(f"{''.join(concat_inputs)}concat=n={len(keeps)}:v=1:a={int(has_audio)}[v_cut]{audio_out}")
    return filters, "[v_cut]", audio_out


def _sound_effect_filters(
    events: Sequence[SoundEffectEvent], audio_in: str, limiter_latency: bool,
) -> tuple[list[str], list[str]]:
    by_file: dict[Path, list[int]] = defaultdict(list)
    for index, event in enumerate(events):
        by_file[event.file_path].append(index)

    inputs = []
    filters = []
    for input_index, (path, indices) in enumerate(by_file.items(), start=1):
        inputs.extend(["-i", str(path)])
        chain = f"[{input_index}:a]aresample=48000,aformat=channel_layouts=stereo"
        if len(indices) > 1:
            chain += f",asplit={len(indices)}"
        filters.append(chain + "".join(f"[se_src_{i}]" for i in indices))

    outputs = []
    for index, event in enumerate(events):
        output = f"[se_{index}]"
        chain = f"[se_src_{index}]volume={event.volume_db:g}dB"
        if event.time_ms > 0:
            chain += f",adelay={event.time_ms}:all=1"
        filters.append(chain + output)
        outputs.append(output)

    mix = audio_in + "".join(outputs)
    if audio_in or len(events) > 1:
        duration = "first" if audio_in else "longest"
        mix += f"amix=inputs={len(events) + bool(audio_in)}:duration={duration}:dropout_transition=0:normalize=0,"
    if limiter_latency:
        mix += "alimiter=limit=0.95:level=0:latency=1"
    else:
        # FFmpeg 4.4 outputs the sample after the write position in its lookahead buffer.
        # At 48 kHz with a 5 ms attack, pad and remove the resulting 239 samples of delay.
        mix += (
            "aresample=48000,apad=pad_len=239,alimiter=limit=0.95:level=0:attack=5,"
            "atrim=start_sample=239,asetpts=PTS-239/SR/TB"
        )
    filters.append(mix + "[a_out]")
    return inputs, filters


def resolve_split_ranges(
    config: RenderConfig, mask_key: str, ranges: SplitRanges, cuts: Sequence[TimeRange], duration_ms: int | None,
) -> SplitRanges:
    layout = config.vertical_layouts.get(mask_key or "なし")
    return shift_split_ranges(ranges, cuts, duration_ms) if layout and layout.supports_split else ()


def _reference_crop(rect: MaskRect) -> str:
    x, y, w, h = rect
    return f"crop={w}*iw/1920:{h}*ih/1080:{x}*iw/1920:{y}*ih/1080"


def _vertical_filters(video_in: str, layout: VerticalLayout, split_ranges: SplitRanges) -> list[str]:
    full = split_ranges != "all"
    sources = ["[bg_src]"]
    if full:
        sources.append("[full_src]")
    if split_ranges:
        sources.extend(("[top_src]", "[bottom_src]"))
    filters = [
        f"{video_in}split={len(sources)}{''.join(sources)}",
        (
            "[bg_src]scale=180:320:flags=fast_bilinear,boxblur=8:2,"
            "scale=1080:1920:flags=fast_bilinear,setsar=1,eq=brightness=-0.10[v_bg]"
        ),
    ]
    enable_split = "+".join(
        f"gte(t,{r.start_sec:.3f})*lt(t,{r.end_sec:.3f})" for r in split_ranges
    ) if split_ranges and full else ""

    stages = []
    if full:
        stages.append(("full", layout.full_crop, 656, 608, f"not({enable_split})" if enable_split else ""))
    if split_ranges:
        stages.extend((
            ("top", layout.top_crop, 400, 760, enable_split),
            ("bottom", layout.bottom_crop, 1164, 452, enable_split),
        ))

    base = "[v_bg]"
    for index, (name, rect, top, height, enable) in enumerate(stages):
        crop = f"{_reference_crop(rect)}," if rect else ""
        # Round to even dimensions for yuv420p while preserving the source display aspect.
        fit = f"scale=w='min(1080,round({height}*dar/2)*2)':h='min({height},round(1080/dar/2)*2)'"
        filters.append(f"[{name}_src]{crop}{fit},setsar=1[v_{name}]")
        enable_option = f":enable='{enable}'" if enable else ""
        output = "[v_vertical]" if not split_ranges else f"[v_layout_{index}]"
        filters.append(f"{base}[v_{name}]overlay=(W-w)/2:{top}+({height}-h)/2{enable_option}{output}")
        base = output
    if split_ranges:
        enable_option = f":enable='{enable_split}'" if enable_split else ""
        filters.append(f"{base}drawbox=x=0:y=1160:w=1080:h=4:color=0x181818:t=fill{enable_option}[v_vertical]")
    return filters


def build_render_command(
    *,
    clip_id: str,
    raw_path: str | Path,
    srt_path: str | Path,
    out_dir: str | Path,
    aspect: str = "16:9",
    mask_key: str = "なし",
    config: RenderConfig | None = None,
    video_codec: str = "libx264",
    preset: str = "fast",
    crf: int = 20,
    fonts_dir: str | Path | None = None,
    cut_ranges: Sequence[TimeRange] | None = None,
    split_ranges: SplitRanges = (),
    duration_ms: int | None = None,
    has_audio: bool = True,
    audio_fade_sec: float = CUT_AUDIO_FADE_SEC,
    se_events: Sequence[SoundEffectEvent] | None = None,
    limiter_latency: bool = True,
    overlay_ass_path: Path | None = None,
) -> tuple[str, list[str]]:
    aspect_key = aspect or "16:9"
    cfg = config or (load_render_config() if aspect_key == "9:16" else default_render_config())
    if aspect_key not in cfg.aspects:
        raise ValueError(
            f"未対応の出力比率です（{', '.join(cfg.aspects.keys())} を指定）: {aspect_key}"
        )
    aspect_cfg = cfg.aspects[aspect_key]

    resolved_mask_key = mask_key or "なし"
    if resolved_mask_key not in cfg.mask_presets:
        raise ValueError(
            f"未定義のマスク設定です: {resolved_mask_key}（利用可能: {list(cfg.mask_presets.keys())}）"
        )
    mask_rect = cfg.mask_presets[resolved_mask_key]

    escaped_subtitles = escape_ffmpeg_filter_path(srt_path)
    if Path(srt_path).suffix.lower() == ".ass":
        subtitle_filter = f"ass='{escaped_subtitles}'"
    else:
        force_style = (
            f"{cfg.base_subtitle_style},"
            f"FontSize={aspect_cfg.font_size},"
            f"MarginV={aspect_cfg.margin_v}"
        )
        if aspect_key == "9:16":
            force_style += (
                f",MarginL={aspect_cfg.margin_h},MarginR={aspect_cfg.margin_h}"
                f",PlayResX={aspect_cfg.play_res_x},PlayResY={aspect_cfg.play_res_y}"
            )
        subtitle_filter = f"subtitles='{escaped_subtitles}':force_style='{force_style}'"
    if fonts_dir is not None:
        subtitle_filter += f":fontsdir='{escape_ffmpeg_filter_path(fonts_dir)}'"
    if overlay_ass_path is not None:
        # A supplied ASS script retains its own resolution, styles and event layers.
        subtitle_filter += f",ass='{escape_ffmpeg_filter_path(overlay_ass_path)}'"
        if fonts_dir is not None:
            subtitle_filter += f":fontsdir='{escape_ffmpeg_filter_path(fonts_dir)}'"

    post_chain = subtitle_filter
    if aspect_key == "9:16":
        sw = aspect_cfg.scale_width or 1080
        sh = aspect_cfg.scale_height or 1920
        if (sw, sh) != (1080, 1920):
            post_chain = f"scale={sw}:{sh},setsar=1,{subtitle_filter}"
    elif aspect_key != "16:9":
        raise ValueError(f"未対応の出力比率です: {aspect_key}")

    out_name = f"{clip_id}_final_{aspect_cfg.tag}.mp4"
    out_path = str(Path(out_dir) / out_name)

    encode_args = ["-c:v", video_codec, "-preset", preset]
    if video_codec == "libx264":
        encode_args.extend(["-crf", str(crf)])
    elif video_codec.endswith("_nvenc"):
        encode_args.extend(["-rc", "vbr", "-cq", str(crf), "-b:v", "0"])
    else:
        encode_args.extend(["-cq", str(crf)])
    video_in = "[0:v]"
    audio_out = "[0:a]" if has_audio else ""
    cut_filters = []
    if cut_ranges:
        keeps = compute_keep_ranges(cut_ranges, duration_ms=duration_ms)
        cut_filters, video_in, audio_out = _cut_filters(keeps, has_audio, audio_fade_sec)

    video_filters = []
    if mask_rect is not None:
        mx, my, mw, mh = mask_rect
        crop = f"crop={mw}:{mh}:{mx}:{my}"
        overlay = f"overlay={mx}:{my}"
        blur = f"boxblur={cfg.blur_radius}:{cfg.blur_power}"
        if aspect_key == "9:16":
            crop = _reference_crop(mask_rect)
            overlay = f"overlay={mx}*W/1920:{my}*H/1080"
            radius = f"'min({cfg.blur_radius},min(w,h)/2)'"
            chroma_radius = f"'min({cfg.blur_radius},min(cw,ch)/2)'"
            blur = f"boxblur={radius}:{cfg.blur_power}:{chroma_radius}"
        video_filters.extend((
            f"{video_in}split[base][blur_src]",
            f"[blur_src]{crop},{blur}[blurred]",
            f"[base][blurred]{overlay}[v_masked]",
        ))
        video_in = "[v_masked]"
    if aspect_key == "9:16":
        layout = cfg.vertical_layouts.get(resolved_mask_key, VerticalLayout())
        edited_splits = resolve_split_ranges(cfg, resolved_mask_key, split_ranges, cut_ranges or (), duration_ms)
        video_filters.extend(_vertical_filters(video_in, layout, edited_splits))
        video_in = "[v_vertical]"

    video_end = f"{video_in}{post_chain}[v_out]"
    if cut_ranges or se_events:
        cut_filters.extend((*video_filters, video_end))
        se_inputs = []
        duration_args = []
        if se_events:
            se_inputs, se_filters = _sound_effect_filters(se_events, audio_out, limiter_latency)
            cut_filters.extend(se_filters)
            audio_out = "[a_out]"
            if not has_audio and duration_ms is not None:
                # An effect near the end of a silent clip can otherwise extend the MP4.
                edited_ms = duration_ms
                if cut_ranges:
                    edited_ms = sum(end - start for start, end in keeps if end is not None)
                duration_args = ["-t", f"{edited_ms / 1000:.3f}"]
        audio_map = ["-map", audio_out] if audio_out else []
        audio_encode = ["-c:a", "aac", "-b:a", "192k"] if audio_out else []
        return out_name, [
            "ffmpeg", "-y",
            "-i", str(raw_path), *se_inputs,
            "-filter_complex", ";".join(cut_filters),
            "-map", "[v_out]", *audio_map,
            *encode_args, "-pix_fmt", "yuv420p", *audio_encode, "-movflags", "+faststart",
            *duration_args, out_path,
        ]

    encode_args.extend(["-pix_fmt", "yuv420p", "-c:a", "copy", "-movflags", "+faststart"])
    if video_filters:
        cmd = [
            "ffmpeg", "-y",
            "-i", str(raw_path),
            "-filter_complex", ";".join((*video_filters, video_end)),
            "-map", "[v_out]",
            "-map", "0:a?",
            *encode_args,
            out_path,
        ]
    else:
        cmd = [
            "ffmpeg", "-y",
            "-i", str(raw_path),
            "-vf", post_chain,
            "-map", "0:v:0",
            "-map", "0:a?",
            *encode_args,
            out_path,
        ]

    return out_name, cmd
