"""FFmpeg command construction for subtitle burn-in, mask blur, and aspect conversion."""

from __future__ import annotations

from pathlib import Path

from clip_pipeline.presets import RenderConfig, default_render_config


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
) -> tuple[str, list[str]]:
    cfg = config or default_render_config()

    aspect_key = aspect or "16:9"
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
        subtitle_filter = f"subtitles='{escaped_subtitles}':force_style='{force_style}'"
    if fonts_dir is not None:
        subtitle_filter += f":fontsdir='{escape_ffmpeg_filter_path(fonts_dir)}'"

    if aspect_key == "16:9":
        post_chain = subtitle_filter
    elif aspect_key == "9:16":
        sw = aspect_cfg.scale_width or 1080
        sh = aspect_cfg.scale_height or 1920
        post_chain = (
            "crop=w='min(iw,ih*9/16)':h='min(ih,iw*16/9)':x='(iw-ow)/2':y='(ih-oh)/2',"
            f"scale={sw}:{sh},{subtitle_filter}"
        )
    else:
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
    encode_args.extend(["-pix_fmt", "yuv420p", "-c:a", "copy", "-movflags", "+faststart"])

    if mask_rect is not None:
        mx, my, mw, mh = mask_rect
        filter_complex = (
            f"[0:v]split[base][blur_src];"
            f"[blur_src]crop={mw}:{mh}:{mx}:{my},boxblur={cfg.blur_radius}:{cfg.blur_power}[blurred];"
            f"[base][blurred]overlay={mx}:{my}[v_masked];"
            f"[v_masked]{post_chain}[v_out]"
        )
        cmd = [
            "ffmpeg", "-y",
            "-i", str(raw_path),
            "-filter_complex", filter_complex,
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
