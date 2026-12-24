"""Local GPU FFmpeg subtitle burn-in, mask blur, and aspect ratio CLI (`焼き込み待ち` -> `完了`)."""

from __future__ import annotations

import argparse
import json
import logging
import math
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from clip_pipeline.ass import srt_to_ass
from clip_pipeline.cuts import compute_keep_ranges, parse_cut_ranges, parse_split_ranges
from clip_pipeline.presets import RenderConfig, load_render_config
from clip_pipeline.render import build_render_command, resolve_split_ranges
from clip_pipeline.runtime import (
    LocalSettings,
    configure_logging,
    default_preset_for_codec,
)
from clip_pipeline.schema import (
    QueueRow,
    Status,
    format_cmd,
    now_jst_str,
    summarize_error,
)
from clip_pipeline.se import extract_se_cues, resolve_se_events
from clip_pipeline.sheets import get_queue_rows, open_queue_worksheet, update_queue_row

logger = logging.getLogger(__name__)


def select_render_rows(
    rows: list[QueueRow],
    *,
    clip_ids: set[str] | None = None,
    force: bool = False,
) -> list[QueueRow]:
    selected: list[QueueRow] = []
    for row in rows:
        if clip_ids is not None:
            if row.clip_id not in clip_ids:
                continue
            if not force and row.status != Status.AWAITING_RENDER:
                continue
            selected.append(row)
        elif row.status == Status.AWAITING_RENDER:
            selected.append(row)
    return selected


def probe_media_info(
    video_path: Path, *, timeout: float | None = None, video_duration: bool = False,
) -> tuple[int | None, bool]:
    result = subprocess.run(
        [
            "ffprobe", "-v", "error", "-show_entries", "format=duration:stream=codec_type,duration",
            "-of", "json", str(video_path),
        ],
        check=True, capture_output=True, encoding="utf-8", timeout=timeout,
    )
    media = json.loads(result.stdout)
    streams = media.get("streams", [])
    has_audio = any(stream.get("codec_type") == "audio" for stream in streams)
    durations = [media.get("format", {}).get("duration")]
    if video_duration:
        video = next((stream for stream in streams if stream.get("codec_type") == "video"), {})
        durations.insert(0, video.get("duration"))
    for value in durations:
        try:
            duration = float(value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(duration):
            return round(duration * 1000), has_audio
    return None, has_audio


def _supports_limiter_latency() -> bool:
    try:
        result = subprocess.run(
            ["ffmpeg", "-hide_banner", "-h", "filter=alimiter"],
            check=False, capture_output=True,
        )
    except OSError:
        # Dry runs can still produce a command on systems without FFmpeg installed.
        return True
    return any(line.split(maxsplit=1)[:1] == [b"latency"] for line in result.stdout.splitlines())


def render_clip(
    *,
    clip_id: str,
    raw_path: Path,
    srt_path: Path,
    out_dir: Path,
    aspect: str = "16:9",
    mask_key: str = "なし",
    config: RenderConfig,
    video_codec: str = "h264_nvenc",
    preset: str | None = None,
    crf: int = 20,
    dry_run: bool = False,
    fonts_dir: Path | None = None,
    normalize_punctuation: bool | None = None,
    cuts: str | None = None,
    split_ranges: str | None = None,
    se_dir: Path | None = None,
    enable_se: bool = True,
    intro_text: str = "",
    title_text: str = "",
) -> tuple[str, Path, list[str]]:
    cut_ranges = parse_cut_ranges(cuts)
    is_ass = srt_path.suffix.lower() == ".ass"
    if cut_ranges and is_ass:
        raise ValueError("カット指定は .srt 字幕と併用してください")
    if not raw_path.is_file():
        raise FileNotFoundError(f"素材ファイルが見つかりません: {raw_path}")
    if not srt_path.is_file():
        raise FileNotFoundError(f"字幕ファイルが見つかりません: {srt_path}")

    aspect = aspect or "16:9"
    if aspect not in config.aspects:
        raise ValueError(f"未対応の出力比率です: {aspect}")
    splits = parse_split_ranges(split_ranges) if aspect == "9:16" else ()
    has_overlays = bool(intro_text.strip() or title_text.strip())
    srt_text = ""
    if not is_ass and (enable_se or not dry_run):
        srt_text = srt_path.read_text(encoding="utf-8-sig")
    se_cues = []
    if not is_ass and enable_se:
        se_cues = extract_se_cues(srt_text, config, cut_ranges=cut_ranges)
    duration_ms, has_audio = None, True
    edited_duration_ms = 0
    if not dry_run and has_overlays:
        duration_ms, has_audio = probe_media_info(raw_path, video_duration=True)
        if duration_ms is None:
            raise ValueError("テロップの表示区間に必要な動画尺を取得できません")
        keeps = compute_keep_ranges(cut_ranges, duration_ms)
        edited_duration_ms = sum(end - start for start, end in keeps if end is not None)
    elif not dry_run and (cut_ranges or se_cues or splits):
        duration_ms, has_audio = probe_media_info(raw_path, video_duration=bool(splits))
    se_events = []
    if enable_se and (se_cues or cut_ranges or intro_text.strip()):
        se_events = resolve_se_events(
            se_cues, config, se_dir if se_dir is not None else config.resolved_se_dir(),
            cut_ranges=cut_ranges, duration_ms=duration_ms, estimate_cut_whoosh=dry_run,
            intro_text=intro_text, aspect=aspect,
        )
    limiter_latency = not se_events or _supports_limiter_latency()

    resolved_preset = preset or default_preset_for_codec(video_codec)
    if fonts_dir is None:
        configured_fonts = config.resolved_fonts_dir()
        if configured_fonts.is_dir():
            fonts_dir = configured_fonts

    if dry_run:
        out_name, cmd = build_render_command(
            clip_id=clip_id,
            raw_path=raw_path,
            srt_path=srt_path if is_ass else srt_path.with_suffix(".ass"),
            out_dir=out_dir,
            aspect=aspect,
            mask_key=mask_key,
            config=config,
            video_codec=video_codec,
            preset=resolved_preset,
            crf=crf,
            fonts_dir=fonts_dir,
            cut_ranges=cut_ranges,
            split_ranges=splits,
            se_events=se_events,
            limiter_latency=limiter_latency,
            overlay_ass_path=srt_path.with_suffix(".overlay.ass") if is_ass and has_overlays else None,
        )
        return out_name, out_dir / out_name, cmd

    out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="clip_render_") as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)
        tmp_ass = tmp_dir / "sub.ass"
        overlay_ass = None
        if is_ass:
            shutil.copyfile(srt_path, tmp_ass)
            if has_overlays:
                overlay_ass = tmp_dir / "overlay.ass"
        if not is_ass or overlay_ass is not None:
            edited_splits = resolve_split_ranges(config, mask_key, splits, cut_ranges, duration_ms)
            split_intro = edited_splits == "all" or bool(edited_splits and edited_splits[0].start_ms == 0)
            ass = srt_to_ass(
                srt_text, config=config, aspect=aspect,
                normalize_punctuation=normalize_punctuation,
                cut_ranges=cut_ranges,
                enable_se=enable_se,
                intro_text=intro_text, title_text=title_text, edited_duration_ms=edited_duration_ms,
                split_intro=split_intro,
            )
            (overlay_ass or tmp_ass).write_text(ass, encoding="utf-8", newline="\n")

        out_name, cmd = build_render_command(
            clip_id=clip_id,
            raw_path=raw_path,
            srt_path=tmp_ass,
            out_dir=tmp_dir,
            aspect=aspect,
            mask_key=mask_key,
            config=config,
            video_codec=video_codec,
            preset=resolved_preset,
            crf=crf,
            fonts_dir=fonts_dir,
            cut_ranges=cut_ranges,
            split_ranges=splits,
            duration_ms=duration_ms,
            has_audio=has_audio,
            se_events=se_events,
            limiter_latency=limiter_latency,
            overlay_ass_path=overlay_ass,
        )
        logger.info("FFmpeg 実行: %s", format_cmd(cmd))
        res = subprocess.run(
            cmd,
            check=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if res.returncode != 0:
            stderr_tail = (res.stderr or "").strip()[-300:]
            raise RuntimeError(stderr_tail or f"ffmpeg exited with code {res.returncode}")

        tmp_out = tmp_dir / out_name
        if not tmp_out.is_file():
            raise FileNotFoundError(f"FFmpeg 出力ファイルが見つかりません: {tmp_out}")

        final_path = out_dir / out_name
        shutil.move(str(tmp_out), str(final_path))
        return out_name, final_path, cmd


def add_render_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--env-file", type=Path, default=None, help=".env ファイルのパス")
    parser.add_argument("--base-dir", type=Path, default=None, help="パイプライン基底ディレクトリ (01_raw/02_srt/03_output)")
    parser.add_argument("--config", type=Path, default=None, help="mask_presets.yaml のパス")
    parser.add_argument(
        "--codec",
        default=None,
        help="映像エンコーダ: h264_nvenc / libx264 等 (既定: RENDER_VIDEO_CODEC または h264_nvenc)",
    )
    parser.add_argument("--preset", default=None, help="エンコードプリセット (既定: nvenc=p4 / libx264=fast)")
    parser.add_argument("--crf", type=int, default=None, help="品質値 CRF/CQ (既定: RENDER_CRF または 20)")
    parser.add_argument("--font-name", default=None, help="字幕フォント名を明示上書き")
    parser.add_argument("--fonts-dir", type=Path, default=None, help="字幕フォントファイルのディレクトリ")
    add_se_arguments(parser)
    parser.add_argument("--no-normalize-punctuation", action="store_true", help="SRT 字幕の句読点を保持する")
    parser.add_argument("--clip-id", action="append", default=None, help="処理対象の clip_id を絞り込む（複数指定可）")
    parser.add_argument(
        "--force",
        action="store_true",
        help="--clip-id 指定時にステータスが '焼き込み待ち' 以外でも強制実行する",
    )
    parser.add_argument("--dry-run", action="store_true", help="対象行と FFmpeg コマンドを表示するだけで実行しない")
    parser.add_argument("--input", type=Path, default=None, help="単発ローカル動画ファイル（指定時はシート接続しない）")
    parser.add_argument("--srt", type=Path, default=None, help="--input 使用時の SRT / ASS ファイルパス")
    parser.add_argument("--out-dir", type=Path, default=None, help="--input 使用時の出力ディレクトリ")
    parser.add_argument("--aspect", default="16:9", help="--input 使用時の出力比率 (16:9 / 9:16)")
    parser.add_argument("--mask", default="なし", help="--input 使用時のマスクプリセット名 (なし / IIDX 等)")
    parser.add_argument("--cut", default=None, help='カット区間（例: "00:11.5-00:14.5, 00:18.0-00:21.2"）')
    parser.add_argument("--split-ranges", default=None, help='9:16 の2分割区間（R 列を上書き。例: "00:05-00:30" / "all"）')
    parser.add_argument("--intro-text", default=None, help="冒頭テロップの文言（シート P 列を上書き）")
    parser.add_argument("--title-text", default=None, help="常時タイトルの文言（シート Q 列を上書き）")
    parser.add_argument("-v", "--verbose", action="store_true", help="詳細ログを表示")


def add_se_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--se-dir", type=Path, default=None, help="効果音ファイルのディレクトリ")
    parser.add_argument("--no-se", action="store_true", help="効果音タグを字幕から除き、手動・自動の効果音を無効にする")


def run_render(args: argparse.Namespace) -> int:
    settings = LocalSettings.from_env(env_file=args.env_file, base_dir_override=args.base_dir)
    codec = args.codec or settings.render_video_codec
    preset = args.preset or (
        settings.render_preset if args.codec is None else default_preset_for_codec(codec)
    )
    crf = args.crf if args.crf is not None else settings.render_crf

    cfg = load_render_config(args.config)
    font_override = args.font_name or settings.subtitle_font_name
    if font_override:
        cfg = cfg.with_font_name(font_override)

    # Standalone single-file mode (no Google Sheets access)
    if args.input is not None:
        if args.srt is None:
            logger.error("--input を指定した場合は --srt も指定してください。")
            return 2
        raw_path = args.input.resolve()
        srt_path = args.srt.resolve()
        out_dir = args.out_dir.resolve() if args.out_dir is not None else raw_path.parent
        clip_id = (args.clip_id[0] if args.clip_id else raw_path.stem.removesuffix("_raw"))

        if args.cut:
            logger.info("カット区間: %s", args.cut)
        t0 = time.monotonic()
        out_name, final_path, cmd = render_clip(
            clip_id=clip_id,
            raw_path=raw_path,
            srt_path=srt_path,
            out_dir=out_dir,
            aspect=args.aspect,
            mask_key=args.mask,
            config=cfg,
            video_codec=codec,
            preset=preset,
            crf=crf,
            dry_run=args.dry_run,
            fonts_dir=args.fonts_dir,
            normalize_punctuation=False if args.no_normalize_punctuation else None,
            cuts=args.cut,
            split_ranges=args.split_ranges,
            se_dir=args.se_dir,
            enable_se=not args.no_se,
            intro_text=args.intro_text or "",
            title_text=args.title_text or "",
        )
        if args.dry_run:
            print(f"[DRY-RUN] 単発焼き込み: {final_path}")
            print(f"[DRY-RUN] コマンド: {format_cmd(cmd)}")
        else:
            logger.info("完了: %s (%.1fs)", final_path, time.monotonic() - t0)
        return 0

    # Google Sheets batch mode
    if not settings.spreadsheet_id or not settings.service_account_json:
        logger.error("SPREADSHEET_ID または SERVICE_ACCOUNT_JSON が未設定です (.env を確認してください)。")
        return 1

    if args.force and not args.clip_id:
        logger.error("--force は --clip-id と併用してください。")
        return 2

    settings.paths.ensure_dirs()
    spreadsheet, ws_queue = open_queue_worksheet(settings.spreadsheet_id, settings.service_account_json)
    logger.info("シート接続成功: title=%r", spreadsheet.title)

    all_rows = get_queue_rows(ws_queue)
    clip_id_filter = set(args.clip_id) if args.clip_id else None
    targets = select_render_rows(all_rows, clip_ids=clip_id_filter, force=args.force)

    if not targets:
        logger.info("焼き込み対象行（ステータス=%s）はありません。", Status.AWAITING_RENDER)
        return 0

    logger.info(
        "焼き込み対象: %d 件 (codec=%s, preset=%s, crf=%d, font=%s)",
        len(targets),
        codec,
        preset,
        crf,
        cfg.resolved_font_name(),
    )

    failures = 0
    for row in targets:
        aspect = row.aspect or "16:9"
        mask_key = row.mask or "なし"
        cuts = args.cut if args.cut is not None else row.cuts
        cut_suffix = f" | カット区間={cuts}" if cuts else ""
        logger.info(
            "[Row %d] %s | 比率=%s | マスク=%s | 字幕=%s%s",
            row.row_idx,
            row.clip_id,
            aspect,
            mask_key,
            row.srt_file,
            cut_suffix,
        )
        t0 = time.monotonic()
        try:
            if not row.clip_id:
                raise ValueError("A列（clip_id）が空です。")
            if not row.raw_file:
                raise ValueError("I列（素材ファイル）が空です。")
            if not row.srt_file:
                raise ValueError("J列（字幕ファイル）が空です。")

            raw_path = settings.paths.raw_dir / row.raw_file
            srt_path = settings.paths.srt_dir / row.srt_file

            out_name, final_path, cmd = render_clip(
                clip_id=row.clip_id,
                raw_path=raw_path,
                srt_path=srt_path,
                out_dir=settings.paths.out_dir,
                aspect=aspect,
                mask_key=mask_key,
                config=cfg,
                video_codec=codec,
                preset=preset,
                crf=crf,
                dry_run=args.dry_run,
                fonts_dir=args.fonts_dir,
                normalize_punctuation=False if args.no_normalize_punctuation else None,
                cuts=cuts,
                split_ranges=args.split_ranges if args.split_ranges is not None else row.split_ranges,
                se_dir=args.se_dir,
                enable_se=not args.no_se,
                intro_text=args.intro_text if args.intro_text is not None else row.intro_text,
                title_text=args.title_text if args.title_text is not None else row.title_text,
            )

            if args.dry_run:
                print(f"[DRY-RUN] row={row.row_idx} clip_id={row.clip_id} -> {final_path}")
                print(f"[DRY-RUN] コマンド: {format_cmd(cmd)}")
                continue

            update_queue_row(
                ws_queue,
                row.row_idx,
                status=Status.COMPLETED,
                out_file=out_name,
                updated_at=now_jst_str(),
                error_detail="",
            )
            logger.info("[Row %d] 完了: %s (%.1fs)", row.row_idx, out_name, time.monotonic() - t0)
        except Exception as exc:
            failures += 1
            err_msg = summarize_error(exc, max_chars=300)
            logger.exception("[Row %d] エラー (%s): %s", row.row_idx, row.clip_id, err_msg)
            if not args.dry_run:
                update_queue_row(
                    ws_queue,
                    row.row_idx,
                    status=Status.ERROR,
                    updated_at=now_jst_str(),
                    error_detail=err_msg,
                )

    return 1 if failures else 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="clip-render",
        description="Local GPU FFmpeg subtitle burn-in and mask blur worker (焼き込み待ち -> 完了)",
    )
    add_render_arguments(parser)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    configure_logging(verbose=args.verbose)
    return run_render(args)


if __name__ == "__main__":
    sys.exit(main())
