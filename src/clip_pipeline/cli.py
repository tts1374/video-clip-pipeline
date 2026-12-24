"""Unified local GPU CLI (`clip-gpu`) for status, transcribe, render, run, and mask preview."""

from __future__ import annotations

import argparse
import logging
import sys
from collections import Counter
from pathlib import Path

from clip_pipeline.mask_preview import create_mask_preview, parse_rect
from clip_pipeline.presets import load_render_config
from clip_pipeline.render_cli import add_render_arguments, add_se_arguments, run_render
from clip_pipeline.runtime import LocalSettings, configure_logging
from clip_pipeline.sheets import (
    get_queue_rows,
    load_dictionary_terms,
    open_queue_worksheet,
)
from clip_pipeline.transcribe import add_transcribe_arguments, run_transcribe

logger = logging.getLogger(__name__)


def run_status(args: argparse.Namespace) -> int:
    settings = LocalSettings.from_env(env_file=args.env_file, base_dir_override=args.base_dir)
    if not settings.spreadsheet_id or not settings.service_account_json:
        logger.error("SPREADSHEET_ID または SERVICE_ACCOUNT_JSON が未設定です (.env を確認してください)。")
        return 1

    spreadsheet, ws_queue = open_queue_worksheet(settings.spreadsheet_id, settings.service_account_json)
    rows = get_queue_rows(ws_queue)
    terms = load_dictionary_terms(spreadsheet)
    counts = Counter(r.status for r in rows)

    print(f"Sheet: {spreadsheet.title} | total={len(rows)} | dict_terms={len(terms)}")
    print(f"Base dir: {settings.paths.base_dir} (exists={settings.paths.base_dir.is_dir()})")
    if counts:
        summary = ", ".join(f"{k}={v}" for k, v in counts.items())
        print(f"Status counts: {summary}")
    for r in rows:
        err_suffix = f" | err={r.error_detail}" if r.error_detail else ""
        cut_suffix = f" | cuts={r.cuts}" if r.cuts else ""
        print(
            f"  [Row {r.row_idx}] {r.clip_id} | {r.status} | aspect={r.aspect or '16:9'} "
            f"| mask={r.mask or 'なし'} | raw={r.raw_file or '-'} | srt={r.srt_file or '-'} "
            f"| out={r.out_file or '-'}{err_suffix}{cut_suffix}"
        )
    return 0


def run_all_stages(args: argparse.Namespace) -> int:
    t_args = argparse.Namespace(
        env_file=args.env_file,
        base_dir=args.base_dir,
        model=args.model,
        device=args.device,
        compute_type=args.compute_type,
        language=args.language,
        no_vad=args.no_vad,
        clip_id=args.clip_id,
        force=False,
        dry_run=args.dry_run,
        input=None,
        output=None,
        prompt=None,
        verbose=args.verbose,
    )
    r_args = argparse.Namespace(
        env_file=args.env_file,
        base_dir=args.base_dir,
        config=args.config,
        codec=args.codec,
        preset=args.preset,
        crf=args.crf,
        font_name=args.font_name,
        fonts_dir=args.fonts_dir,
        se_dir=args.se_dir,
        no_se=args.no_se,
        no_normalize_punctuation=args.no_normalize_punctuation,
        clip_id=args.clip_id,
        force=False,
        dry_run=args.dry_run,
        input=None,
        srt=None,
        out_dir=None,
        aspect="16:9",
        mask="なし",
        cut=None,
        split_ranges=args.split_ranges,
        intro_text=None,
        title_text=None,
        verbose=args.verbose,
    )
    rc_t = run_transcribe(t_args)
    rc_r = run_render(r_args)
    return 0 if (rc_t == 0 and rc_r == 0) else 1


def run_preview_mask(args: argparse.Namespace) -> int:
    settings = LocalSettings.from_env(env_file=args.env_file, base_dir_override=args.base_dir)
    cfg = load_render_config(args.config)
    video_path = args.input
    if not video_path.is_file():
        candidate = settings.paths.raw_dir / video_path
        if candidate.is_file():
            video_path = candidate

    override_rect = parse_rect(args.rect) if args.rect else None
    out_path = args.output or Path(f"mask_preview_{video_path.stem}_{args.mask}.png")
    saved = create_mask_preview(
        video_path=video_path,
        output_path=out_path,
        timestamp=args.timestamp,
        preset_key=args.mask,
        override_rect=override_rect,
        config=cfg,
    )
    print(f"マスク確認画像を出力しました: {saved.resolve()}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="clip-gpu",
        description="Local GPU CLI for video-clip-pipeline (transcribe / render / status / preview-mask)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_status = sub.add_parser("status", help="Google スプレッドシートのキュー一覧と件数を表示")
    p_status.add_argument("--env-file", type=Path, default=None, help=".env ファイルのパス")
    p_status.add_argument("--base-dir", type=Path, default=None, help="パイプライン基底ディレクトリ")
    p_status.add_argument("-v", "--verbose", action="store_true", help="詳細ログを表示")
    p_status.set_defaults(func=run_status)

    p_transcribe = sub.add_parser("transcribe", help="文字起こしを実行 (DL完了 -> 文字起こし済)")
    add_transcribe_arguments(p_transcribe)
    p_transcribe.set_defaults(func=run_transcribe)

    p_render = sub.add_parser("render", help="字幕焼き込み・ぼかし・比率変換を実行 (焼き込み待ち -> 完了)")
    add_render_arguments(p_render)
    p_render.set_defaults(func=run_render)

    p_run = sub.add_parser("run", help="transcribe と render を連続実行")
    p_run.add_argument("--env-file", type=Path, default=None)
    p_run.add_argument("--base-dir", type=Path, default=None)
    p_run.add_argument("--config", type=Path, default=None)
    p_run.add_argument("--model", default=None)
    p_run.add_argument("--device", default=None)
    p_run.add_argument("--compute-type", default=None)
    p_run.add_argument("--language", default="ja")
    p_run.add_argument("--no-vad", action="store_true")
    p_run.add_argument("--codec", default=None)
    p_run.add_argument("--preset", default=None)
    p_run.add_argument("--crf", type=int, default=None)
    p_run.add_argument("--font-name", default=None)
    p_run.add_argument("--fonts-dir", type=Path, default=None)
    add_se_arguments(p_run)
    p_run.add_argument("--no-normalize-punctuation", action="store_true")
    p_run.add_argument("--split-ranges", default=None, help="9:16 の2分割区間（R 列を上書き）")
    p_run.add_argument("--clip-id", action="append", default=None)
    p_run.add_argument("--dry-run", action="store_true")
    p_run.add_argument("-v", "--verbose", action="store_true")
    p_run.set_defaults(func=run_all_stages)

    p_preview = sub.add_parser("preview-mask", help="グリッド＋マスク座標プレビュー PNG を生成")
    p_preview.add_argument("input", type=Path, help="動画ファイルパス（または 01_raw 配下のファイル名）")
    p_preview.add_argument("--timestamp", default="00:00:10", help="切り出し時点 (HH:MM:SS)")
    p_preview.add_argument("--mask", default="IIDX", help="マスクプリセット名")
    p_preview.add_argument("--rect", default=None, help="仮座標を直接指定 (x,y,w,h)")
    p_preview.add_argument("--output", type=Path, default=None, help="出力 PNG パス")
    p_preview.add_argument("--config", type=Path, default=None, help="mask_presets.yaml のパス")
    p_preview.add_argument("--env-file", type=Path, default=None)
    p_preview.add_argument("--base-dir", type=Path, default=None)
    p_preview.add_argument("-v", "--verbose", action="store_true")
    p_preview.set_defaults(func=run_preview_mask)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    configure_logging(verbose=getattr(args, "verbose", False))
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
