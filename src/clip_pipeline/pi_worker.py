"""Raspberry Pi polling worker for YouTube partial download and subtitle extraction."""

from __future__ import annotations

import argparse
import logging
import os
import subprocess
import sys
from pathlib import Path

from dotenv import load_dotenv

from clip_pipeline.colab_worker import (
    COLAB_STATUSES,
    Colab,
    process_row,
    resolve_render_gpu,
    resolve_render_high_mem,
    runtime_label,
)
from clip_pipeline.schema import (
    QUEUE_SHEET_NAME,
    QueueRow,
    Status,
    format_cmd,
    now_jst_str,
    summarize_error,
    validate_download_row,
)
from clip_pipeline.sheets import (
    get_queue_rows,
    open_queue_worksheet,
    update_queue_row,
)

logger = logging.getLogger(__name__)

YTDLP_TIMEOUT_SEC = 1800
FFMPEG_TIMEOUT_SEC = 600
RCLONE_TIMEOUT_SEC = 600


def derive_sibling_remote(raw_remote: str, directory: str) -> str:
    """Resolve a sibling Drive directory remote (e.g. 01_raw/ -> 02_srt/) from RCLONE_REMOTE."""
    remote, colon, raw_path = raw_remote.partition(":")
    if not colon or not remote:
        raise ValueError("RCLONE_REMOTE はリモート名とパスを指定してください")
    parent = raw_path.strip("/").rpartition("/")[0]
    target_path = "/".join(part for part in (parent, directory) if part)
    return f"{remote}:{target_path}/"


def build_audio_extract_commands(
    clip_id: str,
    raw_file: str,
    work_dir: str,
    rclone_remote: str,
) -> tuple[str, list[str], list[str]]:
    """Build ffmpeg mono-MP3 extraction and rclone move commands targeting 02_srt/."""
    audio_name = f"{clip_id}_audio.mp3"
    ffmpeg_cmd = [
        "ffmpeg",
        "-y",
        "-i", str(Path(work_dir) / raw_file),
        "-vn",
        "-ac", "1",
        "-ar", "16000",
        "-c:a", "libmp3lame",
        "-b:a", "64k",
        str(Path(work_dir) / audio_name),
    ]
    rclone_cmd = [
        "rclone",
        "move",
        str(Path(work_dir) / audio_name),
        derive_sibling_remote(rclone_remote, "02_srt"),
    ]
    return audio_name, ffmpeg_cmd, rclone_cmd


def build_pattern_a_commands(
    clip_id: str,
    url: str,
    start: str,
    end: str,
    work_dir: str,
    rclone_remote: str,
) -> tuple[str, list[str], list[str]]:
    out_name = f"{clip_id}_raw.mp4"
    yt_cmd = [
        "yt-dlp",
        "--download-sections", f"*{start}-{end}",
        "-f", "bv*[ext=mp4]+ba[ext=m4a]/b[ext=mp4]/bv*+ba/b",
        "--merge-output-format", "mp4",
        "-P", work_dir,
        "-o", out_name,
        url,
    ]
    rclone_cmd = [
        "rclone",
        "move",
        str(Path(work_dir) / out_name),
        rclone_remote,
    ]
    return out_name, yt_cmd, rclone_cmd


def build_pattern_b_yt_command(clip_id: str, url: str, work_dir: str) -> list[str]:
    return [
        "yt-dlp",
        "--skip-download",
        "--write-subs",
        "--write-auto-subs",
        "--sub-lang", "ja",
        "--sub-format", "vtt",
        "-P", work_dir,
        "-o", f"{clip_id}_source.%(ext)s",
        url,
    ]


def cleanup_work_files(work_dir: Path, clip_id: str) -> list[str]:
    if not clip_id:
        return []
    removed: list[str] = []
    for path in work_dir.glob(f"{clip_id}*"):
        try:
            if path.is_file() or path.is_symlink():
                path.unlink(missing_ok=True)
                removed.append(path.name)
        except OSError as exc:
            logger.warning("一時ファイルの削除に失敗しました (%s): %s", path, exc)
    if removed:
        logger.info("クリーンアップ完了: %s", ", ".join(removed))
    return removed


def run_subprocess(cmd: list[str], timeout: int) -> subprocess.CompletedProcess[str]:
    logger.info("実行コマンド: %s", format_cmd(cmd))
    return subprocess.run(
        cmd,
        check=True,
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def print_dry_run_plan(
    *,
    spreadsheet_title: str,
    row: QueueRow,
    work_dir_str: str,
    rclone_remote: str,
) -> None:
    is_pattern_a = bool(row.start and row.end)
    print(f"[DRY-RUN] 対象シート: {spreadsheet_title} / タブ: {QUEUE_SHEET_NAME}")
    print(
        f"[DRY-RUN] 対象行: row={row.row_idx}, clip_id={row.clip_id}, "
        f"url={row.url}, start={row.start or '(空)'}, end={row.end or '(空)'}"
    )
    if is_pattern_a:
        out_name, yt_cmd, rclone_cmd = build_pattern_a_commands(
            row.clip_id, row.url, row.start, row.end, work_dir_str, rclone_remote
        )
        audio_name, ffmpeg_cmd, audio_rclone_cmd = build_audio_extract_commands(
            row.clip_id, out_name, work_dir_str, rclone_remote
        )
        print("[DRY-RUN] モード: パターンA（部分DL + 軽量音声MP3抽出）")
        print(f"[DRY-RUN] 予定コマンド1: {format_cmd(yt_cmd)}")
        print(f"[DRY-RUN] 予定コマンド2: {format_cmd(ffmpeg_cmd)}")
        print(f"[DRY-RUN] 予定コマンド3: {format_cmd(rclone_cmd)}")
        print(f"[DRY-RUN] 予定コマンド4: {format_cmd(audio_rclone_cmd)}")
        print(f"[DRY-RUN] 成功時更新予定: B={Status.DOWNLOADED}, I={out_name} (02_srt/{audio_name} も保存)")
    else:
        yt_cmd = build_pattern_b_yt_command(row.clip_id, row.url, work_dir_str)
        rclone_preview = ["rclone", "move", f"{work_dir_str}/{row.clip_id}_source*.vtt", rclone_remote]
        print("[DRY-RUN] モード: パターンB（字幕取得）")
        print(f"[DRY-RUN] 予定コマンド1: {format_cmd(yt_cmd)}")
        print(f"[DRY-RUN] 予定コマンド2: {format_cmd(rclone_preview)}")
        print(f"[DRY-RUN] 成功時更新予定: B={Status.AWAITING_EXTRACT}, I=<検出されたVTTファイル名>")


def main(argv: list[str] | None = None, *, base_dir: Path | None = None) -> int:
    import fcntl

    parser = argparse.ArgumentParser(description="YouTube clip queue polling worker")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="対象行と実行予定を表示します。シート更新・DL・Colab 起動は行いません",
    )
    parser.add_argument("--colab", action="store_true", help="Colab で焼き込み待ちジョブも処理します")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    worker_dir = base_dir or Path.cwd()
    load_dotenv(worker_dir / ".env")

    spreadsheet_id = os.environ.get("SPREADSHEET_ID", "").strip()
    service_account_json = os.environ.get("SERVICE_ACCOUNT_JSON", "").strip()
    rclone_remote = os.environ.get("RCLONE_REMOTE", "gdrive:video-clip-pipeline/01_raw/").strip()
    work_dir_str = os.environ.get("WORK_DIR", "/mnt/usb_work/work").strip()
    mount_point = os.environ.get("MOUNT_POINT", "/mnt/usb_work").strip()
    lock_file = worker_dir / "worker.lock"

    if not spreadsheet_id or not service_account_json:
        logger.error("環境変数 SPREADSHEET_ID または SERVICE_ACCOUNT_JSON が未設定です。")
        return 1

    # 1. 多重起動防止 (fcntl.flock 非ブロッキング)
    lock_fp = lock_file.open("a+", encoding="utf-8")
    try:
        fcntl.flock(lock_fp.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        logger.info("別プロセスが実行中のためスキップします (%s)", lock_file)
        lock_fp.close()
        return 0

    try:
        colab_enabled = args.colab or (worker_dir / "colab.enabled").is_file()
        render_gpu = None
        render_high_mem = False
        if colab_enabled and args.dry_run:
            try:
                render_gpu = resolve_render_gpu()
                render_high_mem = resolve_render_high_mem(render_gpu)
            except ValueError as exc:
                logger.error("%s", exc)
                return 1
        colab = Colab(worker_dir) if colab_enabled else None
        if colab is not None and not args.dry_run:
            try:
                colab.stop_pending()
            except (OSError, RuntimeError) as exc:
                logger.error("前回の Colab ランタイムを解放できませんでした: %s", exc)
                return 1

        # 2. USB マウント確認
        if not os.path.ismount(mount_point):
            logger.error(
                "USB マウントポイント %s がマウントされていません。microSD 誤書き込み防止のため終了します。",
                mount_point,
            )
            return 1

        work_dir = Path(work_dir_str)
        work_dir.mkdir(parents=True, exist_ok=True)

        # 3. 対象行の取得
        spreadsheet, ws = open_queue_worksheet(spreadsheet_id, service_account_json)
        logger.info("シート接続成功: title=%r, tab=%r", spreadsheet.title, QUEUE_SHEET_NAME)

        statuses = {Status.PENDING}
        if colab is not None:
            statuses.update(COLAB_STATUSES)
        row = next((candidate for candidate in get_queue_rows(ws) if candidate.status in statuses), None)
        if row is None:
            logger.info("処理対象の行はありません。終了します。")
            return 0
        if colab is not None and row.status in COLAB_STATUSES:
            if args.dry_run:
                transcribe = row.status == Status.DOWNLOADED
                gpu = "T4" if transcribe else render_gpu
                high_mem = False if transcribe else render_high_mem
                action = "文字起こし" if transcribe else "字幕焼き込み"
                print(f"[DRY-RUN] row={row.row_idx} clip_id={row.clip_id} status={row.status}")
                label = runtime_label(gpu, high_mem=high_mem)
                print(f"[DRY-RUN] Colab {label}: {action}、Drive に保存、ランタイム解放")
                return 0
            return process_row(colab, spreadsheet, ws, row, work_dir=work_dir,
                               worker_dir=worker_dir, raw_remote=rclone_remote)

        logger.info(
            "対象行を検出: row=%d clip_id=%r url=%r start=%r end=%r",
            row.row_idx,
            row.clip_id,
            row.url,
            row.start,
            row.end,
        )

        # 4. 入力バリデーション
        validation_err = validate_download_row(row)
        if validation_err is not None:
            logger.error("入力バリデーションエラー (row=%d): %s", row.row_idx, validation_err)
            if args.dry_run:
                print(f"[DRY-RUN] row={row.row_idx} バリデーションエラー（シート更新はスキップ）: {validation_err}")
                return 0
            update_queue_row(
                ws,
                row.row_idx,
                status=Status.ERROR,
                updated_at=now_jst_str(),
                error_detail=validation_err,
            )
            return 0

        if args.dry_run:
            print_dry_run_plan(
                spreadsheet_title=spreadsheet.title,
                row=row,
                work_dir_str=work_dir_str,
                rclone_remote=rclone_remote,
            )
            return 0

        # 5. 着手ロック
        update_queue_row(
            ws,
            row.row_idx,
            status=Status.DOWNLOADING,
            updated_at=now_jst_str(),
            error_detail="",
        )
        logger.info("着手ロック完了 (row=%d -> %s)", row.row_idx, Status.DOWNLOADING)

        # 6. モード分岐して実行 & 7. 異常系・クリーンアップ
        is_pattern_a = bool(row.start and row.end)
        try:
            if is_pattern_a:
                out_name, yt_cmd, rclone_cmd = build_pattern_a_commands(
                    row.clip_id, row.url, row.start, row.end, work_dir_str, rclone_remote
                )
                audio_name, ffmpeg_cmd, audio_rclone_cmd = build_audio_extract_commands(
                    row.clip_id, out_name, work_dir_str, rclone_remote
                )
                run_subprocess(yt_cmd, timeout=YTDLP_TIMEOUT_SEC)
                out_path = work_dir / out_name
                if not out_path.is_file():
                    raise FileNotFoundError(f"出力ファイルが見つかりません: {out_path}")
                run_subprocess(ffmpeg_cmd, timeout=FFMPEG_TIMEOUT_SEC)
                audio_path = work_dir / audio_name
                if not audio_path.is_file():
                    raise FileNotFoundError(f"音声ファイルが見つかりません: {audio_path}")
                run_subprocess(rclone_cmd, timeout=RCLONE_TIMEOUT_SEC)
                run_subprocess(audio_rclone_cmd, timeout=RCLONE_TIMEOUT_SEC)
                update_queue_row(
                    ws,
                    row.row_idx,
                    status=Status.DOWNLOADED,
                    raw_file=out_name,
                    updated_at=now_jst_str(),
                    error_detail="",
                )
                logger.info(
                    "パターンA 完了: row=%d clip_id=%s file=%s audio=%s",
                    row.row_idx,
                    row.clip_id,
                    out_name,
                    audio_name,
                )
            else:
                yt_cmd = build_pattern_b_yt_command(row.clip_id, row.url, work_dir_str)
                run_subprocess(yt_cmd, timeout=YTDLP_TIMEOUT_SEC)
                vtt_candidates = sorted(work_dir.glob(f"{row.clip_id}_source*.vtt"))
                if not vtt_candidates:
                    raise FileNotFoundError(f"字幕ファイル ({row.clip_id}_source*.vtt) が生成されませんでした")
                vtt_path = next((p for p in vtt_candidates if p.name.endswith(".ja.vtt")), vtt_candidates[0])
                run_subprocess(["rclone", "move", str(vtt_path), rclone_remote], timeout=RCLONE_TIMEOUT_SEC)
                update_queue_row(
                    ws,
                    row.row_idx,
                    status=Status.AWAITING_EXTRACT,
                    raw_file=vtt_path.name,
                    updated_at=now_jst_str(),
                    error_detail="",
                )
                logger.info("パターンB 完了: row=%d clip_id=%s file=%s", row.row_idx, row.clip_id, vtt_path.name)
        except Exception as exc:
            err_msg = summarize_error(exc, max_chars=300)
            logger.exception("処理失敗 (row=%d clip_id=%s): %s", row.row_idx, row.clip_id, err_msg)
            update_queue_row(
                ws,
                row.row_idx,
                status=Status.ERROR,
                updated_at=now_jst_str(),
                error_detail=err_msg,
            )
            return 1
        finally:
            if os.path.ismount(mount_point):
                cleanup_work_files(work_dir, row.clip_id)

        return 0
    finally:
        try:
            fcntl.flock(lock_fp.fileno(), fcntl.LOCK_UN)
        finally:
            lock_fp.close()


if __name__ == "__main__":
    sys.exit(main())
