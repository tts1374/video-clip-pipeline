"""Single source of truth for Google Sheets queue schema, statuses, and validation."""

from __future__ import annotations

import datetime as dt
import shlex
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass
from enum import IntEnum

QUEUE_SHEET_NAME = "キュー"
DICT_SHEET_NAME = "用語辞書"
QUEUE_COL_COUNT = 18
JST = dt.timezone(dt.timedelta(hours=9))


class QueueCol(IntEnum):
    """1-based column indices for the `キュー` worksheet (A..R)."""

    CLIP_ID = 1       # A: clip_id
    STATUS = 2        # B: ステータス
    URL = 3           # C: 元URL
    START = 4         # D: 開始時間
    END = 5           # E: 終了時間
    ASPECT = 6        # F: 出力比率
    MASK = 7          # G: マスク設定
    MEMO = 8          # H: メモ・指示
    RAW_FILE = 9      # I: 素材ファイル
    SRT_FILE = 10     # J: 字幕ファイル
    OUT_FILE = 11     # K: 完成ファイル
    PUBLIC_TEXT = 12  # L: 公開テキスト
    UPDATED_AT = 13   # M: 更新日時
    ERROR = 14        # N: エラー詳細
    CUTS = 15         # O: カット区間
    INTRO_TEXT = 16   # P: 冒頭テロップ
    TITLE_TEXT = 17   # Q: 常時タイトル
    SPLIT_RANGES = 18  # R: 2分割区間


class Status:
    """Canonical workflow status values in column B."""

    PENDING = "未処理"
    DOWNLOADING = "DL中"
    DOWNLOADED = "DL完了"
    AWAITING_EXTRACT = "区間抽出待ち"
    EXTRACTED = "抽出済"
    TRANSCRIBED = "文字起こし済"
    PROOFREAD = "一次校正済"
    AWAITING_RENDER = "焼き込み待ち"
    COMPLETED = "完了"
    READY_TO_PUBLISH = "公開準備済"
    ERROR = "エラー"


@dataclass(frozen=True)
class QueueRow:
    row_idx: int
    clip_id: str
    status: str
    url: str
    start: str
    end: str
    aspect: str
    mask: str
    memo: str
    raw_file: str
    srt_file: str
    out_file: str
    public_text: str
    updated_at: str
    error_detail: str
    cuts: str = ""
    intro_text: str = ""
    title_text: str = ""
    split_ranges: str = ""

    @classmethod
    def from_sheet_row(cls, row_idx: int, raw: Sequence[str]) -> QueueRow:
        def cell(col: QueueCol) -> str:
            idx = int(col) - 1
            return str(raw[idx]).strip() if idx < len(raw) else ""

        return cls(
            row_idx=row_idx,
            clip_id=cell(QueueCol.CLIP_ID),
            status=cell(QueueCol.STATUS),
            url=cell(QueueCol.URL),
            start=cell(QueueCol.START),
            end=cell(QueueCol.END),
            aspect=cell(QueueCol.ASPECT),
            mask=cell(QueueCol.MASK),
            memo=cell(QueueCol.MEMO),
            raw_file=cell(QueueCol.RAW_FILE),
            srt_file=cell(QueueCol.SRT_FILE),
            out_file=cell(QueueCol.OUT_FILE),
            public_text=cell(QueueCol.PUBLIC_TEXT),
            updated_at=cell(QueueCol.UPDATED_AT),
            error_detail=cell(QueueCol.ERROR),
            cuts=cell(QueueCol.CUTS),
            intro_text=cell(QueueCol.INTRO_TEXT),
            title_text=cell(QueueCol.TITLE_TEXT),
            split_ranges=cell(QueueCol.SPLIT_RANGES),
        )


def now_jst_str(now: dt.datetime | None = None) -> str:
    current = now.astimezone(JST) if now is not None else dt.datetime.now(JST)
    return current.strftime("%Y-%m-%d %H:%M:%S")


def format_cmd(cmd: Sequence[str]) -> str:
    return " ".join(shlex.quote(arg) for arg in cmd)


def summarize_error(exc: Exception, max_chars: int = 300) -> str:
    if isinstance(exc, subprocess.CalledProcessError):
        raw = (exc.stderr or "").strip() or (exc.stdout or "").strip() or str(exc)
        tail = raw[-max_chars:] if len(raw) > max_chars else raw
        return f"cmd failed (rc={exc.returncode}): {tail}"
    if isinstance(exc, subprocess.TimeoutExpired):
        cmd_list = [str(c) for c in exc.cmd] if isinstance(exc.cmd, (list, tuple)) else [str(exc.cmd)]
        return f"command timed out after {exc.timeout}s: {format_cmd(cmd_list)}"[:max_chars]
    msg = f"{type(exc).__name__}: {exc}".replace("\n", " ").strip()
    return msg[-max_chars:] if len(msg) > max_chars else msg


def validate_download_row(row: QueueRow) -> str | None:
    if not row.clip_id:
        return "clip_id が空欄です"
    if (
        any(ch in row.clip_id for ch in ("/", "\\", "*", "?", chr(0)))
        or row.clip_id in (".", "..")
        or ".." in row.clip_id
    ):
        return f"clip_id に不正な文字が含まれています: {row.clip_id}"
    if not row.url:
        return "元URL が空欄です"
    if bool(row.start) != bool(row.end):
        return "開始時間と終了時間の片方のみが入力されています"
    return None
