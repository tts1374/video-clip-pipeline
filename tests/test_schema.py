import datetime as dt
import subprocess
from unittest.mock import Mock

from clip_pipeline.schema import (
    JST,
    QUEUE_COL_COUNT,
    QueueCol,
    QueueRow,
    Status,
    now_jst_str,
    summarize_error,
    validate_download_row,
)
from clip_pipeline.sheets import get_queue_rows, update_queue_row


def test_queue_row_parsing_pads_short_rows() -> None:
    row = QueueRow.from_sheet_row(2, ["test_001", "未処理", "https://youtu.be/abc"])
    assert row.row_idx == 2
    assert row.clip_id == "test_001"
    assert row.status == Status.PENDING
    assert row.url == "https://youtu.be/abc"
    assert row.start == ""
    assert row.end == ""
    assert row.error_detail == ""
    assert row.cuts == ""
    assert row.intro_text == row.title_text == ""
    assert row.split_ranges == ""
    assert int(QueueCol.ERROR) == 14


def test_queue_cuts_read_and_write_column_o() -> None:
    assert QueueCol.CUTS == 15
    cuts = "00:11.5-00:14.5, 00:18.0-00:21.2"
    row = QueueRow.from_sheet_row(5, ["clip"] + [""] * 13 + [f" {cuts} "])
    assert row.cuts == cuts
    ws = Mock()
    update_queue_row(ws, row.row_idx, cuts=None)
    ws.batch_update.assert_not_called()
    update_queue_row(ws, row.row_idx, cuts=cuts)
    ws.batch_update.assert_called_once_with([{"range": "O5", "values": [[cuts]]}], value_input_option="RAW")
    update_queue_row(ws, row.row_idx, cuts="")
    ws.batch_update.assert_called_with([{"range": "O5", "values": [[""]]}], value_input_option="RAW")


def test_queue_overlays_read_and_write_columns_p_q() -> None:
    assert QueueCol.INTRO_TEXT == 16
    assert QueueCol.TITLE_TEXT == 17
    ws = Mock()
    legacy = ["clip"] + [""] * 13 + ["1-2"]
    ws.get_all_values.return_value = [[], legacy, legacy + ["  一行目\n二行目 ", " 常時表示 "]]
    older, current = get_queue_rows(ws)
    assert (older.cuts, older.intro_text, older.title_text) == ("1-2", "", "")
    assert (current.cuts, current.intro_text, current.title_text) == ("1-2", "一行目\n二行目", "常時表示")
    update_queue_row(ws, current.row_idx, intro_text=current.intro_text, title_text="")
    ws.batch_update.assert_called_once_with(
        [{"range": "P3", "values": [["一行目\n二行目"]]}, {"range": "Q3", "values": [[""]]}],
        value_input_option="RAW",
    )


def test_queue_split_ranges_read_and_write_column_r() -> None:
    assert QueueCol.SPLIT_RANGES == QUEUE_COL_COUNT == 18
    ws = Mock()
    legacy = ["clip"] + [""] * 13 + ["1-2", "冒頭", "常時"]
    ws.get_all_values.return_value = [[], legacy, legacy + [" 00:05-00:30 "], legacy + [" "]]
    older, current, blank = get_queue_rows(ws)
    assert older.split_ranges == blank.split_ranges == ""
    assert (current.cuts, current.intro_text, current.title_text) == ("1-2", "冒頭", "常時")
    assert current.split_ranges == "00:05-00:30"
    update_queue_row(ws, older.row_idx, split_ranges=None)
    ws.batch_update.assert_not_called()
    update_queue_row(ws, current.row_idx, split_ranges="all")
    ws.batch_update.assert_called_once_with([{"range": "R3", "values": [["all"]]}], value_input_option="RAW")
    update_queue_row(ws, current.row_idx, split_ranges="")
    ws.batch_update.assert_called_with([{"range": "R3", "values": [[""]]}], value_input_option="RAW")


def test_validate_download_row_cases() -> None:
    def make(clip_id: str, url: str, start: str = "", end: str = "") -> QueueRow:
        return QueueRow.from_sheet_row(3, [clip_id, Status.PENDING, url, start, end])

    assert validate_download_row(make("", "https://x")) is not None
    assert validate_download_row(make("clip_1", "")) is not None
    assert validate_download_row(make("clip_1", "https://x", "00:10", "")) is not None
    assert validate_download_row(make("clip_1", "https://x", "", "00:20")) is not None
    assert validate_download_row(make("../bad", "https://x", "00:10", "00:20")) is not None
    assert validate_download_row(make("a/b", "https://x", "00:10", "00:20")) is not None
    assert validate_download_row(make("clip_1", "https://x", "00:10", "00:20")) is None
    assert validate_download_row(make("clip_1", "https://x", "", "")) is None


def test_now_jst_str_formats_timezone() -> None:
    utc_dt = dt.datetime(2026, 12, 21, 0, 15, 30, tzinfo=dt.UTC)
    assert now_jst_str(utc_dt) == "2026-12-21 09:15:30"
    assert utc_dt.astimezone(JST).hour == 9


def test_summarize_error_truncates_stderr_tail() -> None:
    long_stderr = "x" * 500 + "TAIL_ERR"
    exc = subprocess.CalledProcessError(returncode=1, cmd=["yt-dlp"], stderr=long_stderr)
    summary = summarize_error(exc, max_chars=50)
    assert summary.startswith("cmd failed (rc=1): ")
    assert summary.endswith("TAIL_ERR")
