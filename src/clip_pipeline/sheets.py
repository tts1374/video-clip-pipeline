"""Shared Google Sheets helpers using gspread."""

from __future__ import annotations

import gspread
from google.oauth2.service_account import Credentials

from clip_pipeline.schema import DICT_SHEET_NAME, QUEUE_SHEET_NAME, QueueRow

SHEETS_SCOPES = ["https://www.googleapis.com/auth/spreadsheets"]


def open_spreadsheet(spreadsheet_id: str, service_account_json: str) -> gspread.Spreadsheet:
    creds = Credentials.from_service_account_file(service_account_json, scopes=SHEETS_SCOPES)
    client = gspread.authorize(creds)
    return client.open_by_key(spreadsheet_id)


def open_queue_worksheet(
    spreadsheet_id: str, service_account_json: str
) -> tuple[gspread.Spreadsheet, gspread.Worksheet]:
    spreadsheet = open_spreadsheet(spreadsheet_id, service_account_json)
    return spreadsheet, spreadsheet.worksheet(QUEUE_SHEET_NAME)


def get_queue_rows(ws_queue: gspread.Worksheet) -> list[QueueRow]:
    raw_rows = ws_queue.get_all_values()
    return [
        QueueRow.from_sheet_row(row_idx, row)
        for row_idx, row in enumerate(raw_rows[1:], start=2)
    ]


def find_first_by_status(ws_queue: gspread.Worksheet, status: str) -> QueueRow | None:
    for row in get_queue_rows(ws_queue):
        if row.status == status:
            return row
    return None


def find_all_by_status(ws_queue: gspread.Worksheet, status: str) -> list[QueueRow]:
    return [row for row in get_queue_rows(ws_queue) if row.status == status]


def update_queue_row(
    ws_queue: gspread.Worksheet,
    row_idx: int,
    *,
    status: str | None = None,
    raw_file: str | None = None,
    srt_file: str | None = None,
    out_file: str | None = None,
    updated_at: str | None = None,
    error_detail: str | None = None,
    cuts: str | None = None,
    intro_text: str | None = None,
    title_text: str | None = None,
    split_ranges: str | None = None,
) -> None:
    updates = []
    if status is not None:
        updates.append({"range": f"B{row_idx}", "values": [[status]]})
    if raw_file is not None:
        updates.append({"range": f"I{row_idx}", "values": [[raw_file]]})
    if srt_file is not None:
        updates.append({"range": f"J{row_idx}", "values": [[srt_file]]})
    if out_file is not None:
        updates.append({"range": f"K{row_idx}", "values": [[out_file]]})
    if updated_at is not None:
        updates.append({"range": f"M{row_idx}", "values": [[updated_at]]})
    if error_detail is not None:
        updates.append({"range": f"N{row_idx}", "values": [[error_detail]]})
    if cuts is not None:
        updates.append({"range": f"O{row_idx}", "values": [[cuts]]})
    if intro_text is not None:
        updates.append({"range": f"P{row_idx}", "values": [[intro_text]]})
    if title_text is not None:
        updates.append({"range": f"Q{row_idx}", "values": [[title_text]]})
    if split_ranges is not None:
        updates.append({"range": f"R{row_idx}", "values": [[split_ranges]]})
    if updates:
        ws_queue.batch_update(updates, value_input_option="RAW")


def load_dictionary_terms(spreadsheet: gspread.Spreadsheet) -> list[str]:
    ws_dict = spreadsheet.worksheet(DICT_SHEET_NAME)
    col_a = ws_dict.col_values(1)
    terms: list[str] = []
    seen: set[str] = set()
    for raw_term in col_a[1:]:
        term = raw_term.strip()
        if term and term not in seen:
            seen.add(term)
            terms.append(term)
    return terms
