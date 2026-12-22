"""Local GPU transcription engine and CLI (`DL完了` -> `文字起こし済`)."""

from __future__ import annotations

import argparse
import itertools
import logging
import sys
import time
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from clip_pipeline.runtime import (
    LocalSettings,
    configure_logging,
    register_cuda_dll_directories,
)
from clip_pipeline.schema import QueueRow, Status, now_jst_str, summarize_error
from clip_pipeline.sheets import (
    get_queue_rows,
    load_dictionary_terms,
    open_queue_worksheet,
    update_queue_row,
)
from clip_pipeline.srt import segments_to_srt

logger = logging.getLogger(__name__)

VAD_SAMPLING_RATE = 16000

DEFAULT_VAD_PARAMETERS: dict[str, Any] = {
    "threshold": 0.6,
    "min_speech_duration_ms": 250,
    "min_silence_duration_ms": 400,
    "speech_pad_ms": 250,
}

DEFAULT_VAD_MAX_GAP_SEC = 0.8
DEFAULT_VAD_MAX_CHUNK_SEC = 25.0
DEFAULT_WORD_GAP_SPLIT_SEC = 1.0


def build_initial_prompt(terms: list[str]) -> str | None:
    cleaned = [t.strip() for t in terms if t and t.strip()]
    return "、".join(cleaned) if cleaned else None


def select_transcribe_rows(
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
            if not force and row.status != Status.DOWNLOADED:
                continue
            selected.append(row)
        elif row.status == Status.DOWNLOADED:
            selected.append(row)
    return selected


def load_whisper_model(model_name: str, device: str, compute_type: str) -> Any:
    if device != "cpu":
        register_cuda_dll_directories()
    from faster_whisper import WhisperModel

    logger.info(
        "Whisper モデルをロード中: model=%s device=%s compute_type=%s",
        model_name,
        device,
        compute_type,
    )
    t0 = time.monotonic()
    model = WhisperModel(model_name, device=device, compute_type=compute_type)
    logger.info("Whisper モデルロード完了 (%.1fs)", time.monotonic() - t0)
    return model


def merge_speech_chunks(
    chunks: list[dict[str, int]],
    *,
    sampling_rate: int = VAD_SAMPLING_RATE,
    max_gap_sec: float = DEFAULT_VAD_MAX_GAP_SEC,
    max_chunk_sec: float = DEFAULT_VAD_MAX_CHUNK_SEC,
) -> list[tuple[int, int]]:
    """Merge nearby Silero VAD speech chunks without bridging long silence gaps."""
    max_gap_samples = int(max(0.0, max_gap_sec) * sampling_rate)
    max_chunk_samples = int(max(0.1, max_chunk_sec) * sampling_rate)

    merged: list[tuple[int, int]] = []
    for chunk in sorted(chunks, key=lambda item: (item["start"], item["end"])):
        start = int(chunk["start"])
        end = int(chunk["end"])
        if end <= start:
            continue
        if (
            merged
            and (start - merged[-1][1]) <= max_gap_samples
            and (end - merged[-1][0]) <= max_chunk_samples
        ):
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def _clamp_span(
    start_sec: float,
    end_sec: float,
    *,
    clamp_start: float | None = None,
    clamp_end: float | None = None,
) -> tuple[float, float]:
    if clamp_start is not None:
        start_sec = max(clamp_start, start_sec)
        end_sec = max(clamp_start, end_sec)
    if clamp_end is not None:
        start_sec = min(clamp_end, start_sec)
        end_sec = min(clamp_end, end_sec)
    end_sec = max(end_sec, start_sec)
    return start_sec, end_sec


def extract_segments_from_whisper(
    segments_iter: Iterable[Any],
    *,
    time_offset: float = 0.0,
    clamp_start: float | None = None,
    clamp_end: float | None = None,
    word_gap_split_sec: float = DEFAULT_WORD_GAP_SPLIT_SEC,
) -> list[tuple[float, float, str]]:
    """Extract timestamped text segments, splitting across large intra-segment word gaps."""
    extracted: list[tuple[float, float, str]] = []
    for seg in segments_iter:
        text = (seg.text or "").strip()
        if not text:
            continue

        raw_words = getattr(seg, "words", None)
        words = list(raw_words) if raw_words else []
        if not words:
            start_sec, end_sec = _clamp_span(
                float(seg.start) + time_offset,
                float(seg.end) + time_offset,
                clamp_start=clamp_start,
                clamp_end=clamp_end,
            )
            extracted.append((start_sec, end_sec, text))
            continue

        can_split = (
            word_gap_split_sec > 0
            and len(words) >= 2
            and all(hasattr(w, "word") for w in words)
        )
        groups: list[list[Any]] = [[words[0]]]
        if can_split:
            for prev, curr in itertools.pairwise(words):
                if float(curr.start) - float(prev.end) >= word_gap_split_sec:
                    groups.append([curr])
                else:
                    groups[-1].append(curr)
        else:
            groups = [words]

        if len(groups) == 1:
            start_sec, end_sec = _clamp_span(
                float(words[0].start) + time_offset,
                float(words[-1].end) + time_offset,
                clamp_start=clamp_start,
                clamp_end=clamp_end,
            )
            extracted.append((start_sec, end_sec, text))
            continue

        for group in groups:
            sub_text = "".join(str(getattr(w, "word", "")) for w in group).strip()
            if not sub_text:
                continue
            start_sec, end_sec = _clamp_span(
                float(group[0].start) + time_offset,
                float(group[-1].end) + time_offset,
                clamp_start=clamp_start,
                clamp_end=clamp_end,
            )
            extracted.append((start_sec, end_sec, sub_text))

    return extracted


def _detect_speech_chunks(
    video_path: Path,
    vad_parameters: dict[str, Any],
    *,
    max_gap_sec: float = DEFAULT_VAD_MAX_GAP_SEC,
    max_chunk_sec: float = DEFAULT_VAD_MAX_CHUNK_SEC,
) -> tuple[Any, list[tuple[int, int]]]:
    from faster_whisper.audio import decode_audio
    from faster_whisper.vad import VadOptions, get_speech_timestamps

    audio = decode_audio(str(video_path), sampling_rate=VAD_SAMPLING_RATE)
    vad_options = VadOptions(**vad_parameters)
    raw_chunks = get_speech_timestamps(audio, vad_options=vad_options, sampling_rate=VAD_SAMPLING_RATE)
    merged = merge_speech_chunks(
        raw_chunks,
        sampling_rate=VAD_SAMPLING_RATE,
        max_gap_sec=max_gap_sec,
        max_chunk_sec=max_chunk_sec,
    )
    logger.info(
        "Silero VAD 検出: raw=%d チャンク -> merged=%d グループ (音声長=%.1fs)",
        len(raw_chunks),
        len(merged),
        len(audio) / VAD_SAMPLING_RATE,
    )
    return audio, merged


def transcribe_video_to_srt(
    model: Any,
    video_path: Path,
    srt_path: Path,
    *,
    initial_prompt: str | None = None,
    language: str = "ja",
    vad_filter: bool = True,
    vad_parameters: dict[str, Any] | None = None,
    condition_on_previous_text: bool = False,
    vad_max_gap_sec: float = DEFAULT_VAD_MAX_GAP_SEC,
    vad_max_chunk_sec: float = DEFAULT_VAD_MAX_CHUNK_SEC,
    word_gap_split_sec: float = DEFAULT_WORD_GAP_SPLIT_SEC,
) -> int:
    if not video_path.is_file():
        raise FileNotFoundError(f"素材ファイルが見つかりません: {video_path}")

    base_kwargs: dict[str, Any] = {
        "language": language,
        "initial_prompt": initial_prompt,
        "word_timestamps": True,
        "condition_on_previous_text": condition_on_previous_text,
        "vad_filter": False,
    }

    extracted: list[tuple[float, float, str]] = []
    if vad_filter:
        effective_vad = dict(vad_parameters or DEFAULT_VAD_PARAMETERS)
        audio, chunks = _detect_speech_chunks(
            video_path,
            effective_vad,
            max_gap_sec=vad_max_gap_sec,
            max_chunk_sec=vad_max_chunk_sec,
        )
        for start_sample, end_sample in chunks:
            chunk_audio = audio[start_sample:end_sample]
            chunk_start = start_sample / VAD_SAMPLING_RATE
            chunk_end = end_sample / VAD_SAMPLING_RATE
            segments_iter, _info = model.transcribe(chunk_audio, **base_kwargs)
            extracted.extend(
                extract_segments_from_whisper(
                    segments_iter,
                    time_offset=chunk_start,
                    clamp_start=chunk_start,
                    clamp_end=chunk_end,
                    word_gap_split_sec=word_gap_split_sec,
                )
            )
    else:
        segments_iter, _info = model.transcribe(str(video_path), **base_kwargs)
        extracted = extract_segments_from_whisper(
            segments_iter,
            word_gap_split_sec=word_gap_split_sec,
        )

    srt_content = segments_to_srt(extracted)
    srt_path.parent.mkdir(parents=True, exist_ok=True)
    srt_path.write_text(srt_content, encoding="utf-8")
    return len(extracted)


def add_transcribe_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--env-file", type=Path, default=None, help=".env ファイルのパス")
    parser.add_argument("--base-dir", type=Path, default=None, help="パイプライン基底ディレクトリ (01_raw/02_srt/03_output)")
    parser.add_argument("--model", default=None, help="Whisper モデル名 (既定: WHISPER_MODEL または large-v3)")
    parser.add_argument("--device", default=None, help="推論デバイス: cuda / cpu (既定: WHISPER_DEVICE または cuda)")
    parser.add_argument(
        "--compute-type",
        default=None,
        help="計算精度: float16 / int8_float16 / int8 / float32 (既定: WHISPER_COMPUTE_TYPE または float16)",
    )
    parser.add_argument("--language", default="ja", help="音声言語コード (既定: ja)")
    parser.add_argument("--no-vad", action="store_true", help="Silero VAD フィルタを無効化する")
    parser.add_argument("--clip-id", action="append", default=None, help="処理対象の clip_id を絞り込む（複数指定可）")
    parser.add_argument(
        "--force",
        action="store_true",
        help="--clip-id 指定時にステータスが 'DL完了' 以外でも強制実行する",
    )
    parser.add_argument("--dry-run", action="store_true", help="対象行と設定を表示するだけで文字起こし・シート更新を行わない")
    parser.add_argument("--input", type=Path, default=None, help="単発ローカル動画ファイル（指定時はシート接続しない）")
    parser.add_argument("--output", type=Path, default=None, help="--input 使用時の出力 SRT パス")
    parser.add_argument("--prompt", default=None, help="--input 使用時の initial_prompt")
    parser.add_argument("-v", "--verbose", action="store_true", help="詳細ログを表示")


def run_transcribe(args: argparse.Namespace) -> int:
    settings = LocalSettings.from_env(env_file=args.env_file, base_dir_override=args.base_dir)
    model_name = args.model or settings.whisper_model
    device = args.device or settings.whisper_device
    compute_type = args.compute_type or settings.whisper_compute_type
    vad_filter = not args.no_vad

    # Standalone single-file mode (no Google Sheets access)
    if args.input is not None:
        video_path = args.input.resolve()
        out_srt = args.output.resolve() if args.output is not None else video_path.with_suffix(".srt")
        if args.dry_run:
            print(f"[DRY-RUN] 単発文字起こし: input={video_path} -> output={out_srt}")
            print(f"[DRY-RUN] モデル: {model_name} (device={device}, compute_type={compute_type}, vad={vad_filter})")
            return 0

        model = load_whisper_model(model_name, device, compute_type)
        t0 = time.monotonic()
        seg_count = transcribe_video_to_srt(
            model,
            video_path,
            out_srt,
            initial_prompt=args.prompt,
            language=args.language,
            vad_filter=vad_filter,
        )
        logger.info("完了: %s (%d セグメント, %.1fs)", out_srt, seg_count, time.monotonic() - t0)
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

    terms = load_dictionary_terms(spreadsheet)
    initial_prompt = build_initial_prompt(terms)
    logger.info("用語辞書読込: %d 件", len(terms))

    all_rows = get_queue_rows(ws_queue)
    clip_id_filter = set(args.clip_id) if args.clip_id else None
    targets = select_transcribe_rows(all_rows, clip_ids=clip_id_filter, force=args.force)

    if not targets:
        logger.info("文字起こし対象行（ステータス=%s）はありません。モデルロードをスキップします。", Status.DOWNLOADED)
        return 0

    if args.dry_run:
        print(f"[DRY-RUN] 文字起こし対象: {len(targets)} 件 (model={model_name}, device={device}, compute_type={compute_type})")
        for row in targets:
            raw_path = settings.paths.raw_dir / row.raw_file if row.raw_file else Path("(未設定)")
            srt_name = f"{row.clip_id}.srt"
            print(
                f"[DRY-RUN] row={row.row_idx} clip_id={row.clip_id} status={row.status} "
                f"raw={raw_path} (exists={raw_path.is_file()}) -> {settings.paths.srt_dir / srt_name}"
            )
        return 0

    logger.info("文字起こし対象: %d 件", len(targets))
    model = load_whisper_model(model_name, device, compute_type)

    failures = 0
    for row in targets:
        logger.info("[Row %d] %s (%s) の文字起こしを開始...", row.row_idx, row.clip_id, row.raw_file)
        t0 = time.monotonic()
        try:
            if not row.clip_id:
                raise ValueError("A列（clip_id）が空です。")
            if not row.raw_file:
                raise ValueError("I列（素材ファイル）が空です。")

            raw_path = settings.paths.raw_dir / row.raw_file
            srt_name = f"{row.clip_id}.srt"
            srt_path = settings.paths.srt_dir / srt_name

            seg_count = transcribe_video_to_srt(
                model,
                raw_path,
                srt_path,
                initial_prompt=initial_prompt,
                language=args.language,
                vad_filter=vad_filter,
            )

            update_queue_row(
                ws_queue,
                row.row_idx,
                status=Status.TRANSCRIBED,
                srt_file=srt_name,
                updated_at=now_jst_str(),
                error_detail="",
            )
            logger.info(
                "[Row %d] 完了: %s (%d セグメント, %.1fs)",
                row.row_idx,
                srt_name,
                seg_count,
                time.monotonic() - t0,
            )
        except Exception as exc:
            failures += 1
            err_msg = summarize_error(exc, max_chars=300)
            logger.exception("[Row %d] エラー (%s): %s", row.row_idx, row.clip_id, err_msg)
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
        prog="clip-transcribe",
        description="Local GPU Whisper transcription worker (DL完了 -> 文字起こし済)",
    )
    add_transcribe_arguments(parser)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    configure_logging(verbose=args.verbose)
    return run_transcribe(args)


if __name__ == "__main__":
    sys.exit(main())
