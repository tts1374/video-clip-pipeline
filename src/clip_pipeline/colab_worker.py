"""Stage a single queue job on Colab and publish the result from the Pi."""

from __future__ import annotations

import json
import logging
import os
import re
import subprocess
import tempfile
import time
import uuid
import zipfile
from pathlib import Path

from gspread import Spreadsheet, Worksheet

from clip_pipeline.colab_job import PART_SIZE, safe_job_error, split_parts
from clip_pipeline.cuts import parse_cut_ranges, parse_split_ranges
from clip_pipeline.presets import load_render_config
from clip_pipeline.render_cli import probe_media_info
from clip_pipeline.runtime import DEFAULT_WHISPER_MODEL
from clip_pipeline.schema import QueueRow, Status, now_jst_str
from clip_pipeline.se import SUPPORTED_SE_EXTENSIONS, extract_se_cues, resolve_se_events
from clip_pipeline.sheets import load_dictionary_terms, update_queue_row
from clip_pipeline.transcribe import build_initial_prompt

logger = logging.getLogger(__name__)
COLAB_STATUSES = frozenset({Status.AWAITING_RENDER})
RENDER_GPU_VARIANTS = ("T4", "L4", "G4", "A100", "H100")
JOB_TIMEOUT = 45 * 60
TRANSFER_TIMEOUT = 10 * 60
STOP_TIMEOUT = 90
SESSION_NAME = re.compile(r"video-clip-pi-[0-9a-f]{12}")
JOB_STAGE = re.compile(r"^CLIP_JOB_STAGE (input|setup|processing|output)$", re.MULTILINE)
COLAB_ERROR_REASONS = (
    (r"\bConnection was lost\b", "Connection was lost"),
    (r"\bTimeout waiting for\b", "Timeout waiting for Colab"),
    (r"\bKernel [^\r\n]*\bbefore the code finished\b", "Kernel stopped before the code finished"),
    (r"\bTooManyAssignments\b", "TooManyAssignments"),
)


def resolve_render_gpu() -> str | None:
    gpu = os.environ.get("COLAB_RENDER_GPU", "").strip().upper()
    if gpu in {"", "NONE", "CPU"}:
        return None
    if gpu in RENDER_GPU_VARIANTS:
        return gpu
    allowed = ", ".join(RENDER_GPU_VARIANTS)
    raise ValueError(f"COLAB_RENDER_GPU は CPU、none、または {allowed} を指定してください")


def resolve_render_high_mem(gpu: str | None) -> bool:
    high_mem = os.environ.get("COLAB_RENDER_HIGH_MEM", "").strip().lower()
    if not high_mem:
        return gpu is None
    if high_mem in {"1", "true", "yes", "on"}:
        return True
    if high_mem in {"0", "false", "no", "off"}:
        return False
    raise ValueError("COLAB_RENDER_HIGH_MEM は true または false を指定してください")


def runtime_label(gpu: str | None, *, high_mem: bool = False) -> str:
    base = "CPU" if gpu is None else gpu
    return f"{base} (High-RAM)" if high_mem else base


def _run(
    args: list[str], *, operation: str, timeout: float, env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    # Colab CLI output may contain authenticated request details. Keep it out of exceptions.
    try:
        return subprocess.run(
            args, stdin=subprocess.DEVNULL, capture_output=True, text=True, errors="replace", check=False,
            timeout=timeout, env=env,
        )
    except subprocess.TimeoutExpired as exc:
        message = f"{operation} がタイムアウトしました"
        if operation == "Colab exec" and exc.stdout:
            stdout = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else exc.stdout
            stdout = stdout.replace("\r\n", "\n")
            diagnostics = []
            stages = JOB_STAGE.findall(stdout)
            if stages:
                diagnostics.append(f"stage={stages[-1]}")
            heartbeats = len(re.findall(r"^CLIP_JOB_HEARTBEAT$", stdout, re.MULTILINE))
            if heartbeats:
                diagnostics.append(f"heartbeats={heartbeats}")
            if diagnostics:
                message += f" ({', '.join(diagnostics)})"
        raise RuntimeError(message) from None
    except OSError as exc:
        raise RuntimeError(f"{operation} を開始できませんでした ({type(exc).__name__})") from None


class Colab:
    def __init__(self, worker_dir: Path):
        self.marker = worker_dir / "colab-session.pending"
        self.command = [
            str(worker_dir / ".venv/bin/colab"), "--auth", "adc",
            "--config", str(worker_dir / "colab-sessions.json"),
        ]
        self.env = dict(os.environ, CLOUDSDK_CONFIG=str(Path.home() / ".config/video-clip-colab"))
        self.env.pop("GOOGLE_APPLICATION_CREDENTIALS", None)

    def run(self, operation: str, *args: str, timeout: float) -> None:
        result = _run([*self.command, operation, *args], operation=f"Colab {operation}",
                      timeout=timeout, env=self.env)
        if result.returncode != 0:
            stages = JOB_STAGE.findall(result.stdout)
            stage = f", stage={stages[-1]}" if operation == "exec" and stages else ""
            detail = ""
            if operation == "exec" and (
                markers := re.findall(r"^CLIP_JOB_ERROR ([^\r\n]+)", result.stdout, re.MULTILINE)
            ):
                detail = safe_job_error(markers[-1])
            else:
                for pattern, reason in COLAB_ERROR_REASONS:
                    if re.search(pattern, result.stderr, re.IGNORECASE) or re.search(
                        pattern, result.stdout, re.IGNORECASE,
                    ):
                        detail = reason
                        break
            reason_suffix = f", reason={detail}" if detail else ""
            raise RuntimeError(
                f"Colab {operation} に失敗しました (exit={result.returncode}{stage}{reason_suffix})"
            )

    def stop_pending(self) -> None:
        if not self.marker.exists():
            return
        name = self.marker.read_text(encoding="ascii").strip()
        if not SESSION_NAME.fullmatch(name):
            raise RuntimeError("Colab のセッション記録が不正です")
        result = _run([*self.command, "stop", "-s", name], operation="Colab stop",
                      timeout=STOP_TIMEOUT, env=self.env)
        missing = f"Session '{name}' not found." in result.stderr
        if result.returncode != 0 and not (result.returncode == 1 and missing):
            raise RuntimeError(f"Colab の解放を確認できませんでした (exit={result.returncode})")
        self.marker.unlink()
        logger.info("Colab ランタイム解放確認: %s", name)

    def execute(
        self, directory: Path, bundle: Path, output: Path, *, gpu: str | None = None, high_mem: bool = False,
    ) -> None:
        name = f"video-clip-pi-{uuid.uuid4().hex[:12]}"
        deadline = time.monotonic() + JOB_TIMEOUT

        def run(operation: str, *args: str, timeout: float) -> None:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise RuntimeError("Colab ジョブが制限時間を超過しました")
            self.run(operation, "-s", name, *args, timeout=min(timeout, remaining))

        # The Pi poller holds its flock throughout. Keep the name on disk for cleanup on restart.
        with self.marker.open("x", encoding="ascii") as marker:
            marker.write(name)
        job_succeeded = False
        try:
            logger.info("Colab %s ランタイムを起動: %s", runtime_label(gpu, high_mem=high_mem), name)
            new_args = ["--gpu", gpu] if gpu is not None else []
            if high_mem:
                new_args.append("--high-mem")
            run("new", *new_args, timeout=300)
            for part in split_parts(bundle, directory, "input"):
                run("upload", str(part), f"content/{part.name}", timeout=120)
                part.unlink()
            logger.info("Colab 入力転送完了: %s", name)
            run("exec", "-f", str(Path(__file__).with_name("colab_job.py")), "--timeout", "0",
                timeout=JOB_TIMEOUT)
            manifest = directory / "result.json"
            run("download", "content/result.json", str(manifest), timeout=120)
            size = json.loads(manifest.read_text(encoding="utf-8"))["size"]
            if type(size) is not int or size < 0:
                raise RuntimeError("Colab の出力サイズが不正です")
            with output.open("wb") as stream:
                for index, offset in enumerate(range(0, size, PART_SIZE)):
                    part = directory / f"output.{index}"
                    run("download", f"content/{part.name}", str(part), timeout=120)
                    data = part.read_bytes()
                    part.unlink()
                    if len(data) != min(PART_SIZE, size - offset):
                        raise RuntimeError("Colab の出力ファイルが不完全です")
                    stream.write(data)
            job_succeeded = True
        finally:
            try:
                self.stop_pending()
            except (RuntimeError, OSError) as exc:
                if job_succeeded:
                    raise
                logger.warning("Colab ランタイムの解放を確認できませんでした (%s)", type(exc).__name__)


def _basename(value: str) -> str:
    if not value or value in {".", ".."} or any(c in value for c in "/\\\0\r\n"):
        raise ValueError("clip_id または素材・字幕のファイル名が空欄、もしくは不正です")
    return value


def _drive_file(raw_remote: str, directory: str, name: str) -> str:
    remote, colon, raw_path = raw_remote.partition(":")
    if not colon or not remote:
        raise ValueError("RCLONE_REMOTE はリモート名とパスを指定してください")
    raw_path = raw_path.strip("/")
    path = raw_path if directory == "01_raw" else "/".join(
        part for part in (raw_path.rpartition("/")[0], directory) if part
    )
    return remote + ":" + "/".join(part for part in (path, _basename(name)) if part)


def _copy(source: str, destination: str, operation: str) -> None:
    result = _run(["rclone", "copyto", source, destination], operation=operation,
                  timeout=TRANSFER_TIMEOUT)
    if result.returncode:
        raise RuntimeError(f"{operation} に失敗しました (exit={result.returncode})")


def process_row(
    colab: Colab, spreadsheet: Spreadsheet, ws: Worksheet, row: QueueRow,
    *, work_dir: Path, worker_dir: Path, raw_remote: str,
) -> int:
    transcribe = row.status == Status.DOWNLOADED
    try:
        if not transcribe:
            is_ass = Path(row.srt_file).suffix.lower() == ".ass"
            cut_ranges = parse_cut_ranges(row.cuts)
            if row.aspect == "9:16":
                parse_split_ranges(row.split_ranges)
            if cut_ranges and is_ass:
                raise ValueError("カット指定は .srt 字幕と併用してください")
        gpu = "T4" if transcribe else resolve_render_gpu()
        high_mem = False if transcribe else resolve_render_high_mem(gpu)
        clip_id = _basename(row.clip_id)
        raw_source = _drive_file(raw_remote, "01_raw", row.raw_file)
        config = worker_dir / "config/mask_presets.yaml"
        if transcribe:
            output = f"{clip_id}.srt"
            job = {
                "task": "transcribe",
                "model": os.environ.get("WHISPER_MODEL") or DEFAULT_WHISPER_MODEL,
                "prompt": build_initial_prompt(load_dictionary_terms(spreadsheet)) or "",
            }
            target_dir = "02_srt"
        else:
            aspect = row.aspect or "16:9"
            try:
                presets = load_render_config(config)
            except ModuleNotFoundError as exc:
                if exc.name == "yaml":
                    raise RuntimeError("Pi のワーカー環境に PyYAML がありません") from None
                raise RuntimeError("焼き込み設定の読み込みに必要な Python モジュールがありません") from None
            except Exception:  # noqa: BLE001
                raise RuntimeError("焼き込み設定を読み込めませんでした (mask_presets.yaml)") from None
            if aspect not in presets.aspects or aspect not in {"16:9", "9:16"}:
                raise ValueError("未対応の出力比率です")
            output = f"{clip_id}_final_{presets.aspects[aspect].tag}.mp4"
            job = {"task": "render", "clip_id": clip_id, "output": _basename(output),
                   "aspect": aspect, "mask": row.mask or "なし"}
            if row.cuts:
                job["cuts"] = row.cuts
            if aspect == "9:16" and row.split_ranges:
                job["split_ranges"] = row.split_ranges
            if row.intro_text:
                job["intro_text"] = row.intro_text
            if row.title_text:
                job["title_text"] = row.title_text
            srt_source = _drive_file(raw_remote, "02_srt", row.srt_file)
            target_dir = "03_output"
        destination = _drive_file(raw_remote, target_dir, output)

        with tempfile.TemporaryDirectory(prefix="colab-job-", dir=work_dir) as temp:
            directory = Path(temp)
            raw = directory / "raw.mp4"
            se_files = []
            probe_for_se = False
            if not transcribe:
                srt = directory / ("sub.ass" if is_ass else "sub.srt")
                _copy(srt_source, str(srt), "Drive 字幕取得")
                if is_ass:
                    job["subtitle"] = srt.name
                cues = [] if is_ass else extract_se_cues(
                    srt.read_text(encoding="utf-8-sig"), presets, cut_ranges=cut_ranges,
                )
                duration_ms = None
                auto_pop = bool(row.intro_text.strip()) and presets.auto_intro_pop
                probe_for_se = auto_pop or (bool(cut_ranges) and presets.auto_cut_whoosh)
                if probe_for_se:
                    _copy(raw_source, str(raw), "Drive 素材取得")
                    try:
                        duration_ms, _ = probe_media_info(
                            raw, timeout=30, video_duration=bool(row.intro_text.strip() or row.title_text.strip()),
                        )
                    except (OSError, subprocess.SubprocessError, ValueError):
                        # Colab will probe the real duration again before rendering.
                        logger.warning("Pi で素材尺を取得できなかったため自動効果音の候補を推定: row=%d", row.row_idx)
                events = resolve_se_events(
                    cues, presets, presets.resolved_se_dir(config), cut_ranges=cut_ranges,
                    duration_ms=duration_ms, estimate_cut_whoosh=True,
                    intro_text=row.intro_text, aspect=aspect,
                )
                se_files = list(dict.fromkeys(event.file_path for event in events))

            if not probe_for_se:
                _copy(raw_source, str(raw), "Drive 素材取得")
            bundle = directory / "input.zip"
            with zipfile.ZipFile(bundle, "w") as archive:
                archive.write(raw, "raw.mp4")
                for path in Path(__file__).parent.glob("*.py"):
                    archive.write(path, f"src/clip_pipeline/{path.name}")
                if not transcribe:
                    for path in se_files:
                        if path.suffix.lower() in SUPPORTED_SE_EXTENSIONS and not path.is_symlink() and path.is_file():
                            archive.write(path, f"se/{path.name}")
                        else:
                            raise FileNotFoundError(f"効果音ファイルが見つかりません: {path.name}")
                    archive.write(srt, srt.name)
                    archive.write(config, "mask_presets.yaml")
                    fonts_dir = worker_dir / "fonts"
                    if fonts_dir.is_dir():
                        for font in sorted(fonts_dir.iterdir()):
                            if font.suffix.lower() in {".ttf", ".otf"} and not font.is_symlink() and font.is_file():
                                archive.write(font, f"fonts/{font.name}")
                archive.writestr("job.json", json.dumps(job))
            raw.unlink()
            result = directory / "result"
            started = time.monotonic()
            colab.execute(directory, bundle, result, gpu=gpu, high_mem=high_mem)
            elapsed = time.monotonic() - started
            if not transcribe and result.stat().st_size == 0:
                raise ValueError("焼き込み出力が空です")
            if QueueRow.from_sheet_row(row.row_idx, ws.row_values(row.row_idx)) != row:
                logger.warning("処理中にシート行が変更されたため公開をスキップ: row=%d", row.row_idx)
                return 1
            _copy(str(result), destination, "Drive 成果物保存")
    except (RuntimeError, ValueError, OSError, KeyError) as exc:
        message = str(exc)[:300]
        logger.error("Colab ジョブ失敗: row=%d %s", row.row_idx, message)
        if QueueRow.from_sheet_row(row.row_idx, ws.row_values(row.row_idx)) == row:
            update_queue_row(ws, row.row_idx, status=Status.ERROR,
                             updated_at=now_jst_str(), error_detail=message)
        return 1

    update_queue_row(
        ws, row.row_idx, status=Status.TRANSCRIBED if transcribe else Status.COMPLETED,
        srt_file=output if transcribe else None, out_file=None if transcribe else output,
        updated_at=now_jst_str(), error_detail="",
    )
    logger.info("Colab ジョブ完了: row=%d file=%s runtime=%s elapsed=%.1fs",
                row.row_idx, output, runtime_label(gpu, high_mem=high_mem), elapsed)
    return 0
