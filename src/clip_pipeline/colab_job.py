"""Run a staged job in a fresh Colab VM without Drive or Sheets credentials."""

from __future__ import annotations

import json
import os
import re
import site
import subprocess
import sys
import tempfile
import zipfile
from collections.abc import Iterator
from pathlib import Path

PART_SIZE = 8 * 1024 * 1024
CONTENT = Path("/content")
# This script starts standalone, before the package containing se.py is unpacked.
SUPPORTED_SE_EXTENSIONS = (".wav", ".mp3", ".m4a", ".ogg", ".flac")
HEARTBEAT_INTERVAL = 20
ERROR_SUMMARY_LIMIT = 240
ERROR_TAIL_BYTES = 4096
PROCESSING_FAILED = "Processing command failed"
JOB_ERROR_REASONS = (
    ((r"cannot load (?:libcuda|libnvidia-encode)|no capable devices|unsupported device"
      r"|driver does not support.*nvenc|NVENC unavailable"), "NVENC unavailable"),
    ((r"InitializeEncoder failed|OpenEncodeSessionEx failed|error (?:while )?opening encoder"
      r"|could not open encoder|encoder initialization failed"), "Encoder initialization failed"),
    (r"out of memory", "Out of memory"),
    (r"no space left on device", "No space left on device"),
    (r"permission denied", "Permission denied"),
    (r"invalid data found when processing input|invalid media input", "Invalid media input"),
    (r"error (?:while )?filtering|reinitializing filters|filtering failed", "Filtering failed"),
    (r"素材ファイルが見つかりません|字幕ファイルが見つかりません|FileNotFoundError|input file not found",
     "Input file not found"),
    (r"ModuleNotFoundError|ImportError|dependency import failed", "Dependency import failed"),
    (r"ffmpeg (?:failed|exited)|conversion failed", "FFmpeg failed"),
)


def split_parts(source: Path, directory: Path, prefix: str) -> Iterator[Path]:
    with source.open("rb") as stream:
        index = 0
        while data := stream.read(PART_SIZE):
            part = directory / f"{prefix}.{index}"
            part.write_bytes(data)
            yield part
            index += 1


def safe_job_error(output: str) -> str:
    """Return only fixed diagnostics. Child output may contain paths, URLs or user input."""
    tail = " ".join(output[-ERROR_TAIL_BYTES:].split())
    reasons = [reason for pattern, reason in JOB_ERROR_REASONS if re.search(pattern, tail, re.IGNORECASE)]
    return "; ".join(reasons)[:ERROR_SUMMARY_LIMIT] or PROCESSING_FAILED


def _error_tail(stream) -> str:
    end = stream.seek(0, os.SEEK_END)
    stream.seek(max(0, end - ERROR_TAIL_BYTES))
    return stream.read().decode("utf-8", errors="replace").strip()


def _run_processing(command: list[str], env: dict[str, str]) -> None:
    # Files let the child keep writing while the parent waits, with bounded reads on failure.
    with tempfile.TemporaryFile() as stdout, tempfile.TemporaryFile() as stderr:
        try:
            process = subprocess.Popen(command, env=env, stdout=stdout, stderr=stderr)
        except OSError:
            print(f"CLIP_JOB_ERROR {PROCESSING_FAILED}", flush=True)
            raise SystemExit(1) from None

        with process:
            try:
                while True:
                    try:
                        returncode = process.wait(timeout=HEARTBEAT_INTERVAL)
                        break
                    except subprocess.TimeoutExpired:
                        print("CLIP_JOB_HEARTBEAT", flush=True)
            finally:
                if process.poll() is None:
                    process.kill()

        if returncode:
            summary = safe_job_error(_error_tail(stderr) or _error_tail(stdout))
            print(f"CLIP_JOB_ERROR {summary}", flush=True)
            raise SystemExit(max(1, returncode))


def _render_codec() -> str:
    try:
        probe = subprocess.run(
            [
                "ffmpeg", "-nostdin", "-loglevel", "error", "-f", "lavfi",
                "-i", "color=c=black:s=64x64:d=0.1", "-frames:v", "1",
                "-c:v", "h264_nvenc", "-pix_fmt", "yuv420p", "-f", "null", "-",
            ],
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            timeout=10, check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return "libx264"
    return "h264_nvenc" if probe.returncode == 0 else "libx264"


def run_job() -> None:
    print("CLIP_JOB_STAGE input", flush=True)
    if not (CONTENT / "input.0").is_file():
        raise FileNotFoundError("The staged archive is missing")
    with (CONTENT / "input.zip").open("wb") as bundle:
        index = 0
        while (part := CONTENT / f"input.{index}").is_file():
            bundle.write(part.read_bytes())
            part.unlink()
            index += 1

    with zipfile.ZipFile(CONTENT / "input.zip") as bundle:
        bundle.extractall(CONTENT)
    (CONTENT / "input.zip").unlink()
    job = json.loads((CONTENT / "job.json").read_text(encoding="utf-8"))
    print("CLIP_JOB_STAGE setup", flush=True)
    env = dict(os.environ, PYTHONPATH=str(CONTENT / "src"))
    packages = ["gspread>=6.0", "python-dotenv>=1.0", "PyYAML>=6.0"]
    if job["task"] == "transcribe":
        packages += ["faster-whisper>=1.1", "av<19", "nvidia-cublas-cu12", "nvidia-cudnn-cu12"]
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *packages], check=True)

    if job["task"] == "transcribe":
        # The linker reads LD_LIBRARY_PATH at process startup.
        cuda_dirs = [
            str(path)
            for directory in site.getsitepackages()
            for component in ("cublas", "cudnn")
            if (path := Path(directory) / "nvidia" / component / "lib").is_dir()
        ]
        env["LD_LIBRARY_PATH"] = os.pathsep.join(
            cuda_dirs + [env.get("LD_LIBRARY_PATH") or "/usr/local/cuda/lib64"]
        )
        output = CONTENT / "output.srt"
        command = [
            "clip_pipeline.transcribe", "--input", str(CONTENT / "raw.mp4"),
            "--output", str(output), "--device", "cuda", "--compute-type", "float16",
            "--model", job["model"], f"--prompt={job['prompt']}",
        ]
    else:
        fonts_dir = CONTENT / "fonts"
        has_fonts = fonts_dir.is_dir() and any(
            font.is_file() and font.suffix.lower() in {".ttf", ".otf"} for font in fonts_dir.iterdir()
        )
        if not has_fonts:
            subprocess.run(["apt-get", "-qq", "update"], check=True)
            subprocess.run(["apt-get", "-qq", "install", "-y", "fonts-noto-cjk"], check=True)
        codec = _render_codec()
        print(f"CLIP_JOB_CODEC {codec}", flush=True)
        output = CONTENT / "render" / job["output"]
        command = [
            "clip_pipeline.render_cli", "--input", str(CONTENT / "raw.mp4"),
            "--srt", str(CONTENT / job.get("subtitle", "sub.srt")), "--out-dir", str(output.parent),
            "--config", str(CONTENT / "mask_presets.yaml"),
            f"--clip-id={job['clip_id']}", "--aspect", job["aspect"], f"--mask={job['mask']}",
            "--codec", codec,
        ]
        if has_fonts:
            command.extend(["--fonts-dir", str(fonts_dir)])
        se_dir = CONTENT / "se"
        if se_dir.is_dir() and any(
            path.suffix.lower() in SUPPORTED_SE_EXTENSIONS and not path.is_symlink() and path.is_file()
            for path in se_dir.iterdir()
        ):
            command.extend(["--se-dir", str(se_dir)])
        if job.get("cuts"):
            command.append(f"--cut={job['cuts']}")

    print("CLIP_JOB_STAGE processing", flush=True)
    _run_processing([sys.executable, "-m", *command], env)
    print("CLIP_JOB_STAGE output", flush=True)
    size = output.stat().st_size
    for _part in split_parts(output, CONTENT, "output"):
        pass
    (CONTENT / "result.json").write_text(json.dumps({"size": size}), encoding="utf-8")


if __name__ == "__main__":
    run_job()
