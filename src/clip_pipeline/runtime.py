"""Local runtime settings, directory layout, and Windows CUDA DLL helpers."""

from __future__ import annotations

import logging
import os
import site
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

logger = logging.getLogger(__name__)

DEFAULT_PIPELINE_BASE_DIR = str(Path.home() / "video-clip-pipeline")
DEFAULT_WHISPER_MODEL = "large-v3"
DEFAULT_WHISPER_DEVICE = "cuda"
DEFAULT_WHISPER_COMPUTE_TYPE = "float16"
DEFAULT_RENDER_VIDEO_CODEC = "h264_nvenc"
DEFAULT_RENDER_CRF = 20

_DLL_HANDLES: list[Any] = []
_REGISTERED_DLL_DIRS: set[Path] = set()


def default_preset_for_codec(video_codec: str) -> str:
    return "p4" if video_codec.endswith("_nvenc") else "fast"


@dataclass(frozen=True)
class PipelinePaths:
    base_dir: Path

    @property
    def raw_dir(self) -> Path:
        return self.base_dir / "01_raw"

    @property
    def srt_dir(self) -> Path:
        return self.base_dir / "02_srt"

    @property
    def out_dir(self) -> Path:
        return self.base_dir / "03_output"

    def ensure_dirs(self) -> None:
        for directory in (self.raw_dir, self.srt_dir, self.out_dir):
            directory.mkdir(parents=True, exist_ok=True)


@dataclass(frozen=True)
class LocalSettings:
    spreadsheet_id: str
    service_account_json: str
    paths: PipelinePaths
    whisper_model: str
    whisper_device: str
    whisper_compute_type: str
    render_video_codec: str
    render_preset: str
    render_crf: int
    subtitle_font_name: str | None = None

    @classmethod
    def from_env(
        cls,
        *,
        env_file: Path | None = None,
        base_dir_override: str | Path | None = None,
    ) -> LocalSettings:
        target_env = env_file if env_file is not None else Path.cwd() / ".env"
        if target_env.is_file():
            load_dotenv(target_env, override=False)

        base_dir_raw = (
            str(base_dir_override)
            if base_dir_override is not None
            else os.environ.get("PIPELINE_BASE_DIR", DEFAULT_PIPELINE_BASE_DIR).strip()
            or DEFAULT_PIPELINE_BASE_DIR
        )
        codec = os.environ.get("RENDER_VIDEO_CODEC", DEFAULT_RENDER_VIDEO_CODEC).strip() or DEFAULT_RENDER_VIDEO_CODEC
        preset_env = os.environ.get("RENDER_PRESET", "").strip()
        preset = preset_env or default_preset_for_codec(codec)
        crf_raw = os.environ.get("RENDER_CRF", str(DEFAULT_RENDER_CRF)).strip()
        crf = int(crf_raw) if crf_raw else DEFAULT_RENDER_CRF
        font_name = os.environ.get("SUBTITLE_FONT_NAME", "").strip() or None

        return cls(
            spreadsheet_id=os.environ.get("SPREADSHEET_ID", "").strip(),
            service_account_json=os.environ.get("SERVICE_ACCOUNT_JSON", "").strip(),
            paths=PipelinePaths(base_dir=Path(base_dir_raw)),
            whisper_model=os.environ.get("WHISPER_MODEL", DEFAULT_WHISPER_MODEL).strip() or DEFAULT_WHISPER_MODEL,
            whisper_device=os.environ.get("WHISPER_DEVICE", DEFAULT_WHISPER_DEVICE).strip() or DEFAULT_WHISPER_DEVICE,
            whisper_compute_type=(
                os.environ.get("WHISPER_COMPUTE_TYPE", DEFAULT_WHISPER_COMPUTE_TYPE).strip()
                or DEFAULT_WHISPER_COMPUTE_TYPE
            ),
            render_video_codec=codec,
            render_preset=preset,
            render_crf=crf,
            subtitle_font_name=font_name,
        )


def find_nvidia_dll_directories(site_packages_dirs: list[Path] | None = None) -> list[Path]:
    """Locate pip-installed NVIDIA CUDA DLL directories (`nvidia/*/bin`)."""
    candidates: list[Path] = []
    if site_packages_dirs is not None:
        roots = site_packages_dirs
    else:
        roots = [Path(sys.prefix) / "Lib" / "site-packages"]
        try:
            roots.extend(Path(p) for p in site.getsitepackages())
        except AttributeError:
            pass

    seen: set[Path] = set()
    for root in roots:
        nvidia_dir = root / "nvidia"
        if not nvidia_dir.is_dir():
            continue
        for bin_dir in sorted(nvidia_dir.glob("*/bin")):
            if bin_dir.is_dir():
                resolved = bin_dir.resolve()
                if resolved not in seen:
                    seen.add(resolved)
                    candidates.append(resolved)
    return candidates


def register_cuda_dll_directories(site_packages_dirs: list[Path] | None = None) -> list[Path]:
    """Register pip-installed CUDA 12 DLL directories on Windows (idempotent)."""
    if os.name != "nt" or not hasattr(os, "add_dll_directory"):
        return []

    dirs = find_nvidia_dll_directories(site_packages_dirs)
    newly_added: list[Path] = []
    current_path_entries = set(os.environ.get("PATH", "").split(os.pathsep))
    path_additions: list[str] = []

    for directory in dirs:
        if directory not in _REGISTERED_DLL_DIRS:
            _DLL_HANDLES.append(os.add_dll_directory(str(directory)))
            _REGISTERED_DLL_DIRS.add(directory)
            newly_added.append(directory)
        dir_str = str(directory)
        if dir_str not in current_path_entries:
            path_additions.append(dir_str)
            current_path_entries.add(dir_str)

    if path_additions:
        existing_path = os.environ.get("PATH", "")
        os.environ["PATH"] = os.pathsep.join(path_additions) + (
            os.pathsep + existing_path if existing_path else ""
        )

    if newly_added:
        logger.debug("Registered Windows CUDA DLL directories: %s", [str(d) for d in newly_added])
    return dirs


def configure_logging(verbose: bool = False) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
