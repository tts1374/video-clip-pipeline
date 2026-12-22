from pathlib import Path

import pytest

from clip_pipeline.pi_worker import (
    build_audio_extract_commands,
    build_pattern_a_commands,
    build_pattern_b_yt_command,
    cleanup_work_files,
    derive_sibling_remote,
)


def test_build_pattern_a_commands() -> None:
    out_name, yt_cmd, rclone_cmd = build_pattern_a_commands(
        clip_id="test_002",
        url="https://www.youtube.com/watch?v=example1234",
        start="00:57:56",
        end="00:58:06",
        work_dir="/mnt/usb_work/work",
        rclone_remote="gdrive:video-clip-pipeline/01_raw/",
    )
    assert out_name == "test_002_raw.mp4"
    assert "--download-sections" in yt_cmd
    assert "*00:57:56-00:58:06" in yt_cmd
    assert "-P" in yt_cmd and "/mnt/usb_work/work" in yt_cmd
    assert "-o" in yt_cmd and "test_002_raw.mp4" in yt_cmd
    assert rclone_cmd[0:2] == ["rclone", "move"]
    assert rclone_cmd[2].replace("\\", "/") == "/mnt/usb_work/work/test_002_raw.mp4"
    assert rclone_cmd[3] == "gdrive:video-clip-pipeline/01_raw/"


def test_build_pattern_b_yt_command() -> None:
    cmd = build_pattern_b_yt_command(
        clip_id="clip_sub",
        url="https://www.youtube.com/watch?v=abc",
        work_dir="/mnt/usb_work/work",
    )
    assert "--skip-download" in cmd
    assert "--write-subs" in cmd
    assert "--write-auto-subs" in cmd
    assert "--sub-lang" in cmd and "ja" in cmd
    assert "--sub-format" in cmd and "vtt" in cmd
    assert "clip_sub_source.%(ext)s" in cmd


def test_derive_sibling_remote() -> None:
    assert (
        derive_sibling_remote("gdrive:video-clip-pipeline/01_raw/", "02_srt")
        == "gdrive:video-clip-pipeline/02_srt/"
    )
    assert derive_sibling_remote("gdrive:01_raw", "02_srt") == "gdrive:02_srt/"
    with pytest.raises(ValueError):
        derive_sibling_remote("invalid_remote", "02_srt")


def test_build_audio_extract_commands() -> None:
    audio_name, ffmpeg_cmd, rclone_cmd = build_audio_extract_commands(
        clip_id="test_002",
        raw_file="test_002_raw.mp4",
        work_dir="/mnt/usb_work/work",
        rclone_remote="gdrive:video-clip-pipeline/01_raw/",
    )
    assert audio_name == "test_002_audio.mp3"
    assert ffmpeg_cmd[0] == "ffmpeg"
    assert "-vn" in ffmpeg_cmd
    assert "-ac" in ffmpeg_cmd and ffmpeg_cmd[ffmpeg_cmd.index("-ac") + 1] == "1"
    assert "-ar" in ffmpeg_cmd and ffmpeg_cmd[ffmpeg_cmd.index("-ar") + 1] == "16000"
    assert "-b:a" in ffmpeg_cmd and ffmpeg_cmd[ffmpeg_cmd.index("-b:a") + 1] == "64k"
    assert ffmpeg_cmd[ffmpeg_cmd.index("-i") + 1].replace("\\", "/") == "/mnt/usb_work/work/test_002_raw.mp4"
    assert ffmpeg_cmd[-1].replace("\\", "/") == "/mnt/usb_work/work/test_002_audio.mp3"
    assert rclone_cmd[0:2] == ["rclone", "move"]
    assert rclone_cmd[2].replace("\\", "/") == "/mnt/usb_work/work/test_002_audio.mp3"
    assert rclone_cmd[3] == "gdrive:video-clip-pipeline/02_srt/"


def test_cleanup_work_files_removes_matching_only(tmp_path: Path) -> None:
    (tmp_path / "c1_raw.mp4.part").write_bytes(b"abc")
    (tmp_path / "c1_source.ja.vtt").write_text("WEBVTT", encoding="utf-8")
    keep = tmp_path / "other_raw.mp4"
    keep.write_bytes(b"keep")

    removed = cleanup_work_files(tmp_path, "c1")
    assert sorted(removed) == ["c1_raw.mp4.part", "c1_source.ja.vtt"]
    assert keep.exists()
