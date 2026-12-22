import pytest

from clip_pipeline.presets import load_render_config
from clip_pipeline.render import build_render_command, escape_ffmpeg_filter_path
from clip_pipeline.srt import format_srt_time, segments_to_srt


def test_format_srt_time_and_segments() -> None:
    assert format_srt_time(0.0) == "00:00:00,000"
    assert format_srt_time(3661.256) == "01:01:01,256"
    srt = segments_to_srt([(0.5, 2.0, " テスト字幕 "), (2.0, 3.0, "   "), (3.1, 5.2, "2行目")])
    assert srt == (
        "1\n00:00:00,500 --> 00:00:02,000\nテスト字幕\n\n"
        "2\n00:00:03,100 --> 00:00:05,200\n2行目\n"
    )


def test_load_render_config_from_repo_yaml() -> None:
    cfg = load_render_config()
    assert cfg.mask_presets["なし"] is None
    assert cfg.mask_presets["IIDX"] == (1636, 36, 284, 664)
    assert "DDR" in cfg.mask_presets
    assert cfg.aspects["16:9"].tag == "16x9"
    assert cfg.aspects["9:16"].scale_width == 1080


def test_escape_ffmpeg_filter_path_windows() -> None:
    escaped = escape_ffmpeg_filter_path(r"C:\tmp\sub.srt")
    assert escaped == r"C\:/tmp/sub.srt"


def test_build_render_command_16x9_no_mask() -> None:
    cfg = load_render_config()
    out_name, cmd = build_render_command(
        clip_id="test_001",
        raw_path="/data/01_raw/test_001_raw.mp4",
        srt_path="/tmp/sub.srt",
        out_dir="/data/03_output",
        aspect="16:9",
        mask_key="なし",
        config=cfg,
    )
    assert out_name == "test_001_final_16x9.mp4"
    assert "-vf" in cmd
    assert "-filter_complex" not in cmd
    assert "FontSize=20,MarginV=24" in cmd[cmd.index("-vf") + 1]


def test_build_render_command_9x16_with_iidx_mask() -> None:
    cfg = load_render_config()
    out_name, cmd = build_render_command(
        clip_id="test_001",
        raw_path="/data/01_raw/test_001_raw.mp4",
        srt_path="/tmp/sub.srt",
        out_dir="/data/03_output",
        aspect="9:16",
        mask_key="IIDX",
        config=cfg,
    )
    assert out_name == "test_001_final_9x16.mp4"
    assert "-filter_complex" in cmd
    fc = cmd[cmd.index("-filter_complex") + 1]
    assert "crop=284:664:1636:36,boxblur=20:5" in fc
    assert "scale=1080:1920" in fc
    assert "FontSize=14,MarginV=60" in fc


def test_build_render_command_rejects_invalid_inputs() -> None:
    cfg = load_render_config()
    with pytest.raises(ValueError, match="未対応の出力比率"):
        build_render_command(
            clip_id="c1",
            raw_path="a.mp4",
            srt_path="a.srt",
            out_dir="out",
            aspect="4:3",
            mask_key="なし",
            config=cfg,
        )
    with pytest.raises(ValueError, match="未定義のマスク設定"):
        build_render_command(
            clip_id="c1",
            raw_path="a.mp4",
            srt_path="a.srt",
            out_dir="out",
            aspect="16:9",
            mask_key="UNKNOWN",
            config=cfg,
        )
