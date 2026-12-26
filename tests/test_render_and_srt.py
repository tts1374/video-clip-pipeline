from dataclasses import replace
from pathlib import Path

import pytest

from clip_pipeline.cuts import TimeRange
from clip_pipeline.presets import default_render_config, load_render_config
from clip_pipeline.render import build_render_command, escape_ffmpeg_filter_path
from clip_pipeline.se import SoundEffectEvent
from clip_pipeline.srt import format_srt_time, segments_to_srt


def test_format_srt_time_and_segments() -> None:
    assert format_srt_time(0.0) == "00:00:00,000"
    assert format_srt_time(3661.256) == "01:01:01,256"
    srt = segments_to_srt([(0.5, 2.0, " テスト字幕 "), (2.0, 3.0, "   "), (3.1, 5.2, "2行目")])
    assert srt == (
        "1\n00:00:00,500 --> 00:00:02,000\nテスト字幕\n\n"
        "2\n00:00:03,100 --> 00:00:05,200\n2行目\n"
    )


def _se_command(*events, **kwargs):
    _, command = build_render_command(
        clip_id="clip", raw_path="raw.mp4", srt_path="sub.ass", out_dir="out", se_events=events, **kwargs,
    )
    return command


def test_empty_se_events_keep_exact_legacy_command():
    _, legacy = build_render_command(clip_id="clip", raw_path="raw.mp4", srt_path="sub.ass", out_dir="out")
    empty = _se_command()
    assert empty == legacy
    assert empty[empty.index("-c:a") + 1] == "copy"


def test_single_se_uses_complex_graph_with_aac():
    command = _se_command(SoundEffectEvent(0, "pop", Path("se/pop.wav"), -4.0))
    graph = command[command.index("-filter_complex") + 1]
    assert command[2:6] == ["-i", "raw.mp4", "-i", str(Path("se/pop.wav"))]
    assert "-vf" not in command
    assert "[0:v]ass='sub.ass'[v_out]" in graph
    assert "[1:a]aresample=48000,aformat=channel_layouts=stereo[se_src_0]" in graph
    assert "[se_src_0]volume=-4dB[se_0]" in graph
    assert "[0:a][se_0]amix=inputs=2:duration=first:dropout_transition=0:normalize=0," in graph
    assert graph.endswith("alimiter=limit=0.95:level=0:latency=1[a_out]")
    assert command[command.index("-map"):][:4] == ["-map", "[v_out]", "-map", "[a_out]"]
    assert command[command.index("-c:a"):][:4] == ["-c:a", "aac", "-b:a", "192k"]


def test_se_inputs_are_deduplicated_and_mixed_after_cut_and_mask():
    pop = Path("se/pop.wav")
    whoosh = Path("se/whoosh.m4a")
    command = _se_command(
        SoundEffectEvent(100, "pop", pop, -4.0),
        SoundEffectEvent(300, "whoosh", whoosh, -10.0),
        SoundEffectEvent(350, "pop", pop, -4.0),
        cut_ranges=[TimeRange(1000, 2000)], duration_ms=3000, mask_key="IIDX",
    )
    graph = command[command.index("-filter_complex") + 1]
    assert command[2:8] == ["-i", "raw.mp4", "-i", str(pop), "-i", str(whoosh)]
    assert "[v_cut]split[base][blur_src]" in graph
    assert "asplit=2[se_src_0][se_src_2]" in graph
    assert "[se_src_1]volume=-10dB,adelay=300:all=1[se_1]" in graph
    assert "[se_src_2]volume=-4dB,adelay=350:all=1[se_2]" in graph
    assert "[a_cut][se_0][se_1][se_2]amix=inputs=4:duration=first" in graph


@pytest.mark.parametrize("count", [1, 2])
def test_se_with_silent_input(count):
    events = [SoundEffectEvent(20, "pop", Path("pop.wav"), -4.0)] * count
    command = _se_command(*events, has_audio=False, duration_ms=1000)
    graph = command[command.index("-filter_complex") + 1]
    assert "[0:a]" not in graph
    if count == 1:
        assert "amix=" not in graph
    else:
        assert "amix=inputs=2:duration=longest" in graph
    assert graph.endswith("alimiter=limit=0.95:level=0:latency=1[a_out]")
    assert command[command.index("-t") + 1] == "1.000"


def test_load_render_config_from_repo_yaml() -> None:
    cfg = load_render_config()
    assert cfg == replace(default_render_config(), vertical_layouts=cfg.vertical_layouts)
    assert cfg.vertical_layouts["IIDX"].full_crop == (32, 36, 1580, 888)
    assert cfg.vertical_layouts["IIDX"].top_crop == (340, 36, 932, 854)
    assert cfg.vertical_layouts["IIDX"].bottom_crop == (1398, 786, 522, 294)
    assert cfg.mask_presets["なし"] is None
    assert cfg.mask_presets["IIDX"] == (1636, 36, 284, 664)
    assert "DDR" in cfg.mask_presets
    assert cfg.aspects["16:9"].tag == "16x9"
    assert cfg.aspects["9:16"].scale_width == 1080
    assert cfg.resolved_fonts_dir() == Path(__file__).resolve().parents[1] / "fonts"
    assert cfg.resolved_se_dir() == Path(__file__).resolve().parents[1] / "se"


def test_load_legacy_config(tmp_path: Path) -> None:
    path = tmp_path / "legacy.yaml"
    path.write_text(
        "subtitles:\n"
        "  font_name: Legacy Font\n"
        "  font_name_windows: Legacy Windows Font\n"
        '  primary_colour: "&H00010203"\n'
        "  outline: 2\n"
        "  aspects:\n"
        '    "9:16": {tag: "old", font_size: 14, margin_v: 60}\n',
        encoding="utf-8",
    )
    cfg = load_render_config(path)
    assert cfg.resolved_font_name("linux") == "Legacy Font"
    assert cfg.resolved_font_name("win32") == "Legacy Windows Font"
    assert cfg.styles["default"].font_name == "Legacy Font"
    assert cfg.styles["default"].primary_colour == "&H00010203"
    assert cfg.styles["default"].outline == 2
    assert cfg.styles["shout"] == default_render_config().styles["shout"]
    assert cfg.aspects["9:16"].font_size == 14
    assert (cfg.aspects["9:16"].play_res_x, cfg.aspects["9:16"].play_res_y) == (1080, 1920)
    assert cfg.aspects["9:16"].intro_telop == default_render_config().aspects["9:16"].intro_telop
    assert cfg.aspects["9:16"].persistent_title == default_render_config().aspects["9:16"].persistent_title
    assert cfg.resolved_fonts_dir() == default_render_config().resolved_fonts_dir()
    assert cfg.sound_effects == default_render_config().sound_effects
    assert cfg.auto_cut_whoosh is False
    assert cfg.auto_intro_pop is True


@pytest.mark.parametrize("config_dir", ["", "config"])
def test_resolve_relative_fonts_dir_and_style_overrides(tmp_path: Path, config_dir: str) -> None:
    path = tmp_path / config_dir / "custom.yaml"
    path.parent.mkdir(exist_ok=True)
    path.write_text(
        "subtitles:\n"
        "  fonts_dir: custom-fonts\n"
        "  normalize_punctuation: false\n"
        "  styles:\n"
        "    shout: {tags: [loud], outline: 10}\n",
        encoding="utf-8",
    )
    cfg = load_render_config(path)
    assert cfg.resolved_fonts_dir() == tmp_path / "custom-fonts"
    assert cfg.normalize_punctuation is False
    assert cfg.styles["shout"].tags == ("loud",)
    assert cfg.styles["shout"].outline == 10
    assert cfg.styles["shout"].font_name == "Dela Gothic One"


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
    assert cmd[cmd.index("-vf") + 1].startswith("subtitles='/tmp/sub.srt':force_style='")
    assert "FontSize=106,MarginV=54" in cmd[cmd.index("-vf") + 1]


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
    assert "[blur_src]crop=284*iw/1920:664*ih/1080:1636*iw/1920:36*ih/1080,boxblur=" in fc
    assert "scale=180:320:flags=fast_bilinear,boxblur=8:2,scale=1080:1920" in fc
    assert "[full_src]crop=1580*iw/1920:888*ih/1080:32*iw/1920:36*ih/1080" in fc
    assert "overlay=(W-w)/2:656+(608-h)/2" in fc
    assert "FontSize=76,MarginV=430,MarginL=150,MarginR=150" in fc


@pytest.mark.parametrize("mask", ["なし", "DDR", "IIDX"])
def test_shorts_split_fallback_for_missing_game_or_partial_preset(mask):
    cfg = load_render_config()
    cfg.vertical_layouts["IIDX"] = replace(cfg.vertical_layouts["IIDX"], bottom_crop=None)
    kwargs = {"clip_id": "clip", "raw_path": "raw.mp4", "srt_path": "sub.ass", "out_dir": "out",
              "aspect": "9:16", "mask_key": mask, "config": cfg}
    assert build_render_command(**kwargs, split_ranges="all") == build_render_command(**kwargs)


@pytest.mark.parametrize(("filename", "expected"), [
    ("sub.ASS", r"ass='C\:/tmp/sub.ASS'"),
    ("sub.srt", r"subtitles='C\:/tmp/sub.srt':force_style='"),
])
def test_build_render_command_with_fonts_dir(filename: str, expected: str) -> None:
    _, cmd = build_render_command(
        clip_id="sample", raw_path="raw.mp4", srt_path=rf"C:\tmp\{filename}", out_dir="out",
        fonts_dir=r"C:\subtitle fonts",
    )
    vf = cmd[cmd.index("-vf") + 1]
    assert vf.startswith(expected)
    assert vf.endswith(r":fontsdir='C\:/subtitle fonts'")
    assert ("force_style=" in vf) == (filename == "sub.srt")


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
