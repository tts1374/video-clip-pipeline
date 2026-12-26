import shutil
import subprocess
from pathlib import Path

import pytest

from clip_pipeline.ass import SrtCue, srt_to_ass
from clip_pipeline.cuts import (
    TimeRange,
    compute_keep_ranges,
    merge_cut_ranges,
    parse_cut_ranges,
    parse_split_ranges,
    parse_timestamp_ms,
    shift_cues,
    shift_split_ranges,
    shift_timestamp_ms,
)
from clip_pipeline.presets import default_render_config, load_render_config
from clip_pipeline.render import build_render_command
from clip_pipeline.render_cli import probe_media_info, render_clip


@pytest.mark.parametrize(("raw", "expected"), [
    ("01:02", 62000), ("00:12.5", 12500), ("00:12.05", 12050),
    ("01:02:03.250", 3723250), ("01:02:03,025", 3723025),
    ("75:00,001", 4500001), (" 75.12 ", 75120), ("60", 60000), ("0", 0),
])
def test_parse_timestamp_ms(raw, expected):
    assert parse_timestamp_ms(raw) == expected


@pytest.mark.parametrize("raw", [
    "", "-2", "-00:01", "+2", "00:60", "01:60:00", "01:00:60",
    "00:00:00:00", "a:01", "1.", "1.2345", "1e3", "1::05", "1: 3", "1,2.3",
])
def test_invalid_timestamp(raw):
    with pytest.raises(ValueError, match="時刻"):
        parse_timestamp_ms(raw)


@pytest.mark.parametrize("spec", [None, "", " \t\n", ",、;\n"])
def test_empty_cuts(spec):
    assert parse_cut_ranges(spec) == []


@pytest.mark.parametrize("spec", ["all", "00:00-end", " ALL "])
def test_split_ranges_accept_whole_video(spec):
    assert shift_split_ranges(parse_split_ranges(spec), [TimeRange(0, 1000)], 9000) == "all"


@pytest.mark.parametrize("spec", ["end", "00:02-end", "2-1", "00:60-1:03"])
def test_invalid_split_ranges(spec):
    with pytest.raises(ValueError):
        parse_split_ranges(spec)


def test_split_ranges_merge_and_shift_across_cuts_with_end_clipping():
    cuts = parse_cut_ranges("00:02-00:04,00:06-00:07,00:11-00:12")
    splits = parse_split_ranges("1-2,1.5-2.6,2-3,4-5,6-7,8-15,17-19")
    assert shift_split_ranges(splits, cuts, duration_ms=10000) == [TimeRange(1000, 3000), TimeRange(5000, 7000)]
    assert shift_split_ranges(parse_split_ranges(""), cuts, duration_ms=None) == []


def test_parse_and_merge_cuts_with_mixed_delimiters():
    assert parse_cut_ranges("9–10、  2 ~ 4; 4〜5\n3 — 6\r\n1-2,7-8,,") == [
        TimeRange(1000, 6000), TimeRange(7000, 8000), TimeRange(9000, 10000),
    ]
    assert parse_cut_ranges("00:01,250-00:02,300,3-4") == [
        TimeRange(1250, 2300), TimeRange(3000, 4000),
    ]
    assert merge_cut_ranges([TimeRange(5, 10), TimeRange(5, 6), TimeRange(10, 15)]) == [TimeRange(5, 15)]
    cut = TimeRange(1250, 2300)
    assert (cut.start_sec, cut.end_sec, cut.duration_ms) == (1.25, 2.3, 1050)


@pytest.mark.parametrize("spec", ["2-1", "2-2", "1", "1/2", "-1-2", "1--2", "1-2-3", "1-2 3-4"])
def test_invalid_cut_ranges(spec):
    with pytest.raises(ValueError, match="カット区間"):
        parse_cut_ranges(spec)


@pytest.mark.parametrize(("cuts", "duration_ms", "expected"), [
    ([], 4000, [(0, 4000)]),
    ([], None, [(0, None)]),
    ([TimeRange(1000, 2000)], 4000, [(0, 1000), (2000, 4000)]),
    ([TimeRange(0, 2000)], 4000, [(2000, 4000)]),
    ([TimeRange(2000, 5000)], 4000, [(0, 2000)]),
    ([TimeRange(3000, 3500), TimeRange(1000, 2000), TimeRange(1500, 2200)], 4000,
     [(0, 1000), (2200, 3000), (3500, 4000)]),
    ([TimeRange(0, 500), TimeRange(1500, 2500)], None, [(500, 1500), (2500, None)]),
])
def test_compute_keep_ranges(cuts, duration_ms, expected):
    assert compute_keep_ranges(cuts, duration_ms) == expected


@pytest.mark.parametrize(("cuts", "duration_ms", "message"), [
    ([TimeRange(4000, 5000)], 4000, "開始時刻が動画の長さ以上"),
    ([TimeRange(2000, 5000), TimeRange(4000, 4100)], 4000, "開始時刻が動画の長さ以上"),
    ([TimeRange(0, 5000)], 4000, "動画全体が削除"),
    ([TimeRange(0, 5000)], 0, "動画の長さは 0 より大きい"),
])
def test_compute_keep_ranges_errors(cuts, duration_ms, message):
    with pytest.raises(ValueError, match=message):
        compute_keep_ranges(cuts, duration_ms)


def test_shift_timestamp_merges_cuts_and_clamps_to_boundary():
    cuts = [TimeRange(4000, 5000), TimeRange(1000, 2000), TimeRange(1700, 2400)]
    assert [shift_timestamp_ms(ts, cuts) for ts in (999, 1000, 1750, 2400, 4500, 5500)] == [
        999, 1000, 1000, 1000, 2600, 3100,
    ]


@pytest.mark.parametrize(("start", "end", "expected"), [
    (100, 900, (100, 900)),
    (2500, 2900, (1500, 1900)),
    (1000, 2000, None),
    (1500, 2300, (1000, 1300)),
    (500, 1500, (500, 1000)),
    (600, 2400, (600, 1400)),
    (951, 1500, None),
    (950, 1500, (950, 1000)),
    (3500, 3900, (2000, 2400)),
])
def test_shift_cues(start, end, expected):
    cuts = [TimeRange(3000, 3500), TimeRange(1000, 2000)]
    cues = [SrtCue(start, end, "text")]
    assert shift_cues(cues, cuts) == ([] if expected is None else [SrtCue(*expected, "text")])


def test_srt_to_ass_with_cuts_preserves_style_and_text_normalization():
    srt = (
        "1\n00:00:01,100 --> 00:00:01,800\nremoved\n\n"
        "2\n00:00:03,000 --> 00:00:03,800\n[叫び] 前、 後。\n"
    )
    ass = srt_to_ass(
        srt, config=default_render_config(), cut_ranges=[TimeRange(1000, 2500)],
        normalize_punctuation=True,
    )
    assert [line for line in ass.splitlines() if line.startswith("Dialogue:")] == [
        "Dialogue: 0,0:00:01.50,0:00:02.30,Shout,,0,0,0,,前 後",
    ]


def _render_command(**kwargs):
    return build_render_command(clip_id="clip", raw_path="raw.mp4", srt_path="sub.ass", out_dir="out", **kwargs)[1]


def test_no_cuts_keeps_legacy_command():
    assert _render_command(cut_ranges=[], duration_ms=0, has_audio=False) == [
        "ffmpeg", "-y", "-i", "raw.mp4", "-vf", "ass='sub.ass'", "-map", "0:v:0", "-map", "0:a?",
        "-c:v", "libx264", "-preset", "fast", "-crf", "20", "-pix_fmt", "yuv420p", "-c:a", "copy",
        "-movflags", "+faststart", str(Path("out") / "clip_final_16x9.mp4"),
    ]
    assert _render_command(cut_ranges=[], aspect="9:16", mask_key="IIDX") == _render_command(
        aspect="9:16", mask_key="IIDX",
    )


@pytest.mark.parametrize(("aspect", "mask_key"), [("16:9", "なし"), ("9:16", "IIDX")])
def test_render_middle_cut_filters_only_interior_audio_edges(aspect, mask_key):
    cmd = _render_command(
        cut_ranges=[TimeRange(1000, 2500)], duration_ms=4000, aspect=aspect, mask_key=mask_key,
    )
    filters = cmd[cmd.index("-filter_complex") + 1]
    assert filters.split(";")[:5] == [
        "[0:v]trim=start=0.000:end=1.000,setpts=PTS-STARTPTS[v_seg_0]",
        "[0:a]atrim=start=0.000:end=1.000,asetpts=PTS-STARTPTS,afade=t=out:st=0.985:d=0.015[a_seg_0]",
        "[0:v]trim=start=2.500:end=4.000,setpts=PTS-STARTPTS[v_seg_1]",
        "[0:a]atrim=start=2.500:end=4.000,asetpts=PTS-STARTPTS,afade=t=in:st=0:d=0.015[a_seg_1]",
        "[v_seg_0][a_seg_0][v_seg_1][a_seg_1]concat=n=2:v=1:a=1[v_cut][a_cut]",
    ]
    assert cmd[cmd.index("-map"):][:4] == ["-map", "[v_out]", "-map", "[a_cut]"]
    assert cmd[cmd.index("-c:a"):][:4] == ["-c:a", "aac", "-b:a", "192k"]
    if mask_key == "IIDX":
        assert ";[v_cut]split[base][blur_src];" in filters
        assert "[v_masked]split=2[bg_src][full_src]" in filters
        assert "[v_vertical]ass='sub.ass'[v_out]" in filters
    else:
        assert filters.endswith(";[v_cut]ass='sub.ass'[v_out]")


def test_render_leading_cut_uses_single_open_ended_keep():
    cmd = _render_command(cut_ranges=[TimeRange(0, 500)])
    assert cmd[cmd.index("-filter_complex") + 1].split(";") == [
        "[0:v]trim=start=0.500,setpts=PTS-STARTPTS[v_seg_0]",
        "[0:a]atrim=start=0.500,asetpts=PTS-STARTPTS[a_seg_0]",
        "[v_seg_0]ass='sub.ass'[v_out]",
    ]
    assert cmd[cmd.index("-map"):][:4] == ["-map", "[v_out]", "-map", "[a_seg_0]"]


def test_render_cut_without_audio():
    cmd = _render_command(cut_ranges=[TimeRange(1000, 2500)], has_audio=False)
    filters = cmd[cmd.index("-filter_complex") + 1]
    assert "[v_seg_0][v_seg_1]concat=n=2:v=1:a=0[v_cut]" in filters
    assert "atrim" not in filters
    assert cmd.count("-map") == 1
    assert "-c:a" not in cmd


def test_render_cut_caps_fades_for_short_keeps():
    cmd = _render_command(cut_ranges=[TimeRange(1, 1000), TimeRange(1003, 2000)], audio_fade_sec=0.015)
    filters = cmd[cmd.index("-filter_complex") + 1]
    assert "afade=t=out:st=0.0005:d=0.0005[a_seg_0]" in filters
    assert "afade=t=in:st=0:d=0.0015,afade=t=out:st=0.0015:d=0.0015[a_seg_1]" in filters


@pytest.mark.skipif(not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="FFmpeg tools not on PATH")
def test_shorts_switches_at_cut_adjusted_frame_boundaries(tmp_path):
    raw = tmp_path / "raw.mp4"
    srt = tmp_path / "sub.srt"
    srt.write_text("", encoding="utf-8")
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=c=0xD0D0D0:s=640x360:r=10:d=4",
         "-c:v", "libx264", str(raw)],
        capture_output=True, check=True,
    )
    _, output, command = render_clip(
        clip_id="clip", raw_path=raw, srt_path=srt, out_dir=tmp_path, aspect="9:16", mask_key="IIDX",
        cuts="0.8-2.3", split_ranges="0.5-1.5,2-3.2", config=load_render_config(),
        video_codec="libx264", preset="ultrafast",
    )
    assert probe_media_info(output, video_duration=True) == (2500, False)
    graph = command[command.index("-filter_complex") + 1]
    assert "overlay=(W-w)/2:400+(760-h)/2" in graph
    assert "drawbox=x=0:y=1160:w=1080:h=4" in graph
    assert "overlay=(W-w)/2:1164+(452-h)/2" in graph
    frame_data = subprocess.check_output(
        ["ffmpeg", "-v", "error", "-i", str(output), "-vf", "crop=2:2:540:1160",
         "-pix_fmt", "gray", "-f", "rawvideo", "-"],
    )
    pixels = frame_data[::4]
    assert len(pixels) == 25
    # The divider appears at 0.5 s and disappears at 1.7 s after the cut.
    assert all(value > 170 for value in pixels[:5] + pixels[17:])
    assert all(value < 50 for value in pixels[5:17])


@pytest.mark.skipif(not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="FFmpeg tools not on PATH")
def test_render_clip_cut_smoke(tmp_path):
    raw = tmp_path / "raw.mp4"
    srt = tmp_path / "sub.srt"
    srt.write_text("1\n00:00:03,000 --> 00:00:03,800\nHello\n", encoding="utf-8")
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=320x180:rate=30:duration=4",
            "-f", "lavfi", "-i", "sine=frequency=440:duration=4", "-c:v", "libx264", "-c:a", "aac", str(raw),
        ],
        check=True, capture_output=True,
    )
    _, output, _ = render_clip(
        clip_id="clip", raw_path=raw, srt_path=srt, out_dir=tmp_path / "out", cuts="1.0-2.5",
        config=default_render_config(), video_codec="libx264",
    )
    duration_ms, has_audio = probe_media_info(output)
    assert duration_ms is not None and 2300 <= duration_ms <= 2700
    assert has_audio
