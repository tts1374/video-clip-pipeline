import shutil
import subprocess
from dataclasses import replace

import pytest

from clip_pipeline.ass import (
    SrtCue,
    convert_srt_file_to_ass,
    extract_style_tag,
    normalize_subtitle_text,
    parse_srt,
    srt_to_ass,
)
from clip_pipeline.presets import default_render_config, load_render_config
from clip_pipeline.render import build_render_command


def test_parse_srt_bom_crlf_multiline_and_empty_cues():
    srt = (
        "\ufeff1\r\n00:00:00,100 --> 00:00:02.000\r\n1 行目\r\n2 行目\r\n \r\n\r\n"
        "2\r\n00:00:02.000 --> 00:00:03,500\r\n\r\n"
        "3\r\n01:02:03,456 --> 01:02:04,567 X1:100 X2:200\r\n終わり"
    )
    assert parse_srt(srt) == [
        SrtCue(100, 2000, "1 行目\n2 行目"),
        SrtCue(2000, 3500, ""),
        SrtCue(3723456, 3724567, "終わり"),
    ]
    assert parse_srt("\ufeff\n") == []
    assert parse_srt("00:00:00.000 --> 00:00:01.000\nfirst\n\nthird") == [
        SrtCue(0, 1000, "first\n\nthird"),
    ]


@pytest.mark.parametrize(
    ("original", "style", "cleaned"),
    [
        ("[叫び]  叫ぶ", "shout", "叫ぶ"),
        ("[小声]\nささやく", "whisper", "ささやく"),
        ("[強調]目立つ", "highlight", "目立つ"),
        ("[SHOUT] [小声]そのまま", "shout", "[小声]そのまま"),
        ("[Whisper]\t静か", "whisper", "静か"),
        ("[highlight] here", "highlight", "here"),
        ("[BGM] [叫び]曲名", "default", "[BGM] [叫び]曲名"),
        ("[笑]", "default", "[笑]"),
        ("通常 [叫び]", "default", "通常 [叫び]"),
        ("通常", "default", "通常"),
    ],
)
def test_extract_style_tag(original, style, cleaned):
    assert extract_style_tag(original, load_render_config()) == (style, cleaned)


def test_normalize_punctuation_per_line():
    assert normalize_subtitle_text(
        "前。  中、後。、 \n、次、\n   、、。  \n！ ？ ! ? … ー。\n最後"
    ) == "前 中 後\n次\n！ ？ ! ? … ー\n最後"


@pytest.mark.parametrize(("configured", "override", "normalize"), [
    (True, None, True),
    (True, False, False),
    (False, None, False),
    (False, True, True),
])
def test_normalization_setting_and_override(configured, override, normalize):
    config = replace(default_render_config(), normalize_punctuation=configured)
    srt = "1\n00:00:00,000 --> 00:00:01,000\n[叫び] 前、  後。\n終わり！"
    ass = srt_to_ass(srt, config=config, normalize_punctuation=override)
    expected = r"前 後\N終わり！" if normalize else r"前、  後。\N終わり！"
    assert f",Shout,,0,0,0,,{expected}\n" in ass


@pytest.mark.parametrize(("aspect", "res", "margins", "sizes"), [
    ("16:9", (1920, 1080), ("60", "60", "54"), (74, 100, 63, 85)),
    ("9:16", (1080, 1920), ("48", "48", "260"), (62, 84, 53, 71)),
])
def test_ass_styles_and_script_info(aspect, res, margins, sizes):
    ass = srt_to_ass("", config=load_render_config(), aspect=aspect)
    assert ass.startswith(
        "[Script Info]\nScriptType: v4.00+\n"
        f"PlayResX: {res[0]}\nPlayResY: {res[1]}\nWrapStyle: 0\nScaledBorderAndShadow: yes\n"
    )
    assert "[V4+ Styles]\nFormat: Name, Fontname, Fontsize," in ass
    assert "[Events]\nFormat: Layer, Start, End, Style," in ass
    lines = [line.removeprefix("Style: ").split(",") for line in ass.splitlines() if line.startswith("Style: ")]
    expected = [
        ("Default", "Rounded Mplus 1c ExtraBold", "&H00FFFFFF", "&H00000000", "0", "6", "2"),
        ("Shout", "Dela Gothic One", "&H00FFFFFF", "&H001818D8", "0", "9", "3"),
        ("Whisper", "Shippori Mincho", "&H00FFF4E0", "&H0048200D", "-1", "6", "2"),
        ("Highlight", "RocknRoll One", "&H0000E5FF", "&H00000000", "0", "6", "2"),
    ]
    assert len(lines) == len(expected)
    for fields, (name, font, primary, outline_colour, bold, outline, shadow), size in zip(lines, expected, sizes):
        assert fields[:4] == [name, font, str(size), primary]
        assert fields[5:8] == [outline_colour, "&H80000000", bold]
        assert fields[15:22] == ["1", outline, shadow, "2", *margins]


def test_ass_events_escape_text_format_times_and_skip_empty_cues(tmp_path):
    source = tmp_path / "sub.srt"
    source.write_text(
        "\ufeff1\n01:02:03,456 --> 01:02:04.999\n[強調]\n{強調}、次\n二行目。\n\n"
        "2\n01:02:05,000 --> 01:02:06,000\n[BGM] 音楽\n\n"
        "3\n01:02:06,000 --> 01:02:07,000\n普通\n\n"
        "4\n01:02:07,000 --> 01:02:08,000\n[Whisper]\n\n"
        "5\n01:02:08,000 --> 01:02:09,000\n[叫び] 。、\n",
        encoding="utf-8",
    )
    output = tmp_path / "sub.ass"
    convert_srt_file_to_ass(source, output, config=default_render_config())

    events = [line for line in output.read_text(encoding="utf-8").splitlines() if line.startswith("Dialogue: ")]
    assert events == [
        r"Dialogue: 0,1:02:03.46,1:02:05.00,Highlight,,0,0,0,,\{強調\} 次\N二行目",
        "Dialogue: 0,1:02:05.00,1:02:06.00,Default,,0,0,0,,[BGM] 音楽",
        "Dialogue: 0,1:02:06.00,1:02:07.00,Default,,0,0,0,,普通",
    ]


@pytest.mark.parametrize("enable_se", [True, False])
def test_ass_strips_se_tags_and_omits_se_only_cues(enable_se):
    srt = (
        "1\n00:00:00,100 --> 00:00:00,900\n[se:ポップ] [強調]\nテキスト。\n\n"
        "2\n00:00:01,100 --> 00:00:01,300\n[SE：whoosh]\n\n"
        "3\n00:00:02,100 --> 00:00:02,900\n[小声][se:シュッ] [BGM] 音楽\n"
    )
    ass = srt_to_ass(srt, config=default_render_config(), enable_se=enable_se)
    lines = [line for line in ass.splitlines() if line.startswith("Dialogue:")]
    assert len(lines) == 2
    assert lines[0].endswith(",Highlight,,0,0,0,,テキスト")
    assert lines[1].endswith(",Whisper,,0,0,0,,[BGM] 音楽")


def test_ffmpeg_renders_all_styles_with_bundled_fonts(tmp_path):
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        pytest.skip("FFmpeg is not installed")
    filters = subprocess.run([ffmpeg, "-hide_banner", "-filters"], check=True, capture_output=True)
    if b" ass " not in filters.stdout:
        pytest.skip("FFmpeg was built without the ass filter")

    config = load_render_config()
    fonts_dir = shutil.copytree(config.resolved_fonts_dir(), tmp_path / "fonts [bundle]'s")
    ass_path = tmp_path / "sub [clip]'s.ass"
    srt = "\n\n".join(
        f"{index}\n00:00:00,000 --> 00:00:01,000\n{tag}日本語 Subtitle"
        for index, tag in enumerate(("", "[叫び]", "[小声]", "[強調]"), start=1)
    )
    ass_path.write_text(srt_to_ass(srt, config=config), encoding="utf-8")
    _, render = build_render_command(
        clip_id="sample", raw_path="unused.mp4", srt_path=ass_path, out_dir=tmp_path, fonts_dir=fonts_dir,
    )
    result = subprocess.run(
        [
            ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "verbose", "-f", "lavfi",
            "-i", "color=s=320x180:r=1:d=1", "-vf", render[render.index("-vf") + 1],
            "-frames:v", "1", "-f", "null", "-",
        ],
        check=False, capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    assert result.returncode == 0, result.stderr
    selections = [line for line in result.stderr.splitlines() if "fontselect:" in line]
    assert all("arial" not in line.lower() for line in selections), selections
    for font in ("RoundedMplus1c-ExtraBold", "DelaGothicOne-Regular", "ShipporiMincho-Bold", "RocknRollOne-Regular"):
        assert any(font in line for line in selections), selections
