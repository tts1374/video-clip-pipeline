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
    ("16:9", (1920, 1080), ("60", "60", "54"), (106, 143, 90, 122)),
    ("9:16", (1080, 1920), ("150", "150", "430"), (76, 103, 65, 87)),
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


def test_ass_overlay_layers_and_switch():
    config = load_render_config()
    srt = "1\n00:00:00,000 --> 00:00:07,000\nえっ！？ 本当に繋がった"
    intro = "初見プレイでまさかのフルコンボ！？\nラストの発狂地帯で奇跡が起きる"
    title = "初見フルコンボ挑戦！"
    ass = srt_to_ass(srt, config=config, intro_text=intro, title_text=title, edited_duration_ms=7000)
    events = [line.split(",", 9) for line in ass.splitlines() if line.startswith("Dialogue: ")]
    assert [event[0] for event in events] == [f"Dialogue: {n}" for n in (0, 1, 1, 2, 1, 1, 2)]
    assert events[0][3] == "Default"
    assert all(event[1:4] == ["0:00:00.30", "0:00:04.30", "IntroTelop"] for event in events[1:4])
    assert all(event[1:4] == ["0:00:04.30", "0:00:07.00", "PersistentTitle"] for event in events[4:])
    assert all(r"\fad(150,250)" in event[-1] for event in events[1:4])
    assert all(r"\fad(250,0)" in event[-1] for event in events[4:])
    for box, bar in ((events[1][-1], events[2][-1]), (events[4][-1], events[5][-1])):
        assert r"\an7\pos(0,0)\p1" in box and " b " in box
        assert r"\1c&H24120B&" in box and r"\3c&HF8BD38&" in box
        assert r"\1c&HEED322&" in bar
    assert r"\q2\an5\pos(" in events[3][-1]
    assert events[3][-1].endswith(intro.replace("\n", r"\N"))
    assert events[6][-1].endswith(title)
    for name, size in (("IntroTelop", 76), ("PersistentTitle", 56)):
        assert f"Style: {name},Rounded Mplus 1c ExtraBold,{size},&H00FFFFFF," in ass


@pytest.mark.parametrize(("split_intro", "y"), [(False, 688), (True, 424)])
def test_shorts_title_is_unboxed_and_concurrent_with_intro(split_intro, y):
    ass = srt_to_ass(
        "", config=load_render_config(), aspect="9:16", edited_duration_ms=4321,
        intro_text="あらすじ", title_text="長いタイトルは\n折り返す", split_intro=split_intro,
    )
    events = [line for line in ass.splitlines() if line.startswith("Dialogue: ")]
    assert len(events) == 4 and all(",IntroTelop," in event for event in events[:3])
    assert r"\p1\fad(150,250)" in events[0]
    assert float(events[0].split("}m ", 1)[1].split()[1]) == y
    title = events[-1]
    assert title.startswith("Dialogue: 2,0:00:00.00,0:00:04.33,PersistentTitle,")
    assert r"\pos(540,340)\fs57" in title and title.endswith(r"長いタイトルは\N折り返す")
    assert r"\p1" not in title and r"\fad" not in title


@pytest.mark.parametrize(("title", "size_tag"), [
    ("両手で挑むダブル譜面", ""),
    ("左右の皿と鍵盤を同時にさばくダブル譜面", r"\fs65"),
])
def test_shorts_title_fits_width_without_wrapping(title, size_tag):
    ass = srt_to_ass("", config=load_render_config(), aspect="9:16", title_text=title, edited_duration_ms=1000)
    assert "Style: PersistentTitle,Rounded Mplus 1c ExtraBold,112," in ass
    dialogue = next(line for line in ass.splitlines() if line.startswith("Dialogue: "))
    assert dialogue.endswith(rf"{{\q2\an5\pos(540,340){size_tag}}}{title}")


@pytest.mark.parametrize(("text", "line_count"), [("一行のあらすじ", 1), ("初" * 27, 2), ("m" * 30, 2), ("見" * 60, 3)])
def test_ass_overlay_wraps_growing_box_in_shorts(text, line_count):
    ass = srt_to_ass("", config=load_render_config(), aspect="9:16", intro_text=text, edited_duration_ms=3300)
    _, box, bar, body = ass.split("Dialogue: ")
    assert body.count(r"\N") == line_count - 1
    coordinates = box.split("}m ", 1)[1].split()
    assert float(coordinates[1]) == 688
    assert float(coordinates[3]) - float(coordinates[0]) + 32 <= 840
    points = [float(value) for value in coordinates if value not in {"b", "l"}]
    assert max(points[1::2]) == 688 + 28 + (line_count - 1) * 48 + 34
    assert r"\1c&HEED322&" in bar


def test_ass_overlay_preserves_literal_special_characters_and_accent_override(tmp_path):
    yaml_path = tmp_path / "mask_presets.yaml"
    yaml_path.write_text(
        'subtitles:\n  overlays:\n    intro_telop:\n      accent_mode: none\n      y_nudge: 7\n'
        '  aspects:\n    "16:9":\n      intro_telop:\n        x: 900\n        y: 100\n',
        encoding="utf-8",
    )
    ass = srt_to_ass(
        "", config=load_render_config(yaml_path), intro_text=r"\N {\pos(1,1)}" + "\n二行目",
        edited_duration_ms=4000,
    )
    assert ass.count("Dialogue: 1,") == 1
    assert r"\q2\an5\pos(900,195.6)" in ass
    assert ass.endswith("\\\u2060N \\{\\\u2060pos(1,1)\\}\\N二行目\n")


@pytest.mark.parametrize(("intro", "title", "duration", "expected"), [
    ("   ", "\t", 9000, []),
    ("", "タイトル", 400, [("PersistentTitle", "0:00:00.00", "0:00:00.40", "")]),
    ("冒頭", "タイトル", 600, [("IntroTelop", "0:00:00.30", "0:00:00.60", r"\fad(100,100)")]),
    ("冒頭", "タイトル", 4300, [("IntroTelop", "0:00:00.30", "0:00:04.30", r"\fad(150,250)")]),
    ("冒頭", "タイトル", 300, []),
])
def test_ass_overlay_short_video_title_only_and_empty(intro, title, duration, expected):
    ass = srt_to_ass(
        "", config=default_render_config(), intro_text=intro, title_text=title, edited_duration_ms=duration,
    )
    events = [line.split(",", 9) for line in ass.splitlines() if line.startswith("Dialogue: 2,")]
    assert [(event[3], *event[1:3]) for event in events] == [item[:3] for item in expected]
    for event, (_, _, _, fade) in zip(events, expected):
        assert fade in event[-1] if fade else r"\fad(" not in event[-1]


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
