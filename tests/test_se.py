import math
import shutil
import struct
import subprocess
import wave
from array import array
from dataclasses import replace
from pathlib import Path

import pytest

from clip_pipeline.ass import srt_to_ass
from clip_pipeline.cuts import TimeRange, parse_cut_ranges
from clip_pipeline.presets import (
    SoundEffectPreset,
    default_render_config,
    load_render_config,
)
from clip_pipeline.render_cli import main as render_main
from clip_pipeline.render_cli import probe_media_info, render_clip
from clip_pipeline.se import (
    SoundEffectCue,
    extract_cue_tags,
    extract_se_cues,
    resolve_se_events,
    resolve_se_file,
)
from clip_pipeline.srt import format_srt_time


def _srt(*cues):
    return "\n".join(
        f"{index}\n{format_srt_time(start)} --> {format_srt_time(end)}\n{text}\n"
        for index, (start, end, text) in enumerate(cues, start=1)
    )


@pytest.mark.parametrize(("text", "style", "subtitle", "keys"), [
    ("[強調][se:ポップ] テキスト", "highlight", "テキスト", ("pop",)),
    ("[se:ポップ][強調] テキスト", "highlight", "テキスト", ("pop",)),
    ("[強調] [se:ポップ]\nテキスト", "highlight", "テキスト", ("pop",)),
    ("[Se： PoP ] [SHOUT]\n[se:シュッ] [BGM] 曲", "shout", "[BGM] 曲", ("pop", "whoosh")),
    ("[SE:POP]", "default", "", ("pop",)),
    ("[se:whoosh] [笑]", "default", "[笑]", ("whoosh",)),
    ("[BGM] 音楽", "default", "[BGM] 音楽", ()),
    ("文中の [se:ポップ]", "default", "文中の [se:ポップ]", ()),
    ("[強調][叫び] 台詞", "highlight", "[叫び] 台詞", ()),
])
def test_cue_tags(text, style, subtitle, keys):
    assert extract_cue_tags(text, default_render_config()) == (style, subtitle, keys)


@pytest.mark.parametrize(("tag", "message"), [
    ("[se:]", "名前が空"), ("[SE： ]", "名前が空"), ("[se:unknown]", "未定義"),
])
def test_invalid_se_tag_fails_even_in_a_cut(tag, message):
    with pytest.raises(ValueError, match=message):
        extract_se_cues(_srt((1, 1.2, tag)), default_render_config(), cut_ranges=[TimeRange(0, 2000)])


@pytest.mark.parametrize("config_parent", ["config", "."])
def test_se_config_overrides_supported_presets(tmp_path, config_parent):
    config = tmp_path / config_parent / "presets.yaml"
    config.parent.mkdir(exist_ok=True)
    config.write_text(
        "sound_effects:\n"
        "  se_dir: sounds\n"
        "  auto_cut_whoosh: false\n"
        "  presets:\n"
        "    pop:\n"
        "      file: impact.wav\n"
        "    whoosh: null\n"
        "    legacy: {file: legacy.ogg}\n",
        encoding="utf-8",
    )
    loaded = load_render_config(config)
    assert loaded.resolved_se_dir() == tmp_path / "sounds"
    assert loaded.auto_cut_whoosh is False
    assert set(loaded.sound_effects) == {"pop", "whoosh"}
    assert loaded.sound_effects["pop"] == SoundEffectPreset("pop", ("ポップ", "pop"), "impact.wav", -4.0)
    assert loaded.sound_effects["whoosh"] == default_render_config().sound_effects["whoosh"]


def test_se_file_precedence_and_exact_name(tmp_path):
    mp3 = tmp_path / "pop.mp3"
    mp3.touch()
    wav = tmp_path / "pop.wav"
    wav.mkdir()
    preset = SoundEffectPreset("pop", (), "pop")
    assert resolve_se_file(preset, tmp_path) == mp3
    wav.rmdir()
    wav.touch()
    assert resolve_se_file(preset, tmp_path) == wav
    assert resolve_se_file(SoundEffectPreset("pop", (), "pop.mp3"), tmp_path) == mp3


@pytest.mark.parametrize("name", ["", ".", "..", "../pop", r"..\pop.wav", "/pop.wav", r"C:\pop.wav", "C:pop.wav", "a/b.wav"])
def test_se_file_rejects_paths(name, tmp_path):
    with pytest.raises(ValueError, match="ファイル名"):
        resolve_se_file(SoundEffectPreset("pop", (), name), tmp_path)


def test_se_file_rejects_non_audio_extension(tmp_path):
    (tmp_path / "data.json").touch()
    with pytest.raises(ValueError, match="拡張子"):
        resolve_se_file(SoundEffectPreset("pop", (), "data.json"), tmp_path)


@pytest.mark.parametrize(("name", "expected"), [
    ("pop.wav", "sounds/pop.wav"),
    ("pop", "sounds/pop [.wav/.mp3/.m4a/.ogg/.flac]"),
])
def test_missing_se_file_uses_directory_basename(tmp_path, name, expected):
    with pytest.raises(FileNotFoundError) as error:
        resolve_se_file(SoundEffectPreset("pop", (), name), tmp_path / "sounds")
    assert str(error.value) == f"効果音 pop のファイルが見つかりません ({expected})"


def test_se_file_rejects_symlink_and_reports_missing_preset(tmp_path):
    target = tmp_path / "other.wav"
    target.touch()
    link = tmp_path / "pop.wav"
    try:
        link.symlink_to(target)
    except OSError as exc:
        pytest.skip(f"Cannot create a symlink: {exc}")
    with pytest.raises(FileNotFoundError, match=r"効果音 pop .*pop\.wav"):
        resolve_se_file(SoundEffectPreset("pop", (), "pop.wav"), tmp_path)


def test_se_cut_synchronization(tmp_path):
    config = default_render_config()
    cuts = [TimeRange(1000, 1500), TimeRange(1400, 2000)]
    srt = _srt(
        (0.9, 1.5, "[強調][se:pop] 残る"),       # 100 ms survives
        (0.96, 1.5, "[se:pop] 短すぎる"),       # 40 ms is dropped
        (1.0, 1.1, "[se:whoosh]"),              # start boundary is inside the cut
        (1.4, 2.5, "[se:pop] 終わりが残る"),   # surviving text shifts to the cut boundary
        (1.9, 2.5, "[se:pop]"),                 # standalone cue starts inside the cut
        (2.0, 2.04, "[se:whoosh][se:pop]"),     # standalone cues have no duration threshold
        (2.125, 2.13, "[se:whoosh]"),
        (4.0, 4.2, "[se:pop] 範囲外"),
    )
    cues = extract_se_cues(srt, config, cut_ranges=cuts)
    assert cues == [
        SoundEffectCue(900, "pop"), SoundEffectCue(1000, "pop"), SoundEffectCue(1000, "whoosh"),
        SoundEffectCue(1000, "pop"), SoundEffectCue(1125, "whoosh"), SoundEffectCue(3000, "pop"),
    ]
    for key in ("pop", "whoosh"):
        (tmp_path / f"{key}.wav").touch()
    events = resolve_se_events(cues, config, tmp_path, cut_ranges=cuts, duration_ms=4000)
    assert [(event.time_ms, event.preset_key) for event in events] == [
        (cue.time_ms, cue.preset_key) for cue in cues[:-1]
    ]
    assert events[0].volume_db == -4.0


@pytest.mark.parametrize(("cuts", "join_times"), [
    ("", []),
    ("0-1", []),
    ("3-4.5", []),
    ("0-0.5, 1-1.5, 1.4-2, 2.5-3, 3.5-4.5", [500, 1000]),
])
def test_cut_whoosh_uses_only_joins_between_retained_segments(tmp_path, cuts, join_times):
    (tmp_path / "whoosh.wav").touch()
    events = resolve_se_events(
        [], replace(default_render_config(), auto_cut_whoosh=True), tmp_path,
        cut_ranges=parse_cut_ranges(cuts), duration_ms=4000,
    )
    assert [event.time_ms for event in events] == join_times
    assert all(event.preset_key == "whoosh" and event.volume_db == -10.0 for event in events)


@pytest.mark.parametrize(("manual_time", "expected"), [(899, [899, 1000]), (900, [900]), (1101, [1101, 1000])])
def test_cut_whoosh_prefers_manual_events_within_100_ms(tmp_path, manual_time, expected):
    (tmp_path / "whoosh.wav").touch()
    events = resolve_se_events(
        [SoundEffectCue(manual_time, "whoosh")], replace(default_render_config(), auto_cut_whoosh=True), tmp_path,
        cut_ranges=[TimeRange(1000, 2000)], duration_ms=4000,
    )
    assert [event.time_ms for event in events] == expected


@pytest.mark.parametrize(("intro_text", "auto_pop", "duration_ms", "expected"), [
    ("冒頭", True, 2000, [(300, "pop")]),
    ("冒頭", True, 1300, []),
    ("冒頭", False, 2000, []),
    ("  \n ", True, 2000, []),
])
def test_intro_pop_uses_edited_timeline_and_whoosh_is_off_by_default(tmp_path, intro_text, auto_pop, duration_ms, expected):
    for key in ("pop", "whoosh"):
        (tmp_path / f"{key}.wav").touch()
    config = replace(default_render_config(), auto_intro_pop=auto_pop)
    events = resolve_se_events(
        [], config, tmp_path, cut_ranges=parse_cut_ranges("0.1-1.1"), duration_ms=duration_ms,
        intro_text=intro_text,
    )
    assert [(event.time_ms, event.preset_key) for event in events] == expected


def _ffmpeg(*args):
    return subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", *args], check=True, capture_output=True,
    ).stdout


def _write_tone(path: Path, duration: float):
    rate = 24000
    with wave.open(str(path), "wb") as audio:
        audio.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        audio.writeframes(b"".join(
            struct.pack("<h", round(20000 * math.sin(2 * math.pi * 880 * index / rate)))
            for index in range(round(rate * duration))
        ))


@pytest.mark.skipif(not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="FFmpeg tools not on PATH")
@pytest.mark.parametrize(("cuts", "auto", "enable_se", "manual", "has_asset", "expected_ms"), [
    ("1-2", True, True, False, True, 1000),
    ("1-2", True, True, True, True, 1100),
    ("1-2", False, True, True, True, 1100),
    ("1-2", False, True, False, True, None),
    ("1-2", True, False, True, True, None),
    ("1-2", True, True, False, False, None),
    ("0-0.5, 2.5-3", True, True, False, True, None),
], ids=["automatic", "manual-near-join", "manual-only", "auto-off", "no-se", "missing-whoosh", "edge-trims"])
def test_render_cut_whoosh(tmp_path, caplog, cuts, auto, enable_se, manual, has_asset, expected_ms):
    raw = tmp_path / "raw.mp4"
    _ffmpeg(
        "-f", "lavfi", "-i", "color=c=black:s=320x180:r=30:d=3",
        "-f", "lavfi", "-i", "anullsrc=r=48000:cl=mono", "-shortest",
        "-c:v", "libx264", "-c:a", "aac", str(raw),
    )
    assets = tmp_path / "se"
    assets.mkdir()
    if has_asset:
        _write_tone(assets / "whoosh.wav", 0.08)
    srt = tmp_path / "sub.srt"
    srt.write_text(_srt((2.1, 2.6, "[se:シュッ] After" if manual else "After")), encoding="utf-8")

    _, output, command = render_clip(
        clip_id="clip", raw_path=raw, srt_path=srt, out_dir=tmp_path / "out", cuts=cuts,
        config=replace(default_render_config(), auto_cut_whoosh=auto), video_codec="libx264",
        se_dir=assets, enable_se=enable_se,
    )
    duration_ms, has_audio = probe_media_info(output)
    assert duration_ms == pytest.approx(2000, abs=70)
    assert has_audio
    graph = command[command.index("-filter_complex") + 1]
    assert graph.count("adelay=") == (0 if expected_ms is None else 1)
    samples = array("h", _ffmpeg("-i", str(output), "-map", "0:a:0", "-ac", "1", "-ar", "48000", "-f", "s16le", "-"))
    if expected_ms is None:
        assert max(map(abs, samples)) < 150
    else:
        assert f"volume=-10dB,adelay={expected_ms}:all=1" in graph
        assert max(map(abs, samples[(expected_ms + 10) * 48:(expected_ms + 60) * 48])) > 800
        assert max(map(abs, samples[:(expected_ms - 20) * 48])) < 150
    assert ("自動効果音をスキップ" in caplog.text) is (not has_asset)


@pytest.mark.skipif(not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="FFmpeg tools not on PATH")
@pytest.mark.parametrize("base_audio", [True, False], ids=["with-base-audio", "silent-input"])
def test_render_with_cuts_subtitles_and_se_smoke(tmp_path, base_audio):
    raw = tmp_path / "raw.mp4"
    srt = tmp_path / "sub.srt"
    assets = tmp_path / "sound effects"
    assets.mkdir()
    # The second effect overhangs the source clip when there is no base audio.
    _write_tone(assets / "pop.wav", 1.2)
    srt.write_text(_srt(
        (0.1, 0.7, "Before"),
        (1.25, 1.4, "[se:whoosh]"),  # Cut; the manual tag is ignored.
        (2.5, 3.0, "[強調][SE：pop] After"),
        (3.75, 3.9, "[se:pop]"),
    ), encoding="utf-8")
    audio_input = ("-f", "lavfi", "-i", "anullsrc=r=44100:cl=mono", "-c:a", "aac", "-shortest") if base_audio else ()
    _ffmpeg("-f", "lavfi", "-i", "color=c=black:s=320x180:r=30:d=4", *audio_input, "-c:v", "libx264", str(raw))

    _, output, command = render_clip(
        clip_id="clip", raw_path=raw, srt_path=srt, out_dir=tmp_path / "out",
        cuts="1-2", config=default_render_config(), video_codec="libx264", se_dir=assets,
    )
    duration_ms, has_audio = probe_media_info(output)
    assert duration_ms == pytest.approx(3000, abs=70)
    assert has_audio
    assert command.count(str(assets / "pop.wav")) == 1
    graph = command[command.index("-filter_complex") + 1]
    assert graph.count("volume=-4dB,") == 2
    samples = array("h", _ffmpeg("-i", str(output), "-map", "0:a:0", "-ac", "1", "-ar", "48000", "-f", "s16le", "-"))

    def rms(start, end):
        window = samples[round(start * 48000):round(end * 48000)]
        return math.sqrt(sum(value ** 2 for value in window) / len(window))

    assert rms(1.38, 1.49) < 150
    assert rms(1.51, 1.65) > 800
    assert rms(2.83, 2.95) > 800
    frame = _ffmpeg("-ss", "1.7", "-i", str(output), "-frames:v", "1", "-pix_fmt", "gray", "-f", "rawvideo", "-")
    assert len(frame) == 320 * 180 and max(frame) > 100


@pytest.mark.skipif(not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="FFmpeg tools not on PATH")
@pytest.mark.parametrize(("aspect", "width", "height", "intro_y", "title_y", "subtitle_y", "split_ranges"), [
    ("16:9", 1920, 1080, 88, 28, 925, ""),
    ("9:16", 1080, 1920, 688, 280, 1320, ""),
    ("9:16", 1080, 1920, 424, 280, 1320, "00:00-00:03"),
])
def test_ffmpeg_renders_overlays_subtitles_and_intro_se(
    tmp_path, aspect, width, height, intro_y, title_y, subtitle_y, split_ranges,
):
    raw = tmp_path / "raw.mp4"
    _ffmpeg("-f", "lavfi", "-i", "color=c=black:s=1920x1080:r=10:d=7", "-c:v", "libx264", str(raw))
    srt = tmp_path / "sub.srt"
    caption = "本当に繋がった！\n最後までつないでいく" if aspect == "9:16" else "本当に繋がった！"
    srt.write_text(_srt((0.8, 7, caption)), encoding="utf-8")
    _write_tone(tmp_path / "pop.wav", 0.09)
    config = load_render_config()
    _, output, command = render_clip(
        clip_id="clip", raw_path=raw, srt_path=srt, out_dir=tmp_path / "out", aspect=aspect,
        cuts="0-0.5", split_ranges=split_ranges, mask_key="IIDX" if split_ranges else "なし",
        config=config, video_codec="libx264", preset="ultrafast",
        se_dir=tmp_path, intro_text="初見プレイでまさかのフルコンボ！？\nラストの発狂地帯で奇跡が起きる",
        title_text="初見フルコンボ挑戦！",
    )
    assert "volume=-4dB,adelay=300:all=1" in command[command.index("-filter_complex") + 1]
    assert probe_media_info(output, video_duration=True) == (6500, True)

    def visible_rows(time):
        frame = _ffmpeg("-ss", time, "-i", str(output), "-frames:v", "1", "-pix_fmt", "gray", "-f", "rawvideo", "-")
        assert len(frame) == width * height
        return [y for y in range(height) if max(frame[y * width:(y + 1) * width]) > 95]

    opening = visible_rows("0.0")
    intro, title = visible_rows("1.5"), visible_rows("6")
    if aspect == "9:16":
        assert opening and all(title_y <= y < 400 for y in opening)
        assert [y for y in intro if y < 400] == opening
        assert [y for y in title if y < 400] == opening
        assert [y for y in visible_rows("6.4") if y < 400] == opening
        assert any(intro_y <= y < intro_y + 130 for y in intro)
        assert all(y < 400 or intro_y <= y < intro_y + 130 or subtitle_y <= y < 1500 for y in intro)
        assert all(y < 400 or subtitle_y <= y < 1500 for y in title)
        assert any(1420 <= y < 1500 for y in title)
    else:
        assert opening == []
        for rows, overlay_y, overlay_height in ((intro, intro_y, 180), (title, title_y, 70)):
            assert overlay_y - 2 <= min(rows) < overlay_y + 30
            assert all(y < overlay_y + overlay_height or y >= subtitle_y for y in rows)
    assert all(any(subtitle_y <= y < subtitle_y + 100 for y in rows) for rows in (intro, title))
    samples = array("h", _ffmpeg("-i", str(output), "-ac", "1", "-ar", "48000", "-f", "s16le", "-"))
    assert max(map(abs, samples[:280 * 48])) < 150
    assert max(map(abs, samples[315 * 48:375 * 48])) > 800


@pytest.mark.skipif(not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="FFmpeg tools not on PATH")
def test_cli_no_se_preserves_ass_overlay_on_silent_input(tmp_path):
    raw = tmp_path / "raw.mp4"
    _ffmpeg("-f", "lavfi", "-i", "color=c=black:s=320x180:r=10:d=1", "-c:v", "libx264", str(raw))
    config = load_render_config()
    ass = tmp_path / "sub.ass"
    ass.write_text(
        srt_to_ass(_srt((0, 1, "Before")), config=config),
        encoding="utf-8",
    )
    _write_tone(tmp_path / "pop.wav", 0.09)
    assert render_main([
        "--input", str(raw), "--srt", str(ass), "--intro-text", "冒頭テロップ",
        "--codec", "libx264", "--se-dir", str(tmp_path), "--no-se",
    ]) == 0
    output = tmp_path / "raw_final_16x9.mp4"
    assert probe_media_info(output) == (1000, False)
    frame = _ffmpeg("-ss", "0.6", "-i", str(output), "-frames:v", "1", "-pix_fmt", "gray", "-f", "rawvideo", "-")
    assert max(frame[18 * 320:38 * 320]) > 95
    assert max(frame[150 * 320:]) > 95
