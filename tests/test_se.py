import math
import shutil
import struct
import subprocess
import wave
from array import array
from pathlib import Path

import pytest

from clip_pipeline.cuts import TimeRange
from clip_pipeline.presets import (
    SoundEffectPreset,
    default_render_config,
    load_render_config,
)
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
    ("[強調][se:ドン] テキスト", "highlight", "テキスト", ("don",)),
    ("[se:ドン][強調] テキスト", "highlight", "テキスト", ("don",)),
    ("[強調] [se:ドン]\nテキスト", "highlight", "テキスト", ("don",)),
    ("[Se： PiKoN ] [SHOUT]\n[se:バシッ] [BGM] 曲", "shout", "[BGM] 曲", ("pikon", "tsukkomi")),
    ("[SE:ドン]", "default", "", ("don",)),
    ("[se:ジャン] [笑]", "default", "[笑]", ("jan",)),
    ("[BGM] 音楽", "default", "[BGM] 音楽", ()),
    ("文中の [se:ドン]", "default", "文中の [se:ドン]", ()),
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
def test_se_config_can_extend_and_override_defaults(tmp_path, config_parent):
    config = tmp_path / config_parent / "presets.yaml"
    config.parent.mkdir(exist_ok=True)
    config.write_text(
        "sound_effects:\n"
        "  se_dir: sounds\n"
        "  default_volume_db: -12.5\n"
        "  presets:\n"
        "    don:\n"
        "      file: impact.wav\n"
        "    pikon: null\n"
        "    soft:\n"
        "      file: soft.m4a\n"
        "    custom:\n"
        "      tags: [カスタム]\n"
        "      file: custom.ogg\n"
        "      volume_db: -6\n",
        encoding="utf-8",
    )
    loaded = load_render_config(config)
    assert loaded.resolved_se_dir() == tmp_path / "sounds"
    assert loaded.se_default_volume_db == -12.5
    assert loaded.sound_effects["don"] == SoundEffectPreset("don", ("ドン", "don"), "impact.wav", -8)
    assert loaded.sound_effects["soft"] == SoundEffectPreset("soft", ("soft",), "soft.m4a", -12.5)
    assert loaded.sound_effects["custom"] == SoundEffectPreset("custom", ("カスタム",), "custom.ogg", -6)
    assert loaded.sound_effects["pikon"] == default_render_config().sound_effects["pikon"]
    assert extract_cue_tags("[se:カスタム]", loaded)[2] == ("custom",)


def test_se_file_precedence_and_exact_name(tmp_path):
    mp3 = tmp_path / "don.mp3"
    mp3.touch()
    wav = tmp_path / "don.wav"
    wav.mkdir()
    preset = SoundEffectPreset("don", (), "don")
    assert resolve_se_file(preset, tmp_path) == mp3
    wav.rmdir()
    wav.touch()
    assert resolve_se_file(preset, tmp_path) == wav
    assert resolve_se_file(SoundEffectPreset("don", (), "don.mp3"), tmp_path) == mp3


@pytest.mark.parametrize("name", ["", ".", "..", "../don", r"..\don.wav", "/don.wav", r"C:\don.wav", "C:don.wav", "a/b.wav"])
def test_se_file_rejects_paths(name, tmp_path):
    with pytest.raises(ValueError, match="ファイル名"):
        resolve_se_file(SoundEffectPreset("don", (), name), tmp_path)


def test_se_file_rejects_non_audio_extension(tmp_path):
    (tmp_path / "data.json").touch()
    with pytest.raises(ValueError, match="拡張子"):
        resolve_se_file(SoundEffectPreset("don", (), "data.json"), tmp_path)


@pytest.mark.parametrize(("name", "expected"), [
    ("don.wav", "sounds/don.wav"),
    ("don", "sounds/don [.wav/.mp3/.m4a/.ogg/.flac]"),
])
def test_missing_se_file_uses_directory_basename(tmp_path, name, expected):
    with pytest.raises(FileNotFoundError) as error:
        resolve_se_file(SoundEffectPreset("don", (), name), tmp_path / "sounds")
    assert str(error.value) == f"効果音 don のファイルが見つかりません ({expected})"


def test_se_file_rejects_symlink_and_reports_missing_preset(tmp_path):
    target = tmp_path / "other.wav"
    target.touch()
    link = tmp_path / "don.wav"
    try:
        link.symlink_to(target)
    except OSError as exc:
        pytest.skip(f"Cannot create a symlink: {exc}")
    with pytest.raises(FileNotFoundError, match=r"効果音 don .*don\.wav"):
        resolve_se_file(SoundEffectPreset("don", (), "don.wav"), tmp_path)


def test_se_cut_synchronization(tmp_path):
    config = default_render_config()
    cuts = [TimeRange(1000, 1500), TimeRange(1400, 2000)]
    srt = _srt(
        (0.9, 1.5, "[強調][se:don] 残る"),       # 100 ms survives
        (0.96, 1.5, "[se:pikon] 短すぎる"),     # 40 ms is dropped
        (1.0, 1.1, "[se:chin]"),              # start boundary is inside the cut
        (1.4, 2.5, "[se:don] 終わりが残る"),  # surviving text shifts to the cut boundary
        (1.9, 2.5, "[se:jan]"),               # standalone cue starts inside the cut
        (2.0, 2.04, "[se:jan][se:pikon]"),    # standalone cues have no duration threshold
        (2.125, 2.13, "[se:tsukkomi]"),
        (4.0, 4.2, "[se:chin] 範囲外"),
    )
    cues = extract_se_cues(srt, config, cut_ranges=cuts)
    assert cues == [
        SoundEffectCue(900, "don"), SoundEffectCue(1000, "don"), SoundEffectCue(1000, "jan"),
        SoundEffectCue(1000, "pikon"), SoundEffectCue(1125, "tsukkomi"), SoundEffectCue(3000, "chin"),
    ]
    for key in ("don", "jan", "pikon", "tsukkomi"):
        (tmp_path / f"{key}.wav").touch()
    events = resolve_se_events(cues, config, tmp_path, cut_ranges=cuts, duration_ms=4000)
    assert [(event.time_ms, event.preset_key) for event in events] == [
        (cue.time_ms, cue.preset_key) for cue in cues[:-1]
    ]
    assert events[0].volume_db == -8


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
@pytest.mark.parametrize("base_audio", [True, False], ids=["with-base-audio", "silent-input"])
def test_render_with_cuts_subtitles_and_se_smoke(tmp_path, base_audio):
    raw = tmp_path / "raw.mp4"
    srt = tmp_path / "sub.srt"
    assets = tmp_path / "sound effects"
    assets.mkdir()
    # The second effect overhangs the source clip when there is no base audio.
    _write_tone(assets / "don.wav", 1.2)
    srt.write_text(_srt(
        (0.1, 0.7, "Before"),
        (1.25, 1.4, "[se:chin]"),  # Cut; chin.wav is unnecessary.
        (2.5, 3.0, "[強調][SE：don] After"),
        (3.75, 3.9, "[se:don]"),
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
    assert command.count(str(assets / "don.wav")) == 1
    samples = array("h", _ffmpeg("-i", str(output), "-map", "0:a:0", "-ac", "1", "-ar", "48000", "-f", "s16le", "-"))

    def rms(start, end):
        window = samples[round(start * 48000):round(end * 48000)]
        return math.sqrt(sum(value ** 2 for value in window) / len(window))

    assert rms(1.38, 1.49) < 150
    assert rms(1.51, 1.65) > 1500
    assert rms(2.83, 2.95) > 1500
    frame = _ffmpeg("-ss", "1.7", "-i", str(output), "-frames:v", "1", "-pix_fmt", "gray", "-f", "rawvideo", "-")
    assert len(frame) == 320 * 180 and max(frame) > 100
