"""Unit tests for local GPU CLI modules (runtime, transcribe, render_cli, mask_preview, cli)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from clip_pipeline import cli, render_cli
from clip_pipeline import transcribe as transcribe_mod
from clip_pipeline.mask_preview import parse_rect
from clip_pipeline.presets import default_render_config, load_render_config
from clip_pipeline.render import build_render_command, escape_ffmpeg_filter_path
from clip_pipeline.render_cli import render_clip, select_render_rows
from clip_pipeline.runtime import (
    LocalSettings,
    default_preset_for_codec,
    find_nvidia_dll_directories,
)
from clip_pipeline.schema import QueueRow, Status
from clip_pipeline.transcribe import (
    VAD_SAMPLING_RATE,
    build_initial_prompt,
    extract_segments_from_whisper,
    merge_speech_chunks,
    select_transcribe_rows,
    transcribe_video_to_srt,
)


def _row(row_idx: int, clip_id: str, status: str, **overrides: str) -> QueueRow:
    return QueueRow(
        row_idx=row_idx,
        clip_id=clip_id,
        status=status,
        url=overrides.get("url", "https://youtu.be/test"),
        start=overrides.get("start", "00:00:00"),
        end=overrides.get("end", "00:00:10"),
        aspect=overrides.get("aspect", "16:9"),
        mask=overrides.get("mask", "なし"),
        memo=overrides.get("memo", ""),
        raw_file=overrides.get("raw_file", f"{clip_id}_raw.mp4"),
        srt_file=overrides.get("srt_file", f"{clip_id}.srt"),
        out_file=overrides.get("out_file", ""),
        public_text=overrides.get("public_text", ""),
        updated_at=overrides.get("updated_at", ""),
        error_detail=overrides.get("error_detail", ""),
        cuts=overrides.get("cuts", ""),
        intro_text=overrides.get("intro_text", ""),
        title_text=overrides.get("title_text", ""),
        split_ranges=overrides.get("split_ranges", ""),
    )


def test_default_preset_for_codec() -> None:
    assert default_preset_for_codec("h264_nvenc") == "p4"
    assert default_preset_for_codec("hevc_nvenc") == "p4"
    assert default_preset_for_codec("libx264") == "fast"


def test_build_render_command_nvenc_uses_vbr_cq() -> None:
    cfg = load_render_config()
    out_name, cmd = build_render_command(
        clip_id="clip01",
        raw_path="raw.mp4",
        srt_path="sub.srt",
        out_dir="out",
        aspect="16:9",
        mask_key="なし",
        config=cfg,
        video_codec="h264_nvenc",
        preset="p4",
        crf=19,
    )
    assert out_name == "clip01_final_16x9.mp4"
    assert "-c:v" in cmd and cmd[cmd.index("-c:v") + 1] == "h264_nvenc"
    assert "-rc" in cmd and cmd[cmd.index("-rc") + 1] == "vbr"
    assert "-cq" in cmd and cmd[cmd.index("-cq") + 1] == "19"
    assert "-b:v" in cmd and cmd[cmd.index("-b:v") + 1] == "0"
    assert "-crf" not in cmd


def test_render_config_platform_font_resolution() -> None:
    cfg = load_render_config()
    assert cfg.resolved_font_name("linux") == "Rounded Mplus 1c ExtraBold"
    assert cfg.resolved_font_name("win32") == "Rounded Mplus 1c ExtraBold"
    overridden = cfg.with_font_name("Meiryo")
    assert overridden.resolved_font_name("linux") == "Meiryo"
    assert overridden.resolved_font_name("win32") == "Meiryo"
    assert all(style.font_name == "Meiryo" for style in overridden.styles.values())
    assert overridden.base_subtitle_style.startswith("FontName=Meiryo,")


def test_find_nvidia_dll_directories(tmp_path: Path) -> None:
    cublas_bin = tmp_path / "nvidia" / "cublas" / "bin"
    cudnn_bin = tmp_path / "nvidia" / "cudnn" / "bin"
    cublas_bin.mkdir(parents=True)
    cudnn_bin.mkdir(parents=True)

    found = find_nvidia_dll_directories([tmp_path])
    assert found == [cublas_bin.resolve(), cudnn_bin.resolve()]


def test_local_settings_from_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "\n".join(
            [
                "SPREADSHEET_ID=sheet123",
                "SERVICE_ACCOUNT_JSON=/tmp/sa.json",
                f"PIPELINE_BASE_DIR={tmp_path.as_posix()}/pipe",
                "WHISPER_MODEL=medium",
                "RENDER_VIDEO_CODEC=libx264",
                "RENDER_CRF=22",
            ]
        ),
        encoding="utf-8",
    )
    for key in (
        "SPREADSHEET_ID",
        "SERVICE_ACCOUNT_JSON",
        "PIPELINE_BASE_DIR",
        "WHISPER_MODEL",
        "WHISPER_DEVICE",
        "WHISPER_COMPUTE_TYPE",
        "RENDER_VIDEO_CODEC",
        "RENDER_PRESET",
        "RENDER_CRF",
        "SUBTITLE_FONT_NAME",
    ):
        monkeypatch.delenv(key, raising=False)

    settings = LocalSettings.from_env(env_file=env_file)
    assert settings.spreadsheet_id == "sheet123"
    assert settings.whisper_model == "medium"
    assert settings.render_video_codec == "libx264"
    assert settings.render_preset == "fast"
    assert settings.render_crf == 22
    assert settings.paths.raw_dir == Path(f"{tmp_path.as_posix()}/pipe") / "01_raw"


def test_select_rows_with_filter_and_force() -> None:
    rows = [
        _row(2, "c1", Status.DOWNLOADED),
        _row(3, "c2", Status.ERROR),
        _row(4, "c3", Status.AWAITING_RENDER),
    ]
    assert [r.clip_id for r in select_transcribe_rows(rows)] == ["c1"]
    assert [r.clip_id for r in select_transcribe_rows(rows, clip_ids={"c2"}, force=False)] == []
    assert [r.clip_id for r in select_transcribe_rows(rows, clip_ids={"c2"}, force=True)] == ["c2"]

    assert [r.clip_id for r in select_render_rows(rows)] == ["c3"]
    assert [r.clip_id for r in select_render_rows(rows, clip_ids={"c2"}, force=True)] == ["c2"]


def test_build_initial_prompt() -> None:
    assert build_initial_prompt([]) is None
    assert build_initial_prompt(["  IIDX ", "", "BEMANI"]) == "IIDX、BEMANI"


def test_transcribe_video_to_srt_uses_word_timestamps(tmp_path: Path) -> None:
    video = tmp_path / "sample.mp4"
    video.write_bytes(b"fake")
    out_srt = tmp_path / "out" / "sample.srt"

    @dataclass
    class FakeWord:
        start: float
        end: float

    class FakeModel:
        def __init__(self) -> None:
            self.last_kwargs: dict[str, object] = {}

        def transcribe(self, path: str, **kwargs: object):
            self.last_kwargs = {"path": path, **kwargs}
            segs = [
                SimpleNamespace(start=0.0, end=2.0, text=" 最初の字幕 ", words=[FakeWord(0.25, 1.75)]),
                SimpleNamespace(start=2.0, end=3.0, text="   ", words=[]),
                SimpleNamespace(start=3.0, end=4.5, text="2つ目", words=None),
            ]
            return iter(segs), SimpleNamespace(language="ja")

    fake_model = FakeModel()
    count = transcribe_video_to_srt(
        fake_model,
        video,
        out_srt,
        initial_prompt="IIDX、皆伝",
        vad_filter=False,
    )
    assert count == 2
    assert fake_model.last_kwargs["initial_prompt"] == "IIDX、皆伝"
    assert fake_model.last_kwargs["word_timestamps"] is True
    assert fake_model.last_kwargs["condition_on_previous_text"] is False
    assert fake_model.last_kwargs["vad_filter"] is False
    assert out_srt.read_text(encoding="utf-8") == (
        "1\n00:00:00,250 --> 00:00:01,750\n最初の字幕\n\n"
        "2\n00:00:03,000 --> 00:00:04,500\n2つ目\n"
    )


def test_merge_speech_chunks_preserves_large_gaps_and_caps_duration() -> None:
    sr = VAD_SAMPLING_RATE
    raw = [
        {"start": int(1.0 * sr), "end": int(3.0 * sr)},
        {"start": int(3.5 * sr), "end": int(5.0 * sr)},  # gap 0.5s -> merge
        {"start": int(10.0 * sr), "end": int(12.0 * sr)},  # gap 5.0s -> split
        {"start": int(12.4 * sr), "end": int(22.0 * sr)},  # gap 0.4s, total 12s -> merge (cap 15s)
        {"start": int(22.2 * sr), "end": int(26.0 * sr)},  # gap 0.2s, total 16s > 15s -> split
    ]
    merged = merge_speech_chunks(raw, sampling_rate=sr, max_gap_sec=0.8, max_chunk_sec=15.0)
    assert merged == [
        (int(1.0 * sr), int(5.0 * sr)),
        (int(10.0 * sr), int(22.0 * sr)),
        (int(22.2 * sr), int(26.0 * sr)),
    ]


def test_extract_segments_splits_on_word_gap_and_clamps() -> None:
    @dataclass
    class FakeWord:
        word: str
        start: float
        end: float

    segs = [
        SimpleNamespace(
            start=-0.5,
            end=5.0,
            text="前半 後半",
            words=[
                FakeWord("前半", -0.1, 0.8),
                FakeWord("後半", 2.5, 4.6),
            ],
        )
    ]
    extracted = extract_segments_from_whisper(
        segs,
        time_offset=10.0,
        clamp_start=10.0,
        clamp_end=14.0,
        word_gap_split_sec=1.0,
    )
    assert extracted == [
        (10.0, 10.8, "前半"),
        (12.5, 14.0, "後半"),
    ]


def test_transcribe_video_to_srt_runs_vad_chunks_independently(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    video = tmp_path / "sample.mp4"
    video.write_bytes(b"fake")
    out_srt = tmp_path / "out" / "sample.srt"
    sr = VAD_SAMPLING_RATE
    fake_audio = [0.0] * (140 * sr)
    chunks = [
        (int(106.0 * sr), int(108.0 * sr)),
        (int(134.0 * sr), int(135.5 * sr)),
    ]
    monkeypatch.setattr(transcribe_mod, "_detect_speech_chunks", lambda *args, **kwargs: (fake_audio, chunks))

    @dataclass
    class FakeWord:
        word: str
        start: float
        end: float

    calls: list[tuple[int, dict[str, object]]] = []

    class FakeModel:
        def transcribe(self, audio_slice: list[float], **kwargs: object):
            calls.append((len(audio_slice), kwargs))
            if len(calls) == 1:
                segs = [SimpleNamespace(start=0.0, end=2.0, text="終わってます", words=[FakeWord("終わってます", 0.1, 1.8)])]
            else:
                segs = [SimpleNamespace(start=0.0, end=1.5, text="言うわけねーだろ", words=[FakeWord("言うわけねーだろ", 0.2, 1.6)])]
            return iter(segs), SimpleNamespace(language="ja")

    count = transcribe_video_to_srt(FakeModel(), video, out_srt, initial_prompt="IIDX")
    assert count == 2
    assert [length for length, _ in calls] == [2 * sr, int(1.5 * sr)]
    assert all(kwargs["vad_filter"] is False for _, kwargs in calls)
    assert all(kwargs["condition_on_previous_text"] is False for _, kwargs in calls)
    assert out_srt.read_text(encoding="utf-8") == (
        "1\n00:01:46,100 --> 00:01:47,800\n終わってます\n\n"
        "2\n00:02:14,200 --> 00:02:15,500\n言うわけねーだろ\n"
    )


def test_render_clip_dry_run_and_validation(tmp_path: Path) -> None:
    raw = tmp_path / "clip1_raw.mp4"
    srt = tmp_path / "clip1.srt"
    raw.write_bytes(b"mp4")
    srt.write_text("1\n00:00:00,000 --> 00:00:01,000\nhi\n", encoding="utf-8")
    cfg = load_render_config()

    out_name, final_path, cmd = render_clip(
        clip_id="clip1",
        raw_path=raw,
        srt_path=srt,
        out_dir=tmp_path / "out",
        aspect="9:16",
        mask_key="IIDX",
        config=cfg,
        video_codec="h264_nvenc",
        dry_run=True,
    )
    assert out_name == "clip1_final_9x16.mp4"
    assert final_path == tmp_path / "out" / "clip1_final_9x16.mp4"
    fc = cmd[cmd.index("-filter_complex") + 1]
    assert f"ass='{escape_ffmpeg_filter_path(srt.with_suffix('.ass'))}'" in fc
    assert f"fontsdir='{escape_ffmpeg_filter_path(cfg.resolved_fonts_dir())}'" in fc
    assert not srt.with_suffix(".ass").exists()


def test_cut_dry_run_skips_probe_and_rejects_ass(tmp_path, monkeypatch):
    raw = tmp_path / "example.mp4"
    srt = tmp_path / "example.srt"
    raw.touch()
    srt.touch()

    def unexpected_probe(_):
        pytest.fail("Dry-run called ffprobe")

    monkeypatch.setattr(render_cli, "probe_media_info", unexpected_probe)
    kwargs = {
        "clip_id": "clip",
        "raw_path": raw,
        "out_dir": tmp_path,
        "config": load_render_config(),
        "cuts": "1-2",
        "dry_run": True,
    }
    _, _, command = render_clip(srt_path=srt, **kwargs)
    graph = command[command.index("-filter_complex") + 1]
    assert "trim=start=2.000,setpts=" in graph
    with pytest.raises(ValueError, match=r"カット指定は \.srt 字幕と併用"):
        render_clip(srt_path=srt.with_suffix(".ASS"), **kwargs)


@pytest.mark.parametrize("extension", [".srt", ".ASS"])
def test_render_clip_stages_ass_and_uses_explicit_fonts(tmp_path, monkeypatch, extension):
    raw = tmp_path / "raw.mp4"
    subtitles = tmp_path / f"clip{extension}"
    fonts_dir = tmp_path / "custom fonts"
    fonts_dir.mkdir()
    raw.write_bytes(b"mp4")
    source_text = (
        "1\n00:00:00,000 --> 00:00:01,000\n[叫び] そのまま、句読点。"
        if extension == ".srt" else "[Script Info]\nScriptType: v4.00+\n"
    )
    subtitles.write_text(source_text, encoding="utf-8")

    def ffmpeg(cmd, **kwargs):
        temp_output = Path(cmd[-1])
        temp_ass = temp_output.with_name("sub.ass")
        staged_text = temp_ass.read_text(encoding="utf-8")
        if extension == ".srt":
            assert "PlayResY: 1920" in staged_text
            assert ",Shout,,0,0,0,,そのまま、句読点。" in staged_text
        else:
            assert staged_text == source_text
        assert cmd[cmd.index("-filter_complex") + 1].endswith(
            f"ass='{escape_ffmpeg_filter_path(temp_ass)}':fontsdir='{escape_ffmpeg_filter_path(fonts_dir)}'[v_out]"
        )
        temp_output.write_bytes(b"rendered")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(render_cli.subprocess, "run", ffmpeg)
    name, output, _ = render_clip(
        clip_id="clip", raw_path=raw, srt_path=subtitles, out_dir=tmp_path / "out", aspect="9:16",
        config=load_render_config(), fonts_dir=fonts_dir, normalize_punctuation=False,
    )
    assert output == tmp_path / "out" / name
    assert output.read_bytes() == b"rendered"


def test_render_cli_forwards_font_punctuation_cut_and_overlay_flags(tmp_path, monkeypatch):
    raw = tmp_path / "example.mp4"
    srt = tmp_path / "example.srt"
    fonts = tmp_path / "custom fonts"
    se_dir = tmp_path / "sound effects"
    monkeypatch.setattr(render_cli.LocalSettings, "from_env", lambda **_: SimpleNamespace(
        render_video_codec="libx264", render_preset="fast", render_crf=20, subtitle_font_name=None,
    ))

    def render(**kwargs):
        assert kwargs["raw_path"] == raw
        assert kwargs["srt_path"] == srt
        assert kwargs["fonts_dir"] == fonts
        assert kwargs["se_dir"] == se_dir
        assert kwargs["enable_se"] is False
        assert kwargs["normalize_punctuation"] is False
        assert kwargs["cuts"] == "1-2, 3-4"
        assert kwargs["split_ranges"] == "all"
        assert kwargs["intro_text"] == "一行目\n二行目"
        assert kwargs["title_text"] == "-短いタイトル"
        return "out.mp4", tmp_path / "out.mp4", []

    monkeypatch.setattr(render_cli, "render_clip", render)
    assert render_cli.main([
        "--input", str(raw), "--srt", str(srt), "--fonts-dir", str(fonts), "--no-normalize-punctuation",
        "--cut", "1-2, 3-4", "--split-ranges", "all",
        "--intro-text", "一行目\n二行目", "--title-text=-短いタイトル",
        "--se-dir", str(se_dir), "--no-se",
    ]) == 0


@pytest.mark.parametrize(("args", "expected"), [
    ([], ("1-2", "00:05-00:30", "行の冒頭テロップ", "行のタイトル")),
    (["--cut", "3-4", "--split-ranges=all", "--intro-text", "別の冒頭テロップ"],
     ("3-4", "all", "別の冒頭テロップ", "行のタイトル")),
    (["--cut=", "--split-ranges=", "--title-text="], ("", "", "行の冒頭テロップ", "")),
])
def test_render_sheet_cut_and_overlays_with_cli_override(tmp_path, monkeypatch, args, expected):
    paths = SimpleNamespace(raw_dir=tmp_path, srt_dir=tmp_path, out_dir=tmp_path, ensure_dirs=lambda: None)
    monkeypatch.setattr(render_cli.LocalSettings, "from_env", lambda **_: SimpleNamespace(
        render_video_codec="libx264", render_preset="fast", render_crf=20, subtitle_font_name=None,
        spreadsheet_id="example-sheet", service_account_json="fixture.json", paths=paths,
    ))
    monkeypatch.setattr(render_cli, "open_queue_worksheet", lambda *_: (SimpleNamespace(title="Queue"), None))
    row = _row(2, "clip", Status.AWAITING_RENDER, aspect="9:16", cuts="1-2", split_ranges="00:05-00:30",
               intro_text="行の冒頭テロップ", title_text="行のタイトル")
    monkeypatch.setattr(render_cli, "get_queue_rows", lambda _: [row])

    def render(**kwargs):
        assert (kwargs["cuts"], kwargs["split_ranges"], kwargs["intro_text"], kwargs["title_text"]) == expected
        return "out.mp4", tmp_path / "out.mp4", []

    monkeypatch.setattr(render_cli, "render_clip", render)
    assert render_cli.main(["--dry-run", *args]) == 0


def test_run_command_forwards_render_flags(tmp_path, monkeypatch):
    def render(args):
        assert args.fonts_dir == tmp_path
        assert args.se_dir == tmp_path
        assert args.no_se is True
        assert args.no_normalize_punctuation is True
        assert args.cut is None
        assert args.split_ranges == "all"
        assert args.intro_text is args.title_text is None
        return 0

    monkeypatch.setattr(cli, "run_transcribe", lambda _: 0)
    monkeypatch.setattr(cli, "run_render", render)
    assert cli.main([
        "run", "--fonts-dir", str(tmp_path), "--no-normalize-punctuation", "--split-ranges", "all",
        "--se-dir", str(tmp_path), "--no-se",
    ]) == 0


def test_se_dry_run_validates_srt_and_files_without_ffprobe(tmp_path, monkeypatch):
    raw = tmp_path / "raw.mp4"
    srt = tmp_path / "sub.srt"
    assets = tmp_path / "sounds"
    assets.mkdir()
    raw.touch()
    monkeypatch.setattr(render_cli, "probe_media_info", Mock(side_effect=AssertionError("dry run probed media")))
    monkeypatch.setattr(render_cli, "_supports_limiter_latency", lambda: True)
    kwargs = {
        "clip_id": "clip", "raw_path": raw, "srt_path": srt, "out_dir": tmp_path,
        "config": default_render_config(), "se_dir": assets, "dry_run": True,
    }
    header = "1\n00:00:00,400 --> 00:00:00,900\n"
    srt.write_text(header + "[se:unknown]\n", encoding="utf-8")
    with pytest.raises(ValueError, match="未定義"):
        render_clip(**kwargs)
    _, _, disabled = render_clip(**kwargs, enable_se=False)
    assert disabled[disabled.index("-c:a") + 1] == "copy"

    srt.write_text(header + "[強調][se:ポップ] Text\n", encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="pop"):
        render_clip(**kwargs)
    (assets / "pop.wav").touch()
    _, _, cmd = render_clip(**kwargs)
    assert str(assets / "pop.wav") in cmd
    assert "adelay=400:all=1" in cmd[cmd.index("-filter_complex") + 1]
    render_cli.probe_media_info.assert_not_called()


def test_parse_rect() -> None:
    assert parse_rect("1636,36,284,664") == (1636, 36, 284, 664)
    with pytest.raises(ValueError):
        parse_rect("10,20,30")
