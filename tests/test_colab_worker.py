import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from clip_pipeline import colab_job, colab_worker, pi_worker
from clip_pipeline.schema import QueueRow, Status


def _sheet_row(status: str) -> list[str]:
    return ["test_001", status, "", "", "", "16:9", "なし", "", "test_001_raw.mp4", "test_001.srt"]


@pytest.mark.parametrize(
    ("status", "args", "render_gpu", "render_high_mem", "launch", "preview", "error_var"),
    [
        (Status.DOWNLOADED, ["--colab"], None, None, False, None, None),
        (Status.AWAITING_RENDER, ["--colab"], None, None, True, None, None),
        (Status.TRANSCRIBED, ["--colab"], None, None, False, None, None),
        (Status.DOWNLOADED, [], None, None, False, None, None),
        (Status.AWAITING_RENDER, ["--colab", "--dry-run"], None, None, False, "CPU (High-RAM)", None),
        (Status.AWAITING_RENDER, ["--colab", "--dry-run"], None, "false", False, "CPU", None),
        (Status.AWAITING_RENDER, ["--colab", "--dry-run"], "T4", None, False, "T4", None),
        (Status.DOWNLOADED, ["--colab", "--dry-run"], "cpu", None, False, None, None),
        (Status.AWAITING_RENDER, ["--colab", "--dry-run"], "invalid-gpu", None, False, None, "COLAB_RENDER_GPU"),
        (Status.AWAITING_RENDER, ["--colab", "--dry-run"], None, "invalid-high-mem",
         False, None, "COLAB_RENDER_HIGH_MEM"),
    ],
)
def test_poll_launch_gate(
    tmp_path, monkeypatch, capsys, caplog, status, args, render_gpu, render_high_mem, launch, preview, error_var,
):
    flock = Mock()
    monkeypatch.setitem(sys.modules, "fcntl", SimpleNamespace(flock=flock, LOCK_EX=1, LOCK_NB=2, LOCK_UN=4))
    monkeypatch.setenv("SPREADSHEET_ID", "test")
    monkeypatch.setenv("SERVICE_ACCOUNT_JSON", "unused")
    monkeypatch.setenv("WORK_DIR", str(tmp_path / "work"))
    render_env = {"COLAB_RENDER_GPU": render_gpu, "COLAB_RENDER_HIGH_MEM": render_high_mem}
    for name, value in render_env.items():
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)
    monkeypatch.setattr(pi_worker.os.path, "ismount", lambda _: True)
    ws = Mock()
    ws.get_all_values.return_value = [["header"], _sheet_row(status)]
    monkeypatch.setattr(pi_worker, "open_queue_worksheet", lambda *_: (Mock(title="queue"), ws))
    process_row = Mock(return_value=0)
    monkeypatch.setattr(pi_worker, "process_row", process_row)
    cleanup = Mock()
    monkeypatch.setattr(pi_worker.Colab, "stop_pending", cleanup)

    assert pi_worker.main(args, base_dir=tmp_path) == (1 if error_var else 0)

    assert process_row.called == launch
    assert cleanup.called == ("--colab" in args and "--dry-run" not in args)
    stdout = capsys.readouterr().out
    if preview is not None:
        assert f"[DRY-RUN] Colab {preview}:" in stdout
    if error_var:
        assert not stdout
        assert error_var in caplog.text
        assert render_env[error_var] not in caplog.text
    ws.batch_update.assert_not_called()


def test_poll_does_not_touch_colab_when_lock_is_held(tmp_path, monkeypatch):
    flock = Mock(side_effect=BlockingIOError)
    monkeypatch.setitem(sys.modules, "fcntl", SimpleNamespace(flock=flock, LOCK_EX=1, LOCK_NB=2))
    monkeypatch.setenv("SPREADSHEET_ID", "test")
    monkeypatch.setenv("SERVICE_ACCOUNT_JSON", "unused")
    colab = Mock()
    monkeypatch.setattr(pi_worker, "Colab", colab)

    assert pi_worker.main(["--colab"], base_dir=tmp_path) == 0
    colab.assert_not_called()


@pytest.mark.parametrize(
    ("execute_options", "new_options", "runtime"),
    [
        ({}, [], "CPU"),
        ({"high_mem": False}, [], "CPU"),
        ({"high_mem": True}, ["--high-mem"], "CPU (High-RAM)"),
        ({"gpu": "T4"}, ["--gpu", "T4"], "T4"),
        ({"gpu": "T4", "high_mem": True}, ["--gpu", "T4", "--high-mem"], "T4 (High-RAM)"),
    ],
    ids=["cpu", "cpu-standard", "cpu-high-ram", "t4", "t4-high-ram"],
)
@pytest.mark.parametrize("fail_upload", [False, True])
def test_colab_session_released_after_execution_or_failure(
    tmp_path, monkeypatch, caplog, fail_upload, execute_options, new_options, runtime,
):
    caplog.set_level("INFO", logger=colab_worker.__name__)
    worker = colab_worker.Colab(tmp_path)
    input_file = tmp_path / "input.zip"
    input_file.write_bytes(b"input")
    output_file = tmp_path / "result"
    operations = []

    def run(args, **kwargs):
        operation = args[len(worker.command)]
        operations.append(operation)
        assert worker.marker.is_file()
        assert "GOOGLE_APPLICATION_CREDENTIALS" not in kwargs["env"]
        if operation == "new":
            session = worker.marker.read_text(encoding="ascii")
            assert args[len(worker.command):] == ["new", "-s", session, *new_options]
        if operation == "upload" and fail_upload:
            return subprocess.CompletedProcess(args, 1, "", "sensitive value")
        if operation == "upload":
            assert args[-1] == "content/input.0"
        if operation == "download":
            assert args[-2].startswith("content/")
            data = b'{"size": 3}' if args[-2] == "content/result.json" else b"out"
            Path(args[-1]).write_bytes(data)
        return subprocess.CompletedProcess(args, 0, "", "")

    monkeypatch.setattr(colab_worker, "_run", run)
    if fail_upload:
        with pytest.raises(RuntimeError, match=r"^Colab upload .*exit=1"):
            worker.execute(tmp_path, input_file, output_file, **execute_options)
        assert operations == ["new", "upload", "stop"]
    else:
        worker.execute(tmp_path, input_file, output_file, **execute_options)
        assert output_file.read_bytes() == b"out"
        assert operations == ["new", "upload", "exec", "download", "download", "stop"]
    assert not worker.marker.exists()
    assert f"Colab {runtime} ランタイムを起動:" in caplog.text


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (None, None), ("", None), ("cpu", None), ("CPU", None), ("none", None), (" NoNe ", None),
        ("t4", "T4"), ("L4", "L4"), ("g4", "G4"), ("a100", "A100"), ("h100", "H100"),
    ],
)
def test_resolve_render_gpu(monkeypatch, value, expected):
    if value is None:
        monkeypatch.delenv("COLAB_RENDER_GPU", raising=False)
    else:
        monkeypatch.setenv("COLAB_RENDER_GPU", value)

    assert colab_worker.resolve_render_gpu() == expected


def test_resolve_render_gpu_rejects_invalid_value(monkeypatch):
    monkeypatch.setenv("COLAB_RENDER_GPU", "invalid-gpu")

    with pytest.raises(ValueError, match="COLAB_RENDER_GPU") as error:
        colab_worker.resolve_render_gpu()

    assert "invalid-gpu" not in str(error.value)


@pytest.mark.parametrize("gpu", [None, "T4"])
@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (None, None), ("", None), ("  ", None),
        ("true", True), ("1", True), (" YeS ", True), ("on", True),
        ("false", False), ("0", False), (" No ", False), ("off", False),
    ],
)
def test_resolve_render_high_mem(monkeypatch, gpu, value, expected):
    if value is None:
        monkeypatch.delenv("COLAB_RENDER_HIGH_MEM", raising=False)
    else:
        monkeypatch.setenv("COLAB_RENDER_HIGH_MEM", value)

    assert colab_worker.resolve_render_high_mem(gpu) is ((gpu is None) if expected is None else expected)


def test_resolve_render_high_mem_rejects_invalid_value(monkeypatch):
    monkeypatch.setenv("COLAB_RENDER_HIGH_MEM", "synthetic-secret")

    with pytest.raises(ValueError) as error:
        colab_worker.resolve_render_high_mem(None)

    assert str(error.value) == "COLAB_RENDER_HIGH_MEM は true または false を指定してください"


def test_stop_failure_keeps_session_for_next_poll(tmp_path, monkeypatch):
    worker = colab_worker.Colab(tmp_path)
    name = "video-clip-pi-000000000000"
    worker.marker.write_text(name, encoding="ascii")
    stop = Mock(side_effect=[
        subprocess.CompletedProcess([], 1, "", "network error"),
        subprocess.CompletedProcess([], 1, "", f"[colab] Session '{name}' not found."),
    ])
    monkeypatch.setattr(colab_worker, "_run", stop)

    with pytest.raises(RuntimeError, match="解放を確認できませんでした"):
        worker.stop_pending()
    assert worker.marker.read_text(encoding="ascii") == name
    worker.stop_pending()
    assert not worker.marker.exists()


def test_job_failure_reason_survives_cleanup_failure(tmp_path, monkeypatch, caplog):
    worker = colab_worker.Colab(tmp_path)
    bundle = tmp_path / "input.zip"
    bundle.write_bytes(b"input")

    def run(args, **kwargs):
        operation = args[len(worker.command)]
        if operation == "exec":
            return subprocess.CompletedProcess(args, 1, "CLIP_JOB_STAGE processing\n", "Connection was lost.")
        if operation == "stop":
            return subprocess.CompletedProcess(args, 1, "", "Authorization: Bearer synthetic-secret")
        return subprocess.CompletedProcess(args, 0, "", "")

    monkeypatch.setattr(colab_worker, "_run", run)
    with pytest.raises(RuntimeError, match=r"stage=processing, reason=Connection was lost"):
        worker.execute(tmp_path, bundle, tmp_path / "result")

    assert worker.marker.is_file()
    assert "synthetic-secret" not in caplog.text


@pytest.mark.parametrize(
    ("probe_result", "codec"),
    [(0, "h264_nvenc"), (1, "libx264"), (subprocess.TimeoutExpired("ffmpeg", 10), "libx264")],
)
@pytest.mark.parametrize("bundled_fonts", [False, True])
@pytest.mark.parametrize("bundled_se", [False, True])
def test_render_job_selects_codec_and_font_source(tmp_path, monkeypatch, capsys, probe_result, codec, bundled_fonts, bundled_se):
    job = {"task": "render", "clip_id": "clip", "output": "clip.mp4", "aspect": "9:16", "mask": "IIDX"}
    if bundled_fonts:
        job["cuts"] = "1.0-2.5, 3-4"
        job["split_ranges"] = "00:05-00:30"
    if bundled_se:
        job.update(intro_text="-初見プレイ\n奇跡のクリア", title_text="初見クリアへの挑戦")
    with zipfile.ZipFile(tmp_path / "input.0", "w") as archive:
        archive.writestr("job.json", json.dumps(job))
        archive.writestr("fonts/README.txt", "")
        archive.writestr("se/README.md", "")
        archive.writestr("se/directory.mp3/", "")
        if bundled_se:
            archive.writestr("se/whoosh.FLAC", b"audio")
        if bundled_fonts:
            archive.writestr("fonts/subtitle.ttf", b"font")

    apt_commands = []

    def run(args, **kwargs):
        if args[0] == "apt-get":
            apt_commands.append(args)
        if args[0] == "ffmpeg":
            assert args[args.index("-c:v") + 1] == "h264_nvenc"
            assert args[args.index("-frames:v") + 1] == "1"
            assert kwargs["timeout"] == 10
            if isinstance(probe_result, Exception):
                raise probe_result
            return subprocess.CompletedProcess(args, probe_result)
        return subprocess.CompletedProcess(args, 0)

    def process(command, env):
        assert command[command.index("--codec") + 1] == codec
        cut_args = [arg for arg in command if arg.startswith("--cut")]
        assert cut_args == (["--cut=1.0-2.5, 3-4"] if bundled_fonts else [])
        split_args = [arg for arg in command if arg.startswith("--split-ranges")]
        assert split_args == (["--split-ranges=00:05-00:30"] if bundled_fonts else [])
        overlay_args = [arg for arg in command if arg.startswith(("--intro-text", "--title-text"))]
        assert overlay_args == (["--intro-text=-初見プレイ\n奇跡のクリア", "--title-text=初見クリアへの挑戦"]
                                if bundled_se else [])
        if bundled_fonts:
            assert command[command.index("--fonts-dir") + 1] == str(tmp_path / "fonts")
        else:
            assert "--fonts-dir" not in command
        assert command[command.index("--se-dir") + 1] == str(tmp_path / "se")
        output = tmp_path / "render" / "clip.mp4"
        output.parent.mkdir()
        output.write_bytes(b"mp4")

    monkeypatch.setattr(colab_job, "CONTENT", tmp_path)
    monkeypatch.setattr(colab_job.subprocess, "run", run)
    monkeypatch.setattr(colab_job, "_run_processing", process)
    colab_job.run_job()

    assert apt_commands == ([] if bundled_fonts else [
        ["apt-get", "-qq", "update"], ["apt-get", "-qq", "install", "-y", "fonts-noto-cjk"],
    ])
    assert f"CLIP_JOB_CODEC {codec}" in capsys.readouterr().out.splitlines()
    assert (tmp_path / "output.0").read_bytes() == b"mp4"
    assert json.loads((tmp_path / "result.json").read_text()) == {"size": 3}


def test_processing_emits_heartbeats_until_exit(monkeypatch, capsys):
    monkeypatch.setattr(colab_job, "HEARTBEAT_INTERVAL", 0.02)
    colab_job._run_processing([sys.executable, "-c", "import time; time.sleep(0.12)"], dict(os.environ))

    lines = capsys.readouterr().out.splitlines()
    assert len(lines) >= 2
    assert set(lines) == {"CLIP_JOB_HEARTBEAT"}


@pytest.mark.parametrize(
    ("stderr", "stdout", "reason"),
    [
        ("No space\nleft on device", "Conversion failed", "No space left on device"),
        ("", "bad input\nConversion failed", "FFmpeg failed"),
        ("unexpected diagnostics", "", "Processing command failed"),
    ],
)
def test_processing_emits_only_safe_stderr_or_stdout_tail(capsys, stderr, stdout, reason):
    secret = "Authorization: Bearer synthetic-secret https://example.invalid/?token=secret"
    if stderr:
        stderr = f"Permission denied\n{'x' * 5000}\n{stderr}\n{secret}"
    if stdout:
        stdout += f"\n{secret}"
    script = f"import sys; sys.stdout.write({stdout!r}); sys.stderr.write({stderr!r}); sys.exit(7)"

    with pytest.raises(SystemExit) as error:
        colab_job._run_processing([sys.executable, "-c", script], dict(os.environ))

    assert error.value.code == 7
    assert capsys.readouterr().out.splitlines()[-1] == f"CLIP_JOB_ERROR {reason}"


@pytest.mark.parametrize(
    ("operation", "stdout", "stderr", "expected"),
    [
        (
            "exec",
            (
                "CLIP_JOB_STAGE processing\nCLIP_JOB_ERROR FFmpeg failed\n"
                "CLIP_JOB_ERROR Encoder initialization failed Authorization: Bearer synthetic-secret\n"
            ),
            "Connection was lost https://example.invalid/?token=secret",
            "exit=1, stage=processing, reason=Encoder initialization failed",
        ),
        (
            "exec", "CLIP_JOB_STAGE processing\n",
            "Connection was lost https://example.invalid/?token=secret",
            "exit=1, stage=processing, reason=Connection was lost",
        ),
        (
            "exec", "CLIP_JOB_STAGE processing\nCLIP_JOB_ERROR Authorization: Bearer synthetic-secret\n",
            "", "exit=1, stage=processing, reason=Processing command failed",
        ),
        (
            "upload", "", "Authorization: Bearer synthetic-secret https://example.invalid/?token=secret",
            "exit=1",
        ),
        ("new", "", "TooManyAssignments: Authorization: Bearer synthetic-secret", "exit=1, reason=TooManyAssignments"),
        ("exec", "Kernel synthetic-secret stopped before the code finished", "",
         "exit=1, reason=Kernel stopped before the code finished"),
        ("exec", "", "Timeout waiting for https://example.invalid/?token=secret",
         "exit=1, reason=Timeout waiting for Colab"),
    ],
)
def test_colab_run_reports_only_allowlisted_details(tmp_path, monkeypatch, operation, stdout, stderr, expected):
    monkeypatch.setattr(
        colab_worker, "_run", Mock(return_value=subprocess.CompletedProcess([], 1, stdout, stderr)),
    )

    with pytest.raises(RuntimeError) as error:
        colab_worker.Colab(tmp_path).run(operation, timeout=10)

    assert str(error.value) == f"Colab {operation} に失敗しました ({expected})"


@pytest.mark.parametrize(
    ("operation", "stdout", "suffix"),
    [
        (
            "exec",
            (
                "CLIP_JOB_STAGE input\nAuthorization: Bearer synthetic-secret\n"
                "CLIP_JOB_STAGE processing\nCLIP_JOB_HEARTBEAT\nCLIP_JOB_HEARTBEAT\n"
                "CLIP_JOB_STAGE output synthetic-secret\nCLIP_JOB_HEARTBEAT synthetic-secret\n"
                "prefix CLIP_JOB_HEARTBEAT\nCLIP_JOB_ERROR FFmpeg failed\n"
            ),
            " (stage=processing, heartbeats=2)",
        ),
        ("exec", b"\xffprivate/path\r\nCLIP_JOB_STAGE setup\r\nCLIP_JOB_HEARTBEAT\r\n",
         " (stage=setup, heartbeats=1)"),
        ("exec", "CLIP_JOB_STAGE output", " (stage=output)"),
        ("exec", "CLIP_JOB_HEARTBEAT\n", " (heartbeats=1)"),
        ("exec", "https://example.invalid/?token=synthetic-secret\nCLIP_JOB_STAGE private/path\n", ""),
        ("exec", None, ""),
        ("upload", "CLIP_JOB_STAGE processing\nCLIP_JOB_HEARTBEAT\n", ""),
    ],
)
def test_colab_run_timeout_reports_only_allowlisted_stdout_markers(
    tmp_path, monkeypatch, operation, stdout, suffix,
):
    timeout = subprocess.TimeoutExpired(
        ["colab", "--config", "private/path"], 10, output=stdout,
        stderr="CLIP_JOB_STAGE setup\nCLIP_JOB_HEARTBEAT\nAuthorization: Bearer synthetic-secret\n",
    )
    monkeypatch.setattr(colab_worker.subprocess, "run", Mock(side_effect=timeout))

    with pytest.raises(RuntimeError) as error:
        colab_worker.Colab(tmp_path).run(operation, timeout=10)

    assert str(error.value) == f"Colab {operation} がタイムアウトしました{suffix}"
    assert error.value.__suppress_context__


def test_render_config_import_error_is_recorded_without_raw_exception(tmp_path, monkeypatch, caplog):
    monkeypatch.delenv("COLAB_RENDER_GPU", raising=False)
    monkeypatch.delenv("COLAB_RENDER_HIGH_MEM", raising=False)
    cells = _sheet_row(Status.AWAITING_RENDER)
    ws = Mock()
    ws.row_values.return_value = cells
    monkeypatch.setattr(
        colab_worker, "load_render_config",
        Mock(side_effect=ModuleNotFoundError("private diagnostic", name="yaml")),
    )
    colab = Mock()
    result = colab_worker.process_row(
        colab, Mock(), ws, QueueRow.from_sheet_row(2, cells),
        worker_dir=tmp_path, work_dir=tmp_path, raw_remote="gdrive:video-clip-pipeline/01_raw/",
    )

    assert result == 1
    colab.execute.assert_not_called()
    updates = {update["range"]: update["values"][0][0] for update in ws.batch_update.call_args.args[0]}
    assert updates["B2"] == Status.ERROR
    assert updates["N2"] == "Pi のワーカー環境に PyYAML がありません"
    assert "private diagnostic" not in caplog.text


def test_invalid_render_cut_fails_before_staging_or_launch(tmp_path, monkeypatch):
    cells = _sheet_row(Status.AWAITING_RENDER) + [""] * 4 + ["3-2"]
    ws = Mock()
    ws.row_values.return_value = cells
    colab = Mock()
    copy = Mock()
    monkeypatch.setattr(colab_worker, "_copy", copy)

    assert colab_worker.process_row(
        colab, Mock(), ws, QueueRow.from_sheet_row(2, cells),
        worker_dir=tmp_path, work_dir=tmp_path, raw_remote="gdrive:fixtures/01_raw/",
    ) == 1
    copy.assert_not_called()
    colab.execute.assert_not_called()
    updates = {update["range"]: update["values"][0][0] for update in ws.batch_update.call_args.args[0]}
    assert updates["B2"] == Status.ERROR
    assert "カット区間" in updates["N2"]


@pytest.mark.parametrize(("tag", "message"), [
    ("[se:unknown]", "未定義の効果音タグ"),
    ("[se:ポップ]", "効果音 pop のファイルが見つかりません"),
    ("[se:シュッ]", "効果音 whoosh のファイルが見つかりません"),
])
def test_render_se_failures_are_recorded_before_launch(tmp_path, monkeypatch, tag, message):
    cells = _sheet_row(Status.AWAITING_RENDER)
    ws = Mock()
    ws.row_values.return_value = cells
    colab = Mock()

    def copy(_source, dest, _operation):
        assert Path(dest).name == "sub.srt"
        Path(dest).write_text(f"1\n00:00:00,100 --> 00:00:00,200\n{tag}\n", encoding="utf-8")

    copy_file = Mock(side_effect=copy)
    monkeypatch.setattr(colab_worker, "_copy", copy_file)
    assert colab_worker.process_row(
        colab, Mock(), ws, QueueRow.from_sheet_row(2, cells),
        worker_dir=tmp_path, work_dir=tmp_path, raw_remote="gdrive:fixtures/01_raw/",
    ) == 1
    copy_file.assert_called_once()
    colab.execute.assert_not_called()
    updates = {update["range"]: update["values"][0][0] for update in ws.batch_update.call_args.args[0]}
    assert updates["B2"] == Status.ERROR
    assert message in updates["N2"]
    assert str(tmp_path) not in updates["N2"]


@pytest.mark.parametrize(("subtitle_ext", "cuts", "auto", "has_whoosh", "probe_fails", "expected"), [
    (".ass", "", True, True, False, []),
    (".srt", "0-0.5, 0.6-0.65", True, True, False, ["se/pop.wav", "se/whoosh.ogg"]),
    (".srt", "0-0.5, 0.9-1.5", True, True, False, ["se/pop.wav"]),
    (".srt", "0-0.5, 0.6-0.65", False, True, False, ["se/pop.wav"]),
    (".srt", "0-0.5, 0.6-0.65", True, False, False, ["se/pop.wav"]),
    (".srt", "0-0.5, 0.6-0.65", True, True, True, ["se/pop.wav", "se/whoosh.ogg"]),
], ids=["ass", "automatic", "no-joins", "auto-off", "missing", "unknown-duration"])
def test_render_staging_bundles_only_required_se(
    tmp_path, monkeypatch, caplog, subtitle_ext, cuts, auto, has_whoosh, probe_fails, expected,
):
    cells = _sheet_row(Status.AWAITING_RENDER)
    cells[9] = f"test_001{subtitle_ext}"
    cells += [""] * 4 + [cuts]
    ws = Mock()
    ws.row_values.return_value = cells
    (tmp_path / "config").mkdir()
    (tmp_path / "config" / "mask_presets.yaml").write_text(
        f"sound_effects:\n  se_dir: sound-files\n  auto_cut_whoosh: {str(auto).lower()}\n", encoding="utf-8",
    )
    assets = tmp_path / "sound-files"
    assets.mkdir()
    for name in ("pop.mp3", "pop.wav", "unused.m4a", ".env", "service_account.json"):
        (assets / name).write_bytes(b"fixture")
    if has_whoosh:
        (assets / "whoosh.ogg").write_bytes(b"fixture")

    def copy(source, dest, _operation):
        if source.endswith(subtitle_ext):
            Path(dest).write_text(
                "1\n00:00:00,100 --> 00:00:00,200\n[se:whoosh]\n\n"
                "2\n00:00:00,700 --> 00:00:00,800\n[se:pop][強調][se:PoP] テキスト\n",
                encoding="utf-8",
            )
        elif source.endswith("_raw.mp4"):
            Path(dest).touch()

    def execute(_directory, bundle, result, **_kwargs):
        with zipfile.ZipFile(bundle) as archive:
            names = archive.namelist()
            assert sorted(name for name in names if name.startswith("se/")) == expected
            assert "src/clip_pipeline/se.py" in names
            assert f"sub{subtitle_ext}" in names
            assert all(not name.endswith((".env", "service_account.json")) for name in names)
            if subtitle_ext == ".ass":
                assert json.loads(archive.read("job.json"))["subtitle"] == "sub.ass"
        result.write_bytes(b"mp4")

    def probe(raw, *, timeout, video_duration):
        assert raw.is_file()
        assert timeout == 30
        assert not video_duration
        if probe_fails:
            raise subprocess.CalledProcessError(1, ["ffprobe"], stderr="synthetic-token")
        return 1000, True

    probe_media = Mock(side_effect=probe)
    monkeypatch.setattr(colab_worker, "_copy", copy)
    monkeypatch.setattr(colab_worker, "probe_media_info", probe_media)
    assert colab_worker.process_row(
        SimpleNamespace(execute=execute), Mock(), ws, QueueRow.from_sheet_row(2, cells),
        worker_dir=tmp_path, work_dir=tmp_path, raw_remote="gdrive:fixtures/01_raw/",
    ) == 0
    assert probe_media.call_count == (1 if cuts and auto else 0)
    assert ("自動効果音をスキップ" in caplog.text) is (not has_whoosh)
    assert "synthetic-token" not in caplog.text


@pytest.mark.parametrize(("subtitle", "duration", "auto_pop", "has_pop"), [
    ("sub.srt", 1000, True, True),
    ("sub.ass", 1000, True, True),
    ("sub.srt", 300, True, False),
    ("sub.srt", 1000, False, False),
])
def test_render_stages_overlay_text_and_pop(tmp_path, monkeypatch, subtitle, duration, auto_pop, has_pop):
    cells = _sheet_row(Status.AWAITING_RENDER)
    cells[5:7] = ["9:16", "IIDX"]
    cells[9] = subtitle
    intro_text, title_text = "初見プレイで\n奇跡が起こる！", "初見フルコンボ挑戦！"
    cells += [""] * 5 + [intro_text, title_text, "00:00-end"]
    ws = Mock()
    ws.row_values.return_value = cells
    (tmp_path / "config").mkdir()
    (tmp_path / "config" / "mask_presets.yaml").write_text(
        f"sound_effects:\n  auto_intro_pop: {str(auto_pop).lower()}\n", encoding="utf-8",
    )
    (tmp_path / "se").mkdir()
    (tmp_path / "se" / "pop.wav").touch()

    def copy(source, dest, _operation):
        if source.startswith("gdrive:"):
            Path(dest).touch()

    def execute(_directory, bundle, result, **_kwargs):
        with zipfile.ZipFile(bundle) as archive:
            job = json.loads(archive.read("job.json"))
            assert (job["intro_text"], job["title_text"]) == (intro_text, title_text)
            assert job["split_ranges"] == "00:00-end"
            assert ("se/pop.wav" in archive.namelist()) is has_pop
        result.write_bytes(b"mp4")

    probe = Mock(return_value=(duration, False))
    monkeypatch.setattr(colab_worker, "_copy", copy)
    monkeypatch.setattr(colab_worker, "probe_media_info", probe)
    assert colab_worker.process_row(
        SimpleNamespace(execute=execute), Mock(), ws, QueueRow.from_sheet_row(2, cells),
        worker_dir=tmp_path, work_dir=tmp_path, raw_remote="gdrive:fixtures",
    ) == 0
    assert probe.call_count == int(auto_pop)


@pytest.mark.parametrize(
    ("status", "result_status", "output", "folder", "task", "render_gpu", "expected_gpu", "expected_high_mem", "runtime"),
    [
        (Status.DOWNLOADED, Status.TRANSCRIBED, "test_001.srt", "02_srt", "transcribe", "cpu", "T4", False, "T4"),
        (Status.AWAITING_RENDER, Status.COMPLETED, "test_001_final_16x9.mp4", "03_output",
         "render", None, None, True, "CPU (High-RAM)"),
        (Status.AWAITING_RENDER, Status.COMPLETED, "test_001_final_16x9.mp4", "03_output",
         "render", "T4", "T4", False, "T4"),
    ],
)
def test_publish_staged_result(
    tmp_path, monkeypatch, caplog, status, result_status, output, folder, task,
    render_gpu, expected_gpu, expected_high_mem, runtime,
):
    if render_gpu is None:
        monkeypatch.delenv("COLAB_RENDER_GPU", raising=False)
    else:
        monkeypatch.setenv("COLAB_RENDER_GPU", render_gpu)
    if task == "transcribe":
        monkeypatch.setenv("COLAB_RENDER_HIGH_MEM", "true")
    else:
        monkeypatch.delenv("COLAB_RENDER_HIGH_MEM", raising=False)
    caplog.set_level("INFO", logger=colab_worker.__name__)
    cells = _sheet_row(status)
    cuts = "1.0-2.5"
    cells += [""] * 4 + [cuts]
    ws = Mock()
    ws.row_values.return_value = cells
    spreadsheet = Mock()
    monkeypatch.setattr(colab_worker, "load_dictionary_terms", lambda _: ["用語"])
    monkeypatch.setattr(colab_worker, "probe_media_info", lambda *_args, **_kwargs: (3000, True))
    worker_dir = tmp_path / "worker"
    (worker_dir / "config").mkdir(parents=True)
    (worker_dir / "config" / "mask_presets.yaml").write_text("{}", encoding="utf-8")
    fonts = worker_dir / "fonts"
    fonts.mkdir()
    (fonts / "directory.ttf").mkdir()
    for name in ("subtitle.ttf", "subtitle.otf", "license.txt", ".env", "service_account.json", "rclone.conf"):
        (fonts / name).write_bytes(b"fixture")
    copies = []

    def copy(source, dest, _operation):
        copies.append((source, dest))
        if source.startswith("gdrive:"):
            Path(dest).write_bytes(b"input")

    def execute(_directory, bundle, result, *, gpu, high_mem):
        assert gpu == expected_gpu
        assert high_mem is expected_high_mem
        with zipfile.ZipFile(bundle) as archive:
            job = json.loads(archive.read("job.json"))
            assert job["task"] == task
            assert job.get("cuts") == (cuts if task == "render" else None)
            assert "intro_text" not in job and "title_text" not in job
            assert all(not name.endswith((".env", "service_account.json", "rclone.conf"))
                       for name in archive.namelist())
            assert ("sub.srt" in archive.namelist()) == (task == "render")
            font_members = {name for name in archive.namelist() if name.startswith("fonts/")}
            assert font_members == ({"fonts/subtitle.ttf", "fonts/subtitle.otf"} if task == "render" else set())
            assert "src/clip_pipeline/ass.py" in archive.namelist()
            assert "src/clip_pipeline/cuts.py" in archive.namelist()
        result.write_bytes(b"output")

    monkeypatch.setattr(colab_worker, "_copy", copy)
    colab = SimpleNamespace(execute=execute)
    result = colab_worker.process_row(
        colab, spreadsheet, ws, QueueRow.from_sheet_row(2, cells),
        worker_dir=worker_dir, work_dir=tmp_path,
        raw_remote="gdrive:video-clip-pipeline/01_raw/",
    )

    assert result == 0
    assert f"file={output} runtime={runtime} elapsed=" in caplog.text
    assert copies[-1][1] == f"gdrive:video-clip-pipeline/{folder}/{output}"
    updates = {update["range"]: update["values"][0][0] for update in ws.batch_update.call_args.args[0]}
    assert updates["B2"] == result_status
    assert updates["J2" if task == "transcribe" else "K2"] == output
