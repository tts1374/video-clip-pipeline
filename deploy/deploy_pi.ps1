[CmdletBinding()]
param(
    [string]$PiHost,
    [string]$SshKey,
    [string]$RemoteDir,
    [switch]$SkipDryRun
)

$ErrorActionPreference = "Stop"
$SettingNames = [ordered]@{
    PiHost = "PI_HOST"
    SshKey = "PI_SSH_KEY"
    RemoteDir = "PI_REMOTE_DIR"
}
$Settings = @{}
foreach ($ParameterName in $SettingNames.Keys) {
    $Value = $PSBoundParameters[$ParameterName]
    if ([string]::IsNullOrWhiteSpace($Value)) {
        $Value = [Environment]::GetEnvironmentVariable($SettingNames[$ParameterName])
    }
    if (-not [string]::IsNullOrWhiteSpace($Value)) {
        $Settings[$ParameterName] = $Value
    }
}

$ConfigPath = Join-Path $PSScriptRoot ".env.deploy"
$FileSettings = @{}
if ($Settings.Count -lt $SettingNames.Count -and (Test-Path -LiteralPath $ConfigPath -PathType Leaf)) {
    $LineNumber = 0
    foreach ($Line in (Get-Content -LiteralPath $ConfigPath -Encoding utf8)) {
        $LineNumber++
        if ($Line -match '^\s*(?:#.*)?$') { continue }
        if ($Line -notmatch '^\s*([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*?)\s*$') {
            throw "Invalid setting at line $LineNumber in deploy/.env.deploy. Use KEY=VALUE."
        }
        $FileSettings[$Matches[1]] = $Matches[2]
    }
}

$Missing = foreach ($ParameterName in $SettingNames.Keys) {
    if ($Settings.ContainsKey($ParameterName)) { continue }
    $EnvName = $SettingNames[$ParameterName]
    $Value = $FileSettings[$EnvName]
    if ([string]::IsNullOrWhiteSpace($Value)) {
        "-$ParameterName ($EnvName)"
    } else {
        $Settings[$ParameterName] = $Value
    }
}
if ($Missing) {
    throw "Missing deployment settings: $($Missing -join ', '). Pass the arguments, set the environment variables, or copy deploy/.env.deploy.example to deploy/.env.deploy and fill in the values."
}

$PiHost = $Settings.PiHost
$SshKey = $Settings.SshKey
$RemoteDir = $Settings.RemoteDir
if (-not $RemoteDir.StartsWith("/") -or $RemoteDir -match '[\x00-\x1f\x7f]') {
    throw "RemoteDir (PI_REMOTE_DIR) must be an absolute path on the Pi with no control characters."
}
$RemoteDirShell = "'" + $RemoteDir.Replace("'", "'\''") + "'"
$RemoteTarget = "{0}:{1}" -f $PiHost, $RemoteDir
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$SshBase = @("-i", $SshKey, "-o", "BatchMode=yes")

Write-Host "=== 1. Syncing code/config/systemd to $PiHost`:$RemoteDir (preserving .env & service_account.json) ==="
& ssh @SshBase -- $PiHost "mkdir -p -- $RemoteDirShell/src/clip_pipeline $RemoteDirShell/config $RemoteDirShell/systemd"
if ($LASTEXITCODE -ne 0) { throw "Remote mkdir failed" }

$FilesToCopy = [ordered]@{
    "pyproject.toml" = "$RemoteTarget/pyproject.toml"
    "pi\poll_worker.py" = "$RemoteTarget/poll_worker.py"
    "config\mask_presets.yaml" = "$RemoteTarget/config/mask_presets.yaml"
    "src\clip_pipeline\*" = "$RemoteTarget/src/clip_pipeline/"
    "deploy\systemd\*" = "$RemoteTarget/systemd/"
}
foreach ($Source in $FilesToCopy.Keys) {
    $CopyOptions = $SshBase
    if ($Source -eq "src\clip_pipeline\*") { $CopyOptions += "-r" }
    & scp @CopyOptions -- (Join-Path $RepoRoot $Source) $FilesToCopy[$Source]
    if ($LASTEXITCODE -ne 0) { throw "scp failed for $Source" }
}

Write-Host "=== 2. Syncing fonts, normalizing files, syncing dependencies & checking Python on Pi ==="
& ssh @SshBase -- $PiHost "mkdir -p -- $RemoteDirShell/fonts"
if ($LASTEXITCODE -ne 0) { throw "Remote fonts mkdir failed" }
& scp @SshBase -- (Join-Path $RepoRoot "fonts\*.ttf") "$RemoteTarget/fonts/"
if ($LASTEXITCODE -ne 0) { throw "scp failed for fonts\*.ttf" }

$SeDir = Join-Path $RepoRoot "se"
$SeExtensions = @(".wav", ".mp3", ".m4a", ".ogg", ".flac")
$SeFiles = @(
    if (Test-Path -LiteralPath $SeDir -PathType Container) {
        Get-ChildItem -LiteralPath $SeDir -File | Where-Object {
            $_.Extension -in $SeExtensions -and -not ($_.Attributes -band [IO.FileAttributes]::ReparsePoint)
        }
    }
)
if ($SeFiles.Count) {
    & ssh @SshBase -- $PiHost "mkdir -p -- $RemoteDirShell/se"
    if ($LASTEXITCODE -ne 0) { throw "Remote SE mkdir failed" }
    $SeSources = @($SeFiles.FullName)
    & scp @SshBase -- @SeSources "$RemoteTarget/se/"
    if ($LASTEXITCODE -ne 0) { throw "scp failed for SE files" }
    $RemoteSeFiles = foreach ($File in $SeFiles) {
        "$RemoteDirShell/se/'" + $File.Name.Replace("'", "'\''") + "'"
    }
    & ssh @SshBase -- $PiHost "chmod 644 -- $($RemoteSeFiles -join ' ')"
    if ($LASTEXITCODE -ne 0) { throw "Remote SE chmod failed" }
} else {
    Write-Host "No local SE audio files to sync."
}

$RemoteFix = @"
set -euo pipefail
cd -- $RemoteDirShell
chmod 755 poll_worker.py systemd/install_systemd.sh
chmod 644 systemd/video-clip-worker.service systemd/video-clip-worker.timer config/mask_presets.yaml fonts/*.ttf
.venv/bin/python - << 'PY'
import subprocess
import sys
import tomllib
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

for rel in ['poll_worker.py', 'systemd/install_systemd.sh', 'systemd/video-clip-worker.service', 'systemd/video-clip-worker.timer']:
    p = Path(rel)
    raw = p.read_bytes()
    if b'\r\n' in raw:
        p.write_bytes(raw.replace(b'\r\n', b'\n'))

with Path('pyproject.toml').open('rb') as project_file:
    dependencies = tomllib.load(project_file)['project']['dependencies']

# Resolve shared dependencies against the installed Colab CLI without upgrading the CLI.
try:
    colab_version = version('google-colab-cli')
except PackageNotFoundError:
    pass
else:
    dependencies.append(f'google-colab-cli=={colab_version}')

if dependencies:
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', *dependencies], check=True)
PY
.venv/bin/python -m py_compile poll_worker.py src/clip_pipeline/*.py
"@
& ssh @SshBase -- $PiHost ($RemoteFix -replace '\r\n', [string][char]10)
if ($LASTEXITCODE -ne 0) { throw "Remote file normalization, dependency sync, or compile check failed" }

if (-not $SkipDryRun) {
    Write-Host "=== 3. Running --dry-run verification on Pi ==="
    & ssh @SshBase -- $PiHost "cd -- $RemoteDirShell && PATH=/usr/local/bin:/usr/bin:/bin .venv/bin/python poll_worker.py --colab --dry-run"
    if ($LASTEXITCODE -ne 0) { throw "Remote dry-run failed" }
}

Write-Host "=== Deploy completed successfully ==="
