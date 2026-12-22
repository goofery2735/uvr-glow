. (Join-Path $PSScriptRoot "setup-common.ps1")

Say 'uvr-glow: Python 3.10 and packages (big download, NVIDIA GPU needed)'
$py = Need-Python '3.10'
$venvPy = New-Venv $py @('torch==2.14.0+cu126', 'torchaudio==2.11.0+cu126', '--index-url', 'https://download.pytorch.org/whl/cu126', '--extra-index-url', 'https://pypi.org/simple')
& $venvPy -m pip install -r (Join-Path $Here 'requirements.txt') | Out-Host
if ($LASTEXITCODE -ne 0) { throw "Installing the uvr-glow packages failed, see the messages above." }
# Triton makes torch.compile work on Windows. Its minor version has to match torch 2.14's.
& $venvPy -m pip install 'triton-windows~=3.8.0' | Out-Host
if ($LASTEXITCODE -ne 0) { Warn 'Triton did not install: uvr-glow still works, just without the compile speed-up.' }
Say 'HyperACE support (downloaded from its creator)'
& $venvPy (Join-Path $Here 'get_hyperace.py') | Out-Host
if ($LASTEXITCODE -ne 0) { Warn 'HyperACE models (and Blend) will not work until this download succeeds. Run SETUP.bat again later to retry.' }
Say 'FFmpeg (reads and writes the audio files)'
Need-Ffmpeg
New-Shortcut 'uvrglow' "$env:WINDIR\System32\wscript.exe" ('"' + (Join-Path $Here 'uvr-glow.vbs') + '"') -Icon (Join-Path $Here 'icon.ico')
$models = Join-Path $Here 'models'
New-Item -ItemType Directory -Force $models | Out-Null
if (-not (Get-ChildItem $models -Filter *.ckpt -ErrorAction SilentlyContinue)) {
    Warn 'No models yet. README.md lists the recommended ones and where to get them.'
    Warn 'Put the .ckpt and .yaml files in the "models" folder, then open uvrglow.'
    Start-Process explorer.exe $models
}
Done 'Open uvr-glow from the "uvrglow" desktop shortcut.'
