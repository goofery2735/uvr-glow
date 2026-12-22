# Shared helpers for every project's setup.ps1. Copied into each project by sync.py,
# so each repo works on its own. Edit the copy in projects-repo\_template, not here.
$ErrorActionPreference = 'Stop'
$Here = $PSScriptRoot

function Say($text) { Write-Host "`n== $text" -ForegroundColor Cyan }
function Ok($text) { Write-Host "   $text" -ForegroundColor Green }
function Warn($text) { Write-Host "   $text" -ForegroundColor Yellow }

function Update-PathNow {
    $env:Path = [Environment]::GetEnvironmentVariable('Path', 'Machine') + ';' +
                [Environment]::GetEnvironmentVariable('Path', 'User')
}

# Installs a winget package unless $Test says it is already there.
function Need($id, [scriptblock]$Test) {
    if ($Test -and (& $Test)) { Ok "$id already installed"; return }
    Write-Host "   installing $id (a window or admin prompt may appear) ..."
    winget install --id $id -e --silent --accept-source-agreements --accept-package-agreements | Out-Host
    Update-PathNow
    if ($Test -and -not (& $Test)) { Warn "$id may need a restart of this window to show up." }
}

function Need-DotNetDesktop([int]$Major) {
    Need "Microsoft.DotNet.DesktopRuntime.$Major" {
        try { (& dotnet --list-runtimes 2>$null) -match "Microsoft\.WindowsDesktop\.App $Major\." } catch { $false }
    }
}

function Need-Ffmpeg { Need 'Gyan.FFmpeg' { [bool](Get-Command ffmpeg -ErrorAction SilentlyContinue) } }
function Need-Node { Need 'OpenJS.NodeJS.LTS' { (Test-Path 'C:\Program Files\nodejs\node.exe') } }

# Returns the full path of python.exe for a version like '3.14', installing it if missing.
function Need-Python([string]$Version) {
    $find = {
        $v = $Version -replace '\.', ''
        foreach ($c in @("C:\Python$v\python.exe", "$env:LOCALAPPDATA\Programs\Python\Python$v\python.exe", "$env:ProgramFiles\Python$v\python.exe")) {
            if (Test-Path $c) { return $c }
        }
        try { $p = & py "-$Version" -c "import sys;print(sys.executable)" 2>$null; if ($LASTEXITCODE -eq 0 -and $p) { $p.Trim() } } catch {}
    }
    $exe = & $find
    if (-not $exe) {
        Need "Python.Python.$Version" $null
        $exe = & $find
    }
    if (-not $exe) { throw "Python $Version did not install. Install it from python.org, then run SETUP again." }
    Ok "Python $Version at $exe"
    return $exe
}

# Makes .venv next to this project and installs requirements into it. Returns the venv python.
function New-Venv([string]$Python, [string[]]$PipArgs) {
    $venvPy = Join-Path $Here '.venv\Scripts\python.exe'
    if (-not (Test-Path $venvPy)) {
        Write-Host "   creating .venv ..."
        & $Python -m venv (Join-Path $Here '.venv') | Out-Host
    }
    & $venvPy -m pip install --upgrade pip --quiet | Out-Host
    if ($PipArgs) {
        Write-Host "   installing Python packages (can take a few minutes) ..."
        & $venvPy -m pip install @PipArgs | Out-Host
        if ($LASTEXITCODE -ne 0) { throw "pip install failed, see the messages above." }
    }
    Ok ".venv ready"
    return $venvPy
}

# Where: 'Desktop' or 'Startup' (runs when you sign in).
function New-Shortcut([string]$Name, [string]$Target, [string]$Arguments = '', [string]$Where = 'Desktop', [string]$Icon = '') {
    $dir = [Environment]::GetFolderPath($Where)
    $sh = New-Object -ComObject WScript.Shell
    $lnk = $sh.CreateShortcut((Join-Path $dir "$Name.lnk"))
    $lnk.TargetPath = $Target
    $lnk.Arguments = $Arguments
    $lnk.WorkingDirectory = $Here
    if ($Icon) { $lnk.IconLocation = $Icon }
    $lnk.Save()
    Ok "shortcut '$Name' on $Where"
}

function Done($text) {
    Write-Host "`nAll done. $text" -ForegroundColor Green
}
