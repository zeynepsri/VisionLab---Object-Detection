# Builds the desktop app (dist\VisionLab\VisionLab.exe) and, if Inno Setup is installed,
# the installer (dist\VisionLab-Setup-<version>.exe). Run from the project folder:
#   .\packaging\build.ps1
$ErrorActionPreference = "Stop"
$py = ".\.venv\Scripts\python.exe"
if (-not (Test-Path $py)) { $py = "python" }  # CI: dependencies installed globally

& $py -m pip install --quiet "pyinstaller>=6.10"
& $py packaging\make_icon.py
& $py -m PyInstaller packaging\visionlab.spec --noconfirm --clean --distpath dist --workpath build
if ($LASTEXITCODE -ne 0) { throw "PyInstaller failed" }

$version = (& $py -c "from utils.config import APP_VERSION; print(APP_VERSION)").Trim()
$iscc = @("$env:LOCALAPPDATA\Programs\Inno Setup 6\ISCC.exe",
          "${env:ProgramFiles(x86)}\Inno Setup 6\ISCC.exe",
          "$env:ProgramFiles\Inno Setup 6\ISCC.exe") | Where-Object { Test-Path $_ } | Select-Object -First 1
if ($iscc) {
    & $iscc "/DAppVersion=$version" packaging\installer.iss
    if ($LASTEXITCODE -ne 0) { throw "Inno Setup failed" }
    Write-Host "Installer: dist\VisionLab-Setup-$version.exe"
} else {
    Write-Host "App built: dist\VisionLab\VisionLab.exe (install Inno Setup 6 to also build the installer)"
}
