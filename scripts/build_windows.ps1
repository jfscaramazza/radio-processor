$ErrorActionPreference = "Stop"

$RootDir = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
Set-Location $RootDir

if (-not (Test-Path ".venv\Scripts\python.exe")) {
    Write-Host "==> Creando entorno virtual .venv..."
    python -m venv .venv
}

Write-Host "==> Instalando dependencias..."
.\.venv\Scripts\pip install -r requirements.txt

$BinDir = Join-Path $RootDir "bin"
$FfmpegExe = Join-Path $BinDir "ffmpeg.exe"
$FfprobeExe = Join-Path $BinDir "ffprobe.exe"

if (-not ((Test-Path $FfmpegExe) -and (Test-Path $FfprobeExe))) {
    Write-Host "==> Descargando FFmpeg estático para Windows..."
    New-Item -ItemType Directory -Force -Path $BinDir | Out-Null
    $ZipPath = Join-Path $env:TEMP "ffmpeg-release-essentials.zip"
    $ExtractDir = Join-Path $env:TEMP "ffmpeg-extract"
    Invoke-WebRequest -Uri "https://www.gyan.dev/ffmpeg/builds/ffmpeg-release-essentials.zip" -OutFile $ZipPath
    if (Test-Path $ExtractDir) { Remove-Item -Recurse -Force $ExtractDir }
    Expand-Archive -Path $ZipPath -DestinationPath $ExtractDir -Force

    $FoundFfmpeg = Get-ChildItem -Path $ExtractDir -Recurse -Filter "ffmpeg.exe" | Select-Object -First 1
    $FoundFfprobe = Get-ChildItem -Path $ExtractDir -Recurse -Filter "ffprobe.exe" | Select-Object -First 1
    if (-not $FoundFfmpeg -or -not $FoundFfprobe) {
        throw "No se encontraron ffmpeg.exe y ffprobe.exe en el archivo descargado."
    }
    Copy-Item $FoundFfmpeg.FullName $FfmpegExe -Force
    Copy-Item $FoundFfprobe.FullName $FfprobeExe -Force
}

Write-Host "==> Empaquetando RadioProcessor.exe con PyInstaller..."
.\.venv\Scripts\pyinstaller --noconfirm --clean radio_processor.spec

$OutExe = Join-Path $RootDir "dist\RadioProcessor\RadioProcessor.exe"
if (-not (Test-Path $OutExe)) {
    throw "No se generó $OutExe"
}

Write-Host "==> Listo: $OutExe"
Write-Host "    Puedes comprimir la carpeta dist\RadioProcessor en un ZIP para distribuirla."
