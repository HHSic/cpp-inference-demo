# Downloads third-party dependencies, model weights and sample images.
# Nothing downloaded here is committed (see .gitignore).
#   powershell -ExecutionPolicy Bypass -File scripts\setup_deps.ps1
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
$root = Split-Path -Parent $PSScriptRoot

function Get-File($url, $dest) {
    if (Test-Path $dest) { Write-Host "skip (exists): $dest"; return }
    New-Item -ItemType Directory -Force (Split-Path -Parent $dest) | Out-Null
    Write-Host "download: $url"
    & curl.exe -fsSL -A 'cpp-inference-demo/1.0 (personal learning project)' -o $dest $url
    if ($LASTEXITCODE -ne 0) { Remove-Item -ErrorAction SilentlyContinue $dest; throw "download failed: $url" }
}

# 1) OpenCV 4.12.0 prebuilt for Windows (Apache 2.0). Self-extracting 7z archive.
$ocvVer = '4.12.0'
$ocvDir = Join-Path $root 'third_party\opencv'
if (-not (Test-Path (Join-Path $ocvDir 'build\OpenCVConfig.cmake'))) {
    $exe = Join-Path $root "third_party\opencv-$ocvVer-windows.exe"
    Get-File "https://github.com/opencv/opencv/releases/download/$ocvVer/opencv-$ocvVer-windows.exe" $exe
    Write-Host "extract: $exe"
    & $exe -o"$(Join-Path $root 'third_party')" -y | Out-Null
    Remove-Item $exe
}

# 2) YOLOX-S ONNX from OpenCV Zoo (Apache 2.0, trained on COCO 2017).
Get-File 'https://github.com/opencv/opencv_zoo/raw/main/models/object_detection_yolox/object_detection_yolox_2022nov.onnx' `
    (Join-Path $root 'models\yolox_s.onnx')

# 3) Sample images (public domain / CC0, Wikimedia Commons). See samples\SOURCES.md.
$commons = 'https://upload.wikimedia.org/wikipedia/commons/thumb'
$samples = [ordered]@{
    'bicycle_race.jpg' = "$commons/a/ad/Moscow_2025-08-10_bicycle_race%2C_riders-children_03.jpg/1280px-Moscow_2025-08-10_bicycle_race%2C_riders-children_03.jpg"
    'traffic.jpg'      = "$commons/9/9d/Moscow%2C_Smolenskaya_Square%2C_rear-end_collision%2C_June_2026_06.jpg/1280px-Moscow%2C_Smolenskaya_Square%2C_rear-end_collision%2C_June_2026_06.jpg"
    'bicycle_parade.jpg' = "$commons/8/8a/Moscow_bicycle_parade_2025-05-17_%28285%29.jpg/1280px-Moscow_bicycle_parade_2025-05-17_%28285%29.jpg"
}
foreach ($k in $samples.Keys) { Get-File $samples[$k] (Join-Path $root "samples\images\$k") }

Write-Host 'done.'
