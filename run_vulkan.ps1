$ErrorActionPreference = "Stop"

Set-Location $PSScriptRoot

$lab = "C:\temp\parakeet-vulkan-lab"

$env:LIVE_SUBTITLES_VULKAN_DLL = Join-Path $lab `
    "source\build-vulkan\RelWithDebInfo\parakeet.dll"

$env:LIVE_SUBTITLES_VULKAN_MODEL = Join-Path $lab `
    "models\nemotron-3.5-asr-streaming-0.6b-f16.gguf"

foreach ($file in @(
    $env:LIVE_SUBTITLES_VULKAN_DLL
    $env:LIVE_SUBTITLES_VULKAN_MODEL
)) {
    if (-not (Test-Path $file -PathType Leaf)) {
        throw "Missing file: $file"
    }
}

$env:LIVE_SUBTITLES_VULKAN = "1"
$env:PARAKEET_DEVICE = "Vulkan0"

try {
    & .\.venv\Scripts\python.exe `
        -X utf8 -u -m live_subtitles --settings

    Write-Host "Exit: $LASTEXITCODE"
}
finally {
    Remove-Item Env:\LIVE_SUBTITLES_VULKAN -ErrorAction SilentlyContinue
    Remove-Item Env:\LIVE_SUBTITLES_VULKAN_DLL -ErrorAction SilentlyContinue
    Remove-Item Env:\LIVE_SUBTITLES_VULKAN_MODEL -ErrorAction SilentlyContinue
    Remove-Item Env:\PARAKEET_DEVICE -ErrorAction SilentlyContinue
}
