param(
    [string]$SherpaRoot = "C:\temp\sherpa-onnx-AMD"
)

$ErrorActionPreference = "Stop"

$build = Join-Path $SherpaRoot "build-directml"
$source = Join-Path $SherpaRoot "sherpa-onnx\python\sherpa_onnx"
$stage = Join-Path $PSScriptRoot ".native-amd"

$package = Join-Path $stage "sherpa_onnx"
$lib = Join-Path $package "lib"

New-Item -ItemType Directory -Force $lib | Out-Null

Copy-Item "$source\*.py" $package -Force

Copy-Item `
    "$build\lib\Release\_sherpa_onnx.cp313-win_amd64.pyd" `
    $lib -Force

Copy-Item "$build\bin\Release\onnxruntime.dll" $lib -Force
Copy-Item "$build\bin\Release\DirectML.dll" $lib -Force

$file = Join-Path $package "__init__.py"

$content = Get-Content -LiteralPath $file -Raw

$content = $content -replace '(?m)^[ \t]*(GenerationConfig|OfflineTtsSupertonicModelConfig),[ \t]*\r?\n', ''

Set-Content -LiteralPath $file `
    -Value $content -Encoding utf8 -NoNewline

Write-Host "AMD native package prepared successfully"
