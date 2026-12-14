[CmdletBinding()]
param(
    [string]$Language = "auto",
    [string]$Replay,
    [switch]$Experimental,
    [switch]$Enhance,
    [switch]$Overlap
)

$ErrorActionPreference = "Stop"
$profileName = if ($Experimental -or $Overlap) { "experimental" } else { "stable" }
$values = @{
    LIVE_SUBTITLES_AMD_PROFILE = $profileName
    LIVE_SUBTITLES_VULKAN_LANGUAGE = $Language
    LIVE_SUBTITLES_VULKAN_PENDING = "1"
    LIVE_SUBTITLES_VULKAN_LEVELER = "1"
    LIVE_SUBTITLES_DIARIZATION = "1"
    LIVE_SUBTITLES_DIAR_MODE = "3"
    LIVE_SUBTITLES_VOICE_MEMORY = [string][int]($Experimental -or $Overlap)
    LIVE_SUBTITLES_OVERLAP = [string][int]$Overlap.IsPresent
    LIVE_SUBTITLES_ENHANCE = [string][int]$Enhance.IsPresent
}
$previous = @{}
foreach ($key in $values.Keys) {
    $previous[$key] = [Environment]::GetEnvironmentVariable($key)
    [Environment]::SetEnvironmentVariable($key, $values[$key])
}
try {
    Write-Host "AMD $profileName | language=$Language | overlap=$($Overlap.IsPresent) | enhance=$($Enhance.IsPresent)"
    if ($Replay) {
        $wav = (Resolve-Path -LiteralPath $Replay).Path
        $options = @("--packet-ms", "50", "--language", $Language)
        if ($Experimental) { $options += @("--rows", "--memory") }
        if ($Overlap) { $options += "--overlap" }
        if ($Enhance) { $options += "--enhance" }
        Push-Location $PSScriptRoot
        try {
            & ./.venv/Scripts/python.exe -X utf8 -m bench.replay_amd $wav @options
        }
        finally {
            Pop-Location
        }
    }
    else {
        & "$PSScriptRoot\run_vulkan.ps1"
    }
    if ($LASTEXITCODE -ne 0) { throw "AMD exit $LASTEXITCODE" }
}
finally {
    foreach ($key in $previous.Keys) {
        [Environment]::SetEnvironmentVariable($key, $previous[$key])
    }
}
