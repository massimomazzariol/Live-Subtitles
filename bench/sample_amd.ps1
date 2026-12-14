param([int[]]$Ids)
$ErrorActionPreference = 'Stop'
$gpu = Get-CimInstance Win32_PerfFormattedData_GPUPerformanceCounters_GPUProcessMemory
foreach ($id in $Ids) {
    $proc = Get-Process -Id $id
    $usage = $gpu | Where-Object Name -Like "pid_${id}_*" | Measure-Object DedicatedUsage -Sum
    "$id $($proc.WorkingSet64) $($proc.PrivateMemorySize64) $($usage.Sum)"
}
