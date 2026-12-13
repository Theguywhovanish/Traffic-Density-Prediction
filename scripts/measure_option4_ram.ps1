param(
    [ValidateSet('live', 'replay', 'batch', 'recovery')][string]$Scenario = 'replay',
    [int]$Minutes = 60,
    [int]$IntervalSeconds = 5,
    [string]$Output = "logs/option4-memory-$Scenario.csv"
)
Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
if ($Minutes -lt 1 -or $IntervalSeconds -lt 1) {
    throw 'Minutes and IntervalSeconds must be positive.'
}
$csvPath = [System.IO.Path]::GetFullPath($Output)
if (Test-Path -LiteralPath $csvPath) {
    throw "Capture already exists at $csvPath. Select a new output path."
}
[void][System.IO.Directory]::CreateDirectory([System.IO.Path]::GetDirectoryName($csvPath))
$deadline = [DateTimeOffset]::UtcNow.AddMinutes($Minutes)
$peak = 0L
$missing = 0
do {
    $sampleTime = [DateTimeOffset]::UtcNow.ToString('o')
    $wslProcess = @(Get-Process -Name VmmemWSL -ErrorAction SilentlyContinue)
    if ($wslProcess.Count -eq 0) {
        $missing++
    } else {
        $bytes = [long](($wslProcess | Measure-Object WorkingSet64 -Sum).Sum)
        $peak = [Math]::Max($peak, $bytes)
        $pods = (kubectl -n traffic-option4 top pods --no-headers 2>$null) -join ' | '
        $podCountersAvailable = $LASTEXITCODE -eq 0
        $windows = Get-CimInstance Win32_OperatingSystem
        [pscustomobject]@{
            timestamp_utc = $sampleTime
            scenario = $Scenario
            wsl_working_set_bytes = $bytes
            windows_free_bytes = [long]$windows.FreePhysicalMemory * 1024
            pod_counters_available = $podCountersAvailable
            pod_metrics = $pods
        } | Export-Csv -LiteralPath $csvPath -Append -NoTypeInformation
    }
    if ([DateTimeOffset]::UtcNow -lt $deadline) {
        Start-Sleep -Seconds $IntervalSeconds
    }
} while ([DateTimeOffset]::UtcNow -lt $deadline)
if ($peak -eq 0) { throw 'VmmemWSL was unavailable throughout the capture.' }
Write-Output ("WSL working-set peak {0:N3} GB. Missing samples {1}. Evidence {2}." -f ($peak / 1e9), $missing, $csvPath)
if ($peak -ge 9000000000) { exit 2 }
if ($missing -gt 0) { exit 3 }
