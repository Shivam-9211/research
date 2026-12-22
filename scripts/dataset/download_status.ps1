. "$PSScriptRoot\download_common.ps1"
$settings = Get-DownloadSettings
$task = Get-DownloadTask
$info = Get-ScheduledTaskInfo -TaskName $TaskName -TaskPath '\'
$armed = Test-Path -LiteralPath (Join-Path $settings.Root 'armed')
$state = Get-Content -LiteralPath (Join-Path $settings.Root 'checkpoint.json') -Raw | ConvertFrom-Json
Write-Host "Task: $($task.State); Armed: $armed; Next recovery: $($info.NextRunTime)"
Write-Host "Root: $($settings.Root)"
Write-Host "Revision: $($state.revision)"
Write-Host "Log: $(Join-Path $settings.Root 'download.log')"
$state.files.PSObject.Properties | ForEach-Object {
    $entry = $_.Value
    $final = Join-Path $settings.Root ('archives\' + $entry.name)
    $file = Get-Item -LiteralPath ($final + '.part') -ErrorAction SilentlyContinue
    if (-not $file) { $file = Get-Item -LiteralPath $final -ErrorAction SilentlyContinue }
    $bytes = if ($file) { $file.Length } else { 0 }
    $status = if (-not $armed -and $entry.status -in @('downloading','retrying','verifying')) { 'paused' } else { $entry.status }
    [pscustomobject]@{
        Name = $entry.name
        Bytes = $bytes
        Expected = $entry.expected_size
        Percent = [math]::Round(100 * $bytes / $entry.expected_size, 5)
        Status = $status
        Retries = $entry.retry_count
        Error = $entry.latest_error
    }
} | Format-Table -AutoSize
