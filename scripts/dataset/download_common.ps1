$ErrorActionPreference = 'Stop'
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$SettingsPath = Join-Path $RepoRoot 'data\mosev2-control\settings.json'
$TaskName = 'Research-MOSEv2-Download'

function Get-DownloadSettings {
    if (-not (Test-Path -LiteralPath $SettingsPath)) {
        throw 'Run setup_download.ps1 first.'
    }
    Get-Content -LiteralPath $SettingsPath -Raw | ConvertFrom-Json
}

function Get-DownloadTask {
    Get-ScheduledTask -TaskName $TaskName -TaskPath '\' -ErrorAction Stop
}

function Get-RunningDownloadCount {
    # The task's State can report Disabled even while its existing instance exits.
    $scheduler = New-Object -ComObject 'Schedule.Service'
    $scheduler.Connect()
    $registered = $scheduler.GetFolder('\').GetTask($TaskName)
    $registered.GetInstances(0).Count
}

function Disable-Download {
    param($Settings)
    $gate = Join-Path $Settings.Root 'armed'
    if (Test-Path -LiteralPath $gate) { Remove-Item -LiteralPath $gate -Force }
    Disable-ScheduledTask -TaskName $TaskName -TaskPath '\' | Out-Null
    # Allow a worker to flush/checkpoint normally; a blocked network read can take 30s.
    $deadline = (Get-Date).AddSeconds(40)
    while ((Get-RunningDownloadCount) -gt 0 -and (Get-Date) -lt $deadline) {
        Start-Sleep -Seconds 1
    }
    if ((Get-RunningDownloadCount) -gt 0) {
        Stop-ScheduledTask -TaskName $TaskName -TaskPath '\'
        $deadline = (Get-Date).AddSeconds(10)
        while ((Get-RunningDownloadCount) -gt 0 -and (Get-Date) -lt $deadline) {
            Start-Sleep -Milliseconds 250
        }
        if ((Get-RunningDownloadCount) -gt 0) { throw 'Worker still running; task disabled and arm file removed.' }
    }
}

function Enable-Download {
    $settings = Get-DownloadSettings
    $null = Get-DownloadTask
    $gate = Join-Path $settings.Root 'armed'
    New-Item -ItemType File -Path $gate -Force | Out-Null
    try {
        Enable-ScheduledTask -TaskName $TaskName -TaskPath '\' | Out-Null
        if ((Get-RunningDownloadCount) -eq 0) {
            Start-ScheduledTask -TaskName $TaskName -TaskPath '\'
        }
    } catch {
        Remove-Item -LiteralPath $gate -Force -ErrorAction SilentlyContinue
        Disable-ScheduledTask -TaskName $TaskName -TaskPath '\' -ErrorAction SilentlyContinue | Out-Null
        throw
    }
    Write-Host 'MOSEv2 worker armed and scheduled. Use download_status.ps1 for progress.'
}
