. "$PSScriptRoot\download_common.ps1"
Disable-Download -Settings (Get-DownloadSettings)
Write-Host 'MOSEv2 paused. Automatic recovery disabled; partial files retained.'
