param(
    [string]$DataRoot = (Join-Path $env:LOCALAPPDATA 'Research\MOSEv2'),
    [string]$Python = (Get-Command python.exe -ErrorAction Stop).Source
)
. "$PSScriptRoot\download_common.ps1"

$DataRoot = [IO.Path]::GetFullPath($DataRoot)
$Python = (Resolve-Path -LiteralPath $Python).Path
$pythonw = Join-Path (Split-Path $Python) 'pythonw.exe'
if (-not (Test-Path -LiteralPath $pythonw)) { throw "pythonw.exe missing beside $Python" }
& $Python -c 'import sys; assert sys.version_info >= (3, 10), "Python 3.10+ required"'
if ($LASTEXITCODE -ne 0) { throw 'Python preflight failed.' }

if (Test-Path -LiteralPath $SettingsPath) {
    $previous = Get-DownloadSettings
    if ($previous.Root -ne $DataRoot) { throw "Existing setup uses $($previous.Root). Preserve its state." }
}
New-Item -ItemType Directory -Force -Path $DataRoot, (Split-Path $SettingsPath) | Out-Null
$existing = Get-ScheduledTask -TaskName $TaskName -TaskPath '\' -ErrorAction SilentlyContinue
if ($existing) { Disable-Download -Settings @{Root = $DataRoot} }
$gate = Join-Path $DataRoot 'armed'
if (Test-Path -LiteralPath $gate) { Remove-Item -LiteralPath $gate -Force }

$worker = Join-Path $PSScriptRoot 'download_mosev2.py'
& $Python $worker --root $DataRoot --initialize
if ($LASTEXITCODE -ne 0) { throw "Checkpoint initialization failed; see $DataRoot\download.log" }

$sid = [Security.Principal.WindowsIdentity]::GetCurrent().User.Value
$arguments = '"' + $worker + '" --root "' + $DataRoot + '"'
$esc = { param($value) [Security.SecurityElement]::Escape($value) }
$pythonXml = & $esc $pythonw
$argumentsXml = & $esc $arguments
$workingXml = & $esc $RepoRoot
$start = (Get-Date).AddMinutes(1).ToString('yyyy-MM-ddTHH:mm:ss')

# InteractiveToken uses the existing standard user session and stores no password.
# Registration may reject the boot trigger under a non-admin account.
function Register-WorkerTask([bool]$Boot) {
    $bootXml = if ($Boot) { '<BootTrigger><Enabled>true</Enabled></BootTrigger>' } else { '' }
    $xml = @"
<?xml version="1.0" encoding="UTF-16"?>
<Task version="1.3" xmlns="http://schemas.microsoft.com/windows/2004/02/mit/task">
  <RegistrationInfo><Description>MOSEv2 revision-pinned download; explicit arm file required.</Description></RegistrationInfo>
  <Triggers>
    $bootXml
    <LogonTrigger><Enabled>true</Enabled><UserId>$sid</UserId></LogonTrigger>
    <TimeTrigger><Repetition><Interval>PT5M</Interval><StopAtDurationEnd>false</StopAtDurationEnd></Repetition><StartBoundary>$start</StartBoundary><Enabled>true</Enabled></TimeTrigger>
  </Triggers>
  <Principals><Principal id="Author"><UserId>$sid</UserId><LogonType>InteractiveToken</LogonType><RunLevel>LeastPrivilege</RunLevel></Principal></Principals>
  <Settings>
    <MultipleInstancesPolicy>IgnoreNew</MultipleInstancesPolicy>
    <DisallowStartIfOnBatteries>false</DisallowStartIfOnBatteries>
    <StopIfGoingOnBatteries>false</StopIfGoingOnBatteries>
    <AllowHardTerminate>true</AllowHardTerminate>
    <StartWhenAvailable>true</StartWhenAvailable>
    <RunOnlyIfNetworkAvailable>false</RunOnlyIfNetworkAvailable>
    <Enabled>false</Enabled>
    <Hidden>false</Hidden>
    <ExecutionTimeLimit>PT0S</ExecutionTimeLimit>
  </Settings>
  <Actions Context="Author"><Exec><Command>$pythonXml</Command><Arguments>$argumentsXml</Arguments><WorkingDirectory>$workingXml</WorkingDirectory></Exec></Actions>
</Task>
"@
    Register-ScheduledTask -TaskName $TaskName -TaskPath '\' -Xml $xml -Force -ErrorAction Stop | Out-Null
}

$bootRegistered = $true
try { Register-WorkerTask $true } catch {
    Write-Warning "Boot trigger registration failed ($($_.Exception.Message)); trying logon + periodic recovery."
    Register-WorkerTask $false
    $bootRegistered = $false
}
Disable-ScheduledTask -TaskName $TaskName -TaskPath '\' | Out-Null
@{ Root = $DataRoot; Python = $Python; TaskName = $TaskName; BootTrigger = $bootRegistered } |
    ConvertTo-Json | Set-Content -LiteralPath $SettingsPath -Encoding UTF8
Write-Host "Setup complete. Task disabled and no arm file. Data root: $DataRoot"
