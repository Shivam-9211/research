param(
    [ValidateRange(1, 64)]
    [int]$Threads = 4,
    [ValidatePattern('^[0-9a-f]{40}$')]
    [string]$PublishBase
)

$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$python = Join-Path $repo '.venv-mosev2\Scripts\pythonw.exe'
$output = Join-Path $repo 'results\mosev2_person'
$task = 'Research-MOSEv2-Calibrated-Full'
if (-not (Test-Path -LiteralPath $python -PathType Leaf)) { throw 'The MOSEv2 CPU environment is missing.' }
if (-not (Test-Path -LiteralPath (Join-Path $output 'holdout_snapshot\sha256.json') -PathType Leaf)) {
    throw 'The verified, frozen holdout snapshot is missing.'
}
if (-not $PublishBase -and (Test-Path -LiteralPath (Join-Path $output 'full_processing\complete.json') -PathType Leaf)) {
    Write-Host 'The calibrated run already produced verified outputs.'
    return
}
$existing = Get-ScheduledTask -TaskName $task -TaskPath '\' -ErrorAction SilentlyContinue
$workerArguments = "-m scripts.dataset.run_mosev2_full --threads $Threads --scheduled-task $task"
if ($PublishBase) { $workerArguments += " --publish-base $PublishBase" }
if (-not $existing) {
    $sid = [Security.Principal.WindowsIdentity]::GetCurrent().User.Value
    $command = [Security.SecurityElement]::Escape($python)
    $arguments = [Security.SecurityElement]::Escape($workerArguments)
    $working = [Security.SecurityElement]::Escape($repo)
    $start = (Get-Date).AddMinutes(1).ToString('yyyy-MM-ddTHH:mm:ss')
    $xml = @"
<?xml version="1.0" encoding="UTF-16"?>
<Task version="1.3" xmlns="http://schemas.microsoft.com/windows/2004/02/mit/task">
  <RegistrationInfo><Description>Resume the frozen calibrated MOSEv2 CPU run until output verification completes.</Description></RegistrationInfo>
  <Triggers>
    <LogonTrigger><Enabled>true</Enabled><UserId>$sid</UserId></LogonTrigger>
    <TimeTrigger><Repetition><Interval>PT5M</Interval><StopAtDurationEnd>false</StopAtDurationEnd></Repetition><StartBoundary>$start</StartBoundary><Enabled>true</Enabled></TimeTrigger>
  </Triggers>
  <Principals><Principal id="Author"><UserId>$sid</UserId><LogonType>InteractiveToken</LogonType><RunLevel>LeastPrivilege</RunLevel></Principal></Principals>
  <Settings>
    <MultipleInstancesPolicy>IgnoreNew</MultipleInstancesPolicy>
    <DisallowStartIfOnBatteries>false</DisallowStartIfOnBatteries>
    <StopIfGoingOnBatteries>false</StopIfGoingOnBatteries>
    <StartWhenAvailable>true</StartWhenAvailable>
    <ExecutionTimeLimit>PT0S</ExecutionTimeLimit>
  </Settings>
  <Actions Context="Author"><Exec><Command>$command</Command><Arguments>$arguments</Arguments><WorkingDirectory>$working</WorkingDirectory></Exec></Actions>
</Task>
"@
    Register-ScheduledTask -TaskName $task -TaskPath '\' -Xml $xml -ErrorAction Stop | Out-Null
} elseif ($PublishBase) {
    $action = New-ScheduledTaskAction -Execute $python -Argument $workerArguments -WorkingDirectory $repo
    Set-ScheduledTask -TaskName $task -TaskPath '\' -Action $action | Out-Null
}
if ((Get-ScheduledTask -TaskName $task -TaskPath '\').State -eq 'Disabled') {
    Enable-ScheduledTask -TaskName $task -TaskPath '\' | Out-Null
}
Start-ScheduledTask -TaskName $task -TaskPath '\'
Get-ScheduledTask -TaskName $task -TaskPath '\' | Select-Object TaskName,State
