param(
    [Parameter(Mandatory)]
    [ValidatePattern('^[0-9a-f]{40}$')]
    [string]$BaseSha
)

$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
Set-Location -LiteralPath $repo
$branch = 'research/mosev2-person-filter'
$ref = "refs/heads/$branch"
$folder = Join-Path $repo 'results\mosev2_person\full_processing'
$name = 'MOSEV2_FULL_RESULTS.md'
$destination = Join-Path $repo $name
$report = Join-Path $folder $name
$message = 'Record verified MOSEv2 full-training classification results'
function Get-Sha256([string]$Path) {
    $algorithm = [Security.Cryptography.SHA256]::Create()
    $stream = [IO.File]::OpenRead([IO.Path]::GetFullPath($Path))
    try {
        return [BitConverter]::ToString($algorithm.ComputeHash($stream)).Replace('-', '').ToLowerInvariant()
    } finally {
        $stream.Dispose()
        $algorithm.Dispose()
    }
}
$base = Get-Content -LiteralPath (Join-Path $folder 'complete.json') -Raw | ConvertFrom-Json
$digest = Get-Sha256 $report
if ($digest -cne $base.report_sha256) { throw 'Generated report checksum mismatch.' }
if ((git branch --show-current) -cne $branch) { throw "Publication requires the $branch branch." }

$env:GIT_TERMINAL_PROMPT = '0'
$env:GCM_INTERACTIVE = 'Never'
function Read-RemoteSha {
    $result = git ls-remote --exit-code --heads origin $ref
    if ($LASTEXITCODE -ne 0) { throw 'Could not verify the GitHub branch.' }
    return ($result -split '\s+')[0]
}
$remote = Read-RemoteSha
$head = git rev-parse HEAD
if ($LASTEXITCODE -ne 0) { throw 'Could not read the local commit.' }
if ($head -ceq $BaseSha) {
    if ($remote -cne $BaseSha) { throw 'The research branch advanced on GitHub. Report preserved locally.' }
    $staged = @(git diff --cached --name-only)
    if ($LASTEXITCODE -ne 0 -or @($staged | Where-Object { $_ -cne $name }).Count) {
        throw 'The index contains other changes. Report preserved locally.'
    }
    if (-not (Test-Path -LiteralPath $name)) {
        Copy-Item -LiteralPath $report -Destination $destination
    }
    if ((Get-Sha256 $destination) -cne $digest) {
        throw 'A different report exists in the working copy. Generated report preserved locally.'
    }
    git add -- $name
    if ($LASTEXITCODE -ne 0) { throw 'Could not stage the verified report.' }
    git commit --only -m $message -- $name
    if ($LASTEXITCODE -ne 0) { throw 'Could not commit the verified report.' }
    $head = git rev-parse HEAD
} else {
    $parent = git rev-parse 'HEAD^'
    $files = @(git diff-tree --no-commit-id --name-only -r HEAD)
    $title = git log -1 --format='%s'
    git diff --quiet HEAD -- $name
    if ($LASTEXITCODE -ne 0 -or $parent -cne $BaseSha -or $title -cne $message -or
        $files.Count -ne 1 -or $files[0] -cne $name -or
        (Get-Sha256 $destination) -cne $digest) {
        throw 'The checkout advanced independently. Generated report preserved locally.'
    }
}
if ($remote -cne $head) {
    if ($remote -cne $BaseSha) { throw 'The research branch advanced on GitHub. Report commit preserved locally.' }
    git -c credential.helper=manager -c credential.interactive=never push origin "HEAD:$ref"
    if ($LASTEXITCODE -ne 0) { throw 'Could not push the verified report commit.' }
}
if ((Read-RemoteSha) -cne $head) { throw 'GitHub did not confirm the report commit.' }
@{ sha = $head; branch = $branch; report_sha256 = $digest } |
    ConvertTo-Json | Set-Content -LiteralPath (Join-Path $folder 'published.json') -Encoding utf8
Write-Output "Verified full-run report commit on GitHub $head"
