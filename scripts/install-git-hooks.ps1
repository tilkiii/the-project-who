# Install the who?? git hooks (commit-msg, pre-push) into this clone.
# Git for Windows runs these POSIX sh hooks with its bundled shell.
$ErrorActionPreference = "Stop"
$root = (git rev-parse --show-toplevel).Trim()
$hooks = (git rev-parse --git-path hooks).Trim()
if (-not [System.IO.Path]::IsPathRooted($hooks)) { $hooks = Join-Path $root $hooks }
foreach ($hook in @("commit-msg", "pre-push")) {
    Copy-Item (Join-Path $root "scripts/git-hooks/$hook") (Join-Path $hooks $hook) -Force
    Write-Output "installed $(Join-Path $hooks $hook)"
}
