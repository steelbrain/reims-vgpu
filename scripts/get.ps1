# Downloads the newest prebuilt release of reims-ctl, the QEMU it runs included, into a folder of
# yours, and opens it. On x86-64 Windows 10 or 11, in PowerShell:
#
#   irm https://raw.githubusercontent.com/steelbrain/reims-vgpu/master/scripts/get.ps1 | iex
#   & ([scriptblock]::Create((irm https://raw.githubusercontent.com/steelbrain/reims-vgpu/master/scripts/get.ps1))) -Channel nightly
#
# -Channel nightly   the newest nightly release, in place of the weekly one (stable, the default);
#                    reims-ctl update then follows the nightlies too
# -Dir DIR           the folder it goes in, in place of %USERPROFILE%\reims-ctl
#
# It needs no administrator and writes only that folder. The archive is checked against the
# release's SHA256SUMS before it is unpacked. What reims-ctl doctor finds missing on this PC is
# listed, with what to do, and left to you. Where the folder holds a reims-ctl already, it runs that
# one's own update. To uninstall, delete the folder; docs/uninstall.md says where the VMs are.
#
# SmartScreen asks about an unsigned program that a browser downloaded; curl.exe marks no file as
# downloaded, so it doesn't ask about these. Smart App Control, where it is on, still blocks them.
param(
    [string]$Channel = "",
    [string]$Dir = (Join-Path $env:USERPROFILE "reims-ctl")
)
$ErrorActionPreference = "Stop"
$releases = if ($env:REIMS_CTL_RELEASES) { $env:REIMS_CTL_RELEASES } else { "https://github.com/steelbrain/reims-vgpu/releases" }
$curl = Join-Path $env:SystemRoot "System32\curl.exe"

function Say($m) { Write-Host "==> $m" -ForegroundColor White }
# A stop throws rather than exits: under `irm ... | iex`, exit would close the user's window.
function Die($m) { throw "get.ps1: $m" }
# curl.exe's output, its errors shown as they come.
function Get-Page($options) {
    $page = & $curl -fsS @options
    if ($LASTEXITCODE -ne 0) { Die "the download from GitHub failed (curl's own line above says why): check this PC's connection, then run this again" }
    return $page
}
# Runs the reims-ctl at $exe, whose words are UTF-8, with $arguments, and gives its lines.
function Get-Lines($exe, $arguments) {
    $was = [Console]::OutputEncoding
    try {
        [Console]::OutputEncoding = New-Object System.Text.UTF8Encoding $false
        return & $exe @arguments
    } finally { [Console]::OutputEncoding = $was }
}

if (-not [Environment]::Is64BitOperatingSystem -or $env:PROCESSOR_ARCHITECTURE -ne "AMD64") {
    Die "reims-ctl runs on x86-64 Windows, in the 64-bit PowerShell; this is $env:PROCESSOR_ARCHITECTURE"
}
if ($Channel -notin "", "stable", "nightly") { Die "-Channel is stable or nightly, not '$Channel'" }
if (-not (Test-Path $curl)) { Die "this Windows has no curl.exe, which Windows 10 has since 2018: update Windows, then run this again" }
$Dir = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Dir)
$ctl = Join-Path $Dir "bin\reims-ctl.exe"

if ((Test-Path -LiteralPath $ctl) -and (Test-Path -LiteralPath (Join-Path $Dir "VERSION"))) {
    Say "reims-ctl is in $Dir already: updating it"
    $arguments = @("update")
    if ($Channel) { $arguments += "--channel", $Channel }
    & $ctl @arguments
    if ($LASTEXITCODE -ne 0) { Die "the update failed; its own lines above say why" }
    return
}
if ((Test-Path -LiteralPath $Dir) -and (Get-ChildItem -LiteralPath $Dir -Force | Select-Object -First 1)) {
    Die "$Dir is there already and is not this script's: choose another folder with -Dir"
}
$other = Get-Command reims-ctl.exe -ErrorAction SilentlyContinue
if ($other) { Say "You have reims-ctl already, $($other.Source). It stays as it is, and shares its VMs with the one that comes now" }

$kind = if ($Channel -eq "nightly") { "nightly" } else { "weekly" }
if ($kind -eq "weekly") {
    # Where releases/latest redirects.
    $url = Get-Page @("-I", "-o", "NUL", "-w", "%{redirect_url}", "$releases/latest")
    $tag = ($url -split "/tag/")[-1]
    # The weekly release of 2026-12-22 has no reims-ctl-gui, so where no channel is asked for, the
    # newest nightly comes in its place, and reims-ctl update goes on to the next weekly one. This
    # line can go once a newer weekly release is out.
    if (-not $Channel -and $tag -like "2026-12-22.*") { $kind = "nightly" }
}
if ($kind -eq "nightly") {
    $feed = (Get-Page @("-L", "$releases.atom")) -join "`n"
    $tag = [regex]::Match($feed, "/releases/tag/(nightly-[0-9a-f.-]+)").Groups[1].Value
}
$version = $tag -replace "^nightly-", ""
if ($version -notmatch "^\d{4}-\d\d-\d\d\.[0-9a-f]{7}$") { Die "GitHub named no $kind release: try again later" }
$name = "reims-vgpu-$version-windows-x86_64"

# Beside the folder, so that the move into place is one rename.
$work = "$Dir.download-$PID"
New-Item -ItemType Directory -Force -Path $work | Out-Null
try {
    $line = Get-Page @("-L", "$releases/download/$tag/SHA256SUMS") | Where-Object { $_ -match "\s\*?$([regex]::Escape("$name.zip"))$" }
    if (-not $line) { Die "the release $tag has no archive for Windows ($name.zip)" }
    $sum = ($line -split "\s")[0]
    Say "Downloading reims-ctl $version, the newest $kind release"
    $zip = Join-Path $work "archive.zip"
    & $curl -fL --retry 3 --progress-bar -o $zip "$releases/download/$tag/$name.zip"
    if ($LASTEXITCODE -ne 0) { Die "the download from GitHub failed (curl's own line above says why): check this PC's connection, then run this again" }
    $got = (Get-FileHash -LiteralPath $zip -Algorithm SHA256).Hash
    if ($got -ne $sum) { Die "the download isn't the release's file: its SHA-256 is $got, and SHA256SUMS says $sum. Nothing was kept; run this again" }

    Say "Unpacking it into $Dir"
    # Not tar.exe, which can't open a path with a letter the PC's code page lacks.
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    try { [IO.Compression.ZipFile]::ExtractToDirectory($zip, $work) } catch {
        Die "the archive did not unpack: $($_.Exception.InnerException.Message)"
    }
    $new = Join-Path $work $name
    try { $ran = Get-Lines (Join-Path $new "bin\reims-ctl.exe") @("--version") } catch {
        Die "Windows doesn't let reims-ctl run, and nothing was kept: $($_.Exception.Message) If Smart App Control blocks it: https://github.com/steelbrain/reims-vgpu/blob/master/docs/known-issues.md"
    }
    if (-not $ran) { Die "reims-ctl $version doesn't run on this PC, and nothing was kept" }
    if ($Channel -eq "nightly") { Set-Content -LiteralPath (Join-Path $new "update-channel") -Value "nightly" -Encoding ASCII }
    if (Test-Path -LiteralPath $Dir) { Remove-Item -LiteralPath $Dir }
    Move-Item -LiteralPath $new -Destination $Dir
} finally {
    Remove-Item -LiteralPath $work -Recurse -Force -ErrorAction SilentlyContinue
}

# doctor fails where a check does, and says each in a line.
$lacks = @(Get-Lines $ctl @("doctor") | Where-Object { $_ -match "^FAIL" })
if ($lacks) {
    Say "A VM needs this from your PC first:"
    foreach ($l in $lacks) { Write-Host ("  - " + ($l -replace "^FAIL\s*", "")) }
}
Say "reims-ctl is in $Dir. In a terminal, run $ctl; its update command updates it"
$gui = Join-Path $Dir "bin\reims-ctl-gui.exe"
if ((Test-Path -LiteralPath $gui) -and [Environment]::UserInteractive -and -not $env:SSH_CONNECTION) {
    Say "Opening it. It's in your Start menu from now on"
    Start-Process -FilePath $gui
}
