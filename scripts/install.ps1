# Installs reims-ctl, and the QEMU it runs, on Windows: what scripts/install-ctl.sh needs that
# Windows lacks, then that script, in MSYS2's CLANG64 shell.
#
#   powershell -ExecutionPolicy Bypass -File scripts\install.ps1 [-Yes] [-DryRun] [-Checkout DIR] [-Channel stable|development]
#   irm https://raw.githubusercontent.com/steelbrain/reims-vgpu/master/scripts/install.ps1 | iex
#
# On Windows 10 or 11 on x86-64, it:
#   1. installs MSYS2 (into C:\msys64) and Git for Windows with winget, where they are missing:
#      MSYS2's CLANG64 builds the library and QEMU, and reims-ctl runs Git's git;
#   2. turns on the Windows Hypervisor Platform, the optional feature VMs run on, where it is
#      off: that step alone runs as an administrator (Windows asks), and Windows needs a restart
#      before a VM starts;
#   3. checks that a standard user can create symbolic links, which QEMU's build does
#      (symlink-install-tree.py), and turns on Developer Mode where it cannot: that step alone
#      runs as an administrator (Windows asks), and no restart is needed;
#   4. clones the repository into DIR (default %USERPROFILE%\reims-vgpu, the stable channel's
#      master branch) where it is not run from a checkout of it. Run so again, it brings the
#      clone up to date where it has the channel's branch checked out with no changes of its own
#      and that branch's remote has its commit, saying the commit it moves from and the one it
#      moves to; else it says in one line why it builds the clone as it is. Run from a
#      checkout, it builds that checkout as it is;
#   5. runs scripts/install-ctl.sh there in MSYS2's CLANG64 shell, which installs CLANG64's
#      packages and rustup where they are missing, brings the clone up to date where step 4
#      says so (its --update, the pull reims-ctl update runs), builds the library and QEMU, and
#      installs QEMU, reims-ctl and reims-util in your profile (install-ctl.sh --help).
# Each step is skipped where its work is done, so a second run changes nothing it need not.
#
# -Yes      install what is missing without asking (install-ctl.sh --yes too)
# -DryRun   say what each step finds and would do, and change nothing
#
# REIMS_INSTALL_PRETEND_MISSING (msys2, git, whp, devmode, comma-separated) has the checks find
# those missing, for a dry run of the steps that install them on a machine that has them.
# REIMS_INSTALL_SKIP_HOST_CHECKS=1 skips step 2, the check of the Windows Hypervisor Platform
# and its turning on as an administrator, saying once that it skipped it; install-ctl.sh, which
# gets the variable too, then skips its own check of the platform. Steps 1, 3, 4 and 5 run as
# they do without it. VMs start only once the platform is on, which reims-ctl doctor checks.
param(
    [switch]$Yes,
    [switch]$DryRun,
    [string]$Checkout = "",
    [ValidateSet("stable", "development")][string]$Channel = "stable",
    [string]$Msys2 = "C:\msys64"
)
$ErrorActionPreference = "Stop"
$Repo = "https://github.com/steelbrain/reims-vgpu"

function Say($m) { Write-Host "==> $m" -ForegroundColor White }
function Warn($m) { Write-Host "warning: $m" -ForegroundColor Yellow }
# A stop throws rather than exits: under `irm ... | iex`, exit would close the user's window.
function Die($m) { throw "install.ps1: $m" }
function Ask($q) {
    if ($Yes) { return $true }
    $a = Read-Host "$q [Y/n]"
    return ($a -eq "" -or $a -match "^[yY]")
}
$pretend = @()
if ($env:REIMS_INSTALL_PRETEND_MISSING) { $pretend = $env:REIMS_INSTALL_PRETEND_MISSING.Split(",") | ForEach-Object { $_.Trim() } }
# Runs a step that changes the machine, or says it would.
function Step($what, [scriptblock]$do) {
    if ($DryRun) { Say "would $what"; return }
    Say $what
    & $do
}
# Runs the checkout's scripts/install-ctl.sh, its options $flags, in MSYS2's login shell $bash. The
# shell starts in the current directory (CHERE_INVOKING) and is given no path: one that cygpath
# prints comes back read in the console's code page, which makes other letters of any outside
# ASCII in a user's folder, and bash finds no such directory.
function Invoke-InstallCtl($bash, $checkout, $flags) {
    $env:CHERE_INVOKING = "1"
    Push-Location -LiteralPath $checkout
    try { & $bash -lc "scripts/install-ctl.sh$flags" } finally { Pop-Location }
}

if (-not [Environment]::Is64BitOperatingSystem -or $env:PROCESSOR_ARCHITECTURE -ne "AMD64") {
    Die "reims-ctl runs VMs on x86-64 Windows; this is $env:PROCESSOR_ARCHITECTURE"
}

# The folder of $dirs whose path has an apostrophe, the first: Rust can't build there on Windows,
# and install-ctl.sh refuses it ("paths"), which this asks before it installs anything.
function Get-ApostropheFolder($dirs) {
    return $dirs | Where-Object { $_ -and $_.Contains("'") } | Select-Object -First 1
}
$rustup = if ($env:RUSTUP_HOME) { $env:RUSTUP_HOME } else { Join-Path $env:USERPROFILE ".rustup" }
$cargo = if ($env:CARGO_HOME) { $env:CARGO_HOME } else { Join-Path $env:USERPROFILE ".cargo" }
$cache = if ($env:XDG_CACHE_HOME) { $env:XDG_CACHE_HOME } else { Join-Path $env:USERPROFILE ".cache" }
$refused = Get-ApostropheFolder @($rustup, $cargo, $cache, $env:CARGO_TARGET_DIR)
if ($refused) {
    Die "$refused has an apostrophe in its path, and Rust can't build there on Windows: use a prebuilt archive, which needs no build (https://github.com/steelbrain/reims-vgpu/releases), or run this as a Windows user whose folder has no apostrophe"
}

# 1. MSYS2 and Git, with winget.
$bash = Join-Path $Msys2 "usr\bin\bash.exe"
$haveMsys2 = (Test-Path $bash) -and -not ($pretend -contains "msys2")
$gitCmd = Get-Command git.exe -ErrorAction SilentlyContinue
$haveGit = ($null -ne $gitCmd) -and ($gitCmd.Source -notlike "$Msys2*") -and -not ($pretend -contains "git")
foreach ($p in @(@{ name = "MSYS2"; id = "MSYS2.MSYS2"; have = $haveMsys2; elsewhere = ". If MSYS2 is installed already, in another folder than $Msys2, give that folder with -Msys2" }, @{ name = "Git for Windows"; id = "Git.Git"; have = $haveGit })) {
    if ($p.have) { Say "$($p.name) is installed"; continue }
    if (-not $DryRun -and -not (Get-Command winget.exe -ErrorAction SilentlyContinue)) {
        Die "$($p.name) is missing, and winget, which installs it, is too. A Windows you signed in to for the first time a moment ago may not have winget yet, and this adds it: Add-AppxPackage -RegisterByFamilyName -MainPackage Microsoft.DesktopAppInstaller_8wekyb3d8bbwe. Else install App Installer from the Microsoft Store, or $($p.name) yourself. Then run this again"
    }
    if (-not $DryRun -and -not (Ask "Install $($p.name) with winget?")) { Die "install $($p.name) ($($p.id)), then run this again" }
    # From winget's own source, as winget's documentation installs Git.Git: without --source,
    # winget searches every source it has, the Microsoft Store's too.
    Step "install $($p.name): winget install --id $($p.id) -e --source winget" {
        winget install --id $p.id -e --source winget --accept-source-agreements --accept-package-agreements
        if ($LASTEXITCODE -ne 0) { Die "winget could not install $($p.name) (exit $LASTEXITCODE; its own lines above say why)$($p.elsewhere)" }
    }
}
if (-not $DryRun) {
    # The PATH winget's installers set, for git in this window.
    $env:Path = [Environment]::GetEnvironmentVariable("Path", "Machine") + ";" + [Environment]::GetEnvironmentVariable("Path", "User")
    if (-not (Test-Path $bash)) { Die "MSYS2 is not in $Msys2 (no $bash): give its folder with -Msys2" }
}

# 2. The Windows Hypervisor Platform, unless REIMS_INSTALL_SKIP_HOST_CHECKS=1 skips the step.
# Win32_OptionalFeature answers without an administrator's rights: InstallState 1 is on.
$skipHostChecks = $env:REIMS_INSTALL_SKIP_HOST_CHECKS -eq "1"
$whp = if ($skipHostChecks) { $null } else { (Get-CimInstance Win32_OptionalFeature -Filter "Name='HypervisorPlatform'").InstallState }
if ($pretend -contains "whp") { $whp = 2 }
$restart = $false
if ($skipHostChecks) {
    Say "REIMS_INSTALL_SKIP_HOST_CHECKS=1: skipping step 2, the check of the Windows Hypervisor Platform, which VMs run on; reims-ctl doctor checks it"
} elseif ($whp -eq 1) {
    Say "The Windows Hypervisor Platform is on"
} else {
    if (-not $DryRun -and -not (Ask "Turn on the Windows Hypervisor Platform, which VMs run on? Windows asks for an administrator, and needs a restart after")) {
        Warn "VMs don't start until the Windows Hypervisor Platform is on: turn it on in Windows Features (optionalfeatures), then restart"
    } else {
        Step "turn on the Windows Hypervisor Platform, as an administrator: Enable-WindowsOptionalFeature -Online -FeatureName HypervisorPlatform -All -NoRestart" {
            # Only this step runs elevated; declining Windows' prompt leaves the feature off and
            # the install going on.
            try {
                $p = Start-Process powershell.exe -Verb RunAs -Wait -PassThru -ArgumentList @(
                    "-NoProfile", "-Command",
                    "try { Enable-WindowsOptionalFeature -Online -FeatureName HypervisorPlatform -All -NoRestart -ErrorAction Stop | Out-Null; exit 0 } catch { exit 1 }")
                $script:restart = ($p.ExitCode -eq 0)
            } catch {
                $script:restart = $false
            }
            if (-not $script:restart) {
                Warn "the Windows Hypervisor Platform is still off, and VMs don't start until it is on: turn it on in Windows Features (optionalfeatures), then restart"
            }
        }
    }
}

# 3. Developer Mode, or an elevated shell, which QEMU's build needs to create symbolic links:
# symlink-install-tree.py calls os.symlink() for every installed file, and Windows lets a
# standard user make symbolic links only with Developer Mode on. A test link says whether this
# process may make one (New-Item's own check refuses non-elevated shells even with Developer
# Mode on, so the probe is mklink in a scratch folder). Windows' cmd is named by its path: with
# MSYS2's usr\bin first on the PATH, as in its shells, cmd is a shell script of MSYS2's.
function Test-CanSymlink {
    $dir = Join-Path ([IO.Path]::GetTempPath()) ("reims-install-link-" + [Guid]::NewGuid().ToString("N"))
    try {
        New-Item -ItemType Directory -Path $dir -Force -ErrorAction Stop | Out-Null
        Set-Content -LiteralPath (Join-Path $dir "target") -Value "probe" -ErrorAction Stop
        Push-Location -LiteralPath $dir
        try { & "$env:SystemRoot\System32\cmd.exe" /c "mklink link target >nul 2>&1" } finally { Pop-Location }
        return ($LASTEXITCODE -eq 0) -and (Test-Path -LiteralPath (Join-Path $dir "link"))
    } catch {
        return $false
    } finally {
        Remove-Item -LiteralPath $dir -Recurse -Force -ErrorAction SilentlyContinue
    }
}
$canSymlink = if ($pretend -contains "devmode") { $false } else { Test-CanSymlink }
if ($canSymlink) {
    Say "Symbolic links can be created (Developer Mode is on, or this shell is elevated)"
} else {
    if (-not $DryRun -and -not (Ask "Turn on Developer Mode, which QEMU's build needs to create symbolic links? Windows asks for an administrator")) {
        Die "Developer Mode is off, and QEMU's build needs symbolic links: turn on Developer Mode in Settings > System > For developers (or run this installer from an administrator's PowerShell), then run this again"
    } else {
        Step "turn on Developer Mode, as an administrator: set AllowDevelopmentWithoutDevLicense to 1 under HKLM:\SOFTWARE\Microsoft\Windows\CurrentVersion\AppModelUnlock" {
            $ok = $false
            try {
                $p = Start-Process powershell.exe -Verb RunAs -Wait -PassThru -ArgumentList @(
                    "-NoProfile", "-Command",
                    "try { if (-not (Test-Path 'HKLM:\SOFTWARE\Microsoft\Windows\CurrentVersion\AppModelUnlock')) { New-Item -Path 'HKLM:\SOFTWARE\Microsoft\Windows\CurrentVersion\AppModelUnlock' -Force -ErrorAction Stop | Out-Null }; New-ItemProperty -Path 'HKLM:\SOFTWARE\Microsoft\Windows\CurrentVersion\AppModelUnlock' -Name AllowDevelopmentWithoutDevLicense -Value 1 -PropertyType DWord -Force -ErrorAction Stop | Out-Null; exit 0 } catch { exit 1 }")
                $ok = ($p.ExitCode -eq 0)
            } catch {
                $ok = $false
            }
            if (-not $ok) {
                Die "could not turn on Developer Mode: turn it on in Settings > System > For developers (or run this installer from an administrator's PowerShell), then run this again"
            }
            if (-not (Test-CanSymlink)) {
                Die "Developer Mode was turned on, but this shell still cannot create symbolic links: open a new PowerShell window and run this again"
            }
        }
    }
}

# 4. The checkout: this script's own, else a clone, which a run from no checkout (irm ... | iex)
# brings up to date where it can.
#
# Test-CloneUpdate DIR BRANCH DRY: whether install-ctl.sh is to run with --update, the pull
# reims-ctl update runs, in DIR, a checkout this script does not run from, saying why in one
# line. It is where DIR has BRANCH, the channel's branch, checked out with no changes of its own,
# and the remote branch BRANCH tracks has its commit: --update then fast-forwards it, puts back
# the committed Cargo.lock and fetches vendor/qemu at the commit DIR names. Elsewhere DIR is
# built as it is. The Cargo.lock the build rewrites (cargo adds the git sources the committed
# one leaves out) is no change of the user's, and neither is vendor/qemu at another commit or
# with files git does not track, which the update's fetch moves past. A dry run (DRY) reads the
# remote branch with ls-remote, which moves no ref.
function Test-CloneUpdate($dir, $branch, $dry) {
    # git says why it fails on stderr, which Windows PowerShell turns into errors where it is
    # redirected: here they stop nothing, and each git's exit code is read instead.
    $ErrorActionPreference = "Continue"
    $as = "building it as it is"
    if (-not (Get-Command git -ErrorAction SilentlyContinue)) {
        Say "There is no git to read $dir with yet: $as"
        return $false
    }
    $head = git -C $dir symbolic-ref -q --short HEAD 2>$null
    if ($head -ne $branch) {
        $on = if ($head) { $head } else { "no branch" }
        $channel = if ($branch -eq "master") { "stable" } else { $branch }
        Say "$dir is on $on, not ${branch}: $as (reims-ctl update --channel $channel switches it to $branch)"
        return $false
    }
    $changes = @(git -C $dir status --porcelain --ignore-submodules=all 2>$null | Where-Object { $_ -notmatch '^.. Cargo\.lock$' })
    $read = $LASTEXITCODE -eq 0
    $qemu = Join-Path $dir "vendor\qemu"
    if ($read -and (Test-Path (Join-Path $qemu ".git"))) {
        $changes += @(git -C $qemu status --porcelain --untracked-files=no 2>$null)
        $read = $LASTEXITCODE -eq 0
    }
    $old = git -C $dir rev-parse HEAD 2>$null
    if (-not $read -or -not $old) {
        Say "git cannot read $dir's state: $as"
        return $false
    }
    if ($changes.Count -gt 0) {
        Say "$dir has changes of its own, which git status lists: $as"
        return $false
    }
    $remote = git -C $dir config "branch.$branch.remote" 2>$null
    $merge = git -C $dir config "branch.$branch.merge" 2>$null
    $upref = git -C $dir rev-parse --symbolic-full-name ($branch + '@{u}') 2>$null
    if (-not $remote -or $remote -eq "." -or -not $merge -or -not $upref) {
        Say "$dir's $branch tracks no remote branch: $as"
        return $false
    }
    if ($dry) {
        $lines = @(git -C $dir ls-remote $remote $merge 2>$null)
        $new = if ($LASTEXITCODE -eq 0 -and $lines.Count -gt 0) { ($lines[0] -split "\s+")[0] } else { "" }
    } else {
        git -C $dir fetch -q $remote "+${merge}:$upref" 2>$null | Out-Null
        $new = if ($LASTEXITCODE -eq 0) { git -C $dir rev-parse $upref 2>$null } else { "" }
    }
    if (-not $new) {
        Say "Could not fetch $branch from ${remote}: $as"
        return $false
    }
    $o = $old.Substring(0, 10)
    $n = $new.Substring(0, 10)
    if ($new -eq $old) {
        Say "$dir is up to date: $branch is at $o, as $remote's is"
        return $true
    }
    if ($dry) {
        Say "$dir's $branch is at $o, and $remote's at ${n}: the install would bring it to $n where that is a fast-forward"
        return $true
    }
    git -C $dir merge-base --is-ancestor $old $new 2>$null | Out-Null
    if ($LASTEXITCODE -ne 0) {
        Say "$dir's $branch has commits $remote's lacks: $as"
        return $false
    }
    Say "Bringing $dir up to date: $branch moves from $o to $n"
    return $true
}

# Whether the build takes the path $path: QEMU's refuses one that holds a space, and some of its
# programs read their arguments in Windows' code page, so one with a letter that page lacks names
# another folder there; and Rust can't build in one with an apostrophe (scripts/install-ctl.sh,
# "paths").
function Test-BuildPath($path) {
    if ($path -match "[\s']") { return $false }
    $page = [int](Get-ItemProperty "HKLM:\SYSTEM\CurrentControlSet\Control\Nls\CodePage").ACP
    $encoding = [Text.Encoding]::GetEncoding($page)
    return [string]::Equals($encoding.GetString($encoding.GetBytes($path)), $path, [StringComparison]::Ordinal)
}
# Makes the folder $dir, or takes one that is there, as the user's alone: at the drive's root,
# where the checkout goes when it cannot be in the user's folder, Windows lets every user of the
# computer change what is in a new folder, and the build runs what is in this one. The folder of
# another user's is refused.
function Protect-Folder($dir) {
    $me = [Security.Principal.WindowsIdentity]::GetCurrent().User.Value
    if (Test-Path -LiteralPath $dir) {
        # A folder an administrator's window made is the Administrators' (S-1-5-32-544).
        $owner = (Get-Acl -LiteralPath $dir).GetOwner([Security.Principal.SecurityIdentifier]).Value
        if (@($me, "S-1-5-32-544") -notcontains $owner) { Die "$dir is another user's folder: give one of your own with -Checkout" }
    } else {
        New-Item -ItemType Directory -Path $dir | Out-Null
    }
    & (Join-Path $env:SystemRoot "System32\icacls.exe") $dir /inheritance:r /grant:r "*${me}:(OI)(CI)F" "*S-1-5-32-544:(OI)(CI)F" "*S-1-5-18:(OI)(CI)F" | Out-Null
    if ($LASTEXITCODE -ne 0) { Die "could not make $dir yours alone (icacls, exit $LASTEXITCODE)" }
}

$here = if ($PSScriptRoot) { Split-Path -Parent $PSScriptRoot } else { "" }
$fromCheckout = $here -and (Test-Path (Join-Path $here "scripts\install-ctl.sh"))
# A user's folder can have a path QEMU's build does not take (C:\Users\First Last): there the
# default is reims-vgpu at the system drive's root, which a user may make a folder in without an
# administrator.
$atRoot = $false
if ($Checkout -eq "") {
    if ($fromCheckout) { $Checkout = $here }
    else {
        $Checkout = Join-Path $env:USERPROFILE "reims-vgpu"
        if (-not (Test-BuildPath $Checkout)) {
            $Checkout = Join-Path "$env:SystemDrive\" "reims-vgpu"
            $atRoot = $true
            Say "Your user folder's path has a space, an apostrophe or a letter that the build can't take: the checkout goes in $Checkout"
        }
    }
}
if (-not (Test-BuildPath $Checkout)) {
    Die "$Checkout has a space, an apostrophe or a letter in its path that the build can't take: give another folder with -Checkout, such as $(Join-Path "$env:SystemDrive\" "reims-vgpu")"
}
if ($atRoot) { Step "make $Checkout yours alone" { Protect-Folder $Checkout } }
$branch = if ($Channel -eq "development") { "development" } else { "master" }
$update = $false
if (Test-Path (Join-Path $Checkout "scripts\install-ctl.sh")) {
    if ($fromCheckout) {
        Say "The checkout is $Checkout; run from a checkout, this builds it as it is (reims-ctl update brings it up to date)"
    } else {
        Say "The checkout is $Checkout"
        $update = Test-CloneUpdate $Checkout $branch $DryRun.IsPresent
    }
} else {
    if ((Test-Path $Checkout) -and (Get-ChildItem $Checkout -Force | Select-Object -First 1)) { Die "$Checkout is not empty and holds no checkout: give another folder with -Checkout" }
    Step "clone $Repo ($branch) into $Checkout" {
        git clone -b $branch $Repo $Checkout
        if ($LASTEXITCODE -ne 0) { Die "git clone failed (exit $LASTEXITCODE)" }
    }
}

# 5. install-ctl.sh in CLANG64: a login shell, which puts CLANG64's tools first on PATH, in the
# checkout (CHERE_INVOKING). MSYS2's packages come up to date first, as MSYS2 asks before any
# install: a new MSYS2 holds the package lists of the day its archive was made, whose packages its
# mirrors drop. Twice: an update that replaces pacman or MSYS2's runtime ends every MSYS2 program,
# and the second run does the rest. So only the second run's failure is one, such as a mirror that
# doesn't answer, and the install goes on after it: what is installed may do, and install-ctl.sh
# installs what is missing.
$env:MSYSTEM = "CLANG64"
$env:CHERE_INVOKING = "1"
Step "bring MSYS2's packages up to date: pacman -Syuu, twice" {
    foreach ($i in 1, 2) { & $bash -lc "pacman -Syuu --noconfirm" }
    if ($LASTEXITCODE -ne 0) { Warn "pacman -Syuu failed (exit $LASTEXITCODE; its own lines above say why), so MSYS2's packages are not up to date. The install goes on with them as they are. If it stops at a package, run this again: a mirror of MSYS2's can be slow or down for a while" }
}
$flags = if ($Yes) { " --yes" } else { "" }
if ($update) { $flags += " --update" }
Step "run scripts/install-ctl.sh$flags in MSYS2's CLANG64 shell, in $Checkout" {
    Invoke-InstallCtl $bash $Checkout $flags
    if ($LASTEXITCODE -ne 0) { Die "scripts/install-ctl.sh failed (exit $LASTEXITCODE)" }
}
if ($DryRun) { return }
Write-Host ""
# install-ctl.sh's cargo install put reims-ctl in Cargo's bin, which rustup put on the user's PATH,
# which a new window has; or, where CARGO_INSTALL_ROOT names a folder, in that one's bin, which
# nothing of rustup's puts there.
if ($env:CARGO_INSTALL_ROOT) {
    $bin = Join-Path $env:CARGO_INSTALL_ROOT "bin"
    Write-Host "reims-ctl is installed in $bin, CARGO_INSTALL_ROOT's bin, which is on no PATH rustup set: add it to your PATH (Windows' 'Edit environment variables for your account'), then open a new PowerShell or Windows Terminal window and run reims-ctl. Until then, run it by its full path, $(Join-Path $bin "reims-ctl.exe")." -ForegroundColor Green
} else {
    Write-Host "reims-ctl is installed. Open it from the Start menu, or run reims-ctl in a new PowerShell or Windows Terminal window." -ForegroundColor Green
}
if ($restart) {
    Warn "restart Windows before you start a VM: the Windows Hypervisor Platform, which VMs run on, turns on at the restart"
}
