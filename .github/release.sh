#!/usr/bin/env bash
#
# The steps of the release workflow (.github/workflows/release.yml) that are more than a command:
#
#   .github/release.sh version
#       HEAD's version: its committer date in UTC and the first 7 characters of its hash,
#       2026-12-05.c5bc54c, as reims-ctl's build reads it (crates/reims-ctl/src/build_version.rs).
#   .github/release.sh install
#       scripts/install-ctl.sh --yes, as a user installs reims-vgpu, into the directories the
#       environment names, with a stand-in for sudo first on the PATH that tells what it is asked:
#       the install may have sudo install its packages, which it says first, and nothing else. On
#       Windows it must have made the shortcut that a user finds in the Start menu; then
#       scripts/install.ps1's dry run, where symbolic links can be made and where they cannot
#       (Developer Mode off).
#   .github/release.sh package PLATFORM VERSION STAGE OUT
#       The archive of what scripts/install-ctl.sh installed into STAGE (its XDG_DATA_HOME is
#       STAGE/data, its CARGO_INSTALL_ROOT STAGE/cargo), written into OUT as
#       reims-vgpu-VERSION-PLATFORM.tar.gz, or .zip on Windows; prints the archive's path. Beside
#       the programs it holds the guest's side that reims-ctl embeds, at their paths in this
#       checkout (GUEST_FILES): the guest's kext sets and the device's option ROM, with their
#       records. On Windows it has the program a person opens at its top (OPENER), built here.
#   .github/release.sh check ARCHIVE PLATFORM VERSION
#       Unpacks ARCHIVE into an empty directory and checks it there, with no install and no
#       checkout. First what it holds: on Linux, that each of its ELF files loads on this host,
#       every library, version and symbol it names bound (ldd -r), needs no glibc newer than
#       GLIBC_FLOOR and no glib newer than GLIB_FLOOR, and names only libraries that every distribution has (LINUX_LIBRARIES);
#       on a Mac, that each of its programs and libraries names only macOS's own libraries and the
#       archive's; on
#       Windows, that the program to open is at its top (OPENER); on
#       every platform, that the guest's files are the bytes its reims-ctl embeds, and that the
#       list of Rust crates names each its programs were compiled from. Then it runs it: each
#       program's version, QEMU's, and a VM's QEMU command (on x86-64 hosts) or doctor's QEMU line
#       (on arm64 hosts, whose VMs are made from an IPSW).
#   .github/release.sh routes ARCHIVE PLATFORM VERSION STAGE
#       This commit built as a user builds it, with no version given, so each build reads it from
#       git: by scripts/install-ctl.sh --skip-qemu, keeping the QEMU STAGE holds, and then by that
#       install's `reims-ctl update`, in folders whose name has a space, an apostrophe and a letter
#       outside ASCII, as a user's name can bring them. Their reims-ctl must print ARCHIVE's
#       version line, VERSION's, and neither may run sudo.
#   .github/release.sh repository REPO DIR
#       Copies into DIR what a release carries of Reims OS's packages, from REPO,
#       os/build-pkgs.sh's repository, checked against its SHA256SUMS: the three packages, and the
#       database that names them, reimsos.db with reimsos.files, by which installed systems update
#       (os/pkg/reimsos-settings/reimsos-channel). Stops where one has a name GitHub would change:
#       pacman asks for the name the database gives.
#   .github/release.sh weekly-due NOW < LISTING
#       Whether a weekly release is due at NOW (seconds since the epoch), true or false: on a Monday
#       in UTC, and on any day once the newest weekly in LISTING, `gh release list --json
#       tagName,isPrerelease,isDraft,publishedAt`, was published more than 7 days before, so a week
#       whose Monday run failed still gets one. Whether master's head has it already is the
#       workflow's check, by its tag.
#   .github/release.sh nightly-out NOW < LISTING
#       Whether LISTING has a nightly published on NOW's day in UTC (seconds since the epoch), true
#       or false: whether the day's second scheduled run has nothing to make up for.
#   .github/release.sh prune-selftest
#       The nightlies prune deletes, the last weekly, weekly-due and nightly-out on listings of
#       weeklies and nightlies of every kind, against their answers, in which runs publish makes a
#       release, and what it says of
#       GitHub's refusal on a repository whose workflow files moved and on one where they did not.
#   .github/release.sh publish nightly|weekly VERSION COMMIT DIR [--dry-run]
#       Publishes the release of COMMIT with the files in DIR (the four archives, Reims OS's ISO,
#       package list and packages where its jobs passed, and SHA256SUMS over them): the nightly,
#       tagged nightly-VERSION and marked as a pre-release, or the weekly, tagged VERSION, marked as
#       the latest release, with GitHub's notes since the last weekly after its own. Its own have a
#       word on Reims OS's files or, without them, that its jobs failed. Where GitHub refuses it
#       because master's workflow files changed since the run began, says so. With --dry-run, prints
#       the command instead.
#   .github/release.sh prune VERSION [--dry-run]
#       Deletes, with their tags, the nightly releases published more than 7 days before, keeping
#       nightly-VERSION, the nightly of master's head. With --dry-run, prints them instead.
#   .github/release.sh rehearse VERSION COMMIT DIR
#       A publish done for real and read back, only in the workflow's run on a push to
#       steelbrain/release-rehearsal: the release rehearsal-VERSION of COMMIT, a pre-release with
#       the files in DIR (as publish takes them) and the nightly's notes; then that it is a
#       pre-release, holds those files at their sizes, its tag is at COMMIT, and the smallest
#       archive, downloaded from it, has the SHA-256 SHA256SUMS lists.
#   .github/release.sh rehearsal-cleanup VERSION
#       Deletes the release rehearsal-VERSION and its tag, where they exist, in that same run
#       alone, and reads back that neither does.
#
# A platform is install-ctl.sh's: linux-x86_64, linux-arm64, macos-arm64 or windows-x86_64.
# publish and prune change GitHub's releases only in the workflow's run on its schedule, on
# master (GITHUB_EVENT_NAME and GITHUB_REF, which GitHub sets), and publish in an extra release's too,
# a push to steelbrain/release-now; those runs' steps alone run them without
# --dry-run; anywhere else they stop before any change. rehearse and rehearsal-cleanup change them
# only in its run on a push to steelbrain/release-rehearsal, and stop anywhere else. A rehearsal's
# tag, rehearsal-VERSION, is neither a weekly's nor a nightly's, so prune and the weekly's notes
# never take it.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# A weekly's tag is the version; a nightly's is the version after `nightly-`.
VERSION_RE='[0-9]{4}-[0-9]{2}-[0-9]{2}\.[0-9a-f]{7}'
# The newest glibc a Linux archive may need: Ubuntu 24.04's, the oldest system the archives are
# known to run on. release.yml builds them on Debian 13, whose glibc is 2.41, and names its image by
# its digest: the programs take no symbol of glibc newer than this.
GLIBC_FLOOR=2.39
# The newest glib whose functions a Linux archive may call: Ubuntu 24.04's. glib gives its symbols no
# versions, so a program that calls a newer one loads nowhere older, and only its start says so.
GLIB_FLOOR=2.80
# The libraries a Linux archive's programs may name, which a user's distribution gives them: Debian
# 13, Arch Linux and Fedora 44 each have every one, under this name (their package lists of
# 2026-12-23), and so do openSUSE (Tumbleweed and Leap 16.0) and Ubuntu 24.04 (2026-12-24). A name
# goes in only once a program built on Debian 13 is seen to load it on all of them. The archive's
# QEMU named libbz2.so.1.0, which Fedora calls libbz2.so.1, and libncursesw.so.6, whose symbols have
# other versions on openSUSE, and did not start there.
LINUX_LIBRARIES=(ld-linux-x86-64.so.2 ld-linux-aarch64.so.1 libX11.so.6 libasound.so.2 libc.so.6
  libcairo.so.2 libepoxy.so.0 libfdt.so.1 libgbm.so.1 libgcc_s.so.1 libgdk-3.so.0
  libgdk_pixbuf-2.0.so.0 libgio-2.0.so.0 libglib-2.0.so.0 libgmodule-2.0.so.0 libgnutls.so.30
  libgobject-2.0.so.0 libgtk-3.so.0 libm.so.6 libpipewire-0.3.so.0
  libpixman-1.so.0 libpng16.so.16 libpulse.so.0 libseccomp.so.2 libslirp.so.0
  libspice-server.so.1 libudev.so.1 libusb-1.0.so.0 libxkbcommon.so.0 libz.so.1
  libzstd.so.1)
# What an archive carries of the guest's side, at its path in the checkout: the kext sets
# reims-ctl adds to an x86-64 VM's OpenCore image and to an arm64 VM's Ambrosia bundle, and the
# device's option ROM, each with the record of what it was built from. reims-ctl embeds each
# (crates/reims-ctl/src/prebuilt.rs); the archive gives them as files, of its own build.
GUEST_FILES=(guest/prebuilt guest/prebuilt-arm64e firmware/prebuilt/ReimsGraphics.rom
  firmware/prebuilt/ReimsGraphics.toml)
# The program at the top of the Windows archive, which opens bin/reims-ctl-gui.exe
# (crates/reims-ctl-gui/open).
OPENER="Open Reims vGPU.exe"

die() {
  echo "release.sh: $*" >&2
  exit 1
}

# native PATH: PATH as a Windows program takes it, on Windows; else as it is.
native() {
  if command -v cygpath >/dev/null; then cygpath -w "$1"; else printf '%s' "$1"; fi
}

# unix PATH: PATH as this bash takes it, from a Windows path on Windows; else as it is.
unix() {
  if command -v cygpath >/dev/null; then cygpath -u "$1"; else printf '%s' "$1"; fi
}

version() {
  local hash time day
  read -r hash time < <(git -C "$ROOT" show -s --no-show-signature --format='%H %ct' HEAD)
  day=$(date -u -d "@$time" +%Y-%m-%d 2>/dev/null || date -u -r "$time" +%Y-%m-%d)
  echo "$day.${hash:0:7}"
}

# deb_of PATH: the Debian package of the library at PATH, as dpkg names it, whichever of the
# /lib and /usr/lib it records; nothing where it knows none.
deb_of() {
  [[ -n $1 ]] || return 0
  { dpkg -S "$1" || dpkg -S "/usr${1#/usr}" || dpkg -S "$(readlink -f "$1")"; } 2>/dev/null |
    head -1 | cut -d: -f1
}

# msys2_ours PACKAGE: reims-vgpu's copies of the licence texts of the MSYS2 package PACKAGE,
# which installs none, or none that is one, a path below the checkout a line: the texts its
# licence (pacman -Qi's Licenses) names, and the package's own notices, each beside a SOURCE
# naming where it came from.
# LGPL-3.0 is GPL-3.0's terms with permissions added, so GPL-3.0's text goes with it.
msys2_ours() {
  case ${1#mingw-w64-clang-x86_64-} in
    # gmp's LGPL3 or GPL: the LGPL version 3 or later, or the GPL version 2 or later (its README).
    gmp | nettle)
      printf '%s\n' LICENSES/LGPL-3.0-or-later.txt LICENSES/GPL-3.0-or-later.txt LICENSES/GPL-2.0-or-later.txt
      ;;
    # And its own COPYING.unicode, the licence of the Unicode data files the library holds in
    # static storage (its README).
    libidn2)
      printf '%s\n' LICENSES/LGPL-3.0-or-later.txt LICENSES/GPL-3.0-or-later.txt LICENSES/GPL-2.0-or-later.txt \
        .github/third-party/libidn2/COPYING.unicode
      ;;
    gnutls) printf '%s\n' LICENSES/LGPL-2.1-or-later.txt LICENSES/GPL-3.0-or-later.txt ;;
    # gst-plugins-base's one file named for a licence is license-translations.dict, the names of
    # licences in other languages, not a licence's text.
    gst-plugins-base | gstreamer) printf '%s\n' LICENSES/LGPL-2.1-or-later.txt ;;
    # BSD-2-Clause and GPL-2.0-or-later: the library, liblz4, is under the BSD-2-Clause, whose
    # terms, with lz4's copyright line, are the comment atop its lz4.h; its programs are under
    # the GPL.
    lz4) printf '%s\n' .github/third-party/lz4/BSD-2-Clause.txt LICENSES/GPL-2.0-or-later.txt ;;
    # BSD-3-Clause, whose terms are p11-kit's own COPYING.
    p11-kit) printf '%s\n' .github/third-party/p11-kit/COPYING ;;
  esac
}

# msys2_licences PACKAGE DIR: copies the licence texts of the MSYS2 package PACKAGE into DIR, and
# says where they came from: reims-vgpu's copies, where msys2_ours keeps them for PACKAGE; else
# the files the package installs into share/licenses; else those it installs elsewhere
# (share/doc and the like) named COPYING, LICENSE, LICENCE or NOTICE. A package with none of
# them stops the packing.
msys2_licences() {
  local pkg=$1 dir=$2 files f to names=() ours
  ours=$(msys2_ours "$pkg")
  if [[ -n $ours ]]; then
    mkdir -p "$dir"
    while read -r f; do
      cp "$ROOT/$f" "$dir/"
      names+=("${f##*/}")
    done <<<"$ours"
    echo "    Licence texts, reims-vgpu's copies: ${names[*]}."
    while read -r f; do
      [[ ! -f $ROOT/${f%/*}/SOURCE ]] || echo "    $(cat "$ROOT/${f%/*}/SOURCE")"
    done <<<"$ours"
    return 0
  fi
  files=$(pacman -Qlq "$pkg" | grep '^/clang64/share/licenses/.*[^/]$' ||
    pacman -Qlq "$pkg" | grep -iE '^/clang64/.*/(copying|licen[cs]e|notice)[^/]*$' || true)
  [[ -n $files ]] || die "$pkg installs no licence file, and release.sh keeps no text for it (msys2_ours)"
  while read -r f; do
    to=${f#/clang64/share/licenses/}
    to=${to#/clang64/}
    mkdir -p "$(dirname "$dir/$to")"
    cp "$f" "$dir/$to"
    names+=("$to")
  done <<<"$files"
  echo "    Licence texts, the package's own: ${names[*]}."
}

# homebrew_carried ROOT: copies into ROOT/qemu/lib each library of Homebrew's that a program below
# ROOT names, that one of those names in turn, or that a link there leads to (Mesa's Vulkan driver
# and the Vulkan loader, scripts/install-ctl.sh's mac_vulkan_links), and has each program and
# library name the copies, by where it lies itself: a Mac without Homebrew runs them, and one with
# it runs these. Each changed file is signed again as it was, ad hoc and with its entitlements. The
# licence texts of each package go into ROOT/third-party/homebrew/PACKAGE: the package's own files,
# with this checkout's of what it installs no text of (OURS). Prints a line a package for THIRD-PARTY.txt.
homebrew_carried() {
  python3 -I - "$1" "$ROOT" <<'EOF'
import os, re, shutil, subprocess, sys
root, checkout = sys.argv[1:]
brew, lib = "/opt/homebrew/", os.path.join(root, "qemu", "lib")
TEXT = re.compile(r"^(copying|licen[cs]e|notice|copyright)", re.I)
# The LGPL version 3 is the GPL version 3's terms with permissions added.
OURS = {"glib": ["LICENSES/LGPL-2.1-or-later.txt"], "nettle": ["LICENSES/GPL-3.0-or-later.txt"]}
carried, kegs = {}, {}

def run(*command):
    r = subprocess.run(command, capture_output=True, text=True)
    if r.returncode:
        sys.exit(f"package: {' '.join(command[:2])} ... {command[-1]}: {r.stderr.strip()}")
    return r.stdout

def entitlements(f):
    return subprocess.run(["codesign", "-d", "--entitlements", "-", "--xml", f], capture_output=True).stdout

def mend(f, source):
    """Has the program or library f, a copy of source, name the carried libraries."""
    own = run("otool", "-D", f).splitlines()[1:]
    change = ["-id", "@rpath/" + os.path.basename(f)] if own else []
    for line in run("otool", "-L", f).splitlines()[1:]:
        name = line.strip().split(" (")[0]
        if name in own or not name.startswith((brew, "@")):
            continue
        at = name if name.startswith(brew) else os.path.join(os.path.dirname(source), os.path.basename(name))
        to = os.path.relpath(lib, os.path.dirname(f))
        change += ["-change", name, "/".join(["@loader_path"] + [to] * (to != ".") + [carry(at)])]
    if change:
        had = entitlements(f)
        run("install_name_tool", *change, f)
        run("codesign", "--force", "--sign", "-", "--preserve-metadata=identifier,entitlements", f)
        if entitlements(f) != had:
            sys.exit(f"package: {f} lost its entitlements")

def carry(source):
    """Copies the library at source into lib, once; its name there."""
    name, real = os.path.basename(source), os.path.realpath(source)
    if name in carried:
        if carried[name] != real:
            sys.exit(f"package: two libraries are called {name}: {carried[name]} and {real}")
        return name
    keg = re.match(brew + r"Cellar/([^/]+)/([^/]+)/", real)
    if not keg or not os.path.isfile(real):
        sys.exit(f"package: {source} is no library of a package of Homebrew's here")
    carried[name] = real
    kegs.setdefault((keg[1], keg[2], keg[0]), []).append(name)
    to = os.path.join(lib, name)
    if os.path.lexists(to):
        os.remove(to)
    shutil.copyfile(real, to)
    os.chmod(to, 0o755)
    mend(to, real)
    return name

os.makedirs(lib, exist_ok=True)
for name in sorted(os.listdir(lib)):
    at = os.path.join(lib, name)
    if os.path.islink(at):
        carry(os.readlink(at))
for folder in ("bin", os.path.join("qemu", "bin")):
    for name in sorted(os.listdir(os.path.join(root, folder))):
        f = os.path.join(root, folder, name)
        if "Mach-O" in run("file", "-b", f):
            mend(f, f)
for (package, version, keg), names in sorted(kegs.items()):
    texts = [os.path.join(keg, t) for t in sorted(os.listdir(keg)) if TEXT.match(t)]
    texts = [t for t in texts if os.path.isfile(t)] + [os.path.join(checkout, t) for t in OURS.get(package, [])]
    if not texts:
        sys.exit(f"package: {package} installs no licence text, and release.sh keeps none for it (OURS)")
    to = os.path.join(root, "third-party", "homebrew", package)
    os.makedirs(to)
    for t in texts:
        shutil.copy(t, to)
    print(f"  - {package} {version}: {' '.join(sorted(names))}")
EOF
}

# rust_licences PLATFORM ROOT UTIL: writes into ROOT/third-party/rust the notices of the Rust code
# in ROOT's programs: crates.txt, each crate of a registry, a git repository or a vendor directory
# that this checkout's workspaces, and reims-util's in UTIL where that is given, are built with on
# PLATFORM, by the versions their Cargo.lock name, with the texts it ships, SDL3's and other C code's
# inside it among them; and the standard library's own, as Rust's toolchain has them. A crate that
# ships no text gets the toolchain's of a licence it can be had under, with the authors it names, and
# one under none that the toolchain has a text of stops the packing. A crate a build alone runs, a
# build script's or a macro's, is listed too: a build script's can hold C that is linked.
rust_licences() {
  local platform=$1 dir=$2/third-party/rust util=$3 target dirs m notices files=()
  case $platform in
    linux-x86_64) target=x86_64-unknown-linux-gnu ;;
    linux-arm64) target=aarch64-unknown-linux-gnu ;;
    macos-arm64) target=aarch64-apple-darwin ;;
    windows-x86_64) target=x86_64-pc-windows-gnullvm ;;
    *) die "no Rust target for $platform" ;;
  esac
  mkdir -p "$dir"
  dirs=$(mktemp -d "$(unix "${RUNNER_TEMP:-/tmp}")/crates.XXXXXX")
  # The toolchain install-ctl.sh built with (its RUSTUP_TOOLCHAIN on Windows), run from here.
  notices=$(
    cd "$ROOT"
    PATH="$(unix "${CARGO_HOME:-${USERPROFILE:-$HOME}/.cargo}")/bin:$PATH"
    if [[ $platform == windows-* ]]; then
      RUSTUP_TOOLCHAIN=$(sed -n 's/^channel *= *"\([^"]*\)".*/\1/p' rust-toolchain.toml)-$target
      export RUSTUP_TOOLCHAIN
    fi
    for m in . crates/reims-ctl crates/reims-ctl-gui ${util:+"$util"}; do
      # cargo writes the git sources the committed Cargo.lock leaves out into it, as a build does:
      # it is put back.
      cp "$m/Cargo.lock" "$dirs/lock"
      cargo metadata --format-version 1 --filter-platform "$target" \
        --manifest-path "$(native "$m/Cargo.toml")" >"$dirs/$(basename "$(cd "$m" && pwd)").json" ||
        { cp "$dirs/lock" "$m/Cargo.lock"; exit 1; }
      # Its metadata names the GPU renderers iced can have as well, which it is built without: a
      # crate that is off, and that a feature names as `crate?/feature`, is in it. cargo tree has
      # the crates of the build.
      if [[ $m == crates/reims-ctl-gui ]]; then
        cargo tree --edges normal,build --prefix none --no-dedupe --format '{p}' --target "$target" \
          --manifest-path "$(native "$m/Cargo.toml")" >"$dirs/reims-ctl-gui.built" ||
          { cp "$dirs/lock" "$m/Cargo.lock"; exit 1; }
      fi
      cp "$dirs/lock" "$m/Cargo.lock"
    done
    echo "$(unix "$(rustc --print sysroot)")/share/doc/rust"
  ) || die "cargo or rustc could not say what the programs are built with"
  cp "$notices/COPYRIGHT-library.html" "$dir/"
  for m in "$dirs"/*.json; do files+=("$(native "$m")"); done
  python3 -I - "$(native "$dir/crates.txt")" "$(native "$notices/licenses")" "$(native "$ROOT/.github/third-party/clipboard-win")" "${files[@]}" <<'EOF' || die "a crate has no licence text"
import json, os, re, sys
NAMED = re.compile(r"licen[cs]e|^(copying|copyright|notice|unlicense)", re.I)
CODE = re.compile(r"\.(rs|c|cc|cpp|h|hpp|m|py|sh|js|json|toml|ya?ml|html?|cmake)$", re.I)
# The licences whose text stands for a crate that ships none, in Rust's own copies, and one that
# Rust has no copy of, in ours.
COMMON = ("MIT", "Apache-2.0", "BSD-2-Clause", "ISC", "BSL-1.0")
crates, texts, bad = {}, {}, []
for path in sys.argv[4:]:
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    package = {p["id"]: p for p in d["packages"]}
    node = {n["id"]: n for n in d["resolve"]["nodes"]}
    built = None
    if os.path.exists(path[: -len("json")] + "built"):
        with open(path[: -len("json")] + "built", encoding="utf-8") as f:
            built = {tuple(l.split()[:2]) for l in f if l.strip()}
    todo, seen = [i for i in d["workspace_members"] if package[i]["name"] != "xtask"], set()
    while todo:
        i = todo.pop()
        if i in seen or built is not None and (package[i]["name"], "v" + package[i]["version"]) not in built:
            continue
        seen.add(i)
        todo += [e["pkg"] for e in node[i]["deps"] if any(k["kind"] != "dev" for k in e["dep_kinds"])]
        # One in a workspace's vendor directory is another project's, with changes of ours.
        vendored = "/vendor/" in package[i]["manifest_path"].replace("\\", "/")
        if package[i]["source"] or vendored:
            source = package[i]["source"] or "changed in this repository"
            crates[package[i]["name"], package[i]["version"], source] = package[i]
lines = []
for (name, version, source), p in sorted(crates.items()):
    base, found = os.path.dirname(p["manifest_path"]), []
    for at, dirs, files in os.walk(base):
        dirs[:] = sorted(d for d in dirs if d not in (".git", "target"))
        found += [os.path.join(at, f) for f in sorted(files) if NAMED.search(f) and not CODE.search(f)]
    if p["license_file"]:
        own = os.path.join(base, p["license_file"])
        found += [own] if own not in found else []
    numbers = []
    for f in found:
        with open(f, encoding="utf-8", errors="replace") as t:
            text = "\n".join(l.rstrip() for l in t.read().splitlines()).strip("\n") + "\n"
        numbers.append(texts.setdefault(text, len(texts) + 1))
    if not found:
        choice = next((c for c in re.split(r" OR | ?/ ?", p["license"] or "") if c in COMMON), None)
        if not choice:
            bad.append(f"{name} {version} ({p['license']}) ships no licence text")
            continue
        who = ", ".join(re.sub(r" *<[^>]*>", "", a) for a in p["authors"]) or f"the authors of {name}"
        folder = sys.argv[3] if choice == "BSL-1.0" else sys.argv[2]
        with open(os.path.join(folder, choice + ".txt"), encoding="utf-8") as t:
            text = f"Copyright holders, by the crates that ship no text of their own: {who}\n\n{t.read()}"
        numbers.append(texts.setdefault(text, len(texts) + 1))
    lines.append(f"{name} {version}\n    {p['license'] or 'the licence of its text'}; "
                 f"{p['repository'] or source}\n    texts: {', '.join(map(str, sorted(set(numbers))))}\n")
for b in bad:
    print(f"package: {b}", file=sys.stderr)
if bad or not lines:
    sys.exit(1)
with open(sys.argv[1], "w", encoding="utf-8", newline="\n") as f:
    f.write("The Rust crates that reims-vgpu's programs are built with, each with its licence, where it comes\n"
            "from, and the texts below that it ships. Where it ships none, the text is that of a licence it can\n"
            "be had under, with the authors it names.\n\n")
    f.write("".join(lines))
    for text, n in texts.items():
        f.write(f"\n======== text {n} ========\n\n{text}")
print(f"package: {len(lines)} crates, {len(texts)} licence texts", file=sys.stderr)
EOF
}

# What the archive holds that is not ours, and what its programs need from the system, written
# into THIRD-PARTY.txt by `package`.
third_party() { # PLATFORM ARCHIVE-ROOT CARRIED
  local platform=$1 root=$2 carried=$3 qemu_sha url util_rev f
  qemu_sha=$(git -C "$ROOT" rev-parse HEAD:vendor/qemu)
  url=$(git -C "$ROOT" config -f .gitmodules submodule.vendor/qemu.url)
  echo "What this archive holds that is not reims-vgpu's own, and what its programs need from"
  echo "the system to run."
  echo
  echo "Bundled:"
  echo "- QEMU, qemu/: vendor/qemu at $qemu_sha, from $url."
  echo "  Its licence: third-party/qemu/."
  if [[ -e $root/qemu/share/qemu/rootstock.bin ]]; then
    echo "- Rootstock's monitor, qemu/share/qemu/rootstock.bin, from"
    echo "  $(sed -n 's/^pub const URL: &str = "\(.*\)";$/\1/p' "$ROOT/crates/reims-ctl/src/rootstock.rs")."
    echo "  Its licences and what it holds of others: qemu/share/qemu/rootstock/."
  fi
  if [[ -e $root/bin/reims-util || -e $root/bin/reims-util.exe ]]; then
    util_rev=$(sed -n 's/^pub const REV: &str = "\([0-9a-f]*\)";$/\1/p' "$ROOT/crates/reims-ctl/src/reims_util.rs")
    echo "- reims-util, bin/: https://github.com/steelbrain/reims-util at $util_rev, the commit"
    echo "  reims-ctl pins. Its licence: third-party/reims-util/."
  fi
  if [[ -d $root/third-party/bzip2 ]]; then
    echo "- bzip2's libbz2 $(dpkg-query -W -f '${Version}' libbz2-dev), Debian's, linked into QEMU's programs."
    echo "  Its licence: third-party/bzip2/."
  fi
  echo "- Rust crates, linked into the programs in bin/ and qemu/bin/: each with its version, licence"
  echo "  and licence texts in third-party/rust/crates.txt. On Linux and Windows SDL3 is among them,"
  echo "  in sdl3-src."
  if [[ $platform == windows-* ]]; then
    echo "- Rust's standard library, in the same programs and in $OPENER:"
    echo "  third-party/rust/COPYRIGHT-library.html."
  else
    echo "- Rust's standard library, in the same programs: third-party/rust/COPYRIGHT-library.html."
  fi
  echo "- IBM Plex Sans and IBM Plex Mono, fonts in bin/reims-ctl-gui, from"
  echo "  https://github.com/IBM/plex. Their licence: third-party/ibm-plex/."
  echo "- Graft $(sed -n 's/^version = "\(.*\)"$/\1/p' "$ROOT/guest/graft/source.toml"), guest/prebuilt/Graft.kext and guest/prebuilt-arm64e/Graft-arm64e.kext:"
  echo "  a kext of a project of its own. Its licence: third-party/graft/."
  case $platform in
    windows-*)
      echo "- MSYS2's CLANG64 packages whose DLLs QEMU, qemu-img and reims-vgpu-compile load, copied"
      echo "  into qemu/bin by scripts/install-ctl.sh, with the version installed on the build host,"
      echo "  and the licence texts of each in third-party/msys2/<package>/: the package's own, or"
      echo "  where it installs no licence text, reims-vgpu's copies of the texts its licence names:"
      local dll pkg
      for dll in "$root"/qemu/bin/*.dll; do
        pkg=$(pacman -Qqo "/clang64/bin/${dll##*/}" 2>/dev/null) ||
          die "${dll##*/} in qemu/bin is from no MSYS2 package"
        echo "$pkg ${dll##*/}"
      done | sort | awk '
        $1 != pkg { if (pkg != "") print pkg "\t" dlls; pkg = $1; dlls = $2; next }
        { dlls = dlls " " $2 }
        END { if (pkg != "") print pkg "\t" dlls }' |
        while IFS=$'\t' read -r pkg dlls; do
          echo "  - $(pacman -Q "$pkg") ($(pacman -Qi "$pkg" | sed -n 's/^Licenses *: *//p')): $dlls"
          msys2_licences "$pkg" "$root/third-party/msys2/$pkg"
        done
      ;;
    macos-*)
      echo "- Homebrew's packages whose libraries QEMU and reims-vgpu load, copied into qemu/lib, each"
      echo "  with the version installed on the build host. Only the paths by which they name each"
      echo "  other are changed. The licence texts of each are in third-party/homebrew/<package>/, and"
      echo "  its source is what Homebrew's formula of that name and version names, at"
      echo "  https://github.com/Homebrew/homebrew-core. A library put in the place of one is loaded"
      echo "  instead of it:"
      echo "$carried"
      ;;
  esac
  echo
  echo "Not bundled, needed at run time:"
  case $platform in
    linux-*)
      echo "- These shared libraries, which the programs name, from the distribution; the build"
      echo "  host's package of each in brackets:"
      local elves needed lib path cache
      elves=$(find "$root/bin" "$root/qemu/bin" -type f -exec sh -c 'head -c 4 "$1" | grep -q ELF' _ {} \; -print)
      needed=$(while read -r f; do objdump -p "$f" | awk '$1 == "NEEDED" { print $2 }'; done <<<"$elves" | sort -u)
      cache=$({ ldconfig -p || /sbin/ldconfig -p; } 2>/dev/null || true)
      while read -r lib; do
        path=$(awk -v l="$lib" '$1 == l { print $NF; exit }' <<<"$cache")
        echo "  - $lib [$(deb_of "$path")]"
      done <<<"$needed"
      desktop_lacks
      echo "- To find the package of a library NAME above: on Fedora, \`sudo dnf install 'NAME()(64bit)'\`"
      echo "  installs it, and on openSUSE \`sudo zypper install 'NAME()(64bit)'\`; on Arch Linux,"
      echo "  \`pacman -F NAME\` names it, after \`sudo pacman -Fy\`."
      # The floor, not the newest glibc symbol the programs name: a system older than that has
      # libraries above, glib among them, that lack what the programs take of Debian 13's. check
      # fails where a program needs a glibc newer than the floor.
      echo "- glibc $GLIBC_FLOOR or later, Ubuntu 24.04's. The programs were built on Debian 13, against"
      echo "  its releases of the libraries above."
      echo "- For reims-ctl-gui, which opens them as it runs: on Wayland libwayland-client.so.0 and"
      echo "  libxkbcommon.so.0; on X11 libX11.so.6, libX11-xcb.so.1, libxcb.so.1, libXcursor.so.1,"
      echo "  libXi.so.6, libxkbcommon.so.0 and libxkbcommon-x11.so.0. A desktop has its own of these."
      echo "- A Vulkan loader and driver, and for the guest's video VA-API's libva or NVIDIA's"
      echo "  driver: the library opens them as it runs."
      ;;
    macos-*)
      local minos
      minos=$(for f in "$root"/bin/* "$root"/qemu/bin/* "$root"/qemu/lib/*.dylib; do
        otool -l "$f" 2>/dev/null | awk '$1 == "minos" { print $2 }'
      done | sort -uV | tail -1)
      echo "- macOS $minos or later, the newest any of the programs was built for."
      ;;
    windows-*)
      echo "- Windows' own libraries, and the Windows Hypervisor Platform turned on."
      ;;
  esac
}

# opener ROOT: builds OPENER and puts it at the top of ROOT, by the toolchain install-ctl.sh built with.
opener() {
  local root=$1 dir
  dir=$(mktemp -d "$(unix "${RUNNER_TEMP:-/tmp}")/opener.XXXXXX")
  (
    cd "$ROOT"
    PATH="$(unix "${CARGO_HOME:-${USERPROFILE:-$HOME}/.cargo}")/bin:$PATH"
    RUSTUP_TOOLCHAIN=$(sed -n 's/^channel *= *"\([^"]*\)".*/\1/p' rust-toolchain.toml)-x86_64-pc-windows-gnullvm
    export RUSTUP_TOOLCHAIN CARGO_TARGET_DIR
    CARGO_TARGET_DIR=$(native "$dir")
    cargo build --release --locked --manifest-path crates/reims-ctl-gui/open/Cargo.toml
  ) >&2 || die "$OPENER did not build"
  cp "$dir/release/reims-ctl-open.exe" "$root/$OPENER"
}

# with_rootstock QEMU PLATFORM: stops the packing where QEMU, the one of an x86-64 archive, can't run
# arm64 VMs on Rootstock, but on Windows where its source hasn't Rootstock for Windows. An install goes on without Rootstock's monitor where its release can't be
# downloaded (scripts/rootstock.sh); here that would take it from everybody who updates, so the
# download is tried for five minutes more. Reims OS's packages are packed here too.
with_rootstock() {
  local share=$1/share/qemu pause
  [[ $2 != windows-* || -n $("$ROOT/scripts/rootstock.sh" option "$ROOT/vendor/qemu" "$2") ]] || return 0
  for pause in 20 40 60 80 100; do
    [[ ! -e $share/rootstock.bin ]] || break
    echo "package: the install has no monitor of Rootstock's; its release is tried again in $pause s"
    sleep "$pause"
    "$ROOT/scripts/rootstock.sh" monitor "$ROOT/crates/reims-ctl/src/rootstock.rs" "$share"
  done
  # Which needs no KVM, nor Windows' hypervisor: that the monitor is there, and speaks the version of QEMU's half.
  "$1/bin/qemu-system-aarch64" -machine none -nodefaults -display none -accel rootstock,check=abi ||
    die "the archive's QEMU can't run arm64 VMs on Rootstock"
  [[ -s $share/rootstock/LICENSE ]] || die "the archive has Rootstock's monitor without its licence"
}

package() { # PLATFORM VERSION STAGE OUT
  local platform=$1 version=$2 stage out exe='' builds name root b f util_rev util_src='' carried=''
  stage=$(unix "$3") out=$(unix "$4")
  [[ $platform == windows-* ]] && exe=.exe
  builds=()
  for b in "$stage"/data/reims-ctl/qemu/[0-9]*/; do [[ -d $b ]] && builds+=("${b%/}"); done
  [[ ${#builds[@]} == 1 ]] || die "$stage/data/reims-ctl/qemu holds ${#builds[@]} QEMU builds, not one"
  name=reims-vgpu-$version-$platform
  root=$out/$name
  [[ ! -e $root ]] || die "$root exists"
  mkdir -p "$root/bin" "$root/third-party/qemu" "$root/third-party/graft"
  cp -R "${builds[0]}" "$root/qemu"
  # What is printed here is the archive's path alone.
  [[ $platform != *-x86_64 ]] || with_rootstock "$root/qemu" "$platform" >&2
  # What QEMU's install holds for a build to link against, which nothing in the archive runs:
  # headers, static libraries and pkg-config files (libfdt's, from QEMU's dtc subproject).
  [[ ! -d $root/qemu/include ]] || find "$root/qemu/include" -delete
  [[ ! -d $root/qemu/lib/pkgconfig ]] || find "$root/qemu/lib/pkgconfig" -delete
  find "$root/qemu" -name '*.a' -type f -delete
  # Nothing of ours runs qemu-nbd, which on Debian names libselinux, a library Arch Linux lacks.
  rm -f "$root/qemu/bin/qemu-nbd$exe"
  [[ ! -d $root/qemu/lib ]] || rmdir "$root/qemu/lib" 2>/dev/null || true
  for b in reims-ctl reims-ctl-gui reims-util; do
    f=$stage/cargo/bin/$b$exe
    if [[ -f $f ]]; then
      cp "$f" "$root/bin/"
    elif [[ $b != reims-util || $platform == *-x86_64 ]]; then
      die "the install has no $b$exe"
    fi
  done
  [[ $platform != windows-* ]] || opener "$root"
  if [[ $platform == macos-* ]]; then carried=$(homebrew_carried "$root") || die "the archive can't carry Homebrew's libraries"; fi
  cp "$ROOT/LICENSE" "$root/"
  cp -R "$ROOT/LICENSES" "$root/"
  cp "$ROOT/vendor/qemu/COPYING" "$ROOT/vendor/qemu/LICENSE" "$root/third-party/qemu/"
  # The static libbz2 of user_install.
  if [[ $platform == linux-* && -f /usr/share/doc/libbz2-dev/copyright ]]; then
    mkdir -p "$root/third-party/bzip2"
    cp /usr/share/doc/libbz2-dev/copyright "$root/third-party/bzip2/"
  fi
  cp -R "$ROOT/guest/graft/LICENSE" "$ROOT/guest/graft/LICENSES" "$root/third-party/graft/"
  mkdir -p "$root/third-party/ibm-plex"
  cp "$ROOT/crates/reims-ctl-gui/fonts/LICENSE.txt" "$root/third-party/ibm-plex/"
  for f in "${GUEST_FILES[@]}"; do
    [[ -e $ROOT/$f ]] || die "the checkout has no $f"
    mkdir -p "$(dirname "$root/$f")"
    cp -R "$ROOT/$f" "$root/$f"
  done
  if [[ -f $root/bin/reims-util$exe ]]; then
    util_rev=$(sed -n 's/^pub const REV: &str = "\([0-9a-f]*\)";$/\1/p' "$ROOT/crates/reims-ctl/src/reims_util.rs")
    # cargo's checkout of the commit it installed reims-util from.
    util_src=$(find "$(unix "${CARGO_HOME:-${USERPROFILE:-$HOME}/.cargo}")/git/checkouts" \
      -mindepth 2 -maxdepth 2 -path "*/reims-util-*/${util_rev:0:7}" 2>/dev/null | head -1)
    [[ -f $util_src/LICENSE ]] || die "no checkout of reims-util at $util_rev holds its LICENSE"
    mkdir -p "$root/third-party/reims-util"
    cp "$util_src/LICENSE" "$root/third-party/reims-util/"
    [[ ! -d $util_src/LICENSES ]] || cp -R "$util_src/LICENSES" "$root/third-party/reims-util/"
  fi
  rust_licences "$platform" "$root" "$util_src"
  {
    echo "reims-vgpu $version"
    echo "commit $(git -C "$ROOT" rev-parse HEAD)"
    # By which reims-ctl's update tells two commits of one day apart (release/archive.rs).
    echo "committed $(TZ=UTC0 git -C "$ROOT" show -s --no-show-signature \
      --date=format-local:%Y-%m-%dT%H:%M:%SZ --format=%cd HEAD)"
    echo "vendor/qemu $(git -C "$ROOT" rev-parse HEAD:vendor/qemu) $(git -C "$ROOT" config -f .gitmodules submodule.vendor/qemu.url)"
    echo "platform $platform"
  } >"$root/VERSION"
  third_party "$platform" "$root" "$carried" >"$root/THIRD-PARTY.txt"
  echo "== $name" >&2
  cat "$root/VERSION" "$root/THIRD-PARTY.txt" >&2
  (cd "$root" && find . -type f -o -type l | sort | sed 's|^\./||') >&2
  if [[ $platform == windows-* ]]; then
    # Windows' own tar, which writes a zip that Explorer opens.
    /c/Windows/System32/tar.exe -a -c -f "$(native "$out/$name.zip")" -C "$(native "$out")" "$name"
    f=$out/$name.zip
  else
    # macOS' tar with no AppleDouble files and no extended attributes, a quarantine among them.
    local mac=()
    [[ $platform != macos-* ]] || mac=(--no-mac-metadata)
    COPYFILE_DISABLE=1 tar "${mac[@]}" -C "$out" -czf "$out/$name.tar.gz" "$name"
    f=$out/$name.tar.gz
  fi
  echo "$f"
}

# unpack ARCHIVE PLATFORM VERSION DIR: unpacks ARCHIVE into DIR; prints the directory it holds.
unpack() {
  local archive platform=$2 version=$3 dir=$4 root
  archive=$(unix "$1")
  if [[ $platform == windows-* ]]; then
    /c/Windows/System32/tar.exe -x -f "$(native "$archive")" -C "$(native "$dir")"
  else
    tar -C "$dir" -xzf "$archive"
  fi
  root=$dir/reims-vgpu-$version-$platform
  [[ -d $root ]] || die "the archive holds no reims-vgpu-$version-$platform"
  echo "$root"
}

# elf_files ROOT: the ELF files below ROOT, each followed by a NUL, in byte order.
elf_files() {
  local f
  while IFS= read -r -d '' f; do
    [[ $(head -c 4 "$f" | od -An -tx1 | tr -d ' \n') != 7f454c46 ]] || printf '%s\0' "$f"
  done < <(find "$1" -type f -print0 | LC_ALL=C sort -z)
}

# loads ROOT: whether each dynamically linked ELF file below ROOT loads on this host: every
# library it names found, every version it requires defined, every symbol bound. ldd -r binds
# them as the dynamic loader does at a program's start, and runs none of the program. Names each
# line of ldd's that reports a miss.
loads() {
  local root=$1 f p out miss line n=0 bad=0
  while IFS= read -r -d '' f; do
    p=$(objdump -p "$f" 2>/dev/null || true)
    grep -q '^ *NEEDED ' <<<"$p" || continue
    n=$((n + 1))
    out=$(ldd -r "$f" 2>&1 || true)
    miss=$(grep -E 'not found|undefined symbol' <<<"$out" || true)
    [[ -n $miss ]] || continue
    while IFS= read -r line; do
      echo "check: ${f#"$root"/} does not load here: ${line#"${line%%[![:space:]]*}"}" >&2
    done <<<"$miss"
    bad=1
  done < <(elf_files "$root")
  ((n > 0)) || { echo "check: the archive holds no dynamically linked ELF file" >&2; return 1; }
  ((bad == 1)) || echo "check: each of the $n dynamically linked ELF files loads here, every library, version and symbol bound"
  return "$bad"
}

# glibc_need ROOT: whether each ELF file below ROOT needs glibc GLIBC_FLOOR at most, by the
# versions the dynamic loader checks (objdump -p's version references). Names each that needs a
# newer one, the version, and the symbols that take it (objdump -T).
glibc_need() {
  local root=$1 f v syms bad=0
  while IFS= read -r -d '' f; do
    v=$({ objdump -p "$f" 2>/dev/null | grep -o 'GLIBC_[0-9][0-9.]*' || true; } | sed 's/^GLIBC_//' | sort -uV | tail -1)
    [[ -n $v && $(printf '%s\n' "$GLIBC_FLOOR" "$v" | sort -V | tail -1) != "$GLIBC_FLOOR" ]] || continue
    syms=$(objdump -T "$f" 2>/dev/null | awk -v v="GLIBC_$v" '
      { for (i = 1; i < NF; i++) { g = $i; gsub(/[()]/, "", g); if (g == v) print $NF } }' | sort -u | tr '\n' ' ')
    echo "check: ${f#"$root"/} needs GLIBC_$v, newer than $GLIBC_FLOOR: ${syms% }" >&2
    bad=1
  done < <(elf_files "$root")
  ((bad == 1)) || echo "check: no ELF file needs a glibc newer than $GLIBC_FLOOR"
  return "$bad"
}

# glib_need ROOT: whether each ELF file below ROOT calls only functions glib GLIB_FLOOR has, by
# what the headers of this system's glib, the one the programs were built with, say of each
# function's first release. Names each that calls a newer one, and the functions.
glib_need() {
  local headers
  headers=$(pkg-config --variable=includedir glib-2.0)/glib-2.0
  [[ -f $headers/glib.h ]] || { echo "check: no glib headers here, which say how old a glib the programs run with" >&2; return 1; }
  elf_files "$1" | python3 -c '
import os, re, subprocess, sys
root, headers, floor = sys.argv[1], sys.argv[2], tuple(map(int, sys.argv[3].split(".")))
since = {}
declared = re.compile(r"\bG[A-Z]*_AVAILABLE_IN_(\d+)_(\d+)\s([^;{(]*)\(")
for folder, _, names in os.walk(headers):
    for name in names:
        with open(os.path.join(folder, name), encoding="utf-8", errors="replace") as f:
            for major, minor, before in declared.findall(f.read()):
                since[re.findall(r"\w+", before)[-1]] = (int(major), int(minor))
if not since:
    sys.exit("check: glib'"'"'s headers name no release of a function")
bad = False
for f in filter(None, sys.stdin.read().split("\0")):
    table = subprocess.run(["objdump", "-T", f], capture_output=True, text=True).stdout
    calls = {l.split()[-1] for l in table.splitlines() if "*UND*" in l}
    newer = sorted(c for c in calls if since.get(c, floor) > floor)
    if newer:
        bad = True
        print("check: %s calls functions newer than glib %s: %s" % (os.path.relpath(f, root), sys.argv[3], " ".join(newer)), file=sys.stderr)
if bad:
    sys.exit(1)
print("check: no ELF file calls a function newer than glib %s" % sys.argv[3])
' "$1" "$headers" "$GLIB_FLOOR"
}

# known_libraries ROOT: whether each library that an ELF file below ROOT names is one of
# LINUX_LIBRARIES. Names each file and library that is not.
known_libraries() {
  local root=$1 f lib bad=0
  while IFS= read -r -d '' f; do
    while read -r lib; do
      [[ -z $lib || " ${LINUX_LIBRARIES[*]} " == *" $lib "* ]] && continue
      echo "check: ${f#"$root"/} needs $lib, which release.sh does not know every distribution to have (LINUX_LIBRARIES)" >&2
      bad=1
    done < <(objdump -p "$f" 2>/dev/null | awk '$1 == "NEEDED" { print $2 }')
  done < <(elf_files "$root")
  ((bad == 1)) || echo "check: every library the programs name is one of the ${#LINUX_LIBRARIES[@]} known to be in Debian, Arch Linux, Fedora and openSUSE"
  return "$bad"
}

# own_libraries ROOT: whether each program and library below ROOT names only libraries of macOS's own
# and files that lie below ROOT, is signed whole, and has no link that leads out of ROOT. Names each
# miss.
own_libraries() {
  local root=$1 f name at n=0 bad=0
  while IFS= read -r -d '' f; do
    echo "check: ${f#"$root"/} is a link to $(readlink "$f"), out of the archive" >&2
    bad=1
  done < <(find "$root" -type l -lname '/*' -print0)
  while IFS= read -r -d '' f; do
    [[ $(file -b "$f") == Mach-O* ]] || continue
    n=$((n + 1))
    codesign --verify --strict "$f" || { echo "check: ${f#"$root"/} is not signed whole" >&2; bad=1; }
    while read -r name; do
      case $name in
        /usr/lib/* | /System/Library/*) continue ;;
        @loader_path/*) at=$(dirname "$f")/${name#@loader_path/} ;;
        @rpath/"${f##*/}") continue ;;
        *) at='' ;;
      esac
      [[ -n $at && -f $at ]] || { echo "check: ${f#"$root"/} names $name, which the archive does not hold" >&2; bad=1; }
    done < <(otool -L "$f" | sed -n '2,$s/^[[:space:]]*\(.*\) (compat.*/\1/p')
  done < <(find "$root/bin" "$root/qemu" -type f -print0)
  ((n > 0)) || { echo "check: the archive holds no Mach-O file" >&2; return 1; }
  ((bad == 1)) || echo "check: the $n programs and libraries name only macOS's own libraries and the archive's"
  return "$bad"
}

# embedded ROOT EXE: whether the guest's files below ROOT (GUEST_FILES) are the ones its
# reims-ctl, ROOT/bin/EXE, embeds: each file's bytes are in reims-ctl's, but the records
# (.toml), which reims-ctl's build reads and does not embed; each kext of a set.toml has its
# Info.plist, and its executable the SHA-256 the set records; the ROM has the SHA-256
# ReimsGraphics.toml records.
embedded() {
  local root=$1 exe=$2 f files=()
  for f in "${GUEST_FILES[@]}"; do
    [[ -e $root/$f ]] || { echo "check: the archive has no $f" >&2; return 1; }
  done
  while IFS= read -r -d '' f; do files+=("$f"); done < <(cd "$root" &&
    find "${GUEST_FILES[@]}" -type f ! -name '*.toml' -print0 | LC_ALL=C sort -z)
  python3 -I - "$(native "$root")" "bin/$exe" "${files[@]}" <<'EOF'
import hashlib, os, re, sys
root, exe, files = sys.argv[1], sys.argv[2], sys.argv[3:]
read = lambda p: open(os.path.join(root, p), "rb").read()
sha = lambda p: hashlib.sha256(read(p)).hexdigest()
blob, bad = read(exe), []
bad += [f"{f} is not a file {exe} embeds" for f in files if read(f) not in blob]
for d in ("guest/prebuilt", "guest/prebuilt-arm64e"):
    text = open(os.path.join(root, d, "set.toml"), encoding="utf-8").read()
    kexts = re.split(r"^\[\[kext\]\][ \t]*$", text, flags=re.M)[1:]
    bad += [f"{d}/set.toml lists no kext"] if not kexts else []
    for k in kexts:
        kv = dict(re.findall(r'^(\w+) = "([^"]*)"', k, re.M))
        bundle = f"{d}/{kv.get('BundlePath')}"
        if not os.path.isfile(os.path.join(root, bundle, kv.get("PlistPath", "Contents/Info.plist"))):
            bad.append(f"{bundle} has no Info.plist")
        if kv.get("ExecutablePath") and sha(f"{bundle}/{kv['ExecutablePath']}") != kv.get("sha256"):
            bad.append(f"{bundle}/{kv['ExecutablePath']} is not the build {d}/set.toml records")
rom = re.search(r'^rom = "([0-9a-f]{64})"', read("firmware/prebuilt/ReimsGraphics.toml").decode(), re.M)
if not rom or sha("firmware/prebuilt/ReimsGraphics.rom") != rom.group(1):
    bad.append("firmware/prebuilt/ReimsGraphics.rom is not the ROM ReimsGraphics.toml records")
for b in bad:
    print(f"check: {b}", file=sys.stderr)
if not bad:
    print(f"check: the guest's {len(files)} files are the bytes {exe} embeds, as their records say")
sys.exit(1 if bad else 0)
EOF
}

# crates_named ROOT: whether ROOT's third-party/rust/crates.txt names each crate of a registry that
# the programs below ROOT were compiled from: rustc puts a crate's folder in cargo's registry,
# NAME-VERSION, into a program, in the places its panics name.
crates_named() {
  python3 -I - "$(native "$1")" <<'EOF'
import os, re, sys
root, seen, read = sys.argv[1], {}, 0
with open(os.path.join(root, "third-party", "rust", "crates.txt"), encoding="utf-8") as f:
    listed = {"-".join(l.split()) for l in f.read().split("\n======== text ")[0].splitlines() if re.match(r"\S+ \d\S*$", l)}
for d in ("bin", os.path.join("qemu", "bin")):
    for name in sorted(os.listdir(os.path.join(root, d))):
        with open(os.path.join(root, d, name), "rb") as f:
            for c in re.findall(rb"registry[/\\]+src[/\\]+[^/\\]+[/\\]+([A-Za-z0-9_.+-]+)[/\\]", f.read()):
                seen.setdefault(c.decode(), name)
missing = sorted(set(seen) - listed)
for c in missing:
    print(f"check: {seen[c]} holds the crate {c}, which third-party/rust/crates.txt does not name", file=sys.stderr)
if not seen:
    print("check: no program names a crate it was compiled from", file=sys.stderr)
if missing or not seen:
    sys.exit(1)
print(f"check: third-party/rust/crates.txt names {len(listed)} crates, the {len(seen)} its programs name among them")
EOF
}

# opens ROOT PLATFORM: whether OPENER is at the top of ROOT on Windows, a program that opens no
# console, with what it opens in bin; and whether no other platform's archive has it.
opens() {
  local root=$1 f=$1/$OPENER at
  if [[ $2 != windows-* ]]; then
    [[ ! -e $f ]] || { echo "check: $2's archive has $OPENER, which is Windows'" >&2; return 1; }
    return 0
  fi
  [[ -f $f ]] || { echo "check: the archive has no $OPENER at its top" >&2; return 1; }
  [[ -f $root/bin/reims-ctl-gui.exe ]] || { echo "check: $OPENER finds no bin/reims-ctl-gui.exe" >&2; return 1; }
  # The PE header is where the word at 60 says, and its Subsystem 92 bytes on: 2 has no console.
  at=$(od -An -tu4 -j60 -N4 "$f" | tr -d ' ')
  [[ $(od -An -tu2 -j$((at + 92)) -N2 "$f" | tr -d ' ') == 2 ]] ||
    { echo "check: $OPENER opens a console" >&2; return 1; }
  echo "check: $OPENER is at the top of the archive, and opens bin/reims-ctl-gui.exe"
}

check() { # ARCHIVE PLATFORM VERSION
  local platform=$2 version=$3 dir root exe='' out q bad=0
  [[ $platform == windows-* ]] && exe=.exe
  dir=$(mktemp -d "$(unix "${RUNNER_TEMP:-/tmp}")/unpacked.XXXXXX")
  root=$(unpack "$1" "$platform" "$version" "$dir")
  # What the archive holds, every miss named before the check stops.
  if [[ $platform == linux-* ]]; then
    loads "$root" || bad=1
    glibc_need "$root" || bad=1
    glib_need "$root" || bad=1
    known_libraries "$root" || bad=1
  fi
  if [[ $platform == macos-* ]]; then own_libraries "$root" || bad=1; fi
  opens "$root" "$platform" || bad=1
  embedded "$root" "reims-ctl$exe" || bad=1
  crates_named "$root" || bad=1
  ((bad == 0)) || die "the archive is not one a release takes: its misses are above"
  # No install and no checkout: reims-ctl's directories empty, and no QEMU named.
  mkdir -p "$dir/home/data" "$dir/home/config" "$dir/home/cache"
  export XDG_DATA_HOME XDG_CONFIG_HOME XDG_CACHE_HOME
  XDG_DATA_HOME=$(native "$dir/home/data")
  XDG_CONFIG_HOME=$(native "$dir/home/config")
  XDG_CACHE_HOME=$(native "$dir/home/cache")
  unset REIMS_CTL_QEMU REIMS_CTL_UTIL REIMS_CTL_DATA_DIR REIMS_CTL_CONFIG_DIR
  cd "$dir"
  out=$("$root/bin/reims-ctl$exe" --version)
  echo "$out"
  [[ $out == "reims-ctl $version ("* ]] || die "reims-ctl --version says $out, not $version"
  out=$("$root/bin/reims-ctl-gui$exe" --version)
  echo "$out"
  [[ $out == "reims-ctl-gui $version" ]] || die "reims-ctl-gui --version says $out, not $version"
  if [[ -f $root/bin/reims-util$exe ]]; then "$root/bin/reims-util$exe" --version; fi
  for q in "$root"/qemu/bin/qemu-system-*; do
    # On Windows with no PATH, as reims-ctl starts QEMU outside MSYS2: its DLLs are its own.
    if [[ $platform == windows-* ]]; then out=$(PATH='' "$q" -version); else out=$("$q" -version); fi
    echo "${q#"$dir"/}: ${out%%$'\n'*}"
    if [[ $platform == windows-* ]]; then out=$(PATH='' "$q" -device help); else out=$("$q" -device help); fi
    grep -qF '"reims-graphics-pci"' <<<"$out" || die "${q##*/} has no reims-graphics-pci"
  done
  case $platform in
    *-x86_64)
      # An x86-64 VM made with no network, from an installer, an OpenCore image and firmware of
      # its own, empty here: the VM is never started.
      mkdir -p "$dir/given"
      for f in installer.img opencore.img OVMF_CODE.fd OVMF_VARS.fd; do : >"$dir/given/$f"; done
      "$root/bin/reims-ctl$exe" create t --disk-size 1G --installer "$(native "$dir/given/installer.img")" \
        --opencore "$(native "$dir/given/opencore.img")"
      out=$("$root/bin/reims-ctl$exe" command t)
      echo "$out"
      grep -F "reims-vgpu-$version-$platform" <<<"$out" | grep -qF qemu-system-x86_64 ||
        die "reims-ctl command t runs no QEMU of the unpacked archive"
      ;;
    *)
      # doctor fails here where the runner lacks what a VM needs (a GPU, KVM); its QEMU line is
      # what this shows.
      out=$("$root/bin/reims-ctl$exe" doctor 2>&1 || true)
      echo "$out"
      grep -F "reims-vgpu-$version-$platform" <<<"$out" | grep -qF 'QEMU emulator version' ||
        die "reims-ctl doctor finds no QEMU of the unpacked archive"
      ;;
  esac
  echo "check: $root is usable as unpacked"
}

# sudo_told LOG COMMAND...: runs COMMAND with a sudo first on the PATH that adds a line to LOG for
# each call, its arguments, and then runs the host's sudo.
sudo_told() {
  local log=$1 dir real
  shift
  dir=$(mktemp -d "$(unix "${RUNNER_TEMP:-/tmp}")/sudo.XXXXXX")
  real=$(command -v sudo || true)
  : >"$log"
  {
    printf '#!/usr/bin/env bash\nprintf "%%s\\n" "$*" >>%q\n' "$log"
    if [[ -n $real ]]; then printf 'exec %q "$@"\n' "$real"; else printf 'exit 127\n'; fi
  } >"$dir/sudo"
  chmod +x "$dir/sudo"
  PATH="$dir:$PATH" "$@"
}

# sudo_only LOG REGEX: stops where a line of LOG (sudo_told's) is not one REGEX takes whole.
sudo_only() {
  local other
  other=$(grep -vxE "$2" "$1" || true)
  [[ -z $other ]] || die "the install ran sudo for more than it may, which a user is not told of: ${other//$'\n'/; }"
}

user_install() {
  local log out missing want
  # QEMU reads DMGs compressed with bzip2 by libbz2, which not every distribution has under one
  # name (LINUX_LIBRARIES): with the link of the shared one gone, QEMU's build links Debian's static
  # libbz2.a into its programs.
  if [[ $(uname -s) == Linux ]]; then
    sudo apt-get install -y libbz2-dev
    sudo rm "$(dpkg -L libbz2-dev | grep '/libbz2\.so$')"
  fi
  log=$(mktemp "$(unix "${RUNNER_TEMP:-/tmp}")/sudo-log.XXXXXX")
  sudo_told "$log" bash "$ROOT/scripts/install-ctl.sh" --yes
  # apt's lists and packages, in the one sudo that offer_missing runs.
  sudo_only "$log" 'sh -c apt-get update && apt-get install -y "\$@" sh .+'
  echo "install: sudo ran $(wc -l <"$log" | tr -d ' ') times, for the packages alone"
  [[ $(uname -s) == MINGW* || $(uname -s) == MSYS* ]] || return 0
  # The installer ends well without its shortcut, which is a warning to a user.
  [[ -f $(unix "$XDG_DATA_HOME")/applications/reims-ctl.lnk ]] ||
    die "the install made no shortcut to reims-ctl's window: its warning above says why"
  # The runner's account may make symbolic links, so the second run is told that it may not.
  for missing in '' devmode; do
    out=$(REIMS_INSTALL_PRETEND_MISSING=$missing powershell.exe -NoProfile -ExecutionPolicy Bypass \
      -File "$(native "$ROOT/scripts/install.ps1")" -Yes -DryRun | tr -d '\r')
    echo "$out"
    want='Symbolic links can be created'
    [[ -z $missing ]] || want='would turn on Developer Mode'
    grep -qF "$want" <<<"$out" || die "install.ps1's dry run does not say: $want"
  done
}

routes() { # ARCHIVE PLATFORM VERSION STAGE
  local platform=$2 version=$3 stage dir folder exe='' root archive install update label line v log
  stage=$(unix "$4")
  # A user's folder can hold a space, a letter outside ASCII and an apostrophe. On Windows it has
  # no apostrophe here: rustc gives the linker its arguments in a file there, and escapes no
  # apostrophe in it, so no Rust program links where a path of the build holds one.
  folder="routes José's"
  if [[ $platform == windows-* ]]; then exe=.exe folder="routes José"; fi
  dir=$(mktemp -d "$(unix "${RUNNER_TEMP:-/tmp}")/$folder.XXXXXX")
  log=$dir/sudo-log
  mkdir -p "$dir/unpacked"
  root=$(unpack "$1" "$platform" "$version" "$dir/unpacked")
  archive=$("$root/bin/reims-ctl$exe" --version)
  # A user's builds, in this checkout: no version given, the host's checks skipped as the
  # staged install skipped them, and the staged install's QEMU, which install-ctl.sh records.
  unset REIMS_VGPU_VERSION
  export REIMS_INSTALL_SKIP_HOST_CHECKS=1 XDG_DATA_HOME CARGO_INSTALL_ROOT XDG_CACHE_HOME
  # With no SHELL, as a desktop starts a program.
  unset SHELL
  XDG_DATA_HOME=$(native "$stage/data")
  CARGO_INSTALL_ROOT=$(native "$dir/cargo")
  # install-ctl.sh with a cache of its own, so it builds reims-ctl from nothing.
  XDG_CACHE_HOME=$(native "$dir/cache")
  echo "::group::scripts/install-ctl.sh --yes --skip-qemu"
  sudo_told "$log" bash "$ROOT/scripts/install-ctl.sh" --yes --skip-qemu
  sudo_only "$log" 'none'
  echo "::endgroup::"
  install=$("$dir/cargo/bin/reims-ctl$exe" --version)
  # That install's update, which runs install-ctl.sh --update here, on the staged install's cache,
  # whose reims-ctl was built with the version given: built again without it.
  XDG_CACHE_HOME=$(native "$stage/cache")
  touch "$dir/before-update"
  echo "::group::reims-ctl update"
  sudo_told "$log" "$dir/cargo/bin/reims-ctl$exe" update
  sudo_only "$log" 'none'
  echo "::endgroup::"
  [[ $dir/cargo/bin/reims-ctl$exe -nt $dir/before-update ]] || die "reims-ctl update installed no new reims-ctl"
  update=$("$dir/cargo/bin/reims-ctl$exe" --version)
  for label in "the release archive" "scripts/install-ctl.sh" "reims-ctl update"; do
    case $label in
      "the release archive") line=$archive ;;
      scripts/*) line=$install ;;
      *) line=$update ;;
    esac
    echo "$label: $line"
    read -r _ v _ <<<"$line"
    [[ $v == "$version" ]] || die "$label's build prints the version $v, not $version"
  done
  [[ $install == "$archive" && $update == "$archive" ]] ||
    die "the three builds print different version lines"
  echo "routes: the three builds print the same version line, the release archive's"
}

# The files of a release that Reims OS's packages are, REPO's.
repository() { # REPO DIR
  local repo=$1 dir=$2 f files=()
  (cd "$repo" && sha256sum --quiet -c SHA256SUMS) || die "$repo is not what its SHA256SUMS says"
  while read -r _ f; do files+=("${f#\*}"); done <"$repo/SHA256SUMS"
  [[ ${#files[@]} == 5 && -f $repo/reimsos.db && -f $repo/reimsos.files ]] ||
    die "$repo holds ${files[*]}, not three packages, reimsos.db and reimsos.files"
  for f in "${files[@]}"; do
    # GitHub puts a dot for any other character in a file's name.
    [[ $f =~ ^[A-Za-z0-9._-]+$ ]] || die "GitHub would rename $f"
    # reimsos.db is a link to the database's file.
    cp -L "$repo/$f" "$dir/"
  done
  echo "repository: ${files[*]}"
}

# The libraries of THIRD-PARTY.txt's list that a new desktop lacks: read from the distributions'
# package lists, on 2026-12-23 for Arch Linux's plasma-meta and gnome and for Fedora 44's KDE and
# Workstation environments, and on 2026-12-24 for Debian 13's GNOME and KDE tasks, Ubuntu 24.04's
# and 26.04's ubuntu-desktop-minimal and kubuntu-desktop, and openSUSE Tumbleweed's and Leap 16.0's
# GNOME and KDE patterns. Fedora Workstation has them all.
desktop_lacks() {
  cat <<'EOF'
- A new Debian, Ubuntu, Arch Linux or openSUSE with GNOME or KDE Plasma, and a new Fedora KDE, have
  all of those libraries but libfdt, libslirp and libspice-server. To install them:
  Debian, Ubuntu: sudo apt install libfdt1 libslirp0 libspice-server1
  Arch Linux: sudo pacman -S --needed dtc libslirp spice
  Fedora: sudo dnf install libfdt libslirp spice-server
  openSUSE: sudo zypper install libfdt1 libslirp0 libspice-server1
EOF
}

notes() { # weekly|nightly VERSION COMMIT DIR
  local kind=$1 version=$2 commit=$3 dir=$4 qemu_sha url os run channel=''
  [[ $kind != nightly ]] || channel=' -s -- --channel nightly'
  qemu_sha=$(git -C "$ROOT" rev-parse "$commit:vendor/qemu")
  url=$(git -C "$ROOT" config -f .gitmodules submodule.vendor/qemu.url)
  case $kind in
    weekly) echo "reims-vgpu $version, the weekly release, built from master at $commit." ;;
    nightly)
      echo "reims-vgpu $version, a nightly build of master at $commit. Nightly builds are"
      echo "pre-releases, each deleted 7 days after it is published, except the build of master's"
      echo "newest commit, which stays while master does not move."
      ;;
    *) die "notes: $kind is neither weekly nor nightly" ;;
  esac
  cat <<EOF

Each archive holds reims-ctl, reims-util on x86-64 hosts, and the QEMU they run, with
reims-vgpu's device built in. SHA256SUMS lists the archives' SHA-256 hashes. In each archive,
VERSION names the commit and vendor/qemu's commit, THIRD-PARTY.txt lists what in it is not ours
and what its programs need from the system, and guest/ and firmware/prebuilt/ hold the guest's
kexts and the device's option ROM that its reims-ctl carries, with their records.

- Linux binaries are built on Debian 13. They need glibc $GLIBC_FLOOR or later, Ubuntu 24.04's, the
  shared libraries THIRD-PARTY.txt lists, and a Vulkan driver from your distribution.
$(desktop_lacks)
- macOS binaries are ad-hoc signed, not notarized. They come with the libraries of Homebrew's that
  QEMU and reims-vgpu load, Mesa's Vulkan driver among them, which THIRD-PARTY.txt lists with
  their versions, licences and source; Homebrew itself is not needed.
  macOS opens nothing that a browser downloaded and Apple has not checked until you allow it. This
  line, in Terminal, downloads the archive and unpacks it with nothing to allow:
  curl -fsSL https://raw.githubusercontent.com/steelbrain/reims-vgpu/master/scripts/get.sh | sh$channel
  For one you downloaded in a browser, open bin/reims-ctl, then choose Open Anyway in System
  Settings, under Privacy & Security. macOS can ask again for other files in the folder.
- On Windows, right-click the zip, choose Extract All, then open "${OPENER%.exe}" in the folder that
  makes. Inside the zip, before that, it can't start.
  The binaries come with the MSYS2 libraries QEMU loads, which THIRD-PARTY.txt lists with
  their versions and licences. The source of each of those MSYS2 packages is MSYS2's own source
  package, at the version THIRD-PARTY.txt lists.
  They are not signed, so Windows can warn before it runs one of them, or refuse to. See "Windows
  can stop a prebuilt archive's programs" in docs/known-issues.md.
- These are built on GitHub's runners, which don't boot them on a GPU.
- reims-ctl update, run from an unpacked archive, puts the newest weekly release in its place, or
  with --channel nightly the newest nightly.
EOF
  # Reims OS's files, which its jobs give the release only where they passed: the ISO and its
  # package list, or a plain word that they failed.
  os=$dir/reimsos-$version-x86_64
  if [[ -f $os.iso && -f $os.pkgs.txt ]]; then
    cat <<EOF

Reims OS: reimsos-$version-x86_64.iso is the installer ISO of Reims OS, a Linux system for
x86-64 PCs whose job is to run reims-vgpu's VMs, and reimsos-$version-x86_64.pkgs.txt lists the
packages it holds. It is built on CachyOS's and Arch Linux's repositories as they were on the
day, with Reims OS's own packages built from this commit against them: its reims-vgpu is a build
of its own, not the Linux archive above. It boots to a live session that starts the installer,
CachyOS's Calamares, which installs CachyOS's base system and Reims OS's own packages from the
ISO: reims-ctl with its QEMU, and Reims OS's settings. An installed Reims OS updates from these
releases, by sudo pacman -Syu or reims-ctl update: the files named .pkg.tar.zst, reimsos.db and
reimsos.files are what pacman takes, and nothing to download by hand. SHA256SUMS lists the SHA-256
hashes of all of these too.

Anyone at the keyboard of an installed Reims OS has the whole machine: it starts into its user's
session, and neither that nor sudo asks for a password. No password logs in to it from the
network. A disk the installer encrypts still asks for its passphrase at each start.

Source: the source of the archives' binaries and of Reims OS's own packages is this tag of
https://github.com/steelbrain/reims-vgpu, with its submodule vendor/qemu at the commit the tag
records, $qemu_sha, from $url. The ISO's other packages are CachyOS's and Arch Linux's, at the
versions its .pkgs.txt lists; the source of each is that distribution's source package at that
version.
EOF
  else
    run="the run that made this release"
    [[ -z ${GITHUB_RUN_ID:-} ]] ||
      run="$run, ${GITHUB_SERVER_URL:-https://github.com}/${GITHUB_REPOSITORY:-steelbrain/reims-vgpu}/actions/runs/$GITHUB_RUN_ID"
    cat <<EOF

Reims OS: this release has no Reims OS files: Reims OS's build or its check failed in
$run. The archives above are not affected.

Source: the source of every binary here is this tag of https://github.com/steelbrain/reims-vgpu,
with its submodule vendor/qemu at the commit the tag records, $qemu_sha, from $url.
EOF
  fi
}

last_weekly() {
  jq -r --arg re "^$VERSION_RE\$" '
    [.[] | select((.isPrerelease | not) and (.isDraft | not) and (.tagName | test($re)))]
    | sort_by(.publishedAt) | last | .tagName // empty'
}

weekly_due() { # NOW
  jq -r --argjson now "$1" --arg re "^$VERSION_RE\$" '
    [.[] | select((.isPrerelease | not) and (.isDraft | not) and (.tagName | test($re)))]
    | (sort_by(.publishedAt) | last) as $last
    | ($now | gmtime | .[6]) == 1
      or ($last != null and ($last.publishedAt | fromdateiso8601) < $now - 7 * 86400)'
}

nightly_out() { # NOW
  jq -r --argjson now "$1" --arg re "^nightly-$VERSION_RE\$" '
    ($now | strftime("%Y-%m-%d")) as $day
    | any(.[]; .isPrerelease and (.isDraft | not) and (.tagName | test($re))
        and (.publishedAt | startswith($day)))'
}

prune_select() { # NOW KEEP
  jq -r --argjson now "$1" --arg keep "$2" --arg re "^nightly-$VERSION_RE\$" '
    .[]
    | select(.isPrerelease and (.isDraft | not) and (.tagName | test($re)) and .tagName != $keep)
    | select((.publishedAt | fromdateiso8601) < $now - 7 * 86400)
    | .tagName'
}

prune_selftest() {
  local listing now got want
  # Run at 2026-12-15 08:00 UTC, with master's head at the nightly of 2026-12-01, which an idle
  # master keeps.
  now=1797321600
  listing='[
    {"tagName": "2026-12-01.1111111", "isPrerelease": false, "isDraft": false, "publishedAt": "2026-12-01T08:10:00Z"},
    {"tagName": "2026-11-01.2222222", "isPrerelease": false, "isDraft": false, "publishedAt": "2026-11-01T08:10:00Z"},
    {"tagName": "2026-11-15.3333333", "isPrerelease": true, "isDraft": false, "publishedAt": "2026-11-15T08:10:00Z"},
    {"tagName": "nightly-2026-12-01.aaaaaaa", "isPrerelease": true, "isDraft": false, "publishedAt": "2026-12-01T08:10:00Z"},
    {"tagName": "nightly-2026-12-02.bbbbbbb", "isPrerelease": true, "isDraft": false, "publishedAt": "2026-12-02T08:10:00Z"},
    {"tagName": "nightly-2026-12-07.ccccccc", "isPrerelease": true, "isDraft": false, "publishedAt": "2026-12-07T09:00:00Z"},
    {"tagName": "nightly-2026-12-08.ddddddd", "isPrerelease": true, "isDraft": false, "publishedAt": "2026-12-08T08:30:00Z"},
    {"tagName": "nightly-2026-12-14.eeeeeee", "isPrerelease": true, "isDraft": false, "publishedAt": "2026-12-14T08:10:00Z"},
    {"tagName": "nightly-2026-11-20.fffffff", "isPrerelease": false, "isDraft": false, "publishedAt": "2026-11-20T08:10:00Z"},
    {"tagName": "nightly-manual", "isPrerelease": true, "isDraft": false, "publishedAt": "2026-11-01T08:10:00Z"},
    {"tagName": "nightly-2026-11-02.9999999", "isPrerelease": true, "isDraft": true, "publishedAt": null},
    {"tagName": "arm64-last-capable", "isPrerelease": false, "isDraft": false, "publishedAt": "2026-10-01T00:00:00Z"},
    {"tagName": "rehearsal-2026-11-01.4444444", "isPrerelease": true, "isDraft": false, "publishedAt": "2026-11-01T08:10:00Z"},
    {"tagName": "rehearsal-2026-12-10.5555555", "isPrerelease": false, "isDraft": false, "publishedAt": "2026-12-10T08:10:00Z"}
  ]'
  got=$(prune_select "$now" nightly-2026-12-01.aaaaaaa <<<"$listing")
  want=$'nightly-2026-12-02.bbbbbbb\nnightly-2026-12-07.ccccccc'
  echo "prune-selftest: of a listing of weeklies, nightlies and other tags, at 2026-12-15 08:00 UTC, it deletes:"
  echo "  ${got//$'\n'/$'\n'  }"
  [[ $got == "$want" ]] || die "prune-selftest: it should delete exactly: ${want//$'\n'/ }"
  got=$(last_weekly <<<"$listing")
  [[ $got == 2026-12-01.1111111 ]] || die "prune-selftest: the last weekly is $got, not 2026-12-01.1111111"
  echo "prune-selftest: the last weekly is $got"
  # When a weekly is due: a listing, a moment, the answer. The listing's newest weekly was
  # published on Tuesday 2026-12-01 at 08:10 UTC; its nightlies, its weekly marked as a
  # pre-release, its draft and its rehearsals never count (one published on 2026-12-10 would
  # make the weekly not due on 2026-12-15).
  local nightlies case at
  nightlies=$(jq -c '[.[] | select(.tagName | startswith("nightly-"))]' <<<"$listing")
  while read -r case at want; do
    case $case in
      listing) got=$(weekly_due "$at" <<<"$listing") ;;
      empty) got=$(weekly_due "$at" <<<'[]') ;;
      nightlies) got=$(weekly_due "$at" <<<"$nightlies") ;;
    esac
    echo "  weekly due at $(date -u -d "@$at" '+%a %F %R' 2>/dev/null || date -u -r "$at" '+%a %F %R') with $case: $got"
    [[ $got == "$want" ]] || die "prune-selftest: a weekly due at $at with $case is $got, not $want"
  done <<'CASES'
listing 1796198400 false
listing 1796630400 true
listing 1796717100 false
listing 1796717700 true
listing 1797148800 true
listing 1797321600 true
empty 1796630400 true
empty 1797321600 false
nightlies 1797321600 false
nightlies 1796630400 true
CASES
  # Whether the day's nightly is out, for the second run of the day. On 2026-12-14 the listing has
  # one, on 2026-12-20 none; on 2026-11-15 and 2026-11-20 only a pre-release with a weekly's name
  # and a release that is no pre-release, on 2026-12-10 only a rehearsal.
  while read -r at want; do
    got=$(nightly_out "$at" <<<"$listing")
    echo "  nightly out at $(date -u -d "@$at" '+%F %R' 2>/dev/null || date -u -r "$at" '+%F %R'): $got"
    [[ $got == "$want" ]] || die "prune-selftest: a nightly out at $at is $got, not $want"
  done <<'CASES'
1797249600 true
1797292799 true
1797292800 false
1797206399 false
1797768000 false
1794744000 false
1795176000 false
1796904000 false
CASES
  refused_selftest
  publishing_selftest
  echo "prune-selftest: ok"
}

# rehearsing WHAT: stops WHAT unless this is the release workflow's run on a push to
# steelbrain/release-rehearsal, the one run that makes and deletes a rehearsal release.
rehearsing() {
  [[ ${GITHUB_EVENT_NAME:-} == push && ${GITHUB_REF:-} == refs/heads/steelbrain/release-rehearsal ]] ||
    die "$1 makes and deletes a rehearsal release only in the release workflow's run on a push to steelbrain/release-rehearsal; this is ${GITHUB_EVENT_NAME:-no workflow run} on ${GITHUB_REF:-no ref}"
}
# scheduled WHAT: stops WHAT unless this runs in the workflow's run on its schedule, on master.
scheduled() {
  [[ ${GITHUB_EVENT_NAME:-} == schedule && ${GITHUB_REF:-} == refs/heads/master ]] ||
    die "$1 changes releases only in the release workflow's run on its schedule, on master; this is ${GITHUB_EVENT_NAME:-no workflow run} on ${GITHUB_REF:-no ref}: give --dry-run"
}

# publishing: stops publish unless this runs in the workflow's run on its schedule, on master, or in an
# extra release's, a push to steelbrain/release-now.
publishing() {
  case "${GITHUB_EVENT_NAME:-} ${GITHUB_REF:-}" in
    "schedule refs/heads/master" | "push refs/heads/steelbrain/release-now") ;;
    *) die "publish makes releases only in the release workflow's run on its schedule, on master, or in an extra release's, a push to steelbrain/release-now; this is ${GITHUB_EVENT_NAME:-no workflow run} on ${GITHUB_REF:-no ref}: give --dry-run" ;;
  esac
}

# publishing in each kind of run that there is, and that there could be.
publishing_selftest() {
  local event ref want got
  while read -r event ref want; do
    if (GITHUB_EVENT_NAME=$event GITHUB_REF=$ref publishing) 2>/dev/null; then got=yes; else got=no; fi
    echo "  publishes on $event of $ref: $got"
    [[ $got == "$want" ]] || die "prune-selftest: publish on $event of $ref: $got, not $want"
  done <<'CASES'
schedule refs/heads/master yes
push refs/heads/steelbrain/release-now yes
workflow_dispatch refs/heads/master no
workflow_dispatch refs/heads/development no
push refs/heads/master no
push refs/heads/development no
push refs/heads/steelbrain/release-rehearsal no
pull_request refs/pull/1/merge no
pull_request_target refs/heads/master no
CASES
}

# refused COMMIT SAID: why GitHub refused a release of COMMIT with SAID, gh's error, where it is that
# master's workflow files changed since the run began; nothing where it is not that. GitHub lets
# only a token with the permission "workflows" make a release, and so a tag, of a commit whose files
# under .github/workflows differ from the default branch's, and a run's own token never has it. It
# answers 404, or 403.
refused() { # COMMIT SAID
  local dir=.github/workflows
  grep -qE 'HTTP 40[34]' <<<"$2" || return 0
  git -C "$ROOT" fetch -q --depth 1 origin refs/heads/master || return 0
  [[ $(git -C "$ROOT" rev-parse "$1:$dir") != "$(git -C "$ROOT" rev-parse "FETCH_HEAD:$dir")" ]] || return 0
  echo "GitHub refused the release because $dir changed on master while this run built ${1:0:10}: a run's own token may not tag a commit whose workflow files differ from master's. Running this again fails the same way. The next scheduled run, 08:00 or 12:00 UTC, makes the release from master's new commit."
}

# refused on a repository of its own: master's workflow files as they were at the commit, then
# changed, and another error of GitHub's.
refused_selftest() {
  local tmp first got git
  tmp=$(mktemp -d)
  git=(git -c user.name=t -c user.email=t@example.invalid -c commit.gpgsign=false -C "$tmp/master")
  git init -q -b master "$tmp/master"
  mkdir -p "$tmp/master/.github/workflows"
  echo one >"$tmp/master/.github/workflows/release.yml"
  "${git[@]}" add .github && "${git[@]}" commit -q -m one
  first=$("${git[@]}" rev-parse HEAD)
  git clone -q "$tmp/master" "$tmp/run"
  echo other >"$tmp/master/file"
  "${git[@]}" add file && "${git[@]}" commit -q -m two
  got=$(ROOT=$tmp/run refused "$first" "HTTP 403: Resource not accessible by integration")
  [[ -z $got ]] || die "prune-selftest: with master's workflow files as they were, publish says: $got"
  echo two >"$tmp/master/.github/workflows/release.yml"
  "${git[@]}" commit -q -a -m three
  got=$(ROOT=$tmp/run refused "$first" "HTTP 502: Bad Gateway")
  [[ -z $got ]] || die "prune-selftest: of an error that is no refusal, publish says: $got"
  got=$(ROOT=$tmp/run refused "$first" "HTTP 403: Resource not accessible by integration")
  [[ $got == *"changed on master while this run built ${first:0:10}"* ]] ||
    die "prune-selftest: with master's workflow files changed, publish says: ${got:-nothing}"
  rm -rf "$tmp"
  echo "  of a refusal after master's workflow files changed: $got"
}

# run DRY COMMAND...: COMMAND, or with DRY set, the command printed as a shell would read it.
run() {
  local dry=$1
  shift
  if [[ -n $dry ]]; then
    printf 'would run:'
    printf ' %q' "$@"
    echo
  else
    "$@"
  fi
}

publish() { # nightly|weekly VERSION COMMIT DIR [--dry-run]
  local kind=$1 version=$2 commit=$3 dir=$4 dry='' tag files notes args last said why
  [[ ${5:-} == --dry-run ]] && dry=1
  [[ -n $dry ]] || publishing
  files=("$dir"/*)
  [[ -f $dir/SHA256SUMS && ${#files[@]} -ge 2 ]] || die "$dir holds no archives and SHA256SUMS"
  notes=$(mktemp)
  notes "$kind" "$version" "$commit" "$dir" >"$notes"
  case $kind in
    nightly)
      tag=nightly-$version
      args=(--prerelease --latest=false --title "$tag" --notes-file "$notes")
      ;;
    weekly)
      tag=$version
      last=$(gh release list --limit 1000 --exclude-drafts --exclude-pre-releases \
        --json tagName,isPrerelease,isDraft,publishedAt | last_weekly)
      # GitHub's generated notes list the pull requests since the last weekly. The first
      # weekly has none before it, so it carries only its own notes: generated from no
      # start, the list would run over the whole history.
      args=(--latest --title "$tag" --notes-file "$notes")
      [[ -z $last ]] || args+=(--generate-notes --notes-start-tag "$last")
      ;;
    *) die "publish: $kind is neither nightly nor weekly" ;;
  esac
  echo "== the $kind release's notes, before GitHub's"
  cat "$notes"
  said=$(mktemp)
  if ! run "$dry" gh release create "$tag" "${files[@]}" --target "$commit" "${args[@]}" 2>"$said"; then
    cat "$said" >&2
    why=$(refused "$commit" "$(<"$said")")
    die "the $kind release $tag was not made. ${why:-What gh says is above}"
  fi
  cat "$said" >&2
  rm -f "$notes" "$said"
  [[ -z $dry ]] || return 0
  # Read back: a nightly is a pre-release and a weekly is not.
  local pre
  pre=$(gh release view "$tag" --json isPrerelease --jq .isPrerelease)
  [[ ($kind == nightly && $pre == true) || ($kind == weekly && $pre == false) ]] ||
    die "the $kind release $tag reads isPrerelease $pre"
  echo "published $tag (isPrerelease $pre)"
}

prune() { # VERSION [--dry-run]
  local keep=nightly-$1 dry='' tags tag
  [[ ${2:-} == --dry-run ]] && dry=1
  [[ -n $dry ]] || scheduled prune
  tags=$(gh release list --limit 1000 --json tagName,isPrerelease,isDraft,publishedAt |
    prune_select "$(date -u +%s)" "$keep")
  [[ -n $tags ]] || { echo "no nightly is older than 7 days, but $keep, which stays"; return 0; }
  while read -r tag; do
    run "$dry" gh release delete "$tag" --yes --cleanup-tag
  done <<<"$tags"
}

cmd=${1:-}
[[ $# -gt 0 ]] && shift
rehearse() { # VERSION COMMIT DIR
  local version=$1 commit=$2 dir=$3 tag notes files got want pre at small tmp sum listed
  rehearsing rehearse
  tag=rehearsal-$version
  files=("$dir"/*)
  [[ -f $dir/SHA256SUMS && (${#files[@]} == 5 || ${#files[@]} == 12) ]] ||
    die "rehearse: $dir holds ${#files[@]} files, not the four archives, Reims OS's seven where its jobs passed, and SHA256SUMS"
  notes=$(mktemp)
  notes nightly "$version" "$commit" "$dir" >"$notes"
  gh release create "$tag" "${files[@]}" --target "$commit" --prerelease --latest=false \
    --title "$tag" --notes-file "$notes"
  rm -f "$notes"
  pre=$(gh release view "$tag" --json isPrerelease --jq .isPrerelease)
  [[ $pre == true ]] || die "rehearse: $tag reads isPrerelease $pre"
  # Each file by its name and its size in bytes, the ISO's among them.
  got=$(gh release view "$tag" --json assets --jq '.assets[] | "\(.name) \(.size)"' | sort)
  want=$(find "$dir" -mindepth 1 -maxdepth 1 -type f -printf '%f %s\n' | sort)
  [[ $got == "$want" ]] || die "rehearse: $tag holds ${got//$'\n'/, }, not ${want//$'\n'/, }"
  at=$(git -C "$ROOT" ls-remote --tags --refs origin "refs/tags/$tag" | cut -f1)
  [[ $at == "$commit" ]] || die "rehearse: the tag $tag is at ${at:-nothing}, not $commit"
  small=$(find "$dir" -name 'reims-vgpu-*' -printf '%s %f\n' | sort -n | awk 'NR == 1 { print $2 }')
  tmp=$(mktemp -d)
  gh release download "$tag" --pattern "$small" --dir "$tmp"
  sum=$(sha256sum "$tmp/$small" | cut -d' ' -f1)
  listed=$(awk -v f="$small" '$2 == f { print $1 }' "$dir/SHA256SUMS")
  [[ -n $listed && $sum == "$listed" ]] ||
    die "rehearse: $small, downloaded from $tag, has the SHA-256 $sum, not ${listed:-none}, SHA256SUMS's"
  echo "rehearse: published $tag, a pre-release, its tag at $commit, with: ${got//$'\n'/ }"
  echo "rehearse: $small, downloaded from it, has the SHA-256 SHA256SUMS lists, $sum"
}

rehearsal_cleanup() { # VERSION
  local tag=rehearsal-$1 releases i
  rehearsing rehearsal-cleanup
  releases=$(gh release list --limit 1000 --json tagName --jq '.[].tagName')
  if grep -qxF "$tag" <<<"$releases"; then
    gh release delete "$tag" --yes --cleanup-tag
  fi
  # A tag with no release: a create that stopped after making it.
  if [[ -n $(git -C "$ROOT" ls-remote --tags --refs origin "refs/tags/$tag") ]]; then
    gh api -X DELETE "repos/$GH_REPO/git/refs/tags/$tag"
  fi
  # Read back, a few times, should GitHub's answers trail the delete.
  for i in 1 2 3 4 5 6; do
    releases=$(gh release list --limit 1000 --json tagName --jq '.[].tagName')
    if ! grep -qxF "$tag" <<<"$releases" &&
      [[ -z $(git -C "$ROOT" ls-remote --tags --refs origin "refs/tags/$tag") ]]; then
      echo "rehearsal-cleanup: neither the release $tag nor its tag exists (read $i)"
      return 0
    fi
    sleep 10
  done
  die "rehearsal-cleanup: $tag is still there after its delete"
}

case $cmd in
  version) [[ $# == 0 ]] || die "usage: version"; version ;;
  install) [[ $# == 0 ]] || die "usage: install"; user_install ;;
  package) [[ $# == 4 ]] || die "usage: package PLATFORM VERSION STAGE OUT"; package "$@" ;;
  check) [[ $# == 3 ]] || die "usage: check ARCHIVE PLATFORM VERSION"; check "$@" ;;
  routes) [[ $# == 4 ]] || die "usage: routes ARCHIVE PLATFORM VERSION STAGE"; routes "$@" ;;
  repository) [[ $# == 2 ]] || die "usage: repository REPO DIR"; repository "$@" ;;
  weekly-due) [[ $# == 1 ]] || die "usage: weekly-due NOW < LISTING"; weekly_due "$@" ;;
  nightly-out) [[ $# == 1 ]] || die "usage: nightly-out NOW < LISTING"; nightly_out "$@" ;;
  prune-selftest) [[ $# == 0 ]] || die "usage: prune-selftest"; prune_selftest ;;
  publish)
    [[ $# == 4 || ($# == 5 && $5 == --dry-run) ]] || die "usage: publish nightly|weekly VERSION COMMIT DIR [--dry-run]"
    publish "$@"
    ;;
  prune)
    [[ $# == 1 || ($# == 2 && $2 == --dry-run) ]] || die "usage: prune VERSION [--dry-run]"
    prune "$@"
    ;;
  rehearse) [[ $# == 3 ]] || die "usage: rehearse VERSION COMMIT DIR"; rehearse "$@" ;;
  rehearsal-cleanup) [[ $# == 1 ]] || die "usage: rehearsal-cleanup VERSION"; rehearsal_cleanup "$@" ;;
  *) sed -n '2,/^set -euo/p' "$0" | sed -e '$d' -e 's/^# \{0,1\}//' >&2; exit 2 ;;
esac
