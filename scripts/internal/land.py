#!/usr/bin/env python3
"""Lands finished branches: freezes one tip, runs the checks its changes ask for as potluck jobs,
and moves origin's development and master to it.

  scripts/internal/land.py [--push] [--boot CMD]... BRANCH...
  scripts/internal/land.py --leg LEG... COMMIT
  scripts/internal/land.py --dry-run BRANCH... | --range BASE..TIP

1. Freeze: BRANCHes are rebased, in their order, on origin's development, in a worktree of their
   own, whose HEAD is the tip that every job runs (target/land/<landing> in the main checkout, with
   the jobs' logs beside it). A branch that
   descends from it already keeps its commits, so a merge of a user's pull request stays a merge.
   The branches themselves are left as they are.
2. Plan: the changed paths give the legs (Plan, below), as AGENTS.md's "Checking a change" does.
   What GitHub's CI covers gets no leg (docs/development.md, "CI"), but for clippy and the tests of the
   modules of reims-ctl that changed.
   A branch with a fix of product code, a `:bug:` commit, and no test added or changed in it is
   refused, but where the fix's message has a line `No test: WHY`, which the landing prints. So is a
   fix without a line that says what keeps its kind from coming back, `Guard: ...`, in its message or a
   later commit's of its branch. So is a landing with a commit that names one of QEMU's its tip's does not
   hold, and one that adds a file macOS writes by itself (`._*`, `.DS_Store`).
3. The cheap legs run first, together. One red stops the landing there.
4. The other legs run together. The first red cancels the rest. A GPU leg whose few failing tests
   pass when run once more, by themselves on the card, is green, but not where one's process died by a
   signal: load makes a test late, and doesn't make it crash. The tests a change adds or changes run up to
   20 times more on one card, and so do the C API's where it changes unsafe code, a thread or a Drop: a red
   there stays one.
5. Origin is read again. Where it moved, the tip is rebased, and a leg runs again only where what
   came in asks for it too. A leg both do not ask for keeps its result.
6. With --push, development and master move to the tip in one push, without force, and are read
   back. A commit of QEMU's that this checkout's vendor/qemu has goes to its fork right before.
   The main checkout's development follows where it is checked out and clean, tidy_disk.py removes
   what landings and lanes leave on this machine's disk and says what is left, and two runs go
   after it: the Windows host's tests, and tests-at-rest, for which a machine must be empty. Either is left
   to a later landing that asks for it too and comes before it begins.
   Nothing waits for those, so a landing keeps a record that it owes them until they end green. The next
   push is refused while a run ended red, or never ended, that nobody explained (--behind).

  --push        push once every leg is green; without it the landing ends there
  --boot CMD    a guest boot as a leg: CMD runs here with the shell, in the frozen tree, with
                LAND_TIP set, dispatches its own potluck job and passes with exit 0
  --no-guard WHY
                land fixes that name no guard: say why
  --no-boot WHY the plan asks for a boot and the change cannot alter what a guest sees: say why
  --skip LEG=WHY
                the plan asks for LEG (or "windows", the Windows host's tests) and the change cannot
                affect it: say why, as AGENTS.md's "Checking a change" asks. That it was green at another
                tip is no such reason: --checked
  --green LEG=JOB
                a job that a lane ran by itself checked what LEG would: it ended green, and the commit it ran
                has every file that this landing changes as the tip has it. Cargo.toml and Cargo.lock may name
                another commit of metal2vulkan there, of which our build takes the same (taken_of()): one tested
                before it was public, as another commit then is. Its commit is potluck's record of
                it or, of an older job, its log's line `COMMIT <sha>` or `test-archive: run <sha>`
  --checked TIP every leg of an earlier call, without --push, was green at TIP: a leg it ran runs again only
                where the tree to be pushed is not TIP's, and then the cheap ones always, and another where
                the difference asks for it. The trees are compared after the last rebase
  --fixes-ci    this landing mends the red run on master, which otherwise stops a push. Once it landed, that run
                stops none after it: they need not wait for the mend's own run
  --behind TIP=WHY
                a run behind the landing of TIP, the Windows host's tests or tests-at-rest, ended red, or never
                ended: say what it found and who mends it. Kept beside that landing's logs, and printed by each
                later one until such a run ends green
  --card KIND=ID/NODE
                the tests on the GPUs of KIND run on that card alone, for a change that is about it
  --after TIP   stack on TIP, the tip of a landing still under way, and check now: the push waits until
                origin has TIP. Where that landing ends red, stop this one
  --leg LEG     run LEG alone, whatever the change asks for, on COMMIT as it is, and push nothing
  --again LEG   run LEG again though its job at this tip ended, or it was green on the same files
  --priority N  the jobs' potluck priority, 5 unless said: lower for a trial of what is not to land yet, so
                that it waits behind what is
  --dry-run     print the legs and their commands, and dispatch nothing
  --range A..B  with --dry-run, the legs of a range already in the history

A leg that was green runs no more on the same files with the same commands, whichever call ran it, a --leg
included: the later one says which log it goes by.
A second call for the same branches on the same development joins the jobs the first queued. A call that is
stopped (SIGINT, SIGTERM) or meets a red leg cancels its jobs; one that is killed leaves them to a second call.
Exit: 0 landed (or green, without --push); 1 a red leg, or a push refused; 2 nothing started;
4 landed, and a run behind the push is red.

Machines: git's configuration names those that a leg of each kind may take, one value each, in the order to
try them. A landing takes the first with room. Where none has any, the leg queues on each of them, and the
first to start it runs it. One that a queued job wants to itself is left to that where there is another, and a leg
that still waits asks for it again every two minutes:
  git config --add land.linux "node=NAME"
  git config --add land.nvidia "node=NAME gpu=ID"
The kinds are linux; lints (a Linux machine with cbindgen); amd, nvidia, intel; atrest, a Radeon that shares its
machine's memory and power, for the tests that run one at a time with the machine to themselves; conformance, a VA-API
card for h264-check.sh and hevc-check.sh; and mac. linux and lints need a machine named. Without one of the others, the
Linux GPUs' tests leave that kind out and say so, and the Mac's legs go to any. Every job goes through
dispatch.sh, which sends none to a machine of land.never: that names those that take no job of ours, or `none`.
A leg waits where dispatch.sh refuses it, as the machine takes one job of ours at a time (land.onejob), or a
number of those without a card (land.atmost). Where that number is 0, only legs with a card go there. land.cpus
names the CPUs that a job may have on a machine. A machine that a lane holds (hold.py, land.hold) is left to it: its
legs go to another machine or wait, and those that wait there already as the hold is set are taken back.
land.macdriver "DIRECTORY@COMMIT" is a repository to carry to the Mac with KosmicKrisp in it
(scripts/internal/mac-tests.sh), where Homebrew's mesa is not installed. land.streams is a directory every
Linux machine has, where the conformance suite keeps its streams between runs
(scripts/internal/conformance.sh), and where the ignored VA-API tests of reims-vgpu read them. land.qemuimg
is a qemu-img that runs on every Linux machine, for reims-ctl's tests, which fail on a machine without one.
land.tools is a directory every Linux machine has, with the cbindgen that the lints run on a machine without one.
"""

import argparse
import contextlib
import fcntl
import hashlib
import itertools
import json
import os
import re
import shlex
import signal
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.dont_write_bytecode = True  # beside this script, in a checkout that jobs are sent from
from cancel import sent as jobs_sent  # noqa: E402
from hold import against, timed  # noqa: E402

KINDS = {"mac": "macos gpu=apple", "linux": "linux", "lints": "linux", "amd": "linux gpu=amd", "conformance": "linux gpu=amd"}

# --------------------------------------------------------------------------------------------
# What a change asks for.

CTL = ("crates/reims-ctl", "crates/reims-ctl-gui", "crates/reims-restore")


# The tests' files are in a folder with a space, an apostrophe and letters outside ASCII in its name, as a person's
# may be, and as in GitHub's runs of them (.github/odd-host.sh).
CTL_FOLDER = 'export TMPDIR="${TMPDIR:?}/Zoë Łuk\'s VMs"; mkdir -p "$TMPDIR"\n'
CTL_TESTS = CTL_FOLDER + "$LAND_CTL_TESTS"
# How a source of reims-ctl's shows that a test in it reads every source: it picks the files of a directory that end
# in `.rs`.
READS_ALL = '== "rs")'


def ctl_tests(sources=None):
    """nextest's calls for the tests of the modules that SOURCES, files of reims-ctl's three workspaces, are in, with
    what is beside each: src/usb/linux.rs asks for `usb::`. All of them without SOURCES, as GitHub's CI runs them."""
    line = "cargo nextest run --no-fail-fast --manifest-path {}/Cargo.toml --workspace"
    if sources is None:
        return "\n".join(line.format(w) for w in CTL)
    asked = {}
    for path in sources:
        found = re.search(rf"^({'|'.join(CTL)})/(?:.*/)?src/(?!bin/)(.*)\.rs$", path)
        if found:
            *above, name = found[2].split("/")
            module = "::".join(above) or ("tests" if name in ("lib", "main") else name)
            asked.setdefault(found[1], set()).add(f"test(/^{module}::/)")
    return "\n".join(f"{line.format(w)} --no-tests=pass -E '{' | '.join(sorted(asked[w]))}'" for w in CTL if w in asked)


def ctl_sources(repo, tip):
    """nextest's calls for the modules of reims-ctl's at TIP with a test that reads every source (READS_ALL)."""
    found = git("grep", "-lF", READS_ALL, tip, "--", *(f"{w}/*/src/*.rs" for w in CTL), *(f"{w}/src/*.rs" for w in CTL),
                cwd=repo, check=False).stdout
    return ctl_tests([line.partition(":")[2] for line in found.splitlines()])


class Step:
    """One potluck job of a leg: its shell lines, and what it reserves: about 1.25 times the most RAM it
    was seen to take, and no more, as what a machine has free decides when it starts."""

    def __init__(self, body, minutes, ram, cpu=16, gpu=False):
        self.body, self.minutes, self.ram, self.cpu, self.gpu = body, minutes, ram, cpu, gpu


class Leg:
    """A leg: the kind of machine it takes and its steps, each in the workspace of the one before."""

    def __init__(self, kind, steps, cheap=False):
        self.kind, self.steps, self.cheap = kind, steps, cheap


class Archive:
    """The library's tests on Linux GPUs, of the kinds named: scripts/internal/test-archive.sh builds them
    once for the tip and runs them on each card, or, AT_REST, those that make an rt device one at a time from the
    card's lowest clock. It runs here, in the frozen tree, and dispatches its own jobs."""

    cheap = False

    def __init__(self, kinds, *arguments, at_rest=False):
        self.kinds, self.arguments, self.at_rest = kinds, arguments, at_rest


# The tests of the video arms on a card, which `cargo test` leaves out (#[ignore]): the video crate's, and those of
# reims-vgpu's arms over it. Not NVENC's and NVDEC's timing run, nor the two tests whose streams no machine keeps
# (crates/reims-vgpu-video/tools/nv-streams.sh makes them).
VIDEO_VAAPI = ("package(reims-vgpu-video) & test(/^vaapi::/)"
               " | package(reims-vgpu) & test(/^graphics::(vaapi::|video_harness::card::.*_on_va_api$)/)")
VIDEO_NVIDIA = ("package(reims-vgpu-video) & test(/^nvidia::/)"
                " | package(reims-vgpu) & test(/^graphics::(nvidia::|video_harness::card::.*_on_nvdec$)/)"
                " - test(/^graphics::nvidia::tests::(landing::time_each_way_a_picture_lands"
                "|an_hevc_picture_lands_in_its_guest_format_as_the_software_decode_has_it"
                "|a_4_4_4_picture_whose_pass_ends_in_an_error_fails_and_its_scratch_is_taken_again)$/)")
# Of those over VA-API, what no Radeon runs: an encoder that rests for over a second, then a second one. That order hung
# the video engine of a Radeon 780M, whose kernel then resets it (docs/video/bugs.md, U27). Intel's cards run it.
NOT_ON_AMD = "test(/::a_late_frame_starts_the_session_again_once_the_gpu_is_done$/)"

# rustdoc as GitHub's job of it runs it (ci.yml, linux-doc), for Linux and for Windows. Clippy reads no link of a
# doc comment, and two changes of one night had broken ones that only this found (2026-12-30).
DOCS = """export RUSTDOCFLAGS="-D warnings"
DOC_FEATURES=reims-vgpu-vulkan/testkit,reims-vgpu/testkit,reims-vgpu-window/sdl-no-link
cargo doc --workspace --no-deps --document-private-items --keep-going --features "$DOC_FEATURES"
rustup target add x86_64-pc-windows-gnullvm
cargo doc --workspace --no-deps --document-private-items --keep-going --target x86_64-pc-windows-gnullvm --features "$DOC_FEATURES"
"""

# In the order they are printed.
LEGS = {
    # The lints of the crates the change reaches (xtask/src/since.rs), for both Linux targets and Windows, and xtask's
    # tests, which hold the docs and the records to the code.
    "lints": Leg("lints", [Step(
        "cargo xtask header --check\ncargo xtask check --lints --since $LAND_BASE\ncargo nextest run -p xtask",
        25, 6)], cheap=True),
    "docs": Leg("linux", [Step(DOCS, 25, 6)], cheap=True),
    # Clippy for the Mac, for its own files, which nothing else reads. No lint runs on the Mac: it is a
    # person's computer, and three landings' lints there at once brought it to a load of 240.
    "lints-mac": Leg("linux", [Step("scripts/internal/mac-lints.sh library", 25, 6)], cheap=True),
    "ctl-lints": Leg("linux", [Step("scripts/internal/mac-lints.sh ctl", 25, 6)], cheap=True),
    # The tests that read every source of reims-ctl's, which any change to one can turn red, a test's own among them.
    "ctl-sources": Leg("linux", [Step(CTL_FOLDER + "$LAND_CTL_SOURCES", 15, 7)], cheap=True),
    "ctl-tests": Leg("linux", [Step(CTL_TESTS, 30, 7)], cheap=True),
    "tests-mac": Leg("mac", [
        Step("scripts/internal/mac-tests.sh build", 40, 7),
        Step("scripts/internal/mac-tests.sh device", 20, 8, gpu=True),
    ]),
    "tests-gpus": Archive(("amd", "nvidia", "intel")),
    # On Intel too: its driver lays an encoder's inputs out in tiles, and the test that holds a filled frame to an
    # uploaded one byte for byte is left out on a Radeon until its machine has Linux 7.3.10 (.config/nextest.toml).
    "video-vaapi": Archive(("amd", "intel"), "--run-ignored", "only", "-E", VIDEO_VAAPI),
    "video-nvidia": Archive(("nvidia",), "--run-ignored", "only", "-E", VIDEO_NVIDIA),
    # The tests that make an rt device once more, one at a time from the card's lowest clock, on a machine with nothing
    # else to do: 3 minutes. A clear that the driver lost there passed every suite (docs/lessons.md). It runs behind
    # the push (BEHIND), as no landing is to wait for a whole machine.
    "tests-at-rest": Archive(("atrest",), at_rest=True),
    "conformance": Leg("conformance", [Step("scripts/internal/conformance.sh", 60, 7, gpu=True)]),
    "videotoolbox": Leg("mac", [Step("crates/reims-vgpu-video/tools/vt-check.sh", 40, 12, gpu=True)]),
}
DEVICE_LEGS = ("tests-mac", "tests-gpus")
# What a Mac alone runs, in the crates that the C harness links: a file under a macos or videotoolbox module's name,
# or one that names the system.
OF_A_MAC = (re.compile(r"^crates/reims-vgpu(-c|-graphics|-video|-vulkan|-window|-wireless)?/.*\.rs$"),
            re.compile(r"/(macos|videotoolbox)(/|\.rs$)"), 'target_os = "macos"')
# What runs behind the push: its name in a landing's directory, and in what is said.
WINDOWS, AT_REST = "windows", "tests-at-rest"
BEHIND = {WINDOWS: "the Windows host's tests", AT_REST: "the tests from the clock at rest"}

BUILD = r"Cargo\.(toml|lock)|rust-toolchain\.toml|\.cargo/"
# Each rule: the paths it takes, and the legs they ask for. A path takes every rule it matches.
RULES = [(re.compile(pattern), legs) for pattern, legs in (
    # The library's workspace. The crates with a test that makes a GPU device, and what they build
    # from, take the GPU legs. The tests of the others run on GitHub's three systems.
    (rf"^({BUILD}|\.config/|clippy\.toml|rustfmt\.toml|xtask/|tests/|crates/reims-vgpu[^/]*/)", ("lints",)),
    (rf"^({BUILD}|crates/reims-vgpu[^/]*/(?!.*\.md$))", ("docs",)),
    (r"^crates/reims-vgpu.*/(macos|videotoolbox)(/|\.rs$)", ("lints-mac",)),
    (rf"^({BUILD}|tests/|crates/reims-vgpu(-vulkan|-c|-graphics|-video)?/(?!tools/))", DEVICE_LEGS),
    (rf"^({BUILD}|crates/reims-vgpu(-vulkan|-c|-graphics)?/(?!tools/))", (AT_REST,)),
    (r"^crates/reims-vgpu(-video/(?!tools/)|/src/(video|graphics/(vaapi|video)))", ("video-vaapi",)),
    (r"^crates/reims-vgpu(-video/(?!tools/)|/src/(video|graphics/(nvidia|video)))", ("video-nvidia",)),
    # The kernels that write a VA-API encoder's inputs and copy a decoded picture are among the platform's.
    (r"^crates/reims-vgpu-vulkan/(src/gpu/shaders\.metal|metallibs/shaders\.metallib)$", ("video-vaapi",)),
    (r"^crates/reims-vgpu-video/src/(vaapi|codec)", ("conformance",)),
    (r"^crates/reims-vgpu(-video/src/(videotoolbox|codec)|/src/graphics/videotoolbox)", ("videotoolbox",)),
    # reims-ctl: its legs are clippy, and the tests of the modules that changed or read a changed file (Plan).
    (r"^(crates/reims-(ctl|ctl-gui|restore)/|Makefile$)", ("ctl-lints",)),
    # The records of the prebuilt ROM and kext sets, which prove that they build, and README.md.
    (r"^(guest/|firmware/|README\.md$)", ("lints",)),
    # This script and those beside it, whose tests xtask's run.
    (r"^scripts/internal/(land|dispatch|hold|cancel|without-card|tidy_disk|keep_qemu|dev[-_]env|mini[-_]base|test[-_]archive|at-rest|windows[-_](gpu|tests))", ("lints",)),
)]
# Paths that ask for no leg by themselves. A path neither here nor in a rule takes every library leg.
NONE = re.compile(r"^(docs/|os/|assets/|scripts/|\.github/|LICENSES?|vendor/qemu$|\.git[a-z]+$|[^/]+\.md$"
                  r"|crates/.*\.md$|guest/.*\.md$|firmware/.*\.md$)")
TEXT = re.compile(r"\.md$|^assets/|^LICENSES?")

TURN = 30  # seconds between two looks for the end of another landing's run behind the push

# What only a guest's boot checks (AGENTS.md, "Checking a change").
BOOTS = [(re.compile(pattern), why) for pattern, why in (
    (r"^vendor/qemu$", "QEMU moved"),
    (r"^crates/reims-vgpu/src/graphics/(device_info|guest_drivers)\.rs$"
     r"|^crates/reims-vgpu-vulkan/src/(rt_platform/answers|gpu/caps)\.rs$", "what the guest's device is told"),
    (r"^crates/reims-vgpu-c/include/", "the C API QEMU calls"),
    (r"^firmware/ambrosia/.*\.(c|h|S|plist)$", "the module an arm64 guest's firmware runs"),
)]
DEATHS = re.compile(r"^[-+](?!\s*//).*\b(fatal(_with_detail)?|unrepresentable|metal_reads_near_null)\(", re.M)
CI_SKIP = re.compile(r"\[(ci skip|skip ci|no ci|skip actions|actions skip)\]|^skip-checks: *true", re.I | re.M)


def git(*args, cwd=None, check=True):
    r = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, errors="replace", stdin=subprocess.DEVNULL)
    if check and r.returncode != 0:
        stop(f"git {' '.join(args)}: {r.stderr.strip() or r.stdout.strip()}")
    return r.stdout.strip() if check else r


def stop(text, code=2):
    print(f"land: {text}", file=sys.stderr, flush=True)
    os._exit(code) if threading.current_thread() is not threading.main_thread() else sys.exit(code)


def say(text):
    print(f"{time.strftime('%H:%M:%S')} {text}", flush=True)


class Plan:
    """What the paths changed from BASE to TIP ask for: `legs`, `boots` (why, for each) and `notes`."""

    def __init__(self, repo, base, tip):
        self.paths = [p for p in git("diff", "--no-renames", "--name-only", base, tip, cwd=repo).splitlines() if p]
        legs, unknown = set(), []
        for path in self.paths:
            asked = [r for r in RULES if r[0].search(path)]
            if TEXT.search(path) and path != "README.md":
                # Text asks for a leg only where a test reads it, below.
                asked = []
            elif not asked and not NONE.search(path):
                unknown.append(path)
            legs.update(leg for _, names in asked for leg in names)
        if unknown:
            legs.update(("lints", "docs", "lints-mac", *DEVICE_LEGS, AT_REST))
        linked, named, system = OF_A_MAC
        linked = [path for path in self.paths if linked.search(path)]
        says = git("grep", "-lF", system, tip, "--", *linked, cwd=repo, check=False).stdout if linked else ""
        self.of_a_mac = [p for p in linked if named.search(p) or f"{tip}:{p}" in says.splitlines()]
        if self.of_a_mac:
            legs.add("tests-mac")
        # A file the tests read by its path, wherever it is.
        read_by_library = self.read(repo, tip, ["*.rs", *(f":!{w}" for w in CTL)])
        self.ctl = ctl_tests([*self.paths, *self.readers(repo, tip, [f"{w}/*.rs" for w in CTL])])
        if self.ctl:
            legs.add("ctl-tests")
        self.sources = ""
        if any(path.endswith(".rs") and path.startswith(tuple(f"{w}/" for w in CTL)) for path in self.paths):
            self.sources = ctl_sources(repo, tip)
        if self.sources:
            legs.add("ctl-sources")
        self.behind = [AT_REST] if AT_REST in legs else []
        self.legs = [name for name in LEGS if name in legs and name != AT_REST]
        self.unknown = unknown

        self.boots = sorted({why for path in self.paths for pattern, why in BOOTS if pattern.search(path)})
        vulkan = [p for p in self.paths if re.search(r"^crates/reims-vgpu(-vulkan)?/src/(?!.*tests?[/.]).*\.rs$", p)]
        if vulkan and DEATHS.search(git("diff", "-U0", base, tip, "--", *vulkan, cwd=repo)):
            self.boots.append("what ends the process")
        self.pin = "Cargo.toml" in self.paths and pin(repo, base) != pin(repo, tip)
        if self.pin:
            self.boots.append("metal2vulkan's pin moved")
        if any(leg in self.legs for leg in DEVICE_LEGS):
            self.behind.insert(0, WINDOWS)
        self.repeat = repeat(repo, base, tip) if "tests-gpus" in self.legs else None
        # What GitHub's CI has to run for: a text that reims-ctl's tests alone read was checked here.
        self.code = [p for p in self.paths if not TEXT.search(p) or p in read_by_library]

    def read(self, repo, tip, where):
        """The changed paths outside the crates' sources that a string of the sources at WHERE ends with."""
        hits = self.grep(repo, tip, where, "-ohF")
        return {p for p in self.paths if not p.endswith(".rs") and p + '"' in hits}

    def readers(self, repo, tip, where):
        """The sources at WHERE that have such a string: of a file at the top one that climbs to it, as many a
        directory has a Makefile."""
        return [line.partition(":")[2] for line in self.grep(repo, tip, where, "-lF", top="../").splitlines()]

    def grep(self, repo, tip, where, how, top=""):
        paths = [p if "/" in p else top + p for p in self.paths if not p.endswith(".rs")]
        return "".join(git("grep", how, *(x for p in paths[at:at + 200] for x in ("-e", p + '"')), tip, "--", *where,
                           cwd=repo, check=False).stdout for at in range(0, len(paths), 200))

    def show(self, repo):
        print(f"{len(self.paths)} changed paths")
        folded = with_the_suite(self.legs)
        for name in self.legs:
            leg = LEGS[name]
            if name in folded:
                print(f"\n{name} (with tests-gpus, on its card)")
                continue
            if isinstance(leg, Archive):
                suite = {"repeat": self.repeat, "folded": folded} if name == "tests-gpus" else {}
                print(f"\n{name} (after the cheap ones; one build, then {', '.join(leg.kinds)})\n  "
                      + shlex.join(archive_line(leg, repo, **suite)[0]))
                continue
            print(f"\n{name} ({'cheap, first' if leg.cheap else 'after the cheap ones'}; {leg.kind})")
            for step in leg.steps:
                print("  " + shlex.join(dispatch_line(leg, step, KINDS[leg.kind].split())) + " -- bash -lc '...'")
                print("    " + step.body.replace("$LAND_CTL_TESTS", self.ctl).replace("\n", "\n    "))
        for path in self.unknown:
            print(f"\nno rule names {path}: every library leg")
        for why in self.boots:
            print(f"\na guest's boot: {why}: --boot CMD, or --no-boot WHY")
        for run in self.behind:
            line, missing = (["scripts/internal/windows-tests.sh"], []) if run == WINDOWS else archive_line(LEGS[run], repo)
            print(f"\nafter the push: {f'{run}: no machine (land.atrest)' if missing else shlex.join(line)}")
        if self.pin:
            print("\nmetal2vulkan's pin moved: where its range changes what a device without the attachment feedback "
                  "loop does, give windows-tests.sh as a --boot too (AGENTS.md, \"Landing work\")")
        if not self.legs and not self.boots:
            print("no leg: GitHub's CI covers it, or nothing builds from it")


# --------------------------------------------------------------------------------------------
# A fix has its test, and a guard against its kind (AGENTS.md, "Rules for changing code").

PRODUCT = re.compile(r"^(crates|guest|firmware)/|^vendor/qemu$")
# What a build writes, and the tools beside the product.
NO_PRODUCT = re.compile(r"/tools/|/prebuilt(-arm64e)?/|/metallibs/")
# Files of tests, and of what tests run on, which are no tests by themselves.
TESTS = re.compile(r"(^|/)(tests?|conformance|[a-z0-9_-]+[-_]tests?)(/|\.[a-z]+$)")
TEST_HELPERS = re.compile(r"(^|/)(testkit|testenv|test_[a-z0-9_]+)(/|\.rs$)")
# `any(linux, test)` is the product's too, but beside the testkit's feature.
RUST_TEST = re.compile(r"^( *)#\[((?:[a-z_]+::)*test|cfg\((?:test|all\((?!.*not\(test\))(?:.*\W)?test\W.*"
                       r"|any\(test, feature = \"testkit\"\))\))\]$")
FIX = re.compile(r"^(:bug:|\U0001f41b)")
# Each goes on to the end of its paragraph, or to the next of them or a trailer.
SAID = r"^{}: *(\S.*(?:\n(?!No test:|Guard:|[A-Z][a-z]+(?:-[A-Za-z]+)+: ).*\S.*)*)"
NO_TEST, GUARD = (re.compile(SAID.format(key), re.M) for key in ("No test", "Guard"))
NO_GUARD = re.compile(r"none\W*$", re.I)


def rust_tests(text):
    """The lines of TEXT, a Rust file as rustfmt leaves it, that only a test build has: {line: whether it is a test's,
    a `#[test]` or in a module of them, and not only a helper's}."""
    lines, found, at = text.splitlines(), {}, 0
    while at < len(lines):
        begins = RUST_TEST.match(lines[at])
        if not begins:
            at += 1
            continue
        indent, item = begins[1], at + 1
        while item < len(lines) and re.match(r" *(#\[|//)", lines[item]):
            item += 1
        end = item
        if item < len(lines) and not re.search(r"[;,}]$", lines[item]):
            closes = re.compile(rf"{indent}[}})\]](?!.*[{{(]$)")
            end = next((n for n in range(item + 1, len(lines)) if closes.match(lines[n])), len(lines) - 1)
        test = not begins[2].startswith("cfg") or (
            item < len(lines) and re.match(r" *(pub(\(.*?\))? )?mod ", lines[item]) is not None)
        found.update({n + 1: test for n in range(at, end + 1)})
        at = end + 1
    return found


# What a run or two of the tests may pass by: a crash or a hang that comes with a race or a teardown.
LIFE = re.compile(r"^\+(?!\s*//).*(\bunsafe\b|\bthread::|\bspawn\w*\(|\bDrop for\b)|^@@.*@@.*\bDrop for\b", re.M)


def repeat(repo, base, tip):
    """nextest's filter for the tests to run many times: those of the library that BASE..TIP adds or changes, and where
    it changes unsafe code, a thread or a Drop the C API's, which make a device and end it. None where there are none."""
    names, life = set(), False
    paths = git("diff", "--no-renames", "--diff-filter=AM", "--name-only", base, tip, "--", "crates/reims-vgpu*/*.rs", cwd=repo)
    for path in paths.splitlines():
        diff = git("diff", "-U0", "--no-ext-diff", "--no-color", base, tip, "--", path, cwd=repo)
        life |= bool(LIFE.search(diff)) and not TESTS.search(path)
        new = {n for at, count in re.findall(r"^@@ -\S+ \+(\d+)(?:,(\d+))? @@", diff, re.M)
               for n in range(int(at), int(at) + int(count or 1))}
        lines = git("show", f"{tip}:{path}", cwd=repo).splitlines()
        for at, line in enumerate(lines):
            if not re.match(r" *#\[((\w+::)*test)\]$", line):
                continue
            indent = line[:line.index("#")]
            end = next((n for n in range(at, len(lines)) if lines[n] == indent + "}"), len(lines) - 1)
            named = re.search(r"^ *(?:async )?fn (\w+)", "\n".join(lines[at:end + 1]), re.M)
            if named and new & set(range(at + 1, end + 2)):
                names.add(named[1])
    asked = [f"test(/(^|::){name}$/)" for name in sorted(names)] + (["package(reims-vgpu-c)"] if life else [])
    return " | ".join(asked) or None


def changed(repo, commit):
    """What COMMIT changes: (whether product code, whether it adds to a test)."""
    product = tests = False
    old = f"{commit}^"
    diff = git("diff", "-U0", "--no-renames", "--no-ext-diff", "--no-color", old, commit, cwd=repo, check=False).stdout
    for part in re.split(r"^diff --git ", diff, flags=re.M)[1:]:
        path = re.match(r"a/(.*) b/\1$", part.splitlines()[0])
        path = path[1] if path else part.splitlines()[0]
        if path == "vendor/qemu":
            names = qemu(repo, old, commit)
            tests |= any(n.startswith("tests/") for n in names)
            product |= any(not n.startswith("tests/") for n in names)
            continue
        sides = {"-": {}, "+": {}}
        if path.endswith(".rs"):
            for sign, at in (("-", old), ("+", commit)):
                sides[sign] = rust_tests(git("show", f"{at}:{path}", cwd=repo, check=False).stdout)
        numbers = {"-": 0, "+": 0}
        for line in part.splitlines():
            hunk = re.match(r"@@ -(\d+)(?:,\d+)? \+(\d+)", line)
            if hunk:
                numbers = {"-": int(hunk[1]), "+": int(hunk[2])}
                continue
            sign = line[:1]
            if sign not in sides or not numbers["+"] and not numbers["-"]:
                continue
            number, numbers[sign] = numbers[sign], numbers[sign] + 1
            if not re.search(r"^\s*(?!//)\S", line[1:]):
                continue  # blank, or a comment
            if TESTS.search(path) or sides[sign].get(number):
                tests |= sign == "+"
            elif PRODUCT.search(path) and not (NO_PRODUCT.search(path) or TEST_HELPERS.search(path) or TEXT.search(path)
                                               or number in sides[sign]):
                product = True
    return product, tests


def qemu(repo, old, new):
    """The files that vendor/qemu's move from OLD to NEW changes, from the main checkout's submodule."""
    where = Path(checkout(repo)) / "vendor/qemu"
    commits = [git("rev-parse", f"{at}:vendor/qemu", cwd=repo) for at in (old, new)]
    if not (where / ".git").exists():
        stop(f"vendor/qemu moved, and {where} has no QEMU to read its commits in")
    r = git("diff", "--name-only", *commits, cwd=where, check=False)
    if r.returncode != 0:
        stop(f"vendor/qemu moved from {commits[0][:12]} to {commits[1][:12]}, which {where} does not have: fetch them there")
    return r.stdout.splitlines()


def own_commits(repo, base, branches):
    """The commits that each of BRANCHES brings to BASE, in their order: [[(its name, its message, whether it changes product
    code, whether it adds to a test)]]."""
    found, before = [], []
    for branch in branches:
        commits = git("rev-list", "--reverse", "--no-merges", "--right-only", "--cherry-pick", f"{base}...{branch}",
                      *(f"^{b}" for b in before), cwd=repo).split()
        before.append(branch)
        found.append([(c, git("log", "-1", "--format=%B", c, cwd=repo), *changed(repo, c)) for c in commits])
    return found


def fixes_without_tests(branches):
    """The fixes of product code, `:bug:` commits, among the own_commits() of BRANCHES that no test holds: [(what to say of
    it, whether its message says why)]. A test may stand in any commit of the fix's branch, but not in another's."""
    found = []
    for seen in branches:
        tested = any(tests for _, _, _, tests in seen)
        for commit, message, product, _ in seen:
            subject, why = message.splitlines()[0] if message else "", NO_TEST.search(message)
            if FIX.search(subject) and product and (why or not tested):
                found.append((f"{commit[:10]} {subject}" + (f"\n    No test: {' '.join(why[1].split())}" if why else ""),
                              bool(why)))
    return found


def guards(repo, base, branches):
    """The fixes of product code among the own_commits() of BRANCHES, each with what keeps its kind from coming back, by its
    message or a later commit's of its branch, or None: [(the fix, that, whether a landing asks for it)]. It asks for none
    of another author, whose pull request keeps its messages. A fix written before AGENTS.md on BASE had the rule, by the
    author's date, which a rebase keeps, is left out."""
    rule = git("log", "--reverse", "--format=%ct", "-S`Guard: ", base, "--", "AGENTS.md", cwd=repo).split()
    if not rule:
        return []
    ours, found = re.search(r"<(.*)>", git("var", "GIT_AUTHOR_IDENT", cwd=repo))[1], []
    for seen in branches:
        for at, (commit, message, product, _) in enumerate(seen):
            subject = message.splitlines()[0] if message else ""
            if not (FIX.search(subject) and product):
                continue
            author, written = git("log", "-1", "--format=%ae %at", commit, cwd=repo).rsplit(" ", 1)
            said = [" ".join(m[1].split()) for m in (GUARD.search(text) for _, text, _, _ in seen[at:]) if m]
            said = [text for text in said if not NO_GUARD.match(text)]
            if said or int(written) >= int(rule[0]):
                found.append((f"{commit[:10]} {subject}", said[0] if said else None, author == ours))
    return found


def tell_guards(found, excuse):
    """What a landing says of guards()' FOUND. A fix of ours without one stops it, but for an EXCUSE (--no-guard)."""
    bare = [fix for fix, guard, ours in found if ours and not guard]
    if bare and not excuse:
        stop("a fix of product code says what keeps its kind from coming back, a type, a lint, a test or a check, in a line "
             "`Guard: ...` or `Guard: none, WHY` of its message or a later commit's (AGENTS.md, \"Rules for changing "
             "code\"), or --no-guard WHY:\n  " + "\n  ".join(bare))
    for fix, guard, ours in found:
        say(f"a fix: {fix}\n    " + (f"Guard: {guard}" if guard else f"no guard: {excuse if ours else 'of another author'}"))


def refuse_untested(branches):
    """What a landing says of its fixes without a test; one whose message has no `No test: WHY` stops it."""
    found = fixes_without_tests(branches)
    bare = [text for text, why in found if not why]
    if bare:
        stop("a fix of product code needs a test in its branch, or a line `No test: WHY` in its message (AGENTS.md, "
             "\"Rules for changing code\"):\n  " + "\n  ".join(bare))
    return [text for text, _ in found]


def pin(repo, commit):
    """The metal2vulkan commit COMMIT's Cargo.toml names."""
    found = re.search(r'^metal2vulkan[^\n]*rev = "([0-9a-f]{40})"', git("show", f"{commit}:Cargo.toml", cwd=repo), re.M)
    return found.group(1) if found else None


# --------------------------------------------------------------------------------------------
# potluck.

# potluck's dispatch, which refuses a machine that takes no job of ours. The one beside this script, as a
# frozen tree may be from before it.
DISPATCH = Path(__file__).resolve().parent / "dispatch.sh"


def machines(repo):
    """Stops where git's configuration does not say which machines take no job of ours, or names one of them
    for a leg, or names none for the Linux legs, whose jobs potluck would then place on any."""
    if not DISPATCH.is_file():
        stop(f"no {DISPATCH}: every job goes through it")
    never = {n.lower() for n in git("config", "--get-all", "land.never", cwd=repo, check=False).stdout.split()}
    if not never:
        stop("git's configuration names no land.never, the machines that take no job of ours, or none (dispatch.sh)")
    for kind in ("linux", "lints", "amd", "nvidia", "intel", "atrest", "conformance"):
        for words in git("config", "--get-all", f"land.{kind}", cwd=repo, check=False).stdout.splitlines():
            node = dict(w.split("=", 1) for w in words.split() if "=" in w).get("node", "")
            if not node or node.lower() in never:
                stop(f"land.{kind} {words!r}: {'a machine of land.never' if node else 'no node=NAME'}")
        if kind in ("linux", "lints") and git("config", "--get-all", f"land.{kind}", cwd=repo, check=False).returncode:
            stop(f"git's configuration names no machine for land.{kind}, whose jobs potluck would place on any")


def dispatch_line(leg, step, words, priority=5):
    """The dispatch of STEP on the machine WORDS names: `gpu=ID`, or a fact as `--on` takes it."""
    line = [str(DISPATCH), "--json", "--timeout", f"{step.minutes}m", "--ram", str(step.ram),
            "--cpu", str(step.cpu), "--priority", str(priority), "--kill-on-stall", "--without-submodule", "vendor/qemu"]
    if len(leg.steps) > 1 or step.gpu:
        line += ["--hold", "1h"]
    for word in words:
        if word.startswith("gpu=") and step.gpu:
            line += ["--gpu", word[4:]]
        elif not word.startswith("gpu=") or word[4:] in ("amd", "nvidia", "intel", "apple"):
            line += ["--on", word]
    return line


def shell(body):
    """BODY as a job runs it: each line stops it, in the developer's environment, with no core dumps."""
    return ("echo \"land: workspace $(basename \"$PWD\")\"\n"
            f". scripts/internal/dev-env.sh\nulimit -c 0\n(set -e\n{body}\n)\nrc=$?\n"
            "git checkout -q -- Cargo.lock\nexit $rc")


def free(words, ram, nodes):
    """Whether the machine WORDS names could start a job of RAM GiB on their GPU now."""
    want = dict(w.split("=", 1) for w in words if "=" in w)
    node = nodes.get(want.get("node"))
    if node is None or node["exclusive_job"] or node["ram_capacity_mib"] - node["ram_reserved_mib"] < ram * 1024:
        return False
    busy = [g for g in node["facts"]["gpus"] if g["id"] in node["gpus_busy"]]
    return not any(want.get("gpu") == g["alias"] or g["id"].startswith(want.get("gpu", "-")) for g in busy)


def machines_named(kind, repo):
    """The words of each machine that git's configuration names for KIND, but those that a lane holds, and for a leg
    that holds no card, those that take only jobs with one (land.atmost of 0): dispatch.sh would refuse it there.
    All of them where that leaves none, so that its refusal is the leg's."""
    def values(name):
        return [v.split() for v in git("config", "--get-all", name, cwd=repo, check=False).stdout.splitlines()]

    cards_alone = {f"node={v[0]}".lower() for v in values("land.atmost") if v[1:] == ["0"]}
    machines = values(f"land.{kind}")
    take = [m for m in machines if any(w.startswith("gpu=") for w in m)
            or not cards_alone & {w.lower() for w in m}] or machines
    return [m for m in take if not held(m, repo)] or take


def held(words, repo, lane="land"):
    """Who else than LANE holds the machine that WORDS names, as a sentence, or None."""
    node = next((w.removeprefix("node=") for w in words if w.startswith("node=")), None)
    try:
        return against(node, lane, repo) if node else None
    except ValueError:
        return None  # dispatch.sh says so of each job


def machines_of(kind, repo):
    """The words of each machine that git's configuration names for KIND, but one that a job as urgent as a
    landing's has to itself or waits for so."""
    choices = machines_named(kind, repo)
    status = subprocess.run(["potluck", "status", "--json"], capture_output=True, text=True).stdout
    try:
        status = json.loads(status)
        alone = kept(status) | {n["facts"]["node"] for n in status["nodes"] if n["exclusive_job"]}
    except (ValueError, KeyError):
        return choices
    return [c for c in choices if not any(f"node={n}" in c for n in alone)]


def machine_of(job):
    """The machine that a queued JOB of potluck's status is for, by its name or its workspace's."""
    return job["spec"]["on"].get("node") or (job["spec"].get("workspace") or "").rpartition("-w")[0]


def kept(status):
    """The machines left to a job that waits to have one alone, if it is as urgent as a landing's: each job
    that starts there meanwhile keeps it waiting, and behind one that holds the line none starts. And those on
    which one measures time, where dispatch.sh refuses a landing's. Not those of tests-at-rest, whose job is taken
    back where another of ours comes to wait (test-archive.sh)."""
    measured = {n["facts"]["node"] for n in status["nodes"] if timed(status, n["facts"]["node"], "land", 5)}
    return measured | {machine_of(j) for j in status["queued"] if j["spec"]["priority"] >= 5
            and (j["spec"]["request"]["exclusive"] or j["spec"].get("hold_line"))
            and j["spec"]["labels"].get("lane") != f"land-{AT_REST}"}


def place(kind, ram, repo, workspace=None, full=()):
    """(the words of a machine of KIND, whether it has RAM GiB and its GPU free now): the one WORKSPACE is
    on, where a step before made one; else, but for those FULL where there is another, of those git's configuration names the first with room, else, of
    those that no job has to itself or waits for so, the one whose queue asks for the least; else any."""
    choices = machines_named(kind, repo)
    if workspace:  # NODE-wNUMBER
        choices = [c for c in choices if f"node={workspace.rpartition('-w')[0]}" in c]
    choices = [c for c in choices if c not in full] or choices
    if len(choices) < 2:
        return (choices[0] if choices else KINDS.get(kind, "").split()), False
    status = subprocess.run(["potluck", "status", "--json"], capture_output=True, text=True).stdout

    try:
        status = json.loads(status)
        held = kept(status)
        nodes = {n["facts"]["node"]: {**n, "exclusive_job": n["exclusive_job"] or n["facts"]["node"] in held}
                 for n in status["nodes"] if n["alive"]}
        # What the jobs ahead of a landing's ask for, in the RAM of their machine.
        asked = dict.fromkeys(nodes, 0)
        for j in status["queued"]:
            if machine_of(j) in asked and j["spec"]["priority"] >= 5:
                asked[machine_of(j)] += j["spec"]["request"]["ram_mib"] / nodes[machine_of(j)]["ram_capacity_mib"]
    except (ValueError, KeyError):
        return choices[0], False
    for words in choices:
        if free(words, ram, nodes):
            return words, True
    choices.sort(key=lambda c: min([asked[n] for n in asked if f"node={n}" in c], default=0))
    shared = [c for c in choices if any(f"node={n}" in c and not at["exclusive_job"] for n, at in nodes.items())]
    return (shared or choices)[0], False


def driver(repo):
    """What carries the Mac's Vulkan driver, where git's configuration names it."""
    named = git("config", "--get", "land.macdriver", cwd=repo, check=False).stdout.strip()
    if not named:
        return []
    where, _, commit = named.rpartition("@")
    name = re.sub(r"[^A-Za-z0-9_]", "_", Path(where).name)
    return ["--carry", named, "--env", f"MAC_DRIVER={name}@{commit}"]


def runtime(main, tip):
    """What carries metal2vulkan at the commit TIP pins, from its checkout beside MAIN: a job then builds on a
    commit that is not public yet (dev-env.sh). published() still holds the push until it is."""
    beside, rev = Path(main).parent / "metal2vulkan", pin(main, tip)
    here = beside.is_dir() and git("cat-file", "-e", f"{rev}^{{commit}}", cwd=beside, check=False).returncode == 0
    return [f"{beside}@{rev}"] if here else []


VENDORS = {"amd": "1002", "nvidia": "10de", "intel": "8086"}


def with_the_suite(legs):
    """The legs of ignored tests among LEGS that tests-gpus runs in its own jobs, after the suite of their card: the
    archive has their tests, so they need no build and no unpacking of their own."""
    return [name for name in legs if name in ("video-vaapi", "video-nvidia")] if "tests-gpus" in legs else []


def ignored_on(kind, leg):
    """The filter of LEG's ignored tests that a card of KIND runs."""
    tests = leg.arguments[-1]
    return f"({tests}) - {NOT_ON_AMD}" if kind == "amd" and tests == VIDEO_VAAPI else tests


def archive_line(leg, repo, cards=(), repeat=None, folded=()):
    """(the call of test-archive.sh for LEG, the kinds that no machine is named for). It is given every machine
    of a kind, but where CARDS (--card) names one, that with room now first. The legs FOLDED run with it."""
    def machines(kind, ram, form):
        choices = machines_named(kind, repo)
        first = place(kind, ram, repo)[0]
        named = [dict(w.split("=", 1) for w in c if "=" in w) for c in sorted(choices, key=lambda c: c != first)]
        return ",".join(form.format(**c) for c in named if "node" in c and ("gpu" in c or "gpu" not in form))

    line, missing = ["scripts/internal/test-archive.sh", "--build-on", machines("linux", 9, "{node}") or "NODE"], []
    named = dict(c.split("=", 1) for c in cards)
    for kind in leg.kinds:
        card = named.get(kind) or machines(kind, 6, "{gpu}/{node}")
        if card:
            line += ["--alone", card] if leg.at_rest else [card]
        else:
            missing.append(kind)
    line += ["--repeat", repeat] if repeat else []
    for other in (LEGS[name] for name in folded):
        for kind in other.kinds:
            line += ["--ignored", f"{VENDORS[kind]}={ignored_on(kind, other)}"]
    arguments = [*leg.arguments[:-1], ignored_on("amd" if "amd" in leg.kinds else None, leg)] if leg.arguments else []
    return line + (["--", *arguments] if arguments else []), missing


TEST = r"^\s+(?:TRY \d+ )?(?:{}) \[[^\]]*\] +(?:\( *\d+/\d+\) +)?(\S+) +(\S+)$"
FAILED = re.compile(TEST.format("FAIL|SIG[A-Z]+|ABORT|TIMEOUT"), re.M)
DIED = re.compile(TEST.format("(?P<signal>SIG[A-Z]+|ABORT)"), re.M)


# kache refusing to compile a unit at all, which the job sent again does not meet: 2 of 9 builds of the docs in
# a new workspace did, on two machines, and its daemon gave up a C file on the Mac with nine jobs there
# (kache 2.6.0, 2026-12-25).
KACHE = re.compile(r"^kache: the existing OUT_DIR for \S+ links to a sealed build-script run"
                   r"|^\s*error: daemon compilation did not complete; the compiler will not be run again locally", re.M)


# What dispatch.sh says of a machine that has as many jobs of ours as it takes at a time (land.onejob, land.atmost), or
# that a lane holds (land.hold) or measures time on (timed=yes), and the seconds until the leg asks again.
FULL, ASKS_AGAIN = re.compile(r"^dispatch: refused: (?:.*\(land\.(?:onejob|atmost)\), and (.*? there)"
                              r"|(.* is held by .*) \(land\.hold\)|(.* measures time .*) \(timed=yes\))\.", re.M), 15
# The seconds a leg stands in the queue before it looks for machines that have come free for it since.
LOOKS_AGAIN = 120


GREEN = "green"  # the directory beside the landings' with what Landing.record() names


class Landing:
    """The legs of one frozen tip."""

    def __init__(self, repo, out, options, base):
        self.repo, self.out, self.options, self.base = repo, out, options, base
        self.tree = out / "tree"
        self.runtime = []
        self.stopping = threading.Event()
        self.lock = threading.Lock()
        self.live = set()
        self.back = set()  # the jobs taken back from a machine that a lane holds
        self.repeat, self.folded = None, []
        self.ctl = ctl_tests()

    def head(self):
        return git("rev-parse", "HEAD", cwd=self.tree)

    def filled(self, body):
        body = body.replace("$LAND_BASE", self.base).replace("$LAND_CTL_TESTS", self.ctl)
        return body.replace("$LAND_CTL_SOURCES", ctl_sources(self.tree, "HEAD")) if "$LAND_CTL_SOURCES" in body else body

    def job(self, name, number, leg, step, words, extra=(), body=None, retry=""):
        """(exit code, its log's path, its workspace) of one job."""
        tip = self.head()
        text = shell(self.filled(body or step.body))
        tools = git("config", "--get", "land.tools", cwd=self.repo, check=False).stdout.strip()
        if tools and leg.kind == "lints":
            text = f'PATH="$PATH:{tools}"\n{text}'
        log = self.out / f"{tip[:12]}-{name}-{number}.log"
        again = f"-{int(time.time())}" if name in self.options.again else retry
        again += f"-b{len(self.back)}" if self.back else ""
        (self.out / f"{tip[:12]}-{name}.on").write_text(" ".join(words))
        carry = (driver(self.repo) if "mac-tests.sh build" in text else []) + [
            x for named in self.runtime for x in ("--carry", named)]
        streams = git("config", "--get", "land.streams", cwd=self.repo, check=False).stdout.strip()
        if streams and ("conformance.sh" in text or "test-archive.sh" in text):
            carry += ["--env", f"STREAMS={streams}"]
        qemu_img = git("config", "--get", "land.qemuimg", cwd=self.repo, check=False).stdout.strip()
        if qemu_img and name == "ctl-tests":
            carry += ["--env", f"REIMS_CTL_TEST_QEMU_IMG={qemu_img}"]

        def send(words, copy=""):
            key = hashlib.sha256(" ".join([*words, text]).encode()).hexdigest()[:8]
            return self.send([*dispatch_line(leg, step, words, self.options.priority), *extra, *carry,
                              "--key", f"land-{tip[:12]}-{name}-{number}-{key}{again}", "--label", f"land={name}",
                              "--label", f"lane=land-{name}", "--label", "vm=no",
                              "--", "bash", "-lc", text], log.with_suffix(f".dispatch{copy}"))

        job, sent = send(words)
        told, refused_by = set(), []  # the lines said, and the machines that refused since the last pause
        while not job:
            said = log.with_suffix(".dispatch").read_text()
            log.write_text(said)
            refused = FULL.search(said)
            if not refused:
                return 2, log, None
            ahead = refused[1] or refused[2] or refused[3]
            # A leg's first step may go to another machine of its kind, which has no such turn to wait for.
            refused_by.append(words)
            other = place(leg.kind, max(s.ram for s in leg.steps), self.repo, full=refused_by)[0]
            moves = number == 1 and other not in refused_by and any(w.startswith("node=") for w in other)
            line = f"goes to {' '.join(other)}: {ahead}" if moves else f"waits for its turn: {ahead}"
            if line not in told:
                told.add(line)
                say(f"{name}: {line}")
            if moves:
                words = other
                (self.out / f"{tip[:12]}-{name}.on").write_text(" ".join(words))
            else:
                refused_by = []
            if self.stopping.wait(1 if moves else ASKS_AGAIN):
                return 130, log, None
            job, sent = send(words)
        say(f"{name}: job {job} ({' '.join(words)}{', step ' + str(number) if len(leg.steps) > 1 else ''})")
        if number == 1 and self.waits(job):
            job, words = self.first(name, {job: words}, leg.kind, send)
            (self.out / f"{tip[:12]}-{name}.on").write_text(" ".join(words))
        asked = told = time.time()
        while True:
            code = subprocess.run(["potluck", "wait", "-q", "--max-wait", "30s", job], capture_output=True,
                                  stdin=subprocess.DEVNULL).returncode
            if self.stopping.is_set():
                self.drop(job)
                code = 130
                break
            if code != 3:
                break
            self.take_back(name, job, words)
            if time.time() - told > 900 and self.waits(job):
                told = time.time()
                self.tell_wait(name, job, asked)
        with self.lock:
            self.live.discard(job)
        if job in self.back and not self.stopping.is_set():
            return self.job(name, number, leg, step, words, extra, body, retry)
        with open(log, "w") as f:
            subprocess.run(["potluck", "logs", job], stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
        why = "was cancelled or lost its machine" if code in (125, 130) else None
        if code and KACHE.search(log.read_text(errors="replace")):
            why = "met a fault of kache's, not the tree's"
        if why and not retry and not self.stopping.is_set():
            say(f"{name}: job {job} {why}: sent once more")
            return self.job(name, number, leg, step, words, extra, body, "-2")
        sent.wait()
        found = re.search(r"^land: workspace (\S+)$", log.read_text(errors="replace"), re.M)
        return code, log, found.group(1) if found else None

    def send(self, line, answer):
        """(the id of the job that the dispatch LINE queues, or None, the dispatch's process)."""
        # dispatch returns once the job starts: its id is read from its output, the file ANSWER, meanwhile.
        with open(answer, "w") as f:
            sent = subprocess.Popen(line, cwd=self.tree, stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
        while True:
            ended = sent.poll() is not None
            found = re.search(r'"job": ?"([\w-]+)"', answer.read_text())
            if found:
                with self.lock:
                    self.live.add(found[1])
                return found[1], sent
            if ended:
                return None, sent
            time.sleep(1)

    def first(self, name, copies, kind, send):
        """(job, words) of the first job to start: that of COPIES ({job: words}), or one of those that SEND queues
        on every other machine of KIND, as nobody knows which has room first. The rest are cancelled then. A machine
        left out, as another job had it to itself or dispatch.sh refused it, is asked again every LOOKS_AGAIN."""
        number = itertools.count(2)  # no two copies answer in one file

        def spread():
            before = len(copies)
            for other in machines_of(kind, self.repo):
                if other not in copies.values() and not self.stopping.is_set():
                    job, _ = send(other, f"-{next(number)}")
                    if job:
                        copies[job] = other
            if len(copies) > before:
                say(f"{name}: queued on {len(copies)} machines: {', '.join(f'{j} ({w[0]})' for j, w in copies.items())}")

        spread()
        asked = told = looked = time.time()
        while not self.stopping.is_set():
            if time.time() - looked >= LOOKS_AGAIN:
                looked = time.time()
                spread()
            states = {job: "cancelled" if self.take_back(name, job, copies[job]) else self.state(job) for job in copies}
            started = [job for job in copies if states[job] not in ("queued", "cancelled")]
            if started or all(state == "cancelled" for state in states.values()):
                break
            if time.time() - told > 900:
                told = time.time()
                self.tell_wait(name, next(job for job in copies if states[job] == "queued"), asked)
            # Each look starts a program for each copy, on a machine where a person may be at work.
            time.sleep(3 if time.time() - asked < 60 else 15)
        else:
            started = []
        job = (started or list(copies))[0]
        for other in copies:
            if other != job:
                self.drop(other)
        if started and len(copies) > 1:
            say(f"{name}: {job} started ({copies[job][0]})")
        return job, copies[job]

    def take_back(self, name, job, words):
        """Whether JOB, for the machine WORDS names, waits there while a lane holds it: it is cancelled then."""
        if job not in self.back and (by := held(words, self.repo, f"land-{name}")) and self.waits(job):
            say(f"{name}: job {job} is taken back: {by}")
            self.back.add(job)
            self.drop(job)
        return job in self.back

    def drop(self, job):
        cancel([job])
        with self.lock:
            self.live.discard(job)

    def tell_wait(self, name, job, asked):
        why = re.findall(r"^(waits.*|first in line.*)$", self.why(job), re.M)
        say(f"{name}: job {job} has waited {(time.time() - asked) / 60:.0f} min: {'; '.join(why) or 'in the queue'}")

    def state(self, job):
        """What `potluck why` calls JOB: queued, running, succeeded, cancelled and so on."""
        found = re.match(rf"job {re.escape(job)} (?:is |was )?(\w+)", self.why(job))
        return found[1] if found else "queued"  # its daemon did not answer

    def why(self, job):
        return subprocess.run(["potluck", "why", job], capture_output=True, text=True, stdin=subprocess.DEVNULL).stdout

    def waits(self, job):
        return f"job {job} is queued" in self.why(job)

    def alone(self, name, leg, words, workspace, log, body):
        """Whether the tests that failed in LOG pass run once more, by BODY, by themselves on the card. The rest of
        the machine is not held: on one that builds share, that waited over an hour."""
        text = log.read_text(errors="replace")
        died = sorted({f"{m[3]} by {m['signal']}" for m in DIED.finditer(text)})
        if died:
            told = re.findall(r"^test-archive: (kernel: .*)$", text, re.M)
            say("\n    ".join([f"{name}: a test's process died, which no load does, so nothing runs again: {', '.join(died)}",
                               *told]))
            return False
        failed = sorted(set(FAILED.findall(text)))
        if not (0 < len(failed) <= 10):
            return False
        say(f"{name}: {len(failed)} failed, run once more alone: {', '.join(t for _, t in failed)}")
        tests = " | ".join(f"(binary_id(={binary}) & test(={test}))" for binary, test in failed)
        code, _, _ = self.job(name, f"alone-{workspace}", leg, Step("", 15, 8, gpu=True), words,
                              ("--workspace", workspace), body(tests))
        return code == 0

    def archive(self, name, leg):
        """(exit code, log) of one of test-archive.sh's legs."""
        suite = {"repeat": self.repeat, "folded": self.folded} if name == "tests-gpus" else {}
        line, missing = archive_line(leg, self.repo, self.options.card, **suite)
        for kind in missing:
            say(f"{name}: NOT RUN on {kind}: git's configuration names no machine for it (land.{kind})")
        logs = self.out / f"{self.head()[:12]}-{name}"
        streams = git("config", "--get", "land.streams", cwd=self.repo, check=False).stdout.strip()
        code, log = self.here(name, ["env", f"PRIORITY={self.options.priority}", f"OUT={logs}", f"LANE=land-{name}",
                                     *([f"STREAMS={streams}"] if streams else []),
                                     *(f"CARRY={named}" for named in self.runtime), *line],
                              lambda log: self.cards_alone(name, leg, log))
        if code == 0:  # each card's is held for a run again of what failed
            for workspace in re.findall(r"^     done with it: potluck release (\S+)$", log.read_text(errors="replace"), re.M):
                release(workspace)
        return code, log

    def cards_alone(self, name, leg, log):
        """Whether every card that LOG says is red had a few failures alone, and those pass when run once more by
        themselves, in the workspace that has the archive."""
        ignored = " --run-ignored all" if "--run-ignored" in leg.arguments or self.folded else ""
        cards = re.findall(r"^FAIL (\S+?)/(\S+) \(exit \d+\).*, log (\S+)$", log.read_text(errors="replace"), re.M)
        passed = []
        for gpu, node, at in cards:
            if re.search(r"^test-archive: (repeated .*the last red|one at a time)", Path(at).read_text(errors="replace"), re.M):
                return False  # it passed once already, or ran by itself
            workspace = re.search(r"^test-archive: run .*, workspace (\S+)$", Path(at).read_text(errors="replace"), re.M)
            passed.append(bool(workspace) and self.alone(
                name, Leg("linux", []), [f"node={node}", f"gpu={gpu}"], workspace.group(1), Path(at),
                lambda tests: f"scripts/internal/test-archive.sh --job run - 1/1{ignored} -E {shlex.quote(tests)}"))
        return bool(passed) and all(passed)

    def here(self, name, command, mended=lambda log: False):
        """(exit code, log) of COMMAND run here, in the frozen tree, whose red MENDED may turn green. What it passed
        at this tip it need not again, and where another call runs it, this one waits for that and then takes its
        answer or runs it itself."""
        log = self.out / f"{self.head()[:12]}-{name}.log"
        green = log.with_suffix(".green")
        with open(log.with_suffix(".lock"), "w") as lock:
            told = False
            while not taken(lock):
                if self.stopping.is_set():
                    return 130, log
                if not told:
                    say(f"{name}: another call runs it: waits for that")
                    told = True
                time.sleep(1)
            if green.exists() and name not in self.options.again:
                return 0, log
            say(f"{name}: {shlex.join(command)}")
            with open(log, "w") as f:
                # In a process group of its own: a script's parts in the background end with it.
                run = subprocess.Popen(command, cwd=self.tree, stdin=subprocess.DEVNULL, stdout=f,
                                       stderr=subprocess.STDOUT, start_new_session=True,
                                       env={**os.environ, "LAND_TIP": self.head()})
                while run.poll() is None:
                    if self.stopping.is_set():
                        end_group(run)
                        cancel(jobs_of(log))
                    time.sleep(1)
            code = run.returncode
            if code and not self.stopping.is_set() and mended(log):
                code = 0
            if code == 0:
                green.touch()
        return code, log

    def record(self, name):
        """The file that says that the leg NAME was green on the tree of the tip by the same commands, for this call
        or another; None for a guest's boot, whose command may be anything."""
        leg = LEGS.get(name)
        if not leg:
            return None
        if isinstance(leg, Archive):
            named = {c.partition("=")[0] for c in self.options.card}
            kinds = [k for k in leg.kinds if k in named
                     or git("config", "--get-all", f"land.{k}", cwd=self.repo, check=False).stdout.strip()]
            runs = [*kinds, *self.options.card, *leg.arguments]
            runs += [self.repeat or "", *self.folded] if name == "tests-gpus" else [""]
        else:
            runs = [self.filled(step.body) for step in leg.steps] + driver(self.repo)
        what = json.dumps([git("rev-parse", "HEAD^{tree}", cwd=self.tree), name, *runs])
        return self.out.parent / GREEN / hashlib.sha256(what.encode()).hexdigest()[:24]

    def run_leg(self, name):
        """(NAME, whether it is green), which it is where it was on the same tree already, unless it is to run again."""
        record = self.record(name)
        if record and record.exists() and name not in self.options.again:
            say(f"{name}: green already on these files: {record.read_text().strip()}")
            return name, True
        _, green, log = self.run_anew(name)
        if record and green:
            record.parent.mkdir(exist_ok=True)
            record.write_text(f"{self.head()[:12]}, {time.strftime('%Y-%m-%d %H:%M')}, {log}\n")
        return name, green

    def run_anew(self, name):
        """(NAME, whether it is green, its log)."""
        start = time.time()
        log, code = None, 0
        if name in self.boots:
            code, log = self.here(name, ["bash", "-c", self.boots[name]])
        elif isinstance(LEGS[name], Archive):
            code, log = self.archive(name, LEGS[name])
        else:
            leg = LEGS[name]
            workspace, ram = None, max(s.ram for s in leg.steps)
            for number, step in enumerate(leg.steps, 1):
                words, _ = place(leg.kind, ram, self.repo, workspace)
                on = self.out / f"{self.head()[:12]}-{name}.on"
                if on.exists() and not workspace and name not in self.options.again:
                    words = on.read_text().split()  # where a call before sent it
                code, log, at = self.job(name, number, leg, step, words, ("--workspace", workspace) if workspace else ())
                workspace = at or workspace
                if code not in (0, 130) and step.gpu and workspace and name == "tests-mac" and self.alone(
                        name, leg, words, workspace, log, lambda tests: "cargo nextest run --profile ci --workspace "
                        f"--no-fail-fast --ignore-default-filter -E {shlex.quote(tests)}"):
                    code = 0
                if code:
                    break
            if workspace and code == 0:  # another is held for its hour, where a second call goes on
                release(workspace)
        minutes = (time.time() - start) / 60
        if self.stopping.is_set() and code:
            say(f"{name}: stopped")
        elif code:
            say(f"{name}: RED, exit {code}, {minutes:.1f} min, {log}")
            print("    " + "\n    ".join(reds(log)), flush=True)
        else:
            say(f"{name}: green, {minutes:.1f} min")
        return name, code == 0, log

    def run(self, plan, only=None):
        """Whether the legs of PLAN (those in ONLY alone, where given) are green."""
        self.repeat, self.ctl = plan.repeat, plan.ctl
        legs = [name for name in plan.legs if only is None or name in only]
        self.folded = with_the_suite(legs)
        legs = [name for name in legs if name not in self.folded]
        self.boots = {}
        if only is None or "boot" in only:
            self.boots = {f"boot-{n}": command for n, command in enumerate(self.options.boot, 1)}
        legs += self.boots
        cheap = [name for name in legs if name in LEGS and LEGS[name].cheap]
        rest = [name for name in legs if name not in cheap]
        for stage, names in (("cheap legs", cheap), ("legs", rest)):
            if not names:
                continue
            say(f"{stage}: {', '.join(names)}"
                + (f" (with {', '.join(self.folded)})" if self.folded and "tests-gpus" in names else ""))
            green = True
            with ThreadPoolExecutor(len(names)) as pool:
                for done in [pool.submit(self.finish, name, stage == "legs") for name in names]:
                    green &= done.result()
            if not green:
                return False
        return True

    def finish(self, name, stops):
        _, green = self.run_leg(name)
        if not green and stops:
            self.stopping.set()
        return green

    def stop_with_the_script(self):
        """A stop of the script ends its jobs too, and first, as the legs' threads wait for them."""
        def end(number, frame):
            self.stopping.set()
            raise KeyboardInterrupt

        signal.signal(signal.SIGTERM, end)
        signal.signal(signal.SIGINT, end)

    def cancel(self):
        self.stopping.set()
        with self.lock:
            cancel(self.live)


def cancel(jobs):
    """Cancels JOBS, of which one that carries no landing's label is refused (cancel.py)."""
    if jobs:
        ran = subprocess.run([str(Path(__file__).resolve().parent / "cancel.py"), "land", *jobs], capture_output=True,
                             text=True, stdin=subprocess.DEVNULL)
        for line in ran.stderr.splitlines():
            say(line)


def release(workspace):
    """Lets go of WORKSPACE, without waiting for its files' removal: a busy disk took over a minute for that."""
    subprocess.Popen(["potluck", "release", workspace], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                     stderr=subprocess.DEVNULL, start_new_session=True)


def taken(lock):
    """Whether this process has the lock on the file LOCK now, which its end lets go of."""
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except BlockingIOError:
        return False


def end_group(run):
    """Ends RUN and every process of its group, and returns once RUN ended: it sends no job after that."""
    with contextlib.suppress(ProcessLookupError):
        os.killpg(run.pid, signal.SIGTERM)
    try:
        run.wait(timeout=10)
    except subprocess.TimeoutExpired:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(run.pid, signal.SIGKILL)
        run.wait()


def jobs_of(log):
    """The jobs a script run here sent: those of the dispatches' answers in LOG and beside it, where
    test-archive.sh leaves them, one sent as the script ended among them. The log's other text names other
    lanes' jobs too, as dispatch.sh's refusals do."""
    answers = [log, *sorted(log.with_suffix("").glob("*.json"))]
    return jobs_sent("\n".join(answer.read_text(errors="replace") for answer in answers))


def reds(log):
    """The lines of LOG that say what failed, or its last."""
    lines = [x for x in log.read_text(errors="replace").splitlines() if not x.startswith("potluck: ")]
    told = [x for x in lines if re.search(r"^\s+(FAIL|SIG[A-Z]+|TIMEOUT) \[|^\s+Summary \[", x)]
    told = told or [x for x in lines if re.search(r"^error|: stale|differs from|^Diff in|^check-ctl: failed", x)]
    return [x[:200] for x in (told[:15] or lines[-8:])]


# --------------------------------------------------------------------------------------------
# Origin.

def checkout(repo):
    """The main checkout: REPO's, or where REPO is a clone of one on this machine, that one."""
    while True:
        main = git("worktree", "list", "--porcelain", cwd=repo).splitlines()[0][len("worktree "):]
        url = git("remote", "get-url", "--push", "origin", cwd=main)
        if not Path(url).is_dir():
            return main
        repo = url


def remote_heads(url):
    heads = {}
    for line in git("ls-remote", "--heads", url, "development", "master").splitlines():
        sha, ref = line.split()
        heads[ref.rpartition("/")[2]] = sha
    return heads


def rebase(tree, base, commit, name, after=None):
    """Puts COMMIT on BASE in TREE, from AFTER on where given. One that descends from BASE is taken as it is."""
    git("reset", "-q", "--hard", commit, cwd=tree)
    if git("merge-base", "--is-ancestor", base, commit, cwd=tree, check=False).returncode == 0:
        return
    fork = after or git("merge-base", base, commit, cwd=tree)
    if git("rev-list", "--merges", f"{fork}..{commit}", cwd=tree):
        stop(f"{name} holds a merge and is behind {base[:12]}: make its merge again on that")
    for attempt in range(3):
        # The files just written can look changed until git reads them again, on network storage above all.
        git("update-index", "-q", "--really-refresh", cwd=tree, check=False)
        # It leaves out what BASE has already.
        r = git("rebase", "-q", *(("--onto", base, after) if after else (base,)), cwd=tree, check=False)
        if r.returncode == 0:
            return
        names = git("diff", "--name-only", "--diff-filter=U", cwd=tree)
        git("rebase", "--abort", cwd=tree, check=False)
        if names:
            stop(f"{name} conflicts with {base[:12]} in {names.replace(chr(10), ', ')}: rebase it by hand")
        time.sleep(1)
    stop(f"{name} on {base[:12]}: {r.stderr.strip()}")


HELD = []  # the locks of the landings of this process, which its end lets go of


def hold(out):
    """Holds the landing's directory OUT until this process ends, beside other calls of the same landing:
    tidy_disk.py removes none that is held."""
    lock = open(out / "lock", "a")
    fcntl.flock(lock, fcntl.LOCK_SH)
    HELD.append(lock)


def leave():
    """Removes the worktrees of this process's landings as it ends, whatever became of them: the next call of one
    freezes it again, and finds the legs that were green by their files. Another call that is still at one removes
    it instead."""
    while HELD:
        with HELD.pop() as lock:
            out = Path(lock.name).parent
            if taken(lock):
                remove(out.parents[2], out)


def freeze(repo, main, url, branches, after):
    """(the landing's directory, the base): its tree holds BRANCHES rebased on origin's development, or on AFTER."""
    commits = [git("rev-parse", "--verify", f"{b}^{{commit}}", cwd=repo) for b in branches]
    base = after or remote_heads(url)["development"]
    name = hashlib.sha256(" ".join([base, *commits]).encode()).hexdigest()[:12]
    out = Path(main) / "target/land" / name
    tree = out / "tree"
    out.mkdir(parents=True, exist_ok=True)
    # In a tree that is gone, git would otherwise take the main checkout around it for the one that is meant.
    os.environ["GIT_CEILING_DIRECTORIES"] = str(out.parent)
    hold(out)
    why = not_its_own(main, out)
    if why:
        stop(f"{tree} is not this landing's: {why}. Move it out of target/land: git worktree move")
    if not (out / "frozen").exists() or not tree.exists():
        if not remove(main, out):  # what a freeze that did not end left
            stop(f"{tree} is in use")
        # A worktree of the main checkout, not a clone: potluck keeps a copy of each repository on
        # each machine, by its path, and a clone's would be copied whole before its first job.
        if not after:
            git("fetch", "-q", "--no-tags", url, base, cwd=main)
        if repo != main:
            git("fetch", "-q", "--no-tags", str(repo), *branches, cwd=main)
        git("worktree", "add", "-q", "-b", f"steelbrain/landing-{name}", str(tree), base, cwd=main)
        at = base
        for branch, commit in zip(branches, commits):
            rebase(tree, at, commit, branch)
            at = git("rev-parse", "HEAD", cwd=tree)
        (out / "frozen").write_text(f"{base} {at}\n")
    return out, base


def refuse_empty(repo, main, base, branches):
    """Stops where one of BRANCHES has no commit that BASE lacks: its work is elsewhere, and the others would land
    without it."""
    for branch in branches:
        commit = git("rev-parse", "--verify", f"{branch}^{{commit}}", cwd=repo)
        if not any(line.startswith("+") for line in git("cherry", base, commit, cwd=main).splitlines()):
            stop(f"{branch}, at {commit[:12]}, adds nothing to {base[:12]}: was it moved? Leave it out, or put it back")


# What macOS writes beside a file it edits on a network volume, and in a folder that Finder shows.
STRAY = re.compile(r"(^|/)(\._[^/]*|\.DS_Store)$")


def refuse_strays(repo, base, tip):
    """Stops where TIP has a file that BASE hasn't and macOS wrote by itself: it is nobody's work. .gitignore names them,
    but a file that is added by its name, or by a script, is committed all the same."""
    added = git("diff", "--no-renames", "--diff-filter=A", "--name-only", "-z", base, tip, cwd=repo).split("\0")
    strays = [path for path in added if STRAY.search(path)]
    if strays:
        stop("macOS wrote these by itself, and they are in the branch: take them out of it\n  " + "\n  ".join(strays))


def not_its_own(main, out):
    """Why the worktree in the landing's directory OUT is not as freeze() made it, on the landing's branch; None
    where it is, or where none is there."""
    tree, branch = out / "tree", f"refs/heads/steelbrain/landing-{out.name}"
    if not tree.exists():
        return None
    listed = git("worktree", "list", "--porcelain", cwd=main, check=False).stdout.split("\n\n")
    about = next((lines for lines in map(str.splitlines, listed) if lines[:1] == [f"worktree {tree.resolve()}"]), None)
    if about is None:
        return "git knows no worktree there"
    if f"branch {branch}" in about:
        return None
    # A freeze that was killed in the middle of a rebase left it on no branch, and git's note of whose it is.
    at = git("rev-parse", "--git-path", "rebase-merge/head-name", cwd=tree, check=False).stdout.strip()
    note = tree / at
    if at and note.is_file() and note.read_text().strip() == branch:
        return None
    return "it is on " + next((line.partition(" ")[2] for line in about if line.startswith("branch ")), "no branch")


def workers(tree):
    """The other processes that work in TREE, by their numbers; None where that is not to be known."""
    if Path("/proc/self/cwd").exists():
        at = {}
        for link in Path("/proc").glob("[0-9]*/cwd"):
            with contextlib.suppress(OSError):
                at[link.parent.name] = os.readlink(link)
    else:
        try:
            listed = subprocess.run(["lsof", "-n", "-P", "-w", "-a", "-d", "cwd", "-u", str(os.getuid()), "-F", "pn"],
                                    capture_output=True, text=True, errors="replace", timeout=30,
                                    stdin=subprocess.DEVNULL).stdout
        except (OSError, subprocess.TimeoutExpired):
            return None
        at, pid = {}, None
        for line in listed.splitlines():
            if line[:1] == "p":
                pid = line[1:]
            elif line[:1] == "n":
                at[pid] = line[1:]
        if not at:
            return None
    tree = str(tree.resolve())
    return sorted(pid for pid, cwd in at.items() if (cwd + "/").startswith(tree + "/") and pid != str(os.getpid()))


def somebodys(main, out):
    """Why the worktree in the landing's directory OUT is not land.py's to remove, None where it is: it is as land.py
    left it, by the branch, the tip that `frozen` records and its files, and no process works in it."""
    tree, frozen = out / "tree", out / "frozen"
    if not tree.exists():
        return None
    why = not_its_own(main, out)
    if why:
        return why
    if frozen.exists():
        if git("rev-parse", "HEAD", cwd=tree, check=False).stdout.split() != frozen.read_text().split()[1:]:
            return "it is at a commit that land.py did not put there"
        changed = git("status", "--porcelain", cwd=tree, check=False)
        if changed.returncode or changed.stdout:
            return "it has changes that are in no commit"
    at_work = workers(tree)
    if at_work is None:
        return "lsof does not say whether a process works in it"
    return f"a process works in it: {', '.join(at_work)}" if at_work else None


def remove(main, out):
    """Whether the landing's worktree and branch are gone: it removes them where they are land.py's own and nobody
    is at them, and says why it does not. The logs stay."""
    why = somebodys(main, out)
    if why:
        say(f"{out / 'tree'} stays: {why}")
        return False
    git("worktree", "remove", "--force", str(out / "tree"), cwd=main, check=False)
    git("branch", "-q", "-D", f"steelbrain/landing-{out.name}", cwd=main, check=False)
    (out / "frozen").unlink(missing_ok=True)
    return not (out / "tree").exists()


def moved(url, after, landing):
    """Origin's development, once it has AFTER, another landing's tip, or a commit that AFTER is not built on."""
    told = time.time() - 900
    while True:
        now = remote_heads(url)["development"]
        if not after or now == after or git("merge-base", "--is-ancestor", now, after, cwd=landing.tree,
                                            check=False).returncode:
            return now
        if time.time() - told >= 900:
            told = time.time()
            say(f"every leg is green at {landing.head()}: it waits for {after[:12]} to land")
        time.sleep(20)


def refuse_skip(tree, plan):
    """GitHub runs nothing for a push whose last commit says [ci skip], so code never ends in one."""
    if plan.code and CI_SKIP.search(git("log", "-1", "--format=%B", cwd=tree)):
        stop(f"the tip's last commit says [ci skip], and {plan.code[0]} changed: GitHub's CI would not run. "
             "Put that commit before the code's, or leave the mark out")


MENDS = "mends-ci"  # in the directory of a landing with --fixes-ci, once it landed: its tip


def mended_by(main, red):
    """The tip of a landing with --fixes-ci whose mend the red run at the commit RED did not have; None where none
    landed since."""
    for note in (Path(main) / "target/land").glob(f"*/{MENDS}"):
        tip = note.read_text().strip()
        if tip != red and holds(main, tip, red):
            return tip
    return None


def ci_is_red(url):
    """The newest ended run of GitHub's CI on master, where it is red."""
    repo = re.sub(r"^.*github\.com[:/]|\.git$", "", url)
    r = subprocess.run(["gh", "run", "list", "-R", repo, "--workflow", "CI", "--branch", "master", "--status", "completed",
                        "--limit", "20", "--json", "conclusion,headSha,url"], capture_output=True, text=True)
    if r.returncode != 0:
        say(f"GitHub's CI could not be read: {r.stderr.strip()}")
        return None
    ended = [x for x in json.loads(r.stdout) if x["conclusion"] in ("success", "failure", "timed_out")]
    return ended[0] if ended and ended[0]["conclusion"] != "success" else None


def to_the_fork(main, tree, commit, url, push):
    """Whether COMMIT, one of QEMU's that nobody can fetch yet, may go to QEMU's fork at URL with the landing of TREE:
    MAIN's vendor/qemu has it, on top of the branch that .gitmodules names. With PUSH it goes there. The landing does
    that last: a landing held or red then leaves the fork as it was, and the next one's QEMU goes on what was landed."""
    here, tip = Path(main) / "vendor/qemu", git("rev-parse", "HEAD", cwd=tree)
    if not here.is_dir() or git("cat-file", "-e", f"{commit}^{{commit}}", cwd=here, check=False).returncode != 0:
        return False
    branch = git("config", "--blob", f"{tip}:.gitmodules", "submodule.vendor/qemu.branch", cwd=tree)
    git("fetch", "-q", "--no-tags", url, f"refs/heads/{branch}", cwd=here)
    at = git("rev-parse", "FETCH_HEAD", cwd=here)
    if git("merge-base", "--is-ancestor", at, commit, cwd=here, check=False).returncode != 0:
        stop(f"vendor/qemu's {commit[:12]} is not on top of its fork's {branch}, which is at {at[:12]}", 1)
    if push:
        r = git("push", "--no-tags", "origin", f"{commit}:refs/heads/{branch}", cwd=here, check=False)
        if r.returncode != 0:
            stop(f"vendor/qemu's {commit[:12]} did not go to its fork: {r.stderr.strip()}", 1)
    say(f"vendor/qemu's {commit[:12]} " + (f"is on its fork's {branch}" if push else
                                           f"goes to its fork's {branch} right before the push"))
    return True


def qemu_on_the_way(main, tree, base, tip):
    """Refuses a landing one of whose commits, from BASE to TIP, names a commit of QEMU's that TIP's does not hold: it
    goes nowhere with the landing, and a checkout of that commit, as a bisect makes, could not fetch its QEMU."""
    here, last = Path(main) / "vendor/qemu", git("rev-parse", f"{tip}:vendor/qemu", cwd=tree, check=False).stdout.strip()
    for commit in git("rev-list", "--reverse", "--full-history", f"{base}..{tip}", "--", "vendor/qemu", cwd=tree).split():
        named = git("rev-parse", f"{commit}:vendor/qemu", cwd=tree, check=False)
        if named.returncode == 0 and named.stdout.strip() != last and (not here.is_dir() or git(
                "merge-base", "--is-ancestor", named.stdout.strip(), last, cwd=here, check=False).returncode != 0):
            stop(f"{commit[:12]} names vendor/qemu's {named.stdout[:12]}, which the tip's {last[:12]} does not hold: "
                 "nobody could build that commit", 1)


def published(main, tree, plan, push=False):
    """Refuses a tip that names a commit of QEMU's or metal2vulkan's that nobody else can fetch, but one of QEMU's that
    goes to its fork with the landing (to_the_fork())."""
    tip = git("rev-parse", "HEAD", cwd=tree)
    named = []
    if "vendor/qemu" in plan.paths:
        url = git("config", "--blob", f"{tip}:.gitmodules", "submodule.vendor/qemu.url", cwd=tree)
        named.append(("vendor/qemu", url, git("rev-parse", f"{tip}:vendor/qemu", cwd=tree), "refs/heads/*"))
    if plan.pin:
        url = re.search(r'^metal2vulkan[^\n]*git = "([^"]+)"', git("show", f"{tip}:Cargo.toml", cwd=tree), re.M).group(1)
        named.append(("metal2vulkan", url, pin(tree, tip), "refs/heads/development"))
    for name, url, commit, heads in named:
        if any(line.startswith(commit) for line in git("ls-remote", url, heads).splitlines()):
            continue
        # Its history without files, in a repository beside the tree: a partial clone's jobs cannot copy it.
        bare = tree.parent / "published.git"
        git("init", "-q", "--bare", str(bare))
        git("fetch", "-q", "--no-tags", "--filter=tree:0", url, f"+{heads}:{heads}", cwd=bare)
        on = git("for-each-ref", "--contains", commit, heads.rstrip("*"), cwd=bare, check=False)
        if on.returncode != 0 or not on.stdout:
            if name == "vendor/qemu" and to_the_fork(main, tree, commit, url, push):
                continue
            stop(f"{name}'s {commit[:12]} is not on {heads} of {url}: push it there first", 1)


def push(main, tree, url, owes=()):
    """Whether development and master moved to TREE's HEAD; False where origin moved meanwhile. OWES: the runs that
    are to go after it (BEHIND), which is noted as soon as origin has the tip."""
    tip = git("rev-parse", "HEAD", cwd=tree)
    r = git("push", "--atomic", "--no-tags", url, f"{tip}:refs/heads/development", f"{tip}:refs/heads/master",
            cwd=tree, check=False)
    print(r.stdout + r.stderr, flush=True)
    now = remote_heads(url)
    if r.returncode != 0:
        if any(why in r.stderr for why in ("fetch first", "non-fast-forward", "cannot lock ref")):
            return False
        stop("the push was refused, and nothing moved", 1)
    for run in owes:
        owe(tree.parent, tip, run)
    if now != {"development": tip, "master": tip}:
        stop(f"after the push origin says {now}, not {tip}", 1)
    say(f"landed {tip}")
    git("fetch", "-q", "origin", cwd=main, check=False)
    if git("branch", "--show-current", cwd=main) == "development" and not git("status", "--porcelain", cwd=main):
        r = git("merge", "-q", "--ff-only", tip, cwd=main, check=False)
        say(f"{main}: development " + ("follows" if r.returncode == 0 else f"does not follow: {r.stderr.strip().splitlines()[-1]}"))
    else:
        say(f"{main} is not on a clean development: left as it is")
    return True


def tidy(main):
    """Runs tidy_disk.py. The landing is over by then, so nothing it does or meets can fail it."""
    try:
        subprocess.run([sys.executable, str(Path(__file__).resolve().with_name("tidy_disk.py"))], cwd=main, timeout=600,
                       stdin=subprocess.DEVNULL)
    except (OSError, subprocess.TimeoutExpired) as e:
        say(f"disk: {e}")


def note(out, run, what):
    """The file in the landing's directory OUT that says WHAT of RUN: `owed`, the tip, or `explained`, why."""
    return out / f"{run}-{what}"


def log_of(out, run):
    return out / ("windows-tests.log" if run == WINDOWS else f"{run}.log")


def owe(out, tip, run=WINDOWS):
    """Notes that the landing OUT owes RUN at TIP: whatever ends the script, the note stays."""
    note(out, run, "owed").write_text(tip + "\n")


def owed(main, run=WINDOWS):
    """(the landing's directory, its tip) of each landing that owes RUN, the oldest first."""
    notes = sorted((Path(main) / "target/land").glob(f"*/{run}-owed"), key=lambda at: at.stat().st_mtime)
    return [(at.parent, at.read_text().strip()) for at in notes]


def holds(main, tip, commit):
    """Whether TIP's history has COMMIT."""
    return git("merge-base", "--is-ancestor", commit, tip, cwd=main, check=False).returncode == 0


def settle(main, out, run=WINDOWS):
    """The landing OUT's RUN ended green, or was left to a later landing: it owes nothing. Green, it closes the
    explained ones of the tips it holds too; one nobody explained stays, since a test that fails at times passes too."""
    tip = note(out, run, "owed").read_text().strip()
    for other, at in owed(main, run):
        if other == out or (note(other, run, "explained").exists() and holds(main, tip, at)):
            for what in ("owed", "explained"):
                note(other, run, what).unlink(missing_ok=True)


def behind(main):
    """(run, tip, what became of it, why or None) of each run behind a landing that ended red or never ended."""
    found = []
    for run in BEHIND:
        for out, tip in owed(main, run):
            with open(out / "lock", "a") as lock:
                if not taken(lock):
                    continue  # it runs, or waits for its turn
            log = log_of(out, run)
            lines = reds(log) if log.exists() else []
            what = "\n".join(["not green: " + (str(log) if lines else "it never began"), *(f"    {x.strip()}" for x in lines)])
            why = note(out, run, "explained")
            found.append((run, tip, what, why.read_text().strip() if why.exists() else None))
    return found


def explain(main, words):
    """Keeps what --behind says of the runs behind a landing."""
    for tip, _, why in (x.partition("=") for x in words):
        named = [(out, run) for run in BEHIND for out, at in owed(main, run) if len(tip) >= 7 and at.startswith(tip)]
        if not named or not why.strip():
            stop(f"--behind {tip}: " + ("say why, --behind TIP=WHY" if named else "no landing here owes a run at that tip"))
        for out, run in named:
            note(out, run, "explained").write_text(why.strip() + "\n")


def tell_behind(main, refuse):
    """Says which runs behind earlier landings are not green, and with REFUSE stops at one nobody explained."""
    open_ones = behind(main)
    for run, tip, what, why in open_ones:
        say(f"{BEHIND[run]} behind {tip[:12]}: " + (f"explained: {why}" if why else what))
    unsaid = dict.fromkeys(tip[:12] for _, tip, _, why in open_ones if not why)
    if refuse and unsaid:
        stop("read those runs, then say of each what it found and who mends it: "
             + " ".join(f"--behind {tip}=WHY" for tip in unsaid))


# The runs behind this process's push, which a stop of the script ends with it.
RUNNING, STOPPED = [], threading.Event()


def run_behind(main, out, url, run, command, **env):
    """The exit code of COMMAND, which is RUN of the landed tip; None where a later landing replaced it, 130 where the
    script was stopped.
    One landing's run at a time: it keeps its jobs' place in the queue to its end, however many land meanwhile.
    The last of those runs next, and the others leave it to that one."""
    tip = git("rev-parse", "HEAD", cwd=out / "tree")
    with open(Path(main) / f"target/land/{run}.lock", "w") as turn:
        while True:
            if STOPPED.is_set():
                return 130
            head = remote_heads(url)["development"]
            if head != tip:
                git("fetch", "-q", "--no-tags", url, head, cwd=main)
                # One that lands with no such run of its own (--skip) replaces none.
                if run in Plan(main, tip, head).behind and any(at != tip and holds(main, at, tip) for _, at in owed(main, run)):
                    return None
            try:
                fcntl.flock(turn, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                time.sleep(TURN)
        with open(log_of(out, run), "w") as f:
            began = subprocess.Popen(command, cwd=out / "tree", stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                     env={**os.environ, "LANE": f"land-{run}", **env}, start_new_session=True)
            RUNNING.append(began)
            return began.wait()


def windows(main, out, url):
    """The exit code of the Windows host's tests at the landed tip, or None (run_behind)."""
    return run_behind(main, out, url, WINDOWS, ["bash", "scripts/internal/windows-tests.sh"], OUT=str(out))


def at_rest(main, out, url):
    """The exit code of tests-at-rest at the landed tip, or None (run_behind). The names of the red tests are the end
    of its log, from the card's own."""
    cards = out / AT_REST
    code = run_behind(main, out, url, AT_REST, archive_line(LEGS[AT_REST], main)[0], OUT=str(cards), PRIORITY="5")
    if code is not None:
        log = log_of(out, AT_REST)
        with open(log, "a") as f:
            f.writelines(x + "\n" for card in cards.glob("*.log") if code and card.name != "build.log" for x in reds(card))
        for workspace in re.findall(r"^     done with it: potluck release (\S+)$", log.read_text(errors="replace"), re.M):
            if not code:
                release(workspace)
    return code


def after_the_push(main, out, url, run):
    """The exit code of RUN behind the push of the landing OUT, said as it ends."""
    say(BEHIND[run])
    code = {WINDOWS: windows, AT_REST: at_rest}[run](main, out, url)
    if STOPPED.is_set():
        return code
    if not code:
        settle(main, out, run)
    say(f"{BEHIND[run]}: " + ("left to a later landing" if code is None else "green" if code == 0
                              else f"RED, mend it forward, {log_of(out, run)}"))
    if code:
        print(*reds(log_of(out, run)), sep="\n", flush=True)
    return code


def note_green(out, landing, plan):
    """Leaves beside the logs which legs the green tip has behind it, for --checked."""
    legs = [*plan.legs, *(["boot"] if landing.options.boot else [])]
    (out / f"{landing.head()[:12]}-every-leg").write_text(" ".join(legs) + "\n")


def noted(main, tip):
    """The legs that note_green() left for TIP."""
    notes = list((Path(main) / "target/land").glob(f"*/{tip[:12]}-every-leg"))
    if not notes:
        stop(f"--checked {tip[:12]}: no landing here ended with every leg green at it")
    return notes[0].read_text().split()


def unchecked(tree, plan, tip, checked, done):
    """The legs of PLAN to run at TIP, where those of DONE were green at CHECKED (--checked)."""
    if git("rev-parse", f"{tip}^{{tree}}", cwd=tree) == git("rev-parse", f"{checked}^{{tree}}", cwd=tree):
        return [name for name in plan.legs if name not in done]
    came = Plan(tree, checked, tip)
    return [name for name in plan.legs if name not in done or LEGS[name].cheap or name in came.legs]


# The legs that every landing runs which asks for them: seconds each once built, where a lane's own run names other tests.
ALWAYS = ("ctl-sources",)


def leave_out(plan, skips):
    """PLAN without the legs that --skip names, each said with its reason."""
    for leg in ALWAYS:
        if leg in (x.partition("=")[0] for x in skips):
            stop(f"--skip {leg}: it is never left out, as any change to a source of reims-ctl's can turn it red")
    if plan.of_a_mac and any(x.startswith("tests-mac=") for x in skips):
        stop(f"--skip tests-mac: it is not left out by hand where a Mac's own code changed: {plan.of_a_mac[0]}")
    for leg, _, why in (x.partition("=") for x in skips):
        if leg in (*plan.legs, *plan.behind):
            say(f"{leg}: skipped: {why}")
        plan.legs = [name for name in plan.legs if name != leg]
        plan.behind = [run for run in plan.behind if run != leg]
    return plan


JOB = re.compile(r"\b(?:[a-z0-9]+-)*\d{6,}\b")


def commit_of(job, tree):
    """The commit of TREE's repository that JOB ran, its own or one that it carried, or None where neither potluck's
    list of the last jobs nor the job's log has it. test-archive.sh names it in the log of a card's run."""
    status = subprocess.run(["potluck", "status", "--json"], capture_output=True, text=True, stdin=subprocess.DEVNULL).stdout
    with contextlib.suppress(ValueError, KeyError, TypeError):
        for ended in json.loads(status)["recent"]:
            if ended["id"] == job:
                repo = ended["spec"]["repo"]
                for commit in (at["commit"] for at in [repo, *repo.get("carried", [])]):
                    if git("cat-file", "-e", f"{commit}^{{commit}}", cwd=tree, check=False).returncode == 0:
                        return commit
    said = subprocess.run(["potluck", "logs", job], capture_output=True, text=True, stdin=subprocess.DEVNULL).stdout
    found = re.search(r"^(?:COMMIT|test-archive: run) ([0-9a-f]{12,40})\b", said, re.M)
    return found and (git("rev-parse", "-q", "--verify", f"{found[1]}^{{commit}}", cwd=tree, check=False).stdout.strip() or None)


# The tables of a workspace's manifest that a crate inherits single keys from: a new key is no crate's that was there.
BY_KEY = ("workspace.package", "workspace.dependencies")
# What of it reaches no crate that another repository builds: cargo takes profiles from the building workspace alone.
NOT_TAKEN = re.compile(r"profile\b|workspace: (members|default-members|exclude)$")
# A string that leads out of its directory, in Rust or as a path in a crate's manifest.
OUTSIDE = {".rs": re.compile(r'"([^"\n]*\.\./[^"\n]*|[^"\n]*/\.\.)"'),
           ".toml": re.compile(r'^(?:build|path)\s*=\s*"([^"\n]*\.\.[^"\n]*)"', re.M)}
# Files of a crate's that are not built where another depends on it.
OWN_TESTS = re.compile(r"(^|/)(tests|examples|benches)/|(^|/)tests?\.rs$")


def manifest(text):
    """{"TABLE: KEY": its value} of a Cargo.toml's TEXT, without comments."""
    table, key, found = "", "", {}
    for line in text.splitlines():
        line = re.sub(r"""^((?:[^#"']|"[^"]*"|'[^']*')*)#.*""", r"\1", line).strip()
        head, entry = re.fullmatch(r"\[+([^\[\]]+)\]+", line), re.match(r"([\w.\"'-]+)\s*=", line)
        open_still = key and found[key].count("[") + found[key].count("{") > found[key].count("]") + found[key].count("}")
        if open_still:
            found[key] += " " + line
        elif head:
            table, key = head[1], ""
        elif entry:
            key = f"{table}: {entry[1]}"
            found[key] = line
    return found


def taken_of(beside, rev, names):
    """What a build that has the crates NAMES takes of metal2vulkan's repository BESIDE at REV: {what: its git id or its
    text}. Each crate's directory; what its sources name outside it, but for its tests and examples, which are not
    built; and what the workspace's Cargo.toml has for a crate to inherit. Its .cargo/config.toml is in none of it:
    cargo reads the configuration of the directory it runs in, never a git dependency's."""
    paths = git("ls-tree", "-r", "--name-only", rev, cwd=beside).splitlines()
    show = lambda path: git("show", f"{rev}:{path}", cwd=beside)
    crates = {}
    for path in paths:
        if path.endswith("/Cargo.toml") and (name := manifest(show(path)).get("package: name")):
            crates[name.partition("=")[2].strip(" \"")] = path.rpartition("/")[0]
    taken = {directory: directory for name, directory in crates.items() if name in names}
    named = git("grep", "-I", "-E", "-e", r"\.\.", rev, "--", *taken, cwd=beside, check=False).stdout if taken else ""
    for path, line in re.findall(rf"^{rev}:([^:]+):(.*)$", named, re.M):
        directory = next(d for d in sorted(crates.values(), key=len, reverse=True) if path.startswith(f"{d}/"))
        if directory not in taken or OWN_TESTS.search(path[len(directory) + 1:]):
            continue
        for out in OUTSIDE[Path(path).suffix].findall(line) if Path(path).suffix in OUTSIDE else ():
            for start in path.rpartition("/")[0], directory:  # include_str!, and a join to CARGO_MANIFEST_DIR
                at = os.path.normpath(f"{start}/{out.lstrip('/')}")
                if at != directory and not at.startswith((f"{directory}/", "..")):  # ".." is out of the repository
                    taken[at] = f"{at}, which {path} names"
    parts = {}
    for at, said in taken.items():
        parts[said] = git("ls-tree", rev, *([] if at == "." else ["--", at]), cwd=beside)
    return parts | {f"Cargo.toml's {key}": value for key, value in manifest(show("Cargo.toml") if "Cargo.toml" in paths else "").items()
                    if not NOT_TAKEN.match(key)}


def same_runtime(main, tree, ran):
    """(what of the runtime's commit a job ran that is the same in the one TREE pins, or None; else what differs). The
    commits are those that Cargo.toml and Cargo.lock name at RAN and in TREE, which may differ in nothing else."""
    was, now, beside = pin(tree, ran), pin(tree, "HEAD"), Path(main).parent / "metal2vulkan"
    have = [git("rev-parse", "-q", "--verify", f"{rev}^{{tree}}", cwd=beside, check=False).stdout.strip() if rev else ""
            for rev in (was, now)] if beside.is_dir() else ["", ""]
    if not all(have):
        return None, "metal2vulkan's commits are not in its checkout beside this one"
    if any(git("show", f"{ran}:{file}", cwd=tree).replace(was, now) != git("show", f"HEAD:{file}", cwd=tree) for file in PINS):
        return None, "more than metal2vulkan's commit"
    if have[0] == have[1]:
        return "whose tree is the same", ""
    names = set(re.findall(r'^name = "([^"]+)"', git("show", "HEAD:Cargo.lock", cwd=tree), re.M))
    old, new = (taken_of(beside, rev, names) for rev in (was, now))
    crates = sorted(what for what in old if what.startswith("crates/") and ", which " not in what)
    other = sorted(what for what in {**old, **new} if old.get(what) != new.get(what)
                   and not (what not in old and what.startswith(tuple(f"Cargo.toml's {table}:" for table in BY_KEY))))
    if other or not crates:
        return None, f"metal2vulkan's {', '.join(other[:5]) or 'crates, of which Cargo.lock names none'}"
    apart = git("diff", "--name-only", was, now, cwd=beside).splitlines()
    places = sorted({"/".join(path.split("/")[:2]) for path in apart})
    inherited, read = (sum(1 for what in old if old[what] and about in what) for about in ("Cargo.toml's ", ", which "))
    return (f"of which our build takes the same: {', '.join(crates)}, by git's ids, {read} files that they "
            f"read outside, and {inherited} entries of its Cargo.toml. Only these differ there: {', '.join(places[:12])}"), ""


PINS = ("Cargo.toml", "Cargo.lock")


def take_green(tree, plan, greens, main):
    """PLAN without the legs that --green names. A job that is not green, or ran other files, stops the landing."""
    for leg, _, job in (x.partition("=") for x in greens):
        if leg in ALWAYS:
            stop(f"--green {leg}: a landing runs it itself, as a job's record doesn't say which tests it ran")
        why = subprocess.run(["potluck", "why", job], capture_output=True, text=True, stdin=subprocess.DEVNULL).stdout
        if not re.match(rf"job {re.escape(job)} (?:is |was )?succeeded", why):
            stop(f"--green {leg}={job}: potluck says {(why.splitlines() or ['nothing of it'])[0]!r}, not that it succeeded")
        ran = commit_of(job, tree)
        if not ran:
            stop(f"--green {leg}={job}: neither potluck nor its log (`COMMIT <sha>`, `test-archive: run <sha>`) says which commit it ran")
        other = git("diff", "--name-only", ran, "HEAD", "--", *plan.paths, cwd=tree).splitlines()
        same, differs = same_runtime(main, tree, ran) if other and set(other) <= set(PINS) else (None, "")
        if other and not same:
            stop(f"--green {leg}={job}: it ran {ran[:12]}, whose {', '.join(other[:5])} is not what lands"
                 + (f": {differs} differs" if differs else ""))
        if leg in plan.legs:
            say(f"{leg}: green in {job}, which ran {ran[:12]} with the same {len(plan.paths)} files" + (
                f", but for the commit of metal2vulkan, {pin(tree, ran)[:12]}, {same}" if same else ""))
        plan.legs = [name for name in plan.legs if name != leg]
    return plan


def legs_alone(repo, main_checkout, url, options):
    """The exit code of --leg: the legs named, on the one commit as it is. A landing of the same files takes them."""
    commit = options.branches[0]
    git("fetch", "-q", "--no-tags", url, "development", cwd=repo)
    base = git("merge-base", options.after or "FETCH_HEAD", commit, cwd=repo)
    out, base = freeze(repo, main_checkout, url, [commit], base)
    landing = Landing(repo, out, options, base)
    say(f"{landing.head()} on {base[:12]}, {out}")
    refuse_strays(main_checkout, base, landing.head())
    landing.runtime = runtime(main_checkout, landing.head())
    plan = Plan(landing.tree, base, landing.head())
    plan.legs = [name for name in LEGS if name in options.leg]
    plan.ctl = ctl_tests()
    landing.stop_with_the_script()
    try:
        green = landing.run(plan)
    except KeyboardInterrupt:
        landing.cancel()
        say("stopped, its jobs cancelled")
        return 1
    return 0 if green else 1


def main():
    try:
        return call()
    finally:
        leave()


def call():
    """The exit code of this call of the script."""
    p = argparse.ArgumentParser(usage="land.py [--push] [--boot CMD]... BRANCH...", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("branches", nargs="*")
    for flag in ("--push", "--fixes-ci", "--dry-run"):
        p.add_argument(flag, action="store_true")
    for flag in ("--boot", "--again", "--card", "--skip", "--green", "--behind", "--leg"):
        p.add_argument(flag, action="append", default=[])
    p.add_argument("--no-boot")
    p.add_argument("--no-guard")
    p.add_argument("--after")
    p.add_argument("--checked")
    p.add_argument("--range")
    p.add_argument("--priority", type=int, choices=range(1, 6), default=5)
    o = p.parse_args()
    repo = git("rev-parse", "--show-toplevel")
    if bool(o.range) == bool(o.branches) or (o.range and not o.dry_run):
        p.error("branches to land, or --dry-run --range BASE..TIP")
    if any(leg not in (*LEGS, "windows") or not why.strip() for leg, _, why in (x.partition("=") for x in o.skip)):
        p.error("--skip LEG=WHY, LEG one of " + ", ".join((*LEGS, "windows")))

    if any(JOB.search(why) for _, _, why in (x.partition("=") for x in o.skip)):
        p.error("--skip with a job's number as its reason: --green LEG=JOB, which looks at what that job ran")
    if any(leg not in LEGS or not JOB.fullmatch(job) for leg, _, job in (x.partition("=") for x in o.green)):
        p.error("--green LEG=JOB, LEG one of " + ", ".join(LEGS))

    if o.leg and (o.push or o.dry_run or len(o.branches) != 1 or not set(o.leg) <= set(LEGS)):
        p.error("--leg LEG... COMMIT, without --push, LEG one of " + ", ".join(LEGS))

    if o.dry_run:
        if o.range:
            pairs = [o.range.split("..")]
        else:
            head = git("rev-parse", "origin/development", cwd=repo)
            pairs = [(git("merge-base", head, b, cwd=repo), b) for b in o.branches]
        for base, tip in pairs:
            print(f"== {base}..{tip}")
            refuse_strays(repo, base, tip)
            Plan(repo, base, tip).show(repo)
            own = own_commits(repo, base, [tip])
            for text, why in fixes_without_tests(own):
                print(f"\na fix without a test{'' if why else ', which stops a landing'}: {text}")
            for fix, guard, ours in guards(repo, base, own):
                print(f"\na fix{'' if guard or not ours else ' without a guard, which stops a landing'}: {fix}\n    "
                      + (f"Guard: {guard}" if guard else "no guard"))
        return 0

    machines(repo)
    main_checkout = checkout(repo)
    url = git("remote", "get-url", "--push", "origin", cwd=main_checkout)
    if o.leg:
        return legs_alone(repo, main_checkout, url, o)
    explain(main_checkout, o.behind)
    tell_behind(main_checkout, refuse=o.push)
    if o.push and not o.fixes_ci:
        red = ci_is_red(url)
        mend = red and mended_by(main_checkout, red["headSha"])
        if mend:
            say(f"GitHub's CI is red at {red['headSha'][:12]} ({red['url']}): mended by {mend[:12]}, which landed since")
        elif red:
            stop(f"GitHub's CI is red at {red['headSha'][:12]} ({red['url']}): mend it first (--fixes-ci for that landing)")
    after = git("rev-parse", "--verify", f"{o.after}^{{commit}}", cwd=main_checkout) if o.after else None
    checked = git("rev-parse", "--verify", f"{o.checked}^{{commit}}", cwd=main_checkout) if o.checked else None
    done = noted(main_checkout, checked) if checked else []
    out, base = freeze(repo, main_checkout, url, o.branches, after)
    refuse_empty(repo, main_checkout, base, o.branches)
    landing = Landing(repo, out, o, base)
    tree = landing.tree
    say(f"frozen: {landing.head()} on {base[:12]}, {out}")
    refuse_strays(main_checkout, base, landing.head())
    plan = Plan(tree, base, landing.head())
    refuse_skip(tree, plan)
    qemu_on_the_way(main_checkout, tree, base, landing.head())
    own = own_commits(main_checkout, base, [git("rev-parse", b, cwd=repo) for b in o.branches])
    untested = refuse_untested(own)
    tell_guards(guards(main_checkout, base, own), o.no_guard)
    if plan.boots and not o.boot and not o.no_boot and "boot" not in done:
        stop(f"the change asks for a guest's boot ({'; '.join(plan.boots)}): --boot CMD, or --no-boot WHY")
    if o.no_boot:
        say(f"no boot: {o.no_boot}")
    def tell_untested():
        for text in untested:
            say(f"a fix without a test: {text}")

    tell_untested()
    take_green(tree, leave_out(plan, o.skip), o.green, main_checkout)
    if plan.pin or o.after:  # the landing before may hold a pin
        landing.runtime = runtime(main_checkout, landing.head())
    elif o.push:
        published(main_checkout, tree, plan)
    only = None
    if checked:
        only = unchecked(tree, plan, landing.head(), checked, done) + (["boot"] if o.boot else [])
        say(f"checked at {checked[:12]}; to run: {', '.join(only) or 'nothing, the tree is the same'}")
    landing.stop_with_the_script()
    try:
        while True:
            if not landing.run(plan, only):
                say("not landed")
                return 1
            now = moved(url, after if o.push else None, landing)
            if now == base or (after and not o.push):
                note_green(out, landing, plan)
                if not o.push:
                    tell_untested()
                    say(f"every leg is green at {landing.head()}; --push lands it")
                    return 0
                published(main_checkout, tree, plan, push=True)
                owes = [run for run in plan.behind if run != WINDOWS or not any("windows-tests.sh" in x for x in o.boot)]
                if AT_REST in owes and archive_line(LEGS[AT_REST], main_checkout)[1]:
                    say(f"{AT_REST}: NOT RUN: git's configuration names no machine for it (land.atrest)")
                    owes.remove(AT_REST)
                if push(main_checkout, tree, url, owes):
                    if o.fixes_ci:
                        (out / MENDS).write_text(landing.head() + "\n")
                    tell_untested()
                    tidy(main_checkout)
                    break
                now = remote_heads(url)["development"]
            # What came in was checked as it landed, so only a leg that both sides ask for is run again.
            git("fetch", "-q", "--no-tags", url, now, cwd=tree)
            before = landing.head()
            rebase(tree, now, before, "the landing", after)
            (out / "frozen").write_text(f"{now} {landing.head()}\n")
            after = None
            came = Plan(tree, before, landing.head())
            base, plan = now, take_green(tree, leave_out(Plan(tree, now, landing.head()), o.skip), o.green, main_checkout)
            landing.base = base
            refuse_skip(tree, plan)
            only = [name for name in plan.legs if name in came.legs or (checked and LEGS[name].cheap)]
            only += ["boot"] if plan.boots and came.boots else []
            say(f"origin moved to {now[:12]}: the tip is {landing.head()}; to run again: {', '.join(only) or 'nothing'}")
    except KeyboardInterrupt:
        landing.cancel()
        say("stopped, its jobs cancelled")
        return 1
    tell_behind(main_checkout, refuse=False)  # what ended red while this one ran
    if not owes:
        return 0
    with ThreadPoolExecutor(len(owes)) as pool:
        try:
            codes = list(pool.map(lambda run: after_the_push(main_checkout, out, url, run), owes))
        except KeyboardInterrupt:
            STOPPED.set()
            for run in RUNNING:
                end_group(run)
            raise
    return 4 if any(codes) else 0


if __name__ == "__main__":
    sys.exit(main())
