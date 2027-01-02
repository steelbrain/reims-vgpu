#!/bin/bash
# The library's tests on Windows, on the Windows test machine (homelab-mac-mini-2018: Windows 11,
# Intel UHD 630), as two potluck jobs dispatched from a clean checkout's HEAD: the tests' build,
# holding no GPU, then the tests in its workspace, holding the GPU (AGENTS.md, "Checking a change"
# and "GPU and VM discipline"). Run it from the Mac or another member, in the background: it
# returns when the tests end, with their exit status, and waits on the queue until then. Both jobs
# run the checkout's HEAD, and the tests' is queued once the build starts: keep the checkout clean
# until the script says the tests are queued (potluck refuses to dispatch from a dirty tree).
#
#   scripts/internal/windows-tests.sh [-p PACKAGE]... [-- NEXTEST-ARGS...]
#   scripts/internal/windows-tests.sh ctl [-- NEXTEST-ARGS...]
#
#   -p PACKAGE     a crate whose tests run (default: the library's crates, reims-vgpu-graphics,
#                  reims-vgpu-vulkan, reims-vgpu-window, reims-vgpu, reims-vgpu-c,
#                  reims-vgpu-video and reims-vgpu-wireless)
#   NEXTEST-ARGS   more arguments for the tests' `cargo nextest run`, as a filter (`-E EXPR`)
#   ctl            the tests of reims-ctl, reims-ctl-gui and reims-restore, workspaces of their own, in
#                  one job that builds them from nothing and holds no GPU. REIMS_CTL_TEST_QEMU_IMG names
#                  a qemu-img.exe on the machine; without one the tests that need it are left out
#
# Every temporary directory of the tests is in the job's own: %TEMP%, and the user's, which a test of
# reims-ctl's copies writes to as well where it is another. So is the user's local application data,
# where the library keeps its caches. Nothing goes to the machine's system drive so. A run whose tests
# pass and leave a file or directory in a temporary directory fails, and names it.
#
# Both jobs build for x86_64-pc-windows-gnullvm in MSYS2 CLANG64, whose clang the gnullvm target
# links with and SDL3's CMake build compiles with. They carry metal2vulkan at the commit
# Cargo.toml pins, from a checkout beside the main checkout (M2V_DIR names another), which the job
# fetches into cargo's git database.
#
# The build starts from the machine's base workspace, a build of development the harness keeps
# there: its new workspace first copies the base's target/ (scripts/internal/mini-base.sh seed,
# which says what it copied and dropped), and cargo then builds only what this commit changed
# since the base's. Without a base, or with MINIBASE=0, it builds from nothing. A seeded build or
# test job that fails says so in its last lines, naming the base, for a run again with MINIBASE=0
# to tell a seed's fault from a compile error.
#
# The base renews itself. A run of every crate at a commit of development, as origin has it, publishes
# its workspace as the next base once its tests ended, whatever they found, as the build has passed; it is
# held for 24 hours, the longest that potluck holds, and the base before it for 30 minutes more, for a
# job that still copies it. Any other run holds the base it started from for another 24 hours. A run
# whose build found no base to start from says why in its last line. release.py, which ends the hold of a
# workspace, refuses the base, whose name a run that publishes one keeps in git's configuration
# (land.windows-base).
#
# Environment: PRIORITY (the jobs' potluck priority, default 4), LANE (their `lane` label, default
# windows-tests), BUILD_RAM and TEST_RAM (GiB each job reserves, its commit charge's limit on
# Windows: default 12 for the build, and 26 for the tests, or 8 where NEXTEST-ARGS have a filter,
# -E or --filterset), OUT (where the jobs' logs go, default target/windows-tests),
# MINIBASE (0: the build does not start from the base), KEY (the jobs' potluck key, below). The
# workspace stays held for an hour after the tests, for a run again with `potluck dispatch
# --workspace`; the script prints it.
#
# Each job is dispatched with a potluck key (`potluck dispatch --key`), so a call again of the same
# run joins the jobs the first queued rather than sending them twice: a dispatch that gave up
# waiting has usually queued its job. The key is the commit, the packages, the tests' arguments and
# MINIBASE (KEY names another, for a run again of jobs that ended), and the tests' key adds the
# build's job.
#
# Without NEXTEST-ARGS the tests' job then runs the tests named for Vulkan once more. GPU drivers
# keep the shaders they compiled on the disk and take another path where they find one there: Intel's
# driver died in a pipeline's create that way, and the run that had compiled the same shaders passed.
# The second run finds what the first compiled.
#
# The tests' job keeps the machine's screen on while it runs (scripts/internal/windows-screen.ps1).
#
# TEST_RAM's default for a run of every test is 1.25 times the largest commit charge the tests' job
# was measured at: runs peaked at 14.7 to 18.1 GiB, then one at 20.7 GiB (potluck job 56017), and a
# job that reserved 20 was ended over memory at 20.1 GiB (job 61085). Runs of a few tests by a filter
# peaked at 0.4 GiB (job 167257) and, reims-vgpu-c's c_harness ten times over, at 4.4 GiB
# (job 167044), so they reserve 8 and leave the machine's memory to other jobs. A filter that keeps
# most of the tests needs TEST_RAM=26.
#
# In a job, on Windows, it runs as `windows-tests.sh --job build|test|ctl [--publish] [-p PACKAGE]...
# [-- ARGS]`.
set -u

node=homelab-mac-mini-2018
gpu=8086:3e9b
target=x86_64-pc-windows-gnullvm
default_packages="reims-vgpu-graphics reims-vgpu-vulkan reims-vgpu-window reims-vgpu reims-vgpu-c reims-vgpu-video reims-vgpu-wireless"

job=
if [ "${1:-}" = --job ]; then
  job=${2:?--job build|test|ctl}
  shift 2
fi
ctl=
publish=
if [ "${1:-}" = --publish ]; then
  publish=1
  shift
fi
if [ "${1:-}" = ctl ]; then
  ctl=1
  shift
fi
packages=()
while [ $# -gt 0 ]; do
  case $1 in
    -p) packages+=("${2:?-p PACKAGE}"); shift 2 ;;
    --) shift; break ;;
    *) echo "usage: scripts/internal/windows-tests.sh [ctl | -p PACKAGE...] [-- NEXTEST-ARGS...]" >&2; exit 2 ;;
  esac
done
[ ${#packages[@]} -gt 0 ] || read -r -a packages <<< "$default_packages"

# ---------------------------------------------------------------------------------------------
# In the job, on Windows.
if [ -n "$job" ]; then
  export PATH="/c/msys64/clang64/bin:$PATH" CMAKE_GENERATOR=Ninja
  . scripts/internal/dev-env.sh
  # own_temp: gives the tests run after it temporary directories of their own, in the job's.
  own_temp() {
    # Short names, as a socket's path has at most 107 bytes and some are made in these.
    temp=$(cygpath -u "${TMPDIR:-${TEMP:?}}")/t
    rm -rf -- "$temp"
    mkdir -p "$temp/t" "$temp/u/AppData/Local/Temp" || exit 1
    # Cargo's and rustup's own directories stay the user's.
    export CARGO_HOME="${CARGO_HOME:-$USERPROFILE\\.cargo}" RUSTUP_HOME="${RUSTUP_HOME:-$USERPROFILE\\.rustup}"
    USERPROFILE=$(cygpath -w "$temp/u") TEMP=$(cygpath -w "$temp/t")
    export USERPROFILE TEMP TMP="$TEMP" TMPDIR="$TEMP"
    # Windows' own answer for the folder follows USERPROFILE, and the two are to agree.
    export LOCALAPPDATA="$USERPROFILE\\AppData\\Local"
  }
  # left_none RC: RC, or 1 where the tests passed and left something in their directories, or where those
  # cannot be searched. A test that fails or is ended may leave what it made. Windows' own find comes first
  # on a job's PATH.
  left_none() {
    local left
    left=$(cd "$temp" && /usr/bin/find t u/AppData/Local/Temp -mindepth 1 -maxdepth 1) ||
      left="unknown, as they cannot be searched $left"
    [ -z "$left" ] || echo "== windows-tests: left in the tests' temporary directories:" $left
    cd "$root" && rm -rf -- "$temp"
    [ "$1" != 0 ] && return "$1"
    [ -z "$left" ]
  }
  root=$PWD
  echo "== windows-tests $job on $(hostname) at $(git rev-parse --short HEAD), workspace $(basename "$PWD"), gpus ${POTLUCK_GPUS:-none}"
  rev=$(grep -E '^metal2vulkan(-runtime)? *=' Cargo.toml | grep -oE 'rev = "[0-9a-f]{40}"' | head -1 | cut -d'"' -f2)
  if [ -n "${POTLUCK_MIRROR_metal2vulkan:-}" ]; then
    # Cargo's own directory: a job may have no HOME, and MSYS then makes one of its own.
    cargo_dir=$(cygpath -u "${CARGO_HOME:-$USERPROFILE\\.cargo}")
    for db in "$cargo_dir"/git/db/metal2vulkan-*; do
      # The +: a commit need not descend from the last run's, and git -q refuses such a one unsaid.
      [ -d "$db" ] && { git -C "$db" fetch -q "$POTLUCK_MIRROR_metal2vulkan" "+$rev:refs/windows-tests/m2v" || true; }
    done
  fi
  args=()
  for p in "${packages[@]}"; do args+=(-p "$p"); done
  # The build's mark, which the tests' job needs: it holds the GPU, and builds nothing. Nextest runs the
  # programs that the build lists, and never asks cargo whether they are current: git's index has another
  # time by then, for which reims-vgpu-c's build script, and the crate with it, would be built again.
  built=target/windows-tests.built
  programs=target/windows-tests.programs.json metadata=target/windows-tests.metadata.json
  start=$(date +%s)
  case $job in
    build)
      rm -f "$built"
      bash scripts/internal/mini-base.sh seed || exit 1
      mkdir -p target || exit 1 # none yet where it found no base
      cargo nextest list --target "$target" "${args[@]}" --list-type binaries-only --message-format json > "$programs" &&
        cargo metadata --format-version 1 > "$metadata" &&
        bash scripts/internal/mini-base.sh built "${args[@]}" && git rev-parse HEAD > "$built"
      ;;
    test)
      [ -n "${POTLUCK_GPUS:-}" ] || { echo "windows-tests: the tests' job holds no GPU" >&2; exit 1; }
      [ "$(cat "$built" 2>/dev/null)" = "$(git rev-parse HEAD)" ] ||
        { echo "windows-tests: no build of this commit passed in this workspace" >&2; exit 1; }
      # The window's tests present to the machine's screen, which sleeps after hours with no input: a
      # window's frames then reach no capture and come at a third of their rate (docs/lessons.md).
      mark=target/windows-screen.state
      rm -f "$mark"
      powershell -NoProfile -ExecutionPolicy Bypass -File scripts/internal/windows-screen.ps1 \
        -Keep "$(cygpath -w "$PWD/$mark")" > /dev/null &
      screen=$!
      for _ in $(seq 1 60); do [ -s "$mark" ] && break; sleep 1; done
      echo "== windows-tests: the screen is $(cat "$mark" 2>/dev/null || echo unknown)"
      own_temp
      tests=(cargo nextest run --cargo-metadata "$metadata" --binaries-metadata "$programs" --no-fail-fast)
      "${tests[@]}" "$@"
      rc=$?
      if [ $# = 0 ]; then
        echo "== windows-tests: the Vulkan tests again, on the shaders the driver kept"
        "${tests[@]}" --no-tests=pass -E 'test(/vulkan/)' || rc=$?
      fi
      kill "$screen" 2>/dev/null
      left_none "$rc"
      rc=$?
      [ -z "$publish" ] || bash scripts/internal/mini-base.sh publish || rc=1
      (exit "$rc")
      ;;
    ctl)
      # C for ring, under ureq's rustls, as on GitHub's Windows runner (.github/workflows/ci.yml).
      export CC=clang CXX=clang++ AR=llvm-ar
      export CC_x86_64_pc_windows_gnullvm=clang AR_x86_64_pc_windows_gnullvm=llvm-ar
      export REIMS_CTL_TEST_QEMU_IMG="${REIMS_CTL_TEST_QEMU_IMG:-none}"
      ctl_tests() {
        cargo nextest run --config-file .config/nextest-ctl.toml --profile default \
          --manifest-path "crates/$1/Cargo.toml" --workspace "${@:2}"
      }
      rc=0
      for w in reims-ctl reims-ctl-gui reims-restore; do ctl_tests "$w" --no-run || rc=$?; done
      if [ "$rc" = 0 ]; then
        own_temp
        for w in reims-ctl reims-ctl-gui reims-restore; do
          ctl_tests "$w" --no-fail-fast --no-tests=pass "$@" || rc=$?
        done
        left_none "$rc"
      else
        (exit "$rc")
      fi
      ;;
    *) echo "windows-tests: --job build|test|ctl" >&2; exit 2 ;;
  esac
  rc=$?
  git checkout -- Cargo.lock
  [ $rc = 0 ] || [ "$job" = ctl ] || bash scripts/internal/mini-base.sh failed
  echo "== windows-tests $job exit $rc in $(( $(date +%s) - start )) s"
  exit $rc
fi

# ---------------------------------------------------------------------------------------------
# The dispatch, from a clean checkout.
root=$(git rev-parse --show-toplevel) || exit 1
cd "$root" || exit 1
if [ -n "$(git status --porcelain)" ]; then
  echo "windows-tests: the jobs run HEAD, and potluck refuses a dirty tree (restore Cargo.lock: git checkout -- Cargo.lock):" >&2
  git status --short >&2
  exit 1
fi
head=$(git rev-parse --short HEAD)
out=${OUT:-$root/target/windows-tests}
mkdir -p "$out" || exit 1
rev=$(grep -E '^metal2vulkan(-runtime)? *=' Cargo.toml | grep -oE 'rev = "[0-9a-f]{40}"' | head -1 | cut -d'"' -f2)
main=$(git worktree list --porcelain | sed -n '1s/^worktree //p')
m2v=${M2V_DIR:-$(dirname "$main")/metal2vulkan}
common=(--on windows --on "node=$node" --cpu 12 --priority "${PRIORITY:-4}" --kill-on-stall
  --without-submodule vendor/qemu --label "lane=${LANE:-windows-tests}")
[ -n "${MINIBASE:-}" ] && common+=(--env "MINIBASE=$MINIBASE")
if [ -n "$rev" ] && [ -d "$m2v" ]; then
  common+=(--carry "$m2v@$rev")
else
  echo "windows-tests: no metal2vulkan checkout at $m2v (M2V_DIR): the jobs fetch it themselves"
fi
job_args=()
for p in "${packages[@]}"; do job_args+=(-p "$p"); done
sum=$(printf '%s\n' "${packages[@]}" -- "$@" "MINIBASE=${MINIBASE:-}" | git hash-object --stdin | cut -c1-12)
# A run that a filter narrows needs far less memory than one of every test (above).
test_ram=26
for a in "$@"; do
  case $a in -E* | --filterset | --filterset=* | --filter-expr | --filter-expr=*) test_ram=8 ;; esac
done
key=${KEY:-windows-tests-$(git rev-parse --short=12 HEAD)-$sum}
# What the tests' job does with its workspace: the next base, or one to look into.
after=() hold=1h
if [ "${packages[*]}" = "$default_packages" ] && git merge-base --is-ancestor HEAD refs/remotes/origin/development 2>/dev/null; then
  after=(--publish) hold=24h
fi

# dispatch NAME OPTIONS... -- JOB-ARGS...: queues a job and prints its id. potluck's dispatch
# returns once the job's workspace starts, so it runs in the background while the id is read. Where
# a lane holds the machine (hold.py) or measures time there, it asks again until it is let go.
dispatch() {
  local name=$1; shift
  local opts=()
  while [ "$1" != -- ]; do opts+=("$1"); shift; done
  shift
  local id= told=
  while :; do
    scripts/internal/dispatch.sh --json "${common[@]}" --label "leg=$name" "${opts[@]}" \
      -- bash scripts/internal/windows-tests.sh "$@" > "$out/$head-$name.dispatch" 2>&1 &
    for _ in $(seq 1 120); do
      id=$(grep -oE '"job":"[^"]+"' "$out/$head-$name.dispatch" | head -1 | cut -d'"' -f4)
      [ -n "$id" ] && break
      grep -qE '"error"|^error|^dispatch: refused' "$out/$head-$name.dispatch" && break
      sleep 1
    done
    [ -z "$id" ] && grep -qE '\((land\.hold|timed=yes)\)' "$out/$head-$name.dispatch" || break
    [ -n "$told" ] || echo "windows-tests: $name waits: $(sed 's/^dispatch: refused: //' "$out/$head-$name.dispatch")" >&2
    told=yes
    sleep "${ASKS_AGAIN:-60}"
  done
  [ -n "$id" ] || { echo "windows-tests: $name was not queued:" >&2; cat "$out/$head-$name.dispatch" >&2; return 1; }
  echo "$id"
}

# wait_job ID LOG: the job's output into LOG once it ends; returns its exit code.
wait_job() {
  local rc
  while true; do
    potluck wait --max-wait 10m "$1" > "$2" 2>&1
    rc=$?
    [ "$rc" = 3 ] || return "$rc"
  done
}

build_failed() {
  echo "windows-tests: the build $build failed:" >&2
  grep -aE '^(error|warning)' -A8 "$out/$head-build.log" | head -60 >&2
  tail -5 "$out/$head-build.log" >&2
  exit 1
}

# results LOG: the lines of the tests' log that say how they went.
results() {
  grep -aE '^ +(FAIL|ABORT|SIGSEGV|SIGABRT|TIMEOUT) \[|^ +Summary|^mini-base: this|^== windows-tests' "$1" | tail -40
}

if [ -n "$ctl" ]; then
  test=$(dispatch ctl --key "$key-ctl" --ram "${TEST_RAM:-8}" --timeout 60m --hold 1h \
    --env "REIMS_CTL_TEST_QEMU_IMG=${REIMS_CTL_TEST_QEMU_IMG:-}" -- --job ctl -- "$@") || exit 1
  echo "windows-tests: tests $test at $head, key $key-ctl (log $out/$head-ctl.log)"
  wait_job "$test" "$out/$head-ctl.log"
  rc=$?
  results "$out/$head-ctl.log"
  exit "$rc"
fi

build=$(dispatch build --key "$key-build" --ram "${BUILD_RAM:-12}" --timeout 45m --hold 2h \
  -- --job build "${job_args[@]}") || exit 1
echo "windows-tests: build $build at $head, key $key-build (log $out/$head-build.log); keep this checkout clean until the tests are queued"
# The tests are queued in the build's workspace as soon as it starts, where they wait for it: a
# dispatch needs a clean tree, and the checkout may change while the build runs.
workspace=
while [ -z "$workspace" ]; do
  why=$(potluck why "$build" 2>&1)
  workspace=$(echo "$why" | grep -oE 'in workspace [A-Za-z0-9-]+' | head -1 | cut -d' ' -f3)
  [ -n "$workspace" ] && break
  if echo "$why" | grep -qE "^job $build (succeeded|failed|was cancelled|timed out)"; then
    wait_job "$build" "$out/$head-build.log" || build_failed
    workspace=$(grep -aoE '^== windows-tests build on .*, workspace [^,]+' "$out/$head-build.log" | sed 's/.*workspace //' | head -1)
    [ -n "$workspace" ] || build_failed
    break
  fi
  sleep 15
done
test=$(dispatch test --key "$key-test-$build" --workspace "$workspace" --gpu "$gpu" --ram "${TEST_RAM:-$test_ram}" \
  --timeout 20m --hold "$hold" -- --job test ${after[@]+"${after[@]}"} "${job_args[@]}" -- "$@") || exit 1
echo "windows-tests: tests $test queued in $workspace, key $key-test-$build (log $out/$head-test.log)"
if ! wait_job "$build" "$out/$head-build.log"; then
  scripts/internal/cancel.py "${LANE:-windows-tests}" "$test" > /dev/null
  build_failed
fi
wait_job "$test" "$out/$head-test.log"
rc=$?
results "$out/$head-test.log"
potluck why "$test" 2>&1 | grep -E 'peak memory'
echo "windows-tests: exit $rc; workspace $workspace held for $hold (scripts/internal/release.py $workspace ends it)"

# hold WORKSPACE DURATION WHAT: from now, longer or shorter than it was held.
hold() { potluck hold "$1" "$2" > /dev/null 2>&1 || echo "windows-tests: $3, $1, could not be held for $2" >&2; }
base=$(sed -n 's/^mini-base: seeded from \([^ ]*\) .*/\1/p' "$out/$head-build.log" | tail -1)
none=$(sed -n 's/^mini-base: \(.*\): a fresh build$/\1/p' "$out/$head-build.log" | tail -1)
if grep -q "^mini-base: published $workspace:" "$out/$head-test.log"; then
  next="the next base is this run's, $workspace"
  # release.py refuses it from now on.
  git config land.windows-base "$workspace" || echo "windows-tests: the base's name could not be kept: don't release $workspace" >&2
  [ -z "$base" ] || hold "$base" 30m "the base before"
else
  next="run this script on development's tip, with no arguments, to publish one"
  [ -z "$base" ] || hold "$base" 24h "the base"
fi
[ -z "$none" ] || echo "windows-tests: THE BUILD STARTED FROM NOTHING, as $none; $next"
exit "$rc"
