#!/usr/bin/env bash
# The workspace's tests on several Linux GPUs from one build. A job that holds no GPU builds the
# test binaries into an archive (`cargo nextest archive`), then one job per card, all at once,
# unpacks it and runs the tests on that card, compiling nothing:
#
#   scripts/internal/test-archive.sh --build-on NODE CARD[/NODE]... [-- NEXTEST-ARGS...]
#
# CARD is what `potluck dispatch --gpu` takes, best a vendor:device, and /NODE the machine it must
# be in, where several have one. NEXTEST-ARGS go to `cargo nextest run` in each card's job
# (`-E 'package(reims-vgpu-vulkan)'`, `--run-ignored only`). It runs from a clean checkout, at its
# HEAD, prints each card's result and fails where the build or a card's tests did.
#
# The archive goes from the build to the runs over network storage every Linux node mounts at the
# same path (DIR/test-archives below), in a directory of the run's own, where it stays only until
# each card's job has copied it into its workspace: the last to do so removes the directory. A job
# that never gets there leaves it, and the next build removes any older than two days. Each half
# first checks that a network share is mounted there, and stops with the node's name where none is,
# so that no archive lands on a node's own disk.
#
# A card's job runs on the GPU it holds and opens no other: it names the card to the library
# (MESA_VK_DEVICE_SELECT) and to the VA-API tests (RVG_VAAPI_NODE), offers Vulkan its vendor's
# driver alone and CUDA nothing unless it is an NVIDIA card. An NVIDIA card's tests run under
# nextest's `nvidia` profile (.config/nextest.toml). No job leaves core dumps: the death tests
# crash on purpose.
#
# Environment: PRIORITY (the jobs' potluck priority, default 3), LANE (their `lane` label, default
# test-archive), BUILD_RAM and TEST_RAM (GiB each job reserves, default 20 and 12), OUT (where the
# jobs' logs go, default target/test-archive). A card's workspace stays held for an hour, with the
# archive in it, for a run again of what failed; the script prints the command.
#
# In a job it runs as `test-archive.sh --job build DIR` or `--job run DIR CARDS [NEXTEST-ARGS...]`,
# where CARDS is how many jobs copy the archive.
set -uo pipefail

share=/lab
here=${POTLUCK_NODE:-$(uname -n)}
root=$share/test-archives
say() { echo "test-archive: $*"; }
die() { echo "test-archive: $*" >&2; exit 1; }

# need_share: ends the job unless $share is a network file system's mount on this machine. The
# directory alone is not enough: it may be there with nothing mounted. Reading it first mounts it
# where systemd does so on use.
need_share() {
  timeout 30 ls "$share/" > /dev/null 2>&1
  findmnt --noheadings --types nfs,nfs4 --mountpoint "$share" > /dev/null ||
    die "$here has no network share mounted at $share, over which the archive travels"
}

cd "$(dirname "${BASH_SOURCE[0]}")/../.." || exit 1

# ---------------------------------------------------------------------------------------------
# In a job.
if [ "${1:-}" = --job ]; then
  job=${2:?--job build or run} dir=${3:?--job $2 DIR}
  shift 3
  ulimit -c 0
  file=target/tests.tar.zst
  head=$(git rev-parse HEAD)
  mkdir -p target
  . scripts/internal/dev-env.sh
  say "$job ${head:0:12} on $here, workspace $(basename "$PWD")"
  case $job in
    build)
      need_share
      # Directories of runs that ended before every card took its copy.
      find "$root" -mindepth 1 -maxdepth 1 -type d -mmin +2880 -exec rm -r {} + 2> /dev/null
      SECONDS=0
      cargo nextest archive --workspace --archive-file "$file" || die "the build failed"
      built=$SECONDS
      mkdir -p "$dir" && cp "$file" "$dir/tests.part" && echo "$head" > "$dir/commit" &&
        mv "$dir/tests.part" "$dir/tests.tar.zst" || die "writing $dir failed"
      say "built $head in $built s, $(($(wc -c < "$file") / 1048576)) MiB, copied in $((SECONDS - built)) s"
      ;;
    run)
      cards=${1:?--job run DIR CARDS}
      shift
      SECONDS=0
      if [ ! -f "$file" ]; then # a run again in the same workspace has it
        need_share
        [ -f "$dir/tests.tar.zst" ] || die "$dir/tests.tar.zst is gone"
        [ "$(cat "$dir/commit")" = "$head" ] || die "$dir is another commit's archive"
        cp "$dir/tests.tar.zst" "$file.part" && mv "$file.part" "$file" || die "copying the archive failed"
        : > "$dir/taken.$(basename "$PWD")"
        taken=("$dir"/taken.*)
        [ ${#taken[@]} -lt "$cards" ] || rm -r "$dir"
      fi
      copied=$SECONDS

      gpu=${POTLUCK_GPUS:-}
      case $gpu in
        *,*) die "the job holds several GPUs ($gpu): it must hold the one to test" ;;
        *:*@*) ;;
        *) die "the job holds no GPU" ;;
      esac
      id=${gpu%%@*} pci=${gpu#*@}
      export MESA_VK_DEVICE_SELECT="$id!"
      node=$(readlink -f "/dev/dri/by-path/pci-$pci-render") && export RVG_VAAPI_NODE="$node"
      profile=default driver=
      case $id in
        10de:*) profile=nvidia driver=nvidia_icd ;;
        1002:*) driver=radeon_icd ;;
        8086:*) driver=intel_icd ;;
      esac
      [ -n "$driver" ] || die "no Vulkan driver known for $id"
      [ "$driver" = nvidia_icd ] || export CUDA_VISIBLE_DEVICES=-1
      VK_DRIVER_FILES=$(ls /etc/vulkan/icd.d/$driver*.json /usr/share/vulkan/icd.d/$driver*.json 2> /dev/null | head -1)
      [ -n "$VK_DRIVER_FILES" ] || die "no $driver*.json in Vulkan's driver directories"
      export VK_DRIVER_FILES

      # Unpacked in the workspace, so runs of one archive on one node share nothing.
      rm -rf target/tests && mkdir target/tests || exit 1
      say "GPU $id at $pci, profile $profile, $VK_DRIVER_FILES"
      cargo-nextest nextest run --archive-file "$file" --extract-to target/tests \
        --workspace-remap . --profile "$profile" --no-fail-fast "$@"
      rc=$?
      say "tests exit $rc, copied in $copied s, unpacked and ran in $((SECONDS - copied)) s"
      exit $rc
      ;;
    *) die "--job build or run" ;;
  esac
  exit 0
fi

# ---------------------------------------------------------------------------------------------
# Where it was started.
usage() {
  echo "usage: scripts/internal/test-archive.sh --build-on NODE CARD[/NODE]... [-- NEXTEST-ARGS...]" >&2
  exit 2
}
build_on=
cards=()
while [ $# -gt 0 ]; do
  case $1 in
    --build-on) build_on=${2:-}; shift; shift || usage ;;
    --) shift; break ;;
    -*) usage ;;
    *) cards+=("$1"); shift ;;
  esac
done
[ -n "$build_on" ] && [ ${#cards[@]} -gt 0 ] || usage

commit=$(git rev-parse HEAD) || exit 1
dir=$root/${commit:0:12}-$(date +%s)-$$
out=${OUT:-target/test-archive}
mkdir -p "$out"
common=(--json --kill-on-stall --without-submodule vendor/qemu --priority "${PRIORITY:-3}"
  --label "lane=${LANE:-test-archive}")
script=scripts/internal/test-archive.sh

# job NAME DISPATCH-ARGS...: dispatches, waits, and returns the job's exit code, its log in
# $out/NAME.log and what the dispatch said in $out/NAME.json.
job() {
  local name=$1 id
  shift
  potluck dispatch "${common[@]}" "$@" > "$out/$name.json" 2> "$out/$name.err" ||
    { cat "$out/$name.json" "$out/$name.err" >&2; return 125; }
  id=$(sed -n 's/.*"job":"\([^"]*\)".*/\1/p' "$out/$name.json" | head -1)
  [ -n "$id" ] || { cat "$out/$name.json" "$out/$name.err" >&2; return 125; }
  say "$name: job $id"
  potluck wait "$id" > "$out/$name.log" 2>&1
}

start=$(date +%s)
job build --timeout 30m --ram "${BUILD_RAM:-20}" --cpu 16 --on "node=$build_on" --on linux -- \
  bash -lc "exec $script --job build '$dir'"
rc=$?
grep '^test-archive: ' "$out/build.log"
[ $rc = 0 ] || { tail -40 "$out/build.log" >&2; die "the build's job failed ($rc), its log $out/build.log"; }

args=
[ $# = 0 ] || args=$(printf ' %q' "$@")
number=0
for card in "${cards[@]}"; do
  number=$((number + 1))
  name=$number-${card//[^A-Za-z0-9]/-}
  on=(--on linux)
  [ "${card#*/}" = "$card" ] || on+=(--on "node=${card#*/}")
  (
    job "$name" --timeout 30m --ram "${TEST_RAM:-12}" --cpu 16 --hold 1h --gpu "${card%%/*}" "${on[@]}" -- \
      bash -lc "exec $script --job run '$dir' ${#cards[@]}$args"
    echo $? > "$out/$name.rc"
  ) &
done
wait

failed=0 number=0
for card in "${cards[@]}"; do
  number=$((number + 1))
  name=$number-${card//[^A-Za-z0-9]/-}
  rc=$(cat "$out/$name.rc")
  summary=$(grep -a 'Summary \[' "$out/$name.log" 2> /dev/null | tail -1 | sed 's/^ *//')
  workspace=$(sed -n 's/^test-archive: run .*, workspace //p' "$out/$name.log" 2> /dev/null | head -1)
  if [ "$rc" = 0 ]; then
    echo "PASS $card: $summary"
  else
    failed=1
    [ -n "$summary" ] || summary="no tests ran: $(grep -a '^test-archive: ' "$out/$name.log" 2> /dev/null | tail -1)"
    echo "FAIL $card (exit $rc): $summary, log $out/$name.log"
    [ -z "$workspace" ] || echo "     again: potluck dispatch --timeout 30m --ram ${TEST_RAM:-12} --gpu ${card%%/*} --workspace $workspace --without-submodule vendor/qemu -- bash -lc \"exec $script --job run - 1 -E 'test(=NAME)'\""
  fi
  [ -z "$workspace" ] || echo "     done with it: potluck release $workspace"
done
echo "$(($(date +%s) - start)) s in all"
exit $failed
