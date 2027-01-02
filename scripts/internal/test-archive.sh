#!/usr/bin/env bash
# The workspace's tests on several Linux GPUs from one build. A job that holds no GPU builds the
# test binaries into an archive (`cargo nextest archive`), then one job per card, all at once,
# unpacks it and runs the tests on that card, compiling nothing:
#
#   scripts/internal/test-archive.sh --build-on NODE[,NODE...] CARD[/NODE][,CARD[/NODE]...]...
#     [--repeat FILTER] [--ignored VENDOR=FILTER]... [--alone CARD[/NODE][,...]] [-- NEXTEST-ARGS...]
#
# CARD is what `potluck dispatch --gpu` takes, best a vendor:device, and /NODE the machine it must
# be in, where several have one. With several joined by commas, the first to have room does the
# work: the first named is asked alone for ten seconds, then all of them. A machine that a queued
# job wants to itself is not asked where another is named. NEXTEST-ARGS go to `cargo nextest run`
# in each card's job (`-E 'package(reims-vgpu-vulkan)'`, `--run-ignored only`). The tests of nextest's
# FILTER run up to 20 times more, two minutes at most, on one card whose tests passed, an NVIDIA one where
# there is one: what fails in some runs alone passes a suite that runs once. The ignored tests of FILTER
# run after the tests on each card of VENDOR (10de), in the same job. --alone has the tests that make an rt
# device run once more in a job of their own on that card, a Radeon, with the machine to itself: one at a time,
# each from the card's lowest clock (at-rest.sh). Work beside them keeps the clock up, and some faults show only
# from rest (docs/lessons.md). While that job waits it keeps others from the machine, so it waits for none that a
# landing's check, a boot or another job of ours with a card waits for or runs on. Where every card is given with
# --alone, nor does the build go where one waits. It runs from a clean
# checkout, at its HEAD, prints each card's result and fails where the build or a card's tests did.
# A test that lacks what it needs on a card says so (`skipped: WHY`, `WHY: skipped`, `WHY; unchecked`)
# and passes: the result has how many did, and the reasons. One whose process died by a signal is
# named with it, and with the kernel's last lines on such deaths since the tests began.
#
# The archive goes from the build to the runs over network storage every Linux node mounts at the
# same path. Git's configuration names a directory for the archives alone there:
#   git config land.archives DIRECTORY
# Each run has a directory of its own in it, where the archive stays only until each card's job has
# copied it into its workspace, and found it to have the checksum the build wrote: the last to do so
# removes the directory. A job that never gets there leaves it, and the next build removes any older
# than six hours. Each half first checks that the path is on a network share, and stops with the
# node's name where it is not, so that no archive lands on a node's own disk.
#
# A card's job runs on the GPU it holds and opens no other: it names the card to the library
# (MESA_VK_DEVICE_SELECT) and to the VA-API tests (RVG_VAAPI_NODE), offers Vulkan its vendor's
# driver alone and CUDA nothing unless it is an NVIDIA card. An NVIDIA card's tests run under
# nextest's `nvidia` profile (.config/nextest.toml), and a Radeon's under a kernel whose amdgpu can lock
# the machine up without the tests that would (`radeon-userptr`). No job leaves core dumps: the death tests
# crash on purpose.
#
# Environment: PRIORITY (the jobs' potluck priority, default 3), LANE (their `lane` label, default
# test-archive), BUILD_RAM and TEST_RAM (GiB each job reserves, default 9 and 5), OUT (where the
# jobs' logs go, default target/test-archive), CARRY (CHECKOUT@COMMIT, metal2vulkan at the commit that
# Cargo.toml names, default the checkout beside the main one, where there is one). Every job gets it, the
# cards' too: a test asks cargo for the packages, and cargo asks GitHub, by its commit, for a metal2vulkan
# it does not have (dev-env.sh). A card's workspace stays held for an hour, with the archive in it,
# for a run again of what failed; the script prints the command.
#
# STREAMS=DIR, where the conformance suite keeps its streams (scripts/internal/conformance.sh), goes to the cards'
# jobs, whose ignored VA-API tests read the newest folder of them (RVG_VA_STREAMS). Without it those that need a
# stream fail and say so.
#
# In a job it runs as `test-archive.sh --job build DIR` or `--job run DIR CARD/CARDS [--repeat FILTER]
# [--ignored FILTER] [--alone] [NEXTEST-ARGS...]`,
# the job for the CARDth of CARDS, each of which copies the archive.
set -uo pipefail

here=${POTLUCK_NODE:-$(uname -n)}
say() { echo "test-archive: $*"; }
die() { echo "test-archive: $*" >&2; exit 1; }

# need_share ROOT: ends the job unless ROOT, a directory that may not be there yet, is on a network
# file system on this machine. One with nothing mounted over it is on the node's own. Reading it first
# mounts what systemd mounts on use.
need_share() {
  local at=$1
  timeout 30 ls "$at/" > /dev/null 2>&1
  until [ -d "$at" ]; do at=$(dirname "$at"); done
  case $(findmnt --noheadings --output FSTYPE --target "$at" | tail -1) in
    nfs | nfs4) ;;
    *) die "$here has no network share mounted at $1, over which the archive travels" ;;
  esac
}

# paced BYTES_PER_S: its standard input to its standard output, no faster than that.
paced() {
  python3 -Ic 'import sys, time
rate, start, n = float(sys.argv[1]), time.time(), 0
while b := sys.stdin.buffer.read(1 << 20):
    sys.stdout.buffer.write(b)
    n += len(b)
    time.sleep(max(0, start + n / rate - time.time()))' "$1"
}

# profile_of ID KERNEL: the nextest profile for the card with PCI ID under Linux KERNEL (.config/nextest.toml).
profile_of() {
  case $1 in
    10de:*) echo nvidia ;;
    1002:*)
      [ "$(printf '%s\n' 7.3.10 "$2" | sort -V | head -1)" = 7.3.10 ] && echo default || echo radeon-userptr
      ;;
    *) echo default ;;
  esac
}

# said_skipped: nextest's output, run with --success-output immediate, without what the tests that
# passed printed, and at its end how many of them said that they skipped themselves, by reason, and
# which tests a signal ended.
said_skipped() {
  awk '
    /^ +[A-Z][A-Z +0-9-]* \[/ { passed = $1 == "PASS" || $1 == "LEAK"; if (passed) print; test++; }
    /^(────| +Summary \[)/ { passed = 0 }
    /^ +(SIG[A-Z]+|ABORT) \[/ { died[$1 ": " $(NF - 1) " " $NF] }
    !passed { print; fflush() }
    passed && (/^ +skipped: / || /: skipped$/ || /[:;] unchecked/) {
      sub(/^ +(skipped: )?/, ""); sub(/: skipped$/, ""); sub(/[:;] unchecked$/, "")
      reasons[$0]++
      if (last != test) { tests++; last = test }
    }
    END {
      if (tests) printf "test-archive: %d of the tests that passed skipped themselves\n", tests
      for (why in reasons) printf "test-archive: skipped by %d: %s\n", reasons[why], why
      for (test in died) print "test-archive: died by " test
    }'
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
      root=$(dirname "$dir")
      need_share "$root"
      # Directories of runs that ended before every card took its copy.
      find "$root" -mindepth 1 -maxdepth 1 -type d -mmin +360 -exec rm -r {} + 2> /dev/null
      SECONDS=0
      cargo nextest archive --workspace --archive-file "$file" || die "the build failed"
      built=$SECONDS
      mkdir -p "$dir" && cp "$file" "$dir/tests.part" && echo "$head" > "$dir/commit" &&
        sha256sum < "$file" > "$dir/sha256" && mv "$dir/tests.part" "$dir/tests.tar.zst" || die "writing $dir failed"
      say "built $head in $built s, $(($(wc -c < "$file") / 1048576)) MiB, copied in $((SECONDS - built)) s"
      ;;
    run)
      card=${1:?--job run DIR CARD/CARDS} repeat= ignored= alone=
      shift
      [ "${1:-}" != --repeat ] || { repeat=${2:?--repeat FILTER}; shift 2; }
      [ "${1:-}" != --ignored ] || { ignored=${2:?--ignored FILTER}; shift 2; }
      [ "${1:-}" != --alone ] || { alone=1; shift; }
      SECONDS=0
      if [ ! -f "$file" ]; then # a run again in the same workspace has it
        need_share "$(dirname "$dir")"
        [ -f "$dir/tests.tar.zst" ] || die "$dir/tests.tar.zst is gone"
        [ "$(cat "$dir/commit")" = "$head" ] || die "$dir is another commit's archive"
        cp "$dir/tests.tar.zst" "$file.part" || die "copying the archive failed"
        [ "$(sha256sum < "$file.part")" = "$(cat "$dir/sha256")" ] || die "the archive in $dir is not as it was written"
        mv "$file.part" "$file" || die "copying the archive failed"
        : > "$dir/taken.${card%/*}"
        taken=("$dir"/taken.*)
        [ ${#taken[@]} -lt "${card#*/}" ] || rm -r "$dir"
      fi
      copied=$SECONDS

      gpu=${JOB_GPU:-${POTLUCK_GPUS:-}} # dispatch.sh names the card asked for; an exclusive job holds them all
      case $gpu in
        *,*) die "the job holds several GPUs ($gpu): it must hold the one to test" ;;
        *:*@*) ;;
        *) die "the job holds no GPU" ;;
      esac
      id=${gpu%%@*} pci=${gpu#*@}
      export MESA_VK_DEVICE_SELECT="$id!"
      node=$(readlink -f "/dev/dri/by-path/pci-$pci-render") && export RVG_VAAPI_NODE="$node"
      profile=$(profile_of "$id" "$(uname -r)") driver=
      case $id in
        10de:*) driver=nvidia_icd ;;
        1002:*) driver=radeon_icd ;;
        8086:*) driver=intel_icd ;;
      esac
      [ -n "$driver" ] || die "no Vulkan driver known for $id"
      [ "$driver" = nvidia_icd ] || export CUDA_VISIBLE_DEVICES=-1
      VK_DRIVER_FILES=$(ls /etc/vulkan/icd.d/$driver*.json /usr/share/vulkan/icd.d/$driver*.json 2> /dev/null | head -1)
      [ -n "$VK_DRIVER_FILES" ] || die "no $driver*.json in Vulkan's driver directories"
      export VK_DRIVER_FILES

      if [ -n "${STREAMS:-}" ]; then
        streams=$(find "$STREAMS" -mindepth 1 -maxdepth 1 -type d -printf '%T@ %p\n' | sort -rn | cut -d' ' -f2- |
          grep -E '/[0-9a-f]{12}$' | head -1) # not one still being written, which has a suffix
        [ -z "$streams" ] || export RVG_VA_STREAMS="$streams/h264-check:$streams/hevc-check"
      fi

      # Unpacked in the workspace, so runs of one archive on one node share nothing, and no faster
      # than 50 MB/s: it is 1.8 GB, most nodes' disks are volumes of one storage server, and a faster
      # write of that size has all of them wait for up to a minute.
      rm -rf target/tests && mkdir target/tests || exit 1
      say "GPU $id at $pci, profile $profile, $VK_DRIVER_FILES"
      zstd -dc "$file" | paced 50e6 | tar -x -C target/tests || die "unpacking the archive failed"
      unpacked=$((SECONDS - copied)) began=$(date +%s)
      archived=(--cargo-metadata target/tests/target/nextest/cargo-metadata.json
        --binaries-metadata target/tests/target/nextest/binaries-metadata.json
        --target-dir-remap target/tests/target --workspace-remap . --profile "$profile")
      tests=(cargo-nextest nextest run "${archived[@]}" --no-fail-fast)
      if [ "$profile" = radeon-userptr ]; then # said first, for a machine that hangs all the same
        left=$(cargo-nextest nextest list "${archived[@]}" --run-ignored all --ignore-default-filter \
          -E 'not default()' --message-format oneline | sed 's/.*[ :]//' | paste -sd , - | sed 's/,/, /g')
        [ -n "$left" ] || die "nextest's $profile profile names no test to leave out"
        say "not run here, as they import memory by its pointer and this kernel is $(uname -r): $left"
      fi
      if [ -n "$alone" ]; then
        export AT_REST_CLOCK=/sys/bus/pci/devices/$pci/pp_dpm_sclk AT_REST_LOG=$PWD/target/at-rest.log
        grep -qE '^[0S]: ' "$AT_REST_CLOCK" || die "no clock of $id's to read at $AT_REST_CLOCK"
        : > "$AT_REST_LOG"
        # Those that the ci profile leaves out, as in GitHub's job on lavapipe.
        devices=$(python3 -Ic 'import tomllib
rule = tomllib.load(open(".config/nextest.toml", "rb"))["profile"]["ci"]["default-filter"].strip()
assert rule.startswith("not (") and rule.endswith(")"), rule
print(" ".join(rule.removeprefix("not").split()))') || die "no tests named in the ci profile's filter"
        say "one at a time, from the card's lowest clock"
        set -- --test-threads 1 -E "$devices" "$@"
        export CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_RUNNER=$PWD/scripts/internal/at-rest.sh
      fi
      "${tests[@]}" --success-output immediate "$@" 2>&1 | said_skipped
      rc=${PIPESTATUS[0]}
      if [ -n "$alone" ]; then
        rested=$(grep -c rest "$AT_REST_LOG") up=$(grep -c up "$AT_REST_LOG")
        say "$rested tests began from the lowest clock, $up did not"
        [ $((up * 20)) -le "$rested" ] && [ "$rested" -gt 0 ] || { say "too few to say anything: the card was not at rest"; rc=1; }
      fi
      if [ -n "$ignored" ]; then # whatever the others gave: a red of each is worth knowing at once
        say "the ignored tests: $ignored"
        "${tests[@]}" --success-output immediate --run-ignored only -E "$ignored" 2>&1 | said_skipped
        was=${PIPESTATUS[0]}
        [ $rc != 0 ] || rc=$was
      fi
      if [ $rc = 0 ] && [ -n "$repeat" ]; then
        # Not nextest's --stress-count, whose exit code is the last round's (docs/lessons.md).
        # No round starts that would end past two minutes, by the time the last one took.
        again=$SECONDS round=0 started=$SECONDS
        while [ $round -lt 20 ] && [ $((2 * SECONDS - started - again)) -le 120 ]; do
          round=$((round + 1)) started=$SECONDS
          "${tests[@]}" --no-tests pass --status-level fail --final-status-level fail -E "$repeat" > target/repeat.log 2>&1 && continue
          rc=1
          said_skipped < target/repeat.log
          break
        done
        say "repeated $round times in $((SECONDS - again)) s, $([ $rc = 0 ] && echo each green || echo the last red): $repeat"
      fi
      [ $rc = 0 ] || journalctl -k -o cat --since "@$began" 2> /dev/null |
        grep -aE 'segfault at|general protection|traps: |Out of memory: Killed' | tail -5 | sed 's/^/test-archive: kernel: /'
      say "tests exit $rc, copied in $copied s, unpacked in $unpacked s, ran in $((SECONDS - copied - unpacked)) s"
      exit $rc
      ;;
    *) die "--job build or run" ;;
  esac
  exit 0
fi

# ---------------------------------------------------------------------------------------------
# Where it was started.
usage() {
  echo "usage: scripts/internal/test-archive.sh --build-on NODE[,NODE...] CARD[/NODE][,CARD[/NODE]...]... [--repeat FILTER] [--ignored VENDOR=FILTER]... [--alone CARD[/NODE][,...]] [-- NEXTEST-ARGS...]" >&2
  exit 2
}
build_on= repeat=
cards=() ignored=() alone=() whole=() comes_last=
while [ $# -gt 0 ]; do
  case $1 in
    --build-on) build_on=${2:-}; shift; shift || usage ;;
    --repeat) repeat=${2:-}; shift; shift || usage ;;
    --ignored) case ${2:-} in ?*=?*) ignored+=("$2") ;; *) usage ;; esac; shift 2 ;;
    --alone) [ -n "${2:-}" ] || usage; alone[${#cards[@]}]=1; cards+=("$2"); shift 2 ;;
    --) shift; break ;;
    -*) usage ;;
    *) cards+=("$1"); shift ;;
  esac
done
[ -n "$build_on" ] && [ ${#cards[@]} -gt 0 ] || usage

root=$(git config land.archives) || die "git's configuration names no land.archives, the directory on network storage for the archives"
commit=$(git rev-parse HEAD) || exit 1
if [ -z "${CARRY:-}" ]; then
  beside=$(dirname "$(git rev-parse --path-format=absolute --git-common-dir)")/../metal2vulkan
  rev=$(sed -n 's/^metal2vulkan = .*rev = "\([0-9a-f]*\)".*/\1/p' Cargo.toml)
  if [ -d "$beside" ]; then
    git -C "$beside" cat-file -e "$rev^{commit}" 2> /dev/null ||
      die "the metal2vulkan checkout beside this one has no $rev, which the jobs are to take along: fetch it there"
    CARRY=$(cd "$beside" && pwd)@$rev
  fi
fi
dir=$root/${commit:0:12}-$(date +%s)-$$
out=${OUT:-target/test-archive}
mkdir -p "$out"
common=(--json --kill-on-stall --without-submodule vendor/qemu --priority "${PRIORITY:-3}"
  --label "lane=${LANE:-test-archive}" --label vm=no)
script=scripts/internal/test-archive.sh

# send NAME PLACE DISPATCH-ARGS...: dispatches a job to PLACE (NODE, CARD/NODE or CARD), and leaves its
# id in $id and what the dispatch said in $out/NAME.json. 64 where a lane holds the machine (hold.py) or measures time there,
# and for a job that comes last, where another of ours waits or runs (ours).
send() {
  local name=$1 place=$2 on=(--on linux)
  shift 2
  ours "$place" > "$out/$name.err"
  [ ! -s "$out/$name.err" ] || return 64
  case $place in *:*) on+=(--gpu "${place%%/*}") ;; esac
  case $place in
    */*) on+=(--on "node=${place#*/}") ;;
    *:*) ;;
    *) on+=(--on "node=$place") ;;
  esac
  scripts/internal/dispatch.sh "${common[@]}" "${on[@]}" "$@" > "$out/$name.json" 2> "$out/$name.err" ||
    { ! grep -qE '\((land\.hold|timed=yes)\)' "$out/$name.err" || return 64; cat "$out/$name.json" "$out/$name.err" >&2; return 125; }
  id=$(sed -n 's/.*"job":"\([^"]*\)".*/\1/p' "$out/$name.json" | head -1)
  [ -n "$id" ] || { cat "$out/$name.json" "$out/$name.err" >&2; return 125; }
  say "$name: job $id"
}

# unclaimed PLACE[,PLACE...]: how many of the places are on no machine that a queued job wants to
# itself, or all where each is on one, and then all of them, those first.
unclaimed() {
  potluck status --json 2> /dev/null | python3 -I -c '
import json, sys
places = sys.argv[1].split(",")
try:
    queued = json.load(sys.stdin)["queued"]
    wanted = {j["spec"]["on"].get("node") for j in queued
              if j["spec"]["request"]["exclusive"] or j["spec"].get("hold_line")}
except (ValueError, KeyError):
    wanted = set()
places.sort(key=lambda p: p.rpartition("/")[2] in wanted)
own = sum(p.rpartition("/")[2] not in wanted for p in places)
print(own or len(places), ",".join(places))' "$1"
}

# job NAME PLACE[,PLACE...] DISPATCH-ARGS...: has the first of the places with room do the job, waits,
# and returns its exit code, its log in $out/NAME.log and the place in $out/NAME.place. It is sent to
# the first place, after 10 s to the others on machines that no job waits to have to itself, and after
# a minute to every one: a job there keeps the one that waits from starting, but the machines left to
# this one were full for that minute. A copy cancelled while it waited leaves the others waiting. A machine that a
# lane holds is left to it, also by a copy that waits there already, and is asked again every two minutes while the
# others wait. Where each is held, the job waits for the first to be let go. Where the job gave way to the machine's owner (yield-job.sh), the places left have it.
job() {
  local name=$1 places at=0 n id state ids=() began own to waiting back= left= looked
  read -r own places <<< "$(unclaimed "$2")"
  IFS=, read -ra places <<< "$places"
  shift 2
  while :; do
    for at in "${!places[@]}"; do
      send "$name" "${places[at]}" "$@"
      state=$?
      [ $state = 64 ] || break 2
    done
    [ -n "$back" ] || say "$name: waits: $(sed 's/^dispatch: refused: //' "$out/$name.err")"
    back=told
    sleep "${ASKS_AGAIN:-60}"
  done
  [ $state = 0 ] || return $state
  to=${places[at]}
  places[at]=${places[0]} places[0]=$to
  at=0 back= began=$SECONDS looked=$SECONDS
  ids=("$id")
  while :; do
    to=1
    [ $((SECONDS - began)) -lt 10 ] || to=$own
    [ $((SECONDS - began)) -lt 60 ] && [ -z "$back" ] || to=${#places[@]}
    for ((n = ${#ids[@]}; n < to; n++)); do
      send "$name-or-$n" "${places[n]}" "$@" || { [ $? != 64 ] || back=yes left="$left $n"; id=; }
      ids+=("$id")
    done
    if [ -n "$left" ] && [ $((SECONDS - looked)) -ge "${LOOKS_AGAIN:-120}" ]; then
      looked=$SECONDS state=$left left=
      for n in $state; do
        send "$name-or-$n" "${places[n]}" "$@" || { [ $? != 64 ] || left="$left $n"; id=; }
        ids[n]=$id
      done
    fi
    waiting=$((${#places[@]} - ${#ids[@]}))
    for n in "${!ids[@]}"; do
      [ -n "${ids[n]}" ] || continue
      state=$(potluck why "${ids[n]}" 2> /dev/null | sed -n "s/^job ${ids[n]} //p" | head -1)
      case $state in
        "" | *queued*)
          if state=$(held "${places[n]}") && [ -n "$state" ]; then
            say "$name: job ${ids[n]} is taken back: $state"
            scripts/internal/cancel.py "${LANE:-test-archive}" "${ids[n]}" > /dev/null
            ids[n]= back=yes left="$left $n"
          else
            waiting=$((waiting + 1))
          fi
          ;;
        *cancelled*) say "$name: job ${ids[n]} was cancelled before it began"; ids[n]= ;;
        *) at=$n; break 2 ;;
      esac
    done
    if [ $waiting = 0 ]; then
      [ -n "$back" ] || { say "$name: every copy was cancelled"; return 130; }
      job "$name" "$(IFS=,; echo "${places[*]}")" "$@"
      return
    fi
    sleep $((SECONDS - began < 60 ? 3 : 15)) # a job may wait an hour, and each look starts three programs a copy
  done
  for n in "${!ids[@]}"; do
    [ "$n" = "$at" ] || [ -z "${ids[n]}" ] || scripts/internal/cancel.py "${LANE:-test-archive}" "${ids[n]}" > /dev/null
  done
  echo "${places[at]}" > "$out/$name.place"
  [ ${#ids[@]} = 1 ] || say "$name: ${places[at]} has room"
  potluck wait "${ids[at]}" > "$out/$name.log" 2>&1
  state=$?
  if [ $state = 75 ] && [ -n "$(gave_way "$name")" ] && [ ${#places[@]} -gt 1 ]; then
    say "$name: ${places[at]}: $(gave_way "$name"), so it goes elsewhere"
    unset "places[at]"
    job "$name" "$(IFS=,; echo "${places[*]}")" "$@"
    return
  fi
  return $state
}

# held PLACE: who else than this run's lane holds its machine, or the job of ours that this one gives way to there.
held() {
  ! git config land.hold > /dev/null || scripts/internal/hold.py --against "${1##*/}" "${LANE:-test-archive}"
  ours "$1"
}

# ours PLACE: a landing's check or a job of ours with a card that waits for the machine of a job that comes last
# (comes_last=waiting), or runs on it too (comes_last=there). dispatch.sh gives each job of ours the label sent-by.
ours() {
  [ -z "$comes_last" ] || potluck status --json 2> /dev/null | python3 -I -c '
import json, sys
place, own, last = sys.argv[1:]
try:
    status = json.load(sys.stdin)
except ValueError:
    sys.exit()
for job in status["queued"] + (status["running"] if last == "there" else []):
    labels, card = job["spec"].get("labels") or {}, (job["spec"].get("request") or {}).get("gpus")
    lane = labels.get("lane", "")
    if (lane.startswith("land-") or card and "sent-by" in labels) and lane != own and place in (
            job.get("node"), (job["spec"].get("on") or {}).get("node")):
        sys.exit(print("its machine is left to", lane or "a job of no lane", job["id"]))' "${1##*/}" "${LANE:-test-archive}" "$comes_last"
}

# gave_way NAME: why the job NAME was not run to its end where it gave way to the machine's owner.
gave_way() { sed -n 's/^yield-job: \(NOT RUN: .*\)$/\1/p' "$out/$1.log" 2> /dev/null | tail -1; }

start=$(date +%s)
[ "${#alone[@]}" != "${#cards[@]}" ] || comes_last=waiting
job build "$build_on" --timeout 30m --ram "${BUILD_RAM:-9}" --cpu 16 ${CARRY:+--carry "$CARRY"} -- \
  bash -lc "exec $script --job build '$dir'"
rc=$?
grep '^test-archive: ' "$out/build.log"
[ $rc = 0 ] || { tail -40 "$out/build.log" >&2; die "the build's job failed ($rc), its log $out/build.log"; }

args=
[ $# = 0 ] || args=$(printf ' %q' "$@")
# The card that repeats some.
repeats=1
for number in "${!cards[@]}"; do
  [ -z "${alone[number]:-}" ] || continue
  case ${cards[number]} in 10de:*) repeats=$((number + 1)); break ;; esac
done
number=0
for card in "${cards[@]}"; do
  number=$((number + 1))
  name=$number-${card//[^A-Za-z0-9]/-}
  if [ -n "${alone[number - 1]:-}" ]; then
    more=" --alone" whole=(--exclusive) comes_last=there
  else
    more= whole=() comes_last=
    [ -z "$repeat" ] || [ $number != $repeats ] || more=$(printf ' %q' --repeat "$repeat")
    for tests in ${ignored[@]+"${ignored[@]}"}; do
      case $card in "${tests%%=*}":*) more+=$(printf ' %q' --ignored "${tests#*=}") ;; esac
    done
    more+=$args
  fi
  (
    job "$name" "$card" ${whole[@]+"${whole[@]}"} --timeout 30m --ram "${TEST_RAM:-5}" --cpu 16 --hold 1h ${CARRY:+--carry "$CARRY"} \
      ${STREAMS:+--env "STREAMS=$STREAMS"} -- \
      bash -lc "exec $script --job run '$dir' $number/${#cards[@]}$more"
    echo $? > "$out/$name.rc"
  ) &
done
wait

failed=0 number=0
for card in "${cards[@]}"; do
  number=$((number + 1))
  name=$number-${card//[^A-Za-z0-9]/-}
  rc=$(cat "$out/$name.rc")
  card=$(cat "$out/$name.place" 2> /dev/null || echo "$card")
  summary=$(grep -a 'Summary \[' "$out/$name.log" 2> /dev/null | sed 's/^ *//' | paste -sd ';' - | sed 's/;/; ignored ones: /')
  workspace=$(sed -n 's/^test-archive: run .*, workspace //p' "$out/$name.log" 2> /dev/null | head -1)
  skipped=$(sed -n 's/^test-archive: \([0-9]*\) of the tests that passed skipped themselves$/\1/p' "$out/$name.log" 2> /dev/null | paste -sd + -)
  [ -z "$skipped" ] || summary="$summary, of them $skipped skipped themselves"
  if [ "$rc" = 0 ]; then
    echo "PASS $card${alone[number - 1]:+, one at a time}: $summary"
  elif [ "$rc" = 75 ] && [ -n "$(gave_way "$name")" ]; then
    failed=1
    echo "NO ANSWER $card: $(gave_way "$name")"
  else
    failed=1
    [ -n "$summary" ] || summary="no tests ran: $(grep -a '^test-archive: ' "$out/$name.log" 2> /dev/null | tail -1)"
    echo "FAIL $card (exit $rc)${alone[number - 1]:+, one at a time}: $summary, log $out/$name.log"
    [ -z "$workspace" ] || echo "     again: scripts/internal/dispatch.sh --timeout 30m --ram ${TEST_RAM:-5} --gpu ${card%%/*} --workspace $workspace --without-submodule vendor/qemu -- bash -lc \"exec $script --job run - 1/1 -E 'test(=NAME)'\""
  fi
  sed -nE 's/^test-archive: ((skipped by|not run here|died by|repeated|kernel:).*)$/     \1/p' "$out/$name.log" 2> /dev/null
  [ -z "$workspace" ] || echo "     done with it: potluck release $workspace"
done
echo "$(($(date +%s) - start)) s in all"
exit $failed
