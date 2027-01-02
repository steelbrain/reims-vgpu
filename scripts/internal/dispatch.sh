#!/usr/bin/env bash
# `potluck dispatch`, where the job names its machine and that machine takes our jobs:
#
#   scripts/internal/dispatch.sh DISPATCH-ARGS... -- COMMAND...
#
# Some machines of a cluster take no job of ours: they do another person's work. git's configuration of
# the checkout that this script lies in names them, one value each, and the word `none` where there is none:
#
#   git config --add land.never NAME
#
# So it is for each land.* below: a call from another repository, which sends that one's jobs, goes by the
# same settings, whatever a copy of them says there.
#
# Potluck gives a job that asks for `linux`, or for a GPU alone, to any machine that has it. So a job
# is sent only with `--on node=NAME`, or into a workspace of a named machine; `macos` and `windows` do
# without a name where the cluster has one machine of it. It exits with 64, and sends nothing, where the
# machine is one of land.never's, where none is named, and where there is no land.never.
#
# A program that lists the Vulkan drivers opens every card of the machine, one that another job holds
# or that no job may touch among them. So a job that asks for no card (--gpu, --exclusive) is given no
# driver: VK_DRIVER_FILES and VK_ICD_FILENAMES name a file that is not there, and CUDA sees no card. A
# test that needs a card then fails at once. A job that runs on a software renderer names its driver
# (--env VK_DRIVER_FILES=PATH, or in its own command), which stands.
#
# A card that no job of ours may touch, on a machine that takes our jobs, is one value each, the
# machine and the card's PCI vendor:
#
#   git config --add land.never-gpu "NAME VENDOR"
#
# There --gpu is refused where it can mean a card of that vendor, and the command of a job with another
# card is run by without-card.sh beside this, whose text goes along: no process of the job can open the
# barred card, and it is shown the drivers of the other cards alone. A job that asks for a card elsewhere
# sees what a user's programs see.
#
# The card that a job's --gpu names goes to it in JOB_GPU, as VENDOR:DEVICE@ADDRESS (several with commas
# between), and that is what a script takes its card from. Not POTLUCK_GPUS: an --exclusive job holds the
# whole machine, so potluck lists every card there, and the first need not be the one asked for. So
# --exclusive is refused on a machine with several cards our jobs may use where --gpu names none of them, or
# can mean more than one. A job without --exclusive whose --gpu can mean several gets no JOB_GPU: it holds
# one, which only potluck's own variable can say.
#
# On a Windows machine the command of a job with a card is run by windows-gpu-job.sh beside this, whose text
# goes along: once the GPU hung, the job ends and fails with 70.
#
# A machine that a person works at takes one job of ours at a time. git's configuration names it, one
# value each:
#
#   git config --add land.onejob NAME
#
# A job for it that reserves 1 GiB or more, or names no --ram, is refused with 64 while another such job
# of ours runs or waits there. Ours are this checkout's own, and what this script sent from any repository:
# it gives each job the label sent-by, whose value stands for this checkout. Another project's do not count.
# Not refused: a call that joins the job of its own --key, and a job in the workspace of the one there,
# behind which it waits.
# Two calls at once look and send one after the other: the second is refused as if the first's job were there.
#
# A machine that runs hot under several builds takes a number of our jobs without a card at a time, and those
# with one (--gpu, --exclusive) as they come. One value each, the machine and the number:
#
#   git config --add land.atmost "NAME N"
#
# What land.onejob counts and lets through holds here too, but for the jobs with a card: they are neither
# counted nor refused. With 0 the machine takes jobs with a card alone, and refuses any other, a small one or
# one in a workspace there among them: a job that makes ready for a card's run holds the card as well.
#
# Potluck's --cpu is a weight: a job takes every CPU that is idle. On a Linux machine that a full load
# overheats, a job of ours runs on some of its CPUs alone, and whatever it starts sees no others. One value
# each, the machine and the number:
#
#   git config --add land.cpus "NAME N"
#
# A job with a card has the first N, and one without the N after them.
#
# A machine on which no job of ours may start a VM, unless its owner has said so himself, is one value each:
#
#   git config --add land.no-vm NAME
#
# A job for it is refused but with the label vm=no, by which whoever sends it says that it starts none. Where its
# owner allows one, he has the setting taken out for it. The job finds the machine's name in LAND_NO_VM, and what
# boots a guest starts nothing where that is set (firmware/ambrosia/check-boot.sh), so that a wrong label starts none
# either.
#
# A machine that a lane measures on is held for it, for 3 hours at most:
#
#   scripts/internal/hold.py NAME LANE 90m
#
# Until then every job for that machine is refused, a small one or one in a workspace there among them, but those
# whose label lane= names the lane. hold.py keeps that in git's configuration, as land.hold.
#
# No job starts beside one that measures time, or before one that waits for its machine: a job is refused where one
# with the label timed=yes, of another lane by its label lane= and of any project, runs, or waits with the same or
# a higher priority. It is refused too where potluck's status can't be read. Not refused: a call that joins the job
# of its own --key, as it sends none. Where both lanes agreed that a job may run beside the timed one,
#
#   --beside JOB
#
# names that one job, and only it is passed over; the job sent has it as its label beside=.
#
# A machine whose owner runs VMs there, which our jobs are not to slow or heat, is one value each, the machine
# and the Celsius that its CPU's package may have:
#
#   git config --add land.yield "NAME DEGREES"
#
# The command of a job of ours there is run by yield-job.sh beside this, whose text goes along: it runs
# nothing while such a VM runs, and ends the job once one starts or the CPU stays hotter, with 75, not run.
set -uo pipefail

refuse() { echo "dispatch: refused: $*" >&2; exit 64; }

here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd) || refuse "the directory of this script cannot be read"
# own ARGS: git in the checkout that this script lies in. A hook of git's that calls it has GIT_DIR set to the
# caller's. settings NAME: that checkout's values of NAME.
own() { env -u GIT_DIR -u GIT_WORK_TREE -u GIT_COMMON_DIR git -C "$here" "$@"; }
settings() { own config --get-all "$1"; }

never=$(settings land.never) || refuse "git's configuration of $here names no land.never (or none): the machines that take no job of ours"
nodes=() gpus=() system='' exclusive='' drivers='' ram='' key='' workspace='' lane='' vm='' priority=3 beside=''
options=()
while [ $# -gt 0 ]; do
  value=
  case $1 in
    --) break ;;
    --on=* | --workspace=* | --gpu=* | --env=* | --ram=* | --key=* | --label=* | --priority=* | --beside=*) value=${1#*=} ;;
    --on | --workspace | --gpu | --env | --ram | --key | --label | --priority | --beside) value=${2:-} ;;
  esac
  case $1 in
    --beside | --beside=*)
      [ -z "$beside" ] && [[ $value =~ ^[A-Za-z0-9_-]+-[0-9]+$ ]] || refuse "--beside names one job, by its id: '$value'"
      beside=$value
      [ "$1" != --beside ] || shift
      shift
      continue
      ;;
  esac
  case $1 in
    --on | --on=*)
      case $value in
        node=*) nodes+=("${value#node=}") ;;
        macos | macos=* | os=macos) system=macos ;;
        windows | windows=* | os=windows) system=windows ;;
      esac
      ;;
    # A workspace is NODE-wNUMBER.
    --workspace | --workspace=*)
      [ -n "$value" ] && nodes+=("${value%-w*}")
      workspace=$value
      ;;
    --gpu | --gpu=*) gpus+=("$value") ;;
    --exclusive) exclusive=yes ;;
    --ram | --ram=*) ram=$value ;;
    --key | --key=*) key=$value ;;
    --priority | --priority=*) priority=$value ;;
    --label | --label=*) case $value in lane=*) lane=${value#lane=} ;; vm=*) vm=${value#vm=} ;; esac ;;
    --env | --env=*) case $value in VK_DRIVER_FILES=*) drivers=own ;; esac ;;
  esac
  options+=("$1")
  case $1 in
    --on | --workspace | --gpu | --env | --ram | --key | --label | --priority)
      [ $# -gt 1 ] && shift && options+=("$1")
      ;;
  esac
  shift
done

if [ ${#nodes[@]} -eq 0 ] && [ -n "$system" ]; then
  # The one machine of that system.
  found=$(potluck nodes --json | python3 -I -c '
import json, sys
said = json.load(sys.stdin)
said = said.get("nodes", said) if isinstance(said, dict) else said
for node in said:
    facts = node.get("facts", node)
    if facts["os"] == sys.argv[1]:
        print(facts["node"])' "$system") || refuse "potluck did not say which machines run $system"
  [ "$(wc -l <<< "$found")" -eq 1 ] && [ -n "$found" ] || refuse "several machines run $system, or none: name one with --on node=NAME"
  nodes=("$found")
fi
[ ${#nodes[@]} -gt 0 ] || refuse "the job names no machine (--on node=NAME), and potluck would choose any"
for node in "${nodes[@]}"; do
  if grep -qixF -- "$node" <<< "$never"; then
    refuse "$node takes no job of ours (land.never)"
  fi
done
for node in "${nodes[@]}"; do
  grep -qixF -- "$node" <<< "$(settings land.no-vm)" || continue
  [ "$vm" = no ] || refuse "no job of ours starts a VM on $node without its owner's own word (land.no-vm). One that" \
    "starts none says so with --label vm=no; send a VM to another machine"
  options+=(--env "LAND_NO_VM=$node")
done
if settings land.hold > /dev/null; then
  for node in "${nodes[@]}"; do
    said=$("$here/hold.py" --against "$node" "$lane") || refuse "land.hold does not say who holds $node"
    [ -z "$said" ] || refuse "$said (land.hold). Send yours to another machine, or again then"
  done
fi

[[ $priority =~ ^[1-5]$ ]] || refuse "--priority is 1 to 5: '$priority'"
for node in "${nodes[@]}"; do
  said=$("$here/hold.py" --timed "$node" "$lane" "$priority" "$key" "$beside" 2> /dev/null) ||
    refuse "potluck's status can't be read, so a job that measures time may be on $node"
  [ -z "$said" ] || refuse "$said (timed=yes). Send yours to another machine, or again once it ended"
done
[ -z "$beside" ] || options+=(--label "beside=$beside")

# there NODE ONE MOST: "small" where this job is, why NODE does not take it now, or nothing. ONE says that
# land.onejob names NODE, MOST is its number in land.atmost, and either may be empty.
there() {
  potluck status --json | python3 -I -c '
import json, re, sys
node, one, most, source, label, ram, key, workspace, card = sys.argv[1:]
said = json.load(sys.stdin)
asked = re.fullmatch(r"([0-9.]+) *(?:(g)|(m))?(?:i?b)?", ram.lower())
if asked and float(asked[1]) / (1024 if asked[3] else 1) < 1:
    print("small")
    sys.exit()
systems = {n["facts"]["os"] for n in said["nodes"] if n["facts"]["node"].lower() == node.lower()}
ours, cardless = [], []
for state, does in ("running", "runs"), ("queued", "waits"):
    for job in said[state]:
        spec = job["spec"]
        at = job.get("node") or spec["on"].get("node") or (spec.get("workspace") or "").rpartition("-w")[0]
        if not (at.lower() == node.lower() or not at and systems & set(spec["on"])):
            continue
        if spec["repo"].get("source") != source and spec["labels"].get("sent-by") != label:
            continue
        if spec["request"]["ram_mib"] < 1024:
            continue
        if key and spec.get("key") == key or workspace and workspace in (spec.get("workspace"), job.get("workspace")):
            continue
        labels = " ".join(f"{k}={v}" for k, v in spec["labels"].items() if k != "sent-by")
        ours.append(job["id"] + f" ({labels}) {does}")
        if not (spec["request"].get("gpus") or spec["request"].get("exclusive")):
            cardless.append(ours[-1])
if one and ours:
    print(f"one job of ours at a time (land.onejob), and {ours[0]} there")
elif most and not card and len(cardless) >= int(most):
    print(f"{most} of our jobs without a card at a time (land.atmost), and", ", ".join(cardless), "there")
' "$1" "$2" "$3" "$common" "$sent_by" "$ram" "$key" "$workspace" "${gpus[*]-}$exclusive"
}

# The machines that take one job of ours at a time, or a number of those without a card.
common=$(own rev-parse --path-format=absolute --git-common-dir)
sent_by=$(own hash-object --stdin <<< "$common" | cut -c1-12)
[ -n "$common" ] && [ -n "$sent_by" ] || refuse "$here is in no checkout"
options+=(--label "sent-by=$sent_by")
for node in "${nodes[@]}"; do
  one=$(settings land.onejob | grep -ixF -- "$node")
  most=$(settings land.atmost | while read -r name number; do
    [ "$(tr '[:upper:]' '[:lower:]' <<< "$name")" != "$(tr '[:upper:]' '[:lower:]' <<< "$node")" ] || echo "${number:-none}"
  done | tail -1)
  [[ $most =~ ^(0|[1-9][0-9]*)?$ ]] || refuse "land.atmost gives $node no number of jobs: $most"
  [ -z "${gpus[*]-}$exclusive" ] || most=
  [ "$most" != 0 ] || refuse "$node takes no job of ours without a card (land.atmost). Send yours to another" \
    "machine, or, where it makes ready for a run on a card there, have it hold that card (--gpu)"
  [ -n "$one$most" ] || continue
  said=$(there "$node" "$one" "$most") || refuse "potluck did not say which jobs $node has"
  if [ -z "$said" ]; then
    # Held until potluck has the job: exec hands the open file on, and its lock ends with the last to have it.
    exec 9> "$common/onejob-$(tr '[:upper:]' '[:lower:]' <<< "$node").lock"
    if python3 -I -c '
import fcntl, sys, time
for _ in range(100):
    try:
        sys.exit(fcntl.flock(9, fcntl.LOCK_EX | fcntl.LOCK_NB))
    except BlockingIOError:
        time.sleep(0.1)
sys.exit(1)'; then
      said=$(there "$node" "$one" "$most") || refuse "potluck did not say which jobs $node has"
    elif [ -n "$one" ]; then
      said="one job of ours at a time (land.onejob), and another call is sending one there"
    else
      said="$most of our jobs without a card at a time (land.atmost), and another call is sending one there"
    fi
  fi
  case $said in
    "" | small) ;;
    *land.onejob*)
      refuse "$node takes $said. Send yours again once that ended (potluck wait, with its id), or send it to a" \
        "Linux machine: mac-lints.sh lints for a Mac there"
      ;;
    *) refuse "$node takes $said. Send yours to another machine, or again once one of them ended" ;;
  esac
done

number=$(settings land.cpus | while read -r name number; do
  [ "$(tr '[:upper:]' '[:lower:]' <<< "$name")" != "$(tr '[:upper:]' '[:lower:]' <<< "${nodes[0]}")" ] || echo "${number:-none}"
done | tail -1)
[[ $number =~ ^([1-9][0-9]*)?$ ]] || refuse "land.cpus gives ${nodes[0]} no number of CPUs: $number"
if [ -n "$number" ]; then
  [ "${1:-}" = -- ] && [ $# -gt 1 ] || refuse "a job of ${nodes[0]} runs on $number CPUs: give its command after --"
  shift
  first=$number
  [ -z "${gpus[*]-}$exclusive" ] || first=0
  set -- -- taskset -c "$first-$((first + number - 1))" "$@"
fi

degrees=$(settings land.yield | while read -r name number; do
  [ "$(tr '[:upper:]' '[:lower:]' <<< "$name")" != "$(tr '[:upper:]' '[:lower:]' <<< "${nodes[0]}")" ] || echo "${number:-none}"
done | tail -1)
[[ $degrees =~ ^([1-9][0-9]*)?$ ]] || refuse "land.yield gives ${nodes[0]} no number of degrees: $degrees"
if [ -n "$degrees" ]; then
  [ "${1:-}" = -- ] && [ $# -gt 1 ] ||
    refuse "a job of ${nodes[0]} ends once its owner runs a VM there: give its command after --"
  shift
  yields=$(< "$here/yield-job.sh") || refuse "yield-job.sh cannot be read"
  set -- -- bash -c "$yields" yield-job.sh "$degrees" "$@"
fi

# The vendors of the cards that no job may touch there.
barred=$(settings land.never-gpu | while read -r name vendor; do
  for node in "${nodes[@]}"; do
    [ "$(tr '[:upper:]' '[:lower:]' <<< "$name")" = "$(tr '[:upper:]' '[:lower:]' <<< "$node")" ] &&
      tr '[:upper:]' '[:lower:]' <<< "$vendor"
  done
done | sort -u)

none=/nonexistent/this-job-asked-for-no-gpu.json
if [ ${#gpus[@]} -eq 0 ] && [ -z "$exclusive" ]; then
  if [ -z "$drivers" ]; then
    options+=(--env "VK_DRIVER_FILES=$none" --env "VK_ICD_FILENAMES=$none")
  fi
  options+=(--env CUDA_VISIBLE_DEVICES=-1)
  [ -z "$barred" ] || options+=(--env "__EGL_VENDOR_LIBRARY_FILENAMES=$none")
  exec potluck dispatch "${options[@]}" "$@"
fi

# The cards the job uses: a line `card ID` each, or one that says why --exclusive leaves that open.
said=$(potluck nodes --json | python3 -I -c '
import json, sys
node, barred, exclusive, *asked = sys.argv[1:]
said = json.load(sys.stdin)
said = said.get("nodes", said) if isinstance(said, dict) else said
cards = [g for n in said for g in n.get("facts", n).get("gpus") or [] if n.get("facts", n)["node"].lower() == node.lower()]
makers = {"10de": "nvidia", "1002": "amd", "8086": "intel"}
def called(card, name):
    vendor = card["vendor"].lower()
    return name.lower() in ("any", vendor, makers.get(vendor), card["alias"].lower(), card["id"].lower(),
                            card["id"].split("@")[0].lower())
free = [c for c in cards if c["vendor"].lower() not in barred.split()]
named = [[c for c in cards if called(c, name)] for name in asked] or [free]
if exclusive and any(len(those) > 1 for those in named):
    print("open", ", ".join(c["alias"] for c in next(t for t in named if len(t) > 1)))
elif all(len(those) == 1 for those in named):
    print("card", ",".join(dict.fromkeys(those[0]["id"] for those in named)))
' "${nodes[0]}" "$barred" "$exclusive" ${gpus[@]+"${gpus[@]}"}) || refuse "potluck did not say which cards ${nodes[0]} has"
case $said in
  open\ *)
    refuse "an --exclusive job holds every card of ${nodes[0]}, and this one can mean ${said#open }: name the one" \
      "it uses with --gpu VENDOR:DEVICE"
    ;;
  card\ *) options+=(--env "JOB_GPU=${said#card }") ;;
esac

if potluck nodes --json | python3 -I -c '
import json, sys
said = json.load(sys.stdin)
said = said.get("nodes", said) if isinstance(said, dict) else said
systems = {n.get("facts", n)["os"] for n in said if n.get("facts", n)["node"].lower() == sys.argv[1].lower()}
sys.exit(systems != {"windows"})' "${nodes[0]}"; then
  [ "${1:-}" = -- ] && [ $# -gt 1 ] ||
    refuse "a job with a card of ${nodes[0]} is watched for a hang of it: give the job's command after --"
  shift
  watch=$(< "$here/windows-gpu-job.sh") || refuse "windows-gpu-job.sh cannot be read"
  set -- -- bash -c "$watch" windows-gpu-job.sh "$@"
fi
[ -n "$barred" ] || exec potluck dispatch "${options[@]}" "$@"

if [ ${#gpus[@]} -gt 0 ]; then
  # What --gpu can call them by: any, their vendor's name, their id, with or without the address, and alias.
  names=$(potluck nodes --json | python3 -I -c '
import json, sys
node, barred = sys.argv[1].lower(), sys.argv[2].split()
said = json.load(sys.stdin)
said = said.get("nodes", said) if isinstance(said, dict) else said
print("any")
for facts in (n.get("facts", n) for n in said):
    for gpu in facts.get("gpus") or [] if facts["node"].lower() == node else []:
        if gpu["vendor"].lower() in barred:
            print(gpu["vendor"], {"10de": "nvidia", "1002": "amd", "8086": "intel"}.get(gpu["vendor"].lower(), ""),
                  gpu["alias"], gpu["id"], gpu["id"].split("@")[0], sep="\n")' "${nodes[0]}" "$barred") ||
    refuse "potluck did not say which cards ${nodes[0]} has"
  for gpu in "${gpus[@]}"; do
    if grep -qixF -- "$gpu" <<< "$names" || grep -qixF -- "${gpu%%:*}" <<< "$barred"; then
      refuse "--gpu $gpu can be a card of ${nodes[0]} that no job of ours may touch (land.never-gpu)"
    fi
  done
fi
[ "${1:-}" = -- ] && [ $# -gt 1 ] ||
  refuse "${nodes[0]} has a card that no job of ours may touch (land.never-gpu): give the job's command after --"
shift
cover=$(< "$here/without-card.sh") || refuse "without-card.sh cannot be read"
exec potluck dispatch "${options[@]}" -- bash -c "$cover" without-card.sh "$(paste -sd ' ' - <<< "$barred")" "$@"
