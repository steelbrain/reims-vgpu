#!/usr/bin/env bash
# `potluck dispatch`, where the job names its machine and that machine takes our jobs:
#
#   scripts/internal/dispatch.sh DISPATCH-ARGS... -- COMMAND...
#
# Some machines of a cluster take no job of ours: they do another person's work. git's configuration
# of the checkout names them, one value each, and the word `none` where there is none:
#
#   git config --add land.never NAME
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
# There --gpu is refused where it can mean a card of that vendor, and a job with another card is shown
# the other vendors' drivers alone, for Vulkan and for EGL, by a few lines ahead of its command: they
# look on the machine for what is there. A job that asks for a card elsewhere sees what a user's
# programs see.
set -uo pipefail

refuse() { echo "dispatch: refused: $*" >&2; exit 64; }

never=$(git config --get-all land.never) || refuse "git's configuration names no land.never (or none): the machines that take no job of ours"
nodes=() gpus=() system='' exclusive='' drivers=''
args=("$@") options=()
while [ $# -gt 0 ]; do
  value=
  case $1 in
    --) break ;;
    --on=* | --workspace=* | --gpu=* | --env=*) value=${1#*=} ;;
    --on | --workspace | --gpu | --env) value=${2:-} ;;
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
      ;;
    --gpu | --gpu=*) gpus+=("$value") ;;
    --exclusive) exclusive=yes ;;
    --env | --env=*) case $value in VK_DRIVER_FILES=*) drivers=own ;; esac ;;
  esac
  options+=("$1")
  case $1 in
    --on | --workspace | --gpu | --env)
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

# The vendors of the cards that no job may touch there.
barred=$(git config --get-all land.never-gpu | while read -r name vendor; do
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
[ -n "$barred" ] || exec potluck dispatch "${args[@]}"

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
# Drivers are told apart by their manifests' names.
hidden=$(for vendor in $barred; do
  case $vendor in
    (10de) echo '*nvidia*|*nouveau*' ;;
    (1002) echo '*radeon*|*amd*' ;;
    (8086) echo '*intel*' ;;
    (*) exit 1 ;;
  esac
done) || refuse "land.never-gpu names a vendor whose drivers this script does not know: 10de, 1002 or 8086"
hidden=$(paste -sd '|' - <<< "$hidden")
# shellcheck disable=SC2016 # the job's shell expands it
shown='shown() {
  local file list=
  for file in "$@"; do
    [ -e "$file" ] || continue
    case ${file##*/} in HIDDEN) ;; *) list=$list:$file ;; esac
  done
  echo "${list:-:NONE}" | cut -c2-
}
export VK_DRIVER_FILES=$(shown /etc/vulkan/icd.d/*.json /usr/local/share/vulkan/icd.d/*.json /usr/share/vulkan/icd.d/*.json)
export VK_ICD_FILENAMES=$VK_DRIVER_FILES
export __EGL_VENDOR_LIBRARY_FILENAMES=$(shown /etc/glvnd/egl_vendor.d/*.json /usr/share/glvnd/egl_vendor.d/*.json)
BARRED_CUDAexec "$@"'
cuda=
grep -qx 10de <<< "$barred" && cuda='export CUDA_VISIBLE_DEVICES=-1; '
shown=${shown/HIDDEN/$hidden}
shown=${shown/NONE/$none}
shown=${shown/BARRED_CUDA/$cuda}
exec potluck dispatch "${options[@]}" -- bash -c "$shown" dispatch.sh "$@"
