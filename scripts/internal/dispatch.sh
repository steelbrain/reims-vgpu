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
set -uo pipefail

refuse() { echo "dispatch: refused: $*" >&2; exit 64; }

never=$(git config --get-all land.never) || refuse "git's configuration names no land.never (or none): the machines that take no job of ours"
nodes=() system=
args=("$@")
while [ $# -gt 0 ]; do
  value=
  case $1 in
    --) break ;;
    --on=* | --workspace=*) value=${1#*=} ;;
    --on | --workspace) value=${2:-} ;;
  esac
  case $1 in
    --on | --on=*)
      case $value in
        node=*) nodes+=("${value#node=}") ;;
        macos | macos=* | os=macos) system=macos ;;
        windows | windows=* | os=windows) system=windows ;;
      esac
      [ "$1" = --on ] && shift
      ;;
    # A workspace is NODE-wNUMBER.
    --workspace | --workspace=*)
      [ -n "$value" ] && nodes+=("${value%-w*}")
      [ "$1" = --workspace ] && shift
      ;;
  esac
  shift || break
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
exec potluck dispatch "${args[@]}"
