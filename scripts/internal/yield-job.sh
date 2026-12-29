#!/usr/bin/env bash
# Runs a job's command on a machine whose owner runs VMs there, and ends it with 75 where it is in the way:
#
#   yield-job.sh DEGREES COMMAND...
#
# dispatch.sh sends this file's text ahead of the command of every job for a machine of land.yield. The job
# does not start while a VM of the owner's runs, a qemu-system in no unit of potluck's. Every 15 s it looks
# again, and ends the command once such a VM runs, or once the CPU's package has been hotter than DEGREES
# (Celsius) for 60 s.
#
# 75 is no answer of the command's: its line starts with "yield-job: NOT RUN", and says why.
#
# The command has a process group of its own, which is what ends. What it moved into another one, as nextest
# does with each test, ends with the job's unit.
#
# For its test: YIELD_PROC stands for /proc, YIELD_SENSORS for /sys/class/hwmon, and YIELD_EVERY and
# YIELD_HOT for the seconds.
set -u
limit=$1
shift
proc=${YIELD_PROC:-/proc} sensors=${YIELD_SENSORS:-/sys/class/hwmon} every=${YIELD_EVERY:-15} hot=${YIELD_HOT:-60}

not_run() {
  echo "yield-job: NOT RUN: $*"
  exit 75
}

# Says the pid of a VM that no job of potluck's runs, and is false without one. A process may end meanwhile.
vm() {
  local at name group
  for at in "$proc"/[0-9]*; do
    { read -r name < "$at/comm"; } 2> /dev/null || continue
    case $name in qemu-system*) ;; *) continue ;; esac
    group=$(cat "$at/cgroup" 2> /dev/null)
    case $group in "" | */potluck-*.service*) ;; *) echo "${at##*/}"; return ;; esac
  done
  return 1
}

# Where the kernel says the package's temperature, in thousandths of a degree.
package=
for at in "$sensors"/*/temp*_label; do
  if [ "$(cat "$(dirname "$at")/name" 2> /dev/null)" = coretemp ] && grep -q '^Package' "$at"; then
    package=${at%_label}_input
    break
  fi
done
[ -r "$package" ] || not_run "the temperature of this machine's CPU cannot be read ($sensors)"
if id=$(vm); then not_run "a VM of its owner's runs on this machine (pid $id)"; fi

set -m
"$@" <&0 &
job=$!
set +m
SECONDS=0 looked=0 cool=0 why=
while kill -0 "$job" 2> /dev/null; do
  sleep 1
  [ $((SECONDS - looked)) -ge "$every" ] || continue
  looked=$SECONDS
  degrees=$(($(cat "$package") / 1000))
  [ "$degrees" -gt "$limit" ] || cool=$SECONDS
  if id=$(vm); then
    why="a VM of its owner's started on this machine (pid $id)"
  elif [ $((SECONDS - cool)) -ge "$hot" ]; then
    why="the CPU was hotter than $limit C for $((SECONDS - cool)) s, now $degrees C"
  else
    continue
  fi
  kill -TERM -- "-$job" 2> /dev/null
  for _ in 1 2 3 4 5 6 7 8 9 10; do
    kill -0 -- "-$job" 2> /dev/null || break
    sleep 1
  done
  kill -KILL -- "-$job" 2> /dev/null
  not_run "$why"
done
wait "$job"
