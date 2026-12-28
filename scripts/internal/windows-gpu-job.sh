#!/usr/bin/env bash
# Runs a job's command on Windows, and ends it with 70 once the GPU hung:
#
#   windows-gpu-job.sh COMMAND...
#
# dispatch.sh sends this file's text ahead of the command of a job that holds a card of a Windows machine.
# Windows resets one engine of a GPU that hung, or the whole of it, and the programs go on. A test says at
# most that a call failed or a picture never came, and the next one hangs the GPU again.
#
# What Windows leaves of a hang where any user can see it:
# - a report's folder, Kernel_141_* for one engine's (LiveKernelEvent 141, VIDEO_ENGINE_TIMEOUT_DETECTED)
#   and Kernel_117_* for the GPU's (VIDEO_TDR_TIMEOUT_DETECTED), in ReportQueue below. Measured on Windows
#   10.0.26300 with Intel's 31.0.101.2140: it comes 4 to 60 s after the hang, and up to 5 minutes where there
#   were several. The Application log has the report under the time it was sent, days later for some;
# - event 4101 of the System log for a reset of the GPU, and none for one engine's.
#
# A command that ended is waited behind for 10 s, or 90 s where it failed, as the report may still come. A
# report that comes later is told at the start of the next job here, which it does not fail.
#
# For its test: GPU_REPORTS is the folder above ReportQueue, and GPU_LATE the seconds waited behind a command.
set -u
shopt -s nullglob
reports=${GPU_REPORTS:-/c/ProgramData/Microsoft/Windows/WER}

# The reports of hangs there are, a line each. No two have one name; a report sent moves to ReportArchive.
list() {
  local at
  for at in "$reports"/Report{Queue,Archive}/Kernel_{141,117}_*; do echo "${at##*/}"; done
}

# Says each hang since the start, and is true where there is one. The System log, which takes a second or
# more to search, is looked in every 30 s, and by `hung log`.
logged=0
hung() {
  local name found=1
  while IFS= read -r name; do
    case $name$'\n'$before in "$name"$'\n'*"$name"* | $'\n'*) continue ;; esac
    echo "windows-gpu-job: THE GPU HUNG: a LiveKernelEvent $(cut -d_ -f2 <<< "$name") came by $(date +%H:%M:%S) ($name)"
    found=0
  done <<< "$(list)"
  if [ $# = 0 ] && [ $((SECONDS - logged)) -lt 30 ]; then return $found; fi
  logged=$SECONDS
  if wevtutil.exe qe System /c:1 /f:text \
    "/q:*[System[(EventID=4101) and TimeCreated[timediff(@SystemTime) <= $((SECONDS * 1000 + 1000))]]]" 2> /dev/null |
    grep -q 4101; then
    echo "windows-gpu-job: THE GPU HUNG: event 4101, the display driver was reset"
    found=0
  fi
  return $found
}

fail() {
  echo "windows-gpu-job: ended with 70. Find out what hung the GPU before another run on it"
  exit 70
}

if ! [ -d "$reports/ReportQueue" ]; then
  echo "windows-gpu-job: refused: no $reports/ReportQueue, where Windows reports that a GPU hung" >&2
  exit 70
fi
before=$(list)
# By when each was made: Windows changes them all as it sends them. By its path, as `find` is Windows' own
# program in a job there.
/usr/bin/find "$reports"/Report{Queue,Archive} -maxdepth 1 \( -name 'Kernel_141_*' -o -name 'Kernel_117_*' \) \
  -newerBt '15 minutes ago' 2> /dev/null | while IFS= read -r at; do
  echo "windows-gpu-job: the GPU hung in the last 15 minutes, before this job (${at##*/})"
done

SECONDS=0
"$@" <&0 &
job=$!
while kill -0 "$job" 2> /dev/null; do
  sleep 2
  hung || continue
  # What the command started ends with the job; it has 10 s to end by itself.
  kill "$job" 2> /dev/null
  for _ in 1 2 3 4 5 6 7 8 9 10; do
    kill -0 "$job" 2> /dev/null || break
    sleep 1
  done
  [ -r "/proc/$job/winpid" ] && taskkill.exe //T //F //PID "$(< "/proc/$job/winpid")" > /dev/null 2>&1
  fail
done
wait "$job"
code=$?
[ "$code" = 0 ] && late=10 || late=90
until=$((SECONDS + ${GPU_LATE:-$late}))
while ! hung; do
  if [ $SECONDS -ge $until ]; then
    hung log && break
    exit "$code"
  fi
  sleep 1
done
fail
