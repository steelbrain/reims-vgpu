#!/usr/bin/env bash
# nextest's runner for tests that are to begin with the card's clock at its lowest, as a desktop at rest has it:
# work before keeps it up, and some faults of a driver or of ours show only from there (docs/lessons.md,
# "A suite of many tests at once"). test-archive.sh --alone sets it as cargo's runner:
#
#   AT_REST_CLOCK=/sys/bus/pci/devices/ADDRESS/pp_dpm_sclk AT_REST_LOG=FILE scripts/internal/at-rest.sh PROGRAM ARGS...
#
# It waits until amdgpu says that the card is at the first of its clock's levels, for half a second at most, notes
# `rest` or `up` in FILE, and becomes PROGRAM. It sets nothing on the card.
set -u
case " $* " in *" --list "*) exec "$@" ;; esac # nextest asks what tests there are
was=up
for _ in {1..25}; do
  # "0: 800Mhz *", the level in use marked; a card whose graphics engine is off puts "S: 0Mhz *" before them.
  read -r level < "$AT_REST_CLOCK" && case $level in [0S]:*'*') was=rest; break ;; esac
  sleep 0.02
done
echo "$was" >> "$AT_REST_LOG"
exec "$@"
