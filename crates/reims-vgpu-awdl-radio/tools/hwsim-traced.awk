# hwsim-traced.awk: when the kernel's trace first has WHAT from T on, in ms since 1970, or where LAST is given the last time before T. The kernel writes it as it happens, and a program that prints its events
# does some ms later:
#   awk -v T=1700000000000 -v WHAT=' rdev_auth: phy0,' -f hwsim-traced.awk trace
# A marker "mark NS" has the trace's own clock in ns since 1970. Nothing is said where the trace lost anything.
/^CPU:[0-9]+ \[LOST/ { lost = 1 }
match($0, / [0-9]+\.[0-9]+: /) { at = substr($0, RSTART + 1, RLENGTH - 3) * 1000 }
/ mark [0-9]+$/ { zero = $NF / 1e6 - at; next }
index($0, WHAT) && (LAST ? zero + at <= T : zero + at >= T && !when) { when = zero + at }
END { if (when && !lost) printf "%.1f", when }
