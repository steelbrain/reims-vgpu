# hwsim-stopped.awk: when a group owner had stopped, in ms since 1970, by the kernel's trace of what its Wi-Fi asks of a card's driver:
#   awk -v T=1700000000000 -v P=phy0 -v O=rvg-awdl0 -f hwsim-stopped.awk trace
# It is the first time from T on that the card P was asked to stop the interface O, and said that it did: the answer is the next one to the task that asked, and 0. A marker "mark NS" has the trace's own clock
# in ns since 1970. Nothing is said where the trace lost anything, as the answer may be another's then.
/^CPU:[0-9]+ \[LOST/ { lost = 1 }
match($0, / [0-9]+\.[0-9]+: /) { at = substr($0, RSTART + 1, RLENGTH - 3) * 1000 }
/ mark [0-9]+$/ { zero = $NF / 1e6 - at; next }
# The task and its number stand before the CPU's.
{ task = substr($0, 1, index($0, " [")) }
index($0, " rdev_stop_ap: " P ", netdev:" O "(") { asks[task] = 1; next }
index($0, " rdev_return_int: " P ", returned: ") && task in asks {
  delete asks[task]
  if ($NF == 0 && !when && zero + at >= T) when = zero + at
}
END { if (when && !lost) printf "%d", when }
