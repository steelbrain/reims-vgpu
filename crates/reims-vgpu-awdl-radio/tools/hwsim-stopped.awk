# hwsim-stopped.awk: when a group owner had stopped, in ms since 1970, by the kernel's trace of what its Wi-Fi asks of a card's driver:
#   awk -v T=1700000000000 -v P=phy0 -v O=rvg-awdl0 -f hwsim-stopped.awk trace
# It is the first time from T on that the card P was asked to stop the interface O, and said that it did: the answer is the next one to the task that asked, and 0. A marker "mark NS" has the trace's own clock
# in ns since 1970. With -v BOTH=1 it says after that, with a tenth of a ms, when the same task had two of the card's interfaces deleted since, the link's own. Nothing is said where the trace lost anything, as the answer may be another's then.
/^CPU:[0-9]+ \[LOST/ { lost = 1 }
match($0, / [0-9]+\.[0-9]+: /) { at = substr($0, RSTART + 1, RLENGTH - 3) * 1000 }
/ mark [0-9]+$/ { zero = $NF / 1e6 - at; next }
# The task and its number stand before the CPU's.
{ task = substr($0, 1, index($0, " [")) }
index($0, " rdev_stop_ap: " P ", netdev:" O "(") { asks[task] = "stop"; next }
index($0, " rdev_del_virtual_intf: " P ",") { asks[task] = "delete"; next }
index($0, " rdev_return_int: " P ", returned: ") && task in asks {
  what = asks[task]
  # As it deletes an interface the kernel asks its driver other things too, and their answers come first.
  if (what == "delete" && $NF != 0) next
  delete asks[task]
  if ($NF != 0 || zero + at < T) next
  if (what == "stop" && !when) { when = zero + at; its = task }
  if (what == "delete" && when && task == its && ++deleted == 2) both = zero + at
}
END { if (when && !lost) { if (BOTH) printf "%.1f %s\n", when, both ? sprintf("%.1f", both) : ""; else printf "%d", when } }
