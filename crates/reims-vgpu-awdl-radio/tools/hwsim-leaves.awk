# hwsim-leaves.awk: whether the link left once for each thing that takes it off the card as a computer sleeps, wakes and joins its network again, and for nothing else.
#   sort -n LINES | awk -v W=wlan0 -v C=mine -f hwsim-leaves.awk
# Each line is a time in ms, "nm" or "link", and what NetworkManager or the radio's service wrote into the journal then. W is the computer's interface, and C its connection.
# A leave is right where the service says that it is for the host's join, and where it is the only one of the sleep, or of one try of NetworkManager's at C. The number of tries is no bar: NetworkManager makes more where the network is back late.
# A try that gets through is to take it off, unless it was off all the time until the network was joined.
# It says what it finds, and ends with 1 where a leave is not right, or a try got through with the link on the card all the time.
function wrong(what) { print "LEAVES wrong: " what; red = 1 }
function ends() { span = ""; left = joined = 0 }
BEGIN { on = 1; its = "device (" W "): " }
$2 == "nm" && /sleep: sleep requested/ { ends(); span = "sleep"; next }
$2 == "nm" && /sleep: wake requested/ { if (span == "sleep") ends(); next }
$2 == "nm" && index($0, its) && index($0, "starting connection '" C "'") { ends(); span = "try " ++tries; due = on; next }
$2 == "nm" && index($0, its) && span ~ /^try/ {
  if (/-> ip-config /) joined = 1
  if (/-> activated / && due) wrong(span " got through with the link on the card")
  if (/-> (activated|failed|disconnected|deactivating|unmanaged|unavailable) /) ends()
  next
}
$2 == "link" && /is shared with a VM's direct link/ { on = 1; if (!joined) due = 1; next }
$2 == "link" && /alone again: / {
  on = due = 0; all++
  why = $0; sub(/.*alone again: /, "", why)
  if (why !~ /^the host joins a network, or is about to/) wrong("at " $1 " ms for another reason: " why)
  else if (span == "") wrong("at " $1 " ms, in no sleep and no try")
  else if (left++) wrong("at " $1 " ms, once more in the same " span)
  else print "LEAVES at " $1 " ms, in the " span
}
END {
  if (!all) wrong("none")
  if (!tries) wrong("NetworkManager made no try")
  exit red
}
