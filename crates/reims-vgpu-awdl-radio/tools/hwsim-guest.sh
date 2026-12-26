#!/bin/bash
# hwsim-guest.sh: inside hwsim.sh's guest, started by systemd as root: two made-up cards, and AWDL's radio service run as an install would run
# it, by its socket and with its two rights alone. It is ended in every way there is, and what the machine's Wi-Fi was is compared each time.
export PATH=/usr/local/bin:/usr/bin:/bin:/usr/local/sbin:/usr/sbin:/sbin LC_ALL=C
cd /rvg || exit 1
red=0 none=0
export SYSTEMD_PAGER= # its console is a terminal, on which journalctl would wait for a key
rh() { echo "RH $(cut -d' ' -f1 /proc/uptime) $*"; }
ok() { rh "ok: $*"; }
bad() { rh "RED: $*"; red=$((red + 1)); }
well() { # well WHAT RESULT: of the program that uses the host's connection. 75 says that this machine is too busy for made-up air
  if [ "$2" = 75 ]; then rh "NO VERDICT: $1: node too busy"; none=$((none + 1)); else is "$1" [ "$2" = 0 ]; fi; }
is() { local w=$1; shift; if "$@"; then ok "$w"; else bad "$w"; fi; }
systemctl mask --runtime --now systemd-tmpfiles-clean.timer 2> /dev/null # after a quarter of an hour it would run beside a case, and fail in this guest
cards() { # cards CHANNELS [CARDS]: made-up cards that can be on this many channels at once, two or more
  modprobe -r mac80211_hwsim 2> /dev/null; modprobe mac80211_hwsim radios="${2:-2}" channels="$1" || bad "no made-up cards"
  P0=$(ls /sys/class/ieee80211 | sort -V | sed -n 1p) P1=$(ls /sys/class/ieee80211 | sort -V | sed -n 2p) P2=$(ls /sys/class/ieee80211 | sort -V | sed -n 3p)
  N0=${P0#phy} N1=${P1#phy} N2=${P2#phy} W0=$(ls /sys/class/ieee80211/"$P0"/device/net | head -1) W1=$(ls /sys/class/ieee80211/"$P1"/device/net | head -1)
  sleep 4; rh "cards $P0 $W0, $P1 $W1, on $1 channel(s) at once"
}
TRACE=/sys/kernel/tracing
SHUTS='sch_ingress|cls_matchall|act_gact' # what the kernel loads to shut the group owner, and keeps: the one thing that stays
look() { # what an administrator, and NetworkManager, has of the machine's network. Which card wpa_supplicant puts its own P2P device on as Wi-Fi is switched on again is chance.
  iw dev | grep -vE 'txpower|multicast|qsz|ifindex|wdev|^[[:space:]]+[0-9]' | awk '/^phy/{p = $0; next} /nterface/{if (l) print l; l = p} {l = l $0} END{print l}' | sed '/P2P-device/s/^phy#[0-9]*//; /P2P-device/s/addr [0-9a-f:]*//' | sort; ip -o link | sed 's/ qlen [0-9]*//'; ip address | grep inet; ip route show table all; ip rule
  nmcli -t -f DEVICE,TYPE,STATE,CONNECTION device | sort; nmcli -t -f NAME,UUID,ACTIVE connection | sort; nmcli radio # which it lists by the time they were last used
  find /run/NetworkManager /var/lib/NetworkManager /etc/NetworkManager -type f ! -name timestamps ! -name seen-bssids ! -path '*/proc/*' -exec sha256sum {} + 2> /dev/null | sort -k2
  ls /proc/sys/net/ipv6/conf; lsmod | awk 'NR > 1{print $1}' | grep -vxE "$SHUTS" | sort; systemctl list-units --failed --plain --no-legend
}
same() { # same CASE: as before within 5 s, and how long it took for the two interfaces
  local k t=; for k in $(seq 1 50); do
    [ -n "$t" ] || { ip -o link | grep -q rvg-awdl || t=$((k * 100 - 100)); }
    look > after.txt; diff before.txt after.txt > d.txt && break; sleep 0.1
  done
  if [ -s d.txt ]; then bad "$1: not as before"; sed 's/^/   /' d.txt | head -20; else ok "$1: as before, the interfaces gone after about ${t:-?} ms"; fi
}
RIGHTS="CAP_NET_ADMIN CAP_NET_RAW"
service() { # service CARD [DRIVER]: the socket and the service, as an install has them, the card's driver by this name
  systemd-run -q --unit "awdl$1" ${2:+--setenv=RVG_TEST_DRIVER="$2"} --socket-property=ListenStream="/run/awdl/$1" --socket-property=FileDescriptorName=guests \
    --socket-property=SocketUser=nobody --socket-property=SocketMode=0600 --socket-property=RemoveOnStop=yes -p Type=notify -p DynamicUser=yes -p StateDirectory="awdl$1" -p StartLimitIntervalSec=60 -p StartLimitBurst=50 -p NoNewPrivileges=yes \
    -p AmbientCapabilities="$RIGHTS" -p CapabilityBoundingSet="$RIGHTS" -p RestrictAddressFamilies="AF_UNIX AF_NETLINK AF_PACKET" \
    -p ProtectSystem=strict -p ProtectHome=yes -p PrivateTmp=yes -p PrivateDevices=yes -p DevicePolicy=closed -p MemoryDenyWriteExecute=yes -p SystemCallFilter=@system-service \
    /rvg/reims-vgpu-awdl-radio --card "$1" || bad "no service for card $1"
}
nobody() { setpriv --reuid nobody --regid nobody --clear-groups "$@"; }
try() { nobody /rvg/reims-vgpu-awdl-radio-try "$@"; }
pid() { systemctl show -p MainPID --value "awdl$1.service"; }
hold() { # hold CARD [6|44|moves]: a guest that has the radio, H its process
  : > hold.txt; setpriv --reuid nobody --regid nobody --clear-groups /rvg/reims-vgpu-awdl-radio-try hold "/run/awdl/$1" ${2:-} > hold.txt 2>&1 & H=$!
  local k; for k in $(seq 1 130); do grep -q '^TRY held' hold.txt && break; sleep 0.1; done
  grep -q '^TRY held: Some(Joined' hold.txt && ip -o link | grep -q "rvg-awdlmon$1" || { bad "no radio for a guest that holds it: $(cat hold.txt)"; journalctl -u "awdl$1" -o cat -n 5; }
}
told() { # told CASE: the guest that held it is told that it is over
  local k; for k in $(seq 1 200); do grep -q '^TRY ended' hold.txt && break; sleep 0.1; done
  if grep -qE "^TRY ended: (Ok\(Some\(Busy|Err)" hold.txt; then ok "$1: the guest is told, after about $((k * 100 - 100)) ms"; else bad "$1: the guest is not told"; fi; kill "$H" 2> /dev/null; wait "$H" 2> /dev/null
}
KEY=(wifi-sec.key-mgmt wpa-psk wifi-sec.psk made-up-word)
network() { # network CARD-INTERFACE NAME CHANNEL BAND [WIDTH]: an access point on a made-up card, NetworkManager's
  nmcli --wait 20 connection add save no type wifi con-name "$2" ifname "$1" autoconnect no ssid rvg-made-up wifi.mode ap wifi.band "$4" wifi.channel "$3" ${5:+wifi.channel-width "$5"} \
    "${KEY[@]}" ipv4.method manual ipv4.addresses 192.0.2.1/29 ipv4.never-default yes ipv6.method disabled > network.txt 2>&1 &&
    nmcli --wait 20 connection up id "$2" > network.txt 2>&1 && return
  bad "no made-up network on channel $3"; { cat network.txt; nmcli -f DEVICE,TYPE,STATE,REASON device; systemctl is-active wpa_supplicant; journalctl -b -u NetworkManager -u wpa_supplicant -o cat -n 25; } 2>&1 | fold -w 200 | sed 's/^/RH   /'
}
join() { # join INTERFACE
  local k; for k in 1 2 3 4 5 6; do nmcli --wait 15 connection up id mine ifname "$1" > join.txt 2>&1 && return 0; sleep 1; done; cat join.txt; return 1
}
on() { iw dev "$1" link | grep -q '^Connected'; }
TAB='	' # what is between the words of the service's file
asks() { nobody /rvg/reims-vgpu-awdl-radio --check --guests "/run/awdl/$N0"; } # what the service says of its card, as its user asks it
# With a driver that was not shown to keep both, the link leaves for a join just as early, and stays off until a minute after the connection.
unshown() {
  local b k n t was how; with_joins iwlmld; stays "case 23"
  while read -r b k how; do
    was="case 23, channel $b, $how"; network "$W1" theirs "$b" "$k"; back 1500 "$was"; OFF=1 joined "$was" "$how"
    leaves; t=$(ms); back 1500 "$was: after the connection"; t=$(($(ms) - t)); is "$was: that is a minute later, not $t ms" [ "$t" -ge 50000 ]
    nmcli --wait 10 connection delete id theirs > /dev/null
  done <<< $'36 a up\n6 bg fresh'
  n=$(offs); for k in 1 2 3; do named rvg-not-there; sleep 2; done; back 400 "case 23: after searches by name that no join follows"; is "case 23: of which one counted, not $(($(offs) - n))" [ "$(offs)" = $((n + 1)) ]
  parts; kill "$E"; systemctl stop "awdl$N0.socket" "awdl$N0.service"; rm -f /run/awdl/* "$KEPT"
}
elsewhere() { # from cards 2 3 and the first one's service
  rh "case 28: a connection on 149, where nodes meet on 44 instead, on 149, or there are none"; network "$W1" theirs 149 a; is "case 28: the card has a connection on 149" join "$W0"; look > before.txt
  for k in 44 149 ""; do # what a link found holds for the next one of the same service
    systemctl stop "awdl$N0.service"; /rvg/reims-vgpu-awdl-radio-try looks "/run/awdl/$N0" "$N2" $k > looks.txt 2>&1; r=$?; sed 's/^/RH   /' looks.txt; is "case 28: the radio looks for nodes that meet elsewhere once, and goes by them, ${k:-none}" [ $r = 0 ]
    is "case 28: and the connection on 149 stays, ${k:-none}" on "$W0"; same "case 28, ${k:-none}"
  done
}
logged() { journalctl -u "awdl$N0" -o cat | grep -q "$1"; }
finish() { # of this start alone: the machine's own logs are there too, and a search through all of them takes minutes
  echo "RH_LOGS"; journalctl -b -t reims-vgpu-awdl-radio -o short-monotonic | sed 's/ rvg-guest / /; s/reims-vgpu-awdl-radio\[/r[/' | grep -v 'Start\|Stopp\|Deactivat\|Consumed\|Closed\|Listening' | cut -c1-170 | tail -80
  journalctl -b -u NetworkManager -o cat | grep 'rvg-awdl' | sed 's/^<[a-z]*>  *\[[0-9.]*\] //' | sort | uniq -c | sort -rn | head -20
  journalctl -k -o cat | grep -iE 'warn|bug|oops|call trace' | head
  rh "red: $red, no verdict: $none"; if [ $red != 0 ]; then echo "RH_DONE_RED $red"; elif [ $none != 0 ]; then echo "RH_DONE_BUSY $none"; else echo RH_DONE_OK; fi
  sync; sleep 1; systemctl poweroff -ff
}
# A card is tried beside a connection only where its driver was shown to stand it (src/shown.rs). One stopped card or crash is the last, and two connections lost as the link came are the last beside one for an hour.
guard() {
  local A k n T=0; cards 2; KEPT=/var/lib/private/awdl$N0/cards
  tries() { echo $(($(journalctl -u "awdl$N0" -o cat | grep -c 'is tried once') - T)); }
  again() { systemctl stop "awdl$N0.service"; rm -f "$KEPT"; } # the service has seen no card
  rh "case 22: a driver that gets no link"; service "$N0"; is "case 22: an earlier version found that the card can" asks; systemctl stop "awdl$N0.socket" "awdl$N0.service"; rm -f /run/awdl/*
  sed -i "s/${TAB}alone${TAB}/${TAB}can${TAB}/" "$KEPT"; is "case 22: and wrote it down" grep -q "${TAB}can${TAB}" "$KEPT"; n=$(tries); service "$N0" mt7921e; network "$W1" theirs 36 a
  for k in found untried; do for A in unused connected; do
    [ $A = unused ] || is "case 22: the card has a connection" join "$W0"; look > before.txt
    is "case 22, $k, $A: it is not used" eval '! asks > no.txt'; sed 's/^/RH   /' no.txt; is "case 22, $k, $A: its user is told why" grep -q "off for now on this computer's Wi-Fi card, .* family as this one's, mt7921e, stopped" no.txt
    is "case 22, $k, $A: a guest is refused" grep -q 'Some(Refused)' <(try ask "/run/awdl/$N0"); same "case 22, $k, $A"
  done; is "case 22, $k: the connection stays" on "$W0"; nmcli --wait 10 connection down id mine > /dev/null; again; done
  is "case 22: the log says why" logged "with the driver mt7921e may stop for good"; is "case 22: nothing was tried" [ "$(tries)" = "$n" ]; T=$n
  nmcli --wait 10 connection delete id theirs > /dev/null; systemctl stop "awdl$N0.socket" "awdl$N0.service"; rm -f /run/awdl/* "$KEPT"

  rh "case 15: a driver that was not shown to stand it"; service "$N0" iwlmld; network "$W1" theirs 36 a; is "case 15: the card has a connection" join "$W0"; look > before.txt
  is "case 15: it is not used" eval '! asks > no.txt'; sed 's/^/RH   /' no.txt; is "case 15: its user is told why and what to do" grep -q 'off for now while .* driver iwlmld .* by cable, disconnect it from Wi-Fi, turn off its hotspot' no.txt
  is "case 15: a guest is told to ask again" grep -q 'Some(Busy)' <(try ask "/run/awdl/$N0"); is "case 15: it was not tried" [ "$(tries)" = 0 ]; is "case 15: the connection stays" on "$W0"; same "case 15, beside a connection"
  nmcli --wait 10 connection down id mine > /dev/null; asks > no.txt; sed 's/^/RH   /' no.txt; is "case 15: right after the connection it is left alone still" grep -q 'a moment ago. Wait a minute' no.txt; is "case 15: and not tried" [ "$(tries)" = 0 ]
  sleep 61; look > before.txt; is "case 15: a minute later the card can" asks; is "case 15: which is kept as a try alone" grep -q "${TAB}alone${TAB}0${TAB}" "$KEPT"; is "case 15: after one try" [ "$(tries)" = 1 ]; same "case 15, the try alone"
  hold "$N0"; is "case 15: the computer joins its network beside the link" join "$W0"; told "case 15, a connection comes"; is "case 15: the connection stays" on "$W0"; is "case 15: why is in the log" logged 'alone again: the host joins a network'
  is "case 15: that is held against nobody" grep -q "${TAB}alone${TAB}0${TAB}" "$KEPT"; is "case 15: and the card is off again" eval '! asks > /dev/null'
  systemctl stop "awdl$N0.service"; sed -i "s/${TAB}alone${TAB}/${TAB}can${TAB}/" "$KEPT"; n=$(tries); is "case 15: a card that an earlier version found to stand both is off beside the connection" eval '! asks > /dev/null'; is "case 15: which stays" on "$W0"
  nmcli --wait 10 connection down id mine > /dev/null; systemctl stop "awdl$N0.service"; is "case 15: and the card can once the computer doesn't use it" asks; is "case 15: with no other try" [ "$(tries)" = "$n" ]
  systemctl stop "awdl$N0.socket" "awdl$N0.service"; rm -f /run/awdl/* "$KEPT"

  rh "case 16: how a connection ends"; service "$N0"; is "case 16: the card has a connection" join "$W0"; is "case 16: the card can" asks
  hold "$N0"; nmcli --wait 10 connection down id mine > /dev/null; told "case 16, the user leaves the network"; is "case 16: the log says so" logged "direct link: ended, reason 3 from this computer"; for k in $(seq 1 40); do asks > no.txt && break; sleep 1; done; is "case 16: the card can still, once nothing says of a join any more: after $k tries" asks
  again; join "$W0"; asks > no.txt & A=$!; sleep 2; nmcli --wait 10 connection down id mine > /dev/null; is "case 16: a try during which the user leaves the network is no yes" eval '! wait $A'; sed 's/^/RH   /' no.txt; is "case 16: and counts for nothing" grep -q "${TAB}untried${TAB}0${TAB}" "$KEPT"; again; is "case 16: the card can" asks
  join "$W0"; hold "$N0"; nmcli --wait 10 connection down id theirs > /dev/null; told "case 16, the network is switched off"; is "case 16: the log says so" logged "direct link: ended, .*from the network"; is "case 16: the card can still" asks
  nmcli --wait 20 connection up id theirs > /dev/null; join "$W0"; n=$(tries); hold "$N0"; ip link set "$W1" down; told "case 16, the network is heard no more"; is "case 16: the log says so" logged "direct link: lost, reason 4 from this computer"
  is "case 16: one says nothing for good" grep -qE "${TAB}(alone|beside)${TAB}0${TAB}" "$KEPT"; ip link set "$W1" up; nmcli --wait 20 connection up id theirs > /dev/null; on "$W0" || join "$W0"; sleep 1; is "case 16: the card can still" asks; is "case 16: after one try more" [ "$(tries)" = $((n + 1)) ]
  hold "$N0"; ip link set "$W1" down; told "case 16, once more"; is "case 16: the log counts them" logged "direct link, 2 times in an hour"; ip link set "$W1" up; nmcli --wait 20 connection up id theirs > /dev/null; on "$W0" || join "$W0"; n=$(tries)
  is "case 16: the card is off beside a connection then" eval '! asks > no.txt'; sed 's/^/RH   /' no.txt; is "case 16: its user is told why" grep -q "lost its connection twice in the last hour" no.txt; is "case 16: a guest is told to ask again" grep -q 'Some(Busy)' <(try ask "/run/awdl/$N0"); is "case 16: nothing is tried" [ "$(tries)" = "$n" ]
  nmcli --wait 10 connection down id mine > /dev/null; sleep 16; is "case 16: without one the card can" asks; systemctl stop "awdl$N0.service"; n=$(tries); join "$W0"
  sed -i "s/${TAB}alone${TAB}0${TAB}.*/${TAB}lost${TAB}1${TAB}-${TAB}6.1.0-older${TAB}another start/" "$KEPT"; is "case 16: a card that stopped once is off on another kernel too, and by a file of an earlier version" eval '! asks > no.txt'; sed 's/^/RH   /' no.txt; is "case 16: its user is told that it isn't tried again" grep -q "stopped when it carried .* It isn't tried again" no.txt
  is "case 16: a guest is refused" grep -q 'Some(Refused)' <(try ask "/run/awdl/$N0"); is "case 16: which tries nothing" [ "$(tries)" = "$n" ]
  again; ip link set "$W1" up; nmcli --wait 20 connection up id theirs > /dev/null; on "$W0" || join "$W0"

  rh "case 17: the card's driver stops it"; D=$(readlink -f /sys/class/ieee80211/"$P0"/device); is "case 17: the card can" asks; hold "$N0"
  if [ -d /sys/class/devcoredump ]; then # what a driver leaves of a crash it mended, which the kernel has no made-up one of
    mount -t tmpfs none /sys/class/devcoredump; mkdir /sys/class/devcoredump/devcd1; ln -s "$D" /sys/class/devcoredump/devcd1/failing_device; told "case 17, a crash under the link"
    is "case 17: the log says so" logged "crashed with a VM's direct link"; is "case 17: the card is off after one" eval '! asks > /dev/null'; is "case 17: the connection stays" on "$W0"
    again; n=$(tries); is "case 17: beside the connection the card waits while a crash of before lies there, as the next one would not be seen" eval '! asks > no.txt && grep -q "Wait five minutes" no.txt && [ "$(tries)" = "$n" ]'
    rm /sys/class/devcoredump/devcd1/failing_device; rmdir /sys/class/devcoredump/devcd1; is "case 17: once the kernel has let go of that, the card can" asks; again; asks > /dev/null & A=$!; sleep 1.5; mkdir /sys/class/devcoredump/devcd2; ln -s "$D" /sys/class/devcoredump/devcd2/failing_device
    is "case 17: one under the try is no yes" eval '! wait $A'; is "case 17: and the last" grep -q "${TAB}lost${TAB}1${TAB}" "$KEPT"; umount /sys/class/devcoredump
  else rh "case 17: this kernel keeps no crashes"; fi
  for k in try link; do # the driver takes the card's interfaces out and makes the card anew, with another number
    again; [ $k = try ] || asks > /dev/null; if [ $k = try ]; then asks > /dev/null & A=$!; sleep 1.5; else hold "$N0"; fi
    mount -t tmpfs none "$D/ieee80211"; mkdir "$D/ieee80211/phy99"; echo 99 > "$D/ieee80211/phy99/index"; iw dev "rvg-awdl$N0" del
    # Its user may have plugged it in again too, so it is tried once more: 30 s later, or by the next service.
    if [ $k = try ]; then is "case 17: a card made anew under the try is no yes" eval '! wait $A'; is "case 17: which counts once" grep -q "${TAB}anew${TAB}1${TAB}" "$KEPT"
    else told "case 17, a card made anew under the link"; sleep 2; is "case 17: which has it tried" grep -qE "${TAB}(alone|beside)${TAB}0${TAB}due${TAB}" "$KEPT"; fi
    umount "$D/ieee80211"; systemctl stop "awdl$N0.service"; n=$(tries); is "case 17: made anew in the $k, the card can" asks; is "case 17: after one try more" [ "$(tries)" = $((n + 1)) ]
  done
  again; is "case 17: a card whose service was removed and installed again is tried anew" asks
  iw phy "$P0" interface add "rvg-awdl$N0" type managed; is "case 17: what is left of a link on the card keeps the next one off" eval '! asks > no.txt && grep -q "last link is still on its card" no.txt'; iw dev "rvg-awdl$N0" del; is "case 17: and once that is gone the card can" asks
  nmcli --wait 10 connection delete id theirs > /dev/null; systemctl stop "awdl$N0.socket" "awdl$N0.service"; rm -f /run/awdl/* "$KEPT"
}

# The link was shown beside connections that were there before it, so it is off the card while the computer joins a network (src/joins.rs).
with_joins() { # with_joins [DRIVER]: the service with a card of that driver's name, and what the cases below are made of
  cards 2 "${CARDS:-2}"; KEPT=/var/lib/private/awdl$N0/cards; service "$N0" ${1:-}; is "the card can" asks
  iw event -t > seen.txt & E=$!; ms() { date +%s%3N; }
  # The kernel tells no program that a group owner stopped, as the one that asked knows it. Its trace has that, on a clock of its own: the mark gives the time in ns since 1970 there.
  mountpoint -q "$TRACE" || mount -t tracefs none "$TRACE"; echo > "$TRACE/trace"; echo "mark $(date +%s%N)" > "$TRACE/trace_marker"; for k in rdev_start_ap rdev_stop_ap rdev_del_virtual_intf rdev_return_int; do echo 1 > "$TRACE/events/cfg80211/$k/enable"; done
  stays() { : > stay.txt; setpriv --reuid nobody --regid nobody --clear-groups /rvg/reims-vgpu-awdl-radio-try stay "/run/awdl/$N0" 900 > stay.txt 2>&1 & S=$!; back 100 "$1"; } # a guest that asks again as macOS does
  parts() { kill "$S" 2> /dev/null; wait "$S" 2> /dev/null; }
  has() { grep -oE '^TRY (on|off|away|back)' stay.txt | tail -1 | grep -qE 'on|back'; }
  offs() { awk '/^TRY (on|back)/ { on = 1 } /^TRY (off|away)/ { n += on; on = 0 } END { print n + 0 }' stay.txt; } # how often the VM's link left the card. A VM is told of that as a pause where the driver keeps both
  back() { local k; for k in $(seq 1 "$1"); do has && break; sleep 0.1; done; is "$2: the VM has the link, after about $((k * 100 - 100)) ms" has; } # back TENTHS WHAT
  first() { awk -v t="$2" -v w="$W0 " -v what="$1" 'index($0, w) && $0 ~ what && $1 * 1000 >= t { printf "%d", $1 * 1000; exit }' seen.txt; } # first WHAT SINCE: when the kernel told of it, in ms since 1970
  left() { journalctl -u "awdl$N0" -o short-unix | awk -v t="$1" '/alone again: the host joins/ && $1 * 1000 >= t { printf "%d", $1 * 1000; exit }'; }
  # stopped SINCE: when the link's group owner had stopped on the computer's card. The card is the join's from there on, and the link's interfaces send nothing more.
  stopped() { awk -v T="$1" -v P="$P0" -v O="rvg-awdl$N0" -f /rvg/hwsim-stopped.awk "$TRACE/trace"; }
  # joined WHAT COMMAND...: the computer joins with the link on the card. The times are of the first leave alone. After a sleep that is the sleep's, and the case doesn't show how soon the link is off for the join of the wake: only that it leaves for each try, by hwsim-leaves.awk.
  # That has to be off before the join's first step where a search or an end came before it, and else soon after, and back within seconds.
  let_in() { # what the service takes for a connection that stands, and next to it what proves that the access point let the computer in. The first is read first.
    local o; while :; do read -r o < /sys/class/net/"$W0"/operstate; [ "$o" != up ] || if iw dev "$W0" station dump | grep -q 'authorized:.*yes'; then echo "up, let in"; elif on "$W0"; then echo "up, not let in"; fi; done; }
  # failed SINCE: what the kernel says of a join's steps that got no answer, or were refused. A join that needs a second try is one the user waits for.
  failed() { journalctl -k -o short-unix | awk -v t="$1" -v w="$W0: " '$1 * 1000 >= t && index($0, w) && /\(try [2-9]\/|timed out|denied|deauthenticat|disassociated from/ { sub(/.*rvg-guest /, ""); print }' | sed -E 's/([0-9a-f]{2}:){5}[0-9a-f]{2}/-/g'; }
  joined() {
    local what=$1 t u v a b g h k s; shift; rm -f up.txt; s=$(offs) t=$(ms); let_in > in.txt & k=$!; "$@" > join.txt 2>&1; { kill $k; wait $k; } 2> /dev/null; if grep -q "^up, let in" in.txt; then is "$what: the interface carries nothing before the access point let the computer in" eval '! grep -q "^up, not let in" in.txt'; else rh "NO VERDICT: $what: the interface was never seen up and let in"; none=$((none + 1)); fi; v=$(cat up.txt 2> /dev/null || echo "$t"); is "$what: the computer joins its network" on "$W0"; u=$(ms); [ "$1" != fresh ] || listed "$what"; sleep 0.5
    a=$(first 'new station|: auth|: assoc' "$v") b=$(first 'connected to' "$t") g=$(left "$t") h=$(stopped "$t"); rh "$what: the join took $((u - t)) ms"; rh "since its begin, told to join after $((v - t)) ms, a search after $(( $(first 'scan started' "$v" | grep . || echo "$t") - t)) ms, its first step after $((${a:-t} - t)), connected after $((${b:-t} - t)), the group owner stopped after ${h:+$((h - t))}, the link gone after ${g:+$((g - t))}"; s=$(($(offs) - s))
    is "$what: the link left for the join" [ -n "$g" ]; failed "$v" > failed.txt; sed 's/^/RH   /' failed.txt; [ -n "${SLEPT:-}" ] || is "$what: with no step tried twice" [ ! -s failed.txt ]
    if [ -z "${SLEPT:-}" ]; then is "$what: $s time(s)" [ "$s" = 1 ]; else # as often as there is a reason, each in its own place
      for k in "nm NetworkManager" "link awdl$N0"; do journalctl -u "${k#* }" -o short-unix | awk -v t="$t" -v k="${k% *}" '$1 * 1000 >= t { at = $1 * 1000 - t; $1 = ""; printf "%d %s%s\n", at, k, $0 }'; done | sort -n > why.txt
      awk -v W="$W0" -v C=mine -f /rvg/hwsim-leaves.awk why.txt > leaves.txt; k=$?; sed 's/^/RH   /' leaves.txt; is "$what: each of $s leaves is the sleep's or one try's" [ "$k" = 0 -a "$(grep -c '^LEAVES at' leaves.txt)" = "$s" ]
      [ "$k" = 0 ] || grep -E 'sleep:|starting connection|state change:|alone again|is shared with' why.txt | sed 's/^/RH   /' | cut -c1-230
    fi
    # The link leaves at the first sign, a search or the join's first step. Its group owner has to have stopped EARLY ms after that, and before the step where the search came that long before it. One that stopped before both left for a connection's end.
    # The kernel deletes the two interfaces after that, which holds up no join: 11 to 35 ms each on a quiet machine. In 85 leaves the link was gone 32 ms after the sign (the median), and 163 at the most, on a busy one. GONE is for one that hangs.
    b=$(first 'scan started' "$v") EARLY=100 GONE=500; [ -n "$a" ] || a=9999999999999; [ -n "$b" ] && [ "$b" -lt "$a" ] || b=
    if [ -z "$g" ] || [ -z "$h" ] || [ "$a" = 9999999999999 ]; then bad "$what: no time from the join's signs to the link's end"; else
      k=$((h - ${b:-$a})); rh "$what: the group owner stopped $([ -z "$b" ] || echo "$((h - b)) ms after the search, ")$((h - a)) ms after the first step, and the link was gone $((g - h)) ms later"
      [ $((a - ${b:-$a})) -lt "$EARLY" ] || is "$what: before the join's first step" [ "$h" -le "$a" ]
      is "$what: at most $EARLY ms after the first sign, by $k ms" [ "$k" -le "$EARLY" ]; is "$what: and gone at most $GONE ms after it" [ $((g - ${b:-$a})) -le "$GONE" ]
    fi
    [ -z "${OFF:-}" ] || { sleep 12; is "$what: the VM hasn't it beside the connection, which stays" eval '! has && on "$W0"'; return; }
    for k in $(seq 1 150); do has && break; sleep 0.1; done; b=$(sed -nE 's/^TRY (on|back) ([0-9]*) .*/\2/p' stay.txt | tail -1); is "$what: the VM has it again by itself, $((${b:-0} - u)) ms after the join" eval 'has && [ $((b - u)) -le 6000 ]'
    n=$(offs); sleep 4; is "$what: and both stay" eval 'has && on "$W0" && [ "$(offs)" = "$n" ]'
  }
  up() { ms > up.txt; nmcli --wait 25 connection up id mine ifname "$W0"; }
  leaves() { nmcli --wait 10 connection down id mine > /dev/null; sleep 0.5; }
  # How long a join takes here is wpa_supplicant's doing, the same with the link and without it (measured). It joins at once only from results that are 5 s old at most. Else it
  # waits for the search NetworkManager has under way, whose results it doesn't join from, and makes one of its own, 11.9 s with a made-up card. So a join takes about 13 s in all
  # where the search under way soon ends, and 24 s where it just began. On no network, NetworkManager begins the next 0.2 s after the last: a list has to get in between.
  list() { local k; rm -f no-list; for k in $(seq 1 600); do iw dev "$W0" scan > /dev/null 2>&1 && return; sleep 0.05; done; touch no-list; } # a list of the networks near
  listed() { is "$1: the list was just made" [ ! -e no-list ]; }
  fresh() { list; up; } # the user picks it from a list that was just made
  named() { local k; for k in $(seq 1 120); do iw dev "$W0" scan trigger ssid "$1" ssid "" > /dev/null 2>&1 && return; sleep 0.5; done; bad "no search began"; }
}
joins() {
  local a b g k n t u was; with_joins
  for b in "36 a" "6 bg"; do
    was="case 18, a network on channel ${b% *}"; network "$W1" theirs $b; stays "$was, a computer on no network"
    joined "$was, joined after a long time" up
    n=$(offs); leaves; is "$was: the link is off as the computer leaves" eval '[ "$(offs)" -gt "$n" ] && ! has'; back 300 "$was, a while after that"
    joined "$was, joined from a fresh list" fresh; joined "$was, left and joined at once" eval 'leaves; up'
    parts; leaves; nmcli --wait 10 connection delete id theirs > /dev/null
  done
  rh "case 19: a join that fails, a connection that is lost, and a wake"; network "$W1" theirs 36 a; stays "case 19"; nmcli connection modify --temporary id mine wifi-sec.psk another-word
  t=$(ms); up > join.txt 2>&1; is "case 19: with a wrong password it doesn't join" eval '! on "$W0"'; is "case 19: the link left for that" [ -n "$(left "$t")" ]; back 400 "case 19: after the join that failed"; sleep 5; is "case 19: and keeps it" has
  nmcli connection modify --temporary id mine wifi-sec.psk "${KEY[3]}"; joined "case 19, with the right one" up; sleep 21 # a loss right after the link came would be the link's doing
  n=$(offs); ip link set "$W1" down; for k in $(seq 1 200); do [ "$(offs)" -gt "$n" ] && break; sleep 0.1; done; is "case 19: the link is off as the connection is lost" [ "$(offs)" -gt "$n" ]; sleep 3
  ip link set "$W1" up; nmcli --wait 20 connection up id theirs > /dev/null; on "$W0" || join "$W0"; back 300 "case 19: after the lost connection came back"; is "case 19: the connection stays" on "$W0"
  is "case 19: the loss is held against nobody" eval '! grep -qE "${TAB}(lost|hung)${TAB}" "$KEPT"'; sleep 6; is "case 19: nor is it later" eval 'has && ! grep -qE "${TAB}(lost|hung)${TAB}" "$KEPT"'
  nmcli connection modify --temporary id mine connection.autoconnect yes; sleepy() { busctl call org.freedesktop.NetworkManager /org/freedesktop/NetworkManager org.freedesktop.NetworkManager Sleep b "$1" > /dev/null; }
  wakes() { sleepy true; sleep 2; sleepy false; local k; for k in $(seq 1 40); do nmcli --wait 20 connection up id theirs > /dev/null 2>&1 && break; sleep 0.5; done; for k in $(seq 1 300); do on "$W0" && break; sleep 0.1; done; }; SLEPT=1 joined "case 19, NetworkManager's sleep and wake" wakes # it tries the network before that is back
  nmcli connection modify --temporary id mine connection.autoconnect no
  [ ! -e just-joined ] || { parts; kill "$E"; return; }
  rh "case 20: searches by name that no join follows"
  if iw dev "$W0" info | grep -q ssid; then n=$(offs); for k in 1 2 3; do named rvg-not-there; sleep 2; done; is "case 20: those of a connected computer leave the link where it is" eval '[ "$(offs)" = "$n" ] && has'
  else rh "case 20: this kernel doesn't say which network the computer is on, so each search by a name counts"; fi
  n=$(offs); named rvg-made-up; for k in $(seq 1 200); do [ "$(offs)" -gt "$n" ] && break; sleep 0.1; done; is "case 20: but for one for the network it is on, after which it may go to another access point" [ "$(offs)" = $((n + 1)) ]; back 10 "case 20, right after that search"
  young() { iw dev "$1" info 2> /dev/null | awk '$1 == "wdev"{print substr($2, 3)}' | tail -c 3; } # its number among the card's, the last two digits of it: the kernel crashed where a card began anew and refused one that is younger than the link's
  n=$(offs); iw phy "$P0" interface add rvg-new type monitor; for k in $(seq 1 100); do [ "$(offs)" -gt "$n" ] && break; sleep 0.1; done; back 50 "case 20, after another interface came to the card"; is "case 20: which is made anew for that, once, and is the younger one now" eval '[ "$(offs)" = $((n + 1)) ] && [ $((16#$(young "rvg-awdl$N0"))) -gt $((16#$(young rvg-new))) ]'
  is "case 20: the connection stays" on "$W0"; iw dev rvg-new del; sleep 3; is "case 20: and nothing is done as that one goes" eval '[ "$(offs)" = $((n + 1)) ] && has'
  leaves; back 400 "case 20, on no network again"; n=$(offs); for k in 1 2 3; do named rvg-not-there; sleep 2; done; back 400 "case 20: after those of a computer on no network"; is "case 20: of which one counted, not $(($(offs) - n))" [ "$(offs)" = $((n + 1)) ]
  rh "case 21: how long a join takes with a VM that wants the link, and with none"; on "$W0" || join "$W0"
  takes() { # takes COMMAND: how long the computer takes to join, 20 s after it left, when the VM has the link again
    local t; leaves; sleep 20; [ "$1" = up ] || list; t=$(ms); up > /dev/null; failed "$t" >> "$2"; t=$(($(ms) - t)); on "$W0" && echo "$t"; }
  for b in "from a fresh list" "after a search"; do
    [ "$b" = "after a search" ] && k=up || k=list; : > times.txt; : > none.txt; : > one.txt; rm -f no-list
    for n in 1 2 3; do parts; a=$(takes $k none.txt); [ $k = up ] || listed "case 21, with none"; stays "case 21"; u=$(offs); g=$(takes $k one.txt); [ $k = up ] || listed "case 21, with one"; is "case 21: the link left for it" [ "$(offs)" -gt "$u" ]; echo "$a $g" | tee -a times.txt | sed "s/^/RH   ms, $b, with none and with one: /"; done
    sed 's/^/RH   with none: /' none.txt; sed 's/^/RH   with one: /' one.txt; is "case 21: with one no step is tried twice either, but $(wc -l < one.txt), and $(wc -l < none.txt) with none" [ ! -s one.txt ]
    a=$(cut -d' ' -f1 times.txt | sort -n | sed -n 2p) g=$(cut -d' ' -f2 times.txt | sort -n | sed -n 2p); is "case 21: a join $b takes ${a:-?} ms with no VM, and ${g:-?} with one" [ -n "$a" -a -n "$g" -a "${g:-9999}" -le $((${a:-0} + 1000)) ]
  done
  parts; kill "$E"; nmcli --wait 10 connection delete id theirs > /dev/null; systemctl stop "awdl$N0.socket" "awdl$N0.service"; rm -f /run/awdl/* "$KEPT"
}

# What a computer does while it is connected: it looks for a better access point of its network and goes there, and its access point goes to another channel. The computer's own wpa_supplicant decides here, by how it hears each access point, as NetworkManager's does.
roams() {
  local a b c e f h k m n t was CARDS=4 CTL=/run/rvg-sup; with_joins; W2=$(ls /sys/class/ieee80211/"$P2"/device/net | head -1); c=$(ls /sys/class/ieee80211 | sort -V | sed -n 4p) N3=${c#phy} W3=$(ls /sys/class/ieee80211/"$c"/device/net | head -1)
  for k in "$W0" "$W1" "$W2" "$W3"; do nmcli device set "$k" managed no; done; sleep 1; mountpoint -q /sys/kernel/debug || mount -t debugfs none /sys/kernel/debug
  mac() { cat /sys/class/net/"$1"/address; }
  hears() { printf '%u' "$2" > "/sys/kernel/debug/ieee80211/$1/hwsim/rx_rssi" || bad "no signal set for $1"; } # hears CARD DBM: how strong that card's frames come, less the 20 dBm it sends with
  sup() { # sup INTERFACE LINES: a wpa_supplicant of its own
    printf 'ctrl_interface=%s\np2p_disabled=1\nnetwork={\nssid="rvg-made-up"\nkey_mgmt=WPA-PSK\nproto=RSN\npairwise=CCMP\npsk="made-up-word"\n%s\n}\n' "$CTL" "$2" > "/run/$1.conf"
    ip link set "$1" up; wpa_supplicant -B -i "$1" -D nl80211 -c "/run/$1.conf" > "/run/$1.log" 2>&1 || { bad "no wpa_supplicant on $1"; tail -3 "/run/$1.log"; }; }
  ctl() { wpa_cli -p "$CTL" -i "$1" "${@:2}" 2> /dev/null; }
  at() { iw dev "$W0" link | sed -n 's/^Connected to \([0-9a-f:]*\).*/\1/p'; }
  into() { iw dev "$W0" station dump | grep -q 'authorized:.*yes'; } # the access point let the computer in
  # What the kernel's trace has of the computer's card, in ms since 1970: iw prints an event some ms after it, and the two are to be told apart here.
  for k in rdev_auth rdev_scan cfg80211_scan_done cfg80211_ch_switch_started_notify cfg80211_ch_switch_notify; do echo 1 > "$TRACE/events/cfg80211/$k/enable"; done
  over() { grep -c '^TRY off' stay.txt; } # how often the VM was told that its link ended
  told_next() { awk -v t="$2" -v w=" $W0[ :]" -v what="$1" '$0 ~ w && $0 ~ what && $1 * 1000 >= t { printf "%d", $1 * 1000; exit }' seen.txt; }
  after() { awk -v T="$2" -v WHAT="$1" -f /rvg/hwsim-traced.awk "$TRACE/trace"; }
  before() { awk -v T="$2" -v WHAT="$1" -v LAST=1 -f /rvg/hwsim-traced.awk "$TRACE/trace"; }
  less() { awk -v a="$1" -v b="$2" 'BEGIN { printf "%.1f", a - b }'; } # less A B: how much later A is than B
  tells() { # tells SINCE: all there is about a case that isn't as it should be
    iw dev "$W0" info | grep -E 'channel|type' | sed 's/^/RH   now: /'; iw dev "$W0" link | grep -E 'freq|^Not' | sed 's/^/RH   now: /'
    awk -v t="$1" -v w=" $W0[ :]" '$1 * 1000 >= t && $0 ~ w { $1 = int($1 * 1000 - t) " ms"; print "RH   iw: " substr($0, 1, 110) }' seen.txt | sed -E 's/([0-9a-f]{2}:){5}[0-9a-f]{2}/-/g' | tail -40
    journalctl -u "awdl$N0" -o short-unix | awk -v t="$1" '$1 * 1000 >= t { $1 = int($1 * 1000 - t) " ms"; $2 = $3 = ""; print "RH   service: " substr($0, 1, 200) }' | tail -20
    journalctl -k -o short-unix | awk -v t="$1" -v w="$W0:" '$1 * 1000 >= t && index($0, w) { $1 = int($1 * 1000 - t) " ms"; print "RH   kernel: " substr($0, 1, 160) }' | sed -E 's/([0-9a-f]{2}:){5}[0-9a-f]{2}/-/g' | tail -20; }
  under() { awk -v a="$1" -v b="$2" 'BEGIN { exit !(a <= b) }'; }
  # ended SINCE: H is when the group owner had stopped, and D when both of the link's interfaces were deleted after that
  ended() { H='' D=''; read -r H D < <(awk -v T="$1" -v P="$P0" -v O="rvg-awdl$N0" -v BOTH=1 -f /rvg/hwsim-stopped.awk "$TRACE/trace"); }
  # fresh SINCE: the VM was told since then that the link is away for a moment, and after that that it is back
  fresh() { awk -v t="$1" '/^TRY (away|back|on|off) / && $3 >= t { if ($2 == "away") a = 1; b = a && $2 == "back" } END { exit !b }' stay.txt; }
  # clear SINCE UNTIL: no group owner of the link's was begun between the two
  clear() { local k; k=$(after "rdev_start_ap: $P0," "$1"); [ -z "$k" ] || under "$2" "$k"; }
  words() { awk -v t="$1" '/^TRY (away|back|on|off) / && $3 >= t { printf "%s%s after %d ms", n++ ? ", " : "", $2, $3 - t }' stay.txt; } # what the VM was told since
  # moved WHAT ADDRESS COMMAND...: the computer goes to the access point at ADDRESS with the link on the card
  moved() {
    was=$1 m=$2; shift 2; n=$(over) t=$(ms); "$@" > /dev/null; for k in $(seq 1 400); do [ "$(at)" = "$m" ] && [ -n "$(after "rdev_auth: $P0," "$t")" ] && break; sleep 0.1; done; for k in $(seq 1 20); do [ "$(at)" = "$m" ] && break; sleep 0.1; done; is "$was: the computer goes there" [ "$(at)" = "$m" ]; sleep 2
    a=$(after "rdev_auth: $P0," "$t"); e=$(before cfg80211_scan_done "${a:-0}") b=$(before "rdev_scan: $P0" "${e:-0}"); under "$t" "${b:-0}" || b= e=
    ended "${e:-$t}"; h=$H; rh "$was: a search after ${b:+$(less "$b" "$t")} ms, over after ${e:+$(less "$e" "$t")}, the first step after ${a:+$(less "$a" "$t")}, the group owner's end after ${h:+$(less "$h" "$t")}; the VM: $(words "$t")"
    [ -n "$a" ] && [ -n "$h" ] && [ -n "$D" ] || { bad "$was: no time of it"; grep -E 'rdev_(st|del|add)|LOST| mark ' "$TRACE/trace" | tail -20 | cut -c1-150 | sed 's/^/RH   trace: /'; ls "$TRACE/events/cfg80211" | grep -E 'del_(virt|int)' | sed 's/^/RH   /'; return; }
    rh "$was: both interfaces were gone $(less "$D" "$h") ms after the group owner, $(less "$a" "$D") before the first step"; is "$was: and at most 500 ms after the first sign" under "$(less "$D" "${e:-$a}")" 500
    k=$a; under "$h" "$a" || k=$h; is "$was: no group owner came again before the first step" clear "$h" "$k"
    if [ -n "$e" ]; then echo "$(less "$a" "$h")" >> ahead.txt; rh "$was: the group owner's end came $(less "$h" "$e") ms after the search was over, $(less "$a" "$h") before the first step, which came $(less "$a" "$e") after the search"
    else rh "$was: with no search before it, the group owner's end came $(less "$h" "$a") ms after the first step"; fi; is "$was: at most 100 ms after the first sign" under "$(less "$h" "${e:-$a}")" 100
    for k in $(seq 1 60); do fresh "$t" && break; sleep 0.1; done; is "$was: the VM's link was away and is back, and it was never told that it ended" eval '[ "$(over)" = "$n" ] && fresh "$t"'
    is "$was: the connection stays, and was let in" eval '[ "$(at)" = "$m" ] && into'; sleep 4; is "$was: and both stay" eval '[ "$(over)" = "$n" ] && [ "$(at)" = "$m" ] && has'; }
  rh "case 24: a computer that goes to another access point of its network"; hears "$P1" -60; hears "$P2" -98
  sup "$W1" $'mode=2\nfrequency=5180\ndisable_ht=1\ndisable_vht=1\ndisable_he=1'; sup "$W2" $'mode=2\nfrequency=5220\ndisable_ht=1\ndisable_vht=1\ndisable_he=1'; sleep 3; sup "$W0" $'scan_ssid=1\nbgscan="simple:4:-60:3600"'
  for k in $(seq 1 150); do on "$W0" && break; sleep 0.2; done; is "case 24: the computer is at the better one" [ "$(at)" = "$(mac "$W1")" ]; sleep 1; stays "case 24"; sleep 5
  swaps() { hears "$P1" "$1"; hears "$P2" "$2"; }; : > ahead.txt; for c in 1 2 3; do
    moved "case 24, to the one it hears better now, $c" "$(mac "$W2")" swaps -98 -60; moved "case 24, and back, $c" "$(mac "$W1")" swaps -60 -98
  done
  sort -n ahead.txt | tr '\n' ' ' | sed 's/^/RH   ms from the group owner'"'"'s end to the first step, after a search: /'; echo; n=$(awk '$1 > 0' ahead.txt | wc -l); is "case 24: the group owner was gone before the first step in $n of $(wc -l < ahead.txt)" [ "$n" = 6 ]
  hears "$P2" -60; sleep 6; for c in 1 2 3; do moved "case 24, told to by hand, $c" "$(mac "$W2")" ctl "$W0" roam "$(mac "$W2")"; moved "case 24, and back by hand, $c" "$(mac "$W1")" ctl "$W0" roam "$(mac "$W1")"; done
  moved "case 24, to the one it is on" "$(mac "$W1")" ctl "$W0" roam "$(mac "$W1")"; is "case 24: and nothing is held against the card" eval '! grep -qE "${TAB}(lost|hung)${TAB}" "$KEPT"'
  rh "case 25: a computer that hears its access point badly, and no better one"; hears "$P2" -99; ip link set "$W2" down; t=$(ms) n=$(over) m=$(at); hears "$P1" -98; sleep 40; hears "$P1" -60; sleep 6
  rh "case 25: the VM: $(words "$t")"; k=$(awk -v t="$t" '/^TRY away/ && $3 >= t' stay.txt | wc -l); is "case 25: the link left for $k searches in 40 s" [ "$k" -ge 3 ]; is "case 25: the VM was never told that it ended" [ "$(over)" = "$n" ]
  awk -v t="$t" '/^TRY away/ && $3 >= t { a = $3 } /^TRY back/ && a { print $3 - a; a = 0 }' stay.txt | sort -n > without.txt; tr '\n' ' ' < without.txt | sed 's/^/RH   ms without the link for each: /'; echo; is "case 25: at most a second each time" eval '[ -s without.txt ] && [ "$(tail -1 without.txt)" -le 1000 ]'
  awk -v w=" $W0[ :]" -v t="$t" '$0 ~ w && $1 * 1000 >= t { if (/scan started/) a = $1; if (/scan (finished|aborted)/ && a) { printf "%d ", ($1 - a) * 1000; a = 0 } }' seen.txt | sed 's/^/RH   ms for each search: /'; echo
  is "case 25: and the connection stays" [ "$(at)" = "$m" ]; tells "$t"
  rh "case 27: the same while a file goes"; parts; leaves27() { journalctl -u "awdl$N0" -o short-unix | awk -v t="$1" '$1 * 1000 >= t && /alone again/' | wc -l; }
  ip link set "$W2" up; hears "$P2" -99; /rvg/reims-vgpu-awdl-radio-try file "/run/awdl/$N0" "$N3" 36 80 > file.txt 2>&1 & F=$!; for k in $(seq 1 100); do grep -q 'moved: Some(36)' file.txt && break; sleep 0.1; done; is "case 27: a file goes on the connection's channel" grep -q 'moved: Some(36)' file.txt; sleep 2
  t=$(ms); hears "$P1" -98; sleep 30; k=$(leaves27 "$t"); c=$(awk -v t="$t" -v w=" $W0[ :]" '$0 ~ w && /scan finished/ && $1 * 1000 >= t' seen.txt | wc -l)
  is "case 27: the link leaves for a moment after each search of the computer's, $k times after $c, and nobody ends one" eval '[ "$k" -ge 2 ] && [ "$k" -le "$c" ] && [ -z "$(told_next "scan aborted" "$t")" ]'; is "case 27: the file goes on" kill -0 $F
  t=$(ms) m=$(mac "$W2"); hears "$P2" -60; for k in $(seq 1 400); do [ "$(at)" = "$m" ] && break; sleep 0.1; done; is "case 27: the computer goes to a better access point" [ "$(at)" = "$m" ]; sleep 2
  a=$(after "rdev_auth: $P0," "$t"); e=$(before cfg80211_scan_done "${a:-0}"); ended "${e:-$t}"; h=$H; rh "case 27: the group owner's end came ${a:+${h:+$(less "$a" "$h")}} ms before the first step, and ${e:+${h:+$(less "$h" "$e")}} after the search"; is "case 27: before the first step, with none between" eval '[ -n "$a" ] && [ -n "$h" ] && under "$h" "$a" && clear "$h" "$a"'; is "case 27: and both interfaces at most 500 ms after the search" eval '[ -n "$D" ] && under "$(less "$D" "${e:-$a}")" 500'
  is "case 27: the link is back" eval 'ip link show "rvg-awdlmon$N0" > /dev/null 2>&1'; is "case 27: the file still goes" kill -0 $F; tells "$t" > tells.txt; [ $red = 0 ] || cat tells.txt
  for k in $(seq 1 900); do kill -0 $F 2> /dev/null || break; sleep 0.1; done; kill $F 2> /dev/null; wait $F; k=$?; sed 's/^/RH   /' file.txt; is "case 27: the file went to its end" [ "$k" = 0 ]
  k=$(sed -nE '$s/.*still: ([0-9]+) ms.*/\1/p' file.txt); is "case 27: and never stood still for more than 2 s, but ${k:-?} ms at most" [ "${k:-9999}" -le 2000 ]
  hears "$P1" -60; hears "$P2" -99; ip link set "$W2" down; for k in $(seq 1 300); do [ "$(at)" = "$(mac "$W1")" ] && break; sleep 0.2; done; stays "case 27, back at the first"; sleep 3
  rh "case 26: the access point goes to another channel"
  for c in "5220 10" "5745 5" "5180 3"; do
    f=${c% *} was="case 26, to $f MHz after ${c#* } beacons"; n=$(over) t=$(ms); ctl "$W1" chan_switch "${c#* }" "$f" > /dev/null; for k in $(seq 1 100); do iw dev "$W0" info | grep -q "($f MHz)" && break; sleep 0.1; done; sleep 2
    is "$was: the computer goes with it" eval 'iw dev "$W0" info | grep -q "($f MHz)" && on "$W0"'; a=$(after "cfg80211_ch_switch_started_notify: netdev:$W0(" "$t") b=$(after "cfg80211_ch_switch_notify: netdev:$W0(" "$t"); ended "$t"; h=$H
    rh "$was: told after ${a:+$(less "$a" "$t")} ms, there after ${b:+$(less "$b" "$t")}, the group owner's end after ${h:+$(less "$h" "$t")}; the VM: $(words "$t")"
    is "$was: the group owner's end came at most 100 ms after the word" eval '[ -n "$a" ] && [ -n "$h" ] && under "$a" "$h" && under "$(less "$h" "$a")" 100'; is "$was: and both interfaces were gone at most 500 ms after it" eval '[ -n "$D" ] && under "$(less "$D" "$a")" 500'
    is "$was: before the computer went, and no group owner came until it was there" eval '[ -n "$b" ] && under "$h" "$b" && clear "$h" "$b"'
    for k in $(seq 1 60); do fresh "$t" && break; sleep 0.1; done; is "$was: the VM's link was away and is back, and it was never told that it ended" eval '[ "$(over)" = "$n" ] && fresh "$t"'; sleep 4; is "$was: both stay" eval '[ "$(over)" = "$n" ] && on "$W0" && into && has'; tells "$t"
  done
  parts; kill "$E"; journalctl -u "awdl$N0" -o cat | grep 'alone again' | sort | uniq -c | sed 's/^/RH   /'; for k in "$W0" "$W1" "$W2"; do ctl "$k" terminate > /dev/null; done
  systemctl stop "awdl$N0.socket" "awdl$N0.service"; rm -f /run/awdl/* "$KEPT"
}

ends() { # case 29: a VM leaves the link as a search of the computer's ends, beside a program that keeps the card's lock busy, a little earlier or later each time
  rh "case 29: the link ends as a search does"; cards 2 1; nmcli device set "$W0" managed no; ip link set "$W0" up; service "$N0"; asks > /dev/null; dmesg -C
  local n=${ROUNDS:-150} k all=0
  # Not by an interface of the card's: the service leaves the card to another program's.
  while :; do iw dev "$W0" set power_save on; ip link add x0 type dummy && ip link del x0; iw dev "$W0" set power_save off; done > /dev/null 2>&1 & local L=$!
  for k in $(seq 1 "$n"); do
    hold "$N0"; iw dev "$W0" scan trigger freq 2412 2> /dev/null; sleep "$(awk "BEGIN{print 0.06 * $k / $n}")"; kill -9 "$H"; wait "$H" 2> /dev/null
    for _ in $(seq 1 100); do ip -o link | grep -q "rvg-awdlmon$N0" || break; sleep 0.05; done; dmesg | grep -q 'WARNING.*teardown_sdata' && all=$((all + 1)) && dmesg -C
  done
  kill "$L"; wait "$L" 2> /dev/null; ip link del x0 2> /dev/null
  # NetworkManager looks at each of the thousands that came and went, and knows no card of the next case until it is through.
  ip link add last type dummy; for k in $(seq 1 1200); do nmcli -t -f DEVICE device | grep -qx last && break; sleep 0.5; done; ip link del last; rh "case 29: NetworkManager was $((k / 2)) s behind"
  is "case 29: the kernel had nothing to warn of as the interfaces went ($all times of $n)" [ "$all" = 0 ]; journalctl -u "awdl$N0" -o cat | grep -c 'alone again' | sed 's/^/RH   links that ended: /'
}

downs() { # case 31: another program takes the group owner down while the VM sends, beside the computer's connection. The kernel gives each frame that comes after that to the driver with no interface, and iwlmvm crashes at one, as read (src/owner.rs)
  # A made-up card can't show such a frame: its driver has queues for each interface (QUEUE_CONTROL), and mac80211 drops a frame of none before such a driver. Unit tests hold the question, and this that the link ends well and the connection stays.
  local k n was r F G; rh "case 31: another program takes the group owner down"; cards 2 3; network "$W1" theirs 36 a; service "$N0"; service "$N2"; join "$W0" || bad "case 31: no connection"; is "case 31: the card can" asks; was=$(warned31)
  # The interface in the frame's own words for the driver (struct ieee80211_tx_info, control.vif): 24 bytes into them, and they are 40 into the sk_buff.
  mountpoint -q $TRACE || mount -t tracefs none $TRACE; echo 'p:rvgtx mac80211_hwsim:mac80211_hwsim_tx vif=+64(%dx):x64' > $TRACE/kprobe_events && echo 1 > $TRACE/events/kprobes/rvgtx/enable || bad "case 31: no probe"
  sent31() { grep -cE 'rvgtx:.*vif=0x[0-9a-f]{16}$' $TRACE/trace; }
  for r in 1 2 3 4; do
    echo > $TRACE/trace; try node "/run/awdl/$N0" one 60 > one.txt 2>&1 & F=$!; try node "/run/awdl/$N2" two 60 > two.txt 2>&1 & G=$!
    for k in $(seq 1 300); do [ "$(sent31)" -gt 400 ] && break; sleep 0.1; done; ip link set "rvg-awdl$N0" down; sleep 1; n=$(sent31); rh "case 31, round $r: the card's driver had $n frames"
    is "case 31, round $r: the VM sent" [ "$n" -gt 200 ]; kill "$F" "$G" 2> /dev/null; wait "$F" "$G" 2> /dev/null
    for k in $(seq 1 100); do ip -o link | grep -q "rvg-awdl$N0" || break; sleep 0.1; done; is "case 31, round $r: the link is off the card" eval '! ip -o link | grep -q "rvg-awdl$N0"'; is "case 31, round $r: the connection stays" on "$W0"
  done; echo 0 > $TRACE/events/kprobes/rvgtx/enable; echo > $TRACE/kprobe_events
  is "case 31: the kernel complains of nothing" [ "$(warned31)" = "$was" ]
  nmcli --wait 10 connection delete id theirs > /dev/null; systemctl stop "awdl$N0.socket" "awdl$N0.service" "awdl$N2.socket" "awdl$N2.service"; rm -f /run/awdl/*
}
warned31() { journalctl -k -b -o cat | grep -ciE 'warning|bug:|oops|call trace'; }

rh "guest up: $(uname -r), $(systemctl --version | head -1), NetworkManager $(systemctl is-active NetworkManager)"
ip link add cable type dummy && ip link set cable up && ip address add 198.51.100.2/24 dev cable && ip route add default via 198.51.100.1
mkdir -p /var/lib/private; mount -t tmpfs -o mode=700 tmpfs /var/lib/private # the machine's own is root's, which the guest's root can't read
iw reg set US; mkdir -p /run/awdl; chmod 755 /run/awdl /rvg; chmod 755 /rvg/reims-vgpu-awdl-radio*
nmcli --wait 5 connection add save no type wifi con-name mine autoconnect no ssid rvg-made-up wifi-sec.key-mgmt wpa-psk wifi-sec.psk made-up-word \
  ipv4.method manual ipv4.addresses 192.0.2.2/29 ipv4.never-default yes ipv6.method disabled > /dev/null
if [ -e just-guard ]; then guard; finish; exit; fi
if [ -e just-ends ]; then ends; downs; finish; exit; fi
if [ -e just-downs ]; then downs; finish; exit; fi
if [ -e just-joins ] || [ -e just-joined ]; then joins; finish; exit; fi
if [ -e just-unshown ]; then unshown; finish; exit; fi
if [ -e just-roams ]; then roams; finish; exit; fi
if [ -e just-elsewhere ]; then cards 2 3; service "$N0"; elsewhere; finish; exit; fi
cards 2
nobody /rvg/reims-vgpu-awdl-radio --check; is "a plain user is told that the card can" [ $? = 0 ]
sysctl -qw net.ipv4.conf.all.rp_filter=0 # the least any interface has: the node that means harm is to find that it isn't this which stops it
systemctl reset-failed; look > before.txt; rh "loaded before: $(lsmod | grep -cE "^($SHUTS) ") of the 3 modules that shut an interface"
service "$N0"; service "$N1"

KEPT=/var/lib/private/awdl$N0/cards
rh "case 0: a card nobody tried"; is "case 0: the card can" asks; is "case 0: and that is kept" grep -q '	alone	' "$KEPT"; sed 's/^/RH   /' "$KEPT"; same "case 0"
is "case 0: a second question tries nothing" [ "$(asks > /dev/null; journalctl -u "awdl$N0" -o cat | grep -c 'is tried once')" = 1 ]

t=$(date +%s%N); try ask "/run/awdl/$N1" > ask.txt; t=$((($(date +%s%N) - t) / 1000000)); sed 's/^/RH   /' ask.txt
is "case 0: a guest on a card nobody tried is told at once that it is busy ($t ms)" eval "grep -q 'Some(Busy)' ask.txt && [ $t -lt 1000 ]"
for k in 1 2 3 4 5 6 7 8; do sleep 1; try ask "/run/awdl/$N1" | grep -q 'Some(Joined' && break; done; is "case 0: and has it once it asks again, after $k s" [ "$k" -lt 8 ]; same "case 0, the second card"
rh "case 1: two guests on two cards"
try talk "/run/awdl/$N0" "/run/awdl/$N1" > talk.txt 2>&1 & T=$!
sleep 3; p=$(pid "$N0"); c=$(sed -n 's/^CapEff:[[:space:]]*//p' "/proc/$p/status"); u=$(awk '/^Uid/{print $2}' "/proc/$p/status")
is "the service has the one right left (rights $c, user $u)" [ "$c" = 0000000000001000 -a "$u" != 0 ]
nmcli -t -f DEVICE,TYPE,STATE device | sed 's/^/RH   /'; iw dev | grep -E 'Interface|type|channel' | sed 's/^/RH   /'
wait $T; r=$?; sed 's/^/RH   /' talk.txt; well "case 1: every frame went as it should" $r; same "case 1"
is "case 1: a frame longer than the kernel takes is told of" logged "longer than the kernel takes, the first of 2319 bytes"; is "case 1: and all are counted once the guest is gone" logged "left out: .* 5 longer than the kernel takes, 0 not sent"
try node "/run/awdl/$N0" one 40 > one.txt 2>&1 & T=$!; sleep 2; try node "/run/awdl/$N1" two 38 > two.txt 2>&1; r=$?; wait $T; r=$((r + $?)); sed 's/^/RH   /' one.txt two.txt
is "case 1: two whole nodes, each its own program" [ $r = 0 ]; same "case 1, the nodes"
rh "loaded after: $(lsmod | grep -cE "^($SHUTS) ") of the 3"
/rvg/reims-vgpu-awdl-radio-try reach "/run/awdl/$N0" "$N0" "$N1" 198.51.100.2 > reach.txt 2>&1; r=$?; sed 's/^/RH   /' reach.txt; is "case 1: no node reaches the host" [ $r = 0 ]; same "case 1, the node that means harm"
is "case 1: a session is declined, and counted" logged "block acknowledgement was asked for 2 times, 1 of them by another network's address, 2 declined"
/rvg/reims-vgpu-awdl-radio-try moves "/run/awdl/$N0" "$N0" "$N1" > moves.txt 2>&1; r=$?; sed 's/^/RH   /' moves.txt; is "case 1: the radio goes where a Mac is most, waits there for an offer's answer, and comes back" [ $r = 0 ]; is "case 1: the log says at which rate a node's presence came" logged "said of themselves: .* by older rate 6"
is "case 1: and what the transfer was like" logged "a transfer over the direct link: [1-9][0-9]* ms, .* in [1-9][0-9]* frames, .* of 16 slots, [1-9][0-9]* in the mean, with [1-9]"; journalctl -u "awdl$N0" -o cat | grep -E "sent: |data heard|of themselves|a transfer over" | tail -5 | sed "s/^/RH   /"; same "case 1, the radio that moves"
try flood "/run/awdl/$N0" "/run/awdl/$N1" > flood.txt 2>&1; r=$?; sed 's/^/RH   /' flood.txt; is "case 1: a guest that sends all it can" [ $r = 0 ]; same "case 1, the guest that sends all it can"
may() { try ask "/run/awdl/$N0" 2>&1 | tee -a may.txt | grep '^TRY may:'; }; : > may.txt; ALONE=$(may); same "case 1, one that asks"; hold "$N0" 6; BESIDE=$(may); sed 's/^/RH   /' may.txt
is "case 1: a guest that starts while another has the link is told of the same channels as one that starts alone" [ -n "$ALONE" -a "$BESIDE" = "$ALONE" ]; is "case 1: and the first keeps it" eval '! grep -q "^TRY ended" hold.txt'; kill "$H"; wait "$H" 2> /dev/null; same "case 1, a second guest"
if [ -e wireless-tests ]; then
  chmod 755 wireless-tests; RVG_AWDL_SERVICES="/run/awdl/$N0 /run/awdl/$N1" nobody ./wireless-tests --ignored --exact awdl::tests::two_guests_meet_over_two_cards > tests.txt 2>&1
  grep -q '^test result: ok. 1 passed' tests.txt && ok "case 1: two devices of reims-wlan's meet" || { bad "case 1: two devices of reims-wlan's do not meet"; tail -20 tests.txt; }; same "case 1, the devices"
fi

rh "case 2: the VM's process is killed"; hold "$N0"; kill -9 $H; wait $H 2> /dev/null; same "case 2"
rh "case 3: the service is killed with -9"; hold "$N0"; kill -9 "$(pid "$N0")"; told "case 3"
rh "case 4: a guest right after that"; hold "$N0"; systemctl stop "awdl$N0.service"; told "case 4, the service stopped"; systemctl reset-failed; same "cases 3 and 4"
rh "case 5: someone deletes an interface"; hold "$N0"; iw dev "rvg-awdl$N0" del; told "case 5"; same "case 5"
systemctl stop "awdl$N0.service"; is "case 5: the card is to be tried before the next link" grep -q "${TAB}alone${TAB}0${TAB}due${TAB}" "$KEPT"; n=$(journalctl -u "awdl$N0" -o cat | grep -c 'is tried once')
is "case 5: which the next service does" asks; is "case 5: and keeps" grep -q "${TAB}alone${TAB}0${TAB}-${TAB}" "$KEPT"; is "case 5: a second question tries nothing" [ "$(asks > /dev/null; journalctl -u "awdl$N0" -o cat | grep -c 'is tried once')" = $((n + 1)) ]; same "case 5, the try"
rh "case 6: the VM's process stands still"; hold "$N0"; kill -STOP $H; sleep 5; is "case 6: the interfaces stay" ip link show "rvg-awdlmon$N0"; kill -CONT $H; sleep 1; is "case 6: the guest goes on" kill -0 $H; kill -9 $H; wait $H 2> /dev/null; same "case 6"
rh "case 7: Wi-Fi is switched off"; hold "$N0"; nmcli radio wifi off; told "case 7"; try ask "/run/awdl/$N0"; nmcli radio wifi on; sleep 5; same "case 7"
rh "case 8: the service ends by itself"; sleep 32; is "case 8: no service runs with no guest" [ "$(systemctl is-active "awdl$N0.service")" = inactive ]; hold "$N0"; ok "case 8: and starts again"; kill -9 $H; wait $H 2> /dev/null; same "case 8"

rh "case 8: a card that hung once"; systemctl stop "awdl$N0.service"; sed -i 's/	alone	/	hung	/' "$KEPT"; is "case 8: is not to be used" eval '! asks'; is "case 8: nor by a guest" grep -q 'Some(Refused)' <(try ask "/run/awdl/$N0")
systemctl stop "awdl$N0.service"; sed -i "s/${TAB}[^${TAB}]*\$/${TAB}another start/" "$KEPT"; is "case 8: nor once the computer started again" eval '! asks'
systemctl stop "awdl$N0.service"; rm -f "$KEPT"; same "case 8, the card that hung"

rh "case 9: beside a connection on channel 36"; network "$W1" theirs 36 a; is "case 9: the card has a connection" join "$W0"
look > before.txt; is "case 9: a try beside it" asks; is "case 9: the connection stood it" on "$W0"; same "case 9, the try"
systemctl stop "awdl$N0.service"; rm -f "$KEPT"; asks > /dev/null & A=$!; sleep 1.5; cut -f2- "$KEPT" | sed 's/^/RH   /'; is "case 9: a try is written down as it begins" grep -q '	trying	' "$KEPT"; systemctl stop "awdl$N0.service"; wait $A; is "case 9: and is none once the service is stopped" grep -q '	untried	0	-	' "$KEPT"
sed -i "s/untried${TAB}0${TAB}-\\(.*\\)${TAB}[^${TAB}]*\$/untried${TAB}0${TAB}trying\\1${TAB}another start/" "$KEPT"; is "case 9: a card with which the computer went down once is left alone" eval '! asks'; same "case 9, the tries"
for k in 1 2; do # the link ends by itself during a try: nothing is found out about the card's frames
  systemctl stop "awdl$N0.service"; [ $k = 2 ] || rm -f "$KEPT"; asks > silent.txt & A=$!; sleep 1.5; try ask "/run/awdl/$N0" > ask.txt; iw dev "rvg-awdl$N0" del; is "case 9: a try whose link ends by itself is no yes, time $k" eval '! wait $A'; sed 's/^/RH   /' silent.txt
  is "case 9: a guest that asks during it is told the plan" grep -q 'May(Plan.*ht: \[188' ask.txt; is "case 9: and that is counted, $k" grep -q "${TAB}mute${TAB}$k${TAB}" "$KEPT"
  n=$(journalctl -u "awdl$N0" -o cat | grep -c 'is tried once'); is "case 9: a question right after has a no" eval '! asks'; is "case 9: and tries nothing" [ "$(journalctl -u "awdl$N0" -o cat | grep -c 'is tried once')" = "$n" ]
done
is "case 9: that is in the log" eval 'journalctl -u "awdl$N0" -o cat | grep -q "left alone until the computer starts again"'; same "case 9, the card that says nothing"
systemctl stop "awdl$N0.service"; rm -f "$KEPT"; is "case 9: and the card can again" asks
hold "$N0"; iw dev | grep -E 'Interface|type|channel' | sed 's/^/RH   /'; sleep 5
is "case 9: the connection stays" on "$W0"; grep -o 'channel: [0-9]*' hold.txt; kill -9 $H; wait $H 2> /dev/null; same "case 9"
hold "$N0" 44; is "case 9: a guest that was told of 44 starts on 6 beside a connection elsewhere" grep -q 'channel: 6' hold.txt; is "case 9: and the connection stays" on "$W0"; kill -9 $H; wait $H 2> /dev/null; same "case 9, a guest told of 44"
hold "$N0"; kill -9 "$(pid "$N0")"; told "case 9"; systemctl reset-failed; same "case 9, the service killed"; is "case 9: and the connection stays" on "$W0"
nmcli --wait 10 connection delete id theirs > /dev/null; network "$W1" theirs 149 a; is "case 9: the network is on channel 149" join "$W0"
hold "$N0"; is "case 9: the link shares its channel" grep -q 'channel: 149' hold.txt; is "case 9: the connection stays there" on "$W0"; kill -9 $H; wait $H 2> /dev/null
sleep 1; look > before.txt; try as "/run/awdl/$N0" "$(cat /sys/class/net/"$W1"/address)" > as.txt 2>&1; r=$?; sed 's/^/RH   /' as.txt; is "case 9: no guest takes the access point's place, or writes to it" [ $r = 0 ]; same "case 9, the access point's address"
hold "$N0" 6; is "case 9: but not for a guest that knows channel 6 alone" grep -q 'channel: 6' hold.txt; kill -9 $H; wait $H 2> /dev/null; is "case 9: and one that starts there is told of 149, and that it can stay there" grep -q 'May(Plan { channels: Channels(66)' <(try ask "/run/awdl/$N0")
nmcli --wait 10 connection delete id theirs > /dev/null
systemctl stop "awdl$N0.socket" "awdl$N1.socket" "awdl$N0.service" "awdl$N1.service" 2> /dev/null; is "case 9: the sockets go with their units" [ -z "$(ls /run/awdl)" ]; rm -f /run/awdl/*

# The kernel takes no group owner beside an access point on a made-up card, so the node has a card of its own.
rh "case 12: a file goes on the connection's channel"; cards 2 3; service "$N0"; is "case 12: the card can" asks; network "$W1" theirs 36 a; is "case 12: the card has a connection" join "$W0"; look > before.txt
/rvg/reims-vgpu-awdl-radio-try moves "/run/awdl/$N0" "$N0" "$N2" 36 > moves.txt 2>&1; r=$?; sed 's/^/RH   /' moves.txt; is "case 12: the radio goes to the connection's channel while data flows with a node that is there, waits there for an offer's answer, and comes back" [ $r = 0 ]
is "case 12: and the connection stays" on "$W0"; same "case 12"
rh "case 14: the host looks for networks while a file goes"; look > before.txt; iw event > seen.txt & E=$!
ends() { sed -nE "s/^$W0 .*scan (finished|aborted).*/\1/p" seen.txt | tr '\n' ' '; } # how each of the host's searches ended
begun() { grep -c "^$W0 .*scan started" seen.txt; }
# Begins a search and says how that very one ended. The card has one at a time, so its end is the first after its beginning, whatever else searches; beside a file one takes over 10 s.
search() {
  local n k e=""; for k in $(seq 1 300); do n=$(begun); iw dev "$W0" scan trigger "$@" > /dev/null 2>&1 && break; sleep 0.1; done
  for k in $(seq 1 600); do
    e=$(awk -v w="$W0 " -v n="$n" 'index($0, w) != 1 { next } /scan started/ { s++ } s > n && /scan (finished|aborted)/ { print(/scan aborted/ ? "aborted" : "finished"); exit }' seen.txt); [ -z "$e" ] || break; sleep 0.1
  done; echo "$e"
}
/rvg/reims-vgpu-awdl-radio-try file "/run/awdl/$N0" "$N2" 36 70 > file.txt 2>&1 & F=$!; for k in $(seq 1 100); do grep -q 'moved: Some(36)' file.txt && break; sleep 0.1; done; sleep 1
for k in 1 2 3; do is "case 14: a connected computer's search $k goes through" [ "$(search)" = finished ]; done
is "case 14: one that looks for a network by name goes through" [ "$(search ssid rvg-made-up)" = finished ]; is "case 14: the connection stays" on "$W0"
is "case 14: the file still goes" kill -0 $F
wait $F; r=$?; sed 's/^/RH   /' file.txt; is "case 14: the file went" [ $r = 0 ]; is "case 14: after the file the host searches as ever" [ "$(search)" = finished ]; rh "the searches: $(ends)"
hold "$N0"; nmcli --wait 10 connection down id mine > /dev/null; told "case 14, the host leaves its network, where a file would break off"; is "case 14: and is back on it at the first try" nmcli --wait 15 connection up id mine ifname "$W0" > /dev/null
is "case 14: none was ended" eval '! logged "the host.s searches stopped"'
nmcli --wait 10 connection down id mine > /dev/null; sleep 16; /rvg/reims-vgpu-awdl-radio-try file "/run/awdl/$N0" "$N2" 36 60 > file.txt 2>&1 & F=$!; sleep 17; for k in $(seq 1 200); do grep -q 'moved: Some(36)' file.txt && break; sleep 0.1; done; sleep 1
search > none.txt; is "case 14, on no network: one that begins right after another is stopped" [ "$(search)" = aborted ]; is "case 14, on no network: and the one after it" [ "$(search)" = aborted ]
is "case 14, on no network: one that looks for a network by name goes through" [ "$(search ssid rvg-not-there)" = finished ]; wait $F; sed 's/^/RH   /' file.txt; rh "the searches: $(ends)"
nmcli --wait 15 connection up id mine ifname "$W0" > /dev/null; kill $E; is "case 14: that is in the log" logged "the host's searches stopped: [2-9]"; same "case 14"
rh "case 12: a connection on 44, where the node is on no channel but 6 until the radio has found it"; nmcli --wait 10 connection delete id theirs > /dev/null; network "$W1" theirs 44 a; is "case 12: the card has a connection on 44" join "$W0"; look > before.txt
/rvg/reims-vgpu-awdl-radio-try moves "/run/awdl/$N0" "$N0" "$N2" 44 > moves.txt 2>&1; r=$?; sed 's/^/RH   /' moves.txt; is "case 12: the radio meets the node on 6, and shares 44 with the connection while data flows" [ $r = 0 ]
is "case 12: and the connection on 44 stays" on "$W0"; same "case 12, on 44"
nmcli --wait 10 connection delete id theirs > /dev/null; elsewhere
nmcli --wait 10 connection delete id theirs > /dev/null; systemctl stop "awdl$N0.socket" "awdl$N0.service"; rm -f /run/awdl/*

rh "case 10: a card with one channel"; cards 1; nobody /rvg/reims-vgpu-awdl-radio --check --card "$N0"
service "$N0"; is "case 10: no place with no connection" grep -q 'Some(Busy)' <(try ask "/run/awdl/$N0")
network "$W1" theirs 6 bg; is "case 10: the card has a connection" join "$W0"; sleep 1 # just after a join it can't be tried yet
is "case 10: the card can" asks; hold "$N0"; is "case 10: the link shares channel 6" grep -q 'channel: 6' hold.txt
nmcli --wait 10 connection delete id theirs > /dev/null; network "$W1" other 11 bg; told "case 10, the network moves to channel 11"
is "case 10: the connection comes back there" join "$W0"; is "case 10: with no interface of ours" [ -z "$(ip -o link | grep rvg-awdl)" ]
is "case 10: and no place beside it" grep -q 'Some(Busy)' <(try ask "/run/awdl/$N0")
nmcli --wait 10 connection delete id other > /dev/null; systemctl stop "awdl$N0.socket" "awdl$N0.service"; rm -f /run/awdl/*

# The kernel takes the world's rules as a card abroad has them: above channel 14 it may only listen, but on a channel where an access point is heard.
rh "case 11: beside a connection of 80 MHz on channel 149"; cards 2; service "$N0"; KEPT=/var/lib/private/awdl$N0/cards
network "$W1" wide 149 a 80mhz; is "case 11: the card has a connection" join "$W0"; is "case 11: of 80 MHz" grep -q 'width: 80 MHz' <(iw dev "$W0" info)
abroad() { iw reg set 00; sleep 1; is "case 11: abroad it may begin to send on 149, and only listen next to it" [ "$(iw phy "$P0" channels | awk '/MHz \[/{c = $4} /No IR/{print c}' | grep -xE '\[(149|153|157|161)\]' | tr -d '\n')" = "[153][157][161]" ]; }
rh "case 11: the first try abroad"; look > before.txt; abroad; asks > wide.txt; is "case 11: the card can" [ $? = 0 ]; sed 's/^/RH   /' wide.txt "$KEPT"
is "case 11: its user is told which channel is left out" grep -q 'stays off channel 149, where the computer is connected' wide.txt; hold "$N0"; is "case 11: the link is on channel 6" grep -q 'channel: 6,' hold.txt
is "case 11: and that is in the log" logged "the direct link: It stays off channel 149"; kill -9 $H; wait $H 2> /dev/null; is "case 11: the connection stays" on "$W0"; same "case 11, abroad"
rh "case 11: the rules change under the link"; iw reg set US; sleep 1; hold "$N0"; is "case 11: at home the link shares channel 149" grep -q 'channel: 149' hold.txt; abroad; told "case 11, the link that is silent"
is "case 11: why is in the log" logged "leaves channel 149: It stays off channel 149 until"; hold "$N0"; is "case 11: the guest has the radio again on channel 6" grep -q 'channel: 6,' hold.txt; kill -9 $H; wait $H 2> /dev/null
iw reg set US; sleep 1; is "case 11: 149 is left out while the connection stays as it is" grep -q 'stays off channel 149 until' <(asks); hold "$N0"; is "case 11: for a guest too" grep -q 'channel: 6,' hold.txt; kill -9 $H; wait $H 2> /dev/null
again() { nmcli --wait 10 connection down id mine > /dev/null; asks > /dev/null; is "case 11: the connection ends and comes back" join "$W0"; }
again; hold "$N0" moves; is "case 11: and is shared after that" grep -q 'channel: 149' hold.txt; abroad
for k in $(seq 1 200); do grep -q '^TRY ended' hold.txt && break; sleep 0.1; done; is "case 11: a guest that takes a move is moved to channel 6, after about $((k * 100 - 100)) ms" grep -q '^TRY ended: Ok(Some(Moved(Served { channel: 6,' hold.txt; wait $H 2> /dev/null
rh "case 11: a try that says nothing on channel 149"; iw reg set US; sleep 1; again; systemctl stop "awdl$N0.service"; rm -f "$KEPT"; asks > silent.txt & A=$!; sleep 1.5; is "case 11: the try is on 149" grep -q 'channel 149 ' <(iw dev "rvg-awdl$N0" info); iw dev "rvg-awdl$N0" del
is "case 11: the card is tried on channel 6 before any verdict" wait $A; sed 's/^/RH   /' silent.txt "$KEPT"; is "case 11: and its user is told" grep -q 'stays off channel 149 until' silent.txt; is "case 11: nothing is held against it" grep -q "${TAB}beside${TAB}0${TAB}" "$KEPT"
hold "$N0"; is "case 11: the link is on channel 6 then" grep -q 'channel: 6,' hold.txt; kill -9 $H; wait $H 2> /dev/null; is "case 11: and the connection stays" on "$W0"
nmcli --wait 10 connection delete id wide > /dev/null

# Both ends of the connection are this machine's: what it sends itself goes by the air all the same, and not by its own table. Made-up
# cards share no air, so this shows when the guest's share changes and what is lost on the way to a card, not what a real card's air costs.
rh "case 13: the host uses its connection beside a guest that sends all it can"; systemctl stop "awdl$N0.socket" "awdl$N0.service"; rm -f /run/awdl/*; cards 2 3; service "$N0"; service "$N2"
for n in "$N0" "$N2"; do is "case 13: card $n can" nobody /rvg/reims-vgpu-awdl-radio --check --guests "/run/awdl/$n"; done
# Without a password: the made-up card's driver encrypts by itself, at times finds no room in a packet for it, with a warning of the kernel's, and drops the
# packet each time it is sent again. A download then stands still for good, whoever else is on the card, and more often on a busy machine.
KEY=(); nmcli connection modify --temporary id mine remove wifi-sec || bad "case 13: the profile"
network "$W1" theirs 6 bg; is "case 13: the card has a connection" join "$W0"
sysctl -qw net.ipv4.conf.all.accept_local=1; ip rule add pref 100 lookup local; ip rule add pref 10 iif lo to 192.0.2.1 lookup 201; ip rule add pref 10 iif lo to 192.0.2.2 lookup 202; ip rule del pref 0
ip route add 192.0.2.1 dev "$W0" src 192.0.2.2 table 201; ip route add 192.0.2.2 dev "$W1" src 192.0.2.1 table 202
sent() { cat /sys/class/net/"$W0"/statistics/tx_packets; }; n=$(sent); ping -q -c 5 -i 0.2 -W 2 192.0.2.1 | sed -n 's/^/RH   /; 4,5p'; is "case 13: what goes there goes by the card" [ $(($(sent) - n)) -ge 5 ]
look > before.txt; try beside "/run/awdl/$N0" "/run/awdl/$N2" 192.0.2.2 192.0.2.1 2>&1 | sed -u 's/^/RH   /'; r=${PIPESTATUS[0]}; well "case 13: the guest makes room, and the host's connection is as before" $r
is "case 13: and stays" on "$W0"; same "case 13"

finish
