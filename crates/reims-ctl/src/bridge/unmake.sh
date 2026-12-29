# Takes the bridge $1 that make.sh made out of NetworkManager, for `reims-ctl bridge remove`, which
# runs it as root at the user's terminal (bridge.rs). The card is on its earlier connection again,
# or on one NetworkManager makes for it. Unless the user says within $2 seconds that the network
# still works, NetworkManager puts the bridge back.
set -u
bridge=$1 seconds=$2
export LC_ALL=C TERM=dumb NO_COLOR=1
name='reims-ctl bridge' port='reims-ctl bridge port'
link=$(nmcli -g connection.interface-name connection show "$port" 2>/dev/null)
# Off, or cut off as it was made: the computer is on its network by something else.
if [ -z "$link" ] || [ "$(nmcli -g GENERAL.STATE device show "$bridge" 2>/dev/null)" != '100 (connected)' ]; then
    nmcli connection delete "$port" >/dev/null 2>&1
    nmcli connection delete "$name" >/dev/null
    exit
fi

echo "This computer's network leaves the bridge, which takes a few seconds."
# nmcli asks whether to keep the change even where the command failed, so that ends it: the bridge is
# back once the checkpoint's time is over.
# shellcheck disable=SC2016 # the inner shell's own
nmcli device checkpoint --timeout "$seconds" "$bridge" "$link" -- sh -c '
    nmcli connection delete "$1" "$2" >/dev/null || { kill $PPID; exit 1; }
    tries=0
    until [ "$(nmcli -g GENERAL.STATE device show "$3")" = "100 (connected)" ]; do
        tries=$((tries + 1))
        [ $tries -lt 40 ] || { echo "$3 got no address." >&2; kill $PPID; exit 1; }
        [ $tries -ne 10 ] || nmcli device connect "$3" >/dev/null 2>&1 &
        sleep 0.5
    done
    echo "Look whether this computer is still online. If it is, type Yes within $4 seconds."
    echo "Otherwise wait, and the bridge comes back by itself."
    ' sh "$port" "$name" "$link" "$((seconds - 10))"
