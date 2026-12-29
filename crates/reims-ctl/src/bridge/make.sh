# Makes the bridge $1 of the network card $2, in NetworkManager, for `reims-ctl bridge install`,
# which runs it as root at the user's terminal (bridge.rs).
#
# The bridge takes the card's address, its hardware address among it, and the settings of the
# connection the card is on, which stays as it is and is used again once the bridge is gone. The
# change is made under a checkpoint of NetworkManager's: unless the user says within $3 seconds
# that the network still works, NetworkManager itself takes it back, though the change cut the
# session this runs in off. Until then neither new connection starts by itself, so a computer that
# dies in the middle starts on its old one.
set -u
bridge=$1 link=$2 seconds=$3
export LC_ALL=C TERM=dumb NO_COLOR=1
name='reims-ctl bridge' port='reims-ctl bridge port'

on() { nmcli -g GENERAL.CON-UUID device show "$link" 2>/dev/null; }
old=$(on)
mac=$(cat "/sys/class/net/$link/address") || exit 1
[ -n "$old" ] || { echo "NetworkManager has $link on no connection" >&2; exit 1; }

undo() {
    trap '' HUP INT TERM
    nmcli connection delete "$port" >/dev/null 2>&1
    nmcli connection delete "$name" >/dev/null 2>&1
    [ "$(on)" = "$old" ] || nmcli connection up uuid "$old" ifname "$link" >/dev/null 2>&1
    echo 'Nothing was changed: this computer is on its network as before.' >&2
    exit 1
}
trap undo HUP INT TERM

# What an earlier install that was cut off left, which the card is not on.
for left in "$port" "$name"; do
    [ "$(nmcli -g connection.uuid connection show "$left" 2>/dev/null)" = "$old" ] ||
        nmcli connection delete "$left" >/dev/null 2>&1
done

# What is the user's own on the connection, by which the bridge gets the same address.
set --
for key in connection.zone connection.metered \
    ipv4.method ipv4.addresses ipv4.gateway ipv4.routes ipv4.route-metric ipv4.dns ipv4.dns-search \
    ipv4.ignore-auto-dns ipv4.ignore-auto-routes ipv4.never-default ipv4.dhcp-client-id \
    ipv4.dhcp-hostname ipv4.dhcp-send-hostname \
    ipv6.method ipv6.addresses ipv6.gateway ipv6.routes ipv6.route-metric ipv6.dns ipv6.dns-search \
    ipv6.ignore-auto-dns ipv6.ignore-auto-routes ipv6.never-default ipv6.ip6-privacy \
    ipv6.addr-gen-mode ipv6.dhcp-duid; do
    value=$(nmcli -e no -g "$key" connection show uuid "$old" 2>/dev/null)
    [ -z "$value" ] || set -- "$@" "$key" "$value"
done
nmcli connection add type bridge ifname "$bridge" con-name "$name" connection.autoconnect no \
    connection.autoconnect-ports 1 connection.autoconnect-priority 100 bridge.stp no \
    bridge.mac-address "$mac" "$@" >/dev/null || undo
nmcli connection add type ethernet ifname "$link" con-name "$port" connection.autoconnect no \
    connection.autoconnect-priority 100 port-type bridge controller "$bridge" >/dev/null || undo

echo "This computer's network moves to a bridge, which takes a few seconds."
# nmcli asks whether to keep the change even where the command failed, so that ends it.
# shellcheck disable=SC2016 # the inner shell's own
nmcli device checkpoint --timeout "$seconds" "$link" -- sh -c '
    nmcli -w 20 connection up "$1" >/dev/null || { kill $PPID; exit 1; }
    tries=0
    until [ "$(nmcli -g GENERAL.STATE device show "$2")" = "100 (connected)" ]; do
        tries=$((tries + 1))
        [ $tries -lt 40 ] || { echo "The bridge got no address." >&2; kill $PPID; exit 1; }
        sleep 0.5
    done
    echo "Look whether this computer is still online. If it is, type Yes within $3 seconds."
    echo "Otherwise wait, and everything goes back by itself."
    ' sh "$name" "$bridge" "$((seconds - 10))" || undo
trap '' HUP INT TERM
nmcli connection modify "$name" connection.autoconnect yes &&
    nmcli connection modify "$port" connection.autoconnect yes
