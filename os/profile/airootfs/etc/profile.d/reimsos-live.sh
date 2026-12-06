# The live system's graphical session: liveuser's login on tty1, which getty logs in at boot,
# starts it (/usr/local/bin/reimsos-live-session). Once it has ended, a login there is a shell.
if [ "$(id -un)" = liveuser ] && [ "$(tty)" = /dev/tty1 ] && [ -z "${WAYLAND_DISPLAY:-}" ] &&
    [ -z "${REIMSOS_SESSION_DONE:-}" ]; then
    exec /usr/local/bin/reimsos-live-session
fi
