# shellcheck shell=sh
# Reims OS's sway session (reimsos-settings): wlroots, which sway draws with, refuses a renderer
# that runs on the CPU unless told, so on a host whose GPU no driver here runs, or in a VM with no
# GPU, the session would end as it starts and ly would show its login again. With it, sway starts
# there drawn by Mesa's llvmpipe; on a GPU it changes nothing. ly's session setup
# (/etc/ly/setup.sh) reads /etc/profile, which reads this file.
export WLR_RENDERER_ALLOW_SOFTWARE=1
# Without it, sway shows a swaynag bar against NVIDIA's driver, which chwd installs on its cards.
export SWAY_UNSUPPORTED_GPU=true
# The keyboard's layout: the installer writes the one chosen in it to Xorg's configuration, as
# `localectl set-x11-keymap` does later, and sway reads neither that nor systemd's settings, but
# libxkbcommon's variables, without which every keyboard is a US one.
reimsos_xkb() {
    sed -n "s/^[[:space:]]*Option[[:space:]]*\"Xkb$1\"[[:space:]]*\"\([^\"]*\)\".*/\1/p" \
        /etc/X11/xorg.conf.d/00-keyboard.conf | tail -n 1
}
if [ -r /etc/X11/xorg.conf.d/00-keyboard.conf ]; then
    XKB_DEFAULT_LAYOUT=$(reimsos_xkb Layout)
    XKB_DEFAULT_MODEL=$(reimsos_xkb Model)
    XKB_DEFAULT_VARIANT=$(reimsos_xkb Variant)
    XKB_DEFAULT_OPTIONS=$(reimsos_xkb Options)
    export XKB_DEFAULT_LAYOUT XKB_DEFAULT_MODEL XKB_DEFAULT_VARIANT XKB_DEFAULT_OPTIONS
fi
unset -f reimsos_xkb
