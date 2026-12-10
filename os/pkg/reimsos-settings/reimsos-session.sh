# shellcheck shell=sh
# Reims OS's sway session (reimsos-settings): wlroots, which sway draws with, refuses a renderer
# that runs on the CPU unless told, so on a host whose GPU no driver here runs, or in a VM with no
# GPU, the session would end as it starts and ly would show its login again. With it, sway starts
# there drawn by Mesa's llvmpipe; on a GPU it changes nothing. ly's session setup
# (/etc/ly/setup.sh) reads /etc/profile, which reads this file.
export WLR_RENDERER_ALLOW_SOFTWARE=1
# Without it, sway shows a swaynag bar against NVIDIA's driver, which chwd installs on its cards.
export SWAY_UNSUPPORTED_GPU=true
