#!/usr/bin/env bash
# shellcheck disable=SC2034
# The archiso profile of Reims OS's installer ISO, which os/build-iso.sh builds with mkarchiso.
# mkarchiso reads these variables (archiso's profile.rst).

iso_name="reimsos"
iso_label="REIMSOS_$(date --date="@${SOURCE_DATE_EPOCH:-$(date +%s)}" +%Y%m)"
iso_publisher="Reims OS"
iso_application="Reims OS installer"
iso_version="$(date --date="@${SOURCE_DATE_EPOCH:-$(date +%s)}" +%Y.%m.%d)"
install_dir="arch"
buildmodes=('iso')
# BIOS through syslinux, UEFI through systemd-boot; each boots the entries in syslinux/ and
# efiboot/loader/entries/.
bootmodes=('bios.syslinux' 'uefi.systemd-boot')
arch="x86_64"
pacman_conf="pacman.conf"
airootfs_image_type="squashfs"
# xz with the x86 filter, the smallest of squashfs's compressors: the ISO must stay under 2 GiB.
airootfs_image_tool_options=('-comp' 'xz' '-Xbcj' 'x86' '-b' '1M' '-Xdict-size' '1M')
file_permissions=(
  ["/etc/sudoers.d"]="0:0:750"
  ["/etc/sudoers.d/liveuser"]="0:0:440"
  ["/usr/local/bin/reimsos-live-user"]="0:0:755"
  ["/usr/local/bin/reimsos-live-session"]="0:0:755"
  ["/usr/local/bin/reimsos-live-installer"]="0:0:755"
  ["/usr/local/bin/reimsos-live-keyboard"]="0:0:755"
  ["/usr/local/bin/reimsos-live-disk"]="0:0:755"
  ["/usr/local/bin/reimsos-install-packages"]="0:0:755"
  ["/usr/local/bin/reimsos-boot-entries"]="0:0:755"
  ["/usr/local/bin/reimsos-kernels"]="0:0:755"
  ["/usr/local/bin/reimsos-snapshot-entries"]="0:0:755"
)
