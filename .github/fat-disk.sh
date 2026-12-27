#!/usr/bin/env bash
# Runs COMMAND with its temporary files, the tests' VMs among them, on a FAT disk of its own, as
# where a person keeps a VM on an external drive: one that has no links, holes, sockets or
# permissions, and holds no file of 4 GB. Linux only, and as a user whom sudo asks nothing, as a
# runner's is: it mounts the disk's image, with names in
# UTF-8 as a desktop does.
#
#   .github/fat-disk.sh COMMAND [ARG...]
set -euo pipefail

work=$(mktemp -d "${RUNNER_TEMP:-${TMPDIR:-/tmp}}/fat-disk.XXXXXX")
mkdir "$work/disk"
mkdir -m 700 "$work/run"
truncate -s 8G "$work/disk.img"
PATH=$PATH:/usr/sbin mkfs.vfat -F 32 "$work/disk.img"
sudo -n mount -t vfat -o "loop,utf8=1,uid=$(id -u),gid=$(id -g)" "$work/disk.img" "$work/disk"
trap 'sudo -n umount "$work/disk" || true' EXIT

# The sockets go where a desktop's session has them, not on the disk.
TMPDIR=$work/disk XDG_RUNTIME_DIR=$work/run "$@"
