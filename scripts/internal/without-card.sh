#!/usr/bin/env bash
# Runs a job's command where no process can open a card that no job of ours may touch:
#
#   without-card.sh "VENDOR..." COMMAND...
#
# dispatch.sh sends this file's text ahead of the command of a job with a card, to a machine with a
# card of land.never-gpu. A driver opens cards that are not its vendor's too: Intel's Vulkan driver
# opened an NVIDIA card's render node, stood in the kernel and could not be killed, in a job that was
# shown no driver of NVIDIA's. So /dev/null lies over each device node of a card of the PCI vendors
# VENDOR, in a mount namespace of the job's own. The command runs as the job's user in a user
# namespace below it, from which the covers cannot be taken off: sudo does nothing there. Vulkan and
# EGL are shown the drivers of the machine's other cards alone, but where the job names its own in
# VK_DRIVER_FILES. It exits with 64, and runs nothing, where a node cannot be covered.
set -uo pipefail
shopt -s nullglob

refuse() { echo "without-card: refused: $*" >&2; exit 64; }

barred=$1
shift
is_barred() { [[ " $barred " == *" $1 "* ]]; }

nodes=() others=
for card in /sys/class/drm/*; do
  node=/dev/dri/${card##*/}
  # A node of no PCI card, as the firmware's framebuffer, has no vendor.
  [[ $card =~ /(card|renderD)[0-9]+$ ]] && [ -e "$node" ] && [ -e "$card/device/vendor" ] || continue
  vendor=$(< "$card/device/vendor") || refuse "whose card $node is cannot be read"
  vendor=${vendor#0x}
  if is_barred "$vendor"; then nodes+=("$node"); else others="$others $vendor"; fi
done
if is_barred 10de; then
  nodes+=(/dev/nvidia*)
  export CUDA_VISIBLE_DEVICES=-1
fi

# Drivers are told apart by their manifests' names.
shown() { # PATTERN FILE...
  local pattern=$1 file list=
  shift
  for file in "$@"; do
    [[ ${file##*/} =~ $pattern ]] && list=$list:$file
  done
  echo "${list:-:/nonexistent/no-driver-of-this-job.json}" | cut -c2-
}
vulkan='^$' egl='mesa'
case $others in *1002*) vulkan="$vulkan|radeon|amd" ;; esac
case $others in *8086*) vulkan="$vulkan|intel_icd" ;; esac
case $others in *10de*) vulkan="$vulkan|nvidia" egl="$egl|nvidia" ;; esac
if [ -z "${VK_DRIVER_FILES:-}" ]; then
  VK_DRIVER_FILES=$(shown "$vulkan" /etc/vulkan/icd.d/*.json /usr/local/share/vulkan/icd.d/*.json /usr/share/vulkan/icd.d/*.json)
  export VK_DRIVER_FILES VK_ICD_FILENAMES=$VK_DRIVER_FILES
fi
__EGL_VENDOR_LIBRARY_FILENAMES=$(shown "$egl" /etc/glvnd/egl_vendor.d/*.json /usr/share/glvnd/egl_vendor.d/*.json)
export __EGL_VENDOR_LIBRARY_FILENAMES

# As the first namespace's root it lays the covers, and becomes the job's user again below it.
# shellcheck disable=SC2016 # the shell there expands it
exec unshare --user --map-root-user --mount bash -c '
  user=$1 group=$2 count=$3
  shift 3
  for node in "${@:1:count}"; do
    if [ -d "$node" ]; then
      mount -t tmpfs none "$node" && [ -z "$(ls -A "$node")" ]
    else
      mount --bind /dev/null "$node" && [ "$node" -ef /dev/null ]
    fi || { echo "without-card: refused: $node is not covered" >&2; exit 64; }
  done
  shift "$count"
  exec unshare --user --map-user="$user" --map-group="$group" -- "$@"
' without-card.sh "$(id -u)" "$(id -g)" "${#nodes[@]}" ${nodes[@]+"${nodes[@]}"} "$@"
