#!/usr/bin/env bash
# The video decoders' conformance suite on the VA-API GPU a potluck job holds, with the encoders' streams kept
# between runs.
#
#   STREAMS=DIR scripts/internal/conformance.sh
#
# h264-check.sh and hevc-check.sh write their test streams with x264, x265 and kvazaar, and take a stream that
# is there already. DIR, which every machine has, keeps the encoders' streams, in a folder named for the two
# scripts, which say what the streams are. A green run on a machine with the encoders leaves its streams there,
# and a run on one without kvazaar takes them, with the lists the two scripts write of the streams to refuse and
# of the range extensions' (refused.txt, range-extensions.txt), which the ignored VA-API tests read beside them.
# The references and what the scripts craft from the streams are made again in each run. Without STREAMS the
# machine needs the encoders.
set -euo pipefail

root=$(git rev-parse --show-toplevel)
cd "$root"
tools=crates/reims-vgpu-video/tools
# dispatch.sh names the card asked for; an exclusive job holds every card of the machine.
card=${JOB_GPU:-${POTLUCK_GPUS:-}}
case $card in
  *,*) echo "conformance: the job holds several GPUs ($card), and none is named as the one to test" >&2; exit 1 ;;
  *@*) ;;
  *) echo "conformance: the job holds no GPU" >&2; exit 1 ;;
esac
node=$(readlink -f "/dev/dri/by-path/pci-${card#*@}-render")
ready=
if [ -n "${STREAMS:-}" ]; then
  ready=$STREAMS/$(cat "$tools/h264-check.sh" "$tools/hevc-check.sh" | sha256sum | cut -c1-12)
fi
mkdir -p build
if [ -n "$ready" ] && [ -d "$ready" ]; then
  echo "conformance: the streams of $ready"
  cp -r "$ready/." build/
elif ! command -v kvazaar > /dev/null; then
  echo "conformance: no kvazaar on this machine, and no streams in ${ready:-STREAMS}: run it once on one that has the encoders" >&2
  exit 1
fi

export RVGV_H264_OUT=$root/build/h264-check RVGV_HEVC_OUT=$root/build/hevc-check
"$tools/h264-check.sh" "$node"
"$tools/hevc-check.sh" "$node"

if [ -n "$ready" ] && [ ! -d "$ready" ]; then
  part=$ready.$$
  mkdir -p "$part/h264-check" "$part/hevc-check"
  # h264-check.sh takes its rewritten order-count stream too where it is there: that is made each time.
  for out in h264-check hevc-check; do
    find "build/$out" -maxdepth 1 \( -name '*.26[45]' -o -name '*.mp4' -o -name '*.recon' \) ! -name '*-poc1.*' \
      -exec cp -t "$part/$out" {} +
  done
  mv -T "$part" "$ready" || rm -r "$part"
  echo "conformance: left the streams in $ready"
fi
# The lists, which a folder from before they were kept lacks.
for list in h264-check/refused.txt hevc-check/refused.txt hevc-check/range-extensions.txt; do
  [ -z "$ready" ] || [ -e "$ready/$list" ] || cp "build/$list" "$ready/$list"
done
