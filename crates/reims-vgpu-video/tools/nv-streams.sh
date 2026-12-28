#!/usr/bin/env bash
# The HEVC streams of the NVIDIA arm's card tests in reims-vgpu
# (crates/reims-vgpu/src/graphics/nvidia/tests.rs, CARD_STREAMS), into DIR:
#
#   crates/reims-vgpu-video/tools/nv-streams.sh DIR
#   RVG_NV_STREAMS=DIR cargo nextest run -p reims-vgpu --run-ignored only \
#       -E 'test(/^graphics::nvidia::/)'
#
# Runs on Linux with x265 and ffmpeg, which are test oracles only. Each
# stream is NAME.265, of ffmpeg's testsrc2 with no reordering, so that decode
# order is display order, and NAME.sha256 has the SHA-256 of each frame of
# ffmpeg's software decode, over the two planes a guest's surface has. DIR is
# made where it is not there; nothing in it is committed.
set -euo pipefail

dir=${1:?usage: nv-streams.sh DIR}
mkdir -p "$dir"

# name|size|frames|bits|chroma|x265's profile|the planes ffmpeg writes
streams=(
  "main-360p|640x360|10|8|420|main|nv12"
  "main10-360p|640x360|10|10|420|main10|p010le"
  "main12-360p|640x360|10|12|420|main12|p012le"
  "main422-8-360p|640x360|10|8|422|main422-10|nv16"
  "main422-10-360p|640x360|10|10|422|main422-10|p210le"
  "main422-12-360p|640x360|10|12|422|main422-12|p212le"
  "main422-10-1366x766|1366x766|10|10|422|main422-10|p210le"
  "main422-8-1080p|1920x1080|60|8|422|main422-10|nv16"
  "main422-10-1080p|1920x1080|60|10|422|main422-10|p210le"
  "main422-12-1080p|1920x1080|60|12|422|main422-12|p212le"
  "main444-360p|640x360|10|8|444|main444-8|nv24"
  "main444-10-360p|640x360|10|10|444|main444-10|p410le"
  "main444-12-360p|640x360|10|12|444|main444-12|p412le"
)

quiet=(-nostdin -hide_banner -loglevel error)
for stream in "${streams[@]}"; do
  IFS='|' read -r name size frames bits chroma profile planes <<<"$stream"
  pixels=yuv${chroma}p
  # x265's main422-10 profile writes 10 bits unless told the depth.
  depth=(--output-depth "$bits")
  if ((bits > 8)); then
    pixels+=${bits}le
    depth+=(--input-depth "$bits")
  fi
  ffmpeg "${quiet[@]}" -f lavfi -i "testsrc2=size=$size:rate=30" -frames:v "$frames" \
      -pix_fmt "$pixels" -strict -1 -f yuv4mpegpipe - |
    x265 --log-level error --input - --y4m --preset fast --bframes 0 --profile "$profile" \
      "${depth[@]}" -o "$dir/$name.265"
  ffmpeg "${quiet[@]}" -hwaccel none -i "$dir/$name.265" -pix_fmt "$planes" \
      -f framehash -hash sha256 - | awk -F', *' '!/^#/ { print $NF }' > "$dir/$name.sha256"
  made=$(wc -l < "$dir/$name.sha256")
  if ((made != frames)); then
    echo "nv-streams: $name: $made frames of $frames" >&2
    exit 1
  fi
  echo "$name: $made frames"
done
