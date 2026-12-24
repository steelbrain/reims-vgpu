#!/usr/bin/env bash
# VideoToolbox's hardware decoders on a Mac host against a software reference.
#
#   crates/reims-vgpu-video/tools/vt-check.sh [--make] [stream name]...
#
# --make writes the streams and their references and decodes none: the
# encoders' share of the run, which needs no GPU.
#
# Runs on a Mac, under the system's bash 3.2 as well (an empty array is
# expanded as `${a[@]+"${a[@]}"}`), with x264, x265 and ffmpeg as test
# oracles only: x264, x265 and ffmpeg's libvpx write the test streams and
# ffmpeg decodes them in software for the reference MD5 of each frame; x265's
# own reconstruction (--recon) is a second reference for its streams, which
# hevc-check.sh says why. None is linked into anything, and nothing they write is committed: it
# all stays under build/.
#
# The streams are those of h264-check.sh and hevc-check.sh of each profile,
# chroma format and depth the host arm offers (graphics::videotoolbox in
# reims-vgpu): H.264 Baseline, Main and High at 8 bits and High 10, and HEVC
# Main, Main 10 and Main 4:2:2 10, with those scripts' encoder options; and
# VP9's Profile 0 and Profile 2 at 10 bits, with libvpx's hidden frames in
# superframes. Each is decoded by a session that requires the hardware decoder
# (videotoolbox::decoder's ignored test), into the format the guest's own
# decoder asks for it (`420v`, `x420`, `x422`), and every picture's MD5, over
# its two planes' rows, must be one of ffmpeg's frames' (NV12, P010, P210):
# the session lands pictures in decode order, so the two are compared as
# sets. A stream whose profile the host's hardware decoder does not take
# fails at its session's create, which the script reports as refused.
set -euo pipefail
source "$(dirname "$0")/lib.sh"

out=${RVGV_VT_OUT:-$root/build/vt-check}
mkdir -p "$out"
make_only=0
if [[ ${1:-} == --make ]]; then
  make_only=1
  shift
fi
only=" $* "

noise="noise=alls=14:allf=t+u"

# The lavfi source of KIND (testsrc2, mandelbrot, fade) at SIZE, as
# hevc-check.sh makes them.
source_filter() {
  case $1 in
    testsrc2) echo "testsrc2=size=$2:rate=30,$noise" ;;
    mandelbrot) echo "mandelbrot=size=$2:rate=30" ;;
    fade) echo "testsrc2=size=$2:rate=30,fade=t=out:st=0.5:d=2,$noise" ;;
  esac
}

# name|codec|size|frames|bits|chroma|source|encoder options
streams=(
  "baseline-720p|h264|1280x720|90|8|420|testsrc2|--profile baseline --preset fast --slices 4 --ref 3 --keyint 300 --min-keyint 151"
  "baseline-1080p|h264|1920x1080|45|8|420|testsrc2|--profile baseline --preset fast --slices 2 --ref 2 --keyint 300 --min-keyint 151"
  "main-720p|h264|1280x720|120|8|420|testsrc2|--profile main --preset medium --bframes 3 --b-pyramid normal --ref 4 --slices 2 --weightp 2 --keyint 300 --min-keyint 151"
  "main-1080p-opengop|h264|1920x1080|90|8|420|testsrc2|--profile main --preset medium --bframes 3 --open-gop --keyint 30 --slices 3 --ref 3"
  "high-1080p|h264|1920x1080|120|8|420|testsrc2|--profile high --preset medium --bframes 3 --b-pyramid normal --ref 5 --slices 4 --weightb --direct auto --cqm jvt --keyint 300 --min-keyint 151"
  "high-1080p-deep|h264|1920x1080|60|8|420|testsrc2|--profile high --preset slower --bframes 8 --b-pyramid normal --ref 16 --keyint 300 --min-keyint 151"
  "high10-1080p|h264|1920x1080|60|10|420|testsrc2|--profile high10 --preset medium --bframes 3 --b-pyramid normal --ref 4 --weightb --keyint 300 --min-keyint 151"
  "hevc-main-720p|hevc|1280x720|120|8|420|testsrc2|--preset medium --bframes 4 --b-pyramid --ref 4 --keyint 48 --min-keyint 48"
  "hevc-main-1080p-slices|hevc|1920x1080|60|8|420|testsrc2|--preset fast --slices 4 --bframes 3 --ref 3 --keyint 300"
  "hevc-main-720p-closed|hevc|1280x720|90|8|420|mandelbrot|--preset fast --no-open-gop --no-wpp --keyint 30 --min-keyint 30 --bframes 3"
  "hevc-main-720p-radl|hevc|1280x720|90|8|420|testsrc2|--preset fast --no-open-gop --radl 2 --keyint 30 --min-keyint 30 --bframes 3"
  "hevc-main-720p-cqm-default|hevc|1280x720|60|8|420|testsrc2|--preset fast --scaling-list default --bframes 3"
  "hevc-main-720p-fade|hevc|1280x720|120|8|420|fade|--preset medium --weightp --weightb --bframes 3 --ref 3"
  "hevc-main-1366x766-ctu16|hevc|1366x766|60|8|420|testsrc2|--preset fast --ctu 16 --bframes 2 --tskip --amp --rect"
  "hevc-main-720p-deep|hevc|1280x720|90|8|420|testsrc2|--preset slower --bframes 8 --ref 6 --b-pyramid --keyint 300"
  "hevc-main-720p-temporal|hevc|1280x720|60|8|420|testsrc2|--preset fast --temporal-layers 3 --bframes 3"
  "hevc-main-4k|hevc|3840x2160|30|8|420|testsrc2|--preset faster --bframes 3"
  "hevc-main10-720p|hevc|1280x720|120|10|420|testsrc2|--preset medium --bframes 4 --b-pyramid --ref 4 --keyint 48 --min-keyint 48"
  "hevc-main10-1080p-slices|hevc|1920x1080|60|10|420|mandelbrot|--preset fast --slices 3 --scaling-list default --weightb --bframes 3"
  "hevc-main10-720p-fade|hevc|1280x720|90|10|420|fade|--preset fast --weightp --weightb --bframes 3"
  "hevc-main10-1366x766-ctu16|hevc|1366x766|45|10|420|testsrc2|--preset fast --ctu 16 --bframes 2"
  "hevc-main10-4k|hevc|3840x2160|30|10|420|testsrc2|--preset faster --bframes 3"
  "hevc-main422-10-720p|hevc|1280x720|30|10|422|testsrc2|--preset fast --profile main422-10 --bframes 3 --ref 3"
  "hevc-main422-10-1366x766-ctu16|hevc|1366x766|20|10|422|testsrc2|--preset fast --profile main422-10 --ctu 16 --bframes 2 --tskip"
  "vp9-1080p|vp9|1920x1080|90|8|420|testsrc2|-b:v 6M -g 48 -tile-columns 2 -row-mt 1 -cpu-used 4"
  "vp9-852x480|vp9|852x480|90|8|420|mandelbrot|-b:v 1M -g 300 -cpu-used 4"
  "vp9-4k|vp9|3840x2160|20|8|420|testsrc2|-b:v 16M -tile-columns 2 -row-mt 1 -cpu-used 6"
  "vp9-10bit-1080p|vp9|1920x1080|60|10|420|testsrc2|-b:v 6M -tile-columns 2 -row-mt 1 -cpu-used 4"
)

# The CoreVideo format a guest's decoder asks for CHROMA at BITS, and the
# ffmpeg pixel format of the same two planes.
formats() {
  case $1/$2 in
    420/8) echo "420v nv12" ;;
    420/10) echo "x420 p010le" ;;
    422/10) echo "x422 p210le" ;;
  esac
}

# The extension of a stream of CODEC.
extension() {
  case $1 in
    h264) echo 264 ;;
    hevc) echo 265 ;;
    vp9) echo ivf ;;
  esac
}

# The stream NAME, its ffmpeg reference and, for x265's, its
# reconstruction's; a stream that is not made is a FAIL, and leaves no file
# a later run would take.
encode() {
  local name=$1 codec=$2 size=$3 frames=$4 bits=$5 chroma=$6 kind=$7 opts=$8
  local ext pix=yuv${chroma}p
  ext=$(extension "$codec")
  (( bits > 8 )) && pix=yuv${chroma}p${bits}le
  local stream=$out/$name.$ext
  read -r _ pix_out <<<"$(formats "$chroma" "$bits")"
  if [[ ! -s $stream ]]; then
    rm -f "$out/$name.ref" "$out/$name.recon"
    # shellcheck disable=SC2086 # $opts is a list of options
    if [[ $codec == h264 ]]; then
      local depth=()
      (( bits > 8 )) && depth=(--output-depth "$bits")
      ffmpeg -nostdin -hide_banner -loglevel error -f lavfi -i "$(source_filter "$kind" "$size")" \
          -frames:v "$frames" -pix_fmt "$pix" -strict -1 -f yuv4mpegpipe - |
        x264 --quiet --demuxer y4m ${depth[@]+"${depth[@]}"} $opts -o "$out/$name.part" - 2> /dev/null ||
        return 1
    elif [[ $codec == vp9 ]]; then
      ffmpeg -nostdin -y -hide_banner -loglevel error -f lavfi -i "$(source_filter "$kind" "$size")" \
          -frames:v "$frames" -pix_fmt "$pix" -c:v libvpx-vp9 $opts -f ivf "$out/$name.part" ||
        return 1
    else
      local depth=()
      if (( bits > 8 )); then
        depth=(--input-depth "$bits" --output-depth "$bits")
      fi
      ffmpeg -nostdin -hide_banner -loglevel error -f lavfi -i "$(source_filter "$kind" "$size")" \
          -frames:v "$frames" -pix_fmt "$pix" -strict -1 -f yuv4mpegpipe - 2> /dev/null |
        x265 --input - --y4m ${depth[@]+"${depth[@]}"} $opts --recon "$out/$name.recon.y4m" \
          -o "$out/$name.part" 2> "$out/$name.x265.log" || return 1
      hashes "$out/$name.recon" -i "$out/$name.recon.y4m" -pix_fmt "$pix_out" || return 1
      rm -f "$out/$name.recon.y4m"
    fi
    mv "$out/$name.part" "$stream"
  fi
  if [[ ! -s $out/$name.ref ]]; then
    hashes "$out/$name.ref" -i "$stream" -fps_mode passthrough -pix_fmt "$pix_out" || return 1
  fi
}

# decode NAME STREAM FORMAT REFERENCE: the hardware session's decode of
# STREAM into FORMAT against REFERENCE's MD5s (NAME.ref, ffmpeg's, or
# NAME.recon, x265's); its log in NAME.ref.log or NAME.recon.log.
decode() {
  local name=$1 stream=$2 format=$3 ref=$4
  (cd "$root" && RVG_VT_STREAM=$stream RVG_VT_FORMAT=$format RVG_VT_MD5=$ref \
    cargo nextest run --cargo-quiet -p reims-vgpu-video --run-ignored only --no-capture \
    -E 'test(=videotoolbox::decoder::tests::a_stream_decodes_on_the_hardware_decoder_to_ffmpegs_frames)') \
    > "$out/$name.${ref##*.}.log" 2>&1
}

if (( ! make_only )); then
  (cd "$root" && cargo nextest run --cargo-quiet -p reims-vgpu-video --no-run)
fi
echo "vt-check, $(date -Iseconds), $(hostname -s), $(sw_vers -productVersion)"
for entry in "${streams[@]}"; do
  IFS='|' read -r name codec size frames bits chroma kind opts <<<"$entry"
  wanted "$name" || continue
  if ! encode "$name" "$codec" "$size" "$frames" "$bits" "$chroma" "$kind" "$opts"; then
    echo "FAIL $name: the stream or its reference was not made"
    failed=1
    continue
  fi
  if (( make_only )); then
    echo "MADE $name: $(wc -l < "$out/$name.ref" | tr -d ' ') frames"
    continue
  fi
  read -r format _ <<<"$(formats "$chroma" "$bits")"
  stream=$out/$name.$(extension "$codec")
  n=$(wc -l < "$out/$name.ref" | tr -d ' ')
  if decode "$name" "$stream" "$format" "$out/$name.ref"; then
    echo "PASS $name ($format): $n frames match ffmpeg's"
  elif grep -q 'a hardware session' "$out/$name.ref.log"; then
    echo "FAIL $name ($format): refused: $(grep -m1 -o 'status: -[0-9]*' "$out/$name.ref.log" || true)"
    failed=1
  elif [[ -s $out/$name.recon ]] && decode "$name" "$stream" "$format" "$out/$name.recon"; then
    echo "PASS $name ($format): $n frames match x265's reconstruction; ffmpeg's decode differs"
  else
    echo "FAIL $name ($format): see $out/$name.ref.log"
    failed=1
  fi
done
exit "$failed"
