#!/usr/bin/env bash
# The self-checking stream: streams whose every picture carries its own frame
# number and what the rest of it should look like (the conformance crate's
# `selfcheck` module), and the judge of a decode or a screen recording of one,
# frame by frame, with no reference decode.
#
#   crates/reims-vgpu-video/tools/selfcheck.sh make [DIR]
#   crates/reims-vgpu-video/tools/selfcheck.sh judge [--recording] [--crop X,Y,W,H] [--frames N] FILE...
#   crates/reims-vgpu-video/tools/selfcheck.sh selftest [DIR]
#
# make writes DIR (default build/selfcheck) with a stream of each codec the
# host's ffmpeg has an encoder of: H.264 High (libx264), HEVC Main and Main 10
# (libx265), VP9 (libvpx-vp9) and AV1 (libsvtav1, else libaom-av1), each with
# B-frames or their codec's reordering, a key frame every two seconds, at
# SIZE (default 1920x1080), RATE (30) and FRAMES (1200: 40 s). H.264's and
# HEVC's B pictures are fixed, three between references, and none is a
# reference (no pyramid), so about three pictures in four are ones no later
# picture predicts from: a play of them reaches both of the VA-API arm's ways
# into a device cache, a picture decoded there and one its video processing
# copies there (reims-vgpu's graphics/vaapi.rs). The encoders' own choice of
# B-frames made none such of these pictures, measured on x264 and x265. A
# codec whose encoder the host lacks is skipped, saying so. The streams are made from
# scratch, by the crate's selfcheck-frames example, on our hosts; x264, x265,
# libvpx, SVT-AV1, aom and ffmpeg are test oracles alone, and nothing they write
# is committed. Each stream is tagged BT.709 (primaries, transfer and matrix) at
# limited range, so that a player converts it to RGB by the matrix it states.
#
# judge decodes each FILE with ffmpeg in software, each stored frame once
# (-fps_mode passthrough), into 8-bit 4:2:0, and judges its frames: a line for
# each faulty frame (REPEAT, OUT-OF-ORDER, TORN, WRONG, GREEN, PART-GREEN,
# UNREADABLE), then the summary line, with the runs of numbers no frame showed
# (DROPPED). A decode of the stream is judged as a file: every frame once, in
# order, from frame 0; --frames N, the stream's length, makes one that ends
# short drop the rest. A screen recording of its playback is judged with
# --recording, the picture in the --crop region of each frame (the whole frame
# without one): frames that hold a picture are no fault, nor are the frames
# before the stream's first and after its last, nor, with --frames, a loop
# from its last frames to its first. The exit status is 1 where any file has a
# fault.
#
# selftest makes small streams (640x360, 90 frames) into DIR (default
# build/selfcheck-test), judges each codec's decode clean, then each fault
# class made from the H.264 stream by an ffmpeg filter on its decode, each of
# which must be called: frames dropped, repeated and reordered, a picture of
# zeros, one partly of zeros, one torn of two frames, one whose flat cells are
# a later frame's, one whose chroma planes are swapped; a recording of its
# playback (60 fps, scaled into a larger screen, re-encoded) judged clean with
# its crop; and the H.264 stream's decode shown in 8-bit RGB and taken back to
# 4:2:0 by BT.709, as a screen recording takes a player's picture, re-encoded
# and judged clean, shown by BT.709 and, as a player that takes the other
# matrix, by BT.601, and once with frame 60's flat cells of row 2 frame 68's,
# which must still be called WRONG. It needs no GPU.
set -euo pipefail
source "$(dirname "$0")/lib.sh"

examples=$CARGO_TARGET_DIR/release/examples

# encoders: the codecs this host's ffmpeg encodes, a name each:
# h264 hevc hevc10 vp9 av1.
encoders() {
  local have
  have=$(ffmpeg -hide_banner -encoders 2> /dev/null)
  grep -q ' libx264 ' <<< "$have" && echo h264
  grep -q ' libx265 ' <<< "$have" && echo hevc hevc10
  grep -q ' libvpx-vp9 ' <<< "$have" && echo vp9
  if grep -q ' libsvtav1 ' <<< "$have"; then
    echo av1:libsvtav1
  elif grep -q ' libaom-av1 ' <<< "$have"; then
    echo av1:libaom-av1
  fi
  return 0
}

# The streams' colour: BT.709 primaries, transfer and matrix, limited range,
# said of the raw pictures and of each stream.
tags=(-color_primaries bt709 -color_trc bt709 -colorspace bt709 -color_range tv)

# encode NAME OUT SIZE RATE FRAMES: the stream of codec NAME (encoders'), its
# pictures from selfcheck-frames, into OUT.
encode() {
  local name=$1 out=$2 size=$3 rate=$4 frames=$5
  local width=${size%x*} height=${size#*x} keyint=$((2 * rate)) args
  case $name in
    h264) args=(-c:v libx264 -profile:v high -preset medium -crf 18
      -x264-params "bframes=3:b-adapt=0:b-pyramid=none"
      -g "$keyint" -pix_fmt yuv420p) ;;
    hevc) args=(-c:v libx265 -preset medium -crf 20 -tag:v hvc1 -pix_fmt yuv420p
      -x265-params "keyint=$keyint:bframes=3:b-adapt=0:b-pyramid=0:log-level=error") ;;
    hevc10) args=(-c:v libx265 -preset medium -crf 20 -tag:v hvc1
      -pix_fmt yuv420p10le
      -x265-params "keyint=$keyint:bframes=3:b-adapt=0:b-pyramid=0:log-level=error") ;;
    vp9) args=(-c:v libvpx-vp9 -crf 24 -b:v 0 -g "$keyint" -row-mt 1 -pix_fmt yuv420p) ;;
    av1:libsvtav1) args=(-c:v libsvtav1 -crf 28 -preset 8 -g "$keyint" -pix_fmt yuv420p) ;;
    av1:libaom-av1) args=(-c:v libaom-av1 -crf 30 -b:v 0 -cpu-used 6 -g "$keyint"
      -pix_fmt yuv420p) ;;
  esac
  "$examples/selfcheck-frames" "$width" "$height" "$frames" |
    ffmpeg -nostdin -hide_banner -loglevel error -y -f rawvideo -pix_fmt yuv420p \
      -video_size "$size" -framerate "$rate" "${tags[@]}" -i - "${args[@]}" "${tags[@]}" "$out"
}

# file_of NAME: the stream's file name.
file_of() {
  case $1 in
    vp9) echo selfcheck-vp9.webm ;;
    av1:*) echo selfcheck-av1.mp4 ;;
    *) echo "selfcheck-$1.mp4" ;;
  esac
}

# make_streams DIR SIZE RATE FRAMES
make_streams() {
  local dir=$1 size=$2 rate=$3 frames=$4 name have
  mkdir -p "$dir"
  have=$(encoders)
  for name in h264 hevc hevc10 vp9 av1; do
    local found
    found=$(tr ' ' '\n' <<< "$have" | grep -E "^$name(:|$)" | head -1 || true)
    if [[ -z $found ]]; then
      echo "SKIP $name: this host's ffmpeg has no encoder of it"
      continue
    fi
    encode "$found" "$dir/$(file_of "$found")" "$size" "$rate" "$frames"
    echo "MADE $dir/$(file_of "$found") ($found, $size, $frames frames at $rate fps)"
  done
}

# judge_file FILE FILTER JUDGE-ARGS...: FILE decoded by ffmpeg, through the
# filter FILTER where it is not empty, judged; the judge's output, its status
# the judge's.
judge_file() {
  local file=$1 filter=$2 size
  shift 2
  size=$(ffprobe -v error -select_streams v:0 -show_entries stream=width,height \
    -of csv=p=0:s=x "$file")
  local vf=()
  [[ -n $filter ]] && vf=(-vf "$filter")
  ffmpeg -nostdin -hide_banner -loglevel error -i "$file" ${vf[@]+"${vf[@]}"} \
    -fps_mode passthrough -pix_fmt yuv420p -f rawvideo - |
    "$examples/selfcheck-judge" "${size%x*}" "${size#*x}" "$@"
}

judge() {
  local args=() files=()
  while (($#)); do
    case $1 in
      --recording) args+=("$1") ;;
      --crop | --frames)
        args+=("$1" "$2")
        shift
        ;;
      *) files+=("$1") ;;
    esac
    shift
  done
  ((${#files[@]})) || { echo "selfcheck.sh judge: no file" >&2; exit 2; }
  local file
  for file in "${files[@]}"; do
    echo "== $file"
    judge_file "$file" "" ${args[@]+"${args[@]}"} || failed=1
  done
}

# expect LABEL CLASS OUTPUT: PASS where the summary line of OUTPUT counts
# CLASS once or more and fails; FAIL otherwise, counted in `failed`.
expect() {
  local label=$1 class=$2 out=$3 summary n
  summary=$(grep '^SELFCHECK ' <<< "$out" | tail -1)
  n=$(sed -nE "s/.*[;,] $class ([0-9]+)[,;].*/\1/p" <<< "$summary")
  if [[ ${n:-0} -ge 1 && $summary == *"; FAIL" ]]; then
    echo "PASS $label: $class $n called"
  else
    echo "FAIL $label: $class not called: $summary"
    failed=1
  fi
}

selftest() {
  local dir=$1 size=640x360 rate=30 frames=90 name out file
  make_streams "$dir" "$size" "$rate" "$frames"
  for file in "$dir"/selfcheck-*; do
    out=$(judge_file "$file" "" --frames "$frames" || true)
    if [[ $(tail -1 <<< "$out") == *"; PASS" ]]; then
      echo "PASS clean $(basename "$file"): $(tail -1 <<< "$out")"
    else
      echo "FAIL clean $(basename "$file"):"
      echo "$out" | tail -20
      failed=1
    fi
  done
  local h264=$dir/selfcheck-h264.mp4
  if [[ ! -f $h264 ]]; then
    echo "FAIL the faults need the H.264 stream, which this host's ffmpeg does not encode"
    failed=1
    return
  fi
  # label|class|filter on the decode
  local faults=(
    "frames 10 and 11 dropped|DROPPED|select='not(between(n\,10\,11))'"
    "frame 20 shown twice|REPEAT|loop=loop=1:size=1:start=20"
    "frames 8 and 9 of every ten swapped|OUT-OF-ORDER|shuffleframes=0 1 2 3 4 5 6 7 9 8"
    "frame 30 of zeros|GREEN|lutyuv=y=0:u=0:v=0:enable='eq(n,30)'"
    "frame 40's bottom sixth of zeros|PART-GREEN|split[a][b];[b]crop=iw:ih/6:0:ih*5/6,lutyuv=y=0:u=0:v=0[z];[a][z]overlay=x=0:y=main_h-overlay_h:enable='eq(n,40)'"
    "frame 50's bottom half frame 51's|TORN|split[a][b];[b]trim=start_frame=1,setpts=PTS-STARTPTS,crop=iw:ih/2:0:ih/2[bot];[a][bot]overlay=x=0:y=main_h-overlay_h:enable='eq(n,50)':eof_action=pass"
    "frame 60's flat cells of row 2 frame 68's|WRONG|split[a][b];[b]trim=start_frame=8,setpts=PTS-STARTPTS,crop=iw:ih/9:0:ih*2/9[row];[a][row]overlay=x=0:y=main_h*2/9:enable='eq(n,60)':eof_action=pass"
    "frame 70's chroma planes swapped|WRONG|swapuv=enable='eq(n,70)'"
  )
  local fault label class filter
  for fault in "${faults[@]}"; do
    IFS='|' read -r label class filter <<< "$fault"
    out=$(judge_file "$h264" "$filter" --frames "$frames" || true)
    expect "$label" "$class" "$out"
  done
  # A recording of its playback: grey before the stream, 60 fps, scaled into a
  # larger screen at an even place, re-encoded.
  local recording=$dir/recording-h264.mp4
  ffmpeg -nostdin -hide_banner -loglevel error -y -i "$h264" \
    -vf "tpad=start=12:color=gray,fps=60,scale=480:270,pad=800:450:130:76:color=gray" \
    -c:v libx264 -crf 16 -pix_fmt yuv420p "$recording"
  out=$(judge_file "$recording" "" --recording --crop 130,76,480,270 --frames "$frames" || true)
  if [[ $(tail -1 <<< "$out") == *"; PASS" ]]; then
    echo "PASS recording: $(tail -1 <<< "$out")"
  else
    echo "FAIL recording:"
    echo "$out" | tail -20
    failed=1
  fi
  # The same recording with a frame of zeros and a stretch played back out of
  # order is called.
  out=$(judge_file "$recording" "lutyuv=y=0:u=0:v=0:enable='eq(n,100)',shuffleframes=0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 32 33 34 35 36 37 38 39 60 61 62 63 64 65 66 67 68 69 40 41 42 43 44 45 46 47 48 49 50 51 52 53 54 55 56 57 58 59" \
    --recording --crop 130,76,480,270 --frames "$frames" || true)
  expect "the recording's frame of zeros" GREEN "$out"
  expect "the recording's stretch out of order" OUT-OF-ORDER "$out"
  # The decode in 8-bit RGB by MATRIX and back to 4:2:0 by BT.709, re-encoded.
  local rgb=$dir/rgb-h264.mp4 matrix
  through_rgb() {
    ffmpeg -nostdin -hide_banner -loglevel error -y -i "$h264" \
      -vf "${2:+$2,}scale=in_color_matrix=$1:in_range=tv,format=rgb24,scale=out_color_matrix=bt709:out_range=tv,format=yuv420p" \
      -c:v libx264 -crf 16 -pix_fmt yuv420p "${tags[@]}" "$rgb"
  }
  for matrix in bt709 bt601; do
    through_rgb "$matrix"
    out=$(judge_file "$rgb" "" --frames "$frames" || true)
    if [[ $(tail -1 <<< "$out") == *"; PASS" ]]; then
      echo "PASS shown in RGB by $matrix, taken back by bt709: $(tail -1 <<< "$out")"
    else
      echo "FAIL shown in RGB by $matrix, taken back by bt709:"
      echo "$out" | tail -20
      failed=1
    fi
  done
  through_rgb bt709 "split[a][b];[b]trim=start_frame=8,setpts=PTS-STARTPTS,crop=iw:ih/9:0:ih*2/9[row];[a][row]overlay=x=0:y=main_h*2/9:enable='eq(n,60)':eof_action=pass"
  out=$(judge_file "$rgb" "" --frames "$frames" || true)
  expect "frame 60's flat cells of row 2 frame 68's, shown in RGB and taken back" WRONG "$out"
}

command=${1:-}
shift || true
build reims-vgpu-video-conformance selfcheck-frames selfcheck-judge
case $command in
  make)
    make_streams "${1:-$root/build/selfcheck}" "${SIZE:-1920x1080}" "${RATE:-30}" \
      "${FRAMES:-1200}"
    ;;
  judge) judge "$@" ;;
  selftest) selftest "${1:-$root/build/selfcheck-test}" ;;
  *)
    echo "usage: selfcheck.sh make [DIR] | judge [--recording] [--crop X,Y,W,H] [--frames N] FILE... | selftest [DIR]" >&2
    exit 2
    ;;
esac
exit "$failed"
