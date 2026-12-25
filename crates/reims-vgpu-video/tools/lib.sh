# shellcheck shell=bash
# What the decoder checks share. Each sources it after `set -euo pipefail`:
#
#   source "$(dirname "$0")/lib.sh"
#
# It sets `root` (the checkout), `CARGO_TARGET_DIR` (the checkout's target
# unless set), cargo's PATH and the environment developers' builds run in
# (scripts/internal/dev-env.sh), and gives the checks their verdicts:
# `check` and `run` count a failure in `failed`, which the script exits with.
#
# With RVGV_TARGETS=1 every stream is decoded into memory of the example's
# (its `--targets`), as the VA-API arm decodes into a guest's outputs, each
# picture's overwritten as soon as it is read, while the stream still
# predicts from it.

root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
export CARGO_TARGET_DIR=${CARGO_TARGET_DIR:-$root/target}
export PATH=$HOME/.cargo/bin:$PATH
cd "$root" # which dev-env.sh is sourced from
source scripts/internal/dev-env.sh
cd "$OLDPWD"
failed=0
targets=()
if [[ ${RVGV_TARGETS:-0} == 1 ]]; then targets=(--targets); fi

# build PACKAGE EXAMPLE...: builds the package's examples, release, the
# decoders' with `--targets`, which their crate's testkit feature has.
build() {
  local package=$1 example args=()
  shift
  for example in "$@"; do args+=(--example "$example"); done
  if [[ $package == reims-vgpu-video ]]; then args+=(--features testkit); fi
  (cd "$root" && cargo build --quiet --release -p "$package" "${args[@]}")
}

# hashes OUT INPUT-OPTIONS...: the last field of each line of `ffmpeg
# -f framemd5` of the input, its frames' MD5s, into OUT; 1 where ffmpeg
# fails. OUT is written whole or not at all, so that a run cut short leaves
# no reference that a later run would take. It returns its failure itself,
# since a function called as a condition runs with no `set -e`.
hashes() {
  local out=$1
  shift
  if ! ffmpeg -nostdin -hide_banner -loglevel error "$@" -f framemd5 - |
    awk -F', *' '!/^#/ { print $NF }' > "$out.part"; then
    rm -f "$out.part"
    return 1
  fi
  mv "$out.part" "$out"
}

# wanted NAME: whether the script's stream arguments, `only`, name NAME, or
# name none.
wanted() {
  [[ $only == "  " || $only == *" $1 "* ]]
}

# check LABEL REFERENCE GOT: PASS where GOT's lines are REFERENCE's, which
# has at least one; FAIL otherwise, counted in `failed`.
check() {
  local label=$1 ref=$2 got=$3
  local n_ref n_got
  n_ref=$(wc -l < "$ref")
  n_got=$(wc -l < "$got")
  if ((n_ref > 0)) && cmp -s "$ref" "$got"; then
    echo "PASS $label: $n_got frames match"
  else
    echo "FAIL $label: $n_got frames, reference $n_ref, first difference at line" \
      "$(cmp "$ref" "$got" 2>&1 | awk '{ print $NF }' || true)"
    failed=1
  fi
}

# run INPUT LABEL [OPTION]...: `$tool NODE INPUT OPTION...`, with
# RVGV_TARGETS=1 into targets, into
# `$out/LABEL.frames` and `$out/LABEL.log`, and each frame's MD5, its
# line's last field, into `$out/LABEL.md5`. A run that fails is a FAIL,
# counted in `failed`, and returns 1.
run() {
  local input=$1 label=$2
  shift 2
  local log=$out/$label.log
  if "$tool" "$node" "$input" "$@" "${targets[@]}" > "$out/$label.frames" 2> "$log"; then
    awk '{ print $NF }' "$out/$label.frames" > "$out/$label.md5"
    if ((${#targets[@]})); then echo "     $(grep ' in targets' "$log")"; fi
    echo "     $(tail -n1 "$log")"
    return 0
  fi
  echo "FAIL $label: $(tail -n1 "$log")"
  failed=1
  return 1
}

# refusals LINE...: writes `$out/refused.txt`, the streams of the script
# the decoder refuses on every host, a LINE each: the Annex B stream's file
# name, the pictures it decodes before its refusal, and what the refusal
# says, `|` apart. It lies beside the streams for the tests that decode
# them (`vaapi::va::d3d11`'s), which a copy of the streams carries with it.
refusals() {
  printf '%s\n' "$@" > "$out/refused.txt"
}

# refused LABEL INPUT PATTERN: PASS where `$tool NODE INPUT` fails with a
# line matching PATTERN (grep -E) in its log, INPUT.log; FAIL where it
# decodes or fails otherwise, counted in `failed`.
refused() {
  local label=$1 input=$2 pattern=$3
  local log=$input.log
  if "$tool" "$node" "$input" > /dev/null 2> "$log"; then
    echo "FAIL $label: decoded, should be refused"
    failed=1
  elif grep -Eq -- "$pattern" "$log"; then
    echo "PASS $label: refused: $(tail -n1 "$log")"
  else
    echo "FAIL $label: $(tail -n1 "$log")"
    failed=1
  fi
}
