#!/usr/bin/env bash
# The lavapipe job's device tests (.github/workflows/ci.yml), run in metal2vulkan's lavapipe image:
# the tests nextest's `ci` profile leaves out, every one but the expected failures the list names,
# which must pass, then each expected failure alone, which must fail.
#
#   lavapipe-tests.sh ARCHIVE WORKSPACE LIST
#
# ARCHIVE is `cargo nextest archive`'s file, WORKSPACE the checkout it was built in, and LIST
# .github/lavapipe-expected-failures: lines of nextest's binary id and a test's full name, with `#`
# comments and blank lines. It fails if a test outside the list fails, if a test in the list passes
# or is not one device test, or if a line of the list is not a binary id and a test name.
set -uo pipefail
archive=$1 workspace=$2 list=$3

expected=()
while IFS= read -r line; do
  case $line in '' | '#'*) continue ;; esac
  read -r binary test rest <<< "$line"
  if [ -z "${test:-}" ] || [ -n "${rest:-}" ]; then
    echo "::error::$list: not a binary id and a test name: $line"
    exit 1
  fi
  expected+=("binary_id(=$binary) & test(=$test)")
done < "$list"

run() {
  cargo-nextest nextest run --archive-file "$archive" --workspace-remap "$workspace" \
    --profile ci --ignore-default-filter --no-tests=fail "$@"
}

ulimit -c 0
status=0
others='not default()'
if [ ${#expected[@]} -gt 0 ]; then
  any=$(printf ' | (%s)' "${expected[@]}")
  others="not default() & not (${any# | })"
fi
run --no-fail-fast -E "$others" || status=1
# nextest exits 100 when a test failed and 4 when the filter took no test (--no-tests=fail).
for e in "${expected[@]}"; do
  run -E "not default() & ($e)"
  case $? in
    100) echo "failed, as the list expects: $e" ;;
    0)
      echo "::error::passed, so it leaves the list: $e"
      status=1
      ;;
    *)
      echo "::error::did not run to a test's failure: $e"
      status=1
      ;;
  esac
done
exit $status
