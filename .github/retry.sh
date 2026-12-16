# shellcheck shell=bash
# The retry of the CI workflow's network installs (.github/workflows/ci.yml), sourced by each
# step that fetches before the repository's code runs:
#
#   . .github/retry.sh
#   retry COMMAND [ARG...]
#
# runs COMMAND up to five times, 30 s apart, and fails only when every try failed. A runner's
# network can drop for minutes: one run could not connect to github.com for 135 s, another could
# not resolve ghcr.io for Homebrew's bottles. COMMAND may be a function of the step. It runs as an
# `until` condition, where `set -e` does not stop it at a failed command, so a function of several
# commands joins them with &&.
retry() {
  local try=1
  until "$@"; do
    if [ "$try" -ge 5 ]; then
      echo "::error::$* failed on all 5 tries"
      return 1
    fi
    echo "$* failed on try $try of 5; trying again in 30 s"
    try=$((try + 1))
    sleep 30
  done
}
