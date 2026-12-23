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

# apt_install PACKAGE...: Ubuntu's packages on a runner, for `retry`: a try is the update and the
# install, so a failed one reads the archive's lists again. The update reads Ubuntu's own source
# file alone, so another source the runner image lists cannot fail it, and a failure of Ubuntu's
# archive still does.
apt_install() {
  local ubuntu=/etc/apt/sources.list.d/ubuntu.sources
  test -f "$ubuntu" || { echo "$ubuntu: not on this image" >&2; return 1; }
  sudo apt-get update -o Dir::Etc::SourceList="$ubuntu" -o Dir::Etc::SourceParts=- \
    -o APT::Get::List-Cleanup=0 &&
    sudo apt-get install -y --no-install-recommends "$@"
}
