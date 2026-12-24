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

# apt_install PACKAGE...: Ubuntu's packages on a runner, for `retry`: a try is the update, the
# download and the install, so a failed one reads the archive's lists again. The update reads
# Ubuntu's own source file alone, so another source the runner image lists cannot fail it, and a
# failure of Ubuntu's archive still does.
#
# apt gives up a mirror that answers nothing, not one that crawls: the runner's nearest, the first
# in the image's list, took 51 minutes over 117 MB in run 51639409297 (38 kB/s), where the whole
# step takes 15 to 36 s. So the update and the download each have a limit, and the try after a
# failed one leaves that mirror out and goes on from what apt has fetched. The install fetches
# nothing and has no limit of its own, for one ended halfway leaves dpkg to be repaired: the step's
# `timeout-minutes` bounds it.
apt_install() {
  local ubuntu=/etc/apt/sources.list.d/ubuntu.sources mirrors=/etc/apt/apt-mirrors.txt
  test -f "$ubuntu" || { echo "$ubuntu: not on this image" >&2; return 1; }
  if sudo timeout 60 apt-get update -o Dir::Etc::SourceList="$ubuntu" -o Dir::Etc::SourceParts=- \
    -o APT::Get::List-Cleanup=0 &&
    sudo timeout 120 apt-get install -y --no-install-recommends --download-only "$@"; then
    sudo apt-get install -y --no-install-recommends "$@"
  else
    [ ! -f "$mirrors" ] || sudo sed -i '/priority:1$/d' "$mirrors"
    return 1
  fi
}
