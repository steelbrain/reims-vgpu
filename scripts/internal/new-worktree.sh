#!/bin/bash
# A new worktree on a new branch. Its builds run in its own target/ (no CARGO_TARGET_DIR), in the
# environment of scripts/internal/dev-env.sh, which builds through kache where it is installed
# (docs/development.md).
#
#   scripts/internal/new-worktree.sh PATH BRANCH [START]
#
# PATH is on the lab's network storage, never under ~/.cache or /tmp (AGENTS.md, "Conventions"): the
# script refuses one there, but takes a link in ~/.cache that leads to that storage. It refuses one in
# target/land too, where land.py removes what it is done with. The directory PATH goes in must be
# there.
# BRANCH is a new branch at START (default: the main checkout's HEAD). The worktree is added from
# the main checkout: a new worktree takes the sparse-checkout settings of the one it is added from.
set -euo pipefail
[[ $# -ge 2 ]] || { echo "usage: scripts/internal/new-worktree.sh PATH BRANCH [START]" >&2; exit 2; }
path=$1 branch=$2
# The directory it goes in, with links followed.
in=$(cd "$(dirname "$path")" && pwd -P) || exit 1
case "$in/" in
  */target/land/*)
    echo "new-worktree: $path is in target/land, which is land.py's alone" >&2
    exit 1
    ;;
  "$(cd "$HOME" && pwd -P)"/.cache/* | /tmp/* | /private/tmp/* | /var/tmp/* | /private/var/*)
    echo "new-worktree: $path is under ~/.cache or a temporary directory, where nothing of ours goes (AGENTS.md, \"Conventions\")" >&2
    exit 1
    ;;
esac
main=$(git worktree list --porcelain | sed -n '1s/^worktree //p')
start=${3:-$(git -C "$main" rev-parse HEAD)}
[[ ! -e $path ]] || { echo "new-worktree: $path exists" >&2; exit 1; }
git -C "$main" worktree add -q -b "$branch" "$path" "$start"
echo "new-worktree: $(cd "$path" && pwd) on $branch at $(git -C "$path" rev-parse --short HEAD)"
