# The environment a developer's builds run in. Source it from the worktree's root, which builds in
# its own target/ (no CARGO_TARGET_DIR), before each cargo command:
#
#   . scripts/internal/dev-env.sh && cargo nextest run -p reims-vgpu-vulkan -E 'test(/^core::/)'
#
# Builds are incremental, as cargo's dev and test profiles are. Where kache is on the PATH, rustc
# runs through it (RUSTC_WRAPPER=kache): a compiler cache that stores each unit's outputs on this
# machine, keyed by the unit's inputs, and restores them as clones of the stored files, so a
# worktree builds only the units no tree on the machine built before. A unit being edited compiles
# incrementally instead, with kache's private incremental state, which a new worktree seeds from a
# compatible one's (the host's configuration turns both on: docs/development.md). kache stays local,
# whatever its configuration says (KACHE_LOCAL_ONLY=1). It runs each build script with its OUT_DIR
# in a directory of its store named by the script's inputs, which the target directory's OUT_DIR
# links to (KACHE_BUILD_SCRIPT_HERMETIC=1), so a script's run is shared between worktrees even where
# what it writes names its OUT_DIR, as SDL3's library does; but not under cargo's check, clippy and
# doc, where it can refuse a crate over it (below). Without kache the build is cargo's own:
# nothing in the repository needs kache, and it is never Cargo's configured wrapper
# (docs/development.md, "Building through kache").
# A job that metal2vulkan was carried to (`potluck dispatch --carry CHECKOUT@COMMIT`) has the commit put
# into cargo's databases, where cargo finds one that is not on the public repository yet.
if [ -n "${POTLUCK_MIRROR_metal2vulkan:-}" ]; then
  for db in "${CARGO_HOME:-$HOME/.cargo}"/git/db/metal2vulkan-*; do
    [ ! -d "$db" ] || git -C "$db" fetch -q "$POTLUCK_MIRROR_metal2vulkan" \
      "+$(sed -n 's/^metal2vulkan = .*rev = "\([0-9a-f]*\)".*/\1/p' Cargo.toml):refs/carried/metal2vulkan" || true
  done
  unset db
fi
# kache finds its store, its daemon and its configuration through HOME and the XDG variables, which a job
# that installs or tests reims-ctl points at directories of its own, before or after this file is sourced.
# Its builds would then fill a second store, with no daemon and no limit from the configuration. So the
# machine's are named here, by the home of the user's account, and no script needs to name them, which is on
# a Mac another path than on Linux. A store or configuration that the shell names already, or that is under
# its XDG directory, is taken as it is.
if command -v kache > /dev/null 2>&1; then
  _home=$(eval "echo ~$(id -un)")
  [ -d "$_home" ] || _home=$HOME
  case $(uname -s) in
    Darwin) _store=$_home/Library/Caches/kache ;;
    Linux) _store=$_home/.cache/kache; [ ! -d "${XDG_CACHE_HOME:-/dev/null}/kache" ] || _store=$XDG_CACHE_HOME/kache ;;
    *) _store= ;;
  esac
  if [ -n "$_store" ]; then
    export KACHE_CACHE_DIR="${KACHE_CACHE_DIR:-$_store}"
    [ -n "${KACHE_CONFIG:-}" ] || [ -f "${XDG_CONFIG_HOME:-/dev/null}/kache/config.toml" ] ||
      [ ! -f "$_home/.config/kache/config.toml" ] || export KACHE_CONFIG="$_home/.config/kache/config.toml"
  fi
  unset _home _store
fi
# A shell that sourced an earlier version keeps no incremental switch of its own.
unset CARGO_INCREMENTAL KACHE_ADAPTIVE_INCREMENTAL
if command -v kache > /dev/null 2>&1; then
  export RUSTC_WRAPPER=kache KACHE_LOCAL_ONLY=1 KACHE_BUILD_SCRIPT_HERMETIC=1
  # kache 2.6.0 shares a build script's directory with a crate only where none of the crate's dependencies
  # holds a macro, and its proof of that holds each library's times. Cargo sets those again of a library it
  # only checked, once kache has ended, so a crate that starts after that counts as one with a macro: kache
  # refuses it where its directory is shared already ("links to a sealed build-script run"), at each run in
  # that target directory, and shares it on this machine no more, for a build neither.
  cargo() {
    for _word in "$@"; do
      case $_word in
        +* | -*) ;;
        c | check | clippy | d | doc | fix | rustdoc)
          unset _word
          KACHE_BUILD_SCRIPT_HERMETIC=0 command cargo "$@"
          return
          ;;
        *) break ;;
      esac
    done
    unset _word
    command cargo "$@"
  }
fi
