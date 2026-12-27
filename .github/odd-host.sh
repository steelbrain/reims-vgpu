#!/usr/bin/env bash
# Runs COMMAND as on a person's computer that is unlike a runner:
#
#   .github/odd-host.sh COMMAND [ARG...]
#
# - the home directory and the one for temporary files, where the tests put their VMs, are in a
#   folder whose name has a space, an apostrophe, and letters outside ASCII, one of them outside
#   Windows' Western code page too;
# - SHELL is not set, as it is not where a desktop or a service starts a program;
# - the language is Turkish, whose decimal point is a comma and whose small I has no dot.
#
# What COMMAND builds is to be built before: rustc hands the linker its arguments in a file in the
# directory for temporary files, and on Windows no program links where a path there has an
# apostrophe.
set -euo pipefail

windows=false was=$HOME
case $(uname -s) in
  MINGW* | MSYS*) windows=true was=$(cygpath -u "$USERPROFILE") ;;
esac
unix() { if $windows; then cygpath -u "$1"; else printf '%s' "$1"; fi; }
native() { if $windows; then cygpath -w "$1"; else printf '%s' "$1"; fi; }

odd="$(unix "${RUNNER_TEMP:-${TMPDIR:-/tmp}}")/Zoë Łuk's VMs"
mkdir -p "$odd/home" "$odd/temp"
# Cargo's and rustup's own stay where the runner has them.
CARGO_HOME=$(native "${CARGO_HOME:-$was/.cargo}")
RUSTUP_HOME=$(native "${RUSTUP_HOME:-$was/.rustup}")
export CARGO_HOME RUSTUP_HOME

export HOME=$odd/home
TMPDIR=$(native "$odd/temp")
export TMPDIR
if $windows; then
  USERPROFILE=$(native "$HOME") APPDATA=$(native "$HOME/AppData/Roaming")
  LOCALAPPDATA=$(native "$HOME/AppData/Local")
  mkdir -p "$HOME/AppData/Roaming" "$HOME/AppData/Local"
  export USERPROFILE APPDATA LOCALAPPDATA TMP=$TMPDIR TEMP=$TMPDIR
fi
# These follow HOME, as they do where nothing sets them.
unset SHELL XDG_CONFIG_HOME XDG_DATA_HOME XDG_CACHE_HOME

unset LANGUAGE
language=tr_TR.UTF-8
# On Linux a program has only the languages its system made; macOS and MSYS2 have them all.
if [[ $(uname -s) == Linux ]]; then
  export LOCPATH=$odd/locale
  if [[ ! -d $LOCPATH/$language ]]; then
    mkdir -p "$LOCPATH"
    LC_ALL=C localedef -i tr_TR -f UTF-8 "$LOCPATH/$language"
  fi
fi
# This shell, which asked for it before it was made, says so.
{ export LANG=$language LC_ALL=$language; } 2>/dev/null
# In a shell of its own, as a program started here has it.
[[ $(bash -c 'printf %.1f 1' 2>/dev/null) == 1,0 ]] || {
  echo "odd-host: this host has no Turkish" >&2
  exit 1
}
# One word on a qemu-img that is unfit for the tests, in place of a failure of each that runs it.
if [[ ${REIMS_CTL_TEST_QEMU_IMG:-none} != none ]]; then
  tried=$(native "$odd/temp/tried.qcow2")
  "$REIMS_CTL_TEST_QEMU_IMG" create -q -f qcow2 "$tried" 1M || {
    echo "odd-host: the tests can't run with $REIMS_CTL_TEST_QEMU_IMG, which makes no file in $odd:" \
      "name another in REIMS_CTL_TEST_QEMU_IMG (.github/workflows/ci.yml)" >&2
    exit 1
  }
  rm -f "$odd/temp/tried.qcow2"
fi
echo "odd-host: HOME is $HOME, and the language $LANG" >&2
exec "$@"
