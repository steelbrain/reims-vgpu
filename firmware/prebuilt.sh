#!/bin/sh
# The option ROM reims-ctl carries for reims-vgpu's own device, and the record of what it was
# built from:
#
#   sh prebuilt.sh BUILD     make prebuilt, after the ROM's build into BUILD, on a Mac
#   sh prebuilt.sh --check   make prebuilt-check, anywhere
#
# The first copies BUILD/ReimsGraphics.rom to prebuilt/ReimsGraphics.rom and writes
# prebuilt/ReimsGraphics.toml: the ROM's sha256, and that of each file it was built from, by its
# path in the repository (the Makefile, the ROM's assembler, and every file the compiler's
# dependency lists name). Of the wire header it is the sha256 of the definitions the others use
# alone (used_wire): each new op changes the header, and few of them the ROM. It runs on a Mac alone: the ROM's bytes are the compiler's, and the
# committed one's are Xcode's clang's and Homebrew's lld's. reims-ctl embeds the ROM
# (crates/reims-ctl/src/prebuilt.rs).
#
# The second fails where the committed ROM or a file the record names is not the record's: a
# change to what the ROM is built from, without the ROM built again. cargo xtask check and
# reims-ctl's tests run it.
set -eu
cd "$(dirname "$0")"
root=$(cd .. && pwd)
record=prebuilt/ReimsGraphics.toml
sha() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$1" | cut -d' ' -f1
  else
    shasum -a 256 "$1" | cut -d' ' -f1
  fi
}
wire=crates/reims-vgpu-graphics/include/reims_graphics_wire.h

# used_wire SOURCES: the wire header's definitions that SOURCES, paths in the repository, use, each
# on a line of its own without its comments, in the header's order. A definition, a #define or a
# typedef of a struct with no tag, as cbindgen writes them, is used where a source, or a definition
# that is used, holds its name as a word, be it in a comment. Anything else counts as used.
used_wire() {
  (
    cd "$root"
    # shellcheck disable=SC2086
    awk -v wire="$wire" '
      function words(text, list) { gsub(/[^A-Za-z0-9_]+/, " ", text); return split(text, list, " ") }
      function use(text, list, n) { n = words(text, list); while (n > 0) used[list[n--]] = 1 }
      function end_item() { gsub(/[ \t\r]+/, " ", item); sub(/^ /, "", item); if (item != "") items[++count] = item; item = "" }
      FILENAME != wire { use($0); next }
      {
        line = $0
        while (comment || line ~ /\/\*/) {
          if (comment) {
            if (!(at = index(line, "*/"))) { line = ""; break }
            line = substr(line, at + 2); comment = 0
          } else {
            at = index(line, "/*"); slashes = index(line, "//")
            if (slashes && slashes < at) break
            rest = substr(line, at + 2)
            if ((end = index(rest, "*/"))) line = substr(line, 1, at - 1) " " substr(rest, end + 2)
            else { line = substr(line, 1, at - 1); comment = 1; break }
          }
        }
        sub(/\/\/.*/, "", line)
        directive = item == "" ? line ~ /^[ \t]*#/ : directive
        more = directive && sub(/\\[ \t\r]*$/, " ", line)
        item = item " " line
        depth += gsub(/[{]/, "{", line) - gsub(/[}]/, "}", line)
        if (directive ? !more : depth == 0 && line ~ /;[ \t\r]*$/) end_item()
        else if (item ~ /^[ \t\r]*$/) item = ""
      }
      END {
        end_item()
        for (i = 1; i <= count; i++) {
          n = words(items[i], list)
          if (items[i] ~ /^# ?define /) names[i] = list[2]
          else if (items[i] ~ /^typedef struct [{].*[}] [A-Za-z0-9_]+;$/) names[i] = list[n]
          else { kept[i] = 1; use(items[i]) }
        }
        do {
          again = 0
          for (i = 1; i <= count; i++)
            if (!kept[i] && names[i] in used) { kept[i] = again = 1; use(items[i]) }
        } while (again)
        for (i = 1; i <= count; i++) if (kept[i]) print items[i]
      }' $1 "$wire"
  )
}

# digest FILE SOURCES: what the record holds of FILE, one of SOURCES or the wire header.
digest() {
  if [ "$1" = "$wire" ]; then
    used_wire "$2" | sha -
  else
    sha "$root/$1"
  fi
}

if [ "${1:-}" = --check ]; then
  [ -f "$record" ] || {
    echo "prebuilt: firmware/$record is missing" >&2
    exit 1
  }
  stale=0
  want=$(sed -n 's/^rom = "\(.*\)"$/\1/p' "$record")
  if [ ! -f prebuilt/ReimsGraphics.rom ] || [ "$(sha prebuilt/ReimsGraphics.rom)" != "$want" ]; then
    echo "prebuilt: firmware/prebuilt/ReimsGraphics.rom is not the one its record names" >&2
    stale=1
  fi
  # The wire header, and what else the ROM was built from.
  sources=$(sed -n 's/^"\(.*\)" = ".*"$/\1/p' "$record" | grep -vxF "$wire")
  sed -n 's/^"\(.*\)" = "\(.*\)"$/\1 \2/p' "$record" | {
    changed=0
    while read -r f want; do
      if [ ! -f "$root/$f" ] || [ "$(digest "$f" "$sources")" != "$want" ]; then
        what=$f
        [ "$f" != "$wire" ] || what="what the ROM uses of $f"
        echo "prebuilt: $what changed since firmware/prebuilt/ReimsGraphics.rom was built" >&2
        changed=1
      fi
    done
    exit $changed
  } || stale=1
  if [ $stale = 1 ]; then
    echo "prebuilt: run make -C firmware prebuilt on a Mac, and commit the ROM and its record" >&2
    exit 1
  fi
  echo "prebuilt: firmware/prebuilt/ReimsGraphics.rom is built from the tree's sources"
  exit 0
fi

[ "$(uname)" = Darwin ] || {
  echo "prebuilt: build the committed ROM on a Mac: its bytes are the compiler's" >&2
  exit 1
}
build=$1
sources=$(
  {
    echo Makefile src/ReimsGraphicsRom.S src/OptionRom.S
    cat "$build"/obj/*.d
  } | tr -d '\\' | tr ' \t' '\n\n' | grep -v -e ':$' -e '^$' -e '\.obj$' |
    while read -r f; do
      d=$(cd "$(dirname "$f")" && pwd)
      echo "${d#"$root"/}/$(basename "$f")"
    done | LC_ALL=C sort -u
)
others=$(echo "$sources" | grep -vxF "$wire")
mkdir -p prebuilt
cp "$build/ReimsGraphics.rom" prebuilt/ReimsGraphics.rom
chmod 644 prebuilt/ReimsGraphics.rom
{
  echo "# prebuilt/ReimsGraphics.rom, the option ROM reims-ctl carries for reims-vgpu's own device,"
  echo "# and the sha256 of each file it was built from (of the wire header, that of the definitions"
  echo "# the others use): make -C firmware prebuilt writes both on a Mac, and make -C firmware"
  echo "# prebuilt-check checks them against the tree. Built with:"
  echo "#   $(clang --version | head -1)"
  echo "#   $(ld.lld --version | head -1)"
  echo "rom = \"$(sha prebuilt/ReimsGraphics.rom)\""
  echo
  echo "[sources]"
  for f in $sources; do
    echo "\"$f\" = \"$(digest "$f" "$others")\""
  done
} >"$record"
echo "prebuilt: firmware/prebuilt/ReimsGraphics.rom and firmware/$record"
