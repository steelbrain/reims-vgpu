#!/bin/bash
# The manual walk of a display's window on macOS: every entry of
# crates/reims-vgpu-window/features.md up to "On Linux", plus the refresh
# rate on a ProMotion screen, on boots of an arm64 macOS guest with the
# reims-graphics device on Ambrosia under HVF (docs/qemu.md, "arm64 guests"),
# at the Mac, in an unlocked session. About 14 minutes.
#
#   scripts/internal/walk_window_macos.sh VM_DIR
#
# VM_DIR is an arm64 guest that logs in by itself, as
# firmware/ambrosia/check-boot.sh takes one: disk.img, aux.img.trimmed (or
# aux.img, which a trimmed copy is made of), vm.toml, whose ecid is the guest's
# ECID, and where reims-ctl restored it, config.cpio, its own kernel patches,
# without which it restarts without end. Each boot runs on fresh APFS clones of
# its disks under OUT, so the guest itself is never written; each clone is
# deleted when its boot ends, and OUT (the logs) at the end unless KEEP=1. The
# guest boots as check-boot.sh boots it, with 8 GiB and 4 CPUs, Ambrosia, our
# configuration bundle and reims-graphics-pci, and with the library's window
# open: QEMU runs under -display none, and the device's display opens its
# window.
#
# Each step says what to do and what should happen; answer with Enter or p
# (as described), f (not as described: a note is asked for), or s (skipped:
# a reason is asked for). Steps a unit test already holds name it, and only
# need a look; the crate's tests check that each test named is there. The
# script measures what it can itself: the guest's present rate (the display's
# flips to the surfaces the guest presents, which the library logs at debug as
# reims_vgpu::graphics::shown), the screen's refresh rate, screendump, and
# QEMU's exit. The results go to RESULTS, printed at the end; send that file.
#
# Environment:
#   AMBROSIA  Ambrosia's image (no default): its target/ambrosia.bin, or a
#           release's ambrosia.bin, one that boots the guest (docs/qemu.md,
#           "arm64 guests: the boot check of our configuration")
#   BUNDLE  the configuration bundle with our arm64e kexts (default
#           firmware/ambrosia/build/Config.cpio), as docs/qemu.md makes it:
#             make -C firmware/ambrosia config-bundle \
#               GRAFT=$PWD/guest/prebuilt-arm64e/Graft-arm64e.kext \
#               REIMS_GRAPHICS=$PWD/guest/prebuilt-arm64e/ReimsGraphics.kext \
#               RGFXGATE=$PWD/guest/prebuilt-arm64e/RgfxGate.kext
#   QEMU    qemu-system-aarch64 with reims-graphics-pci on this checkout's
#           library (default build/qemu-aarch64's, configured as
#           docs/qemu.md's "arm64 guests: the device on Ambrosia" says)
#   OUT     the clones, logs and results (default rvg-walk-<time> beside
#           VM_DIR); on the same APFS volume as it, for cp -c
#   KEEP=1  keep OUT (the clones are deleted either way)
#   RESULTS the results file (default build/walk-window-macos-<time>.txt)
#
# Nothing else may use the GPU meanwhile: the rates are measured.
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
VM_DIR="${1:-}"
OUT="${OUT:-$(dirname "$VM_DIR")/rvg-walk-$(date +%Y%m%d-%H%M%S)}"
QEMU="${QEMU:-$ROOT/build/qemu-aarch64/qemu-system-aarch64}"
AMBROSIA="${AMBROSIA:-}"
BUNDLE="${BUNDLE:-$ROOT/firmware/ambrosia/build/Config.cpio}"
RESULTS="${RESULTS:-$ROOT/build/walk-window-macos-$(date +%Y%m%d-%H%M%S).txt}"

die() { echo "error: $*" >&2; exit 1; }
[[ -n "$VM_DIR" ]] || die "usage: scripts/internal/walk_window_macos.sh VM_DIR"
[[ -f "$VM_DIR/disk.img" ]] || die "no disk.img in $VM_DIR"
[[ -f "$VM_DIR/aux.img.trimmed" || -f "$VM_DIR/aux.img" ]] || die "no aux.img.trimmed or aux.img in $VM_DIR"
ECID=$(sed -n 's/^ecid *= *"\{0,1\}\([0-9a-fA-Fx]*\)"\{0,1\} *$/\1/p' "$VM_DIR/vm.toml" 2>/dev/null | head -1)
[[ -n "$ECID" ]] || die "no ecid in $VM_DIR/vm.toml"
[[ -n "$AMBROSIA" && -f "$AMBROSIA" ]] || die "no Ambrosia image: set AMBROSIA to its ambrosia.bin"
[[ -f "$BUNDLE" ]] || die "no configuration bundle $BUNDLE: make -C firmware/ambrosia config-bundle, or set BUNDLE"
[[ -x "$QEMU" ]] || die "$QEMU not found: build it as docs/qemu.md's \"arm64 guests\" says, or set QEMU"
mkdir -p "$OUT"

QEMU_PID=""
CLONE=""
cleanup() {
  [[ -n "$QEMU_PID" ]] && kill "$QEMU_PID" 2>/dev/null
  [[ -n "$CLONE" ]] && rm -rf "$CLONE"
  [[ "${KEEP:-0}" == 1 ]] || rm -rf "$OUT"
}
# bash 3.2, macOS's, exits 0 from a set -u error where an EXIT trap is set, with $? 0 in the
# trap too, so an aborted run would read as a pass (docs/lessons.md): the trap fails a run
# that exits 0 short of its end, which sets `ended`.
ended=0
# shellcheck disable=SC2154 # rc is assigned in the trap itself, as it runs
trap 'rc=$?; cleanup; [[ $rc != 0 || $ended == 1 ]] || rc=1; exit $rc' EXIT

# Results: one line per step.
record() { printf '%-6s %-5s %s\n' "$1" "$2" "${3:-}" >>"$RESULTS"; }
note() { printf '       %s\n' "$*" >>"$RESULTS"; }

# step ID TEXT: shows TEXT, asks how it went, records the answer.
step() {
  local id=$1 text=$2 answer why
  printf '\n\033[1m[%s]\033[0m %s\n' "$id" "$text"
  while true; do
    read -r -p "  Enter/p as described, f not, s skip: " answer </dev/tty
    case "$answer" in
      "" | p) record "$id" PASS; return ;;
      f) read -r -p "  what happened? " why </dev/tty; record "$id" FAIL "$why"; return ;;
      s) read -r -p "  why skipped? " why </dev/tty; record "$id" SKIP "$why"; return ;;
    esac
  done
}

# wait_for TEXT: shows TEXT and waits for Enter.
wait_for() { read -r -p "$(printf '\n>> %s, then Enter: ' "$1")" _ </dev/tty; }

# The screen's highest refresh rate, from AppKit.
refresh_hz() {
  osascript -l JavaScript -e \
    'ObjC.import("AppKit"); $.NSScreen.mainScreen.maximumFramesPerSecond' 2>/dev/null
}

# rates SECONDS: the guest's present rate over the next SECONDS, as the
# display's flips to a surface the guest presented that QEMU's log gains
# meanwhile: "guest G/s over S s". WindowServer presents through three
# surfaces in turn, so each of its presents is a flip.
rates() {
  local from n
  from=$(wc -l <"$OUT/qemu.log")
  sleep "$1"
  n=$(tail -n +"$((from + 1))" "$OUT/qemu.log" | grep -c -E 'the display shows IOSurface [1-9]')
  awk -v n="${n:-0}" -v s="$1" 'BEGIN { printf "guest %.1f/s over %d s", n / s, s }'
}

# boot NAME [RESOLUTION=WxH] [VAR=VALUE...]: fresh clones, QEMU with the
# window on, until the person sees the guest's desktop. RESOLUTION is the
# device's resolution property, the size the window opens for; the other
# VAR=VALUEs are QEMU's environment (the library's REIMS_VGPU_WINDOW_*).
boot() {
  local name=$1 a device=reims-graphics-pci; shift
  local envs
  envs=()
  for a in "$@"; do
    case "$a" in
      RESOLUTION=*) device="reims-graphics-pci,resolution=${a#RESOLUTION=}" ;;
      *) envs+=("$a") ;;
    esac
  done
  CLONE="$OUT/clone-$name"
  rm -rf "$CLONE"; mkdir -p "$CLONE"
  cp -c "$VM_DIR/disk.img" "$CLONE/" || die "cp -c: OUT must be on VM_DIR's volume"
  if [[ -f "$VM_DIR/aux.img.trimmed" ]]; then
    cp -c "$VM_DIR/aux.img.trimmed" "$CLONE/" || die "cp -c: OUT must be on VM_DIR's volume"
  else
    dd if="$VM_DIR/aux.img" of="$CLONE/aux.img.trimmed" bs=16384 skip=1 2>/dev/null ||
      die "can't trim $VM_DIR/aux.img"
  fi
  local bundle=$BUNDLE
  if [[ -f "$VM_DIR/config.cpio" ]]; then
    bundle="$CLONE/Config.cpio"
    python3 -I -B "$ROOT/firmware/ambrosia/tools/vm-bundle.py" "$BUNDLE" "$VM_DIR/config.cpio" "$bundle" ||
      die "can't add the VM's own kernel patches to $BUNDLE"
  fi
  : >"$OUT/qemu.log"
  rm -f "$OUT/monitor.sock"
  env REIMS_VGPU_LOG="warn,reims_vgpu_window=info,reims_vgpu::graphics::shown=debug" \
    ${envs[@]+"${envs[@]}"} \
    "$QEMU" -accel hvf,kernel-irqchip=on -M "vmapple,uuid=$ECID" -m 8G -smp 4 -bios "$AMBROSIA" \
    -drive "file=$CLONE/aux.img.trimmed,if=pflash,format=raw" \
    -drive "file=$CLONE/disk.img,if=pflash,format=raw" \
    -drive "file=$CLONE/aux.img.trimmed,if=none,id=aux,format=raw" \
    -drive "file=$CLONE/disk.img,if=none,id=root,format=raw" \
    -device vmapple-virtio-blk-pci,variant=aux,drive=aux \
    -device vmapple-virtio-blk-pci,variant=root,drive=root \
    -netdev user,id=net0,ipv6=off -device virtio-net-pci,netdev=net0,romfile= \
    -device "$device" \
    -device "loader,file=$bundle,addr=0x120000000,force-raw=on" \
    -display none -serial "file:$OUT/serial.log" \
    -monitor "unix:$OUT/monitor.sock,server=on,wait=off" \
    2>"$OUT/qemu.log" &
  QEMU_PID=$!
  printf '\n=== boot %s%s ===\n' "$name" "${*:+ ($*)}"
  record boot "$name" "$*"
  wait_for "Wait for the guest's desktop in its window (about a minute)"
  kill -0 "$QEMU_PID" 2>/dev/null || {
    record boot FAIL "QEMU exited: $(tail -3 "$OUT/serial.log" "$OUT/qemu.log" | tr '\n' ' ')"
    return 1
  }
}

# ended NAME: waits up to a minute for QEMU to exit after the window closed,
# and records its exit status.
ended() {
  local name=$1 status t=0
  while kill -0 "$QEMU_PID" 2>/dev/null && ((t < 60)); do sleep 1; t=$((t + 1)); done
  if kill -0 "$QEMU_PID" 2>/dev/null; then
    record "L1-$name" FAIL "QEMU still running 60 s after the close"
    kill "$QEMU_PID" 2>/dev/null
  fi
  wait "$QEMU_PID"; status=$?
  QEMU_PID=""
  # 139 at QEMU's own exit is QEMU's, not the library's (out of scope).
  note "QEMU exit status $status after the close ($name)"
  rm -rf "$CLONE"; CLONE=""
}

: >"$RESULTS"
{
  echo "window walk, $(date '+%Y-%m-%d %H:%M')"
  echo "checkout $(git -C "$ROOT" rev-parse --short HEAD 2>/dev/null), QEMU $QEMU"
  echo "Ambrosia $AMBROSIA, bundle $BUNDLE, guest $VM_DIR"
  echo "host $(sw_vers -productVersion), $(sysctl -n machdep.cpu.brand_string), screen max $(refresh_hz) Hz"
} >>"$RESULTS"

cat <<EOF
The walk of the window: three boots of $VM_DIR, about 14 minutes.
Results go to $RESULTS. Keep the Mac on its built-in screen unless a step
asks for another. Have the guest's Terminal handy: some steps run a command
in it. While the window is in front every key is the guest's, ⌘ shortcuts
too, but ⌃⌘F and the system's own (⌘Tab, ⌘Space): click here to answer.
EOF
wait_for "Close other GPU-heavy apps"

# ---------------------------------------------------------------- boot 1
boot windowed || exit 1

step O1 "One window opened by itself (QEMU runs with -display none), titled \"Reims vGPU\" (test: handle::a_window_s_title_is_reims_vgpu_and_its_port)."
step O2 "The VM is an app: a Dock icon and a ⌘Tab entry, both reims-vgpu's icon at the size of the others, and a menu bar with Quit, Hide and Hide Others, and a Window menu with Minimize, Zoom and Full Screen (test: icon::the_icon_decodes_at_its_size)."
step O3 "The window opened at 1920x1080 points (the device's default resolution), a guest pixel per host point, shrunk to fit the screen's visible area where it does not fit (not at half size), and the guest's desktop fills it at its pixels: HiDPI on a Retina screen, so it looks like the window's size in points, and sharp (tests: geometry::a_new_window_*, geometry::the_layout_carries_the_screen_s_scale)."
step P6 "Through the boot the window kept the size it opened at: Ambrosia's console and the kernel's progress showed in it, fitted, and the desktop came up filling it, with no resize of the window (tests: geometry::a_mode_change_refits_the_image)."
step O4 "Display i opens on screen i: with only the built-in screen, the window is on it. With a second screen, skip unless REIMS_VGPU_WINDOW_SCREENS was set (tests: screens::*)."
step O5 "Two windows on one screen cascade: the reims-graphics device has one display, so skip (tests: native::macos::shell::windows_on_one_screen_cascade, native::macos::shell::a_cascade_stays_on_the_screen, native::macos::shell::a_cascaded_window_shrinks_rather_than_overlap)."
step M1 "In the guest's System Settings > Displays: one mode, the window's size in pixels with its width a multiple of 16 and its height even, HiDPI on a Retina screen, at the rate the host screen is set to (its highest is $(refresh_hz) Hz here) (tests: geometry::a_drawable_offers_a_mode_a_multiple_of_16_wide_drawn_unscaled, screens::a_screen_runs_at_its_current_mode_s_rate)."
step P1 "Colours look as on the host (sRGB, not stretched over a P3 screen's gamut): the guest's wallpaper and System Settings' accent colours are no more saturated than the host's own."
step P2 "One GPU pass with the display's gamma and colour matrix: nothing looks washed out or too dark, and the image has no tearing or stale bands."

wait_for "Open the guest's Terminal (its Finder: Applications > Utilities), click into it and run: while :; do date; done   (the text scrolls without pause); keep the window frontmost and uncovered"
r=$(rates 8)
echo "  measured: $r (screen max $(refresh_hz) Hz)"
record P3 MEAS "$r, screen max $(refresh_hz) Hz"
step P3 "Each guest frame is drawn as it arrives, up to the screen's rate: the guest's rate above is about the screen's ($(refresh_hz)/s on ProMotion while the guest presents that fast), and the scrolling in the window is as smooth as that, with no frame held or skipped."

wait_for "Cover the guest window completely with another app's window (Terminal maximized on the host), leaving the guest's loop running"
r=$(rates 5)
echo "  measured while covered: $r"
record P4 MEAS "covered: $r"
wait_for "Uncover it"
r=$(rates 3)
echo "  measured after: $r"
record P4 MEAS "uncovered: $r"
step P4 "Nothing is drawn while the window is fully hidden, the guest's frames go on (its rate while covered as before), and it redraws when shown, with no stale image (test: surface::a_hidden_window_is_drawn_when_it_shows)."

wait_for "Minimize the window (its yellow button, or the Window menu's Minimize: ⌘M is the guest's) and leave it 5 s"
r=$(rates 5)
echo "  measured while minimized: $r"
record L2 MEAS "minimized: $r"
wait_for "Bring it back from the Dock, then stop the loop with ^C in the guest's Terminal"
step L2 "The VM keeps full speed with its window minimized: the guest rate while minimized is the one before (no App Nap)."

step P5 "Drag an edge: the window resizes by 16 pixels wide and 2 high at a time, and the guest takes each new size as its mode: its desktop re-lays out to fill the window, with no black beside it; a zoom or tiling, which take no steps, leaves at most 15 columns and a row of black at the right and bottom (tests: native::macos::shell::a_windowed_window_resizes_by_a_mode_s_steps, geometry::a_drawable_offers_a_mode_a_multiple_of_16_wide_drawn_unscaled)."
step P7 "Native full screen (the green button, and ⌃⌘F, the one ⌘ shortcut the window keeps from the guest): the guest takes the full-screen window's size as its mode and fills it; leaving it restores the window, and the guest takes its size again (test: native::macos::input::control_command_f_is_the_window_s)."
step P8 "Sharp: one guest pixel per screen pixel, guest text crisp at every window size. With a second screen of another scale, move the window there: still sharp, the guest told the new screen's scale (tests: geometry::the_layout_carries_the_screen_s_scale). Otherwise check the built-in screen only."

step I1 "Pointer: absolute, where the host's is over the image, held at the nearest edge outside it (tests: geometry::the_pointer_*)."
step I2 "Left, right, middle and (if your mouse has them) side buttons click and drag; a drag in a guest window stops at the image's edge and drops in the guest where its button comes up (tests: native::macos::input::a_click_in_the_image_is_sent_with_its_button, native::macos::input::a_drag_keeps_going_outside_the_window)."
step I3 "Click another host app, then click a button in the guest: that one click brings the window forward and presses the button (test: native::macos::input::the_click_that_makes_the_window_key_is_sent)."
step C1 "With the window in front, with no click first and no setting: ⌘A, ⌘W and ⌘Q go to the guest (⌘Q quits the guest's frontmost app, not the VM), and the VM's own menu does not flash (test: native::macos::input::command_keys_reach_the_guest_not_the_menu)."
step C2 "The system's own shortcuts stay the host's: ⌘Tab, ⌘Space, Mission Control (⌃↑, or three fingers up on a trackpad) and the screenshot keys."
step C2e "Nothing holds the pointer: it leaves the image at every edge, for the bars, the title bar, the menu bar, the Dock and other windows, and an edge or corner of the window resizes it right after clicks in the guest (test: native::macos::input::the_pointer_is_sent_over_the_image_alone_and_the_chord_alone_lets_go_of_nothing)."
step K1 "In the guest's TextEdit or Terminal: keys arrive by position (the guest's layout applies); left and right Shift, Control, Option and Command are told apart (try right Shift+A)."
step K2 "On an ISO keyboard, the key left of 1 and the key right of left Shift arrive as on a real ISO keyboard. Not ISO: skip (test: keymap::iso_swaps_section_and_grave)."
step K3 "Caps Lock toggles as on a Mac keyboard (one press on, one off)."
step K4 "A held key repeats at the guest's rate, with no doubled characters from the host's repeat (tests: keys::host_repeats_are_dropped, native::macos::input::host_repeats_are_dropped_at_the_view)."
step K5 "Key-ups under Command reach the guest: hold ⌘, tap A then release: the guest selects all once and no key stays down (test: native::macos::input::key_ups_under_command_reach_the_guest)."
step C3 "In a guest game that turns its camera by the mouse, or any app that hides the cursor while you move the mouse: the camera turns on past the image's edge, and the title names ⌃⌥⌘. Press ⌃⌥⌘ together: the pointer is let go where it was held, the title is \"Reims vGPU\" again, and no key stays down in the guest. No such app: skip (tests: grab::the_title_names_the_release_chord_while_something_holds, native::macos::input::the_release_chord_lifts_every_key_and_ends_a_game_s_lock)."
wait_for "Read this first: 10 s after Enter, Finder comes forward by itself. Press Enter, then click into the guest's TextEdit and hold a letter key until Finder comes"
sleep 10
open -a Finder
step C4 "Finder came forward while you held the key: the letter stopped repeating in the guest, and no key stays down there when you come back (test: native::macos::input::losing_focus_lifts_every_key_and_button)."

step S1 "Trackpad or Magic Mouse in a long guest page (Safari or System Settings): the guest scrolls as far as the host and coasts with momentum, as on the host (tests: native::macos::input::smooth_scrolling_sends_the_gesture_to_its_end, native::macos::input::appkit_phases_are_the_guests)."
step S2 "Horizontal scrolling reaches the guest (a wide page or Finder's column view)."
step S3 "A gesture begun over the image scrolls the guest to its end, momentum included, even when the pointer leaves the image; one begun over the black bars never scrolls the guest (tests: scroll::a_gesture_begun_*)."
step S4 "A mouse wheel, where you have one, scrolls the guest the lines the host gives, accelerated as on the host; the guest gets the physical direction, its own natural-scrolling setting decides (tests: scroll::*)."

step U1 "Over the image the cursor is the guest's (shape, hot spot, size, scaling with the window); over the bars and the title bar it is the host's arrow (test: native::macos::cursor::the_cursor_is_the_glyph_at_the_images_scale)."
step U2 "Typing in the guest's TextEdit hides the guest's cursor, and the window hides the host's over the image with it; the next move shows it where the pointer is (test: native::macos::cursor::a_hidden_guest_cursor_is_invisible)."

shot="$OUT/screendump.png"
echo "screendump $shot -f png" | nc -U "$OUT/monitor.sock" >/dev/null 2>&1
sleep 2
if [[ -s "$shot" ]]; then
  record L3 PASS "screendump wrote $(wc -c <"$shot" | tr -d ' ') bytes with the window open"
else
  record L3 FAIL "screendump wrote nothing with the window open"
fi
echo "  screendump: $(tail -1 "$RESULTS")"

wait_for "Close the window with its red button"
step L1 "Closing the window asks in a sheet on it: \"Turn off the VM?\", \"The VM turns off at once, as if its power were cut. Unsaved work in it is lost.\", Cancel (the default, Return) and Turn Off. Cancel: the window and the VM run on, no key stuck in the guest. Close it again and choose Turn Off: the VM powers off, and QEMU exits."
ended windowed

# ---------------------------------------------------------------- boot 2
boot borderless REIMS_VGPU_WINDOW_BORDERLESS=1 || exit 1
step B1 "Borderless: the window covers the whole screen, with no title bar; on a screen with a camera housing the image fits below it (test: geometry::the_image_fits_below_a_camera_housing)."
step B2 "The menu bar and the Dock hide while the VM is frontmost, and come back when another app is (⌘Tab away and back)."
step B3 "The window takes keys and clicks as a titled one does: click and type in the guest, below a camera housing too."
step M2 "In the guest's System Settings > Displays: one mode, the borderless window's pixels with its width a multiple of 16 and its height even, HiDPI on a Retina screen, at the rate the host screen is set to (its highest is $(refresh_hz) Hz here) (tests: geometry::a_drawable_offers_a_mode_a_multiple_of_16_wide_drawn_unscaled, screens::a_screen_runs_at_its_current_mode_s_rate)."
step B4 "Change the host's screen: System Settings > Displays, pick another \"Larger Text\"/\"More Space\" size: the window re-fills its screen, and the guest takes its new size. (With a second screen, unplugging it moves its window to the main screen.) Set it back afterwards."
wait_for "Press ⌘Tab for another app, then choose Quit on the VM's icon in the Dock (⌘Q is the guest's)"
step L4 "Quit asks once, in a sheet on the window; Cancel keeps the VM running; Quit again and Turn Off powers the VM off, and QEMU exits (test: native::macos::input::a_cancelled_close_leaves_nothing_held_and_the_input_goes_on)."
ended borderless

# ---------------------------------------------------------------- boot 3
boot chosen RESOLUTION=2560x1600 || exit 1
step M3 "resolution=2560x1600: the window opened for a 2560x1600 guest, a guest pixel per host point, shrunk to fit the screen's visible area where it does not fit, and the guest's desktop fills it at its pixels, HiDPI on a Retina screen (tests: geometry::a_new_window_shows_a_guest_point_per_host_point, geometry::a_new_window_shrinks_to_the_visible_area)."
wait_for "Close the window"
ended chosen

ended=1
echo
echo "=== results ($RESULTS) ==="
cat "$RESULTS"
fails=$(grep -c ' FAIL ' "$RESULTS")
echo
echo "$fails step(s) failed."
