//! The mode the device's option ROM offers (`firmware/src/ReimsGraphicsMode.h`), compiled by the
//! host's C compiler and run here: a display's own size, but never one smaller than the text
//! console of EDK2's firmware needs, which faults on it.

// A failure is the assertion (architecture 17.4).
#![allow(clippy::unwrap_used, clippy::panic)]

use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU32, Ordering};

/// Prints the mode chosen for each `width height room` of its arguments: `width height stride`,
/// or `none`.
const PROGRAM: &str = r#"
#include <stdio.h>
#include <stdlib.h>
#include "ReimsGraphicsMode.h"
int main(int argc, char **argv) {
  for (int i = 1; i + 2 < argc; i += 3) {
    REIMS_GRAPHICS_MODE m;
    if (ReimsGraphicsChooseMode(strtoull(argv[i], 0, 10), strtoull(argv[i + 1], 0, 10),
                                strtoull(argv[i + 2], 0, 10), &m))
      printf("%u %u %u\n", (unsigned)m.Width, (unsigned)m.Height, (unsigned)m.Stride);
    else
      printf("none\n");
  }
  return 0;
}
"#;

/// The modes offered for `asked`, each a display's preferred size and the region's room for its
/// framebuffer: `[width, height, stride]`.
fn offered(asked: &[(u32, u32, u64)]) -> Vec<Option<[u64; 3]>> {
    // `cargo test` runs the file's tests in one process, at once.
    static CALLS: AtomicU32 = AtomicU32::new(0);

    let dir = PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR").unwrap());
    let call = CALLS.fetch_add(1, Ordering::Relaxed);
    let name = format!("rgfx-firmware-mode-{}-{call}", std::process::id());
    let tmp = std::env::temp_dir().join(name);
    std::fs::create_dir_all(&tmp).unwrap();
    let (source, program) = (tmp.join("mode.c"), tmp.join("mode.exe"));
    std::fs::write(&source, PROGRAM).unwrap();
    let built = Command::new("cc")
        .args(["-std=c11", "-Wall", "-Wextra", "-Werror"])
        .arg("-I")
        .arg(dir.join("../../firmware/src"))
        .arg("-I")
        .arg(dir.join("include"))
        .arg(&source)
        .arg("-o")
        .arg(&program)
        .output()
        .unwrap();
    let ran = built.status.success().then(|| {
        Command::new(&program)
            .args(
                (asked.iter())
                    .flat_map(|(w, h, room)| [w.to_string(), h.to_string(), room.to_string()]),
            )
            .output()
            .unwrap()
    });
    std::fs::remove_dir_all(&tmp).unwrap();
    let ran = ran.unwrap_or_else(|| panic!("{}", String::from_utf8_lossy(&built.stderr)));
    assert!(ran.status.success());
    let modes: Vec<_> = (String::from_utf8(ran.stdout).unwrap().lines())
        .map(|line| {
            let n: Vec<u64> = line.split(' ').flat_map(str::parse).collect();
            n.try_into().ok()
        })
        .collect();
    assert_eq!(modes.len(), asked.len());
    modes
}

/// More room than the host takes a scanout of
const ROOM: u64 = 1 << 32;

/// A display's own size is offered as it is, and 1920 × 1080 where none is known or it has no room
#[test]
fn a_display_is_offered_its_own_size() {
    assert_eq!(
        offered(&[
            (1920, 1080, ROOM),
            (1824, 1032, ROOM),
            (640, 480, ROOM),
            (1200, 1920, ROOM),
            (0, 0, ROOM),
            (65535, 65535, ROOM),
            (2560, 1440, 1920 * 1080 * 4),
            (1920, 1080, 4096),
        ]),
        [
            Some([1920, 1080, 7680]),
            Some([1824, 1032, 7424]),
            Some([640, 480, 2560]),
            Some([1200, 1920, 4864]),
            Some([1920, 1080, 7680]),
            Some([1920, 1080, 7680]),
            Some([1920, 1080, 7680]),
            None,
        ]
    );
}

/// A window tiled 464 × 1054 got that size as the firmware's only mode, whose text console, 80
/// columns by 25 rows of 8 × 19 pixels centred on it, then began at -88 and read past its glyphs:
/// the VM's restart ended in the firmware's fault. No mode has a side under 640 or 480; a smaller
/// display gets the smallest mode of its shape, or 1920 × 1080 where that has no room
#[test]
fn no_mode_is_smaller_than_the_firmwares_console() {
    assert_eq!(
        offered(&[
            (464, 1054, ROOM),
            (1824, 300, ROOM),
            (320, 200, ROOM),
            (639, 479, ROOM),
            (1, u32::MAX, ROOM),
            (u32::MAX, 1, ROOM),
        ]),
        [
            Some([640, 1454, 2560]),
            Some([2920, 480, 11776]),
            Some([768, 480, 3072]),
            Some([648, 480, 2816]),
            Some([1920, 1080, 7680]),
            Some([1920, 1080, 7680]),
        ]
    );
    let sizes = [1, 16, 100, 320, 464, 474, 479, 480, 639, 640, 1054, 3840];
    let asked: Vec<_> = (sizes.iter())
        .flat_map(|&w| sizes.map(|h| (w, h, ROOM)))
        .collect();
    for (asked, got) in asked.iter().zip(offered(&asked)) {
        let [width, height, _] = got.unwrap();
        assert!(width >= 640 && height >= 480, "{asked:?}: {width}x{height}");
    }
}
