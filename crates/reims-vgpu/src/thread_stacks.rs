//! The stack of every thread the library starts, read from its sources: a driver's
//! (`DRIVER_STACK`), but for the threads named here, none of which calls one.

use std::path::Path;

use reims_vgpu_vulkan::core::rt::DRIVER_STACK;

/// The crates whose threads run in the host's process.
const CRATES: [&str; 6] = [
    "reims-vgpu",
    "reims-vgpu-graphics",
    "reims-vgpu-video",
    "reims-vgpu-vulkan",
    "reims-vgpu-window",
    "reims-vgpu-wireless",
];

/// The sources of tests alone, which no `#[cfg(test)]` of their own marks.
const TESTS: [&str; 7] = [
    "/testkit/",
    "/tests/",
    "tests.rs",
    "/video_harness",
    "/churn.rs",
    "/rt_test_end.rs",
    "/thread_stacks.rs",
];

/// Each start of a thread at another stack, and what the thread runs: no driver, and it lets go of
/// nothing a driver made.
const NO_DRIVER: [(&str, &str); 20] = [
    (
        "reims-vgpu-video/src/core/runtime.rs",
        "the hardware tests' and the examples' threads, at the same 8 MiB",
    ),
    (
        "reims-vgpu-vulkan/src/core/rt/thread.rs",
        "spawn_named itself, at the stack its caller gives",
    ),
    (
        "reims-vgpu-vulkan/src/core/trace.rs",
        "writes the trace's file",
    ),
    (
        "reims-vgpu-vulkan/src/os/compile_helper/macos.rs",
        "waits for the helper's parent to exit",
    ),
    (
        "reims-vgpu-vulkan/src/os/linux/threads.rs",
        "the platform's own, at the stack asked for; the heap's trim asks for less",
    ),
    (
        "reims-vgpu-vulkan/src/os/windows/threads.rs",
        "the platform's own, at the stack asked for",
    ),
    (
        "reims-vgpu-vulkan/src/recorder.rs",
        "writes the recorder's files",
    ),
    (
        "reims-vgpu-vulkan/src/rt_platform/gauge_log.rs",
        "reads the runtime's counters, and logs",
    ),
    (
        "reims-vgpu-window/src/host_drop.rs",
        "posts a dropped file over a socket",
    ),
    (
        "reims-vgpu-window/src/native/sdl_thread/dialog.rs",
        "asks a question in a dialog",
    ),
    (
        "reims-vgpu-wireless/src/bluetooth/device.rs",
        "reads the arbiter's socket",
    ),
    ("reims-vgpu/src/graphics.rs", "writes the counts' file"),
    ("reims-vgpu/src/graphics/copy_counts.rs", "logs counters"),
    (
        "reims-vgpu/src/graphics/decode/library.rs",
        "hashes a library's bytes",
    ),
    (
        "reims-vgpu/src/graphics/decode/surface_cache.rs",
        "copies pages in the CPU",
    ),
    (
        "reims-vgpu/src/graphics/decode/waits.rs",
        "logs a command buffer's long wait",
    ),
    ("reims-vgpu/src/graphics/decode/work.rs", "logs counters"),
    ("reims-vgpu/src/graphics/summary.rs", "logs counters"),
    ("reims-vgpu/src/graphics/trip.rs", "logs counters"),
    (
        "reims-vgpu/src/pool/takes.rs",
        "zeroes a take's bytes in the CPU",
    ),
];

/// The lines of `text` outside its `#[cfg(test)]` items at the first column.
fn product(text: &str) -> Vec<&str> {
    let (mut lines, mut tests) = (Vec::new(), false);
    for line in text.lines() {
        tests |= line.starts_with("#[cfg(") && line.contains("test");
        if !tests {
            lines.push(line);
        }
        tests &= !(line == "}" || line.ends_with(';') && !line.starts_with(' '));
    }
    lines
}

/// Adds to `found` each start of a thread under `dir` that names no driver's stack, as its
/// source's path from `crates`.
fn others(crates: &Path, dir: &Path, found: &mut Vec<String>) {
    for entry in std::fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        let name = (path.strip_prefix(crates).unwrap().to_str().unwrap()).replace('\\', "/");
        if path.is_dir() {
            others(crates, &path, found);
        } else if name.ends_with(".rs") && !TESTS.iter().any(|t| format!("{name}/").contains(t)) {
            let text = std::fs::read_to_string(&path).unwrap();
            let lines = product(&text);
            for (at, line) in lines.iter().enumerate() {
                let call = lines.get(at..lines.len().min(at + 9)).unwrap().join("\n");
                let raw = ["thread::Builder::new()", "thread::spawn(", "spawn_named("];
                if raw.iter().any(|start| line.contains(start))
                    && !call.contains("DRIVER_STACK")
                    && !line.trim_start().starts_with("//")
                {
                    found.push(name.clone());
                }
            }
        }
    }
}

/// Every thread the library starts that may call a driver has a driver's stack: a source that
/// starts one with another stack is on the list of those that call none.
#[test]
fn every_thread_that_may_call_a_driver_has_a_drivers_stack() {
    assert_eq!(DRIVER_STACK, 8 << 20);
    assert_eq!(reims_vgpu_graphics::threads::DRIVER_STACK, DRIVER_STACK);
    let crates = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    let mut found = Vec::new();
    for name in CRATES {
        others(crates, &crates.join(name).join("src"), &mut found);
    }
    found.sort_unstable();
    assert_eq!(found, NO_DRIVER.map(|(at, _)| at));
}
