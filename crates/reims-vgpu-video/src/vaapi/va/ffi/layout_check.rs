//! The bindings' layout tests' one step: this crate's structs and constants against the C headers'.

use std::io::Write;
use std::process::{Command, Stdio};

/// Compiles `layout_c`, which prints a line for each field and constant, against the installed
/// headers, and compares what it prints with `rust`, this crate's. `CC` picks the compiler (`cc`
/// by default), and `name` its temporary directory.
pub(crate) fn check_layout(
    name: &str,
    layout_c: &str,
    rust: &[String],
) -> Result<(), Box<dyn std::error::Error>> {
    let dir = std::env::temp_dir().join(format!("rvgv-{name}-{}", std::process::id()));
    std::fs::create_dir_all(&dir)?;
    let binary = dir.join("layout");
    let cc = std::env::var("CC").unwrap_or_else(|_| "cc".into());
    let mut compile = Command::new(cc)
        .args(["-Wno-overflow", "-x", "c", "-", "-o"])
        .arg(&binary)
        .stdin(Stdio::piped())
        .spawn()?;
    compile
        .stdin
        .take()
        .ok_or("no stdin")?
        .write_all(layout_c.as_bytes())?;
    if !compile.wait()?.success() {
        return Err("the C compiler failed".into());
    }
    let output = Command::new(&binary).output()?;
    std::fs::remove_dir_all(&dir)?;
    let c_lines: Vec<String> = String::from_utf8(output.stdout)?
        .lines()
        .map(str::to_owned)
        .collect();
    assert_eq!(rust, c_lines);
    Ok(())
}
