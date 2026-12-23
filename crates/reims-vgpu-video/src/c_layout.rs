//! The bindings checked against the C headers they are written from: a test lists what Rust
//! declares, one line each, as C would print it; a program made from that list is compiled against
//! the installed headers; and what it prints is compared with the list.

use std::io::Write as _;
use std::process::{Command, Stdio};

/// A struct's size and its fields' offsets, onto the lines `$out`: the C struct has the Rust one's
/// name, and so has each field but one given as `field => "cField"`.
macro_rules! layout {
    ($out:ident, $ty:ident: $($field:ident $(=> $c:literal)?),* $(,)?) => {
        $out.push(format!("{} size {}", stringify!($ty), ::core::mem::size_of::<$ty>()));
        $( $out.push(format!(
            "{}.{} {}",
            stringify!($ty),
            [$($c,)? stringify!($field)][0],
            ::core::mem::offset_of!($ty, $field)
        )); )*
    };
}

/// Each constant's value, onto the lines `$out`.
macro_rules! constants {
    ($out:ident, $($name:ident),* $(,)?) => {
        $( $out.push(format!("{} {}", stringify!($name), $name)); )*
    };
}

pub(crate) use {constants, layout};

/// A bit-field as its binding declares it.
pub(crate) trait Bits {
    /// Its bits, set, in its union's 32-bit word.
    fn set(&self) -> u32;
}

/// The bits of each bit-field of `list` in its union's word, onto the lines `out`. `within` is
/// where C has them: the struct, its union and the union's struct of bit-fields, as in
/// `VAPictureParameterBufferH264.seq_fields.bits`.
pub(crate) fn fields(out: &mut Vec<String>, within: &str, list: &[(&str, impl Bits)]) {
    for (name, field) in list {
        out.push(format!("{within}.{name} {:#x}", field.set()));
    }
}

/// The C statement that prints `line` as the headers have it: a line of [`layout`]'s,
/// [`fields`]' or [`constants`]'.
fn statement(line: &str) -> String {
    let (what, value) = line.rsplit_once(' ').unwrap_or((line, ""));
    if let Some(ty) = what.strip_suffix(" size") {
        return format!("printf(\"{what} %zu\\n\", sizeof({ty}));");
    }
    match what.split_once('.') {
        Some((ty, path)) if value.starts_with("0x") => {
            let union = path.split('.').next().unwrap_or(path);
            format!(
                "{{ {ty} v; memset(&v, 0, sizeof v); v.{path} = ~0u; \
                 printf(\"{what} %#x\\n\", (unsigned)v.{union}.value); }}"
            )
        }
        Some((ty, field)) => format!("printf(\"{what} %zu\\n\", offsetof({ty}, {field}));"),
        None if value.starts_with('-') => {
            format!("printf(\"{what} %lld\\n\", (long long)({what}));")
        }
        None => format!("printf(\"{what} %llu\\n\", (unsigned long long)({what}));"),
    }
}

/// Compares `rust`, this crate's lines, with what the installed `headers` give for each.
pub(crate) fn check_layout(
    name: &str,
    headers: &[&str],
    rust: &[String],
) -> Result<(), Box<dyn std::error::Error>> {
    let includes = headers.iter().map(|h| format!("#include <{h}>\n"));
    let statements = rust.iter().map(|line| format!("\t{}\n", statement(line)));
    let program: String = ["#include <stddef.h>\n#include <stdio.h>\n#include <string.h>\n".into()]
        .into_iter()
        .chain(includes)
        .chain(["int main(void) {\n".to_owned()])
        .chain(statements)
        .chain(["\treturn 0;\n}\n".to_owned()])
        .collect();
    check_program(name, &program, rust)
}

/// Compiles `program` against the installed headers and compares the lines it prints with `rust`.
/// `CC` picks the compiler (`cc` by default), and `name` its temporary directory.
pub(crate) fn check_program(
    name: &str,
    program: &str,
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
        .write_all(program.as_bytes())?;
    let compiled = compile.wait()?.success();
    let output = compiled
        .then(|| Command::new(&binary).output())
        .transpose()?;
    std::fs::remove_dir_all(&dir)?;
    let printed = String::from_utf8(output.ok_or("the C compiler failed")?.stdout)?;
    let c: Vec<&str> = printed.lines().collect();
    let differences: Vec<String> = (rust.iter().zip(&c))
        .filter(|(rust, c)| rust != c)
        .map(|(rust, c)| format!("rust: {rust}\n   c: {c}"))
        .collect();
    assert!(
        differences.is_empty() && rust.len() == c.len(),
        "{} of {} lines differ ({} printed):\n{}",
        differences.len(),
        rust.len(),
        c.len(),
        differences.join("\n")
    );
    Ok(())
}

/// Each kind of line has its C: a struct's size, a field's offset, one within an array, a
/// bit-field in its union's word, and a constant, below zero or not.
#[test]
fn each_line_has_its_c_statement() {
    for (line, c) in [
        (
            "VAImage size 120",
            r#"printf("VAImage size %zu\n", sizeof(VAImage));"#,
        ),
        (
            "D.layers[1].pitch 64",
            r#"printf("D.layers[1].pitch %zu\n", offsetof(D, layers[1].pitch));"#,
        ),
        (
            "S.flags.bits.reset 0x100",
            "{ S v; memset(&v, 0, sizeof v); v.flags.bits.reset = ~0u; \
             printf(\"S.flags.bits.reset %#x\\n\", (unsigned)v.flags.value); }",
        ),
        (
            "VAProfileNone -1",
            r#"printf("VAProfileNone %lld\n", (long long)(VAProfileNone));"#,
        ),
        (
            "VA_INVALID_ID 4294967295",
            r#"printf("VA_INVALID_ID %llu\n", (unsigned long long)(VA_INVALID_ID));"#,
        ),
    ] {
        assert_eq!(statement(line), c);
    }
}
