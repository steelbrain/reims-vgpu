//! Each wire record's size, as the committed header lays it out, against the table pinned to the
//! wire's version, `include/reims_graphics_wire_sizes.h` (docs/graphics-kext/design.md, "The
//! wire's version"): a record whose size changed without `RGFX_VERSION` moving is one a guest of
//! that version misreads. The header is cbindgen's of `wire`'s and `ops`' records, which `cargo
//! xtask header --check` holds it to, so its sizes are the records' own. The guest checks the same
//! table as it compiles the header (`guest/kext/tests/wire_sizes_test.cpp`).

// A failure is the assertion (architecture 17.4).
#![allow(clippy::unwrap_used)]

use reims_vgpu_graphics::wire::RGFX_VERSION;
use std::collections::BTreeSet;
use std::path::PathBuf;
use std::process::Command;

/// The crate's `include` directory, which holds the header and the table.
fn include_dir() -> PathBuf {
    PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR").unwrap()).join("include")
}

/// The table's text.
fn table() -> String {
    std::fs::read_to_string(include_dir().join("reims_graphics_wire_sizes.h")).unwrap()
}

/// The version the table pins its sizes to: its `RGFX_WIRE_SIZES_VERSION`.
fn table_version(table: &str) -> u32 {
    table
        .lines()
        .find_map(|l| l.strip_prefix("#define RGFX_WIRE_SIZES_VERSION "))
        .unwrap()
        .trim()
        .parse()
        .unwrap()
}

/// The table's rows, each a record's name and its size in bytes, in the table's order.
fn rows(table: &str) -> Vec<(String, u64)> {
    table
        .lines()
        .filter_map(|l| l.strip_prefix("RGFX_WIRE_SIZE("))
        .map(|l| {
            let (name, size) = l.strip_suffix(')').unwrap().split_once(", ").unwrap();
            (name.to_owned(), size.parse().unwrap())
        })
        .collect()
}

/// The table is pinned to the version the host speaks: one that moved without its table, or a
/// table moved without the version, fails here
#[test]
fn the_size_table_is_pinned_to_the_wire_s_version() {
    assert_eq!(
        table_version(&table()),
        RGFX_VERSION,
        "include/reims_graphics_wire_sizes.h pins its sizes to another version than \
         RGFX_VERSION: pin the records' sizes at the version the wire speaks"
    );
}

/// The table's register rows, each a register's name and its offset in BAR 0, in the table's
/// order.
fn registers(table: &str) -> Vec<(String, u32)> {
    table
        .lines()
        .filter_map(|l| l.strip_prefix("RGFX_WIRE_REGISTER("))
        .map(|l| {
            let (name, at) = l.strip_suffix(')').unwrap().split_once(", ").unwrap();
            let at = u32::from_str_radix(at.strip_prefix("0x").unwrap(), 16).unwrap();
            (name.to_owned(), at)
        })
        .collect()
}

/// The table has one row for each register of BAR 0 the header defines and names none other, no
/// two at one offset, so a new register takes its offset at the version it lands in, and one
/// that moved fails `each_wire_record_keeps_its_size_at_the_wire_s_version`
#[test]
fn the_layout_table_names_each_register_of_the_header_once() {
    let header = std::fs::read_to_string(include_dir().join("reims_graphics_wire.h")).unwrap();
    let defined: BTreeSet<&str> = header
        .lines()
        .filter_map(|l| l.strip_prefix("#define RGFX_REG_"))
        .filter_map(|l| l.split_whitespace().next())
        .collect();
    assert!(
        defined.len() >= 20,
        "only {} registers found",
        defined.len()
    );
    let table = table();
    let rows = registers(&table);
    let named: BTreeSet<&str> = rows
        .iter()
        .map(|(n, _)| n.strip_prefix("RGFX_REG_").unwrap())
        .collect();
    let offsets: BTreeSet<u32> = rows.iter().map(|(_, at)| *at).collect();
    assert_eq!(named.len(), rows.len(), "a register has two rows");
    assert_eq!(offsets.len(), rows.len(), "two registers share an offset");
    let missing: Vec<_> = defined.difference(&named).collect();
    let unknown: Vec<_> = named.difference(&defined).collect();
    assert!(
        missing.is_empty() && unknown.is_empty(),
        "registers without a row: {missing:?}; rows of no register: {unknown:?}"
    );
}

/// The table has one row for each record of the header and names none other, so a new record
/// takes its size at the version it lands in
#[test]
fn the_size_table_names_each_record_of_the_header_once() {
    let header = std::fs::read_to_string(include_dir().join("reims_graphics_wire.h")).unwrap();
    let records: BTreeSet<&str> = header
        .lines()
        .filter_map(|l| l.strip_prefix("} ")?.strip_suffix(';'))
        .filter(|n| n.starts_with("Rgfx"))
        .collect();
    assert!(records.len() > 300, "only {} records found", records.len());
    let table = table();
    let rows = rows(&table);
    let named: BTreeSet<&str> = rows.iter().map(|(n, _)| n.as_str()).collect();
    assert_eq!(named.len(), rows.len(), "a record has two rows");
    let missing: Vec<_> = records.difference(&named).collect();
    let unknown: Vec<_> = named.difference(&records).collect();
    assert!(
        missing.is_empty() && unknown.is_empty(),
        "records without a row: {missing:?}; rows of no record: {unknown:?}"
    );
}

/// Each record of the header has the size the table pins at the wire's version, and each register
/// its offset, in C11 as the option ROM compiles it and in C++17 as the kext does: a size or an
/// offset that moved fails here, naming each, and moves `RGFX_VERSION` on
#[test]
fn each_wire_record_keeps_its_size_at_the_wire_s_version() {
    for (language, std) in [("c", "-std=c11"), ("c++", "-std=c++17")] {
        let checks = "#include \"reims_graphics_wire.h\"\n\
             #ifdef __cplusplus\n#define CHECK(e, m) static_assert(e, m)\n\
             #else\n#define CHECK(e, m) _Static_assert(e, m)\n#endif\n\
             #define RGFX_WIRE_SIZE(T, n) CHECK(sizeof(T) == n, #T \" changed size \
             without RGFX_VERSION moving\");\n\
             #define RGFX_WIRE_REGISTER(R, at) CHECK(R == at, #R \" moved without \
             RGFX_VERSION moving\");\n\
             #include \"reims_graphics_wire_sizes.h\"\n\
             CHECK(RGFX_WIRE_SIZES_VERSION == RGFX_VERSION, \"the table's version\");\n\
             int main(void) { return 0; }\n";
        let tmp = std::env::temp_dir().join(format!(
            "rgfx-wire-sizes-{}-{language}.c",
            std::process::id()
        ));
        std::fs::write(&tmp, checks).unwrap();
        let out = Command::new("cc")
            .args(["-x", language, std, "-Wall", "-Wextra", "-Werror"])
            .arg("-fsyntax-only")
            .arg("-I")
            .arg(include_dir())
            .arg(&tmp)
            .output()
            .unwrap();
        let _ = std::fs::remove_file(&tmp);
        let stderr = String::from_utf8_lossy(&out.stderr);
        let moved: Vec<&str> = stderr
            .lines()
            .filter(|l| {
                l.contains("changed size without RGFX_VERSION moving")
                    || l.contains("moved without RGFX_VERSION moving")
                    || l.contains("evaluates to")
            })
            .collect();
        assert!(
            out.status.success(),
            "{language}: records whose size, or registers whose offset, differs from \
             include/reims_graphics_wire_sizes.h at version {RGFX_VERSION}: move RGFX_VERSION \
             on by one and pin the new sizes and offsets at it (docs/graphics-kext/design.md, \
             \"The wire's version\"):\n{}\n{stderr}",
            moved.join("\n")
        );
    }
}
