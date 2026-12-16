//! The check that tier 2's harness stays out of every host's build: the `testkit` feature that
//! builds it (the virtual controller as a radio, its peers, the guest's test init) is never a
//! default, no crate's manifest turns it on outside its dev-dependencies, the harness's binary
//! needs it, and the arbiter's own binary names none of it. So the arbiter as shipped, and the C
//! library, which links nothing of this crate, are built without it.

/// What breaks the rule, one line each, from the crate's manifest (`own`), the workspace's other
/// manifests (`others`: path and text) and the arbiter's binary's source (`shipped`); empty where
/// the harness stays out.
pub fn findings(own: &str, others: &[(String, String)], shipped: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut section = String::new();
    let mut tier2_bin = false;
    let mut tier2_gated = false;
    for line in own.lines() {
        let t = line.trim();
        if t.starts_with('[') {
            section = t.to_owned();
            continue;
        }
        if section == "[features]" && t.starts_with("default") && t.contains("testkit") {
            out.push(format!("the crate's default features name testkit: {t}"));
        }
        if section == "[[bin]]" {
            if t.starts_with("name") && t.contains("reims-vgpu-bt-tier2") {
                tier2_bin = true;
            }
            if tier2_bin && t.starts_with("required-features") && t.contains("\"testkit\"") {
                tier2_gated = true;
            }
        }
    }
    if !tier2_bin || !tier2_gated {
        out.push("the binary reims-vgpu-bt-tier2 is not built only under testkit".to_owned());
    }
    for (path, text) in others {
        let mut section = String::new();
        for (i, line) in text.lines().enumerate() {
            let t = line.trim();
            if t.starts_with('[') {
                section = t.to_owned();
                continue;
            }
            let deps = section.contains("dependencies") && !section.contains("dev-dependencies");
            if deps && t.starts_with("reims-vgpu-bt-arbiter") && t.contains("testkit") {
                out.push(format!(
                    "{path}:{}: reims-vgpu-bt-arbiter's testkit outside dev-dependencies",
                    i.saturating_add(1)
                ));
            }
        }
    }
    for name in ["virt", "tier2"] {
        if shipped.contains(&format!("::{name}")) || shipped.contains(&format!("{name}::")) {
            out.push(format!("the arbiter's binary names the module {name}"));
        }
    }
    out
}
