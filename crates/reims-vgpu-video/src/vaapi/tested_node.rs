//! The render node a test of VA-API opens, on a host of one GPU or several: the one
//! `RVG_VAAPI_NODE` names, else the host's only one. A host of several GPUs may hold one of them
//! for the test and another for something else, so there the test fails until the variable says
//! which, rather than open the first.

use std::path::Path;

/// The variable that names the node.
const VARIABLE: &str = "RVG_VAAPI_NODE";

/// The render node under test (the module doc); panics, as the test fails, where the host has
/// several, or none, and `RVG_VAAPI_NODE` names none. It opens no node.
#[allow(clippy::panic)] // A test's failure, in the `testkit` build the tests of reims-vgpu link
pub fn render_node() -> String {
    let named = std::env::var(VARIABLE).ok();
    node_of(named, &render_nodes(Path::new("/dev/dri"))).unwrap_or_else(|why| panic!("{why}"))
}

/// The render nodes `dri` holds, by name.
fn render_nodes(dri: &Path) -> Vec<String> {
    let entries = std::fs::read_dir(dri).into_iter().flatten().flatten();
    let mut nodes: Vec<String> = entries
        .filter(|entry| entry.file_name().to_string_lossy().starts_with("renderD"))
        .map(|entry| entry.path().display().to_string())
        .collect();
    nodes.sort();
    nodes
}

/// The node of `nodes`, the host's, to test on, where the variable reads `named`; else what to
/// tell who runs the test.
fn node_of(named: Option<String>, nodes: &[String]) -> Result<String, String> {
    match (named.filter(|node| !node.is_empty()), nodes) {
        (Some(node), _) => Ok(node),
        (None, [only]) => Ok(only.clone()),
        (None, []) => Err("this host has no render node in /dev/dri to test VA-API on".to_owned()),
        (None, several) => Err(format!(
            "this host has several render nodes, {}: set {VARIABLE} to the one of the GPU to test",
            several.join(", ")
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The node named is the one tested, and a host's only node needs no name. With several and
    /// none named, a test takes none of them and says which variable names one.
    #[test]
    fn a_test_takes_the_node_named_or_the_hosts_only_one() {
        let nodes = ["/dev/dri/renderD128", "/dev/dri/renderD129"].map(str::to_owned);
        let named = |node: &str| Some(node.to_owned());
        assert_eq!(node_of(named(&nodes[1]), &nodes), Ok(nodes[1].clone()));
        assert_eq!(node_of(None, &nodes[1..]), Ok(nodes[1].clone()));
        assert_eq!(node_of(named(""), &nodes[..1]), Ok(nodes[0].clone()));
        assert_eq!(
            node_of(None, &nodes),
            Err(
                "this host has several render nodes, /dev/dri/renderD128, /dev/dri/renderD129: \
                 set RVG_VAAPI_NODE to the one of the GPU to test"
                    .to_owned()
            )
        );
        assert!(node_of(None, &[]).is_err());
    }
}
