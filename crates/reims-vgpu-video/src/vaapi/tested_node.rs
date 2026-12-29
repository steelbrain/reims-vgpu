//! The render node a test of VA-API opens, on a host of one GPU or several. In a job of the lab's
//! queue it is the node of the card the job holds (`crate::held_card`), and none where the job holds
//! none. Elsewhere it is the one `RVG_VAAPI_NODE` names, else the host's only one. A host of several
//! GPUs may hold one of them for the test and another for something else, so there the test fails
//! until the variable says which, rather than open the first.

use std::path::{Path, PathBuf};

use crate::held_card::{HOLDS_NONE, Held, Pci};

/// The variable that names the node.
const VARIABLE: &str = "RVG_VAAPI_NODE";

/// A render node of the host's.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Node {
    /// Its path in `/dev/dri`.
    path: String,
    /// Its card's PCI address as sysfs writes it, `0000:c8:00.0`; `None` for a card of another bus.
    address: Option<String>,
}

/// The render node under test (the module doc); panics, as the test fails, where the job holds no
/// card, or `RVG_VAAPI_NODE` names another than its card's, and outside a job where the host has
/// several, or none, and the variable names none. It opens no node.
#[allow(clippy::panic)] // A test's failure, in the `testkit` build the tests of reims-vgpu link
pub fn render_node() -> String {
    let named = std::env::var(VARIABLE).ok();
    // A link by the card's address, as udev makes them, names the node it leads to.
    let named = named.map(|node| match std::fs::canonicalize(&node) {
        Ok(at) => at.display().to_string(),
        Err(_) => node,
    });
    let nodes = render_nodes(Path::new("/dev/dri"), Path::new("/sys/class/drm"));
    crate::held_card::held()
        .and_then(|held| node_of(&held, named, &nodes))
        .unwrap_or_else(|why| panic!("{why}"))
}

/// The render nodes `dri` holds, by name, each with its card's address from `sysfs`.
fn render_nodes(dri: &Path, sysfs: &Path) -> Vec<Node> {
    let entries = std::fs::read_dir(dri).into_iter().flatten().flatten();
    let address = |device: PathBuf| {
        let at = std::fs::read_link(device).ok()?;
        Some(at.file_name()?.to_string_lossy().into_owned())
    };
    let mut nodes: Vec<Node> = entries
        .filter(|entry| entry.file_name().to_string_lossy().starts_with("renderD"))
        .map(|entry| Node {
            path: entry.path().display().to_string(),
            address: address(sysfs.join(entry.file_name()).join("device")),
        })
        .collect();
    nodes.sort_by(|a, b| a.path.cmp(&b.path));
    nodes
}

/// The node of `nodes`, the host's, to test on, in a job that holds `held`, where the variable reads
/// `named`; else what to tell who runs the test.
fn node_of(held: &Held, named: Option<String>, nodes: &[Node]) -> Result<String, String> {
    let named = named.filter(|node| !node.is_empty());
    let card = match held {
        Held::NoCard => return Err(HOLDS_NONE.to_owned()),
        Held::Card(card) => card.pci.map(|pci| (card, pci)),
        Held::NoJob => None,
    };
    if let Some((card, Pci { address, .. })) = card {
        let (domain, bus, device, function) = address;
        let address = format!("{domain:04x}:{bus:02x}:{device:02x}.{function:x}");
        let node = (nodes.iter())
            .find(|node| node.address.as_deref() == Some(address.as_str()))
            .ok_or_else(|| {
                format!(
                    "this test's job holds the GPU {}, which has no render node in /dev/dri",
                    card.name
                )
            })?;
        return match named {
            Some(named) if named != node.path => Err(format!(
                "{VARIABLE} names {named}, and this test's job holds the GPU of {}",
                node.path
            )),
            _ => Ok(node.path.clone()),
        };
    }
    match (named, nodes) {
        (Some(node), _) => Ok(node),
        (None, [only]) => Ok(only.path.clone()),
        (None, []) => Err("this host has no render node in /dev/dri to test VA-API on".to_owned()),
        (None, several) => {
            let several: Vec<&str> = several.iter().map(|node| node.path.as_str()).collect();
            Err(format!(
                "this host has several render nodes, {}: set {VARIABLE} to the one of the GPU to \
                 test",
                several.join(", ")
            ))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::held_card::Card;

    /// The nodes of two cards.
    fn two() -> [Node; 2] {
        [
            ("renderD128", "0000:03:00.0"),
            ("renderD129", "0000:c8:00.0"),
        ]
        .map(|(node, address)| Node {
            path: format!("/dev/dri/{node}"),
            address: Some(address.to_owned()),
        })
    }

    /// The card at bus `bus`.
    fn card(bus: u32) -> Held {
        Held::Card(Card {
            name: "the card".to_owned(),
            pci: Some(Pci {
                ids: (0x1234, 1),
                address: (0, bus, 0, 0),
            }),
        })
    }

    /// Outside a job the node named is the one tested, and a host's only node needs no name. With
    /// several and none named, a test takes none of them and says which variable names one.
    #[test]
    fn a_test_takes_the_node_named_or_the_hosts_only_one() {
        let nodes = two();
        let named = |node: &Node| Some(node.path.clone());
        let node_of = |named, nodes: &[Node]| node_of(&Held::NoJob, named, nodes);
        assert_eq!(node_of(named(&nodes[1]), &nodes), Ok(nodes[1].path.clone()));
        assert_eq!(node_of(None, &nodes[1..]), Ok(nodes[1].path.clone()));
        assert_eq!(
            node_of(Some(String::new()), &nodes[..1]),
            Ok(nodes[0].path.clone())
        );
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

    /// In a job the node is the held card's, named or not. Another card's node, though the variable
    /// names it or it is the host's only one, is never opened.
    #[test]
    fn a_test_in_a_job_takes_the_node_of_the_card_it_holds() {
        let nodes = two();
        let second = nodes[1].path.clone();
        assert_eq!(node_of(&card(0xc8), None, &nodes), Ok(second.clone()));
        assert_eq!(
            node_of(&card(0xc8), Some(second.clone()), &nodes),
            Ok(second.clone())
        );
        let first = Some(nodes[0].path.clone());
        let why = node_of(&card(0xc8), first, &nodes).unwrap_err();
        assert!(
            why.contains("RVG_VAAPI_NODE names /dev/dri/renderD128"),
            "{why}"
        );
        let why = node_of(&card(0xc8), None, &nodes[..1]).unwrap_err();
        assert!(why.contains("the card, which has no render node"), "{why}");
        for named in [None, Some(second)] {
            assert_eq!(
                node_of(&Held::NoCard, named, &nodes[1..]),
                Err(HOLDS_NONE.to_owned())
            );
        }
    }
}
