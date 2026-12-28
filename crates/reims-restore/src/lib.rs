//! reims-restore: restores macOS from an IPSW onto an arm64 VM's disk, as Apple's restore would,
//! without Apple's tools or code (docs/design.md). It reads the IPSW where it lies, decrypts and
//! decompresses its images as it copies them, asks Apple's TSS for the VM's tickets, and writes
//! the disk, its auxiliary storage and the VM's ECID itself, on any host.

// Tests rename and wait as they like: nextest ends one that stands still.
#![cfg_attr(test, allow(clippy::disallowed_methods))]

pub mod aea;
mod ahead;
pub mod anchors;
pub mod asif;
// The file is not `aux.rs`: AUX is a device name Windows keeps, which no file there takes, so git
// for Windows checks out no tree holding it.
#[path = "aux_storage.rs"]
pub mod aux;
pub mod catalog;
pub mod containers;
pub mod download;
pub mod erased;
pub mod gpt;
pub mod http;
pub mod image;
pub mod img4;
pub mod import;
pub mod ipsw;
pub mod kernelcache;
pub mod manifest;
pub mod mtree;
pub mod net;
pub mod own_patches;
pub mod pipeline;
pub mod plan;
pub mod policy;
pub mod policy_nonce;
pub mod releases;
pub mod signed;
pub mod sys;
pub mod tss;
pub mod udif;
pub mod upgrade;
pub mod xml_plist;

pub use reims_apfs::source;

/// The User-Agent of every request the tool makes (Apple's TSS, key service and CDN): the one
/// community restore tools send to these endpoints, fixed, naming nothing of the host, its user
/// or this project.
pub const USER_AGENT: &str = "InetURL/1.0";

#[cfg(any(test, feature = "testkit"))]
pub mod test_server;

/// The headers each of the tool's HTTP clients sends, read off a local server.
#[cfg(test)]
pub(crate) mod sent_headers {
    use crate::test_server::Server;

    /// The header lines of the one request `send` makes to the URL it is given: lowercased
    /// names, in the order sent.
    pub fn of(send: impl FnOnce(&str)) -> Vec<(String, String)> {
        let s = Server::start(|_, _| (200, vec![], vec![]));
        send(&s.url("/k"));
        let mut requests = s.requests();
        assert_eq!(requests.len(), 1, "{requests:?}");
        requests.remove(0).headers
    }

    /// Checks that `h` holds the fixed User-Agent and no header beyond the host, the User-Agent,
    /// ureq's accept headers and `extra`.
    pub fn assert_pinned(h: &[(String, String)], extra: &[&str]) {
        let ua = h
            .iter()
            .find(|(k, _)| k == "user-agent")
            .map(|(_, v)| v.as_str());
        assert_eq!(ua, Some(crate::USER_AGENT));
        for (k, v) in h {
            assert!(
                ["host", "user-agent", "accept", "accept-encoding"].contains(&k.as_str())
                    || extra.contains(&k.as_str()),
                "unexpected header {k}: {v}"
            );
        }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn the_user_agent_is_the_fixed_one() {
        assert_eq!(crate::USER_AGENT, "InetURL/1.0");
    }
}
