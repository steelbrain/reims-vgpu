//! Whether this computer has a way out to a network at all: where it has none, a request that
//! failed fails again, and there is nothing to wait for between two tries.

use std::io;
use std::net::{SocketAddr, UdpSocket};

/// Whether no route leads from this computer to the internet, over IPv4 or IPv6. The system is
/// asked by connecting a UDP socket, which looks the route up and sends nothing. The addresses are
/// ones that a computer online has a route to: a public DNS resolver's.
///
/// A computer on a network without internet has a route by this, and so has one with a VPN's alone:
/// a request may yet be answered there.
pub fn no_route() -> bool {
    #[cfg(any(test, feature = "testkit"))]
    if let Some(none) = NO_ROUTE_HERE.get() {
        return none;
    }
    let looked_up = |from: &str, to: &str| -> Option<io::Result<()>> {
        let [from, to] = [from, to].map(|a| a.parse::<SocketAddr>().ok());
        // A family this computer lacks gives no socket: no route by it either.
        let socket = UdpSocket::bind(from?).ok()?;
        Some(socket.connect(to?))
    };
    none_leads_out(&[
        looked_up("0.0.0.0:0", "1.1.1.1:443"),
        looked_up("[::]:0", "[2606:4700:4700::1111]:443"),
    ])
}

/// Whether each family, by what the system said of its route, or None where it has no socket of
/// it, has none.
fn none_leads_out(routes: &[Option<io::Result<()>>]) -> bool {
    use io::ErrorKind::{AddrNotAvailable, HostUnreachable, NetworkDown, NetworkUnreachable};
    let none = |e: &io::Error| {
        matches!(
            e.kind(),
            NetworkUnreachable | HostUnreachable | NetworkDown | AddrNotAvailable
        )
    };
    (routes.iter()).all(|r| r.as_ref().is_none_or(|r| r.as_ref().is_err_and(none)))
}

#[cfg(any(test, feature = "testkit"))]
thread_local! {
    /// What [`no_route`] says on this thread, for a test.
    pub static NO_ROUTE_HERE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A computer is without a way out only where neither family has one: a family it lacks, or
    /// whose network is unreachable, has none, and any other answer counts as a route.
    #[test]
    fn a_route_by_either_family_leads_out() {
        let unreachable = || Some(Err(io::ErrorKind::NetworkUnreachable.into()));
        assert!(none_leads_out(&[unreachable(), unreachable()]));
        assert!(none_leads_out(&[unreachable(), None]));
        assert!(!none_leads_out(&[unreachable(), Some(Ok(()))]));
        assert!(!none_leads_out(&[Some(Ok(())), None]));
        let refused = Some(Err(io::ErrorKind::PermissionDenied.into()));
        assert!(!none_leads_out(&[refused, unreachable()]));
    }
}
