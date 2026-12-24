//! The mend: the host's Bluetooth service, BlueZ, gets back an adapter it lost as the sharing
//! service gave it back.
//!
//! BlueZ refuses an adapter that comes while it has another of the same address, as H is R's, and
//! does not try it again; the runner closes H first for that ([`crate::runner`]). Services from
//! before it did gave R back first, and could so leave the host with no adapter, though the kernel
//! had it. BlueZ asks anew for each adapter the kernel hands it, and the kernel does so whenever a
//! user channel closes. So R is taken and let go once more, with no H beside it, and BlueZ has it.
//!
//! The service's binary mends as `--mend`: systemd runs that after each end of the service, a
//! kill's and a crash's among them, and the installer runs it once as it renews the service.
//!
//! R is touched only where BlueZ runs and does not have it ([`State::Lost`]), and that has held for
//! [`LOOKS`] looks, as BlueZ needs some time for an adapter that has just come. It is left alone
//! while a service has it, and where it is switched off.

use std::io;

/// How often BlueZ is looked at, [`Host::pause`] apart, before the adapter is lost, and again after
/// it was given back: 3 s, where BlueZ had a real adapter some 350 ms after its return.
pub const LOOKS: usize = 30;

/// How the host's adapter is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum State {
    /// BlueZ has it.
    There,
    /// The kernel has it, and BlueZ, which runs, does not.
    Lost,
    /// A program has taken it, as the service does, a virtual adapter has its address, or the
    /// kernel is still setting it up.
    Taken,
    /// Its switch is off.
    SwitchedOff,
    /// The host runs no BlueZ.
    NoBluez,
}

/// What a mend did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mended {
    /// Nothing, as the adapter was in this state.
    Untouched(State),
    /// BlueZ had lost the adapter, and has it again.
    Back,
    /// BlueZ had lost the adapter, and still does not have it.
    StillLost,
}

/// The host, as a mend sees it.
pub trait Host {
    /// How its adapter is now.
    fn state(&mut self) -> io::Result<State>;
    /// Takes the adapter and gives it back.
    fn take_and_give_back(&mut self) -> io::Result<()>;
    /// Waits a tenth of a second.
    fn pause(&mut self);
}

/// Has BlueZ have its adapter again on `host`, where it lost it. Err where the host could not be
/// asked, the adapter untouched then, or could not after.
pub fn mend(host: &mut impl Host) -> io::Result<Mended> {
    let state = settled(host)?;
    if state != State::Lost {
        return Ok(Mended::Untouched(state));
    }
    // Where the take fails, the kernel may still have handed the adapter to BlueZ again: the looks
    // say so (net/bluetooth/hci_sock.c, hci_sock_bind).
    if let Err(e) = host.take_and_give_back() {
        log::warn!("the adapter could not be taken to give it back: {e}");
    }
    Ok(match settled(host)? {
        State::There => Mended::Back,
        _ => Mended::StillLost,
    })
}

/// How `host`'s adapter is, looked at until it is not lost, [`LOOKS`] times at most.
fn settled(host: &mut impl Host) -> io::Result<State> {
    for _ in 1..LOOKS {
        let state = host.state()?;
        if state != State::Lost {
            return Ok(state);
        }
        host.pause();
    }
    host.state()
}

#[cfg(target_os = "linux")]
pub use adapter::Adapter;

/// The host's real adapter.
#[cfg(target_os = "linux")]
mod adapter {
    use std::io;
    use std::time::Duration;

    use reims_vgpu_wireless::bluetooth::bluez::{self, Has};

    use super::{Host, State};
    use crate::ends;

    /// The adapter hciN of this computer.
    #[derive(Debug)]
    pub struct Adapter(pub u16);

    impl Host for Adapter {
        fn state(&mut self) -> io::Result<State> {
            let index = self.0;
            if ends::has_a_twin(index)? || !ends::is_the_hosts(index)? {
                return Ok(State::Taken);
            }
            Ok(match bluez::has(index)? {
                Has::Adapter => State::There,
                Has::NoBluez => State::NoBluez,
                Has::NoAdapter if ends::is_switched_off(index)? => State::SwitchedOff,
                Has::NoAdapter => State::Lost,
            })
        }

        fn take_and_give_back(&mut self) -> io::Result<()> {
            ends::real(self.0).map(drop)
        }

        fn pause(&mut self) {
            std::thread::sleep(Duration::from_millis(100));
        }
    }
}

#[cfg(test)]
mod tests {
    use std::io;

    use super::{Host, LOOKS, Mended, State, mend};

    /// A host whose adapter is in the first of `states` at the first look and so on, the last
    /// staying, and in the first of `after` once it was given back.
    struct Made {
        states: Vec<State>,
        after: Vec<State>,
        looks: usize,
        taken: usize,
        /// Whether its adapter can be taken.
        free: bool,
    }

    impl Host for Made {
        fn state(&mut self) -> io::Result<State> {
            let last = self.states.len() - 1;
            let state = self.states[self.looks.min(last)];
            self.looks += 1;
            Ok(state)
        }

        fn take_and_give_back(&mut self) -> io::Result<()> {
            self.taken += 1;
            self.looks = 0;
            self.states = self.after.clone();
            if self.free {
                Ok(())
            } else {
                Err(io::ErrorKind::ResourceBusy.into())
            }
        }

        fn pause(&mut self) {}
    }

    /// What a mend of the host made of `states` and `after` does, and how often it took the
    /// adapter.
    fn mended(states: &[State], after: &[State], free: bool) -> (Mended, usize) {
        let mut host = Made {
            states: states.to_vec(),
            after: after.to_vec(),
            looks: 0,
            taken: 0,
            free,
        };
        (mend(&mut host).unwrap(), host.taken)
    }

    /// The adapter is touched only where it stays lost: not one BlueZ has, one on its way to it,
    /// one that a service has or that is switched off, nor on a host without BlueZ.
    #[test]
    fn only_a_lost_adapter_is_touched() {
        use State::{Lost, NoBluez, SwitchedOff, Taken, There};
        for state in [There, Taken, SwitchedOff, NoBluez] {
            let done = Mended::Untouched(state);
            assert_eq!(mended(&[state], &[state], true), (done, 0));
            assert_eq!(mended(&[Lost, Lost, state], &[There], true), (done, 0));
        }
        let mut late = vec![Lost; LOOKS - 1];
        late.push(There);
        let there = Mended::Untouched(There);
        assert_eq!(mended(&late, &[There], true), (there, 0));
    }

    /// A lost adapter is taken and given back once, and whether BlueZ then has it is told, where
    /// it took a while and where the take failed among them.
    #[test]
    fn a_lost_adapter_is_given_back_once() {
        use State::{Lost, There};
        assert_eq!(mended(&[Lost], &[There], true), (Mended::Back, 1));
        assert_eq!(
            mended(&[Lost], &[Lost, Lost, There], true),
            (Mended::Back, 1)
        );
        assert_eq!(mended(&[Lost], &[There], false), (Mended::Back, 1));
        assert_eq!(mended(&[Lost], &[Lost], true), (Mended::StillLost, 1));
    }
}
