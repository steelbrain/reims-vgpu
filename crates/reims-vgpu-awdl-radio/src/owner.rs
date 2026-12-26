//! Whether the group owner is up, asked right before each frame of the link's.
//!
//! The kernel gives a frame that comes by the listener to the interface which has the sender's address,
//! of those that are up: the group owner. Where that is down and the card has the computer's connection,
//! Linux up to 7.4 gives the frame to the driver with no interface at all (net/mac80211/tx.c,
//! `ieee80211_monitor_start_xmit` and `__ieee80211_tx`), and iwlmvm reads what it is of without a look at
//! whether there is one (mvm/mac80211.c, `iwl_mvm_mac_tx`): the computer's kernel crashes. That was read,
//! and not tried. Any program may take the group owner down, and so does the switch of the card's radio,
//! which the service hears of only as it looks after its link again.
//!
//! Between this question and the kernel's own look lie some microseconds, in which it can still go down. So
//! does one that begins on a channel and goes down again before the kernel said that it carries.
//!
//! Where the group owner is gone, the kernel looks for a module that has an interface of its name, and has
//! modprobe run for each question (net/core/dev_ioctl.c, `dev_load`). So that is asked once.

use std::cell::Cell;
use std::io;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};

/// The group owner, by its name.
pub struct Owner {
    socket: OwnedFd,
    name: libc::ifreq,
    /// Whether it was seen to carry since it began on its channel. The kernel says so some time after the
    /// beginning.
    carried: Cell<bool>,
    /// Whether it was gone when the kernel was last asked. Another link has another.
    gone: Cell<bool>,
    /// For tests: what the kernel says of its flags, in place of asking it.
    #[cfg(test)]
    pub flags: Cell<Option<libc::c_int>>,
    /// For tests: how often the kernel was asked.
    #[cfg(test)]
    asked: Cell<u32>,
}

/// Whether an interface with these flags takes frames, one that `carried` some already or not. It is still
/// said to be up while it goes down, but not to carry.
fn takes(flags: libc::c_int, carried: &Cell<bool>) -> bool {
    if flags & libc::IFF_RUNNING != 0 {
        carried.set(true);
    }
    flags & libc::IFF_UP != 0 && (flags & libc::IFF_RUNNING != 0 || !carried.get())
}

impl Owner {
    /// The interface called `name`.
    ///
    /// # Errors
    /// The kernel's.
    pub fn new(name: &str) -> io::Result<Owner> {
        let kind = libc::SOCK_DGRAM | libc::SOCK_CLOEXEC;
        // SAFETY: a call with no pointers.
        let fd = unsafe { libc::socket(libc::AF_UNIX, kind, 0) };
        if fd < 0 {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: the descriptor was just made, and nothing else has it.
        let socket = unsafe { OwnedFd::from_raw_fd(fd) };
        // SAFETY: an ifreq is numbers alone, for which zeros are values.
        let mut asked: libc::ifreq = unsafe { std::mem::zeroed() };
        // The last byte stays 0.
        let room = asked.ifr_name.len().saturating_sub(1);
        for (to, from) in asked.ifr_name.iter_mut().take(room).zip(name.bytes()) {
            *to = libc::c_char::from_ne_bytes([from]);
        }
        Ok(Owner {
            socket,
            name: asked,
            carried: Cell::new(false),
            gone: Cell::new(false),
            #[cfg(test)]
            flags: Cell::new(None),
            #[cfg(test)]
            asked: Cell::new(0),
        })
    }

    /// For tests: one that is up and carries.
    #[cfg(test)]
    pub fn made_up() -> Owner {
        let owner = Owner::new("made-up1").unwrap();
        owner.flags.set(Some(libc::IFF_UP | libc::IFF_RUNNING));
        owner
    }

    /// Its flags, by the kernel.
    fn asks(&self) -> io::Result<libc::c_int> {
        #[cfg(test)]
        if let Some(flags) = self.flags.get() {
            return Ok(flags);
        }
        #[cfg(test)]
        self.asked.update(|asked| asked + 1);
        let mut asked = self.name;
        // SAFETY: the kernel reads the name and writes the flags in the same place, which is live.
        let got = unsafe {
            libc::ioctl(
                self.socket.as_raw_fd(),
                libc::SIOCGIFFLAGS as _,
                &raw mut asked,
            )
        };
        if got < 0 {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: the kernel has just written the flags.
        Ok(unsafe { asked.ifr_ifru.ifru_flags }.into())
    }

    /// Whether it takes a frame now.
    ///
    /// # Errors
    /// The kernel's, as for one that is gone, or that it takes none.
    pub fn takes(&self) -> io::Result<()> {
        let none = |error| Err(io::Error::from_raw_os_error(error));
        if self.gone.get() {
            return none(libc::ENODEV);
        }
        match self.asks() {
            Ok(flags) if takes(flags, &self.carried) => Ok(()),
            Ok(_) => none(libc::ENETDOWN),
            Err(e) => {
                self.gone.set(e.raw_os_error() == Some(libc::ENODEV));
                Err(e)
            }
        }
    }

    /// It begins on a channel, and doesn't carry for a moment.
    pub fn begins(&self) {
        self.carried.set(false);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_that_is_down_or_goes_down_takes_nothing() {
        let (up, carries) = (libc::IFF_UP, libc::IFF_UP | libc::IFF_RUNNING);
        let carried = Cell::new(false);
        // It has just begun, and the kernel says so a moment later.
        assert!(!takes(0, &carried));
        assert!(takes(up, &carried));
        assert!(takes(carries, &carried));
        // It is still said to be up as it goes down.
        assert!(!takes(up, &carried));
        assert!(!takes(0, &carried));
        assert!(takes(carries, &carried));
    }

    #[test]
    fn the_kernel_is_asked_each_time() {
        // The one interface that each computer has is up, but not in every container.
        let lo = Owner::new("lo").unwrap();
        assert_eq!(lo.takes().is_ok(), crate::host::up("lo"));
        lo.takes().ok();
        assert_eq!(lo.asked.get(), 2);
        // But for one that is gone, for which it looks for a module each time.
        let none = Owner::new("rvg-not-there").unwrap();
        for _ in 0..3 {
            let why = none.takes().unwrap_err();
            assert_eq!(why.raw_os_error(), Some(libc::ENODEV));
        }
        assert_eq!(none.asked.get(), 1);
    }
}
