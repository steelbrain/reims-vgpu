//! [`ReplayIdentity`]: what a snapshot's GPU memory can be made again on, and the words for a user
//! whose host has something else now.

/// What the captures of a [`super::BlockSource`] mean something to. [`Self::bytes`] alone decide;
/// the names say to a user which part of it differs ([`Self::differs`]).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ReplayIdentity {
    /// The GPU, its driver and this build: a source whose bytes are the same takes a captured
    /// block again at its GPU address. Empty where the platform gives no blocks.
    pub bytes: Vec<u8>,
    /// This library's commit.
    pub build: String,
    /// The GPU's name.
    pub card: String,
    /// The GPU's registry ID, which tells two of one name apart.
    pub registry_id: u64,
    /// The driver's name and version, as it gives them.
    pub driver: String,
}

impl ReplayIdentity {
    /// Why a VM a source of `self` saved is not resumed on one of `here`, the first part that
    /// differs by its name, and what brings it back; `None` where it can be.
    pub(crate) fn differs(&self, here: &ReplayIdentity) -> Option<String> {
        if self.bytes == here.bytes {
            return None;
        }
        let (card, now) = (&self.card, &here.card);
        Some(if self.build != here.build {
            "the VM was suspended by another version of reims-vgpu".to_owned()
        } else if card != now {
            format!(
                "the VM was suspended on another graphics card ({card}; this one is {now}): start \
                 it again on that card"
            )
        } else if self.registry_id != here.registry_id {
            format!(
                "the VM was suspended on another graphics card of this model, or on this one in \
                 another slot ({card}): start it again on that one, in the slot it was in"
            )
        } else {
            let names = if self.driver == here.driver {
                String::new()
            } else {
                format!(" ({} then, {} now)", self.driver, here.driver)
            };
            format!(
                "this computer's graphics driver changed since the VM was suspended{names}: go back \
                 to the driver it was suspended on and start it again"
            )
        })
    }
}

/// Why a VM on a GPU of PCI vendor `vendor`, whose driver gives no memory again at its address,
/// cannot be suspended.
pub(crate) fn no_replay(vendor: u32) -> String {
    let card = match vendor {
        0x10de => "an NVIDIA graphics card",
        0x8086 => "an Intel graphics card",
        0x1002 => "an AMD graphics card",
        _ => "this graphics card",
    };
    format!("the VM can't be suspended on {card}: its driver can't restore the graphics memory")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn identity() -> ReplayIdentity {
        ReplayIdentity {
            bytes: vec![1],
            build: "abc".to_owned(),
            card: "Card A".to_owned(),
            registry_id: 7,
            driver: "Mesa 26.3.2".to_owned(),
        }
    }

    /// The first part that differs is named, and only where the bytes differ
    #[test]
    fn what_differs_is_named() {
        let was = identity();
        let mut here = identity();
        here.driver = "Mesa 26.3.3".to_owned();
        assert_eq!(was.differs(&here), None);
        here.bytes = vec![2];
        let said = |here: &ReplayIdentity| was.differs(here).unwrap();
        assert_eq!(
            said(&here),
            "this computer's graphics driver changed since the VM was suspended (Mesa 26.3.2 \
             then, Mesa 26.3.3 now): go back to the driver it was suspended on and start it again"
        );
        here.driver = was.driver.clone();
        assert_eq!(
            said(&here),
            "this computer's graphics driver changed since the VM was suspended: go back to the \
             driver it was suspended on and start it again"
        );
        here.registry_id = 8;
        assert_eq!(
            said(&here),
            "the VM was suspended on another graphics card of this model, or on this one in \
             another slot (Card A): start it again on that one, in the slot it was in"
        );
        here.card = "Card B".to_owned();
        assert_eq!(
            said(&here),
            "the VM was suspended on another graphics card (Card A; this one is Card B): start it \
             again on that card"
        );
        here.build = "def".to_owned();
        assert_eq!(
            said(&here),
            "the VM was suspended by another version of reims-vgpu"
        );
    }

    /// A card that takes no memory again is named by its maker, and any other by none
    #[test]
    fn a_refusal_names_the_cards_maker() {
        assert_eq!(
            no_replay(0x10de),
            "the VM can't be suspended on an NVIDIA graphics card: its driver can't restore the \
             graphics memory"
        );
        assert!(no_replay(0x8086).contains("on an Intel graphics card:"));
        assert!(no_replay(0x5143).contains("on this graphics card:"));
    }
}
