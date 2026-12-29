//! The GPU a test may use in a job of potluck's, the queue of the lab's machines, where a host has
//! several and another job may hold the next one: the card its own job holds, and none where the
//! job holds none ([`held`]). Only the tests' builds have it (`testkit`). The choice of the Vulkan
//! device takes that card (`device_choice`), and so do the video crate's tests of VA-API and NVDEC,
//! which build this file as a module of theirs: neither crate depends on the other. Outside a job
//! nothing is held to it, and a test runs on the host's GPU as the product picks it.
//!
//! potluck gives each job its own ID in `POTLUCK_JOB` and the cards it holds in `POTLUCK_GPUS`. An
//! exclusive job holds every card of its machine, so the one it asked for is in `JOB_GPU`, which
//! `scripts/internal/dispatch.sh` sets. Both write a card as `VENDOR:DEVICE@DOMAIN:BUS:DEVICE.FUNCTION`,
//! in hex, and a Mac's one GPU as a name.

/// What the job a test runs in lets it open.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Held {
    /// The test runs in no job: any GPU of the host's.
    NoJob,
    /// Its job holds no card: no GPU.
    NoCard,
    /// Its job holds this card: this one alone.
    Card(Card),
}

/// A card as potluck names it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Card {
    /// The name, whole.
    pub(crate) name: String,
    /// Where it is on the PCI bus; `None` for a Mac's GPU, the one its host has.
    pub(crate) pci: Option<Pci>,
}

/// A PCI card's vendor and device IDs, and its domain, bus, device and function.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Pci {
    pub(crate) ids: (u32, u32),
    pub(crate) address: (u32, u32, u32, u32),
}

impl Pci {
    /// Of `1002:15bf@0000:c8:00.0`; `None` of any other form.
    fn parse(name: &str) -> Option<Self> {
        let hex = |part: &str| u32::from_str_radix(part, 16).ok();
        let (ids, address) = name.split_once('@')?;
        let (vendor, id) = ids.split_once(':')?;
        let (bus_and_device, function) = address.split_once('.')?;
        let mut parts = bus_and_device.split(':').map(hex);
        let address = (
            parts.next()??,
            parts.next()??,
            parts.next()??,
            hex(function)?,
        );
        (parts.next().is_none()).then_some(Pci {
            ids: (hex(vendor)?, hex(id)?),
            address,
        })
    }
}

/// What this process's job holds, or why that cannot be told, for whoever reads the test's output.
pub(crate) fn held() -> Result<Held, String> {
    held_of(|name| std::env::var(name).ok())
}

/// [`held`], of the variables `var` answers.
fn held_of(var: impl Fn(&str) -> Option<String>) -> Result<Held, String> {
    let set = |name: &str| var(name).filter(|value| !value.is_empty());
    if set("POTLUCK_JOB").is_none() {
        return Ok(Held::NoJob);
    }
    let holds = set("POTLUCK_GPUS").unwrap_or_default();
    let holds: Vec<&str> = holds.split(',').filter(|card| !card.is_empty()).collect();
    let name = match (set("JOB_GPU"), holds.as_slice()) {
        (_, []) => return Ok(Held::NoCard),
        (Some(asked), _) if asked.contains(',') => {
            return Err(format!(
                "this job asked for several GPUs ({asked}), and a test runs on one: set JOB_GPU \
                 to the one to test"
            ));
        }
        (Some(asked), holds) if !holds.contains(&asked.as_str()) => {
            return Err(format!(
                "JOB_GPU names {asked}, which this job does not hold: it holds {}",
                holds.join(", ")
            ));
        }
        (Some(asked), _) => asked,
        (None, [only]) => (*only).to_owned(),
        (None, several) => {
            return Err(format!(
                "this job holds several GPUs, {}: set JOB_GPU to the one to test",
                several.join(", ")
            ));
        }
    };
    let pci = Pci::parse(&name);
    if pci.is_none() && name.contains('@') {
        return Err(format!(
            "this job's GPU, {name}, is not named as VENDOR:DEVICE@DOMAIN:BUS:DEVICE.FUNCTION"
        ));
    }
    Ok(Held::Card(Card { name, pci }))
}

/// What a test says that would open a GPU in a job that holds none.
pub(crate) const HOLDS_NONE: &str =
    "this test needs a GPU, and its job holds none: send the job with --gpu";

#[cfg(test)]
mod tests {
    use super::*;

    fn held_with(set: &[(&str, &str)]) -> Result<Held, String> {
        held_of(|name| (set.iter().find(|(n, _)| *n == name)).map(|(_, value)| (*value).to_owned()))
    }

    const FIRST: &str = "1234:0001@0000:03:00.0";
    const SECOND: &str = "1234:0abc@0001:c8:1f.2";

    fn second() -> Held {
        Held::Card(Card {
            name: SECOND.to_owned(),
            pci: Some(Pci {
                ids: (0x1234, 0xabc),
                address: (1, 0xc8, 0x1f, 2),
            }),
        })
    }

    /// Outside a job no card is held to, whatever a shell left in the other variables; in one that
    /// holds none, none is let, even where a card is named.
    #[test]
    fn a_test_in_no_job_is_free_and_one_in_a_job_with_no_card_has_none() {
        assert_eq!(held_with(&[]), Ok(Held::NoJob));
        assert_eq!(held_with(&[("JOB_GPU", FIRST)]), Ok(Held::NoJob));
        assert_eq!(held_with(&[("POTLUCK_JOB", "")]), Ok(Held::NoJob));
        let job = ("POTLUCK_JOB", "7");
        assert_eq!(held_with(&[job]), Ok(Held::NoCard));
        assert_eq!(held_with(&[job, ("POTLUCK_GPUS", "")]), Ok(Held::NoCard));
        assert_eq!(held_with(&[job, ("JOB_GPU", FIRST)]), Ok(Held::NoCard));
    }

    /// A job's one card is the test's, and of several the one it asked for.
    #[test]
    fn a_test_has_the_card_its_job_holds() {
        let job = ("POTLUCK_JOB", "7");
        assert_eq!(held_with(&[job, ("POTLUCK_GPUS", SECOND)]), Ok(second()));
        let both = format!("{FIRST},{SECOND}");
        let both = ("POTLUCK_GPUS", both.as_str());
        assert_eq!(held_with(&[job, both, ("JOB_GPU", SECOND)]), Ok(second()));
        let mac = Card {
            name: "mac0".to_owned(),
            pci: None,
        };
        let holds = ("POTLUCK_GPUS", "mac0");
        assert_eq!(held_with(&[job, holds]), Ok(Held::Card(mac)));
    }

    /// Where the job's variables do not say which card is the test's, no card is guessed.
    #[test]
    fn a_card_that_cannot_be_told_is_said_and_not_guessed() {
        let job = ("POTLUCK_JOB", "7");
        let both = format!("{FIRST},{SECOND}");
        let holds = ("POTLUCK_GPUS", both.as_str());
        let why = |set: &[(&str, &str)]| held_with(set).unwrap_err();
        assert!(why(&[job, holds]).contains("holds several GPUs"));
        assert!(why(&[job, holds, ("JOB_GPU", &both)]).contains("asked for several GPUs"));
        let other = [job, ("POTLUCK_GPUS", FIRST), ("JOB_GPU", SECOND)];
        assert!(why(&other).contains("does not hold"));
        for name in [
            "1234:0001@",
            "1234@0000:03:00.0",
            "1234:0001@03:00.0",
            "1:2@0:3:0:0.0",
        ] {
            assert!(
                why(&[job, ("POTLUCK_GPUS", name)]).contains("is not named as"),
                "{name}"
            );
        }
    }
}
