//! System Integrity Protection, as an OpenCore image sets it: NVRAM > Add's `csr-active-config`
//! under Apple's GUID, which macOS takes at each boot as what it leaves unprotected. OpenCore
//! writes it over what the guest's NVRAM holds, so `csrutil disable` in Recovery lasts no longer
//! than that start, and the image alone says whether the protection is on.
//!
//! reims-util writes no bits (on), and reims-ctl [`OFF`] over them where the protection is to be
//! off. An image someone edited may hold any other value, which a renewal keeps as it is written.

use super::{APPLE_NVRAM, Config, nvram};
use anyhow::{Context, Result, ensure};

const CSR: [&str; 4] = ["NVRAM", "Add", APPLE_NVRAM, "csr-active-config"];

/// What turns the protection off: the bits of macOS's CSR_ALLOW_ ones that leave unsigned kexts, the
/// protected files, other processes, the kernel's debugger, DTrace and NVRAM open. Of the values
/// measured in macOS 26.7.2, `csrutil status` says "disabled" of 0x6F and of 0x7F, which adds
/// CSR_ALLOW_APPLE_INTERNAL, and "unknown (Custom Configuration)" of 0x67, what reims-util's
/// `--disable-sip` writes, and of 0x77: neither lets the kernel's debugger in.
const OFF: [u8; 4] = [0x6F, 0, 0, 0];

/// [`OFF`] as a config.plist writes it.
pub(super) const OFF_WRITTEN: &str = "<data>bwAAAA==</data>";

/// The bits an image someone edited has set where it is told as off: [`OFF`]'s but the kernel's
/// debugger, whose bit guides leave out.
const OPEN: u8 = 0x67;

/// What an image makes of System Integrity Protection.
#[derive(Clone, Debug, PartialEq)]
pub enum Sip {
    /// On: no bit is set, or the image sets no value.
    On,
    /// Off, as reims-ctl writes it.
    Off,
    /// Another value, which the image's user chose.
    Other(plist::Value),
}

impl Config {
    pub fn sip(&self) -> Sip {
        let [nvram, add, guid, key] = CSR;
        let value = self.dict(&[nvram, add, guid]).and_then(|v| v.get(key));
        match value {
            None => Sip::On,
            Some(v) if v.as_data().is_some_and(|d| d.iter().all(|b| *b == 0)) => Sip::On,
            Some(v) if v.as_data() == Some(&OFF) => Sip::Off,
            Some(v) => Sip::Other(v.clone()),
        }
    }
}

impl Sip {
    /// What it is where it is not on: "off" where every bit of [`OPEN`] is set, other bits with
    /// them or not, or the value.
    pub fn changed(&self) -> Option<String> {
        let Sip::Other(value) = self else {
            return (*self == Sip::Off).then(|| "off".into());
        };
        let Some(bytes) = value.as_data() else {
            return Some("changed (its csr-active-config is not data)".into());
        };
        if bytes.first().is_some_and(|b| b & OPEN == OPEN) {
            return Some("off".into());
        }
        let hex: String = bytes.iter().map(|b| format!("{b:02X}")).collect();
        Some(format!("changed (csr-active-config {hex})"))
    }
}

/// The csr-active-config of a config.plist, as it writes it.
pub(super) fn written(config: &[u8]) -> Result<String> {
    let text = text(config)?;
    Ok(text[find(text)?.all].to_string())
}

/// The config.plist `new`, which sets a csr-active-config, with `value`, one as a config.plist
/// writes it, in its place, at `new`'s length where it has the room ([`nvram::fit`]).
pub(super) fn with(new: &[u8], value: &str) -> Result<Vec<u8>> {
    let mut edited = text(new)?.to_string();
    edited.replace_range(find(&edited)?.all, value);
    let edited = nvram::fit(edited, new.len()).into_bytes();
    let without = |bytes: &[u8]| -> Result<plist::Dictionary> {
        let mut config = Config::parse(bytes)?.0;
        let [nvram, add, guid, key] = CSR;
        (config
            .get_mut(nvram)
            .and_then(plist::Value::as_dictionary_mut))
        .and_then(|d| d.get_mut(add)?.as_dictionary_mut())
        .and_then(|d| d.get_mut(guid)?.as_dictionary_mut())
        .and_then(|d| d.remove(key));
        Ok(config)
    };
    ensure!(
        without(&edited)? == without(new)?,
        "the new config.plist does not read as it was but for csr-active-config"
    );
    Ok(edited)
}

fn text(config: &[u8]) -> Result<&str> {
    std::str::from_utf8(config).context("its config.plist is not UTF-8 text")
}

fn find(config: &str) -> Result<nvram::Element> {
    nvram::value(config, &CSR)?.context("its config.plist sets no such value")
}

#[cfg(test)]
mod tests;
