//! System Integrity Protection, as an OpenCore image sets it: NVRAM > Add's `csr-active-config`
//! under Apple's GUID, which macOS takes at each boot as what it leaves unprotected. OpenCore
//! writes it over what the guest's NVRAM holds, so `csrutil disable` in Recovery lasts no longer
//! than that start, and the image alone says whether the protection is on.
//!
//! reims-util writes no bits (on), or with `--disable-sip` [`OFF`]. An image someone edited may
//! hold any other value, which a renewal keeps as it is written ([`carried`]).

use super::{APPLE_NVRAM, Config, nvram};
use anyhow::{Context, Result, ensure};

const CSR: [&str; 4] = ["NVRAM", "Add", APPLE_NVRAM, "csr-active-config"];

/// What reims-util's `--disable-sip` writes: bits 0, 1, 2, 5 and 6 of macOS's CSR_ALLOW_ ones.
const OFF: [u8; 4] = [0x67, 0, 0, 0];

/// What an image makes of System Integrity Protection.
#[derive(Clone, Debug, PartialEq)]
pub enum Sip {
    /// On: no bit is set, or the image sets no value.
    On,
    /// Off, as reims-util's `--disable-sip` writes it.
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
    /// What it is where it is not on: "off" where every bit of [`OFF`] is set, other bits with
    /// them or not, or the value.
    pub fn changed(&self) -> Option<String> {
        let Sip::Other(value) = self else {
            return (*self == Sip::Off).then(|| "off".into());
        };
        let Some(bytes) = value.as_data() else {
            return Some("changed (its csr-active-config is not data)".into());
        };
        if bytes.first().is_some_and(|b| b & OFF[0] == OFF[0]) {
            return Some("off".into());
        }
        let hex: String = bytes.iter().map(|b| format!("{b:02X}")).collect();
        Some(format!("changed (csr-active-config {hex})"))
    }
}

/// The config.plist `new` with the csr-active-config of `old`, as `old` writes it, at `new`'s
/// length where it has the room ([`nvram::fit`]). Both must set one.
pub(super) fn carried(new: &[u8], old: &[u8]) -> Result<Vec<u8>> {
    fn text(bytes: &[u8]) -> Result<&str> {
        std::str::from_utf8(bytes).context("its config.plist is not UTF-8 text")
    }
    let (new_text, old_text) = (text(new)?, text(old)?);
    let find = |text| nvram::value(text, &CSR)?.context("its config.plist sets no such value");
    let (to, from) = (find(new_text)?, find(old_text)?);
    let mut edited = new_text.to_string();
    edited.replace_range(to.all, &old_text[from.all]);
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
        Config::parse(&edited)?.sip() == Config::parse(old)?.sip()
            && without(&edited)? == without(new)?,
        "the new config.plist does not read as it was but for csr-active-config"
    );
    Ok(edited)
}

#[cfg(test)]
mod tests;
