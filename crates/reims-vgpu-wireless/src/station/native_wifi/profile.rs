//! Windows' network profiles, which are XML of its `WLANProfile` schema: what a join needs of a
//! saved one, and a new one with the guest's key.

use super::super::host::hex;
use super::super::{Join, JoinFailure, Key, Name, Secret, Security};
use super::points::{Cipher, Ways};

/// What a saved profile is for.
pub(super) struct Saved {
    names: Vec<Vec<u8>>,
    /// None for a way in that no join of the guest's uses.
    security: Option<Security>,
}

impl Saved {
    /// The profile `xml`; None for one of a network without access points, or that cannot be read.
    pub(super) fn read(xml: &str) -> Option<Saved> {
        if element(xml, "connectionType")?.0 != "ESS" {
            return None;
        }
        let mut names = Vec::new();
        let (mut left, _) = element(xml, "SSIDConfig")?;
        while let Some((ssid, rest)) = element(left, "SSID") {
            // Windows writes the bytes in hex, beside the name as text.
            let bytes = match element(ssid, "hex") {
                Some((digits, _)) => bytes(digits.trim())?,
                None => unescape(element(ssid, "name")?.0)?.into_bytes(),
            };
            names.push(bytes);
            left = rest;
        }
        let (login, _) = element(xml, "authEncryption")?;
        let security = match element(login, "authentication")?.0 {
            "open" | "OWE" if element(login, "encryption").is_some_and(|e| e.0 == "WEP") => None,
            "open" | "OWE" => Some(Security::Open),
            "WPAPSK" | "WPA2PSK" => Some(Security::Wpa2),
            "WPA3SAE" => {
                let transition = element(login, "transitionMode")
                    .is_some_and(|e| e.0.trim().eq_ignore_ascii_case("true"));
                Some(if transition {
                    Security::Wpa2Wpa3
                } else {
                    Security::Wpa3
                })
            }
            _ => None,
        };
        Some(Saved { names, security })
    }

    pub(super) fn is_for(&self, name: &Name) -> bool {
        self.names.iter().any(|known| known == name.bytes())
    }

    /// How it gets into its network.
    pub(super) fn security(&self) -> Option<Security> {
        self.security
    }
}

/// What the first element `name` in `xml` holds, and what follows it. Such an element holds none
/// of its own name.
fn element<'a>(xml: &'a str, name: &str) -> Option<(&'a str, &'a str)> {
    let mut left = xml;
    loop {
        left = &left[left.find('<')? + 1..];
        let Some(rest) = left.strip_prefix(name) else {
            continue;
        };
        if !rest.starts_with(|c: char| c == '>' || c == '/' || c.is_ascii_whitespace()) {
            continue;
        }
        let (tag, rest) = rest.split_once('>')?;
        if tag.ends_with('/') {
            return Some(("", rest));
        }
        return rest.split_once(&format!("</{name}>"));
    }
}

/// XML text as what it stands for.
fn unescape(text: &str) -> Option<String> {
    let mut parts = text.split('&');
    let mut plain = parts.next()?.to_owned();
    for part in parts {
        let (entity, rest) = part.split_once(';')?;
        plain.push(match entity {
            "amp" => '&',
            "lt" => '<',
            "gt" => '>',
            "quot" => '"',
            "apos" => '\'',
            _ => {
                let number = entity.strip_prefix('#')?;
                char::from_u32(match number.strip_prefix('x') {
                    Some(digits) => u32::from_str_radix(digits, 16).ok()?,
                    None => number.parse().ok()?,
                })?
            }
        });
        plain.push_str(rest);
    }
    Some(plain)
}

fn bytes(digits: &str) -> Option<Vec<u8>> {
    let (pairs, []) = digits.as_bytes().as_chunks::<2>() else {
        return None;
    };
    let digit = |c: u8| char::from(c).to_digit(16);
    let byte = |pair: &[u8; 2]| Some((digit(pair[0])? * 16 + digit(pair[1])?) as u8);
    pairs.iter().map(byte).collect()
}

/// Extracts and XML-unescapes the top-level `<name>...</name>` from a `WLANProfile` XML buffer.
pub(super) fn profile_name_from_xml(bytes: &[u8]) -> Option<String> {
    let text = std::str::from_utf8(bytes).ok()?;
    let (raw, _) = element(text, "name")?;
    let name = unescape(raw)?;
    (!name.is_empty()).then_some(name)
}

/// Whether a `WLANProfile` XML buffer sets `<transitionMode>true</transitionMode>`, which Windows'
/// `wlan_connection_mode_temporary_profile` does not accept directly.
pub(super) fn xml_has_transition_mode(bytes: &[u8]) -> bool {
    let Ok(text) = std::str::from_utf8(bytes) else {
        return false;
    };
    element(text, "transitionMode").is_some_and(|(v, _)| v.trim().eq_ignore_ascii_case("true"))
}

/// The digits of `bytes`, of what is no secret.
fn digits(bytes: &[u8]) -> String {
    let byte = |byte: &u8| format!("{byte:02X}");
    bytes.iter().map(byte).collect()
}

/// The name of a new profile for the network `name`: the network's own, as Windows gives it, or
/// its bytes in hex where they are no text to show; with a number behind it where a profile has it
/// already. Windows tells names apart without their case.
pub(super) fn free_name(name: &Name, taken: &[String]) -> String {
    let shown = |text: &&str| !text.trim().is_empty() && !text.contains(char::is_control);
    let text = std::str::from_utf8(name.bytes()).ok().filter(shown);
    let first = text.map_or_else(|| digits(name.bytes()), str::to_owned);
    let free = |name: &String| {
        let name = name.to_lowercase();
        !taken.iter().any(|taken| taken.to_lowercase() == name)
    };
    let later = (2..).map(|number| format!("{first} {number}"));
    std::iter::once(first.clone())
        .chain(later)
        .find(free)
        .unwrap_or(first)
}

/// What a new profile is made of.
pub(super) struct New<'a> {
    pub(super) join: &'a Join,
    /// Its name.
    pub(super) name: &'a str,
    /// The ways into the network, where the radio hears it.
    pub(super) ways: Option<Ways>,
    /// Whether Windows may join the network by itself.
    pub(super) auto: bool,
    /// Force WPA3SAE with transitionMode=true (or force WPA2PSK when `Some(false)`).
    pub(super) transition: Option<bool>,
}

impl New<'_> {
    /// The profile as Windows takes it.
    ///
    /// By default a network that takes WPA2 and WPA3 is opened with `WPA2PSK` first (so radios
    /// without WPA3 still work), and retries with `WPA3SAE` + `transitionMode=true` when
    /// `transition` is `Some(true)`.
    pub(super) fn xml(&self) -> Result<Secret, JoinFailure> {
        let ways = self.ways.unwrap_or_default();
        let has_password = matches!(self.join.key, Key::Password(_));
        let use_transition = self.transition.unwrap_or(false) && has_password;
        let (login, cipher, transition_elem) = if use_transition {
            ("WPA3SAE", "AES", true)
        } else {
            match self.join.security {
                Security::Open if ways.owe => ("OWE", "AES", false),
                Security::Open => ("open", "none", false),
                Security::Wpa3 => ("WPA3SAE", "AES", false),
                Security::Wpa2 | Security::Wpa2Wpa3 => match ways.wpa {
                    Some(Cipher::Aes) if !ways.wpa2 => ("WPAPSK", "AES", false),
                    Some(Cipher::Tkip) if !ways.wpa2 => ("WPAPSK", "TKIP", false),
                    _ => ("WPA2PSK", "AES", false),
                },
            }
        };
        let key = match (&self.join.key, self.join.security) {
            (_, Security::Open) => None,
            // WPA3 has no use for a key made of the password.
            (Key::None, _) | (Key::Pmk(_), Security::Wpa3) => return Err(JoinFailure::Security),
            (Key::Pmk(key), _) => Some(("networkKey", hex(key.bytes()))),
            // Of a password Windows' profiles take 8 to 63 characters of ASCII.
            (Key::Password(key), _)
                if (8..=63).contains(&key.bytes().len())
                    && key.bytes().iter().all(|byte| (32..127).contains(byte)) =>
            {
                Some(("passPhrase", Secret::new(key.bytes())))
            }
            (Key::Password(_), _) => return Err(JoinFailure::Security),
        };
        let mut xml = Text::default();
        xml.put("<?xml version=\"1.0\"?>");
        xml.put("<WLANProfile xmlns=\"http://www.microsoft.com/networking/WLAN/profile/v1\">");
        xml.put("<name>");
        xml.text(self.name.as_bytes());
        xml.put("</name><SSIDConfig><SSID><hex>");
        xml.put(&digits(self.join.name.bytes()));
        xml.put("</hex>");
        if let Ok(ssid_text) = std::str::from_utf8(self.join.name.bytes())
            && !ssid_text.is_empty()
            && !ssid_text.contains(char::is_control)
        {
            xml.put("<name>");
            xml.text(ssid_text.as_bytes());
            xml.put("</name>");
        }
        xml.put("</SSID><nonBroadcast>");
        // One the radio does not hear may hide its name: Windows is to ask for it by that.
        xml.put(if self.ways.is_none() { "true" } else { "false" });
        xml.put("</nonBroadcast></SSIDConfig><connectionType>ESS</connectionType>");
        xml.put("<connectionMode>");
        xml.put(if self.auto { "auto" } else { "manual" });
        xml.put("</connectionMode><MSM><security><authEncryption><authentication>");
        xml.put(login);
        xml.put("</authentication><encryption>");
        xml.put(cipher);
        xml.put("</encryption><useOneX>false</useOneX>");
        if transition_elem {
            xml.put(
                "<transitionMode xmlns=\"http://www.microsoft.com/networking/WLAN/profile/v4\">\
                 true</transitionMode>",
            );
        }
        xml.put("</authEncryption>");
        if let Some((kind, key)) = &key {
            xml.put("<sharedKey><keyType>");
            xml.put(kind);
            xml.put("</keyType><protected>false</protected><keyMaterial>");
            xml.text(key.bytes());
            xml.put("</keyMaterial></sharedKey>");
        }
        xml.put("</security></MSM></WLANProfile>");
        Ok(xml.0)
    }
}

/// XML being written, of which no copy with a key in it is left behind.
struct Text(Secret);

impl Default for Text {
    fn default() -> Text {
        // More than a profile's fixed part, its name ([`free_name`]) and its key take, where each
        // byte of the two is escaped with 6: the text is not moved as it grows.
        Text(Secret(Vec::with_capacity(4096)))
    }
}

impl Text {
    fn put(&mut self, text: &str) {
        self.0.0.extend_from_slice(text.as_bytes());
    }

    /// Text that stands for itself, whatever is in it.
    fn text(&mut self, text: &[u8]) {
        for byte in text {
            match byte {
                b'&' => self.put("&amp;"),
                b'<' => self.put("&lt;"),
                b'>' => self.put("&gt;"),
                b'"' => self.put("&quot;"),
                b'\'' => self.put("&apos;"),
                byte => self.0.0.push(*byte),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A profile as Windows gives one, of its published samples and the schema's elements.
    pub(crate) fn saved(ssids: &str, login: &str, cipher: &str) -> String {
        format!(
            "<?xml version=\"1.0\"?>\r\n\
             <WLANProfile xmlns=\"http://www.microsoft.com/networking/WLAN/profile/v1\">\r\n\
             \t<name>x</name>\r\n\t<SSIDConfig>\r\n{ssids}\t</SSIDConfig>\r\n\
             \t<connectionType>ESS</connectionType>\r\n\t<connectionMode>auto</connectionMode>\r\n\
             \t<MSM>\r\n\t\t<security>\r\n\t\t\t<authEncryption>\r\n\
             \t\t\t\t<authentication>{login}</authentication>\r\n\
             \t\t\t\t<encryption>{cipher}</encryption>\r\n\
             \t\t\t\t<useOneX>false</useOneX>\r\n\t\t\t</authEncryption>\r\n\
             \t\t</security>\r\n\t</MSM>\r\n</WLANProfile>\r\n"
        )
    }

    fn name(bytes: &[u8]) -> Name {
        Name::new(bytes).unwrap()
    }

    #[test]
    fn saved_profiles() {
        let two = "<SSID>\r\n<hex>4C6f6674</hex>\r\n<name>Loft</name>\r\n</SSID>\r\n\
                   <SSID><name>A &amp; B&#x21;&#33;</name></SSID>";
        let profile = Saved::read(&saved(two, "WPA2PSK", "AES")).unwrap();
        assert!(profile.is_for(&name(b"Loft")) && profile.is_for(&name(b"A & B!!")));
        assert!(!profile.is_for(&name(b"loft")) && !profile.is_for(&name(b"x")));
        let one = "<SSID><hex>4C6F6674</hex></SSID>";
        for (login, cipher, told) in [
            ("open", "none", Some(Security::Open)),
            ("OWE", "AES", Some(Security::Open)),
            ("open", "WEP", None),
            ("shared", "WEP", None),
            ("WPAPSK", "TKIP", Some(Security::Wpa2)),
            ("WPA2PSK", "AES", Some(Security::Wpa2)),
            ("WPA3SAE", "AES", Some(Security::Wpa3)),
            ("WPA2", "AES", None),
            ("WPA3ENT", "AES", None),
        ] {
            let profile = Saved::read(&saved(one, login, cipher)).unwrap();
            assert!(profile.security() == told, "{login}");
        }
        let whole = saved(one, "open", "none");
        assert!(Saved::read(&whole.replace("ESS", "IBSS")).is_none());
        for end in (0..whole.len()).filter(|end| whole.is_char_boundary(*end)) {
            Saved::read(&whole[..end]);
        }
        assert!(Saved::read(&saved("<SSID><hex>4</hex></SSID>", "open", "none")).is_none());
    }

    fn join(name: &[u8], security: Security, key: Key) -> Join {
        Join {
            name: Name::new(name).unwrap(),
            bssid: None,
            security,
            key,
        }
    }

    fn xml(join: &Join, ways: Option<Ways>) -> Result<String, JoinFailure> {
        let name = free_name(&join.name, &[]);
        let new = New {
            join,
            name: &name,
            ways,
            auto: true,
            transition: None,
        };
        let xml = new.xml()?;
        assert!(xml.0.capacity() == 4096, "it was not moved");
        Ok(String::from_utf8(xml.bytes().to_vec()).unwrap())
    }

    fn held<'a>(xml: &'a str, name: &str) -> &'a str {
        element(xml, name).map_or("-", |(held, _)| held)
    }

    #[test]
    fn a_new_profile_by_the_key_and_the_network() {
        let wpa2 = Ways {
            wpa2: true,
            ..Ways::default()
        };
        let wpa = |cipher| Ways {
            wpa: Some(cipher),
            ..Ways::default()
        };
        let owe = Ways {
            owe: true,
            ..Ways::default()
        };
        let pmk = || Key::Pmk(Secret::new(&[0xa5; 32]));
        let word = || Key::Password(Secret::new(b"<open> & 'shut'"));
        for (security, key, ways, told) in [
            (Security::Open, Key::None, None, ["open", "none", "-"]),
            (Security::Open, Key::None, Some(owe), ["OWE", "AES", "-"]),
            (
                Security::Wpa2,
                pmk(),
                Some(wpa2),
                ["WPA2PSK", "AES", "networkKey"],
            ),
            (
                Security::Wpa2,
                pmk(),
                Some(wpa(Cipher::Tkip)),
                ["WPAPSK", "TKIP", "networkKey"],
            ),
            (
                Security::Wpa2,
                pmk(),
                Some(wpa(Cipher::Aes)),
                ["WPAPSK", "AES", "networkKey"],
            ),
            (
                Security::Wpa2Wpa3,
                word(),
                Some(wpa2),
                ["WPA2PSK", "AES", "passPhrase"],
            ),
            (
                Security::Wpa3,
                word(),
                None,
                ["WPA3SAE", "AES", "passPhrase"],
            ),
        ] {
            let hashed = matches!(key, Key::Pmk(_));
            let text = xml(&join(b"Loft", security, key), ways).ok().unwrap();
            let got = ["authentication", "encryption", "keyType"].map(|name| held(&text, name));
            assert_eq!(got, told);
            assert_eq!(held(&text, "hex"), "4C6F6674");
            assert_eq!(held(&text, "nonBroadcast"), ways.is_none().to_string());
            assert_eq!(held(&text, "protected") == "false", told[2] != "-");
            if hashed {
                assert_eq!(held(&text, "keyMaterial"), "a5".repeat(32));
            } else if told[2] != "-" {
                let key = held(&text, "keyMaterial");
                assert_eq!(key, "&lt;open&gt; &amp; &apos;shut&apos;");
                assert_eq!(unescape(key).unwrap(), "<open> & 'shut'");
            }
            // What is written reads as what was asked for.
            let saved = Saved::read(&text).unwrap();
            assert!(saved.is_for(&name(b"Loft")));
        }
    }

    #[test]
    fn transition_mode_profile_round_trip() {
        let j = join(
            b"Loft",
            Security::Wpa2Wpa3,
            Key::Password(Secret::new(b"correct horse")),
        );
        let raw = New {
            join: &j,
            name: "Loft",
            ways: None,
            auto: true,
            transition: Some(true),
        }
        .xml()
        .ok()
        .unwrap();
        let text = String::from_utf8(raw.bytes().to_vec()).unwrap();
        assert_eq!(held(&text, "authentication"), "WPA3SAE");
        assert_eq!(held(&text, "transitionMode"), "true");
        assert!(xml_has_transition_mode(raw.bytes()));
        assert_eq!(profile_name_from_xml(raw.bytes()).as_deref(), Some("Loft"));
        let saved = Saved::read(&text).unwrap();
        assert!(saved.is_for(&name(b"Loft")));
        assert!(saved.security() == Some(Security::Wpa2Wpa3));

        let plain = New {
            join: &j,
            name: "A & B <1>",
            ways: None,
            auto: true,
            transition: None,
        }
        .xml()
        .ok()
        .unwrap();
        assert!(!xml_has_transition_mode(plain.bytes()));
        assert_eq!(
            profile_name_from_xml(plain.bytes()).as_deref(),
            Some("A & B <1>")
        );
    }

    #[test]
    fn keys_windows_does_not_take() {
        for (security, key) in [
            (Security::Wpa3, Key::Pmk(Secret::new(&[1; 32]))),
            (Security::Wpa3, Key::Password(Secret::new(b"seven 7"))),
            (Security::Wpa3, Key::Password(Secret::new(&[b'x'; 64]))),
            (
                Security::Wpa3,
                Key::Password(Secret::new("größer".as_bytes())),
            ),
            (Security::Wpa2, Key::None),
        ] {
            let refused = xml(&join(b"Loft", security, key), None);
            assert!(refused == Err(JoinFailure::Security));
        }
    }

    #[test]
    fn a_new_profiles_name() {
        let taken = ["loft".to_owned(), "Loft 2".to_owned()];
        assert_eq!(free_name(&name(b"Loft"), &taken), "Loft 3");
        assert_eq!(free_name(&name(b"Shed"), &taken), "Shed");
        assert_eq!(free_name(&name(&[0xff, 1]), &taken), "FF01");
        assert_eq!(free_name(&name(b" "), &taken), "20");
        assert_eq!(free_name(&name(b"a\nb"), &taken), "610A62");
        // The longest name of a network, of the characters that take the most room, and key.
        let longest = join(
            &[b'"'; 32],
            Security::Wpa3,
            Key::Password(Secret::new(&[b'&'; 63])),
        );
        let text = xml(&longest, None).ok().unwrap();
        assert_eq!(held(&text, "name"), "&quot;".repeat(32));
    }
}
