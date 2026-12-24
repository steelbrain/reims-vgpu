use super::super::tests::{STOP_BEFORE_RENAME, image, on_reims_vgpu, plist as plain, qcow2};
use super::*;
use crate::opencore::match_bluetooth;
use crate::vm::ImageFormat;

/// A config.plist whose NVRAM is `nvram`, indented as reims-util writes one, with enough of the
/// rest to have some.
pub(crate) fn config(nvram: &str) -> String {
    let more: String = (0..200)
        .map(|i| format!("\n\t\t<key>K{i}</key>\n\t\t<false/>"))
        .collect();
    plain("").replace(
        "<key>PlatformInfo</key>",
        &format!("{nvram}<key>UEFI</key>\n\t<dict>{more}\n\t</dict>\n\t<key>PlatformInfo</key>"),
    )
}

/// NVRAM as reims-util's images have it, with the boot arguments `args`.
pub(crate) fn made(args: &str) -> String {
    format!(
        "<key>NVRAM</key>\n\t<dict>\n\t\t<key>Add</key>\n\t\t<dict>\n\t\t\t<key>{APPLE_NVRAM}</key>\n\
         \t\t\t<dict>\n\t\t\t\t<key>boot-args</key>\n\t\t\t\t<string>{args}</string>\n\
         \t\t\t\t<key>csr-active-config</key>\n\t\t\t\t<data>\n\t\t\t\tAAAAAA==\n\t\t\t\t</data>\n\
         \t\t\t</dict>\n\t\t</dict>\n\t\t<key>Delete</key>\n\t\t<dict>\n\
         \t\t\t<key>{APPLE_NVRAM}</key>\n\t\t\t<array>\n\t\t\t\t<string>boot-args</string>\n\
         \t\t\t\t<string>csr-active-config</string>\n\t\t\t</array>\n\t\t</dict>\n\t</dict>\n\t"
    )
}

fn turned(text: &str, on: bool) -> Option<String> {
    let named = if on { Named::Adapter } else { Named::Nothing };
    as_named(text, named)
}

fn as_named(text: &str, named: Named) -> Option<String> {
    let new = with_bluetooth(text.as_bytes(), named).unwrap();
    new.map(|b| String::from_utf8(b).unwrap())
}

/// What `text` has under Add, by its name.
fn added(text: &str, name: &str) -> Option<plist::Value> {
    let config = parsed(text).unwrap();
    at(&config, &ADD)?.as_dictionary()?.get(name).cloned()
}

fn args(text: &str) -> Option<String> {
    Some(added(text, BOOT_ARGS)?.as_string()?.into())
}

fn deleted(text: &str) -> Vec<String> {
    let config = parsed(text).unwrap();
    let names = at(&config, &DELETE).and_then(plist::Value::as_array);
    let names = names.into_iter().flatten();
    names.map(|v| v.as_string().unwrap().into()).collect()
}

/// An image of reims-util's gets the boot argument after its own, and the two variables with
/// their bytes, each deleted before it is added; its length stays. A second time changes nothing,
/// and off again it holds what it held, at the same length.
#[test]
fn the_adapters_names_go_in_and_out_of_reims_utils_config() {
    let old = config(&made("clump_size=16 -v"));
    assert_eq!(turned(&old, false), None);
    let on = turned(&old, true).unwrap();
    assert_eq!(on.len(), old.len());
    assert_eq!(args(&on).unwrap(), format!("clump_size=16 -v {TRANSPORT}"));
    let bytes = |name: &str| added(&on, name).unwrap().as_data().unwrap().to_vec();
    assert_eq!(bytes("bluetoothInternalControllerInfo"), [0; 14]);
    assert_eq!(bytes("bluetoothExternalDongleFailed"), [0]);
    assert_eq!(
        deleted(&on),
        [
            "boot-args",
            "csr-active-config",
            "bluetoothInternalControllerInfo",
            "bluetoothExternalDongleFailed"
        ]
    );
    assert_eq!(turned(&on, true), None);
    let off = turned(&on, false).unwrap();
    assert_eq!(off.len(), old.len());
    assert_eq!(parsed(&off).unwrap(), parsed(&old).unwrap());
    assert_eq!(turned(&off, false), None);
}

/// Each part a config.plist can lack is made: NVRAM itself, its Add or Delete, Apple's GUID in
/// either, empty ones of one tag, and the boot arguments. Off again it holds what it did, but
/// for the empty dictionaries and list.
#[test]
fn what_the_config_lacks_is_made() {
    let guid = |inside: &str| format!("<dict><key>{APPLE_NVRAM}</key>{inside}</dict>");
    let nvrams = [
        String::new(),
        "<key>NVRAM</key><dict/>".into(),
        "<key>NVRAM</key><dict><key>Add</key><dict/><key>Delete</key><dict></dict></dict>".into(),
        format!(
            "<key>NVRAM</key><dict><key>Add</key>{}</dict>",
            guid("<dict/>")
        ),
        format!(
            "<key>NVRAM</key><dict><key>Delete</key>{}</dict>",
            guid("<array/>")
        ),
    ];
    for nvram in nvrams {
        let old = config(&nvram);
        let on = turned(&old, true).unwrap();
        assert_eq!(args(&on).as_deref(), Some(TRANSPORT), "{nvram}");
        assert!(complete(&parsed(&on).unwrap(), Named::Adapter), "{nvram}");
        assert_eq!(on.len(), old.len(), "{nvram}");
        let off = turned(&on, false).unwrap();
        assert_eq!(args(&off), None, "{nvram}");
        assert!(
            same(&parsed(&off).unwrap(), &parsed(&old).unwrap()),
            "{nvram}"
        );
    }
    let empty = config(&made(""));
    let on = turned(&empty, true).unwrap();
    assert_eq!(args(&on).as_deref(), Some(TRANSPORT));
    let off = turned(&on, false).unwrap();
    assert_eq!(args(&off).as_deref(), Some(""));
}

/// A name of the user's own stays as it is, on and off: a bt-transport-override of any value,
/// ours too, and a variable; the others go in beside it, and out again alone.
#[test]
fn the_users_own_names_stay() {
    for own in [
        "bt-transport-override=2",
        TRANSPORT,
        "-v bt-transport-override=1 -s",
    ] {
        let old = config(&made(own));
        let on = turned(&old, true).unwrap();
        assert_eq!(args(&on).unwrap(), own);
        assert!(complete(&parsed(&on).unwrap(), Named::Adapter), "{own}");
        let off = turned(&on, false).unwrap();
        assert_eq!(parsed(&off).unwrap(), parsed(&old).unwrap(), "{own}");
    }
    let info = "bluetoothInternalControllerInfo";
    let own = format!("<key>{info}</key><data>AQ==</data><key>csr-active-config</key>");
    let nvram = made("-v").replace("<key>csr-active-config</key>", &own);
    let old = config(&nvram);
    let on = turned(&old, true).unwrap();
    assert_eq!(added(&on, info), added(&old, info));
    let off = turned(&on, false).unwrap();
    assert_eq!(parsed(&off).unwrap(), parsed(&old).unwrap());
}

/// The argument for advertising sets goes before all others, so before the one for USB, whoever
/// wrote that. It goes in and out as the host's adapter changes, at the same length, and out with
/// the adapter's names; the user's own stays, whatever its value.
#[test]
fn the_sets_argument_comes_and_goes_with_the_hosts_adapter() {
    for (own, with, plain) in [
        ("", format!("{SETS} {TRANSPORT}"), TRANSPORT.to_string()),
        (
            "-v",
            format!("{SETS} -v {TRANSPORT}"),
            format!("-v {TRANSPORT}"),
        ),
        (
            "bt-transport-override=2 -v",
            format!("{SETS} bt-transport-override=2 -v"),
            "bt-transport-override=2 -v".into(),
        ),
        (
            "bt_pcie_srs=0",
            format!("bt_pcie_srs=0 {TRANSPORT}"),
            format!("bt_pcie_srs=0 {TRANSPORT}"),
        ),
    ] {
        let old = config(&made(own));
        let sets = as_named(&old, Named::AdapterWithSets).unwrap();
        assert_eq!(args(&sets).unwrap(), with);
        assert_eq!(sets.len(), old.len());
        assert!(complete(&parsed(&sets).unwrap(), Named::AdapterWithSets));
        assert_eq!(as_named(&sets, Named::AdapterWithSets), None);
        // Another adapter, without sets, and the first again.
        let other = as_named(&sets, Named::Adapter).unwrap_or_else(|| sets.clone());
        assert_eq!(args(&other).unwrap(), plain);
        let again = as_named(&other, Named::AdapterWithSets).unwrap_or(other);
        assert_eq!(args(&again).unwrap(), with);
        let off = turned(&again, false).unwrap();
        assert_eq!(off.len(), old.len());
        assert_eq!(parsed(&off).unwrap(), parsed(&old).unwrap(), "{own}");
    }
    // Without boot arguments of its own it has none again.
    let bare = config("");
    let sets = as_named(&bare, Named::AdapterWithSets).unwrap();
    assert_eq!(args(&sets).unwrap(), format!("{SETS} {TRANSPORT}"));
    assert_eq!(args(&turned(&sets, false).unwrap()), None);
}

/// An older reims-ctl's start in between leaves the argument for advertising sets out of its
/// record, and in the image; it goes again as a newer one's start has no sets.
#[test]
fn an_older_record_does_not_keep_the_sets_argument() {
    let sets = as_named(&config(&made("-v")), Named::AdapterWithSets).unwrap();
    let older = sets.replacen(
        &format!("{SETS} {TRANSPORT} Delete:"),
        &format!("{TRANSPORT} Delete:"),
        1,
    );
    assert_ne!(older, sets);
    assert_eq!(args(&older).unwrap(), format!("{SETS} -v {TRANSPORT}"));
    let none = as_named(&older, Named::Adapter).unwrap();
    assert_eq!(args(&none).unwrap(), format!("-v {TRANSPORT}"));
    let again = as_named(&older, Named::AdapterWithSets).unwrap();
    assert_eq!(args(&again).unwrap(), format!("{SETS} -v {TRANSPORT}"));
    assert_eq!(args(&turned(&again, false).unwrap()).unwrap(), "-v");
}

/// What the user changed since the names went in is theirs: arguments added after ours stay as
/// ours goes, and one they took out themselves is not missed.
#[test]
fn a_change_of_the_users_since_stays() {
    let on = turned(&config(&made("-v")), true).unwrap();
    let more = on.replace(TRANSPORT, &format!("{TRANSPORT} debug=0x100"));
    // The record's own mention of it is no argument.
    let more = more.replacen(
        &format!("{TRANSPORT} debug=0x100 Delete:"),
        &format!("{TRANSPORT} Delete:"),
        1,
    );
    assert_eq!(
        args(&turned(&more, false).unwrap()).unwrap(),
        "-v debug=0x100"
    );
    let fewer = on.replacen(&format!("-v {TRANSPORT}"), "-v", 1);
    assert_eq!(args(&turned(&fewer, false).unwrap()).unwrap(), "-v");
    // And a start with the adapter puts it in again.
    let again = turned(&fewer, true).unwrap();
    assert_eq!(args(&again).unwrap(), format!("-v {TRANSPORT}"));
}

/// An argument is ours as a whole word alone, the last of them.
#[test]
fn only_a_whole_argument_is_taken_out() {
    for (args, left) in [
        (TRANSPORT, ""),
        ("-v bt-transport-override=0", "-v"),
        ("bt-transport-override=0 -v", "-v"),
        ("-v bt-transport-override=0 -s", "-v -s"),
        ("bt-transport-override=01", "bt-transport-override=01"),
        ("xbt-transport-override=0", "xbt-transport-override=0"),
        (
            "bt-transport-override=0 -v bt-transport-override=0",
            "bt-transport-override=0 -v",
        ),
    ] {
        assert_eq!(without(args, TRANSPORT), left, "{args}");
    }
}

/// A config.plist that is no text, is cut short, or has another kind of value where the names go
/// is refused.
#[test]
fn a_config_the_names_do_not_fit_is_refused() {
    let list = made("-v").replacen("<string>-v</string>", "<array/>", 1);
    let text = format!("<key>NVRAM</key><dict><key>Add</key><string>{APPLE_NVRAM}</string></dict>");
    for nvram in [list, text] {
        assert!(with_bluetooth(config(&nvram).as_bytes(), Named::Adapter).is_err());
    }
    let whole = config(&made("-v"));
    assert!(with_bluetooth(&whole.as_bytes()[..whole.len() / 2], Named::Adapter).is_err());
    assert!(with_bluetooth(b"bplist00\xff\xfe", Named::Adapter).is_err());
}

/// The length is kept by whitespace between tags alone: none within a text is taken, a text of
/// spaces among them, and a file without any stays longer.
#[test]
fn only_whitespace_between_tags_is_taken() {
    let text = "<plist><dict>\n\t<key>  </key>\n\t<string> </string>\n</dict></plist>\n";
    let tight = "<plist><dict><key>  </key><string> </string></dict></plist>";
    assert_eq!(fit(text.into(), 0), tight);
    assert_eq!(fit(text.into(), text.len() - 1), text.trim_end());
    let wider = fit(text.into(), text.len() + 3);
    assert_eq!(wider.len(), text.len() + 3);
    assert_eq!(parsed(&wider).unwrap(), parsed(text).unwrap());
}

/// A start's image takes the names, raw or qcow2, and gives them up again; a write stopped before
/// its rename leaves it as it was.
#[test]
fn an_image_takes_the_adapters_names() {
    let env = crate::testenv::Env::new("bluetooth-names");
    for format in [ImageFormat::Raw, ImageFormat::Qcow2] {
        let dir = env.root.join(format.as_str());
        std::fs::create_dir_all(&dir).unwrap();
        let old = config(&made("-v"));
        let raw = image(old.as_bytes());
        let (file, bytes) = match format {
            ImageFormat::Raw => ("opencore.img", raw),
            ImageFormat::Qcow2 => ("opencore.qcow2", qcow2(&raw)),
        };
        let vm = on_reims_vgpu(&dir, &bytes, format);
        let held = || Config::read(&dir.join(file), format).unwrap().0;
        assert!(!match_bluetooth(&vm, Named::Nothing).unwrap());
        STOP_BEFORE_RENAME.set(true);
        let stopped = match_bluetooth(&vm, Named::Adapter);
        STOP_BEFORE_RENAME.set(false);
        assert!(stopped.is_err());
        assert_eq!(std::fs::read(dir.join(file)).unwrap(), bytes);
        assert!(match_bluetooth(&vm, Named::Adapter).unwrap());
        assert!(complete(&held(), Named::Adapter));
        assert!(!match_bluetooth(&vm, Named::Adapter).unwrap());
        assert!(match_bluetooth(&vm, Named::Nothing).unwrap());
        assert_eq!(held(), parsed(&old).unwrap());
        assert!(!dir.join(format!("{file}.part")).exists());
    }
}
