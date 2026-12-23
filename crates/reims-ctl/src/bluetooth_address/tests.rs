use super::*;
use crate::opencore::tests::on_reims_vgpu;
use crate::vm::ImageFormat;

/// An address is read as it is written, and in no other form; all zeros or all ones are none.
#[test]
fn an_address_reads_as_it_is_written() {
    let address = Address::new([0x02, 0x1a, 0, 0xff, 0x9, 0xa0]).unwrap();
    assert_eq!(address.text(), "02:1a:00:ff:09:a0\n");
    assert_eq!(Address::parse(&address.text()), Some(address));
    for other in [
        "",
        "\n",
        "02:1a:00:ff:09:a0",
        "02:1a:00:ff:09\n",
        "02:1a:00:ff:09:a0:01\n",
        "02:1a:00:ff:09:+a\n",
        "02:1a:00:ff:9:0a0\n",
        "02-1a-00-ff-09-a0\n",
        "00:00:00:00:00:00\n",
        "ff:ff:ff:ff:ff:ff\n",
    ] {
        assert_eq!(Address::parse(other), None, "{other:?}");
    }
    assert_eq!(Address::new([0; 6]), None);
}

/// A VM keeps the address of the adapter the host shares, in a file of its user's alone, through
/// starts where the host says none; another adapter's takes its place, which is told. No text
/// names an address.
#[test]
fn a_vm_keeps_the_hosts_address() {
    let env = crate::testenv::Env::new("bluetooth-address");
    let vm = on_reims_vgpu(&env.root, b"", ImageFormat::Raw);
    let address = |last| Address::new([2, 0, 0, 0xab, 0xcd, last]);
    let start = |now| {
        let mut said = Vec::new();
        let warned = keep(&vm, now, &mut |s| said.push(s.to_string()));
        said.extend(warned);
        let said = said.join("\n");
        assert!(!said.contains("ab:cd"), "{said}");
        (Address::read(&file(&vm)), said)
    };
    let (kept, said) = start(None);
    assert!(
        kept.is_none() && said.contains("doesn't say its address"),
        "{said}"
    );
    assert_eq!(start(address(1)), (address(1), String::new()));
    assert_eq!(start(address(1)), (address(1), String::new()));
    assert_eq!(start(None), (address(1), String::new()));
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = std::fs::metadata(file(&vm)).unwrap().permissions().mode();
        assert_eq!(mode & 0o777, 0o600);
    }
    let (kept, said) = start(address(2));
    assert_eq!(kept, address(2));
    assert!(said.contains("another Bluetooth adapter"), "{said}");
    assert_eq!(kept_text(&vm).as_deref(), Some("02:00:00:ab:cd:02"));
    assert_eq!(format!("{kept:?}"), "Some((an address))");
    // One that can't be written is told of, and the start goes on.
    std::fs::remove_file(file(&vm)).unwrap();
    std::fs::create_dir(file(&vm)).unwrap();
    let (kept, said) = start(address(3));
    assert!(
        kept.is_none() && said.contains("couldn't be kept"),
        "{said}"
    );
}
