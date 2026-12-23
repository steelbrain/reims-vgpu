//! Looks into an IPSW: `inspect` shows its build, its virtual Mac identities and how its images are
//! stored, and `extract` writes one of its images out as a raw, sparse file, decrypted and
//! unpacked, or with `--apfs` only its APFS container. A component is the build identity's name
//! for an image, such as `OS` or `Cryptex1,SystemOS`, and OUT must not exist.
//!
//! Usage: cargo run --release --example ipsw -- inspect IPSW
//!        cargo run --release --example ipsw -- extract IPSW COMPONENT OUT [--apfs]

use std::fs::File;
use std::io::Write as _;
use std::path::Path;

use anyhow::{Context, Result, bail};
use reims_restore::aea::AppleKeyService;
use reims_restore::image;
use reims_restore::ipsw::Ipsw;
use reims_restore::manifest::{self, BuildManifest};
use reims_restore::source::ReadAt as _;

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    match args[..] {
        ["inspect", ipsw] => inspect(ipsw.as_ref()),
        ["extract", ipsw, component, out] => {
            extract(ipsw.as_ref(), component, out.as_ref(), false)
        }
        ["extract", ipsw, component, out, "--apfs"] => {
            extract(ipsw.as_ref(), component, out.as_ref(), true)
        }
        _ => bail!("usage: ipsw inspect IPSW | ipsw extract IPSW COMPONENT OUT [--apfs]"),
    }
}

fn inspect(path: &Path) -> Result<()> {
    let ipsw = Ipsw::open(path)?;
    let bm = BuildManifest::parse(&ipsw.read("BuildManifest.plist")?)?;
    println!("macOS {} ({})", bm.product_version()?, bm.build_version()?);
    for variant in [manifest::VARIANT_INSTALL, manifest::VARIANT_ERASE] {
        let id = bm.vma2_identity(variant)?;
        println!("{variant}:");
        let mut comps: Vec<_> = id.components().collect();
        comps.sort_by_key(|(n, _)| *n);
        for (name, c) in comps {
            let Some(p) = c.path() else { continue };
            let how = match ipsw.member(p) {
                Ok(m) => format!("{} bytes, {:?}", m.size, m.method),
                Err(_) => "missing".into(),
            };
            println!("  {name:40} {p} ({how})");
        }
    }
    Ok(())
}

fn extract(path: &Path, component: &str, out: &Path, apfs: bool) -> Result<()> {
    let ipsw = Ipsw::open(path)?;
    let bm = BuildManifest::parse(&ipsw.read("BuildManifest.plist")?)?;
    let id = bm.vma2_identity(manifest::VARIANT_INSTALL)?;
    let member = id
        .component(component)?
        .path()
        .context("the component has no path")?
        .to_owned();
    let keys = AppleKeyService::default();
    let (src, layers) = if apfs {
        image::open_apfs(&ipsw, &member, &keys)?
    } else {
        image::open_disk(&ipsw, &member, &keys)?
    };
    eprintln!("{member}: {layers:?}, {} bytes", src.len());
    let mut f = File::options()
        .write(true)
        .create_new(true)
        .open(out)
        .with_context(|| format!("create {}", out.display()))?;
    let _ = reims_restore::sys::set_sparse(&f);
    f.set_len(src.len())?;
    let mut buf = vec![0u8; 8 << 20];
    let mut off = 0u64;
    let mut next = 0u64;
    while off < src.len() {
        let n = buf.len().min((src.len() - off) as usize);
        src.read_exact_at(off, &mut buf[..n])?;
        if buf[..n].iter().any(|&b| b != 0) {
            use reims_apfs::file_at::FileAt as _;
            f.write_all_at(&buf[..n], off)?;
        }
        off += n as u64;
        if off >= next {
            eprintln!("{} MiB", off >> 20);
            next += 1 << 30;
        }
    }
    f.flush()?;
    f.sync_all()?;
    Ok(())
}
