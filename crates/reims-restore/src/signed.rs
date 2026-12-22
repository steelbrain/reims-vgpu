//! Whether Apple still signs a release for virtual Macs, asked before its IPSW is downloaded:
//! a release Apple no longer signs can't be restored, and its IPSW is 15 GB or more.
//!
//! The question is the one a restore asks ([`tss`](crate::tss)), for a VM that is never made:
//! the IPSW's BuildManifest is read from Apple's CDN by ranged requests, and TSS is asked for
//! the boot, SFR and Cryptex1 tickets of a random ECID. The restore's fourth request, for the
//! LocalPolicy's manifest, names no build, and TSS signs it for one Apple never issued
//! (measured), so it isn't asked.
//!
//! Only TSS's refusal of the build stops a download. Where Apple can't be asked (the network or
//! TSS is out of reach, or TSS answers with another error), the download goes on with a note,
//! and the restore asks again.

use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::time::Duration;

use anyhow::{Result, anyhow};

use crate::catalog::{self, Entry};
use crate::download::unless_stopped_for;
use crate::http::{Client, HttpRange};
use crate::ipsw;
use crate::manifest::{BuildManifest, VARIANT_ERASE, VARIANT_INSTALL};
use crate::pipeline::Event;
use crate::tss::{self, ApNonces, ApTicket, TssClient, TssError};

/// How long Apple's answer is waited for. One takes a few seconds.
const LIMIT: Duration = Duration::from_secs(60);

/// Asks for the tickets of a VM restored from the IPSW at `url`: `Ok` where Apple signs them.
fn ask(client: Client, tss: &TssClient, url: &str) -> Result<()> {
    let src = Arc::new(HttpRange::open_with(url, client)?);
    let bm = BuildManifest::parse(&ipsw::read_member(src, "BuildManifest.plist")?)?;
    let (install, erase) = (
        bm.vma2_identity(VARIANT_INSTALL)?,
        bm.vma2_identity(VARIANT_ERASE)?,
    );
    let (ecid, nonces) = (tss::random_ecid()?, ApNonces::generate()?);
    tss.ap_ticket(&install, ApTicket::Boot, ecid, &nonces)?;
    tss.ap_ticket(&erase, ApTicket::Sfr, ecid, &nonces)?;
    tss.cryptex1_ticket(&install, ecid, &nonces.ap_nonce)?;
    Ok(())
}

/// Whether `err` is TSS's refusal of the build.
fn is_not_signed(err: &anyhow::Error) -> bool {
    matches!(
        err.downcast_ref::<TssError>(),
        Some(TssError::NotSigned { .. })
    )
}

/// Asks Apple whether it still signs `e`, before its download: an error where Apple says it
/// doesn't, naming the releases of `older` it does, and a note where it can't be asked. Ends
/// where `cancel` is set meanwhile.
pub(crate) fn check(
    client: &Client,
    tss: &Arc<TssClient>,
    e: &Entry,
    older: &[Entry],
    events: &mut dyn FnMut(Event),
    cancel: &AtomicBool,
) -> Result<()> {
    let release = e.release();
    events(Event::Step(format!(
        "Asking Apple whether macOS {release} can still be installed"
    )));
    let why = match ask_within(LIMIT, client, tss, &e.url, cancel)? {
        Some(Ok(())) => return Ok(()),
        Some(Err(err)) if is_not_signed(&err) => {
            let others = still_signed(client, tss, &e.build, older, cancel)?;
            return Err(refused(&release, "it was not downloaded", &others));
        }
        Some(Err(err)) => format!("{err:#}"),
        None => format!("no answer in {} s", LIMIT.as_secs()),
    };
    events(Event::Note(format!(
        "Apple couldn't be asked whether macOS {release} can still be installed ({why}): \
         downloading it, and the restore asks again"
    )));
    Ok(())
}

/// A restore's `err`, from its request for a ticket of macOS `version` (`build`): where it is
/// TSS's refusal of the build, said as [`check`] says it, with the releases of the table that
/// can still be installed.
pub(crate) fn explain(
    err: anyhow::Error,
    version: &str,
    build: &str,
    cancel: &AtomicBool,
) -> anyhow::Error {
    explain_with(
        &Client::apple(),
        &Arc::new(TssClient::new()),
        &crate::releases::entries(),
        err,
        version,
        build,
        cancel,
    )
}

/// [`explain`], asking `tss` which of `older` can still be installed.
fn explain_with(
    client: &Client,
    tss: &Arc<TssClient>,
    older: &[Entry],
    err: anyhow::Error,
    version: &str,
    build: &str,
    cancel: &AtomicBool,
) -> anyhow::Error {
    if !is_not_signed(&err) {
        return err;
    }
    match still_signed(client, tss, build, older, cancel) {
        Ok(others) => refused(
            &format!("{version} ({build})"),
            "the VM was not made",
            &others,
        ),
        Err(stopped) => stopped,
    }
}

/// [`ask`], on a thread of its own: `None` where no answer came within `limit`.
fn ask_within(
    limit: Duration,
    client: &Client,
    tss: &Arc<TssClient>,
    url: &str,
    cancel: &AtomicBool,
) -> Result<Option<Result<()>>> {
    let (client, tss, url) = (client.clone(), tss.clone(), url.to_owned());
    unless_stopped_for(cancel, Some(limit), move || ask(client, &tss, &url))
}

/// The releases of `older` but `build` that Apple says it signs.
fn still_signed(
    client: &Client,
    tss: &Arc<TssClient>,
    build: &str,
    older: &[Entry],
    cancel: &AtomicBool,
) -> Result<Vec<Entry>> {
    let mut signed = Vec::new();
    for e in older.iter().filter(|e| e.build != build) {
        if let Some(Ok(())) = ask_within(LIMIT, client, tss, &e.url, cancel)? {
            signed.push(e.clone());
        }
    }
    Ok(signed)
}

/// Says that Apple doesn't sign `release` any more, what came of it, and what can be installed.
fn refused(release: &str, so: &str, others: &[Entry]) -> anyhow::Error {
    let mut can = vec!["the current macOS (latest)".to_owned()];
    can.extend(others.iter().map(Entry::release));
    anyhow!(
        "Apple no longer lets macOS {release} be installed, so {so}. What can still be \
         installed: {}",
        catalog::sentence_list(&can)
    )
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::sync::atomic::Ordering;

    use plist::{Dictionary, Value};

    use super::*;
    use crate::img4::{self, Prop};
    use crate::test_server::{Reply, Server};
    use crate::tss::Expected;

    /// A CDN whose every file is an IPSW holding tss.rs's test BuildManifest, read by ranges.
    fn cdn() -> Server {
        let image = vec![7u8; 3_000_000];
        let zip = crate::ipsw::tests::zip_with(&[
            ("a.dmg", &image, false),
            ("BuildManifest.plist", &crate::tss::tests::manifest(), true),
        ]);
        let data = std::fs::read(&zip.0).unwrap();
        Server::start(move |_, req| {
            let (a, b) = req
                .header("range")
                .and_then(|r| r.strip_prefix("bytes="))
                .and_then(|r| r.split_once('-'))
                .expect("the IPSW is read by ranges alone");
            let (a, b): (usize, usize) = (a.parse().unwrap(), b.parse().unwrap());
            let range = format!("bytes {a}-{b}/{}", data.len());
            (
                206,
                vec![("Content-Range".into(), range)],
                data[a..=b].to_vec(),
            )
        })
    }

    /// TSS's answer with a ticket that holds all `body` asks for.
    fn sign(body: &[u8]) -> Vec<u8> {
        let body = Value::from_reader_xml(body)
            .unwrap()
            .into_dictionary()
            .unwrap();
        let expected = Expected::of(&body);
        let props: BTreeMap<String, Prop> = expected
            .props
            .iter()
            .map(|(k, v)| ((*k).to_owned(), v.clone()))
            .collect();
        let mut objects = BTreeMap::new();
        for (i, (name, digest)) in expected.objects.iter().enumerate() {
            let tag = img4::component_tag(name).map_or(format!("x{i:03}"), str::to_owned);
            let digest = Prop::Data(digest.clone());
            objects.insert(tag, BTreeMap::from([("DGST".to_owned(), digest)]));
        }
        let ticket = img4::encode_im4m(
            &img4::encode_manb(&props, &objects),
            &[1; 96],
            &img4::seq(&[]),
        );
        let key = if body.contains_key("@Cryptex1,Ticket") {
            "Cryptex1,Ticket"
        } else {
            "ApImg4Ticket"
        };
        let mut d = Dictionary::new();
        d.insert(key.into(), Value::Data(ticket));
        let mut out = b"STATUS=0&MESSAGE=SUCCESS&REQUEST_STRING=".to_vec();
        Value::Dictionary(d).to_writer_xml(&mut out).unwrap();
        out
    }

    const NOT_SIGNED: &[u8] =
        b"STATUS=94&MESSAGE=This device isn't eligible for the requested build.";

    /// A TSS answering its requests, counted from 0, with `answer(n, body)`, and its client.
    fn tss(
        answer: impl Fn(usize, &[u8]) -> (u16, Vec<u8>) + Send + Sync + 'static,
    ) -> (Server, Arc<TssClient>) {
        let n = std::sync::atomic::AtomicUsize::new(0);
        let s = Server::start(move |_, req| {
            let (status, body) = answer(n.fetch_add(1, Ordering::SeqCst), &req.body);
            Reply::from((status, vec![], body))
        });
        let c = TssClient::with_url(s.url("/TSS")).retries(1, Duration::ZERO);
        (s, Arc::new(c))
    }

    fn entry(cdn: &Server, version: &str, build: &str) -> Entry {
        Entry {
            version: version.into(),
            build: build.into(),
            url: cdn.url(&format!("/UniversalMac_{version}_{build}_Restore.ipsw")),
            sha1: None,
            size: None,
        }
    }

    fn run(cdn: &Server, tss: &Arc<TssClient>, older: &[Entry]) -> (Result<()>, Vec<Event>) {
        let mut seen = Vec::new();
        let r = check(
            &Client::local(),
            tss,
            &entry(cdn, "31.0", "30A100"),
            older,
            &mut |e| seen.push(e),
            &AtomicBool::new(false),
        );
        (r, seen)
    }

    #[test]
    fn a_release_apple_signs_is_downloaded_without_a_word_more() {
        let (cdn, (server, tss)) = (cdn(), tss(|_, body| (200, sign(body))));
        let (r, seen) = run(&cdn, &tss, &[]);
        r.unwrap();
        assert_eq!(
            seen,
            [Event::Step(
                "Asking Apple whether macOS 31.0 (30A100) can still be installed".into()
            )]
        );
        let bodies: Vec<String> = server
            .requests()
            .iter()
            .map(|r| String::from_utf8(r.body.clone()).unwrap())
            .collect();
        // the boot manifest, the SFR manifest (the erase identity's, with its iBSS), Cryptex1's
        assert_eq!(bodies.len(), 3);
        assert!(bodies[0].contains("@ApImg4Ticket") && !bodies[0].contains("iBSS"));
        assert!(bodies[1].contains("@ApImg4Ticket") && bodies[1].contains("iBSS"));
        assert!(bodies[2].contains("@Cryptex1,Ticket"));
    }

    /// A refusal of any of the three tickets stops the download, and names what Apple does sign.
    #[test]
    fn a_release_apple_no_longer_signs_is_refused_naming_those_it_does() {
        for refused_at in 0..3 {
            // the release asked for is refused; then 30.2 is signed and 29.6 isn't
            let (cdn, (_server, tss)) = (
                cdn(),
                tss(move |n, body| {
                    if n == refused_at || n == refused_at + 4 {
                        (200, NOT_SIGNED.to_vec())
                    } else {
                        (200, sign(body))
                    }
                }),
            );
            let older = [
                entry(&cdn, "31.0", "30A100"),
                entry(&cdn, "30.2", "29C10"),
                entry(&cdn, "29.6", "28G10"),
            ];
            let (r, _) = run(&cdn, &tss, &older);
            assert_eq!(
                format!("{:#}", r.unwrap_err()),
                "Apple no longer lets macOS 31.0 (30A100) be installed, so it was not \
                 downloaded. What can still be installed: the current macOS (latest) and 30.2 \
                 (29C10)",
                "refused at request {refused_at}"
            );
        }
    }

    /// TSS out of reach, or answering an error that isn't the build's refusal, is not taken for
    /// a refusal: the download goes on, with a note.
    #[test]
    fn an_outage_of_apples_signing_server_isnt_a_refusal() {
        let answers: [(u16, &[u8]); 3] = [
            (503, b"unavailable"),
            (200, b"<html>a proxy's page</html>"),
            (200, b"STATUS=128&MESSAGE=An internal error occurred."),
        ];
        for (status, body) in answers {
            let (cdn, (_server, tss)) = (cdn(), tss(move |_, _| (status, body.to_vec())));
            let (r, seen) = run(&cdn, &tss, &[]);
            r.unwrap();
            let Some(Event::Note(n)) = seen.last() else {
                panic!("no note: {seen:?}");
            };
            assert!(
                n.starts_with(
                    "Apple couldn't be asked whether macOS 31.0 (30A100) can still be installed ("
                ) && n.ends_with("): downloading it, and the restore asks again"),
                "{n}"
            );
            assert!(!n.contains("no longer"), "{n}");
        }
    }

    #[test]
    fn a_stop_ends_the_question() {
        let (cdn, (_server, tss)) = (cdn(), tss(|_, body| (200, sign(body))));
        let r = check(
            &Client::local(),
            &tss,
            &entry(&cdn, "31.0", "30A100"),
            &[],
            &mut |_| {},
            &AtomicBool::new(true),
        );
        assert_eq!(r.unwrap_err().to_string(), "the download was stopped");
    }

    /// An answer that doesn't come is given up on, so a stalled server holds no download back.
    #[test]
    fn a_question_unanswered_is_given_up_on() {
        let cdn = Server::start(|_, _| Reply {
            status: 206,
            headers: vec![("Content-Range".into(), "bytes 0-0/100".into())],
            body: vec![0],
            cut: Some(0),
            hold: Some(Duration::from_secs(2)),
        });
        let (_server, tss) = tss(|_, body| (200, sign(body)));
        let r = ask_within(
            Duration::from_millis(100),
            &Client::local(),
            &tss,
            &cdn.url("/a"),
            &AtomicBool::new(false),
        );
        assert!(r.unwrap().is_none());
    }

    /// A restore from an IPSW on disk that TSS refuses says what a download's refusal says.
    #[test]
    fn a_restore_apple_refuses_names_what_can_still_be_installed() {
        let (cdn, (_server, tss)) = (cdn(), tss(|_, body| (200, sign(body))));
        let refusal = anyhow::Error::from(TssError::NotSigned {
            product: "VirtualMac2,1".into(),
            build: "30A100 (31.0)".into(),
            status: 94,
            message: "This device isn't eligible for the requested build.".into(),
        })
        .context("the boot manifest");
        let e = explain_with(
            &Client::local(),
            &tss,
            &[entry(&cdn, "30.2", "29C10")],
            refusal,
            "31.0",
            "30A100",
            &AtomicBool::new(false),
        );
        assert_eq!(
            format!("{e:#}"),
            "Apple no longer lets macOS 31.0 (30A100) be installed, so the VM was not made. What \
             can still be installed: the current macOS (latest) and 30.2 (29C10)"
        );
    }

    /// A restore's other errors are its own.
    #[test]
    fn only_a_refused_build_is_explained() {
        let e = explain(
            TssError::BadResponse("x".into()).into(),
            "31.0",
            "30A100",
            &AtomicBool::new(false),
        );
        assert_eq!(e.to_string(), "Apple's TSS answered without a ticket: x");
    }
}
