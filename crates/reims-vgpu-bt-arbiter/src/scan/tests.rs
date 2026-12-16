use super::{
    ENABLE, EXT_ENABLE, EXT_PARAMS, INVALID, PARAMS, Params, Part, Phy, Report, SEEN, Seen,
    UNSUPPORTED, enable_command, ext_enable, ext_params, legacy_enable, legacy_params, merge,
    params_command, reports,
};

/// One PHY's scan.
fn phy(active: bool, interval: u16, window: u16) -> Phy {
    Phy {
        active,
        interval,
        window,
    }
}

/// An ADV_IND's report from `address` with `data`, heard at `rssi`.
fn report(address: [u8; 6], data: &[u8], rssi: u8) -> Report {
    Report {
        event_type: 0x0013,
        kind: 0,
        address,
        primary: 1,
        secondary: 0,
        sid: 0xff,
        tx_power: 0x7f,
        rssi,
        interval: 0,
        direct_kind: 0,
        direct: [0; 6],
        data: data.to_vec(),
    }
}

/// A stack's scan parameters are its own, refused here as a controller refuses them: a window
/// past its interval, an unknown type, a short command, a PHY that scans nothing or that R
/// does not scan on.
#[test]
fn parameters_are_refused_as_a_controller_refuses_them() {
    let active = Params {
        own: 1,
        policy: 0,
        one_m: Some(phy(true, 0x60, 0x30)),
        coded: None,
    };
    assert_eq!(legacy_params(&[1, 0x60, 0, 0x30, 0, 1, 0]), Ok(active));
    assert_eq!(legacy_params(&[1, 0x30, 0, 0x60, 0, 0, 0]), Err(INVALID));
    assert_eq!(legacy_params(&[2, 0x60, 0, 0x30, 0, 0, 0]), Err(INVALID));
    assert_eq!(legacy_params(&[0, 0x60, 0]), Err(INVALID), "short");
    let both = [0, 1, 0x05, 0, 0x60, 0, 0x30, 0, 1, 0x40, 0, 0x40, 0];
    let want = Params {
        own: 0,
        policy: 1,
        one_m: Some(phy(false, 0x60, 0x30)),
        coded: Some(phy(true, 0x40, 0x40)),
    };
    assert_eq!(ext_params(&both, true), Ok(want));
    assert_eq!(
        ext_params(&both, false),
        Err(UNSUPPORTED),
        "no LE Coded on R"
    );
    let two_m = [0, 0, 0x02, 0, 0x60, 0, 0x30, 0];
    assert_eq!(
        ext_params(&two_m, true),
        Err(UNSUPPORTED),
        "LE 2M scans nothing"
    );
    assert_eq!(ext_params(&[0, 0, 0x00], true), Err(INVALID));
    assert_eq!(
        ext_params(&both[..8], true),
        Err(INVALID),
        "LE Coded's cut off"
    );
}

/// Enables are refused as a controller refuses them: a duplicate filter reset each period with
/// no period, a duration not shorter than its period, an unknown filter.
#[test]
fn enables_are_refused_as_a_controller_refuses_them() {
    let on = legacy_enable(&[1, 1]).map(|e| (e.on, e.dups));
    assert_eq!(on, Ok((true, 1)));
    assert_eq!(legacy_enable(&[1, 2]), Err(INVALID));
    let e = ext_enable(&[1, 2, 0x64, 0, 0x01, 0]).unwrap();
    assert_eq!((e.duration_ms(), e.period_ms()), (1000, 1280));
    assert_eq!(ext_enable(&[1, 2, 0, 0, 0, 0]), Err(INVALID));
    assert_eq!(ext_enable(&[1, 0, 0x80, 0, 0x01, 0]), Err(INVALID));
    assert_eq!(ext_enable(&[0, 3, 0, 0, 0, 0]), Err(INVALID));
}

/// R scans the union of the stacks' PHYs, each with the busier timing and actively where either
/// asked so, under the host's own address type; unfiltered where the stacks' policies differ;
/// filtering duplicates only where every stack asked R to.
#[test]
fn r_scans_the_union_with_each_phys_busier_timing() {
    let host_params = Params {
        own: 1,
        policy: 1,
        one_m: Some(phy(false, 0x60, 0x30)),
        coded: None,
    };
    let host = Part {
        params: host_params,
        dups_once: true,
    };
    let guest = Part {
        params: Params {
            own: 0,
            policy: 0,
            one_m: Some(phy(true, 0x40, 0x40)),
            coded: Some(phy(false, 0x100, 0x10)),
        },
        dups_once: false,
    };
    let m = merge(1, &[host, guest]).unwrap();
    assert_eq!(m.params.own, 1, "the host's own address type");
    assert_eq!(m.params.policy, 0, "the policies differ: unfiltered");
    assert_eq!(
        m.params.one_m,
        Some(phy(true, 0x40, 0x40)),
        "the busier, active"
    );
    assert_eq!(m.params.coded, Some(phy(false, 0x100, 0x10)));
    assert!(!m.dups, "the guest asked for every report");
    let alone = merge(1, &[host]).unwrap();
    assert_eq!((alone.params.policy, alone.dups), (1, true));
    assert_eq!(merge(0, &[]), None);
    // Even duty cycles: the shorter interval, active where either is.
    let a = Part {
        params: Params {
            one_m: Some(phy(false, 0x20, 0x10)),
            ..host_params
        },
        dups_once: true,
    };
    let b = Part {
        params: Params {
            one_m: Some(phy(true, 0x40, 0x20)),
            ..host_params
        },
        dups_once: true,
    };
    let even = merge(0, &[b, a]).unwrap();
    assert_eq!(even.params.one_m, Some(phy(true, 0x20, 0x10)));
    // Directed advertising to a private address is reported where either asked for it.
    let c = Part {
        params: Params {
            policy: 3,
            ..host_params
        },
        dups_once: true,
    };
    assert_eq!(merge(0, &[host, c]).unwrap().params.policy, 2);
}

/// R's commands carry the merged scan in the family R scans with: the extended one with each
/// PHY, the legacy one on LE 1M.
#[test]
fn rs_commands_carry_the_merged_scan_in_its_family() {
    let part = Part {
        params: Params {
            own: 0,
            policy: 0,
            one_m: Some(phy(true, 0x60, 0x30)),
            coded: Some(phy(false, 0x100, 0x10)),
        },
        dups_once: true,
    };
    let m = merge(1, &[part]).unwrap();
    let ext = params_command(true, &m);
    assert_eq!(ext.opcode, EXT_PARAMS);
    let want = vec![1, 0, 0x05, 1, 0x60, 0, 0x30, 0, 0, 0, 1, 0x10, 0];
    assert_eq!(ext.params, want);
    assert_eq!(ext_params(&ext.params, true), Ok(m.params));
    let legacy = params_command(false, &m);
    assert_eq!(legacy.opcode, PARAMS);
    assert_eq!(legacy.params, vec![1, 0x60, 0, 0x30, 0, 1, 0]);
    assert_eq!(
        enable_command(true, true, true).params,
        vec![1, 1, 0, 0, 0, 0]
    );
    assert_eq!(enable_command(false, false, true).params, vec![0, 0]);
    assert_eq!(enable_command(true, false, false).opcode, EXT_ENABLE);
    assert_eq!(enable_command(false, true, false).opcode, ENABLE);
}

/// Reports are read in each of R's three forms, each report alone, and written in each stack's:
/// the legacy form for legacy PDUs only, the directed one for directed advertising to an
/// unresolved private address. Scan responses go only to active scans, a filtered policy takes
/// only its accept list's advertisers, and a report cut short is not taken.
#[test]
fn reports_read_in_each_form_and_written_in_each_stacks() {
    let addr = [1, 2, 3, 4, 5, 6];
    let mut legacy = vec![0x02, 2, 0x00, 0x01];
    legacy.extend_from_slice(&addr);
    legacy.extend_from_slice(&[3, 0xaa, 0xbb, 0xcc, 0xc4]);
    legacy.extend_from_slice(&[0x04, 0x01]);
    legacy.extend_from_slice(&addr);
    legacy.extend_from_slice(&[0, 0xc0]);
    let got = reports(&legacy);
    assert_eq!(got.len(), 2);
    let first = (got[0].event_type, got[0].kind, got[0].address, got[0].rssi);
    assert_eq!(first, (0x0013, 1, addr, 0xc4));
    assert_eq!(got[0].data, vec![0xaa, 0xbb, 0xcc]);
    assert!(got[1].scan_response() && !got[0].scan_response());
    let alone = [
        vec![0x02, 1, 0x00, 0x01],
        addr.to_vec(),
        vec![3, 0xaa, 0xbb, 0xcc, 0xc4],
    ]
    .concat();
    assert_eq!(got[0].legacy(), Some(alone));
    let ext = got[0].extended();
    assert_eq!(&ext[..4], &[0x0d, 1, 0x13, 0x00]);
    assert_eq!(reports(&ext), vec![got[0].clone()]);
    let mut long = got[0].clone();
    long.event_type = 0x0001;
    assert_eq!(long.legacy(), None, "an extended PDU is no legacy scan's");
    assert!(reports(&legacy[..12]).is_empty(), "cut short");
    let mut directed = vec![0x0b, 1, 0x01, 0x00];
    directed.extend_from_slice(&addr);
    directed.push(0x01);
    directed.extend_from_slice(&[9; 6]);
    directed.push(0xb0);
    let d = &reports(&directed)[0];
    assert!(d.unresolved_target() && d.connectable());
    assert_eq!(d.legacy(), Some(directed.clone()));
    assert!(!d.taken(0x00, false, false) && d.taken(0x02, false, false));
    assert!(!got[1].taken(0, false, true) && got[1].taken(0, true, true));
    assert!(!got[0].taken(1, false, false) && got[0].taken(1, false, true));
}

/// A duplicate is a report of an advertiser that shows nothing new: one whose data or RSSI
/// changed is reported again, and a scan response is told apart from the advertising.
#[test]
fn duplicates_are_dropped_until_what_a_stack_sees_changes() {
    let mut seen = Seen::new(SEEN);
    assert!(seen.fresh(&report([1; 6], &[1], 0xc4)));
    assert!(!seen.fresh(&report([1; 6], &[1], 0xc4)), "a duplicate");
    assert!(seen.fresh(&report([1; 6], &[2], 0xc4)), "its data changed");
    assert!(seen.fresh(&report([1; 6], &[2], 0xc0)), "its RSSI changed");
    let mut response = report([1; 6], &[2], 0xc0);
    response.event_type = 0x001b;
    assert!(seen.fresh(&response), "a scan response");
    assert_eq!(seen.len(), 2);
    seen.clear();
    assert!(seen.fresh(&report([1; 6], &[2], 0xc0)), "a scan afresh");
}

/// The duplicate filter remembers at most its capacity: past it the oldest is forgotten, and
/// reported again.
#[test]
fn the_duplicate_filter_past_capacity_forgets_its_oldest() {
    let mut seen = Seen::new(2);
    for n in 0..3 {
        assert!(seen.fresh(&report([n; 6], &[], 0xc4)));
    }
    assert_eq!(seen.len(), 2);
    assert!(seen.fresh(&report([0; 6], &[], 0xc4)), "forgotten");
    assert!(!seen.fresh(&report([2; 6], &[], 0xc4)));
    assert_eq!(SEEN, 512);
}
