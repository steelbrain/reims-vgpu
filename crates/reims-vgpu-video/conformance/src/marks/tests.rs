use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};

use super::*;

/// A directory of the test's own, empty: one a call, as the tests may run in one process.
fn scratch() -> PathBuf {
    static MADE: AtomicUsize = AtomicUsize::new(0);
    let n = MADE.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("rvg-marks-{}-{n}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// The lists h264-check.sh and hevc-check.sh wrote (potluck job m3-max-85184), two directories'
/// worth, read from a directory of the test's own; and one directory with no lists.
fn suites() -> Marks {
    let root = scratch();
    let (h264, hevc, none) = (root.join("h264"), root.join("hevc"), root.join("none"));
    for dir in [&h264, &hevc, &none] {
        std::fs::create_dir_all(dir).unwrap();
    }
    std::fs::write(
        h264.join("refused.txt"),
        "high-1080p-interlaced.264|0|interlaced: \nhigh-1080p-fakeint.264|0|interlaced: \n",
    )
    .unwrap();
    std::fs::write(
        hevc.join("refused.txt"),
        "kvz-720p-tiles-col64.265|0|ColumnWidthInLumaSamples is out of range\r\n\
         kvz-720p-ref15.265|9|VA-API takes 8\r\n",
    )
    .unwrap();
    std::fs::write(
        hevc.join("range-extensions.txt"),
        "main444-360p.265\nmain12-360p.265\n",
    )
    .unwrap();
    let marks = Marks::read([&h264, &hevc, &none]).unwrap();
    std::fs::remove_dir_all(&root).unwrap();
    marks
}

#[test]
fn the_lists_read_by_stream_name() {
    let marks = suites();
    assert_eq!(marks.refused.len(), 4);
    let ref15 = Refusal {
        before: 9,
        says: "VA-API takes 8".to_owned(),
    };
    assert_eq!(marks.refused.get("kvz-720p-ref15.265"), Some(&ref15));
    assert_eq!(
        marks
            .refused
            .get("high-1080p-fakeint.264")
            .map(|r| r.says.as_str()),
        Some("interlaced: ")
    );
    assert!(marks.is_range_extensions("main12-360p.265"));
    assert!(!marks.is_range_extensions("main-720p.265"));
}

#[test]
fn a_line_that_does_not_parse_is_an_error() {
    let dir = scratch();
    for bad in ["a.264|0\n", "a.264|none|interlaced\n"] {
        std::fs::write(dir.join("refused.txt"), bad).unwrap();
        assert!(Marks::read([&dir]).is_err(), "{bad:?}");
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn a_listed_stream_refused_as_its_line_says_is_named() {
    let marks = suites();
    let interlaced = "interlaced: the SPS's frame_mbs_only_flag is 0";
    assert_eq!(
        marks.judge("high-1080p-interlaced.264", 0, Ended::Refused(interlaced)),
        Ok(Some(format!(
            "high-1080p-interlaced.264: after 0 pictures: {interlaced}"
        )))
    );
    let ref15 = "the driver cannot: 9 pictures in the current reference sets: VA-API takes 8";
    assert!(matches!(
        marks.judge("kvz-720p-ref15.265", 9, Ended::Refused(ref15)),
        Ok(Some(_))
    ));
}

#[test]
fn a_listed_stream_refused_otherwise_fails() {
    let marks = suites();
    let ref15 = "the driver cannot: 9 pictures in the current reference sets: VA-API takes 8";
    // Earlier than its line says, or for another reason.
    assert!(
        marks
            .judge("kvz-720p-ref15.265", 3, Ended::Refused(ref15))
            .is_err()
    );
    let other = "the driver cannot: HEVCMain: no YUV420 render targets";
    assert!(
        marks
            .judge("kvz-720p-ref15.265", 9, Ended::Refused(other))
            .is_err()
    );
}

/// A stream that decoded, refused now: the planner's rule (12-03), that no refusal is skipped for
/// being one.
#[test]
fn a_refusal_the_lists_do_not_name_fails() {
    let marks = suites();
    let refused = "the driver cannot: HEVCMain: the driver has no decoder";
    let judged = marks.judge("main-720p.265", 0, Ended::Refused(refused));
    assert!(judged.unwrap_err().contains("does not say"));
    let empty = Marks::default();
    let interlaced = "interlaced: the SPS's frame_mbs_only_flag is 0";
    assert!(
        empty
            .judge("high-1080p-interlaced.264", 0, Ended::Refused(interlaced))
            .is_err()
    );
}

#[test]
fn a_listed_stream_that_decodes_past_its_refusal_fails() {
    let marks = suites();
    assert!(
        marks
            .judge("high-1080p-fakeint.264", 30, Ended::Whole)
            .is_err()
    );
    assert!(
        marks
            .judge("kvz-720p-ref15.265", 10, Ended::Stopped)
            .is_err()
    );
    // Stopped by its caller before it.
    assert_eq!(
        marks.judge("kvz-720p-ref15.265", 4, Ended::Stopped),
        Ok(None)
    );
    assert_eq!(
        marks.judge("kvz-720p-ref15.265", 9, Ended::Stopped),
        Ok(None)
    );
}

#[test]
fn an_unlisted_stream_that_decodes_is_nothing_to_name() {
    let marks = suites();
    assert_eq!(marks.judge("main-720p.265", 120, Ended::Whole), Ok(None));
    assert_eq!(marks.judge("main-720p.265", 4, Ended::Stopped), Ok(None));
}
