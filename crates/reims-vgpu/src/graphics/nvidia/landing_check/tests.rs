use super::*;
use crate::platform::counted;

fn wrong() -> Read {
    let want = pattern(1024, 8);
    let mut got = want.clone();
    // A compressed block read as it lies: 256 bytes of row 2, its second half zeros.
    got[2 * 1024 + 256..][..128].fill(0x81);
    got[2 * 1024 + 384..][..128].fill(0);
    compare(("512x512 NV12", 1), 1024, &want, &got)
}

fn checked(image: Read, buffer: Read, cuda: Read) -> Result<LandingCheck, String> {
    Ok(LandingCheck {
        reads: Reads {
            image,
            buffer,
            cuda,
        },
        in_place: true,
        took: Duration::from_millis(2),
    })
}

/// A plane read otherwise than CUDA wrote it is named by its first wrong word, with both values,
/// and how many are wrong; one read as written is right, and one cut short is wrong at its end.
#[test]
fn a_misread_plane_is_named_by_its_first_wrong_word() {
    let want = pattern(1024, 8);
    assert_eq!(
        compare(("512x512 NV12", 0), 1024, &want, &want),
        Read::Right
    );
    let Read::Wrong(found) = wrong() else {
        panic!("a wrong plane read right");
    };
    assert_eq!(found.plane, ("512x512 NV12", 1));
    assert_eq!((found.row, found.word), (2, 128));
    assert_eq!((found.expected, found.got), (word(1, 128, 2), 0x8181));
    assert_eq!((found.wrong, found.of), (128, 4096));
    let Read::Wrong(short) = compare(("512x512 NV12", 0), 1024, &want, &want[..2048]) else {
        panic!("a short plane read right");
    };
    assert_eq!((short.row, short.word), (2, 0));
}

/// Each band of a plane's pattern is of its own kind: one value, blocks of one, a slow gradient,
/// and noise, which hold no two equal rows of 256 bytes but where the kind has them.
#[test]
fn a_planes_pattern_holds_bytes_that_compress_and_bytes_that_do_not() {
    let bytes = pattern(1024, 64);
    assert_eq!(bytes.len(), 1024 * 64);
    let kinds = |row: usize| {
        let (words, _) = bytes[row * 1024..][..1024].as_chunks::<2>();
        words
            .iter()
            .collect::<std::collections::BTreeSet<_>>()
            .len()
    };
    assert_eq!((kinds(0), kinds(16), kinds(32)), (1, 16, 32));
    assert!(kinds(48) > 400, "noise: {}", kinds(48));
}

/// What each answer of the check has pictures land in: the caches' surfaces where every read is
/// right; their buffers where the images alone read wrong, or the platform makes no surface; and no
/// memory of the device's where the buffer or CUDA's own read is wrong, whatever the images read,
/// or the check did not run. A wrong read is counted under its code, once a video.
#[test]
fn a_wrong_read_has_pictures_land_where_none_was_wrong() {
    let counts = || (counted(IMAGE_MISREAD_CODE), counted(BUFFER_MISREAD_CODE));
    let before = counts();
    let right = || Read::Right;
    assert_eq!(
        landing_of("580.0", &checked(right(), right(), right())),
        CacheImports::Surfaces
    );
    assert_eq!(
        landing_of("580.0", &checked(Read::NotMade, right(), right())),
        CacheImports::Buffers
    );
    let not_run = Err("the check did not run".to_owned());
    assert_eq!(landing_of("580.0", &not_run), CacheImports::None);
    assert_eq!(counts(), before, "nothing wrong, nothing counted");
    let image = checked(wrong(), right(), right());
    assert_eq!(landing_of("580.0", &image), CacheImports::Buffers);
    assert_eq!(counts(), (before.0 + 1, before.1));
    for checked in [
        checked(wrong(), wrong(), right()),
        checked(right(), wrong(), right()),
        checked(right(), right(), wrong()),
    ] {
        assert_eq!(landing_of("580.0", &checked), CacheImports::None);
    }
    assert_eq!(counts(), (before.0 + 1, before.1 + 3));
    let said = image.expect("a check").to_string();
    assert!(
        said.contains(
            "a surface's images (in place) wrong (512x512 NV12, plane 1, row 2, word 128"
        ) && said.contains("pictures land in the caches' buffers"),
        "{said}"
    );
}
