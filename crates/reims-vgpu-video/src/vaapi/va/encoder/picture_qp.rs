//! Whether the driver codes an HEVC P picture at the QP its slice gives, learned by a check of
//! ours on the driver itself ([`learn`]), and what a picture is rendered with where it does not
//! ([`ahead`]).
//!
//! A picture at a constant QP gives it in its slice (`slice_qp_delta` over the picture's
//! `pic_init_qp`). radeonsi's encoder on UVD, which codes HEVC on the Radeons from Polaris to
//! Vega, codes each picture at the last I picture's: Mesa's VA-API front end keeps an I, a P and
//! a B picture's QP apart (**read** in Mesa 26.3.2, `src/gallium/frontends/va/picture_hevc_enc.c`,
//! `vlVaHandleVAEncSliceParameterBufferTypeHEVC`), and that encoder reads the I picture's alone,
//! whatever the picture is (`src/gallium/drivers/radeonsi/mm/radeon_uvd_enc.c`,
//! `radeon_uvd_enc_get_param` and `radeon_uvd_enc_begin_frame`; docs/video/bugs.md, U44). A P
//! picture coded again at a higher QP then takes as many bytes as before, so a stream whose rate
//! is held by its pictures' QPs, as each HEVC stream of a guest's is, keeps to no rate between two
//! key frames.
//!
//! On such a driver a P picture's parameters are rendered twice: first as an I picture's, with
//! the same QP, then as its own. The front end starts a picture's slices again at each picture
//! parameter buffer, so the first pair leaves the QP alone behind, and the picture is coded as a P
//! picture, at its own QP.
//!
//! **The check** codes a key frame, then one P picture at two QPs far apart, the second in place of
//! the first. Coded at the QPs given, the higher takes less than half the lower's bytes; at the key
//! frame's, both take as many. It runs once for a display, which a VM keeps to its end, as its
//! first HEVC encoder is made, where no earlier start's answer is kept
//! ([`super::super::kept_answers`]), and goes by what the driver codes, not by its name. A driver that
//! obeys neither way is rendered to as VA-API says, with a warning.
//!
//! **A wrong answer costs nothing.** The second way is taken only once the driver coded the check's
//! P picture that way, and at its QPs. A driver that fails such a picture, as iHD does (**measured**
//! on an Iris Xe, iHD 26.3.5), fails the check instead, and is rendered to as VA-API says. On one
//! that takes it and obeys a picture's own QP too, the last pair is the one coded: in Mesa's front
//! end the picture type, the slices, the references and the QP of a P picture are then those of its
//! own parameters, as if the first pair had not been there (**read**, as above), and an I picture
//! is rendered once and gives its own. `a_p_pictures_bytes_follow_its_own_qp_on_the_driver` holds
//! each driver it runs on to that.
//!
//! A change of the check, or of what follows from its answer, raises
//! [`super::trial::HEVC_TRIAL`], as an HEVC encoder's trial codes at the QPs it leads to, and the
//! number of the kept answers' file.

use super::super::display::{Display, Error};
use super::super::ffi::encode::{
    VAEncPictureParameterBufferHEVC, VAEncSliceParameterBufferHEVC, hevc_pic_fields::CODING_TYPE,
};
use super::super::kept_answers::Answer;
use super::VideoEncoder;
use crate::codec::encode::{
    EncoderSettings, InputFormat, InputFrame, Plane, Profile, RateControl, hevc,
};

/// Whose QP the driver codes an HEVC picture at that is predicted from others.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PictureQp {
    /// Its own slice's, as VA-API says.
    Own,
    /// The last I picture's: a picture is rendered as one first ([`ahead`]).
    LastIntra,
}

impl Answer for PictureQp {
    const CHECK: &'static str = "hevc-picture-qp";
    const ANSWERS: &'static [(&'static str, Self)] =
        &[("own", Self::Own), ("last-intra", Self::LastIntra)];
}

/// The check's pictures: their size, and the QPs of the key frame and of the P picture's two
/// tries.
const SIZE: (u32, u32) = (320, 256);
const KEY_QP: u8 = 30;
const TRIED_QPS: [u8; 2] = [22, 44];

/// The parameters to render ahead of the P or B picture that `pic` and `slice` describe, on a
/// driver that takes `picture_qp`: the same picture's as an I picture (module docs).
pub(super) fn ahead(
    picture_qp: PictureQp,
    pic: &VAEncPictureParameterBufferHEVC,
    slice: &VAEncSliceParameterBufferHEVC,
) -> Option<(
    VAEncPictureParameterBufferHEVC,
    VAEncSliceParameterBufferHEVC,
)> {
    if picture_qp == PictureQp::Own || slice.slice_type == hevc::SliceType::I.raw() {
        return None;
    }
    let (mut pic, mut slice) = (*pic, *slice);
    // coding_type: 1 I (va_enc_hevc.h).
    pic.pic_fields = (pic.pic_fields & !CODING_TYPE.put(u32::MAX)) | CODING_TYPE.put(1);
    slice.slice_type = hevc::SliceType::I.raw();
    Some((pic, slice))
}

/// Whose QP `display`'s driver codes `profile`'s P pictures at (module docs), kept for the display
/// once the check ran to its end.
pub(in super::super) fn learn(display: &Display, profile: Profile) -> PictureQp {
    (display.picture_qp())
        .or_check(|| display.kept_or(|| checked(display, profile)))
        .unwrap_or(PictureQp::Own)
}

/// The check on `display`'s driver, run now and logged; `None` where it did not run to its end.
fn checked(display: &Display, profile: Profile) -> Option<PictureQp> {
    // A 4:2:2 encoder takes no upload.
    let profile = if profile.input_format() == InputFormat::P210 {
        Profile::HevcMain
    } else {
        profile
    };
    let clock = display.runtime();
    let from = clock.now();
    let answer = check(|picture_qp| tries(display, profile, picture_qp));
    let took = clock.elapsed_since(from).as_secs_f64() * 1e3;
    let node = display.path();
    match answer {
        Ok(Some(picture_qp)) => {
            let whose = match picture_qp {
                PictureQp::Own => "at its own QP",
                PictureQp::LastIntra => {
                    "at the last key frame's QP, and at its own where that is sent as a key \
                     frame's first"
                }
            };
            log::info!(
                "VA-API at {node}: the driver codes an HEVC P picture {whose}, as checked in \
                 {took:.1} ms"
            );
            Some(picture_qp)
        }
        Ok(None) => {
            log::warn!(
                "VA-API at {node}: the driver codes an HEVC P picture at no QP it is given, as \
                 checked in {took:.1} ms: an HEVC recording may miss its bitrate"
            );
            Some(PictureQp::Own)
        }
        // Not kept: the next encoder made checks again.
        Err(why) => {
            log::info!(
                "VA-API at {node}: the check of an HEVC P picture's QP did not run to its end: {why}"
            );
            None
        }
    }
}

/// The first way of rendering a P picture at which `tries`, its bytes at each of [`TRIED_QPS`],
/// follow the QPs; none where neither does.
fn check(
    mut tries: impl FnMut(PictureQp) -> Result<[usize; 2], Error>,
) -> Result<Option<PictureQp>, Error> {
    for picture_qp in [PictureQp::Own, PictureQp::LastIntra] {
        let [low, high] = tries(picture_qp)?;
        if high.saturating_mul(2) < low {
            return Ok(Some(picture_qp));
        }
    }
    Ok(None)
}

/// The bytes a P picture after a key frame takes at each of [`TRIED_QPS`], the second coded in
/// place of the first, on an encoder of its own that renders as `picture_qp` says.
fn tries(display: &Display, profile: Profile, picture_qp: PictureQp) -> Result<[usize; 2], Error> {
    let mut settings = EncoderSettings::new(profile, SIZE.0, SIZE.1);
    settings.rate_control = constant(KEY_QP);
    settings.key_frame_interval = None;
    settings.allow_frame_reordering = false;
    settings.max_frame_delay = Some(0);
    let format = settings.input_format();
    let mut encoder = VideoEncoder::made(display, settings, picture_qp)?;
    code(&mut encoder, format, SIZE, 0, false)?;
    let [low, high] = TRIED_QPS;
    encoder.set_rate_control(constant(low))?;
    let low = code(&mut encoder, format, SIZE, 1, false)?.len();
    encoder.set_rate_control(constant(high))?;
    let high = code(&mut encoder, format, SIZE, 1, true)?.len();
    Ok([low, high])
}

fn constant(qp: u8) -> RateControl {
    RateControl::ConstantQp {
        intra: qp,
        predicted: qp,
        bidirectional: qp,
    }
}

/// The sample `encoder` codes of picture `place` of ours, in place of the last where `again`.
fn code(
    encoder: &mut VideoEncoder,
    format: InputFormat,
    size: (u32, u32),
    place: u32,
    again: bool,
) -> Result<Vec<u8>, Error> {
    let [luma, chroma] = image(place, size, format);
    let bytes_per_row = to(size.0) * format.bytes_per_sample();
    let plane = |data| Plane {
        data,
        bytes_per_row,
    };
    let frame = InputFrame {
        planes: [plane(&luma), plane(&chroma)],
        pts: 3000 * i64::from(place),
        duration: 3000,
        force_key_frame: false,
        id: u64::from(place),
    };
    let coded = if again {
        encoder.encode_in_place(&frame)?
    } else {
        encoder.encode(&frame)?
    };
    let mut bytes = Vec::new();
    for sample in coded {
        let sample = sample.map_err(|failed| {
            (failed.error)
                .unwrap_or_else(|| Error::Unsupported("the picture was let go".to_owned()))
        })?;
        bytes.extend_from_slice(&sample.data);
    }
    Ok(bytes)
}

/// Picture `n` of ours, its luma and its interleaved chroma: a texture as fine as a sample, so
/// that its bytes follow its QP, over a slope, both of which move from one picture to the next too
/// far to be predicted.
fn image(n: u32, (width, height): (u32, u32), format: InputFormat) -> [Vec<u8>; 2] {
    let deep = format.bytes_per_sample() == 2;
    let plane = |rows: u32, value: &dyn Fn(u32, u32) -> u32| {
        let mut bytes = Vec::with_capacity(to(width) * to(rows) * format.bytes_per_sample());
        for y in 0..rows {
            for x in 0..width {
                let value = u8::try_from(value(x, y)).unwrap_or(u8::MAX);
                if deep {
                    // The low byte's two bits of a 10-bit sample.
                    bytes.push(value & 0xc0);
                }
                bytes.push(value);
            }
        }
        bytes
    };
    let luma = plane(height, &|x, y| {
        let fine = ((x + 5 * n) ^ (y + 3 * n)) % 32 * 3;
        32 + fine + ((x + y) / 8 + 29 * n) % 100
    });
    let chroma = plane(format.chroma_rows(height), &|x, y| {
        64 + (x / 2 + y + 23 * n) % 128
    });
    [luma, chroma]
}

/// `n` as a length.
fn to(n: u32) -> usize {
    usize::try_from(n).unwrap_or(usize::MAX)
}

#[cfg(test)]
mod tests {
    use super::super::params::Plain as _;
    use super::*;

    /// A driver as radeonsi's front end and encoder on UVD are (module docs), or, where `obeys`,
    /// one that codes each picture at its own QP.
    #[derive(Default)]
    struct Fake {
        obeys: bool,
        /// Whether it codes every picture at one QP, whatever it is given.
        deaf: bool,
        intra_qp: i32,
        coding_type: u32,
        init_qp: i32,
        qp: i32,
        slices: usize,
    }

    impl Fake {
        /// Takes a picture parameter buffer and its slice's.
        fn render(
            &mut self,
            pic: &VAEncPictureParameterBufferHEVC,
            slice: &VAEncSliceParameterBufferHEVC,
        ) {
            self.coding_type = pic.pic_fields >> 1 & 7;
            self.init_qp = i32::from(pic.pic_init_qp);
            // The front end starts the slices again at each picture parameter buffer.
            self.slices = 1;
            self.qp = self.init_qp + i32::from(slice.slice_qp_delta);
            if self.coding_type == 1 {
                self.intra_qp = self.qp;
            }
        }

        /// The bytes of the picture rendered, halved for every 6 of its QP, as a real one's are
        /// about.
        fn end(&self) -> usize {
            assert_eq!(self.slices, 1, "the slices of the picture");
            let qp = match (self.deaf, self.obeys) {
                (true, _) => 30,
                (false, true) => self.qp,
                (false, false) => self.intra_qp,
            };
            1 << (20 - qp / 6)
        }

        /// Codes a picture at `qp`, rendered as the accelerator renders it.
        fn code(&mut self, picture_qp: PictureQp, slice_type: hevc::SliceType, qp: i8) -> usize {
            let mut pic = VAEncPictureParameterBufferHEVC::zeroed();
            let mut slice = VAEncSliceParameterBufferHEVC::zeroed();
            let coding_type = match slice_type {
                hevc::SliceType::I => 1,
                hevc::SliceType::P => 2,
                hevc::SliceType::B => 3,
            };
            pic.pic_init_qp = 26;
            pic.pic_fields = CODING_TYPE.put(coding_type);
            slice.slice_type = slice_type.raw();
            slice.slice_qp_delta = qp - 26;
            if let Some((pic, slice)) = ahead(picture_qp, &pic, &slice) {
                self.render(&pic, &slice);
            }
            self.render(&pic, &slice);
            assert_eq!(self.coding_type, coding_type, "coded as another type");
            self.end()
        }

        fn checked(&mut self) -> Option<PictureQp> {
            check(|picture_qp| {
                self.code(picture_qp, hevc::SliceType::I, 30);
                Ok(TRIED_QPS.map(|qp| {
                    let qp = i8::try_from(qp).unwrap();
                    self.code(picture_qp, hevc::SliceType::P, qp)
                }))
            })
            .unwrap()
        }
    }

    /// On a driver that codes a P picture at the last key frame's QP, the check finds that out,
    /// and each P picture is then coded at its own: a high QP makes a small picture, after a key
    /// frame at a low one, and a low one a large picture again.
    #[test]
    fn a_p_picture_is_coded_at_its_own_qp_where_the_driver_takes_the_last_key_frames() {
        let mut driver = Fake::default();
        let picture_qp = driver.checked().unwrap();
        assert_eq!(picture_qp, PictureQp::LastIntra);
        let key = driver.code(picture_qp, hevc::SliceType::I, 20);
        let small = driver.code(picture_qp, hevc::SliceType::P, 44);
        let large = driver.code(picture_qp, hevc::SliceType::P, 20);
        assert_eq!(key, large);
        assert!(small * 8 < large, "{small} bytes at QP 44, {large} at 20");
    }

    /// A driver that codes each picture at its own QP is rendered each picture once, and so is one
    /// that goes by none.
    #[test]
    fn a_driver_that_obeys_a_pictures_qp_is_sent_it_once() {
        let mut obeys = Fake {
            obeys: true,
            ..Fake::default()
        };
        assert_eq!(obeys.checked(), Some(PictureQp::Own));
        let mut deaf = Fake {
            deaf: true,
            ..Fake::default()
        };
        assert_eq!(deaf.checked(), None);
        let (pic, mut slice) = (
            VAEncPictureParameterBufferHEVC::zeroed(),
            VAEncSliceParameterBufferHEVC::zeroed(),
        );
        slice.slice_type = hevc::SliceType::P.raw();
        assert!(ahead(PictureQp::Own, &pic, &slice).is_none());
        slice.slice_type = hevc::SliceType::I.raw();
        assert!(ahead(PictureQp::LastIntra, &pic, &slice).is_none());
    }

    /// On a driver that fails a P picture rendered as an I picture first, a check whose first
    /// sizes were wrong does not have it rendered so.
    #[test]
    fn a_driver_that_fails_two_sets_of_parameters_is_never_sent_them() {
        let answer = check(|picture_qp| match picture_qp {
            PictureQp::Own => Ok([1000, 1000]),
            PictureQp::LastIntra => Err(Error::Unsupported("two pictures".to_owned())),
        });
        assert!(!matches!(answer, Ok(Some(PictureQp::LastIntra))));
    }

    /// A check that cannot run says so, and decides nothing.
    #[test]
    fn a_check_that_fails_decides_nothing() {
        assert!(check(|_| Err(Error::Unsupported("no encoder".to_owned()))).is_err());
    }

    /// On the driver, in H.264 and in HEVC, P pictures of 1920x1080 take bytes by their own QPs,
    /// whatever the key frame's: one at QP 40 less than half of one at 20 just before it, after a
    /// key frame at 20 and after one at 40, and so does a picture coded again in its place. The
    /// HEVC stream decodes back, each picture like its image. On a driver that obeys a picture's
    /// QP, the same holds where each picture is rendered as an I picture first, as a check that
    /// judged it wrongly would have it, or the driver fails the check's pictures so rendered
    /// (module docs). Prints what the check takes.
    #[cfg(unix)]
    #[test]
    #[ignore = "needs a VA-API GPU: run on the VA-API host"]
    fn a_p_pictures_bytes_follow_its_own_qp_on_the_driver() {
        use super::super::encoder_support;
        use crate::vaapi::va::gated::GatedRuntime;

        let node = crate::vaapi::tested_node::render_node();
        let open = || Display::open(&node, std::sync::Arc::new(GatedRuntime)).unwrap();
        let display = open();
        eprintln!("{node}: {}", display.vendor());
        let listed = encoder_support(&display);
        let lists = |profile| listed.iter().any(|s| s.profile == profile);
        if lists(Profile::H264High) {
            for key in [20, 40] {
                follows(&display, Profile::H264High, key, PictureQp::Own);
            }
        }
        if !lists(Profile::HevcMain) {
            eprintln!("{node}: HEVC not run: the driver does not encode it");
            return;
        }
        // The first is a process's first HEVC encoder, as a guest's is.
        for display in [open(), open(), open()] {
            let clock = display.runtime();
            let from = clock.now();
            let learned = learn(&display, Profile::HevcMain);
            let took = clock.elapsed_since(from).as_secs_f64() * 1e3;
            eprintln!("{node}: {learned:?}, checked in {took:.1} ms");
            assert_eq!(
                display.picture_qp().or_check(|| None),
                Some(learned),
                "kept"
            );
        }
        let mut ways = vec![learn(&display, Profile::HevcMain)];
        if ways == [PictureQp::Own] {
            match tries(&display, Profile::HevcMain, PictureQp::LastIntra) {
                Ok(_) => ways.push(PictureQp::LastIntra),
                Err(why) => eprintln!("{node}: no P picture rendered as an I picture first: {why}"),
            }
        }
        for picture_qp in ways {
            for key in [20, 40] {
                follows(&display, Profile::HevcMain, key, picture_qp);
            }
        }
    }

    /// Codes the stream of the test above after a key frame at `key`, and holds its sizes, and in
    /// HEVC its pictures, to what they are due.
    #[cfg(unix)]
    fn follows(display: &Display, profile: Profile, key: u8, picture_qp: PictureQp) {
        let size = (1920, 1080);
        let mut settings = EncoderSettings::new(profile, size.0, size.1);
        settings.rate_control = constant(key);
        settings.key_frame_interval = None;
        settings.allow_frame_reordering = false;
        settings.max_frame_delay = Some(0);
        let format = settings.input_format();
        let mut encoder = VideoEncoder::made(display, settings, picture_qp).unwrap();
        let mut samples = vec![code(&mut encoder, format, size, 0, false).unwrap()];
        let pictures = [
            (20, 1, false),
            (40, 2, false),
            (20, 3, false),
            (40, 4, false),
            (20, 5, false),
            (40, 5, true),
        ];
        let sizes = pictures.map(|(qp, place, again)| {
            encoder.set_rate_control(constant(qp)).unwrap();
            let bytes = code(&mut encoder, format, size, place, again).unwrap();
            let len = bytes.len();
            if again {
                samples.pop();
            }
            samples.push(bytes);
            len
        });
        let what = format!("{profile:?}, {picture_qp:?}, a key frame at {key}");
        eprintln!("{what}: {sizes:?} bytes at 20 and 40 in turn");
        for pair in sizes.chunks(2) {
            assert!(pair[1] * 2 < pair[0], "{what}: {sizes:?}");
        }
        if profile == Profile::HevcMain {
            decodes_back(display, &encoder.configuration(), &samples, size, format);
        }
    }

    /// Holds each picture of the HEVC stream `samples` to the image it was made of.
    #[cfg(unix)]
    fn decodes_back(
        display: &Display,
        record: &std::sync::Arc<[u8]>,
        samples: &[Vec<u8>],
        size: (u32, u32),
        format: InputFormat,
    ) {
        use super::super::super::PlaneRows;
        use super::super::super::hevc::HevcDecoder;

        let mut decoder = HevcDecoder::new(display, record).unwrap();
        let mut frames = Vec::new();
        for (id, sample) in (0..).zip(samples) {
            frames.extend(decoder.decode(sample, id).unwrap());
        }
        frames.extend(decoder.flush().unwrap());
        assert_eq!(frames.len(), samples.len());
        let (width, height) = (to(size.0), to(size.1));
        for frame in frames {
            let [want, _] = image(u32::try_from(frame.id()).unwrap(), size, format);
            let (mut luma, mut chroma) = (vec![0; width * height], vec![0; width * height / 2]);
            let rows = |bytes, rows| PlaneRows {
                bytes,
                bytes_per_row: width,
                rows,
                row_bytes: width,
            };
            let read = frame.read_back().unwrap();
            (read.copy_into(rows(&mut luma, height), rows(&mut chroma, height / 2))).unwrap();
            let sum: u64 = (luma.iter().zip(&want))
                .map(|(&a, &b)| u64::from(a.abs_diff(b)).pow(2))
                .sum();
            let mean = sum / u64::try_from(want.len()).unwrap();
            // 24 dB; one image is 13 from another.
            assert!(mean < 259, "picture {}: {mean}", frame.id());
        }
    }
}
