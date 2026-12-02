use super::*;

/// A buffer of an encoder's picture, as a model of a driver sees it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Sequence,
    /// A misc parameter buffer of this quality level.
    Quality(u32),
    /// Another misc parameter buffer: the rate control, the HRD or the frame rate.
    Misc,
    Picture,
    PackedHeader,
    Slice,
}

/// A model of a driver's picture calls for an encoder, as iHD 26.3.5's HEVC encoder on its Gen12
/// path makes them (**read** in its source, `media_ddi_encode_hevc.cpp`, `RenderPicture` and
/// `ParseMiscParams`): a quality level is kept as the context's level, then refused unless
/// `takes` holds it; a refusal is the render's answer unless a packed header after it in the
/// same render answers over it; and the picture's end codes at the level last kept.
struct Driver {
    takes: Vec<u32>,
    level: Option<u32>,
    renders: Vec<Vec<Kind>>,
    /// The level each picture's end coded at.
    coded_at: Vec<Option<u32>>,
}

impl Driver {
    fn taking(takes: &[u32]) -> Self {
        Self {
            takes: takes.to_vec(),
            level: None,
            renders: Vec::new(),
            coded_at: Vec::new(),
        }
    }
}

impl PictureCalls<Kind> for Driver {
    fn begin(&mut self) -> Result<(), Error> {
        Ok(())
    }

    fn render(&mut self, group: &[&Kind]) -> Result<(), Error> {
        self.renders.push(group.iter().map(|&&k| k).collect());
        let mut answer = Ok(());
        for kind in group {
            match **kind {
                Kind::Quality(level) => {
                    self.level = Some(level);
                    if !self.takes.contains(&level) {
                        answer = Err(Error::Va {
                            call: "vaRenderPicture",
                            // `VA_STATUS_ERROR_INVALID_BUFFER` (va.h).
                            status: 0x07,
                            message: "invalid VABufferID".to_owned(),
                        });
                    }
                }
                Kind::PackedHeader => answer = Ok(()),
                _ => {}
            }
        }
        answer
    }

    fn end(&mut self) -> Result<(), Error> {
        self.coded_at.push(self.level);
        Ok(())
    }
}

/// An IDR picture's buffers other than its quality level, in the order the encoder renders them.
const PICTURE: [Kind; 6] = [
    Kind::Sequence,
    Kind::Misc,
    Kind::Picture,
    Kind::PackedHeader,
    Kind::PackedHeader,
    Kind::Slice,
];

/// A picture's quality level that the driver refuses, rendered alone, is answered as refused, and
/// the next of the choices is rendered in its place before the picture's other buffers: the
/// picture codes at the nearest level the driver takes, never at the refused one.
#[test]
fn a_refused_quality_level_gives_way_to_the_next_choice_before_the_picture() {
    let mut driver = Driver::taking(&[1, 4, 7]);
    let choices = [Kind::Quality(2), Kind::Quality(1), Kind::Quality(3)];
    let choices: Vec<&Kind> = choices.iter().collect();
    let picture: Vec<&Kind> = PICTURE.iter().collect();
    let taken = render_with(&mut driver, &choices, &[&picture]).expect("rendered");
    assert_eq!(taken, Some(1), "the second choice taken");
    assert_eq!(driver.coded_at, [Some(1)], "coded at the level taken");
    assert_eq!(
        driver.renders,
        [
            vec![Kind::Quality(2)],
            vec![Kind::Quality(1)],
            PICTURE.to_vec()
        ]
    );
}

/// A driver that takes the asked level sees it alone, first, and nothing else changes: the
/// picture codes at it.
#[test]
fn a_quality_level_the_driver_takes_is_the_only_choice_rendered() {
    let mut driver = Driver::taking(&[1, 2, 3, 4, 5, 6, 7]);
    let choices = [Kind::Quality(2), Kind::Quality(1)];
    let choices: Vec<&Kind> = choices.iter().collect();
    let picture: Vec<&Kind> = PICTURE.iter().collect();
    let taken = render_with(&mut driver, &choices, &[&picture]).expect("rendered");
    assert_eq!(taken, Some(0));
    assert_eq!(driver.coded_at, [Some(2)]);
    assert_eq!(driver.renders, [vec![Kind::Quality(2)], PICTURE.to_vec()]);
}

/// Where the driver takes none of the choices, the picture is rendered and ended as any, and the
/// answer says none was taken.
#[test]
fn a_picture_whose_quality_choices_are_all_refused_is_rendered_on() {
    let mut driver = Driver::taking(&[]);
    let choices = [Kind::Quality(2), Kind::Quality(1)];
    let choices: Vec<&Kind> = choices.iter().collect();
    let picture: Vec<&Kind> = PICTURE.iter().collect();
    let taken = render_with(&mut driver, &choices, &[&picture]).expect("rendered");
    assert_eq!(taken, None);
    assert_eq!(driver.renders.len(), 3);
    assert_eq!(driver.coded_at.len(), 1, "ended once");
}

/// The model's own answer when the quality level rides with the picture's other buffers in one
/// render, as the encoder rendered it before: the refusal is answered over by the packed header
/// after it, and the picture codes at the refused level. This is why the level goes alone.
#[test]
fn the_models_refusal_in_one_render_with_a_packed_header_is_answered_over() {
    let mut driver = Driver::taking(&[1, 4, 7]);
    let picture = [
        Kind::Sequence,
        Kind::Misc,
        Kind::Quality(2),
        Kind::Picture,
        Kind::PackedHeader,
        Kind::Slice,
    ];
    let picture: Vec<&Kind> = picture.iter().collect();
    assert!(render_with(&mut driver, &[], &[&picture]).is_ok());
    assert_eq!(driver.coded_at, [Some(2)]);
}
