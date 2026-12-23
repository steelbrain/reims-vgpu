//! rt's precision notes of what the platform makes: where an object's answers can differ from
//! Metal's on this device (rt's `PrecisionNote`), which rt records at the object's make, from its
//! descriptor and its functions alone, and never decides at a draw or a dispatch.
//!
//! **Counted as rt names them.** Each note of an object the platform made is counted under rt's
//! stable code of it, `metal2vulkan-degrade-<note>` (`PrecisionNote::code`, the name
//! metal2vulkan's `docs/API.md` catalogue of degrade notices gives it), in the process's
//! degradation counts ([`crate::answer::count_kind`], which the `reims-vgpu: degradation counts:`
//! line gives, docs/conventions.md): one for each make that carries it. The first of each code in
//! the process writes one line on stderr naming the call and the code ([`note_line`]). rt's code
//! is kept as it is, so a boot's counts line names each note as rt's catalogue does.
//!
//! **Read at each make**, once the make succeeded ([`noted`]): a compute pipeline state
//! (`super::pipeline`) and a render pipeline state (`super::render_pipeline`), each with every
//! note of the modules made with it; a sampler state and a depth-stencil state
//! (`super::state`); a texture, a view among them (`super::texture`), and a tiled texture's
//! levels past the first where rt makes them as each GPU of Metal's makes its own
//! (`Buffer::TILED_LEVELS_NOTE`, `super::buffer`); and a render encoder's pass,
//! at the encoder's make (`super::command`), the one make of the pass descriptor rt runs.
//!
//! **Read again at a compute state's make ahead** ([`noted_since`]). rt lowers a variant of a
//! kernel at its first need, and a variant may carry a note the whole kernel does not, as one run
//! on partial threadgroups does on a device without maximal reconvergence: where the pre-pass's
//! make of a dispatch's pipeline lowered one (`super::pipeline`, `prepare_dispatch`), the notes it
//! brought are counted, each once for the state. Nothing is read at a draw, a dispatch or a blit,
//! so a variant a dispatch lowers itself, with no make ahead of it, has its notes counted at the
//! state's next make ahead that lowers one, or not at all; and rt's notes of commands are not
//! counted: a draw's lines, its depth bias and its visibility counts, a blit's mipmaps and an
//! upload of float depth.
//!
//! The process holds one rt device at a time (`super::RtPlatform`), so a code's first line in the
//! process is its first on the device.

use std::collections::BTreeSet;

use metal2vulkan_runtime as rt;

use crate::core::sync::Mutex;

/// Counts each of `notes`, rt's precision notes of what `sel` made, under its code, and writes the
/// line of the process's first of each code on stderr (the module's docs).
pub fn noted(sel: &'static str, notes: impl IntoIterator<Item = rt::PrecisionNote>) {
    for line in first_lines(sel, notes) {
        super::unbuilt::say(&line);
    }
}

/// [`noted`] of those of `notes`, all rt's precision notes of an object now, that are not in
/// `counted`, the object's notes counted before, which takes them.
pub(super) fn noted_since(
    sel: &'static str,
    counted: &Mutex<Vec<rt::PrecisionNote>>,
    notes: Vec<rt::PrecisionNote>,
) {
    let new = brought(&mut counted.lock(), notes);
    noted(sel, new);
}

/// Those of `notes` not in `counted`, each once, which `counted` then holds ([`noted_since`]).
fn brought(
    counted: &mut Vec<rt::PrecisionNote>,
    notes: Vec<rt::PrecisionNote>,
) -> Vec<rt::PrecisionNote> {
    let held = counted.len();
    for note in notes {
        if !counted.contains(&note) {
            counted.push(note);
        }
    }
    counted.get(held..).unwrap_or_default().to_vec()
}

/// The codes whose first line the process wrote ([`first_lines`]).
static SAID: Mutex<BTreeSet<&'static str>> = Mutex::new(BTreeSet::new());

/// Whether the process wrote the first line of `code` ([`first_lines`]).
#[cfg(test)]
pub(super) fn said(code: &str) -> bool {
    SAID.lock().contains(code)
}

/// [`noted`]'s counts of `notes`, and the lines of the process's first of each of their codes,
/// for it to write.
fn first_lines(sel: &str, notes: impl IntoIterator<Item = rt::PrecisionNote>) -> Vec<String> {
    let mut lines = Vec::new();
    for note in notes {
        let code = note.code();
        crate::answer::count_kind(code);
        if SAID.lock().insert(code) {
            lines.push(note_line(sel, code));
        }
    }
    lines
}

/// The line of the process's first note of `code`, met at `sel`.
fn note_line(sel: &str, code: &str) -> String {
    format!(
        "reims-vgpu: {sel}: metal2vulkan-runtime made it with a precision note ({code}): its \
         answers there can differ from Metal's on this device; the first of its kind, each make \
         that carries it counted\n"
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::answer::counted;

    /// Each note is counted under rt's code of it at each make that carries it, and only the
    /// process's first of each code has a line, naming the call and the code: two makes of the
    /// same two notes, one of them twice, write two lines in all, and the counts run on (notes no
    /// make of the test's process carries: no device is made here).
    #[test]
    fn each_code_has_one_first_line_and_its_count_runs() {
        use rt::PrecisionNote::{DeviceRayIntersection, Fp8Value};
        let (fp8, rays) = (Fp8Value.code(), DeviceRayIntersection.code());
        assert_eq!(fp8, "metal2vulkan-degrade-fp8-value");
        let before = (counted(fp8), counted(rays));
        assert!(!said(fp8) && !said(rays));
        let sel = "newComputePipelineStateWithFunction:error:";
        let first = first_lines(sel, [Fp8Value, DeviceRayIntersection, Fp8Value]);
        assert!(said(fp8) && said(rays));
        assert_eq!(
            first,
            [
                "reims-vgpu: newComputePipelineStateWithFunction:error:: metal2vulkan-runtime \
                 made it with a precision note (metal2vulkan-degrade-fp8-value): its answers \
                 there can differ from Metal's on this device; the first of its kind, each make \
                 that carries it counted\n"
                    .to_owned(),
                note_line(sel, rays),
            ]
        );
        assert_eq!((counted(fp8), counted(rays)), (before.0 + 2, before.1 + 1));
        let again = first_lines("newRenderPipelineStateWithDescriptor:error:", [Fp8Value]);
        assert_eq!(again, Vec::<String>::new());
        assert_eq!(first_lines(sel, None), Vec::<String>::new());
        assert_eq!((counted(fp8), counted(rays)), (before.0 + 3, before.1 + 1));
    }

    /// Of an object's notes read again, only those it did not carry before are counted, each once:
    /// a kernel's variant lowered after its state's make brings its own note alone, and a read
    /// after it, of the same notes, brings none.
    #[test]
    fn a_later_read_of_an_object_s_notes_brings_only_the_new_ones() {
        use rt::PrecisionNote::{DevicePackConversion, DeviceReconvergence};
        let mut counted = vec![DevicePackConversion];
        let now = vec![
            DevicePackConversion,
            DeviceReconvergence,
            DeviceReconvergence,
        ];
        assert_eq!(brought(&mut counted, now.clone()), [DeviceReconvergence]);
        assert!(brought(&mut counted, now).is_empty());
        assert_eq!(counted, [DevicePackConversion, DeviceReconvergence]);
    }
}
