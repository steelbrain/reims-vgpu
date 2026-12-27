//! The guest's live objects by kind, as a snapshot's save tells them apart: those the line of a
//! refused save names ([`Census`]).

use std::collections::BTreeMap;
use std::fmt;

use reims_vgpu_video::paravirt::SessionKind;
use reims_vgpu_vulkan::core::platform::Platform;
use reims_vgpu_vulkan::core::platform::resource::Buffer as _;

use super::ObjHandle;
use super::escape::{HandedTo, KeptAt};
use super::refused::Stage;
use super::tables::Entry;
use super::unkept::Kind;

/// The kind of a video session.
const VIDEO_SESSION: &str = "video session";

/// The rule ([`Census::why`]) of an object over an IOSurface's block whose device cache went, or is
/// not one a load gives again. It passes by itself: over 420 s in which a macOS 15.8.2 guest's
/// windows were resized and apps opened and ended, 5 of 2,099 asks, five a second, were refused,
/// each by this rule alone, and never two in a row (**measured**, on a Radeon 780M host).
pub(super) const OVER_NO_CACHE: &str =
    "over an IOSurface's block with no device cache a load gives again";

/// How many objects of each kind the guest holds. Its `Display` is the kinds and their counts, in
/// the kinds' order: `2 event, 1 texture`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Census {
    kinds: BTreeMap<&'static str, usize>,
    objects: usize,
    whys: BTreeMap<&'static str, usize>,
    held: Option<Held>,
}

/// A no-copy buffer whose address something holds, for a refused save's line.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Held {
    len: u64,
    /// The first slot whose function may have kept its address.
    at: Option<KeptAt>,
}

impl fmt::Display for Held {
    /// Its length, and where a shader may have kept its address.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "one is {:#x} bytes long", self.len)?;
        let Some(at) = &self.at else {
            return Ok(());
        };
        let stage = match at.stage {
            Stage::Vertex => "vertex",
            Stage::Fragment => "fragment",
            Stage::Tile => "tile",
            Stage::Object => "object",
            Stage::Mesh => "mesh",
            Stage::Kernel | Stage::Encoder => "kernel",
        };
        let index = at.index;
        write!(
            f,
            ", and its address may be kept from {stage} buffer slot {index} by "
        )?;
        match at.pipeline {
            0 => f.write_str("a command of an indirect command buffer")?,
            id => write!(f, "pipeline {id:#x}")?,
        }
        if !at.functions.is_empty() {
            write!(f, " (its functions: {})", at.functions.join(", "))?;
        }
        Ok(())
    }
}

impl Census {
    /// Counts `entry`: once by its kind, and once more by each thing about it that a load could
    /// not give back by making it again from its create: a no-copy buffer, whose address is the
    /// platform's, by whether that address escaped ([`super::escape`]) or a kernel, a draw, an
    /// indirect command buffer or the guest was handed it, and a texture of two copies, whose GPU
    /// copy its CPU copy does not hold ([`super::managed`]).
    pub(super) fn add<P: Platform>(&mut self, entry: &Entry<P>) {
        self.objects += 1;
        self.count(kind(entry));
        if let Some(escape) = &entry.escape {
            self.count("no-copy buffer");
            if escape.escaped() {
                self.count("escaped no-copy buffer");
            }
            if escape.handed(HandedTo::Icb) {
                self.count("no-copy buffer an indirect command buffer names");
            }
            if escape.handed(HandedTo::Guest) {
                self.count("no-copy buffer whose address the guest was told");
            }
            match (
                escape.handed(HandedTo::Kernel),
                escape.handed(HandedTo::Draw),
            ) {
                (true, true) => self.count("no-copy buffer a kernel and a draw were bound"),
                (true, false) => self.count("no-copy buffer a kernel alone was bound"),
                (false, true) => self.count("no-copy buffer a draw alone was bound"),
                (false, false) => {}
            }
        }
        if entry.managed.as_ref().is_some_and(|m| m.cpu.is_some()) {
            self.count("texture of two copies");
        }
    }

    /// Counts an open session of VideoToolbox's paravirtual path of `kind`, which no load makes
    /// again: a video session, and by its kind besides.
    pub(crate) fn add_paravirtual(&mut self, kind: SessionKind) {
        self.objects += 1;
        self.count(VIDEO_SESSION);
        self.count(kind.name());
        self.why("a session of VideoToolbox's paravirtual path");
    }

    /// Why no load makes an object it counted again ([`Self::whys`]).
    pub(super) fn why(&mut self, why: &'static str) {
        *self.whys.entry(why).or_default() += 1;
    }

    /// `entry`, one it counted, for its line where it is a no-copy buffer whose address something
    /// holds: the first such one is told of.
    pub(super) fn held<P: Platform>(&mut self, entry: &Entry<P>) {
        let (ObjHandle::Buffer(buffer), Some(escape)) = (&entry.handle, &entry.escape) else {
            return;
        };
        if self.held.is_none() && !escape.unheld() {
            self.held = Some(Held {
                len: buffer.length(),
                at: escape.kept_at().cloned(),
            });
        }
    }

    /// The reasons it was told ([`Self::why`]) and their counts, as its `Display` has the kinds,
    /// then the first buffer it tells of ([`Self::held`]).
    pub(crate) fn whys(&self) -> String {
        let whys = listed(&self.whys);
        match &self.held {
            Some(held) => format!("{whys}; {held}"),
            None => whys,
        }
    }

    /// Counts what `other` counted too.
    pub(super) fn merge(&mut self, other: Census) {
        self.objects += other.objects;
        for (kind, n) in other.kinds {
            *self.kinds.entry(kind).or_default() += n;
        }
        for (why, n) in other.whys {
            *self.whys.entry(why).or_default() += n;
        }
        if self.held.is_none() {
            self.held = other.held;
        }
    }

    /// How many objects it counted.
    pub(crate) fn objects(&self) -> usize {
        self.objects
    }

    /// Whether every object it counted is a video session, which ends with the app's video.
    pub(crate) fn all_video(&self) -> bool {
        self.objects > 0 && self.kinds.get(VIDEO_SESSION) == Some(&self.objects)
    }

    /// What a user can do about a refusal over the objects it counted and `others`, the other
    /// things the guest holds that no load makes again; over neither, a library is still being
    /// sent. `reims-ctl suspend` asks again for a while where it reads "again in a moment" (its
    /// `CAN_PASS`): only what was seen to pass by itself says so.
    pub(crate) fn advice(&self, others: usize) -> &'static str {
        if self.objects == 0 && others == 0 {
            "an app is still loading its graphics: suspend the VM again in a moment"
        } else if self.all_video() && others == 0 {
            "an app is recording or playing a video that a suspend can't save: end it or quit \
             the app, and suspend the VM again, or shut it down instead"
        } else if others == 0 && self.whys.keys().all(|&why| why == OVER_NO_CACHE) {
            "an app is changing its graphics: suspend the VM again in a moment, or quit some of \
             your apps first"
        } else {
            "an app uses graphics memory that a suspend can't save: quit some of your apps and \
             suspend the VM again, or shut it down instead"
        }
    }

    fn count(&mut self, kind: &'static str) {
        *self.kinds.entry(kind).or_default() += 1;
    }
}

impl fmt::Display for Census {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&listed(&self.kinds))
    }
}

/// `counts` in one line, in its keys' order: `2 event, 1 texture`.
fn listed(counts: &BTreeMap<&'static str, usize>) -> String {
    let each: Vec<String> = counts.iter().map(|(of, n)| format!("{n} {of}")).collect();
    each.join(", ")
}

/// The kind of `entry`: its object's, and a buffer's or heap's by what it lies over, where the
/// decoder counts its make ([`Entry::made_as`]).
pub(super) fn kind<P: Platform>(entry: &Entry<P>) -> &'static str {
    match &entry.handle {
        ObjHandle::Event(_) => "event",
        ObjHandle::Fence(_) => "fence",
        ObjHandle::SharedEvent(_) => "shared event",
        ObjHandle::CommandQueue(_) => "command queue",
        ObjHandle::Library(_) => "library",
        ObjHandle::Sampler(_) => "sampler",
        ObjHandle::DepthStencil(_) => "depth-stencil state",
        ObjHandle::Buffer(_) => match entry.made_as() {
            Some(Kind::Import) => "buffer over an import",
            Some(Kind::Pages) => "buffer over pages",
            Some(Kind::Region) => "buffer over the region",
            Some(Kind::Private) => "Private buffer",
            Some(Kind::Managed) => "Managed buffer of two copies",
            Some(Kind::ManagedUnified) => "Managed buffer",
            Some(Kind::PagesView | Kind::Scanout) => "buffer over a surface",
            Some(Kind::Pool | Kind::Heap | Kind::Buffer) | None => "buffer",
        },
        ObjHandle::Late(_) => "buffer over pages, not made yet",
        ObjHandle::Heap(_) => match entry.made_as() {
            Some(Kind::Pool) => "heap over the pool",
            Some(Kind::Region) => "heap over the region",
            Some(Kind::Private) => "Private heap",
            _ => "heap",
        },
        ObjHandle::Texture(_) => "texture",
        ObjHandle::RenderPipeline(_) => "render pipeline",
        ObjHandle::ComputePipeline(_) => "compute pipeline",
        ObjHandle::Icb(_) => "indirect command buffer",
        ObjHandle::VideoSession(_) => VIDEO_SESSION,
        ObjHandle::RateMap(_) => "rate map",
        ObjHandle::FunctionHandle(_) => "function handle",
        ObjHandle::FunctionTable(_) => "function table",
        ObjHandle::DynamicLibrary(_) => "dynamic library",
        ObjHandle::Refused(_) => "refused object",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Video sessions alone are told apart from what else a save refuses, on which quitting the
    /// video alone would not help
    #[test]
    fn only_video_sessions_are_all_video() {
        let of = |kinds: &[&'static str]| {
            let mut census = Census::default();
            for kind in kinds {
                census.objects += 1;
                census.count(kind);
            }
            census
        };
        assert!(!of(&[]).all_video());
        assert!(of(&[VIDEO_SESSION, VIDEO_SESSION]).all_video());
        assert!(!of(&[VIDEO_SESSION, "event"]).all_video());
        let mut paravirtual = of(&[VIDEO_SESSION]);
        paravirtual.add_paravirtual(SessionKind::Encoder);
        assert!(paravirtual.all_video());
        assert_eq!(
            paravirtual.to_string(),
            "1 VideoToolbox encoder, 2 video session"
        );
    }

    /// A user is told to suspend again in a moment, which `reims-ctl` does itself, over a library
    /// being sent and over objects of the one rule seen to pass, with nothing else held beside them
    #[test]
    fn only_what_passes_by_itself_is_asked_again() {
        let over = |kind: &'static str, whys: &[&'static str]| {
            let mut census = Census::default();
            for why in whys {
                census.objects += 1;
                census.count(kind);
                census.why(why);
            }
            census
        };
        let passes = |census: &Census, others| census.advice(others).contains("again in a moment");
        assert!(passes(&over("buffer", &[]), 0));
        assert!(!passes(&over("buffer", &[]), 1));
        let cacheless = over("buffer", &[OVER_NO_CACHE, OVER_NO_CACHE]);
        assert!(passes(&cacheless, 0));
        assert!(!passes(&cacheless, 1));
        let mixed = over(
            "buffer",
            &[OVER_NO_CACHE, "in memory of the platform's own"],
        );
        assert!(!passes(&mixed, 0));
        let video = over(VIDEO_SESSION, &["in memory of the platform's own"]);
        assert!(!passes(&video, 0));
        assert!(video.advice(0).contains("playing a video"));
    }
}
