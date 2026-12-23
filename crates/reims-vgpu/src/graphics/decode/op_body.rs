//! What the render, compute and blit decoders ([`super::render`], [`super::compute`],
//! [`super::blit`]) read an op's body with: its fixed head ([`body`]), the records that follow it
//! where they lie ([`body_and_tail`]), and the lists they hand an encoder ([`Listed`]), of
//! bindings ([`bind_each`]) and of resources ([`resolve_resources`]) among them. A body too short
//! for what its op reads faults the exec, the fault naming the encoder's kind by the op's group.

use std::marker::PhantomData;

use reims_vgpu_graphics::ops::{
    RGFX_OP_GROUP_BLIT, RGFX_OP_GROUP_COMPUTE, RGFX_OP_GROUP_RENDER, RGFX_RESOURCE_KIND_BUFFER,
    RGFX_RESOURCE_KIND_ICB, RGFX_RESOURCE_KIND_NONE, RGFX_RESOURCE_KIND_TEXTURE, RgfxOpBindRange,
    op_group,
};
use reims_vgpu_vulkan::core::platform::Platform;
use reims_vgpu_vulkan::core::platform::blit::ResourceRef;
use reims_vgpu_vulkan::core::platform::types::NsRange;
use reims_vgpu_vulkan::core::raise::{Raise, RaiseResult};
use zerocopy::{FromBytes, Immutable};

use super::refused::{self, Bound, Marks, Slot, Stage};
use super::{GraphicsDecoder, op_fault};

/// Reads op body `T` from the start of `payload`, or an exec fault when it is too short.
#[inline]
pub(super) fn body<T: FromBytes>(tag: u16, payload: &[u8]) -> RaiseResult<T> {
    match T::read_from_prefix(payload) {
        Ok((t, _)) => Ok(t),
        Err(_) => Err(short_body(tag)),
    }
}

/// The exec fault of op `tag`, whose body is too short: out of line, as no well-formed op meets
/// it.
#[cold]
#[inline(never)]
fn short_body(tag: u16) -> Raise {
    op_fault(format_args!(
        "{} op {tag:#06x}: body too short",
        encoder_of(tag)
    ))
}

/// An op's head that an array of records follows: which records, and how many. Each decoder lists
/// its own ([`tailed`]), for its walk and for its `names`.
pub(super) trait Tailed: FromBytes {
    /// The records.
    type Entry: FromBytes + Immutable;

    /// How many records follow the head.
    fn count(&self) -> u64;
}

/// Heads that an array follows ([`Tailed`]), a line each: the head, its records and the head's
/// field that counts them.
macro_rules! tailed {
    ($($head:ident: [$entry:ident; $count:ident],)*) => {
        $(impl $crate::graphics::decode::op_body::Tailed for $head {
            type Entry = $entry;

            #[inline]
            fn count(&self) -> u64 {
                self.$count
            }
        })*
    };
}
pub(super) use tailed;

/// Op body `H` from the start of `payload` and the records that follow it, read in place, or an
/// exec fault when the body is too short for either.
#[inline]
pub(super) fn body_and_tail<H: Tailed>(
    tag: u16,
    payload: &[u8],
) -> RaiseResult<(H, Tail<'_, H::Entry>)> {
    let head: H = body(tag, payload)?;
    match records(payload, size_of::<H>(), head.count()) {
        Some(tail) => Ok((head, tail)),
        None => Err(short_tail(tag, head.count())),
    }
}

/// The range of op `tag`, a bind of a run of slots ([`RgfxOpBindRange`]), and the records of `E`
/// that follow it, one a slot, or an exec fault when the body is too short for them.
#[inline]
pub(super) fn bound_run<E: FromBytes + Immutable>(
    tag: u16,
    payload: &[u8],
) -> RaiseResult<(NsRange, Tail<'_, E>)> {
    let m: RgfxOpBindRange = body(tag, payload)?;
    match records(payload, size_of::<RgfxOpBindRange>(), m.length) {
        Some(tail) => Ok((NsRange::new(m.location, m.length), tail)),
        None => Err(short_tail(tag, m.length)),
    }
}

/// The exec fault of op `tag`, whose body is too short for its `count` records, out of line as
/// [`short_body`]'s.
#[cold]
#[inline(never)]
fn short_tail(tag: u16, count: u64) -> Raise {
    op_fault(format_args!(
        "{} op {tag:#06x}: body too short for its {count} records",
        encoder_of(tag)
    ))
}

/// The kind of encoder op `tag` is of, as a fault names it.
fn encoder_of(tag: u16) -> &'static str {
    match op_group(tag) {
        RGFX_OP_GROUP_RENDER => "render",
        RGFX_OP_GROUP_COMPUTE => "compute",
        RGFX_OP_GROUP_BLIT => "blit",
        _ => "unknown",
    }
}

/// The `count` records of `E` that follow a head of `head_len` bytes in `payload`, `None` where the
/// body is too short for them.
#[inline]
fn records<E: FromBytes + Immutable>(
    payload: &[u8],
    head_len: usize,
    count: u64,
) -> Option<Tail<'_, E>> {
    let count = usize::try_from(count).ok()?;
    let span = count.checked_mul(size_of::<E>())?;
    let end = head_len.checked_add(span)?;
    let bytes = payload.get(head_len..end)?;
    Some(Tail {
        bytes,
        count,
        record: PhantomData,
    })
}

/// Op body `T`, as [`body`] reads it, for a walk of the objects an op names
/// ([`super::render::names`], [`super::compute::names`]): `None` where `payload` is too short.
pub(super) fn head<T: FromBytes>(payload: &[u8]) -> Option<T> {
    T::read_from_prefix(payload).ok().map(|(t, _)| t)
}

/// The records after head `H`, for such a walk: `None` where the body is too short for either.
pub(super) fn run<H: Tailed>(payload: &[u8]) -> Option<Tail<'_, H::Entry>> {
    records(payload, size_of::<H>(), head::<H>(payload)?.count())
}

/// The records of `E` after the range of a bind of a run of slots ([`bound_run`]), for such a walk:
/// `None` where the body is too short for them.
pub(super) fn bound<E: FromBytes + Immutable>(payload: &[u8]) -> Option<Tail<'_, E>> {
    let range = head::<RgfxOpBindRange>(payload)?;
    records(payload, size_of::<RgfxOpBindRange>(), range.length)
}

/// Each of `ids` but nil to `found`, the walk's: whether it wants more.
pub(super) fn each(
    found: &mut impl FnMut(u64) -> bool,
    ids: impl IntoIterator<Item = u64>,
) -> bool {
    ids.into_iter().filter(|&id| id != 0).all(found)
}

/// An op's records of `E`, in its body ([`body_and_tail`]): read where they lie, each as it is
/// asked for.
pub(super) struct Tail<'p, E> {
    bytes: &'p [u8],
    count: usize,
    record: PhantomData<E>,
}

impl<'p, E: FromBytes + Immutable> Tail<'p, E> {
    /// How many records it holds.
    #[inline]
    pub(super) fn len(&self) -> usize {
        self.count
    }

    /// Each record, in order. Each lies whole in the body ([`records`] checked their span), so
    /// each reads.
    #[inline]
    pub(super) fn iter(&self) -> impl Iterator<Item = E> + 'p {
        (self.bytes.chunks_exact(size_of::<E>())).filter_map(|r| E::read_from_bytes(r).ok())
    }
}

/// The most entries of an op's list that [`Listed`] holds on the stack: the bundle sends most
/// binds of one slot (`setBuffer:`, `setSamplerState:`) as a list of one, a `setBuffers:` or a
/// `setSamplerStates:` of its range.
pub(super) const ON_STACK: usize = 16;

/// A list an op hands the encoder, of the length its range or count names: on the stack while it
/// holds at most [`ON_STACK`] entries, so a bind of a few slots allocates nothing, else in a
/// `Vec`. The encoder reads the slice alone, so where it lies changes nothing it does.
pub(super) enum Listed<T> {
    Stack { items: [T; ON_STACK], len: usize },
    Heap(Vec<T>),
}

impl<T: Copy + Default> Listed<T> {
    /// An empty list, for `count` entries.
    #[inline]
    pub(super) fn new(count: usize) -> Listed<T> {
        if count <= ON_STACK {
            Listed::Stack {
                items: [T::default(); ON_STACK],
                len: 0,
            }
        } else {
            Listed::Heap(Vec::with_capacity(count))
        }
    }

    /// The `count` entries `entries` gives.
    pub(super) fn of(count: usize, entries: impl Iterator<Item = T>) -> Listed<T> {
        let mut list = Listed::new(count);
        for entry in entries {
            list.push(entry);
        }
        list
    }

    /// `entry`, after the others.
    #[inline]
    pub(super) fn push(&mut self, entry: T) {
        match self {
            Listed::Stack { items, len } if *len < ON_STACK => {
                items[*len] = entry;
                *len += 1;
            }
            Listed::Stack { items, len } => {
                let mut all = items[..*len].to_vec();
                all.push(entry);
                *self = Listed::Heap(all);
            }
            Listed::Heap(all) => all.push(entry),
        }
    }

    /// Its entries, in order.
    #[inline]
    pub(super) fn as_slice(&self) -> &[T] {
        match self {
            Listed::Stack { items, len } => &items[..*len],
            Listed::Heap(all) => all,
        }
    }
}

/// The bindings of `bound` that `recs` names for `stage`'s slots from `first` on, pushed onto
/// `named` as `resolve` finds each, from its slot's index and its record: an object whose create
/// the host refused is nil, and marks its slot in `marks` ([`refused`]). The caller's list is
/// filled where it lies, so no `?` copies it: a [`Listed`] handed back in a `RaiseResult` is
/// copied whole (16 entries and its length) through the `?` at each bind, measured for the
/// compute binds at 0.4% of the dispatch cost test's decoder thread (780M) and 0.8% of the
/// walks' samples in an XTX Geekbench 7.1.0 timed pass.
pub(super) fn bind_each<'a, R: FromBytes + Immutable, T>(
    recs: &Tail<'_, R>,
    (marks, stage, bound, first): (&Marks, Stage, Bound, u64),
    named: &mut Listed<Option<&'a T>>,
    resolve: impl Fn(u64, &R) -> RaiseResult<Option<&'a T>>,
) -> RaiseResult<()> {
    for (i, r) in (0u64..).zip(recs.iter()) {
        let index = first.wrapping_add(i);
        named.push(refused::bind!(
            marks,
            Slot::new(stage, bound, index),
            resolve(index, &r)
        ));
    }
    Ok(())
}

/// Resolves the resource records `named`, each a kind and an object's id, into the objects they
/// name, pushed onto `resources` in order ([`bind_each`] says why the caller's list is filled).
pub(super) fn resolve_resources<'a, P: Platform>(
    objs: &'a GraphicsDecoder<P>,
    named: impl Iterator<Item = (u32, u64)>,
    resources: &mut Listed<Option<ResourceRef<'a, P>>>,
) -> RaiseResult<()> {
    for (kind, obj_id) in named {
        resources.push(resolve_resource(objs, kind, obj_id)?);
    }
    Ok(())
}

/// Resolves a resource record of `kind` and `obj_id`: `None` for an id of 0, whatever its kind,
/// and for a nil kind, else the object of the kind the id names (a miss or an unknown kind
/// faults); `None` too for an object whose create the host refused, which no draw or dispatch
/// reads ([`refused`]). The bundle sends 0 with a kind for a resource that is none of its own
/// (an app's object that conforms to `MTLBuffer`, say), which a bind binds as nil.
fn resolve_resource<P: Platform>(
    objs: &GraphicsDecoder<P>,
    kind: u32,
    obj_id: u64,
) -> RaiseResult<Option<ResourceRef<'_, P>>> {
    if obj_id == 0 {
        return Ok(None);
    }
    match kind {
        RGFX_RESOURCE_KIND_NONE => Ok(None),
        RGFX_RESOURCE_KIND_BUFFER => {
            refused::some_or_nil(objs.require_buffer(obj_id).map(ResourceRef::Buffer))
        }
        RGFX_RESOURCE_KIND_TEXTURE => {
            refused::some_or_nil(objs.require_texture(obj_id).map(ResourceRef::Texture))
        }
        RGFX_RESOURCE_KIND_ICB => refused::some_or_nil(
            objs.require_indirect_command_buffer(obj_id)
                .map(ResourceRef::Icb),
        ),
        other => Err(op_fault(format_args!(
            "resource {obj_id} has unknown kind {other}"
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A list keeps its entries in order on the stack and past it.
    #[test]
    fn a_listed_keeps_its_entries_in_order() {
        for count in [0, 1, ON_STACK, ON_STACK + 1, 3 * ON_STACK] {
            let list = Listed::of(count, 0..count as u64);
            let want: Vec<u64> = (0..count as u64).collect();
            assert_eq!(list.as_slice(), want.as_slice());
        }
        // More entries than it was made for move it off the stack.
        let mut list = Listed::new(1);
        for i in 0..ON_STACK as u64 + 2 {
            list.push(i);
        }
        let want: Vec<u64> = (0..ON_STACK as u64 + 2).collect();
        assert_eq!(list.as_slice(), want.as_slice());
    }
}
