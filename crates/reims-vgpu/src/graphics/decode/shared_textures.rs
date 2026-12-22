//! Textures shared across processes (docs/graphics-kext/design.md, "Shared textures across
//! processes"): a process's texture that another process opens from its handle
//! (`newSharedTextureWithDescriptor:`, `newSharedTextureHandle`, `newSharedTextureWithHandle:`),
//! by the name the kext gave the handle (`SHARED_TEXTURE_NAME`, then `SHARED_TEXTURE_IMPORT`).
//!
//! **One storage, a texture over it per holder.** A `SHARED_TEXTURE_CREATE` has the host make the
//! texture's storage itself, a texture of the platform's own address and resource index, which
//! no context holds, and the sender's texture as a view over all of it at the index the sender
//! picked. Each process that opens the name later gets a view of its own over the same storage,
//! at its own index. So every holder's GPU work reads and writes the one texture on the host
//! with no copy, a texture stays in the storage mode it was made in (Private), and a holder's
//! index and address are its own context's, gone at its close with nothing of it held past.
//!
//! **What holds the storage.** Each holder's view holds it until a destroy of its id or its
//! context's close, and each name until the kext lets go of it (`SHARED_TEXTURE_UNNAME`), once
//! nothing but the kext holds the handle it named: so a handle another process holds opens the
//! texture after every holder is gone, as Metal's handle does. The storage goes once its last
//! view and its last name have; a later import of the name is answered `NOT_FOUND`.
//!
//! **In a suspended VM** a save writes each storage once, with its names and its contents, and
//! each holder's view by the storage's place among them ([`SharedTextures::saved`]); a load makes
//! the storages first ([`GraphicsDecoder::storages_again`]), then each view over its own, whoever
//! of its holders made it.

use std::collections::{HashMap, HashSet};
use std::mem::size_of;
use std::sync::atomic::{AtomicUsize, Ordering};

use reims_vgpu_graphics::wire::{
    RGFX_CMD_SHARED_TEXTURE_IMPORT, RGFX_CONTEXT_OBJ_ID_SHIFT, RGFX_EVT_SHARED_TEXTURE, RGFX_STATUS_INVALID_ARGUMENT,
    RGFX_STATUS_NOT_FOUND, RGFX_STATUS_OK, RgfxMsgHeader, RgfxSharedTexture,
    RgfxSharedTextureCreate, RgfxSharedTextureImport, RgfxSharedTextureName,
    RgfxSharedTextureUnname, RgfxTextureDescriptor,
};
use reims_vgpu_vulkan::core::platform::device::GpuDevice as _;
use reims_vgpu_vulkan::core::platform::resource::Texture as _;
use reims_vgpu_vulkan::core::platform::types::{NsRange, Swizzle};
use reims_vgpu_vulkan::core::platform::values::NilCause;
use reims_vgpu_vulkan::core::platform::{Handle, Platform};
use reims_vgpu_vulkan::core::raise::{OnFault, RaiseResult};
use reims_vgpu_vulkan::core::sync::Mutex;
use zerocopy::IntoBytes as _;

use super::{DecodeError, Entry, GraphicsDecoder, ObjHandle, read};

/// `MTLResourceStorageModePrivate`, in a texture's options.
const STORAGE_PRIVATE: u32 = 2 << 4;

/// The storage-mode bits of a texture's options.
const STORAGE_MASK: u32 = 0xf << 4;

/// The context an object id is of.
fn context_of(obj_id: u64) -> u32 {
    (obj_id >> RGFX_CONTEXT_OBJ_ID_SHIFT) as u32
}

/// One storage shared across processes.
struct Share<P: Platform> {
    /// The texture of the host's own address and index the holders' views lie over.
    storage: P::Texture,
    /// Its shape as its create gave it, which each import answers.
    desc: RgfxTextureDescriptor,
    /// The ids of the views over it.
    holders: HashSet<u64>,
    /// Its names, each held until its unname.
    names: Vec<u64>,
}

impl<P: Platform> Share<P> {
    /// Whether nothing holds it.
    fn unheld(&self) -> bool {
        self.holders.is_empty() && self.names.is_empty()
    }
}

/// A shared storage as a save writes it.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct SavedStorage {
    /// Its shape, as its create gave it.
    pub(crate) desc: RgfxTextureDescriptor,
    /// Its names, each held until its unname.
    pub(crate) names: Vec<u64>,
}

/// A held storage for a save ([`SharedTextures::saved`]).
pub(crate) struct HeldStorage<P: Platform> {
    pub(crate) saved: SavedStorage,
    pub(crate) storage: P::Texture,
    /// The ids of the views over it.
    pub(crate) holders: Vec<u64>,
}

/// [`SharedTextures`]' state.
struct State<P: Platform> {
    /// By share number.
    shares: HashMap<u64, Share<P>>,
    /// The share each name names.
    by_name: HashMap<u64, u64>,
    /// The share each holder's id is a view of.
    by_obj: HashMap<u64, u64>,
    /// The next share's number.
    next: u64,
}

impl<P: Platform> Default for State<P> {
    fn default() -> Self {
        State {
            shares: HashMap::new(),
            by_name: HashMap::new(),
            by_obj: HashMap::new(),
            next: 1,
        }
    }
}

impl<P: Platform> State<P> {
    /// The shares' numbers, in the order the shares were made.
    fn numbers(&self) -> Vec<u64> {
        let mut numbers: Vec<u64> = self.shares.keys().copied().collect();
        numbers.sort_unstable();
        numbers
    }

    /// Takes `obj_id`'s hold of its share, forgetting the share where it was the last hold.
    fn let_go(&mut self, obj_id: u64) -> Option<P::Texture> {
        let number = self.by_obj.remove(&obj_id)?;
        self.shares.get_mut(&number)?.holders.remove(&obj_id);
        self.forget_if_unheld(number)
    }

    /// Forgets share `number` where nothing holds it: its storage, which the caller lets go of
    /// outside the lock.
    fn forget_if_unheld(&mut self, number: u64) -> Option<P::Texture> {
        if !self.shares.get(&number)?.unheld() {
            return None;
        }
        Some(self.shares.remove(&number)?.storage)
    }
}

/// The shared textures' storages, their names and their holders (the module doc).
pub(crate) struct SharedTextures<P: Platform> {
    state: Mutex<State<P>>,
    /// The holders, read with no lock: none is the case of every texture but a shared one.
    held: AtomicUsize,
}

impl<P: Platform> Default for SharedTextures<P> {
    fn default() -> Self {
        SharedTextures {
            state: Mutex::new(State::default()),
            held: AtomicUsize::new(0),
        }
    }
}

impl<P: Platform> SharedTextures<P> {
    /// `obj_id` is a new view over `storage`, made of `desc` (`SHARED_TEXTURE_CREATE`).
    fn made(&self, obj_id: u64, storage: P::Texture, desc: RgfxTextureDescriptor) {
        let mut state = self.state.lock();
        let state = &mut *state;
        // An id that held another share holds this one now.
        let old = state.let_go(obj_id);
        let number = state.next;
        state.next += 1;
        state.shares.insert(
            number,
            Share {
                storage,
                desc,
                holders: HashSet::from([obj_id]),
                names: Vec::new(),
            },
        );
        state.by_obj.insert(obj_id, number);
        self.held.store(state.by_obj.len(), Ordering::Release);
        drop(old);
    }

    /// Names the storage `obj_id` lies over `name` (`SHARED_TEXTURE_NAME`): false where `obj_id`
    /// is no view over a shared storage. A name given again (the kext numbers its names afresh
    /// after a device reset) names the storage given now.
    fn name(&self, obj_id: u64, name: u64) -> bool {
        let mut state = self.state.lock();
        let state = &mut *state;
        let Some(&number) = state.by_obj.get(&obj_id) else {
            return false;
        };
        let mut gone = None;
        if let Some(old) = state.by_name.insert(name, number)
            && old != number
            && let Some(share) = state.shares.get_mut(&old)
        {
            share.names.retain(|&n| n != name);
            gone = state.forget_if_unheld(old);
        }
        if let Some(share) = state.shares.get_mut(&number)
            && !share.names.contains(&name)
        {
            share.names.push(name);
        }
        drop(gone);
        true
    }

    /// The storage `name` names and its shape, for a view of the caller's; `None` where the name
    /// was let go of, or never given.
    fn named(&self, name: u64) -> Option<(P::Texture, RgfxTextureDescriptor)> {
        let state = self.state.lock();
        let share = state.shares.get(state.by_name.get(&name)?)?;
        Some((share.storage.clone_ref(), share.desc))
    }

    /// `obj_id` is a new view over the storage `name` names (`SHARED_TEXTURE_IMPORT`): false where
    /// the name went since [`Self::named`] found it, and the caller makes nothing.
    fn imported(&self, obj_id: u64, name: u64) -> bool {
        let mut state = self.state.lock();
        let state = &mut *state;
        let Some(&number) = state.by_name.get(&name) else {
            return false;
        };
        let old = if state.by_obj.get(&obj_id).is_some_and(|&n| n != number) {
            state.let_go(obj_id)
        } else {
            None
        };
        if let Some(share) = state.shares.get_mut(&number) {
            share.holders.insert(obj_id);
        }
        state.by_obj.insert(obj_id, number);
        self.held.store(state.by_obj.len(), Ordering::Release);
        drop(old);
        true
    }

    /// `obj_id` is destroyed: its hold goes.
    pub(crate) fn forget(&self, obj_id: u64) {
        if self.held.load(Ordering::Acquire) == 0 {
            return;
        }
        let gone = {
            let mut state = self.state.lock();
            let gone = state.let_go(obj_id);
            self.held.store(state.by_obj.len(), Ordering::Release);
            gone
        };
        drop(gone);
    }

    /// The kext let go of `name` (`SHARED_TEXTURE_UNNAME`): no import finds it from now on, and
    /// the storage goes where no view holds it.
    fn unname(&self, name: u64) {
        let gone = {
            let mut state = self.state.lock();
            let Some(number) = state.by_name.remove(&name) else {
                return;
            };
            if let Some(share) = state.shares.get_mut(&number) {
                share.names.retain(|&n| n != name);
            }
            state.forget_if_unheld(number)
        };
        drop(gone);
    }

    /// `context` closes: each of its holds goes. A storage another context's view or a name
    /// still holds stays.
    pub(crate) fn close(&self, context: u32) {
        if self.held.load(Ordering::Acquire) == 0 {
            return;
        }
        let gone: Vec<P::Texture> = {
            let mut state = self.state.lock();
            let mine: Vec<u64> = (state.by_obj.keys())
                .copied()
                .filter(|&id| context_of(id) == context)
                .collect();
            let gone = mine.into_iter().filter_map(|id| state.let_go(id)).collect();
            self.held.store(state.by_obj.len(), Ordering::Release);
            gone
        };
        drop(gone);
    }

    /// Every storage, for a save, in the order they were made.
    pub(crate) fn saved(&self) -> Vec<HeldStorage<P>> {
        let state = self.state.lock();
        (state.numbers().iter())
            .filter_map(|number| state.shares.get(number))
            .map(|share| HeldStorage {
                saved: SavedStorage {
                    desc: share.desc,
                    names: share.names.clone(),
                },
                storage: share.storage.clone_ref(),
                holders: share.holders.iter().copied().collect(),
            })
            .collect()
    }

    /// `storage` is `saved` made again, with its names and no holder yet: a load's, in the order
    /// the save wrote them.
    fn again(&self, saved: &SavedStorage, storage: P::Texture) {
        let mut state = self.state.lock();
        let number = state.next;
        state.next += 1;
        (state.by_name).extend(saved.names.iter().map(|&name| (name, number)));
        let share = Share {
            storage,
            desc: saved.desc,
            holders: HashSet::new(),
            names: saved.names.clone(),
        };
        state.shares.insert(number, share);
    }

    /// The storage at place `at` of those held, in the order they were made, and its shape.
    fn at(&self, at: u32) -> Option<(P::Texture, RgfxTextureDescriptor)> {
        let state = self.state.lock();
        let number = *state.numbers().get(usize::try_from(at).ok()?)?;
        let share = state.shares.get(&number)?;
        Some((share.storage.clone_ref(), share.desc))
    }

    /// `obj_id` is a view over the storage at place `at` ([`Self::at`]).
    fn held_at(&self, obj_id: u64, at: u32) {
        let mut state = self.state.lock();
        let state = &mut *state;
        let numbers = state.numbers();
        let Some(&number) = usize::try_from(at).ok().and_then(|at| numbers.get(at)) else {
            return;
        };
        if let Some(share) = state.shares.get_mut(&number) {
            share.holders.insert(obj_id);
        }
        state.by_obj.insert(obj_id, number);
        self.held.store(state.by_obj.len(), Ordering::Release);
    }

    /// The device's reset: every name and hold goes.
    pub(crate) fn reset(&self) {
        let state = std::mem::take(&mut *self.state.lock());
        self.held.store(0, Ordering::Release);
        drop(state);
    }

    /// How many storages are held (the tests' look).
    #[cfg(test)]
    pub(crate) fn storages(&self) -> usize {
        self.state.lock().shares.len()
    }
}

/// How many slices a texture of `desc` has, as a view's slice range counts them: its array
/// length for an array type, six faces a cube, and one for every other type.
fn slices(desc: &RgfxTextureDescriptor) -> u64 {
    let array = u64::from(desc.array_length.max(1));
    match desc.texture_type {
        // 1D array, 2D array, 2D multisample array.
        1 | 3 | 8 => array,
        // Cube.
        5 => 6,
        // Cube array.
        6 => 6 * array,
        _ => 1,
    }
}

/// A view over all of `storage`, of the shape `desc`, at `resource_id`: in its swizzle where it
/// names one.
fn view_over<P: Platform>(
    storage: &P::Texture,
    desc: &RgfxTextureDescriptor,
    resource_id: u64,
) -> RaiseResult<Option<P::Texture>> {
    let format = u64::from(desc.pixel_format);
    if desc.swizzle == 0 {
        return storage.new_texture_view_at_index(format, resource_id);
    }
    let [red, green, blue, alpha] = desc.swizzle.to_le_bytes();
    storage.new_swizzled_texture_subview_at_index(
        format,
        desc.texture_type.into(),
        NsRange::new(0, desc.mipmap_level_count.max(1).into()),
        NsRange::new(0, slices(desc)),
        Swizzle {
            red,
            green,
            blue,
            alpha,
        },
        resource_id,
    )
}

impl<P: Platform> GraphicsDecoder<P> {
    /// `SHARED_TEXTURE_CREATE`: the storage, a texture of the platform's own address and index,
    /// and the sender's texture as a view over all of it at the guest-picked resource id (the
    /// module doc). Refused for a storage mode other than Private, a pixel format the device
    /// describes none for (as Metal asserts at any other), and where the platform makes neither.
    pub(super) fn shared_texture_create(
        &self,
        device: &P::Device,
        message: &[u8],
    ) -> RaiseResult<Result<(), DecodeError>> {
        let Some(m) = read::<RgfxSharedTextureCreate>(message) else {
            return Ok(Err(DecodeError::Malformed));
        };
        if !self.holds_resource_id(m.obj_id, m.resource_id) {
            return Ok(Err(DecodeError::BadResourceId));
        }
        if m.desc.options & STORAGE_MASK != STORAGE_PRIVATE
            || !super::described::<P>(device, m.desc.pixel_format.into())
        {
            return Ok(Err(DecodeError::Refused));
        }
        // Refused for what the platform says it was ([`DecodeError::refused_for`]).
        let storage = match self.shared_storage(device, &m.desc)? {
            Ok(storage) => storage,
            Err(cause) => return Ok(Err(DecodeError::refused_for(cause))),
        };
        let Some(view) = view_over::<P>(&storage, &m.desc, m.resource_id)? else {
            return Ok(Err(DecodeError::Refused));
        };
        self.store(m.obj_id, Entry::of(ObjHandle::Texture(view)));
        self.shared.shared_textures.made(m.obj_id, storage, m.desc);
        Ok(Ok(()))
    }

    /// A storage of the shape `desc` names: a texture that holds no guest pick, as its swizzle is
    /// each view's, and its index the platform's own.
    fn shared_storage(
        &self,
        device: &P::Device,
        desc: &RgfxTextureDescriptor,
    ) -> RaiseResult<Result<P::Texture, NilCause>> {
        let mut desc = super::texture_desc(desc, 0);
        desc.swizzle = None;
        desc.resource_index = None;
        let descriptor = self.platform.texture_descriptor(&desc);
        device.new_texture_or_cause(OnFault::Return, &descriptor)
    }

    /// Makes the shared storages `saved` again, named as they were ([`SharedTextures::again`]).
    /// Err: why one was not.
    pub(crate) fn storages_again(
        &self,
        device: &P::Device,
        saved: &[SavedStorage],
    ) -> Result<(), String> {
        for one in saved {
            let made = super::refusing(|| self.shared_storage(device, &one.desc));
            let Ok(Ok(storage)) = made else {
                return Err("a shared texture was refused".to_owned());
            };
            self.shared.shared_textures.again(one, storage);
        }
        Ok(())
    }

    /// The shared storage at place `at` of those a load made again, for its contents.
    pub(crate) fn storage_made_again(&self, at: u32) -> Option<P::Texture> {
        Some(self.shared.shared_textures.at(at)?.0)
    }

    /// `obj_id` is a view at `resource_id` over the shared storage at place `at` of those a load
    /// made again, as the create or the import that made it stored it. Err: why it is not.
    pub(crate) fn shared_texture_again(
        &self,
        obj_id: u64,
        at: u32,
        resource_id: u64,
    ) -> Result<(), String> {
        let shared = &self.shared.shared_textures;
        let (storage, desc) = shared.at(at).ok_or("no such shared texture")?;
        let made = super::refusing(|| view_over::<P>(&storage, &desc, resource_id));
        let Ok(Some(view)) = made else {
            return Err("the view of the shared texture was refused".to_owned());
        };
        let import = RgfxSharedTextureImport {
            header: RgfxMsgHeader {
                r#type: RGFX_CMD_SHARED_TEXTURE_IMPORT,
                size: size_of::<RgfxSharedTextureImport>() as u32,
                seqno: 0,
            },
            obj_id,
            resource_id,
            ..RgfxSharedTextureImport::default()
        };
        self.record_create(import.as_bytes());
        self.store(obj_id, Entry::of(ObjHandle::Texture(view)));
        shared.held_at(obj_id, at);
        Ok(())
    }

    /// A `SHARED_TEXTURE_NAME` from ring 0, on its context's lane: the storage of the sender's
    /// shared texture named device-wide. Its seqno and status, which the caller answers in a
    /// `COMPLETE`: `NOT_FOUND` where the sender's id is no view over a shared storage (one whose
    /// create the host refused among them), `INVALID_ARGUMENT` for another context's id or a
    /// name of 0, and nothing is named.
    pub(crate) fn name_shared_texture(&self, message: &[u8]) -> (Option<u64>, u32) {
        let seqno = read::<RgfxMsgHeader>(message).map(|h| h.seqno);
        let Some(m) = read::<RgfxSharedTextureName>(message) else {
            return (seqno, RGFX_STATUS_INVALID_ARGUMENT);
        };
        if m.name == 0 || m.obj_id == 0 || !self.owned(m.obj_id) {
            return (seqno, RGFX_STATUS_INVALID_ARGUMENT);
        }
        if !self.shared.shared_textures.name(m.obj_id, m.name) {
            return (seqno, RGFX_STATUS_NOT_FOUND);
        }
        (seqno, RGFX_STATUS_OK)
    }

    /// A `SHARED_TEXTURE_IMPORT` from ring 0, on its context's lane: the sender's new texture, a
    /// view over all of the storage the name names at the guest-picked resource id, stored under
    /// its id. Its answer (`SHARED_TEXTURE`), with the storage's shape; `NOT_FOUND` where the
    /// name was let go of or never given, or the platform made no view, and `INVALID_ARGUMENT`
    /// for another context's id or a resource id the sender does not hold, each with nothing
    /// made; `None` for a message too short to name its seqno.
    pub(crate) fn import_shared_texture(
        &self,
        message: &[u8],
    ) -> RaiseResult<Option<RgfxSharedTexture>> {
        let Some(header) = read::<RgfxMsgHeader>(message) else {
            return Ok(None);
        };
        let answer = |status, desc| RgfxSharedTexture {
            header: RgfxMsgHeader {
                r#type: RGFX_EVT_SHARED_TEXTURE,
                size: size_of::<RgfxSharedTexture>() as u32,
                seqno: header.seqno,
            },
            status,
            reserved_14: 0,
            desc,
        };
        let none = RgfxTextureDescriptor::default();
        let Some(m) = read::<RgfxSharedTextureImport>(message) else {
            return Ok(Some(answer(RGFX_STATUS_INVALID_ARGUMENT, none)));
        };
        if m.obj_id == 0
            || !self.owned(m.obj_id)
            || !self.holds_resource_id(m.obj_id, m.resource_id)
        {
            return Ok(Some(answer(RGFX_STATUS_INVALID_ARGUMENT, none)));
        }
        let Some((storage, desc)) = self.shared.shared_textures.named(m.name) else {
            return Ok(Some(answer(RGFX_STATUS_NOT_FOUND, none)));
        };
        let Some(view) = view_over::<P>(&storage, &desc, m.resource_id)? else {
            return Ok(Some(answer(RGFX_STATUS_NOT_FOUND, none)));
        };
        if !self.shared.shared_textures.imported(m.obj_id, m.name) {
            return Ok(Some(answer(RGFX_STATUS_NOT_FOUND, none)));
        }
        self.record_create(message);
        self.store(m.obj_id, Entry::of(ObjHandle::Texture(view)));
        Ok(Some(answer(RGFX_STATUS_OK, desc)))
    }

    /// A `SHARED_TEXTURE_UNNAME` from ring 0: the name's hold goes, and the storage with it where
    /// no view holds it. Not answered; a message too short to name a name names none.
    pub(crate) fn unname_shared_texture(&self, message: &[u8]) {
        if let Some(m) = read::<RgfxSharedTextureUnname>(message) {
            self.shared.shared_textures.unname(m.name);
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use reims_vgpu_graphics::wire::{
        RGFX_CMD_OBJECT_DESTROY, RGFX_CMD_SHARED_TEXTURE_CREATE, RGFX_CMD_SHARED_TEXTURE_IMPORT,
        RGFX_CMD_SHARED_TEXTURE_NAME, RGFX_CMD_SHARED_TEXTURE_UNNAME, RGFX_CMD_TEXTURE_CREATE,
        RgfxObjectDestroy, RgfxTextureCreate,
    };
    use reims_vgpu_vulkan::core::platform::ObjId;
    use reims_vgpu_vulkan::core::testkit::FakePlatform;
    use zerocopy::IntoBytes;

    use super::*;

    fn obj(context: u64, n: u64) -> u64 {
        context << RGFX_CONTEXT_OBJ_ID_SHIFT | n
    }

    fn header(r#type: u32, size: usize, seqno: u64) -> RgfxMsgHeader {
        RgfxMsgHeader {
            r#type,
            size: size as u32,
            seqno,
        }
    }

    /// A 64 by 32 BGRA8 2D render target of `storage`'s options, ShaderRead and RenderTarget.
    fn shape(options: u32) -> RgfxTextureDescriptor {
        RgfxTextureDescriptor {
            pixel_format: 80,
            texture_type: 2,
            width: 64,
            height: 32,
            depth: 1,
            mipmap_level_count: 1,
            array_length: 1,
            sample_count: 1,
            usage: 5,
            options,
            ..RgfxTextureDescriptor::default()
        }
    }

    fn create(obj_id: u64, resource_id: u64, desc: RgfxTextureDescriptor) -> Vec<u8> {
        RgfxSharedTextureCreate {
            header: header(
                RGFX_CMD_SHARED_TEXTURE_CREATE,
                size_of::<RgfxSharedTextureCreate>(),
                0,
            ),
            obj_id,
            resource_id,
            desc,
        }
        .as_bytes()
        .to_vec()
    }

    fn name(obj_id: u64, name: u64) -> Vec<u8> {
        RgfxSharedTextureName {
            header: header(
                RGFX_CMD_SHARED_TEXTURE_NAME,
                size_of::<RgfxSharedTextureName>(),
                40,
            ),
            obj_id,
            name,
        }
        .as_bytes()
        .to_vec()
    }

    fn import(obj_id: u64, name: u64, resource_id: u64) -> Vec<u8> {
        RgfxSharedTextureImport {
            header: header(
                RGFX_CMD_SHARED_TEXTURE_IMPORT,
                size_of::<RgfxSharedTextureImport>(),
                41,
            ),
            obj_id,
            name,
            resource_id,
        }
        .as_bytes()
        .to_vec()
    }

    fn unname(name: u64) -> Vec<u8> {
        RgfxSharedTextureUnname {
            header: header(
                RGFX_CMD_SHARED_TEXTURE_UNNAME,
                size_of::<RgfxSharedTextureUnname>(),
                0,
            ),
            reserved_10: 0,
            name,
        }
        .as_bytes()
        .to_vec()
    }

    fn destroy(obj_id: u64) -> Vec<u8> {
        RgfxObjectDestroy {
            header: header(RGFX_CMD_OBJECT_DESTROY, size_of::<RgfxObjectDestroy>(), 0),
            obj_id,
        }
        .as_bytes()
        .to_vec()
    }

    /// The platform's views made since `mark`: each its parent's identity and its index.
    fn views(p: &FakePlatform, mark: u64) -> Vec<(ObjId, u64)> {
        (p.call_log().since(mark).iter())
            .filter(|c| c.sel == "newTextureViewWithPixelFormat:resourceIndex:")
            .map(|c| (c.obj, c.args[1].as_u64().unwrap()))
            .collect()
    }

    /// Through the decoder: process 1's shared texture is a view over storage of the host's own
    /// index, process 2's import of its name a second view over the same storage at process 2's
    /// index, answered with the shape process 1 made it in. Process 1's close leaves process 2's
    /// texture and the storage; the unname, then process 2's destroy, lets the storage go, after
    /// which the name finds nothing. A name of another context's id, of an id that is no shared
    /// texture, or of 0, an import into another context's id or at an index the sender does not
    /// hold, and an import of a name never given, are refused, naming and making nothing.
    #[test]
    fn a_named_texture_is_one_storage_in_two_processes() {
        let p = Arc::new(FakePlatform::new());
        let device = p.device();
        let mut dec = GraphicsDecoder::<FakePlatform>::new(
            Arc::clone(&p),
            Arc::new(reims_vgpu_graphics::region::Region::new(0x10000).unwrap()),
        );
        dec.hold_resource_ids(1, 0);
        dec.hold_resource_ids(2, 1);
        let desc = shape(STORAGE_PRIVATE);

        let mark = p.call_log().mark();
        dec.set_context(Some(1));
        assert_eq!(
            dec.decode(&device, &create(obj(1, 10), 3, desc)).unwrap(),
            Ok(())
        );
        let made = views(&p, mark);
        assert_eq!(made.len(), 1, "one view, process 1's: {made:?}");
        let (storage, index) = made[0];
        assert_eq!(index, 3);
        assert!(matches!(dec.named(obj(1, 10)), Some(ObjHandle::Texture(_))));
        assert_eq!(
            dec.name_shared_texture(&name(obj(1, 10), 7)),
            (Some(40), RGFX_STATUS_OK)
        );
        // No such shared texture; another context's id; a name of 0.
        assert_eq!(
            dec.name_shared_texture(&name(obj(1, 11), 8)),
            (Some(40), RGFX_STATUS_NOT_FOUND)
        );
        assert_eq!(
            dec.name_shared_texture(&name(obj(2, 10), 8)),
            (Some(40), RGFX_STATUS_INVALID_ARGUMENT)
        );
        assert_eq!(
            dec.name_shared_texture(&name(obj(1, 10), 0)),
            (Some(40), RGFX_STATUS_INVALID_ARGUMENT)
        );

        dec.set_context(Some(2));
        let mark = p.call_log().mark();
        let answer = dec
            .import_shared_texture(&import(obj(2, 20), 7, 70))
            .unwrap()
            .unwrap();
        assert_eq!(
            (answer.header.r#type, answer.header.seqno, answer.status),
            (RGFX_EVT_SHARED_TEXTURE, 41, RGFX_STATUS_OK)
        );
        assert_eq!(answer.desc, desc);
        assert_eq!(
            views(&p, mark),
            [(storage, 70)],
            "process 2's view of the one storage"
        );
        assert!(matches!(dec.named(obj(2, 20)), Some(ObjHandle::Texture(_))));
        // Another context's id; an index process 2 does not hold; a name never given.
        let refused = dec
            .import_shared_texture(&import(obj(1, 21), 7, 4))
            .unwrap()
            .unwrap();
        assert_eq!(refused.status, RGFX_STATUS_INVALID_ARGUMENT);
        let refused = dec
            .import_shared_texture(&import(obj(2, 21), 7, 3))
            .unwrap()
            .unwrap();
        assert_eq!(refused.status, RGFX_STATUS_INVALID_ARGUMENT);
        let refused = dec
            .import_shared_texture(&import(obj(2, 21), 9, 71))
            .unwrap()
            .unwrap();
        assert_eq!(
            (refused.status, refused.desc),
            (RGFX_STATUS_NOT_FOUND, Default::default())
        );
        assert!(dec.named(obj(2, 21)).is_none());
        dec.set_context(None);

        // Process 1's close leaves the storage to process 2 and the name.
        dec.drop_context(&device, 1);
        assert!(
            p.world().find(storage).is_some(),
            "the storage outlives its creator"
        );
        assert_eq!(dec.shared.shared_textures.storages(), 1);
        // The unname leaves process 2's view; its destroy, the last hold, lets the storage go.
        dec.set_context(Some(0));
        dec.unname_shared_texture(&unname(7));
        assert_eq!(dec.shared.shared_textures.storages(), 1);
        dec.set_context(Some(2));
        assert_eq!(dec.decode(&device, &destroy(obj(2, 20))).unwrap(), Ok(()));
        assert_eq!(dec.shared.shared_textures.storages(), 0);
        let again = dec
            .import_shared_texture(&import(obj(2, 22), 7, 72))
            .unwrap()
            .unwrap();
        assert_eq!(again.status, RGFX_STATUS_NOT_FOUND);
        dec.set_context(None);
    }

    /// A guest built before shared textures, which sends none of their messages, meets the host as
    /// before: its Private texture is the one texture its create makes, no view and no storage of
    /// the host's, and its destroy and its context's close leave no share held.
    #[test]
    fn an_old_guest_s_textures_make_no_share() {
        let p = Arc::new(FakePlatform::new());
        let device = p.device();
        let mut dec = GraphicsDecoder::<FakePlatform>::new(
            Arc::clone(&p),
            Arc::new(reims_vgpu_graphics::region::Region::new(0x10000).unwrap()),
        );
        dec.hold_resource_ids(1, 0);
        dec.set_context(Some(1));
        let mark = p.call_log().mark();
        for (n, resource_id) in [(10, 3), (11, 4)] {
            let create = RgfxTextureCreate {
                header: header(RGFX_CMD_TEXTURE_CREATE, size_of::<RgfxTextureCreate>(), 0),
                obj_id: obj(1, n),
                resource_id,
                desc: shape(STORAGE_PRIVATE),
                ..RgfxTextureCreate::default()
            };
            assert_eq!(dec.decode(&device, create.as_bytes()).unwrap(), Ok(()));
        }
        assert_eq!(dec.decode(&device, &destroy(obj(1, 10))).unwrap(), Ok(()));
        let made: Vec<_> = (p.call_log().since(mark).iter())
            .filter(|c| c.sel.starts_with("newTexture"))
            .map(|c| c.sel)
            .collect();
        assert_eq!(made, ["newTextureWithDescriptor:"; 2], "a texture a create");
        assert_eq!(dec.shared.shared_textures.storages(), 0);
        dec.set_context(None);
        dec.drop_context(&device, 1);
        assert_eq!(dec.shared.shared_textures.storages(), 0);
        assert_eq!(dec.shared.shared_textures.held.load(Ordering::Acquire), 0);
    }

    /// A name holds the storage alone: with every view gone, an import of the name still makes a
    /// view over it, as a handle opens the texture after every holder let go of it.
    #[test]
    fn a_name_holds_the_storage_past_every_view() {
        let p = Arc::new(FakePlatform::new());
        let device = p.device();
        let mut dec = GraphicsDecoder::<FakePlatform>::new(
            Arc::clone(&p),
            Arc::new(reims_vgpu_graphics::region::Region::new(0x10000).unwrap()),
        );
        dec.hold_resource_ids(1, 0);
        dec.hold_resource_ids(2, 1);
        dec.set_context(Some(1));
        let desc = shape(STORAGE_PRIVATE);
        assert_eq!(
            dec.decode(&device, &create(obj(1, 10), 3, desc)).unwrap(),
            Ok(())
        );
        assert_eq!(
            dec.name_shared_texture(&name(obj(1, 10), 7)).1,
            RGFX_STATUS_OK
        );
        assert_eq!(dec.decode(&device, &destroy(obj(1, 10))).unwrap(), Ok(()));
        dec.drop_context(&device, 1);
        assert_eq!(dec.shared.shared_textures.storages(), 1);
        dec.set_context(Some(2));
        let answer = dec
            .import_shared_texture(&import(obj(2, 20), 7, 70))
            .unwrap()
            .unwrap();
        assert_eq!((answer.status, answer.desc), (RGFX_STATUS_OK, desc));
        // The unname and process 2's close let it go.
        dec.unname_shared_texture(&unname(7));
        dec.set_context(None);
        dec.drop_context(&device, 2);
        assert_eq!(dec.shared.shared_textures.storages(), 0);
    }

    /// A shared texture of any storage mode but Private is refused unmade, as Metal answers nil
    /// for one; so is one at a resource id its context does not hold.
    #[test]
    fn a_shared_texture_is_private_or_refused() {
        let p = Arc::new(FakePlatform::new());
        let device = p.device();
        let mut dec = GraphicsDecoder::<FakePlatform>::new(
            Arc::clone(&p),
            Arc::new(reims_vgpu_graphics::region::Region::new(0x10000).unwrap()),
        );
        dec.hold_resource_ids(1, 0);
        dec.set_context(Some(1));
        // Shared, Managed, Memoryless.
        for (n, storage) in [(10, 0 << 4), (11, 1 << 4), (12, 3 << 4)] {
            assert_eq!(
                dec.decode(&device, &create(obj(1, n), 3 + n, shape(storage)))
                    .unwrap(),
                Err(DecodeError::Refused),
                "storage {storage:#x}"
            );
        }
        assert_eq!(
            dec.decode(&device, &create(obj(1, 13), 65, shape(STORAGE_PRIVATE)))
                .unwrap(),
            Err(DecodeError::BadResourceId)
        );
        assert_eq!(dec.shared.shared_textures.storages(), 0);
        dec.set_context(None);
    }

    /// A shared texture whose storage the platform refuses for want of memory answers
    /// [`DecodeError::OutOfMemory`], which stands its id refused for memory
    /// ([`super::super::refused::Cause::Memory`]); one the platform refuses for anything else
    /// answers [`DecodeError::Refused`].
    #[test]
    fn a_shared_texture_refused_for_memory_answers_out_of_memory() {
        use reims_vgpu_vulkan::core::testkit::Step;
        let p = Arc::new(FakePlatform::new());
        let device = p.device();
        let mut dec = GraphicsDecoder::<FakePlatform>::new(
            Arc::clone(&p),
            Arc::new(reims_vgpu_graphics::region::Region::new(0x10000).unwrap()),
        );
        dec.hold_resource_ids(1, 0);
        dec.set_context(Some(1));
        for (n, step, answer) in [
            (10, Step::OutOfMemory, Err(DecodeError::OutOfMemory)),
            (11, Step::Nil, Err(DecodeError::Refused)),
        ] {
            p.script().push("newTextureWithDescriptor:", step.clone());
            assert_eq!(
                dec.decode(&device, &create(obj(1, n), 3 + n, shape(STORAGE_PRIVATE)))
                    .unwrap(),
                answer,
                "{step:?}"
            );
        }
        assert_eq!(dec.shared.shared_textures.storages(), 0);
        dec.set_context(None);
    }

    /// A shared texture of a swizzle has each view over its storage in it, whole: every level and
    /// slice of the storage's.
    #[test]
    fn a_swizzled_shared_texture_s_views_are_whole_and_swizzled() {
        let p = Arc::new(FakePlatform::new());
        let device = p.device();
        let mut dec = GraphicsDecoder::<FakePlatform>::new(
            Arc::clone(&p),
            Arc::new(reims_vgpu_graphics::region::Region::new(0x10000).unwrap()),
        );
        dec.hold_resource_ids(1, 0);
        dec.set_context(Some(1));
        let desc = RgfxTextureDescriptor {
            texture_type: 3,
            array_length: 4,
            mipmap_level_count: 3,
            // Blue, green, red, one.
            swizzle: u32::from_le_bytes([4, 3, 2, 1]),
            ..shape(STORAGE_PRIVATE)
        };
        let mark = p.call_log().mark();
        assert_eq!(
            dec.decode(&device, &create(obj(1, 10), 3, desc)).unwrap(),
            Ok(())
        );
        let made: Vec<_> = (p.call_log().since(mark).iter())
            .filter(|c| c.sel.starts_with("newTextureViewWithPixelFormat:"))
            .map(|c| (c.sel, c.args.clone()))
            .collect();
        assert_eq!(made.len(), 1, "{made:?}");
        assert!(made[0].0.contains("swizzle:"), "{made:?}");
        dec.set_context(None);
    }
}
