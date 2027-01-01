//! [`ScanoutDraw`]: what a graphics display's window sink draws with, on any platform: the
//! region's pages under the guest's scanout, imported as a no-copy buffer, and a command queue
//! of its own on the platform's default device. Each draw puts the guest's scanout into the
//! drawable's texture, at the image's place, by a render pass, in one command buffer: the GPU
//! reads the guest's pixels from the buffer, and the CPU copies nothing. Only render passes write
//! the drawable, never a copy (a blit): a GTX 10xx on Windows was reported to lose the device at
//! a copy into a window's image.
//!
//! **Sizes.** The guest sets a scanout of a mode the display offers: first the window's size in
//! pixels, its width rounded down to a multiple of 16 and its height to even, so the image is the
//! whole drawable, or, for a drawable of other pixels, all of it but up to 15 columns and a row,
//! which stay black: the layout draws that mode a guest pixel to a pixel, at the drawable's top
//! left (`geometry::offered_mode`); in a window that fills its screen and is a point's pixels at
//! most short of it, the screen's size, drawn the same way and cut at the drawable's edge where
//! the layout says so ([`ImagePlace::cut`], `geometry::offered_mode_filling`); or a smaller mode
//! of its ratio, or on a screen above 1x a larger one, a HiDPI mode's backing
//! (`reims-vgpu-graphics`' `display::offered_modes`), which the layout scales to fill the drawable,
//! the window keeping its size. One rule draws what the display shows, the scanout or a presented
//! surface: a draw of the display's present shaders ([`Drawn::Frame`]), which sample it over the
//! whole image's place (the layout's region), filtering linearly, so it fills the region whatever
//! its size: its own, a smaller mode, a larger one, and the guest's last mode while the window is
//! resized and the guest not yet following. At its own size each drawable pixel samples one texel
//! at its centre, so the drawable takes the texel's bytes. A frame drawn at
//! under half its size in either axis takes functions of its own ([`Drawn::FrameAverage`]), as one
//! filtered sample a pixel skips texels there, and with them lines and parts of letters: each
//! drawable pixel takes the average of the frame over the pixel, of the values the filter reads,
//! so its brightness is what it was. Up to 7 texels a pixel each way the average is whole, each
//! texel by the part of the pixel it covers; past that 4 x 4 samples are spread over the pixel.
//! From half its size up one sample skips none, and the average changes little that shows and costs
//! more: on a Radeon RX 550 (RADV), a 10-bit 3840 x 2160 surface into 2560 x 1440 pixels took 0.62
//! ms of the GPU's time with one sample a pixel and 1.56 ms averaged, and small text drawn by each
//! looked alike (measured 2026-12-29). The scanout's draw samples a texture over the scanout's
//! pixels in its import (below), made at its first draw and kept with the
//! import; where the platform refuses it the draw is `None`, counted as the display's refused view
//! is ("The display's view").
//!
//! **A presented surface.** While the display pipe shows an IOSurface (`PRESENT_SURFACE`), the
//! draw puts the texture the decoder made over it into the drawable instead, on the GPU, by the
//! display's present shaders ("Sizes"), which sample the surface through the display's view of it
//! (WindowServer's display surfaces are 10-bit, `BGR10A2Unorm`) and write the drawable's format.
//! An 8-bit sRGB surface is read through a view of its unorm twin, its bytes undecoded, as the
//! scanout's are: at its own size, a `BGRA8Unorm_sRGB` surface's bytes are the drawable's. The
//! first surface of each format is logged.
//!
//! **The display's view.** The passes that sample a presented surface (the present shaders' and the
//! colour's) read its texture through the display's own view of it ([`super::ShownView`]): the
//! whole texture in its own pixel format, or an 8-bit sRGB one's in its unorm twin's
//! ([`super::raw_view_format`]), at one of the platform's own indices, not the texture's own index,
//! which is the guest's. The guest's indices are its processes': as one ends (a logout, a window
//! server's restart) its indices go back to the guest's kext, and the next process's texture made
//! at one takes its element at once, while the display may still show, and draw again at each
//! refresh, the texture that held it. The view is made at the texture's first such draw, and kept
//! while the decoder holds the texture and while the display shows it, so a present of a texture
//! shown before costs nothing more. Where the platform refuses the view, the draw is `None`
//! ([`ScanoutDraw::encode_shown`]), counted (`display-view-refused`): the window keeps the frame it
//! shows, and the host's read of the display answers black, as where the display shows nothing; the
//! next draw asks for the view again.
//!
//! **Clears.** A draw clears the drawable to black first only where what it draws does not cover
//! all of it: a pass whose draw covers the drawable writes each of its pixels, so it loads none
//! of the drawable's old ones ([`pass_load`]), and its pixels are those it would draw after a
//! clear. On a Radeon 780M (RADV), a 3840 x 2160 surface of WindowServer's at 30 frames a second,
//! the pass took 0.78 ms of the GPU's time with its clear and 0.80 ms without (measured
//! 2026-11-08, the median of about 330 draws each): the clear there costs nothing measurable.
//!
//! **The panel.** While the display's panel is off (`SET_DISPLAY_POWER`, the guest's display
//! asleep), a draw clears the drawable to black and draws nothing of the guest's: the presents it
//! takes are answered as any draw's, so the guest's compositor runs on as with a lit panel, and
//! its first draw once the panel is on shows what the guest shows then.
//!
//! **The guest's cursor.** Where the window draws the guest's cursor itself, the guest moving it
//! on its own (`reims_vgpu_window::handle`'s module doc), the window's draw puts the guest's glyph
//! over what the display shows, by its alpha, where the guest put its hot spot, in a render pass
//! of its own after the frame's, in the frame's command buffer (`cursor`). The host's reads of
//! the display draw no cursor.
//!
//! **The window's overlay.** Where the window shows an overlay (on Linux the question a close
//! asks), the draw puts its image over all of that, the cursor included, a pixel to a pixel of
//! the drawable, in a pass of the same kind (`cursor`), while the display's panel is off too.
//! Where the display has nothing to draw (no scanout and no surface, or its draw refused), the
//! overlay is drawn over black, so that it always shows. The host's reads draw no overlay.
//!
//! **A display the guest does not drive.** The window of a display after display 0
//! ([`Shown`]'s `black_undriven`) draws black while the guest shows nothing on it, no scanout and
//! no presented surface: a guest whose driver drives display 0 alone leaves the others so, and a
//! compositor shows no window that was never drawn into (Wayland maps a surface at its first
//! buffer), so the window would not show at all. Display 0's draw is `None` then, as before.
//!
//! **The display's colour.** While any stage of the display pipe's colour is on (`color`: gamma
//! tables and a colour matrix a transaction set), the draw puts what the display shows through it:
//! a presented surface and the scanout alike are drawn into the drawable by the colour's fragment
//! function (`displayPipeColorFragment`), in place of the plain present shaders. The colour's
//! buffers are made again only when a present changes it. With every stage off, the draw is as
//! before.
//!
//! **The colour as a table.** A colour with no matrix maps each channel on its own: its output
//! in red depends only on the input's red, and so on. Where the drawable is 8-bit unorm and what
//! the draw reads takes only `n` values per channel (an 8-bit unorm surface, 256, the scanout among
//! them, and an 8-bit sRGB one too, as the display's view reads it in its unorm twin's format; a
//! 10-bit unorm one, 1024) and is drawn at its own size, so each drawable pixel samples one of its
//! texels, the draw then looks each channel up in a table of every input value
//! (`displayPipeLutFragment`) in place of running the stages at each pixel. The table is `n` × 1
//! pixels of the drawable's format, which the colour's function itself draws, through the very
//! pipeline the pass would use, from a ramp of every value, a texture of the read's format: entry k
//! is what the pass draws for a pixel of value k, so the drawable's bytes are the pass's. The draw
//! that first needs a table draws it into a new one, ahead of its own pass, in its own command
//! buffer, and so does each draw after it until a command buffer that drew it has completed without
//! error: a draw dropped before its commit, or failed on the GPU, never leaves a table undrawn. A
//! new colour, another read or another drawable format makes the table again. A colour with a
//! matrix, a surface of another format or size, or a drawable of another format, take the pass.
//! Where the platform refuses the table's draw at encode, its pass or a command of it ([`Encoded`];
//! on the Vulkan platform, counted where it stopped, and the command buffer still completes), the
//! table holds nothing drawn: that draw takes the colour's pass, and the refusal is kept in the
//! table's place, for its colour, read and drawable format, logged once and counted
//! (`display-table-refused`). Each draw for them takes the pass, and the table is drawn again only
//! for another colour, read or drawable format (or after the device's recovery): no frame goes
//! through a table whose draw was refused.
//!
//! **The import.** The buffer covers the scanout's pages only: the host pages from the one its
//! first row starts in to the one `stride × height` bytes on ends in, kept to the region. It is
//! made at the first draw of a scanout and again only when the guest moves the scanout or changes
//! its size, so the region's other pages stay the guest's alone: an import pins what it covers (the
//! Vulkan platform's does, on every driver), and the region's untouched pages then cost the host
//! nothing (`Region`). While an import is refused the window shows nothing of that scanout, and its
//! draws ask again ("A refused make"). Where an import may write bytes of its pages back as it
//! found them (`ApiPlatform::imports_write_pages`, a Windows host's), the pages are imported as a
//! block the platform knows before `SET_SCANOUT` is answered, so before the guest draws into them
//! ([`KnownScanout`]), and the buffer is a range of that block, with no import of its own, and so
//! is the one of the host's reads. A draw samples the scanout ("Sizes") through a texture over the
//! import's bytes, kept with the import while the scanout keeps its shape and made again after a
//! recovery of the device. The texture reads the bytes in place where the platform holds it so: on
//! the Vulkan platform, on unified memory; on a discrete card the runtime copies them into an image
//! of its own at the head of each submission that reads it, a copy into the runtime's image, not
//! the drawable. The buffer's deallocator holds the region, which keeps the region mapped while a
//! command buffer still reads it: Metal (or the runtime) runs it once the buffer has gone, after
//! the sink, a later import and every command buffer that used it.
//!
//! **A recovered device.** Where the platform recovers the device's GPU (on the Vulkan platform,
//! its lost `VkDevice` made again, `device-recovered`), the textures, pipelines and pooled
//! buffers made before it do not carry the draws' work on: the runtime refuses them on the new
//! device, or reads a `Private` one's contents as zero. So a draw that finds the device's count
//! of recoveries changed since the draws made what they keep lets go of it all (the converter, its
//! pipelines, the colour's buffers and table, and the ramps), and makes each again as it
//! needs it ([`ScanoutDraw::forget_if_recovered`]): the window shows the guest's frames through
//! the display's colour as before the recovery, where the kept objects would otherwise refuse
//! every draw, or draw the colour's table from a zero ramp.
//!
//! **A refused draw.** What a draw reads is the guest's (its scanout's pages, the surface it
//! presented and its format, the display's colour), so a draw runs in a refusal scope of its
//! own ([`ScanoutDraw::scoped`]): a death in it, the platform refusing an encode or a create
//! among them, refuses that draw alone, as the lane refuses a guest op
//! (docs/graphics-kext/design.md, "Guest input the host refuses"). Nothing of it is committed, an
//! encoder it left open is ended on the way ([`Open`]), as Metal asserts at an encoder released
//! without its end, and the window keeps the frame it shows. The presents the draw took are
//! answered at the next refresh, as for a draw that shows nothing, and the next draw is tried as
//! any is. A guest whose picture stands still from then on asks for none, so the window draws again
//! on its own for a while (`reims_vgpu_window::present`, "A frame the display was refused"), where
//! the display has something to show ([`ScanoutDraw::shows_something`]). The first refusal is
//! logged at WARN, later ones at debug.
//!
//! **A refused make.** What a draw makes once and keeps (the converter's
//! functions and buffers, the scanout's import) the platform may refuse for want of
//! memory, which comes back as something is let go of. The refusal is kept for [`ASK_AGAIN`], so
//! a window that draws at every refresh does not ask at each, and the first draw after it asks
//! again: the window shows the guest's frames from then on.
//!
//! **A refused encode.** The platform may refuse a pass or a command of a draw with no death
//! ([`Encoded`]; on the Vulkan platform, counted where it stopped, and the command buffer still
//! completes): the draw's encodes fold each answer into the draw's own ([`fold`]). A frame of the
//! window in which any was refused, the cursor's and the overlay's passes among them, is not
//! presented: nothing of it is committed, and the window keeps its last complete frame, as at a
//! refused draw above; the frame is counted (`display-frame-refused`), the first logged at WARN
//! saying so, and the next frame is drawn and judged afresh. The host's read of the display fails
//! ([`ScanoutDraw::encode_shown`], `read`), as its texture would hold what it held. The colour's
//! table answers for itself (above): a frame whose table's draw was refused takes the colour's
//! pass and is presented.
//!
//! **A frame encoded ahead.** Where the window is behind the screen (`rt_window`'s module doc), its
//! draw encodes while it still waits for its image: a frame each time the display shows something
//! the window has not shown and no frame was encoded of yet ([`ScanoutDraw::encode_until`]). It
//! commits the last one only where the display still shows once the image is there what it showed
//! at the encode: no present, colour, scanout or panel change since ([`ScanoutDraw::still_shown`]).
//! Else, and where nothing was encoded, it encodes the frame then, with no wait after it, so a
//! frame shows what the display showed once its image was there, however long the wait. The rest
//! of what an encode reads is the draw's own for its whole length: the drawable's size, the image's
//! place, the cursor and the overlay, each read by the window's render thread before the draw, and
//! a change of one asks for a draw of its own. The scanout's pixels are read by the GPU as the
//! frame runs, so the guest's writes of them during the wait show whichever encode is drawn. A
//! frame encoded ahead holds its surface's block and no present's answer: a present shown during
//! the wait is answered at the next refresh as with no draw under way, and its answer lets the
//! guest write the surface the frame reads, which is then never committed.
//!
//! **The shown frame's middle row.** Where the filter names [`SHOWN_PIXELS`] at debug, a window's
//! draw of a presented surface copies the middle row of what it drew, inside the image's region,
//! out of the drawable into a shared buffer of its own, in the draw's command buffer after the
//! frame's pass and before the cursor's and the overlay's, and logs it on that target once the
//! draw has finished ([`ScanoutDraw::encode_shown_row`]): the number of the latest present shown
//! when the draw began and how many presents it took (`present::Drawing`), the IOSurface ID shown,
//! the drawable's size, the row, and its pixels, two bits each, four to a byte from its high bits,
//! in hex: 0 black (no channel over 64), 1 white (none under 192), 2 green (green at least 64 and
//! 48 over red and over blue, which takes the flat green of a picture of zeros, about (0, 77, 0)
//! under BT.709 and (0, 135, 0) under BT.601), 3 any other ([`row_classes`]). A harness reads from it which frame
//! of a clip each present showed, and whether the guest's frame showed one at all. A drawable that
//! is not BGRA8, a buffer, encoder or copy the platform refuses, or a draw that did not complete,
//! gives a line that the row was not read. Whether the filter names the target is decided at the
//! first draw: where it does not, a draw reads one flag and makes and encodes nothing of this.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Duration;

use reims_vgpu_graphics::Scanout;
use reims_vgpu_graphics::region::Region;
use reims_vgpu_vulkan::core::host::HostPtr;
use reims_vgpu_vulkan::core::platform::Encoded;
use reims_vgpu_vulkan::core::platform::blit::{BlitCmd, BlitEncoder as _};
use reims_vgpu_vulkan::core::platform::command::{
    CommandBuffer as _, CommandQueue as _, CompletedInfo,
};
use reims_vgpu_vulkan::core::platform::device::GpuDevice as _;
use reims_vgpu_vulkan::core::platform::os::clock::{Clock as _, MonoTime};
use reims_vgpu_vulkan::core::platform::os::vm::HostVm as _;
use reims_vgpu_vulkan::core::platform::render::{RenderCmd, RenderEncoder as _};
use reims_vgpu_vulkan::core::platform::resource::Texture as _;
use reims_vgpu_vulkan::core::platform::types::{
    CommandBufferStatus, MtlOrigin, MtlRegion, MtlSize,
};
use reims_vgpu_vulkan::core::platform::values::{
    AttachmentDesc, PagesAccess, RenderPassDesc, TextureDesc,
};
use reims_vgpu_vulkan::core::platform::{Handle, HostRange, Platform};
use reims_vgpu_vulkan::core::raise::refusals;
use reims_vgpu_vulkan::core::sync::Mutex;
use reims_vgpu_vulkan::core::trace;
use reims_vgpu_vulkan::os::OsVm;
use reims_vgpu_vulkan::swapchain::Frame;
use reims_vgpu_window::{DrawnCursor, DrawnOverlay, ImagePlace, PixelRect};

use reims_vgpu_vulkan::core::platform::resource::Buffer as _;
use reims_vgpu_vulkan::core::platform::types::{MtlScissorRect, MtlViewport};

use self::cursor::CursorPass;
use super::color::DisplayColor;
use super::decode::unkept::Kind;
use super::fault_walk::{HostObject, name_role};
use super::late_frames::{Came, LateFrames};
use super::{DisplayHold, Drawable, DrawnPresents, Presented, Shown};
use crate::platform::{ApiPlatform, ViewImports};
use reims_vgpu_graphics::wire::{
    RGFX_COLOR_MATRIX, RGFX_COLOR_PLANE_GAMMA, RGFX_COLOR_POST_GAMMA, RGFX_COLOR_PRE_GAMMA,
};
use reims_vgpu_vulkan::core::platform::resource::{Library as _, RenderPipeline as _};
use reims_vgpu_vulkan::core::platform::values::{
    ColorAttachmentDesc, FullRenderPipelineDesc, RenderFields, RenderPipelineDesc,
};
use reims_vgpu_vulkan::rt_platform::fault::Role;

mod cursor;

/// The code of a draw of a presented surface that sampled nothing, the platform having refused
/// the display's view of the surface's texture (the module doc, "The display's view"), counted
/// per draw. It also counts a draw of the scanout whose texture over the scanout's pixels the
/// platform refused (the module doc, "Sizes").
pub(crate) const VIEW_REFUSED_CODE: &str = "display-view-refused";
/// The code of a colour's table whose draw the platform refused at encode, kept for its colour,
/// read and drawable format, whose draws take the colour's pass (the module doc, "The colour as
/// a table"), counted once for each.
pub(crate) const TABLE_REFUSED_CODE: &str = "display-table-refused";
/// The code of a frame of the window the platform refused a pass or a command of, which was not
/// presented, the window keeping its last complete frame (the module doc, "A refused encode"),
/// counted per frame.
pub(crate) const FRAME_REFUSED_CODE: &str = "display-frame-refused";

/// `MTLLoadActionDontCare`.
const LOAD_ACTION_DONT_CARE: u32 = 0;
/// `MTLLoadActionLoad`.
const LOAD_ACTION_LOAD: u32 = 1;
/// `MTLLoadActionClear`.
const LOAD_ACTION_CLEAR: u32 = 2;

/// The load action of a render pass that draws over `at` of `texture`, clipped to it: none where
/// `at` covers every pixel of it, which the draw then writes (no fragment function of the
/// display's discards, and none blends), else a clear to black first (the module doc, "Clears").
fn pass_load<P: Platform>(texture: &P::Texture, at: PixelRect) -> u32 {
    let whole = PixelRect {
        x: 0,
        y: 0,
        width: texture.width(),
        height: texture.height(),
    };
    if at == whole && at.width > 0 && at.height > 0 {
        LOAD_ACTION_DONT_CARE
    } else {
        LOAD_ACTION_CLEAR
    }
}

/// The route a draw of what the display shows took, with the frame's size and its place's: what
/// [`ScanoutDraw::note_route`] compares to name each change in a debug line.
type DrawRoute = (&'static str, (u64, u64), (u64, u64));

/// What a graphics display's window sink draws with (the module doc).
pub(crate) struct ScanoutDraw<P: Platform> {
    /// The device the queue and the buffer are on: the platform's default. The host's reads of
    /// the display (`read`), which make their texture on it, read it.
    pub(crate) device: P::Device,
    /// The draw's command queue, of its own: the window's draws put the guest's scanout and
    /// presented surfaces into the window on it, and the host's reads of the display draw on
    /// another.
    pub(crate) queue: P::CommandQueue,
    /// The device's region.
    region: Arc<Region>,
    /// The host's page size, which an import's start and length are multiples of.
    page: u64,
    /// The pages under the scanout last drawn, as a no-copy buffer (the module doc).
    import: Mutex<Option<ScanoutImport<P>>>,
    /// The route the last draw of what the display shows took, with the frame's size and its
    /// place's, for the debug line that names each change ([`Self::note_route`]).
    route: Mutex<Option<DrawRoute>>,
    /// What the window shows.
    shown: Arc<Shown>,
    /// The surface the display pipe shows, if any, in place of the scanout.
    presented: Arc<Presented<P>>,
    /// The device's recoveries ([`GpuDevice::recoveries`]) when the objects below were made: a
    /// draw that finds the count changed makes them again ([`Self::forget_if_recovered`]).
    ///
    /// [`GpuDevice::recoveries`]: reims_vgpu_vulkan::core::platform::device::GpuDevice::recoveries
    made_at: AtomicU64,
    /// The display's functions and pipelines and the strip's two buffers, made at the first draw
    /// that samples what the display shows.
    converter: Kept<Converter<P>>,
    /// The colour's buffers, made for the colour of that count of changes.
    color_buffers: Mutex<Option<(u64, ColorBuffers<P>)>>,
    /// The colour's table last drawn (the module doc).
    color_table: Mutex<Option<ColorTable<P>>>,
    /// The ramps the tables are drawn from, by pixel format, made at their first use.
    ramps: Mutex<Vec<(u64, P::Texture)>>,
    /// What draws the guest's cursor where the window draws it (`cursor`): its glyph's
    /// texture, made at its first use.
    cursor: Mutex<CursorPass<P>>,
    /// What draws the window's overlay (the module doc): its image's texture, made at its first
    /// use.
    overlay: Mutex<CursorPass<P>>,
    /// For the tests: every colour takes the pass, with no table.
    #[cfg(test)]
    tables_off: AtomicBool,
    /// The platform, whose render pass descriptors clear the drawable. The last field: where it is
    /// the platform's last hold, the platform's drop waits for the device's handles to go, and
    /// those above would go only after it.
    platform: Arc<P>,
}

/// A frame of the window encoded while it waits for its image (the module doc, "A frame encoded
/// ahead"). Its command buffer, which uses the image's texture, may be committed only once the
/// image is there (`reims_vgpu_vulkan::rt_platform::swapchain`'s module doc, "Recording before the
/// image is there"), so nothing but [`ScanoutDraw::still_shown`] gives it out, for the image's
/// [`Frame`].
pub(crate) struct Ahead<P: Platform> {
    /// The frame's command buffer.
    command_buffer: P::CommandBuffer,
    /// The hold of the block of the surface it reads, where it reads one.
    hold: Option<Arc<DisplayHold>>,
    /// What the display showed as its encode began.
    showed: Showing,
    /// How long its encode took, in nanoseconds.
    took: u64,
}

impl<P: Platform> Ahead<P> {
    /// What the display showed as its encode began.
    pub(crate) fn showed(&self) -> Showing {
        self.showed
    }

    /// How long its encode took, in nanoseconds.
    pub(crate) fn took(&self) -> u64 {
        self.took
    }
}

/// What a display shows at one moment, by the counts of its changes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Showing {
    /// The number of the latest present shown.
    latest: Option<u64>,
    /// The changes of the surface and the colour ([`Presented::changes`]).
    presented: u64,
    /// The changes of the scanout and the panel ([`Shown::changes`]).
    shown: u64,
}

/// An encoder a draw holds open, ended by [`Open::end`]. One a death in the draw unwinds past
/// (the draw's scope takes the death, [`ScanoutDraw::scoped`]) is ended as the unwind drops it, in
/// a refusal scope of its own: Metal asserts at an encoder released without its end, and the
/// command buffer it encodes into is never committed.
pub(super) struct Open<E> {
    /// The encoder, until it is ended.
    encoder: Option<E>,
    /// Its end: `endEncoding`.
    end: fn(&E),
}

impl<E> Open<E> {
    /// `encoder`, open, which `end` ends.
    pub(super) fn new(encoder: E, end: fn(&E)) -> Open<E> {
        Open {
            encoder: Some(encoder),
            end,
        }
    }

    /// The encoder, set from [`Open::new`] until [`Open::end`] or the drop takes it.
    pub(super) fn get(&self) -> &E {
        match &self.encoder {
            Some(encoder) => encoder,
            None => unreachable!("an encoder is open until it is taken"),
        }
    }

    /// Ends the encoder.
    pub(super) fn end(mut self) {
        if let Some(encoder) = self.encoder.take() {
            (self.end)(&encoder);
        }
    }
}

impl<E> Drop for Open<E> {
    fn drop(&mut self) {
        if let Some(encoder) = self.encoder.take() {
            let end = self.end;
            if let Err(refusal) = refusals::refusing(|| end(&encoder)) {
                log::debug!("the end of a refused draw's encoder was refused too: {refusal}");
            }
        }
    }
}

/// A render encoder's end.
fn end_render<P: Platform>(encoder: &P::RenderEncoder) {
    encoder.encode(RenderCmd::EndEncoding).go_on();
}

/// Folds `encoded`, the platform's answer to a pass or a command of a draw, into `recorded`, the
/// draw's: refused once any is (the module doc, "A refused encode").
fn fold(recorded: &mut Encoded, encoded: Encoded) {
    if !encoded.recorded() {
        *recorded = Encoded::REFUSED;
    }
}

/// A frame of the window the platform refused a pass or a command of: not presented, the window
/// keeping its last complete frame, counted ([`FRAME_REFUSED_CODE`]) and logged (the module doc,
/// "A refused encode"); `None`, as a draw that shows nothing answers.
fn frame_refused<T>() -> Option<T> {
    reims_vgpu_vulkan::counted_warn!(
        FRAME_REFUSED_CODE,
        "the platform refused a pass or a command of a frame of the window: the window holds its \
         last complete frame, and draws the next afresh"
    );
    None
}

/// A blit encoder's end.
pub(super) fn end_blit<P: Platform>(encoder: &P::BlitEncoder) {
    encoder.encode(BlitCmd::EndEncoding).go_on();
}

/// How long a draw goes without asking again for what the platform refused it (the module doc, "A
/// refused make").
const ASK_AGAIN: Duration = Duration::from_secs(1);

/// Whether a draw asks for what the platform refused at `refused`, if it did, at `now`.
fn asks_again(refused: Option<MonoTime>, now: impl FnOnce() -> MonoTime) -> bool {
    refused.is_none_or(|at| now().saturating_duration_since(at) >= ASK_AGAIN)
}

/// An object a draw makes at its first use and keeps for the next draws, made again after the
/// device's recovery ([`ScanoutDraw::forget_if_recovered`]).
struct Kept<T>(Mutex<Held<T>>);

/// What a [`Kept`] holds.
enum Held<T> {
    /// Nothing asked for yet.
    Nothing,
    /// The object.
    Made(Arc<T>),
    /// When the platform last refused it (the module doc, "A refused make").
    Refused(MonoTime),
}

impl<T> Kept<T> {
    /// Nothing made yet.
    fn new() -> Kept<T> {
        Kept(Mutex::new(Held::Nothing))
    }

    /// The object, made by `make` at the first call since the last [`Kept::forget`], and at the
    /// first [`ASK_AGAIN`] after a `make` that answered none; `None` where it is refused. `now`
    /// is the platform's clock, read only about a refusal.
    fn get_or_make(
        &self,
        now: impl Fn() -> MonoTime,
        make: impl FnOnce() -> Option<T>,
    ) -> Option<Arc<T>> {
        let mut kept = self.0.lock();
        let refused = match &*kept {
            Held::Made(made) => return Some(Arc::clone(made)),
            Held::Refused(at) => Some(*at),
            Held::Nothing => None,
        };
        if !asks_again(refused, &now) {
            return None;
        }
        let made = make().map(Arc::new);
        *kept = match &made {
            Some(made) => Held::Made(Arc::clone(made)),
            None => Held::Refused(now()),
        };
        made
    }

    /// Lets go of the object, or of the refusal: the next [`Kept::get_or_make`] makes it again.
    fn forget(&self) {
        *self.0.lock() = Held::Nothing;
    }
}

/// The colour's table last drawn (the module doc): what it is for, the colour's count of
/// changes, and the pixel formats of what it reads and of the drawable; then the table and whether a command
/// buffer that drew it has completed, or `None` where the platform refused its draw at encode,
/// kept for what it is for.
struct ColorTable<P: Platform> {
    made_for: (u64, u64, u64),
    made: Option<(P::Texture, Arc<AtomicBool>)>,
}

/// The colour's buffers (the module doc): the properties, `displayPipeColorFragment`'s buffer 0
/// (the matrix's rows, then each stage's entry count), and the three gamma stages' tables, its
/// buffers 1 to 3 (an empty stage's a buffer of one zero entry).
struct ColorBuffers<P: Platform> {
    properties: P::Buffer,
    tables: [P::Buffer; 3],
}

impl<P: Platform> ColorBuffers<P> {
    /// The same buffers, retained again.
    fn clone_refs(&self) -> ColorBuffers<P> {
        ColorBuffers {
            properties: self.properties.clone_ref(),
            tables: self.tables.each_ref().map(|b| b.clone_ref()),
        }
    }
}

/// The drawables' pixel formats a colour's table is drawn in: `MTLPixelFormatRGBA8Unorm` and
/// `MTLPixelFormatBGRA8Unorm`, whose bytes a draw reads back as it wrote them.
const TABLE_DRAWABLES: [u64; 2] = [70, 80];
/// `MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget`, and storage mode private: a table.
const TABLE_USAGE: u64 = 0x1 | 0x4;
const PRIVATE: u64 = 0x20;
/// `MTLTextureUsageShaderRead`: a ramp.
const RAMP_USAGE: u64 = 0x1;

/// The bytes of a ramp's pixel of value `k` in every channel.
type RampPixel = fn(u32) -> [u8; 4];

/// The values each channel of a surface of pixel format `format` takes, where it is one a table
/// can carry: `MTLPixelFormatRGBA8Unorm` (70) and `BGRA8Unorm` (80), 256; `RGB10A2Unorm` (90) and
/// `BGR10A2Unorm` (94), 1024; with the bytes of a ramp's pixel of value `k` in every channel. An
/// sRGB or float format samples to values off the n-step grid, and takes the pass.
fn table_values(format: u64) -> Option<(u64, RampPixel)> {
    match format {
        70 | 80 => Some((256, |k| {
            let k = u8::try_from(k).unwrap_or(u8::MAX);
            [k, k, k, u8::MAX]
        })),
        90 | 94 => Some((1024, |k| {
            let k = k.min(1023);
            (k | (k << 10) | (k << 20) | (3 << 30)).to_le_bytes()
        })),
        _ => None,
    }
}

/// The region's pages under a scanout, imported (the module doc).
pub(crate) struct ScanoutImport<P: Platform> {
    /// The first page's offset in the region.
    pub(crate) start: u64,
    /// The pages' length in bytes.
    pub(crate) length: u64,
    /// The pages as a no-copy buffer; `None` where the platform refused them.
    pub(crate) buffer: Option<P::Buffer>,
    /// When it refused them, for the draw that asks again (the module doc, "A refused make").
    refused: Option<MonoTime>,
    /// A texture over the buffer's bytes of the scanout it was made for, which a draw that
    /// samples the scanout reads (the module doc, "Sizes"); made at the first such draw.
    texture: Option<(Scanout, P::Texture)>,
}

/// The scanout's pixel format, `MTLPixelFormatBGRA8Unorm` (`kIO32BGRAPixelFormat`'s bytes).
const SCANOUT_FORMAT: u64 = 80;
/// `MTLTextureUsageShaderRead`: a texture over the scanout's pixels is only sampled.
const SCANOUT_TEXTURE_USAGE: u64 = 0x1;
/// The resource options of the scanout's import and of a texture over it:
/// `MTLResourceStorageModeShared`, the CPU's pages.
const IMPORT_OPTIONS: u64 = 0;

/// What a pass of the display draws, and so the pipeline it takes ([`Converter::pipeline`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Drawn {
    /// What the display shows, through no colour.
    Frame,
    /// The same of a frame drawn at under half its size, averaged over each pixel (the module doc,
    /// "Sizes").
    FrameAverage,
    /// What it shows, through the display pipe's colour.
    Color,
    /// The same of a frame drawn at under half its size.
    ColorAverage,
    /// What it shows, through the colour's table.
    Table,
    /// The guest's cursor, over the frame.
    Cursor,
    /// The window's overlay, over that.
    Overlay,
}

impl Drawn {
    /// Its pipelines' label.
    fn label(self) -> &'static str {
        match self {
            Drawn::Frame => "reims-vgpu.display-present",
            Drawn::FrameAverage => "reims-vgpu.display-present-average",
            Drawn::ColorAverage => "reims-vgpu.display-pipe-color-average",
            Drawn::Color | Drawn::Table => "reims-vgpu.display-pipe-color",
            Drawn::Cursor => "reims-vgpu.display-cursor",
            Drawn::Overlay => "reims-vgpu.display-overlay",
        }
    }
}

/// The display's functions in the platform's shader library: the vertex function every pipeline
/// of the display takes, and its fragment functions, a frame's (and the cursor's and the
/// overlay's), the colour's and its table's, then the frame's and the colour's of a frame drawn at
/// under half its size.
const VERTEX: &str = "displayPresentVertex";
const FRAGMENTS: [&str; 5] = [
    "displayPresentFragment",
    "displayPipeColorFragment",
    "displayPipeLutFragment",
    "displayPresentAverageFragment",
    "displayPipeColorAverageFragment",
];

/// Whether `frame` has more than two texels to a pixel of its place `at` across or down, and so is
/// averaged over each of them (the module doc, "Sizes").
fn under_half<P: Platform>(frame: &P::Texture, at: PixelRect) -> bool {
    frame.width() > at.width.saturating_mul(2) || frame.height() > at.height.saturating_mul(2)
}

/// A pipeline of the display, by what it draws and the drawable's pixel format.
type MadePipeline<P> = ((Drawn, u64), <P as Platform>::RenderPipeline);

/// What the display's passes draw with: the pipelines, and the full-viewport strip they draw
/// (positions at vertex buffer 0, texture coordinates at 1).
struct Converter<P: Platform> {
    /// [`VERTEX`].
    vertex: P::Function,
    /// [`FRAGMENTS`].
    fragments: [P::Function; 5],
    /// The pipelines made so far.
    pipelines: Mutex<Vec<MadePipeline<P>>>,
    /// The strip's positions, float4 × 4.
    positions: P::Buffer,
    /// Its texture coordinates, float2 × 4, the surface's top row at the top.
    coordinates: P::Buffer,
}

impl<P: Platform> Converter<P> {
    /// The pipeline on `device` that draws `drawn` into a drawable of `format`, made and kept at
    /// its first use, in both of its steps, its creation and its finish
    /// ([`finish`](reims_vgpu_vulkan::core::platform::resource::RenderPipeline::finish)), so the
    /// draw that asked makes nothing more. `None`, nothing kept, where the platform refuses either.
    fn pipeline(&self, device: &P::Device, drawn: Drawn, format: u64) -> Option<P::RenderPipeline> {
        let mut pipelines = self.pipelines.lock();
        if let Some((_, pipeline)) = pipelines.iter().find(|(key, _)| *key == (drawn, format)) {
            return Some(pipeline.clone_ref());
        }
        let label = Some(drawn.label());
        let [frame, color, table, frame_average, color_average] = &self.fragments;
        let plain = |fragment| {
            device.new_render_pipeline_state(&RenderPipelineDesc {
                label,
                vertex: &self.vertex,
                fragment,
                color0_pixel_format: format,
                resource_index: None,
            })
        };
        let made = match drawn {
            Drawn::Frame => plain(frame),
            Drawn::FrameAverage => plain(frame_average),
            Drawn::Color => plain(color),
            Drawn::ColorAverage => plain(color_average),
            Drawn::Table => plain(table),
            Drawn::Cursor | Drawn::Overlay => {
                device.new_render_pipeline_state_full(&FullRenderPipelineDesc {
                    label,
                    fields: RenderFields {
                        colors: vec![(0, over(format))],
                        ..RenderFields::default()
                    },
                    ..FullRenderPipelineDesc::new(&self.vertex, Some(frame))
                })
            }
        };
        let made = made.ok().flatten().filter(|p| p.finish().is_ok())?;
        pipelines.push(((drawn, format), made.clone_ref()));
        Some(made)
    }
}

/// A colour attachment of `pixel_format` that blends each fragment, its colour premultiplied,
/// over the target by its alpha: both source factors `one` (1), both destination factors
/// `oneMinusSourceAlpha` (5).
fn over(pixel_format: u64) -> ColorAttachmentDesc {
    ColorAttachmentDesc {
        pixel_format,
        blending_enabled: true,
        source_rgb_blend_factor: 1,
        destination_rgb_blend_factor: 5,
        source_alpha_blend_factor: 1,
        destination_alpha_blend_factor: 5,
        ..ColorAttachmentDesc::default()
    }
}

/// What a display's pass draws ([`ScanoutDraw::strip_pass`]): the converter's strip, by a
/// pipeline.
struct Strip<'a, P: Platform> {
    converter: &'a Converter<P>,
    pipeline: &'a P::RenderPipeline,
    /// The binds of the pipeline's fragment function, in their order.
    binds: Vec<RenderCmd<'a, P>>,
}

/// The strip's positions and texture coordinates.
const STRIP_POSITIONS: [f32; 16] = [
    -1.0, -1.0, 0.0, 1.0, -1.0, 1.0, 0.0, 1.0, 1.0, -1.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0,
];
const STRIP_COORDINATES: [f32; 8] = [0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0];
/// `MTLPrimitiveTypeTriangleStrip`.
const TRIANGLE_STRIP: u64 = 4;

/// `MTLPixelFormatBGRA8Unorm` and its sRGB form: the drawables whose middle row the shown
/// frame's log reads, 4 bytes a pixel in BGRA order.
const BGRA8_FORMATS: [u64; 2] = [80, 81];

/// The target of the shown frame's middle-row lines, at debug, which the filter names to turn
/// them on (the module doc, "The shown frame's middle row").
pub(crate) const SHOWN_PIXELS: &str = "reims_vgpu::graphics::shown_pixels";

/// Whether the window's draws read the shown frame's middle row: where the filter names
/// [`SHOWN_PIXELS`] at debug and its lines are written, decided at the first draw (the module
/// doc, "The shown frame's middle row").
fn shown_pixels_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    #[cfg(test)]
    if SHOWN_PIXELS_FORCED.load(Ordering::Relaxed) {
        return true;
    }
    *ON.get_or_init(|| {
        reims_vgpu_vulkan::core::logging::names(SHOWN_PIXELS, log::Level::Debug)
            && log::log_enabled!(target: SHOWN_PIXELS, log::Level::Debug)
    })
}

/// The tests' switch of [`shown_pixels_on`], which the filter they run under never names.
#[cfg(test)]
static SHOWN_PIXELS_FORCED: AtomicBool = AtomicBool::new(false);

/// Each pixel of `row`, B, G, R and A bytes, as two bits, four to a byte from its high bits, in
/// hex: 0 black (no channel over 64), 1 white (none under 192), 2 green (green at least 64 and 48
/// over red and over blue), 3 any other, tested in that order. A last byte of fewer than four
/// pixels is padded with 0.
fn row_classes(row: &[u8]) -> String {
    use std::fmt::Write as _;
    let class = |&[b, g, r, _]: &[u8; 4]| -> u8 {
        if r.max(g).max(b) <= 64 {
            0
        } else if r.min(g).min(b) >= 192 {
            1
        } else if g >= 64 && g >= r.saturating_add(48) && g >= b.saturating_add(48) {
            2
        } else {
            3
        }
    };
    let (pixels, _) = row.as_chunks::<4>();
    let mut out = String::with_capacity(pixels.len().div_ceil(4) * 2);
    for four in pixels.chunks(4) {
        let byte = (four.iter().zip([6u8, 4, 2, 0]))
            .fold(0u8, |byte, (pixel, shift)| byte | (class(pixel) << shift));
        let _ = write!(out, "{byte:02x}");
    }
    out
}

/// The pages of `region` that hold `scanout`'s pixels, kept to the region: the first's offset and
/// their length, each a multiple of `page`, the host's page size (the module doc, "The import").
fn scanout_pages(region: &Region, page: u64, scanout: &Scanout) -> (u64, u64) {
    let size = region.size();
    let end = scanout
        .offset
        .saturating_add(u64::from(scanout.stride) * u64::from(scanout.height));
    let start = scanout.offset.min(size) & !(page - 1);
    let length = end
        .checked_next_multiple_of(page)
        .unwrap_or(u64::MAX)
        .min(size)
        .saturating_sub(start);
    (start, length)
}

/// A display's scanout imported as a block the platform knows, on a platform whose imports may
/// write bytes of their pages back as they found them ([`ApiPlatform::imports_write_pages`]): the
/// device's screen imports it at `SET_SCANOUT`, before the answer the guest waits for ahead of
/// drawing into the scanout, so no such write takes one of the guest's back. Every no-copy buffer
/// over the pages after that (the window's draw's, the host's reads', the guest's own) is a range
/// of the block. It is kept until a scanout it does not cover, or the device's end. A scanout
/// that grows imports the pages of the one before it again, while the guest may still draw into
/// that one; it draws the whole of the new one after the answer.
pub(crate) struct KnownScanout<P: Platform> {
    platform: Arc<P>,
    region: Arc<Region>,
    /// What imports the pages.
    imports: ViewImports<P>,
    /// The pages imported last.
    held: Mutex<Option<KnownPages>>,
}

/// The pages a [`KnownScanout`] holds imported, which the platform forgets as this goes.
struct KnownPages {
    /// The first page's offset in the region.
    start: u64,
    /// Their length.
    length: u64,
    /// What forgets the block.
    forget: Option<Box<dyn FnOnce() + Send>>,
}

impl KnownPages {
    /// Whether they hold the `length` bytes at `start` in the region.
    fn cover(&self, start: u64, length: u64) -> bool {
        self.start <= start && start + length <= self.start + self.length
    }
}

impl Drop for KnownPages {
    fn drop(&mut self) {
        if let Some(forget) = self.forget.take() {
            forget();
        }
    }
}

impl<P: ApiPlatform> KnownScanout<P> {
    /// What imports a display's scanouts in `region`; `None` on a platform whose imports write
    /// nothing, or that knows no import as a block.
    pub(crate) fn new(platform: &Arc<P>, region: &Arc<Region>) -> Option<KnownScanout<P>> {
        if !platform.imports_write_pages() {
            return None;
        }
        Some(KnownScanout {
            platform: Arc::clone(platform),
            region: Arc::clone(region),
            imports: platform.view_imports()?,
            held: Mutex::new(None),
        })
    }

    /// Imports `scanout`'s pages where the pages held do not cover them, and lets go of those
    /// then. Pages the platform refuses are left to the draw, which asks for them itself and says
    /// so.
    pub(crate) fn import(&self, scanout: &Scanout) {
        let (start, length) = scanout_pages(&self.region, OsVm::new().page_size(), scanout);
        let mut held = self.held.lock();
        let covered = held.as_ref().is_some_and(|h| h.cover(start, length));
        if length == 0 || covered {
            return;
        }
        let Some(device) = self.platform.metal_device(None) else {
            return;
        };
        let keep = Arc::clone(&self.region);
        // SAFETY: the pages lie inside the region (`scanout_pages`), which is mapped from its
        // making until its last reference goes, and the import holds one until it is freed.
        let first = HostPtr::from_ptr(unsafe { self.region.base().add(start as usize) });
        let then = Box::new(move || drop(keep));
        let known = Kind::Scanout
            .making(|| (self.imports)(&device, first, length, PagesAccess::Writable, then));
        if let Some((_, forget, _)) = known {
            *held = Some(KnownPages {
                start,
                length,
                forget: Some(forget),
            });
        }
    }
}

impl<P: ApiPlatform> ScanoutDraw<P> {
    /// The draw over `region` on `platform`'s default device, sharing `shown` with the window's
    /// screen; `None` where the platform has no device, or refuses a queue. It imports nothing
    /// until it draws a scanout.
    pub(crate) fn new(
        platform: Arc<P>,
        region: &Arc<Region>,
        shown: &Arc<Shown>,
        presented: &Arc<Presented<P>>,
    ) -> Option<ScanoutDraw<P>> {
        let device = platform.metal_device(None)?;
        let queue = device.new_command_queue()?;
        Some(Self::made(
            platform, device, queue, region, shown, presented,
        ))
    }

    /// The draw on `device` and its `queue`.
    fn made(
        platform: Arc<P>,
        device: P::Device,
        queue: P::CommandQueue,
        region: &Arc<Region>,
        shown: &Arc<Shown>,
        presented: &Arc<Presented<P>>,
    ) -> ScanoutDraw<P> {
        let page = OsVm::new().page_size();
        let made_at = AtomicU64::new(device.recoveries());
        ScanoutDraw {
            platform,
            device,
            queue,
            region: Arc::clone(region),
            page,
            import: Mutex::new(None),
            route: Mutex::new(None),
            shown: Arc::clone(shown),
            presented: Arc::clone(presented),
            made_at,
            converter: Kept::new(),
            color_buffers: Mutex::default(),
            color_table: Mutex::new(None),
            ramps: Mutex::default(),
            cursor: Mutex::new(CursorPass::cursor()),
            overlay: Mutex::new(CursorPass::overlay()),
            #[cfg(test)]
            tables_off: AtomicBool::new(false),
        }
    }

    /// For the tests: every colour takes the pass from now on, with no table.
    #[cfg(test)]
    pub(crate) fn without_tables(&self) {
        self.tables_off.store(true, Ordering::Relaxed);
    }

    /// Lets go of the objects the draws made and keep (the converter, its pipelines, the
    /// colour's buffers and table, the ramps, the texture over the scanout's import, and the
    /// cursor's and the overlay's textures) where the device recovered since they were made ([`GpuDevice::recoveries`], the module
    /// doc, "A recovered device"): the next draw that needs one makes it again on the device's
    /// new GPU device. The scanout's import is a no-copy buffer over the region's pages, which a
    /// recovery carries.
    ///
    /// [`GpuDevice::recoveries`]: reims_vgpu_vulkan::core::platform::device::GpuDevice::recoveries
    fn forget_if_recovered(&self) {
        let recoveries = self.device.recoveries();
        if self.made_at.swap(recoveries, Ordering::AcqRel) == recoveries {
            return;
        }
        log::info!(
            "the device recovered: the display's draws make their pipelines, buffers, tables, \
             ramps, cursor and overlay again"
        );
        self.converter.forget();
        *self.color_buffers.lock() = None;
        *self.color_table.lock() = None;
        self.ramps.lock().clear();
        if let Some(import) = self.import.lock().as_mut() {
            import.texture = None;
        }
        *self.cursor.lock() = CursorPass::cursor();
        *self.overlay.lock() = CursorPass::overlay();
    }

    /// Runs `draw`, a draw of the display, in a refusal scope (the module doc, "A refused draw"):
    /// what it answers, or `None` where a death in it refused it there, logged. It runs on a
    /// window's drawing thread or inside the host's read of the display, neither of which the
    /// host's raise is named for: a release a hold it lets go of answers is posted, and raised
    /// for, by the control thread (`reims_vgpu_graphics::raise_elsewhere`).
    pub(crate) fn scoped<T>(&self, draw: impl FnOnce() -> Option<T>) -> Option<T> {
        match reims_vgpu_graphics::raise_elsewhere(|| refusals::refusing(draw)) {
            Ok(drawn) => drawn,
            Err(refusal) => {
                // Once per kind of refusal; later ones at debug, counted (`core::logging`).
                log::warn!(
                    kind:% = refusal;
                    "a draw of the display was refused, and the window keeps the frame it shows: \
                     {refusal}"
                );
                None
            }
        }
    }

    /// The platform's clock, which a refused make is asked again by.
    fn now(&self) -> MonoTime {
        self.platform.clock().now_mono()
    }

    /// The buffer over `scanout`'s pages and where its first row starts in it, imported where
    /// the last import covers other pages or was refused a while ago (the module doc); `None`
    /// where the platform refuses them.
    pub(crate) fn scanout_buffer(&self, scanout: &Scanout) -> Option<(P::Buffer, u64)> {
        let (start, length) = scanout_pages(&self.region, self.page, scanout);
        let first = scanout.offset.min(self.region.size());
        let mut import = self.import.lock();
        let kept = import.as_ref().is_some_and(|i| {
            (i.start, i.length) == (start, length)
                && (i.buffer.is_some() || !asks_again(i.refused, || self.now()))
        });
        if !kept {
            let buffer = self.import_pages(start, length);
            *import = Some(ScanoutImport {
                start,
                length,
                refused: buffer.is_none().then(|| self.now()),
                buffer,
                texture: None,
            });
        }
        let buffer = import.as_ref()?.buffer.as_ref()?.clone_ref();
        Some((buffer, first - start))
    }

    /// A texture over `scanout`'s pixels in its pages' import, for a draw that samples it (the
    /// module doc, "Sizes"): BGRA8, `stride` bytes a row, from where its first row starts, in
    /// place. Made at the first such draw of the scanout and kept with the import; `None`, with
    /// the refusal counted and logged as the display's refused view is, where the platform
    /// refuses the pages or the texture.
    fn scanout_texture(&self, scanout: &Scanout) -> Option<P::Texture> {
        let (buffer, offset) = self.scanout_buffer(scanout)?;
        let mut import = self.import.lock();
        let import = import.as_mut()?;
        if let Some((made_for, texture)) = &import.texture
            && made_for == scanout
        {
            return Some(texture.clone_ref());
        }
        import.texture = None;
        let descriptor = self.platform.texture_descriptor(&TextureDesc {
            pixel_format: SCANOUT_FORMAT,
            width: u64::from(scanout.width),
            height: u64::from(scanout.height),
            usage: SCANOUT_TEXTURE_USAGE,
            resource_options: Some(IMPORT_OPTIONS),
            ..TextureDesc::default()
        });
        let made = buffer.new_texture(&descriptor, offset, u64::from(scanout.stride));
        let Some(texture) = made else {
            reims_vgpu_vulkan::counted_warn!(
                VIEW_REFUSED_CODE,
                "the platform refused a texture over the scanout's pixels ({}x{}, {} bytes a row, \
                 at 0x{:x} in the region): the window keeps the frame it shows",
                scanout.width,
                scanout.height,
                scanout.stride,
                scanout.offset
            );
            return None;
        };
        import.texture = Some((*scanout, texture.clone_ref()));
        Some(texture)
    }

    /// The texture over the scanout's pixels that a pass samples, with the scanout it was made
    /// for, as the draw keeps it with its import (for the tests).
    #[cfg(test)]
    pub(crate) fn scanout_read(&self) -> Option<(Scanout, P::Texture)> {
        let import = self.import.lock();
        let (scanout, texture) = import.as_ref()?.texture.as_ref()?;
        Some((*scanout, texture.clone_ref()))
    }

    /// The `length` bytes of the region at `start` as a no-copy buffer; `None`, logged, where
    /// the platform refuses them.
    fn import_pages(&self, start: u64, length: u64) -> Option<P::Buffer> {
        if length == 0 {
            return None;
        }
        let keep = Arc::clone(&self.region);
        // SAFETY: the pages lie inside the region (`scanout_pages` keeps them to it), which is
        // mapped from its making until its last reference goes, and the deallocator holds one
        // until the platform runs it, once the buffer has gone.
        let bytes = unsafe {
            HostRange::new(
                HostPtr::from_ptr(self.region.base().add(start as usize)),
                length,
            )
        };
        let buffer = Kind::Scanout.making(|| {
            self.device.new_buffer_over_host_memory(
                bytes,
                IMPORT_OPTIONS,
                Some(Box::new(move || drop(keep))),
            )
        });
        match &buffer {
            // A lost device's lines name it so (`fault_walk::name_role`).
            Some(buffer) => name_role::<P>(Role::ScanoutImport, HostObject::Buffer(buffer)),
            // Once; later ones at debug (`core::logging`).
            None => log::warn!(
                kind:% = "the scanout's pages refused";
                "the platform refused the scanout's pages (0x{length:x} bytes at 0x{start:x} in \
                 the region): the window shows nothing of this scanout until a later draw is \
                 given them"
            ),
        }
        buffer
    }

    /// The window's render thread draws into a drawable of `size` pixels, `scale` of them a
    /// point: the window's size, which the display offers the guest, and its screen's scale,
    /// which it tells the guest.
    pub(crate) fn drawn(&self, size: (u64, u64), scale: f64) {
        self.shown.drawn(Drawable {
            pixels: size,
            scale,
        });
    }

    /// A refresh of the device's display, in nanoseconds; 0 before its first.
    pub(crate) fn refresh(&self) -> u64 {
        let refresh = self.presented.answers.refresh_period().unwrap_or_default();
        u64::try_from(refresh.as_nanos()).unwrap_or(u64::MAX)
    }

    /// The late frames of the display's window ([`super::late_frames`]).
    pub(crate) fn late(&self) -> &LateFrames {
        &self.presented.late
    }

    /// When the presents a frame of the window's shows first came and were shown, the frame showing
    /// present `latest` ([`super::present::PresentAnswers::fresh`]), on rt's host clock: the first of
    /// them, then the last. Asked once a frame, once it is presented.
    pub(crate) fn fresh(&self, latest: u64) -> Option<[Came; 2]> {
        let fresh = self.presented.answers.fresh(latest)?;
        // The presents' clock is the platform's, which counts a sleep of the host's.
        let now = trace::now();
        Some([fresh.first, fresh.last].map(|ago| {
            let [taken, shown] = ago
                .map(|ago| now.saturating_sub(u64::try_from(ago.as_nanos()).unwrap_or(u64::MAX)));
            Came { taken, shown }
        }))
    }

    /// A refresh of the window's screen in nanoseconds, as the window was told of it, or 60 Hz;
    /// 0 where the display has no window.
    pub(crate) fn screen_refresh(&self) -> u64 {
        let window = self.presented.window.lock().clone();
        window.map_or(0, |window| {
            u64::try_from(window.refresh().as_nanos()).unwrap_or(u64::MAX)
        })
    }

    /// A command buffer of the sink's queue with what the display shows drawn into `texture` at
    /// `place` by render passes alone (the module doc), not committed, and the presents it shows,
    /// which the caller hands it before its commit ([`DrawnPresents::after`]); `None`, with nothing
    /// encoded, where the guest has no scanout or the queue gives no command buffer. The presents
    /// the draw shows are those made so far, whatever it draws: where it shows the scanout in place
    /// of a surface it cannot draw, or nothing, they are answered at the next refresh, so the
    /// guest's compositor does not wait on a window that cannot show them.
    ///
    /// Where the window draws the guest's cursor itself (`cursor`, the guest moving it on its
    /// own), `cursor` is drawn over what the display shows, in a pass of its own after it
    /// ([`Self::encode_cursor`]); never while the display's panel is off. Where the window shows
    /// an overlay, `overlay` is drawn over all of it, the panel off too, and over black where the
    /// display has nothing to draw ([`Self::encode_overlay`], the module doc).
    ///
    /// It runs in the draw's refusal scope ([`Self::scoped`]): `None` too where a death in it
    /// refused it, nothing committed, and its presents are answered at the next refresh. So it is
    /// where the platform refused a pass or a command of it with no death, counted (the module
    /// doc, "A refused encode"): the window keeps its last complete frame.
    pub(crate) fn encode(
        &self,
        texture: &P::Texture,
        place: impl Into<ImagePlace>,
        cursor: Option<&DrawnCursor>,
        overlay: Option<&DrawnOverlay>,
    ) -> Option<(P::CommandBuffer, DrawnPresents<P>)> {
        self.scoped(|| {
            let presents = self.presented.drawn();
            let latest = presents.latest();
            let (command_buffer, hold) =
                self.encode_frame(texture, place.into(), cursor, overlay, latest)?;
            Some((command_buffer, presents.over(hold)))
        })
    }

    /// The frame [`Self::encode`] would draw now, encoded while the window waits for its image
    /// (the module doc, "A frame encoded ahead"): it takes no present and holds no answer, and is
    /// to be committed only as [`Self::still_shown`] answers it. `None` where `encode` would
    /// answer it.
    pub(crate) fn encode_ahead(
        &self,
        texture: &P::Texture,
        place: impl Into<ImagePlace>,
        cursor: Option<&DrawnCursor>,
        overlay: Option<&DrawnOverlay>,
    ) -> Option<Ahead<P>> {
        self.scoped(|| {
            let began = trace::now();
            // Before the encode reads any of it: a change during the encode counts as one since.
            let latest = self.presented.answers.ahead();
            let showed = self.showing();
            let (command_buffer, hold) =
                self.encode_frame(texture, place.into(), cursor, overlay, latest)?;
            Some(Ahead {
                command_buffer,
                hold,
                showed,
                took: trace::now().saturating_sub(began),
            })
        })
    }

    /// The last frame `encode` ([`Self::encode_ahead`]) made of what the display showed until
    /// `there` answered that the wait for the image is over: one each time the display shows
    /// something else than `showed`, the window's last frame, and than the frame encoded before
    /// (the module doc, "A frame encoded ahead"). `there` waits a little each time it is asked.
    /// `None` where the display showed nothing new.
    pub(crate) fn encode_until(
        &self,
        showed: Option<Showing>,
        encode: impl Fn() -> Option<Ahead<P>>,
        mut there: impl FnMut() -> bool,
    ) -> Option<Ahead<P>> {
        let (mut encoded, mut ahead) = (showed, None);
        loop {
            self.show_behind();
            let showing = self.showing();
            if encoded != Some(showing) {
                ahead = encode();
                encoded = Some(showing);
            }
            if there() {
                return ahead;
            }
        }
    }

    /// `ahead`'s frame as [`Self::encode`] answers it, its presents taken now, where the display
    /// still shows what it showed as `ahead` was encoded; `ahead` again, nothing taken, where a
    /// present, the colour, the scanout or the panel changed since (the module doc, "A frame
    /// encoded ahead"): it is dropped, never committed. `_there`, the frame of the image `ahead` was encoded into, is
    /// the proof that the image is there ([`Ahead`]).
    pub(crate) fn still_shown(
        &self,
        ahead: Ahead<P>,
        _there: Frame,
    ) -> Result<(P::CommandBuffer, DrawnPresents<P>), Ahead<P>> {
        if self.showing() != ahead.showed {
            return Err(ahead);
        }
        let Some(presents) = self.presented.drawn_if(ahead.showed.latest) else {
            return Err(ahead);
        };
        Ok((ahead.command_buffer, presents.over(ahead.hold)))
    }

    /// Whether the display has something to show: a surface, a scanout, or the black of a panel that
    /// is off or a display the guest does not drive. A draw that answered nothing then was refused.
    pub(crate) fn shows_something(&self) -> bool {
        self.shown.asleep()
            || self.shown.black_undriven
            || self.presented.shown().is_some()
            || self.shown.scanout.lock().is_some()
    }

    /// Whether the window draws a present behind its writers from this draw on: its frames go to
    /// the platform's queue, and its plane takes none (`present`'s module doc, "Drawn behind its
    /// writers").
    pub(crate) fn draw_behind(&self, behind: bool) {
        self.presented.draw_behind(behind);
    }

    /// Shows the presents whose writers' work the GPU's queue has, for the frame about to be
    /// encoded, where the window draws them so ([`Self::draw_behind`]), and answers how many
    /// frames were asked for by then, for [`Self::frames_drawn`] ([`Presented::show_behind`]).
    pub(crate) fn show_behind(&self) -> Option<u64> {
        self.presented.show_behind()
    }

    /// [`Presented::frames_drawn`].
    pub(crate) fn frames_drawn(&self, frames: Option<u64>) {
        self.presented.frames_drawn(frames);
    }

    /// What the display shows now.
    pub(crate) fn showing(&self) -> Showing {
        Showing {
            latest: self.presented.answers.ahead().0,
            presented: self.presented.changes(),
            shown: self.shown.changes(),
        }
    }

    /// [`Self::encode`]'s command buffer, and the hold of the block of the surface it reads, where
    /// it reads one: the caller keeps it until the draw has finished. `latest` is the draw's
    /// ([`DrawnPresents::latest`]), for the line of the shown frame's middle row.
    fn encode_frame(
        &self,
        texture: &P::Texture,
        place: ImagePlace,
        cursor: Option<&DrawnCursor>,
        overlay: Option<&DrawnOverlay>,
        latest: (Option<u64>, u64),
    ) -> Option<(P::CommandBuffer, Option<Arc<DisplayHold>>)> {
        let mut recorded = Encoded::RECORDED;
        let shown = self.encode_shown(texture, place, &mut recorded);
        if !recorded.recorded() {
            return frame_refused();
        }
        let (command_buffer, hold) = match shown {
            Some(shown) => shown,
            None if overlay.is_some() => {
                // Nothing of the display's: the overlay over black (the module doc).
                let command_buffer = self.queue.command_buffer()?;
                fold(&mut recorded, self.clear(&command_buffer, texture));
                (command_buffer, None)
            }
            None => return None,
        };
        if hold.is_some() && shown_pixels_on() {
            // Before the cursor's pass and the overlay's (the module doc, "The shown frame's
            // middle row").
            self.encode_shown_row(&command_buffer, texture, place.region, latest);
        }
        if let Some(cursor) = cursor
            && !self.shown.asleep()
        {
            self.encode_cursor(
                &command_buffer,
                texture,
                place.image(),
                cursor,
                &mut recorded,
            );
        }
        if let Some(overlay) = overlay {
            self.encode_overlay(&command_buffer, texture, overlay, &mut recorded);
        }
        if !recorded.recorded() {
            return frame_refused();
        }
        Some((command_buffer, hold))
    }

    /// The middle row of what `command_buffer` drew into `texture` at `region`, copied into a
    /// buffer of its own after it and logged on [`SHOWN_PIXELS`] once the draw has finished, with
    /// `latest`, the number of the latest present shown when the draw began and how many it took
    /// ([`DrawnPresents::latest`]); a line that the row was not read where the drawable is not
    /// BGRA8, the platform refuses the buffer, the encoder or the copy, or the draw does not
    /// complete (the module doc, "The shown frame's middle row").
    fn encode_shown_row(
        &self,
        command_buffer: &P::CommandBuffer,
        texture: &P::Texture,
        region: PixelRect,
        (latest, took): (Option<u64>, u64),
    ) {
        let (texture_width, texture_height) = (texture.width(), texture.height());
        let x = region.x.min(texture_width);
        let y = region.y.min(texture_height);
        let width = region.width.min(texture_width - x);
        let height = region.height.min(texture_height - y);
        let row = y + height / 2;
        let surface = self.presented.surface_id.load(Ordering::Acquire);
        let latest = latest.map_or_else(|| "none".to_owned(), |n| n.to_string());
        let head = format!(
            "present {latest} ({took} taken), IOSurface {surface}, drawable \
             {texture_width}x{texture_height}, row {row} from x {x}, {width} wide"
        );
        let not_read = |why: &str| log::debug!(target: SHOWN_PIXELS, "{head}: not read, {why}");
        let format = texture.pixel_format();
        if !BGRA8_FORMATS.contains(&format) {
            not_read(&format!("the drawable's pixel format is {format}"));
            return;
        }
        if width == 0 || height == 0 {
            not_read("the region is empty");
            return;
        }
        let length = width.saturating_mul(4);
        let Ok(bytes) = usize::try_from(length) else {
            not_read("the row is too long");
            return;
        };
        let Some(buffer) = self.device.new_buffer_of_length(length, 0) else {
            not_read("the platform refused its buffer");
            return;
        };
        let Some(blit) = command_buffer.blit_encoder() else {
            not_read("the platform refused its encoder");
            return;
        };
        let blit = Open::new(blit, end_blit::<P>);
        let copied = blit
            .get()
            .encode(BlitCmd::CopyTextureToBuffer {
                source_texture: Some(texture),
                source_slice: 0,
                source_level: 0,
                source_origin: MtlOrigin::new(x, row, 0),
                source_size: MtlSize::new(width, 1, 1),
                destination_buffer: Some(&buffer),
                destination_offset: 0,
                destination_bytes_per_row: length,
                destination_bytes_per_image: length,
                options: None,
            })
            .recorded();
        blit.end();
        if !copied {
            not_read("the platform refused its copy");
            return;
        }
        let read = move |info: CompletedInfo| {
            if info.status != CommandBufferStatus::COMPLETED {
                log::debug!(
                    target: SHOWN_PIXELS,
                    "{head}: not read, the draw ended {:?}", info.status
                );
                return;
            }
            let contents: *const u8 = buffer.contents().as_ptr();
            if contents.is_null() {
                log::debug!(target: SHOWN_PIXELS, "{head}: not read, its buffer has no contents");
                return;
            }
            // SAFETY: the buffer is `bytes` bytes of shared memory, its contents mapped while it
            // lives, and the draw that wrote them has finished.
            let pixels = unsafe { std::slice::from_raw_parts(contents, bytes) };
            log::debug!(target: SHOWN_PIXELS, "{head}: middle {}", row_classes(pixels));
        };
        command_buffer.add_completed_handler(Box::new(read));
    }

    /// The guest's `cursor` drawn into `texture` over the frame `command_buffer` drew there at
    /// `region`, in a render pass of its own that loads it, with the converter's strip and the
    /// cursor's pipeline and glyph texture (`cursor`'s module doc); nothing where the cursor would
    /// not show, or where the platform refuses the converter, the pipeline or the texture. Folds
    /// the platform's answers to the pass into `recorded` ([`fold`]).
    fn encode_cursor(
        &self,
        command_buffer: &P::CommandBuffer,
        texture: &P::Texture,
        region: PixelRect,
        cursor: &DrawnCursor,
        recorded: &mut Encoded,
    ) {
        let size = (texture.width(), texture.height());
        let Some(placed) = cursor::placement(region, size, cursor) else {
            return;
        };
        self.encode_glyph(
            command_buffer,
            texture,
            &self.cursor,
            placed,
            &cursor.glyph,
            recorded,
        );
    }

    /// The window's `overlay` drawn into `texture` over what `command_buffer` drew there, a pixel
    /// to a pixel at its place, in a render pass of its own as the cursor's
    /// ([`Self::encode_cursor`]); nothing where it would not show, or where the platform refuses
    /// the converter, the pipeline or the texture. Folds the platform's answers to the pass into
    /// `recorded` ([`fold`]).
    fn encode_overlay(
        &self,
        command_buffer: &P::CommandBuffer,
        texture: &P::Texture,
        overlay: &DrawnOverlay,
        recorded: &mut Encoded,
    ) {
        let size = (texture.width(), texture.height());
        let Some(placed) = cursor::overlay_placement(size, overlay) else {
            return;
        };
        self.encode_glyph(
            command_buffer,
            texture,
            &self.overlay,
            placed,
            &overlay.image,
            recorded,
        );
    }

    /// `glyph` drawn into `texture` at `placed` (its viewport and scissor) with what `kept` keeps
    /// from frame to frame, in a render pass of its own that loads it, with the converter's strip
    /// and the kept pipeline and glyph's texture (`cursor`'s module doc); nothing where the
    /// platform refuses the converter, the pipeline or the texture. Folds the platform's answers
    /// to the pass and its commands into `recorded` ([`fold`]).
    fn encode_glyph(
        &self,
        command_buffer: &P::CommandBuffer,
        texture: &P::Texture,
        kept: &Mutex<CursorPass<P>>,
        placed: (MtlViewport, MtlScissorRect),
        glyph: &Arc<reims_vgpu_window::Glyph>,
        recorded: &mut Encoded,
    ) {
        let Some(converter) = self.converter() else {
            return;
        };
        let prepared = kept.lock().prepare(
            &self.platform,
            &self.device,
            &converter,
            texture,
            placed,
            glyph,
        );
        let Some(prepared) = prepared else {
            return;
        };
        let Some(encoder) = self.open_pass(command_buffer, texture, LOAD_ACTION_LOAD) else {
            fold(recorded, Encoded::REFUSED);
            return;
        };
        let encoder = Open::new(encoder, end_render::<P>);
        for cmd in [
            RenderCmd::SetRenderPipelineState {
                pipeline_state: Some(&prepared.pipeline),
            },
            RenderCmd::SetViewport {
                viewport: prepared.viewport,
            },
            RenderCmd::SetScissorRect {
                rect: prepared.scissor,
            },
            RenderCmd::SetVertexBuffer {
                buffer: Some(&converter.positions),
                offset: 0,
                index: 0,
            },
            RenderCmd::SetVertexBuffer {
                buffer: Some(&converter.coordinates),
                offset: 0,
                index: 1,
            },
            RenderCmd::SetFragmentTexture {
                texture: Some(&prepared.texture),
                index: 0,
            },
            RenderCmd::primitives(TRIANGLE_STRIP, 0, 4),
        ] {
            fold(recorded, encoder.get().encode(cmd));
        }
        encoder.end();
    }

    /// A debug line where the draw of what the display shows takes another `route` than the last,
    /// or draws a `frame` of another size, or into a `place` of another size (the module doc,
    /// "Sizes"). The window's draws and the host's reads of the display each name theirs.
    fn note_route(&self, route: &'static str, frame: (u64, u64), place: PixelRect) {
        let now = Some((route, frame, (place.width, place.height)));
        let mut last = self.route.lock();
        if *last != now {
            *last = now;
            log::debug!(
                "the display draws a {}x{} frame into a {}x{} place: {route}",
                frame.0,
                frame.1,
                place.width,
                place.height
            );
        }
    }

    /// A command buffer of the sink's queue with what the display shows drawn into `texture` at
    /// `place`, as [`Self::encode`] draws it, not committed, and the hold of the block of the
    /// presented surface it reads, where it draws one: the caller keeps it until the buffer has
    /// finished; all of `texture` cleared to black while the display's panel is off (the module
    /// doc, "The panel"), and on a display after display 0 the guest shows nothing on ("A display
    /// the guest does not drive"). `None`, with nothing encoded, where the guest has no scanout on
    /// display 0 or the queue gives no command buffer, and where the platform refuses the
    /// display's view of the presented surface a pass would sample (the module doc, "The
    /// display's view"). It answers no present, so the host's reads of the display
    /// (`graphics::read`) draw with it. Each pass and command it encodes folds the platform's
    /// answer into `recorded` ([`fold`]), refused where the platform refused one with no death,
    /// the command buffer answered or not (the module doc, "A refused encode").
    pub(crate) fn encode_shown(
        &self,
        texture: &P::Texture,
        place: impl Into<ImagePlace>,
        recorded: &mut Encoded,
    ) -> Option<(P::CommandBuffer, Option<Arc<DisplayHold>>)> {
        let place = place.into();
        // The whole frame's rectangle, what the drawable's edges cut off it included.
        let image = place.image();
        self.forget_if_recovered();
        if self.shown.asleep() {
            // The display's panel is off: black, whatever the guest shows.
            let command_buffer = self.queue.command_buffer()?;
            fold(recorded, self.clear(&command_buffer, texture));
            return Some((command_buffer, None));
        }
        let color = self.presented.color();
        let color = (!color.1.is_identity()).then_some(&color);
        if let Some((surface, view, hold)) = self.presented.shown() {
            let (from, to) = (surface.pixel_format(), texture.pixel_format());
            self.presented.seen_format(from, to);
            // A pass samples the surface over its place, whatever its size and format, through
            // the display's view of it (the module doc, "Sizes" and "The display's view").
            let frame = (surface.width(), surface.height());
            self.note_route("a presented surface, sampled", frame, image);
            let Some(read) = view.of(&surface) else {
                reims_vgpu_vulkan::counted_warn!(
                    VIEW_REFUSED_CODE,
                    "the platform refused the display's view of the presented IOSurface's texture \
                     (pixel format {from}): the window keeps the frame it shows"
                );
                return None;
            };
            if let Some(drawn) = self.encode_over(color, read, texture, place, recorded) {
                return Some((drawn, Some(hold)));
            }
            self.presented.refuse_draw(from, to);
        }
        if self.shown.black_undriven && self.shown.scanout.lock().is_none() {
            // A display the guest does not drive: black (the module doc).
            let command_buffer = self.queue.command_buffer()?;
            fold(recorded, self.clear(&command_buffer, texture));
            return Some((command_buffer, None));
        }
        let scanout = (*self.shown.scanout.lock())?;
        let frame = (u64::from(scanout.width), u64::from(scanout.height));
        // Through a texture over its pixels (the module doc, "The import").
        self.note_route("the scanout, sampled", frame, image);
        let read = self.scanout_texture(&scanout)?;
        let command_buffer = self.encode_over(color, &read, texture, place, recorded)?;
        Some((command_buffer, None))
    }

    /// A command buffer of the sink's queue with `surface`, a presented surface or a texture over
    /// the scanout's pixels, drawn into `texture` at `place`, after a clear of the drawable to black
    /// where `place`'s region does not cover it ([`pass_load`]); not committed. Through `color`, the
    /// display's colour and its count of changes, where it is given (the module doc, "The
    /// display's colour"), else by the display's present shaders; both convert its format to the
    /// drawable's and scale it to its place ("Sizes"). `None`, with nothing committed, where the
    /// platform refuses a pipeline or a buffer of it, or the pass, which with each command's answer
    /// it folds into `recorded` ([`fold`]).
    fn encode_over(
        &self,
        color: Option<&(u64, Arc<DisplayColor>)>,
        surface: &P::Texture,
        texture: &P::Texture,
        place: ImagePlace,
        recorded: &mut Encoded,
    ) -> Option<P::CommandBuffer> {
        let command_buffer = self.queue.command_buffer()?;
        let (width, height) = (texture.width(), texture.height());
        let (x, y) = (place.region.x.min(width), place.region.y.min(height));
        let place = ImagePlace {
            region: PixelRect {
                x,
                y,
                width: place.region.width.min(width - x),
                height: place.region.height.min(height - y),
            },
            ..place
        };
        let Some(color) = color else {
            let converter = self.converter()?;
            let drawn = if under_half::<P>(surface, place.image()) {
                Drawn::FrameAverage
            } else {
                Drawn::Frame
            };
            let strip = Strip {
                converter: &converter,
                pipeline: &converter.pipeline(&self.device, drawn, texture.pixel_format())?,
                binds: vec![RenderCmd::SetFragmentTexture {
                    texture: Some(surface),
                    index: 0,
                }],
            };
            self.strip_pass(&command_buffer, texture, place, strip, recorded)?;
            return Some(command_buffer);
        };
        let table = self.color_table(&command_buffer, color, surface, texture, place.image());
        let table = table.as_ref();
        self.encode_color_draw(
            &command_buffer,
            color,
            surface,
            table,
            texture,
            place,
            recorded,
        )?;
        Some(command_buffer)
    }

    /// The colour's buffers for `color`, the colour of `changes` changes, made again where the
    /// colour changed since the last made; `None` where the platform refuses one.
    fn color_buffers(&self, changes: u64, color: &DisplayColor) -> Option<ColorBuffers<P>> {
        let mut kept = self.color_buffers.lock();
        if let Some((made_for, buffers)) = kept.as_ref()
            && *made_for == changes
        {
            return Some(buffers.clone_refs());
        }
        let bytes = |entries: &[[f32; 4]]| -> Vec<u8> {
            entries
                .iter()
                .flatten()
                .flat_map(|f| f.to_le_bytes())
                .collect()
        };
        let stage = |s: u32| {
            let s = usize::try_from(s).ok()?;
            color.stages.get(s).and_then(Option::as_ref)
        };
        let count = |s: u32| stage(s).map_or(0, |t| u32::try_from(t.len()).unwrap_or(0));
        let mut properties = match stage(RGFX_COLOR_MATRIX) {
            Some(rows) => bytes(rows),
            None => bytes(&[[0.0; 4]; 3]),
        };
        for s in [
            RGFX_COLOR_PLANE_GAMMA,
            RGFX_COLOR_PRE_GAMMA,
            RGFX_COLOR_MATRIX,
            RGFX_COLOR_POST_GAMMA,
        ] {
            properties.extend_from_slice(&count(s).to_le_bytes());
        }
        let table = |s: u32| match stage(s) {
            Some(entries) => self.buffer_of(&bytes(entries)),
            None => self.buffer_of(&[0; 16]),
        };
        let made = ColorBuffers {
            properties: self.buffer_of(&properties)?,
            tables: [
                table(RGFX_COLOR_PLANE_GAMMA)?,
                table(RGFX_COLOR_PRE_GAMMA)?,
                table(RGFX_COLOR_POST_GAMMA)?,
            ],
        };
        *kept = Some((changes, made.clone_refs()));
        Some(made)
    }

    /// A shared buffer holding `bytes`; `None` where the platform refuses it.
    fn buffer_of(&self, bytes: &[u8]) -> Option<P::Buffer> {
        let length = u64::try_from(bytes.len()).ok()?;
        let buffer = self.device.new_buffer_of_length(length, 0)?;
        let contents: *mut u8 = buffer.contents().as_ptr();
        if contents.is_null() {
            return None;
        }
        // SAFETY: the buffer is `length` bytes of shared memory, its contents mapped while it
        // lives, and nothing else writes it yet.
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), contents, bytes.len()) };
        Some(buffer)
    }

    /// The colour's table for drawing `surface` into `drawable` over `at` through `color`, the
    /// colour and its count of changes, drawn into `command_buffer` first where no command buffer
    /// that drew it has completed; `None` where the draw takes the pass (the module doc), or the
    /// platform refuses the table, its ramp or its draw. Where the platform refuses the table's
    /// draw at encode, its pass or a command of it, the refusal is kept in the table's place for
    /// what it is for, logged and counted ([`TABLE_REFUSED_CODE`]), and every draw for that takes
    /// the pass with no table drawn.
    fn color_table(
        &self,
        command_buffer: &P::CommandBuffer,
        color: &(u64, Arc<DisplayColor>),
        surface: &P::Texture,
        drawable: &P::Texture,
        at: PixelRect,
    ) -> Option<P::Texture> {
        #[cfg(test)]
        if self.tables_off.load(Ordering::Relaxed) {
            return None;
        }
        let matrix = usize::try_from(RGFX_COLOR_MATRIX).ok()?;
        let format = drawable.pixel_format();
        if color.1.stages.get(matrix)?.is_some() || !TABLE_DRAWABLES.contains(&format) {
            return None;
        }
        let from = surface.pixel_format();
        let (values, _) = table_values(from)?;
        if (surface.width(), surface.height()) != (at.width, at.height) {
            return None;
        }
        let made_for = (color.0, from, format);
        let mut kept = self.color_table.lock();
        let (texture, drawn) = match kept.as_ref() {
            Some(table) if table.made_for == made_for => match &table.made {
                // Its draw was refused: the pass, until the table is for something else.
                None => return None,
                Some((texture, drawn)) if drawn.load(Ordering::Acquire) => {
                    return Some(texture.clone_ref());
                }
                Some((texture, drawn)) => (texture.clone_ref(), Arc::clone(drawn)),
            },
            _ => {
                let texture = self.new_texture(format, values, TABLE_USAGE, Some(PRIVATE))?;
                name_role::<P>(Role::ColorTable, HostObject::Texture(&texture));
                let drawn = Arc::new(AtomicBool::new(false));
                *kept = Some(ColorTable {
                    made_for,
                    made: Some((texture.clone_ref(), Arc::clone(&drawn))),
                });
                (texture, drawn)
            }
        };
        drop(kept);
        let whole = PixelRect {
            x: 0,
            y: 0,
            width: values,
            height: 1,
        };
        let mut recorded = Encoded::RECORDED;
        let encoded = self.encode_color_draw(
            command_buffer,
            color,
            &self.ramp(from)?,
            None,
            &texture,
            whole.into(),
            &mut recorded,
        );
        if !recorded.recorded() {
            self.table_refused(made_for, &drawn);
            return None;
        }
        encoded?;
        command_buffer.add_completed_handler(Box::new(move |info| {
            if info.status == CommandBufferStatus::COMPLETED {
                drawn.store(true, Ordering::Release);
            }
        }));
        Some(texture)
    }

    /// Keeps the platform's refusal of the draw of the colour's table for `made_for` in the
    /// table's place, where no table for something else took it meanwhile, logged and counted
    /// ([`TABLE_REFUSED_CODE`]): the draws for it take the colour's pass from now on (the module
    /// doc, "The colour as a table").
    fn table_refused(&self, made_for: (u64, u64, u64), attempt: &Arc<AtomicBool>) {
        let mut kept = self.color_table.lock();
        // The public colour/format key can be reused after a device recovery, or after
        // the display changes away and back while an earlier encoder is still recording.
        // Only the concrete table that this attempt retained can publish its refusal. The
        // retained Arc prevents token address reuse; no new atomic operation or allocation.
        let same_attempt = kept.as_ref().is_some_and(|t| {
            t.made_for == made_for
                && t.made
                    .as_ref()
                    .is_some_and(|(_, current)| Arc::ptr_eq(current, attempt))
        });
        if !same_attempt {
            return;
        }
        *kept = Some(ColorTable {
            made_for,
            made: None,
        });
        drop(kept);
        reims_vgpu_vulkan::counted_warn!(
            TABLE_REFUSED_CODE,
            "the platform refused the draw of the display colour's table: the display is drawn \
             through the colour's pass until its colour, what it shows or the window's format \
             changes"
        );
    }

    /// A texture of `format`, `width` × 1 pixels, of `usage` and `options`, on the sink's
    /// device; `None` where the platform refuses it.
    fn new_texture(
        &self,
        format: u64,
        width: u64,
        usage: u64,
        options: Option<u64>,
    ) -> Option<P::Texture> {
        let descriptor = self.platform.texture_descriptor(&TextureDesc {
            pixel_format: format,
            width,
            height: 1,
            usage,
            resource_options: options,
            ..TextureDesc::default()
        });
        self.device.new_texture(&descriptor)
    }

    /// The ramp a table of a surface of pixel format `format` is drawn from: a texture of that
    /// format whose pixel k holds value k in every channel, made at its first use; `None` where
    /// the format takes no table or the platform refuses the texture or its values, which the
    /// next draw asks again.
    fn ramp(&self, format: u64) -> Option<P::Texture> {
        let mut ramps = self.ramps.lock();
        if let Some((_, ramp)) = ramps.iter().find(|(f, _)| *f == format) {
            return Some(ramp.clone_ref());
        }
        let (values, pixel) = table_values(format)?;
        let ramp = self.new_texture(format, values, RAMP_USAGE, None)?;
        name_role::<P>(Role::ColorRamp, HostObject::Texture(&ramp));
        let bytes: Vec<u8> = (0..u32::try_from(values).ok()?).flat_map(pixel).collect();
        let length = u64::try_from(bytes.len()).ok()?;
        // SAFETY: the bytes live across the call, which copies them out and keeps no pointer.
        let pixels =
            unsafe { HostRange::new(HostPtr::from_ptr(bytes.as_ptr().cast_mut()), length) };
        let written = ramp.replace_region(
            MtlRegion {
                origin: MtlOrigin::new(0, 0, 0),
                size: MtlSize::new(values, 1, 1),
            },
            0,
            0,
            pixels,
            length,
            length,
        );
        // One never written holds no value: a table drawn from it would show none of the colour.
        if !written.recorded() {
            return None;
        }
        ramps.push((format, ramp.clone_ref()));
        Some(ramp)
    }

    /// Encodes into `command_buffer` a render pass that clears `texture` to black where `place`'s
    /// region does not cover it ([`pass_load`]) and draws `surface` over `place`'s whole frame, which
    /// the drawable's edges cut where the layout says so ([`ImagePlace::cut`]), through `table`,
    /// the colour's table, where it is given, else through `color`, the colour and its count of
    /// changes, by the colour's pass; `None`, with no pass encoded, where the platform refuses the
    /// colour's pipeline or buffers, or the pass, which with each command's answer it folds into
    /// `recorded` ([`fold`]).
    #[expect(
        clippy::too_many_arguments,
        reason = "one pass, of the colour's or its table's, and its answer"
    )]
    fn encode_color_draw(
        &self,
        command_buffer: &P::CommandBuffer,
        color: &(u64, Arc<DisplayColor>),
        surface: &P::Texture,
        table: Option<&P::Texture>,
        texture: &P::Texture,
        place: ImagePlace,
        recorded: &mut Encoded,
    ) -> Option<()> {
        let converter = self.converter()?;
        let drawn = match table {
            None if under_half::<P>(surface, place.image()) => Drawn::ColorAverage,
            None => Drawn::Color,
            Some(_) => Drawn::Table,
        };
        let pipeline = converter.pipeline(&self.device, drawn, texture.pixel_format())?;
        let buffers = match table {
            None => Some(self.color_buffers(color.0, &color.1)?),
            Some(_) => None,
        };
        let mut binds = Vec::new();
        if let Some(buffers) = &buffers {
            for (index, buffer) in
                (0..).zip([&buffers.properties].into_iter().chain(&buffers.tables))
            {
                binds.push(RenderCmd::SetFragmentBuffer {
                    buffer: Some(buffer),
                    offset: 0,
                    index,
                });
            }
        }
        for (index, texture) in [(1, table), (0, Some(surface))] {
            if texture.is_some() {
                binds.push(RenderCmd::SetFragmentTexture { texture, index });
            }
        }
        let strip = Strip {
            converter: &converter,
            pipeline: &pipeline,
            binds,
        };
        self.strip_pass(command_buffer, texture, place, strip, recorded)
    }

    /// Encodes into `command_buffer` a render pass that clears `texture` to black where `place`'s
    /// region does not cover it ([`pass_load`]) and draws `strip` over `place`'s whole frame, its
    /// viewport: what is cut off is past the drawable (the module doc, "Sizes"). `None` where the
    /// platform refuses the pass, which with each command's answer it folds into `recorded`
    /// ([`fold`]).
    fn strip_pass(
        &self,
        command_buffer: &P::CommandBuffer,
        texture: &P::Texture,
        place: ImagePlace,
        strip: Strip<'_, P>,
        recorded: &mut Encoded,
    ) -> Option<()> {
        let load = pass_load::<P>(texture, place.region);
        let Some(encoder) = self.open_pass(command_buffer, texture, load) else {
            fold(recorded, Encoded::REFUSED);
            return None;
        };
        let encoder = Open::new(encoder, end_render::<P>);
        let at = place.image();
        #[expect(clippy::as_conversions, reason = "pixel counts far below 2^52")]
        let viewport = MtlViewport {
            origin_x: at.x as f64,
            origin_y: at.y as f64,
            width: at.width as f64,
            height: at.height as f64,
            znear: 0.0,
            zfar: 1.0,
        };
        if place.region.width > 0 && place.region.height > 0 {
            let head = [
                RenderCmd::SetRenderPipelineState {
                    pipeline_state: Some(strip.pipeline),
                },
                RenderCmd::SetViewport { viewport },
                RenderCmd::SetVertexBuffer {
                    buffer: Some(&strip.converter.positions),
                    offset: 0,
                    index: 0,
                },
                RenderCmd::SetVertexBuffer {
                    buffer: Some(&strip.converter.coordinates),
                    offset: 0,
                    index: 1,
                },
            ];
            let draw = RenderCmd::primitives(TRIANGLE_STRIP, 0, 4);
            for cmd in head.into_iter().chain(strip.binds).chain([draw]) {
                fold(recorded, encoder.get().encode(cmd));
            }
        }
        encoder.end();
        Some(())
    }

    /// The encoder of a render pass of `command_buffer` that stores into `texture`, with load
    /// action `load_action`, a clear's to opaque black; `None` where the platform refuses it.
    fn open_pass(
        &self,
        command_buffer: &P::CommandBuffer,
        texture: &P::Texture,
        load_action: u32,
    ) -> Option<P::RenderEncoder> {
        let pass = RenderPassDesc::of_color(AttachmentDesc {
            load_action,
            ..AttachmentDesc::color(texture)
        });
        command_buffer.render_encoder(&pass)
    }

    /// The converter, made at its first use; `None` where the platform refuses its library, a
    /// function or a buffer.
    fn converter(&self) -> Option<Arc<Converter<P>>> {
        self.converter.get_or_make(
            || self.now(),
            || {
                let library = self.device.new_shader_library().ok().flatten()?;
                let function = |name| library.new_function(name);
                let [frame, color, table, frame_average, color_average] = FRAGMENTS;
                let buffer = |floats: &[f32]| {
                    let bytes: Vec<u8> = floats.iter().flat_map(|f| f.to_le_bytes()).collect();
                    self.buffer_of(&bytes)
                };
                Some(Converter {
                    positions: buffer(&STRIP_POSITIONS)?,
                    coordinates: buffer(&STRIP_COORDINATES)?,
                    vertex: function(VERTEX)?,
                    fragments: [
                        function(frame)?,
                        function(color)?,
                        function(table)?,
                        function(frame_average)?,
                        function(color_average)?,
                    ],
                    pipelines: Mutex::default(),
                })
            },
        )
    }

    /// Clears all of `texture` to opaque black, in a render pass of `command_buffer` with no
    /// draw; refused where the platform refuses the pass.
    fn clear(&self, command_buffer: &P::CommandBuffer, texture: &P::Texture) -> Encoded {
        match self.open_pass(command_buffer, texture, LOAD_ACTION_CLEAR) {
            Some(encoder) => encoder.encode(RenderCmd::EndEncoding),
            None => Encoded::REFUSED,
        }
    }
}

/// A frame of the window as its direct route decides it ([`ScanoutDraw::on_plane`]).
#[cfg(target_os = "linux")]
pub(crate) struct PlaneFrame<'a> {
    /// The drawable's size in pixels.
    pub(crate) drawable: (u64, u64),
    /// Its pixels a point.
    pub(crate) scale: f64,
    /// The image's place in it.
    pub(crate) region: PixelRect,
    /// The window draws the guest's cursor over the frame.
    pub(crate) cursor: bool,
    /// The window draws an overlay over the frame.
    pub(crate) overlay: bool,
    /// The window's own pass must draw this frame whatever it shows: its swapchain has presented
    /// no frame yet, or none of this drawable's size, so the window's own surface has no buffer
    /// of the window's size under the plane.
    pub(crate) own_pass: bool,
    /// Whether a DRM node is the runtime's GPU's.
    pub(crate) here: &'a dyn Fn((u32, u32)) -> Option<bool>,
    /// The number of the latest present shown when the plane took the frame, where it did.
    pub(crate) showed: std::cell::Cell<Option<u64>>,
}

#[cfg(target_os = "linux")]
impl<P: ApiPlatform> ScanoutDraw<P> {
    /// Has `route` decide `frame` (`super::direct`): where it shows the presented surface on the
    /// window's plane, the presents the frame took are let go of at once
    /// ([`DrawnPresents::shown_on_plane`]), and the window's own pass is not to run. The surface
    /// is a candidate only where the platform made it on exported memory
    /// ([`ApiPlatform::exported_plane`]), the display's panel is on, and the device's display
    /// has refreshed, so a refresh's length, its grid's period, is known.
    pub(crate) fn on_plane(
        &self,
        route: &mut super::direct::DirectRoute,
        frame: &PlaneFrame<'_>,
    ) -> super::direct::Took {
        use super::direct::{Candidate, Frame, Reason, Took};
        let answers = &self.presented.answers;
        let Some(refresh) = answers.refresh_period() else {
            return Took::Today(None);
        };
        let now = answers.now().as_nanos();
        let refresh = u64::try_from(refresh.as_nanos()).unwrap_or(u64::MAX);
        let shown = self.presented.shown().filter(|_| !self.shown.asleep());
        let exported = (shown.as_ref())
            .and_then(|(surface, _, _)| P::exported_plane(surface).map(|e| (surface, e)));
        let file = || (shown.as_ref()).and_then(|(surface, _, _)| P::exported_file(surface));
        let candidate = match (&exported, &shown) {
            (Some((_, plane)), Some((_, _, hold))) => Some(Candidate {
                key: plane.key,
                life: plane.life.clone(),
                layout: plane.layout,
                file: &file,
                hold: Arc::clone(hold),
            }),
            _ => None,
        };
        #[expect(
            clippy::as_conversions,
            reason = "a window's size in points, from its drawable's pixels and scale: a cast saturates"
        )]
        let size = (
            (frame.drawable.0 as f64 / frame.scale).round() as u32,
            (frame.drawable.1 as f64 / frame.scale).round() as u32,
        );
        let blocked = exported.as_ref().and_then(|(surface, _)| {
            let whole = PixelRect {
                x: 0,
                y: 0,
                width: frame.drawable.0,
                height: frame.drawable.1,
            };
            let sized = (surface.width(), surface.height()) == frame.drawable;
            let (_, color) = self.presented.color();
            let queued = (shown.as_ref()).is_some_and(|(_, _, hold)| hold.queued);
            if frame.own_pass || !sized || frame.region != whole || size.0 == 0 || size.1 == 0 {
                Some(Reason::Size)
            } else if !color.is_identity() {
                Some(Reason::Colour)
            } else if frame.cursor {
                Some(Reason::Cursor)
            } else if frame.overlay {
                Some(Reason::Overlay)
            } else if !queued {
                Some(Reason::CpuWritten)
            } else if surface.pixel_format() != BGRA8_UNORM {
                Some(Reason::Format)
            } else {
                None
            }
        });
        let took = route.frame(Frame {
            now,
            refresh,
            candidate,
            blocked,
            here: frame.here,
            size,
        });
        if took == Took::Plane {
            let drawn = self.presented.drawn();
            frame.showed.set(drawn.latest().0);
            drawn.shown_on_plane();
        }
        took
    }
}

#[cfg(target_os = "linux")]
impl<P: ApiPlatform> ScanoutDraw<P> {
    /// Has `route` look with no frame drawn ([`super::direct::DirectRoute::look`]), at the
    /// device's display's clock and refresh: when the window's render thread must look again,
    /// and whether the window must draw a frame of its own. Nothing before a refresh's length is
    /// known, as the route shows nothing before then, and nothing, with no clock read, where the
    /// route waits on no release ([`super::direct::DirectRoute::waits`]).
    pub(crate) fn look(&self, route: &mut super::direct::DirectRoute) -> reims_vgpu_window::Look {
        if !route.waits() {
            return reims_vgpu_window::Look::default();
        }
        let answers = &self.presented.answers;
        let Some(refresh) = answers.refresh_period() else {
            return reims_vgpu_window::Look::default();
        };
        let now = answers.now().as_nanos();
        let refresh = u64::try_from(refresh.as_nanos()).unwrap_or(u64::MAX);
        let (wake_in, redraw) = route.look(now, refresh);
        reims_vgpu_window::Look {
            wake_in: wake_in.map(std::time::Duration::from_nanos),
            redraw,
        }
    }

    /// Tells `route` the window presented a frame of its own now, which applies a detach of the
    /// plane's (`super::direct`, "A release that never comes"): the clock is read only where a
    /// detach waits for it ([`super::direct::DirectRoute::awaits_present`]).
    pub(crate) fn presented_own(&self, route: &mut super::direct::DirectRoute) {
        if route.awaits_present() {
            route.presented(self.presented.answers.now().as_nanos());
        }
    }
}

/// `MTLPixelFormatBGRA8Unorm`, the one format the window's plane shows (`super::direct`).
#[cfg(target_os = "linux")]
const BGRA8_UNORM: u64 = 80;

#[cfg(test)]
mod tests {
    use reims_vgpu_vulkan::core::platform::ObjId;
    use reims_vgpu_vulkan::core::testkit::calllog::Call;
    use reims_vgpu_vulkan::core::testkit::objects::{CompleteOn, kind};
    use reims_vgpu_vulkan::core::testkit::{Arg, FakePlatform};

    use super::super::color::Table;
    use super::super::{DisplayHold, ShownTexture, ShownView};
    use super::*;
    use crate::entry::no_catch;

    const FRAGMENT_BUFFER: &str = "setFragmentBuffer:offset:atIndex:";
    const DRAW: &str = "drawPrimitives:vertexStart:vertexCount:";
    /// A blit encoder: a draw makes none with the shown frame's row off, as only render passes
    /// write the drawable.
    const BLIT: &str = "blitCommandEncoder";
    const NEW_BUFFER: &str = "newBufferWithLength:options:";
    const NEW_TEXTURE: &str = "newTextureWithDescriptor:";
    const NEW_VIEW: &str = "newTextureViewWithPixelFormat:";
    const NEW_PIPELINE: &str = "newRenderPipelineStateWithDescriptor:error:";
    const NAMED: &str = "newFunctionWithName:";
    const FRAGMENT_TEXTURE: &str = "setFragmentTexture:atIndex:";
    const REPLACE: &str = "replaceRegion:mipmapLevel:slice:withBytes:bytesPerRow:bytesPerImage:";
    const NEW_OVER_BUFFER: &str = "newTextureWithDescriptor:offset:bytesPerRow:";
    const RENDER_ENCODER: &str = "renderCommandEncoderWithDescriptor:";

    /// The scanout `rig` shows.
    const SCANOUT: Scanout = Scanout {
        width: 64,
        height: 32,
        stride: 256,
        offset: reims_vgpu_graphics::wire::RGFX_ALLOCATIONS_OFFSET,
    };

    /// A sink over a fresh region, showing a 64 × 32 scanout at the region's allocations, and a
    /// BGRA8 drawable of that size.
    fn rig() -> (
        Arc<FakePlatform>,
        ScanoutDraw<FakePlatform>,
        Arc<Presented<FakePlatform>>,
        <FakePlatform as Platform>::Texture,
    ) {
        let platform = Arc::new(FakePlatform::new());
        let region = Arc::new(Region::new(reims_vgpu_graphics::REGION_SIZE as usize).unwrap());
        let shown = Arc::new(Shown::default());
        *shown.scanout.lock() = Some(SCANOUT);
        let presented = Arc::new(Presented::<FakePlatform>::default());
        let draw = ScanoutDraw::new(Arc::clone(&platform), &region, &shown, &presented).unwrap();
        let drawable = drawable(&draw);
        (platform, draw, presented, drawable)
    }

    /// The whole 64 × 32 drawable.
    const WHOLE: PixelRect = PixelRect {
        x: 0,
        y: 0,
        width: 64,
        height: 32,
    };

    /// `presented` shows `surface`, under a hold of its own, whose writes are all the platform's
    /// work where `queued` ([`DisplayHold`]): the hold, weakly, whose strong count is 1 while the
    /// display alone holds it.
    fn show_held(
        presented: &Presented<FakePlatform>,
        surface: &<FakePlatform as Platform>::Texture,
        queued: bool,
    ) -> std::sync::Weak<DisplayHold> {
        let hold = Arc::new(DisplayHold {
            span: None,
            answers: Mutex::default(),
            queued,
            stamps: Default::default(),
            handed: Default::default(),
            unfinished: AtomicBool::new(false),
        });
        let weak = Arc::downgrade(&hold);
        *presented.texture.lock() = Some(ShownTexture {
            texture: surface.clone_ref(),
            view: Arc::default(),
            hold,
        });
        weak
    }

    /// `draw`'s [`ScanoutDraw::encode_shown`] of `texture` at `place`, the platform having
    /// refused no pass or command of it.
    fn drawn_shown<P: ApiPlatform>(
        draw: &ScanoutDraw<P>,
        texture: &P::Texture,
        place: impl Into<ImagePlace>,
    ) -> Option<(P::CommandBuffer, Option<Arc<DisplayHold>>)> {
        let mut recorded = Encoded::RECORDED;
        let shown = draw.encode_shown(texture, place, &mut recorded);
        assert!(recorded.recorded(), "a pass or a command refused");
        shown
    }

    /// The committed command buffers not yet completed, once there are `count` of them.
    #[allow(clippy::disallowed_methods)] // test scaffolding: real time bounds the wait for the thread
    fn committed(platform: &FakePlatform, count: usize) -> Vec<ObjId> {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        loop {
            let committed = platform.world().committed();
            if committed.len() >= count {
                assert_eq!(committed.len(), count, "more command buffers than expected");
                return committed;
            }
            assert!(
                std::time::Instant::now() < deadline,
                "{committed:?} of {count}"
            );
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }

    /// On the runtime's own device the draw reads the presented surface itself: the surface's
    /// block goes once the draw has finished, not before, past its scheduling (the testkit's
    /// commit), whether every write of the surface is the platform's work, where the answers the
    /// draw holds go at its scheduling, or not (`DrawnPresents::after`)
    #[test]
    fn on_the_runtimes_device_the_surface_s_block_goes_with_the_draw() {
        for queued in [true, false] {
            let (platform, draw, presented, drawable) = rig();
            let surface = texture(&draw, 80);
            let hold = show_held(&presented, &surface, queued);
            let (command_buffer, presents) = draw.encode(&drawable, WHOLE, None, None).unwrap();
            assert_eq!(hold.strong_count(), 2, "the draw holds the surface");
            presents.after(&command_buffer);
            no_catch(command_buffer.commit());
            assert_eq!(committed(&platform, 1), [command_buffer.id()]);
            assert_eq!(
                hold.strong_count(),
                2,
                "queued {queued}: while the draw runs"
            );
            assert!(platform.world().complete(
                command_buffer.id(),
                CommandBufferStatus::COMPLETED,
                None,
                CompleteOn::Thread
            ));
            assert_eq!(
                hold.strong_count(),
                1,
                "queued {queued}: until it has finished"
            );
        }
    }

    /// The display holds a surface's block, for the caches that would move its image, while a
    /// draw of it runs, though the display shows something else by then: until the draw has
    /// finished on the GPU, past its scheduling (`HeldBlocks::holds`)
    #[test]
    fn a_draw_still_running_holds_its_surface_s_block_past_the_next_present() {
        let (platform, draw, presented, drawable) = rig();
        let surface = presented.hold(
            texture(&draw, 80),
            Arc::default(),
            Some((0x4000, 0x2000)),
            true,
        );
        *presented.texture.lock() = Some(surface);
        let (command_buffer, presents) = draw.encode(&drawable, WHOLE, None, None).unwrap();
        presents.after(&command_buffer);
        no_catch(command_buffer.commit());
        assert_eq!(committed(&platform, 1), [command_buffer.id()]);
        drop(presented.swap(0, None));
        assert!(presented.holds.holds(0x4000), "the draw still runs");
        assert!(!presented.holds.holds(0x2000), "the block before it");
        assert!(!presented.holds.holds(0x6000), "the block after it");
        assert!(platform.world().complete(
            command_buffer.id(),
            CommandBufferStatus::COMPLETED,
            None,
            CompleteOn::Thread
        ));
        assert!(!presented.holds.holds(0x4000), "the draw has finished");
    }

    /// With no scanout and no presented surface, display 0's window draws nothing, and the window
    /// of a display after it clears its drawable to black: one render pass, which copies and
    /// draws nothing of the guest's; once the guest sets a scanout there, a pass draws the
    /// scanout, and nothing is copied
    #[test]
    fn a_display_after_display_0_draws_black_while_the_guest_shows_nothing_there() {
        let platform = Arc::new(FakePlatform::new());
        let region = Arc::new(Region::new(reims_vgpu_graphics::REGION_SIZE as usize).unwrap());
        let presented = Arc::new(Presented::<FakePlatform>::default());
        let count =
            |calls: &[Call], sel: &str| calls.iter().filter(|c| c.sel.starts_with(sel)).count();
        let display_0 = Arc::new(Shown::default());
        let draw =
            ScanoutDraw::new(Arc::clone(&platform), &region, &display_0, &presented).unwrap();
        let drawable = drawable(&draw);
        assert!(drawn_shown(&draw, &drawable, WHOLE).is_none());

        let display_1 = Arc::new(Shown {
            black_undriven: true,
            ..Shown::default()
        });
        let draw =
            ScanoutDraw::new(Arc::clone(&platform), &region, &display_1, &presented).unwrap();
        let log = platform.call_log();
        let mark = log.mark();
        let (_black, hold) = drawn_shown(&draw, &drawable, WHOLE).expect("a black draw");
        assert!(hold.is_none());
        let calls = log.since(mark);
        assert_eq!(count(&calls, "renderCommandEncoderWithDescriptor:"), 1);
        assert_eq!(count(&calls, "copyFrom"), 0);
        assert_eq!(count(&calls, "drawPrimitives"), 0);

        *display_1.scanout.lock() = Some(SCANOUT);
        let mark = log.mark();
        let _scanout = drawn_shown(&draw, &drawable, WHOLE).expect("the scanout's draw");
        let calls = log.since(mark);
        assert_eq!(count(&calls, "drawPrimitives"), 1, "{calls:?}");
        assert_eq!(count(&calls, BLIT), 0, "{calls:?}");
    }

    /// On the runtime's own device a presented surface is drawn from the runtime's texture, through
    /// the display's view of it, with no import of its pages and no compare kernel
    #[test]
    fn on_the_runtimes_device_a_surface_is_drawn_from_its_texture() {
        let (platform, draw, presented, drawable) = rig();
        let surface = texture(&draw, 80);
        let view = Arc::<ShownView<FakePlatform>>::default();
        *presented.texture.lock() = Some(ShownTexture {
            texture: surface.clone_ref(),
            view: Arc::clone(&view),
            hold: Arc::new(DisplayHold {
                span: None,
                answers: Mutex::default(),
                queued: false,
                stamps: Default::default(),
                handed: Default::default(),
                unfinished: AtomicBool::new(false),
            }),
        });
        let log = platform.call_log();
        let mark = log.mark();
        let _ = draw.encode(&drawable, WHOLE, None, None).unwrap();
        let calls = log.since(mark);
        assert!(
            !calls
                .iter()
                .any(|c| c.sel.starts_with("newBufferWithBytesNoCopy")
                    || c.sel.starts_with("dispatchThreadgroups"))
        );
        let viewed: Vec<_> = (calls.iter())
            .filter(|c| c.sel == NEW_VIEW)
            .map(|c| c.obj)
            .collect();
        assert_eq!(viewed, [surface.id()]);
        let made = view.made().expect("the display's view");
        assert_eq!(fragment_textures(&platform, mark), [(made.id(), 0)]);
    }

    /// `copyFromTexture:…toBuffer:…`, the shown frame's middle row's copy.
    const COPY_OUT: &str = "copyFromTexture:sourceSlice:sourceLevel:sourceOrigin:sourceSize:\
                            toBuffer:destinationOffset:destinationBytesPerRow:\
                            destinationBytesPerImage:";

    /// With the shown frame's row on, a window's draw of a presented surface copies the middle
    /// row it drew inside the image's region out of the drawable, after the frame's draw (a pass
    /// that samples the surface over the region, which is of another size) and before the
    /// cursor's pass, into a buffer of its own, and once the draw has finished logs it
    /// two bits a pixel, with the latest present's number, how many presents the draw took, and
    /// the IOSurface ID shown; a draw that does not complete logs that the row was not read
    #[test]
    fn a_draw_of_a_presented_surface_logs_the_middle_row_it_drew_once_it_has_finished() {
        const BEGIN: &str = "renderCommandEncoderWithDescriptor:";
        let logs = reims_vgpu_vulkan::core::testkit::logs::capture();
        SHOWN_PIXELS_FORCED.store(true, Ordering::Relaxed);
        let (platform, draw, presented, drawable) = rig();
        let surface = texture(&draw, 80);
        let _hold = show_held(&presented, &surface, true);
        presented.surface_id.store(7, Ordering::Relaxed);
        let made = keep_new_buffers(&platform, 8);
        let region = PixelRect {
            x: 8,
            y: 4,
            width: 16,
            height: 20,
        };
        let cursor = drawn_cursor();
        let log = platform.call_log();
        for status in [CommandBufferStatus::COMPLETED, CommandBufferStatus::ERROR] {
            let mark = log.mark();
            let (command_buffer, presents) =
                draw.encode(&drawable, region, Some(&cursor), None).unwrap();
            let calls = log.since(mark);
            let sels: Vec<_> = calls.iter().map(|c| c.sel).collect();
            // The frame's pass, which samples the surface over the region (the module doc,
            // "Sizes"), is the first; the cursor's pass is the last.
            let frame = sels.iter().position(|s| *s == BEGIN);
            let row = sels
                .iter()
                .position(|s| *s == COPY_OUT)
                .expect("the row's copy");
            let pass = sels
                .iter()
                .rposition(|s| *s == BEGIN)
                .expect("the cursor's pass");
            assert!(
                frame.expect("the frame's pass") < row && row < pass,
                "{sels:?}"
            );
            let copy = &calls[row];
            assert_eq!(copy.args[0].as_obj(), Some(drawable.id()));
            assert_eq!(copy.args[3], Arg::val(&MtlOrigin::new(8, 14, 0)));
            assert_eq!(copy.args[4], Arg::val(&MtlSize::new(16, 1, 1)));
            assert_eq!(copy.args[7], Arg::U64(64));
            let id = copy.args[5].as_obj().expect("the row's buffer");
            {
                let made = made.lock();
                let buffer = made
                    .iter()
                    .find(|b| b.id() == id)
                    .expect("the row's buffer");
                assert_eq!(buffer.length(), 64);
                // Four pixels each, B, G, R, A: black, white, the green of a picture of zeros,
                // grey.
                let pixels: Vec<u8> = [[0, 0, 0, 255], [255, 255, 255, 255], [0, 135, 0, 255]]
                    .into_iter()
                    .chain([[128, 128, 128, 255]])
                    .flat_map(|p| [p; 4])
                    .flatten()
                    .collect();
                let contents: *mut u8 = buffer.contents().as_ptr();
                // SAFETY: the fake buffer's contents are its 64 bytes, which nothing else writes.
                unsafe { std::ptr::copy_nonoverlapping(pixels.as_ptr(), contents, 64) };
            }
            presents.after(&command_buffer);
            no_catch(command_buffer.commit());
            assert!(platform.world().complete(
                command_buffer.id(),
                status,
                None,
                CompleteOn::Thread
            ));
        }
        let lines: Vec<String> = (logs.take().into_iter())
            .filter(|(level, target, _)| *level == log::Level::Debug && target == SHOWN_PIXELS)
            .map(|(_, _, line)| line)
            .collect();
        let head = "present none (0 taken), IOSurface 7, drawable 64x32, row 14 from x 8, 16 wide";
        assert_eq!(
            lines,
            [
                format!("{head}: middle 0055aaff"),
                format!(
                    "{head}: not read, the draw ended {:?}",
                    CommandBufferStatus::ERROR
                ),
            ]
        );
    }

    /// With the shown frame's row off, as where the filter does not name its target, a window's
    /// draw of a presented surface copies nothing out of the drawable, makes no buffer for it,
    /// and adds no handler of its own: the one completed handler is the draw's hold of the
    /// surface's block (`DrawnPresents::after`). The pass's own pipeline and strip are made at
    /// the first draw, before the one looked at
    #[test]
    fn with_the_shown_frame_s_row_off_a_draw_copies_and_makes_nothing_of_it() {
        let (platform, draw, presented, drawable) = rig();
        let surface = texture(&draw, 80);
        let _hold = show_held(&presented, &surface, true);
        let log = platform.call_log();
        let _ = draw.encode(&drawable, WHOLE, None, None).unwrap();
        let mark = log.mark();
        let (command_buffer, presents) = draw.encode(&drawable, WHOLE, None, None).unwrap();
        presents.after(&command_buffer);
        let sels: Vec<_> = log.since(mark).iter().map(|c| c.sel).collect();
        assert!(!sels.contains(&COPY_OUT), "{sels:?}");
        assert!(!sels.contains(&NEW_BUFFER), "{sels:?}");
        let handlers = (sels.iter())
            .filter(|s| s.starts_with("addCompletedHandler"))
            .count();
        assert_eq!(handlers, 1, "{sels:?}");
    }

    /// A row's pixels, two bits each, four to a byte from its high bits: black at most 64 in
    /// every channel, white at least 192 in every one, green at least 64 and 48 over red and
    /// over blue, anything else 3; a last byte of fewer pixels padded with 0. A picture of zeros
    /// shows green: (0, 77, 0) under BT.709, (0, 87, 0) as a user's report measured it, and
    /// (0, 135, 0) under BT.601
    #[test]
    fn a_row_s_pixels_are_two_bits_each_by_their_class() {
        let row: Vec<u8> = [
            [64, 64, 64, 0],
            [192, 192, 192, 0],
            [16, 65, 17, 0],
            [18, 65, 16, 0],
            [65, 0, 0, 0],
        ]
        .into_iter()
        .flatten()
        .collect();
        assert_eq!(row_classes(&row), "1bc0");
        let zeros: Vec<u8> = [[0, 77, 0, 0], [0, 87, 0, 0], [0, 135, 0, 0], [0, 64, 0, 0]]
            .into_iter()
            .flatten()
            .collect();
        assert_eq!(row_classes(&zeros), "a8");
        assert_eq!(row_classes(&[]), "");
    }

    /// A cursor of a 4 × 4 glyph, its hot spot at (1, 1), at (10, 20) in a 64 × 32 mode.
    fn drawn_cursor() -> DrawnCursor {
        DrawnCursor {
            glyph: Arc::new(reims_vgpu_window::Glyph {
                width: 4,
                height: 4,
                hot_spot: (1, 1),
                rgba: vec![0x80; 64],
            }),
            mode: (64, 32),
            at: (10, 20),
        }
    }

    /// Where the window draws the guest's cursor, the draw puts its glyph over the frame, after
    /// the frame's pass, in a render pass of its own: a pipeline of the present shaders that
    /// blends, made once for the drawable's format; the glyph's texture, made and filled once
    /// for each glyph; the glyph's rectangle as the viewport, its hot spot at the cursor, and the
    /// scissor; and one draw of the strip. The next frame with the same glyph makes nothing; a
    /// new glyph makes its texture alone. With no cursor, and while the display's panel is off,
    /// the draw has no pass of the cursor's. (A first frame with no cursor makes the frame's own
    /// pipeline and the texture over the scanout's pixels first.)
    #[test]
    fn the_guest_s_cursor_is_drawn_over_the_frame_in_a_pass_of_its_own() {
        const BEGIN: &str = "renderCommandEncoderWithDescriptor:";
        let (platform, draw, _, drawable) = rig();
        let log = platform.call_log();
        let cursor = drawn_cursor();
        let _ = draw.encode(&drawable, WHOLE, None, None).unwrap();
        let read = scanout_read(&draw);
        let frame_viewport = Arg::val(&MtlViewport {
            origin_x: 0.0,
            origin_y: 0.0,
            width: 64.0,
            height: 32.0,
            znear: 0.0,
            zfar: 1.0,
        });

        let mark = log.mark();
        let _ = draw.encode(&drawable, WHOLE, Some(&cursor), None).unwrap();
        let calls = log.since(mark);
        let sels: Vec<_> = calls.iter().map(|c| c.sel).collect();
        assert_eq!(sels.iter().filter(|s| **s == BEGIN).count(), 2, "{sels:?}");
        assert_eq!(count_since(&platform, mark, BLIT), 0);
        let pipelines: Vec<_> = (calls.iter())
            .filter(|c| c.sel == NEW_PIPELINE)
            .map(|c| format!("{:?}", c.args[0]))
            .collect();
        assert_eq!(pipelines.len(), 1, "{pipelines:?}");
        assert!(pipelines[0].contains("reims-vgpu.display-cursor"));
        assert!(pipelines[0].contains("blending_enabled: true"));
        let filled: Vec<_> = (calls.iter())
            .filter(|c| c.sel == REPLACE)
            .map(|c| c.obj)
            .collect();
        assert_eq!(filled.len(), 1);
        assert_eq!(count_since(&platform, mark, NEW_TEXTURE), 1);
        assert_eq!(
            fragment_textures(&platform, mark),
            [(read, 0), (filled[0], 0)]
        );
        let arg = |sel: &str| {
            (calls.iter())
                .filter(|c| c.sel == sel)
                .map(|c| c.args[0].clone())
                .collect::<Vec<_>>()
        };
        assert_eq!(
            arg("setViewport:"),
            [
                frame_viewport.clone(),
                Arg::val(&MtlViewport {
                    origin_x: 9.0,
                    origin_y: 19.0,
                    width: 4.0,
                    height: 4.0,
                    znear: 0.0,
                    zfar: 1.0,
                })
            ]
        );
        assert_eq!(
            arg("setScissorRect:"),
            [Arg::val(&MtlScissorRect {
                x: 9,
                y: 19,
                width: 4,
                height: 4,
            })]
        );
        let draws: Vec<_> = (calls.iter()).filter(|c| c.sel == DRAW).collect();
        assert_eq!(draws.len(), 2, "the frame's, then the cursor's");
        assert_eq!(
            draws[1].args,
            [Arg::U64(TRIANGLE_STRIP), Arg::U64(0), Arg::U64(4)]
        );

        // The same glyph again: nothing made.
        let mark = log.mark();
        let _ = draw.encode(&drawable, WHOLE, Some(&cursor), None).unwrap();
        for made in [NEW_PIPELINE, NEW_TEXTURE, REPLACE] {
            assert_eq!(count_since(&platform, mark, made), 0, "{made}");
        }
        assert_eq!(
            fragment_textures(&platform, mark),
            [(read, 0), (filled[0], 0)]
        );
        assert_eq!(count_since(&platform, mark, DRAW), 2);

        // A new glyph: its texture alone.
        let moved = DrawnCursor {
            at: (11, 20),
            ..drawn_cursor()
        };
        let mark = log.mark();
        let _ = draw.encode(&drawable, WHOLE, Some(&moved), None).unwrap();
        assert_eq!(count_since(&platform, mark, NEW_PIPELINE), 0);
        assert_eq!(count_since(&platform, mark, NEW_TEXTURE), 1);
        assert_eq!(count_since(&platform, mark, REPLACE), 1);
        assert_ne!(
            fragment_textures(&platform, mark),
            [(read, 0), (filled[0], 0)]
        );

        // No cursor, and the panel off: the frame's pass alone, then none that draws.
        let mark = log.mark();
        let _ = draw.encode(&drawable, WHOLE, None, None).unwrap();
        assert_eq!(count_since(&platform, mark, BEGIN), 1);
        assert_eq!(fragment_textures(&platform, mark), [(read, 0)]);
        draw.shown
            .asleep
            .store(true, std::sync::atomic::Ordering::Release);
        let mark = log.mark();
        let _ = draw.encode(&drawable, WHOLE, Some(&moved), None).unwrap();
        assert_eq!(count_since(&platform, mark, DRAW), 0);
    }

    /// The window's overlay is drawn over the frame and the cursor, in a pass of its own after
    /// both: a blending pipeline of its own, made once; its image's texture, made and filled once
    /// for each image; its rectangle at its place, a pixel to a pixel, as the viewport, and the
    /// scissor. It is drawn while the panel is off too, where the cursor is not, and where the
    /// display has nothing to draw, over a clear of the drawable
    #[test]
    fn the_window_s_overlay_is_drawn_over_everything_in_a_pass_of_its_own() {
        const BEGIN: &str = "renderCommandEncoderWithDescriptor:";
        let (platform, draw, _, drawable) = rig();
        let log = platform.call_log();
        let cursor = drawn_cursor();
        let overlay = DrawnOverlay {
            image: Arc::new(reims_vgpu_window::Glyph {
                width: 8,
                height: 4,
                hot_spot: (0, 0),
                rgba: vec![0xff; 128],
            }),
            at: (2, 3),
        };
        // The frame's own pipeline and the texture over the scanout's pixels, made first.
        let _ = draw.encode(&drawable, WHOLE, None, None).unwrap();

        let mark = log.mark();
        let _ = draw
            .encode(&drawable, WHOLE, Some(&cursor), Some(&overlay))
            .unwrap();
        let calls = log.since(mark);
        let sels: Vec<_> = calls.iter().map(|c| c.sel).collect();
        let passes: Vec<_> = (sels.iter().enumerate())
            .filter(|(_, s)| **s == BEGIN)
            .map(|(at, _)| at)
            .collect();
        assert_eq!(
            passes.len(),
            3,
            "the frame's, the cursor's, then the overlay's: {sels:?}"
        );
        assert_eq!(count_since(&platform, mark, BLIT), 0);
        let pipelines: Vec<_> = (calls.iter())
            .filter(|c| c.sel == NEW_PIPELINE)
            .map(|c| format!("{:?}", c.args[0]))
            .collect();
        assert_eq!(pipelines.len(), 2, "{pipelines:?}");
        assert!(pipelines[0].contains("reims-vgpu.display-cursor"));
        assert!(pipelines[1].contains("reims-vgpu.display-overlay"));
        assert!(pipelines[1].contains("blending_enabled: true"));
        assert_eq!(count_since(&platform, mark, NEW_TEXTURE), 2);
        assert_eq!(count_since(&platform, mark, REPLACE), 2);
        let arg = |sel: &str| {
            (calls.iter())
                .filter(|c| c.sel == sel)
                .map(|c| c.args[0].clone())
                .collect::<Vec<_>>()
        };
        assert_eq!(
            arg("setViewport:")[2],
            Arg::val(&MtlViewport {
                origin_x: 2.0,
                origin_y: 3.0,
                width: 8.0,
                height: 4.0,
                znear: 0.0,
                zfar: 1.0,
            })
        );
        assert_eq!(
            arg("setScissorRect:")[1],
            Arg::val(&MtlScissorRect {
                x: 2,
                y: 3,
                width: 8,
                height: 4,
            })
        );
        assert_eq!(count_since(&platform, mark, DRAW), 3);

        // The same image again: nothing made.
        let mark = log.mark();
        let _ = draw.encode(&drawable, WHOLE, None, Some(&overlay)).unwrap();
        for made in [NEW_PIPELINE, NEW_TEXTURE, REPLACE] {
            assert_eq!(count_since(&platform, mark, made), 0, "{made}");
        }
        assert_eq!(
            count_since(&platform, mark, DRAW),
            2,
            "the frame's, the overlay's"
        );

        // The panel off: the overlay over black, with no cursor.
        draw.shown
            .asleep
            .store(true, std::sync::atomic::Ordering::Release);
        let mark = log.mark();
        let _ = draw
            .encode(&drawable, WHOLE, Some(&cursor), Some(&overlay))
            .unwrap();
        assert_eq!(count_since(&platform, mark, DRAW), 1);

        // Nothing of the display's to draw: a clear, then the overlay; with no overlay, nothing.
        let region = Arc::new(Region::new(reims_vgpu_graphics::REGION_SIZE as usize).unwrap());
        let presented = Arc::new(Presented::<FakePlatform>::default());
        let empty = Arc::new(Shown::default());
        let draw = ScanoutDraw::new(Arc::clone(&platform), &region, &empty, &presented).unwrap();
        assert!(draw.encode(&drawable, WHOLE, None, None).is_none());
        assert!(!draw.shows_something());
        let mark = log.mark();
        let _ = draw
            .encode(&drawable, WHOLE, None, Some(&overlay))
            .expect("a draw");
        let sels = log.sels_since(mark);
        assert_eq!(sels.iter().filter(|s| **s == BEGIN).count(), 2, "{sels:?}");
        assert_eq!(count_since(&platform, mark, DRAW), 1);
    }

    /// A frame encoded ahead of its image is the draw's, its presents taken then, where the
    /// display still shows what it showed at its encode, a refresh between them or not. Where a
    /// present, the colour, the scanout or the panel changed since, it is dropped with nothing
    /// committed and its surface's block let go of, and the frame encoded next reads what the
    /// display shows then
    #[test]
    fn a_frame_encoded_ahead_is_drawn_only_while_the_display_shows_the_same() {
        use reims_vgpu_graphics::PresentAnswer;
        let (platform, draw, presented, drawable) = rig();
        let log = platform.call_log();
        let taken = || presented.answers.taken();
        let there = Frame::for_tests();
        let ahead = || {
            draw.encode_ahead(&drawable, WHOLE, None, None)
                .expect("a frame")
        };
        presented.answers.shown(PresentAnswer::of_none(), taken());
        let surfaces = [
            texture_sized(&draw, 80, (64, 32)),
            texture_sized(&draw, 80, (64, 32)),
        ];
        let first = show_held(&presented, &surfaces[0], true);

        let frame = ahead();
        assert_eq!(first.strong_count(), 2, "the frame holds its surface");
        presented
            .answers
            .refreshed(std::time::Duration::from_millis(16));
        let drawn = draw.still_shown(frame, there).ok();
        let (command_buffer, presents) = drawn.expect("the same display");
        assert_eq!(presents.latest().0, Some(0));
        presents.after(&command_buffer);
        command_buffer.commit().unwrap();

        // A present, as `Presented::show` makes it: the texture, the count, then its number.
        let mark = log.mark();
        let frame = ahead();
        let held = first.strong_count();
        let second = show_held(&presented, &surfaces[1], true);
        presented.changed();
        presented.answers.shown(PresentAnswer::of_none(), taken());
        assert!(draw.still_shown(frame, there).is_err(), "a newer present");
        assert_eq!(
            first.strong_count(),
            held - 2,
            "the display's and the frame's"
        );
        assert!(!log.sels_since(mark).contains(&"commit"));
        let again = ahead();
        assert_eq!(second.strong_count(), 2, "the newer surface");
        let drawn = draw.still_shown(again, there).ok();
        let (_, presents) = drawn.expect("the same display");
        assert_eq!(presents.latest(), (Some(1), 1), "the newer present, taken");
        drop(presents);

        let frame = ahead();
        set_color(&presented, 1, [None, None, None, None]);
        presented.changed();
        assert!(draw.still_shown(frame, there).is_err(), "the colour");
        let frame = ahead();
        draw.shown.set_scanout(None);
        assert!(draw.still_shown(frame, there).is_err(), "the scanout");
        let frame = ahead();
        draw.shown.set_asleep(true);
        assert!(draw.still_shown(frame, there).is_err(), "the panel");
    }

    /// While a draw waits for its image, one frame is encoded each time the display shows something
    /// new, and none of what the window's last frame showed: a present shown during the wait is the
    /// frame drawn, the one encoded before it dropped
    #[test]
    fn a_frame_is_encoded_ahead_each_time_the_display_shows_something_new() {
        use reims_vgpu_graphics::PresentAnswer;
        let (_platform, draw, presented, drawable) = rig();
        let there = Frame::for_tests();
        let encodes = std::cell::Cell::new(0);
        let encode = || {
            encodes.set(encodes.get() + 1);
            draw.encode_ahead(&drawable, WHOLE, None, None)
        };
        let surfaces = [0; 2].map(|_| texture_sized(&draw, 80, (64, 32)));
        let present = |n: usize| {
            let _ = show_held(&presented, &surfaces[n], true);
            presented.changed();
            let taken = presented.answers.taken();
            presented.answers.shown(PresentAnswer::of_none(), taken);
        };
        // A wait of `steps` steps, the display presented to in the second where `during` says.
        let waited = |showed, steps, during| {
            let mut step = 0;
            encodes.set(0);
            draw.encode_until(showed, encode, || {
                step += 1;
                if during && step == 2 {
                    present(1);
                }
                step == steps
            })
        };
        present(0);
        let ahead = waited(None, 4, false).expect("a frame");
        assert_eq!(encodes.get(), 1, "one frame, however long the wait");
        let showed = ahead.showed();
        assert!(draw.still_shown(ahead, there).is_ok());

        assert!(waited(Some(showed), 4, false).is_none());
        assert_eq!(encodes.get(), 0, "the window shows it already");

        let ahead = waited(Some(showed), 4, true).expect("the present's frame");
        assert_eq!(encodes.get(), 1, "the present's alone");
        assert!(draw.still_shown(ahead, there).is_ok());

        let ahead = waited(None, 4, true).expect("the present's frame");
        assert_eq!(
            encodes.get(),
            2,
            "the frame before the present, and the present's"
        );
        assert_eq!(ahead.showed(), draw.showing());
        let (_, presents) = draw.still_shown(ahead, there).ok().expect("the same");
        assert_eq!(presents.latest().0, Some(2));

        // The last step's present is encoded once the image is there.
        let ahead = waited(None, 2, true).expect("the frame before it");
        assert!(draw.still_shown(ahead, there).is_err());
    }

    /// A death in the cursor's pass refuses that draw alone: the pass's encoder is ended after
    /// it, nothing is committed, and the next draw draws the frame and the cursor and commits
    #[test]
    fn a_death_in_the_cursor_s_pass_refuses_that_draw_alone() {
        use reims_vgpu_vulkan::core::testkit::Step;
        let (platform, draw, _, drawable) = rig();
        let log = platform.call_log();
        let cursor = drawn_cursor();
        // The frame's draw runs; the cursor's, the second, dies.
        platform.script().after(DRAW, 1, Step::crash());
        let mark = log.mark();
        assert!(draw.encode(&drawable, WHOLE, Some(&cursor), None).is_none());
        let sels = log.sels_since(mark);
        let died = sels.iter().rposition(|s| *s == DRAW).expect("the draw");
        assert_eq!(sels.iter().filter(|s| **s == DRAW).count(), 2, "{sels:?}");
        assert_eq!(&sels[died + 1..], ["endEncoding"], "{sels:?}");
        assert!(!sels.contains(&"commit"));

        let mark = log.mark();
        let (command_buffer, presents) =
            (draw.encode(&drawable, WHOLE, Some(&cursor), None)).expect("a draw");
        presents.after(&command_buffer);
        command_buffer.commit().unwrap();
        let sels = log.sels_since(mark);
        assert_eq!(
            sels.iter().filter(|s| **s == DRAW).count(),
            2,
            "the frame's, then the cursor's: {sels:?}"
        );
        assert!(sels.contains(&"commit"));
    }

    /// On the host's GPU, the cursor's pass puts the guest's glyph over the frame by its alpha where the
    /// guest put its hot spot, at a pixel of the drawable to a pixel of the glyph, and keeps
    /// every other pixel of the frame: an opaque pixel of the glyph replaces the frame's, a half
    /// transparent one is blended over it, a transparent one leaves it
    #[test]
    fn on_vulkan_the_cursor_s_pass_blends_the_glyph_over_the_frame() {
        let platform = crate::rt_test_end::platform();
        crate::entry::run(|| cursor_blends_over_the_frame(&platform));
    }

    /// [`on_vulkan_the_cursor_s_pass_blends_the_glyph_over_the_frame`]'s body, inside the
    /// library's entry.
    fn cursor_blends_over_the_frame<P: ApiPlatform>(platform: &Arc<P>) {
        use reims_vgpu_graphics::wire::RGFX_ALLOCATIONS_OFFSET;

        let (width, height) = (64_u32, 32_u32);
        let region = Arc::new(crate::platform::test_region(
            &**platform,
            reims_vgpu_graphics::REGION_SIZE as usize,
        ));
        // The scanout, BGRA: each pixel its own blue and green, red 0x40.
        let frame = |x: u32, y: u32| [(x * 4) as u8, (y * 8) as u8, 0x40, 0xff];
        let scanout: Vec<u8> = (0..height)
            .flat_map(|y| (0..width).flat_map(move |x| frame(x, y)))
            .collect();
        // SAFETY: the scanout lies inside the region, mapped while it lives.
        unsafe {
            let base = region.base().add(RGFX_ALLOCATIONS_OFFSET as usize);
            std::ptr::copy_nonoverlapping(scanout.as_ptr(), base, scanout.len());
        }
        let shown = Arc::new(Shown::default());
        *shown.scanout.lock() = Some(Scanout {
            width,
            height,
            stride: width * 4,
            offset: RGFX_ALLOCATIONS_OFFSET,
        });
        let presented = Arc::new(Presented::<P>::default());
        let draw = ScanoutDraw::new(Arc::clone(platform), &region, &shown, &presented).unwrap();
        // A 4 × 2 glyph, RGBA: opaque white, opaque red, half transparent white, transparent;
        // then opaque blue, half transparent black, transparent, opaque green.
        let glyph: Vec<u8> = [
            [0xff, 0xff, 0xff, 0xff],
            [0xff, 0x00, 0x00, 0xff],
            [0xff, 0xff, 0xff, 0x80],
            [0x12, 0x34, 0x56, 0x00],
            [0x00, 0x00, 0xff, 0xff],
            [0x00, 0x00, 0x00, 0x80],
            [0xff, 0xff, 0xff, 0x00],
            [0x00, 0xff, 0x00, 0xff],
        ]
        .concat();
        let cursor = DrawnCursor {
            glyph: Arc::new(reims_vgpu_window::Glyph {
                width: 4,
                height: 2,
                hot_spot: (1, 1),
                rgba: glyph.clone(),
            }),
            mode: (64, 32),
            at: (21, 11),
        };
        let descriptor = platform.texture_descriptor(&TextureDesc {
            pixel_format: 80,
            width: u64::from(width),
            height: u64::from(height),
            usage: 0x1 | 0x4,
            resource_options: Some(0),
            ..TextureDesc::default()
        });
        let target = (platform.metal_device(None).unwrap())
            .new_texture(&descriptor)
            .unwrap();
        let image = PixelRect {
            x: 0,
            y: 0,
            width: u64::from(width),
            height: u64::from(height),
        };
        let (command_buffer, presents) = draw.encode(&target, image, Some(&cursor), None).unwrap();
        command_buffer.commit().unwrap();
        command_buffer.wait_until_completed();
        drop(presents);
        let mut bytes = vec![0; (width * height * 4) as usize];
        platform.read_pixels(&target, &mut bytes, (width * 4) as usize);
        // The glyph's top left is at (20, 10).
        for y in 0..height {
            for x in 0..width {
                let at = ((y * width + x) * 4) as usize;
                let got = &bytes[at..at + 4];
                let under = frame(x, y);
                let expected = if (20..24).contains(&x) && (10..12).contains(&y) {
                    let g = (((y - 10) * 4 + (x - 20)) * 4) as usize;
                    let [r, gr, b, a] = [glyph[g], glyph[g + 1], glyph[g + 2], glyph[g + 3]];
                    let a = f32::from(a) / 255.0;
                    let over = |c: u8, d: u8| f32::from(c) * a + f32::from(d) * (1.0 - a);
                    // The drawable is BGRA.
                    [
                        over(b, under[0]),
                        over(gr, under[1]),
                        over(r, under[2]),
                        255.0,
                    ]
                } else {
                    under.map(f32::from)
                };
                let off = (got.iter().zip(expected))
                    .map(|(g, e)| (f32::from(*g) - e).abs())
                    .fold(0.0, f32::max);
                assert!(
                    off <= 2.0,
                    "pixel ({x}, {y}): {got:?}, expected {expected:?}"
                );
            }
        }
    }

    /// A 64 × 32 texture of `format` on the sink's device.
    fn texture(
        draw: &ScanoutDraw<FakePlatform>,
        format: u64,
    ) -> <FakePlatform as Platform>::Texture {
        let descriptor = draw.platform.texture_descriptor(&TextureDesc {
            pixel_format: format,
            width: 64,
            height: 32,
            ..TextureDesc::default()
        });
        draw.device.new_texture(&descriptor).unwrap()
    }

    /// A 64 × 32 BGRA8 drawable, which the display renders into: of
    /// `MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget`, as a frame target's.
    fn drawable(draw: &ScanoutDraw<FakePlatform>) -> <FakePlatform as Platform>::Texture {
        let descriptor = draw.platform.texture_descriptor(&TextureDesc {
            pixel_format: 80,
            width: 64,
            height: 32,
            usage: 0x1 | 0x4,
            ..TextureDesc::default()
        });
        draw.device.new_texture(&descriptor).unwrap()
    }

    /// The bytes of a buffer the fake platform made.
    fn bytes_of(buffer: &<FakePlatform as Platform>::Buffer) -> Vec<u8> {
        let length = usize::try_from(buffer.length()).unwrap();
        let contents: *const u8 = buffer.contents().as_ptr();
        // SAFETY: the fake buffer's contents are `length` bytes it holds while it lives.
        unsafe { std::slice::from_raw_parts(contents, length) }.to_vec()
    }

    fn floats(entries: &[[f32; 4]]) -> Vec<u8> {
        entries
            .iter()
            .flatten()
            .flat_map(|f| f.to_le_bytes())
            .collect()
    }

    /// The display's colour becomes `stages`, its `changes`-th change.
    fn set_color(presented: &Presented<FakePlatform>, changes: u64, stages: [Option<Table>; 4]) {
        *presented.color.lock() = (changes, Arc::new(DisplayColor { stages }));
    }

    /// The fragment buffers a draw since `mark` bound, by index.
    fn fragment_buffers(platform: &FakePlatform, mark: u64) -> Vec<(u64, ObjId)> {
        platform
            .call_log()
            .since(mark)
            .into_iter()
            .filter(|c| c.sel == FRAGMENT_BUFFER)
            .map(|c| (c.args[2].as_u64().unwrap(), c.args[0].as_obj().unwrap()))
            .collect()
    }

    /// The buffers a test keeps alive.
    type Made = Mutex<Vec<<FakePlatform as Platform>::Buffer>>;

    /// The buffers the fake platform makes from here on, kept alive (up to `n`).
    fn keep_new_buffers(platform: &FakePlatform, n: usize) -> Arc<Made> {
        let made: Arc<Made> = Arc::default();
        for _ in 0..n {
            let made = Arc::clone(&made);
            platform
                .world()
                .on_new::<kind::Buffer>(move |b| made.lock().push(b.clone_ref()));
        }
        made
    }

    /// A death in a draw (the platform's, at the scanout's pass, or at a draw through the
    /// display's colour) refuses that draw alone: it answers nothing, the encoder it held open is
    /// ended after the death, nothing is committed, and the next draw draws. The colour's pass,
    /// with no table (a death in a draw through the colour's table:
    /// `a_death_in_a_table_s_draw_refuses_that_draw_alone`)
    #[test]
    fn a_death_in_a_draw_refuses_that_draw_alone() {
        use reims_vgpu_vulkan::core::testkit::Step;
        let (platform, draw, presented, drawable) = rig();
        draw.without_tables();
        let log = platform.call_log();
        let region = PixelRect {
            x: 0,
            y: 0,
            width: 64,
            height: 32,
        };
        let post: Table = Arc::from(vec![[0.0, 0.0, 0.0, 0.0], [0.5, 0.25, 1.0, 0.0]]);
        for (at, color) in [(DRAW, None), (DRAW, Some(post))] {
            if let Some(post) = color {
                set_color(&presented, 1, [None, None, None, Some(post)]);
            }
            platform.script().push(at, Step::crash());
            let mark = log.mark();
            assert!(draw.encode(&drawable, region, None, None).is_none());
            let sels = log.sels_since(mark);
            let died = sels
                .iter()
                .position(|s| *s == at)
                .expect("the call that died");
            assert_eq!(&sels[died + 1..], ["endEncoding"], "{sels:?}");
            assert!(!sels.contains(&"commit"));

            let mark = log.mark();
            let (command_buffer, presents) =
                draw.encode(&drawable, region, None, None).expect("a draw");
            presents.after(&command_buffer);
            command_buffer.commit().unwrap();
            let sels = log.sels_since(mark);
            assert_eq!(sels.iter().filter(|s| **s == at).count(), 1, "{sels:?}");
            assert!(sels.contains(&"commit"));
        }
    }

    /// A death in a draw through the colour's table refuses that draw alone, wherever it comes:
    /// at the upload of the ramp the table is drawn from, at the draw of the table, or at the draw
    /// of the frame through it. Every encoder the draw began is ended, the one open at the death
    /// after it, nothing is committed, and the next draw draws the table and the frame through it
    /// and commits
    #[test]
    fn a_death_in_a_table_s_draw_refuses_that_draw_alone() {
        use reims_vgpu_vulkan::core::testkit::Step;
        const BEGIN: &str = "renderCommandEncoderWithDescriptor:";
        let (platform, draw, presented, drawable) = rig();
        let log = platform.call_log();
        let region = PixelRect {
            x: 0,
            y: 0,
            width: 64,
            height: 32,
        };
        let surface = texture(&draw, 94);
        *presented.texture.lock() = Some(ShownTexture {
            texture: surface.clone_ref(),
            view: Arc::default(),
            hold: Arc::new(DisplayHold {
                span: None,
                answers: Mutex::default(),
                queued: false,
                stamps: Default::default(),
                handed: Default::default(),
                unfinished: AtomicBool::new(false),
            }),
        });
        let post: Table = Arc::from(vec![[0.0, 0.0, 0.0, 0.0], [0.5, 0.25, 1.0, 0.0]]);
        // Where it dies, and the calls of that selector before it that go through.
        for (changes, (at, before)) in (1..).zip([(REPLACE, 0), (DRAW, 0), (DRAW, 1)]) {
            set_color(
                &presented,
                changes,
                [None, None, None, Some(Arc::clone(&post))],
            );
            for _ in 0..before {
                platform.script().push(at, Step::Default);
            }
            platform.script().push(at, Step::crash());
            let mark = log.mark();
            assert!(
                draw.encode(&drawable, region, None, None).is_none(),
                "{at} {before}"
            );
            let sels = log.sels_since(mark);
            let died = sels
                .iter()
                .enumerate()
                .filter(|(_, s)| **s == at)
                .nth(before)
                .map(|(i, _)| i)
                .expect("the call that died");
            let ended = sels.iter().filter(|s| **s == "endEncoding").count();
            assert_eq!(
                sels.iter().filter(|s| **s == BEGIN).count(),
                ended,
                "every encoder ended: {sels:?}"
            );
            if at == DRAW {
                assert_eq!(&sels[died + 1..], ["endEncoding"], "{sels:?}");
            }
            assert!(!sels.contains(&"commit"), "{sels:?}");

            let mark = log.mark();
            let (command_buffer, presents) =
                draw.encode(&drawable, region, None, None).expect("a draw");
            presents.after(&command_buffer);
            command_buffer.commit().unwrap();
            let sels = log.sels_since(mark);
            assert_eq!(count_since(&platform, mark, DRAW), 2, "{sels:?}");
            assert!(sels.contains(&"commit"), "{sels:?}");
        }
    }

    /// With every stage off, the scanout is drawn into the drawable by the present shaders'
    /// pass, through the texture over its pixels, and nothing is copied; with a stage on, it is
    /// drawn through the same texture by the colour's function, with the properties at fragment
    /// buffer 0 (the matrix's rows, each stage's entry count) and the gamma tables at 1 to 3; the
    /// next draw of the same colour makes no buffer, texture or pipeline, and a change of the
    /// colour makes its buffers again. The colour's pass, with no table (the module doc;
    /// `a_color_with_no_matrix_draws_the_scanout_through_its_table`)
    #[test]
    fn a_color_draws_the_scanout_through_its_tables() {
        let (platform, draw, presented, drawable) = rig();
        draw.without_tables();
        let log = platform.call_log();

        // The first draw names the display's functions.
        let mark = log.mark();
        let _ = draw.encode(&drawable, WHOLE, None, None).unwrap();
        let named: Vec<_> = (log.since(mark).iter())
            .filter(|c| c.sel == NAMED)
            .map(|c| c.args[0].clone())
            .collect();
        let functions = [VERTEX].into_iter().chain(FRAGMENTS);
        assert_eq!(
            named,
            functions
                .map(|f| Arg::Str(f.to_owned()))
                .collect::<Vec<_>>()
        );
        assert_eq!(count_since(&platform, mark, BLIT), 0);
        assert_eq!(count_since(&platform, mark, DRAW), 1);
        let read = scanout_read(&draw);
        assert_eq!(fragment_textures(&platform, mark), [(read, 0)]);

        let post: Table = Arc::from(vec![[0.0, 0.0, 0.0, 0.0], [0.5, 0.25, 1.0, 0.0]]);
        set_color(&presented, 1, [None, None, None, Some(Arc::clone(&post))]);
        let mark = log.mark();
        let _ = draw.encode(&drawable, WHOLE, None, None).unwrap();
        assert_eq!(count_since(&platform, mark, NEW_PIPELINE), 1);
        assert_eq!(count_since(&platform, mark, BLIT), 0);
        assert_eq!(count_since(&platform, mark, NEW_TEXTURE), 0);
        assert_eq!(count_since(&platform, mark, NEW_OVER_BUFFER), 0);
        assert_eq!(count_since(&platform, mark, DRAW), 1);
        assert_eq!(fragment_textures(&platform, mark), [(read, 0)]);
        let bound = fragment_buffers(&platform, mark);
        assert_eq!(
            bound.iter().map(|(i, _)| *i).collect::<Vec<_>>(),
            [0, 1, 2, 3]
        );

        let buffers = draw.color_buffers(1, &presented.color().1).unwrap();
        assert_eq!(buffers.properties.id(), bound[0].1);
        let mut properties = floats(&[[0.0; 4]; 3]);
        for count in [0u32, 0, 0, 2] {
            properties.extend_from_slice(&count.to_le_bytes());
        }
        assert_eq!(bytes_of(&buffers.properties), properties);
        assert_eq!(bytes_of(&buffers.tables[0]), [0; 16]);
        assert_eq!(bytes_of(&buffers.tables[1]), [0; 16]);
        assert_eq!(bytes_of(&buffers.tables[2]), floats(&post));
        assert_eq!(buffers.tables[2].id(), bound[3].1);

        // The same colour again: nothing is made.
        let mark = log.mark();
        let _ = draw.encode(&drawable, WHOLE, None, None).unwrap();
        for made in [NEW_BUFFER, NEW_TEXTURE, NEW_PIPELINE, NAMED] {
            assert_eq!(count_since(&platform, mark, made), 0, "{made}");
        }
        assert_eq!(fragment_buffers(&platform, mark), bound);

        // A matrix and a plane table: the buffers are made again.
        let rows: Table = Arc::from(vec![
            [0.0, 1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.25],
        ]);
        let plane: Table = Arc::from(vec![[1.0, 1.0, 1.0, 0.0], [0.0, 0.0, 0.0, 0.0]]);
        set_color(
            &presented,
            2,
            [
                Some(Arc::clone(&plane)),
                None,
                Some(Arc::clone(&rows)),
                Some(post),
            ],
        );
        let mark = log.mark();
        let _ = draw.encode(&drawable, WHOLE, None, None).unwrap();
        assert_eq!(count_since(&platform, mark, NEW_BUFFER), 4);
        let buffers = draw.color_buffers(2, &presented.color().1).unwrap();
        let mut properties = floats(&rows);
        for count in [2u32, 0, 3, 2] {
            properties.extend_from_slice(&count.to_le_bytes());
        }
        assert_eq!(bytes_of(&buffers.properties), properties);
        assert_eq!(bytes_of(&buffers.tables[0]), floats(&plane));
        assert_eq!(
            fragment_buffers(&platform, mark)[0].1,
            buffers.properties.id()
        );

        // Every stage off again: the present shaders' pass, as before.
        set_color(&presented, 3, Default::default());
        let mark = log.mark();
        let _ = draw.encode(&drawable, WHOLE, None, None).unwrap();
        assert_eq!(count_since(&platform, mark, DRAW), 1);
        assert_eq!(count_since(&platform, mark, BLIT), 0);
        assert_eq!(fragment_textures(&platform, mark), [(read, 0)]);
    }

    /// A presented surface is drawn through the colour (a stage on) by the surface's colour
    /// function, in place of the present shaders' pass, sampled through the display's view
    /// of the surface (the module doc, "The display's view"). The colour's pass, with no table
    /// (`a_surface_takes_the_table_at_its_own_size_in_unorm`)
    #[test]
    fn a_color_draws_a_presented_surface_through_its_tables() {
        let (platform, draw, presented, drawable) = rig();
        draw.without_tables();
        let log = platform.call_log();
        let surface = texture(&draw, 80);
        let view = Arc::<ShownView<FakePlatform>>::default();
        *presented.texture.lock() = Some(ShownTexture {
            texture: surface.clone_ref(),
            view: Arc::clone(&view),
            hold: Arc::new(DisplayHold {
                span: None,
                answers: Mutex::default(),
                queued: false,
                stamps: Default::default(),
                handed: Default::default(),
                unfinished: AtomicBool::new(false),
            }),
        });
        let region = PixelRect {
            x: 0,
            y: 0,
            width: 64,
            height: 32,
        };
        let pre: Table = Arc::from(vec![[0.25, 0.25, 0.25, 0.0]]);
        set_color(&presented, 1, [None, Some(pre), None, None]);
        let mark = log.mark();
        let _ = draw.encode(&drawable, region, None, None).unwrap();
        let calls = log.since(mark);
        assert_eq!(calls.iter().filter(|c| c.sel == DRAW).count(), 1);
        assert_eq!(calls.iter().filter(|c| c.sel == BLIT).count(), 0);
        let sampled: Vec<_> = calls
            .iter()
            .filter(|c| c.sel == "setFragmentTexture:atIndex:")
            .map(|c| c.args[0].as_obj())
            .collect();
        let made = view.made().expect("the display's view");
        assert_eq!(sampled, [Some(made.id())]);
        assert_ne!(made.id(), surface.id());
        let bound = fragment_buffers(&platform, mark);
        assert_eq!(
            bound.iter().map(|(i, _)| *i).collect::<Vec<_>>(),
            [0, 1, 2, 3]
        );
    }

    /// The textures a draw since `mark` bound to its fragment stage, with their indices.
    fn fragment_textures(platform: &FakePlatform, mark: u64) -> Vec<(ObjId, u64)> {
        platform
            .call_log()
            .since(mark)
            .into_iter()
            .filter(|c| c.sel == FRAGMENT_TEXTURE)
            .map(|c| (c.args[0].as_obj().unwrap(), c.args[1].as_u64().unwrap()))
            .collect()
    }

    /// How many calls of `sel` since `mark`.
    fn count_since(platform: &FakePlatform, mark: u64, sel: &str) -> usize {
        (platform.call_log().sels_since(mark).iter())
            .filter(|s| **s == sel)
            .count()
    }

    /// The texture over the scanout's pixels in its import, which a pass samples (the module
    /// doc, "The import"), as `draw` keeps it.
    fn scanout_read(draw: &ScanoutDraw<FakePlatform>) -> ObjId {
        let (_, texture) = draw
            .scanout_read()
            .expect("a texture over the scanout's pixels");
        texture.id()
    }

    /// A colour with no matrix draws the scanout through its table (the module doc). The first
    /// draw makes the table, 256 × 1 of the drawable's format, and draws it by the colour's
    /// function with the colour's buffers (0 to 3) from the ramp of its format; then it draws the
    /// scanout through the table by the table's function: the table at texture 1, and no colour
    /// buffer. Each draw draws the table again until a command buffer that drew it has completed,
    /// then the pass alone runs; a new colour makes a new table, and a colour with a matrix takes
    /// the colour's pass
    #[test]
    fn a_color_with_no_matrix_draws_the_scanout_through_its_table() {
        let (platform, draw, presented, drawable) = rig();
        let log = platform.call_log();
        let indices = |mark| {
            (fragment_buffers(&platform, mark).iter())
                .map(|(i, _)| *i)
                .collect::<Vec<_>>()
        };
        let post: Table = Arc::from(vec![[0.0, 0.0, 0.0, 0.0], [0.5, 0.25, 1.0, 0.0]]);
        set_color(&presented, 1, [None, None, None, Some(Arc::clone(&post))]);

        let mark = log.mark();
        let (first, _) = draw.encode(&drawable, WHOLE, None, None).unwrap();
        assert_eq!(
            count_since(&platform, mark, DRAW),
            2,
            "the table, then the pass"
        );
        assert_eq!(
            count_since(&platform, mark, NEW_TEXTURE),
            2,
            "table and ramp"
        );
        let table = (draw.color_table.lock().as_ref())
            .and_then(|t| t.made.as_ref())
            .map(|(texture, _)| texture.clone_ref())
            .unwrap();
        assert_eq!(
            (table.width(), table.height(), table.pixel_format()),
            (256, 1, 80)
        );
        let read = scanout_read(&draw);
        let ramp = draw.ramps.lock()[0].1.id();
        assert_eq!(indices(mark), [0, 1, 2, 3]);
        assert_eq!(
            fragment_textures(&platform, mark),
            [(ramp, 0), (table.id(), 1), (read, 0)]
        );

        // Not completed yet: the next draw draws the table again, into the same texture.
        let mark = log.mark();
        let _ = draw.encode(&drawable, WHOLE, None, None).unwrap();
        assert_eq!(count_since(&platform, mark, DRAW), 2);
        assert_eq!(count_since(&platform, mark, NEW_TEXTURE), 0);

        // Once a buffer that drew it has completed, the pass alone.
        platform.world().set_auto_complete(Some(CompleteOn::Caller));
        first.commit().unwrap();
        let mark = log.mark();
        let _ = draw.encode(&drawable, WHOLE, None, None).unwrap();
        assert_eq!(count_since(&platform, mark, DRAW), 1);
        for made in [NEW_BUFFER, NEW_TEXTURE, NEW_PIPELINE] {
            assert_eq!(count_since(&platform, mark, made), 0, "{made}");
        }
        assert!(indices(mark).is_empty());
        assert_eq!(
            fragment_textures(&platform, mark),
            [(table.id(), 1), (read, 0)]
        );

        // A new colour: a new table, from the ramp kept.
        let plane: Table = Arc::from(vec![[1.0, 1.0, 1.0, 0.0], [0.0, 0.0, 0.0, 0.0]]);
        set_color(&presented, 2, [Some(plane), None, None, None]);
        let mark = log.mark();
        let _ = draw.encode(&drawable, WHOLE, None, None).unwrap();
        assert_eq!(count_since(&platform, mark, DRAW), 2);
        assert_eq!(count_since(&platform, mark, NEW_TEXTURE), 1);

        // A matrix: the colour's pass, its buffers bound, no table.
        let rows: Table = Arc::from(vec![
            [0.0, 1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
        ]);
        set_color(&presented, 3, [None, None, Some(rows), Some(post)]);
        let mark = log.mark();
        let _ = draw.encode(&drawable, WHOLE, None, None).unwrap();
        assert_eq!(count_since(&platform, mark, DRAW), 1);
        assert_eq!(count_since(&platform, mark, NEW_TEXTURE), 0);
        assert_eq!(indices(mark), [0, 1, 2, 3]);
        assert_eq!(fragment_textures(&platform, mark), [(read, 0)]);
    }

    /// Where the platform refuses the ramp's values, the ramp is not kept: that frame takes the
    /// colour's pass, and the next draw makes a ramp and writes it, and draws the frame through
    /// its table. Every table was drawn from a ramp that held nothing before
    #[test]
    fn a_ramp_whose_values_are_refused_is_made_again() {
        use reims_vgpu_vulkan::core::testkit::Step;
        let (platform, draw, presented, drawable) = rig();
        let log = platform.call_log();
        let post: Table = Arc::from(vec![[0.0, 0.0, 0.0, 0.0], [0.5, 0.25, 1.0, 0.0]]);
        set_color(&presented, 1, [None, None, None, Some(post)]);

        platform.script().push(REPLACE, Step::Nil);
        let mark = log.mark();
        let _ = draw.encode(&drawable, WHOLE, None, None).expect("a draw");
        assert_eq!(count_since(&platform, mark, REPLACE), 1);
        assert_eq!(count_since(&platform, mark, DRAW), 1, "the pass alone");
        let read = scanout_read(&draw);
        assert_eq!(fragment_textures(&platform, mark), [(read, 0)]);
        assert!(draw.ramps.lock().is_empty(), "no ramp kept");

        let mark = log.mark();
        let _ = draw.encode(&drawable, WHOLE, None, None).expect("a draw");
        assert_eq!(count_since(&platform, mark, REPLACE), 1, "written now");
        assert_eq!(count_since(&platform, mark, DRAW), 2, "the table's too");
        let ramp = draw.ramps.lock()[0].1.id();
        let textures = fragment_textures(&platform, mark);
        assert_eq!(textures.first(), Some(&(ramp, 0)));
        assert_eq!(textures.last(), Some(&(read, 0)));
        assert_eq!(textures.len(), 3, "the frame through the table");
    }

    /// Two recording attempts straddle cache replacement with identical logical colour
    /// and formats. A refusal from the old table cannot poison the new table or its marker.
    #[test]
    fn a_late_color_table_refusal_cannot_poison_a_replacement_with_the_same_key() {
        let (_platform, draw, _presented, texture) = rig();
        let key = (17, 80, 80);
        let old = Arc::new(AtomicBool::new(false));
        let new = Arc::new(AtomicBool::new(false));
        let install = |which: &Arc<AtomicBool>| {
            *draw.color_table.lock() = Some(ColorTable {
                made_for: key,
                made: Some((texture.clone_ref(), Arc::clone(which))),
            });
        };
        install(&old);
        // The old encoder kept its Arc when the table lock was released; a new
        // table (same logical key) is now present under exactly the same lock.
        install(&new);
        draw.table_refused(key, &old);
        draw.table_refused((18, 80, 80), &new);
        assert!(
            draw.color_table
                .lock()
                .as_ref()
                .is_some_and(|t| t.made.as_ref().is_some_and(|(_, v)| Arc::ptr_eq(v, &new)))
        );
        draw.table_refused(key, &new);
        assert!(
            draw.color_table
                .lock()
                .as_ref()
                .is_some_and(|t| t.made.is_none())
        );
        // An old success is allowed to publish to its own token only.
        old.store(true, Ordering::Release);
        assert!(!new.load(Ordering::Acquire));
    }

    /// Where the platform refuses the draw of the colour's table at encode (the fake's nil for
    /// its draw), the table holds nothing drawn: that frame takes the colour's pass, its buffers
    /// bound and no table sampled, and the refusal is kept for the colour, counted once
    /// (`display-table-refused`). Once the command buffer has completed, each draw of that colour
    /// still takes the pass, with no table drawn and nothing more counted; a new colour draws a
    /// new table, and the frame through it
    #[test]
    fn a_table_whose_draw_is_refused_takes_the_pass_until_the_colour_changes() {
        use reims_vgpu_vulkan::core::testkit::Step;
        let (platform, draw, presented, drawable) = rig();
        let log = platform.call_log();
        let refused = || crate::platform::counted("display-table-refused");
        let indices = |mark| {
            (fragment_buffers(&platform, mark).iter())
                .map(|(i, _)| *i)
                .collect::<Vec<_>>()
        };
        let before = refused();
        let post: Table = Arc::from(vec![[0.0, 0.0, 0.0, 0.0], [0.5, 0.25, 1.0, 0.0]]);
        set_color(&presented, 1, [None, None, None, Some(post)]);

        // The table's draw, the first, refused: the frame by the colour's pass.
        platform.script().push(DRAW, Step::Nil);
        let mark = log.mark();
        let (first, _) = draw.encode(&drawable, WHOLE, None, None).expect("a draw");
        assert_eq!(
            count_since(&platform, mark, DRAW),
            2,
            "the table's, then the frame's"
        );
        let read = scanout_read(&draw);
        let ramp = draw.ramps.lock()[0].1.id();
        assert_eq!(
            fragment_textures(&platform, mark),
            [(ramp, 0), (read, 0)],
            "no frame through a table whose draw was refused"
        );
        assert_eq!(indices(mark), [0, 1, 2, 3, 0, 1, 2, 3]);
        assert_eq!(refused(), before + 1);

        // Its command buffer completed: the pass alone, with no table drawn.
        platform.world().set_auto_complete(Some(CompleteOn::Caller));
        first.commit().unwrap();
        for _ in 0..2 {
            let mark = log.mark();
            let _ = draw.encode(&drawable, WHOLE, None, None).expect("a draw");
            assert_eq!(count_since(&platform, mark, DRAW), 1, "the pass alone");
            assert_eq!(count_since(&platform, mark, NEW_TEXTURE), 0);
            assert_eq!(fragment_textures(&platform, mark), [(read, 0)]);
            assert_eq!(indices(mark), [0, 1, 2, 3]);
        }
        assert_eq!(refused(), before + 1, "counted once for the colour");

        // A new colour: a new table, and the frame through it.
        let plane: Table = Arc::from(vec![[1.0, 1.0, 1.0, 0.0], [0.0, 0.0, 0.0, 0.0]]);
        set_color(&presented, 2, [Some(plane), None, None, None]);
        let mark = log.mark();
        let _ = draw.encode(&drawable, WHOLE, None, None).expect("a draw");
        assert_eq!(count_since(&platform, mark, DRAW), 2);
        assert_eq!(count_since(&platform, mark, NEW_TEXTURE), 1);
        let textures = fragment_textures(&platform, mark);
        assert_eq!(
            textures.iter().map(|(_, i)| *i).collect::<Vec<_>>(),
            [0, 1, 0],
            "the frame through the new table"
        );
        assert_eq!(refused(), before + 1);
    }

    /// A frame of the window in which the platform refuses a pass or a command with no death (the
    /// fake's nil: the pass that samples the scanout and its draw, the draw of the colour's pass,
    /// the cursor's draw, the cursor's pass; for a smaller scanout, sampled over its place, the
    /// pass that samples it, its draw, and the draw of the colour's pass over it) is not presented:
    /// the draw answers nothing and commits nothing, so the window keeps its last complete frame,
    /// and each such frame is counted (`display-frame-refused`). The next frame, refused nothing,
    /// is drawn and judged afresh
    #[test]
    fn a_frame_the_platform_refuses_part_of_is_not_presented() {
        use reims_vgpu_vulkan::core::testkit::Step;
        const BEGIN: &str = "renderCommandEncoderWithDescriptor:";
        let (platform, draw, presented, drawable) = rig();
        draw.without_tables();
        let log = platform.call_log();
        let cursor = drawn_cursor();
        let refused = || crate::platform::counted("display-frame-refused");
        let post: Table = Arc::from(vec![[0.0, 0.0, 0.0, 0.0], [0.5, 0.25, 1.0, 0.0]]);
        let smaller = Scanout {
            width: 32,
            height: 16,
            ..SCANOUT
        };
        // What is refused, after how many of its calls ran, whether the display's colour is on,
        // and the scanout. The frame's own draw is the colour's pass where the colour is on, else
        // the pass that samples the scanout: the first pass and draw are the frame's own, the
        // second the cursor's.
        let cases = [
            (DRAW, 0, false, SCANOUT),
            (BEGIN, 0, false, SCANOUT),
            (DRAW, 0, true, SCANOUT),
            (DRAW, 1, false, SCANOUT),
            (BEGIN, 1, false, SCANOUT),
            (BEGIN, 0, false, smaller),
            (DRAW, 0, false, smaller),
            (DRAW, 0, true, smaller),
        ];
        for (changes, (at, skip, colored, scanout)) in (1..).zip(cases) {
            *draw.shown.scanout.lock() = Some(scanout);
            let stages = match colored {
                true => [None, None, None, Some(Arc::clone(&post))],
                false => [None, None, None, None],
            };
            set_color(&presented, changes, stages);
            let before = refused();
            platform.script().after(at, skip, Step::Nil);
            let mark = log.mark();
            assert!(
                draw.encode(&drawable, WHOLE, Some(&cursor), None).is_none(),
                "{at} {skip} {colored} {scanout:?}: a frame refused in part was presented"
            );
            let sels = log.sels_since(mark);
            assert!(sels.contains(&at), "{at} {scanout:?}: {sels:?}");
            assert!(!sels.contains(&"commit"), "{at} {scanout:?}: {sels:?}");
            assert_eq!(refused(), before + 1, "{at} {skip} {colored} {scanout:?}");

            let mark = log.mark();
            let (command_buffer, presents) =
                (draw.encode(&drawable, WHOLE, Some(&cursor), None)).expect("the next frame");
            presents.after(&command_buffer);
            command_buffer.commit().unwrap();
            assert!(log.sels_since(mark).contains(&"commit"));
            assert_eq!(
                refused(),
                before + 1,
                "{at} {skip} {colored} {scanout:?}: the next frame"
            );
        }
    }

    /// A presented surface takes the colour's table where its format is 8-bit or 10-bit unorm
    /// and it is drawn at its own size: the table, of 256 or 1024 entries, is drawn from a ramp
    /// of the surface's format (made once for each format, its width the table's, pixel k value
    /// k in every channel) by the surface's colour function, then the surface through the table
    /// at texture 1, sampled through the display's view of it, made at the first draw alone. A
    /// surface drawn at another size takes the pass. An 8-bit sRGB surface at its own size takes
    /// its unorm twin's table, its ramp the twin's, as the display's view reads it in the twin's
    /// format (the module doc, "The display's view")
    #[test]
    fn a_surface_takes_the_table_at_its_own_size_in_unorm() {
        let (platform, draw, presented, drawable) = rig();
        let log = platform.call_log();
        let region = PixelRect {
            x: 0,
            y: 0,
            width: 64,
            height: 32,
        };
        let post: Table = Arc::from(vec![[0.0, 0.0, 0.0, 0.0], [0.5, 0.25, 1.0, 0.0]]);
        set_color(&presented, 1, [None, None, None, Some(post)]);
        let show = |surface: &<FakePlatform as Platform>::Texture| {
            let view = Arc::<ShownView<FakePlatform>>::default();
            *presented.texture.lock() = Some(ShownTexture {
                texture: surface.clone_ref(),
                view: Arc::clone(&view),
                hold: Arc::new(DisplayHold {
                    span: None,
                    answers: Mutex::default(),
                    queued: false,
                    stamps: Default::default(),
                    handed: Default::default(),
                    unfinished: AtomicBool::new(false),
                }),
            });
            view
        };
        for (format, values) in [(80, 256), (70, 256), (94, 1024), (90, 1024)] {
            let surface = texture(&draw, format);
            let view = show(&surface);
            let mark = log.mark();
            let _ = draw.encode(&drawable, region, None, None).unwrap();
            assert_eq!(count_since(&platform, mark, DRAW), 2, "{format}");
            assert_eq!(count_since(&platform, mark, NEW_VIEW), 1, "{format}");
            let viewed = view.made().expect("the display's view").clone_ref();
            assert_eq!(viewed.pixel_format(), format);
            assert_eq!(
                count_since(&platform, mark, NEW_TEXTURE),
                2,
                "{format}: ramp, table"
            );
            assert_eq!(count_since(&platform, mark, REPLACE), 1, "{format}");
            let ramp = (draw.ramps.lock().iter())
                .find(|(f, _)| *f == format)
                .map(|(_, r)| r.clone_ref())
                .unwrap();
            let table = (draw.color_table.lock().as_ref())
                .and_then(|t| t.made.as_ref())
                .map(|(texture, _)| texture.clone_ref())
                .unwrap();
            assert_eq!(
                (ramp.width(), ramp.height(), ramp.pixel_format()),
                (values, 1, format)
            );
            assert_eq!(
                (table.width(), table.height(), table.pixel_format()),
                (values, 1, 80)
            );
            assert_eq!(
                fragment_textures(&platform, mark),
                [(ramp.id(), 0), (table.id(), 1), (viewed.id(), 0)],
                "{format}"
            );
            // Again: the ramp and the view are kept.
            let mark = log.mark();
            let _ = draw.encode(&drawable, region, None, None).unwrap();
            assert_eq!(count_since(&platform, mark, NEW_TEXTURE), 0, "{format}");
            assert_eq!(count_since(&platform, mark, NEW_VIEW), 0, "{format}");
            assert_eq!(
                fragment_textures(&platform, mark),
                [(ramp.id(), 0), (table.id(), 1), (viewed.id(), 0)],
                "{format}"
            );
        }
        let (_, pixel) = table_values(94).unwrap();
        assert_eq!(
            pixel(5),
            (5u32 | (5 << 10) | (5 << 20) | (3 << 30)).to_le_bytes()
        );
        let (_, pixel) = table_values(80).unwrap();
        assert_eq!(pixel(7), [7, 7, 7, 0xff]);

        // At another size: the pass.
        let surface = texture(&draw, 80);
        let quarter = PixelRect {
            x: 0,
            y: 0,
            width: 32,
            height: 16,
        };
        let view = show(&surface);
        let mark = log.mark();
        let _ = draw.encode(&drawable, quarter, None, None).unwrap();
        assert_eq!(count_since(&platform, mark, DRAW), 1);
        let viewed = view.made().expect("the display's view");
        assert_eq!(fragment_textures(&platform, mark), [(viewed.id(), 0)]);

        // In 8-bit sRGB at its own size: the twin's table, from the twin's ramp, kept.
        for (format, twin) in [(81, 80), (71, 70)] {
            let srgb = texture(&draw, format);
            let view = show(&srgb);
            let mark = log.mark();
            let _ = draw.encode(&drawable, region, None, None).unwrap();
            let viewed = view.made().expect("the display's view").clone_ref();
            assert_eq!(viewed.pixel_format(), twin, "{format}");
            assert_eq!(count_since(&platform, mark, DRAW), 2, "{format}");
            assert_eq!(
                count_since(&platform, mark, NEW_TEXTURE),
                1,
                "{format}: the table"
            );
            let ramp = (draw.ramps.lock().iter())
                .find(|(f, _)| *f == twin)
                .map(|(_, r)| r.clone_ref())
                .unwrap();
            let table = (draw.color_table.lock().as_ref())
                .and_then(|t| t.made.as_ref())
                .map(|(texture, _)| texture.clone_ref())
                .unwrap();
            assert_eq!(
                fragment_textures(&platform, mark),
                [(ramp.id(), 0), (table.id(), 1), (viewed.id(), 0)],
                "{format}"
            );
        }
    }

    /// A presented surface a pass draws, one the guest placed at its index 7, is sampled through
    /// the display's view of it, a texture at an index of the platform's own, made at the pass's
    /// first draw and kept: once the guest has let go of the surface and placed a new texture at
    /// 7, the next draw makes no view and binds the same one, neither texture at 7
    #[test]
    fn a_pass_samples_a_presented_surface_through_a_view_at_an_index_of_its_own() {
        let (platform, draw, presented, drawable) = rig();
        let log = platform.call_log();
        let placed = || {
            let descriptor = draw.platform.texture_descriptor(&TextureDesc {
                pixel_format: 70,
                width: 64,
                height: 32,
                resource_index: Some((7, true)),
                ..TextureDesc::default()
            });
            draw.device.new_texture(&descriptor).unwrap()
        };
        let surface = placed();
        assert_eq!(surface.resource_index(), 7);
        let view = Arc::<ShownView<FakePlatform>>::default();
        *presented.texture.lock() = Some(ShownTexture {
            texture: surface.clone_ref(),
            view: Arc::clone(&view),
            hold: Arc::new(DisplayHold {
                span: None,
                answers: Mutex::default(),
                queued: false,
                stamps: Default::default(),
                handed: Default::default(),
                unfinished: AtomicBool::new(false),
            }),
        });
        let mark = log.mark();
        let _ = draw.encode(&drawable, WHOLE, None, None).expect("a draw");
        assert_eq!(count_since(&platform, mark, NEW_VIEW), 1);
        let viewed = view.made().expect("the display's view").clone_ref();
        assert_ne!(viewed.resource_index(), 7);
        assert_eq!(viewed.pixel_format(), 70);
        assert_eq!(fragment_textures(&platform, mark), [(viewed.id(), 0)]);

        // The guest lets go of the surface, which the display still shows, and places a new
        // texture at its index.
        drop(surface);
        let next = placed();
        assert_eq!(next.resource_index(), 7);
        let mark = log.mark();
        let _ = draw.encode(&drawable, WHOLE, None, None).expect("a draw");
        assert_eq!(count_since(&platform, mark, NEW_VIEW), 0);
        assert_eq!(fragment_textures(&platform, mark), [(viewed.id(), 0)]);
    }

    /// Where the platform refuses the display's view of a presented surface a pass would sample,
    /// the draw answers nothing, the refusal counted: nothing is encoded or committed, and the
    /// scanout is not drawn in its place. The next draw makes the view and draws through it
    #[test]
    fn a_refused_view_of_a_presented_surface_draws_nothing_and_is_counted() {
        use reims_vgpu_vulkan::core::testkit::Step;
        let (platform, draw, presented, drawable) = rig();
        let log = platform.call_log();
        let surface = texture(&draw, 70);
        let view = Arc::<ShownView<FakePlatform>>::default();
        *presented.texture.lock() = Some(ShownTexture {
            texture: surface.clone_ref(),
            view: Arc::clone(&view),
            hold: Arc::new(DisplayHold {
                span: None,
                answers: Mutex::default(),
                queued: false,
                stamps: Default::default(),
                handed: Default::default(),
                unfinished: AtomicBool::new(false),
            }),
        });
        let refused = || crate::platform::counted(VIEW_REFUSED_CODE);
        let before = refused();
        platform.script().push(NEW_VIEW, Step::Nil);
        let mark = log.mark();
        assert!(draw.encode(&drawable, WHOLE, None, None).is_none());
        assert!(draw.shows_something(), "refused, not empty");
        assert_eq!(refused(), before + 1);
        assert!(view.made().is_none());
        let sels = log.sels_since(mark);
        assert_eq!(sels, [NEW_VIEW], "{sels:?}");

        let mark = log.mark();
        let (command_buffer, presents) = draw.encode(&drawable, WHOLE, None, None).expect("a draw");
        presents.after(&command_buffer);
        command_buffer.commit().unwrap();
        assert_eq!(refused(), before + 1);
        let viewed = view.made().expect("the display's view");
        assert_eq!(fragment_textures(&platform, mark), [(viewed.id(), 0)]);
        assert!(log.sels_since(mark).contains(&"commit"));
    }

    /// A texture of `format`, `width` x `height`, on the draw's device.
    fn texture_sized(
        draw: &ScanoutDraw<FakePlatform>,
        format: u64,
        (width, height): (u64, u64),
    ) -> <FakePlatform as Platform>::Texture {
        let descriptor = draw.platform.texture_descriptor(&TextureDesc {
            pixel_format: format,
            width,
            height,
            ..TextureDesc::default()
        });
        draw.device.new_texture(&descriptor).unwrap()
    }

    /// On Linux, a frame whose presented surface lies on an exported plane the compositor takes
    /// is shown on the window's plane: the plane imports and shows it, and the window's draw
    /// commits no command buffer of its own; a frame the window draws the guest's cursor over
    /// takes the window's own pass, and the plane is detached first; a frame the swapchain has
    /// not yet presented one of its size takes the pass, the plane not yet asked (`direct`)
    #[cfg(target_os = "linux")]
    #[test]
    fn on_linux_a_frame_the_plane_takes_commits_nothing_of_the_window_s_own() {
        use reims_vgpu_window::direct::stand_in::{Request, StandIn};
        use reims_vgpu_window::direct::{Feedback, PlaneLayout, Tranche, XRGB8888};

        use super::super::direct::{DirectRoute, Reason, Took};
        use crate::platform::fake_exported_plane;

        let (platform, draw, presented, _drawable) = rig();
        let surface = texture(&draw, BGRA8_UNORM);
        let layout = PlaneLayout::single(XRGB8888, 7, (64, 32), (0, 256));
        let _life = fake_exported_plane(&surface, 1, layout);
        let _hold = show_held(&presented, &surface, true);
        // Two refreshes: a refresh's length is known.
        presented
            .answers
            .refreshed(std::time::Duration::from_nanos(16_666_667));
        presented
            .answers
            .refreshed(std::time::Duration::from_nanos(16_666_667));
        let gpu = (226, 128);
        let stand_in = StandIn::new(Feedback {
            main_device: gpu,
            tranches: vec![Tranche {
                device: gpu,
                formats: vec![(XRGB8888, 7)],
                scanout: false,
            }],
            serial: 1,
        });
        let mut route = DirectRoute::new(stand_in.plane());
        let here = move |node: (u32, u32)| Some(node == gpu);
        /// A 64 × 32 frame over the whole drawable, with the cursor drawn over it where `cursor`.
        fn plane_frame(
            here: &dyn Fn((u32, u32)) -> Option<bool>,
            cursor: bool,
            own_pass: bool,
        ) -> PlaneFrame<'_> {
            PlaneFrame {
                drawable: (64, 32),
                scale: 1.0,
                region: WHOLE,
                cursor,
                overlay: false,
                own_pass,
                here,
                showed: std::cell::Cell::default(),
            }
        }
        assert_eq!(
            draw.on_plane(&mut route, &plane_frame(&here, false, true)),
            Took::Today(Some(Reason::Size)),
            "no buffer of the window's size under the plane yet"
        );
        assert!(stand_in.requests().is_empty());
        assert_eq!(
            draw.on_plane(&mut route, &plane_frame(&here, false, false)),
            Took::Plane
        );
        assert!(
            platform.world().committed().is_empty(),
            "nothing of the window's own"
        );
        assert!(
            matches!(
                stand_in.requests()[..],
                [Request::Import(_, _), Request::Show { .. }]
            ),
            "{:?}",
            stand_in.requests()
        );
        assert_eq!(
            draw.on_plane(&mut route, &plane_frame(&here, true, false)),
            Took::Today(Some(Reason::Cursor))
        );
        assert_eq!(stand_in.requests().last(), Some(&Request::Detach));
    }

    /// On Linux, a frame whose presented surface the platform did not make on exported memory,
    /// as every surface on the Vulkan platform today: the route makes no call of the plane at all,
    /// not even its readiness or feedback, the frame takes today's path with no reason, and no
    /// count of the route's moves; the route's look asks no wake and no frame, so the window's
    /// render thread waits as it did before looks
    #[cfg(target_os = "linux")]
    #[test]
    fn on_linux_a_frame_of_a_surface_not_exported_makes_no_plane_call_and_counts_nothing() {
        use reims_vgpu_window::direct::stand_in::StandIn;
        use reims_vgpu_window::direct::{Feedback, Tranche, XRGB8888};

        use super::super::direct::{DirectRoute, Took};

        let counts = || {
            (reims_vgpu_vulkan::answer::counts().into_iter())
                .filter(|(code, _)| code.starts_with("window-direct"))
                .collect::<Vec<_>>()
        };
        let (_platform, draw, presented, _drawable) = rig();
        let surface = texture(&draw, BGRA8_UNORM);
        let _hold = show_held(&presented, &surface, true);
        presented
            .answers
            .refreshed(std::time::Duration::from_nanos(16_666_667));
        presented
            .answers
            .refreshed(std::time::Duration::from_nanos(16_666_667));
        let gpu = (226, 128);
        let stand_in = StandIn::new(Feedback {
            main_device: gpu,
            tranches: vec![Tranche {
                device: gpu,
                formats: vec![(XRGB8888, 7)],
                scanout: false,
            }],
            serial: 1,
        });
        let mut route = DirectRoute::new(stand_in.plane());
        let here = move |node: (u32, u32)| Some(node == gpu);
        let before = counts();
        for _ in 0..3 {
            let frame = PlaneFrame {
                drawable: (64, 32),
                scale: 1.0,
                region: WHOLE,
                cursor: false,
                overlay: false,
                own_pass: false,
                here: &here,
                showed: std::cell::Cell::default(),
            };
            assert_eq!(draw.on_plane(&mut route, &frame), Took::Today(None));
        }
        assert_eq!(
            draw.look(&mut route),
            reims_vgpu_window::Look::default(),
            "no look deadline, no frame asked: the render thread waits as before"
        );
        assert_eq!(stand_in.state().calls, 0, "no call of the plane");
        assert!(stand_in.requests().is_empty());
        assert_eq!(counts(), before, "nothing counted");
    }

    /// On Linux, a window whose route holds nothing on the plane, as every window's that shows no
    /// exported surface: its look and its own present read no clock and make no call of the
    /// plane, so each drawn frame costs what it did before the route
    #[cfg(target_os = "linux")]
    #[test]
    fn on_linux_a_route_that_holds_nothing_reads_no_clock_at_a_look_or_an_own_present() {
        use reims_vgpu_vulkan::core::platform::os::clock::MonoTime;
        use reims_vgpu_window::direct::stand_in::StandIn;
        use reims_vgpu_window::direct::{Feedback, Tranche, XRGB8888};

        use super::super::direct::DirectRoute;

        let reads = Arc::new(AtomicU64::new(0));
        let clock = {
            let reads = Arc::clone(&reads);
            move || {
                reads.fetch_add(1, Ordering::SeqCst);
                MonoTime::default()
            }
        };
        let platform = Arc::new(FakePlatform::new());
        let region = Arc::new(Region::new(reims_vgpu_graphics::REGION_SIZE as usize).unwrap());
        let shown = Arc::new(Shown::default());
        *shown.scanout.lock() = Some(SCANOUT);
        let presented = Arc::new(Presented::<FakePlatform>::new(Box::new(clock), 0));
        let draw = ScanoutDraw::new(Arc::clone(&platform), &region, &shown, &presented).unwrap();
        presented
            .answers
            .refreshed(std::time::Duration::from_nanos(16_666_667));
        presented
            .answers
            .refreshed(std::time::Duration::from_nanos(16_666_667));
        let gpu = (226, 128);
        let stand_in = StandIn::new(Feedback {
            main_device: gpu,
            tranches: vec![Tranche {
                device: gpu,
                formats: vec![(XRGB8888, 7)],
                scanout: false,
            }],
            serial: 1,
        });
        let mut route = DirectRoute::new(stand_in.plane());
        let before = reads.load(Ordering::SeqCst);
        assert_eq!(draw.look(&mut route), reims_vgpu_window::Look::default());
        draw.presented_own(&mut route);
        assert_eq!(reads.load(Ordering::SeqCst), before, "no clock read");
        assert_eq!(stand_in.state().calls, 0, "no call of the plane");
    }

    /// On Linux, a frame whose drawable is under a point at the window's scale takes today's
    /// path for its size: the plane's viewport takes no destination of zero points (viewporter's
    /// `bad_value`), and the plane is not asked
    #[cfg(target_os = "linux")]
    #[test]
    fn on_linux_a_frame_of_no_points_takes_today_s_path_for_its_size() {
        use reims_vgpu_window::direct::stand_in::StandIn;
        use reims_vgpu_window::direct::{Feedback, PlaneLayout, Tranche, XRGB8888};

        use super::super::direct::{DirectRoute, Reason, Took};
        use crate::platform::fake_exported_plane;

        let (_platform, draw, presented, _drawable) = rig();
        let surface = texture(&draw, BGRA8_UNORM);
        let _life = fake_exported_plane(
            &surface,
            2,
            PlaneLayout::single(XRGB8888, 7, (64, 32), (0, 256)),
        );
        let _hold = show_held(&presented, &surface, true);
        presented
            .answers
            .refreshed(std::time::Duration::from_nanos(16_666_667));
        presented
            .answers
            .refreshed(std::time::Duration::from_nanos(16_666_667));
        let gpu = (226, 128);
        let stand_in = StandIn::new(Feedback {
            main_device: gpu,
            tranches: vec![Tranche {
                device: gpu,
                formats: vec![(XRGB8888, 7)],
                scanout: false,
            }],
            serial: 1,
        });
        let mut route = DirectRoute::new(stand_in.plane());
        let here = move |node: (u32, u32)| Some(node == gpu);
        let frame = PlaneFrame {
            drawable: (64, 32),
            scale: 200.0,
            region: WHOLE,
            cursor: false,
            overlay: false,
            own_pass: false,
            here: &here,
            showed: std::cell::Cell::default(),
        };
        assert_eq!(
            draw.on_plane(&mut route, &frame),
            Took::Today(Some(Reason::Size))
        );
        assert!(stand_in.requests().is_empty(), "{:?}", stand_in.requests());
    }

    /// The calls since `mark` whose selector starts with `prefix`.
    fn starting(platform: &FakePlatform, mark: u64, prefix: &str) -> usize {
        (platform.call_log().sels_since(mark).iter())
            .filter(|s| s.starts_with(prefix))
            .count()
    }

    /// The viewports set since `mark`.
    fn viewports(platform: &FakePlatform, mark: u64) -> Vec<Arg> {
        (platform.call_log().since(mark).into_iter())
            .filter(|c| c.sel == "setViewport:")
            .map(|c| c.args[0].clone())
            .collect()
    }

    /// A viewport over `place`.
    fn viewport_over(place: PixelRect) -> Arg {
        Arg::val(&MtlViewport {
            origin_x: place.x as f64,
            origin_y: place.y as f64,
            width: place.width as f64,
            height: place.height as f64,
            znear: 0.0,
            zfar: 1.0,
        })
    }

    /// At its own size, the size of its place (the window's pixels at the display's first mode),
    /// every frame is drawn into the drawable by one pass of the present shaders, as a frame of
    /// another size is, and the drawable takes no copy: no draw makes a blit encoder. The scanout
    /// is sampled through a texture over its pixels in its pages' import, made at its first draw;
    /// a presented surface through the display's view of it, in the surface's own format but
    /// for an 8-bit sRGB one, viewed in its unorm twin's (`BGRA8Unorm_sRGB` 81 as 80,
    /// `RGBA8Unorm_sRGB` 71 as 70), so that its bytes are read undecoded, as the scanout's are
    #[test]
    fn at_its_own_size_a_frame_is_drawn_by_a_pass_and_the_drawable_takes_no_copy() {
        let (platform, draw, presented, drawable) = rig();
        let log = platform.call_log();
        let mark = log.mark();
        let _ = draw
            .encode(&drawable, WHOLE, None, None)
            .expect("the scanout");
        assert_eq!(count_since(&platform, mark, BLIT), 0);
        assert_eq!(starting(&platform, mark, RENDER_ENCODER), 1);
        assert_eq!(count_since(&platform, mark, DRAW), 1);
        assert_eq!(count_since(&platform, mark, NEW_OVER_BUFFER), 1);
        assert_eq!(
            fragment_textures(&platform, mark),
            [(scanout_read(&draw), 0)]
        );
        assert_eq!(viewports(&platform, mark), [viewport_over(WHOLE)]);

        let formats = [(80, 80), (81, 80), (70, 70), (71, 70), (94, 94), (90, 90)];
        for (format, viewed_as) in formats {
            let surface = texture(&draw, format);
            let view = Arc::<ShownView<FakePlatform>>::default();
            *presented.texture.lock() = Some(ShownTexture {
                texture: surface.clone_ref(),
                view: Arc::clone(&view),
                hold: Arc::new(DisplayHold {
                    span: None,
                    answers: Mutex::default(),
                    queued: false,
                    stamps: Default::default(),
                    handed: Default::default(),
                    unfinished: AtomicBool::new(false),
                }),
            });
            let mark = log.mark();
            let _ = draw
                .encode(&drawable, WHOLE, None, None)
                .expect("a surface");
            assert_eq!(count_since(&platform, mark, BLIT), 0, "{format}");
            assert_eq!(starting(&platform, mark, RENDER_ENCODER), 1, "{format}");
            assert_eq!(count_since(&platform, mark, DRAW), 1, "{format}");
            let made: Vec<_> = (log.since(mark).into_iter())
                .filter(|c| c.sel == NEW_VIEW)
                .map(|c| (c.obj, c.args[0].clone()))
                .collect();
            assert_eq!(made, [(surface.id(), Arg::U64(viewed_as))], "{format}");
            let viewed = view.made().expect("the display's view");
            assert_eq!(viewed.pixel_format(), viewed_as, "{format}");
            assert_eq!(
                fragment_textures(&platform, mark),
                [(viewed.id(), 0)],
                "{format}"
            );
            assert_eq!(
                viewports(&platform, mark),
                [viewport_over(WHOLE)],
                "{format}"
            );
        }
    }

    /// A frame of another size than its place, a smaller mode's or the guest's last mode in a
    /// window resized since, is sampled over its whole place by the present shaders, never copied:
    /// a BGRA8 surface through the display's view of it, and the scanout through a texture over its
    /// pixels in its pages' import, in place (from its first row's offset in the import, its
    /// stride a row), made at the first such draw and kept while the scanout keeps its shape
    #[test]
    fn a_frame_of_another_size_than_its_place_is_sampled_over_it() {
        let (platform, draw, presented, drawable) = rig();
        let log = platform.call_log();
        let smaller = Scanout {
            width: 32,
            height: 16,
            stride: 256,
            offset: SCANOUT.offset + 0x100,
        };
        let shrunk = PixelRect {
            x: 16,
            y: 8,
            width: 32,
            height: 16,
        };
        // The smaller scanout, drawn twice; then the first mode's in a window shrunk since.
        for (place, scanout, makes) in [
            (WHOLE, smaller, true),
            (WHOLE, smaller, false),
            (shrunk, SCANOUT, true),
        ] {
            *draw.shown.scanout.lock() = Some(scanout);
            let mark = log.mark();
            let _ = draw.encode(&drawable, place, None, None).expect("a draw");
            let made: Vec<Call> = (log.since(mark).into_iter())
                .filter(|c| c.sel == NEW_OVER_BUFFER)
                .collect();
            let import = draw.import.lock();
            let import = import.as_ref().unwrap();
            let (made_for, over) = import.texture.as_ref().expect("a texture over the scanout");
            assert_eq!(*made_for, scanout);
            assert_eq!(made.len(), usize::from(makes), "{place:?} {scanout:?}");
            if makes {
                assert_eq!(made[0].obj, import.buffer.as_ref().unwrap().id());
                let offset = scanout.offset - import.start;
                assert_eq!(made[0].args[1].as_u64(), Some(offset));
                assert_eq!(made[0].args[2].as_u64(), Some(u64::from(scanout.stride)));
            }
            assert_eq!(count_since(&platform, mark, BLIT), 0);
            assert_eq!(fragment_textures(&platform, mark), [(over.id(), 0)]);
            assert_eq!(viewports(&platform, mark), [viewport_over(place)]);
        }

        let surface = texture_sized(&draw, 80, (32, 16));
        let view = Arc::<ShownView<FakePlatform>>::default();
        *presented.texture.lock() = Some(ShownTexture {
            texture: surface.clone_ref(),
            view: Arc::clone(&view),
            hold: Arc::new(DisplayHold {
                span: None,
                answers: Mutex::default(),
                queued: false,
                stamps: Default::default(),
                handed: Default::default(),
                unfinished: AtomicBool::new(false),
            }),
        });
        let mark = log.mark();
        let _ = draw.encode(&drawable, WHOLE, None, None).expect("a draw");
        assert_eq!(count_since(&platform, mark, BLIT), 0);
        let viewed = view.made().expect("the display's view");
        assert_eq!(fragment_textures(&platform, mark), [(viewed.id(), 0)]);
        assert_eq!(viewports(&platform, mark), [viewport_over(WHOLE)]);
    }

    /// A frame the layout cuts at the drawable's edges, the screen's size in a window that fills it
    /// but for a fraction of a point, is drawn over its whole rectangle, which those edges cut,
    /// never squeezed into the drawable, and with no clear; so it is through a colour, the scanout
    /// and a presented surface alike. A place that is past the drawable's edges with no cut told is
    /// kept inside them, the frame scaled whole into what is left, as a drawable resized since its
    /// layout has it
    #[test]
    fn a_frame_is_cut_only_where_the_layout_says_so() {
        let (platform, draw, presented, _) = rig();
        draw.without_tables();
        let log = platform.call_log();
        let short = platform.texture_descriptor(&TextureDesc {
            pixel_format: 80,
            width: WHOLE.width - 1,
            height: WHOLE.height - 1,
            usage: 0x1 | 0x4,
            ..TextureDesc::default()
        });
        let short = (draw.device.new_texture(&short)).unwrap();
        let inside = PixelRect {
            width: WHOLE.width - 1,
            height: WHOLE.height - 1,
            ..WHOLE
        };
        assert_eq!(
            pass_load::<FakePlatform>(&short, inside),
            LOAD_ACTION_DONT_CARE
        );
        let cut = ImagePlace {
            region: inside,
            cut: (1, 1),
        };
        assert_eq!(cut.image(), WHOLE);
        let invert: Table = Arc::from(vec![[1.0, 1.0, 1.0, 0.0], [0.0, 0.0, 0.0, 0.0]]);
        for surface in [false, true] {
            *presented.texture.lock() = surface.then(|| ShownTexture {
                texture: texture(&draw, 80),
                view: Arc::default(),
                hold: Arc::new(DisplayHold {
                    span: None,
                    answers: Mutex::default(),
                    queued: false,
                    stamps: Default::default(),
                    handed: Default::default(),
                    unfinished: AtomicBool::new(false),
                }),
            });
            for color in [None, Some(Arc::clone(&invert))] {
                set_color(&presented, 1, [None, None, None, color]);
                for (place, over) in [
                    (cut, WHOLE),
                    (inside.into(), inside),
                    (WHOLE.into(), inside),
                ] {
                    let mark = log.mark();
                    let _ = draw.encode(&short, place, None, None).expect("a draw");
                    assert_eq!(
                        viewports(&platform, mark),
                        [viewport_over(over)],
                        "{place:?}, a surface {surface}"
                    );
                }
            }
        }
    }

    /// A frame larger than its place, a mode above the window's size (the backing of a HiDPI
    /// mode the display offers on a screen above 1x), is sampled over its whole place by the
    /// present shaders, never copied, as a smaller one is: the scanout through a texture over its
    /// pixels in its pages' import, and a BGRA8 surface through the display's view of it
    #[test]
    fn a_frame_larger_than_its_place_is_sampled_over_it() {
        let (platform, draw, presented, drawable) = rig();
        let log = platform.call_log();
        // The larger mode a 64 × 32 window is offered (4/3 of its width, rounded down to 16, at
        // its ratio), its rows at the kexts' 256-byte alignment.
        let larger = Scanout {
            width: 80,
            height: 40,
            stride: 512,
            offset: SCANOUT.offset,
        };
        *draw.shown.scanout.lock() = Some(larger);
        let mark = log.mark();
        let _ = draw.encode(&drawable, WHOLE, None, None).expect("a draw");
        let import = draw.import.lock();
        let (made_for, over) =
            (import.as_ref().unwrap().texture.as_ref()).expect("a texture over the scanout");
        assert_eq!(*made_for, larger);
        assert_eq!(count_since(&platform, mark, NEW_OVER_BUFFER), 1);
        assert_eq!(count_since(&platform, mark, BLIT), 0);
        assert_eq!(fragment_textures(&platform, mark), [(over.id(), 0)]);
        assert_eq!(viewports(&platform, mark), [viewport_over(WHOLE)]);
        drop(import);

        let surface = texture_sized(&draw, 80, (80, 40));
        let view = Arc::<ShownView<FakePlatform>>::default();
        *presented.texture.lock() = Some(ShownTexture {
            texture: surface.clone_ref(),
            view: Arc::clone(&view),
            hold: Arc::new(DisplayHold {
                span: None,
                answers: Mutex::default(),
                queued: false,
                stamps: Default::default(),
                handed: Default::default(),
                unfinished: AtomicBool::new(false),
            }),
        });
        let mark = log.mark();
        let _ = draw.encode(&drawable, WHOLE, None, None).expect("a draw");
        assert_eq!(count_since(&platform, mark, BLIT), 0);
        let viewed = view.made().expect("the display's view");
        assert_eq!(fragment_textures(&platform, mark), [(viewed.id(), 0)]);
        assert_eq!(viewports(&platform, mark), [viewport_over(WHOLE)]);
    }

    /// Only a frame drawn at under half its size, across or down, takes the functions that average
    /// it over each pixel, through a colour and through none: one of half its size, one between
    /// that and its own, one of its place's size and one smaller take the functions they took, and
    /// so does one the drawable's edges cut
    #[test]
    fn only_a_frame_under_half_its_size_is_averaged() {
        let (platform, draw, presented, drawable) = rig();
        draw.without_tables();
        let log = platform.call_log();
        let whole = ImagePlace::from(WHOLE);
        let narrow = PixelRect { width: 48, ..WHOLE };
        let low = PixelRect {
            height: 16,
            ..WHOLE
        };
        let cut = ImagePlace {
            region: narrow,
            cut: (16, 0),
        };
        let invert: Table = Arc::from(vec![[1.0, 1.0, 1.0, 0.0], [0.0, 0.0, 0.0, 0.0]]);
        let (plain, average) = (
            [Drawn::Frame, Drawn::Color],
            [Drawn::FrameAverage, Drawn::ColorAverage],
        );
        for (case, (width, height), place, drawn) in [
            ("its size", (64, 32), whole, plain),
            ("smaller", (32, 16), whole, plain),
            ("cut", (64, 32), cut, plain),
            ("wider", (64, 32), narrow.into(), plain),
            ("half across and down", (128, 64), whole, plain),
            ("under half across", (130, 64), whole, average),
            ("under half down", (128, 66), whole, average),
            ("a row past half down", (64, 33), low.into(), average),
            ("across alone", (130, 16), whole, average),
        ] {
            *draw.shown.scanout.lock() = Some(Scanout {
                width,
                height,
                stride: 1024,
                ..SCANOUT
            });
            for (color, drawn) in [None, Some(Arc::clone(&invert))].into_iter().zip(drawn) {
                set_color(&presented, 1, [None, None, None, color]);
                draw.converter().unwrap().pipelines.lock().clear();
                let mark = log.mark();
                let _ = draw.encode(&drawable, place, None, None).expect("a draw");
                let made: Vec<_> = (log.since(mark).iter())
                    .filter(|c| c.sel == NEW_PIPELINE)
                    .map(|c| format!("{:?}", c.args[0]))
                    .collect();
                assert_eq!(made.len(), 1, "{case}: {made:?}");
                // The whole label: its closing quote is escaped in the log.
                assert!(
                    made[0].contains(&format!("{}\\", drawn.label())),
                    "{case}, {drawn:?}: {made:?}"
                );
            }
        }
    }

    /// Where the platform refuses the texture over the scanout's pixels a draw would sample, the
    /// draw answers nothing, the refusal counted as the display's refused view: nothing is encoded;
    /// the next draw makes the texture and draws through it
    #[test]
    fn a_refused_texture_over_the_scanout_draws_nothing_and_is_counted() {
        use reims_vgpu_vulkan::core::testkit::Step;
        let (platform, draw, _presented, drawable) = rig();
        let log = platform.call_log();
        *draw.shown.scanout.lock() = Some(Scanout {
            width: 32,
            height: 16,
            ..SCANOUT
        });
        let refused = || crate::platform::counted(VIEW_REFUSED_CODE);
        let before = refused();
        platform.script().push(NEW_OVER_BUFFER, Step::Nil);
        let mark = log.mark();
        assert!(draw.encode(&drawable, WHOLE, None, None).is_none());
        assert!(draw.shows_something(), "refused, not empty");
        assert_eq!(refused(), before + 1);
        assert_eq!(starting(&platform, mark, RENDER_ENCODER), 0);
        assert_eq!(count_since(&platform, mark, BLIT), 0);

        let mark = log.mark();
        let _ = draw.encode(&drawable, WHOLE, None, None).expect("a draw");
        assert_eq!(count_since(&platform, mark, NEW_OVER_BUFFER), 1);
        assert_eq!(count_since(&platform, mark, DRAW), 1);
    }

    /// What a draw of a presented surface makes once and keeps, the present shaders' strip buffers,
    /// refused for want of memory, is asked for again by the first draw a second on, not by those
    /// before it, and the surface is drawn from then on; the window kept showing the scanout,
    /// under it, until the device's next recovery before
    #[test]
    fn a_refused_make_of_a_draw_is_asked_for_again_after_a_second() {
        use reims_vgpu_vulkan::core::testkit::Step;
        const NEW_BUFFER: &str = "newBufferWithLength:options:";
        let (platform, draw, presented, drawable) = rig();
        let surface = texture(&draw, 80);
        show_held(&presented, &surface, true);
        let drawn = |platform: &FakePlatform| {
            let mark = platform.call_log().mark();
            let drawn = draw.encode(&drawable, WHOLE, None, None).is_some();
            (drawn, count_since(platform, mark, NEW_BUFFER))
        };
        *draw.shown.scanout.lock() = None;
        platform.script().push(NEW_BUFFER, Step::Nil);
        assert_eq!(drawn(&platform), (false, 1), "refused");
        platform.virtual_clock().advance(Duration::from_millis(999));
        assert_eq!(drawn(&platform), (false, 0), "not asked again yet");
        platform.virtual_clock().advance(Duration::from_millis(1));
        assert_eq!(drawn(&platform), (true, 2), "both made");
        assert_eq!(drawn(&platform), (true, 0), "and kept");
    }

    /// A pipeline is made and finished once, by the first draw that takes it, on its thread. One
    /// the platform refuses, at its creation or at its finish, is not kept: that draw answers
    /// nothing, and the next makes it and draws
    #[test]
    fn a_refused_pipeline_is_made_again_at_the_next_draw() {
        use reims_vgpu_vulkan::core::testkit::Step;
        use reims_vgpu_vulkan::core::testkit::impls::resource::FINISH;
        for (at, finished) in [(NEW_PIPELINE, 1), (FINISH, 2)] {
            let (platform, draw, _presented, drawable) = rig();
            let drawn = || {
                let mark = platform.call_log().mark();
                let drawn = draw.encode(&drawable, WHOLE, None, None).is_some();
                (drawn, count_since(&platform, mark, NEW_PIPELINE))
            };
            platform.script().push(at, Step::Error(Default::default()));
            assert_eq!(drawn(), (false, 1), "{at}: refused");
            assert_eq!(drawn(), (true, 1), "{at}: made");
            assert_eq!(drawn(), (true, 0), "{at}: and kept");
            let finishes = platform.world().finished();
            assert_eq!(finishes.len(), finished, "{at}: {finishes:?}");
            let here = std::thread::current().name().map(str::to_owned);
            assert!(finishes.iter().all(|f| f.thread == here), "{finishes:?}");
        }
    }

    /// A scanout whose pages the platform refuses to import is asked for again by the first draw a
    /// second on, not by those before it, though the guest moved nothing, and is drawn from then
    /// on; the window showed nothing of it until the guest changed its mode before
    #[test]
    fn a_refused_import_of_the_scanout_is_asked_for_again_after_a_second() {
        use reims_vgpu_vulkan::core::testkit::Step;
        const IMPORT: &str = "newBufferWithBytesNoCopy:length:options:deallocator:";
        let (platform, draw, _presented, drawable) = rig();
        let drawn = |platform: &FakePlatform| {
            let mark = platform.call_log().mark();
            let drawn = draw.encode(&drawable, WHOLE, None, None).is_some();
            (drawn, count_since(platform, mark, IMPORT))
        };
        platform.script().push(IMPORT, Step::Nil);
        assert_eq!(drawn(&platform), (false, 1), "refused");
        platform.virtual_clock().advance(Duration::from_millis(999));
        assert_eq!(drawn(&platform), (false, 0), "not asked again yet");
        platform.virtual_clock().advance(Duration::from_millis(1));
        assert_eq!(drawn(&platform), (true, 1), "made");
        assert_eq!(drawn(&platform), (true, 0), "and kept");
    }

    /// While the display shows a presented surface the guest placed at its index, the guest lets
    /// go of it and places a new texture of other pixels at that index: the display's next read
    /// still reads the shown surface's pixels, through the display's view of it, and the new
    /// texture's once the display shows it
    #[test]
    fn on_vulkan_a_shown_surface_reads_its_own_pixels_after_its_index_is_placed_again() {
        let platform = crate::rt_test_end::platform();
        crate::entry::run(|| shown_surface_reads_its_own_pixels(&platform));
    }

    /// [`on_vulkan_a_shown_surface_reads_its_own_pixels_after_its_index_is_placed_again`]'s body,
    /// inside the library's entry.
    fn shown_surface_reads_its_own_pixels<P: ApiPlatform>(platform: &Arc<P>) {
        const W: u32 = 64;
        const H: u32 = 32;
        /// The guest's index the surfaces are placed at.
        const PLACED: u64 = 4321;
        let device = platform.metal_device(None).unwrap();
        device.reserve_resource_indices(0, &[PLACED]);
        let region = Arc::new(crate::platform::test_region(
            &**platform,
            reims_vgpu_graphics::REGION_SIZE as usize,
        ));
        let shown = Arc::new(Shown::default());
        let presented = Arc::new(Presented::<P>::default());
        let draw = ScanoutDraw::new(Arc::clone(platform), &region, &shown, &presented).unwrap();
        let whole = PixelRect {
            x: 0,
            y: 0,
            width: u64::from(W),
            height: u64::from(H),
        };
        // An RGBA8 texture of one colour at the placed index: the display converts it.
        let placed = |rgba: [u8; 4]| {
            let descriptor = platform.texture_descriptor(&TextureDesc {
                pixel_format: 70,
                width: u64::from(W),
                height: u64::from(H),
                usage: 0x1,
                resource_options: Some(0),
                resource_index: Some((PLACED, true)),
                ..TextureDesc::default()
            });
            let texture = device.new_texture(&descriptor).unwrap();
            assert_eq!(texture.resource_index(), PLACED);
            let bytes: Vec<u8> = rgba.repeat((W * H) as usize);
            let length = bytes.len() as u64;
            // SAFETY: the bytes live across the call, which copies them out.
            let range =
                unsafe { HostRange::new(HostPtr::from_ptr(bytes.as_ptr().cast_mut()), length) };
            texture
                .replace_region(
                    MtlRegion {
                        origin: MtlOrigin::new(0, 0, 0),
                        size: MtlSize::new(u64::from(W), u64::from(H), 1),
                    },
                    0,
                    0,
                    range,
                    u64::from(W) * 4,
                    length,
                )
                .go_on();
            texture
        };
        let show = |texture: &P::Texture| {
            *presented.texture.lock() = Some(ShownTexture {
                texture: texture.clone_ref(),
                view: Arc::default(),
                hold: Arc::new(DisplayHold {
                    span: None,
                    answers: Mutex::default(),
                    queued: false,
                    stamps: Default::default(),
                    handed: Default::default(),
                    unfinished: AtomicBool::new(false),
                }),
            });
        };
        // The display's read, into a BGRA8 texture.
        let read = || -> Vec<u8> {
            let descriptor = platform.texture_descriptor(&TextureDesc {
                pixel_format: 80,
                width: u64::from(W),
                height: u64::from(H),
                usage: 0x1 | 0x4,
                resource_options: Some(0),
                ..TextureDesc::default()
            });
            let target = device.new_texture(&descriptor).unwrap();
            let (command_buffer, hold) = drawn_shown(&draw, &target, whole).expect("a draw");
            command_buffer.commit().unwrap();
            command_buffer.wait_until_completed();
            drop(hold);
            let mut bytes = vec![0; (W * H * 4) as usize];
            platform.read_pixels(&target, &mut bytes, (W * 4) as usize);
            bytes
        };
        let first = [0x10, 0x80, 0xf0, 0xff];
        let second = [0xe0, 0x30, 0x50, 0xff];
        let bgra = |[r, g, b, a]: [u8; 4]| [b, g, r, a].repeat((W * H) as usize);

        let surface = placed(first);
        show(&surface);
        assert_eq!(read(), bgra(first), "the shown surface");
        // The guest lets go of the surface, which the display still shows, and places a new
        // texture at its index.
        drop(surface);
        let next = placed(second);
        assert_eq!(
            read(),
            bgra(first),
            "the shown surface, its index placed again"
        );
        show(&next);
        assert_eq!(read(), bgra(second), "the new texture, shown");
    }

    /// The colour's table draws the drawable's bytes the colour's pass draws: the scanout, and a
    /// surface of each format a table carries, holding every value in each channel across a width
    /// off a power of two (3840), through colours of one stage and of three, of 1 to 1024 entries,
    /// none the identity
    #[test]
    fn on_vulkan_the_table_draws_what_the_pass_draws() {
        the_table_draws_what_the_pass_draws(crate::rt_test_end::platform());
    }

    /// `on_vulkan_the_table_draws_what_the_pass_draws`, on `platform`.
    fn the_table_draws_what_the_pass_draws<P: ApiPlatform>(platform: Arc<P>) {
        crate::entry::run(|| table_draws_what_the_pass_draws(&platform));
    }

    /// [`the_table_draws_what_the_pass_draws`]'s body, inside the library's entry.
    fn table_draws_what_the_pass_draws<P: ApiPlatform>(platform: &Arc<P>) {
        use reims_vgpu_graphics::wire::RGFX_ALLOCATIONS_OFFSET;

        const W: u32 = 3840;
        const H: u32 = 4;
        let region = Arc::new(crate::platform::test_region(
            &**platform,
            reims_vgpu_graphics::REGION_SIZE as usize,
        ));
        // Channel c of pixel (x, y) at `n` values: each takes every value along a row.
        let value = |c: u32, x: u32, y: u32, n: u32| match c {
            0 => x % n,
            1 => (x * 3 + y * 7) % n,
            _ => n - 1 - (x + y) % n,
        };
        let pixels = |n: u32, pixel: &dyn Fn([u32; 3], u32) -> [u8; 4]| -> Vec<u8> {
            (0..H)
                .flat_map(|y| (0..W).map(move |x| (x, y)))
                .flat_map(|(x, y)| pixel([0, 1, 2].map(|c| value(c, x, y, n)), x % 251))
                .collect()
        };
        let eight = |order: [usize; 3]| {
            move |v: [u32; 3], a: u32| -> [u8; 4] {
                let b = v.map(|c| u8::try_from(c).unwrap());
                [
                    b[order[0]],
                    b[order[1]],
                    b[order[2]],
                    u8::try_from(a).unwrap(),
                ]
            }
        };
        let ten = |v: [u32; 3], a: u32| {
            (v[0] | (v[1] << 10) | (v[2] << 20) | ((a % 4) << 30)).to_le_bytes()
        };
        // The scanout: BGRA bytes.
        let scanout = pixels(256, &eight([2, 1, 0]));
        // SAFETY: the scanout lies inside the region, mapped while it lives.
        unsafe {
            let at = region.base().add(RGFX_ALLOCATIONS_OFFSET as usize);
            std::ptr::copy_nonoverlapping(scanout.as_ptr(), at, scanout.len());
        }
        let shown = Arc::new(Shown::default());
        *shown.scanout.lock() = Some(Scanout {
            width: W,
            height: H,
            stride: W * 4,
            offset: RGFX_ALLOCATIONS_OFFSET,
        });
        let presented = Arc::new(Presented::<P>::default());
        let tabled = ScanoutDraw::new(Arc::clone(platform), &region, &shown, &presented).unwrap();
        let passed = ScanoutDraw::new(Arc::clone(platform), &region, &shown, &presented).unwrap();
        passed.without_tables();
        let new_texture = |format: u64, usage: u64| {
            let descriptor = platform.texture_descriptor(&TextureDesc {
                pixel_format: format,
                width: u64::from(W),
                height: u64::from(H),
                usage,
                resource_options: Some(0),
                ..TextureDesc::default()
            });
            (platform.metal_device(None).unwrap())
                .new_texture(&descriptor)
                .unwrap()
        };
        let whole = PixelRect {
            x: 0,
            y: 0,
            width: u64::from(W),
            height: u64::from(H),
        };
        let read = |draw: &ScanoutDraw<P>| -> Vec<u8> {
            let target = new_texture(80, 0x1 | 0x4);
            let (command_buffer, hold) = drawn_shown(draw, &target, whole).unwrap();
            command_buffer.commit().unwrap();
            command_buffer.wait_until_completed();
            drop(hold);
            let mut bytes = vec![0; (W * H * 4) as usize];
            platform.read_pixels(&target, &mut bytes, (W * 4) as usize);
            bytes
        };
        let curve = |n: usize, power: [f32; 3]| -> Table {
            #[expect(clippy::as_conversions, reason = "small counts")]
            let top = n.saturating_sub(1).max(1) as f32;
            #[expect(clippy::as_conversions, reason = "small counts")]
            let entries = (0..n)
                .map(|k| {
                    let x = k as f32 / top;
                    [x.powf(power[0]), x.powf(power[1]), x.powf(power[2]), 0.0]
                })
                .collect::<Vec<_>>();
            Arc::from(entries)
        };
        let colours: [[Option<Table>; 4]; 4] = [
            // A display profile's plane gamma.
            [
                Some(curve(256, [1.0 / 2.2, 1.0 / 1.8, 1.2])),
                None,
                None,
                None,
            ],
            // Three stages of odd and even counts.
            [
                Some(curve(17, [0.5, 1.5, 1.0])),
                Some(curve(1024, [2.0, 0.7, 1.1])),
                None,
                Some(Arc::from(vec![
                    [1.0, 0.0, 0.25, 0.0],
                    [0.0, 1.0, 0.75, 0.0],
                ])),
            ],
            // One entry: a constant.
            [
                None,
                Some(Arc::from(vec![[0.25, 0.5, 0.75, 0.0]])),
                None,
                None,
            ],
            // A post-gamma past the ends.
            [None, None, None, Some(curve(257, [3.0, 0.3, 1.0]))],
        ];
        let surfaces: [(u64, Vec<u8>); 4] = [
            (80, pixels(256, &eight([2, 1, 0]))),
            (70, pixels(256, &eight([0, 1, 2]))),
            (94, pixels(1024, &ten)),
            (90, pixels(1024, &ten)),
        ];
        let mut changes = 0;
        for source in [None].into_iter().chain(surfaces.iter().map(Some)) {
            *presented.texture.lock() = source.map(|(format, bytes)| {
                let texture = new_texture(*format, 0x1);
                let length = bytes.len() as u64;
                // SAFETY: the bytes live across the call, which copies them out.
                let range =
                    unsafe { HostRange::new(HostPtr::from_ptr(bytes.as_ptr().cast_mut()), length) };
                texture
                    .replace_region(
                        MtlRegion {
                            origin: MtlOrigin::new(0, 0, 0),
                            size: MtlSize::new(u64::from(W), u64::from(H), 1),
                        },
                        0,
                        0,
                        range,
                        u64::from(W) * 4,
                        length,
                    )
                    .go_on();
                ShownTexture {
                    texture,
                    view: Arc::default(),
                    hold: Arc::new(DisplayHold {
                        span: None,
                        answers: Mutex::default(),
                        queued: false,
                        stamps: Default::default(),
                        handed: Default::default(),
                        unfinished: AtomicBool::new(false),
                    }),
                }
            });
            let name = source.map_or("the scanout".to_owned(), |(f, _)| format!("format {f}"));
            for (i, stages) in colours.iter().enumerate() {
                changes += 1;
                *presented.color.lock() = (
                    changes,
                    Arc::new(DisplayColor {
                        stages: stages.clone(),
                    }),
                );
                let through = read(&passed);
                let looked_up = read(&tabled);
                assert!(
                    (tabled.color_table.lock().as_ref())
                        .is_some_and(|t| t.made_for.0 == changes && t.made.is_some()),
                    "{name}, colour {i}: no table drawn"
                );
                let differ = (through.iter().zip(&looked_up)).position(|(a, b)| a != b);
                assert_eq!(
                    differ,
                    None,
                    "{name}, colour {i}: byte {differ:?}: pass {:?}, table {:?}",
                    differ.map(|d| &through[d & !3..(d & !3) + 4]),
                    differ.map(|d| &looked_up[d & !3..(d & !3) + 4]),
                );
                // The colour changed the bytes: the comparison is not of two copies.
                let original = source.map_or(&scanout, |(_, b)| b);
                assert!(
                    source.is_some_and(|(f, _)| *f >= 90)
                        || through
                            .chunks(4)
                            .zip(original.chunks(4))
                            .any(|(a, b)| a[..3] != b[..3]),
                    "{name}, colour {i}: the pass changed nothing"
                );
            }
        }
    }

    /// A pass whose draw covers the drawable loads none of its old pixels, and one whose draw
    /// covers part of it, a guest mode smaller than the drawable, clears the rest to black first
    /// ([`pass_load`]): drawn over a drawable that held one value in every pixel and over one that
    /// held another, the drawable reads the same, with black outside the guest's image. A
    /// presented 10-bit surface through the present shaders, through a colour's table and through
    /// a colour's pass, and the scanout through a colour, at odd sizes and at a mode the display
    /// offers in each (its width down to a multiple of 16, its height to even)
    #[test]
    fn on_vulkan_a_pass_that_skips_its_clear_writes_every_pixel_of_the_drawable() {
        let platform = crate::rt_test_end::platform();
        crate::entry::run(|| a_pass_writes_every_pixel(&platform));
    }

    /// [`on_vulkan_a_pass_that_skips_its_clear_writes_every_pixel_of_the_drawable`]'s body, inside
    /// the library's entry.
    fn a_pass_writes_every_pixel<P: ApiPlatform>(platform: &Arc<P>) {
        use reims_vgpu_graphics::wire::RGFX_ALLOCATIONS_OFFSET;

        let region = Arc::new(crate::platform::test_region(
            &**platform,
            reims_vgpu_graphics::REGION_SIZE as usize,
        ));
        let new_texture = |format: u64, usage: u64, (width, height): (u32, u32)| {
            let descriptor = platform.texture_descriptor(&TextureDesc {
                pixel_format: format,
                width: u64::from(width),
                height: u64::from(height),
                usage,
                resource_options: Some(0),
                ..TextureDesc::default()
            });
            (platform.metal_device(None).unwrap())
                .new_texture(&descriptor)
                .unwrap()
        };
        let fill = |texture: &P::Texture, bytes: &[u8], (width, height): (u32, u32)| {
            let length = bytes.len() as u64;
            // SAFETY: the bytes live across the call, which copies them out.
            let range =
                unsafe { HostRange::new(HostPtr::from_ptr(bytes.as_ptr().cast_mut()), length) };
            texture
                .replace_region(
                    MtlRegion {
                        origin: MtlOrigin::new(0, 0, 0),
                        size: MtlSize::new(u64::from(width), u64::from(height), 1),
                    },
                    0,
                    0,
                    range,
                    u64::from(width) * 4,
                    length,
                )
                .go_on();
        };
        let swap: Table = Arc::from(vec![
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
        ]);
        let gamma: Table = Arc::from(vec![[0.0, 0.0, 0.0, 0.0], [1.0, 0.5, 0.25, 0.0]]);
        let colours: [(&str, [Option<Table>; 4]); 3] = [
            ("no colour", [None, None, None, None]),
            ("a table", [Some(gamma), None, None, None]),
            ("a matrix", [None, None, Some(swap), None]),
        ];
        let mut changes = 0;
        for drawable in [(1001_u32, 7_u32), (67, 33), (17, 5), (64, 32)] {
            let modes = [drawable, (drawable.0 / 16 * 16, drawable.1 / 2 * 2)];
            for (i, mode) in modes.into_iter().enumerate() {
                if i == 1 && mode == drawable {
                    continue;
                }
                let (width, height) = mode;
                let pixels = |pixel: &dyn Fn((u32, u32)) -> [u8; 4]| -> Vec<u8> {
                    (0..height)
                        .flat_map(|y| (0..width).map(move |x| (x, y)))
                        .flat_map(pixel)
                        .collect()
                };
                let scanout = pixels(&|(x, y)| {
                    [
                        (x % 256) as u8,
                        (y * 7 % 256) as u8,
                        ((x + y) % 256) as u8,
                        255,
                    ]
                });
                // SAFETY: the scanout lies inside the region, mapped while it lives.
                unsafe {
                    let base = region.base().add(RGFX_ALLOCATIONS_OFFSET as usize);
                    std::ptr::copy_nonoverlapping(scanout.as_ptr(), base, scanout.len());
                }
                let shown = Arc::new(Shown::default());
                *shown.scanout.lock() = Some(Scanout {
                    width,
                    height,
                    stride: width * 4,
                    offset: RGFX_ALLOCATIONS_OFFSET,
                });
                let ten = pixels(&|(x, y)| {
                    ((x % 1024)
                        | ((y * 13 % 1024) << 10)
                        | (((x * 3 + y) % 1024) << 20)
                        | (3 << 30))
                        .to_le_bytes()
                });
                let surface = new_texture(94, 0x1, mode);
                fill(&surface, &ten, mode);
                let presented = Arc::new(Presented::<P>::default());
                let draw =
                    ScanoutDraw::new(Arc::clone(platform), &region, &shown, &presented).unwrap();
                let image = PixelRect {
                    x: 0,
                    y: 0,
                    width: u64::from(width),
                    height: u64::from(height),
                };
                let read = |held: [u8; 4]| -> Vec<u8> {
                    let target = new_texture(80, 0x1 | 0x4, drawable);
                    let old: Vec<u8> = (0..drawable.0 * drawable.1).flat_map(|_| held).collect();
                    fill(&target, &old, drawable);
                    let expected = if mode == drawable {
                        LOAD_ACTION_DONT_CARE
                    } else {
                        LOAD_ACTION_CLEAR
                    };
                    assert_eq!(
                        pass_load::<P>(&target, image),
                        expected,
                        "{drawable:?} {mode:?}"
                    );
                    let (command_buffer, hold) = drawn_shown(&draw, &target, image).unwrap();
                    command_buffer.commit().unwrap();
                    command_buffer.wait_until_completed();
                    drop(hold);
                    let mut bytes = vec![0; (drawable.0 * drawable.1 * 4) as usize];
                    platform.read_pixels(&target, &mut bytes, (drawable.0 * 4) as usize);
                    bytes
                };
                for (source, colour) in [
                    ("the surface", 0),
                    ("the surface", 1),
                    ("the surface", 2),
                    ("the scanout", 2),
                ] {
                    *presented.texture.lock() = (source == "the surface").then(|| ShownTexture {
                        texture: Handle::clone_ref(&surface),
                        view: Arc::default(),
                        hold: Arc::new(DisplayHold {
                            span: None,
                            answers: Mutex::default(),
                            queued: false,
                            stamps: Default::default(),
                            handed: Default::default(),
                            unfinished: AtomicBool::new(false),
                        }),
                    });
                    changes += 1;
                    let (name, stages) = &colours[colour];
                    *presented.color.lock() = (
                        changes,
                        Arc::new(DisplayColor {
                            stages: stages.clone(),
                        }),
                    );
                    let case = format!("{source}, {name}, mode {mode:?} in {drawable:?}");
                    let first = read([0x11, 0x22, 0x33, 0x44]);
                    let second = read([0xee, 0xdd, 0xcc, 0xbb]);
                    let differ = (first.chunks(4).zip(second.chunks(4))).position(|(a, b)| a != b);
                    assert_eq!(
                        differ,
                        None,
                        "{case}: pixel {:?} kept what the drawable held: {:?} and {:?}",
                        differ.map(|d| (d % drawable.0 as usize, d / drawable.0 as usize)),
                        differ.map(|d| &first[d * 4..d * 4 + 4]),
                        differ.map(|d| &second[d * 4..d * 4 + 4]),
                    );
                    let outside = (first.chunks(4).enumerate()).find(|(p, px)| {
                        let (x, y) = (*p as u32 % drawable.0, *p as u32 / drawable.0);
                        (x >= width || y >= height) && *px != [0, 0, 0, 255]
                    });
                    assert_eq!(outside, None, "{case}: not black outside the image");
                }
            }
        }
    }

    /// On the Vulkan platform a frame smaller than its place fills it, sampled over it: a 2 x 2
    /// scanout of four colours, its rows 256 bytes apart from a room's start as the kexts and the
    /// option ROM lay theirs, and a 2 x 2 BGRA8 surface of them, drawn over an 8 x 8 drawable,
    /// each corner of which is its colour's, and none of whose pixels is black
    #[test]
    fn on_vulkan_a_smaller_frame_fills_its_place() {
        let platform = crate::rt_test_end::platform();
        crate::entry::run(|| a_frame_fills_its_place(&platform, 2, 8, 80));
    }

    /// On the Vulkan platform a frame larger than its place, a HiDPI mode's backing at 4/3 of the
    /// window's size, fills it, sampled down over it: an 8 x 8 scanout of four colours, a 4 x 4
    /// block each, its rows 256 bytes apart from a room's start, and an 8 x 8 BGRA8 surface of
    /// them, drawn over a 6 x 6 drawable. At that step the texels a drawable pixel covers lie in
    /// one block, so each of its 3 x 3 quarters is its block's colour
    #[test]
    fn on_vulkan_a_larger_frame_fills_its_place() {
        let platform = crate::rt_test_end::platform();
        crate::entry::run(|| a_frame_fills_its_place(&platform, 8, 6, 80));
    }

    /// On the Vulkan platform a frame is drawn into a drawable of 10 bits a channel, the window's
    /// on an X11 screen of 30 bits, in its own colours: into each of `BGR10A2Unorm` and
    /// `RGB10A2Unorm`, smaller than its place, of its size and larger
    #[test]
    fn on_vulkan_a_drawable_of_10_bits_a_channel_takes_the_frame_s_colours() {
        let platform = crate::rt_test_end::platform();
        crate::entry::run(|| {
            for format in [94, 90] {
                for (side, place) in [(2, 8), (8, 8), (8, 6)] {
                    a_frame_fills_its_place(&platform, side, place, format);
                }
            }
        });
    }

    /// The body of [`on_vulkan_a_smaller_frame_fills_its_place`] and of the two tests after it,
    /// inside the library's entry: a `side` x `side` frame of four blocks, red, green, blue and
    /// white, as the scanout and as a BGRA8 surface, each drawn over a `place` x `place` drawable
    /// of the `MTLPixelFormat` `format`, whose corners are the blocks' colours; where the frame is
    /// larger, each quarter of the drawable is its block's colour, and otherwise no pixel of it is
    /// black.
    fn a_frame_fills_its_place<P: ApiPlatform>(
        platform: &Arc<P>,
        side: usize,
        place: usize,
        format: u64,
    ) {
        use reims_vgpu_graphics::wire::{RGFX_ALLOCATIONS_OFFSET, RGFX_SCANOUT_STRIDE_ALIGN};

        // Red, green, blue and white, BGRA8: the blocks' colours, row by row.
        const COLOURS: [[u8; 4]; 4] = [
            [0, 0, 255, 255],
            [0, 255, 0, 255],
            [255, 0, 0, 255],
            [255, 255, 255, 255],
        ];
        // The colour of the block (or the drawable's quarter) at `(x, y)` of a square of `of`.
        let block = |x: usize, y: usize, of: usize| COLOURS[(y * 2 / of) * 2 + x * 2 / of];
        let row_bytes =
            |y: usize| -> Vec<u8> { (0..side).flat_map(|x| block(x, y, side)).collect() };
        let region = Arc::new(crate::platform::test_region(
            &**platform,
            reims_vgpu_graphics::REGION_SIZE as usize,
        ));
        let stride = RGFX_SCANOUT_STRIDE_ALIGN;
        for row in 0..side {
            let bytes = row_bytes(row);
            // SAFETY: the row lies inside the region, mapped while it lives.
            unsafe {
                let at = RGFX_ALLOCATIONS_OFFSET as usize + row * stride as usize;
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), region.base().add(at), bytes.len());
            }
        }
        let shown = Arc::new(Shown::default());
        *shown.scanout.lock() = Some(Scanout {
            width: side as u32,
            height: side as u32,
            stride,
            offset: RGFX_ALLOCATIONS_OFFSET,
        });
        let presented = Arc::new(Presented::<P>::default());
        let draw = ScanoutDraw::new(Arc::clone(platform), &region, &shown, &presented).unwrap();
        let new_texture = |format: u64, usage: u64, side: u64| {
            let descriptor = platform.texture_descriptor(&TextureDesc {
                pixel_format: format,
                width: side,
                height: side,
                usage,
                resource_options: Some(0),
                ..TextureDesc::default()
            });
            (platform.metal_device(None).unwrap())
                .new_texture(&descriptor)
                .unwrap()
        };
        let surface = new_texture(80, 0x1, side as u64);
        let pixels: Vec<u8> = (0..side).flat_map(row_bytes).collect();
        // SAFETY: the bytes live across the call, which copies them out.
        let range = unsafe {
            HostRange::new(
                HostPtr::from_ptr(pixels.as_ptr().cast_mut()),
                pixels.len() as u64,
            )
        };
        surface
            .replace_region(
                MtlRegion {
                    origin: MtlOrigin::new(0, 0, 0),
                    size: MtlSize::new(side as u64, side as u64, 1),
                },
                0,
                0,
                range,
                side as u64 * 4,
                pixels.len() as u64,
            )
            .go_on();
        let rect = PixelRect {
            x: 0,
            y: 0,
            width: place as u64,
            height: place as u64,
        };
        for source in ["the scanout", "the surface"] {
            *presented.texture.lock() = (source == "the surface").then(|| ShownTexture {
                texture: Handle::clone_ref(&surface),
                view: Arc::default(),
                hold: Arc::new(DisplayHold {
                    span: None,
                    answers: Mutex::default(),
                    queued: false,
                    stamps: Default::default(),
                    handed: Default::default(),
                    unfinished: AtomicBool::new(false),
                }),
            });
            let target = new_texture(format, 0x1 | 0x4, place as u64);
            let (command_buffer, hold) = drawn_shown(&draw, &target, rect).expect(source);
            command_buffer.commit().unwrap();
            command_buffer.wait_until_completed();
            assert_eq!(
                command_buffer.status(),
                CommandBufferStatus::COMPLETED,
                "{source}"
            );
            drop(hold);
            let mut bytes = vec![0; place * place * 4];
            platform.read_pixels(&target, &mut bytes, place * 4);
            let at = |x: usize, y: usize| -> [u8; 4] {
                let px: [u8; 4] = bytes[(y * place + x) * 4..][..4].try_into().unwrap();
                // Of 10 bits a channel, each channel's upper 8, and its alpha of 2 bits in 8.
                let channel = |at: u32| (u32::from_le_bytes(px) >> at >> 2) as u8;
                let alpha = px[3] >> 6;
                match format {
                    94 => [channel(0), channel(10), channel(20), alpha * 85],
                    90 => [channel(20), channel(10), channel(0), alpha * 85],
                    _ => px,
                }
            };
            let last = place - 1;
            assert_eq!(
                [at(0, 0), at(last, 0), at(0, last), at(last, last)],
                COLOURS,
                "{source}, format {format}: the corners"
            );
            let mut pixels = (0..place * place).map(|p| (p % place, p / place));
            if side > place {
                let unlike = pixels
                    .map(|(x, y)| (x, y, at(x, y)))
                    .find(|&(x, y, px)| px != block(x, y, place));
                assert_eq!(
                    unlike, None,
                    "{source}, format {format}: a pixel unlike its block"
                );
            } else {
                let black = pixels.find(|&(x, y)| at(x, y) == [0, 0, 0, 255]);
                assert_eq!(
                    black, None,
                    "{source}, format {format}: a black pixel in its place"
                );
            }
        }
    }
    /// On the Vulkan platform a frame at its own size, drawn by the present shaders' pass, puts
    /// each of its bytes into the drawable as a copy would: a 48 x 20 scanout of bytes of every
    /// value, alpha among them, its rows 256 bytes apart from a room's start, and 48 x 20
    /// surfaces of the same bytes in `BGRA8Unorm` and in `BGRA8Unorm_sRGB` (read undecoded,
    /// through the display's view in its unorm twin), each drawn at the top left of a 63 x 21
    /// drawable, as the layout places a mode a pixel to a pixel, and of a 47 x 19 one, whose edges
    /// cut off the frame's last column and row: inside the place the drawable's bytes are the
    /// frame's, byte for byte, and outside it black. The draw makes no blit encoder
    #[test]
    fn on_vulkan_a_frame_at_its_own_size_is_drawn_byte_for_byte() {
        let platform = crate::rt_test_end::platform();
        crate::entry::run(|| a_frame_is_drawn_byte_for_byte(&platform));
    }

    /// [`on_vulkan_a_frame_at_its_own_size_is_drawn_byte_for_byte`]'s body, inside the library's
    /// entry.
    fn a_frame_is_drawn_byte_for_byte<P: ApiPlatform>(platform: &Arc<P>) {
        use reims_vgpu_graphics::wire::{RGFX_ALLOCATIONS_OFFSET, RGFX_SCANOUT_STRIDE_ALIGN};

        const WIDTH: usize = 48;
        const HEIGHT: usize = 20;
        const DRAWABLES: [(usize, usize); 2] = [(WIDTH + 15, HEIGHT + 1), (WIDTH - 1, HEIGHT - 1)];
        // Bytes of every value, each 256 a permutation of them (113 is odd), no two neighbours
        // alike.
        let pixels: Vec<u8> = (0..WIDTH * HEIGHT * 4)
            .map(|i| u8::try_from((i * 113 + i / 256) % 256).unwrap())
            .collect();
        let region = Arc::new(crate::platform::test_region(
            &**platform,
            reims_vgpu_graphics::REGION_SIZE as usize,
        ));
        let stride = RGFX_SCANOUT_STRIDE_ALIGN;
        for (row, bytes) in pixels.chunks(WIDTH * 4).enumerate() {
            // SAFETY: the row lies inside the region, mapped while it lives.
            unsafe {
                let at = RGFX_ALLOCATIONS_OFFSET as usize + row * stride as usize;
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), region.base().add(at), bytes.len());
            }
        }
        let shown = Arc::new(Shown::default());
        *shown.scanout.lock() = Some(Scanout {
            width: WIDTH as u32,
            height: HEIGHT as u32,
            stride,
            offset: RGFX_ALLOCATIONS_OFFSET,
        });
        let presented = Arc::new(Presented::<P>::default());
        let draw = ScanoutDraw::new(Arc::clone(platform), &region, &shown, &presented).unwrap();
        let new_texture = |format: u64, usage: u64, (width, height): (usize, usize)| {
            let descriptor = platform.texture_descriptor(&TextureDesc {
                pixel_format: format,
                width: width as u64,
                height: height as u64,
                usage,
                resource_options: Some(0),
                ..TextureDesc::default()
            });
            (platform.metal_device(None).unwrap())
                .new_texture(&descriptor)
                .unwrap()
        };
        let surface = |format: u64| {
            let surface = new_texture(format, 0x1, (WIDTH, HEIGHT));
            // SAFETY: the bytes live across the call, which copies them out.
            let range = unsafe {
                HostRange::new(
                    HostPtr::from_ptr(pixels.as_ptr().cast_mut()),
                    pixels.len() as u64,
                )
            };
            surface
                .replace_region(
                    MtlRegion {
                        origin: MtlOrigin::new(0, 0, 0),
                        size: MtlSize::new(WIDTH as u64, HEIGHT as u64, 1),
                    },
                    0,
                    0,
                    range,
                    (WIDTH * 4) as u64,
                    pixels.len() as u64,
                )
                .go_on();
            surface
        };
        let rect = PixelRect {
            x: 0,
            y: 0,
            width: WIDTH as u64,
            height: HEIGHT as u64,
        };
        for ((source, format), drawable) in [
            ("the scanout", None),
            ("a BGRA8Unorm surface", Some(80)),
            ("a BGRA8Unorm_sRGB surface", Some(81)),
        ]
        .into_iter()
        .flat_map(|source| DRAWABLES.map(|size| (source, size)))
        {
            *presented.texture.lock() = format.map(|format| ShownTexture {
                texture: surface(format),
                view: Arc::default(),
                hold: Arc::new(DisplayHold {
                    span: None,
                    answers: Mutex::default(),
                    queued: false,
                    stamps: Default::default(),
                    handed: Default::default(),
                    unfinished: AtomicBool::new(false),
                }),
            });
            let target = new_texture(80, 0x1 | 0x4, drawable);
            // What of the frame is past the drawable, as the layout tells it.
            let cut = (
                (WIDTH as u64).saturating_sub(drawable.0 as u64),
                (HEIGHT as u64).saturating_sub(drawable.1 as u64),
            );
            let place = ImagePlace {
                region: PixelRect {
                    width: rect.width - cut.0,
                    height: rect.height - cut.1,
                    ..rect
                },
                cut,
            };
            let (command_buffer, hold) = drawn_shown(&draw, &target, place).expect(source);
            command_buffer.commit().unwrap();
            command_buffer.wait_until_completed();
            assert_eq!(
                command_buffer.status(),
                CommandBufferStatus::COMPLETED,
                "{source}"
            );
            drop(hold);
            let mut bytes = vec![0; drawable.0 * drawable.1 * 4];
            platform.read_pixels(&target, &mut bytes, drawable.0 * 4);
            let unlike = (0..drawable.0 * drawable.1)
                .map(|p| (p % drawable.0, p / drawable.0))
                .find_map(|(x, y)| {
                    let drawn = &bytes[(y * drawable.0 + x) * 4..][..4];
                    let want = match x < WIDTH && y < HEIGHT {
                        true => &pixels[(y * WIDTH + x) * 4..][..4],
                        false => &[0, 0, 0, 255][..],
                    };
                    (drawn != want).then(|| (x, y, drawn.to_vec(), want.to_vec()))
                });
            assert_eq!(
                unlike, None,
                "{source} in {drawable:?}: a pixel unlike the frame's"
            );
        }
    }

    /// On the Vulkan platform a frame drawn at under half its size is averaged over each of the
    /// drawable's pixels, each texel by the part of the pixel it covers, so that lines a texel
    /// thin, as a letter's are, come out as dark as they are wide wherever they fall: frames of
    /// such lines down, such lines across, a pattern of single texels and one of chance, a
    /// channel each, at a little under half, 4/9, 0.4, a sixth and an eighth of their size, and
    /// at under half across alone, shrunk less down and enlarged; the scanout and a surface in `BGRA8Unorm` and in
    /// `BGRA8Unorm_sRGB` (its bytes undecoded), and through a colour matrix, which takes the
    /// average. Each byte is within 2 of the average computed in 64-bit floats, as a GPU's filter
    /// weighs two texels in steps of 1/256
    #[test]
    fn on_vulkan_a_frame_under_half_its_size_is_averaged_over_each_pixel() {
        let platform = crate::rt_test_end::platform();
        crate::entry::run(|| {
            for (frame, place) in [
                ((96, 96), (47, 47)),
                ((90, 90), (40, 40)),
                ((100, 100), (40, 40)),
                ((96, 96), (16, 16)),
                ((96, 96), (12, 12)),
                ((100, 100), (45, 90)),
                ((100, 60), (45, 75)),
            ] {
                a_larger_frame_is_averaged(&platform, frame, place, thin);
            }
        });
    }

    /// On the Vulkan platform a frame of more texels a pixel than are averaged whole, as a small
    /// window of a large screen shows, is averaged over samples spread evenly over each pixel: a
    /// frame of 144 x 144 in blocks of 12 x 12 over 12 x 12 pixels is each block's colour, and one
    /// of 200 x 200 over 10 x 10 pixels, half of it black and half white, each half's
    #[test]
    fn on_vulkan_a_much_larger_frame_is_averaged_over_spread_samples() {
        let platform = crate::rt_test_end::platform();
        crate::entry::run(|| {
            let blocks = |x: usize, y: usize| thin(x / 12, y / 12);
            a_larger_frame_is_averaged(&platform, (144, 144), (12, 12), blocks);
            let halves = |x: usize, _: usize| [if x < 100 { 0 } else { 255 }; 4];
            a_larger_frame_is_averaged(&platform, (200, 200), (10, 10), halves);
        });
    }

    /// On the Vulkan platform a frame neither jumps nor changes its brightness as its window is
    /// dragged past half its size, where the average takes over from the one sample: frames of
    /// 200 x 200, one of thin lines and patterns and one of a white square on black, drawn at 103
    /// to 97 pixels a side, each keep the mean of each channel within 1.5 of 255 of the frame's, and
    /// the square's centre stays within 0.05 of a pixel of the image's middle
    #[test]
    fn on_vulkan_a_frame_passes_half_its_size_with_no_jump() {
        let platform = crate::rt_test_end::platform();
        crate::entry::run(|| {
            const SIDE: usize = 200;
            let square = |x: usize, y: usize| {
                let inside = (60..140).contains(&x) && (60..140).contains(&y);
                [if inside { 255 } else { 0 }; 4]
            };
            let frames: [fn(usize, usize) -> [u8; 4]; 2] = [thin, square];
            for (frame, of) in frames.into_iter().enumerate() {
                let mut whole = [0.0; 4];
                for p in 0..SIDE * SIDE {
                    for (sum, byte) in whole.iter_mut().zip(of(p % SIDE, p / SIDE)) {
                        *sum += f64::from(byte) / (SIDE * SIDE) as f64;
                    }
                }
                for side in 97..=103 {
                    let drawn = drawn_over(&platform, (SIDE, SIDE), (side, side), of);
                    let mut mean = [0.0; 4];
                    let (mut across, mut down) = (0.0, 0.0);
                    for (p, pixel) in drawn.chunks(4).enumerate() {
                        for (sum, &byte) in mean.iter_mut().zip(pixel) {
                            *sum += f64::from(byte) / (side * side) as f64;
                        }
                        across += f64::from(pixel[0]) * ((p % side) as f64 + 0.5);
                        down += f64::from(pixel[0]) * ((p / side) as f64 + 0.5);
                    }
                    let far = mean.iter().zip(whole).any(|(m, w)| (m - w).abs() > 1.5);
                    assert!(
                        !far,
                        "frame {frame} at {side}: {mean:?}, the frame's {whole:?}"
                    );
                    if frame == 1 {
                        let sum = mean[0] * (side * side) as f64;
                        let middle = side as f64 / 2.0;
                        let off = [across / sum - middle, down / sum - middle];
                        assert!(
                            off.iter().all(|o| o.abs() < 0.05),
                            "at {side}: off by {off:?}"
                        );
                    }
                }
            }
        });
    }

    /// The bytes a scanout of `of`'s pixels, `width` x `height`, leaves in a drawable of `place`'s
    /// pixels, BGRA.
    fn drawn_over<P: ApiPlatform>(
        platform: &Arc<P>,
        (width, height): (usize, usize),
        place: (usize, usize),
        of: impl Fn(usize, usize) -> [u8; 4],
    ) -> Vec<u8> {
        use reims_vgpu_graphics::wire::RGFX_ALLOCATIONS_OFFSET;

        const STRIDE: usize = 1024;
        let region = Arc::new(crate::platform::test_region(
            &**platform,
            reims_vgpu_graphics::REGION_SIZE as usize,
        ));
        for y in 0..height {
            let row: Vec<u8> = (0..width).flat_map(|x| of(x, y)).collect();
            // SAFETY: the row lies inside the region, mapped while it lives.
            unsafe {
                let at = RGFX_ALLOCATIONS_OFFSET as usize + y * STRIDE;
                std::ptr::copy_nonoverlapping(row.as_ptr(), region.base().add(at), row.len());
            }
        }
        let shown = Arc::new(Shown::default());
        *shown.scanout.lock() = Some(Scanout {
            width: width as u32,
            height: height as u32,
            stride: STRIDE as u32,
            offset: RGFX_ALLOCATIONS_OFFSET,
        });
        let presented = Arc::new(Presented::<P>::default());
        let draw = ScanoutDraw::new(Arc::clone(platform), &region, &shown, &presented).unwrap();
        let descriptor = platform.texture_descriptor(&TextureDesc {
            pixel_format: 80,
            width: place.0 as u64,
            height: place.1 as u64,
            usage: 0x1 | 0x4,
            resource_options: Some(0),
            ..TextureDesc::default()
        });
        let target = (platform.metal_device(None).unwrap())
            .new_texture(&descriptor)
            .unwrap();
        let rect = PixelRect {
            x: 0,
            y: 0,
            width: place.0 as u64,
            height: place.1 as u64,
        };
        let (command_buffer, _hold) = drawn_shown(&draw, &target, rect).unwrap();
        command_buffer.commit().unwrap();
        command_buffer.wait_until_completed();
        assert_eq!(command_buffer.status(), CommandBufferStatus::COMPLETED);
        let mut bytes = vec![0; place.0 * place.1 * 4];
        platform.read_pixels(&target, &mut bytes, place.0 * 4);
        bytes
    }

    /// Pixel `(x, y)` of a frame of details a texel wide: in blue a black line every fourth
    /// column, in green one every fifth row, in red black and white in turns, in alpha by chance.
    fn thin(x: usize, y: usize) -> [u8; 4] {
        let of = |black: bool| if black { 0 } else { 255 };
        let chance = (x * 2_654_435 + y * 40_503 + x * y * 97) >> 5;
        [
            of(x % 4 == 1),
            of(y % 5 == 2),
            of((x + y) % 2 == 0),
            of(chance % 3 == 0),
        ]
    }

    /// The texels that pixel `at` of `pixels` covers along an axis of `texels`, each with its part
    /// of the pixel; where the axis has no more texels than pixels, of one texel's width about the
    /// pixel's centre, the edge's texels repeated, as the filter weighs them.
    fn covered(at: usize, texels: usize, pixels: usize) -> Vec<(usize, f64)> {
        let step = texels as f64 / pixels as f64;
        let width = step.max(1.0);
        let from = (at as f64 + 0.5) * step - width / 2.0;
        let to = from + width;
        (from.floor() as i64..to.ceil() as i64)
            .map(|t| {
                let part = (t as f64 + 1.0).min(to) - (t as f64).max(from);
                (t.clamp(0, texels as i64 - 1) as usize, part / width)
            })
            .collect()
    }

    /// The body of [`on_vulkan_a_frame_under_half_its_size_is_averaged_over_each_pixel`] and of the test after
    /// it, inside the library's entry: a frame of `of`'s pixels, `(width, height)`, drawn over a
    /// drawable of `place`'s pixels.
    fn a_larger_frame_is_averaged<P: ApiPlatform>(
        platform: &Arc<P>,
        (width, height): (usize, usize),
        place: (usize, usize),
        of: impl Fn(usize, usize) -> [u8; 4],
    ) {
        use reims_vgpu_graphics::wire::RGFX_ALLOCATIONS_OFFSET;

        const STRIDE: usize = 1024;
        let pixels: Vec<u8> = (0..width * height)
            .flat_map(|p| of(p % width, p / width))
            .collect();
        let region = Arc::new(crate::platform::test_region(
            &**platform,
            reims_vgpu_graphics::REGION_SIZE as usize,
        ));
        for (row, bytes) in pixels.chunks(width * 4).enumerate() {
            // SAFETY: the row lies inside the region, mapped while it lives.
            unsafe {
                let at = RGFX_ALLOCATIONS_OFFSET as usize + row * STRIDE;
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), region.base().add(at), bytes.len());
            }
        }
        let shown = Arc::new(Shown::default());
        *shown.scanout.lock() = Some(Scanout {
            width: width as u32,
            height: height as u32,
            stride: STRIDE as u32,
            offset: RGFX_ALLOCATIONS_OFFSET,
        });
        let presented = Arc::new(Presented::<P>::default());
        let draw = ScanoutDraw::new(Arc::clone(platform), &region, &shown, &presented).unwrap();
        let new_texture = |format: u64, usage: u64, (width, height): (usize, usize)| {
            let descriptor = platform.texture_descriptor(&TextureDesc {
                pixel_format: format,
                width: width as u64,
                height: height as u64,
                usage,
                resource_options: Some(0),
                ..TextureDesc::default()
            });
            (platform.metal_device(None).unwrap())
                .new_texture(&descriptor)
                .unwrap()
        };
        let surface = |format: u64| {
            let surface = new_texture(format, 0x1, (width, height));
            // SAFETY: the bytes live across the call, which copies them out.
            let range = unsafe {
                HostRange::new(
                    HostPtr::from_ptr(pixels.as_ptr().cast_mut()),
                    pixels.len() as u64,
                )
            };
            let whole = MtlRegion {
                origin: MtlOrigin::new(0, 0, 0),
                size: MtlSize::new(width as u64, height as u64, 1),
            };
            surface
                .replace_region(whole, 0, 0, range, (width * 4) as u64, pixels.len() as u64)
                .go_on();
            surface
        };
        // Red and blue change places, at half their range from a quarter on.
        let matrix: Table = Arc::from(vec![
            [0.0, 0.0, 0.5, 0.25],
            [0.0, 1.0, 0.0, 0.0],
            [0.5, 0.0, 0.0, 0.25],
        ]);
        let average = |x: usize, y: usize| -> [f64; 4] {
            let mut sum = [0.0; 4];
            let across = covered(x, width, place.0);
            for (row, down) in covered(y, height, place.1) {
                for &(column, part) in &across {
                    let texel = &pixels[(row * width + column) * 4..][..4];
                    for (sum, &byte) in sum.iter_mut().zip(texel) {
                        *sum += f64::from(byte) * part * down;
                    }
                }
            }
            sum
        };
        let mut changes = 0;
        for (source, format, coloured) in [
            ("the scanout", None, false),
            ("a BGRA8Unorm surface", Some(80), false),
            ("a BGRA8Unorm_sRGB surface", Some(81), false),
            ("a BGRA8Unorm surface through a matrix", Some(80), true),
        ] {
            *presented.texture.lock() = format.map(|format| ShownTexture {
                texture: surface(format),
                view: Arc::default(),
                hold: Arc::new(DisplayHold {
                    span: None,
                    answers: Mutex::default(),
                    queued: false,
                    stamps: Default::default(),
                    handed: Default::default(),
                    unfinished: AtomicBool::new(false),
                }),
            });
            changes += 1;
            let mut stages = [const { None }; 4];
            stages[RGFX_COLOR_MATRIX as usize] = coloured.then(|| Arc::clone(&matrix));
            *presented.color.lock() = (changes, Arc::new(DisplayColor { stages }));
            let target = new_texture(80, 0x1 | 0x4, place);
            let rect = PixelRect {
                x: 0,
                y: 0,
                width: place.0 as u64,
                height: place.1 as u64,
            };
            let (command_buffer, hold) = drawn_shown(&draw, &target, rect).expect(source);
            command_buffer.commit().unwrap();
            command_buffer.wait_until_completed();
            assert_eq!(
                command_buffer.status(),
                CommandBufferStatus::COMPLETED,
                "{source}"
            );
            drop(hold);
            let mut bytes = vec![0; place.0 * place.1 * 4];
            platform.read_pixels(&target, &mut bytes, place.0 * 4);
            for (p, drawn) in bytes.chunks(4).enumerate() {
                let (x, y) = (p % place.0, p / place.0);
                let [b, g, r, a] = average(x, y);
                let want = if coloured {
                    [r * 0.5 + 63.75, g, b * 0.5 + 63.75, 255.0]
                } else {
                    [b, g, r, a]
                };
                let far = (drawn.iter().zip(want)).any(|(&d, w)| (f64::from(d) - w).abs() > 2.0);
                assert!(
                    !far,
                    "{source}, {width} x {height} into {place:?}: pixel ({x}, {y}) is {drawn:?}, \
                     the average {want:?}"
                );
            }
        }
    }
}
