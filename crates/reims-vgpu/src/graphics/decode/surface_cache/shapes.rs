//! The images of a device cache's textures ([`super::Caches::set_shapes`]).
//!
//! No texture over a cached surface lies over the cache's buffer, but one that takes no shape
//! ("Textures over the buffer"). The buffer is the device's copy of the surface's pages, and a
//! fill, a download and a release move bytes between it and the pages, but for the straight fills
//! and downloads, which move them between the pages and the shapes' images (`super`'s module doc,
//! "Straight fills" and "Straight downloads"). Each shape of texture the guest makes over the
//! surface has an image of its own (a [`Shape`]). The guest's texture is a view of that image at
//! the guest's resource index, in the guest's own pixel format, so two textures of one shape are
//! two views of one image.
//!
//! **The shape** ([`ShapeKey`]): the plane, where it lies in the buffer (its byte and its rows'
//! pitch), its size and its texel's bytes ([`texel_bytes`]), of a 2D texture of one level and one
//! slice, as Metal makes a texture over an IOSurface, and whether it takes storage. A texture
//! takes storage where it declares Metal's Unknown usage (0), `ShaderWrite` or `ShaderAtomic`.
//! A storage shape's image is made with the Unknown usage, which takes every usage and a view in
//! any format of its texel's size, so an `R32Uint` texture over a `BGRA8Unorm` storage shape is
//! a view of the same image, not a second shape. A plain shape's image, of a texture that takes no
//! storage, is made with `ShaderRead | RenderTarget` alone: a texture rt reads while a pass
//! renders into it is rt's to build only on such an image, and the long list of view formats
//! that `PixelFormatView` brings costs a compositing pass time on some GPUs. A plain image is
//! viewed in its own format and its sRGB sibling alone, as Metal views a texture with no
//! `PixelFormatView` usage, and rt refuses a view of it in any other format: a texture over a
//! plain shape in another format takes the storage shape of its extent instead, as one that takes
//! storage does, counted ([`FORMAT_STORAGE`]).
//!
//! **A storage shape serves every texture of its extent** (its key but for the storage bit),
//! whatever the texture declares: [`ShapeTable::find`] prefers it. A texture that takes storage
//! over a plane with only a plain shape of its extent makes a storage shape beside it, and the
//! plain shape is promoted (below); until then the two are kept current by rule 1 below, as any
//! two shapes of a plane are: counted while a plane holds both kinds
//! ([`ShapeCounts::order_case`], [`ShapeCounts::order_copies`]). The bound drops a plain shape
//! that a storage shape of its extent supersedes as soon as no texture references it, and a dirty
//! one once a copy out of the cache has taken its write (rule 3, [`ShapeTable::sweep`]).
//!
//! **Promotion.** A plane holds one image of an extent: where a storage shape is made, or found,
//! beside a plain shape of its extent (not a plane shape), the plain shape is promoted, at once
//! where the cache is idle, else owed ([`PROMOTIONS_OWED`]) and made at the first begin of a
//! command buffer that uses the cache once it is (`SurfaceCaches::promote_ready`). Idle is no
//! command buffer begun and not finished that uses the cache, no copy of it deferred, and every
//! committed one that used it ended on the GPU (its queue's end event past its mark): then no
//! work in flight reads a view of the plain image, and none encoded against it runs later, as
//! every command buffer begun later is encoded after the promotion. A begin that finds the
//! promotion owed with only committed users not ended waits for them on the CPU, with the lock
//! let go, at most [`PROMOTION_WAIT`], counted with its time ([`PROMOTION_WAITS`],
//! [`PROMOTION_WAIT_NS`]), once a plane for the cache's life, so never a wait a frame: a begin
//! past that wait encodes as before, and a later one that finds the cache idle promotes, with
//! no wait ([`PROMOTION_OWED_NS`], how long it was owed). The wait is for rt's rule: the retarget
//! places a view at an index another holds, which no work in flight may read then
//! (`reims_vgpu_vulkan::rt_platform::texture`'s "Retargets"), and a committed user reads the
//! texture through its index as it runs. A block a display holds is not idle either ("A surface
//! the display holds").
//! The promotion copies the plain image into the storage image where the storage shape owes its
//! fill and the plain one does not, on the transfer queue as a fill is, which every later use
//! waits for on the GPU ([`PROMOTION_BYTES`]): a copy between textures of one pixel format, into
//! a view of the storage image in the plain image's format where the two differ
//! (`super::promotion_target`), never a copy between two formats. Metal's texture copy takes one
//! format on both sides (its header: "The source and destination pixel format must be
//! identical"), and a copy between two formats of one texel's size is undefined across Macs: a UHD
//! 630 completes it and leaves the destination unwritten, an M3's validation stops it, a 5300M
//! copies the bytes (macOS 26.7.1 and 27.0.1, measured), and metal2vulkan-runtime refuses it
//! (`Refusal::TextureCopyMismatch`). A storage image is of the Unknown usage, which Metal views in
//! any colour format of its texel's size, or moved in place with `PixelFormatView` where the plain
//! shape it would promote is in another format ([`ShapeTable::view_formats`]), so the view is made
//! for every pair of formats a promotion meets; makes each view of the plain image a view of the
//! storage image at its own resource index, its object, index and `gpuResourceID` unchanged
//! (`Texture::retarget_views`); and drops the plain shape, whose references the storage shape
//! takes ([`ShapeTable::promote`]): each names the storage shape from then on, and the storage
//! shape holds the plain one's write, dirty where it was. The plain image goes once no texture
//! made over it before the promotion lives: each such texture's view keeps the plain image's
//! memory for its own life, as a read of its texture another thread began before the retarget
//! may still use it (`reims_vgpu_vulkan::rt_platform::texture`'s "Retargets"). Till then the
//! storage shape holds the image and counts its bytes with its own, so the caches' bytes fall
//! as it goes: at the next begin that uses the cache, or with the storage shape
//! ([`ShapeTable::let_go_of_held`]). A refused copy or retarget leaves both
//! shapes, counted ([`PROMOTIONS_REFUSED`]). While the process records
//! (`reims_vgpu_vulkan::recorder`), whose stream holds no retarget, none is asked: the two shapes
//! stay, rule 1 keeping them current in the stream as it does without promotions, counted
//! ([`PROMOTIONS_UNRECORDED`]). A cache keeps the extents of its last
//! [`PROMOTED_KEPT`] promotions, and a plain texture of one of them made later takes the storage
//! shape of its extent at once ([`PROMOTED_AT_MAKE`]): the plane takes no plain image again while
//! the cache keeps the mark, nor a promotion.
//!
//! **A surface the display holds.** The display reads a presented surface through a view of its
//! own of the guest's texture (`crate::graphics::ShownView`), which a retarget moves with the
//! texture's, and its draws are no users of the cache: the window's and the host's reads'. The
//! guest writes the surface again once a draw of it is scheduled, so a begin that uses the cache
//! may find it otherwise idle with such a draw still running, which reads the view through the
//! index the retarget would place it at; and a draw waits for no copy on the GPU, so one of a
//! surface moved while it shows could come before the copy into its new image, whose commit
//! waits until the caches' lock is let go of. So no image of a block a display holds is moved, by
//! a promotion, a move in place or one to an image of more usage: from a present's take until the
//! display shows another and each draw of it has finished (`crate::graphics::DisplayHold`). A
//! promotion stays owed and a move in place is looked at again, each at the next begin
//! that uses the cache, counted a begin ([`MOVES_SHOWN`]); a texture an in-place image does not
//! take lies over the buffer, counted ([`WIDENED_UNSHAPED`]). A compositor that draws into a few
//! surfaces in turn begins one the display has let go of, so it is made within a few of its
//! frames. A present holds its block before it looks at the cache for its fill, and waits there
//! for the copy of a move made before (`SurfaceCaches::last_move`).
//!
//! **Every image an entry holds is current over its whole extent.** Three rules keep it so:
//! - a new shape takes the buffer's bytes before anything reads it, once the dirty shapes are
//!   copied into the buffer (rule 2);
//! - a shape is dirty once written since it was last copied into the buffer, and a copy of the
//!   buffer into the pages first copies every dirty shape's whole extent into the buffer; a dirty
//!   shape is not dropped until such a copy (rule 3; dirty shapes agree where they overlap, so
//!   their order is free);
//! - a write through one shape is copied, at the end of the encoder that may have written it,
//!   into each other shape of its plane that a live guest texture references or that holds a
//!   write of its own, and the plane's other shapes are dropped (rule 1, [`copy_overlaps`]): the
//!   next encoder reads the write through any texture over the plane, as the Macs' next encoders
//!   read a write made through another texture over the same memory
//!   (docs/graphics-kext/dgpu-oracle.md, Q37). Every two shapes of a plane overlap from its first
//!   texel ([`ShapeKey::overlap`]).
//!
//! **Two shapes of one plane written in one encoder** cannot be ordered: Metal writes the plane's
//! one memory through both in the order the GPU runs the writes, and the shapes' images hold
//! them apart until the encoder ends. Such an encoder is refused ([`UNORDERED_WRITES`], counted
//! and logged once), and the shape the walk noted last is taken as the plane's write.
//!
//! **Dirty.** A command buffer's walk notes each shape a use may write: a blit's destination, a
//! render pass's attachment or resolve texture, a texture bound at a slot that a pipeline bound
//! with it may write (its access in the function's interface write or read-write, not read or
//! sample), and, outside a blit encoder, a texture whose usage lets a shader write it where no
//! interface is at hand (a pipeline that answers none, a use through an argument buffer),
//! counted ([`ShapeCounts::usage_writes`]). It holds each, so the bound keeps it, until the
//! buffer's finish marks it dirty; where the buffer was counted behind a deferred copy of the
//! cache, once that copy is made, as the buffer's write follows it
//! (`SurfaceCaches::shapes_written`). Every copy of the buffer into the pages (a download, a
//! release, a block named again) copies the dirty shapes into the buffer first, in
//! its own command buffer, after the same command buffers; they are clean once it is committed
//! ([`write_back`], [`ShapeTable::written_back`]). A write the walk does not see, through an
//! argument buffer with no use named (a texture a residency set holds, which the bundle names
//! written where a draw or dispatch may write a texture through an argument buffer), is taken as
//! the block's storage shape's where the block has one alone and the walk named none of its
//! views, as only a texture that takes storage is a shader's to write, and the walk judged the
//! access of each view it named: it is marked dirty, and the other shapes of its plane owe a
//! fill from the buffer, which takes it first ([`ShapeTable::take_unseen`], counted
//! [`ShapeCounts::unseen_taken`]). With no storage shape or several, the write is no shape's:
//! counted ([`ShapeCounts::unseen`]), and no shape is marked for it.
//!
//! **Video.** A command buffer whose work is video alone reads and writes the buffer, where its
//! decodes land their pictures and its encodes read their sources, not the shapes' images: the
//! dirty shapes are copied into the buffer before it runs, by a fill of the shapes
//! (`SurfaceCaches::before_one`), and where it may write the cache every shape owes a fill from
//! the buffer after it, its own write lost, as the decode writes its planes whole
//! ([`ShapeTable::owe_all`], counted [`ShapeCounts::video_owed`]). A command buffer of video and
//! other work writes the buffer unseen.
//!
//! **Textures over the buffer.** A guest texture that takes no shape (its format is no shape's,
//! [`texel_bytes`], or the platform refused its shape's image or view), a view of one, or one
//! made over the buffer, lies over the cache's buffer itself. Each holds
//! its cache while it lives (`super::Unshaped`), and while one lives the buffer is kept as
//! current as the shapes, so a read through it sees the shapes' writes and the shapes see a
//! write through it, as the Macs' next encoders read a write made through another texture over
//! the same memory (docs/graphics-kext/dgpu-oracle.md, Q37): a command buffer that uses the cache
//! has its dirty shapes copied into the buffer before it runs, as a video one does
//! (`SurfaceCaches::before_one`); at the end of each encoder that may have written a shape, rule
//! 1's copy puts the shape's whole extent into the buffer, whether or not another shape takes it
//! ([`copy_overlaps`], counted [`ShapeCounts::unshaped_out`]); and at the end of each encoder
//! that may have written the buffer through such a texture (a blit's destination, a render
//! pass's attachment, or, outside a blit encoder, one whose usage lets a shader write it), every
//! shape over the bytes it covers that a guest texture references, or that holds a write of its
//! own, takes them from the buffer, after those copies, and the others go
//! (`SurfaceCaches::take_unshaped_write`, counted [`ShapeCounts::unshaped_in`]). A shape and such
//! a texture written in one encoder keep the shape's write where both wrote. The copies cost
//! only a cache a texture over its buffer holds; a shape written so is still marked dirty, and
//! the next command buffer's begin copies it into the buffer again.
//!
//! **Fills.** A new shape owes its fill from the buffer. The first use of the surface, or present
//! of it, that finds a shape owing one makes a fill of the shapes alone on the transfer queue,
//! after the command buffers that used the cache, which copies the dirty shapes into the buffer
//! and then the buffer into the shapes that owe it (`SurfaceCaches::fill_shapes`). Behind command
//! buffers not finished it is asked of them as a fill of the cache is, and made in the last one's
//! finish, once their walks' shapes are marked; the uses counted after it wait for it on the GPU
//! either way. A fill of the buffer from the pages (a newer CPU generation, a recovery, a block
//! named again) refills every shape from the buffer, and the CPU's bytes win over the GPU's
//! unwritten-back ones, as they win over the buffer's. Where the buffer holds no memory, that
//! fill copies the pages straight into every shape instead, and while the buffer lacks the pages
//! after it, a fill of the shapes alone copies them straight into the new shapes, where no shape
//! holds a write the buffer lacks ([`fill_from`]; `super::SurfaceCaches`'s "Straight fills"):
//! one GPU copy of a shape's bytes, not one into the buffer and one out of it.
//!
//! **Placed images.** A new shape's image is made by the platform, which clears it. Where the
//! platform places images (`ApiPlatform::PLACED_SHAPE_IMAGES`) and no command buffer begun and
//! not finished uses the cache and no copy of it waits, its image is placed instead
//! (`ApiPlatform::placed_shape_image`), in memory whose bytes are as they were, and filled at
//! its make, before the shape is answered (`super::Caches::placed_shape`). A shape that fill left
//! owing goes, its image with it, and the shape is made again with the platform's own image:
//! counted by cause ([`UNPLACED_BUSY`], [`UNPLACED_UNFILLED`]). Nothing reads a placed image's
//! bytes before the fill wrote them: every use of the cache waits for its last fill.
//!
//! **Zeros.** A cache's buffer whose memory is not made yet (`super::SurfaceCaches`'s "Deferred
//! memory") reads zero, as a new IOSurface's bytes do: every copy into it makes its memory first.
//! While it holds none, no fill went straight into the shapes (whose new shapes take the pages'
//! bytes, "Fills"), and no shape holds a write the buffer lacks, a fill from it would copy
//! zeros, and a shape on the platform's own image, which the platform cleared at its make
//! ([`Shape::cleared`]), holds them already: its fill is taken as made, with no copy, and the
//! buffer's memory is left unmade (`SurfaceCaches::fill_shapes`), counted ([`ZERO_TAKEN`]). The
//! guest reads the same zeros either way. A placed image holds its memory's bytes as they were,
//! so it is never taken so: its fill makes the buffer's memory and copies its zeros, as before;
//! and so does a plane shape's, whose image is its surface's plane, which holds undefined bytes
//! at its make ("Plane shapes"), but where the fill may clear: a fill of the planes made while
//! the buffer holds no memory (`super::exported`). Then each plane takes its zeros from a render
//! pass that clears its image to 0.0, its samples' bytes of zeros, with no source and the
//! cache's buffer's memory left unmade ([`fill_clears`], counted in
//! [`ShapeCounts::zero_cleared`]). A fill that owes any other
//! shape too, which may not take a clear ([`clears_fit`]), makes the buffer's memory and copies
//! its zeros, as before.
//! Where the cache would hold zeros so, a new shape is not placed: the platform's own image takes
//! its zeros from the platform's clear, with no block taken for the buffer nor a copy
//! (`super::Caches::shape`), counted ([`UNPLACED_ZEROS`]).
//!
//! Placing trades the platform's clears for takes of blocks. Measured on rt on a Radeon 780M
//! (RADV), a desktop and 3D-scene boot (11-19), against the same boot with the platform's own
//! images: 397 new shapes were placed (1164 MiB), none fell back; rt cleared 1408 textures
//! (652 MiB) where it had cleared 1993 (1721 MiB), 1069 MiB less; and rt's takes of blocks rose
//! from 45 calls (3.64 GiB) to 76 (4.39 GiB), 31 more and 0.75 GiB more taken, the longest call
//! 45.7 ms where it had been 27.5 ms (rt's allocation, `rt-diag allocation sites`). The trade
//! is taken: a clear is the GPU's work on every new shape's image, before the guest's own, and
//! placing does 1069 MiB less of it; the longer takes are rt's allocation of its blocks, which
//! keeping blocks ahead of their takes is rt's to shorten.
//!
//! **In place.** Where the platform makes a shape's image in place over its surface's pages
//! (`ApiPlatform::shapes_in_place`), a new shape asks for one first
//! (`ApiPlatform::shape_image_in_place`, `super::Caches::shape`): a texture over a buffer over the
//! host's import of the block's pages, at the shape's place and pitch, whose texels are the pages'
//! bytes, read and written there by every use with no copy. The block's import is made at its first
//! such ask, from the pages' runs in the guest's RAM, and kept while one of its shapes lies in
//! place ([`Shape::in_place`]). The image is made of the usage the texture that makes the shape
//! declares, not its kind's, as a linear image over memory takes fewer usages than an image of
//! the platform's own (on KosmicKrisp, no render target): a later texture of the shape whose
//! usage, or format outside the image's own and its sRGB sibling, the image does not take moves
//! the shape to an image of its kind's usage, the platform's own, its views moved there as at a
//! promotion ("Promotion"), the in-place image copied into it where the shape owes no fill from
//! the buffer, and the fill owed by the new image where it does, counted ([`MOVED_WIDENED`]);
//! where a command buffer begun and not finished uses the cache, the texture lies over the
//! buffer instead, counted ([`WIDENED_UNSHAPED`]). A shape is made in place only where its image
//! would hold all the cache holds and nothing would race the guest's CPU over the pages: the
//! cache has no carried pages, no texture over its buffer
//! and no video of the host's; no
//! shape holds a write the pages lack and the buffer holds no byte they lack; and the surface's
//! CPU generation is settled, either never moved by a read-write lock (0) or seen unlocked by a
//! use's `RGFX_SURFACE_USE_REFILL` at that generation (`SurfaceCaches`'s `settle`); and, where the
//! make copies the pages' bytes out and back ("The hold"), no CPU lock may be held at that
//! generation still, as its refill record in the block's header tells (`super::may_be_locked`): one
//! the guest held as it cached the block moved no generation, and of two locks held at once the
//! first one's unlock carries the flag. Anywhere else,
//! and where the platform refuses (its why), the shape takes the platform's own image as before,
//! counted by why ([`IN_PLACE_REFUSED`]), and keeps the why. One refused for a why of the
//! caches' that may pass ([`MOVABLE`]) moves in place once it has, as a deferred surface's shapes
//! made before the CPU's first lock named its pages do: at the first begin of a command buffer that
//! uses its cache once its copies have cost as much as the move ("What a move costs"), as a
//! promotion is made, where the cache is idle ("Promotion"), the generation settled and the cache
//! holding nothing the pages lack, so the pages hold every byte its image holds, an image in place
//! is made over them of its textures' usages together, its views made that image's with no copy,
//! and its own image
//! held as a promoted plain image is, counted ([`MOVED_IN_PLACE`]). A guest's write to the pages
//! after the shape's last copy moves the generation, which stays unsettled until a use carrying
//! `RGFX_SURFACE_USE_REFILL` shows its unlock: that use's begin settles it before its moves, so
//! the shape moves there, its image in place over the pages that hold the write, with no fill. A
//! begin moves nothing of a block whose header holds a generation other than its use's: a
//! read-write lock taken since moved it, and the guest may hold it still, writing the pages. A
//! GPU's write marks the shape dirty until a copy out takes it. A move the platform refuses
//! leaves the shape on its own image for good, counted by why ([`MOVED_IN_PLACE_REFUSED`]), as
//! does a refused retarget of its views (`retarget`). The move's image is made so that Metal
//! views it as each of the shape's textures, whose formats are kept with their usages
//! ([`ShapeTable::formats`]): Metal
//! views an image whose usage is neither Unknown nor holds `PixelFormatView` in its own format and
//! its sRGB sibling alone, and one that does in the colour formats of its texel's size, so the
//! image takes `PixelFormatView` beside the textures' usages where one is in another such format,
//! as Metal makes each texture over an IOSurface in its own format whatever its usage
//! (`super::surface_shapes`'s `move_usage`); a shape Metal views no image of its format so as each
//! of is declined as `retarget` before the platform is asked for the image or its views. A move
//! whose cache changed while its image was made, the lock let go of, or whose shape a texture of
//! a usage the image lacks, `PixelFormatView` for another format among them, was made over
//! meanwhile, lets the image go and is tried again at a later begin, at most [`MOVE_TRIES`]
//! times, then refused as `raced`, counted ([`MOVED_IN_PLACE_RACED`]): a shape's image in place
//! is made once at its make, or at its moves' few tries, never once a frame. A begin makes at
//! most [`MOVES_A_BEGIN`] a block. A straight download of a shape not in place is counted by the why
//! its make was refused for ([`DOWNLOADS_REFUSED`]). A refusal that holds for every buffer of a
//! kind of memory (`InPlaceRefused::memory`: on rt, the causes that come from the descriptor and
//! that kind alone, which rt's `Buffer::texture_copy_cause` names) is kept by the image's pixel
//! format, usage, width and height and that kind, where it is the kind every import of the pages
//! lies in (`ApiPlatform::pages_memory_kind`), and so is one that holds at the shape's pitch
//! beside them (`InPlaceRefused::bytes_per_row`: on rt, `pitch`), by the pitch too: a later make
//! or move of that descriptor, at that pitch, is refused for the same why before any import of
//! the pages, counted by why and among the refusals so known ([`IN_PLACE_KNOWN_REFUSALS`]). The
//! caches keep [`KNOWN_REFUSALS`] of them, the oldest going first. Any other make or move over a
//! block whose pages have no import yet asks the platform, before it imports them, whether it
//! would refuse the image (`ApiPlatform::shape_image_refused`): one it would is refused there,
//! with no import made to be freed unused, and what is kept of the refusal is as above, the
//! rest, which depends on the place or the block, asked at each make. One not refused so has its
//! pages imported under the hold ("The hold"), which refuses it before the import too; one the
//! hold refuses past the import leaves the import to its shape's move, kept while the cache has a
//! shape. The make's time is counted, a move's among them ([`IN_PLACE_MAKE_NS`]).
//!
//! **What a move costs.** Where a make in place copies the pages' bytes out and back ("The hold"),
//! it waits for the GPU's work before it and nothing else goes to the GPU meanwhile: a guest sees
//! frames late by it, however small the shape. The copies a move saves are the shape's fills from
//! the pages and its copies out into them, one of each for a CPU and a GPU that write a surface by
//! turns, and no more of either once nothing writes it. So a shape moves there only once its copies
//! ([`ShapeTable::copied`]) have taken as long, the GPU's time and the host's CPU's together where
//! the copies are staged, as the makes that made an image took at the mean
//! (`SurfaceCaches::move_price`): one whose copies go on moves after about as much time in them as
//! the move costs, so the two together cost at most about twice the cheaper of them, and one that
//! is copied a few times never does. Until a make has made an image none has a price, and the first
//! move is made at once. A new shape's own make in place asks no price, as its image is made then
//! either way. Where the platform gives a copy's command buffer no GPU times, what its shapes'
//! copies cost is not known, and they move at the first begin that may, as does every shape where a
//! make copies nothing back, so that a move costs no such wait.
//!
//! **The hold.** On rt, over host memory's import on a device of one memory, a make in place
//! copies the bytes under its image out, moves the image home and copies them back, in a
//! submission it waits for before it returns: a write to those pages inside that span is lost,
//! one before it or after the return kept, as Metal touches no byte at a texture's make. The make
//! runs the caches' fence around the span (`HoldFence`, rt's `RestoreFence`), which keeps the
//! span's writers out. The caches run it around the import of the pages as well
//! (`super::Caches::import_under_hold`), where they know before it that the make copies so: on
//! Windows an import by the pages' pointer writes the first byte of a page back as it found it
//! (**measured** on an Intel GPU there: a store made to that byte during the import call is lost,
//! at the call alone and at no later step of the import's life, and an import of pages imported
//! already does it again, so each import runs under the hold). The pages' view is mapped before
//! that span, as the mapping touches no byte of them, and the import's span and the make's are
//! two, a lock that waited going on between them. The writers it keeps out:
//! - the guest's CPU, through the block's hold word (in the cached block's own part, which no
//!   process maps, `RGFX_SURFACE_HOLD_ROOM` bytes before its runs: `Caches::note_hold_word`),
//!   where its driver took `RGFX_FEATURE_EXT_SURFACE_HOLD`: the fence raises the word, then, after
//!   a full fence, reads the surface's CPU generation and refill record, and refuses the make as
//!   `unsettled` where a read-write lock moved the generation since the make was decided, or may
//!   be held at it, as one so held passed the word before it was raised; a read-write lock
//!   stores the generation, then, after a full fence, reads the word, and while it is raised sets
//!   `RGFX_SURFACE_HOLD_WAITED` and waits, so one of the two sees the other's write. The fence
//!   lowers the word once the bytes are back, and where a lock waited, posts
//!   `RGFX_EVT_SURFACE_HOLD_LOWERED`, whose vector wakes it. Counted: the spans, their time in
//!   all and the longest, the platform's from the raise to the fence's second call, the fence's
//!   own time in its two calls, its waits for the caches' lock among it (no staged fill reads
//!   its pages under that lock), in all and the longest,
//!   those a lock waited on, and the refusals ([`HOLD_SPANS`], [`HOLD_SPAN_NS`],
//!   [`HOLD_SPAN_NS_MOST`], [`HOLD_FENCE_NS`], [`HOLD_FENCE_NS_MOST`], [`HOLD_WAITED`],
//!   [`HOLD_UNSETTLED`]); and apart, the imports' spans, their time in all and the longest
//!   ([`HOLD_IMPORTS`], [`HOLD_IMPORT_NS`], [`HOLD_IMPORT_NS_MOST`]);
//! - the device's own writers and readers of the pages: the fence refuses the make as `busy`
//!   where a command buffer begun and not finished uses the cache, a committed one has not ended
//!   on the GPU, a copy of the cache waits for command buffers, a copy into its pages or a fill
//!   out of them is in flight, the pages lack a byte the cache holds (a write that ended since
//!   the make was decided), which a download inside the span would copy into them, or the block was
//!   named again over other pages since the make was decided, so the guest has the old ones back
//!   and the word raised is another surface's ([`HOLD_BUSY`]).
//!   It is `busy` too where a process has a no-copy buffer over memory of the surface's (a pages
//!   block with a page of it, imported on its own) and a command buffer committed and not
//!   completed, whatever that names, as its shaders may write the pages through that import
//!   (`super::WrittenOver`): an import on Windows undoes the GPU's writes to the first byte of a
//!   page through an earlier import of it as it does the CPU's (**measured** on an Intel GPU
//!   there: 63 such bytes lost in 5,192 rounds, none in 5,288 without the second import), and so
//!   do the make's own copies anywhere under the image. Nothing waits: the shape moves once the
//!   process has no work out at a begin, and stays on the platform's own image while it always
//!   has. A buffer such a process commits inside the span is not kept out.
//!   Else the block is marked made until the span ends, and a begin that uses it (a use it
//!   names, a block its work reaches, a present's fill) waits for that before it counts the use
//!   or fills the cache, at most `HOLD_BEGIN_BOUND`, and a `SURFACE_PAGES` naming the block again
//!   before it is carried out, 10 s at most, counted ([`HOLD_BEGIN_WAITS`],
//!   [`HOLD_BEGIN_WAIT_NS`], past the bound [`HOLD_BEGIN_WAITS_GAVE_UP`]). The answer of the
//!   block's `BLOCK_RELEASE`, at which the guest takes the pages back, waits for the span's end
//!   however long that takes, given then by the make's thread, no thread waiting for it (counted
//!   among [`HOLD_BEGIN_WAITS`], with no time).
//!   A video landing runs in a command buffer, which the wait holds back; a download finds
//!   nothing to copy, as a block free of all of those holds no write the pages lack.
//!
//! Both refusals may pass ([`MOVABLE`]): the shape takes the platform's own image and moves in
//! place at a later begin, a move so refused tried again as one that raced. Where the guest's
//! driver did not take the hold, or the block has no hold word, a make that would copy the bytes
//! out and back is declined as `no-lock-hold` and the shape takes the platform's own image for good: before any import where
//! every import of the pages lies in host memory (`ApiPlatform::pages_memory_kind`, off Linux),
//! and on Linux once a make over the block's import ran the fence. The hold does not see a write
//! to the pages inside the span by a guest thread holding no read-write lock, nor one by anything
//! but the guest's CPUs (another device's DMA): such a write is lost, where a Mac keeps it. A
//! read-only lock waits for nothing, so a read under it inside the span may see the bytes rt
//! leaves undefined there.
//!
//! An in-place shape's image is the pages: a fill from the pages passes it by, as it holds them
//! already, a copy of the buffer into the pages leaves it holding the buffer's bytes, owing no
//! fill from the buffer, and a write through it is in the pages, so no download, synchronize or
//! write-back copies it. At the end of the command buffer that wrote it, its cache's buffer lacks
//! the pages (`super::SurfaceCache`'s `lacks`), so a copy through the buffer takes them first
//! ("Straight fills"), counted ([`IN_PLACE_WRITES`]); where the buffer holds bytes the pages lack
//! then, the shape is marked dirty instead, as any shape, and its write goes into the buffer
//! before the buffer goes into the pages, counted ([`IN_PLACE_DIRTY`]). The guest's lock that
//! follows a GPU write waits for that write's command buffer, as for any (Decided 14). A fill from
//! the buffer that a shape owes (a write the buffer took, rule 1's and the video's) copies into
//! the image, so into the pages, as a GPU's write lands in a Mac's surface. Rule 1 and the
//! promotions treat an in-place image as any. A staged copy into the pages (a download's, a
//! release's, a synchronize's, `super::SurfaceCache`'s `past_in_place`) moves none of the rows of
//! a shape in place that owes no fill, which hold their bytes already: its CPU copy lands once the
//! GPU's copy has ended, and a write through the image after that would otherwise be undone by it.
//!
//! **Plane shapes.** A cache of a two-plane surface the host's video writes keeps its planes in
//! a surface the platform exports (`super::exported`): each plane's whole extent is a plane
//! shape, its image the surface's plane, made with `ShaderWrite` and `PixelFormatView`, so a
//! guest texture over the plane in another format of the texel's size (an `R8Uint` over an
//! `R8Unorm` plane) is a view of it, and so is one over the plane whole that takes storage
//! declaring `ShaderWrite` and no use the plane's image lacks (`ShapeTable::find_plane`, on Unix;
//! `super::exported`, "Writes"), where the cache holds no storage shape of the plane's extent:
//! such a texture makes no storage shape beside the plane, and its writes need no copy between
//! two. One that declares `ShaderAtomic` or the Unknown usage takes the storage shape. The
//! host's video writes its pictures into those images through the surface's memory: a video
//! command buffer whose decodes land there leaves the plane shapes holding the picture and
//! every other shape owing a fill ([`ShapeTable::owe_but_planes`]), and, while the cache's
//! buffer is a copy of its own, the plane shapes dirty, so the copies out and the fills of the
//! others take the picture from them (rule 3). The bound never drops a plane shape, referenced
//! or not, and rule 1 copies a write through another shape of the plane into it. The surface's
//! memory holds undefined bytes at its make, and the planes owe their fill from the buffer, as
//! any new shape does: a decode that takes a new cache's first fill as met, the buffer holding
//! its make's zeros, takes their fills as met too ([`ShapeTable::take_plane_fills`], counted in
//! [`ShapeCounts::plane_fills_taken`]), as its picture lands over the planes whole, the host's
//! video zeroing what a picture short of them does not write (`super::exported`); any other use
//! fills them as it fills any shape, by a clear to zeros where the buffer holds no memory yet
//! ("Zeros"). A CPU lock of the surface never reads the surface's memory beside the planes'
//! texels (each row's padding, and the rows of room below): a fill and a write-back move the
//! shapes' texels alone, and a copy out of a cache of a surface the kext laid out moves its
//! planes' texels alone (`super::SurfaceCache`'s `texels`), so those bytes of the pages stay as
//! the guest's CPU wrote them, a new IOSurface's zeros. On Windows the planes lie over Direct3D
//! 11 textures that the pictures are drawn into, the textures cleared to zeros wherever the
//! picture's draw does not write them once a decode took the planes' fills as met
//! (`super::exported`). Such a drawn plane is rt's import of its texture, which takes the uses
//! the texture's bind flags give and lists no view format but the texture's element format, the
//! image's and the image's sRGB sibling: a texture over it in the image's format or that
//! sibling is a view of it, and one in any other format takes the storage shape of its extent
//! instead, as one over a plain shape does ("The shape"), counted by its formats
//! ([`DRAWN_FORMAT_STORAGE`], docs/video/bugs.md D26), so rt is never asked a view it refuses.
//! A drawn plane takes no storage use either, so a texture that writes it takes the storage
//! shape of its extent too (docs/video/bugs.md D31). Rule 1 and the fills keep that shape
//! current with the plane, so the guest reads the same pixels through it, at a copy's cost.
//!
//! **References.** Each guest texture over a shape, and each guest view of one, holds a
//! [`ShapeRef`] in its decoder entry; the count of those is the shape's reference count, so every
//! way an entry goes (its destroy, its id made again, its context's close, the device's reset)
//! drops a reference with no lock and no message. The guest's release of a texture moves no byte.
//!
//! **The bound.** An entry keeps every referenced shape and, of its unreferenced ones, the
//! [`UNREFERENCED_KEPT`] most recently used ([`ShapeTable::sweep`]), as long as each was used
//! within [`UNREFERENCED_FOR`]: each new shape, of any entry, and the first use of any shape a
//! period after the rule's last pass take out every entry's unreferenced shapes unused for longer
//! ([`ShapeTable::age_out`]; `SurfaceCaches`'s `tick_shapes`), so a cache whose textures all
//! went gives its images back while the guest goes on using other shapes. The device runs the
//! same pass on a timer too (`AgeTimer`, `SurfaceCaches`'s `age_on_timer`), on a thread of its
//! own, once the oldest shape that waits for the rule has aged, so they go back while the guest
//! uses no surface as well: a shape comes to wait as its last reference goes or, unreferenced,
//! as it is made clean ([`Shape::clean`]), and tells the timer so ([`Idle`]), which wakes once
//! at each age and never while no shape waits. The shapes' clock is the
//! platform's, in nanoseconds.
//! A shape is used at its make, at a texture made of it, and at each use of its surface while a
//! texture references it ([`ShapeTable::touch`]); a copy into or out of the cache is no use of an
//! unreferenced shape. The shapes' bytes count in the caches' budget
//! ([`super::SurfaceCaches::set_cache_budget`]), which trims unreferenced shapes, least recently
//! used first, and never a referenced one. The same shape made again finds its image and costs
//! nothing; one made again after its image was dropped is counted ([`ShapeTable::insert`]), and
//! of those the ones the age rule took out: what a change of [`UNREFERENCED_KEPT`] or
//! [`UNREFERENCED_FOR`] would move. Such a make costs a new image, placed or the platform's own
//! ("Placed images"), and its fill, a GPU copy of its texels from the cache's buffer, or from
//! the pages where the buffer holds no memory, or none where it would copy zeros ("Zeros").
//!
//! The period is measured. On rt on an M3 Max, an arm64 macOS 27 guest's walk through the
//! desktop, a browser and ten apps (11-21, 7.5 minutes) referenced an unreferenced shape again
//! 2312 times, at gaps since its last use of 18 ms at the median, 57 ms at the 90th percentile
//! and 1.1 s at the 99th. Of the unreferenced shapes that reached an age of 1 s, 1 in 86 was
//! referenced again; of 2 s, 1 in 142; of 10 s, 1 in 364. Run with a period of 2 s, the same
//! walk made again 0.1 to 0.3% of its shapes after their age, and an arm64 macOS 26 guest's cold
//! boot under TCG (11-21), a guest that runs many times slower, 76 of its 551 (13.8%). The period
//! is 10 s, one on every host: 4 of the walk's re-uses came later, which the rule makes again,
//! 10 MiB of fills, and at the walk's end 444 of its 458 unreferenced shapes (1929 MiB) were
//! older.
//!
//! **Formats.** A shape is made for a texture of an ordinary colour format ([`texel_bytes`]). A
//! compressed or 4:2:2 texture reads blocks of texels, a two-plane YCbCr one both of its surface's
//! planes, which Metal makes no view of, and a depth and stencil one takes only one of its aspects
//! from a buffer; such a texture lies over the buffer itself, counted.

use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use reims_vgpu_vulkan::core::platform::blit::{BlitCmd, BlitEncoder as _};
use reims_vgpu_vulkan::core::platform::command::CommandBuffer as _;
use reims_vgpu_vulkan::core::platform::render::{RenderCmd, RenderEncoder as _};
use reims_vgpu_vulkan::core::platform::resource::Texture as _;
use reims_vgpu_vulkan::core::platform::types::{ClearColor, MtlOrigin, MtlSize, PixelFormatInfo};
use reims_vgpu_vulkan::core::platform::values::{AttachmentDesc, RenderPassDesc};
use reims_vgpu_vulkan::core::platform::{Encoded, Platform};
use reims_vgpu_vulkan::core::raise::{OnFault, RaiseResult};

use super::fold;
use reims_vgpu_vulkan::gpu::no_texture::no_view;

/// How many unreferenced shapes an entry keeps, the most recently used (the planner's ruling of
/// 2026-11-19: referenced shapes and 4 more). It bounds what the age rule cannot: the
/// unreferenced shapes one entry gathers inside one period ([`UNREFERENCED_FOR`]), where each
/// texture over the surface at another offset, pitch, extent or texel size is a shape of its own.
pub(crate) const UNREFERENCED_KEPT: usize = 4;

/// How long an unreferenced shape is kept unused (the module doc, "The bound"), one period on
/// every host and GPU.
pub(crate) const UNREFERENCED_FOR: std::time::Duration = std::time::Duration::from_secs(10);

/// The counts' code of a texture over a plain shape in a format that is neither the shape's nor
/// its sRGB sibling, a view of the plain image rt refuses, as Metal's validation refuses a view in
/// another format of a texture without `PixelFormatView` usage: the texture takes the storage
/// shape of its extent instead (the module doc, "The shape").
pub(crate) const FORMAT_STORAGE: &str = "rt-shape-format-storage";

/// The family of the counts' codes of a texture over a drawn plane shape in a format that is
/// neither its image's nor its sRGB sibling, a view of the plane rt refuses, as its import of a
/// Direct3D 11 texture lists no other view format: the texture takes the storage shape of its
/// extent instead (the module doc, "Plane shapes"). Counted by the pair of formats,
/// `rt-shape-drawn-format-storage-<plane's format>-as-<texture's format>`.
pub(crate) const DRAWN_FORMAT_STORAGE: &str = "rt-shape-drawn-format-storage";

/// The counts' codes of shapes made over a plane that held a shape of the other kind, plain or
/// storage, and of rule 1's copies between a plain and a storage shape and their bytes
/// ([`ShapeCounts::order_case`]): in the process's counts line, which the boot reads at its end.
pub(crate) const ORDER_CASE: &str = "rt-shape-order-case";
pub(crate) const ORDER_COPIES: &str = "rt-shape-order-copies";
pub(crate) const ORDER_COPY_BYTES: &str = "rt-shape-order-copy-bytes";

/// The counts' codes of every GPU copy between a cache's buffer and its shapes, and the bytes
/// each moved (its texels, without the rows' padding), in the process's counts line, so that one
/// read of the line, at one moment, gives every such copy of a run: a shape's fill from the
/// buffer, of a new shape or one owing it, or of shapes that take a write made through a texture
/// over the buffer ([`fill_after`]); a dirty shape's write-back into the buffer (rule 3,
/// [`ShapeTable::written_back`], counted as its command buffer is committed); rule 1's copy of a
/// written shape into the buffer, of its texels the plane's other shapes overlap, or of its whole
/// extent while a texture over the buffer lives ([`copy_overlaps`]); and rule 1's copy from the
/// buffer into each other shape ([`copy_overlaps`]), of which those between a plain and a storage
/// shape are [`ORDER_COPIES`] as well. The copies between the buffer and the surface's pages are
/// the caches' own codes (`rt-fills-cache-view`, `rt-downloads-cache-view`).
pub(crate) const FILLS: &str = "rt-shape-fills";
pub(crate) const FILL_BYTES: &str = "rt-shape-fill-bytes";
pub(crate) const WRITTEN_BACK: &str = "rt-shape-written-back";
pub(crate) const WRITTEN_BACK_BYTES: &str = "rt-shape-written-back-bytes";
pub(crate) const OVERLAP_SOURCES: &str = "rt-shape-overlap-sources";
pub(crate) const OVERLAP_SOURCE_BYTES: &str = "rt-shape-overlap-source-bytes";
pub(crate) const WHOLE_OUTS: &str = "rt-shape-whole-outs";
pub(crate) const WHOLE_OUT_BYTES: &str = "rt-shape-whole-out-bytes";
pub(crate) const OVERLAP_COPIES: &str = "rt-shape-overlap-copies";
pub(crate) const OVERLAP_COPY_BYTES: &str = "rt-shape-overlap-copy-bytes";

/// The counts' codes of the dirty shapes a download or a release copied straight into the
/// surface's pages, through the staging pieces the pages take them from, with no
/// write-back into the buffer (`super`'s module doc, "Straight downloads"; [`download_into`],
/// [`ShapeTable::downloaded`]): how many, and their bytes. Not a keeper: the path goes with the
/// batch that lays a Mac's surfaces' shapes in place over their pages, unless another caller is
/// named then.
pub(crate) const DOWNLOADS: &str = "rt-shape-downloads";
pub(crate) const DOWNLOAD_BYTES: &str = "rt-shape-download-bytes";

/// The counts' codes of the promotions (the module doc, "Promotion"): those made, the bytes their
/// copies of a plain image into a storage image moved, those asked while the cache was not idle,
/// the begins that waited for its users on the CPU, the nanoseconds they waited and the longest
/// wait, the nanoseconds the promotions made were owed from their ask and the longest, those
/// whose copy or retarget the platform refused, those not asked while the process records, and
/// the plain textures that took the storage shape of a promoted extent at their make. A `-most`
/// code's count is its longest: each rise of it is counted.
pub(crate) const PROMOTIONS: &str = "rt-shape-promotions";
pub(crate) const PROMOTION_BYTES: &str = "rt-shape-promotion-bytes";
pub(crate) const PROMOTIONS_OWED: &str = "rt-shape-promotions-owed";
pub(crate) const PROMOTION_WAITS: &str = "rt-shape-promotion-waits";
pub(crate) const PROMOTION_WAIT_NS: &str = "rt-shape-promotion-wait-ns";
pub(crate) const PROMOTION_WAIT_NS_MOST: &str = "rt-shape-promotion-wait-ns-most";
pub(crate) const PROMOTION_OWED_NS: &str = "rt-shape-promotion-owed-ns";
pub(crate) const PROMOTION_OWED_NS_MOST: &str = "rt-shape-promotion-owed-ns-most";
pub(crate) const PROMOTIONS_REFUSED: &str = "rt-shape-promotions-refused";
pub(crate) const PROMOTIONS_UNRECORDED: &str = "rt-shape-promotions-unrecorded";
pub(crate) const PROMOTED_AT_MAKE: &str = "rt-shape-promoted-at-make";

/// The counts' code of the begins that left an owed promotion, or a move in place that was due,
/// for a later begin, as a display held the surface (the module doc, "A surface the display
/// holds").
pub(crate) const MOVES_SHOWN: &str = "rt-shape-moves-shown";

/// The counts' code of the textures made over a storage shape a plain shape was promoted into
/// (the module doc, "Promotion"): whether a guest holds its textures over a promoted plane, or
/// makes them again.
pub(crate) const PROMOTED_MAKES: &str = "rt-shape-promoted-makes";

/// The longest a begin waits on the CPU for an owed promotion's committed users to end (the
/// module doc, "Promotion"): half a frame at 60 Hz, once a plane.
pub(crate) const PROMOTION_WAIT: std::time::Duration = std::time::Duration::from_millis(8);

/// How many promoted extents a cache keeps (the module doc, "Promotion"), the latest.
pub(crate) const PROMOTED_KEPT: usize = 8;

/// The counts' codes of shapes made with the platform's own image where it places them (the
/// module doc, "Placed images"): their cache was in use, or the fill at their make left them
/// owing it ([`ShapeCounts::unplaced_busy`], [`ShapeCounts::unplaced_unfilled`]).
pub(crate) const UNPLACED_BUSY: &str = "rt-shape-unplaced-busy";
pub(crate) const UNPLACED_UNFILLED: &str = "rt-shape-unplaced-unfilled";

/// The counts' codes of the zeros (the module doc, "Zeros"): a shape whose fill was taken as made,
/// its cache's buffer holding no memory yet and its image the platform's cleared one
/// ([`ShapeCounts::zero_taken`]); and a shape made with the platform's own image where it places
/// them, as its cache would hold zeros ([`ShapeCounts::unplaced_zeros`]).
pub(crate) const ZERO_TAKEN: &str = "rt-shape-zero-taken";
pub(crate) const UNPLACED_ZEROS: &str = "rt-shape-unplaced-zeros";

/// The counts' code of a command that named a cache's buffer that lacked the pages' bytes its
/// shapes took, with no begin having readied it: straight from the pages, its memory not made
/// (`SurfaceCaches`' module doc, "Straight fills"), or into them, its memory made or not
/// ("Straight downloads"). It is dropped, and its command buffer fails with Metal's internal
/// error, as it would read the zeros of the buffer's memory's make, or the buffer's older bytes,
/// not the pages (`Caches::memory_of`). The bundle never names such a buffer.
pub(crate) const LACKING_NAMED: &str = "rt-shape-lacking-named";

/// The counts' codes of the shapes made in place over their surface's pages, and their bytes
/// (the module doc, "In place").
pub(crate) const IN_PLACE: &str = "rt-shape-in-place";
pub(crate) const IN_PLACE_BYTES: &str = "rt-shape-in-place-bytes";

/// The counts' code of the platform's makes of an image in place, each in nanoseconds, and the
/// longest: what the make's move home costs (the module doc, "In place").
pub(crate) const IN_PLACE_MAKE_NS: &str = "rt-shape-in-place-make-ns";
pub(crate) const IN_PLACE_MAKE_NS_MOST: &str = "rt-shape-in-place-make-ns-most";

/// The counts' codes of the hold (the module doc, "The hold"): the makes in place that copied
/// the pages' bytes out and back under it, their spans' nanoseconds in all and the longest (the
/// platform's: from the raise to the fence's `after`), the fence's own nanoseconds in its two
/// calls in all and the longest (what they wait on: the caches' lock, in each, held by another
/// thread's work under it, which reads no staged fill's pages there, as each read is made with
/// the lock let go of; the first lets the lock go and commits no other thread's copies), and
/// those a CPU lock waited on; the makes it refused as a CPU lock had moved the surface's
/// generation, or could be held at it, once the hold word was raised, and as the cache was in use
/// or a copy of its pages in flight;
/// the begins, releases and namings of pages again that waited for a make over the pages of a
/// block they name, their waits' nanoseconds in all, and those that went on past the bound.
pub(crate) const HOLD_SPANS: &str = "rt-shape-hold-spans";
pub(crate) const HOLD_SPAN_NS: &str = "rt-shape-hold-span-ns";
pub(crate) const HOLD_SPAN_NS_MOST: &str = "rt-shape-hold-span-ns-most";
pub(crate) const HOLD_FENCE_NS: &str = "rt-shape-hold-fence-ns";
pub(crate) const HOLD_FENCE_NS_MOST: &str = "rt-shape-hold-fence-ns-most";
pub(crate) const HOLD_WAITED: &str = "rt-shape-hold-waited";
pub(crate) const HOLD_UNSETTLED: &str = "rt-shape-hold-unsettled";
pub(crate) const HOLD_BUSY: &str = "rt-shape-hold-busy";
pub(crate) const HOLD_BEGIN_WAITS: &str = "rt-shape-hold-begin-waits";
pub(crate) const HOLD_BEGIN_WAIT_NS: &str = "rt-shape-hold-begin-wait-ns";
pub(crate) const HOLD_BEGIN_WAITS_GAVE_UP: &str = "rt-shape-hold-begin-waits-gave-up";

/// The counts' codes of the imports of a surface's pages made under the hold, for an image in place
/// whose make copies the pages' bytes out and back (the module doc, "The hold"), their spans'
/// nanoseconds in all, each from the raise to the import's return, and the longest: how long a CPU
/// lock may wait for one.
pub(crate) const HOLD_IMPORTS: &str = "rt-shape-hold-imports";
pub(crate) const HOLD_IMPORT_NS: &str = "rt-shape-hold-import-ns";
pub(crate) const HOLD_IMPORT_NS_MOST: &str = "rt-shape-hold-import-ns-most";

/// The counts' code of the cached blocks named, where the guest's driver took the hold, with no
/// room for a hold word before their runs (`Caches::note_hold_word`): their makes in place that
/// would copy the pages' bytes out and back are declined (`no-lock-hold`). The kexts give every
/// block in place the room, so it stays 0.
pub(crate) const HOLD_NO_WORD: &str = "rt-shape-hold-no-word";

/// The prefix of the counts' codes of the shapes not made in place, a code a why
/// (`rt-shape-in-place-refused-<why>`): the platform's own whys, and the caches' (the module
/// doc, "In place").
pub(crate) const IN_PLACE_REFUSED: &str = "rt-shape-in-place-refused";

/// The counts' code of the writes through an in-place shape the pages took with no copy, its
/// cache's buffer then lacking them; and of those kept dirty instead, as the buffer held bytes
/// the pages lacked (the module doc, "In place").
pub(crate) const IN_PLACE_WRITES: &str = "rt-shape-in-place-writes";
pub(crate) const IN_PLACE_DIRTY: &str = "rt-shape-in-place-dirty";

/// The counts' code of the in-place shapes moved to an image of their kind's usage for a texture
/// their image does not take, and of those textures that lay over the buffer instead, as the
/// cache was in use (the module doc, "In place").
pub(crate) const MOVED_WIDENED: &str = "rt-shape-moved-widened";
pub(crate) const WIDENED_UNSHAPED: &str = "rt-shape-widened-unshaped";

/// The counts' code of the shapes made before they could lie in place over their pages that
/// moved there later, and their bytes (the module doc, "In place"); and the prefix of the codes
/// of the moves the platform refused, a code a why (`rt-shape-moved-in-place-refused-<why>`).
pub(crate) const MOVED_IN_PLACE: &str = "rt-shape-moved-in-place";
pub(crate) const MOVED_IN_PLACE_BYTES: &str = "rt-shape-moved-in-place-bytes";
pub(crate) const MOVED_IN_PLACE_REFUSED: &str = "rt-shape-moved-in-place-refused";

/// The counts' code of the moves in place whose cache changed while their image was made, let
/// go of (the module doc, "In place"); a shape's move is tried [`MOVE_TRIES`] times at most.
pub(crate) const MOVED_IN_PLACE_RACED: &str = "rt-shape-moved-in-place-raced";

/// The counts' code of the makes and moves in place refused before an import of the pages, for a
/// why the platform gave an image of the same descriptor over the same kind of memory, which
/// holds for every buffer of that kind at every place, or at the image's pitch (the module doc,
/// "In place"); each counted under its why too.
pub(crate) const IN_PLACE_KNOWN_REFUSALS: &str = "rt-shape-in-place-known-refusals";

/// The descriptors whose refusal in place the caches keep, with the kind of memory, the pitch
/// where the refusal holds at that alone, and the why
/// (the module doc, "In place"): past it the oldest goes, and a make of its descriptor asks the
/// platform again.
pub(crate) const KNOWN_REFUSALS: usize = 64;

/// The tries of a shape's move in place whose cache changed while its image was made, after
/// which it keeps its own image for good, refused as `raced` (the module doc, "In place"): so
/// no shape's move makes an image a frame.
pub(crate) const MOVE_TRIES: u8 = 3;

/// The prefix of the counts' codes of the straight downloads of shapes not in place, by the why
/// their make was not (`rt-shape-downloads-refused-<why>`; the module doc, "In place").
pub(crate) const DOWNLOADS_REFUSED: &str = "rt-shape-downloads-refused";

/// The whys of the caches' own for a shape not made in place over its pages that may pass while
/// the shape lives, for which a begin moves it there once they have (the module doc, "In
/// place"): the cache's layout (pages it carries until its pages are named), a texture over its
/// buffer, its pages not named yet, its CPU generation not settled or a CPU lock that may be
/// held at it (`super::may_be_locked`), a write the pages lack, and
/// the hold's refusal of a make while the cache was in use ("The hold").
pub(crate) const MOVABLE: [&str; 6] = [
    "layout",
    "over-buffer",
    "no-pages",
    "unsettled",
    "behind",
    "busy",
];

/// The moves in place a begin makes at most for a block (the module doc, "In place"): a bound on
/// its work, as each move's image is made with the caches' lock let go of.
pub(crate) const MOVES_A_BEGIN: usize = 8;

/// The degradation code of an encoder that may have written two shapes of one plane: Metal
/// would write the plane's one texture memory through both in the order the GPU ran them, which
/// the shapes' images cannot tell; the shape the walk noted last is taken as the plane's write
/// (rule 1, `SurfaceCaches::reconcile_shapes`).
pub(crate) const UNORDERED_WRITES: &str = "rt-refused-surface-unordered-writes";

/// How many keys of dropped shapes an entry remembers, for the count of shapes made again after
/// their image was dropped ([`ShapeTable::insert`]).
const DROPPED_REMEMBERED: usize = 16;

/// `MTLPixelFormatInfo`'s flags bit of a format of blocks (the compressed formats, `GBGR422` and
/// `BGRG422`; `super::super::video`'s own).
const BLOCKS: u64 = 0x400;

/// `MTLPixelFormat`s of depth and stencil, which a copy from a buffer fills only in part where
/// they hold both: `Depth16Unorm`, `Depth32Float`, `Stencil8`, `Depth24Unorm_Stencil8`,
/// `Depth32Float_Stencil8`, `X32_Stencil8`, `X24_Stencil8`.
const DEPTH_STENCIL_FORMATS: [u64; 7] = [250, 252, 253, 255, 260, 261, 262];

/// The bytes of a texel of `pixel_format`, described by `info`, where a texture of it can be a
/// view of a shape's image: a colour format of texels, not of blocks ([`BLOCKS`]), that Metal
/// makes views in ([`no_view`]), of some bytes. `None` for a compressed, 4:2:2, two-plane YCbCr,
/// depth or stencil format, or one the platform describes with no bytes.
pub(crate) fn texel_bytes(pixel_format: u64, info: &PixelFormatInfo) -> Option<u64> {
    let shaped = info.flags & BLOCKS == 0
        && !no_view(pixel_format)
        && !DEPTH_STENCIL_FORMATS.contains(&pixel_format);
    (shaped && info.block_bytes != 0).then_some(info.block_bytes)
}

/// What decides a texture's image (the module doc).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct ShapeKey {
    /// The surface's plane the texture is over.
    pub(crate) plane: u64,
    /// Where the plane's first texel lies in the cache's buffer, and its rows' pitch there.
    pub(crate) offset: u64,
    pub(crate) bytes_per_row: u64,
    pub(crate) width: u64,
    pub(crate) height: u64,
    pub(crate) texel_bytes: u64,
    /// Its image takes storage: the Unknown usage, for a texture that declares it, `ShaderWrite`
    /// or `ShaderAtomic`; else `ShaderRead | RenderTarget` (the module doc, "The shape").
    pub(crate) storage: bool,
}

impl ShapeKey {
    /// The storage shape of the same extent: the shape [`ShapeTable::find`] prefers.
    pub(crate) fn as_storage(&self) -> ShapeKey {
        ShapeKey {
            storage: true,
            ..*self
        }
    }

    /// The plain shape of the same extent, a plane shape's where the extent is a plane's whole
    /// ("Plane shapes").
    pub(crate) fn as_plain(&self) -> ShapeKey {
        ShapeKey {
            storage: false,
            ..*self
        }
    }

    /// Whether `other` is a shape of the same plane, at the same place and pitch in the buffer.
    /// Every two shapes of a plane are, as a texture's place and pitch are its plane's, so the
    /// two overlap from the plane's first texel ([`Self::overlap`]).
    pub(crate) fn same_plane(&self, other: &ShapeKey) -> bool {
        self.plane == other.plane
            && self.offset == other.offset
            && self.bytes_per_row == other.bytes_per_row
    }

    /// The bytes of each row, and the rows, of the buffer that the shape and `other`, of the same
    /// plane ([`Self::same_plane`]), both cover: the rectangle from the plane's first texel as
    /// wide as the narrower one's rows and as high as the lower one.
    pub(crate) fn overlap(&self, other: &ShapeKey) -> (u64, u64) {
        let row = |k: &ShapeKey| k.width.saturating_mul(k.texel_bytes);
        (row(self).min(row(other)), self.height.min(other.height))
    }

    /// The bytes an image of the shape holds: its texels.
    pub(crate) fn bytes(&self) -> u64 {
        (self.width.max(1))
            .saturating_mul(self.height.max(1))
            .saturating_mul(self.texel_bytes)
    }

    /// The bytes of the buffer the shape covers: from its plane's byte, `height` rows of
    /// `bytes_per_row`, the last one only as long as the texels' row.
    pub(crate) fn span(&self) -> std::ops::Range<u64> {
        let row = self.width.saturating_mul(self.texel_bytes);
        let rows = self.height.max(1);
        let end = self
            .offset
            .saturating_add((rows - 1).saturating_mul(self.bytes_per_row))
            .saturating_add(row);
        self.offset..end
    }

    /// Whether the shape's rows cross the end of a staging piece of `piece` bytes only between
    /// texels, where its bytes are laid from a multiple of its texels'.
    pub(crate) fn splits_between_texels(&self, piece: u64) -> bool {
        let texel = self.texel_bytes;
        texel != 0
            && piece.is_multiple_of(texel)
            && self.offset.is_multiple_of(texel)
            && self.bytes_per_row.is_multiple_of(texel)
    }

    /// The bytes of each of the shape's rows of texels in the surface, in order, without what
    /// lies between them.
    pub(crate) fn rows(&self) -> impl Iterator<Item = std::ops::Range<u64>> + use<> {
        let (offset, pitch) = (self.offset, self.bytes_per_row);
        let row = self.width.saturating_mul(self.texel_bytes);
        (0..self.height).map(move |y| {
            let start = offset.saturating_add(y.saturating_mul(pitch));
            start..start.saturating_add(row)
        })
    }
}

/// What a shape's table calls as one of its shapes comes to wait for the age rule (the module
/// doc, "The bound"): its last reference let go of, or, unreferenced, its write copied into the
/// buffer. Called with any lock held, the caches' among them, so it only notes it.
pub(crate) type Idle = Arc<dyn Fn() + Send + Sync>;

/// A shape's identity and its guest textures' references to it: the table holds it, and each
/// [`ShapeRef`] too.
struct Tag {
    /// The live [`ShapeRef`]s.
    refs: AtomicUsize,
    /// What the last one's drop calls ([`ShapeTable::with_idle`]).
    idle: Option<Idle>,
    /// The identity of the shape that took this one's references at its promotion
    /// ([`ShapeTable::promote`]); 0 where none did.
    into: AtomicU64,
    /// The time of the copies between its image and the surface's bytes, the GPU's and the host's
    /// CPU's, in nanoseconds, its part of each ([`Copied`]), counted while it is not in place for a
    /// why that may pass (the module doc, "What a move costs"); `u64::MAX` once one of them had no
    /// GPU time given.
    copy_ns: AtomicU64,
}

impl Tag {
    /// Adds `ns` to what the copies of its shape cost ([`Self::copy_ns`]).
    fn cost(&self, ns: u64) {
        let more = |cost: u64| Some(cost.saturating_add(ns));
        let _ = (self.copy_ns).try_update(Ordering::Relaxed, Ordering::Relaxed, more);
    }
}

/// The shapes one command buffer copies from or to the surface's bytes that may move in place
/// over its pages later, each with its bytes ([`ShapeTable::copied`]).
#[derive(Clone, Default)]
pub(crate) struct Copied(Vec<(Arc<Tag>, u64)>);

impl Copied {
    /// The command buffer took the GPU `ns` nanoseconds: each shape's part of them, by its bytes,
    /// is added to what its copies cost (the module doc, "What a move costs"). 0 where the
    /// platform gave the buffer no times: what its shapes' copies cost is not known, and reaches
    /// the price of any move from then on.
    pub(crate) fn took(&self, ns: u64) {
        match ns {
            0 => self.0.iter().for_each(|(tag, _)| tag.cost(u64::MAX)),
            _ => self.share(ns),
        }
    }

    /// The host's CPU moved the copies' bytes between the pages and the pieces the GPU copies in
    /// `ns` nanoseconds ("Staged copies" in `super`'s module doc), shared as [`Self::took`]
    /// shares the GPU's time.
    pub(crate) fn staged(&self, ns: u64) {
        self.share(ns);
    }

    /// Adds to what each shape's copies cost its part of `ns`, by its bytes.
    fn share(&self, ns: u64) {
        let whole: u128 = self.0.iter().map(|(_, bytes)| u128::from(*bytes)).sum();
        for (tag, bytes) in &self.0 {
            let part = (u128::from(ns) * u128::from(*bytes)).checked_div(whole);
            tag.cost(u64::try_from(part.unwrap_or(0)).unwrap_or(u64::MAX));
        }
    }
}

/// A guest texture's reference to the shape it is a view of (the module doc, "References"):
/// taken again with [`ShapeRef::clone_ref`], and let go of by its drop, which takes no lock: the
/// last one's tells the table's [`Idle`].
pub(crate) struct ShapeRef(Arc<Tag>);

impl ShapeRef {
    /// A new reference to the shape of `tag`.
    fn of(tag: &Arc<Tag>) -> ShapeRef {
        tag.refs.fetch_add(1, Ordering::Relaxed);
        ShapeRef(Arc::clone(tag))
    }

    /// Another reference to the same shape.
    pub(crate) fn clone_ref(&self) -> ShapeRef {
        ShapeRef::of(&self.0)
    }

    /// The shape's identity, as long as it lives: equal for every reference to it; the storage
    /// shape's where its shape was promoted ([`ShapeTable::promote`]).
    pub(crate) fn id(&self) -> u64 {
        match self.0.into.load(Ordering::Acquire) {
            0 => Arc::as_ptr(&self.0).addr() as u64,
            into => into,
        }
    }
}

impl Drop for ShapeRef {
    fn drop(&mut self) {
        if self.0.refs.fetch_sub(1, Ordering::AcqRel) == 1
            && let Some(idle) = &self.0.idle
        {
            idle();
        }
    }
}

impl std::fmt::Debug for ShapeRef {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "ShapeRef({:#x})", self.id())
    }
}

/// A reference to a shape and its image, as the caches hand them out.
pub(crate) type Held<T> = (ShapeRef, T);

/// A guest texture's shape, in its decoder entry (`tables::Entry`'s `shape`): the block whose
/// cache holds it, the shape's identity, whether the texture may be written where it is bound
/// (its usage takes storage: Unknown, `ShaderWrite` or `ShaderAtomic`; a render pass names its
/// attachments), and the reference it holds.
#[derive(Debug)]
pub(crate) struct ShapeUse {
    pub(crate) block: u64,
    pub(crate) writes: bool,
    pub(crate) reference: ShapeRef,
}

impl ShapeUse {
    /// Another use of the same shape, for a guest view of the texture.
    pub(crate) fn clone_ref(&self) -> ShapeUse {
        ShapeUse {
            block: self.block,
            writes: self.writes,
            reference: self.reference.clone_ref(),
        }
    }
}

/// What the shapes did, for the log (`CacheCounts`'s `shapes`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct ShapeCounts {
    /// Shapes made, and their images' bytes.
    pub(crate) made: u64,
    pub(crate) made_bytes: u64,
    /// Textures made of a shape the entry held.
    pub(crate) found: u64,
    /// Shapes made again after their image was dropped ([`ShapeTable::insert`]), and of those
    /// the ones the age rule took out ([`ShapeTable::age_out`]).
    pub(crate) again: u64,
    pub(crate) aged_again: u64,
    /// Textures over a cache made over the buffer itself, their format no
    /// shape's ([`texel_bytes`]) or their shape's image or view refused.
    pub(crate) unshaped: u64,
    /// Shapes whose image the platform did not make, and views of one it did not make.
    pub(crate) images_refused: u64,
    pub(crate) views_refused: u64,
    /// Shapes filled from the buffer, and the bytes: owed ones in a fill of the shapes alone, and
    /// all of an entry's at a fill of its buffer.
    pub(crate) fills: u64,
    pub(crate) filled_bytes: u64,
    /// Of `fills`, those straight from the surface's pages, with no copy through the cache's
    /// buffer, and their bytes ([`fill_from`]); the copies they took, a run of rows that lie in
    /// one piece each, and of those, the rows split at a piece's end.
    pub(crate) straight_fills: u64,
    pub(crate) straight_bytes: u64,
    pub(crate) straight_copies: u64,
    pub(crate) straight_split_rows: u64,
    /// Fills of the shapes alone, made on the transfer queue
    /// (`SurfaceCaches::fill_shapes`), and of those, ones asked behind command buffers not
    /// finished.
    pub(crate) fills_made: u64,
    pub(crate) fills_deferred: u64,
    /// Unreferenced shapes dropped, past the bound or the caches' budget, and their bytes; and of
    /// those the ones unused for [`UNREFERENCED_FOR`] ([`ShapeTable::age_out`]).
    pub(crate) dropped: u64,
    pub(crate) dropped_bytes: u64,
    pub(crate) aged: u64,
    pub(crate) aged_bytes: u64,
    /// Dirty unreferenced shapes the bound kept past it, at each sweep, until a copy out of the
    /// cache writes them back ([`ShapeTable::sweep`]).
    pub(crate) kept_dirty: u64,
    /// Dirty shapes copied into their cache's buffer, and their bytes ([`write_back`]).
    pub(crate) written_back: u64,
    pub(crate) written_back_bytes: u64,
    /// Dirty shapes a download or a release copied straight into the surface's pages, or the
    /// staging pieces of copied pages, and their bytes ([`DOWNLOADS`]).
    pub(crate) downloaded: u64,
    pub(crate) downloaded_bytes: u64,
    /// Command buffers' uses that may write a cache with shapes and wrote none of them that the
    /// walk saw (through an argument buffer with no use named, or a video op beside other work),
    /// of a block with no storage shape or several: the write is not known to be any shape's, and
    /// no shape is marked dirty for it.
    pub(crate) unseen: u64,
    /// Such uses of a block with one storage shape, whose write is taken as that shape's
    /// ([`ShapeTable::take_unseen`]).
    pub(crate) unseen_taken: u64,
    /// Shapes' writes copied whole into their cache's buffer at an encoder's end while a guest
    /// texture over the buffer itself lived, and shapes that took a write made through one from
    /// the buffer there (the module doc, "Textures over the buffer").
    pub(crate) unshaped_out: u64,
    pub(crate) unshaped_in: u64,
    /// Caches made past the caches' budget, kept all the same.
    pub(crate) past_budget: u64,
    /// Uncached blocks refused, as every surface takes a cache (`rt-surface-uncached-copied`).
    pub(crate) uncached_refused: u64,
    /// Shapes that took another shape's write at the end of the encoder that wrote it, and the
    /// bytes they took (rule 1, [`copy_overlaps`]).
    pub(crate) overlap_copies: u64,
    pub(crate) overlap_bytes: u64,
    /// Unreferenced shapes dropped at the end of an encoder that wrote another shape of their
    /// plane (rule 1), counted in `dropped` too.
    pub(crate) overlap_dropped: u64,
    /// Texels of a shape that another shape's write covered only in part, which kept their bytes
    /// ([`copy_overlaps`]).
    pub(crate) straddled: u64,
    /// Encoders that may have written two shapes of one plane ([`UNORDERED_WRITES`]).
    pub(crate) unordered: u64,
    /// Uses of a shape's view taken as writes by the texture's usage alone, with no pipeline's
    /// interface at hand to say whether its function writes the slot (`GraphicsDecoder`'s
    /// `note_shape`).
    pub(crate) usage_writes: u64,
    /// Views of shapes' images that their usage lets a shader write, bound at a slot that no
    /// pipeline bound with them may write, so taken as read (`GraphicsDecoder`'s
    /// `note_slot_shape`).
    pub(crate) slot_reads: u64,
    /// Shapes owed a fill after a video command buffer wrote their cache's buffer, or a plane of
    /// its surface ([`ShapeTable::owe_all`], [`ShapeTable::owe_but_planes`]).
    pub(crate) video_owed: u64,
    /// Of `fills`, those of a shape a video write owed, and their bytes: the copies a picture
    /// costs past the decode's own.
    pub(crate) video_fills: u64,
    pub(crate) video_filled_bytes: u64,
    /// Plane shapes made over a surface's planes (the module doc, "Plane shapes"), and video
    /// command buffers' writes that landed in them.
    pub(crate) planes_made: u64,
    pub(crate) planes_landed: u64,
    /// Plane shapes' fills taken as met by a decode over a new cache's zeros
    /// ([`ShapeTable::take_plane_fills`]).
    pub(crate) plane_fills_taken: u64,
    /// Surfaces made for video caches' planes, those the platform made none of, and the most
    /// caches that held one at once (`super::exported`).
    pub(crate) surfaces: u64,
    pub(crate) surfaces_refused: u64,
    pub(crate) surfaces_live_most: u64,
    /// Shapes made over a plane that held a shape of the other kind, plain or storage (the module
    /// doc, "A storage shape serves every texture of its extent"); and of rule 1's copies, those
    /// between a plain and a storage shape, and their bytes.
    pub(crate) order_case: u64,
    pub(crate) order_copies: u64,
    pub(crate) order_bytes: u64,
    /// The promotions ([`PROMOTIONS`] and the codes beside it): made, their copies' bytes, asked
    /// while the cache was not idle, the begins that waited on the CPU, their nanoseconds, the
    /// longest, and how many found the users not ended at the wait's end, the nanoseconds the
    /// promotions made were owed and the longest, refused, not asked while the process records,
    /// and the plain textures that took a promoted extent's storage shape at their make.
    pub(crate) promotions: u64,
    pub(crate) promotion_bytes: u64,
    pub(crate) promotions_owed: u64,
    pub(crate) promotion_waits: u64,
    pub(crate) promotion_wait_ns: u64,
    pub(crate) promotion_wait_most_ns: u64,
    pub(crate) promotion_waits_over: u64,
    pub(crate) promotion_owed_ns: u64,
    pub(crate) promotion_owed_most_ns: u64,
    pub(crate) promotions_refused: u64,
    pub(crate) promotions_unrecorded: u64,
    pub(crate) promoted_at_make: u64,
    /// The begins that moved no image as a display held the surface ([`MOVES_SHOWN`]).
    pub(crate) moves_shown: u64,
    /// The plain images promoted that went once no texture made over them before their
    /// promotion lived, and their bytes (the module doc, "Promotion").
    pub(crate) promoted_let_go: u64,
    pub(crate) promoted_let_go_bytes: u64,
    /// Textures over a plain shape in a format neither the shape's nor its sRGB sibling, which
    /// took the storage shape of their extent ([`FORMAT_STORAGE`]).
    pub(crate) format_storage: u64,
    /// Textures over a plain shape that declare `PixelFormatView` usage.
    pub(crate) plain_format_views: u64,
    /// Textures over a drawn plane shape in a format neither its image's nor its sRGB sibling,
    /// which took the storage shape of their extent ([`DRAWN_FORMAT_STORAGE`]).
    pub(crate) drawn_format_storage: u64,
    /// Shapes whose image the platform placed and their first fill filled at their make, and
    /// their bytes (the module doc, "Placed images").
    pub(crate) placed: u64,
    pub(crate) placed_bytes: u64,
    /// Shapes made with the platform's own image instead, where the platform places them: a
    /// command buffer begun and not finished used the cache or a copy of it waited
    /// ([`UNPLACED_BUSY`]), or the fill at their make left them owing it ([`UNPLACED_UNFILLED`]).
    pub(crate) unplaced_busy: u64,
    pub(crate) unplaced_unfilled: u64,
    /// Shapes whose fill was taken as made, their cache's buffer holding no memory yet and their
    /// image the platform's cleared one, and their bytes; and shapes made with the platform's own
    /// image where it places them, as their cache would hold zeros (the module doc, "Zeros").
    pub(crate) zero_taken: u64,
    pub(crate) zero_taken_bytes: u64,
    pub(crate) unplaced_zeros: u64,
    /// Shapes filled by a clear of their image instead of from their cache's buffer, which held
    /// no memory yet, and their bytes ([`fill_clears`], the module doc, "Zeros"); and caches for
    /// the host's video whose memory, made at a first use since their make, was zeroed for it
    /// (`SurfaceCaches::zero_for_video`).
    pub(crate) zero_cleared: u64,
    pub(crate) zero_cleared_bytes: u64,
    pub(crate) video_zeroed: u64,
    /// Fills of plane shapes from their cache's buffer (the module doc, "Plane shapes").
    pub(crate) plane_fills: u64,
    /// A video op's waits on the CPU for its surface's cache's last fill that found it not done
    /// (`super::Caches::wait_filled`), and the longest, in microseconds.
    pub(crate) video_fill_waits: u64,
    pub(crate) video_fill_wait_max_us: u64,
    /// Shapes made in place over their surface's pages, and their bytes; asked and refused, by
    /// any why; the makes' nanoseconds in all and the longest; the writes through one the pages
    /// took with no copy, and those kept dirty; and the shapes moved to an image of their kind's
    /// usage, and the textures that lay over the buffer instead (the module doc, "In place").
    pub(crate) in_place: u64,
    pub(crate) in_place_bytes: u64,
    pub(crate) in_place_refused: u64,
    pub(crate) in_place_make_ns: u64,
    pub(crate) in_place_make_most_ns: u64,
    pub(crate) in_place_writes: u64,
    pub(crate) in_place_dirty: u64,
    pub(crate) moved_widened: u64,
    pub(crate) widened_unshaped: u64,
    /// Shapes made before they could lie in place over their pages that moved there at a begin,
    /// and their bytes; and the moves the platform refused (the module doc, "In place").
    pub(crate) moved_in_place: u64,
    pub(crate) moved_in_place_bytes: u64,
    pub(crate) moved_in_place_refused: u64,
    /// Moves in place whose cache changed while their image was made ([`MOVED_IN_PLACE_RACED`]).
    pub(crate) moved_in_place_raced: u64,
    /// Makes and moves in place refused for a why the platform gave a shape of the same
    /// descriptor before, with no import of the pages asked ([`IN_PLACE_KNOWN_REFUSALS`]).
    pub(crate) in_place_known: u64,
    /// The hold's spans, their nanoseconds in all and the longest, the fence's own nanoseconds
    /// in all and the longest, and those a CPU lock waited on; its refusals as a lock
    /// had moved the generation or could be held, and as the cache was in use; the begins,
    /// releases and namings of pages again that waited for a make, their nanoseconds in all, and
    /// those that went on past the bound (the module doc, "The hold").
    pub(crate) hold_spans: u64,
    pub(crate) hold_span_ns: u64,
    pub(crate) hold_span_most_ns: u64,
    pub(crate) hold_fence_ns: u64,
    pub(crate) hold_fence_most_ns: u64,
    pub(crate) hold_waited: u64,
    /// The imports of pages made under the hold, and the longest's nanoseconds
    /// ([`HOLD_IMPORTS`]).
    pub(crate) hold_imports: u64,
    pub(crate) hold_import_most_ns: u64,
    pub(crate) hold_unsettled: u64,
    pub(crate) hold_busy: u64,
    pub(crate) hold_begin_waits: u64,
    pub(crate) hold_begin_gave_up: u64,
    /// Cached blocks named, where the guest's driver took the hold, with a hold word, and with no
    /// room for one ([`HOLD_NO_WORD`]).
    pub(crate) hold_words: u64,
    pub(crate) hold_no_word: u64,
}

/// What an entry's shapes hold now, for the host's summary (`crate::graphics::summary::kept`),
/// summed over the entries with [`ShapesLive::add`]: the shapes and their images' bytes; those a
/// live guest texture references, and the references; those none does, and their bytes; of those,
/// the ones past the bound, an entry's unreferenced shapes but its [`UNREFERENCED_KEPT`] most
/// recently used, which only the entry's next sweep drops ([`ShapeTable::sweep`], at a new shape
/// of the entry's); and the plane shapes.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct ShapesLive {
    pub(crate) shapes: u64,
    pub(crate) bytes: u64,
    pub(crate) referenced: u64,
    pub(crate) references: u64,
    pub(crate) unreferenced: u64,
    pub(crate) unreferenced_bytes: u64,
    pub(crate) past_bound: u64,
    pub(crate) past_bound_bytes: u64,
    pub(crate) planes: u64,
}

impl ShapesLive {
    /// Adds `other`'s counts to these.
    pub(crate) fn add(&mut self, other: &ShapesLive) {
        self.shapes += other.shapes;
        self.bytes += other.bytes;
        self.referenced += other.referenced;
        self.references += other.references;
        self.unreferenced += other.unreferenced;
        self.unreferenced_bytes += other.unreferenced_bytes;
        self.past_bound += other.past_bound;
        self.past_bound_bytes += other.past_bound_bytes;
        self.planes += other.planes;
    }
}

/// One shape's image and its state.
pub(crate) struct Shape<T> {
    pub(crate) key: ShapeKey,
    pub(crate) image: T,
    /// The bytes it counts in the caches' budget ([`ShapeKey::bytes`]).
    pub(crate) bytes: u64,
    /// Its identity and its guest textures' references ([`ShapeRef`]).
    tag: Arc<Tag>,
    /// The identities of the plain shapes promoted into it, whose references are its own
    /// ([`ShapeTable::promote`]).
    took: Vec<Arc<Tag>>,
    /// The images of the plain shapes promoted into it that a texture made over them before
    /// their promotion may still keep, whose bytes `bytes` counts (the module doc, "Promotion").
    held: Vec<HeldImage<T>>,
    /// Written since it was last copied into the buffer (rule 3).
    pub(crate) dirty: bool,
    /// Owes a fill from the buffer before anything reads it (a new shape, rule 2; or the buffer
    /// took bytes no shape holds, a video op's picture).
    pub(crate) owed: bool,
    /// The fill it owes is a video write's ([`ShapeCounts::video_fills`]).
    video: bool,
    /// A plane shape: its image is a plane of the cache's surface, which the bound never drops
    /// (the module doc, "Plane shapes").
    pub(crate) plane: bool,
    /// A drawn plane shape: its image is the platform's import of a Direct3D 11 texture the
    /// host's video draws into, viewed in its own format and its sRGB sibling alone (the module
    /// doc, "Plane shapes"; `ShapeTable::insert_drawn_plane`).
    drawn: bool,
    /// Its image is the platform's own, which the platform cleared at its make, not placed, and
    /// no device recovery lost what it held since ([`ShapeTable::insert_cleared`]): with the
    /// cache's buffer holding no memory, it holds the zeros a fill would copy (the module doc,
    /// "Zeros").
    pub(crate) cleared: bool,
    /// The caches' clock at its last use: its make, a texture made of it, or a use of its surface
    /// while a texture referenced it ([`ShapeTable::touch`]).
    used: u64,
    /// Its image lies in place over the surface's pages, of this usage (the module doc, "In
    /// place"); `None` for an image of the platform's own.
    pub(crate) in_place: Option<u64>,
    /// The usages of the textures made over it together, Metal's Unknown (0) taking every one:
    /// what an image in place it moves to takes ([`ShapeTable::asked`]); `None` before the first.
    asked: Option<u64>,
    /// The pixel formats of the textures made over it, each once ([`ShapeTable::asked`]): the
    /// views a move in place makes of its image in place ([`ShapeTable::formats`]).
    formats: Vec<u64>,
    /// Why it was not made in place over the surface's pages, where it was asked
    /// ([`ShapeTable::refused`]): one of [`MOVABLE`] lets a later begin move it there.
    refused: Option<&'static str>,
    /// Its moves in place whose cache changed while their image was made
    /// ([`ShapeTable::move_raced`]).
    move_tries: u8,
}

/// A plain shape's image promoted into a storage shape, held while a texture made over the plain
/// shape before the promotion lives (the module doc, "Promotion"): its bytes, and the plain
/// shape's identity, whose references are those textures'.
pub(crate) struct HeldImage<T> {
    image: T,
    bytes: u64,
    tag: Arc<Tag>,
}

impl<T> Shape<T> {
    /// Its image, and the plain images promoted into it that it holds (the module doc,
    /// "Promotion"): what goes with it.
    pub(crate) fn into_images(self) -> impl Iterator<Item = T> {
        std::iter::once(self.image).chain(self.held.into_iter().map(|held| held.image))
    }

    /// How many guest textures reference it, those of the plain shapes promoted into it among
    /// them.
    pub(crate) fn references(&self) -> usize {
        let took = self.took.iter().map(|t| t.refs.load(Ordering::Acquire));
        self.tag.refs.load(Ordering::Acquire) + took.sum::<usize>()
    }

    /// Whether a live guest texture references it.
    pub(crate) fn referenced(&self) -> bool {
        self.references() > 0
    }

    /// Whether a plain shape was promoted into it ([`ShapeTable::promote`]).
    pub(crate) fn promoted(&self) -> bool {
        !self.took.is_empty()
    }

    /// Its identity, as its references name it ([`ShapeRef::id`]).
    pub(crate) fn id(&self) -> u64 {
        Arc::as_ptr(&self.tag).addr() as u64
    }

    /// Whether it may move in place over the surface's pages where a move costs `price`
    /// ([`ShapeTable::any_movable`]).
    fn movable(&self, price: u64) -> bool {
        self.moves_later()
            && !self.dirty
            && !self.video
            && self.asked.is_some()
            && self.tag.copy_ns.load(Ordering::Relaxed) >= price
    }

    /// Whether it may move in place over the surface's pages now or later: one of the platform's
    /// own image, no plane shape, refused in place at its make for a why that may pass
    /// ([`MOVABLE`]).
    fn moves_later(&self) -> bool {
        self.in_place.is_none()
            && !self.plane
            && !self.drawn
            && self.refused.is_some_and(|why| MOVABLE.contains(&why))
    }

    /// It holds no write the buffer lacks: a copy into the buffer, a fill from it, or a loss of
    /// its image took what it held. Unreferenced, it then waits for the age rule, which its
    /// table's [`Idle`] is told.
    pub(crate) fn clean(&mut self) {
        if std::mem::take(&mut self.dirty)
            && !self.referenced()
            && let Some(idle) = &self.tag.idle
        {
            idle();
        }
    }
}

/// Whether a shape made was made before and dropped ([`ShapeTable::insert`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Again {
    /// It was not, or not among the last [`DROPPED_REMEMBERED`] dropped.
    No,
    /// It was, past the bound or the caches' budget.
    Dropped,
    /// It was, unused for [`UNREFERENCED_FOR`] ([`ShapeTable::age_out`]).
    Aged,
}

/// One entry's shapes (the module doc).
pub(crate) struct ShapeTable<T> {
    shapes: Vec<Shape<T>>,
    /// The keys of the shapes dropped last, most recent at the back, at most
    /// [`DROPPED_REMEMBERED`], and whether the age rule took each out.
    dropped: VecDeque<(ShapeKey, bool)>,
    /// What each of its shapes tells as it comes to wait for the age rule ([`Idle`]).
    idle: Option<Idle>,
}

impl<T> Default for ShapeTable<T> {
    fn default() -> Self {
        ShapeTable::with_idle(None)
    }
}

/// A hold on a shape's identity ([`Shape::id`], the address of its tag): while it lives no other
/// shape takes that identity, as the tag stays allocated. It is no reference to the shape, which
/// may go meanwhile, and counts in none of its references ([`ShapeTable::hold`]).
pub(crate) struct ShapeHold {
    _tag: Arc<Tag>,
}

impl<T> ShapeTable<T> {
    /// A hold on the identity of the shape `id` ([`ShapeHold`]), for a check by `id` made after
    /// the table's lock was let go of; `None` where the table holds no shape of `id`.
    pub(crate) fn hold(&self, id: u64) -> Option<ShapeHold> {
        let shape = self.shapes.iter().find(|s| s.id() == id)?;
        Some(ShapeHold {
            _tag: Arc::clone(&shape.tag),
        })
    }

    /// No shapes, each made from now on telling `idle` as it comes to wait for the age rule: its
    /// last reference let go of ([`ShapeRef`]'s drop), or, unreferenced, made clean
    /// ([`Shape::clean`]).
    pub(crate) fn with_idle(idle: Option<Idle>) -> Self {
        ShapeTable {
            shapes: Vec::new(),
            dropped: VecDeque::new(),
            idle,
        }
    }

    /// A reference to the shape `key` takes, used now (`now`, the caches' clock), where the table
    /// holds one: the storage shape of its extent where the table holds one, which serves every
    /// texture; else, for a texture that takes no storage, its plain shape (the module doc).
    pub(crate) fn find(&mut self, key: &ShapeKey, now: u64) -> Option<(ShapeRef, &Shape<T>)> {
        let storage = key.as_storage();
        let at = (self.shapes.iter().position(|s| s.key == storage))
            .or_else(|| self.shapes.iter().position(|s| s.key == *key))?;
        let shape = &mut self.shapes[at];
        shape.used = now;
        Some((ShapeRef::of(&shape.tag), shape))
    }

    /// A reference to the plane shape `key`, a plain shape's, used now (`now`, the caches'
    /// clock), where the table holds it and `takes` its image: a texture that takes storage
    /// views it where its image takes every use the texture declares (the module doc, "Plane
    /// shapes").
    pub(crate) fn find_plane(
        &mut self,
        key: &ShapeKey,
        now: u64,
        takes: impl Fn(&T) -> bool,
    ) -> Option<(ShapeRef, &Shape<T>)> {
        let shape =
            (self.shapes.iter_mut()).find(|s| s.plane && s.key == *key && takes(&s.image))?;
        shape.used = now;
        Some((ShapeRef::of(&shape.tag), shape))
    }

    /// The plane of the cache's surface whose image the shape `id` names is, where it is a plane
    /// shape ([`Self::insert_plane`]); `None` for any other shape, and where the table holds
    /// none of `id`.
    pub(crate) fn plane_of(&self, id: u64) -> Option<u64> {
        let shape = self.shapes.iter().find(|s| s.plane && s.id() == id)?;
        Some(shape.key.plane)
    }

    /// A reference to the shape `id`, its last use left as it was; `None` where the table holds
    /// none of `id`.
    pub(crate) fn reference(&self, id: u64) -> Option<ShapeRef> {
        let shape = self.shapes.iter().find(|s| s.id() == id)?;
        Some(ShapeRef::of(&shape.tag))
    }

    /// Whether the table holds the shape `key`.
    pub(crate) fn holds(&self, key: &ShapeKey) -> bool {
        self.shapes.iter().any(|s| s.key == *key)
    }

    /// Whether the table holds a shape of `key`'s plane of the other kind, plain or storage.
    pub(crate) fn holds_other_kind(&self, key: &ShapeKey) -> bool {
        (self.shapes.iter()).any(|s| s.key.same_plane(key) && s.key.storage != key.storage)
    }

    /// Whether a storage shape of `key`'s extent supersedes `key`, a plain shape's.
    fn superseded(&self, key: &ShapeKey) -> bool {
        !key.storage && self.shapes.iter().any(|s| s.key == key.as_storage())
    }

    /// The plain shape the storage shape of `key`, a storage shape's, would promote, and that
    /// storage shape, each by its identity, where the table holds both (the module doc,
    /// "Promotion"): a plain shape of its extent that is no plane shape.
    pub(crate) fn promotable(&self, key: &ShapeKey) -> Option<(u64, u64)> {
        let storage = self.shapes.iter().find(|s| s.key == *key && key.storage)?;
        let plain = (self.shapes.iter())
            .find(|s| !s.key.storage && !s.plane && s.key.as_storage() == *key)?;
        Some((plain.id(), storage.id()))
    }

    /// The images of the plain shape `plain` and the storage shape `storage`, and whether the
    /// storage shape takes the plain one's bytes by a copy at their promotion: it owes its fill
    /// and the plain one does not ([`Self::promote`]).
    pub(crate) fn promoting(&self, plain: u64, storage: u64) -> Option<(&T, &T, bool)> {
        let p = self.shapes.iter().find(|s| s.id() == plain)?;
        let s = self.shapes.iter().find(|s| s.id() == storage)?;
        Some((&p.image, &s.image, s.owed && !p.owed))
    }

    /// Promotes the plain shape `plain` into the storage shape `storage` of its extent (the
    /// module doc, "Promotion"), its views made the storage image's and, where `copied`, its
    /// image copied into the storage one's: the storage shape takes its references, so each
    /// names the storage shape from now on, and its write: dirty where it is, and owing no fill
    /// where `copied`. The plain shape's image the storage shape holds, its bytes counted with
    /// the storage shape's, until no texture made over it before now references it
    /// ([`Self::let_go_of_held`]). Its bytes; `None` where the table holds either not.
    pub(crate) fn promote(&mut self, plain: u64, storage: u64, copied: bool) -> Option<u64> {
        let at = self.shapes.iter().position(|s| s.id() == plain)?;
        if !self.shapes.iter().any(|s| s.id() == storage) {
            return None;
        }
        let gone = self.shapes.remove(at);
        let into = self.shapes.iter_mut().find(|s| s.id() == storage)?;
        if copied {
            into.owed = false;
            into.video = false;
        }
        into.dirty |= gone.dirty;
        gone.tag.into.store(storage, Ordering::Release);
        // Its copies are the storage shape's from here on, and so is what they cost.
        into.tag.cost(gone.tag.copy_ns.load(Ordering::Relaxed));
        into.took.push(Arc::clone(&gone.tag));
        into.took.extend(gone.took.iter().cloned());
        into.bytes += gone.bytes;
        into.held.push(HeldImage {
            image: gone.image,
            bytes: gone.bytes,
            tag: gone.tag,
        });
        into.held.extend(gone.held);
        Some(gone.bytes)
    }

    /// The plain images its shapes hold since their promotion that no texture made over them
    /// before it references any more, taken out with their bytes, which leave their storage
    /// shapes' (the module doc, "Promotion"). A plain shape's references only fall: none is made
    /// of a shape no texture references.
    pub(crate) fn let_go_of_held(&mut self) -> Vec<(T, u64)> {
        let mut gone = Vec::new();
        for shape in self.shapes.iter_mut().filter(|s| !s.held.is_empty()) {
            let (going, kept): (Vec<_>, Vec<_>) = std::mem::take(&mut shape.held)
                .into_iter()
                .partition(|held| held.tag.refs.load(Ordering::Acquire) == 0);
            shape.held = kept;
            for held in going {
                shape.bytes = shape.bytes.saturating_sub(held.bytes);
                gone.push((held.image, held.bytes));
            }
        }
        gone
    }

    /// Adds the shape of `key`, its image `image`, owing a fill from the buffer where `owed`,
    /// used now (`now`): a reference to it, and whether a shape of the same key was dropped
    /// before (one of the last [`DROPPED_REMEMBERED`] dropped), and why, which the caches count.
    pub(crate) fn insert(
        &mut self,
        key: ShapeKey,
        image: T,
        owed: bool,
        now: u64,
    ) -> (ShapeRef, Again) {
        let again = match self.dropped.iter().position(|(k, _)| *k == key) {
            Some(at) => match self.dropped.remove(at) {
                Some((_, true)) => Again::Aged,
                _ => Again::Dropped,
            },
            None => Again::No,
        };
        let tag = Arc::new(Tag {
            refs: AtomicUsize::new(0),
            idle: self.idle.clone(),
            into: AtomicU64::new(0),
            copy_ns: AtomicU64::new(0),
        });
        let reference = ShapeRef::of(&tag);
        self.shapes.push(Shape {
            key,
            image,
            bytes: key.bytes(),
            tag,
            took: Vec::new(),
            held: Vec::new(),
            dirty: false,
            owed,
            video: false,
            plane: false,
            drawn: false,
            cleared: false,
            used: now,
            in_place: None,
            asked: None,
            formats: Vec::new(),
            refused: None,
            move_tries: 0,
        });
        (reference, again)
    }

    /// Adds the shape of `key` as [`Self::insert`] does, its image `image` in place over the
    /// surface's pages, of `usage` (the module doc, "In place"): it holds the pages, so it owes no
    /// fill, and its image is the pages' memory, so it counts no bytes of the caches' budget.
    pub(crate) fn insert_in_place(
        &mut self,
        key: ShapeKey,
        image: T,
        usage: u64,
        now: u64,
    ) -> (ShapeRef, Again) {
        let made = self.insert(key, image, false, now);
        if let Some(shape) = self.shapes.last_mut() {
            shape.in_place = Some(usage);
            shape.bytes = 0;
        }
        made
    }

    /// A texture declaring `usage` in pixel format `format` was made over the shape `id`: the
    /// shape's textures' usages together ([`Shape::asked`]), Metal's Unknown (0) taking every
    /// one, and their formats ([`Shape::formats`]).
    pub(crate) fn asked(&mut self, id: u64, usage: u64, format: u64) {
        if let Some(shape) = self.shapes.iter_mut().find(|s| s.id() == id) {
            shape.asked = Some(match shape.asked {
                None => usage,
                Some(asked) if asked == 0 || usage == 0 => 0,
                Some(asked) => asked | usage,
            });
            if !shape.formats.contains(&format) {
                shape.formats.push(format);
            }
        }
    }

    /// The pixel formats of the textures made over the shape `id` ([`Shape::formats`]), each a
    /// view a move in place makes of its image in place (the module doc, "In place"); none where
    /// the table holds no shape of `id`.
    pub(crate) fn formats(&self, id: u64) -> &[u64] {
        (self.shapes.iter().find(|s| s.id() == id)).map_or(&[], |s| s.formats.as_slice())
    }

    /// The formats an image in place of the shape `id` is viewed in: those of the textures over
    /// it ([`Self::formats`]), and, for a storage shape, those of the textures over the plain
    /// shape of its extent it would promote ([`Self::promotable`]), whose views its promotion
    /// makes views of its image and whose image its copy writes through a view in the plain
    /// image's format (the module doc, "Promotion").
    pub(crate) fn view_formats(&self, id: u64) -> Vec<u64> {
        let Some(shape) = self.shapes.iter().find(|s| s.id() == id) else {
            return Vec::new();
        };
        let mut formats = self.formats(id).to_vec();
        let plain = (self.promotable(&shape.key))
            .and_then(|(plain, _)| self.shapes.iter().find(|s| s.id() == plain));
        for &format in plain.map_or(&[][..], |p| p.formats.as_slice()) {
            if !formats.contains(&format) {
                formats.push(format);
            }
        }
        formats
    }

    /// The shape `id` is not in place over the surface's pages for `why` ([`Shape::refused`]).
    pub(crate) fn refused(&mut self, id: u64, why: &'static str) {
        if let Some(shape) = self.shapes.iter_mut().find(|s| s.id() == id) {
            shape.refused = Some(why);
        }
    }

    /// A move in place of the shape `id` found its cache changed once its image was made: its
    /// tries so far ([`MOVE_TRIES`]).
    pub(crate) fn move_raced(&mut self, id: u64) -> u8 {
        match self.shapes.iter_mut().find(|s| s.id() == id) {
            Some(shape) => {
                shape.move_tries = shape.move_tries.saturating_add(1);
                shape.move_tries
            }
            None => 0,
        }
    }

    /// Whether a shape may move in place over the surface's pages (the module doc, "In place"):
    /// one of the platform's own image, no plane shape, refused in place at its make for a why
    /// that may pass ([`MOVABLE`]), with a texture made over it, holding no write the buffer
    /// lacks, whose copies have cost `price` nanoseconds at least (the module doc, "What a
    /// move costs"). A cache that holds none is passed by at once.
    pub(crate) fn any_movable(&self, price: u64) -> bool {
        self.shapes.iter().any(|s| s.movable(price))
    }

    /// The shapes that `pick` picks that may move in place over the surface's pages now or later,
    /// for the end of the command buffer that copies them to add its GPU time to what their
    /// copies cost ([`Copied::took`]); none, with nothing allocated, where no shape may.
    pub(crate) fn copied(&self, pick: impl Fn(&Shape<T>) -> bool) -> Copied {
        let shapes = self.shapes.iter().filter(|s| s.moves_later() && pick(s));
        Copied(shapes.map(|s| (Arc::clone(&s.tag), s.bytes)).collect())
    }

    /// The first shape that may move in place over the surface's pages ([`Self::any_movable`])
    /// whose key `fits`: its identity, key and image, and the usage an image in place takes for
    /// it, its textures' together ([`Shape::asked`]), as a shape made in place takes the usage
    /// its texture declares.
    pub(crate) fn movable(
        &self,
        price: u64,
        fits: impl Fn(&ShapeKey) -> bool,
    ) -> Option<(u64, ShapeKey, &T, u64)> {
        let shape = (self.shapes.iter()).find(|s| s.movable(price) && fits(&s.key))?;
        Some((shape.id(), shape.key, &shape.image, shape.asked?))
    }

    /// The usage of the image of the shape `id`, where it lies in place over the surface's pages
    /// (the module doc, "In place"); `None` for any other shape, and where the table holds none
    /// of `id`.
    pub(crate) fn in_place_of(&self, id: u64) -> Option<u64> {
        (self.shapes.iter().find(|s| s.id() == id)).and_then(|s| s.in_place)
    }

    /// Whether one of its shapes lies in place over the surface's pages.
    pub(crate) fn any_in_place(&self) -> bool {
        self.shapes.iter().any(|s| s.in_place.is_some())
    }

    /// A fill from the pages, or a copy of the buffer into them, was made: each in-place shape
    /// holds them, owing no fill (the module doc, "In place").
    pub(crate) fn in_place_took_pages(&mut self) {
        for shape in self.shapes.iter_mut().filter(|s| s.in_place.is_some()) {
            shape.owed = false;
            shape.video = false;
        }
    }

    /// Adds the shape of `key` as [`Self::insert`] does, its image `image` the platform's own,
    /// which the platform cleared at its make ([`Shape::cleared`]).
    pub(crate) fn insert_cleared(
        &mut self,
        key: ShapeKey,
        image: T,
        owed: bool,
        now: u64,
    ) -> (ShapeRef, Again) {
        let made = self.insert(key, image, owed, now);
        if let Some(shape) = self.shapes.last_mut() {
            shape.cleared = true;
        }
        made
    }

    /// Adds the plane shape of `key`, its image `image` a plane of the cache's surface, owing a
    /// fill from the buffer where `owed`, used now (`now`), as [`Self::insert`] adds a shape: the
    /// bound never drops it (the module doc, "Plane shapes").
    pub(crate) fn insert_plane(
        &mut self,
        key: ShapeKey,
        image: T,
        owed: bool,
        now: u64,
    ) -> (ShapeRef, Again) {
        let made = self.insert(key, image, owed, now);
        if let Some(shape) = self.shapes.last_mut() {
            shape.plane = true;
        }
        made
    }

    /// Adds the drawn plane shape of `key`, its image `image` a plane of the cache's surface over
    /// a Direct3D 11 texture, as [`Self::insert_plane`] adds a plane shape: a texture over it
    /// in a format neither its image's nor its sRGB sibling takes the storage shape of its extent
    /// (the module doc, "Plane shapes").
    #[cfg(any(windows, test))]
    pub(crate) fn insert_drawn_plane(
        &mut self,
        key: ShapeKey,
        image: T,
        owed: bool,
        now: u64,
    ) -> (ShapeRef, Again) {
        let made = self.insert_plane(key, image, owed, now);
        if let Some(shape) = self.shapes.last_mut() {
            shape.drawn = true;
        }
        made
    }

    /// Whether the shape `id` names is a drawn plane shape (`Self::insert_drawn_plane`);
    /// `false` for any other shape, and where the table holds none of `id`.
    pub(crate) fn drawn_plane(&self, id: u64) -> bool {
        (self.shapes.iter()).any(|s| s.drawn && s.id() == id)
    }

    /// The shapes' bytes ([`ShapeKey::bytes`]).
    pub(crate) fn bytes(&self) -> u64 {
        self.shapes.iter().map(|s| s.bytes).sum()
    }

    /// Whether a live guest texture references one of the shapes.
    pub(crate) fn any_referenced(&self) -> bool {
        self.shapes.iter().any(Shape::referenced)
    }

    /// What the shapes hold now ([`ShapesLive`]).
    pub(crate) fn live(&self) -> ShapesLive {
        let mut live = ShapesLive::default();
        let mut unreferenced: Vec<(u64, u64)> = Vec::new();
        for shape in &self.shapes {
            live.shapes += 1;
            live.bytes += shape.bytes;
            live.planes += u64::from(shape.plane);
            match shape.references() {
                0 => {
                    live.unreferenced += 1;
                    live.unreferenced_bytes += shape.bytes;
                    unreferenced.push((shape.used, shape.bytes));
                }
                n => {
                    live.referenced += 1;
                    live.references += n as u64;
                }
            }
        }
        // Past the bound: the unreferenced ones but the [`UNREFERENCED_KEPT`] most recently used,
        // which the next sweep looks at ([`Self::sweep`]).
        unreferenced.sort_unstable_by_key(|&(used, _)| std::cmp::Reverse(used));
        for &(_, bytes) in unreferenced.iter().skip(UNREFERENCED_KEPT) {
            live.past_bound += 1;
            live.past_bound_bytes += bytes;
        }
        live
    }

    /// The entry's surface was used now (`now`, the caches' clock): named by a command buffer,
    /// presented or filled. Each referenced shape counts as used then, so a shape whose last
    /// texture goes keeps the last use of the surface while it was referenced as its own
    /// ([`Self::sweep`]).
    pub(crate) fn touch(&mut self, now: u64) {
        for shape in self.shapes.iter_mut().filter(|s| s.referenced()) {
            shape.used = now;
        }
    }

    /// Whether a shape owes a fill from the buffer ([`Shape::owed`]).
    pub(crate) fn owes(&self) -> bool {
        self.shapes.iter().any(|s| s.owed)
    }

    /// The shape `id` was written: dirty until it is copied into the buffer (rule 3). Whether the
    /// table holds it.
    pub(crate) fn mark_dirty(&mut self, id: u64) -> bool {
        let shape = self.shapes.iter_mut().find(|s| s.id() == id);
        shape.map(|s| s.dirty = true).is_some()
    }

    /// Each shape owes a fill from the buffer, whose bytes a load gave it.
    pub(crate) fn mark_owed_all(&mut self) {
        for s in &mut self.shapes {
            s.owed = true;
            s.cleared = false;
            s.clean();
        }
    }

    /// A command buffer wrote the storage shape `id`, the block's one, through a texture its walk
    /// did not name (the module doc, "Dirty"): dirty until it is copied into the buffer (rule 3),
    /// and each other shape of its plane owes a fill from the buffer, which takes the write
    /// first ("Fills"), its own write before it lost, as at a video write ([`Self::owe_all`]):
    /// rule 1 copied that into the storage shape, which a live texture references. Whether the
    /// table holds it.
    pub(crate) fn take_unseen(&mut self, id: u64) -> bool {
        let Some(key) = self.shapes.iter().find(|s| s.id() == id).map(|s| s.key) else {
            return false;
        };
        for shape in &mut self.shapes {
            if shape.id() == id {
                shape.dirty = true;
            } else if shape.key.same_plane(&key) {
                shape.owed = true;
                shape.clean();
            }
        }
        true
    }

    /// A video command buffer wrote the buffer, its decodes' pictures, not the images: every
    /// shape owes a fill from it, its own write before the buffer's lost (the decode writes its
    /// planes whole, and a write it does not cover was copied into the buffer before it ran);
    /// counted in `counts`.
    pub(crate) fn owe_all(&mut self, counts: &mut ShapeCounts) {
        for shape in &mut self.shapes {
            shape.owed = true;
            shape.video = true;
            shape.clean();
            counts.video_owed += 1;
        }
    }

    /// A video command buffer wrote its decodes' pictures into the planes of the cache's surface,
    /// which the plane shapes' images are (the module doc, "Plane shapes"): each plane shape holds
    /// them, and is dirty, the buffer a copy of its own that lacks them; every other shape owes a
    /// fill from the buffer, its own write before the picture's lost, as [`Self::owe_all`]'s does;
    /// counted in `counts`.
    pub(crate) fn owe_but_planes(&mut self, counts: &mut ShapeCounts) {
        counts.planes_landed += 1;
        for shape in &mut self.shapes {
            if shape.plane {
                shape.owed = false;
                shape.video = false;
                shape.dirty = true;
                continue;
            }
            shape.owed = true;
            shape.video = true;
            shape.clean();
            counts.video_owed += 1;
        }
    }

    /// A decode that writes the planes whole took the cache's first fill as met, its buffer
    /// holding its make's zeros, and its picture lands over the plane shapes' images, which the
    /// host's video, or on Windows the picture's draw, zeros wherever the picture does not write
    /// them (the module doc, "Plane shapes"): each plane shape that owes a fill owes none. How
    /// many owed one.
    pub(crate) fn take_plane_fills(&mut self) -> u64 {
        let mut taken = 0;
        for shape in self.shapes.iter_mut().filter(|s| s.plane && s.owed) {
            shape.owed = false;
            shape.video = false;
            taken += 1;
        }
        taken
    }

    /// The shapes `ids` were copied into the buffer ([`write_back`]), by a command buffer now
    /// committed: they hold no write the buffer lacks; counted in `counts`.
    pub(crate) fn written_back(&mut self, ids: &[u64], counts: &mut ShapeCounts) {
        for shape in (self.shapes.iter_mut()).filter(|s| s.dirty && ids.contains(&s.id())) {
            shape.clean();
            counts.written_back += 1;
            counts.written_back_bytes += shape.bytes;
            reims_vgpu_vulkan::answer::count_measure(WRITTEN_BACK);
            reims_vgpu_vulkan::answer::count_measure_by(WRITTEN_BACK_BYTES, shape.bytes);
        }
    }

    /// The shapes `ids` were copied straight into the surface's pages by a download or a
    /// release whose command buffer is now committed ([`download_into`]): the pages hold their
    /// writes, which the cache's buffer lacks, as a straight fill leaves it (`super`'s module doc,
    /// "Straight downloads"), so they hold none the next copy out must take; counted in `counts`.
    pub(crate) fn downloaded(&mut self, ids: &[u64], counts: &mut ShapeCounts) {
        for shape in (self.shapes.iter_mut()).filter(|s| s.dirty && ids.contains(&s.id())) {
            shape.clean();
            counts.downloaded += 1;
            counts.downloaded_bytes += shape.bytes;
            reims_vgpu_vulkan::answer::count_measure(DOWNLOADS);
            reims_vgpu_vulkan::answer::count_measure_by(DOWNLOAD_BYTES, shape.bytes);
            if let Some(why) = shape.refused {
                reims_vgpu_vulkan::answer::count_kind(super::why_code(DOWNLOADS_REFUSED, why).0);
            }
        }
    }

    /// The shapes.
    pub(crate) fn iter(&self) -> impl Iterator<Item = &Shape<T>> {
        self.shapes.iter()
    }

    /// The shapes, to change their state.
    pub(crate) fn iter_mut(&mut self) -> impl Iterator<Item = &mut Shape<T>> {
        self.shapes.iter_mut()
    }

    /// The unreferenced shapes past the bound, taken out: each plain one a storage shape of its
    /// extent supersedes, and of the others all but the [`UNREFERENCED_KEPT`] most recently used;
    /// of those a dirty one is kept until a copy out of the cache writes it back (rule 3), counted
    /// in `counts`.
    pub(crate) fn sweep(&mut self, counts: &mut ShapeCounts) -> Vec<Shape<T>> {
        let mut past: Vec<(u64, u64, bool)> = Vec::new();
        let mut unreferenced: Vec<(u64, u64, bool)> = Vec::new();
        for shape in self.shapes.iter().filter(|s| !s.referenced() && !s.plane) {
            let one = (shape.used, shape.id(), shape.dirty);
            if self.superseded(&shape.key) {
                past.push(one);
            } else {
                unreferenced.push(one);
            }
        }
        if unreferenced.len() > UNREFERENCED_KEPT {
            unreferenced.sort_unstable();
            past.extend_from_slice(&unreferenced[..unreferenced.len() - UNREFERENCED_KEPT]);
        }
        if past.is_empty() {
            return Vec::new();
        }
        counts.kept_dirty += past.iter().filter(|&&(_, _, dirty)| dirty).count() as u64;
        let going: Vec<u64> = (past.iter())
            .filter(|&&(_, _, dirty)| !dirty)
            .map(|&(_, id, _)| id)
            .collect();
        self.take(|s| going.contains(&s.id()), false)
    }

    /// The unreferenced shapes last used before `before`, the caches' clock less
    /// [`UNREFERENCED_FOR`], taken out (the module doc, "The bound"), counted in `counts`: never
    /// a dirty one, which stays until a copy out of the cache writes it back (rule 3), nor a
    /// plane shape.
    pub(crate) fn age_out(&mut self, before: u64, counts: &mut ShapeCounts) -> Vec<Shape<T>> {
        let aged = |s: &Shape<T>| !s.referenced() && !s.dirty && s.used < before;
        if !self.shapes.iter().any(|s| !s.plane && aged(s)) {
            return Vec::new();
        }
        let gone = self.take(aged, true);
        counts.aged += gone.len() as u64;
        counts.aged_bytes += gone.iter().map(|s| s.bytes).sum::<u64>();
        gone
    }

    /// The least recently used unreferenced shape that is not dirty, with its clock, where one is
    /// held: the next the budget trims ([`Self::take_id`]).
    pub(crate) fn oldest_unreferenced(&self) -> Option<(u64, u64)> {
        (self.shapes.iter())
            .filter(|s| !s.referenced() && !s.dirty && !s.plane)
            .map(|s| (s.used, s.id()))
            .min()
    }

    /// The shape `id`, taken out.
    pub(crate) fn take_id(&mut self, id: u64) -> Option<Shape<T>> {
        self.take(|s| s.id() == id, false).pop()
    }

    /// The shapes `going` picks, taken out, their keys remembered as dropped, by the age rule
    /// where `aged`: never a plane shape (the module doc, "Plane shapes").
    fn take(&mut self, going: impl Fn(&Shape<T>) -> bool, aged: bool) -> Vec<Shape<T>> {
        let (gone, kept): (Vec<_>, Vec<_>) = std::mem::take(&mut self.shapes)
            .into_iter()
            .partition(|s| !s.plane && going(s));
        self.shapes = kept;
        for shape in &gone {
            if self.dropped.len() == DROPPED_REMEMBERED {
                self.dropped.pop_front();
            }
            self.dropped.push_back((shape.key, aged));
        }
        gone
    }
}

/// Encodes in `cb`, in a blit encoder of its own, a copy of `buffer`, a cache's, into each shape of
/// `table` that `pick` picks, each the buffer's bytes at its place ([`ShapeKey::span`]), which
/// then owes no fill and holds no write the buffer lacks; counted in `counts`. Nothing where it
/// picks none. Refused where the platform made no encoder or refused a command
/// (`super`'s module doc, "Refused copies"): a shape whose copy it refused, or every shape where
/// it refused the encoder or its end, owes its fill still.
pub(crate) fn fill<P: Platform>(
    cb: &P::CommandBuffer,
    buffer: &P::Buffer,
    table: &mut ShapeTable<P::Texture>,
    pick: impl Fn(&Shape<P::Texture>) -> bool,
    counts: &mut ShapeCounts,
) -> RaiseResult<Encoded> {
    fill_after::<P>(cb, buffer, table, pick, None, counts)
}

/// [`fill`], its encoder first waiting for `fence` where one is given: the writers'
/// (`SurfaceCaches::writes_fence`), where the copy takes a write a guest encoder just made into
/// the buffer through a texture over it (the module doc, "Textures over the buffer"). Refused, as
/// [`fill`] is, where the platform refused the wait too.
pub(crate) fn fill_after<P: Platform>(
    cb: &P::CommandBuffer,
    buffer: &P::Buffer,
    table: &mut ShapeTable<P::Texture>,
    pick: impl Fn(&Shape<P::Texture>) -> bool,
    fence: Option<&P::Fence>,
    counts: &mut ShapeCounts,
) -> RaiseResult<Encoded> {
    const ON: OnFault = OnFault::Return;
    if !table.iter().any(&pick) {
        return Ok(Encoded::RECORDED);
    }
    let Some(blit) = cb.blit_encoder(ON)? else {
        return Ok(Encoded::REFUSED);
    };
    let mut whole = Encoded::RECORDED;
    if let Some(fence) = fence {
        fold(
            &mut whole,
            blit.encode(ON, BlitCmd::WaitForFence { fence })?,
        );
    }
    let mut copied = Vec::new();
    for shape in table.iter().filter(|s| pick(s)) {
        let key = shape.key;
        let encoded = blit.encode(
            ON,
            BlitCmd::CopyBufferToTexture {
                source_buffer: Some(buffer),
                source_offset: key.offset,
                source_bytes_per_row: key.bytes_per_row,
                source_bytes_per_image: key.bytes_per_row.saturating_mul(key.height),
                source_size: MtlSize::new(key.width, key.height, 1),
                destination_texture: Some(&shape.image),
                destination_slice: 0,
                destination_level: 0,
                destination_origin: MtlOrigin::default(),
                options: None,
            },
        )?;
        fold(&mut whole, encoded);
        if encoded.recorded() {
            copied.push(shape.id());
        }
    }
    let ended = blit.encode(ON, BlitCmd::EndEncoding)?;
    fold(&mut whole, ended);
    if ended.recorded() {
        for shape in table.iter_mut().filter(|s| copied.contains(&s.id())) {
            reims_vgpu_vulkan::answer::count_measure(FILLS);
            reims_vgpu_vulkan::answer::count_measure_by(FILL_BYTES, shape.bytes);
            filled(shape, counts);
        }
    }
    Ok(whole)
}

/// Metal's `MTLTextureUsageRenderTarget` and `MTLLoadActionClear`: what a fill by clears asks of a
/// shape's image and its pass ([`fill_clears`]).
const USAGE_RENDER_TARGET: u64 = 0x4;
const LOAD_ACTION_CLEAR: u32 = 2;

/// Whether `shape` takes a fill by a clear ([`fill_clears`]): a plane shape whose image declares
/// `RenderTarget` usage, as a video cache's planes do, each of unsigned normalized samples
/// (`R8Unorm`, `RG8Unorm`, `R16Unorm`, `RG16Unorm`), whose 0.0 is bytes of zeros (the module doc,
/// "Zeros"). No other shape does: a storage shape's image declares the Unknown usage, and a plain
/// shape's format may encode 0.0 otherwise (an extended-range format's).
fn takes_clear<P: Platform>(shape: &Shape<P::Texture>) -> bool {
    shape.plane && shape.image.usage() & USAGE_RENDER_TARGET != 0
}

/// Whether a fill by clears fills each shape of `table` that `pick` picks ([`fill_clears`]).
pub(crate) fn clears_fit<P: Platform>(
    table: &ShapeTable<P::Texture>,
    pick: impl Fn(&Shape<P::Texture>) -> bool,
) -> bool {
    (table.iter()).filter(|s| pick(s)).all(takes_clear::<P>)
}

/// Encodes in `cb`, for each shape of `table` that `pick` picks, a render pass of its own whose
/// one colour attachment is the shape's image, loaded by a clear to 0.0 and stored, with no draw
/// (a [`zeros_pass`]): the zeros its cache's buffer, which holds no
/// memory yet, reads (the module doc, "Zeros"), with no copy and no source. Each shape then owes
/// no fill and holds no write the buffer lacks, as [`fill`] leaves it, counted in `counts` as a
/// fill and as a clear. The caller made sure each takes a clear ([`clears_fit`]): one that does
/// not is left owing its fill; so is one whose pass the platform
/// made no encoder for or refused the end of, the fill then refused (`super`'s module doc,
/// "Refused copies").
pub(crate) fn fill_clears<P: Platform>(
    cb: &P::CommandBuffer,
    table: &mut ShapeTable<P::Texture>,
    pick: impl Fn(&Shape<P::Texture>) -> bool,
    counts: &mut ShapeCounts,
) -> RaiseResult<Encoded> {
    const ON: OnFault = OnFault::Return;
    let mut whole = Encoded::RECORDED;
    for shape in (table.iter_mut()).filter(|s| pick(s) && takes_clear::<P>(s)) {
        let Some(encoder) = cb.render_encoder(ON, &zeros_pass(&shape.image))? else {
            whole = Encoded::REFUSED;
            continue;
        };
        let ended = encoder.encode(ON, RenderCmd::EndEncoding)?;
        fold(&mut whole, ended);
        if !ended.recorded() {
            continue;
        }
        counts.zero_cleared += 1;
        counts.zero_cleared_bytes += shape.bytes;
        filled(shape, counts);
    }
    Ok(whole)
}

/// A render pass whose one colour attachment is `image`, loaded by a clear to 0.0 and stored: with
/// no draw, it writes the image's zeros, with no copy and no source ([`fill_clears`]; a video
/// plane's clear before a short picture lands, `video_host`'s `Landing::writes_only`). `image` is a
/// plane shape's image that takes a clear ([`takes_clear`]).
pub(crate) fn zeros_pass<P: Platform>(image: &P::Texture) -> RenderPassDesc<'_, P> {
    RenderPassDesc::of_color(AttachmentDesc {
        load_action: LOAD_ACTION_CLEAR,
        clear: ClearColor::default(),
        ..AttachmentDesc::color(image)
    })
}

/// `shape` took its fill ([`fill`], [`fill_from`], [`fill_clears`]): it owes none and holds no
/// write the buffer lacks; counted in `counts`.
fn filled<T>(shape: &mut Shape<T>, counts: &mut ShapeCounts) {
    shape.owed = false;
    shape.clean();
    counts.fills += 1;
    counts.filled_bytes += shape.bytes;
    counts.plane_fills += u64::from(shape.plane);
    if std::mem::take(&mut shape.video) {
        counts.video_fills += 1;
        counts.video_filled_bytes += shape.bytes;
    }
}

/// A buffer that holds some of a surface's bytes for a fill straight from its pages
/// ([`fill_from`]): the buffer, the surface's bytes it holds, and the offset in it of the first.
pub(crate) type Source<'a, B> = (&'a B, std::ops::Range<u64>, u64);

/// Encodes on `blit` a copy into each shape of `table` that `pick` picks of its bytes straight
/// from the surface's pages, with none through the cache's buffer (`surface_cache`'s module doc,
/// "Straight fills"): from `sources`, the pages' view, or the pieces a staged fill copied them
/// into, which together hold every byte of the shapes. A shape's rows go in runs, each of the
/// rows that lie in one source; a row that crosses a source's end goes in parts split there,
/// each its own texels, which the caller made sure the split lies between
/// (`SurfaceCache::fills_straight`). The shape then owes no fill and holds no write the buffer
/// lacks, as [`fill`] leaves it, counted in `counts` as a fill and as one made straight, with the
/// copies encoded. A row no source holds ends its shape's copies there. Refused where the
/// platform refused a copy (`super`'s module doc, "Refused copies"): that copy's shape owes its
/// fill still.
pub(crate) fn fill_from<P: Platform>(
    blit: &P::BlitEncoder,
    sources: &[Source<'_, P::Buffer>],
    table: &mut ShapeTable<P::Texture>,
    pick: &dyn Fn(&Shape<P::Texture>) -> bool,
    counts: &mut ShapeCounts,
) -> RaiseResult<Encoded> {
    const ON: OnFault = OnFault::Return;
    let source_of = |byte: u64| sources.iter().find(|(_, held, _)| held.contains(&byte));
    let mut whole = Encoded::RECORDED;
    for shape in table.iter_mut().filter(|s| pick(s)) {
        let key = shape.key;
        let mut took = Encoded::RECORDED;
        let row = key.width.saturating_mul(key.texel_bytes);
        let mut y = 0;
        'rows: while y < key.height {
            let start = (key.offset).saturating_add(y.saturating_mul(key.bytes_per_row));
            let end = start.saturating_add(row);
            let Some(&(buffer, ref held, at)) = source_of(start) else {
                break;
            };
            if end <= held.end {
                // The rows from `y` that end in this source.
                let rows = ((held.end - end).checked_div(key.bytes_per_row))
                    .map_or(1, |more| more.saturating_add(1))
                    .min(key.height - y);
                let encoded = blit.encode(
                    ON,
                    BlitCmd::CopyBufferToTexture {
                        source_buffer: Some(buffer),
                        source_offset: at + (start - held.start),
                        source_bytes_per_row: key.bytes_per_row,
                        source_bytes_per_image: key.bytes_per_row.saturating_mul(rows),
                        source_size: MtlSize::new(key.width, rows, 1),
                        destination_texture: Some(&shape.image),
                        destination_slice: 0,
                        destination_level: 0,
                        destination_origin: MtlOrigin { x: 0, y, z: 0 },
                        options: None,
                    },
                )?;
                fold(&mut took, encoded);
                counts.straight_copies += 1;
                y += rows;
                continue;
            }
            // The row crosses its source's end: each part from the source that holds it.
            let mut from = start;
            while from < end {
                let Some(&(buffer, ref held, at)) = source_of(from) else {
                    break 'rows;
                };
                let part = held.end.min(end) - from;
                let encoded = blit.encode(
                    ON,
                    BlitCmd::CopyBufferToTexture {
                        source_buffer: Some(buffer),
                        source_offset: at + (from - held.start),
                        source_bytes_per_row: part,
                        source_bytes_per_image: part,
                        source_size: MtlSize::new(part / key.texel_bytes, 1, 1),
                        destination_texture: Some(&shape.image),
                        destination_slice: 0,
                        destination_level: 0,
                        destination_origin: MtlOrigin {
                            x: (from - start) / key.texel_bytes,
                            y,
                            z: 0,
                        },
                        options: None,
                    },
                )?;
                fold(&mut took, encoded);
                counts.straight_copies += 1;
                counts.straight_split_rows += u64::from(from == start);
                from += part;
            }
            y += 1;
        }
        fold(&mut whole, took);
        if !took.recorded() {
            continue;
        }
        counts.straight_fills += 1;
        counts.straight_bytes += shape.bytes;
        filled(shape, counts);
    }
    Ok(whole)
}

/// Encodes in `cb`, in a blit encoder of its own, a copy of each shape of `table` that `pick`
/// picks into `buffer`, a cache's, its whole extent at its place ([`ShapeKey::span`]): the ids of
/// the shapes copied, for [`ShapeTable::written_back`] once `cb` is committed, and whether every
/// copy was recorded. Shapes agree where they overlap (rule 1), so their order is free. None
/// where it picks none. Refused where the platform made no encoder or refused a command
/// (`super`'s module doc, "Refused copies"): a shape whose copy it refused, or every shape where
/// it refused the encoder or its end, is not among the ids, and stays dirty.
pub(crate) fn write_back<P: Platform>(
    cb: &P::CommandBuffer,
    buffer: &P::Buffer,
    table: &ShapeTable<P::Texture>,
    pick: impl Fn(&Shape<P::Texture>) -> bool,
) -> RaiseResult<(Vec<u64>, Encoded)> {
    const ON: OnFault = OnFault::Return;
    if !table.iter().any(&pick) {
        return Ok((Vec::new(), Encoded::RECORDED));
    }
    let Some(blit) = cb.blit_encoder(ON)? else {
        return Ok((Vec::new(), Encoded::REFUSED));
    };
    let (mut ids, mut whole) = write_back_on::<P>(&blit, buffer, table, pick)?;
    let ended = blit.encode(ON, BlitCmd::EndEncoding)?;
    fold(&mut whole, ended);
    if !ended.recorded() {
        ids.clear();
    }
    Ok((ids, whole))
}

/// [`write_back`]'s copies, encoded on `blit`, an encoder already open, which they leave open:
/// the ids of the shapes copied, and whether every copy was recorded, a shape whose copy the
/// platform refused not among the ids.
pub(crate) fn write_back_on<P: Platform>(
    blit: &P::BlitEncoder,
    buffer: &P::Buffer,
    table: &ShapeTable<P::Texture>,
    pick: impl Fn(&Shape<P::Texture>) -> bool,
) -> RaiseResult<(Vec<u64>, Encoded)> {
    const ON: OnFault = OnFault::Return;
    let mut ids = Vec::new();
    let mut whole = Encoded::RECORDED;
    for shape in table.iter().filter(|s| pick(s)) {
        let key = shape.key;
        let encoded = blit.encode(
            ON,
            BlitCmd::CopyTextureToBuffer {
                source_texture: Some(&shape.image),
                source_slice: 0,
                source_level: 0,
                source_origin: MtlOrigin::default(),
                source_size: MtlSize::new(key.width, key.height, 1),
                destination_buffer: Some(buffer),
                destination_offset: key.offset,
                destination_bytes_per_row: key.bytes_per_row,
                destination_bytes_per_image: key.bytes_per_row.saturating_mul(key.height),
                options: None,
            },
        )?;
        fold(&mut whole, encoded);
        if encoded.recorded() {
            ids.push(shape.id());
        }
    }
    Ok((ids, whole))
}

/// Encodes on `blit` a copy of each shape of `table` that `pick` picks straight into `targets`,
/// with none into the cache's buffer (`super`'s module doc, "Straight downloads"): the staging
/// pieces the cache's pages take its bytes from, each holding the
/// surface's bytes of its range at its offset there, at the surface's pitch. A shape's rows go in
/// runs, each of the rows that lie whole in one target, at their places, so the bytes beside them
/// are left as the target holds them; the caller made sure that each row lies in one target
/// (`SurfaceCache::straight_out`). The ids of the shapes copied whole, and whether every copy was
/// recorded; a row no target holds whole refuses its shape's copy. Refused where the platform
/// refused a command (`super`'s module doc, "Refused copies"), the shape not among the ids.
pub(crate) fn download_into<P: Platform>(
    blit: &P::BlitEncoder,
    targets: &[Source<'_, P::Buffer>],
    table: &ShapeTable<P::Texture>,
    pick: &dyn Fn(&Shape<P::Texture>) -> bool,
) -> RaiseResult<(Vec<u64>, Encoded)> {
    const ON: OnFault = OnFault::Return;
    let mut ids = Vec::new();
    let mut whole = Encoded::RECORDED;
    for shape in table.iter().filter(|s| pick(s)) {
        let key = shape.key;
        let mut took = Encoded::RECORDED;
        let row = key.width.saturating_mul(key.texel_bytes);
        let mut y = 0;
        while y < key.height {
            let start = (key.offset).saturating_add(y.saturating_mul(key.bytes_per_row));
            let end = start.saturating_add(row);
            let target =
                (targets.iter()).find(|(_, held, _)| held.start <= start && end <= held.end);
            let Some(&(buffer, ref held, at)) = target else {
                took = Encoded::REFUSED;
                break;
            };
            // The rows from `y` that end in this target.
            let rows = ((held.end - end).checked_div(key.bytes_per_row))
                .map_or(1, |more| more.saturating_add(1))
                .min(key.height - y);
            let encoded = blit.encode(
                ON,
                BlitCmd::CopyTextureToBuffer {
                    source_texture: Some(&shape.image),
                    source_slice: 0,
                    source_level: 0,
                    source_origin: MtlOrigin { x: 0, y, z: 0 },
                    source_size: MtlSize::new(key.width, rows, 1),
                    destination_buffer: Some(buffer),
                    destination_offset: at + (start - held.start),
                    destination_bytes_per_row: key.bytes_per_row,
                    destination_bytes_per_image: key.bytes_per_row.saturating_mul(rows),
                    options: None,
                },
            )?;
            fold(&mut took, encoded);
            y += rows;
        }
        fold(&mut whole, took);
        if took.recorded() {
            ids.push(shape.id());
        }
    }
    Ok((ids, whole))
}

/// Encodes in `cb` rule 1's copy of the shape `source` of `table`, which the encoder just ended
/// may have written, into each of its plane's shapes `into` ([`ShapeKey::overlap`]): in a blit
/// encoder of its own, which first waits for `fence`, the writers'
/// (`SurfaceCaches::writes_fence`), the source's texels that the others overlap go into
/// `buffer`, the cache's, at their place, all of them where `whole` (a guest texture over the
/// buffer lives, the module doc's "Textures over the buffer"); in a second, each of the others
/// takes its overlap from there. Through the buffer, the copy moves bytes whatever the shapes' formats, as a fill does,
/// and the buffer only takes a write early that the source, dirty, copies into it again. A
/// texel of another shape that the source's rows cover only in part (one wider than the
/// source's, at the end of its rows) keeps its bytes, counted in `counts`
/// ([`ShapeCounts::straddled`]). Nothing where `into` names no shape and not `whole`, or the
/// table holds no `source`. Refused where the platform made no encoder or refused a command (`super`'s module
/// doc, "Refused copies"); the other shapes take nothing where it refused the wait or the copy
/// into the buffer.
pub(crate) fn copy_overlaps<P: Platform>(
    cb: &P::CommandBuffer,
    buffer: &P::Buffer,
    table: &ShapeTable<P::Texture>,
    (source, into, whole_source): (u64, &[u64], bool),
    fence: Option<&P::Fence>,
    counts: &mut ShapeCounts,
) -> RaiseResult<Encoded> {
    const ON: OnFault = OnFault::Return;
    let Some(from) = table.iter().find(|s| s.id() == source) else {
        return Ok(Encoded::RECORDED);
    };
    let key = from.key;
    let targets: Vec<&Shape<P::Texture>> = (table.iter())
        .filter(|s| s.id() != source && into.contains(&s.id()))
        .collect();
    let all = whole_source.then(|| (key.width.saturating_mul(key.texel_bytes), key.height));
    let Some((bytes, rows)) = (targets.iter().map(|t| from.key.overlap(&t.key)))
        .chain(all)
        .reduce(|(b, r), (bytes, rows)| (b.max(bytes), r.max(rows)))
    else {
        return Ok(Encoded::RECORDED);
    };
    let Some(blit) = cb.blit_encoder(ON)? else {
        return Ok(Encoded::REFUSED);
    };
    let mut whole = Encoded::RECORDED;
    if let Some(fence) = fence {
        fold(
            &mut whole,
            blit.encode(ON, BlitCmd::WaitForFence { fence })?,
        );
    }
    if whole.recorded() {
        let encoded = blit.encode(
            ON,
            BlitCmd::CopyTextureToBuffer {
                source_texture: Some(&from.image),
                source_slice: 0,
                source_level: 0,
                source_origin: MtlOrigin::default(),
                source_size: MtlSize::new(bytes.div_ceil(key.texel_bytes), rows, 1),
                destination_buffer: Some(buffer),
                destination_offset: key.offset,
                destination_bytes_per_row: key.bytes_per_row,
                destination_bytes_per_image: key.bytes_per_row.saturating_mul(rows),
                options: None,
            },
        )?;
        fold(&mut whole, encoded);
        if encoded.recorded() {
            let moved = bytes.div_ceil(key.texel_bytes) * key.texel_bytes * rows;
            let (copies, moved_code) = if whole_source {
                (WHOLE_OUTS, WHOLE_OUT_BYTES)
            } else {
                (OVERLAP_SOURCES, OVERLAP_SOURCE_BYTES)
            };
            reims_vgpu_vulkan::answer::count_measure(copies);
            reims_vgpu_vulkan::answer::count_measure_by(moved_code, moved);
        }
    }
    fold(&mut whole, blit.encode(ON, BlitCmd::EndEncoding)?);
    // The others take nothing of a buffer the source's overlap did not reach.
    if !whole.recorded() || targets.is_empty() {
        return Ok(whole);
    }
    let Some(blit) = cb.blit_encoder(ON)? else {
        return Ok(Encoded::REFUSED);
    };
    for target in targets {
        let (bytes, rows) = key.overlap(&target.key);
        let texel = target.key.texel_bytes;
        let width = bytes / texel;
        if width * texel < bytes {
            counts.straddled += 1;
        }
        if width == 0 || rows == 0 {
            continue;
        }
        let encoded = blit.encode(
            ON,
            BlitCmd::CopyBufferToTexture {
                source_buffer: Some(buffer),
                source_offset: key.offset,
                source_bytes_per_row: key.bytes_per_row,
                source_bytes_per_image: key.bytes_per_row.saturating_mul(rows),
                source_size: MtlSize::new(width, rows, 1),
                destination_texture: Some(&target.image),
                destination_slice: 0,
                destination_level: 0,
                destination_origin: MtlOrigin::default(),
                options: None,
            },
        )?;
        fold(&mut whole, encoded);
        counts.overlap_copies += 1;
        counts.overlap_bytes += width * rows * texel;
        reims_vgpu_vulkan::answer::count_measure(OVERLAP_COPIES);
        reims_vgpu_vulkan::answer::count_measure_by(OVERLAP_COPY_BYTES, width * rows * texel);
        if target.key.storage != key.storage {
            counts.order_copies += 1;
            counts.order_bytes += width * rows * texel;
            reims_vgpu_vulkan::answer::count_kind(ORDER_COPIES);
            reims_vgpu_vulkan::answer::count_measure_by(ORDER_COPY_BYTES, width * rows * texel);
        }
    }
    fold(&mut whole, blit.encode(ON, BlitCmd::EndEncoding)?);
    Ok(whole)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A format's info as Metal answers it: a format of texels' words from +0x18 are its bytes, a
    /// packed word and two more; a format of blocks' its block's.
    fn info(block_bytes: u64, blocks: bool) -> PixelFormatInfo {
        PixelFormatInfo {
            flags: if blocks { BLOCKS } else { 0 },
            block_bytes,
            block_width: if blocks { 4 } else { block_bytes * 257 },
            ..PixelFormatInfo::default()
        }
    }

    fn key(width: u64, texel: u64) -> ShapeKey {
        ShapeKey {
            plane: 0,
            offset: 0,
            bytes_per_row: 4096,
            width,
            height: 64,
            texel_bytes: texel,
            storage: true,
        }
    }

    /// An `R32Uint` texture over a `BGRA8Unorm` surface is the same shape, a view of its image;
    /// compressed, 4:2:2, YCbCr, depth and stencil formats take no shape.
    #[test]
    fn same_sized_colour_formats_share_a_shape() {
        assert_eq!(texel_bytes(80, &info(4, false)), Some(4));
        assert_eq!(texel_bytes(53, &info(4, false)), Some(4));
        assert_eq!(texel_bytes(10, &info(1, false)), Some(1));
        assert_eq!(texel_bytes(252, &info(4, false)), None, "depth");
        assert_eq!(texel_bytes(240, &info(4, true)), None, "4:2:2");
        assert_eq!(texel_bytes(130, &info(8, true)), None, "compressed");
        assert_eq!(texel_bytes(500, &info(1, false)), None, "two-plane YCbCr");
        assert_eq!(texel_bytes(80, &info(0, false)), None, "no bytes");
    }

    /// A shape refused in place at its make for a why that may pass is movable, with a texture
    /// made over it, of its textures' usages together, Unknown taking every one; its move tried
    /// [`MOVE_TRIES`] times and then refused for good is not, nor is one the platform refused
    #[test]
    fn a_shape_refused_for_a_passing_why_is_movable_until_refused_for_good() {
        let mut table: ShapeTable<u32> = ShapeTable::default();
        let plain = ShapeKey {
            storage: false,
            ..key(32, 4)
        };
        let (a, _) = table.insert(plain, 1, true, 0);
        let (b, _) = table.insert(key(16, 4), 2, true, 0);
        let all = |_: &ShapeKey| true;
        table.refused(a.id(), "no-pages");
        assert!(!table.any_movable(0), "no texture made over it yet");
        table.asked(a.id(), 0x1, 80);
        table.asked(a.id(), 0x4, 81);
        assert_eq!(
            table.movable(0, all).map(|(id, _, _, usage)| (id, usage)),
            Some((a.id(), 0x5))
        );
        table.asked(b.id(), 0x2, 80);
        table.asked(b.id(), 0, 80);
        table.refused(b.id(), "pitch");
        assert_eq!(
            table.movable(0, |k| *k == key(16, 4)),
            None,
            "the platform's why"
        );
        for tries in 1..=MOVE_TRIES {
            assert_eq!(table.move_raced(a.id()), tries);
        }
        table.refused(a.id(), "raced");
        assert!(!table.any_movable(0));
        table.refused(b.id(), "behind");
        assert_eq!(
            table.movable(0, all).map(|(id, _, _, usage)| (id, usage)),
            Some((b.id(), 0)),
            "Unknown takes every use"
        );
    }

    /// The GPU's time in a command buffer that copies shapes is each one's by its bytes, and a
    /// shape is movable from the price of a move on: one that may never move is given none, and a
    /// promotion hands what a plain shape's copies cost to its storage shape
    #[test]
    fn a_shape_is_movable_once_its_part_of_its_copies_reaches_the_price() {
        let mut table: ShapeTable<u32> = ShapeTable::default();
        let plain = ShapeKey {
            storage: false,
            ..key(32, 4)
        };
        let (a, _) = table.insert(plain, 1, true, 0);
        let (b, _) = table.insert(key(32, 12), 2, true, 0);
        let (c, _) = table.insert(key(64, 4), 3, true, 0);
        for (id, why) in [(a.id(), "no-pages"), (b.id(), "busy"), (c.id(), "pitch")] {
            table.asked(id, 0x1, 80);
            table.refused(id, why);
        }
        let first =
            |table: &ShapeTable<u32>, price| (table.movable(price, |_| true)).map(|(id, ..)| id);
        assert_eq!(first(&table, 0), Some(a.id()), "no price");
        assert!(!table.any_movable(1), "nothing copied yet");
        // A quarter of the bytes that may move are a's, the rest b's; c, refused for good, has no
        // part.
        table.copied(|_| true).took(400);
        assert_eq!(first(&table, 100), Some(a.id()));
        assert_eq!(first(&table, 101), Some(b.id()));
        assert!(table.any_movable(300) && !table.any_movable(301));
        table.copied(|s| s.id() == a.id()).took(300);
        table.copied(|s| s.id() == a.id()).staged(100);
        table.copied(|_| true).staged(0);
        assert_eq!(first(&table, 500), Some(a.id()));
        table.copied(|s| s.id() == c.id()).took(1_000);
        assert!(!table.any_movable(501));
        // A copy the platform gave no time: a move of its shape has no price to reach.
        table.copied(|s| s.id() == b.id()).took(0);
        table.copied(|s| s.id() == b.id()).took(400);
        assert_eq!(first(&table, 501), Some(b.id()));
        assert_eq!(first(&table, u64::MAX), Some(b.id()));

        let (storage, _) = table.insert(key(32, 4), 4, true, 0);
        table.asked(storage.id(), 0x2, 80);
        table.refused(storage.id(), "behind");
        assert!(table.promote(a.id(), storage.id(), true).is_some());
        let promoted = |price| (table.movable(price, |k| *k == key(32, 4))).map(|(id, ..)| id);
        assert_eq!(promoted(500), Some(storage.id()));
        assert_eq!(promoted(501), None);
    }

    /// A promotion moves a plain shape's references and write into the storage shape of its
    /// extent: each reference names the storage shape from then on and counts among its
    /// references, the storage shape is dirty where the plain one was and owes no fill where the
    /// plain one's image was copied into it, and the plain shape goes. The storage shape holds
    /// the plain image, its bytes counted with its own, until the plain shape's last reference
    /// goes, then gives it up. A plane shape, and a plain shape of another extent, is not
    /// promotable
    /// A storage shape's image in place is viewed in its own textures' formats and in those of
    /// the plain shape of its extent it would promote, whose views its promotion makes its own,
    /// so its move takes `PixelFormatView` for them (an `R8Uint` storage shape beside an
    /// `R8Unorm` plain one, boot 85063); a plain shape's are its textures' alone, and so
    /// are a storage shape's with no plain shape of its extent
    #[test]
    fn a_storage_shape_is_viewed_in_the_formats_of_the_plain_shape_it_would_promote() {
        let mut table: ShapeTable<u32> = ShapeTable::default();
        let plain_key = ShapeKey {
            storage: false,
            ..key(32, 1)
        };
        let (plain, _) = table.insert(plain_key, 1, false, 0);
        table.asked(plain.id(), 0x5, 10);
        let (storage, _) = table.insert(key(32, 1), 2, true, 0);
        table.asked(storage.id(), 0x3, 13);
        let (alone, _) = table.insert(key(16, 1), 3, true, 0);
        table.asked(alone.id(), 0x3, 13);
        assert_eq!(table.view_formats(storage.id()), [13, 10]);
        assert_eq!(table.view_formats(plain.id()), [10]);
        assert_eq!(table.view_formats(alone.id()), [13]);
        assert!(table.view_formats(99).is_empty());
        let usage = super::super::super::surface_shapes::move_usage(13, 0x3, &[13, 10]);
        assert_eq!(
            usage,
            Some(0x13),
            "PixelFormatView beside the textures' usages"
        );
    }

    #[test]
    fn a_promotion_moves_a_plain_shapes_references_and_write_into_the_storage_shape() {
        let mut table: ShapeTable<u32> = ShapeTable::default();
        let plain_key = ShapeKey {
            storage: false,
            ..key(32, 4)
        };
        let (plain, _) = table.insert(plain_key, 1, false, 0);
        let other = table.insert(
            ShapeKey {
                width: 16,
                ..plain_key
            },
            2,
            true,
            0,
        );
        let (storage, _) = table.insert(key(32, 4), 3, true, 0);
        assert!(table.mark_dirty(plain.id()));
        let (plain_id, storage_id) = (plain.id(), storage.id());
        assert_eq!(table.promotable(&key(32, 4)), Some((plain_id, storage_id)));
        assert_eq!(
            table.promotable(&key(16, 4)),
            None,
            "no storage shape of its extent"
        );
        assert_eq!(table.promoting(plain_id, storage_id), Some((&1, &3, true)));

        let bytes = plain_key.bytes();
        let held = table.promote(plain_id, storage_id, true);
        assert_eq!(held, Some(bytes), "its image held");
        assert_eq!(
            plain.id(),
            storage_id,
            "the reference names the storage shape"
        );
        let into = table.iter().find(|s| s.id() == storage_id).unwrap();
        assert_eq!((into.dirty, into.owed, into.references()), (true, false, 2));
        assert!(into.promoted());
        assert_eq!(
            into.bytes,
            2 * bytes,
            "the plain image's bytes counted with it"
        );
        assert!(table.let_go_of_held().is_empty(), "its texture lives");
        let later = plain.clone_ref();
        drop(plain);
        assert!(table.let_go_of_held().is_empty(), "a reference lives");
        drop(later);
        let into = table.iter().find(|s| s.id() == storage_id).unwrap();
        assert_eq!(into.references(), 1);
        assert_eq!(
            table.let_go_of_held(),
            [(1, bytes)],
            "its last reference gone"
        );
        let into = table.iter().find(|s| s.id() == storage_id).unwrap();
        assert_eq!(into.bytes, bytes);
        assert!(into.promoted(), "its references still name it");
        assert_eq!(table.iter().count(), 2);
        assert_eq!(table.promotable(&key(32, 4)), None, "promoted once");
        drop((other, storage));

        let mut planes: ShapeTable<u32> = ShapeTable::default();
        let (_plane, _) = planes.insert_plane(plain_key, 1, false, 0);
        let (_storage, _) = planes.insert(key(32, 4), 2, true, 0);
        assert_eq!(planes.promotable(&key(32, 4)), None, "a plane shape");
    }

    /// An image's bytes are its texels'; its span in the buffer ends at its last row's texels.
    #[test]
    fn a_shape_counts_its_texels_and_span() {
        let mut k = key(100, 4);
        assert_eq!(k.bytes(), 100 * 64 * 4);
        assert_eq!(k.span(), 0..63 * 4096 + 400);
        k.offset = 8192;
        assert_eq!(k.span(), 8192..8192 + 63 * 4096 + 400);
    }

    /// Every two shapes of a plane overlap from its first texel: as wide as the narrower one's
    /// rows, by their bytes whatever each texel's, and as high as the lower one; a shape of
    /// another plane, place or pitch is not of the plane
    #[test]
    fn two_shapes_of_a_plane_overlap_from_its_first_texel() {
        let wide = key(32, 4);
        let narrow = ShapeKey {
            height: 100,
            ..key(12, 8)
        };
        assert!(wide.same_plane(&narrow));
        assert_eq!(wide.overlap(&narrow), (12 * 8, 64));
        assert_eq!(narrow.overlap(&wide), (12 * 8, 64));
        assert_eq!(wide.overlap(&key(64, 1)), (64, 64));
        for other in [
            ShapeKey { plane: 1, ..wide },
            ShapeKey { offset: 64, ..wide },
            ShapeKey {
                bytes_per_row: 8192,
                ..wide
            },
        ] {
            assert!(!wide.same_plane(&other));
        }
    }

    /// The same shape made again is found, with another reference; references count as long as
    /// they live, and their drop needs nothing of the table.
    #[test]
    fn references_count_while_their_textures_live() {
        let mut table = ShapeTable::<u32>::default();
        let (first, again) = table.insert(key(100, 4), 7, true, 1);
        assert_eq!(again, Again::No);
        let shape = table.iter().next().unwrap();
        assert_eq!(
            (shape.references(), shape.owed, shape.dirty),
            (1, true, false)
        );
        let (second, found) = table.find(&key(100, 4), 2).unwrap();
        assert_eq!(found.image, 7);
        assert_eq!(second.id(), first.id());
        let view = second.clone_ref();
        assert_eq!(table.iter().next().unwrap().references(), 3);
        drop((first, second));
        assert_eq!(table.iter().next().unwrap().references(), 1);
        drop(view);
        assert!(!table.iter().next().unwrap().referenced());
        assert!(
            table.find(&key(101, 4), 3).is_none(),
            "another width, another shape"
        );
    }

    /// A shape tells its table's [`Idle`] as it comes to wait for the age rule: at its last
    /// reference's drop, and, unreferenced, as it is made clean; not at a drop that leaves a
    /// reference, nor as a referenced shape or one that was not dirty is made clean.
    #[test]
    fn a_shape_tells_its_tables_idle_as_it_comes_to_wait() {
        let told = Arc::new(AtomicUsize::new(0));
        let idle: Idle = {
            let told = Arc::clone(&told);
            Arc::new(move || {
                told.fetch_add(1, Ordering::Relaxed);
            })
        };
        let told = || told.load(Ordering::Relaxed);
        let mut table = ShapeTable::<u32>::with_idle(Some(idle));
        let (first, _) = table.insert(key(100, 4), 7, true, 1);
        let view = first.clone_ref();
        drop(first);
        assert_eq!(told(), 0, "a reference left");
        assert!(table.mark_dirty(view.id()));
        table.iter_mut().for_each(Shape::clean);
        assert_eq!(told(), 0, "referenced");
        assert!(table.mark_dirty(view.id()));
        drop(view);
        assert_eq!(told(), 1, "its last reference");
        table.iter_mut().for_each(Shape::clean);
        assert_eq!(told(), 2, "unreferenced, made clean");
        table.iter_mut().for_each(Shape::clean);
        assert_eq!(told(), 2, "not dirty");
        let mut untold = ShapeTable::<u32>::default();
        drop(untold.insert(key(101, 4), 8, true, 2));
        assert_eq!(told(), 2, "another table's");
    }

    /// Every referenced shape is kept, and of the unreferenced the four most recently used; a
    /// shape made again after its drop is told so.
    #[test]
    fn the_bound_keeps_referenced_and_four_recent() {
        let mut table = ShapeTable::<u64>::default();
        let held: Vec<ShapeRef> = (0..3)
            .map(|w| table.insert(key(10 + w, 4), w, false, w).0)
            .collect();
        for w in 3..9 {
            drop(table.insert(key(10 + w, 4), w, false, w));
        }
        assert_eq!(table.iter().count(), 9);
        let gone = table.sweep(&mut ShapeCounts::default());
        let mut gone: Vec<u64> = gone.iter().map(|s| s.image).collect();
        gone.sort_unstable();
        assert_eq!(gone, vec![3, 4], "the two least recently used unreferenced");
        assert_eq!(table.iter().count(), 7);
        assert!(
            table.sweep(&mut ShapeCounts::default()).is_empty(),
            "within the bound"
        );
        let (_, again) = table.insert(key(13, 4), 3, true, 20);
        assert_eq!(again, Again::Dropped, "made again after its drop");
        let (_, again) = table.insert(key(50, 4), 50, true, 21);
        assert_eq!(again, Again::No);
        drop(held);
    }

    /// What the shapes hold counts the referenced ones and their references, the unreferenced
    /// ones, and of those the ones past the bound, the least recently used, until a sweep drops
    /// them.
    #[test]
    fn the_live_counts_tell_the_unreferenced_past_the_bound() {
        let mut table = ShapeTable::<u64>::default();
        let first = table.insert(key(10, 4), 0, false, 0).0;
        let again = first.clone_ref();
        for w in 1..7 {
            drop(table.insert(key(10 + w, 4), w, false, w));
        }
        let live = table.live();
        assert_eq!(live.shapes, 7);
        assert_eq!((live.referenced, live.references), (1, 2));
        assert_eq!(live.unreferenced, 6);
        assert_eq!(
            live.unreferenced_bytes,
            (11..17).map(|w| key(w, 4).bytes()).sum::<u64>()
        );
        assert_eq!(live.past_bound, 2, "the two least recently used of six");
        assert_eq!(
            live.past_bound_bytes,
            key(11, 4).bytes() + key(12, 4).bytes()
        );
        assert_eq!(live.bytes, table.bytes());
        drop(table.sweep(&mut ShapeCounts::default()));
        let live = table.live();
        assert_eq!((live.shapes, live.unreferenced, live.past_bound), (5, 4, 0));
        drop((first, again));
        assert_eq!((table.live().referenced, table.live().unreferenced), (0, 5));
        assert_eq!(
            table.live().past_bound,
            1,
            "its last texture gone, a fifth unreferenced"
        );
        let mut sum = ShapesLive::default();
        sum.add(&table.live());
        sum.add(&table.live());
        assert_eq!((sum.shapes, sum.past_bound), (10, 2));
    }

    /// A storage shape serves every texture of its extent, and is found first; a plain shape
    /// serves only a texture that takes no storage; a texture that takes storage over a plane
    /// with only a plain shape finds none, and makes a second kind there.
    #[test]
    fn a_storage_shape_serves_every_texture_of_its_extent() {
        let plain = ShapeKey {
            storage: false,
            ..key(100, 4)
        };
        let storage = key(100, 4);
        let mut table = ShapeTable::<u32>::default();
        let (held_plain, _) = table.insert(plain, 1, true, 1);
        assert_eq!(table.find(&plain, 2).map(|(_, s)| s.image), Some(1));
        assert!(
            table.find(&storage, 3).is_none(),
            "a plain shape takes no storage"
        );
        assert!(table.holds_other_kind(&storage));
        assert!(!table.holds_other_kind(&plain));
        let (held_storage, _) = table.insert(storage, 2, true, 4);
        assert_eq!(table.find(&plain, 5).map(|(_, s)| s.image), Some(2));
        assert_eq!(table.find(&storage, 6).map(|(_, s)| s.image), Some(2));
        let other = ShapeKey {
            storage: false,
            ..key(50, 4)
        };
        assert!(table.find(&other, 7).is_none(), "another extent");
        drop((held_plain, held_storage));
    }

    /// The bound drops a plain shape that a storage shape of its extent supersedes once nothing
    /// references it, however few shapes the table holds, and a dirty one only once it is
    /// written back; a plain shape of another extent stays within the bound.
    #[test]
    fn the_bound_drops_a_superseded_plain_shape() {
        let plain = |width| ShapeKey {
            storage: false,
            ..key(width, 4)
        };
        let mut table = ShapeTable::<u64>::default();
        let (held, _) = table.insert(plain(100), 1, false, 1);
        drop(table.insert(plain(50), 2, false, 2));
        let (storage, _) = table.insert(key(100, 4), 3, false, 3);
        let mut counts = ShapeCounts::default();
        assert!(
            table.sweep(&mut counts).is_empty(),
            "the plain shape is referenced"
        );
        assert!(table.mark_dirty(held.id()));
        let id = held.id();
        drop(held);
        assert!(
            table.sweep(&mut counts).is_empty(),
            "dirty, kept until written back"
        );
        assert_eq!(counts.kept_dirty, 1);
        table.written_back(&[id], &mut counts);
        let gone: Vec<u64> = table.sweep(&mut counts).iter().map(|s| s.image).collect();
        assert_eq!(gone, vec![1]);
        assert_eq!(
            table.iter().count(),
            2,
            "the storage shape and the other extent's"
        );
        drop(storage);
    }

    /// A use of the surface counts as a use of each shape a texture references then, and of
    /// no other: a shape whose texture goes ranks by the surface's last use while it was held.
    #[test]
    fn a_use_of_the_surface_touches_its_referenced_shapes() {
        let mut table = ShapeTable::<u64>::default();
        let (held, _) = table.insert(key(10, 4), 10, false, 0);
        for w in 11..14 {
            drop(table.insert(key(w, 4), w, false, w));
        }
        assert!(table.any_referenced());
        table.touch(30);
        drop(held);
        assert!(!table.any_referenced());
        drop(table.insert(key(15, 4), 15, false, 31));
        let gone: Vec<u64> = (table.sweep(&mut ShapeCounts::default()).iter())
            .map(|s| s.image)
            .collect();
        assert_eq!(
            gone,
            vec![11],
            "the oldest untouched, not the one held until 30"
        );
    }

    /// The budget trims the least recently used unreferenced shape first, never a referenced one;
    /// the bytes go with it.
    #[test]
    fn the_budget_trims_unreferenced_oldest_first() {
        let mut table = ShapeTable::<u64>::default();
        let kept = table.insert(key(1, 4), 1, false, 5).0;
        drop(table.insert(key(2, 4), 2, false, 7));
        drop(table.insert(key(3, 4), 3, false, 6));
        let bytes = table.bytes();
        let (used, id) = table.oldest_unreferenced().unwrap();
        assert_eq!(used, 6);
        let shape = table.take_id(id).unwrap();
        assert_eq!(shape.image, 3);
        assert_eq!(table.bytes(), bytes - shape.bytes);
        let (_, id) = table.oldest_unreferenced().unwrap();
        assert_eq!(table.take_id(id).unwrap().image, 2);
        assert!(table.oldest_unreferenced().is_none());
        assert_eq!(table.iter().count(), 1);
        drop(kept);
    }

    /// A dirty shape is kept past the bound and the budget, counted, until it is written back
    /// (rule 3); then the next sweep lets it go. Only the shapes written back are made clean.
    #[test]
    fn a_dirty_shape_stays_until_it_is_written_back() {
        let mut table = ShapeTable::<u64>::default();
        let ids: Vec<u64> = (0..6)
            .map(|w| {
                let (reference, _) = table.insert(key(10 + w, 4), w, false, w);
                reference.id()
            })
            .collect();
        assert!(table.mark_dirty(ids[0]));
        assert!(table.mark_dirty(ids[2]));
        assert!(!table.mark_dirty(u64::MAX), "not the table's");
        let mut counts = ShapeCounts::default();
        let gone: Vec<u64> = table.sweep(&mut counts).iter().map(|s| s.image).collect();
        assert_eq!(gone, vec![1], "the oldest clean one");
        assert_eq!(counts.kept_dirty, 1);
        assert_eq!(table.oldest_unreferenced().map(|(used, _)| used), Some(3));
        table.written_back(&[ids[0], ids[3]], &mut counts);
        assert_eq!(
            (counts.written_back, counts.written_back_bytes),
            (1, 10 * 64 * 4)
        );
        assert!(table.iter().any(|s| s.dirty), "the one not written back");
        let gone: Vec<u64> = table.sweep(&mut counts).iter().map(|s| s.image).collect();
        assert_eq!(gone, vec![0]);
        assert_eq!(counts.kept_dirty, 1);
    }

    /// The age rule takes out each unreferenced shape last used before its cut, though the bound
    /// would keep it, counted with its bytes, and a shape made again after it is told so; a
    /// shape used since, a referenced one, a dirty one and a plane shape stay
    #[test]
    fn unreferenced_shapes_unused_for_the_period_go() {
        let period = u64::try_from(UNREFERENCED_FOR.as_nanos()).unwrap();
        let mut table = ShapeTable::<u64>::default();
        let held = table.insert(key(10, 4), 10, false, 0).0;
        drop(table.insert(key(11, 4), 11, false, 0));
        let dirty = table.insert(key(12, 4), 12, false, 0).0;
        assert!(table.mark_dirty(dirty.id()));
        drop(dirty);
        let plane = ShapeKey {
            plane: 1,
            offset: 64 * 4096,
            ..key(13, 4)
        };
        drop(table.insert_plane(plane, 13, false, 0));
        drop(table.insert(key(14, 4), 14, false, 0));
        drop(table.find(&key(14, 4), period / 2));
        let mut counts = ShapeCounts::default();
        assert!(table.sweep(&mut counts).is_empty(), "within the bound");
        let now = period + 1;
        let gone: Vec<u64> = (table.age_out(now - period, &mut counts).iter())
            .map(|s| s.image)
            .collect();
        assert_eq!(
            gone,
            vec![11],
            "unused since 0; 14 was used at half the period"
        );
        assert_eq!((counts.aged, counts.aged_bytes), (1, key(11, 4).bytes()));
        assert_eq!(table.iter().count(), 4);
        assert!(table.age_out(now - period, &mut counts).is_empty());
        let (_, again) = table.insert(key(11, 4), 11, true, now);
        assert_eq!(again, Again::Aged, "made again after its age");
        drop(held);
    }

    /// A drawn plane shape is a plane shape, of its plane, and the one shape the table names
    /// drawn: a plane shape of the platform's surface and any other shape are not (the module
    /// doc, "Plane shapes")
    #[test]
    fn a_drawn_plane_is_a_plane_shape_and_the_one_named_drawn() {
        let mut table = ShapeTable::<u64>::default();
        let plain = |key: ShapeKey| ShapeKey {
            storage: false,
            ..key
        };
        let chroma = ShapeKey {
            plane: 1,
            offset: 64 * 4096,
            ..plain(key(32, 2))
        };
        let drawn = table.insert_drawn_plane(chroma, 1, true, 0).0;
        let plane = table.insert_plane(plain(key(64, 1)), 0, true, 0).0;
        let other = table.insert(key(16, 4), 2, true, 0).0;
        assert_eq!(table.plane_of(drawn.id()), Some(1));
        assert_eq!(table.plane_of(plane.id()), Some(0));
        let named = [&drawn, &plane, &other].map(|s| table.drawn_plane(s.id()));
        assert_eq!(named, [true, false, false]);
    }

    /// A decode drawn over a new cache's zeros takes as met the fills its plane shapes owe, and
    /// no other shape's (the module doc, "Plane shapes"): the shapes still owe a fill while
    /// another does.
    #[test]
    fn a_decode_drawn_over_zeros_takes_only_the_plane_shapes_fills() {
        let mut table = ShapeTable::<u64>::default();
        let chroma = ShapeKey {
            plane: 1,
            offset: 64 * 4096,
            ..key(32, 2)
        };
        drop(table.insert_plane(key(64, 1), 0, true, 0));
        drop(table.insert_plane(chroma, 1, true, 0));
        drop(table.insert(key(16, 4), 2, true, 0));
        table.owe_all(&mut ShapeCounts::default());
        assert_eq!(table.take_plane_fills(), 2);
        let owing: Vec<u64> = (table.iter().filter(|s| s.owed)).map(|s| s.image).collect();
        assert_eq!(owing, vec![2], "the other shape's fill is owed still");
        assert!(
            table.iter().all(|s| s.owed || !s.video),
            "a fill taken is no video write's"
        );
        assert!(table.owes());
        assert_eq!(table.take_plane_fills(), 0, "none owed");
    }

    /// A fill by clears ([`fill_clears`]) fills each plane shape that owes a fill by a render
    /// pass of its own, whose one colour attachment is the shape's image, loaded by a clear to
    /// 0.0 and stored, with no draw, no copy and no buffer, counted as a fill and as a clear. A
    /// storage shape, whose image declares the Unknown usage, and a plain shape take no clear and
    /// are left owing their fill, so a fill that owes either does not clear ([`clears_fit`]) but
    /// copies through the cache's buffer (`SurfaceCaches::fill_shapes`)
    #[test]
    fn a_fill_by_clears_clears_the_plane_shapes_alone() {
        use reims_vgpu_vulkan::core::platform::Handle as _;
        use reims_vgpu_vulkan::core::platform::command::CommandQueue as _;
        use reims_vgpu_vulkan::core::platform::device::GpuDevice as _;
        use reims_vgpu_vulkan::core::platform::values::TextureDesc;
        use reims_vgpu_vulkan::core::testkit::FakePlatform;
        use reims_vgpu_vulkan::core::testkit::calllog::Arg;

        use crate::platform::ApiPlatform as _;
        const ON: OnFault = OnFault::Die;
        let platform = FakePlatform::new();
        let device = platform.metal_device(None).unwrap();
        let image = |pixel_format: u64, usage: u64| {
            let desc = TextureDesc {
                texture_type: 2,
                pixel_format,
                width: 32,
                height: 8,
                usage,
                resource_options: Some(super::super::STORAGE_PRIVATE),
                ..TextureDesc::default()
            };
            platform.own_texture(&device, &desc).unwrap()
        };
        let chroma = ShapeKey {
            plane: 1,
            offset: 64 * 4096,
            ..key(32, 2)
        };
        let plane = image(30, 0x1 | 0x4 | 0x10);
        let plane_image = plane.clone_ref();
        let mut table = ShapeTable::default();
        drop(table.insert_plane(chroma, plane, true, 0));
        drop(table.insert(key(32, 4), image(80, 0), true, 1));
        let plain = ShapeKey {
            storage: false,
            ..key(16, 4)
        };
        drop(table.insert(plain, image(80, 0x1 | 0x4), true, 2));
        assert!(
            !clears_fit::<FakePlatform>(&table, |s| s.owed),
            "a storage and a plain shape take no clear"
        );
        assert!(
            clears_fit::<FakePlatform>(&table, |s| s.owed && s.plane),
            "a plane takes one"
        );

        let queue = device.new_command_queue().unwrap();
        let cb = queue.command_buffer(ON).unwrap().unwrap();
        let mark = platform.call_log().mark();
        let mut counts = ShapeCounts::default();
        assert!(
            fill_clears::<FakePlatform>(&cb, &mut table, |s| s.owed, &mut counts)
                .unwrap()
                .recorded()
        );
        let calls = platform.call_log().since(mark);
        let sels: Vec<&str> = calls.iter().map(|c| c.sel).collect();
        assert_eq!(
            sels,
            ["renderCommandEncoderWithDescriptor:", "endEncoding"],
            "one pass, ended with no draw"
        );
        let pass: RenderPassDesc<'_, FakePlatform> = RenderPassDesc::of_color(AttachmentDesc {
            load_action: 2,
            store_action: 1,
            clear: ClearColor {
                red: 0.0,
                green: 0.0,
                blue: 0.0,
                alpha: 0.0,
            },
            ..AttachmentDesc::color(&plane_image)
        });
        assert_eq!(
            calls[0].args,
            [Arg::val(&pass)],
            "the plane's image, cleared to 0.0 in each channel and stored"
        );
        assert_eq!(
            (counts.zero_cleared, counts.zero_cleared_bytes),
            (1, 32 * 64 * 2),
            "the plane's: its key's 64 rows of 32 two-byte texels"
        );
        assert_eq!((counts.fills, counts.plane_fills), (1, 1));
        let owing: Vec<bool> = (table.iter().filter(|s| s.owed)).map(|s| s.plane).collect();
        assert_eq!(owing, [false, false], "the other two owe their fill still");
    }

    /// On the Vulkan platform, a fill by clears ([`fill_clears`]) leaves a plane shape's image of
    /// each of a video cache's planes' formats, `R8Unorm`, `RG8Unorm`, `R16Unorm` and
    /// `RG16Unorm`, of the planes' `ShaderRead | ShaderWrite | RenderTarget | PixelFormatView`
    /// usage on Unix hosts, holding bytes of zeros where it held others: the zeros the cache's
    /// buffer reads
    #[test]
    fn on_vulkan_a_fill_by_clears_zeros_each_plane_format() {
        use reims_vgpu_vulkan::core::num::ToUsize as _;
        use reims_vgpu_vulkan::core::platform::blit::BlitEncoder as _;
        use reims_vgpu_vulkan::core::platform::command::{CommandBuffer as _, CommandQueue as _};
        use reims_vgpu_vulkan::core::platform::device::GpuDevice as _;
        use reims_vgpu_vulkan::core::platform::resource::Buffer as _;
        use reims_vgpu_vulkan::core::platform::values::TextureDesc;

        use crate::platform::ApiPlatform as _;
        type V = reims_vgpu_vulkan::RtPlatform;
        const ON: OnFault = OnFault::Die;
        const WIDTH: u64 = 64;
        const HEIGHT: u64 = 16;
        let platform = V::process();
        let device = platform.metal_device(None).unwrap();
        crate::graphics::reserve_guest_texture_ids(&*platform, &device, true);
        let queue = device.new_command_queue().unwrap();
        // (pixel format, texel bytes): R8Unorm, RG8Unorm, R16Unorm, RG16Unorm.
        let formats: [(u64, u64); 4] = [(10, 1), (30, 2), (20, 2), (60, 4)];
        let mut table = ShapeTable::default();
        let mut held = Vec::new();
        for (n, &(pixel_format, texel_bytes)) in formats.iter().enumerate() {
            let key = ShapeKey {
                plane: n as u64,
                offset: 0,
                bytes_per_row: WIDTH * texel_bytes,
                width: WIDTH,
                height: HEIGHT,
                texel_bytes,
                storage: false,
            };
            let desc = TextureDesc {
                texture_type: 2,
                pixel_format,
                width: WIDTH,
                height: HEIGHT,
                usage: 0x1 | 0x2 | 0x4 | 0x10,
                resource_options: Some(super::super::STORAGE_PRIVATE),
                ..TextureDesc::default()
            };
            let image = platform.own_texture(&device, &desc).unwrap();
            held.push(table.insert_plane(key, image, true, n as u64).0);
        }
        let run = |encode: &dyn Fn(&<V as Platform>::CommandBuffer)| {
            let cb = queue.command_buffer(ON).unwrap().unwrap();
            encode(&cb);
            cb.commit(ON).unwrap();
            cb.wait_until_completed(ON).unwrap();
        };
        // Each image takes bytes of 0xa5 first, so a pass that writes nothing shows.
        let length = WIDTH * 4 * HEIGHT;
        let others = device.new_buffer_of_length(ON, length, 0).unwrap().unwrap();
        // SAFETY: a Shared buffer of `length` bytes, which no command uses yet.
        unsafe { std::ptr::write_bytes(others.contents().as_ptr::<u8>(), 0xa5, length.to_usize()) };
        let image_copy = |image: &<V as Platform>::Texture,
                          row: u64,
                          to: bool,
                          buffer: &<V as Platform>::Buffer| {
            run(&|cb| {
                let blit = cb.blit_encoder(ON).unwrap().unwrap();
                let cmd = match to {
                    true => BlitCmd::CopyBufferToTexture {
                        source_buffer: Some(buffer),
                        source_offset: 0,
                        source_bytes_per_row: row,
                        source_bytes_per_image: row * HEIGHT,
                        source_size: MtlSize::new(WIDTH, HEIGHT, 1),
                        destination_texture: Some(image),
                        destination_slice: 0,
                        destination_level: 0,
                        destination_origin: MtlOrigin::default(),
                        options: None,
                    },
                    false => BlitCmd::CopyTextureToBuffer {
                        source_texture: Some(image),
                        source_slice: 0,
                        source_level: 0,
                        source_origin: MtlOrigin::default(),
                        source_size: MtlSize::new(WIDTH, HEIGHT, 1),
                        destination_buffer: Some(buffer),
                        destination_offset: 0,
                        destination_bytes_per_row: row,
                        destination_bytes_per_image: row * HEIGHT,
                        options: None,
                    },
                };
                blit.encode(ON, cmd).unwrap().go_on();
                blit.encode(ON, BlitCmd::EndEncoding).unwrap().go_on();
            });
        };
        let read = |image: &<V as Platform>::Texture, row: u64| -> Vec<u8> {
            let out = device.new_buffer_of_length(ON, length, 0).unwrap().unwrap();
            image_copy(image, row, false, &out);
            // SAFETY: the Shared buffer's bytes, which no command writes any more.
            let read = unsafe {
                std::slice::from_raw_parts(out.contents().as_ptr::<u8>(), (row * HEIGHT).to_usize())
            };
            read.to_vec()
        };
        for (shape, &(pixel_format, texel_bytes)) in table.iter().zip(&formats) {
            let row = WIDTH * texel_bytes;
            image_copy(&shape.image, row, true, &others);
            let bytes = read(&shape.image, row);
            assert!(
                bytes.iter().all(|&b| b == 0xa5),
                "format {pixel_format}: the others first"
            );
        }
        let mut counts = ShapeCounts::default();
        let cb = queue.command_buffer(ON).unwrap().unwrap();
        assert!(
            fill_clears::<V>(&cb, &mut table, |s| s.owed, &mut counts)
                .unwrap()
                .recorded()
        );
        cb.commit(ON).unwrap();
        cb.wait_until_completed(ON).unwrap();
        assert_eq!(counts.zero_cleared, 4, "each cleared");
        assert!(table.iter().all(|s| !s.owed && !s.dirty));
        for (shape, &(pixel_format, texel_bytes)) in table.iter().zip(&formats) {
            let bytes = read(&shape.image, WIDTH * texel_bytes);
            let at = bytes.iter().position(|&b| b != 0);
            assert_eq!(at, None, "format {pixel_format}: zeros, {:?}", &bytes[..16]);
        }
    }

    /// On the Vulkan platform, shapes over one cache's buffer, of three formats, sizes and places,
    /// each an image of Metal's Unknown usage made as a storage shape's is made, take the
    /// buffer's bytes at their place and the buffer's pitch ([`fill`]), and a view of each at a
    /// guest's resource index reads them; dirty, the two inside the whole go back into a buffer of
    /// zeros at their place and the buffer's pitch ([`write_back`]), and nothing else does; a fill
    /// of the shapes that owe one then encodes nothing
    #[test]
    fn on_vulkan_each_shape_takes_the_buffers_bytes_at_its_place() {
        use reims_vgpu_vulkan::core::num::ToUsize as _;
        use reims_vgpu_vulkan::core::platform::blit::BlitEncoder as _;
        use reims_vgpu_vulkan::core::platform::command::{CommandBuffer as _, CommandQueue as _};
        use reims_vgpu_vulkan::core::platform::device::GpuDevice as _;
        use reims_vgpu_vulkan::core::platform::resource::{Buffer as _, Texture as _};
        use reims_vgpu_vulkan::core::platform::values::TextureDesc;

        use crate::platform::ApiPlatform as _;
        type V = reims_vgpu_vulkan::RtPlatform;
        const ON: OnFault = OnFault::Die;
        const ROW: u64 = 256;
        let platform = V::process();
        let device = platform.metal_device(None).unwrap();
        crate::graphics::reserve_guest_texture_ids(&*platform, &device, true);
        let queue = device.new_command_queue().unwrap();
        // The cache: 16 rows of 256 bytes, no two rows alike.
        let length = ROW * 16;
        let bytes: Vec<u8> = (0..length).map(|i| (i ^ ((i >> 8) * 37)) as u8).collect();
        let buffer = device.new_buffer_of_length(ON, length, 0).unwrap().unwrap();
        // SAFETY: a Shared buffer of `length` bytes, which no command uses yet.
        unsafe {
            std::ptr::copy_nonoverlapping(
                bytes.as_ptr(),
                buffer.contents().as_ptr::<u8>(),
                bytes.len(),
            );
        }
        // (pixel format, texel bytes, width, height, offset): BGRA8Unorm over the whole, RG8Unorm
        // and R32Float inside it.
        let cases: [(u64, u64, u64, u64, u64); 3] = [
            (80, 4, 64, 16, 0),
            (30, 2, 16, 8, 64),
            (55, 4, 8, 4, 2 * ROW + 32),
        ];
        let mut table = ShapeTable::default();
        let mut held = Vec::new();
        for (n, &(pixel_format, texel_bytes, width, height, offset)) in cases.iter().enumerate() {
            let key = ShapeKey {
                plane: 0,
                offset,
                bytes_per_row: ROW,
                width,
                height,
                texel_bytes,
                storage: true,
            };
            let image = platform
                .own_texture(
                    &device,
                    &TextureDesc {
                        texture_type: 2,
                        pixel_format,
                        width,
                        height,
                        usage: 0,
                        resource_options: Some(super::super::STORAGE_PRIVATE),
                        ..TextureDesc::default()
                    },
                )
                .unwrap();
            held.push(table.insert(key, image, true, n as u64).0);
        }
        let run = |encode: &dyn Fn(&<V as Platform>::CommandBuffer)| {
            let cb = queue.command_buffer(ON).unwrap().unwrap();
            encode(&cb);
            cb.commit(ON).unwrap();
            cb.wait_until_completed(ON).unwrap();
        };
        let mut counts = ShapeCounts::default();
        let cb = queue.command_buffer(ON).unwrap().unwrap();
        assert!(
            fill::<V>(&cb, &buffer, &mut table, |s| s.owed, &mut counts)
                .unwrap()
                .recorded()
        );
        cb.commit(ON).unwrap();
        cb.wait_until_completed(ON).unwrap();
        assert_eq!(counts.fills, 3);
        assert_eq!(counts.filled_bytes, 64 * 16 * 4 + 16 * 8 * 2 + 8 * 4 * 4);
        assert!(table.iter().all(|s| !s.owed && !s.dirty));
        let mut ids = crate::graphics::guest_texture_ids();
        for (shape, &(pixel_format, texel_bytes, width, height, offset)) in table.iter().zip(&cases)
        {
            let view = (shape.image)
                .new_texture_view_at_index(pixel_format, ids.next().unwrap())
                .unwrap()
                .unwrap();
            let row = width * texel_bytes;
            let out = device
                .new_buffer_of_length(ON, row * height, 0)
                .unwrap()
                .unwrap();
            run(&|cb| {
                let blit = cb.blit_encoder(ON).unwrap().unwrap();
                blit.encode(
                    ON,
                    BlitCmd::CopyTextureToBuffer {
                        source_texture: Some(&view),
                        source_slice: 0,
                        source_level: 0,
                        source_origin: MtlOrigin::default(),
                        source_size: MtlSize::new(width, height, 1),
                        destination_buffer: Some(&out),
                        destination_offset: 0,
                        destination_bytes_per_row: row,
                        destination_bytes_per_image: row * height,
                        options: None,
                    },
                )
                .unwrap()
                .go_on();
                blit.encode(ON, BlitCmd::EndEncoding).unwrap().go_on();
            });
            // SAFETY: the Shared buffer's bytes, which no command writes any more.
            let read = unsafe {
                std::slice::from_raw_parts(out.contents().as_ptr::<u8>(), (row * height).to_usize())
            };
            for y in 0..height {
                let at = (offset + y * ROW).to_usize();
                let want = &bytes[at..at + row.to_usize()];
                let got = &read[(y * row).to_usize()..((y + 1) * row).to_usize()];
                assert_eq!(got, want, "format {pixel_format}, row {y}");
            }
        }
        // The two inside the whole, dirty, written back into a buffer of zeros.
        let back = device.new_buffer_of_length(ON, length, 0).unwrap().unwrap();
        // SAFETY: a Shared buffer of `length` bytes, which no command uses yet.
        unsafe { std::ptr::write_bytes(back.contents().as_ptr::<u8>(), 0, length.to_usize()) };
        let inner: Vec<u64> = (table.iter())
            .filter(|s| s.key.width < 64)
            .map(|s| s.id())
            .collect();
        for &id in &inner {
            assert!(table.mark_dirty(id));
        }
        let cb = queue.command_buffer(ON).unwrap().unwrap();
        let (written, recorded) = write_back::<V>(&cb, &back, &table, |s| s.dirty).unwrap();
        assert!(recorded.recorded());
        cb.commit(ON).unwrap();
        cb.wait_until_completed(ON).unwrap();
        assert_eq!(written, inner);
        table.written_back(&written, &mut counts);
        assert_eq!(counts.written_back_bytes, 16 * 8 * 2 + 8 * 4 * 4);
        assert!(table.iter().all(|s| !s.dirty));
        let mut want = vec![0u8; length.to_usize()];
        for &(_, texel_bytes, width, height, offset) in &cases[1..] {
            let row = (width * texel_bytes).to_usize();
            for y in 0..height {
                let at = (offset + y * ROW).to_usize();
                want[at..at + row].copy_from_slice(&bytes[at..at + row]);
            }
        }
        // SAFETY: the Shared buffer's bytes, which no command writes any more.
        let read = unsafe {
            std::slice::from_raw_parts(back.contents().as_ptr::<u8>(), length.to_usize())
        };
        assert!(
            read == want.as_slice(),
            "the inner shapes alone, at their places"
        );
        // Nothing owes a fill now: nothing is encoded, nothing counted.
        let cb = queue.command_buffer(ON).unwrap().unwrap();
        assert!(
            fill::<V>(&cb, &buffer, &mut table, |s| s.owed, &mut counts)
                .unwrap()
                .recorded()
        );
        cb.commit(ON).unwrap();
        cb.wait_until_completed(ON).unwrap();
        assert_eq!(counts.fills, 3);
        drop(held);
    }

    /// On the Vulkan platform, a shape's write reaches the other shapes of its plane through the
    /// cache's buffer whatever their formats ([`copy_overlaps`]): a BGRA8Unorm shape over the
    /// whole gives two RG8Unorm shapes at its first texel, which hold other bytes, the rows and
    /// bytes they overlap; then the narrower RG8Unorm one gives the whole its two rows of 18
    /// bytes, of which the whole's 4-byte texels take 16, the texel it covers in part keeping
    /// its bytes, counted. The buffer holds the source's overlap at its place, the rest untouched
    #[test]
    fn on_vulkan_each_shape_takes_its_planes_write_through_the_buffer() {
        use reims_vgpu_vulkan::core::num::ToUsize as _;
        use reims_vgpu_vulkan::core::platform::blit::BlitEncoder as _;
        use reims_vgpu_vulkan::core::platform::command::{CommandBuffer as _, CommandQueue as _};
        use reims_vgpu_vulkan::core::platform::device::GpuDevice as _;
        use reims_vgpu_vulkan::core::platform::resource::Buffer as _;
        use reims_vgpu_vulkan::core::platform::values::TextureDesc;

        use crate::platform::ApiPlatform as _;
        type V = reims_vgpu_vulkan::RtPlatform;
        const ON: OnFault = OnFault::Die;
        const ROW: u64 = 256;
        const LENGTH: u64 = ROW * 16;
        let platform = V::process();
        let device = platform.metal_device(None).unwrap();
        let queue = device.new_command_queue().unwrap();
        let buffer = device.new_buffer_of_length(ON, LENGTH, 0).unwrap().unwrap();
        let pattern = |seed: u64| -> Vec<u8> {
            (0..LENGTH)
                .map(|i| ((i ^ ((i >> 8) * 37)) + seed) as u8)
                .collect()
        };
        let (p, q) = (pattern(0), pattern(101));
        // The buffer's bytes become `bytes`, while no command uses it.
        let store = |bytes: &[u8]| {
            // SAFETY: a Shared buffer of LENGTH bytes, which no command uses now.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    bytes.as_ptr(),
                    buffer.contents().as_ptr::<u8>(),
                    bytes.len(),
                );
            }
        };
        let run = |encode: &dyn Fn(&<V as Platform>::CommandBuffer)| {
            let cb = queue.command_buffer(ON).unwrap().unwrap();
            encode(&cb);
            cb.commit(ON).unwrap();
            cb.wait_until_completed(ON).unwrap();
        };
        // (pixel format, texel bytes, width, height): the whole, and two inside it, all at the
        // plane's first texel.
        let cases: [(u64, u64, u64, u64); 3] = [(80, 4, 64, 16), (30, 2, 16, 8), (30, 2, 9, 2)];
        let mut table = ShapeTable::default();
        let mut held = Vec::new();
        for (n, &(pixel_format, texel_bytes, width, height)) in cases.iter().enumerate() {
            let key = ShapeKey {
                plane: 0,
                offset: 0,
                bytes_per_row: ROW,
                width,
                height,
                texel_bytes,
                storage: true,
            };
            let image = platform
                .own_texture(
                    &device,
                    &TextureDesc {
                        texture_type: 2,
                        pixel_format,
                        width,
                        height,
                        usage: 0,
                        resource_options: Some(super::super::STORAGE_PRIVATE),
                        ..TextureDesc::default()
                    },
                )
                .unwrap();
            held.push(table.insert(key, image, true, n as u64).0);
        }
        let ids: Vec<u64> = held.iter().map(|h| h.id()).collect();
        let (whole, wide, narrow) = (ids[0], ids[1], ids[2]);
        // Each shape's rows, as its image holds them.
        let rows_of = |table: &ShapeTable<<V as Platform>::Texture>, id: u64| -> Vec<Vec<u8>> {
            let shape = table.iter().find(|s| s.id() == id).unwrap();
            let key = shape.key;
            let row = key.width * key.texel_bytes;
            let out = device
                .new_buffer_of_length(ON, row * key.height, 0)
                .unwrap()
                .unwrap();
            run(&|cb| {
                let blit = cb.blit_encoder(ON).unwrap().unwrap();
                blit.encode(
                    ON,
                    BlitCmd::CopyTextureToBuffer {
                        source_texture: Some(&shape.image),
                        source_slice: 0,
                        source_level: 0,
                        source_origin: MtlOrigin::default(),
                        source_size: MtlSize::new(key.width, key.height, 1),
                        destination_buffer: Some(&out),
                        destination_offset: 0,
                        destination_bytes_per_row: row,
                        destination_bytes_per_image: row * key.height,
                        options: None,
                    },
                )
                .unwrap()
                .go_on();
                blit.encode(ON, BlitCmd::EndEncoding).unwrap().go_on();
            });
            // SAFETY: the Shared buffer's bytes, which no command writes any more.
            let read = unsafe {
                std::slice::from_raw_parts(
                    out.contents().as_ptr::<u8>(),
                    (row * key.height).to_usize(),
                )
            };
            read.chunks(row.to_usize()).map(<[u8]>::to_vec).collect()
        };
        // `bytes`' first `width` bytes of each of its first `height` rows.
        let corner = |bytes: &[u8], width: u64, height: u64| -> Vec<Vec<u8>> {
            (0..height)
                .map(|y| bytes[(y * ROW).to_usize()..(y * ROW + width).to_usize()].to_vec())
                .collect()
        };
        let commit = |cb: <V as Platform>::CommandBuffer| {
            cb.commit(ON).unwrap();
            cb.wait_until_completed(ON).unwrap();
        };
        // The whole takes `p`; the two inside it take zeros.
        let mut counts = ShapeCounts::default();
        store(&p);
        let cb = queue.command_buffer(ON).unwrap().unwrap();
        assert!(
            fill::<V>(&cb, &buffer, &mut table, |s| s.id() == whole, &mut counts)
                .unwrap()
                .recorded()
        );
        commit(cb);
        store(&vec![0; LENGTH.to_usize()]);
        let cb = queue.command_buffer(ON).unwrap().unwrap();
        assert!(
            fill::<V>(&cb, &buffer, &mut table, |s| s.id() != whole, &mut counts)
                .unwrap()
                .recorded()
        );
        commit(cb);
        assert_eq!(
            rows_of(&table, wide),
            corner(&vec![0; LENGTH.to_usize()], 32, 8)
        );

        let cb = queue.command_buffer(ON).unwrap().unwrap();
        let copied = copy_overlaps::<V>(
            &cb,
            &buffer,
            &table,
            (whole, &[wide, narrow], false),
            None,
            &mut counts,
        );
        assert!(copied.unwrap().recorded());
        commit(cb);
        assert_eq!(rows_of(&table, wide), corner(&p, 32, 8));
        assert_eq!(rows_of(&table, narrow), corner(&p, 18, 2));
        assert_eq!(
            (
                counts.overlap_copies,
                counts.overlap_bytes,
                counts.straddled
            ),
            (2, 32 * 8 + 18 * 2, 0)
        );
        let mut want = vec![0u8; LENGTH.to_usize()];
        for y in 0..8 {
            let at = (y * ROW).to_usize();
            want[at..at + 32].copy_from_slice(&p[at..at + 32]);
        }
        // SAFETY: the Shared buffer's bytes, which no command writes any more.
        let read = unsafe {
            std::slice::from_raw_parts(buffer.contents().as_ptr::<u8>(), LENGTH.to_usize())
        };
        assert!(
            read == want.as_slice(),
            "the whole's overlap alone, at its place"
        );

        // The narrow one takes `q`, then gives the whole its two rows.
        store(&q);
        let cb = queue.command_buffer(ON).unwrap().unwrap();
        assert!(
            fill::<V>(&cb, &buffer, &mut table, |s| s.id() == narrow, &mut counts)
                .unwrap()
                .recorded()
        );
        commit(cb);
        let cb = queue.command_buffer(ON).unwrap().unwrap();
        assert!(
            copy_overlaps::<V>(
                &cb,
                &buffer,
                &table,
                (narrow, &[whole], false),
                None,
                &mut counts
            )
            .unwrap()
            .recorded()
        );
        commit(cb);
        let mut want = corner(&p, ROW, 16);
        for (y, row) in want.iter_mut().enumerate().take(2) {
            let at = y * ROW.to_usize();
            row[..16].copy_from_slice(&q[at..at + 16]);
        }
        assert_eq!(
            rows_of(&table, whole),
            want,
            "16 bytes of 18; the straddled texel kept"
        );
        assert_eq!(counts.straddled, 1);
        assert_eq!(counts.overlap_copies, 3);
        drop(held);
    }
}
