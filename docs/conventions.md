# Conventions

The conventions the code follows. [AGENTS.md](../AGENTS.md) holds the rules
of work around them, and [architecture.md](architecture.md) section 17 says
where core may use `unsafe` and which lints it denies.

- **Names say what things mean**: `Raise`, `Pool`, `SerialQueue`,
  `HostRange`.
  - No `PG` prefixes, no Objective-C class names, no
    `dealloc`/`init_with_*` names, and no selector-keyword method names.
  - No `_locked`/public pairs unless both are called.
  - The threads, queues and Metal object labels the library makes are
    `reims-vgpu.<role>` (`reims-vgpu.graphics-control`,
    `reims-vgpu.display-present`).
    They are diagnostics: no host or guest reads them.
- **Modules** are named by responsibility (`graphics/decode/cmdbuf.rs`,
  `memory/mapping.rs`), never after `-init` or an Objective-C class. One
  module style: `foo.rs` beside `foo/` ([architecture.md](architecture.md),
  D44).
- **Code for one OS** goes in files of its own (the window crate's
  `native/macos/`, `native/linux/` and `native/windows.rs`, the Vulkan
  crate's `os/macos.rs`, `os/linux.rs` and `os/windows.rs`, the graphics
  crate's `clock/`, `region/` and `wake/`, each `unix.rs` and `windows.rs`,
  the C API's `ffi/catch/{macos,linux}.rs`, Linux's of which Windows
  takes), which the module above them picks with `#[cfg(target_os = ...)]`
  (or `unix` and `windows`), rather than in `cfg`s spread through shared
  code. Code some OSes share and others do not
  goes in a module of its own that the index picks for those OSes (the
  window crate's `native/sdl_thread/`, SDL on the library's own thread, for
  Linux and Windows). It sits in the crates the OSes share: no crate is one
  OS's. A file the OSes share is the exception, where
  splitting cannot be avoided, and keeps its `cfg`s to a few whole items;
  index files that pick modules are exempt.
- **The Vulkan platform** (`RtPlatform`) answers as Metal does through
  metal2vulkan-runtime, and these rules decide where its code goes and how it
  gets fast:
  - **GPU memory is the runtime's.** rt allocates it, and the device maps
    its host-visible blocks into the guest: the pool's blocks and the
    guest's Private blocks are rt's (`pool::RtBlocks`), and the buffers and
    heaps the guest pins in them are ranges of them, at the guest's
    addresses. A buffer's `gpuAddress` is its Vulkan device address, and a
    `gpuResourceID` a descriptor index. Textures are device images, synced
    at the guest's events (an IOSurface's lock and unlock, `didModifyRange:`,
    `replaceRegion:`), with no page logs. An app's no-copy memory, which no
    block maps, is rt's import of its pages, by their pointer or as a
    dma-buf of their files, and only where rt takes neither a copy synced
    at the commits that use it (`rt_platform::copied`). One exception: where
    the host asks for it (the C API's `pool_host_memory`;
    [qemu.md](qemu.md), "arm64 guests"), the pool's blocks are memfds of the
    library's own that rt imports as dma-bufs (`pool::HostMemoryBlocks`),
    rt's existing import with no new form of its own; the guest's Private
    blocks stay rt's. One VkDevice per process serves everything, the
    window's presents included, and no path shares objects across devices.
    The guest's processes are therefore not isolated from each other on the
    device: every byte on it is guest-writable, and the host never parses or
    trusts host data it keeps there.
  - **Stalls are fixed on the Vulkan side**: in this crate (caches, their
    keys, when states are made) and in the runtime (translation speed,
    sharing, making ahead), never by making core or the device's lanes
    non-blocking, or by deferring or reordering their waits, since the guest
    sees where they wait. Compiles run concurrently only inside the synchronous wait
    that needs them, which joins every one before it returns, with two
    exceptions. A command buffer's dispatch pre-pass makes its dispatches'
    pipelines on the compile threads while its walk goes on, the walk's
    thread makes those no compile thread took at its first dispatch, and the
    walk's end drops those no thread took and joins those being made, before
    the message lets go of anything, unless the device's reset begins, which
    ends that join as it ends the walks' other waits
    (`crates/reims-vgpu/src/graphics/decode/prepass.rs`). And a pipeline
    create's reply is posted once the platform's make has made every answer
    it carries, ahead of the driver's create of the state's main pipelines,
    which the state's finish then makes on the same compile thread before
    the pipeline is stored; until the store, the command buffers, indirect
    command buffer writes and function handle and table creates that name
    the pipeline wait for it (`crates/reims-vgpu/src/graphics/compile.rs`,
    "Order"). Otherwise nothing compiles in the background, and nothing is
    deferred or released early.
    Nothing the guest sees (IDs, addresses, stamps, reflection order, shared
    state) is decided inside a concurrent section; it is assigned in order,
    before or after. Each concurrency change is a small commit of its own.
  - **Speed comes from what every run gets**: fewer and smaller pipelines,
    sharing, concurrency inside a wait. Nothing is loaded or ordered by what
    an earlier run drew, and no measurement starts from a cache seeded for
    it. Two stores stand in for Metal's own caches across runs, as a Mac
    keeps its compiled pipelines on disk: rt's shader and pipeline caches,
    in `reims-vgpu-rt` under the user's cache directory
    (`crates/reims-vgpu-vulkan/src/rt_platform/device.rs`, `CACHE`), across
    a host's processes; and, in the guest, the GL shader variants the bundle lowered, in each app's own
    cache directory beside Metal's (`guest/bundle/src/RgfxGLStore.hpp`),
    across the app's runs, as Metal's compiler service keeps what it
    compiled. Each holds only what the platform or the generator
    gave before, under the identity of what decides it, so it
    changes no value the guest reads, only how soon the guest has it; none
    is ever seeded for a measurement.
  - **A workaround for the OS or a driver** lives in the runtime's code that
    calls it, never in core or the library's threads: a compile the system
    runs at its caller's priority is raised by the runtime, not by raising
    the library's threads'.
  - **What Metal does is the runtime's to build**, its private API
    included; what only our device has is this crate's. A gap
    in the runtime goes to it with a repro (the call, its descriptor or
    arguments, the error or the difference from Metal, the device) rather
    than being patched around here.
  - **Dependencies are used as released.** The Vulkan loader, the drivers
    (Mesa's KosmicKrisp on a Mac among them) and the others are never
    patched or rebuilt with changes: a fix one needs is
    proposed upstream, and the workaround lives here or in the runtime. A
    mark in the runtime that pays off only once upstream takes a fix stays
    if it changes nothing on the stock release.
- **Closed internal value sets are enums**, converted with `TryFrom<u32>` at
  the guest edge. A raw integer is kept only where the guest can write any
  value. There are no `pub mod x { pub const … }` integer-enum modules.
- **Refcounts**: a type whose drop has an observable effect (a Metal object,
  a host block, a device or display handle) never implements `Clone`. Another reference is taken with `.clone_ref()`, everywhere, API
  types included ([architecture.md](architecture.md), D6). A derive that
  would copy one does not compile.
- **Order-bearing types** have an explicit `Drop` that takes their parts in
  the order the API shows (architecture 15.3). Field declaration order is
  never relied on.
- **Never guess a name** for guest records, the wire and copies of Metal
  structs. A field whose meaning nothing states is `field_xx` (its byte
  offset in lowercase hex), and a name that is ours carries
  `// name is ours: <evidence>`. A wrong name is worse than an unknown one:
  it attaches the wrong meaning to the right bytes, and nothing flags it.
- **An odd behaviour** the guest or host can see carries a doc comment at
  the code that says what it is, and a test named for the behaviour
  (`on_vulkan_rt_s_compressed_tiled_texture_is_refused_as_metal_s`). It is
  kept as it is: changing it is a deliberate change of behaviour
  ([AGENTS.md](../AGENTS.md), "Behaviour changes are deliberate").
- **A new step of a create, a start's renewal, a migration, a compaction or an
  upgrade**, a look at a file among them, has its turn by itself in the
  tests that refuse each step, or cut the work off there: these modules of
  reims-ctl reach files through `reims_restore::sys::steps` alone, and
  `what_has_its_steps_refused_goes_through_them_alone` fails on a call that
  doesn't. A step of the services' install or removal has its turn as a
  command of their scripts, whose tests find no program that their list
  doesn't have, and fail. Three things get no turn by themselves: a call in
  another module that these use, a program they start, which takes a
  `steps::step` of its own before it, and a read or write of a file that is
  open.
- **Comments** say why, in terms of what the guest or host observes ("the
  stamp is in guest memory before its interrupt"), and may name a test.
- **A page in `docs/` says what is so**, with the last figure measured, its
  date and the kind of host. How it came to be (the runs before, the causes
  ruled out, the jobs' numbers) is in the commit that changes the page. What
  reims-ctl does is told in its module's comment; [qemu.md](qemu.md) tells
  what QEMU, the host's kernel or the guest does, and why the command is as
  it is. An entry of [lessons.md](lessons.md) is at most 700 characters.
- **Each degradation is logged once per boot, then counted.** A
  degradation, fallback, refusal or unsupported case writes its first line
  of each kind, and counts the rest:
  - The library's logger (`reims_vgpu_vulkan::core::logging`) writes a warn
    or error line, and an info line that names a `kind`, once per kind: the
    first at its level, each later one at debug, counted. The kind is the
    call site, and the class of the cause where the site names one,
    `log::warn!(target: "…", kind:% = error; "…: {error}")`: the cause's
    text up to its first digit, quote or `;`, so a number or an address in
    it makes no kind of its own. rt's error text can carry a value before
    those, a pixel format: where the code holds rt's error, the kind is its
    class (`rt_platform::unbuilt::class`), or the error is said as its
    class, `; ` and its text (`classed`). A site with one cause names
    none. The logger tells apart the first 256 kinds; a line of a kind
    past them is written at debug and counted with the others past them.
    `reims_vgpu_vulkan::counted_warn!(CODE, target: "…", kind: error,
    "…: {error}")` counts a degradation and logs it so in one call, the
    line ending with its code.
  - What the platform has not built and what rt refuses are answered as
    Metal's call answers where it fails, each kind's first on a line of
    stderr naming the call, and counted: `rt-unbuilt-<piece>` and
    `rt-refused-<kind>` (`rt_platform::unbuilt`).
  - A refused pipeline create is named by its functions in the log: the
    first of each class of reason at warn, and each other pipeline once, at
    info, 64 a process (`crates/reims-vgpu/src/graphics/refused_creates.rs`).
  - rt's precision notes, where what the device makes can answer
    otherwise than Metal on the host's GPU, which rt records at the make
    and never decides at a draw, are read at each make of a pipeline,
    sampler or depth-stencil state, a texture and a render encoder's pass,
    and counted under rt's own code of each note,
    `metal2vulkan-degrade-<note>` (its `PrecisionNote::code`), each
    code's first on a line of stderr naming the call
    (`rt_platform::precision`). Nothing is read or counted at a draw or
    a dispatch.
  - At each reset of the device, at the process's exit and when the host
    asks for them (`rvg_write_counts`, which QEMU's device calls when its
    `x-write-counts` property is set, as `reims-ctl report` does on a
    running VM), three lines give the counts, on stderr.
    `reims-vgpu: degradation counts: <code> <n>, <code> <n>, …`, sorted by
    code, is every degradation relayed or counted since the process began,
    rt's precision notes (`metal2vulkan-degrade-<note>`) among them, or
    `none`. `reims-vgpu: counts: <code> <n>, …` after it is every measure
    of the work done: how many of something a healthy boot makes too, and
    each amount in bytes or nanoseconds. Which of the two a code is, its
    caller says where it counts it (`answer::count_kind`,
    `answer::count_measure`; `counted!` counts a degradation and logs the
    process's first): a new measure is no degradation to look at,
    and a fallback, refusal or failure is never counted as a measure
    alone. What a code counts is said in the doc comment where it is
    declared, which `git grep '"<code>"' crates` finds; where that is a row
    beside a field of metal2vulkan-runtime's (`rt_platform/device.rs`), in
    the field's doc in the runtime's `counters.rs`. A code whose last
    part the library fills in as it counts
    (`destroys-at-rt-address-in-flight-<kind>`) is found by the part
    before it, and a precision note's in metal2vulkan's sources. A boot's
    degradations are read from its last `degradation counts` line.
    `reims-vgpu INFO reims_vgpu_vulkan::core::logging: lines repeated
    since the last count: <n> more of <file>:<line>[ [<kind>]]
    (<target>: <the first line's message>); …` is how many lines of each
    kind the logger wrote at debug since its last such line. Besides,
    the two counts lines are written again as the counts change, for a
    process killed or crashed, which writes nothing at its end. A thread the
    process's first device starts looks every minute
    (`answer::COUNTS_REWRITE`): lines with a kind the last ones lacked are
    written then, ones whose counts alone grew ten minutes after the last.
  - **The pacing line.** At a host's ask for the counts, after them, the
    library writes its build, `reims-vgpu: build <commit> on metal2vulkan
    <commit>`, and, where the ask before it was 2 to 60 s earlier
    (`reims-ctl report` asks twice, 10 s apart), one line over the span
    between the two asks (`reims_vgpu_vulkan::pacing`, whose doc says what
    each field counts and how each OS's thread times are read):
    `reims-vgpu: pacing over 10.0 s: presents 59.9/s, interval p50 16.7 ms
    p99 17.9 ms; gpu per frame p50 4.1 ms p99 9.8 ms, busy 24%; cpu vcpu
    112% (4 threads, busiest 98%), ours 79% (decoder 40% busiest 30%,
    completion 12%, window 8%, video 0%, m2v-submit 10%, graphics-compile
    9%), rest 20%`. Presents are each display's shows; the GPU's time is
    the command buffers' own GPU timestamps, merged where they overlap, per
    frame and as a share of the span; CPU is a percent of one core, of
    QEMU's vCPU threads, of ours by role (and our other threads by name),
    and of the rest of the process. Read it for a slow app, taken while it
    lags, beside the guest's own `top -o cpu -l 2` (its second sample),
    which names the guest's processes that use the vCPUs:
    - **guest-CPU-bound**: the vCPU threads are pinned (one near 100% for
      a single-threaded app), while the GPU's time and our threads are low;
    - **GPU-side**: the GPU's time per frame fills the present interval,
      and `busy` nears 100%;
    - **ours on the CPU**: one of our threads is pinned, a role's busiest
      near 100%.

    A diagnostic, like the counts: nothing decides on it.
  - **The late frames.** At the same ask, before the pacing line, the library
    writes where the late frames of each display's window lost their time
    (`reims-vgpu`'s `graphics::late_frames`, whose doc says what each stage
    is and which frame counts as late), for a report of a picture that
    stutters. First a line on all of them since the process began:
    `reims-vgpu: late frames of display 0: 20 of 1200 frames, by where the
    time went: GPU's queue 20; the last of them in 20 hitches, 19 of 19
    about 1.00 s after the one before; the guest's display at 60.00 Hz, the
    screen at 60.00 Hz, FIFO through Wayland, composited on the GPU that
    draws it; shown as the driver told for 1199 of them, else as the present
    was made`. Then those since the ask before, eight to a line and 512 at
    most: `18.961: 56.7 ms, GPU's queue +40.0, over 2 block makes, the
    longest 41.0 ms of 64 MiB on m2v-block-maker` is a frame shown 18.961 s
    before the line's time, 56.7 ms after the frame before it, whose draw
    waited 40.0 ms longer than that one's for the GPU to start it, while the
    runtime made two blocks of memory. The stages:
    - **guest**: the guest presented the frame late;
    - **guest's GPU work**: its command buffers that draw the frame finished
      late;
    - **draw's start**: the window's thread was late to begin;
    - **window's image**: the window system gave an image late;
    - **submission**: our encode, commit and present call took longer;
    - **GPU's queue** and **draw on the GPU**: the GPU started our draw late,
      or took longer for it;
    - **screen**: the frame drawn was shown late. Only where the window waits
      for its presents to show does the driver say when; elsewhere a frame
      counts as shown once its present was made and its draw has ended.

    A frame's meanwhile also has the makes of textures, the guest's and our
    own among them, with about their bytes: `over 12 texture makes of 3072
    KiB, the longest 2.0 ms`.

    Where the screen shows the newest frame alone (MAILBOX,
    FIFO_LATEST_READY) no driver tells which frames it showed. Under Wayland
    the compositor does, for any present mode, where it lists
    `wp_presentation`, and a line of its own has that since the ask before:
    `reims-vgpu: pictures of display 0 since the last ask, as the compositor
    says: 75 shown and 24 discarded; 24 of 98 refreshes had nothing new while
    the guest drew steadily; a refresh is 60.00 Hz; from the present to the
    screen 10.0 ms in the middle, 10.0 ms at most; from the guest's present
    to the screen, in ms: 13x25 14x50`. The last part is a distribution: 25
    pictures took 13 ms and 50 took 14, in whole milliseconds, 100 or more in
    one place. Where it lies says at what phase the guest draws to the
    screen, and two heaps a refresh apart are pictures that come just as the
    compositor takes its frame. The pictures on the window's plane are not
    among them. Elsewhere the first line says how many frames were presented
    within a refresh of the one before, and about how many of them were never
    seen, and it says so where a compositor lists no `wp_presentation`.

    Every log has how a guest draws with no ask: once a minute, and as the
    host is about to end, a line for each display that showed 300 frames or
    more in it, `reims-vgpu: display 0 showed 1920 frames in the last minute,
    31.3 ms apart in the middle, the guest's display at 320.00 Hz, the screen
    at 320.00 Hz`: half the frames came that long after the one before, or
    sooner. So a guest that draws an even 32 frames a second is told from one
    that drew 60 for half the minute. Fewer, as a blinking caret or a window
    that is not visible gives, have no line.

    The same line has the worst of the late frames, where there were any,
    and is there for them too, however few frames the minute had: with
    frames shown 50 ms or more later than the guest's pace, `reims-vgpu:
    display 0 showed 3412 frames in the last minute, 16.7 ms apart in the
    middle, the guest's display at 60.00 Hz, the screen at 60.00 Hz, late by
    one refresh: guest 38, other 3; by two: guest 5, other 0; by more: guest
    9, other 2; 11 of them 50 ms or more late, 3 of them left out here, by
    the seconds before this line: 41.207: 186.7 ms, guest's GPU work +170.0,
    1 waits for one, the longest 169.3 ms; ...`: the late frames by how many
    refreshes past the guest's pace, to the nearest, those of the stage
    **guest** and those of all the others; then the eight worst, each in the
    words above, and how many more there were. With none so late, 10 late
    frames or more that are 2 % or more of those shown bring the line too,
    as far as its counts; fewer don't, as a few are late in nearly every
    minute a guest draws in. So a guest that draws unevenly is told from a
    picture that stood. On Linux with an Intel CPU such a line also has how
    long the CPU was throttled for heat, where it was: `..., with the CPU
    throttled for heat for 12300 ms, late by ...`. It is the kernel's count,
    which takes in a spell of throttling as the spell ends. On Linux it also
    has how long the guest's CPUs waited for one of the host's in that
    minute, all of them together: `..., the guest's CPUs waited 5300 ms in
    all for one of the host's, late by ...`. Where other programs keep the
    host's CPUs busy, or the guest has more CPUs than the host can give it,
    that is high. Where the kernel tells the CPUs' clock, it also has `the
    host's CPUs under them at 46% of their top clock at the guest's late
    frames and at 62% at those in time`: clearly lower at the late ones is a
    clock held down, and alike is a guest whose work takes longer than a
    refresh. A CPU can have its top clock on one core alone, so 62% may be
    all it gives.

    The rate a display refreshes at has a line of its own at info as the
    guest first sets it, and at each change of it or of its screen's, ten
    seconds apart at least (`crates/reims-vgpu-graphics/src/rate_log.rs`):
    `display 0 refreshes at 60.00 Hz, which the VM's settings set (its
    screen's is 120.00 Hz)`, or `which the guest chose`.

    So has the size of what a display shows, from then on and at each change
    of it or of its window's that stands for three seconds
    (`crates/reims-vgpu-graphics/src/size_log.rs`): `display 0 shows the
    guest's 1824x1032`, and where the guest has another resolution than its
    window, `display 0 shows the guest's 1280x720, scaled to 1824x1032`. A VM
    of reims-ctl's has these lines and the rate's with its logs off too.

    The same look writes the compute pipelines the guest's dispatches waited
    5 ms or more for, the eight worst and how many more
    (`rt_platform::variant_waits`): `reims-vgpu: dispatches waited 5 ms or
    more for 1 compute pipelines in the last minute, by the seconds before
    this line: 41.198: 169.3 ms in 2 waits, of a make of 181.0 ms begun
    ahead, function 0123456789abcdef, dispatchThreads with partial
    threadgroups, 8x8x1 threads a threadgroup, threadgroup memory 0: 512`. A
    Vulkan pipeline is of one threadgroup size, which comes with the
    dispatch, so the first dispatch of each shape can wait for its compile.
    The function is named by the first 16 digits of its AIR's hash.

    A draw's wait for a render pipeline another thread is still finishing is
    not named, as the runtime counts those only in all
    (`rt-first-use-unfinished-waits`). The counts line has the late frames by
    stage too (`late-frame-<stage>`), and the frames judged, in steps of 256
    (`late-frame-of`), so the log of a VM that has ended has them.
  - **The slow makes of the runtime's memory.** The first allocation of the
    runtime's pool that took 20 ms or more, every tenth after it and each of
    100 ms or more has a line, which ends with the library's last ask for
    such memory before it and the host's available memory
    (`rt_platform::overlap`). The counts line has all of them, with their
    nanoseconds: `rt-pool-makes-20ms-shared` and `-private` those under
    100 ms, `rt-pool-makes-100ms-shared` and `-private` the longer ones.
  - No line at info or above fires per present, frame, draw, command
    buffer, ring message, interrupt or other per-event path: such a line is
    debug or trace, under a target of its own where a tool counts it
    (`reims_vgpu::graphics::shown`, `::library` and `::queues`, which a
    test boot logs at debug). Info keeps state changes (modes, the
    display between the scanout and a surface, starts and stops, a new kind
    of degradation) and summaries, at most once a minute.
  - A wait that a guest may stand on is said at info while it stands: one
    open for 2 s writes `a wait is open for ...` with whose it is and what
    it waits for, and one line at its end (`OpenWait`,
    `crates/reims-vgpu-graphics/src/open_wait.rs`), each kind of wait at
    most once a minute. So the log of a VM ended by force says what it stood
    on: a pipeline's or a library's create its process waits for among them,
    a pipeline's by its functions' names. The line of an answer owed to the
    guest also counts the others of its kind and names the longest, and a
    host's ask for the counts, which `reims-ctl report` makes, says each one
    owed for a minute or more (`still open after ...`).
    An app whose command buffers stand on the GPU while others' complete is
    said too, each context once and then counted (`context-standstills`,
    `crates/reims-vgpu/src/graphics/standstill.rs`). New code that waits with
    no bound for another thread's work waits through it.
  - QEMU's `reims-graphics-pci` says a failure the guest can repeat with
    `error_report_once`.
  - The guest's kexts log a failure a caller can repeat once a boot per
    kind (`rgfxFirstCalls`, `guest/kext/src/RgfxTrace.hpp`), and the Metal
    bundle once a process per kind (`rgfxLogFirst`,
    `guest/bundle/src/RgfxLogOnce.hpp`); the kind is the site, and a status,
    selector or reason where the site has several. Their summaries (the
    rings' room, the commands slow to be answered, the releases, the dormant
    blocks, the swaps, the surface copies) come at most once a minute, and a bring-up trace logs its first
    calls alone.
    The bundle's os_log lines go to its own subsystem,
    `ai.aneesiqbal.reims-graphics`, category `bundle` (`RgfxLog.hpp`), so
    `log config --subsystem ai.aneesiqbal.reims-graphics` sets the level
    they are kept and persisted at. Its Objective-C sources log through
    `rgfxLogLine`, at the default level, which the log store keeps, with
    the whole line public: an NSLog argument that is an object or a string
    made at run time reads `<private>` in macOS 26's log. Its lines start
    `RGFX:`.
- **A line on stderr** goes through `core::logging::write_stderr`, in one
  write, which puts the line's time before it (docs/api.md, "The time on
  each line"), by the log's own thread: the thread that gives the line waits
  for no disk. A line given under a lock costs its formatting and a push, so
  one is formatted under a hot lock only where it is short. The line a
  process ends with goes through `write_last`. A reader of the lines finds a line's words past it
  (`core::logging::untimed`), or matches them anywhere in the line, never
  at its start. Windows' fault handler (`reims-vgpu`'s `faults`), which
  may not allocate, writes the same time into its own buffer.
- Tests sit in `mod tests` beside the code and are named by behaviour.
- **Integers**: std spells wrapping, overflowing, widening and sign
  reinterpretation (`wrapping_add`, `overflowing_mul`, `u64::from`,
  `cast_signed`). `core::num` holds the rest: `div0`/`rem0` for a divisor
  the guest or host can make zero, `Truncate::low_u32/u16/u8`,
  `ToUsize`/`ToU64` (lossless on the 64-bit target), `align_up_wrapping`
  and `bit32`, a mask bit whose shift is taken mod 32.
  Division by a constant takes a `NonZero` divisor built in a const block,
  `x / const { NonZeroU64::new(8).unwrap() }`, which
  `integer_division_remainder_used` accepts. A float conversion is an `as`
  at its site under `#[expect(clippy::as_conversions, reason = "…")]`.
- Default rustfmt. A lint is lowered with `#[expect(lint, reason = "…")]` on
  the narrowest item, in place of an `allow` with a comment.
- **The option ROM's C** (`firmware/`) follows EDK2's style and the UEFI
  specification's names instead (architecture 11.4). Its registers carry
  the wire header's names (`RGFX_REG_DOORBELL`).
