//! A VA display on a DRM render node, or on Windows on a DXGI adapter, and
//! libva's errors.

use std::ffi::CStr;
use std::fs::File;
#[cfg(unix)]
use std::fs::OpenOptions;
#[cfg(unix)]
use std::os::fd::AsRawFd;
#[cfg(unix)]
use std::path::Path;
use std::path::PathBuf;
#[cfg(windows)]
use std::sync::LazyLock;
use std::sync::{Arc, OnceLock};

use crate::core::runtime::{ExitStep, MonoTime, Runtime, park_for_good};
use crate::core::sync::Mutex;
#[cfg(windows)]
use crate::driver_order::{Owner, PROCESS};

use super::calls::{Calls, Late};
use super::caps::Answers;
#[cfg(windows)]
use super::caps::{ContextShape, KeptContext};
use super::encoder::PictureQp;
use super::ffi;
use super::import_check::{ImportWrite, ImportWrites};
use super::learned::Learned;
#[cfg(windows)]
use super::lifecycle::{Destroy, Driver, Line};
use super::losses::{Era, Losses};
use super::main10_check::LearnedMain10;
use super::reset::{self, Resets};
use super::surface::SurfaceFormat;

/// Why a VA-API operation failed.
#[derive(Debug)]
pub enum Error {
    /// libva or libva-drm is not on this host, or lacks a function the
    /// binding calls (`super::libva`).
    Load(super::libva::LoadError),
    /// The render node could not be opened.
    Open(std::io::Error),
    /// libva could not make a display on the render node.
    NoDisplay,
    /// A libva call failed, with its status and libva's text for it.
    Va {
        /// The function.
        call: &'static str,
        /// Its `VAStatus`.
        status: i32,
        /// `vaErrorStr` of the status.
        message: String,
    },
    /// The stream is malformed, or uses what the decoder refuses.
    Bitstream(crate::codec::h264::Error),
    /// The VP9 stream is malformed, or uses what the decoder refuses.
    Vp9Bitstream(crate::codec::vp9::Error),
    /// The HEVC stream is malformed, or uses what the decoder refuses.
    HevcBitstream(crate::codec::hevc::Error),
    /// The AV1 stream is malformed, or uses what the decoder refuses.
    Av1Bitstream(crate::codec::av1::Error),
    /// The driver cannot decode this stream: what is missing, in words.
    Unsupported(String),
    /// The caller holds every surface the decoder may make.
    OutOfSurfaces,
    /// A destination plane is too small for its stride and the frame.
    PlaneTooSmall(&'static str),
    /// The GPU did not finish work by its deadline, or an earlier frame's
    /// of the same decoder or encoder (`super::wait`): which,
    /// in words.
    Stalled(String),
    /// The driver lost the decoder's context and its pictures, as at a reset of the GPU
    /// (`super::losses`).
    Lost,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Load(e) => write!(f, "{e}"),
            Self::Open(e) => write!(f, "cannot open the render node: {e}"),
            #[cfg(unix)]
            Self::NoDisplay => write!(f, "vaGetDisplayDRM returned no display"),
            #[cfg(windows)]
            Self::NoDisplay => write!(f, "vaGetDisplayWin32 returned no display"),
            Self::Va {
                call,
                status,
                message,
            } => write!(f, "{call} failed: {message} ({status:#x})"),
            Self::Vp9Bitstream(e) => write!(f, "{e}"),
            Self::Bitstream(e) => write!(f, "{e}"),
            Self::HevcBitstream(e) => write!(f, "{e}"),
            Self::Av1Bitstream(e) => write!(f, "{e}"),
            Self::Unsupported(what) => write!(f, "the driver cannot: {what}"),
            Self::OutOfSurfaces => write!(f, "every decode surface is held"),
            Self::PlaneTooSmall(plane) => write!(f, "the {plane} plane is too small"),
            Self::Stalled(what) => write!(f, "the GPU did not finish {what}"),
            Self::Lost => write!(f, "the GPU was reset, and the picture lost"),
        }
    }
}

impl Error {
    /// Whether the error is one picture's of the stream, after which the decoder goes on (the
    /// codec crate's `is_picture_error`, H.264's, HEVC's, AV1's and VP9's): the rest are the
    /// decoder's own or the driver's.
    pub fn is_picture_error(&self) -> bool {
        match self {
            Self::Vp9Bitstream(e) => e.is_picture_error(),
            Self::Bitstream(e) => e.is_picture_error(),
            Self::HevcBitstream(e) => e.is_picture_error(),
            Self::Av1Bitstream(e) => e.is_picture_error(),
            _ => false,
        }
    }
}

impl std::error::Error for Error {}

impl From<crate::codec::h264::Error> for Error {
    fn from(e: crate::codec::h264::Error) -> Self {
        Self::Bitstream(e)
    }
}

impl From<crate::codec::vp9::Error> for Error {
    fn from(e: crate::codec::vp9::Error) -> Self {
        Self::Vp9Bitstream(e)
    }
}

impl From<crate::codec::hevc::Error> for Error {
    fn from(e: crate::codec::hevc::Error) -> Self {
        Self::HevcBitstream(e)
    }
}

impl From<crate::codec::av1::Error> for Error {
    fn from(e: crate::codec::av1::Error) -> Self {
        Self::Av1Bitstream(e)
    }
}

/// `Ok` for `VA_STATUS_SUCCESS`, else the error with libva's text.
pub(crate) fn check(call: &'static str, status: ffi::VAStatus) -> Result<(), Error> {
    if status == ffi::VA_STATUS_SUCCESS {
        return Ok(());
    }
    // SAFETY: vaErrorStr takes any status and returns a static string
    // (va.h, "Returns a short english description of error_status").
    let text = unsafe { ffi::vaErrorStr(status) };
    let message = if text.is_null() {
        String::new()
    } else {
        // SAFETY: non-null, and NUL-terminated static storage.
        unsafe { CStr::from_ptr(text) }
            .to_string_lossy()
            .into_owned()
    };
    Err(Error::Va {
        call,
        status,
        message,
    })
}

/// An initialised VA display on a render node. Another handle to the
/// same display is taken with [`Display::clone_ref`]; the display is
/// terminated when the last handle, and everything made on it, is gone.
///
/// Every driver call on it is made through [`Display::call`],
/// [`Display::wait_call`] or [`Display::release`], or, where it asks whether
/// work is done, [`Display::ask_by`] or [`Display::try_ask`], each bounded by
/// the deadline of the frame in hand ([`super::calls`]). All but the asks
/// end with a reset of the GPU ([`super::reset`]).
pub struct Display {
    inner: Arc<DisplayInner>,
}

#[cfg(windows)]
mod idle;
#[cfg(windows)]
pub use idle::DecoderCache;

/// Where on Windows a display is and whose turns its calls take ([`Display::open_adapter`]).
#[cfg(windows)]
type At = (Option<[u8; 8]>, Owner);
/// As above, elsewhere nothing.
#[cfg(unix)]
type At = ();

struct DisplayInner {
    /// Its driver calls, and the thread that makes those that may wait for
    /// the GPU.
    calls: Arc<Calls>,
    /// How many times the driver lost its contexts (`super::losses`).
    losses: Losses,
    /// Whether its GPU was reset, and nothing is submitted on it any more (`super::reset`).
    resets: Arc<Resets>,
    /// On Windows, the display among the process's turns at the driver ([`DRIVER`]).
    #[cfg(windows)]
    line: Line,
    version: (i32, i32),
    vendor: String,
    path: String,
    /// What the driver answered to each query, kept from the opening
    /// thread on (`super::caps`, [`Display::prime`]).
    answers: Mutex<Answers>,
    /// The render node, open for as long as the display lives: until its
    /// `vaTerminate`.
    node: Option<File>,
    /// [`Display::done_once_read`].
    done_once_read: bool,
    /// The host's threads and clock, which what is made on the display
    /// starts its threads on and times by.
    runtime: Arc<dyn Runtime>,
    /// What the driver's video processing writes into imported memory, as
    /// the check at the opening found it (`super::import_check`).
    import_writes: OnceLock<ImportWrites>,
    /// Whose QP the driver codes an HEVC P picture at, once the check of its first HEVC encoder
    /// found it (`super::encoder`'s `picture_qp`).
    picture_qp: Learned<PictureQp>,
    /// What the driver decodes of HEVC Main 10, once asked (`super::main10_check`).
    main10: LearnedMain10,
    /// Where what those checks find is kept for the next start (`super::kept_answers`).
    answers_file: OnceLock<PathBuf>,
    /// On Windows, the LUID of the DXGI adapter the display was opened on
    /// (`None`: the adapter the driver picked), and the Direct3D 12 device
    /// on it that the display's pools make their textures with
    /// (`super::d3d12`), made at its first use.
    #[cfg(windows)]
    adapter: Option<[u8; 8]>,
    #[cfg(windows)]
    d3d12: OnceLock<Result<super::d3d12::Device, String>>,
}

/// On Windows, what the process's displays share: the count of their live contexts, the teardowns
/// held and the decoders' contexts kept while one lives ([`Display::release_teardown`],
/// [`Display::context_let_go`]), and their turns at the driver.
#[cfg(windows)]
pub(super) static DRIVER: LazyLock<Driver<KeptContext>> =
    LazyLock::new(|| Driver::new(&crate::driver_order::PROCESS));

#[cfg(windows)]
impl Destroy for KeptContext {
    fn destroy(self) {
        KeptContext::destroy(self);
    }
}

/// A turn at the driver ([`Display::turn`]).
#[cfg(windows)]
pub(crate) use crate::driver_order::Turn;
/// As above: elsewhere a driver's own locks order its displays, and a turn is nothing.
#[cfg(unix)]
pub(crate) struct Turn;

/// The kernel driver of the render node `node`, as sysfs names it.
#[cfg(target_os = "linux")]
pub(super) fn kernel_driver(node: &File) -> Option<String> {
    use std::os::linux::fs::MetadataExt as _;

    let rdev = node.metadata().ok()?.st_rdev();
    // glibc's gnu_dev_major and gnu_dev_minor.
    let major = ((rdev >> 8) & 0xfff) | ((rdev >> 32) & !0xfff);
    let minor = (rdev & 0xff) | ((rdev >> 12) & !0xff);
    let driver = std::fs::read_link(format!("/sys/dev/char/{major}:{minor}/device/driver")).ok()?;
    Some(driver.file_name()?.to_str()?.to_owned())
}

/// As above: no other system names one so.
#[cfg(not(target_os = "linux"))]
fn kernel_driver(_node: &File) -> Option<String> {
    None
}

/// Whether the render node `node` is the kernel driver i915's.
fn is_i915(node: &File) -> bool {
    kernel_driver(node).is_some_and(|driver| driver == "i915")
}

/// What a teardown ends ([`Display::release_teardown`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Teardown {
    /// A context (`vaDestroyContext`).
    Context,
    /// A config (`vaDestroyConfig`).
    Config,
    /// A pool's surfaces (`vaDestroySurfaces`), and on Windows the textures they are.
    Surfaces,
    /// The display (`vaTerminate`).
    #[cfg(any(windows, test))]
    Display,
}

// SAFETY: "All VAAPI functions implemented in libva are thread-safe" and
// a backend's must be too (va.h, "Multithreading Guide"). The handle is
// only passed to libva.
unsafe impl Send for DisplayInner {}
// SAFETY: as above.
unsafe impl Sync for DisplayInner {}

impl Drop for DisplayInner {
    fn drop(&mut self) {
        #[cfg(unix)]
        let held = self.node.take();
        // The pools' device goes after the display.
        #[cfg(windows)]
        let held = self.d3d12.take();
        let resets = Arc::clone(&self.resets);
        let terminate = move |raw| {
            // The sessions left open need the display (`super::reset`). Asked here, as the call
            // this is made behind may have met the reset.
            if resets.is_cut() {
                std::mem::forget(held);
                return;
            }
            // SAFETY: the display was initialised, and every object made on
            // it holds a handle, so none is left to use it but the releases
            // made before this.
            unsafe { ffi::vaTerminate(raw) };
            drop(held);
        };
        // Behind every call the call thread has, the last of them; on Windows once no context
        // lives in the process, as any teardown there.
        #[cfg(unix)]
        self.calls.release(terminate);
        #[cfg(windows)]
        DRIVER.ask(&self.line, Teardown::Display, Box::new(terminate));
    }
}

impl Display {
    /// Opens a DRM render node (`/dev/dri/renderD128`, say) and
    /// initialises VA-API on it, loading libva first where no display has
    /// yet: a host without it fails here, with [`Error::Load`]. Then asks
    /// the driver, on this thread, what a session will ask of it
    /// ([`Display::prime`]), and checks what its video processing writes
    /// into imported memory ([`Display::import_writes`]). libva's
    /// informational messages are silenced; its errors still go to stderr.
    /// What is made on it runs on `runtime`. Once the process's exit began,
    /// the thread parks for good before any call of libva's, as before each
    /// call of the display's (`super::calls`, "The process's exit").
    #[cfg(unix)]
    pub fn open(path: impl AsRef<Path>, runtime: Arc<dyn Runtime>) -> Result<Self, Error> {
        let path = path.as_ref();
        // The open's own calls of libva, `vaInitialize` and a failed one's `vaTerminate` among
        // them, are one step of the host's exit gate, as each call the display's `Calls` makes is
        // (`super::calls`, "The process's exit"): once the process's exit began, the thread
        // parks here for good, and an exit that begins during them waits for them to end.
        let Some(step) = runtime.exit_step() else {
            park_for_good()
        };
        super::libva::load().map_err(Error::Load)?;
        let node = OpenOptions::new()
            .read(true)
            .write(true)
            .open(path)
            .map_err(Error::Open)?;
        // SAFETY: the descriptor is open, and stays open in `_node` for the
        // display's life.
        let raw = unsafe { ffi::vaGetDisplayDRM(node.as_raw_fd()) };
        if raw.is_null() {
            return Err(Error::NoDisplay);
        }
        Self::initialise(
            raw,
            path.display().to_string(),
            Some(node),
            (),
            runtime,
            step,
        )
    }

    /// Initialises VA-API on the DXGI adapter whose LUID is `luid` (the
    /// Vulkan device's `deviceLUID`), as `Display::open` does on a render
    /// node: libva-win32 picks the adapter's driver, Mesa's VA-on-D3D12
    /// (`vaon12`) where the adapter's registry names none. `None` is the
    /// adapter the driver picks, for the examples. No import check runs:
    /// Windows makes no dma-buf, so the driver is lent no import
    /// ([`Display::import_writes`] says so) and frames come back through
    /// images. `Err` where the driver takes no Direct3D 12 resource as a
    /// decode's surface, the one way a pool hands it its textures
    /// (`super::surface::takes_resources`).
    #[cfg(windows)]
    pub fn open_adapter(luid: Option<[u8; 8]>, runtime: Arc<dyn Runtime>) -> Result<Self, Error> {
        let Some(step) = runtime.exit_step() else {
            park_for_good()
        };
        super::libva::load().map_err(Error::Load)?;
        // The whole open, past which the display's own calls take their turns; not had, the open
        // goes on beside what holds it.
        let owner = Owner::display();
        let _turn = PROCESS.turn(&*runtime, owner, "a VA-API display's open");
        let adapter = luid
            .as_ref()
            .map_or(core::ptr::null(), |luid| luid.as_ptr().cast());
        // SAFETY: `adapter` is null or a LUID's 8 bytes (`LowPart` then
        // `HighPart`, little-endian, as Vulkan's `deviceLUID` holds them),
        // read during the call alone.
        let raw = unsafe { ffi::vaGetDisplayWin32(adapter) };
        if raw.is_null() {
            return Err(Error::NoDisplay);
        }
        let name = match luid {
            Some(luid) => format!("the DXGI adapter of LUID {:#x}", u64::from_le_bytes(luid)),
            None => "the DXGI adapter the driver picks".to_owned(),
        };
        let display = Self::initialise(raw, name, None, (luid, owner), runtime, step)?;
        super::surface::takes_resources(&display)?;
        Ok(display)
    }

    /// The Direct3D 12 device on the display's adapter, which its pools
    /// make their shared textures with (`super::d3d12`); `Err` with why
    /// where none is made.
    #[cfg(windows)]
    pub(crate) fn d3d12(&self) -> Result<&super::d3d12::Device, String> {
        super::d3d12::device_of(&self.inner.d3d12, self.inner.adapter)
    }

    /// The rest of an open, on the display `raw` libva made: `vaInitialize`,
    /// the driver's answers and, where Linux makes dma-bufs, the import
    /// check. `step` is the open's step of the host's exit gate, ended once
    /// libva's own calls of the open are made.
    fn initialise(
        raw: ffi::VADisplay,
        path: String,
        node: Option<File>,
        at: At,
        runtime: Arc<dyn Runtime>,
        step: ExitStep,
    ) -> Result<Self, Error> {
        #[cfg(unix)]
        let () = at;
        #[cfg(windows)]
        let (adapter, owner) = at;
        // SAFETY: `raw` is a display; a null callback disables the
        // messages (va.h, vaSetInfoCallback).
        unsafe { ffi::vaSetInfoCallback(raw, None, core::ptr::null_mut()) };
        // Before the driver makes its own contexts, so that no reset falls between.
        let asked = reset::asked(node.as_ref());
        let (mut major, mut minor) = (0, 0);
        // SAFETY: `raw` is a display, and the out-pointers are valid.
        let load = || unsafe { ffi::vaInitialize(raw, &mut major, &mut minor) };
        // It loads the driver, whose code is read ahead of a later decode.
        let status = crate::library_pages::loading(load);
        // vaInitialize loaded the driver, which may have registered exit-time destructors: the
        // host's exit gate runs its handler before them (`Runtime::arm_exit`), and so after
        // every call of the display's still in progress (`super::calls`).
        runtime.arm_exit();
        if let Err(e) = check("vaInitialize", status) {
            // SAFETY: vaTerminate also frees a display that failed to
            // initialise, as libva's own tools do.
            unsafe { ffi::vaTerminate(raw) };
            return Err(e);
        }
        // SAFETY: an initialised display; the string lives as long as it.
        let vendor = unsafe { ffi::vaQueryVendorString(raw) };
        let vendor = if vendor.is_null() {
            String::new()
        } else {
            // SAFETY: non-null and NUL-terminated.
            unsafe { CStr::from_ptr(vendor) }
                .to_string_lossy()
                .into_owned()
        };
        drop(step);
        let calls = Arc::new(Calls::new(raw, Arc::clone(&runtime)));
        let resets = Arc::new(Resets::of(asked, &path, &vendor));
        let display = Self {
            inner: Arc::new(DisplayInner {
                #[cfg(windows)]
                line: Line::new(owner, Arc::clone(&calls)),
                calls,
                losses: Losses::default(),
                resets,
                version: (major, minor),
                vendor,
                path,
                answers: Mutex::new(Answers::default()),
                done_once_read: node.as_ref().is_some_and(is_i915),
                node,
                runtime,
                import_writes: OnceLock::new(),
                picture_qp: Learned::new(),
                main10: Learned::new(),
                answers_file: OnceLock::new(),
                #[cfg(windows)]
                adapter,
                #[cfg(windows)]
                d3d12: OnceLock::new(),
            }),
        };
        display.prime();
        let writes = super::import_check::learn(&display);
        let _ = display.inner.import_writes.set(writes);
        Ok(display)
    }

    /// A display of no driver's, whose calls a test counts, its GPU's resets as `resets` says.
    /// It must be cut off as its last handle goes, or a real `vaTerminate` is made of it.
    #[cfg(all(test, unix))]
    pub(super) fn stand_in(resets: Resets, runtime: Arc<dyn Runtime>) -> Self {
        Self {
            inner: Arc::new(DisplayInner {
                calls: Arc::new(Calls::new(core::ptr::null_mut(), Arc::clone(&runtime))),
                losses: Losses::default(),
                resets: Arc::new(resets),
                version: (1, 0),
                vendor: String::new(),
                path: "a stand-in".to_owned(),
                answers: Mutex::new(Answers::default()),
                done_once_read: false,
                node: None,
                runtime,
                import_writes: OnceLock::new(),
                picture_qp: Learned::new(),
                main10: Learned::new(),
                answers_file: OnceLock::new(),
            }),
        }
    }

    /// The driver's answers kept so far (`super::caps`).
    pub(crate) fn answers_lock(&self) -> &Mutex<Answers> {
        &self.inner.answers
    }

    /// Another handle to this display.
    pub fn clone_ref(&self) -> Self {
        Self {
            inner: self.inner.clone(),
        }
    }

    /// Whether `other` is a handle to this display.
    pub(crate) fn is_same(&self, other: &Display) -> bool {
        Arc::ptr_eq(&self.inner, &other.inner)
    }

    /// The era of what is made on the display from now on, read before it is made
    /// (`super::losses`).
    pub(crate) fn era(&self) -> Era {
        self.inner.losses.era()
    }

    /// Whether the driver lost what was made in `era`.
    pub(crate) fn is_past(&self, era: Era) -> bool {
        self.inner.losses.is_past(era)
    }

    /// `result`, of a call on what was made in `era`, which is past from now on where the driver
    /// answered so.
    pub(crate) fn noted<T>(&self, era: Era, result: Result<T, Error>) -> Result<T, Error> {
        self.inner.losses.note(era, &result);
        result
    }

    /// The runtime it was opened on.
    pub fn runtime(&self) -> &Arc<dyn Runtime> {
        &self.inner.runtime
    }

    /// The driver's vendor string (`vaQueryVendorString`).
    pub fn vendor(&self) -> &str {
        &self.inner.vendor
    }

    /// What the driver's video processing writes into memory imported as a
    /// linear surface, as the display's check at its opening found it
    /// (`super::import_check`).
    pub fn import_writes(&self) -> ImportWrites {
        (self.inner.import_writes.get().cloned())
            .unwrap_or_else(|| ImportWrites::none("the display's import check has not run"))
    }

    /// What of an import of `format` the driver's video processing writes
    /// right, as the display's check found it: the staged copy back's
    /// ([`super::readback`]) and zero copy's ([`super::zero_copy`]) memory.
    /// `Err` says why the driver is lent no such import.
    pub(crate) fn writes_imports(&self, format: SurfaceFormat) -> Result<ImportWrite, String> {
        match self.inner.import_writes.get() {
            Some(writes) => writes.of(format),
            None => Err("the display's import check has not run".to_owned()),
        }
    }

    /// Whose QP the driver codes an HEVC P picture at, once known.
    pub(crate) fn picture_qp(&self) -> &Learned<PictureQp> {
        &self.inner.picture_qp
    }

    /// What the driver decodes of HEVC Main 10, once known.
    pub(crate) fn main10(&self) -> &LearnedMain10 {
        &self.inner.main10
    }

    /// Where what the checks of the driver find is kept, once a caller names it.
    pub(super) fn answers_file(&self) -> &OnceLock<PathBuf> {
        &self.inner.answers_file
    }

    /// The VA-API version libva reports, major and minor.
    pub fn api_version(&self) -> (i32, i32) {
        self.inner.version
    }

    /// Whether a surface's sync ends only once the runs that read the surface ended too, as on
    /// i915, whose drivers ask the kernel whether the surface's memory is idle (**read** in
    /// intel-media-driver 26.3.5, `DdiMedia_SyncSurface2`, and in Linux 7.2's
    /// `i915_gem_wait_ioctl`, which waits for the readers too, `I915_WAIT_ALL`).
    pub(crate) fn done_once_read(&self) -> bool {
        self.inner.done_once_read
    }

    /// The render node the display is on.
    pub fn path(&self) -> &str {
        &self.inner.path
    }

    /// `call`, with the display's handle, made on this thread by the
    /// deadline of the frame in hand (`wait::current`), which a wait for
    /// the display sets where none has: [`Error::Stalled`] where a call
    /// that may wait for the GPU holds the display past it
    /// ([`super::calls`]).
    #[track_caller]
    pub(crate) fn call<T>(&self, call: impl FnOnce(ffi::VADisplay) -> T) -> Result<T, Error> {
        // Asked with the gate had: the call it waited behind may have met the reset.
        let made = |raw| (!self.is_cut_off()).then(|| call(raw));
        self.inner
            .calls
            .call(|| self.inner.calls.due(), made)
            .map_err(|_| held())?
            .ok_or(Error::Lost)
    }

    /// Whether hardware video is over on the display: its GPU was reset, and its driver would end
    /// the process at the next work (`super::reset`).
    pub fn is_cut_off(&self) -> bool {
        self.inner.resets.is_cut()
    }

    /// Has the kernel answer from now on that the display's GPU was reset, which it was not.
    #[cfg(all(test, unix))]
    pub(super) fn pretend_reset(&self) {
        self.inner.resets.pretend();
    }

    /// Returns once a reset that ended a wait for the GPU begun at `from` is one the kernel says
    /// (`super::reset`).
    pub(super) fn settle(&self, from: MonoTime) {
        self.inner.resets.settle(&*self.inner.runtime, from);
    }

    /// `question`, whether work the GPU was given is done, by `deadline`: [`Display::call`], but
    /// asked of a display cut off too, as it submits nothing (`super::reset`).
    #[track_caller]
    pub(crate) fn ask_by<T>(
        &self,
        deadline: MonoTime,
        question: impl FnOnce(ffi::VADisplay) -> T,
    ) -> Result<T, Error> {
        self.inner
            .calls
            .call(|| deadline, question)
            .map_err(|_| held())
    }

    /// [`Display::ask_by`], made on this thread now, where no call that may wait for
    /// the GPU holds the display: `None` where one does.
    #[track_caller]
    pub(crate) fn try_ask<T>(&self, question: impl FnOnce(ffi::VADisplay) -> T) -> Option<T> {
        self.inner.calls.try_call(question)
    }

    /// `call`, a call that may wait for the GPU, made on the display's
    /// call thread; its answer waited for until the deadline of the frame
    /// in hand (`wait::current`). Past it [`Error::Stalled`], with `what`,
    /// and what the call gives once it returns goes to `late`, there, but on a display cut off.
    /// Whatever the call uses must outlive it: each destroy the display
    /// makes ([`Display::release`]) is made behind it.
    #[track_caller]
    pub(crate) fn wait_call<T: Send + 'static>(
        &self,
        what: &str,
        call: impl FnOnce(ffi::VADisplay) -> T + Send + 'static,
        late: impl FnOnce(ffi::VADisplay, T) + Send + 'static,
    ) -> Result<T, Error> {
        self.wait_call_by(self.inner.calls.due(), what, call, late)
    }

    /// [`Display::wait_call`], until `deadline`.
    #[track_caller]
    pub(crate) fn wait_call_by<T: Send + 'static>(
        &self,
        deadline: MonoTime,
        what: &str,
        call: impl FnOnce(ffi::VADisplay) -> T + Send + 'static,
        late: impl FnOnce(ffi::VADisplay, T) + Send + 'static,
    ) -> Result<T, Error> {
        let resets = Arc::clone(&self.inner.resets);
        let runtime = Arc::clone(&self.inner.runtime);
        // Asked on the call thread as it is made, as in `Display::call`.
        let made = move |raw| {
            if resets.is_cut() {
                return None;
            }
            let from = runtime.now();
            let value = call(raw);
            resets.settle(&*runtime, from);
            Some(value)
        };
        let resets = Arc::clone(&self.inner.resets);
        let late = move |raw, value| {
            if let Some(value) = value
                && !resets.is_cut()
            {
                late(raw, value);
            }
        };
        self.inner
            .calls
            .wait_call(deadline, made, late)
            .map_err(|late| match late {
                Late::NotMade => held(),
                Late::InFlight => Error::Stalled(format!("{what} in time")),
            })?
            .ok_or(Error::Lost)
    }

    /// `release`, a destroy or an unmap: made now where no call that may
    /// wait for the GPU holds the display, else behind it, on the call
    /// thread. Never waited for, and never made on a display cut off (`super::reset`).
    #[track_caller]
    pub(crate) fn release(&self, release: impl FnOnce(ffi::VADisplay) + Send + 'static) {
        let resets = Arc::clone(&self.inner.resets);
        // Asked as it is made: the call it was ordered behind may have met the reset.
        self.inner.calls.release(move |raw| {
            if !resets.is_cut() {
                release(raw);
            }
        });
    }

    /// The process's turn at the driver for `what` (`crate::driver_order`): on Windows waited for
    /// while a trial, another display or an encoder's making or ending has it, up to that module's
    /// bound, past which `Err` says what holds it; elsewhere at once.
    #[cfg_attr(unix, allow(clippy::unused_self, clippy::unnecessary_wraps))]
    pub(crate) fn turn(&self, what: &'static str) -> Result<Turn, &'static str> {
        #[cfg(windows)]
        {
            DRIVER.turn(&self.inner.line, what)
        }
        #[cfg(unix)]
        {
            let _ = what;
            Ok(Turn)
        }
    }

    /// A context made by `make`. On Windows it is counted live before `make` asks the driver,
    /// behind any teardowns being made, and the count is taken back where `make` fails
    /// (`super::lifecycle`), so that no teardown of the process's displays is made while a context
    /// is being made, and it is made in the display's turn.
    pub(crate) fn create_context<T>(
        &self,
        make: impl FnOnce() -> Result<T, Error>,
    ) -> Result<T, Error> {
        #[cfg(windows)]
        {
            DRIVER.create(&self.inner.line, make)
        }
        #[cfg(unix)]
        {
            make()
        }
    }

    /// `release`, the teardown `kind`, made as [`Display::release`] makes a release.
    ///
    /// On Windows it is held while a context lives in the process, on any display (a context's,
    /// while another does), and made, behind the teardowns held and the contexts kept before it
    /// (`Display::context_let_go`), once the last live context's end is asked for. **Measured**
    /// on the UHD Graphics 630 (vaon12 of Mesa 26.2.7 over Intel's Direct3D 12 video driver,
    /// 2026-11-17), two threads each decoding a 4K H.264 stream on one display, their decoders
    /// let go round after round or kept (`super::teardown`): a decoder let go while another
    /// lived ended the process in an access violation inside Intel's `igd12dxva64.dll` at the
    /// other's next `vaEndPicture`, or had that call fail, in every run of every shape tried:
    /// with the other decoder idle and its last picture done and read back; with no teardown
    /// between another context's `vaBeginPicture` and its `vaEndPicture`'s return; with each
    /// context's pictures submitted alone, once the other contexts' last pictures were done.
    /// With teardowns held until no context lived, and with the decoders kept until both
    /// threads ended, every run passed, as one thread making and letting go decoders one after
    /// another did. **Measured** again there (2026-11-20), with the context's teardown alone
    /// held: that test passed twice with a pool's surfaces destroyed at once, and twice with
    /// its surfaces and the config, but rounds of 1, 2 and 4 decoders on one display, each
    /// decoding the whole stream at once with each picture waited for and not read back, so that
    /// a decoder of a round is let go while the others decode, failed in every run of 6
    /// (potluck jobs 61922, 61930 and 61939): in the round of 2 or of 4, a decoder's
    /// `vaEndPicture` failed ("operation failed"). With the pool's surfaces' teardown held as
    /// well, 2 runs of 2 passed (job 61948), as 4 of 4 did with every teardown held
    /// (jobs 61878 and 61926). So every teardown is held, and a decoder's context is kept
    /// with its pool and its config (`super::caps::Context::new_decoder`), so that a decoder of
    /// its shape takes them back rather than holding more. `super::held` counts the live
    /// contexts and keeps what is held. While a decoder cache is held (`Display::cache_decoders`),
    /// the contexts kept when no context lives stay, within its bounds, and are destroyed once it
    /// goes.
    #[track_caller]
    pub(crate) fn release_teardown(
        &self,
        kind: Teardown,
        release: impl FnOnce(ffi::VADisplay) + Send + 'static,
    ) {
        #[cfg(windows)]
        {
            DRIVER.ask(&self.inner.line, kind, Box::new(release));
        }
        #[cfg(unix)]
        {
            let _ = kind;
            self.release(release);
        }
    }

    /// A decoder's context let go (`Context::new_decoder`), with its config and its pool: kept
    /// while another context lives, or while a decoder cache's idle epoch holds
    /// it, for a decoder of its shape to take back
    /// ([`Display::take_context`]), else destroyed, behind what was held and kept before it, as
    /// a context's teardown is made ([`Display::release_teardown`]). A context kept holds what
    /// its decoder holds, and is taken back rather than another made beside it, so what the
    /// contexts kept hold while active is bounded by the most decoders of one shape that lived
    /// at once; an idle epoch is bounded by its charge (`super::held`).
    #[cfg(windows)]
    pub(crate) fn context_let_go(&self, context: KeptContext) {
        debug_assert!(
            self.is_same(context.display()),
            "a context of the display's"
        );
        DRIVER.let_go(context);
    }

    /// `release`, a teardown nothing holds any longer, made in the display's turn
    /// ([`Driver::end`]).
    #[cfg(windows)]
    pub(super) fn end(&self, release: impl FnOnce(ffi::VADisplay) + Send + 'static) {
        DRIVER.end(&self.inner.line, release);
    }

    /// Whose turns the display's calls take.
    #[cfg(windows)]
    fn owner(&self) -> Owner {
        self.inner.line.owner()
    }

    /// A decoder's context of `shape` kept on the display ([`Display::context_let_go`]), whose
    /// pool neither stalled nor was lost since, taken back and counted live.
    #[cfg(windows)]
    pub(crate) fn take_context(&self, shape: &ContextShape) -> Option<KeptContext> {
        DRIVER.take(|kept| {
            self.is_same(kept.display()) && kept.shape == *shape && kept.pool.is_usable()
        })
    }
}

/// The error of a call not made by its deadline, the display held by a
/// call that waits for the GPU.
fn held() -> Error {
    Error::Stalled("a driver call ahead of this one on the display in time".into())
}

#[cfg(test)]
#[cfg(unix)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::mpsc;
    use std::time::Duration;

    use super::super::gated::{GatedRuntime, close_the_gate};
    use crate::core::runtime::StdRuntime;

    use super::*;

    /// The child's role in [`an_open_once_the_exit_began_makes_no_call_of_libva`].
    const OPEN_CHILD: &str = "RVG_TEST_DISPLAY_OPEN_CHILD";

    /// One picture's errors are the codec crate's of a picture, H.264's and HEVC's; what the
    /// decoder does not take, a record's errors and the driver's are not.
    #[test]
    fn one_picture_s_errors_are_the_codec_s_of_a_picture() {
        use crate::codec::{h264, hevc};
        for error in [
            Error::Bitstream(h264::Error::MissingReference),
            Error::HevcBitstream(hevc::Error::MissingReference),
            Error::HevcBitstream(hevc::Error::SkippedLeadingPicture),
        ] {
            assert!(error.is_picture_error(), "{error}");
        }
        for error in [
            Error::Bitstream(h264::Error::Unsupported("data partitioning")),
            Error::Bitstream(h264::Error::AvccVersion),
            Error::HevcBitstream(hevc::Error::HvccVersion),
            Error::Unsupported("4:2:2".to_owned()),
            Error::OutOfSurfaces,
            Error::Stalled("a decode".to_owned()),
        ] {
            assert!(!error.is_picture_error(), "{error}");
        }
    }

    /// An open begun once the process's exit closed the host's gate makes no call of libva's:
    /// its thread parks before it loads libva, where it would otherwise fail at once, no node
    /// being at the path. Run in a child process of its own, which closes the gate.
    #[test]
    fn an_open_once_the_exit_began_makes_no_call_of_libva() {
        if std::env::var_os(OPEN_CHILD).is_some() {
            close_the_gate();
            let (done, opened) = mpsc::channel();
            StdRuntime::thread("test-exit-open", move || {
                let open = Display::open("/nonexistent/renderD128", Arc::new(GatedRuntime));
                let _ = done.send(open.is_ok());
            })
            .expect("a thread");
            let code = match opened.recv_timeout(Duration::from_millis(300)) {
                Err(mpsc::RecvTimeoutError::Timeout) => 0,
                _ => 3,
            };
            std::process::exit(code);
        }
        let name = "vaapi::va::display::tests::an_open_once_the_exit_began_makes_no_call_of_libva";
        let status = std::process::Command::new(std::env::current_exe().expect("the test"))
            .args(["--exact", name, "--nocapture", "--test-threads=1"])
            .env(OPEN_CHILD, "1")
            .status()
            .expect("a child");
        assert!(
            status.success(),
            "the open went on past the closed gate (3): {status:?}"
        );
    }

    /// The child's role in
    /// [`a_display_let_go_once_its_drivers_exit_time_destructors_ran_calls_nothing`].
    const LATE_CHILD: &str = "RVG_TEST_DISPLAY_LATE_CHILD";

    /// Set by the late exit handler, which has the display let go.
    static LET_GO: AtomicBool = AtomicBool::new(false);
    /// Set once the display's drop returned, its `vaTerminate` made.
    static DROPPED: AtomicBool = AtomicBool::new(false);

    /// An exit handler registered before the display opens, so that it runs after the exit-time
    /// destructors its driver registered as `vaInitialize` loaded it: has the display let go,
    /// and ends the process with 3 where the drop returned within a second.
    extern "C" fn let_go_late() {
        LET_GO.store(true, Ordering::SeqCst);
        for _ in 0..1000 {
            if DROPPED.load(Ordering::SeqCst) {
                // SAFETY: ends the process at once, which is the point.
                unsafe { libc::_exit(3) };
            }
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    /// A display let go on another thread once the process's exit ran its driver's exit-time
    /// destructors, as a device's display was when a test process exited as the device's thread
    /// let it go: its last `vaTerminate` then aborted in iHD's frees ("double free or corruption
    /// (out)", "free(): invalid pointer") on the Iris Xe. With the host's gate armed as the
    /// display opened, the gate closed before those destructors ran, and the drop parks its
    /// thread before any call. Run in child processes of their own, which exit.
    #[test]
    #[ignore = "needs a VA-API GPU: run on the VA-API host"]
    fn a_display_let_go_once_its_drivers_exit_time_destructors_ran_calls_nothing() {
        let node = crate::vaapi::tested_node::render_node();
        if std::env::var_os(LATE_CHILD).is_some() {
            // SAFETY: a plain function that never unwinds.
            assert_eq!(unsafe { libc::atexit(let_go_late) }, 0);
            let display = Display::open(&node, Arc::new(GatedRuntime)).expect("a display");
            StdRuntime::thread("test-late-drop", move || {
                while !LET_GO.load(Ordering::SeqCst) {
                    std::thread::sleep(Duration::from_millis(1));
                }
                drop(display);
                DROPPED.store(true, Ordering::SeqCst);
            })
            .expect("a thread");
            std::process::exit(0);
        }
        let name = "vaapi::va::display::tests::\
                    a_display_let_go_once_its_drivers_exit_time_destructors_ran_calls_nothing";
        for _ in 0..5 {
            let child = std::process::Command::new(std::env::current_exe().expect("the test"))
                .args([
                    "--exact",
                    name,
                    "--nocapture",
                    "--test-threads=1",
                    "--ignored",
                ])
                .env(LATE_CHILD, "1")
                .output()
                .expect("a child");
            let stderr = String::from_utf8_lossy(&child.stderr);
            assert!(
                child.status.success(),
                "{node}: the display's drop made its vaTerminate after the driver's exit-time \
                 destructors (3), or the child ended otherwise: {:?}\n{stderr}",
                child.status
            );
        }
    }
}
