//! What a picture takes where pictures come with the GPU idle between them, as a call's do: some
//! took half a second more than the others, all of it in the wait for the encoder's output. The
//! GPU starts such work late with the host's display off (docs/qemu.md, "Windows hosts: timing with
//! the display on"), so each arm says what the display was.

use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool, Ordering};

use super::*;

/// A Direct3D 11 device on the first adapter, for video, and its immediate context.
fn device() -> (Com, Com) {
    const VIDEO_SUPPORT: u32 = 0x800;
    const SDK_VERSION: u32 = 7;
    type Create = unsafe extern "system" fn(
        *mut c_void,
        u32,
        *mut c_void,
        u32,
        *const u32,
        u32,
        u32,
        *mut *mut c_void,
        *mut u32,
        *mut *mut c_void,
    ) -> Hresult;
    let adapter = adapter();
    let (mut device, mut context) = (null_mut(), null_mut());
    // SAFETY: the function its name exports, of its signature in the SDK's headers, which writes a
    // device and its context, each with a reference of ours.
    let result = unsafe {
        let create = system_function("d3d11.dll", c"D3D11CreateDevice").unwrap();
        let create = std::mem::transmute::<NonNull<c_void>, Create>(create);
        create(
            adapter.raw(),
            0,
            null_mut(),
            VIDEO_SUPPORT,
            std::ptr::null(),
            0,
            SDK_VERSION,
            &mut device,
            null_mut(),
            &mut context,
        )
    };
    (
        Com::made("D3D11CreateDevice", result, device).unwrap(),
        Com::made("D3D11CreateDevice's context", result, context).unwrap(),
    )
}

/// A Direct3D 11 device of its own, and a manager of it, as a transform takes one.
fn manager() -> (Com, Com) {
    const IID_ID3D10_MULTITHREAD: Guid = guid(
        0x9b7e_4e00,
        0x342c,
        0x4106,
        [0xa1, 0x9f, 0x4f, 0x27, 0x04, 0xf6, 0x89, 0xf0],
    );
    const SET_MULTITHREAD_PROTECTED: usize = 5;
    const RESET_DEVICE: usize = 7;
    type Protect = unsafe extern "system" fn(*mut c_void, i32) -> i32;
    type Make = unsafe extern "system" fn(*mut u32, *mut *mut c_void) -> Hresult;
    type Reset = unsafe extern "system" fn(*mut c_void, *mut c_void, u32) -> Hresult;
    let (device, _context) = device();
    let shared = device
        .query(&IID_ID3D10_MULTITHREAD, "ID3D10Multithread")
        .unwrap();
    let (mut token, mut out) = (0, null_mut());
    // SAFETY: the function its name exports and two methods, each at its index and of its signature
    // in the SDK's headers. The manager takes a reference of the device.
    unsafe {
        shared.method::<Protect>(SET_MULTITHREAD_PROTECTED)(shared.raw(), 1);
        let make = system_function("mfplat.dll", c"MFCreateDXGIDeviceManager").unwrap();
        let make = std::mem::transmute::<NonNull<c_void>, Make>(make);
        let result = make(&mut token, &mut out);
        let manager = Com::made("MFCreateDXGIDeviceManager", result, out).unwrap();
        let reset = manager.method::<Reset>(RESET_DEVICE);
        check("ResetDevice", reset(manager.raw(), device.raw(), token)).unwrap();
        (device, manager)
    }
}

/// Clears a small texture on a device of its own every 16 ms until `done`, as a screen that is
/// drawn does.
fn draw_a_screen(done: &AtomicBool) {
    const CREATE_TEXTURE_2D: usize = 5;
    const CREATE_RENDER_TARGET_VIEW: usize = 9;
    const CLEAR_RENDER_TARGET_VIEW: usize = 50;
    const FLUSH: usize = 111;
    type Make = unsafe extern "system" fn(
        *mut c_void,
        *const c_void,
        *const c_void,
        *mut *mut c_void,
    ) -> Hresult;
    type Clear = unsafe extern "system" fn(*mut c_void, *mut c_void, *const [f32; 4]);
    type Flush = unsafe extern "system" fn(*mut c_void);
    // `D3D11_TEXTURE2D_DESC`: 256x256, one level and layer, `DXGI_FORMAT_B8G8R8A8_UNORM`, one
    // sample, the default usage, a render target.
    let desc: [u32; 11] = [256, 256, 1, 1, 87, 1, 0, 0, 0x20, 0, 0];
    let (device, context) = device();
    // SAFETY: four methods, each at its index and of its signature in the SDK's headers, the
    // context's called on this thread alone.
    unsafe {
        let mut out = null_mut();
        let make = device.method::<Make>(CREATE_TEXTURE_2D);
        let result = make(
            device.raw(),
            desc.as_ptr().cast(),
            std::ptr::null(),
            &mut out,
        );
        let texture = Com::made("CreateTexture2D", result, out).unwrap();
        let mut out = null_mut();
        let make = device.method::<Make>(CREATE_RENDER_TARGET_VIEW);
        let result = make(device.raw(), texture.raw(), std::ptr::null(), &mut out);
        let view = Com::made("CreateRenderTargetView", result, out).unwrap();
        while !done.load(Ordering::Relaxed) {
            let clear = context.method::<Clear>(CLEAR_RENDER_TARGET_VIEW);
            clear(context.raw(), view.raw(), &[0.5; 4]);
            context.method::<Flush>(FLUSH)(context.raw());
            std::thread::sleep(Duration::from_millis(16));
        }
    }
}

/// What an arm of the measurement is.
#[derive(Clone, Copy, Debug)]
struct Arm {
    name: &'static str,
    size: [u32; 2],
    /// Whether the encoder is given a Direct3D 11 device.
    device: bool,
    /// Whether a query is submitted on that device once a picture took 50 ms.
    query: bool,
    /// Whether a screen is drawn beside it.
    screen: bool,
    /// The milliseconds from one picture's start to the next's, their pictures drawn before; `None`
    /// where each is drawn just before it is encoded, 40 to 100 ms the GPU has nothing to do in.
    pace: Option<u64>,
}

/// The encoders of an arm, and the pictures of each.
const ENCODERS: usize = 5;
const PICTURES: usize = 80;
/// What a picture takes at most that is not one of the slow ones.
const SLOW: Duration = Duration::from_millis(50);

const PLAIN: Arm = Arm {
    name: "plain",
    size: [1920, 1080],
    device: false,
    query: false,
    screen: false,
    pace: None,
};
const DEVICE: Arm = Arm {
    name: "a device given",
    device: true,
    ..PLAIN
};
const SMALLER: [u32; 2] = [1280, 720];

/// How many pictures take over 50 ms, how long the longest does and which they are, first pictures
/// aside, where the GPU has nothing to do between them, 400 pictures an arm, with the display as it
/// is found, off on a host nobody is at: plain, with a Direct3D 11 device given to the encoder,
/// and with one on which a query is submitted once a picture took 50 ms. Where the query is done at
/// once and the picture is not, the GPU was awake and the encoder's event came late; where the
/// picture is done with it, the GPU had started its work late. Printed, for the arm's docs.
#[test]
#[ignore = "a measurement on the Windows host's GPU"]
fn measure_the_pace_1() {
    measure(PLAIN);
    measure(DEVICE);
    measure(Arm {
        name: "a device given, a query after 50 ms",
        query: true,
        ..DEVICE
    });
}

/// The same with the display on: lit for this where it was off, and off again after.
#[test]
#[ignore = "a measurement on the Windows host's GPU, whose display it lights"]
fn measure_the_pace_2_lit() {
    let was_off = display::state().0 == 0;
    let lit = display::light();
    if lit {
        measure(PLAIN);
        measure(DEVICE);
    } else {
        eprintln!("mediafoundation: pace: the display does not light: no arm with it on");
    }
    if was_off {
        let off = display::turn_off();
        eprintln!("mediafoundation: pace: the display is off again: {off}");
    }
}

/// The same with the display as it is found: with other work on the GPU beside it, at 1280x720
/// without a device and with one, at 30 pictures a second, and plain once more.
#[test]
#[ignore = "a measurement on the Windows host's GPU"]
fn measure_the_pace_3() {
    measure(Arm {
        name: "a screen beside",
        screen: true,
        ..PLAIN
    });
    measure(Arm {
        size: SMALLER,
        ..PLAIN
    });
    measure(Arm {
        size: SMALLER,
        ..DEVICE
    });
    measure(Arm {
        name: "30 a second",
        pace: Some(33),
        ..PLAIN
    });
    measure(PLAIN);
}

/// Codes an arm's pictures and prints what they took. A picture that fails ends the test.
fn measure(arm: Arm) {
    let runtime = runtime();
    let api = Api::get().unwrap();
    let settings = settings(Profile::H264High, arm.size);
    let drawn: Vec<TrialPicture> = (0..8)
        .map(|i| {
            let mut source = TrialPicture::new(arm.size[0], arm.size[1]);
            source.draw(i);
            source
        })
        .collect();
    let mut source = TrialPicture::new(arm.size[0], arm.size[1]);
    let (mut each, mut slow, mut firsts) = (Vec::new(), Vec::new(), Vec::new());
    let mut aware = None;
    let (shown, told) = display::state();
    for n in 0..ENCODERS {
        let encoders = api.h264_encoders(first_adapter()).unwrap();
        let mut encoder = Encoder::of(api, &encoders[0], &settings, &runtime).unwrap();
        aware = (encoder.transform.attributes().unwrap()).get_u32(&SA_D3D11_AWARE);
        let device = arm.device.then(|| give_a_device(&encoder.transform));
        let query = device.as_ref().filter(|_| arm.query).map(Query::new);
        (encoder.configure(&settings, Layers::One, SPEED))
            .unwrap_or_else(|why| panic!("{}: {why}, aware {aware:?}", arm.name));
        let done = AtomicBool::new(false);
        std::thread::scope(|scope| {
            if arm.screen {
                scope.spawn(|| draw_a_screen(&done));
            }
            let started = runtime.now();
            for i in 0..PICTURES {
                let planes = match arm.pace {
                    None => {
                        source.draw(i);
                        source.planes()
                    }
                    Some(pace) => {
                        let next = Duration::from_millis(pace * i as u64);
                        runtime.sleep_until(started.saturating_add(next));
                        drawn[i % drawn.len()].planes()
                    }
                };
                let from = runtime.now();
                let said = coded(&mut encoder, planes, query.as_ref());
                let ms = runtime.elapsed_since(from).as_secs_f64() * 1e3;
                let said = match said {
                    Ok(said) => said,
                    Err(why) => {
                        done.store(true, Ordering::Relaxed);
                        panic!("{}: encoder {n}, picture {i}: {why}", arm.name)
                    }
                };
                if i == 0 {
                    firsts.push(format!("{ms:.0}{said}"));
                    continue;
                }
                if ms > SLOW.as_secs_f64() * 1e3 {
                    slow.push(format!("{n}/{i} {ms:.0}{said}"));
                }
                each.push(ms);
            }
            done.store(true, Ordering::Relaxed);
        });
    }
    each.sort_by(f64::total_cmp);
    let middle = each.get(each.len() / 2).copied().unwrap_or_default();
    let longest = each.last().copied().unwrap_or_default();
    let (shown_last, told_last) = display::state();
    eprintln!(
        "mediafoundation: pace: {}, {:?}, display {shown} to {shown_last} ({} changes): {} \
         pictures, {} over 50 ms, the longest {longest:.1} ms, the median {middle:.1}; those over, \
         encoder/picture ms: [{}]; the first ones {}; aware {aware:?}",
        arm.name,
        arm.size,
        told_last - told,
        each.len(),
        slow.len(),
        slow.join(", "),
        firsts.join(" ")
    );
}

/// Codes the next picture as [`Encoder::encode`] does, with `query` submitted once it took
/// [`SLOW`]: says then when the query and the picture were done after that.
fn coded(
    encoder: &mut Encoder,
    planes: [Plane<'_>; 2],
    query: Option<&Query>,
) -> Result<String, String> {
    let mut out = Vec::new();
    let Some(query) = query else {
        return encoder
            .encode(planes, 28, false, &mut out)
            .map(|_| String::new());
    };
    let runtime = Arc::clone(&encoder.runtime);
    let sample = encoder.sample(planes)?;
    encoder.give(&sample.sample, 28, false)?;
    let given = runtime.now();
    let (mut asked, mut answered, mut said) = (None, None, String::new());
    // The query is waited for too, so that the next picture's finds none of it left.
    let picture = loop {
        let ready = encoder.take_events(&|encoder: &Encoder| encoder.ready > 0);
        if let Some(asked) = asked
            && answered.is_none()
            && query.is_done()?
        {
            answered = Some(runtime.elapsed_since(asked));
        }
        match ready {
            Some(ready) => {
                ready?;
                break runtime.now();
            }
            None if runtime.elapsed_since(given) > Duration::from_secs(5) => {
                return Err("no access unit in time".to_owned());
            }
            None => {}
        }
        if asked.is_none() && runtime.elapsed_since(given) > SLOW {
            query.submit();
            asked = Some(runtime.now());
        }
        std::thread::sleep(Duration::from_micros(100));
    };
    if let Some(asked) = asked {
        while answered.is_none() && runtime.elapsed_since(asked) < Duration::from_secs(5) {
            answered = query.is_done()?.then(|| runtime.elapsed_since(asked));
            std::thread::sleep(Duration::from_micros(100));
        }
        let picture = picture.saturating_duration_since(asked);
        said = format!(" (query done {answered:.1?} after its submit, the picture {picture:.1?})");
    }
    encoder.take(&mut out)?;
    encoder.keep(sample);
    Ok(said)
}

/// An event query on a device's immediate context (`D3D11_QUERY_EVENT`), which is protected for
/// several threads ([`manager`]).
struct Query {
    context: Com,
    query: Com,
}

impl Query {
    fn new(device: &Com) -> Self {
        const CREATE_QUERY: usize = 24;
        const GET_IMMEDIATE_CONTEXT: usize = 40;
        type Make =
            unsafe extern "system" fn(*mut c_void, *const [u32; 2], *mut *mut c_void) -> Hresult;
        type Get = unsafe extern "system" fn(*mut c_void, *mut *mut c_void);
        let (mut query, mut context) = (null_mut(), null_mut());
        // SAFETY: two methods, each at its index and of its signature in the SDK's headers, which
        // write an object each with a reference of ours. `D3D11_QUERY_DESC` is the query's kind, 0
        // an event, and its flags.
        let result = unsafe {
            device.method::<Get>(GET_IMMEDIATE_CONTEXT)(device.raw(), &mut context);
            device.method::<Make>(CREATE_QUERY)(device.raw(), &[0, 0], &mut query)
        };
        Self {
            context: Com::made("GetImmediateContext", 0, context).unwrap(),
            query: Com::made("CreateQuery", result, query).unwrap(),
        }
    }

    /// Ends the query after all the context recorded, and submits both.
    fn submit(&self) {
        const END: usize = 28;
        const FLUSH: usize = 111;
        type End = unsafe extern "system" fn(*mut c_void, *mut c_void);
        type Flush = unsafe extern "system" fn(*mut c_void);
        // SAFETY: two methods, each at its index and of its signature in the SDK's headers.
        unsafe {
            self.context.method::<End>(END)(self.context.raw(), self.query.raw());
            self.context.method::<Flush>(FLUSH)(self.context.raw());
        }
    }

    /// Whether the GPU is past its end.
    fn is_done(&self) -> Result<bool, String> {
        const GET_DATA: usize = 29;
        type Get = unsafe extern "system" fn(
            *mut c_void,
            *mut c_void,
            *mut c_void,
            u32,
            u32,
        ) -> Hresult;
        // SAFETY: the method at its index and of its signature in the SDK's headers, given no
        // place to write.
        let result = unsafe {
            let get = self.context.method::<Get>(GET_DATA);
            get(self.context.raw(), self.query.raw(), null_mut(), 0, 0)
        };
        check("GetData", result)?;
        // `S_FALSE` where the GPU is not there yet.
        Ok(result == 0)
    }
}

/// Whether a transform takes a Direct3D 11 device (`MF_SA_D3D11_AWARE`).
const SA_D3D11_AWARE: Guid = guid(
    0x206b_4fc8,
    0xfcf9,
    0x4c51,
    [0xaf, 0xe3, 0x97, 0x64, 0x36, 0x9e, 0x33, 0xa0],
);

/// Gives `transform`, whose types are not set yet, a [`manager`] of a device, which it answers.
fn give_a_device(transform: &Transform) -> Com {
    /// `IMFTransform::ProcessMessage`, and `MFT_MESSAGE_SET_D3D_MANAGER`.
    const PROCESS_MESSAGE: usize = 23;
    const SET_D3D_MANAGER: u32 = 2;
    type Process = unsafe extern "system" fn(*mut c_void, u32, *mut c_void) -> Hresult;
    let ((device, manager), transform) = (manager(), &transform.0);
    // SAFETY: the method at its index, given the message whose parameter is a device manager, which
    // the transform takes a reference of.
    let result = unsafe {
        let process = transform.method::<Process>(PROCESS_MESSAGE);
        process(transform.raw(), SET_D3D_MANAGER, manager.raw())
    };
    check("the message with a device", result).unwrap();
    device
}
