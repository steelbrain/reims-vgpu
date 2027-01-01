//! Whole drags, by the messages of XDND, on an X server with no screen (Xvfb): out of a window onto
//! another program's, and from another program over a window whose launcher listens. Each runs in a
//! child, as SDL's video, the environment and the UI thread are the process's. A host with no Xvfb
//! or no libXtst, which moves the server's mouse, skips them.

use std::io::{BufRead as _, BufReader, Read as _, Write as _};
use std::net::TcpListener;
use std::path::Path;
use std::process::{Child, Command, Stdio};

use reims_vgpu_vulkan::core::sync::Mutex;
use sdl3_sys::everything::{SDL_GetWindowPosition, SDL_WindowFlags};

use super::source::{Drag, Going};
use super::*;
use crate::handle::{Window, title};
use crate::native::linux::xlib::{quietly, symbol, xlib};
use crate::native::sdl_thread::ui::tests::{exit, on_ui, sdl_child, serve_offscreen, until};
use crate::sdl::shell;

use std::sync::Arc;
use std::time::Duration;

/// Escape's USB usage.
const ESCAPE: u16 = 0x29;

/// An X server with no screen, 1280 by 800 pixels.
struct Server {
    child: Child,
    display: String,
}

impl Server {
    /// One of its own number, or `None`, said, where the host has no Xvfb or no libXtst.
    fn start() -> Option<Server> {
        // SAFETY: a library's name.
        let xtst = unsafe { libc::dlopen(c"libXtst.so.6".as_ptr(), libc::RTLD_NOW) };
        let child = Command::new("Xvfb")
            .args(["-displayfd", "1", "-screen", "0", "1280x800x24"])
            .args(["-nolisten", "tcp", "-noreset"])
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn();
        let Some(mut child) = child.ok().filter(|_| !xtst.is_null()) else {
            eprintln!("skipped: no Xvfb or no libXtst on this host");
            return None;
        };
        let mut number = String::new();
        BufReader::new(child.stdout.take().unwrap())
            .read_line(&mut number)
            .unwrap();
        let display = format!(":{}", number.trim());
        Some(Server { child, display })
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// Run another X11 test on a private server, with SDL in its own process.
pub(in crate::native::linux) fn on_xvfb(test: &str, child: &str) {
    if let Some(server) = Server::start() {
        sdl_child(
            test,
            child,
            &[("SDL_VIDEO_DRIVER", "x11"), ("DISPLAY", &server.display)],
        );
    }
}

/// A new empty directory, removed as the test ends.
struct Dir(std::path::PathBuf);

impl Dir {
    fn new(name: &str) -> Dir {
        let dir = std::env::temp_dir().join(format!("rvg-x11-{}-{name}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        Dir(dir)
    }
}

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// The server's mouse and keyboard, and a window of another program's, at the screen's corner, 200
/// pixels a side.
struct Other {
    xlib: &'static Xlib,
    display: *mut c_void,
    atoms: Atoms,
    window: c_ulong,
    /// The drag's source over it.
    source: c_ulong,
    /// The last place it was told and has not answered, where it is slow.
    unanswered: Option<c_ulong>,
    slow: bool,
    /// What it was told, a word each.
    log: Vec<&'static str>,
    /// The list of files it was given.
    files: String,
}

/// `XTestFakeMotionEvent`, and the two calls of `XTestFakeButtonEvent`'s type.
type FakeMotion = unsafe extern "C" fn(*mut c_void, c_int, c_int, c_int, c_ulong) -> c_int;
type FakePress = unsafe extern "C" fn(*mut c_void, u32, c_int, c_ulong) -> c_int;

/// Call `name` of the library `library`.
fn call(library: &CStr, name: &CStr) -> *mut c_void {
    // SAFETY: a library's name.
    let library = unsafe { libc::dlopen(library.as_ptr(), libc::RTLD_NOW) };
    symbol(library, name).unwrap()
}

impl Other {
    /// The window, which takes drags as one of XDND's `version` does.
    fn new(version: c_ulong) -> Other {
        let xlib = xlib().unwrap();
        // SAFETY: a connection of this thread's own, and a window of its own on it.
        unsafe {
            let display = (xlib.open_display)(std::ptr::null());
            assert!(!display.is_null());
            let atoms = Atoms::of(xlib, display);
            let root = (xlib.default_root_window)(display);
            let window = (xlib.create_simple_window)(display, root, 0, 0, 200, 200, 0, 0, 0);
            let map: unsafe extern "C" fn(*mut c_void, c_ulong) -> c_int =
                std::mem::transmute(call(c"libX11.so.6", c"XMapWindow"));
            // A button's release and the pointer's moves.
            (xlib.select_input)(display, window, 1 << 3 | 1 << 6);
            map(display, window);
            (xlib.change_property)(
                display,
                window,
                atoms.aware,
                XA_ATOM,
                32,
                PROP_MODE_REPLACE,
                (&raw const version).cast(),
                1,
            );
            (xlib.sync)(display, 0);
            Other {
                xlib,
                display,
                atoms,
                window,
                source: 0,
                unanswered: None,
                slow: false,
                log: Vec::new(),
                files: String::new(),
            }
        }
    }

    /// Moves the mouse to `at`.
    fn move_to(&self, at: (c_int, c_int)) {
        // SAFETY: XTest's call, on this thread's connection.
        unsafe {
            let fake: FakeMotion =
                std::mem::transmute(call(c"libXtst.so.6", c"XTestFakeMotionEvent"));
            fake(self.display, -1, at.0, at.1, 0);
            (self.xlib.sync)(self.display, 0);
        }
    }

    /// Presses the left button, or lets it go.
    fn button(&self, down: bool) {
        self.press(c"XTestFakeButtonEvent", 1, down);
    }

    /// Presses Escape, or lets it go.
    fn escape(&self, down: bool) {
        // SAFETY: this thread's connection.
        let key = unsafe { (self.xlib.keysym_to_keycode)(self.display, 0xff1b) };
        self.press(c"XTestFakeKeyEvent", key.into(), down);
    }

    fn press(&self, name: &CStr, which: u32, down: bool) {
        // SAFETY: XTest's call, on this thread's connection.
        unsafe {
            let fake: FakePress = std::mem::transmute(call(c"libXtst.so.6", name));
            fake(self.display, which, down.into(), 0);
            (self.xlib.sync)(self.display, 0);
        }
    }

    /// Answers a place it was told, by its time: it takes the files.
    fn answer(&self) {
        let words = [self.window, 3, 0, 0, self.atoms.copy];
        self.tell(self.atoms.status, words);
    }

    fn tell(&self, message: c_ulong, words: [c_ulong; 5]) {
        let to = (self.source, self.source);
        quietly(self.xlib, self.display, || {
            // SAFETY: this thread's connection.
            unsafe {
                send(self.xlib, self.display, to, message, words);
                (self.xlib.sync)(self.display, 0);
            }
        });
    }

    /// Does what a program does with the messages of a drag.
    fn pump(&mut self) {
        let atoms = self.atoms;
        // SAFETY: this thread's connection; each event is read as its type's own.
        while unsafe { (self.xlib.pending)(self.display) } > 0 {
            let mut event = XEvent::zeroed();
            // SAFETY: as above.
            let (kind, message) = unsafe {
                (self.xlib.next_event)(self.display, &mut event);
                let at = &raw const event;
                (*at.cast::<c_int>(), *at.cast::<ClientMessage>())
            };
            match (kind, message.message) {
                (CLIENT_MESSAGE, kind) if kind == atoms.enter => {
                    self.source = message.word(0);
                    assert_eq!(message.word(2), atoms.uri_list);
                    self.log.push("enter");
                }
                (CLIENT_MESSAGE, kind) if kind == atoms.position => {
                    self.log.push("position");
                    assert_ne!(message.word(3), 0, "a time of the server's");
                    assert_eq!(
                        self.unanswered, None,
                        "a place before the last was answered"
                    );
                    self.unanswered = Some(message.word(2));
                    if !self.slow {
                        self.unanswered = None;
                        self.answer();
                    }
                }
                (CLIENT_MESSAGE, kind) if kind == atoms.leave => self.log.push("leave"),
                (CLIENT_MESSAGE, kind) if kind == atoms.drop => {
                    assert_eq!(self.unanswered, None, "a drop before the last was answered");
                    self.log.push("drop");
                    let (time, data) = (message.word(2), atoms.data);
                    assert_ne!(time, 0, "a time of the server's");
                    // SAFETY: as above.
                    unsafe {
                        let selection = atoms.selection;
                        let kind = atoms.uri_list;
                        let window = self.window;
                        (self.xlib.convert_selection)(
                            self.display,
                            selection,
                            kind,
                            data,
                            window,
                            time,
                        );
                    }
                }
                (31, _) => {
                    // SAFETY: as above.
                    let list = unsafe {
                        property(self.xlib, self.display, self.window, atoms.data, 1024, true)
                    };
                    let Some(Property::Bytes(list)) = list else {
                        panic!("no list of files");
                    };
                    self.files = String::from_utf8(list).unwrap();
                    self.tell(atoms.finished, [self.window, 1, atoms.copy, 0, 0]);
                }
                (5, _) => self.log.push("release"),
                (6, _) => self.log.push("motion"),
                _ => {}
            }
        }
    }

    /// Waits for `so`, answering the drag's messages meanwhile.
    fn until(&mut self, what: &str, mut so: impl FnMut(&Other) -> bool) {
        for _ in 0..2500 {
            self.pump();
            if so(self) {
                return;
            }
            std::thread::sleep(Duration::from_millis(2));
        }
        panic!("not within 5 s: {what}: {:?}", self.log);
    }
}

/// What a window's guest was told: the buttons down, the pointer's place, and each key pressed.
#[derive(Default)]
struct Guest {
    buttons: u32,
    at: (u16, u16),
    keys: Vec<u16>,
}

/// A point on the screen or a size, across then down.
type Pair = (c_int, c_int);

/// SDL's video on the X server, and a window there that draws nothing, its guest in a mode of 640
/// by 480: the window, what its guest is told, and its image's corner and size on the screen.
fn window() -> (Arc<Window>, Arc<Mutex<Guest>>, Pair, Pair) {
    serve_offscreen();
    let guest = Arc::new(Mutex::new(Guest::default()));
    let (pointer, key) = (Arc::clone(&guest), Arc::clone(&guest));
    let config = crate::WindowConfig {
        callbacks: crate::WindowCallbacks {
            pointer: Some(Arc::new(move |x, y, _, _, buttons| {
                let mut guest = pointer.lock();
                (guest.at, guest.buttons) = ((x, y), buttons);
            })),
            key: Some(Arc::new(move |usage, down| {
                if down {
                    key.lock().keys.push(usage);
                }
            })),
            ..crate::WindowCallbacks::default()
        },
        ..crate::WindowConfig::default()
    };
    let window = Window::new(config, 0, title(0));
    window.guest_mode(640, 480);
    let opening = Arc::clone(&window);
    on_ui(move || {
        let none = SDL_WindowFlags(0);
        let open = crate::native::sdl_thread::sdl::open_for;
        let opened = open(&opening, false, &[], none).unwrap();
        shell::keep(&opening, false, opened);
    });
    let id = window.id();
    let at = move || {
        on_ui(move || {
            shell::with_shell(id, |shell| {
                let (mut x, mut y) = (0, 0);
                // SAFETY: the window is SDL's, on its thread.
                assert!(unsafe { SDL_GetWindowPosition(shell.sdl, &mut x, &mut y) });
                let image = shell.layout.image;
                let corner = (x + image.x as c_int, y + image.y as c_int);
                (corner, (image.width as c_int, image.height as c_int))
            })
            .unwrap()
        })
    };
    until("the window is laid out", || at().1.0 > 0 && at().0.0 > 200);
    let (corner, size) = at();
    (window, guest, corner, size)
}

/// Asks for a drag of `file` as a launcher does, `generation` its number.
fn ask(dir: &Path, generation: u32, file: &Path) {
    let _ = std::fs::remove_file(dir.join("result"));
    let request = format!("gen={generation}\n{}\n", file.display());
    for (name, text) in [
        ("request", request),
        ("ready", format!("gen={generation}\n")),
    ] {
        std::fs::write(dir.join("aside"), text).unwrap();
        std::fs::rename(dir.join("aside"), dir.join(name)).unwrap();
    }
}

/// Files a launcher staged go out of a window as the host's own drag, and drop on another program's
/// window, in the guest nothing: Escape, then the button up. The drop waits for a target slow to
/// answer, and one of XDND 3, which says less, takes files too. Escape cancels the drag and does
/// not reach the guest, the VM's own window takes no drop, and after each the next press reaches
/// the guest.
#[test]
fn files_dragged_out_of_a_window_drop_on_another_program_s() {
    const TEST: &str = "native::linux::x11_dnd::tests::\
                        files_dragged_out_of_a_window_drop_on_another_program_s";
    const CHILD: &str = "RVG_X11_DRAG_OUT_CHILD";
    if std::env::var(CHILD).as_deref() == Ok(TEST) {
        let dir =
            std::path::PathBuf::from(std::env::var("REIMS_VGPU_WINDOW_DRAG_OUT_DIR").unwrap());
        let file = dir.join("a: b.txt");
        std::fs::write(&file, "text").unwrap();
        let (_window, guest, corner, size) = window();
        let (inside, edge) = (
            (corner.0 + size.0 / 2, corner.1 + size.1 / 2),
            (corner.0 + size.0 - 1, corner.1 + size.1 / 2),
        );
        let result = || std::fs::read_to_string(dir.join("result")).ok();
        // Drags to the window's edge until the host's drag starts, which presses Escape.
        let start = |other: &mut Other, generation: u32| {
            other.log.clear();
            guest.lock().keys.clear();
            // As a hand moves it, in more than one step: SDL loses a press where the pointer's one
            // step into the window ended. It takes none within 10 ms of the window's focus either.
            other.move_to((inside.0 - 40, inside.1));
            other.move_to(inside);
            std::thread::sleep(Duration::from_millis(50));
            other.button(true);
            let press = format!("the guest has press {generation}");
            other.until(&press, |_| guest.lock().buttons == 1);
            other.move_to(edge);
            std::thread::sleep(Duration::from_millis(100));
            ask(&dir, generation, &file);
            other.until("the guest has Escape", |_| guest.lock().keys == [ESCAPE]);
            assert_eq!(result(), None);
            guest.lock().at
        };
        // Neither the guest nor another program hears of the pointer in a drag.
        let end = |other: &mut Other, left: (u16, u16), said: &str| {
            other.until("the request is answered", |_| result().is_some());
            assert_eq!(result().as_deref(), Some(said));
            other.until("the guest's button is up", |_| guest.lock().buttons == 0);
            other.pump();
            assert!(!other.log.contains(&"motion") && !other.log.contains(&"release"));
            assert_eq!(guest.lock().at, left);
        };

        let mut other = Other::new(5);
        let left = start(&mut other, 1);
        other.move_to((100, 100));
        other.until("the target is told", |other| {
            other.log.contains(&"position")
        });
        // Its last place comes with the button up, and is answered late.
        other.slow = true;
        other.move_to((120, 100));
        other.button(false);
        other.until("the last place", |other| other.unanswered.is_some());
        assert_eq!(other.unanswered, Some(120 << 16 | 100));
        other.until("the guest's button is up", |_| guest.lock().buttons == 0);
        assert!(!other.log.contains(&"drop"));
        other.unanswered = None;
        other.answer();
        end(&mut other, left, "gen=1\ndropped\n");
        assert_eq!(other.log.first(), Some(&"enter"));
        assert_eq!(other.log.last(), Some(&"drop"));
        let list = format!("file://{}/a%3A%20b.txt\r\n", dir.display());
        assert_eq!(other.files, list);

        // Cancelled over the window, which holds the keyboard: the guest has one Escape, ours.
        other.slow = false;
        let left = start(&mut other, 2);
        other.move_to((100, 100));
        other.until("the target is told", |other| {
            other.log.contains(&"position")
        });
        other.move_to(inside);
        other.until("the target is left", |other| other.log.contains(&"leave"));
        other.escape(true);
        std::thread::sleep(Duration::from_millis(100));
        other.escape(false);
        end(&mut other, left, "gen=2\ncancelled\n");
        other.button(false);
        other.pump();
        assert_eq!(other.log.last(), Some(&"leave"));
        assert_eq!(guest.lock().keys, [ESCAPE]);

        // Let go over the window itself, which is a drop target: a launcher listens.
        let left = start(&mut other, 3);
        other.move_to(inside);
        std::thread::sleep(Duration::from_millis(100));
        other.button(false);
        end(&mut other, left, "gen=3\ncancelled\n");
        assert_eq!(other.log, [""; 0]);

        // A target of XDND 3 says nothing of how the drop went.
        let mut old = Other::new(3);
        let left = start(&mut old, 4);
        old.move_to((100, 100));
        old.until("the target is told", |old| old.log.contains(&"position"));
        old.button(false);
        end(&mut old, left, "gen=4\ndropped\n");
        // SAFETY: the C library's exit, which never returns.
        unsafe { exit(0) }
    }
    let Some(server) = Server::start() else {
        return;
    };
    let dir = Dir::new("out");
    let launcher = TcpListener::bind("127.0.0.1:0").unwrap();
    launcher.set_nonblocking(true).unwrap();
    let url = format!("http://{}/drag", launcher.local_addr().unwrap());
    sdl_child(
        TEST,
        CHILD,
        &[
            ("SDL_VIDEO_DRIVER", "x11"),
            ("DISPLAY", &server.display),
            ("REIMS_VGPU_WINDOW_DRAG_OUT_DIR", dir.0.to_str().unwrap()),
            ("REIMS_VGPU_WINDOW_HOST_DRAG_URL", &url),
        ],
    );
    assert!(
        launcher.accept().is_err(),
        "the VM's own drag is told as another's"
    );
}

/// Files another program drags over a window are told to the launcher as they enter, move, leave
/// and drop, and the program that they were taken; a drag of too many files, one the launcher
/// refuses, and one whose source gives no files are taken from none, and one let go before its
/// files came drops once they do.
#[test]
fn files_dragged_over_a_window_are_told_to_the_launcher() {
    const TEST: &str = "native::linux::x11_dnd::tests::\
                        files_dragged_over_a_window_are_told_to_the_launcher";
    const CHILD: &str = "RVG_X11_DRAG_IN_CHILD";
    if std::env::var(CHILD).as_deref() == Ok(TEST) {
        let (window, _guest, corner, size) = window();
        let inside = (corner.0 + size.0 / 2, corner.1 + size.1 / 2);
        let blank = (corner.0 / 2, 700);
        let mut other = Other::new(5);
        let (xlib, server) = (other.xlib, std::ptr::null());
        // Drags `files` along `path`, resting at each place: whether they were taken.
        let drag = |files: &[&str], path: &[(c_int, c_int)]| {
            other.move_to(blank);
            other.button(true);
            let files: Vec<_> = files.iter().map(std::path::PathBuf::from).collect();
            // SAFETY: the server the environment names.
            let mut drag = unsafe { Drag::start(xlib, server, &files) }.unwrap();
            for &at in path {
                other.move_to(at);
                for _ in 0..30 {
                    assert_eq!(drag.step(false, &[]), Going::Held);
                    std::thread::sleep(Duration::from_millis(10));
                }
            }
            other.button(false);
            for _ in 0..1000 {
                if let Going::Over(taken) = drag.step(false, &[]) {
                    return taken;
                }
                std::thread::sleep(Duration::from_millis(5));
            }
            panic!("the drag does not end");
        };
        assert!(drag(&["/a b", "/c"], &[inside]), "taken");
        assert!(!drag(&["/left"], &[inside, blank]), "left");
        let many: Vec<_> = (0..65).map(|at| format!("/{at}")).collect();
        let many: Vec<_> = many.iter().map(String::as_str).collect();
        assert!(!drag(&many, &[inside]), "too many");
        assert!(!drag(&["/refused"], &[inside]), "refused");

        // A source that lets go before it gives its files, by hand: then it gives them, or none.
        let target = on_ui({
            let id = window.id();
            move || {
                // SAFETY: the window is SDL's, on its thread.
                let of = |s: &mut shell::Shell| unsafe {
                    crate::native::linux::xlib::x11_window(s.sdl).unwrap().1
                };
                shell::with_shell(id, of).unwrap()
            }
        });
        let atoms = other.atoms;
        for gives in [true, false] {
            other.source = target;
            // SAFETY: this thread's connection and window.
            unsafe { (xlib.set_selection_owner)(other.display, atoms.selection, other.window, 0) };
            let place = (inside.0 as c_ulong) << 16 | inside.1 as c_ulong;
            other.tell(atoms.enter, [other.window, 5 << 24, atoms.uri_list, 0, 0]);
            other.tell(atoms.position, [other.window, 0, place, 7, atoms.copy]);
            other.tell(atoms.drop, [other.window, 0, 7, 0, 0]);
            let finished = loop {
                let mut event = XEvent::zeroed();
                // SAFETY: this thread's connection; each event is read as its type's own.
                let (kind, message) = unsafe {
                    (xlib.next_event)(other.display, &mut event);
                    let at = &raw const event;
                    (*at.cast::<c_int>(), *at.cast::<ClientMessage>())
                };
                match kind {
                    // A request for the selection: the asker, and the property it names.
                    30 => {
                        let words = (&raw const event).cast::<c_ulong>();
                        // SAFETY: Xlib's `XSelectionRequestEvent` is ten longs' room.
                        let words = unsafe { std::slice::from_raw_parts(words, 10) };
                        std::thread::sleep(Duration::from_millis(100));
                        // The answer has the same members but the owner.
                        let (list, mut answer) = (b"file:///late\r\n", [0; 9]);
                        answer[0] = 31;
                        answer[4..9].copy_from_slice(&words[5..10]);
                        // SAFETY: this thread's connection, and as many bytes as said.
                        unsafe {
                            if gives {
                                (xlib.change_property)(
                                    other.display,
                                    words[5],
                                    words[8],
                                    atoms.uri_list,
                                    8,
                                    PROP_MODE_REPLACE,
                                    list.as_ptr(),
                                    list.len() as c_int,
                                );
                            } else {
                                answer[7] = 0;
                            }
                            let mut event = XEvent::zeroed();
                            (&raw mut event).cast::<[c_ulong; 9]>().write(answer);
                            (xlib.send_event)(other.display, words[5], 0, 0, &mut event);
                        }
                    }
                    CLIENT_MESSAGE if message.message == atoms.finished => break message.word(1),
                    _ => {}
                }
            };
            assert_eq!(finished, c_ulong::from(gives));
        }
        // The launcher has the last of it.
        std::thread::sleep(Duration::from_millis(300));
        // SAFETY: the C library's exit, which never returns.
        unsafe { exit(0) }
    }
    let Some(server) = Server::start() else {
        return;
    };
    let launcher = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}/drag", launcher.local_addr().unwrap());
    let told = Arc::new(Mutex::new(Vec::new()));
    let tells = Arc::clone(&told);
    std::thread::Builder::new()
        .spawn(move || {
            for stream in launcher.incoming() {
                let (mut stream, mut text) = (stream.unwrap(), Vec::new());
                let mut bytes = [0; 4096];
                while !text.ends_with(b"]}") {
                    let read = stream.read(&mut bytes).unwrap();
                    assert_ne!(read, 0);
                    text.extend_from_slice(&bytes[..read]);
                }
                let text = String::from_utf8(text).unwrap();
                let body = text.split_once("\r\n\r\n").unwrap().1.to_owned();
                let status = if body.contains("/refused") { 403 } else { 200 };
                tells.lock().push(body);
                let answer = "{\"effect\":\"copy\"}";
                let _ = write!(
                    stream,
                    "HTTP/1.1 {status} -\r\nContent-Length: {}\r\n\r\n{answer}",
                    answer.len()
                );
            }
        })
        .unwrap();
    sdl_child(
        TEST,
        CHILD,
        &[
            ("SDL_VIDEO_DRIVER", "x11"),
            ("DISPLAY", &server.display),
            ("REIMS_VGPU_WINDOW_HOST_DRAG_URL", &url),
        ],
    );
    let told = told.lock();
    // Each event but the moves, as its phase and its files.
    let events: Vec<_> = told
        .iter()
        .map(|body| {
            let value = |key: &str| body.split_once(key).unwrap().1.to_owned();
            let phase = value("\"phase\":\"");
            let phase = phase.split_once('"').unwrap().0.to_owned();
            (phase, value("\"paths\":").trim_end_matches('}').to_owned())
        })
        .filter(|(phase, _)| phase != "over")
        .collect();
    let events: Vec<_> = events
        .iter()
        .map(|(phase, files)| (phase.as_str(), files.as_str()))
        .collect();
    assert_eq!(
        events,
        [
            ("enter", "[\"/a b\",\"/c\"]"),
            ("drop", "[]"),
            ("enter", "[\"/left\"]"),
            ("leave", "[]"),
            ("enter", "[\"/refused\"]"),
            ("enter", "[\"/late\"]"),
            ("drop", "[]"),
        ],
        "{told:?}"
    );
    let middle = |body: &str| {
        let half = |key: &str| {
            let after = body.split_once(key).unwrap().1;
            let number: f64 = after.split_once(',').unwrap().0.parse().unwrap();
            (0.49..0.51).contains(&number)
        };
        half("\"norm_x\":") && half("\"norm_y\":") && body.contains("\"in_image\":true")
    };
    assert!(middle(&told[0]), "{told:?}");
}
