use super::*;
use crate::testenv::{SocketDir, program};
use std::io::Write;
use std::sync::{Arc, Mutex};

#[test]
fn readiness_requires_one_bounded_line_with_a_listening_port() {
    assert_eq!(
        read_port(&b"{\"port\":24680}\r\n"[..]).unwrap().get(),
        24680
    );
    for input in [
        "{\"port\":0}\n",
        "{\"port\":65536}\n",
        "{}",
        "{\"port\":10}",
        "{\"port\":\"123\"}\n",
        "{\"port\":123,\"host\":\"elsewhere\"}\n",
        "hello\n",
    ] {
        assert!(read_port(input.as_bytes()).is_err(), "{input}");
    }
    assert!(read_port(format!("{}{{\"port\":123}}\n", " ".repeat(1024)).as_bytes()).is_err());
}

#[derive(Default)]
struct Monitor {
    model: bool,
    add_fails: bool,
    attached: bool,
    chardev: bool,
    auto_remove_chardev: bool,
    calls: Vec<Value>,
}

// QEMU answers each client until it disconnects. Drive the real QMP client through
// a model that records ownership of the character device and the USB device.
fn serve(sock: &Path, state: &Arc<Mutex<Monitor>>) {
    let listener = crate::os::UnixListener::bind(sock).unwrap();
    let state = state.clone();
    std::thread::spawn(move || {
        for mut conn in listener.incoming().map_while(Result::ok) {
            if conn.write_all(b"{\"QMP\":{}}\n").is_err() {
                break;
            }
            let reader = BufReader::new(conn.try_clone().unwrap());
            for line in reader.lines().map_while(Result::ok) {
                let msg: Value = serde_json::from_str(&line).unwrap();
                let mut s = state.lock().unwrap();
                s.calls.push(msg.clone());
                let args = &msg["arguments"];
                let reply = match msg["execute"].as_str().unwrap() {
                    "qmp_capabilities" => json!({"return":{}}),
                    "device-list-properties" if s.model && args["typename"] == "usb-redir" => {
                        json!({"return":[{"name":"chardev","type":"str"}]})
                    }
                    "qom-list" if args["path"] == "/machine/peripheral/xhci" => {
                        json!({"return":[{"name":"xhci.0","type":"child<usb-bus>"}]})
                    }
                    "qom-list" if args["path"] == "/machine/peripheral" => {
                        if s.attached {
                            json!({"return":[{"name":"reims-ipad","type":"child<usb-redir>"}]})
                        } else {
                            json!({"return":[]})
                        }
                    }
                    "query-chardev" if s.chardev => json!({"return":[{"label":"reims-ipad-char",
                        "filename":"tcp:127.0.0.1:24680","frontend-open":s.attached}]}),
                    "query-chardev" => json!({"return":[]}),
                    "qom-get"
                        if s.attached
                            && args["path"] == "/machine/peripheral/reims-ipad"
                            && args["property"] == "attached" =>
                    {
                        json!({"return":true})
                    }
                    "chardev-add" if !s.chardev => {
                        s.chardev = true;
                        json!({"return":{}})
                    }
                    "device_add" if s.chardev && !s.add_fails => {
                        s.attached = true;
                        json!({"return":{}})
                    }
                    "device_del" if s.attached => {
                        s.attached = false;
                        if s.auto_remove_chardev {
                            s.chardev = false;
                        }
                        json!({"return":{}})
                    }
                    "chardev-remove" if !s.attached && s.chardev => {
                        s.chardev = false;
                        json!({"return":{}})
                    }
                    _ => json!({"error":{"class":"GenericError","desc":"unavailable"}}),
                };
                writeln!(conn, "{reply}").unwrap();
            }
        }
    });
}

fn exercise(tag: &str, monitor: Monitor, helper_exit: u8) -> (Result<()>, Vec<Value>, String) {
    let dir = SocketDir::new(tag);
    let sock = dir.0.join("q");
    let state = Arc::new(Mutex::new(monitor));
    serve(&sock, &state);
    let helper = program(
        &dir.0.join("helper"),
        &format!(
            "#!/bin/sh\necho started > markers\necho '{{\"port\":24680}}'\ncat >/dev/null\necho restored >> markers\nexit {helper_exit}\n"
        ),
    );
    let mut cmd = Command::new(helper);
    cmd.current_dir(&dir.0);
    let guest = Guest {
        socket: &sock,
        running: &|| true,
    };
    // Ctrl+C after device_add; the forwarder only sees EOF at teardown.
    let limit = Instant::now() + Duration::from_secs(2);
    let stopped = || {
        let state = state.lock().unwrap();
        state.calls.iter().any(|m| m["execute"] == "qom-get") || Instant::now() >= limit
    };
    let result = session(&guest, &dir.0, 4321, &mut cmd, &stopped);
    let state = state.lock().unwrap();
    assert!(
        !state.attached && !state.chardev,
        "left QEMU resources in {tag}"
    );
    let marks = std::fs::read_to_string(dir.0.join("markers")).unwrap_or_default();
    (result, state.calls.clone(), marks)
}

#[test]
fn missing_qemu_model_never_starts_the_driver_helper() {
    let (result, _, marks) = exercise("pad-model", Monitor::default(), 0);
    assert!(format!("{:#}", result.unwrap_err()).contains("reims-ctl update"));
    assert!(marks.is_empty());
}

#[test]
fn session_uses_a_loopback_client_and_returns_both_resources_on_interrupt() {
    let (result, calls, marks) = exercise(
        "pad-stop",
        Monitor {
            model: true,
            ..Default::default()
        },
        0,
    );
    result.unwrap();
    assert_eq!(marks.lines().collect::<Vec<_>>(), ["started", "restored"]);
    assert!(
        calls.iter().any(|c| c["execute"] == "qom-get"
            && c["arguments"]
                == json!({
                    "path":"/machine/peripheral/reims-ipad", "property":"attached"
                })),
        "the iPad was reported before the guest USB bus attached it"
    );
    let edits: Vec<_> = calls
        .iter()
        .filter(|cmd| {
            matches!(
                cmd["execute"].as_str(),
                Some("device_add" | "device_del" | "chardev-add" | "chardev-remove")
            )
        })
        .collect();
    assert_eq!(
        edits,
        [
            &json!({"execute":"chardev-add","arguments":{"id":"reims-ipad-char","backend":{
            "type":"socket","data":{"server":false,"addr":{"type":"inet","data":{
            "host":"127.0.0.1","port":"24680"}}}}}}),
            &json!({"execute":"device_add","arguments":{"driver":"usb-redir","id":"reims-ipad",
            "chardev":"reims-ipad-char","bus":"xhci.0"}}),
            &json!({"execute":"device_del","arguments":{"id":"reims-ipad"}}),
            &json!({"execute":"chardev-remove","arguments":{"id":"reims-ipad-char"}}),
        ]
    );
}

#[test]
fn a_failed_device_add_releases_the_socket_and_reports_a_failed_driver_restore() {
    let (result, calls, marks) = exercise(
        "pad-add",
        Monitor {
            model: true,
            add_fails: true,
            ..Default::default()
        },
        7,
    );
    let error = format!("{:#}", result.unwrap_err());
    assert!(
        error.contains("device_add") && error.contains("7"),
        "{error}"
    );
    assert!(calls.iter().any(|c| c["execute"] == "chardev-remove"));
    assert_eq!(marks.lines().collect::<Vec<_>>(), ["started", "restored"]);
}

#[test]
fn an_interrupted_owner_can_be_recovered_after_its_lock_is_released() {
    let dir = SocketDir::new("pad-recover");
    let sock = dir.0.join("q");
    let state = Arc::new(Mutex::new(Monitor {
        auto_remove_chardev: true,
        ..Default::default()
    }));
    serve(&sock, &state);
    let guest = Guest {
        socket: &sock,
        running: &|| true,
    };
    let mut slot = Slot::claim(&guest, &dir.0, 4321).unwrap();
    assert!(Slot::claim(&guest, &dir.0, 4321).is_err());
    guest
        .attach(NonZeroU16::new(123).unwrap(), &mut slot)
        .unwrap();
    drop(slot); // The OS releases the lock even if the process never calls release.
    let _next = Slot::claim(&guest, &dir.0, 4321).unwrap();
    let state = state.lock().unwrap();
    assert!(!state.chardev && !state.attached);
    assert!(state.calls.iter().any(|c| c["execute"] == "device_del"));
    assert!(
        !state.calls.iter().any(|c| c["execute"] == "chardev-remove"),
        "QEMU removed the chardev when it removed the device"
    );
}

#[test]
fn a_socket_taken_during_driver_setup_is_left_with_its_owner() {
    let dir = SocketDir::new("pad-owned");
    let sock = dir.0.join("q");
    let state = Arc::new(Mutex::new(Monitor::default()));
    serve(&sock, &state);
    let guest = Guest {
        socket: &sock,
        running: &|| true,
    };
    let mut slot = Slot::claim(&guest, &dir.0, 4321).unwrap();
    state.lock().unwrap().chardev = true;
    assert!(
        guest
            .attach(NonZeroU16::new(123).unwrap(), &mut slot)
            .is_err()
    );
    slot.release(&guest).unwrap();
    assert!(state.lock().unwrap().chardev);
}

#[test]
fn cleanup_after_a_vm_restart_does_not_touch_its_new_qemu() {
    let dir = SocketDir::new("pad-restart");
    let sock = dir.0.join("q");
    let state = Arc::new(Mutex::new(Monitor::default()));
    serve(&sock, &state);
    let original = AtomicBool::new(true);
    let guest = Guest {
        socket: &sock,
        running: &|| original.load(Ordering::Relaxed),
    };
    let mut slot = Slot::claim(&guest, &dir.0, 4321).unwrap();
    guest
        .attach(NonZeroU16::new(123).unwrap(), &mut slot)
        .unwrap();
    original.store(false, Ordering::Relaxed);
    let requests = state.lock().unwrap().calls.len();
    slot.release(&guest).unwrap();
    assert_eq!(state.lock().unwrap().calls.len(), requests);
}
