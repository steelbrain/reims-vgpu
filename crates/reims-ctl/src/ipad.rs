//! A foreground USB redirection session for one wired iPad on Windows.
//!
//! The helper holds the Windows device while its stdin is open. QEMU connects to
//! its loopback port. Each group of QMP commands releases the monitor immediately,
//! so the VM can still be inspected or stopped during a session.

use crate::host::{Arch, Host, Os, Profile};
use crate::qmp::Qmp;
use crate::{paths, runtime, usb, vm::Registry};
use anyhow::{Context, Result, bail, ensure};
use serde::Deserialize;
use serde_json::{Value, json};
use std::fs::{File, OpenOptions};
use std::io::{BufRead, BufReader, Read, Seek, Write};
use std::num::NonZeroU16;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, RecvTimeoutError};
use std::time::{Duration, Instant};

const DEVICE: &str = "reims-ipad";
const CHARDEV: &str = "reims-ipad-char";
const POLL: Duration = Duration::from_millis(100);
const READY_TIMEOUT: Duration = Duration::from_secs(180);
const RESTORE_TIMEOUT: Duration = Duration::from_secs(120);

pub fn run(
    host: Host,
    name: &str,
    driver_dir: Option<PathBuf>,
    python: Option<PathBuf>,
) -> Result<()> {
    ensure!(
        host.os == Os::Windows && host.arch == Arch::X86_64,
        "wired iPad sessions require an x86-64 Windows host"
    );
    let vm = Registry::load()?.open(name)?;
    ensure!(
        vm.config.profile == Profile::Q35X86_64,
        "wired iPad sessions require an x86-64 q35 VM"
    );
    let pid =
        runtime::pid(&vm).with_context(|| format!("start {name} before connecting the iPad"))?;
    #[cfg(windows)]
    ensure!(
        !crate::os::elevated().context("check whether this console is elevated")?,
        "run this command in an ordinary PowerShell window. Windows prompts separately for the driver change"
    );
    let driver_dir = driver_dir
        .or_else(|| std::env::var_os("REIMS_CTL_IPAD_DRIVER_DIR").map(PathBuf::from))
        .context("give --driver-dir the libusb-win32 1.4.0.2 bin/amd64 folder")?;
    let driver_dir = std::path::absolute(driver_dir)?;
    for file in ["libusb0.sys", "libusb0.dll"] {
        let path = driver_dir.join(file);
        ensure!(path.is_file(), "missing driver file {}", path.display());
    }
    let helper = std::path::absolute(paths::data_dir().join("scripts/windows-ipad/forward.py"))?;
    ensure!(
        helper.is_file(),
        "{} is missing. Run reims-ctl update to install the helper",
        helper.display()
    );
    let python = python
        .or_else(|| std::env::var_os("REIMS_CTL_IPAD_PYTHON").map(PathBuf::from))
        .unwrap_or_else(|| "python".into());
    let mut cmd = Command::new(python);
    cmd.arg(helper)
        .arg("--driver-dir")
        .arg(driver_dir)
        .arg("--qemu-pid")
        .arg(pid.to_string());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        use windows_sys::Win32::System::Threading::CREATE_NEW_PROCESS_GROUP;
        // Ctrl+C goes to reims-ctl. It closes the helper's stdin and waits for restoration.
        cmd.creation_flags(CREATE_NEW_PROCESS_GROUP);
    }
    static STOP: AtomicBool = AtomicBool::new(false);
    crate::os::set_at_interrupt(&STOP);
    let socket = vm.qmp_socket();
    let guest = Guest {
        socket: &socket,
        running: &|| runtime::pid(&vm) == Some(pid),
    };
    session(&guest, &vm.dir, pid, &mut cmd, &|| {
        STOP.load(Ordering::Relaxed)
    })
}

struct Guest<'a> {
    socket: &'a Path,
    // Compare the original PID on every connection, including cleanup after a quick restart.
    running: &'a dyn Fn() -> bool,
}

impl Guest<'_> {
    fn connect(&self) -> Result<Qmp> {
        ensure!((self.running)(), "the VM stopped");
        let q = Qmp::connect(self.socket, Duration::from_secs(5))?;
        ensure!((self.running)(), "the VM restarted");
        Ok(q)
    }

    fn preflight(&self) -> Result<()> {
        let mut q = self.connect()?;
        let model = q
            .execute(
                "device-list-properties",
                Some(json!({"typename":"usb-redir"})),
            )
            .context("the running QEMU needs usb-redir. Run reims-ctl update and restart the VM")?;
        ensure!(
            named(&model, "name", "chardev")?.is_some(),
            "the running QEMU lacks usb-redir's chardev. Run reims-ctl update and restart the VM"
        );
        let buses = q
            .execute("qom-list", Some(json!({"path":"/machine/peripheral/xhci"})))
            .context("the running VM needs its q35 xHCI controller")?;
        let bus = usb::bus(Profile::Q35X86_64);
        ensure!(
            named(&buses, "name", bus)?.is_some_and(|p| p["type"] == "child<usb-bus>"),
            "the running VM has no {bus} USB bus"
        );
        Ok(())
    }

    fn attach(&self, port: NonZeroU16, slot: &mut Slot) -> Result<()> {
        let mut q = self.connect()?;
        // The helper may have spent a while waiting for UAC. Check again, on the
        // same QMP connection as both additions, before recording our ownership.
        ensure_free(&mut q)?;
        slot.record()?;
        q.execute(
            "chardev-add",
            Some(json!({
                "id": CHARDEV,
                "backend": {
                    "type": "socket",
                    "data": {
                        "server": false,
                        "addr": {
                            "type": "inet",
                            "data": { "host": "127.0.0.1", "port": port.to_string() }
                        }
                    }
                }
            })),
        )?;
        q.execute(
            "device_add",
            Some(json!({
                "driver":"usb-redir", "chardev":CHARDEV, "id":DEVICE,
                "bus":usb::bus(Profile::Q35X86_64)
            })),
        )?;
        Ok(())
    }

    fn remove(&self) -> Result<()> {
        if !(self.running)() {
            return Ok(());
        }
        let mut q = self.connect()?;
        if has_device(&mut q)? {
            q.execute("device_del", Some(json!({"id":DEVICE})))?;
            // device_del acknowledges the request before QEMU removes the frontend. Its
            // chardev cannot be removed while still in use.
            let deadline = Instant::now() + Duration::from_secs(10);
            while has_device(&mut q)? {
                ensure!(
                    Instant::now() < deadline,
                    "QEMU did not release the iPad device"
                );
                std::thread::sleep(POLL);
            }
        }
        if has_chardev(&mut q)? {
            q.execute("chardev-remove", Some(json!({"id":CHARDEV})))?;
        }
        Ok(())
    }
}

fn named<'a>(list: &'a Value, field: &str, name: &str) -> Result<Option<&'a Value>> {
    Ok(list
        .as_array()
        .context("QEMU returned an invalid list")?
        .iter()
        .find(|p| p[field] == name))
}

fn has_device(q: &mut Qmp) -> Result<bool> {
    let devices = q.execute("qom-list", Some(json!({"path":"/machine/peripheral"})))?;
    let Some(device) = named(&devices, "name", DEVICE)? else {
        return Ok(false);
    };
    ensure!(
        device["type"] == "child<usb-redir>",
        "QEMU has another device named {DEVICE}"
    );
    Ok(true)
}

fn has_chardev(q: &mut Qmp) -> Result<bool> {
    Ok(named(&q.execute("query-chardev", None)?, "label", CHARDEV)?.is_some())
}

fn ensure_free(q: &mut Qmp) -> Result<()> {
    ensure!(
        !has_device(q)? && !has_chardev(q)?,
        "QEMU's iPad session IDs are already in use"
    );
    Ok(())
}

/// The OS releases the lock at process exit. A PID in the locked file identifies
/// QMP objects an interrupted command may have added before it could take them back.
struct Slot {
    file: File,
    pid: i32,
    owned: bool,
}

impl Slot {
    fn claim(guest: &Guest<'_>, dir: &Path, pid: i32) -> Result<Self> {
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(dir.join("ipad-session.lock"))
            .context("open the VM's iPad session lock")?;
        file.try_lock()
            .context("another iPad session owns this VM, or its lock is unavailable")?;
        let mut previous = String::new();
        (&file).take(32).read_to_string(&mut previous)?;
        if previous.trim().parse() == Ok(pid) {
            guest
                .remove()
                .context("release the previous iPad session")?;
        }
        ensure_free(&mut guest.connect()?)?;
        file.set_len(0)?;
        Ok(Slot {
            file,
            pid,
            owned: false,
        })
    }

    fn record(&mut self) -> Result<()> {
        self.file.rewind()?;
        writeln!(self.file, "{}", self.pid)?;
        self.file.sync_data()?;
        self.owned = true;
        Ok(())
    }

    fn release(&self, guest: &Guest<'_>) -> Result<()> {
        if self.owned {
            if let Err(e) = guest.remove()
                && (guest.running)()
            {
                return Err(e.context("release the iPad from QEMU"));
            }
            self.file
                .set_len(0)
                .context("clear the VM's iPad session record")?;
        }
        Ok(())
    }
}

fn read_port(stdout: impl Read) -> Result<NonZeroU16> {
    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Ready {
        port: NonZeroU16,
    }

    let mut line = Vec::new();
    BufReader::new(stdout.take(257)).read_until(b'\n', &mut line)?;
    ensure!(
        line.len() <= 256 && line.ends_with(b"\n"),
        "the iPad helper did not send a complete port announcement"
    );
    Ok(serde_json::from_slice::<Ready>(&line)
        .context("invalid port announcement from the iPad helper")?
        .port)
}

fn forward(
    guest: &Guest<'_>,
    slot: &mut Slot,
    child: &mut Child,
    stopped: &dyn Fn() -> bool,
) -> Result<()> {
    let stdout = child.stdout.take().context("missing helper stdout")?;
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let _ = tx.send(read_port(stdout));
    });
    let deadline = Instant::now() + READY_TIMEOUT;
    let port = loop {
        if stopped() || !(guest.running)() {
            return Ok(());
        }
        match rx.recv_timeout(POLL) {
            Ok(port) => break port?,
            Err(RecvTimeoutError::Disconnected) => bail!("lost the iPad helper's output"),
            Err(RecvTimeoutError::Timeout) => {
                ensure!(
                    child.try_wait()?.is_none(),
                    "the iPad helper exited before reporting a port"
                );
                ensure!(
                    Instant::now() < deadline,
                    "timed out waiting for the iPad helper"
                );
            }
        }
    };
    if stopped() || !(guest.running)() {
        return Ok(());
    }
    guest.attach(port, slot)?;
    // usb-redir realizes before it negotiates with the helper. Until the
    // 'attached' property is true the physical device is absent from the USB bus.
    let mut next_check = Instant::now();
    let deadline = next_check + Duration::from_secs(45);
    let mut connected = false;
    while !stopped() {
        if child.try_wait()?.is_some() {
            ensure!(
                connected,
                "the iPad helper ended before the guest USB bus attached the iPad"
            );
            break;
        }
        if Instant::now() >= next_check {
            if !(guest.running)() {
                break;
            }
            let mut q = guest.connect()?;
            if !has_device(&mut q)? {
                break;
            }
            let attached = q
                .execute(
                    "qom-get",
                    Some(json!({
                        "path":format!("/machine/peripheral/{DEVICE}"), "property":"attached"
                    })),
                )?
                .as_bool()
                .context("invalid USB attachment state from QEMU")?;
            if attached && !connected {
                eprintln!("The iPad is connected to the VM. Press Ctrl+C to return it to Windows.");
                connected = true;
            } else if !attached {
                if connected {
                    break;
                }
                ensure!(
                    Instant::now() < deadline,
                    "the guest USB bus did not attach the iPad in 45 seconds"
                );
            }
            next_check = Instant::now() + Duration::from_secs(1);
        }
        std::thread::sleep(POLL);
    }
    Ok(())
}

fn restore(child: &mut Child) -> Result<()> {
    drop(child.stdin.take());
    let deadline = Instant::now() + RESTORE_TIMEOUT;
    loop {
        if let Some(status) = child.try_wait()? {
            ensure!(
                status.success(),
                "the iPad helper exited with {status}. If Windows does not regain the iPad, reconnect it and run driver-session.ps1 -Recover"
            );
            return Ok(());
        }
        ensure!(
            Instant::now() < deadline,
            "timed out waiting for Windows driver restoration. The helper is still running"
        );
        std::thread::sleep(POLL);
    }
}

fn session(
    guest: &Guest<'_>,
    dir: &Path,
    pid: i32,
    cmd: &mut Command,
    stopped: &dyn Fn() -> bool,
) -> Result<()> {
    guest.preflight()?;
    let mut slot = Slot::claim(guest, dir, pid)?;
    eprintln!("Preparing the iPad. Windows will ask for approval to change its driver.");
    let mut child = cmd
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit())
        .spawn()
        .context("start the iPad helper with Windows Python (use --python to select it)")?;
    let result = forward(guest, &mut slot, &mut child, stopped);
    let remove = slot.release(guest);
    eprintln!("Waiting for the iPad helper to finish restoring Windows access.");
    let restored = restore(&mut child);
    // Report restoration even when an earlier step failed.
    let errors: Vec<_> = [result, remove, restored]
        .into_iter()
        .filter_map(|result| result.err().map(|e| format!("{e:#}")))
        .collect();
    if !errors.is_empty() {
        bail!("{}", errors.join(". "));
    }
    Ok(())
}

#[cfg(test)]
mod tests;
