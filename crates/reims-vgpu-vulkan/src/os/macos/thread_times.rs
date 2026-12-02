//! The process's threads for the pacing line (`crate::pacing`), read at a host's ask with the
//! Mach thread info calls: `task_threads` on the process's task lists them; for each,
//! `thread_info`'s `THREAD_EXTENDED_INFO` gives its user and system time (`pth_user_time`,
//! `pth_system_time`, in nanoseconds) and its pthread name (`pth_name`, up to 63 bytes, as
//! `pthread_setname_np` set it), and `THREAD_IDENTIFIER_INFO` its thread ID, unique in the
//! system. Each thread's port and the list are given back.

use mach2::kern_return::KERN_SUCCESS;
use mach2::mach_port::mach_port_deallocate;
use mach2::message::mach_msg_type_number_t;
use mach2::task::task_threads;
use mach2::traps::mach_task_self;
use mach2::vm::mach_vm_deallocate;

use crate::core::num::ToU64 as _;
use crate::pacing::ThreadTime;

/// Each live thread of the process: its ID, name and CPU time (the module doc). A thread whose
/// info the kernel does not give (it ended as it was read) is left out.
pub(crate) fn thread_times() -> Vec<ThreadTime> {
    // SAFETY: the task's own port, valid for the process's life.
    let task = unsafe { mach_task_self() };
    let mut list: mach2::mach_types::thread_act_array_t = std::ptr::null_mut();
    let mut count: mach_msg_type_number_t = 0;
    // SAFETY: live out-parameters; on success the kernel hands over the list and a send right
    // to each thread, given back below.
    if unsafe { task_threads(task, &mut list, &mut count) } != KERN_SUCCESS || list.is_null() {
        return Vec::new();
    }
    let len = usize::try_from(count).unwrap_or(0);
    // SAFETY: the kernel wrote `count` ports at `list`.
    let ports = unsafe { std::slice::from_raw_parts(list, len) };
    let mut threads = Vec::with_capacity(len);
    for &port in ports {
        if let Some(thread) = read(port) {
            threads.push(thread);
        }
        // SAFETY: the send right task_threads handed over for this thread.
        unsafe { mach_port_deallocate(task, port) };
    }
    let bytes = len.saturating_mul(size_of::<mach2::mach_types::thread_act_t>());
    // SAFETY: the list task_threads allocated in the task, given back once.
    unsafe {
        mach_vm_deallocate(task, list.addr().to_u64(), bytes.to_u64());
    }
    threads
}

/// Thread `port`'s ID, name and CPU time.
fn read(port: libc::thread_inspect_t) -> Option<ThreadTime> {
    // SAFETY: plain data, every bit pattern valid.
    let mut info: libc::thread_extended_info = unsafe { std::mem::zeroed() };
    let mut n = libc::THREAD_EXTENDED_INFO_COUNT;
    // SAFETY: `info` holds THREAD_EXTENDED_INFO_COUNT words, as `n` says.
    let read = unsafe {
        libc::thread_info(
            port,
            libc::THREAD_EXTENDED_INFO.cast_unsigned(),
            (&raw mut info).cast(),
            &mut n,
        )
    };
    if read != KERN_SUCCESS {
        return None;
    }
    // SAFETY: plain data, every bit pattern valid.
    let mut ident: libc::thread_identifier_info = unsafe { std::mem::zeroed() };
    let mut n = libc::THREAD_IDENTIFIER_INFO_COUNT;
    // SAFETY: `ident` holds THREAD_IDENTIFIER_INFO_COUNT words, as `n` says.
    let read = unsafe {
        libc::thread_info(
            port,
            libc::THREAD_IDENTIFIER_INFO.cast_unsigned(),
            (&raw mut ident).cast(),
            &mut n,
        )
    };
    if read != KERN_SUCCESS {
        return None;
    }
    let name: Vec<u8> = (info.pth_name.iter())
        .take_while(|&&c| c != 0)
        .map(|&c| c.cast_unsigned())
        .collect();
    Some(ThreadTime {
        id: ident.thread_id,
        name: String::from_utf8_lossy(&name).into_owned(),
        cpu_ns: info.pth_user_time.saturating_add(info.pth_system_time),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The process's own threads are read: a named one by its name, its CPU time counted.
    #[test]
    fn the_process_s_threads_are_read() {
        let (tx, rx) = std::sync::mpsc::channel();
        let (done_tx, done_rx) = std::sync::mpsc::channel::<()>();
        let thread = std::thread::Builder::new()
            .name("reims-vgpu.graphics-lane-0x40000001".to_owned())
            .spawn(move || {
                let mut spin = 0u64;
                for i in 0..5_000_000u64 {
                    spin = std::hint::black_box(spin.wrapping_add(i));
                }
                tx.send(()).unwrap();
                done_rx.recv().unwrap();
            })
            .unwrap();
        rx.recv().unwrap();
        let threads = thread_times();
        let lane = threads
            .iter()
            .find(|t| t.name == "reims-vgpu.graphics-lane-0x40000001")
            .unwrap();
        assert!(lane.cpu_ns > 0, "{threads:?}");
        assert!(lane.id != 0);
        done_tx.send(()).unwrap();
        thread.join().unwrap();
    }
}
