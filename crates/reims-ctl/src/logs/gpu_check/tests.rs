//! gpu-check.txt over what the library and QEMU write, and over QEMUs that hang, crash, are too
//! old or are not there.

use super::*;

/// What the library writes where all is right, to its last line.
const RIGHT: &str = "reims-vgpu: build a1 on metal2vulkan b2\n\
    GPU: Radeon 780M (1002:1900), driver radv Mesa 26.2.6\n\
    compute-atomics: right (3 ms)\n\
    draw-reads-its-target: not run: the pipeline was refused (1 ms)\n\
    video-h264: right (40 ms)\n\
    every check is done, after 912 ms\n";

/// A run that exited by itself, having written `out` and `log`.
fn ran(out: &str, log: &str) -> Limited {
    Limited {
        stdout: out.into(),
        stderr: log.into(),
        end: End::Exited(Default::default()),
    }
}

#[test]
fn the_first_line_names_the_first_wrong_check() {
    let right = conclusion(&ran(RIGHT, ""));
    assert_eq!(
        right,
        "This GPU and its driver are right in every check that ran."
    );
    let wrong = "wrong: next: 32 of 1024 words, first at 1: expected 0x00000002, got 0x00000000";
    let one = RIGHT.replace(
        "compute-atomics: right",
        &format!("compute-atomics: {wrong}"),
    );
    let both = one.replace(
        "video-h264: right",
        "video-h264: wrong: failed: it did not land",
    );
    for out in [&one, &both] {
        let said = conclusion(&ran(out, ""));
        assert_eq!(
            said,
            format!("The first wrong check: compute-atomics is {wrong} (3 ms).")
        );
    }
    // A fault of the driver's that reims-vgpu's own shaders do not meet.
    let driver = format!("driver-reload: {wrong} (2 ms)\n{RIGHT}");
    assert_eq!(
        conclusion(&ran(&driver, "")),
        format!(
            "Every check of reims-vgpu's own work is right. The driver has a fault that \
             reims-vgpu keeps clear of: driver-reload is {wrong} (2 ms)."
        )
    );
    let none = RIGHT.replace(": right", ": not run: no such format");
    assert_eq!(
        conclusion(&ran(&none, "")),
        "No check could run on this GPU."
    );
}

/// A driver with none of its shaders cached can take the checks' whole time: the first line then
/// names those that did not start, and does not say only that all that ran is right.
#[test]
fn the_first_line_names_the_checks_that_there_was_no_time_for() {
    let late = |name: &str| format!("{name}: not run: the checks before it took 60 s (0 ms)\n");
    let done = "every check is done";
    let out = RIGHT.replace(
        done,
        &format!("{}{}{done}", late("video-hevc"), late("video-hevc-10-bit")),
    );
    let names = "Not run, because the checks before them took too long: video-hevc, \
         video-hevc-10-bit.";
    assert_eq!(
        conclusion(&ran(&out, "")),
        format!("This GPU and its driver are right in every check that ran. {names}")
    );
    let wrong = out.replace("compute-atomics: right", "compute-atomics: wrong: failed");
    assert_eq!(
        conclusion(&ran(&wrong, "")),
        format!("The first wrong check: compute-atomics is wrong: failed (3 ms). {names}")
    );
}

/// The library's own limit ends a slow run well before the report's kills it, so that the file
/// names what did not run; and [`LATE`] is what the library writes then.
#[test]
fn the_library_s_limit_comes_well_before_the_report_s() {
    let library = include_str!("../../../../reims-vgpu/src/graphics/gpu_check.rs");
    let longest = library
        .split_once("const LONGEST: Duration = Duration::from_secs(")
        .and_then(|(_, rest)| rest.split_once(')'))
        .expect("the library's limit");
    let longest = Duration::from_secs(longest.0.parse().unwrap());
    assert!(LIMIT >= longest + Duration::from_secs(30), "{longest:?}");
    let words = LATE.strip_prefix("not run: ").unwrap();
    assert!(library.contains(&format!("format!(\"{words}{{}} s\"")));
}

#[test]
fn a_run_that_ended_early_names_the_check_it_ended_in() {
    let lost = "GPU: a GPU\n\
        compute-atomics: wrong: failed: the GPU's work failed: lost (9 ms)\n\
        GPU lost in: compute-atomics, so no later check ran\n";
    let said = conclusion(&ran(lost, ""));
    assert!(
        said.starts_with("The first wrong check: compute-atomics is wrong: failed"),
        "{said}"
    );
    assert!(
        said.ends_with("The GPU was lost in the check compute-atomics, so no later check ran."),
        "{said}"
    );
    let no_gpu = "reims-vgpu: build a1 on metal2vulkan b2\nno check ran: not run: no GPU\n";
    assert_eq!(
        conclusion(&ran(no_gpu, "")),
        "Not checked: reims-vgpu has no GPU it can use here."
    );
}

#[test]
fn a_qemu_without_the_check_is_said_to_be_older() {
    // QEMU 11.2's words for an object it has never heard of, and for one its build left out.
    for log in [
        "qemu-system-x86_64: -object reims-gpu-check,id=check: Parameter 'qom-type' does not \
         accept value 'reims-gpu-check'\n",
        "qemu-system-x86_64: -object reims-gpu-check,id=check: invalid object type: \
         reims-gpu-check\n",
    ] {
        let said = conclusion(&ran("", log));
        assert!(said.contains("older than this check"), "{said}");
    }
}

#[test]
fn the_video_lines_say_which_decoder_the_vm_takes_and_why_not_another() {
    let log = "2026-12-25T10:00:00.000001Z reims-vgpu: hardware video: no NVDEC: no libcuda.so.1\n\
        2026-12-25T10:00:00.000002Z reims-vgpu: hardware video: VA-API at /dev/dri/renderD128: H.264\n\
        2026-12-25T10:00:00.000003Z reims-vgpu: hardware video: VA-API: a session started, of H.264\n\
        2026-12-25T10:00:00.000004Z reims-vgpu: a line of something else\n\
        2026-12-25T10:00:00.000005Z reims-vgpu: repeated: 5 more of video_host.rs:2621 [landed] \
        (reims_vgpu::graphics::video_host: hardware video: VA-API: a picture landed); 7 more\n";
    assert_eq!(
        video(log),
        "\nThe host's video decoders and encoders, in the order they were tried:\n\
         no NVDEC: no libcuda.so.1\n\
         VA-API at /dev/dri/renderD128: H.264\n"
    );
    assert_eq!(video("nothing of video\n"), "");
}

#[test]
fn each_kept_log_says_when_its_start_ran_on_which_gpu() {
    let env = crate::testenv::Env::new("gpu-check-earlier");
    let line = |at: &str, driver: &str| {
        format!(
            "QEMU's command\n{at} reims-vgpu: the rt platform's device: RTX 5080 (10de:2c19), \
             driver {driver}, registry ID 0x1; instance extensions []\n"
        )
    };
    let write = |name: &str, text: &str| std::fs::write(env.root.join(name), text).unwrap();
    write(
        "qemu.log",
        &line("2026-12-25T10:00:00.000001Z", "NVIDIA 615.71.09"),
    );
    write("qemu.1.log", "a start that ended before its GPU\n");
    write(
        "qemu.3.log",
        "2026-12-19T10:00:00.000001Z reims-vgpu: the library's GPU is Vulkan device 0, RTX 5080: \
         the first discrete one\n",
    );
    write(
        "qemu.2.log",
        &line("2026-12-20T10:00:00.000001Z", "NVIDIA 610.43.02"),
    );
    assert_eq!(
        earlier(&env.root),
        "\nThe GPU of each start in the VM's logs, the last first:\n\
         logs/qemu.log: 2026-12-25T10:00:00.000001Z RTX 5080 (10de:2c19), driver NVIDIA \
         615.71.09, registry ID 0x1\n\
         logs/qemu.1.log: names no GPU\n\
         logs/qemu.2.log: 2026-12-20T10:00:00.000001Z RTX 5080 (10de:2c19), driver NVIDIA \
         610.43.02, registry ID 0x1\n\
         logs/qemu.3.log: 2026-12-19T10:00:00.000001Z Vulkan device 0, RTX 5080: the first \
         discrete one\n"
    );
    assert_eq!(earlier(&env.root.join("none")), "");
}

/// A QEMU that runs `script` in `sh`.
#[cfg(unix)]
fn fake(env: &crate::testenv::Env, script: &str) -> Command {
    let at = env.root.join("qemu");
    crate::testenv::program(&at, &format!("#!/bin/sh\n{script}\n"));
    Command::new(at)
}

/// A QEMU that hangs, crashes, or is not there: the file says so, names the check it stood in, and
/// has every line written until then.
#[cfg(unix)]
#[test]
fn a_qemu_that_hangs_crashes_or_is_missing_costs_the_report_nothing_else() {
    let env = crate::testenv::Env::new("gpu-check-fakes");
    let begun = "echo 'compute-atomics: right (3 ms)'; printf 'texture-bc7: '";
    // Its output stays open past its kill, in a process of its own, as that of a QEMU that stands
    // in the GPU's driver, which no kill ends: the report waits for neither.
    let mut hangs = fake(&env, &format!("{begun}; sleep 15 & wait"));
    let began = std::time::Instant::now();
    let hung = text(&run_limited(&mut hangs, Duration::from_secs(1)), "");
    assert!(
        began.elapsed() < Duration::from_secs(10),
        "{:?}",
        began.elapsed()
    );
    assert!(
        hung.starts_with(
            "The check texture-bc7 did not end: QEMU timed out after 1 s and was stopped.\n"
        ),
        "{hung}"
    );
    assert!(hung.contains("\ncompute-atomics: right (3 ms)\n"), "{hung}");

    let mut crashes = fake(&env, &format!("{begun}; kill -KILL $$"));
    let crashed = text(&run_limited(&mut crashes, LIMIT), "");
    assert!(
        crashed.starts_with("The check texture-bc7 did not end: QEMU ended with signal: 9"),
        "{crashed}"
    );

    let mut missing = Command::new(env.root.join("no-qemu"));
    assert_eq!(
        text(&run_limited(&mut missing, LIMIT), ""),
        "Not checked: the VM's QEMU is not installed.\n"
    );
}

/// The report runs the VM's own QEMU with the check's object and no machine, on the VM's GPU, with
/// the library's log at info whatever the VM's settings say, and says what it wrote.
#[cfg(unix)]
#[test]
fn the_report_has_the_vm_s_own_qemu_check_the_vm_s_gpu() {
    let env = crate::testenv::Env::new("gpu-check-report");
    crate::testenv::no_host_tools(&env);
    let script = "#!/bin/sh\necho \"GPU: $* on $MESA_VK_DEVICE_SELECT\"\n\
        echo \"compute-atomics: right (3 ms)\"\necho 'every check is done, after 3 ms'\n\
        echo \"log $REIMS_VGPU_LOG\" >&2\n";
    let qemu = crate::testenv::program(&env.root.join("qemu"), script);
    env.set("REIMS_CTL_QEMU", qemu);
    let dir = env.root.join("vm");
    std::fs::create_dir_all(&dir).unwrap();
    let toml = |graphics: &str| {
        format!(
            r#"
            name = "t"
            profile = "q35-x86_64"
            cpus = 2
            memory_mib = 4096
            disk = "disk.img"
            disk_format = "raw"
            graphics = "{graphics}"
            [logs]
            enabled = false
            [q35]
            opencore = "opencore.img"
            opencore_format = "raw"
            firmware_code = "OVMF_CODE.fd"
            firmware_vars = "OVMF_VARS.fd"
            [extra_env]
            MESA_VK_DEVICE_SELECT = "1002:1900"
            "#
        )
    };
    let host = Host::current();
    let report = |graphics| {
        std::fs::write(dir.join(crate::vm::CONFIG_FILE), toml(graphics)).unwrap();
        super::report(&Vm::load(&dir).unwrap(), host)
    };
    assert_eq!(
        report("reims-vgpu"),
        "This GPU and its driver are right in every check that ran.\n\n\
         GPU: -nodefaults -display none -M none -object reims-gpu-check,id=check on 1002:1900\n\
         compute-atomics: right (3 ms)\nevery check is done, after 3 ms\n\n\
         The log of the check:\nlog info\n"
    );
    assert_eq!(
        report("vmware-svga"),
        "Not checked: the VM's display is not reims-vgpu's.\n"
    );
}

/// The QEMU that `REIMS_CTL_TEST_QEMU` names knows the check's object, and ends having made it,
/// with no Vulkan driver at all: the library then says that it has no GPU.
#[test]
#[ignore = "needs a QEMU: REIMS_CTL_TEST_QEMU names its qemu-system-x86_64"]
fn a_qemu_of_ours_makes_the_check_and_ends() {
    let mut qemu = check_of(Path::new(
        &std::env::var_os("REIMS_CTL_TEST_QEMU").expect("REIMS_CTL_TEST_QEMU"),
    ));
    for variable in ["VK_DRIVER_FILES", "VK_ICD_FILENAMES"] {
        qemu.env(variable, "/no-vulkan-driver.json");
    }
    let run = run_limited(&mut qemu, LIMIT);
    let said = text(&run, "");
    assert!(matches!(run.end, End::Exited(_)), "{said}");
    assert_eq!(
        conclusion(&run),
        "Not checked: reims-vgpu has no GPU it can use here.",
        "{said}"
    );
}
