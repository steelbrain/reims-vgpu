/*
 * The C test harness of reims-vgpu-c: a C program written only against the committed
 * include/reims_vgpu.h, linked to the library's dynamic library, and run by tests/c_harness.rs.
 * It drives the API end to end on the library's platform, as a C host does: a graphics device
 * with no window, its registers, region, doorbell, control ring, cursor and display read, its
 * refusals, the files behind its memory map's ranges, and its state's save and load; and the
 * Bluetooth controller model's device and the Wi-Fi station.
 *
 * Every rvg_ function the header declares is called at least once (tests/c_harness.rs checks
 * that). The device checks need a GPU the Vulkan platform runs on (over KosmicKrisp on a Mac).
 * On Windows the host's doorbell is an event and the guest's RAM a pagefile-backed section, as
 * QEMU makes them there; elsewhere a pipe and a shared mapping of a file.
 *
 * Usage: harness             run every check; exit 0 on success
 *        harness die-null    a NULL device given to a function without a status (the process
 *                            aborts)
 *        harness check-gpu   the GPU's check alone
 */
/* glibc declares POSIX's nanosleep, mkstemp and ftruncate under -std=c11 only when asked;
 * macOS declares them regardless. */
#define _DEFAULT_SOURCE

#include "reims_vgpu.h"

#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>
#endif

static int failures;

#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            fprintf(stderr, "harness.c:%d: check failed: %s\n", __LINE__, #cond); \
            failures++;                                                          \
        }                                                                        \
    } while (0)

#define CHECK_STATUS(expr, want)                                                     \
    do {                                                                             \
        RvgStatus got_ = (expr);                                                     \
        if (got_ != (want)) {                                                        \
            fprintf(stderr, "harness.c:%d: %s: %u (%s), want %u\n", __LINE__, #expr, \
                    got_, rvg_status_message(got_), (unsigned)(want));               \
            failures++;                                                              \
        }                                                                            \
    } while (0)

/* Waits up to 10 s for `*n` to reach `want`: a callback that runs on a library thread. */
static int wait_for(_Atomic int *n, int want) {
    for (int i = 0; i < 10000 && *n < want; i++) {
#if defined(_WIN32)
        Sleep(1);
#else
        struct timespec ms = {0, 1000000};
        nanosleep(&ms, NULL);
#endif
    }
    return *n == want;
}

#if defined(_WIN32)
/* The host's side of the control ring's doorbell on Windows: QEMU's manual-reset event, which
 * the device holds a copy of. */
typedef HANDLE Doorbell;

/* Rings `bell` as QEMU does for the guest's write to the doorbell register: sets the event. */
static int ring(Doorbell bell) {
    return SetEvent(bell) != 0;
}
#else
/* The host's side of the control ring's doorbell: a pipe's write side, whose read side the
 * device holds a copy of. */
typedef int Doorbell;

/* Rings `bell` as a host does for the guest's write to the doorbell register: 8 bytes, as an
 * eventfd takes them. */
static int ring(Doorbell bell) {
    return write(bell, "\1\0\0\0\0\0\0\0", 8) == 8;
}
#endif

static void check_status(void) {
    CHECK(strcmp(rvg_status_message(RVG_OK), "success") == 0);
    CHECK(strcmp(rvg_status_message(RVG_ERR_HOST_RESOURCES), "unknown status") != 0);
    CHECK(strcmp(rvg_status_message(RVG_ERR_HOST_RESOURCES + 1), "unknown status") == 0);
    CHECK(RVG_GRAPHICS_PCI_VENDOR_ID == 0x1234 && RVG_GRAPHICS_PCI_DEVICE_ID == 0x5247);
    CHECK(RVG_GRAPHICS_PCI_BAR_REGISTERS == 0 && RVG_GRAPHICS_PCI_BAR_REGION == 2);
    CHECK(RVG_GRAPHICS_MSIX_VECTORS == 1);
}

static _Atomic int graphics_raised;

static void on_graphics_raise(void *ctx, uint32_t vector) {
    (void)ctx;
    if (vector == 0) {
        graphics_raised++;
    }
}

static _Atomic int graphics_moved;

static void on_graphics_cursor_move(void *ctx, uint32_t display) {
    (void)ctx;
    CHECK(display == 0);
    graphics_moved++;
}

/* A graphics device with no window, on every host: its registers, its region, its doorbell, a
 * GET_DISPLAYS the guest writes into the control ring answered with DISPLAYS and an interrupt,
 * a MOVE_CURSOR the host is told of and reads, a taking write, its doorbell pages (offered, and
 * a write at a page no process holds), a read of its display, its reset, and its release. */
static void check_graphics(void) {
    RvgGraphicsCallbacks cb = {sizeof cb,
                               NULL,
                               on_graphics_raise,
                               NULL,
                               NULL,
                               on_graphics_cursor_move,
                               NULL,
                               NULL,
                               NULL,
                               NULL,
                               NULL,
                               NULL};
    RvgGraphicsDeviceConfig c = {
        sizeof c, &cb, NULL, NULL, NULL, RVG_GUEST_ARCH_X86_64, 0, NULL, 0, 0, 0, 0, 0, NULL, 0, 0, 0,
        NULL};
    RvgGraphicsDevice *d = NULL;
    graphics_raised = 0;
    graphics_moved = 0;
    CHECK_STATUS(rvg_graphics_device_create(NULL, &d), RVG_ERR_INVALID_ARGUMENT);
    CHECK(d == NULL);
    CHECK_STATUS(rvg_graphics_device_create(&c, &d), RVG_OK);
    CHECK(d != NULL);
    if (!d) {
        return;
    }
    uint64_t size = 0;
    uint8_t *region = rvg_graphics_device_region(d, &size);
    CHECK(region != NULL && ((uintptr_t)region & 0xfff) == 0);
    CHECK(size >= RVG_GRAPHICS_ALLOCATIONS_OFFSET && (size & (size - 1)) == 0);
    CHECK(size == RVG_GRAPHICS_REGION_SIZE);
    CHECK(rvg_graphics_device_mmio_read(d, 0x000) == 0x58464752); /* MAGIC, "RGFX" */
    CHECK(rvg_graphics_device_mmio_read(d, 0x014) == (uint32_t)size);
    CHECK(rvg_graphics_device_mmio_read(d, 0x018) == (uint32_t)(size >> 32));
    CHECK(rvg_graphics_device_mmio_read(d, 0x7fc) == 0);
    /* FEATURES_HI offers DOORBELL_PAGES, bit 46, and not MULTI_DISPLAY, bit 48, with one
     * display. */
    CHECK((rvg_graphics_device_mmio_read(d, 0x00c) >> 14) & 1);
    CHECK(!((rvg_graphics_device_mmio_read(d, 0x00c) >> 16) & 1));
    /* A device made with no pool range refuses the pool's calls. */
    CHECK_STATUS(rvg_graphics_device_pool_added(d, 52ull << 30), RVG_ERR_INVALID_ARGUMENT);
    CHECK_STATUS(rvg_graphics_device_pool_removed(d, 52ull << 30), RVG_ERR_INVALID_ARGUMENT);
    uint64_t pool_length = 1;
    CHECK(rvg_graphics_device_pool_range(d, &pool_length) == 0 && pool_length == 0);

#if defined(_WIN32)
    /* NULL names no handle; the device takes a copy of the event, and refuses a second. */
    Doorbell bell = CreateEventW(NULL, TRUE, FALSE, NULL);
    CHECK(bell != NULL);
    CHECK_STATUS(rvg_graphics_device_set_doorbell(d, NULL), RVG_ERR_INVALID_ARGUMENT);
    CHECK_STATUS(rvg_graphics_device_set_doorbell(d, bell), RVG_OK);
    CHECK_STATUS(rvg_graphics_device_set_doorbell(d, bell), RVG_ERR_INVALID_ARGUMENT);
#else
    int doorbell[2];
    CHECK(pipe(doorbell) == 0);
    CHECK_STATUS(rvg_graphics_device_set_doorbell(d, -1), RVG_ERR_INVALID_ARGUMENT);
    CHECK_STATUS(rvg_graphics_device_set_doorbell(d, doorbell[0]), RVG_OK);
    CHECK_STATUS(rvg_graphics_device_set_doorbell(d, doorbell[0]), RVG_ERR_INVALID_ARGUMENT);
    close(doorbell[0]);
    Doorbell bell = doorbell[1];
#endif

    /* The guest starts the device, arms the completion ring (at 0x10000, its armed word 0xc0
     * in), writes GET_DISPLAYS (type 1, 16 bytes, seqno 1) at the submission ring's data, 256
     * bytes in, publishes it and rings. */
    rvg_graphics_device_mmio_write_taking(d, 0x010, 1);
    atomic_store((_Atomic uint32_t *)(void *)(region + 0x10000 + 0xc0), 1);
    CHECK(rvg_graphics_device_mmio_read(d, 0x010) == 1);
    uint32_t command[4] = {1, 16, 1, 0};
    memcpy(region + 256, command, sizeof command);
    atomic_store((_Atomic uint64_t *)(void *)region, 16);
    CHECK(ring(bell));
    CHECK(wait_for(&graphics_raised, 1));
    /* The completion ring, at 0x10000: DISPLAYS (0x101) answering seqno 1. */
    uint64_t produced = atomic_load((_Atomic uint64_t *)(void *)(region + 0x10000));
    uint32_t answer[4];
    memcpy(answer, region + 0x10000 + 256, sizeof answer);
    CHECK(produced >= 16 && answer[0] == 0x101 && answer[2] == 1);
    /* MOVE_CURSOR (type 4, 32 bytes, seqno 2) to (300, 200), shown, after it: the host is told
     * on the display thread and reads where the hot spot is; a reset puts it at (0, 0). */
    CHECK(rvg_graphics_device_cursor_position(d, 0).x == 0);
    uint32_t move[8] = {4, 32, 2, 0, 0, 300, 200, 1};
    memcpy(region + 256 + 16, move, sizeof move);
    atomic_store((_Atomic uint64_t *)(void *)region, 48);
    CHECK(ring(bell));
    CHECK(wait_for(&graphics_moved, 1));
    RvgDisplayCoord at = rvg_graphics_device_cursor_position(d, 0);
    CHECK(at.x == 300 && at.y == 200);
    /* A ring no queue has is ignored, and a write at a doorbell page no process holds is
     * dropped. */
    rvg_graphics_device_mmio_write_taking(d, 0x020, 0x40000);
    rvg_graphics_device_doorbell_write(d, 0, 0x40000);
    CHECK(rvg_graphics_device_mmio_read(d, 0x010) == 1);
    /* A guest that took no STOP_REQUEST (FEATURES_EXT bit 5) is not asked to shut down. */
    CHECK(rvg_graphics_device_request_stop(d) == 0);
    /* Its cursor is on display 0, and can't be brought onto a display it does not have. */
    CHECK(rvg_graphics_device_cursor_display(d) == 0);
    CHECK(rvg_graphics_device_bring_cursor(d, 1) == 0);
    /* Nor is one that took no RESUMED (FEATURES_EXT) told that the host slept. */
    rvg_graphics_device_resumed(d);
    /* A VM stopped for a full disk is told to the windows, which this device has none of. */
    rvg_graphics_device_disk_full(d, true);
    rvg_graphics_device_disk_full(d, false);
    rvg_graphics_device_disk_waits(d, true);
    rvg_graphics_device_disk_waits(d, false);
    rvg_graphics_device_vm_failed(d, true);
    rvg_graphics_device_vm_failed(d, false);
    /* The display read back: 1920 x 1080 with no window, and with no scanout it shows black, B,
     * G, R, A. */
    uint32_t width = 0, height = 0;
    uint64_t count = 0;
    RvgDisplayFrame *frame = NULL;
    uint8_t *pixels = NULL;
    CHECK_STATUS(
        rvg_graphics_device_display_frame_at(d, 0, &count, &frame, &pixels, &width, &height),
        RVG_OK);
    CHECK(width == 1920 && height == 1080 && pixels != NULL);
    if (pixels) {
        CHECK(pixels[0] == 0 && pixels[1] == 0 && pixels[2] == 0 && pixels[3] == 0xff);
        CHECK(pixels[(size_t)width * height * 4 - 1] == 0xff);
    }
    rvg_display_frame_release(frame);

    rvg_graphics_device_reset(d);
    CHECK(rvg_graphics_device_mmio_read(d, 0x010) == 0);
    CHECK(wait_for(&graphics_moved, 2));
    at = rvg_graphics_device_cursor_position(d, 0);
    CHECK(at.x == 0 && at.y == 0);
    rvg_graphics_device_release(d);
#if defined(_WIN32)
    CloseHandle(bell);
#else
    close(bell);
#endif
    rvg_graphics_device_release(NULL);
}

/* A graphics device of two displays with no windows: it offers MULTI_DISPLAY, FEATURES_HI's bit
 * 16; each display reads back, black with no scanout, at 1920 x 1080, and has its cursor at
 * (0, 0); a display past the count is refused with a size of 0 x 0; a display takes the mode and
 * the rate the host sets, and one past the count is refused; it has no scanouts and no plug. The
 * same device with a connected state offers DISPLAY_CONNECT, FEATURES_EXT's bit 4, has its
 * scanouts open from the guest's take to a reset, and plugs display 1 in and out. And the configs
 * the library refuses (more than RVG_GRAPHICS_DISPLAYS_MAX displays, display windows with no
 * window). */
static void check_displays(void) {
    RvgGraphicsCallbacks cb;
    memset(&cb, 0, sizeof cb);
    cb.struct_size = sizeof cb;
    RvgGraphicsDeviceConfig c = {
        sizeof c, &cb, NULL, NULL, NULL, RVG_GUEST_ARCH_X86_64, 2, NULL, 0, 0, 0, 0, 0, NULL, 0, 0, 0,
        NULL};
    RvgGraphicsDevice *d = NULL;
    CHECK_STATUS(rvg_graphics_device_create(&c, &d), RVG_OK);
    CHECK(d != NULL);
    if (!d) {
        return;
    }
    CHECK((rvg_graphics_device_mmio_read(d, 0x00c) >> 16) & 1);
    for (uint32_t display = 0; display < 2; display++) {
        /* A frame of the library's memory, then none while nothing changes. */
        uint32_t width = 0, height = 0;
        uint64_t count = 0;
        RvgDisplayFrame *frame = NULL;
        uint8_t *shown = NULL;
        CHECK_STATUS(rvg_graphics_device_display_frame_at(d, display, &count, &frame, &shown,
                                                          &width, &height),
                     RVG_OK);
        CHECK(count == 1 && frame != NULL && shown != NULL);
        CHECK(width == 1920 && height == 1080);
        if (shown) {
            size_t length = (size_t)width * height * 4;
            CHECK(shown[length - 4] == 0 && shown[length - 1] == 0xff);
        }
        RvgDisplayFrame *none = frame;
        uint8_t *nothing = shown;
        CHECK_STATUS(rvg_graphics_device_display_frame_at(d, display, &count, &none, &nothing,
                                                          NULL, NULL),
                     RVG_OK);
        CHECK(count == 1 && none == NULL && nothing == NULL);
        rvg_display_frame_release(none);
        rvg_display_frame_release(frame);
        CHECK_STATUS(rvg_graphics_device_display_frame_at(d, display, NULL, &none, &nothing, NULL,
                                                          NULL),
                     RVG_ERR_INVALID_ARGUMENT);
        RvgDisplayCoord at = rvg_graphics_device_cursor_position(d, display);
        CHECK(at.x == 0 && at.y == 0);
    }
    uint32_t width = 1, height = 1;
    uint64_t count = 0;
    RvgDisplayFrame *frame = NULL;
    uint8_t *shown = NULL;
    CHECK_STATUS(
        rvg_graphics_device_display_frame_at(d, 2, &count, &frame, &shown, &width, &height),
        RVG_ERR_INVALID_ARGUMENT);
    CHECK(width == 0 && height == 0);
    CHECK_STATUS(rvg_graphics_device_set_headless_mode(d, 1, 1367, 768), RVG_OK);
    count = 0;
    CHECK_STATUS(
        rvg_graphics_device_display_frame_at(d, 1, &count, &frame, &shown, &width, &height),
        RVG_OK);
    /* Each side down to even. */
    CHECK(frame != NULL && width == 1366 && height == 768);
    rvg_display_frame_release(frame);
    CHECK_STATUS(rvg_graphics_device_set_headless_mode(d, 2, 1366, 768), RVG_ERR_INVALID_ARGUMENT);
    CHECK_STATUS(rvg_graphics_device_set_headless_mode(NULL, 0, 1366, 768),
                 RVG_ERR_INVALID_ARGUMENT);
    CHECK_STATUS(rvg_graphics_device_set_headless_refresh(d, 1, 120000), RVG_OK);
    CHECK_STATUS(rvg_graphics_device_set_headless_refresh(d, 1, 999), RVG_ERR_INVALID_ARGUMENT);
    CHECK_STATUS(rvg_graphics_device_set_headless_refresh(d, 2, 60000), RVG_ERR_INVALID_ARGUMENT);
    CHECK_STATUS(rvg_graphics_device_set_headless_refresh(NULL, 0, 60000),
                 RVG_ERR_INVALID_ARGUMENT);
    /* Without a connected state: no scanouts, never open, no plug. */
    uint64_t scanouts_size = 7;
    CHECK(rvg_graphics_device_scanouts(d, &scanouts_size) == NULL && scanouts_size == 0);
    CHECK(rvg_graphics_device_scanouts_open(d) == 0);
    CHECK(!((rvg_graphics_device_mmio_read(d, 0x058) >> 4) & 1)); /* FEATURES_EXT: no DISPLAY_CONNECT */
    CHECK_STATUS(rvg_graphics_device_set_display_connected(d, 1, 1), RVG_ERR_INVALID_ARGUMENT);
    rvg_graphics_device_release(d);

    /* With one, display 0 plugged in: DISPLAY_CONNECT offered, BAR 5's scanouts open from the
     * guest's take, and displays 1 and up plugged in and out from then; display 0 never out. */
    c.connected_displays = 1;
    d = NULL;
    CHECK_STATUS(rvg_graphics_device_create(&c, &d), RVG_OK);
    CHECK(d != NULL);
    if (d) {
        CHECK((rvg_graphics_device_mmio_read(d, 0x058) >> 4) & 1);
        CHECK(rvg_graphics_device_scanouts(d, &scanouts_size) != NULL);
        CHECK(scanouts_size == RVG_GRAPHICS_SCANOUTS_SIZE);
        CHECK(rvg_graphics_device_scanouts_open(d) == 0);
        /* No plug before the guest's take: it would not see the display. */
        CHECK_STATUS(rvg_graphics_device_set_display_connected(d, 1, 1), RVG_ERR_INVALID_ARGUMENT);
        rvg_graphics_device_mmio_write_taking(d, 0x05c, 1u << 4); /* DRIVER_FEATURES_EXT */
        CHECK(rvg_graphics_device_scanouts_open(d) == 1);
        CHECK_STATUS(rvg_graphics_device_set_display_connected(d, 1, 1), RVG_OK);
        CHECK_STATUS(rvg_graphics_device_set_display_connected(d, 1, 0), RVG_OK);
        CHECK_STATUS(rvg_graphics_device_set_display_connected(d, 0, 0), RVG_ERR_INVALID_ARGUMENT);
        CHECK_STATUS(rvg_graphics_device_set_display_connected(d, 2, 1), RVG_ERR_INVALID_ARGUMENT);
        CHECK_STATUS(rvg_graphics_device_set_display_connected(d, 1, 2), RVG_ERR_INVALID_ARGUMENT);
        rvg_graphics_device_reset(d);
        CHECK(rvg_graphics_device_scanouts_open(d) == 0);
        CHECK_STATUS(rvg_graphics_device_set_display_connected(d, 1, 1), RVG_ERR_INVALID_ARGUMENT);
        rvg_graphics_device_release(d);
    }
    c.connected_displays = 0;

    d = (RvgGraphicsDevice *)0x1;
    c.display_count = RVG_GRAPHICS_DISPLAYS_MAX + 1;
    CHECK_STATUS(rvg_graphics_device_create(&c, &d), RVG_ERR_INVALID_ARGUMENT);
    const RvgWindowConfig *none[1] = {NULL};
    c.display_count = 2;
    c.display_windows = none;
    CHECK_STATUS(rvg_graphics_device_create(&c, &d), RVG_ERR_INVALID_ARGUMENT);
    CHECK(d == (RvgGraphicsDevice *)0x1);
}

/* A device's state saved and loaded, as QEMU's migration does, on devices with no window and no
 * guest RAM, so no pool piece or Private block. The first is quiesced and unquiesced, and its
 * state saved: refused with no function to take the bytes, then saved on the device the host
 * quiesced first, as QEMU's migration notifier does, which the host then unquiesces. It is
 * released, and a second device, as in the process a migration starts, loads the bytes: refused
 * with no function to give them, or bytes that end early, then loaded. Each device answers its
 * registers after. */

/* A snapshot in memory: its bytes, and how many a load has read. */
typedef struct {
    uint8_t *bytes;
    size_t length;
    size_t at;
} Snapshot;

static bool on_snapshot_write(void *ctx, const uint8_t *data, size_t length) {
    Snapshot *file = ctx;
    uint8_t *bytes = realloc(file->bytes, file->length + length);
    if (!bytes) {
        return false;
    }
    memcpy(bytes + file->length, data, length);
    file->bytes = bytes;
    file->length += length;
    return true;
}

static bool on_snapshot_read(void *ctx, uint8_t *data, size_t length) {
    Snapshot *file = ctx;
    if (length > file->length - file->at) {
        return false;
    }
    memcpy(data, file->bytes + file->at, length);
    file->at += length;
    return true;
}

static void check_snapshot(void) {
    RvgGraphicsCallbacks cb;
    memset(&cb, 0, sizeof cb);
    cb.struct_size = sizeof cb;
    RvgGraphicsDeviceConfig c = {
        sizeof c, &cb, NULL, NULL, NULL, RVG_GUEST_ARCH_X86_64, 0, NULL, 0, 0, 0, 0, 0, NULL, 0, 0, 0,
        NULL};
    RvgGraphicsDevice *d = NULL;
    CHECK_STATUS(rvg_graphics_device_create(&c, &d), RVG_OK);
    CHECK(d != NULL);
    if (!d) {
        return;
    }
    /* A NULL device is an invalid argument to each snapshot call; a device whose guest holds
     * nothing passes the check, which stops nothing. */
    CHECK_STATUS(rvg_graphics_device_snapshot_check(NULL, NULL, 0), RVG_ERR_INVALID_ARGUMENT);
    CHECK_STATUS(rvg_graphics_device_quiesce(NULL, NULL, 0), RVG_ERR_INVALID_ARGUMENT);
    CHECK_STATUS(rvg_graphics_device_unquiesce(NULL), RVG_ERR_INVALID_ARGUMENT);
    /* On a GPU whose driver gives no memory again at its GPU address (NVIDIA's, KosmicKrisp), the
     * check and the save refuse, and say so. */
    char why[1024];
    memset(why, 'x', sizeof why);
    bool replays = rvg_graphics_device_snapshot_check(d, why, sizeof why) == RVG_OK;
    CHECK((why[0] == '\0') == replays);
    CHECK(replays || strstr(why, "can't be suspended on this computer's graphics") != NULL);
    CHECK_STATUS(rvg_graphics_device_quiesce(d, NULL, 0), RVG_OK);
    CHECK_STATUS(rvg_graphics_device_unquiesce(d), RVG_OK);
    CHECK(rvg_graphics_device_mmio_read(d, 0x000) == 0x58464752); /* MAGIC, "RGFX" */
    Snapshot file = {NULL, 0, 0};
    CHECK_STATUS(rvg_graphics_device_snapshot_save(d, NULL, &file, NULL, 0), RVG_ERR_INVALID_ARGUMENT);
    CHECK_STATUS(rvg_graphics_device_snapshot_save(NULL, on_snapshot_write, &file, NULL, 0),
                 RVG_ERR_INVALID_ARGUMENT);
    CHECK(file.length == 0);
    CHECK_STATUS(rvg_graphics_device_quiesce(d, why, sizeof why), RVG_OK);
    CHECK(why[0] == '\0');
    CHECK_STATUS(rvg_graphics_device_snapshot_save(d, on_snapshot_write, &file, why, sizeof why),
                 replays ? RVG_OK : RVG_ERR_HOST_RESOURCES);
    CHECK_STATUS(rvg_graphics_device_unquiesce(d), RVG_OK);
    CHECK(file.length > 0 || !replays);
    CHECK((why[0] == '\0') == replays);
    CHECK(rvg_graphics_device_mmio_read(d, 0x000) == 0x58464752);
    rvg_graphics_device_release(d);

    d = NULL;
    c.guest_cpu_emulated = 2;
    CHECK_STATUS(rvg_graphics_device_create(&c, &d), RVG_ERR_INVALID_ARGUMENT);
    c.guest_cpu_emulated = 1;
    c.loads_snapshot = 2;
    CHECK_STATUS(rvg_graphics_device_create(&c, &d), RVG_ERR_INVALID_ARGUMENT);
    c.loads_snapshot = 1;
    CHECK_STATUS(rvg_graphics_device_create(&c, &d), RVG_OK);
    CHECK(d != NULL);
    if (d && replays) {
        size_t whole = file.length;
        CHECK_STATUS(rvg_graphics_device_snapshot_load(d, NULL, &file, NULL, 0), RVG_ERR_INVALID_ARGUMENT);
        CHECK_STATUS(rvg_graphics_device_snapshot_load(NULL, on_snapshot_read, &file, NULL, 0),
                     RVG_ERR_INVALID_ARGUMENT);
        /* A file that ends in the snapshot's header leaves the device as it was. */
        file.length = 12;
        CHECK_STATUS(rvg_graphics_device_snapshot_load(d, on_snapshot_read, &file, why, sizeof why),
                     RVG_ERR_INVALID_ARGUMENT);
        CHECK(why[0] != '\0');
        file.length = whole;
        file.at = 0;
        CHECK_STATUS(rvg_graphics_device_snapshot_load(d, on_snapshot_read, &file, why, sizeof why),
                     RVG_OK);
        CHECK(file.at == whole);
        CHECK(why[0] == '\0');
        CHECK(rvg_graphics_device_mmio_read(d, 0x000) == 0x58464752);
        CHECK(rvg_graphics_device_mmio_read(d, 0x010) == 0);
    }
    free(file.bytes);
    if (d) {
        rvg_graphics_device_release(d);
    }
}

#if defined(_WIN32)
/* The file behind a range on Windows, as the header's RvgMemoryRangeFile names it: a section's
 * handle; NULL for none. */
typedef HANDLE RamFile;
#define FILE_OF(entry) ((entry).handle)
#define NO_FILE NULL

/* `length` bytes of guest RAM as QEMU makes it on Windows, in `*file`: a view of a new
 * pagefile-backed section; NULL where Windows refuses. */
static void *ram_map(uint64_t length, RamFile *file) {
    *file = CreateFileMappingW(INVALID_HANDLE_VALUE, NULL, PAGE_READWRITE | SEC_COMMIT,
                               (DWORD)(length >> 32), (DWORD)length, NULL);
    if (*file == NULL) {
        return NULL;
    }
    return MapViewOfFile(*file, FILE_MAP_ALL_ACCESS, 0, 0, (SIZE_T)length);
}

/* A handle of the process that names no section: an event, which the refusal closes. */
static RamFile not_a_file(void) {
    return CreateEventW(NULL, TRUE, FALSE, NULL);
}

static void not_a_file_close(RamFile file) {
    CloseHandle(file);
}
#else
/* The file behind a range, as the header's RvgMemoryRangeFile names it: a descriptor; -1 for
 * none. */
typedef int RamFile;
#define FILE_OF(entry) ((entry).fd)
#define NO_FILE (-1)

/* `length` bytes of guest RAM as a host maps it, in `*file`: a shared mapping of a new file;
 * NULL where the host refuses. */
static void *ram_map(uint64_t length, RamFile *file) {
    char path[] = "/tmp/rvg-harness-ram.XXXXXX";
    *file = mkstemp(path);
    if (*file < 0) {
        return NULL;
    }
    unlink(path);
    if (ftruncate(*file, (off_t)length) != 0) {
        return NULL;
    }
    void *shared = mmap(NULL, length, PROT_READ | PROT_WRITE, MAP_SHARED, *file, 0);
    return shared == MAP_FAILED ? NULL : shared;
}

/* A descriptor the library refuses: one below -1. */
static RamFile not_a_file(void) {
    return -2;
}

static void not_a_file_close(RamFile file) {
    (void)file;
}
#endif

/* The files behind the memory map's ranges: a device over guest RAM that is a shared mapping of
 * a file (on Windows a view of a section), named in memory_files, and the refusals of the files.
 * The mapping stays to the exit, as the header asks. */
static void check_memory_files(void) {
    const uint64_t length = 16ull << 20;
    RamFile ram_file;
    void *shared = ram_map(length, &ram_file);
    CHECK(shared != NULL);
    if (!shared) {
        return;
    }
    RvgMemoryRange range = {0x40000000ull, length, shared};
    RvgMemoryMap map = {&range, 1};
    RvgMemoryRangeFile file = {ram_file, 0, 0};

    RvgGraphicsCallbacks cb;
    memset(&cb, 0, sizeof cb);
    cb.struct_size = sizeof cb;
    RvgGraphicsDeviceConfig c = {
        sizeof c, &cb, NULL, &map, &file, RVG_GUEST_ARCH_X86_64, 0, NULL, 0, 0, 0, 0, 0, NULL, 0, 0, 0,
        NULL};
    RvgGraphicsDevice *d = NULL;
    CHECK_STATUS(rvg_graphics_device_create(&c, &d), RVG_OK);
    /* The library holds its own duplicate: the host may close its descriptor. */
    rvg_graphics_device_release(d);

    d = (RvgGraphicsDevice *)0x1;
    c.memory_map = NULL;
    CHECK_STATUS(rvg_graphics_device_create(&c, &d), RVG_ERR_INVALID_ARGUMENT);
    c.memory_map = &map;
    RamFile refused = not_a_file();
    FILE_OF(file) = refused;
    CHECK_STATUS(rvg_graphics_device_create(&c, &d), RVG_ERR_INVALID_ARGUMENT);
    not_a_file_close(refused);
    FILE_OF(file) = ram_file;
    file.flags = 1;
    CHECK_STATUS(rvg_graphics_device_create(&c, &d), RVG_ERR_INVALID_ARGUMENT);
    file.flags = 0;
    file.offset = 0x10;
    CHECK_STATUS(rvg_graphics_device_create(&c, &d), RVG_ERR_INVALID_ARGUMENT);
    file.offset = 0;
    range.physical_length = length * 2;
    CHECK_STATUS(rvg_graphics_device_create(&c, &d), RVG_ERR_INVALID_ARGUMENT);
    range.physical_length = length;
    CHECK(d == (RvgGraphicsDevice *)0x1);

    /* A range with no file. */
    FILE_OF(file) = NO_FILE;
    CHECK_STATUS(rvg_graphics_device_create(&c, &d), RVG_OK);
    rvg_graphics_device_release(d);
}

/* The Bluetooth controller model: refused without a config, with an all-zero address or with an
 * identity that is not a static random address; made with an address and an identity, and without
 * bytes_waiting, so that it answers alone; HCI Reset sent to it answers its Command Complete, which
 * waits for the guest until read; its reset and counts, and its release. */
static void check_bluetooth(void) {
    RvgBluetoothCallbacks cb = {sizeof cb, NULL, NULL};
    RvgBluetoothDeviceConfig c = {sizeof c, {0, 0, 0, 0, 0, 0}, &cb, {0, 0, 0, 0, 0, 0}};
    RvgBluetoothDevice *d = NULL;
    static const uint8_t reset[] = {0x01, 0x03, 0x0c, 0x00};
    static const uint8_t complete[] = {0x04, 0x0e, 0x04, 0x01, 0x03, 0x0c, 0x00};
    uint8_t buf[16];
    CHECK_STATUS(rvg_bluetooth_device_create(NULL, &d), RVG_ERR_INVALID_ARGUMENT);
    CHECK_STATUS(rvg_bluetooth_device_create(&c, &d), RVG_ERR_INVALID_ARGUMENT);
    c.address[0] = 2;
    c.address[5] = 1;
    /* The top two bits of its last byte clear: not a static random address. */
    c.identity[0] = 1;
    CHECK_STATUS(rvg_bluetooth_device_create(&c, &d), RVG_ERR_INVALID_ARGUMENT);
    c.identity[5] = 0xc0;
    CHECK_STATUS(rvg_bluetooth_device_create(&c, &d), RVG_OK);
    rvg_bluetooth_device_write(d, reset, sizeof reset);
    CHECK(rvg_bluetooth_device_pending(d) == sizeof complete);
    CHECK(rvg_bluetooth_device_read(d, buf, sizeof buf) == sizeof complete);
    CHECK(memcmp(buf, complete, sizeof complete) == 0);
    CHECK(rvg_bluetooth_device_pending(d) == 0);
    rvg_bluetooth_device_reset(d);
    rvg_bluetooth_device_write_counts(d);
    rvg_bluetooth_device_release(d);
    rvg_bluetooth_device_release(NULL);
}

/* The Wi-Fi station: refused without a wake and with a radio there is none of; made, it
 * takes a request and wakes the host for an event, which waits for a buffer that holds it. */
static _Atomic int station_wakes;

static void on_station_wake(void *ctx) {
    (void)ctx;
    station_wakes++;
}

static void check_station(void) {
    RvgStationCallbacks cb = {sizeof cb, NULL, NULL};
    RvgStationConfig c = {sizeof c, RVG_STATION_RADIO_MADE_UP, &cb};
    RvgStation *s = NULL;
    static const uint8_t leave[16] = {4, 0, 0, 0, 16};
    uint8_t buf[4096];
    CHECK_STATUS(rvg_station_create(NULL, &s), RVG_ERR_INVALID_ARGUMENT);
    CHECK_STATUS(rvg_station_create(&c, &s), RVG_ERR_INVALID_ARGUMENT);
    cb.wake = on_station_wake;
    c.radio = 0;
    CHECK_STATUS(rvg_station_create(&c, &s), RVG_ERR_INVALID_ARGUMENT);
    c.radio = RVG_STATION_RADIO_MADE_UP;
    CHECK_STATUS(rvg_station_create(&c, &s), RVG_OK);
    rvg_station_request(s, leave, sizeof leave);
    CHECK(rvg_station_next_event(s, buf, sizeof buf) == 0);
    CHECK_STATUS(rvg_station_command(s, "nothing"), RVG_ERR_INVALID_ARGUMENT);
    CHECK_STATUS(rvg_station_command(s, "net name=x channel=1"), RVG_OK);
    CHECK_STATUS(rvg_station_command(s, "ready"), RVG_OK);
    CHECK(station_wakes == 1);
    CHECK(rvg_station_next_event(s, buf, 8) == 0);
    CHECK(rvg_station_next_event(s, buf, sizeof buf) == 16);
    rvg_station_driver(s, 1);
    rvg_station_driver(s, UINT32_MAX);
    rvg_station_reset(s);
    rvg_station_release(s);
    rvg_station_release(NULL);
}

/* AWDL: refused without a wake, a socket and with a radio there is none of; made with no service
 * at its socket, it wakes the host with that news for a guest that turns it on. */
static _Atomic int awdl_wakes;

static void on_awdl_wake(void *ctx) {
    (void)ctx;
    awdl_wakes++;
}

static void check_awdl(void) {
    RvgAwdlCallbacks cb = {sizeof cb, NULL, NULL};
    RvgAwdlConfig c = {sizeof c, RVG_AWDL_RADIO_SERVICE, "/nonexistent/air", &cb};
    RvgAwdl *a = NULL;
    static const uint8_t on[28] = {1, 0, 0, 0, 28, [16] = 1, [20] = 2, [25] = 7};
    uint8_t buf[4096];
    CHECK_STATUS(rvg_awdl_create(NULL, &a), RVG_ERR_INVALID_ARGUMENT);
    CHECK_STATUS(rvg_awdl_create(&c, &a), RVG_ERR_INVALID_ARGUMENT);
    cb.wake = on_awdl_wake;
    c.radio = 0;
    CHECK_STATUS(rvg_awdl_create(&c, &a), RVG_ERR_INVALID_ARGUMENT);
    c.radio = RVG_AWDL_RADIO_SERVICE;
    c.socket = NULL;
    CHECK_STATUS(rvg_awdl_create(&c, &a), RVG_ERR_INVALID_ARGUMENT);
    c.socket = "/nonexistent/air";
#ifndef _WIN32
    CHECK_STATUS(rvg_awdl_create(&c, &a), RVG_OK);
    CHECK(rvg_awdl_channels(a) == 0);
    uint8_t ht[26] = {1}, vht[12] = {1};
    rvg_awdl_capabilities(a, ht, vht);
    CHECK(ht[0] == 0 && vht[0] == 0);
    CHECK(rvg_awdl_next_event(a, buf, sizeof buf) == 0);
    rvg_awdl_request(a, on, sizeof on);
    /* From a thread of the library's, once that found no service. */
    CHECK(wait_for(&awdl_wakes, 1));
    CHECK(awdl_wakes == 1);
    CHECK(rvg_awdl_next_event(a, buf, 8) == 0);
    CHECK(rvg_awdl_next_event(a, buf, sizeof buf) == 28);
    rvg_awdl_send(a, buf, 60);
    CHECK(rvg_awdl_receive(a, buf, sizeof buf) == 0);
    rvg_awdl_reset(a);
    rvg_awdl_release(a);
#else
    CHECK_STATUS(rvg_awdl_create(&c, &a), RVG_ERR_INVALID_ARGUMENT);
    (void)on;
    CHECK(sizeof buf > 0 && awdl_wakes == 0);
    CHECK(rvg_awdl_request != NULL && rvg_awdl_next_event != NULL);
    CHECK(rvg_awdl_channels != NULL && rvg_awdl_capabilities != NULL);
    CHECK(rvg_awdl_send != NULL && rvg_awdl_receive != NULL && rvg_awdl_reset != NULL);
#endif
    rvg_awdl_release(NULL);
}

/* A create refused after the library opened the GPU device, for a memory map whose ranges overlap,
 * in a process that made no other: the host then exits, as QEMU does, with no device to release
 * and no quiesce. What the quiesce answers here says whether a GPU device is left live. */
static int refused_create(void) {
    const uint64_t length = 16ull << 20;
    RamFile ram_file;
    void *shared = ram_map(length, &ram_file);
    CHECK(shared != NULL);
    RvgMemoryRange ranges[2] = {{0x40000000ull, length, shared}, {0x40800000ull, length, shared}};
    RvgMemoryMap map = {ranges, 2};
    RvgGraphicsCallbacks cb;
    memset(&cb, 0, sizeof cb);
    cb.struct_size = sizeof cb;
    RvgGraphicsDeviceConfig c = {
        sizeof c, &cb, NULL, &map, NULL, RVG_GUEST_ARCH_X86_64, 0, NULL, 0, 0, 0, 0, 0, NULL, 0, 0, 0,
        NULL};
    RvgGraphicsDevice *d = NULL;
    CHECK_STATUS(rvg_graphics_device_create(&c, &d), RVG_ERR_INVALID_ARGUMENT);
    CHECK(d == NULL);
    bool may_exit = rvg_quiesce_for_exit(5000);
    printf("harness: after a refused create, quiesce answered %s\n", may_exit ? "true" : "false");
    fflush(NULL);
    _Exit(failures ? 1 : 0);
}

/* The GPU's check, in a process that made no device, as QEMU's reims-gpu-check object asks for it
 * for reims-ctl's report. Its lines go to stdout, which tests/c_harness.rs reads. */
static int check_gpu(void) {
    bool right = rvg_check_gpu();
    bool may_exit = rvg_quiesce_for_exit(60000);
    printf("harness: the GPU check answered %s, quiesce %s\n", right ? "true" : "false",
           may_exit ? "true" : "false");
    fflush(NULL);
    _Exit(0);
}

/* Many devices made and released one after another in one process: at each make the library asks
 * and checks the GPU's video driver, beside what the device before left running and ending. */
static int many_opens(void) {
    for (int i = 0; i < 8; i++) {
        RvgGraphicsCallbacks cb;
        memset(&cb, 0, sizeof cb);
        cb.struct_size = sizeof cb;
        RvgGraphicsDeviceConfig c = {
            sizeof c, &cb, NULL, NULL, NULL, RVG_GUEST_ARCH_X86_64, 0, NULL, 0, 0, 0, 0, 0, NULL, 0, 0, 0,
            NULL};
        RvgGraphicsDevice *d = NULL;
        CHECK_STATUS(rvg_graphics_device_create(&c, &d), RVG_OK);
        CHECK(d != NULL);
        rvg_graphics_device_release(d);
        printf("harness: device %d opened and let go\n", i + 1);
        fflush(NULL);
    }
    bool may_exit = rvg_quiesce_for_exit(60000);
    printf("harness: after its opens, quiesce answered %s\n", may_exit ? "true" : "false");
    fflush(NULL);
    _Exit(failures ? 1 : 0);
}

int main(int argc, char **argv) {
    if (argc > 1 && strcmp(argv[1], "die-null") == 0) {
        rvg_graphics_device_reset(NULL);
        puts("survived");
        return 0;
    }
    if (argc > 1 && strcmp(argv[1], "refused-create") == 0) {
        return refused_create();
    }
    if (argc > 1 && strcmp(argv[1], "check-gpu") == 0) {
        return check_gpu();
    }
    if (argc > 1 && strcmp(argv[1], "many-opens") == 0) {
        return many_opens();
    }
    check_status();
    check_graphics();
    check_memory_files();
    check_displays();
    check_snapshot();
    check_bluetooth();
    check_station();
    check_awdl();
    /* As QEMU does when reims-ctl's report asks for them while the guest runs: the degradation
     * counts on stderr now, where they changed since the library last wrote them. */
    rvg_write_counts();
    /* As QEMU does at its quit, the last call before the exit, whose answer is whether the exit
     * may run; a second call answers at once, with the first answer. On false the harness ends as
     * QEMU then does: its streams flushed, then _Exit, which runs no exit handler. On Windows each
     * device above began a trial of the GPU's video encoder, and the quiesce waits for those still
     * running, over a second for five at once and more on a host under load, so its bound is
     * longer than QEMU's 5 s. */
    bool may_exit = rvg_quiesce_for_exit(60000);
    CHECK(rvg_quiesce_for_exit(0) == may_exit);
    printf("harness: quiesce answered %s\n", may_exit ? "true" : "false");
    int status = 0;
    if (failures) {
        fprintf(stderr, "harness: %d failures\n", failures);
        status = 1;
    } else {
        puts("harness: ok");
    }
    if (!may_exit) {
        fflush(NULL);
        _Exit(status);
    }
    return status;
}
