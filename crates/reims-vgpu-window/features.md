# reims-vgpu-window features

What someone at the host sees and does with a guest display's window. Every
entry was put in on purpose. Removing or changing one is a regression unless
it is done deliberately, in its own commit, with this file updated and the
reason given.

Each entry ends with its guard: `test: <module>::<name>`, a unit test in this
crate; `test: <crate>::<module>::<name>`, a unit test in the workspace's crate
in `crates/<crate>`, such as reims-vgpu's display tests, which drive the
window from the guest's device; or `manual`, a check on a VM boot.
`features::features_md_guards_exist` fails when a named test is gone. A change
to this crate walks the `manual` entries it can reach. A bare `test` is a
guard not yet written.

The sections up to "On Linux" are the macOS window's, AppKit's. "On Linux"
is the window on Linux, SDL3's on Wayland or X11, entry by entry against
them; its `manual` checks are on a Linux host's guest boot.

## Shared clipboard

All windows of a VM share keyboard focus for clipboard purposes. Moving
between its displays keeps the session. Moving to another VM lets the
first send a final copy through the host clipboard. A newer host copy
takes precedence. `test: clipboard::displays_share_focus_and_a_switch_samples_once`,
`test: reims-vgpu::graphics::clipboard::final_copy_can_follow_an_earlier_publication`,
`test: reims-vgpu::graphics::clipboard::host_copy_supersedes_guest_and_final_push`

Copy text, URLs, HTML, RTF and images in both directions. Keep the
highest-priority representations that fit within 64 MiB. A clear is
shared, private markers and unsupported formats alone leave the other
clipboard untouched. `test: clipboard::oversized_or_invalid_parts_leave_prior_formats_intact`,
`test: native::linux::clipboard::x11::selection::paste_immediately_after_claiming_selection`,
`manual`

## Switches

| variable | effect |
|---|---|
| `REIMS_VGPU_WINDOW=0` | QEMU stays headless under `-display none` (QEMU reads it) |
| `REIMS_VGPU_WINDOW_BORDERLESS=1` | borderless windows that fill their screens |
| `REIMS_VGPU_WINDOW_REFRESH_RATE=60` | every display offers the guest each size at that one rate, in Hz, at most its screen's ("Matching the host's screen") |
| `REIMS_VGPU_WINDOW_SCREENS=1,0` | display i opens on the host screen the list's i-th entry names |
| `resolution=2560x1600` | the mode the window opens for, and the guest is offered until the window's pixels are known (QEMU's reims-graphics-pci property; 1920x1080 by default); with several displays, every window's |
| `resolution=16:9` | the shape the window keeps ("A shape kept" below; reims-ctl's `--resolution 16:9`, the C API's `ratio_width` and `ratio_height`); with several displays one for each, sizes and shapes mixed (`resolution=16:9,,2560x1440` keeps display 0's window at 16:9 and leaves display 1's free) |
| `displays=2` | the reims-graphics device's displays, 1 to 4, a window each (QEMU's reims-graphics-pci property; 1 by default) |
| `connected=1` | the displays plugged in, display i at bit i, on a device whose displays have a connected state (x86-64 guests; QEMU's reims-graphics-pci property, also set while the VM runs; 0, no connected state, by default): a window each only while plugged in ("Opening") |
| `REIMS_VGPU_WINDOW_HOST_DRAG_URL=http://127.0.0.1:7311/host-drag` | a Windows window with its own OLE drop target, a Linux X11 window with its own XDND drop target, or a Linux Wayland window with its own `wl_data_device` drop target, reports live drag enter/over/leave/drop events there; the literal loopback URL and nothing else, off when unset |
| `REIMS_VGPU_WINDOW_HOST_DRAG_TOKEN=…` | the bearer token such drag events carry; none when unset or empty |
| `REIMS_VGPU_WINDOW_DRAG_OUT_DIR=C:\Users\me\staged` | on a Windows host, an X server or a Wayland compositor, a hook for launchers: files and folders a launcher stages there for a drag that leaves the guest go out as the host's own drag ("Files and folders dragged out of the guest" below); a full path, off when unset. Nothing in this repository stages files or writes requests there |

Unset or unparsable values give the defaults below.
`test: env::unset_or_unparsable_values_are_the_defaults`,
`test: env::borderless_takes_the_usual_words`,
`test: env::the_screen_list_is_all_or_nothing`,
`test: env::every_variable_is_named_for_the_window`

## Opening

- QEMU run with `-display none` on macOS opens one window per guest display
  by itself; a display created without a window config opens none. `manual`
- The VM is an app: Dock icon, ⌘Tab entry, a menu bar with Quit, Hide and
  Hide Others, and a Window menu with Minimize, Zoom and Full Screen.
  `manual`
- The Dock and ⌘Tab show reims-vgpu's icon, the icon on its navy plate:
  512 pixels with the plate 412 across, where Apple's icon grid puts an
  app's, so it is the size of the Dock's other icons. The application takes
  it as it launches, before it shows in the Dock; a process with no bundle
  would show the generic icon. In an application the host made itself, the
  host's icon stays.
  `test: icon::the_icon_decodes_at_its_size`, `manual` (the Dock and ⌘Tab
  on a VM boot)
- A start opens the VM's windows and no others: macOS restores none of an
  earlier run's, and shows no question about them after a VM that crashed
  or was killed. Nothing of this goes into the person's preferences.
  `test: native::macos::app::a_start_restores_no_windows_of_the_last_run`
- The title is "Reims vGPU", with " (port N)" for a display on port N above
  0. `test: handle::a_window_s_title_is_reims_vgpu_and_its_port`
- Each window tells QEMU's stderr once whether it shows:
  `reims-vgpu: window shown: display N` at its first frame presented, or
  `reims-vgpu: no window:` and why, where it stays empty, drawing no more
  before a frame (no swapchain, swapchains that end again and again, a lost
  device), or where its opening has not returned 10 s after it began ("has
  not opened yet: it opens once a screen is on; if a screen is on and it
  does not, this GPU may not show a window on this desktop"): SDL's opening
  waits for the window system to show the window with no bound, and KWin
  shows no X window while every screen is off, so the UI thread waits until
  a screen comes on, the window's later work and every other display's with
  it, and at QEMU's exit the quiesce waits its 5 s for it, then the exit goes
  on (four X11 opens on a KWin session, its one screen off,
  jobs 87109 to 87130). Where SDL refuses to make a window, its line
  says so as the opening returns ("could not open: SDL could not make it",
  with SDL's error), and where SDL's video does not start, the process says
  so once ("SDL's video did not start, so no window opens", with SDL's
  error); neither is followed by the not-opened line, and where the process
  told that no window opens at all, no window warns later that it has not
  opened. Where the GPU the desktop is drawn on is
  known (the Wayland compositor's, from its dma-buf feedback, where the GPU
  does not present to its window), a no-window line ends naming its DRM
  node, and reims-ctl's start names that GPU's number in `reims-ctl gpus`
  and the `reims-ctl set NAME --gpu N` that gives it to the VM; for a window
  not opened yet it says first that the window opens once a screen is on.
  reims-ctl's start says a VM's window is open only after the first line,
  and otherwise why there is none, on every host.
  `test: present::the_host_is_told_once_whether_the_window_shows`,
  `test: told::the_window_s_lines_start_as_the_host_reads_them`,
  `test: told::a_no_window_line_names_the_desktop_s_gpu_where_it_is_known`,
  `test: told::a_window_is_not_told_late_where_no_window_opens_at_all`,
  `test: native::sdl_thread::ui::where_sdl_s_video_does_not_start_the_host_is_told_no_window_opens`,
  `test: native::sdl_thread::ui::a_window_sdl_cannot_make_is_told_so_as_its_opening_returns`,
  `test: reims-ctl::runtime::a_no_window_reason_names_the_gpu_the_desktop_is_drawn_on`,
  `manual` (the not-opened line, on a session whose screens are off)
- A new window shows its mode a guest pixel per host point, shrunk to fit
  the screen's visible area, on whole pixels, a multiple of 16 wide and even
  high (the steps of the guest's modes, below): on a Retina screen the
  default 1920×1080 opens at 1920×1080 points, 3840×2160 pixels, where they
  fit, not at half size.
  `test: geometry::a_new_window_shows_a_guest_point_per_host_point`,
  `test: geometry::a_new_window_shrinks_to_the_visible_area`
- Display i opens on host screen i, or on the main screen when there is no
  screen i. `test: screens::display_i_opens_on_screen_i`,
  `test: screens::a_missing_screen_is_the_main_one`,
  `test: screens::the_list_names_each_display_its_screen`
- Two windows on one screen open offset from each other, not one exactly
  over the other: 24 points right and down, made smaller where the visible
  area has no room for the whole window, and kept so while following the
  guest's mode. `test: native::macos::shell::windows_on_one_screen_cascade`,
  `test: native::macos::shell::a_cascade_stays_on_the_screen`,
  `test: native::macos::shell::a_cascaded_window_shrinks_rather_than_overlap`
- With several reims-graphics displays, each window is its own display's:
  its guest display is offered the window's mode, at the refresh rate and
  scale of the screen the window is on, whatever the other windows are, and
  a resize changes only its own display's mode. Each display is offered at
  most the largest mode of its window's ratio that its share of the device's
  128 MiB of scanout holds (64 MiB each with two displays, so an 8K window
  is offered 5440 × 3060, which it shows scaled to fit; 32 MiB each with
  four, 3840 × 2160 at 16:9), as reims-vgpu-graphics' tests
  `display::tests::a_display_offers_the_largest_mode_of_its_ratio_its_room_holds`
  and `device::tests::displays::a_guest_that_took_multi_display_is_told_every_display_s_own_mode`
  hold. `manual` (a VM with two displays)
- A window whose display the guest does not drive shows black, as a monitor
  with no signal does, and so does QEMU's screendump of its head: a guest
  whose driver does not take the device's `MULTI_DISPLAY` drives display 0
  alone, and the option ROM drives only display 0, so during boot the other
  windows stay black. reims-vgpu's test
  `graphics::tests::displays::each_display_reads_back_and_one_past_the_count_is_refused`
  holds the black read-back. `manual` (a VM with two displays and a kext
  that drives one)
- On a device whose displays have a connected state (an x86-64 guest's;
  QEMU's reims-graphics-pci `connected` property), a window opens only for
  a display plugged in. Plugging a display in while the VM runs opens its
  window as the VM's start would, showing what the guest last set for that
  display (its scanout's mode, its cursor and where it put it), and the guest
  is told the display is connected; unplugging it tells the guest, then
  closes the window without asking anything, as the VM's end does, and the
  display keeps its mode while it is out. Display 0 is never unplugged.
  `test: reims-vgpu::graphics::tests::displays::a_plug_opens_the_display_s_window_and_an_unplug_closes_it`,
  `test: reims-vgpu-graphics::device::tests::connect::a_plug_and_an_unplug_are_told_with_display_changed`,
  `manual` (a VM with four displays, display 1 plugged in and out)
- On such a device, a display after display 0 shows a window only once the
  guest's driver has taken display changes, where a guest that does not
  would never see it and its window would stay black. One plugged in at the
  VM's start opens its window at the driver's take, not at the start, and
  keeps it across the guest's restarts; display 0's opens at the start. A plug
  while the VM runs, before macOS's driver starts or with drivers from before
  display changes, is refused and opens no window; `reims-ctl displays` says
  why in one line and exits non-zero.
  `test: reims-vgpu::graphics::tests::displays::a_display_plugged_in_at_the_start_opens_its_window_at_the_guest_s_take`,
  `test: reims-vgpu::graphics::tests::displays::a_plug_before_the_guest_s_take_opens_no_window`,
  `test: reims-vgpu-graphics::device::tests::connect::a_plug_waits_for_the_guests_take_of_display_connect`,
  `manual` (a VM of two displays whose kexts predate display changes: display
  0's window alone, and a plug of display 1 refused)

## The picture

- One GPU pass from the guest's frame into the window's drawable, with the
  display's gamma and colour matrix, and no CPU copy: a draw of the display's
  present or colour shaders, whatever the frame's size. With the colour at
  identity, a frame the size of the image's place puts each of its pixels
  into one drawable pixel, its bytes unchanged (an 8-bit sRGB surface's
  undecoded); a frame of another size is scaled to its place, whole. The one
  exception is a frame a point's pixels at most larger than a window that
  fills its screen: it is drawn unscaled and the window's edge cuts it (the
  screen's own size on a fractionally scaled screen, below).
  Nothing is copied into the drawable: only render passes write it.
  The window makes no other copy of the frame: the pass writes the image of a
  swapchain over the window's layer, which is the drawable, as on Linux.
  `test: reims-vgpu::graphics::sink::at_its_own_size_a_frame_is_drawn_by_a_pass_and_the_drawable_takes_no_copy`,
  `test: reims-vgpu::graphics::sink::on_vulkan_a_frame_at_its_own_size_is_drawn_byte_for_byte`,
  `test: geometry::only_a_point_s_pixels_past_a_window_that_fills_its_screen_are_cut`,
  `test: reims-vgpu::graphics::sink::a_frame_is_cut_only_where_the_layout_says_so`,
  `manual`
- A frame the window system turns away, or a window whose surface it drops,
  does not leave the window as it was until the guest draws something else:
  the window draws the guest's picture again on its own, 8 ms later and once
  more 100 ms after that, over a swapchain and a surface made again.
  `test: present::a_frame_that_did_not_show_is_drawn_again_with_none_asked_for`
- A frame the GPU had no memory to draw, or refused for another reason that
  passes, does not leave an idle guest's window at the picture before it: the
  window draws the guest's picture again on its own, 8 ms later, once more
  100 ms after that and then once a second, for a minute at most. A picture
  refused for longer is drawn at the next change of the guest's.
  `test: present::a_refused_frame_is_drawn_again_with_none_asked_for`,
  `test: present::a_frame_refused_for_a_minute_waits_for_the_next_draw_asked_for`,
  `test: reims-vgpu::graphics::sink::a_refused_texture_over_the_scanout_draws_nothing_and_is_counted`
- Each guest frame is drawn as it arrives, up to the screen's refresh rate
  (120 Hz on ProMotion). `manual`
- Until the guest's desktop first shows through its GPU driver, and after it
  goes (the firmware's and the boot's screens), the guest's screen is drawn
  again only once the guest has changed it, and at most 60 times a second
  whatever the screen's refresh rate.
  `test: reims-vgpu-graphics::device::tests::redraws::a_host_that_cannot_tell_has_the_scanout_redrawn_60_times_a_second`,
  `test: reims-vgpu-graphics::device::tests::redraws::a_dirty_log_that_saw_no_write_has_no_redraw`
- Colours are sRGB, not stretched over a P3 screen's gamut. `manual`
- A window that keeps no shape resizes, its content by
  16 pixels wide and 2 high at a time (AppKit's content resize increments,
  in points at the scale of the screen it opened on): the steps of the
  guest's modes, so a window the person resizes shows the guest's whole
  mode, with no black beside it. Zoom, full screen and tiling take no
  increments, and a window moved to a screen of another scale can be 8
  pixels off a step. The image keeps the guest mode's aspect ratio, centred
  on whole pixels between black bars.
  `test: native::macos::shell::a_windowed_window_resizes_by_a_mode_s_steps`,
  `test: geometry::keeps_the_guest_ratio`,
  `test: geometry::centres_the_image`,
  `test: geometry::the_image_is_on_whole_pixels`
- A window opens sized for the first mode offered and never resizes for the
  guest's mode: the guest is offered the window's size in pixels first, and
  a guest mode change re-fits the image at once.
  `test: geometry::a_mode_change_refits_the_image`, `manual`
- The guest is offered the window's pixels with the width rounded down to
  a multiple of 16 and the height to even, and a window of other pixels (a
  resize without steps, a zoom or tiling, or a borderless window at a
  fractional scale: 3841 × 2161
  pixels are offered 3840 × 2160, 3662 × 2039 are offered 3648 × 2038)
  shows that mode unscaled at its top left, beside up to 15 columns and a
  row of black. 16 BGRA8 pixels are a 64-byte line of the GPU's memory: on
  Intel's Vulkan driver a guest surface over the guest's RAM is drawn in
  place only where each row starts and ends on a line, and the guest's
  desktop surfaces are the mode's width (on an Iris Xe the
  3662-pixel desktop stayed a copy, 2.54 ms of GPU time a plain frame and
  3.94 ms a frame that reads its own pixels; the owner's ruling of
  2026-11-07 removes the cause). The guest's kext offers a mode HiDPI only
  where its pixels halve exactly, and a guest given a 3841 × 2161 mode
  never brought its display up, HiDPI or not.
  `test: geometry::a_drawable_offers_a_mode_a_multiple_of_16_wide_drawn_unscaled`
- A borderless or full-screen window that comes to less than its screen by a
  fraction of a point is offered the screen's own size, drawn unscaled, with
  no black beside it. A Wayland compositor gives a window whole points: on a
  2560 × 1440 screen at 150%, sway gives 1706 of the 1706.67 points across,
  2559 pixels, which the step alone would make a 2544 × 1440 mode beside 15
  black columns. The guest's last column is past the window's edge and is not
  seen; the pointer at that edge is at the guest's last pixel. Only a mode
  larger than the window by a point's pixels at most is cut, 2 at 150%, and
  only while the window fills its screen: a larger one, or any in a titled
  window, is scaled whole, as while the window is resized. A window that
  keeps a shape is offered whole steps inside its own pixels, as elsewhere.
  `test: geometry::a_window_that_fills_a_fractional_screen_is_offered_the_screen_s_size`,
  `test: reims-vgpu::graphics::tests::displays::a_window_a_column_short_of_the_screen_it_fills_offers_the_screen_s_size`,
  `test: geometry::only_a_point_s_pixels_past_a_window_that_fills_its_screen_are_cut`,
  `test: reims-vgpu::graphics::sink::a_frame_is_cut_only_where_the_layout_says_so`
- After that mode, which it prefers, that guest is offered the smaller modes
  of its ratio at a Mac's steps: 7/8, 47/60, 3/4, 2/3, 1/2 and 3/8 of its
  width (7/8, 3/4, 1/2 and 3/8 as a MacBook Pro 16-inch (2019) lists below
  its 3072 × 1920 panel's; 47/60 and 2/3 as a Mac lists for an external 4K
  screen, from a user's report, not read on a Mac of ours), each rounded
  down to a multiple of 16 pixels wide and its height to even, none below
  800 × 600 (the smallest that Mac lists for its desktop), at most seven
  sizes with its own, every one at the screen's refresh rate. A 3840 × 2160
  window is offered 3360 × 1890, 3008 × 1692, 2880 × 1620, 2560 × 1440,
  1920 × 1080 and 1440 × 810 after its own. At a
  smaller mode the window keeps its size, and the guest's frame is drawn
  scaled to fill it, filtered linearly: a mode whose height is less than
  two rows from the window's ratio fills the window, stretched by less than
  those two rows, where a fit would leave a row or more of black; the
  pointer lands on the guest pixel drawn under it, and the guest's cursor is
  drawn at the image's scale. The guest is told the same scale at every
  mode, and at the window's own mode the frame is drawn a guest pixel to a
  pixel of the window.
  `test: reims-vgpu-graphics::display::a_display_offers_its_screen_s_ratio_at_a_mac_s_steps`,
  `test: reims-vgpu-graphics::display::no_smaller_mode_is_below_the_floor`,
  `test: geometry::a_smaller_mode_of_the_window_s_ratio_fills_it`,
  `test: reims-vgpu::graphics::sink::a_frame_of_another_size_than_its_place_is_sampled_over_it`,
  `test: reims-vgpu::graphics::sink::on_vulkan_a_smaller_frame_fills_its_place`,
  `test: reims-vgpu::graphics::sink::at_its_own_size_a_frame_is_drawn_by_a_pass_and_the_drawable_takes_no_copy`,
  `manual` (choose a smaller mode in the guest's Displays settings: the
  window keeps its size, the image fills it, and a click lands under the
  pointer)
- On a screen above 1x that guest is offered one larger mode after every
  other, at each of their rates: 4/3 of the window's width, rounded down to
  a multiple of 16 pixels, its height the window's ratio of that rounded
  down to even, where its scanout fits the display's share of the 128 MiB
  of scanout, however many rates the screen lists. The guest's kexts
  offer it HiDPI, at half its pixels each way, so a 3840 × 2160 window
  offers "looks like 2560 × 1440" at 5120 × 2880, as a Mac offers for an
  external 4K screen (from the owner's issue list, item 196, not read on a
  Mac of ours). macOS lists no 1x copy of it: "Show all resolutions" in
  Displays adds no 5120 × 2880. Every other mode
  keeps its place, so the guest keeps the mode it had. At the larger mode
  the window keeps its size, and the guest's frame is drawn scaled down to
  fill it, filtered linearly; the pointer lands on the guest pixel drawn
  under it, and the guest's cursor is drawn at the image's scale.
  `test: reims-vgpu-graphics::display::a_dense_screen_s_display_offers_a_larger_mode_after_every_other`,
  `test: geometry::a_larger_mode_of_the_window_s_ratio_fills_it`,
  `test: reims-vgpu::graphics::sink::a_frame_larger_than_its_place_is_sampled_over_it`,
  `test: reims-vgpu::graphics::sink::on_vulkan_a_larger_frame_fills_its_place`,
  `manual` (on a 3840 × 2160 window above 1x, choose 2560 × 1440 in the
  guest's Displays settings: the window keeps its size, the image fills it,
  and a click lands under the pointer)
- A guest's frame in a window of under half its size, across or down, is
  averaged over each of the window's pixels, so that no line of the frame,
  and no part of a letter, is left out. A window made that small shows the
  guest's last mode so until the guest follows.
  `test: reims-vgpu::graphics::sink::only_a_frame_under_half_its_size_is_averaged`,
  `test: reims-vgpu::graphics::sink::on_vulkan_a_frame_under_half_its_size_is_averaged_over_each_pixel`,
  `test: reims-vgpu::graphics::sink::on_vulkan_a_frame_passes_half_its_size_with_no_jump`,
  `test: reims-vgpu::graphics::sink::on_vulkan_a_much_larger_frame_is_averaged_over_spread_samples`
- On a screen from 1.1x to under 2x that guest is offered, after that mode
  and at the same rates, one more: as many pixels as make its HiDPI size the
  host's own desktop, 2/S of the window's width on a screen of scale S,
  rounded the same way and within the same scanout. So a full window on a
  1920 × 1200 screen at 1.25x offers "looks like 1536 × 960" at 3072 × 1920,
  where text is as large as the host's (issue 333). It is left out where it
  is within a step of the 4/3 mode, which it is at 1.5x.
  `test: reims-vgpu-graphics::display::a_fractional_screen_s_display_offers_the_size_of_the_host_s_desktop`,
  `test: reims-vgpu-graphics::display::the_scale_s_mode_follows_every_other_at_every_rate`,
  `manual` (on a 1920 × 1200 screen at 1.25x, full screen, choose 1536 × 960
  in the guest's Displays settings: the text is as large as the host's and
  the image fills the screen)
- That guest is told the scale of the screen the window was last drawn on, and
  its display is as dense as that screen, 110 pixels per inch a point of it.
  An arm64 guest runs at 1x on a screen at 1x, but HiDPI in a 3840 × 2160
  window there (macOS 27.3), and HiDPI on a screen above 1x, at every window
  size. It keeps one chosen mode for its display, the last one, through
  restarts (measured on macOS 27.3): the mode comes back at each window size
  that offers it, and any other size gets its own. An x86-64 guest starts
  HiDPI on a screen at 1.5x or more at every window size from 2048 × 1536
  pixels, and at 1x below that and on a screen at 1.45x or less, up to 3840 ×
  2160 pixels, from which macOS starts any display HiDPI. Each window size is
  a display of its own to an x86-64 guest: a mode the person chooses is kept
  for that size, through restarts, and comes back when the window is that size
  again, and a resize to another size gives that size's mode. So on a screen
  above 1x and under 1.5x a chosen HiDPI mode does not follow a resize. A
  window moved to a screen of another scale gives the guest a new mode.
  `test: geometry::the_layout_carries_the_screen_s_scale`, `manual`
- A window's resize leaves the guest's displays in their places. With several
  displays, an arm64 guest's macOS keeps the one resized plugged in: the
  arrangement stays, one made by hand included, and so do the windows on the
  other displays. A change of scale, and a guest's only display, are an
  unplug and a plug to macOS, after which a single display's windows come
  back to where they were. `manual` (on an arm64 VM with two displays side
  by side, resize the first one's window: the second stays on the right)
- Sharp on every screen: one drawable pixel per screen pixel, following the
  window across screens of different scale. `manual`
- Native full screen (the green button, ⌃⌘F) keeps the ratio. The window keeps
  ⌃⌘F for itself, the one ⌘ shortcut the guest does not get.
  `test: native::macos::input::control_command_f_is_the_window_s`, `manual`
- Nothing is drawn while the window is fully hidden; it redraws when it
  shows again. `test: surface::a_hidden_window_is_drawn_when_it_shows`,
  `manual` (occlusion)
- A window resized, moved to a screen of another scale, or uncovered after
  being fully covered is drawn again at once, at its new size and scale,
  also while the guest draws nothing (a boot screen it leaves still, an
  installer waiting for input): the window draws on its own, with no new
  frame from the guest. A window partly covered and uncovered needs no draw:
  the window server keeps what it showed.
  `test: surface::a_resized_layout_asks_a_draw_with_no_new_frame`,
  `test: surface::a_layout_at_another_scale_asks_a_draw_with_no_new_frame`,
  `test: surface::an_uncovered_window_asks_a_draw_with_no_new_frame`
- While an x86-64 guest's display sleeps (`pmset displaysleepnow`, Energy
  Saver's timer), the image is black and the guest's cursor does not show,
  as on a monitor whose panel is off; at the guest's wake, the image shows
  the guest's desktop again, with its cursor. While an arm64 guest's display
  sleeps, the image stays the last one the guest showed: its macOS tells the
  device nothing of the sleep (docs/known-issues.md, "An Apple silicon guest
  looks frozen while its display sleeps"). `manual`
- While the guest plays a video the host decodes for it, and a window shows
  the guest, the host's screen stays on: no dimming, no screen saver, no lock
  for want of a key or the mouse. It is let go 10 s after the last picture
  decoded, at once when no window shows any more (minimized, hidden or fully
  covered), and as the VM ends. Nothing else holds the host awake: with no
  video, its own settings hold, and a person's own lock or sleep always does.
  Not covered: a video the guest decodes on its CPU, and a call or slides with
  no hardware decode. A film a guest left alone plays holds it too, a screen
  saver of films among them.
  `test: awake::the_screen_is_held_while_a_video_shows`,
  `test: awake::a_video_plays_for_a_while_after_its_last_decode`,
  `test: awake::a_decode_with_no_window_watches_nothing`,
  `test: reims-vgpu::graphics::decode::cmdbuf::a_video_encoder_hands_its_session_each_decode`,
  `manual` (a film on a VM boot, `pmset -g assertions` naming "a video plays in
  a virtual machine", and gone once paused)

## A shape kept

- A window given a shape (`16:9`, the resolution's value for its display)
  takes sizes in whole steps of it alone. The step is the least size of the
  shape's ratio exactly that is a multiple of 16 pixels wide and an even
  number high, the steps of the guest's modes: 32 × 18 for 16:9, 16 × 10 for
  16:10, 16 × 12 for 4:3, 128 × 54 for 64:27 and 112 × 48 for 21:9 (7:3).
  So each size the window takes is a mode the guest is offered whole, and
  the image fills the window a guest pixel to a pixel, with no black beside
  it and no pixel off the shape. A shape whose step is more than 256 pixels
  either way is refused: by reims-ctl, which names the nearest shape that
  works (43:18, 3440 × 1440's, steps by 688 × 288; 12:5 is nearest), by
  QEMU's property at realize, and by the C API (`RVG_WINDOW_RATIO_STEP_MAX`,
  `RVG_ERR_INVALID_ARGUMENT`).
  `test: geometry::a_shape_steps_by_the_least_size_offered_whole`,
  `test: geometry::a_shape_past_the_step_bound_is_refused`,
  `test: reims-vgpu-c::window::tests::the_window_config_s_ratio`,
  `test: reims-vgpu-c::graphics::tests::refused_display_configs`,
  `test: reims-ctl::vm::a_shape_keeps_its_display_s_window_at_it`,
  `test: reims-ctl::vm::a_shape_past_the_step_bound_is_refused_naming_the_nearest`
- The person's drag takes whole steps at every size it passes through. The
  window's content aspect ratio is the shape's, which leads the drag, and
  its delegate (`windowWillResize:toSize:`) answers each size the drag asks
  with the most whole steps inside it, led by the side the drag moves (a
  side edge by the width, the top or bottom edge by the height, a corner by
  the fewer steps of the two), never fewer than the fewest that reach the
  smallest content, 320 × 200 points, on one side, which is the window's
  smallest. AppKit lays the window out at each size its delegate answers.
  No resize increments: the steps are the delegate's.
  `test: native::macos::shell::a_shaped_window_takes_whole_steps_at_1x_and_2x`,
  `test: native::macos::shape_checks::appkit_drag_takes_whole_steps` (the
  `shape_checks` test drives the delegate of a display's window, never
  ordered on screen, with 400 moves a shape, and checks each layout is the
  delegate's answer, whole steps the image fills),
  `test: geometry::a_drag_takes_whole_steps_alone`,
  `manual` (an on-screen drag of each edge and corner, at 1x and 2x, owed
  to the owner's walk: the window's size in pixels is whole steps at each
  stop, and the guest's mode is the window's pixels)
- Where the system sizes the window without its delegate's say (full
  screen, where the delegate keeps the screen's size, and a zoom or tiling
  that AppKit makes without asking the delegate), the window keeps that
  size, and the guest is offered the largest size of whole steps inside it,
  drawn a guest pixel to a pixel and centred on whole pixels between black
  bars: not drift, as the size is the system's and the image keeps the
  steps. A zoom or tiling that asks the delegate gets whole steps, as a
  drag does. A borderless window, which fills its screen, shows the same.
  A window moved to a screen of another scale takes the most whole steps
  inside its content again, its top left corner kept.
  `test: geometry::a_size_the_system_picks_shows_the_largest_steps_centred`,
  `test: native::macos::shape_checks::appkit_system_size_shows_the_largest_steps_centred`,
  `manual`
- The guest's Displays settings list sizes of the shape alone: the window's
  own pixels first, then the smaller modes at a Mac's fractions of its width
  and the larger mode on a screen above 1x, each the most whole steps inside
  its size, so every mode the guest can choose is of the shape exactly. A
  1920 × 1080 window of 16:9 is offered 1664 × 936, 1504 × 846,
  1440 × 810, 1280 × 720 and 2560 × 1440 after its own.
  `test: reims-vgpu-graphics::display::a_shaped_display_offers_whole_steps_alone`
- A window of a bare shape opens at the largest size of whole steps at most
  1080 pixels high, a guest pixel per host point (16:9 at 1920 × 1080,
  16:10 at 1728 × 1080, 4:3 at 1440 × 1080, 21:9 at 2464 × 1056), shrunk by
  whole steps to fit the screen's visible area less its title bar; given a
  size too (the C API's `mode_width`), at the most whole steps inside it.
  `test: geometry::a_shape_opens_at_its_steps_up_to_1080_rows`,
  `test: native::macos::shell::a_shaped_window_takes_whole_steps_at_1x_and_2x`

## Matching the host's screen

- The guest's mode runs at the refresh rate of the screen the window is on,
  the one the screen is set to (its current mode's): a ProMotion screen
  set to 60 Hz gives the guest 60, not the 120 it offers; where the current
  mode gives no rate, the highest of the screen's modes of its size, else
  60 Hz. With no host screen (as for a VM started from an ssh shell, with no
  window system to reach), 60 Hz. A titled window offers that rate alone.
  On Windows the rate is the one Windows gives the screen's active mode, with
  SDL's fraction where the two agree (59.94 for Windows' 59 or 60): SDL's own
  can be another mode's. Where Windows gives none, or for another size than
  SDL's, it is SDL's.
  The screen is the one the window system says the window is on: the one it
  opens on, then another each time the window system says the window moved
  to another screen, or the screens change, and at no other time. So moving
  a titled window to a screen of another rate reconfigures the guest's
  display once, as moving a borderless one does: the guest is told its modes
  changed, and runs at the new screen's rate from then on. A move to a screen
  of the same rate changes nothing for the guest. A titled window the window
  system shows on another screen than the one it opens for, and that is
  never moved, can keep the rate of the screen it opens for: the rate follows
  only what the window system says, and it may say nothing of a screen it
  chose itself (on Wayland, where the compositor places windows).
  On Linux, while the host has no screen at all, as while its only monitor
  sleeps and drops its link, the window keeps the screen and the size it was
  told last, so the guest is told nothing and keeps a rate chosen in its
  Displays settings; once a screen is back the window follows it again.
  `test: screens::a_screen_runs_at_its_current_mode_s_rate`,
  `test: native::windows::the_active_mode_corrects_a_different_rate_in_both_directions`,
  `test: native::windows::a_missing_active_rate_or_a_changed_size_keeps_the_sdl_rate`,
  `test: native::sdl_thread::ui::a_window_keeps_its_screen_and_layout_while_the_host_has_none`,
  `test: handle::a_window_is_on_the_screen_its_os_last_told`,
  `test: native::sdl_thread::ui::a_titled_window_opens_on_the_screen_its_display_is_told`,
  `test: reims-vgpu::graphics::tests::displays::a_borderless_window_s_display_offers_the_rates_of_the_screen_it_fills`,
  `test: reims-vgpu::graphics::tests::displays::a_titled_window_s_display_offers_the_rate_of_the_screen_it_is_on`,
  `manual` (a VM boot from an ssh shell; a titled window dragged between two
  screens of different rates)
- Where a refresh rate is set (`REIMS_VGPU_WINDOW_REFRESH_RATE`, a VM's
  `reims-ctl set --refresh-rate`), every display offers the guest each of its
  sizes at that one rate and no other, titled or borderless, and its
  refreshes run at it once the guest sets it. A rate above the screen's is
  lowered to the screen's, which the log says as a warning; one the screen's
  rate does not divide judders, as a lower rate the guest picks does
  ("Borderless"). Unset, the display offers what the entries above and below
  say. A guest whose kext was built before the display's rates is offered
  the screen's rate alone.
  `test: env::the_refresh_rate_is_a_positive_number_of_hertz`,
  `test: reims-vgpu-graphics::device::tests::a_display_of_a_set_rate_offers_every_size_at_it_alone`,
  `test: reims-vgpu-graphics::device::tests::a_set_rate_above_the_screen_s_is_lowered_to_it`,
  `test: reims-vgpu-graphics::device::tests::a_firmware_driver_is_offered_the_screen_s_rate_whatever_rate_is_set`,
  `test: reims-vgpu::graphics::tests::displays::a_display_s_screen_passes_on_the_rate_set_for_it`,
  `manual` (a borderless boot on a 120 Hz screen with the rate set to 60, and
  one with it set to 120 on a disk new to the display)

## Borderless

- Each window covers its whole screen, with no title bar. `manual`
- The menu bar and Dock hide while the VM is frontmost, and return when
  another app is. `manual`
- On a screen with a camera housing, the image fits below it.
  `test: geometry::the_image_fits_below_a_camera_housing`
- The window takes keys and clicks as a titled one does. `manual`
- When screens change (rearranged, resized, unplugged), each window re-fills
  its screen, or the main screen when its own is gone. `manual`
- The guest is offered the refresh rates of the screen the window fills, as a
  Mac lists a screen's: each of its sizes at the screen's rate, then again at
  each lower rate the screen lists at its size, more than 0.5 Hz apart, the
  rate nearer the screen's kept of two closer than that, three rates each at
  most with seven sizes. A rate above the screen's own is not offered, as the
  host's screen keeps its mode. When the window fills another screen (it
  moved, or its own is gone), or the screen's modes change, the guest is
  offered that screen's rates. A guest whose kext was built before this is
  offered the screen's rate alone.
  `test: screens::a_screen_s_rates_are_those_of_its_size`,
  `test: reims-vgpu::graphics::tests::displays::a_borderless_window_s_display_offers_the_rates_of_the_screen_it_fills`,
  `test: reims-vgpu-graphics::display::rates_closer_than_the_kexts_tolerance_keep_the_one_nearer_the_screen_s`,
  `manual` (a borderless boot on a screen of two rates or more)
- Where the guest sets a lower rate, its display runs at it: its frames, its
  vertical blanks and the presents answered at them come at that rate, and the
  window draws them on the screen at the screen's own, so a rate that does not
  divide the screen's judders (the screen shows frames for uneven counts of
  its refreshes). Where the screen stops listing the rate, the display runs at
  the screen's again at once, and the guest moves to its default mode.
  `test: reims-vgpu-graphics::device::tests::a_display_s_refreshes_run_at_the_rate_the_guest_set`,
  `manual` (a borderless boot: the guest set to 60 Hz on a 120 Hz screen)

## Pointer

- Absolute: the guest's pointer is where the host's is over the image, and
  it holds at the nearest edge outside the image. On Windows, where SDL
  reports the pointer as a whole pixel and a warp as the point it was
  given, the pointer is the centre of the pixel its point is in, but the
  image's first and last row and column are the guest's first and last at
  any scale: on an image smaller than the guest's mode a pixel shows more
  than one guest pixel, and the image's edges still reach the guest's, and
  a drop's point comes back to the guest pixel it was put over. Windows puts
  a warped pointer on the pixel at its point rounded, so a warp there (a
  drop's end, the pointer let go over the guest's cursor) goes to the
  top-left corner of the pixel its point is in, and the pointer Windows
  reports at the next move is still on the guest pixel it was put over. On
  an X server, XWayland's included, which keeps the pointer on whole pixels,
  a whole position is the centre of its pixel in the same way, the image's
  edges reaching the guest's, and a position with a fraction is the point
  itself; the X server puts a warped pointer on the pixel its point is in,
  so the next move names the guest pixel it was put over. On Wayland the
  pointer is SDL's point as it is.
  `test: geometry::the_pointer_maps_to_the_guest_pixel_under_it`,
  `test: geometry::the_pointer_holds_at_the_nearest_edge`,
  `test: native::sdl_thread::sdl::a_windows_pointer_is_at_the_centre_of_its_pixel`,
  `test: native::sdl_thread::sdl::a_whole_pixel_pointer_reaches_the_guest_s_edges_at_every_downscale`,
  `test: native::sdl_thread::sdl::a_whole_pixel_pointer_at_the_edges_of_an_image_between_bars_stays_on_it`,
  `test: native::sdl_thread::sdl::a_drop_s_point_as_windows_reports_it_maps_back_to_its_guest_pixel`,
  `test: native::sdl_thread::sdl::the_pixel_a_windows_warp_lands_on_maps_back_to_its_guest_pixel`,
  `test: native::sdl_thread::sdl::a_whole_x11_pointer_reaches_the_guest_s_edges_at_every_downscale`,
  `test: native::sdl_thread::sdl::the_pixel_an_x_server_s_warp_lands_on_maps_back_to_its_guest_pixel`,
  `test: native::sdl_thread::sdl::an_x11_position_with_a_fraction_is_the_point_itself`,
  `test: native::sdl_thread::sdl::the_pointer_is_read_by_sdl_s_running_driver`
- Left, right, middle and both side buttons click and drag; a drag ends in
  the guest wherever its button comes up, held at the image's edge outside
  it. `test: geometry::buttons_map_to_the_five_bits`,
  `test: geometry::the_pointer_holds_at_the_nearest_edge`,
  `test: native::macos::input::a_click_in_the_image_is_sent_with_its_button`,
  `test: native::macos::input::a_drag_keeps_going_outside_the_window`
- The click that brings the window forward is sent to the guest, as any
  click is: the view takes the first mouse.
  `test: native::macos::input::the_click_that_makes_the_window_key_is_sent`,
  `manual`
- With several reims-graphics displays, the pointer over a window reaches
  that window's display: moving the host's pointer from one window into
  another moves the guest's cursor onto that window's display, where the
  pointer is, and the pointer then drives the cursor over that display.
  macOS scales the one USB tablet over the display its cursor is on, so the
  window has the guest move its cursor first (`POINTER_OVER`,
  docs/graphics-kext/design.md, "Multiple displays"), and holds the
  pointer's positions over the new display until the guest's cursor is
  there, for at most a second, so none lands on the display the cursor left; a
  button going down or up is sent at once. While an x86-64 guest records or
  shares its screen, macOS hides its cursor on every display and shows it on
  none, so once the guest is told of a crossing, the cursor is taken to be
  on that display: the pointer reaches every display, the one the cursor
  last showed on too, and its positions go on after the crossing's first.
  The cursor is on the display that
  shows its hot spot: the part of its image another display shows over a
  shared edge (an arm64 guest's WindowServer gives each display its part)
  does not count. A drag goes on past an edge where the guest placed another
  display (the next entry).
  `test: reims-vgpu::graphics::tests::displays::a_window_s_pointer_tells_the_guest_its_display_and_waits_for_its_cursor`,
  `test: reims-vgpu-graphics::device::tests::displays::the_pointer_over_another_display_tells_the_guest_once`,
  `test: reims-vgpu-graphics::device::tests::displays::a_crossing_holds_the_pointer_until_the_guest_s_cursor_is_there`,
  `test: reims-vgpu-graphics::device::tests::displays::the_image_over_the_edge_leaves_the_cursor_on_the_display_of_its_hot_spot`,
  `test: reims-vgpu-graphics::device::tests::motion::a_recording_s_hidden_cursor_crosses_to_every_display`,
  `test: reims-vgpu-graphics::device::tests::motion::a_recording_s_owed_crossing_is_carried_out_once_posted`,
  `manual` (a VM with two displays)
- With several reims-graphics displays, a drag (a button held) moving toward
  an edge of the image where the guest placed another display (System
  Settings, Displays, Arrange), within 32 points of it, goes on onto that
  display, as on Linux, so it carries a guest window across. A move with no
  button held stays the window's. The window holds the host's pointer still
  (`CGAssociateMouseAndMouseCursorPosition`) and hides its cursor, and the
  drag's motion, as the host accelerates it, moves the guest's cursor across
  the guest's desktop, onto whichever display it reaches, through that
  display's window, which draws the guest's cursor. The pointer is the
  window's again where it comes back over the window's own display, out of
  reach of that edge, the host's pointer let go there, over the guest's
  cursor. The drag's last button up while away lets the host's pointer go,
  and the window of the display the guest's cursor is on puts it over the
  cursor (`CGWarpMouseCursorPosition`), so the two agree. ⌃⌥⌘, the window
  losing the keyboard or closing lets the host's pointer go where it was
  held. Neither call asks the person for a permission. Where the pointer
  cannot be held still, and with a guest that does not place its displays,
  the drag stays held at the image's edge.
  `test: input::a_drag_at_a_shared_edge_goes_on_past_it_and_its_end_drops_there`,
  `test: native::macos::input::a_drag_past_the_edge_comes_back_or_is_let_go_where_it_was_held`,
  `test: beyond::a_drag_s_end_while_away_tells_the_desktop_once_that_it_dropped`,
  `test: beyond::the_drop_s_point_is_over_the_guest_s_cursor_pixel`,
  `test: handle::a_drop_from_beyond_is_posted_to_the_open_window_alone`,
  `test: reims-vgpu::graphics::tests::displays::a_drag_s_end_past_the_shared_edge_puts_the_host_s_pointer_on_the_guest_s_cursor`,
  `manual` (a VM with two displays: a Finder window dragged across and back,
  display 1 right of display 0 and left of it)
- In a game: while the window is key and the pointer is over the image, once
  the guest has hidden its cursor on every display and kept it hidden for 50
  ms past the hide's first move, which the absolute pointer takes, and has
  answered the device for 50 ms since that move (a guest that stands still
  then, as one under emulation or on a loaded host does, has yet to show a
  cursor the move is to show, so the pointer stays the absolute one until the
  guest goes on; a hide that began within 2 s of a key that types (no
  modifier, Escape or function key, and neither Command nor Control held)
  waits for 1 s of moving and answering, as an emulated guest shows the cursor
  typing hid up to 646 ms into a slow move, so a game that hides the cursor at
  such a key gets the pointer a second of motion later; a hide that began while
  the person shook the pointer to and fro or round, or within 2 s after, waits
  until the shake is over and then as long as after a key, since macOS hides
  its cursor too where it draws a large one for a person who shakes the mouse
  to find it: so a game that hides the pointer right after a hard shake gets
  it about a second later, and its camera turns by the absolute pointer until
  then; a hide while the guest has yet to show the cursor on the display a crossing moves it to counts from
  a second after the crossing began), as a game does that turns its camera by
  the mouse's motion, the pointer drives the guest's own mouse
  (`POINTER_MOTION`, docs/graphics-kext/design.md, "A pointer for games"), so
  the camera turns however far the mouse moves, past the image's edge. Where
  the guest's kext reports where its hidden cursor goes (`HIDDEN_PLACES`: an
  x86-64 guest's), a hide counts only once that hidden cursor has followed the
  absolute pointer to a new place, as a game's does ("The hidden cursor's
  place"); the cursor macOS hides while it records the guest's screen stays
  where it was, so the pointer stays the absolute one through a recording, a
  game in it included. A game's camera turns by the absolute pointer for its
  first moves. Measured on Linux with an x86-64 macOS 26.7.2 guest, moves of
  25 reports 8 ms apart: the pointer drove the guest's mouse on the hide's
  second move, 17 to 381 ms after that move's first report, in 8 games of 8,
  never on its first; a game that shows its cursor and hides it again needs
  two moves again after each hide, where a guest that reports no hidden places
  needs one (the pointer drove its mouse 57 ms after a move's first report, at
  its 8th report). Through a system recording it never drove the guest's
  mouse, and macOS's Screen Sharing hid no cursor, so the pointer stayed the
  absolute one through it too. The hide is the one sign: nothing in the
  guest's kernel tells a game's pointer lock from any other hide (measured on
  an x86-64 26.7.2 guest, potluck job 85480). A cursor hidden until the mouse
  moves, as macOS hides it while text is typed, shows at that first move, so
  the pointer never drives the guest's mouse for it and no move is lost. The
  window holds the host's pointer still
  (`CGAssociateMouseAndMouseCursorPosition`) and hands the guest's mouse its
  unaccelerated motion, the buttons pressed meanwhile and a mouse wheel's
  notches; the guest accelerates the motion once, as its own mouse settings
  say. Once the guest shows its cursor again (the game's menu), the pointer is
  the absolute one again, the host's pointer let go over the guest's cursor
  where it shows on the window's display, else where it was held. A button
  comes up by the route it went down by, so one held across either switch is
  never left down. The title names the release chord, ⌃⌥⌘, while the pointer
  drives the guest's mouse. The release chord, losing the keyboard and closing
  let the pointer go where it was held. The release chord also keeps the
  absolute pointer until the guest next shows its cursor, the window key again
  or not: the way out of a hide that is not a game's, such as macOS's while it
  records the screen of a guest whose kext reports no hidden places (an arm64
  guest's). So a player who presses it mid-game gets the guest's mouse back
  only once the game shows its cursor and hides it again, and switching away
  and back does not bring it back sooner. Losing the keyboard keeps nothing:
  back in the window in a game's hide, the pointer drives the guest's mouse as
  before. A guest that takes nothing for 5 s while the pointer drives its
  mouse has the pointer let go where it was held, so a guest that has stopped
  keeps nobody's mouse; a shorter hitch does not. That hide is then the
  absolute pointer's until the guest shows its cursor, as after the release
  chord. However the lock ends, what the guest was not sent of the motion is
  forgotten, so its cursor stays under the pointer. The log says when each of
  the first ten locks of a run began and ended and why, and the counts how
  many there were (`pointer-locks`), the longest one's time
  (`pointer-lock-max-ns`) and how many a guest that took nothing lost
  (`pointer-lock-unanswered`). On the desktop, and with a guest whose kext
  does not take `POINTER_MOTION` (one built before it, the option ROM,
  Ambrosia's module), the pointer is the absolute one only.
  `test: game::the_guest_s_mouse_is_driven_once_its_cursor_stays_hidden`,
  `test: game::a_hide_a_move_ends_drives_nothing`,
  `test: game::a_new_hide_starts_the_count_over`,
  `test: game::a_guest_that_stands_still_at_the_first_move_gets_no_lock`,
  `test: game::a_guest_that_stops_answering_has_the_pointer_let_go`,
  `test: game::a_hide_typing_began_waits_for_longer`,
  `test: game::a_game_begun_by_a_key_locks_after_the_longer_settle`,
  `test: game::a_hide_in_a_shake_drives_nothing`,
  `test: game::a_game_begun_in_or_after_a_shake_locks_after_the_longer_settle`,
  `test: game::a_hide_no_shake_began_locks_after_the_settle`,
  `test: shake::a_quick_sweep_or_circle_is_a_shake`,
  `test: shake::slow_turns_and_trembling_are_no_shake`,
  `test: shake::a_shake_ends_and_its_hides_with_it`,
  `test: input::a_shaken_pointer_stays_the_tablet_s`,
  `test: input::a_key_that_types_makes_the_hide_after_it_wait`,
  `test: input::a_guest_gone_for_seconds_after_typing_takes_no_pointer`,
  `test: input::a_guest_gone_for_seconds_in_a_lock_gives_the_pointer_back`,
  `test: input::every_end_of_a_lock_ends_the_motion`,
  `test: reims-vgpu-graphics::device::tests::motion::motion_ended_moves_a_guest_that_goes_on_no_further`,
  `test: reims-vgpu-graphics::device::tests::motion::held_back_motion_keeps_its_order_against_clicks_and_the_wheel`,
  `test: reims-vgpu-graphics::device::tests::motion::held_back_motion_goes_with_no_further_move`,
  `test: game::locks_are_counted_and_the_first_logged`,
  `test: game::the_person_s_release_leaves_the_rest_of_that_hide_to_the_tablet`,
  `test: game::moves_go_to_the_guest_s_mouse_until_it_shows_its_cursor`,
  `test: game::a_button_comes_up_by_the_route_it_went_down_by`,
  `test: game::the_wheel_goes_to_the_driven_mouse`,
  `test: game::the_end_and_a_refused_lock_give_the_pointer_back_where_held`,
  `test: input::the_tablet_s_events_are_unchanged_outside_a_game`,
  `test: input::a_hidden_cursor_s_motion_drives_the_guest_s_mouse_until_it_shows`,
  `test: input::a_button_held_across_the_switch_comes_up_by_its_own_route`,
  `test: native::macos::input::letting_go_of_a_game_gives_the_pointer_back_where_it_was_held`,
  `test: input::a_cursor_hidden_until_the_mouse_moves_drives_nothing`,
  `test: native::macos::input::the_release_chord_leaves_the_rest_of_that_hide_to_the_tablet`,
  `test: reims-vgpu::graphics::tests::displays::a_window_s_device_offers_pointer_motion_and_drives_the_guest_s_mouse`,
  `test: reims-vgpu-graphics::device::tests::motion::a_crossing_s_hide_is_not_a_game_s`,
  `test: reims-vgpu-graphics::device::tests::motion::a_guest_that_did_not_take_pointer_motion_gets_none`,
  `test: reims-vgpu-graphics::device::tests::motion::the_cursor_is_hidden_once_every_display_it_sees_hides_it`,
  `test: reims-vgpu-graphics::device::tests::motion::owed_motion_joins_and_a_press_never_does`,
  `test: reims-vgpu-graphics::device::tests::motion::a_mouse_never_fills_the_ring_of_a_guest_that_takes_nothing`,
  `test: reims-vgpu-graphics::device::tests::motion::a_settle_counts_the_time_the_guest_answers`,
  `test: reims-vgpu-graphics::device::tests::motion::a_settle_waits_for_a_guest_that_takes_nothing`,
  `test: reims-vgpu-graphics::device::tests::motion::how_long_the_guest_takes_no_motion_is_counted_from_the_motion`,
  `test: reims-vgpu-graphics::device::tests::motion::a_hide_whose_cursor_follows_the_tablet_is_a_games`,
  `test: reims-vgpu-graphics::device::tests::motion::a_hide_whose_cursor_stays_put_under_the_tablet_is_no_games`,
  `test: reims-vgpu-graphics::device::tests::motion::a_guest_that_reports_no_hidden_places_hides_as_before`,
  `test: reims-vgpu::graphics::tests::displays::a_one_display_window_s_pointer_asks_where_the_hidden_cursor_goes`,
  `manual` (a game, or a probe that hides the cursor and reads its deltas:
  the camera turns past the image's edge; a drag on the desktop lands where
  the pointer is; typing in TextEdit hides the cursor, and the next move
  shows it under the host's pointer, the guest's mouse never driven; the mouse
  shaken over the desktop shows macOS's large pointer, which follows it; in an
  x86-64 guest, the moves during a system recording and a Screen Sharing
  session move the guest's cursor, the guest's mouse never driven)

## Keyboard

- Keys reach the guest by position, so the guest's own layout applies.
  `test: keymap::keys_map_by_position`,
  `test: keymap::fn_and_unknown_codes_have_no_usage`
- On ISO keyboards, the key left of 1 and the key right of left Shift arrive
  as on a real ISO keyboard, and a key goes up as it went down though
  another keyboard was typed on between. `test: keymap::iso_swaps_section_and_grave`,
  `test: native::macos::input::a_key_goes_up_as_it_went_down_across_a_keyboard_change`
- Left and right Shift, Control, Option and Command are told apart.
  `test: keys::left_and_right_modifiers_are_told_apart`,
  `test: keys::a_synthesized_modifier_takes_its_side_from_the_key`
- Caps Lock toggles as on a Mac keyboard, and follows the host's: pressed while
  another of the host's windows has the keyboard, it reaches the guest as the
  window gains the keyboard, or before its next key.
  `test: keys::caps_lock_changed_out_of_sight_needs_a_press`,
  `test: native::macos::input::caps_lock_pressed_elsewhere_reaches_the_guest_with_the_keyboard`,
  `manual`
- Held keys repeat at the guest's own rate; host repeats are dropped.
  `test: keys::host_repeats_are_dropped`,
  `test: native::macos::input::host_repeats_are_dropped_at_the_view`
- No stuck keys: losing focus, the release chord or closing sends a key-up
  for every key still down. `test: keys::release_all_lifts_every_held_key`,
  `test: keys::a_missed_flags_changed_is_made_good`,
  `test: native::macos::input::losing_focus_lifts_every_key_and_button`,
  `test: native::macos::input::the_release_chord_lifts_every_key_and_ends_a_game_s_lock`,
  `test: native::macos::input::closing_lifts_every_key`
- Key-ups under Command reach the guest.
  `test: native::macos::input::key_ups_under_command_reach_the_guest`, `manual`

## The keyboard and the pointer

- Every key goes to the guest while the window is key, ⌘ shortcuts included
  (⌘Q, ⌘W, ⌘V, ⌘A among them) but ⌃⌘F (Native full screen): the application
  takes a ⌘ key from AppKit before its menu sees it. The menu stays in the
  pointer's reach (Quit asks, as Leaving says). With no click and no setting.
  `test: native::macos::input::command_keys_reach_the_guest_not_the_menu`,
  `test: grab::the_keyboard_grab_is_held_with_no_click_but_on_macos`
- The system's own shortcuts stay the host's: ⌘Tab, ⌘Space, Mission
  Control and the screenshot keys. Only an undocumented call turns them off,
  and the window makes none. `manual`
- Nothing holds the host's pointer but a game's lock and a drag gone past
  an edge where the guest placed another display (Pointer): it leaves for the
  bars, the title bar, the menu bar, the Dock and the host's other windows as
  the person moves it, one click elsewhere leaves the window, and the window
  always resizes. The pointer reaches the guest over the image alone, and
  outside it only in a drag, held at the image's edge or gone on past it.
  `test: native::macos::input::the_pointer_is_sent_over_the_image_alone_and_the_chord_alone_lets_go_of_nothing`,
  `test: input::moves_are_sent_where_the_guest_pixel_changes`,
  `test: grab::the_pointer_outside_the_image_is_sent_only_in_a_drag`
- Pressing ⌃⌥⌘ together while a game's lock holds ends it, and while a drag
  has gone past the image's edge lets the drag go, its button still held:
  either way the pointer is let go where it was held. Otherwise its keys are
  the guest's. The title names ⌃⌥⌘ while a game's lock holds, and nothing
  else.
  `test: grab::on_macos_the_chord_ends_a_lock_alone`,
  `test: native::macos::input::the_release_chord_lifts_every_key_and_ends_a_game_s_lock`,
  `test: native::macos::input::a_drag_past_the_edge_comes_back_or_is_let_go_where_it_was_held`,
  `test: grab::the_title_names_the_release_chord_while_something_holds`,
  `test: grab::every_title_is_ascii_but_macos_s_chord`, `manual`

## Scrolling

Where the host takes smooth scrolling (QEMU's reims-graphics-pci), and the
guest's pointing device takes it (vmapple's `usb-vmapple-tablet`):

- Trackpads and the Magic Mouse scroll the guest as far as the host reports,
  event by event, with the gesture's phases and its momentum, so the guest
  scrolls and coasts as the host does.
  `test: native::macos::input::smooth_scrolling_sends_the_gesture_to_its_end`,
  `test: scroll::smooth_scrolling_is_in_256ths_of_a_point`,
  `test: native::macos::input::appkit_phases_are_the_guests`, `manual`
- Horizontal scrolling reaches the guest.
  `test: scroll::smooth_scrolling_is_in_256ths_of_a_point`, `manual`
- On a Mac a mouse wheel scrolls the guest the lines the host gives it,
  accelerated as the host accelerates them, at 10 points a line.
  `test: scroll::smooth_scrolling_is_in_256ths_of_a_point`,
  `test: native::macos::input::the_guest_s_own_devices_take_scrolling_where_they_scroll`,
  `test: reims-vgpu-graphics::device::tests::motion::a_guest_whose_tablet_scrolls_takes_a_wheel_s_notches_alone`
- On Linux and Windows, which give a wheel's notches unaccelerated, they go to
  the mouse of the guest's kext and scroll by the wheel's pace and the guest's
  own scrolling speed setting, gliding, or whole with a modifier key held or
  the pointer captured, as in an x86-64 guest (below). A touchpad's distance and
  a high-resolution wheel's parts of a notch stay with the pointing device. A
  guest whose kext does not take them has them at 10 points a notch.
  `test: reims-vgpu-graphics::device::tests::motion::a_guest_whose_tablet_scrolls_takes_a_wheel_s_notches_alone`,
  `test: reims-vgpu::graphics::tests::displays::a_window_s_device_offers_pointer_motion_and_drives_the_guest_s_mouse`,
  `test: native::sdl_thread::input::the_guest_s_own_devices_take_the_wheel_where_they_scroll`,
  `manual` (an arm64 guest on a Linux host: a wheel turned slowly and fast in
  Safari, then at another scrolling speed in System Settings)
- A gesture that begins over the image scrolls the guest to its end,
  momentum included, wherever the pointer goes meanwhile; one that begins
  over the bars never does. It begins where the pointer is as it first
  scrolls, or where the fingers rested before that while the pointer is
  still there. An end the window never saw (fingers that lifted, a gesture
  that ended, out of its sight) carries nothing over to the next gesture.
  `test: scroll::a_gesture_begun_over_the_image_is_sent_to_its_end`,
  `test: scroll::a_gesture_begun_off_the_image_is_not_sent`,
  `test: scroll::an_end_unseen_leaves_nothing_to_the_next_gesture`,
  `test: scroll::an_event_of_no_phase_goes_where_the_pointer_is`
- The guest gets the physical direction here too.
  `test: scroll::smooth_scrolling_is_in_256ths_of_a_point`

As wheel notches, which the host gets with each event for QEMU's `usb-tablet`
(`test: native::macos::input::smooth_scrolling_sends_the_gesture_to_its_end`):

- A mouse wheel scrolls one guest notch per wheel notch.
  `test: scroll::a_notched_wheel_gives_a_notch_per_line`
- Trackpads and the Magic Mouse scroll one notch per 40 points of movement,
  momentum included, restarting with each new gesture.
  `test: scroll::precise_scrolling_gives_a_notch_per_40_points`,
  `test: scroll::a_new_gesture_restarts_the_count`,
  `test: scroll::a_direction_change_restarts_the_count`
- The guest gets the physical direction, so the guest's own natural
  scrolling setting decides it, not the host's.
  `test: scroll::the_guest_gets_the_physical_direction`

On an x86-64 guest whose kext has its own mouse up (docs/graphics-kext/design.md,
"Scrolling"), every scroll over the image goes to that mouse, on every host,
and QEMU's `usb-tablet`, which has no sideways wheel, gets none of it:

- A mouse wheel's notch glides, up, down and sideways: it scrolls the lines
  macOS gives a notch at the wheel's pace and the guest's own scrolling speed
  setting, as before, but over a few of the guest's frames, the first with the
  notch itself. A notch macOS gives a line or less, as slow turning does,
  goes in one. Notches that follow each other add up to an even scroll. A
  turn back, a key, a button and a captured pointer end it at once.
  `test: native::sdl_thread::input::the_guest_s_own_devices_take_the_wheel_where_they_scroll`,
  `test: native::sdl_thread::input::a_modifier_keeps_a_notch_whole_and_a_press_ends_a_glide`,
  `test: native::macos::input::the_guest_s_own_devices_take_scrolling_where_they_scroll`,
  `test: reims-vgpu-graphics::device::tests::motion::scrolling_goes_to_the_devices_the_guest_names`,
  `test: reims-vgpu-graphics::device::tests::motion::a_guest_that_glides_gets_the_glide`,
  `test: reims-vgpu-graphics::device::tests::motion::a_press_ends_a_glide_once`,
  `manual` (`make -C guest test` runs the glide's own test,
  `guest/kext/tests/scroll_glide_test.cpp`; an x86-64 guest on a Linux host:
  a scroll and a sideways one in Finder and Safari)
- A notch turned with a modifier key held (Shift, Control, Option or Command)
  stays whole, one of the guest's wheel events a notch, for the apps that
  give it a meaning of its own, such as a zoom. A captured pointer's wheel is
  whole notches too, a high-resolution wheel's once their parts add up to one.
  `test: native::sdl_thread::input::a_notch_in_parts_is_one_notch_in_a_game`,
  `test: native::sdl_thread::input::a_modifier_keeps_a_notch_whole_and_a_press_ends_a_glide`
- A touchpad, and a Mac's precise scrolling with its coasting, scroll the
  kext's precise scroller beside the mouse: continuous, precise scrolling in
  points, as far as the host reports and unaccelerated, sideways too, in whole
  points, the rest carried on to the next event. An app that counts lines, as
  Terminal does for `less` and `vim`, gets about one per 10 points. A
  high-resolution wheel's parts of a notch scroll the same way.
  `test: reims-vgpu-graphics::device::tests::motion::scrolling_goes_to_the_devices_the_guest_names`,
  `test: native::sdl_thread::input::the_guest_s_own_devices_take_the_wheel_where_they_scroll`,
  `test: native::sdl_thread::input::whole_lines_among_a_touchpad_s_parts_are_its_distance`,
  `test: native::macos::input::the_guest_s_own_devices_take_scrolling_where_they_scroll`,
  `manual` (a touchpad on a Linux host)
- On a Mac, and on Linux under Wayland or on an X server whose touchpad is on
  libinput, the guest gets a touchpad's gesture as it begins, goes on and
  ends, so a page stretches past its edge and springs back. A Mac's own
  momentum follows it. Linux's window systems send none, so the guest coasts
  on from the speed the fingers lifted at, until a key, a button, another
  scroll or a captured pointer ends it; fingers that had stopped leave
  nothing to coast, nor does a pointer that left the window before they
  lifted, which ends the gesture. On an X server a touchpad that has not said
  yet that its fingers lift has its gesture ended by a second without a
  scroll. A sideways gesture that the guest's trackpad doesn't take (below)
  moves pages and coasts, but the guest gets it as no gesture, so a page
  doesn't stretch sideways and a browser doesn't go back. Through XWayland, on
  an X server's other touchpad drivers and on a Windows without the touchpad's
  calls the guest's scrolling is the distance alone, Windows' own coasting included (docs/known-issues.md; design.md,
  "Scrolling", has each host's source). On an X server this is read from the
  code: no touchpad has been tried there.
  `test: native::linux::fingers::the_fingers_lift_once_all_they_scrolled_has_stopped`,
  `test: native::linux::fingers::fingers_that_scroll_again_have_not_lifted`,
  `test: native::linux::fingers::a_pointer_that_left_leaves_no_gesture_behind`,
  `test: native::linux::x11_fingers::an_event_of_no_distance_is_the_fingers_lift`,
  `test: native::linux::x11_fingers::a_wheel_has_no_fingers_and_ends_a_touchpad_s_gesture`,
  `test: native::linux::x11_fingers::a_gesture_whose_lift_never_comes_ends_by_itself`,
  `test: native::sdl_thread::input::a_touchpad_s_gesture_begins_goes_on_and_ends_with_its_speed`,
  `test: native::sdl_thread::input::a_pointer_that_leaves_ends_the_gesture`,
  `test: native::sdl_thread::input::a_gesture_that_stopped_does_not_coast`,
  `test: native::sdl_thread::input::a_press_as_the_fingers_lift_leaves_nothing_to_coast`,
  `test: reims-vgpu-graphics::device::tests::motion::a_gesture_coasts_only_where_the_guest_takes_phases`,
  `test: reims-vgpu::graphics::tests::displays::a_window_s_device_offers_pointer_motion_and_drives_the_guest_s_mouse`,
  `manual` (a touchpad on a Linux host)
- On Windows 11, where it gives a window a precision touchpad's gestures, the
  fingers of one that began over the image go on a trackpad of the guest's own,
  and macOS makes of them what the guest's Trackpad settings say: scrolling that
  stretches past a page's edge and coasts, a pinch, a twist, and a sideways
  swipe back and forward.
  They stay on it to the gesture's end, wherever the pointer goes. A finger that
  touches the touchpad as the guest coasts stops it. A drag's beginning, the
  window's move or resize, and its end lift them. One finger, a tap and a click
  stay Windows', and move and click the guest's pointer as before. A gesture off
  the image, over a guest without such a trackpad, or while a game has the
  pointer, and the first on a touchpad plugged in while the window is open, stay
  Windows' and scroll as before.
  `test: native::sdl_thread::input::a_gesture_over_the_image_is_the_guest_s_trackpad_s`,
  `test: native::sdl_thread::input::no_finger_stays_on_the_guest_s_trackpad`,
  `test: native::sdl_thread::input::a_finger_stops_what_the_guest_coasts`,
  `test: touch::a_gesture_goes_as_far_in_the_guest`,
  `test: touch::a_gesture_begins_as_near_the_guest_s_edge`,
  `test: touch::a_finger_alone_is_no_gesture`,
  `test: touch::a_gesture_coasts_as_long_as_the_guest_does`,
  `test: reims-vgpu-graphics::device::tests::motion::fingers_go_to_a_guest_with_a_trackpad_alone`,
  `test: reims-vgpu-graphics::device::tests::motion::owed_fingers_keep_every_touch_and_lift`,
  `manual` (`make -C guest test` runs the kext's own test,
  `guest/kext/tests/trackpad_test.cpp`; an x86-64 guest on a Windows host: a
  pinch and a swipe in Safari)
- Such a gesture of three fingers or four goes to the guest's trackpad too, so macOS opens Mission
  Control and changes spaces by it, wherever the pointer is, while the guest gets the shell's keys:
  from the window's gaining the keyboard until the release chord or another program's window comes in
  front. Windows' shell does nothing of it then. Its taps stay Windows'.
  `test: native::sdl_thread::input::the_shell_s_gestures_follow_the_shell_s_keys`, `manual` (an
  x86-64 guest on a Windows host: three fingers up open Mission Control, and Task View after the
  release chord)
- Under Wayland, where the compositor passes on a swipe of three fingers or four, one that begins over
  the image is as many on the guest's trackpad, while the guest gets the shell's keys, for Mission
  Control and spaces. It lifts them with the host's, or as the window loses the keyboard or gives the
  shell's keys back. On GNOME, whose shell acts on such swipes over any window, the window doesn't ask
  for them. A finger more or less ends the gesture under way, of two fingers too, before the next one
  begins. Sway passes swipes on: 1.10 and 1.12, with nothing in `XDG_CURRENT_DESKTOP` and gestures
  played to it, open and close Mission Control in macOS 15.8.5. On a laptop's own touchpad, on Sway
  1.10, a user's guest got none of these, no pinch and no sideways swipe, for a cause not found.
  `test: native::sdl_thread::input::a_swipe_is_as_many_fingers_on_the_guest_s_trackpad`,
  `test: native::sdl_thread::input::a_swipe_that_is_not_the_guest_s_leaves_its_trackpad_alone`,
  `test: native::sdl_thread::input::a_swipe_ends_with_the_shell_s_keys`,
  `test: native::sdl_thread::input::a_third_finger_ends_the_gesture_of_two`,
  `test: native::sdl_thread::input::a_finger_less_ends_the_swipe`,
  `test: native::linux::fingers::a_swipe_is_told_to_its_end`,
  `test: native::linux::fingers::a_shell_s_swipes_are_not_asked_for`,
  `test: native::linux::gestures::gnome_s_swipes_are_its_shell_s`, `manual` (a touchpad on a Linux
  host)
- On Linux, under Wayland and on an X server that tells of a touchpad's pinch, one that begins over
  the image is two fingers on the same trackpad of the guest's, as far apart as the host's have come,
  so apps zoom by it. Under Wayland they turn around each other as far as the host's too.
  `test: native::sdl_thread::input::a_pinch_over_the_image_is_two_fingers_on_the_guest_s_trackpad`,
  `test: native::sdl_thread::input::a_pinch_that_turns_turns_the_guest_s_fingers`,
  `test: native::linux::fingers::a_compositor_s_events_are_heard`,
  `test: touch::a_pinch_s_fingers_stay_on_the_trackpad`, `manual` (a touchpad on a Linux host)
- Under Wayland, where the compositor says that fingers came to rest on the touchpad, they stop what
  the guest coasts from the last swipe, on its scroller or its trackpad.
  `test: native::sdl_thread::input::fingers_that_rest_stop_what_the_guest_coasts`,
  `test: native::linux::fingers::a_compositor_s_events_are_heard`,
  `test: native::linux::fingers::a_compositor_with_no_hold_is_asked_for_none`, `manual` (a touchpad on
  a Linux host)
- On Linux, under Wayland and on an X server whose touchpad is on libinput, a swipe of two fingers that
  begins over the image and more sideways than up or down is two fingers on that trackpad too, which go
  as far as the host's until they lift, so a browser follows it back and forward, and the guest coasts
  by itself. It scrolls nothing beside that, also where the window ends it before the fingers lift, as
  a question or the loss of the keyboard does. In an arm64 guest, which has no precise scroller, a swipe
  that begins up or down goes there as well, so pages stretch and coast. In an x86-64 guest that one
  stays the scroller's, as by the trackpad a slow swipe would scroll half as far. A sideways swipe
  scrolls as before in a guest with no trackpad, or that has not heard of the touchpad yet. Played to
  Sway 1.10, such swipes go back and forward in macOS 15.8.5's Safari.
  `test: native::sdl_thread::input::a_sideways_swipe_is_two_fingers_on_the_guest_s_trackpad_and_no_scroll`,
  `test: native::sdl_thread::input::a_swipe_s_fingers_go_the_hand_s_way`,
  `test: native::sdl_thread::input::a_sideways_swipe_scrolls_where_the_guest_can_t_have_its_fingers`,
  `test: native::sdl_thread::input::a_swipe_the_window_ended_stays_ended_until_the_fingers_lift`,
  `test: native::sdl_thread::input::no_movement_reaches_both_the_tablet_and_the_trackpad`,
  `test: native::linux::fingers::a_lift_says_how_long_after_the_last_scroll_it_came`,
  `test: touch::a_row_s_fingers_go_as_far_as_the_hand`, `manual` (a touchpad on a Linux host)
- The log, at info, says once which of a touchpad's gestures the Wayland compositor tells the window of
  (`the compositor's touchpad gestures: …`), and once for each kind of gesture whether it went to the
  guest's trackpad, or why it did not (`the touchpad: …`).
  `test: native::linux::fingers::the_log_says_which_gestures_are_heard`,
  `test: touch::each_outcome_of_a_gesture_is_told_once`
- On a Mac, a pinch and a twist that begin over the image are two fingers on the same trackpad, as far
  apart and as far around each other as the Mac's have come, also where the pointer leaves the image.
  Scrolling up and down goes to the guest's tablet as before. The window losing the keyboard lifts them.
  `test: native::macos::input::a_pinch_and_a_twist_are_the_guest_s_trackpad_s`,
  `test: native::macos::input::the_guest_hears_of_a_trackpad_by_its_fingers`,
  `test: native::macos::view::the_view_takes_the_trackpad_s_events`,
  `test: touch::a_pinch_and_a_twist_are_one_gesture`,
  `test: touch::turned_fingers_stay_on_the_trackpad`, `manual` (a trackpad on a Mac)
- On a Mac, a swipe of two fingers that begins over the image and more sideways than up or down is the
  fingers' own on that trackpad, so a browser follows it back and forward, and the guest coasts by
  itself, until a finger touches the Mac's trackpad. It scrolls nothing beside that. With a finger
  more or less, the lift, or the window's loss of the keyboard, the fingers leave the guest's trackpad.
  Where the guest has none, or the Mac doesn't tell where the fingers are, the swipe scrolls as before.
  `test: native::macos::input::a_sideways_swipe_is_the_guest_s_fingers_and_no_scroll`,
  `test: native::macos::input::a_sideways_swipe_scrolls_where_the_guest_can_t_have_its_fingers`,
  `test: native::macos::input::a_swipe_leaves_no_finger_on_the_guest_s_trackpad`,
  `test: native::macos::input::a_finger_stops_what_the_guest_coasts_from_a_swipe`,
  `test: native::macos::view::the_view_takes_the_trackpad_s_events`,
  `test: touch::a_mac_s_finger_is_where_its_trackpad_has_it`, `manual` (a trackpad on a Mac)
- The guest has that trackpad, and its settings a Trackpad page, only where the
  host has a touchpad: a precision touchpad on Windows, on Linux one that has scrolled, pinched
  or swiped over the window, and on a Mac one that fingers rested on, pinched or twisted on there.
  `test: native::sdl_thread::input::the_guest_hears_once_of_the_host_s_touchpad`,
  `test: reims-vgpu-graphics::device::tests::motion::a_host_s_touchpad_has_the_guest_make_its_trackpad`
- Where the scroller is not up, a touchpad turns the mouse's wheel one notch
  per 10 points instead, counted the same way.
  `test: reims-vgpu-graphics::device::tests::motion::a_mouse_alone_gets_a_notch_per_10_points`

## Cursor

- Over the image, the host's cursor takes the guest's shape and hot spot, at
  the size the guest draws it, scaling with the window.
  `test: geometry::the_cursor_scales_with_the_image`,
  `test: native::macos::cursor::the_cursor_is_the_glyph_at_the_images_scale`
- It hides when the guest hides its cursor.
  `test: native::macos::cursor::a_hidden_guest_cursor_is_invisible`, `manual`
- Where the guest's cursor position changes with no pointer move of the
  window's in the second before (a mouse passed through to the guest with
  QEMU's `usb-host`, which the host's pointer never sees, or the guest placing
  its own), the window draws the guest's cursor into the image where the guest
  puts it, at the image's scale and clipped to it, and the host's cursor is
  invisible over the image. A show, a hide or a glyph change that leaves the
  cursor where it was moves nothing. The window's next pointer move gives the
  cursor back to the host's pointer. The cursor's changes alone are drawn at
  most once a refresh of the window's screen: several inside one refresh are
  drawn once, where the guest last put the cursor, at most a refresh after
  the window's last draw, and a frame drawn meanwhile shows it there at once.
  `test: handle::the_guest_leads_its_cursor_when_nothing_of_the_window_s_moved_it`,
  `test: handle::a_cursor_the_guest_moves_on_its_own_is_the_window_s_to_draw`,
  `test: pace::the_cursor_is_drawn_at_most_once_a_refresh`,
  `test: surface::guest_cursor_moves_inside_one_refresh_are_drawn_once`,
  `test: reims-vgpu::graphics::tests::the_window_draws_the_cursor_the_guest_moves_on_its_own`,
  `test: reims-vgpu::graphics::sink::the_guest_s_cursor_is_drawn_over_the_frame_in_a_pass_of_its_own`,
  `test: reims-vgpu::graphics::sink::on_vulkan_the_cursor_s_pass_blends_the_glyph_over_the_frame`,
  `manual`
- Over the bars and the title bar, it is the host's arrow. `manual`

## Leaving

- Closing any window (its close button), or Quit (the application menu's Quit
  or the Dock's; ⌘Q is the guest's), first lets every key and button go and
  ends a game's lock, the key-ups reaching
  the guest, then asks in an alert, a sheet on the window, which comes
  forward: "Turn off the VM?", "The VM turns off at once, as if its power
  were cut. Unsaved work in it is lost.", with Turn Off, marked
  destructive, and Cancel, the default. Turn Off powers the VM off, and
  QEMU exits cleanly. Cancel leaves the window and the VM running, nothing
  held in the guest, and the input goes on as before. Quit asks once for every
  window. A close while the question is up adds none; once Turn Off is
  chosen, a later close asks nothing for 10 s. No question where the close would
  end nothing (the host gave no close callback) or where the VM is already
  ending (the guest shut down, QEMU quitting, reims-ctl stop): the display's
  release closes the window, and takes an open question's sheet off first.
  While the VM is being saved (`reims-ctl suspend`), where its end would
  lose the save and the VM, a close asks nothing and says instead "The VM
  is being saved", "It turns off by itself once it is saved. What is open in
  it is kept.", with OK alone; a Turn Off chosen in a question already open
  says that too, and ends nothing. Where the save fails, the next close asks
  again, also after a Turn Off chosen just before the save.
  `test: close::a_close_asks_only_where_the_host_would_hear_of_it`,
  `test: close::only_turn_off_tells_the_host`,
  `test: close::a_save_under_way_is_never_ended`,
  `test: close::a_failed_save_forgets_the_turn_off_chosen_before_it`,
  `test: close::a_close_says_the_vm_is_being_saved`,
  `test: native::macos::input::a_cancelled_close_leaves_nothing_held_and_the_input_goes_on`,
  `manual` (the sheet, its words and buttons; Cancel, then Turn Off)
- The VM keeps full speed with its windows hidden or minimised (no App Nap).
  `manual`
- `screendump` keeps working with windows open. `manual`

## On Linux

The window is SDL3's, on Wayland or X11, drawn through Vulkan on the
runtime's own device. The switches above apply, and `resolution=` too.

- Opening: QEMU run with `-display none` opens one window per guest display,
  as on macOS. SDL runs on a thread of the library's own, `reims-vgpu.ui`:
  QEMU's main thread is never taken or waited on, and the window callbacks
  run on that thread, one at a time. SDL installs no signal handlers, so
  Ctrl+C in QEMU's terminal ends QEMU as before. Without a Wayland
  compositor or an X server, no window opens, the guest runs headless, and
  the reason is logged once.
  `test: winsys::a_session_with_no_window_system_opens_no_window`,
  `test: native::sdl_thread::ui::sdl_s_video_does_not_start_where_the_session_has_no_window_system`,
  `manual`
- The window system: once, before the first window opens, its GPU is asked
  whether it presents to a window of the session's Wayland compositor, and
  where it does not, to one of its X server: a window made for the question
  and never shown (a `wl_surface` with no role, an unmapped X window), of
  which a Vulkan surface is made and asked what the window's swapchain asks
  (surface support for its queue family, and the swapchain's format), then
  destroyed with the window and its connection, whatever the answer. The X
  window is not mapped for the question: KWin shows no X window while every
  screen is off, and a bound on its showing refused the X route on a
  blanked screen (jobs 87158, 87192), where SDL's window opens
  once a screen comes on.
  Vulkan's per-platform question, which names no window, is not asked: a
  laptop's NVIDIA GPU beside the Intel GPU KWin composites on, in a user's
  reports, answered it yes for Wayland and no for the window's own surface,
  and its window stayed empty. Where it presents to the compositor's window
  with the newest frame (MAILBOX or FIFO_LATEST_READY), and the compositor
  draws title bars (xdg-decoration), the windows open through Wayland, also
  where the compositor has no fifo-v1 (sway 1.10), so a touchpad's gestures
  reach the guest there. Otherwise SDL picks as it does on its own (Wayland,
  or XWayland where the compositor has no fifo-v1): with FIFO alone, as a FIFO
  present may wait there for a window that is not shown, and with no title
  bars, as on an older GNOME, which draws them on XWayland's windows. Where it
  does not present to the compositor's window, the windows open
  through X11, XWayland's under a Wayland compositor, where it presents to
  the X server's window (that laptop). Where it presents to neither, no
  window opens, the guest runs headless, and QEMU's stderr says so in a
  `reims-vgpu: no window:` line ("this GPU cannot show a window on this
  desktop"): a window it does not present to would stay empty, and on
  Wayland would never appear, its task bar entry alone showing. SDL's own
  `SDL_VIDEO_DRIVER` still names its driver over the choice. One log line
  gives each answer, why each no, and the route taken.
  `test: winsys::the_window_opens_through_a_window_system_its_gpu_presents_to`,
  `test: winsys::a_compositor_without_fifo_v1_gets_the_window_where_no_present_waits_for_it`,
  `test: winsys::a_gpu_presenting_to_x11_alone_opens_its_window_through_x11`,
  `test: reims-vgpu-vulkan::rt_platform::swapchain::a_device_whose_queue_family_a_wayland_surface_refuses_presents_to_x11_windows_alone`,
  `manual` (a window through X11 on an NVIDIA GPU beside the compositor's; on
  sway 1.10 with XWayland, a window with app ID `reims-vgpu`, not an X11 one)
- On an X11 screen of 30 bits (`DefaultDepth 30`) the window opens too, and is
  drawn at 10 bits a channel, the one format such a screen's window takes.
  `test: reims-vgpu-vulkan::swapchain::a_surface_of_10_bits_alone_is_drawn_into_at_10_bits`,
  `test: reims-vgpu-vulkan::rt_platform::swapchain::rt_takes_a_drawable_of_each_format_a_window_has_on_vulkan`,
  `test: reims-vgpu::graphics::sink::on_vulkan_a_drawable_of_10_bits_a_channel_takes_the_frame_s_colours`
- The title, the first size (a guest point per host point, shrunk to fit
  the screen less 48 points for the title bar and a panel, on whole pixels)
  and the screen a display opens on are as above. The size is asked for in
  SDL's sizes: points on Wayland, and on X11 pixels, the desktop's content
  scale of them to the point, so an X11 desktop at 200% does not open the
  window at half its size. The size is made smaller to the largest that
  comes to a multiple of 16 pixels wide and an even number high, the steps
  of the guest's modes, as SDL rounds it: on Wayland the points times the
  scale in 120ths, rounded half away from zero (at a fractional scale such
  as 2.1, about one size in 16 comes to a multiple of 16 pixels); on X11
  the pixels themselves. SDL takes no resize increments, so a window the
  person resizes, or the compositor sizes otherwise, shows the guest's mode
  beside up to 15 columns and a row of black (on a Windows host only a
  maximized, full-screen, borderless or snapped one: "A resize's end",
  below).
  `test: sdl::units::a_window_opens_a_multiple_of_16_pixels_wide_at_fractional_scales`,
  `test: handle::a_window_s_title_is_reims_vgpu_and_its_port`,
  `test: geometry::a_new_window_shows_a_guest_point_per_host_point`,
  `test: sdl::units::a_window_opens_a_guest_point_per_host_point_in_sdl_s_sizes`,
  `test: screens::display_i_opens_on_screen_i`, `manual` (X11 at a content
  scale above 1 among them)
- The task bar shows reims-vgpu's icon, the icon on its navy plate, 256
  pixels, the plate filling it, which SDL's window takes before it shows.
  On X11 it is the window's `_NET_WM_ICON`. On Wayland SDL gives it to the
  compositor through xdg-toplevel-icon-v1 where the compositor has it;
  where it does not, the compositor has only the window's app ID,
  `reims-vgpu`, whose desktop entry reims-ctl writes with the icon theme's
  `computer`. On a Windows host it is the window's icon (`WM_SETICON`), which the
  taskbar and the title bar show. Where SDL refuses it, a debug line says
  why and the window opens without it.
  `test: icon::the_icon_decodes_at_its_size`, `manual` (the task bar on a
  boot: KWin on Wayland and through XWayland, and a Windows host)
- On X11 and a Windows host a titled window that would open exactly over
  another of the VM's opens 24 points right and down of it, as on macOS, but
  keeps its size: one as large as the screen can pass its edge by that much.
  `test: sdl::units::windows_on_one_screen_open_apart`, `manual` (two displays
  on one screen, on X11 and on a Windows host)
- Wayland lets no client place a windowed window: the compositor does.
  Borderless windows fill the screen named, over its panels. At a
  fractional scale a borderless window is the compositor's points for the
  screen rounded to whole points, so its pixels can pass the screen's by one
  (3841 × 2161 on a 3840 × 2160 screen at 2.1); the reims-graphics guest is
  offered the screen's own 3840 × 2160 (above). `manual`
- A borderless window's screen that SDL lists no rate of but its current one
  (on Wayland SDL keeps a screen's current mode alone) takes the rates its
  DRM connector lists at the screen's size ("Borderless", above). Each
  card's connectors are read as the compositor's last probe left them, with
  no new probe, and the one connected connector that lists the screen's size
  within 0.5 Hz of its rate is the screen's. At a fractional scale the size
  is the screen's own, not its whole points at the scale (2560 × 1441 for a
  2560 × 1440 screen at 1.5), and on a screen turned a quarter it is the
  connector's the other way round. Where none does, two do (two
  screens of one model at one mode), or a card cannot be opened or read, the
  guest is offered the screen's rate alone; a card whose driver sets no modes
  has no connectors, and is passed over. A card the kernel keeps no connected
  screen of is not opened, so a second GPU that sleeps is not woken for it.
  `test: native::linux::connectors::a_screen_takes_the_rates_of_the_one_connector_listing_its_mode`,
  `test: native::linux::connectors::two_connectors_listing_the_mode_or_none_give_no_rates`,
  `test: native::linux::connectors::a_card_that_sets_no_modes_has_no_connectors`,
  `test: native::linux::connectors::a_card_with_no_connected_connector_is_not_opened`,
  `test: native::linux::connectors::a_turned_screen_takes_its_connector_s_rates`,
  `test: native::sdl_thread::sdl::a_screen_is_turned_where_it_lies_and_its_panel_stands_or_the_other_way`,
  `test: native::sdl_thread::ui::a_scaled_screen_is_the_size_of_its_own_mode`,
  `test: native::sdl_thread::ui::a_screen_whose_own_mode_sdl_does_not_list_is_its_current_mode_s_size`,
  `manual` (a borderless boot on Wayland on a screen of two rates, at a
  scale of 1 and a fractional one)
- Ctrl+Alt+Enter (either Ctrl, Alt and Enter, with no Shift or Super) takes
  the window into full screen and out of it, on Wayland, X11 and a Windows
  host. Full screen is what a borderless window has: the window covers its
  screen with no title bar, keeps the keyboard grab, and the guest is offered
  the screen's size and the rates it lists. Out of it, the window is a titled
  one again, at the size and, on X11 and Windows, the place it had, and the
  guest is offered that size at the screen's rate; a window that opened
  borderless leaves for the size a titled one opens at. The chord goes by
  what the window system has the window in, so it also takes out a window
  the desktop's own menu or shortcut made full screen, and that one's guest
  is offered the screen's rates too. The Enter never reaches the guest; Ctrl
  and Alt do, and come up as they are let go, or as the window loses the
  keyboard. Two windows on one screen: the second to go full screen
  minimizes the first. macOS's window has the green button and ⌃⌘F instead.
  `test: grab::ctrl_alt_enter_alone_is_the_full_screen_chord`,
  `test: native::sdl_thread::input::the_full_screen_chord_leaves_nothing_of_its_enter_in_the_guest`,
  `test: native::sdl_thread::input::any_other_enter_is_the_guest_s`,
  `test: native::sdl_thread::ui::the_full_screen_chord_takes_the_window_in_and_out_again`,
  `test: handle::a_window_is_on_the_screen_its_os_last_told`,
  `manual` (KDE and GNOME on Wayland, X11 and a Windows host, titled,
  borderless and with a shape: the chord in and out twice, the guest's
  resolution following and no key left down in the guest)
- On a Windows host a borderless or full-screen window is SDL's full screen,
  and it tells the shell so (`ITaskbarList2::MarkFullscreenWindow`) from when
  it is full screen until it leaves it or hides at the display's end: a
  taskbar set to hide itself stays down while the window is active, with the
  pointer at the screen's bottom edge too. Where Windows refuses the mark,
  that is logged and the window opens as before. `manual` (a Windows host
  with the taskbar set to hide itself)
- The host's screens are SDL's: the primary first, then top to bottom and
  left to right, each at its scale (fractional ones included) and the
  refresh rate it is set to (its current mode's, as above); a change of
  screens lays every window out again. `manual`
- The picture: one GPU pass from the guest's frame into the swapchain's
  image, with the display's gamma and colour matrix, in sRGB, always a draw,
  which scales a smaller mode to fill the window, as above; the window makes no
  copy of it where the compositor composites on the guest's GPU.
  Where it composites on another GPU (a GPU in an eGPU enclosure or an x4
  slot beside the screen's), the swapchain is still the guest's GPU's, and
  each image presented crosses to the compositor's GPU through the window
  system, once a present (an RTX 3090 on PCIe 3.0 x4 spends 16.4 ms of its
  link on a 3648 × 2039 present; reims-vgpu-vulkan's `swapchain`). `manual`
- On a Windows host whose GPU driver copies a Vulkan window's frames into
  the window (Intel's does), the frames go through Direct3D 11 instead on a
  screen of 60 Hz or less: the desktop then shows them with no draw of its
  own, a refresh sooner (measured on one Intel GPU at 60 Hz). On a faster
  screen, and on one whose rate Windows does not tell, the window stays with
  Vulkan's swapchain on every GPU, as nothing is measured there and people
  with a fast screen said that the pointer and a still desktop were less
  smooth through Direct3D; why is inferred, not proven. A window that goes to
  a screen of the other kind, or whose screen changes its rate, changes its
  way with it, once. The
  driver is asked once a process, as the first window opens, by two windows
  of 64 pixels left of every screen, which take no focus and no place in
  the taskbar; the window shows through Vulkan until the answer, and where
  Direct3D fails, at its start or at any frame, from then on. Where the
  answer cannot be read, as with the screen asleep, the window goes on
  through Vulkan, and the driver is asked again as the screen wakes and
  each time the window is shown again, gets the keyboard or changes its
  size: in a Remote Desktop session too, where the answer may never be
  readable, and the window then stays with Vulkan. The log says which way
  the frames go, with the screen's rate where that decides.
  `manual`,
  `test: reims-vgpu-vulkan::rt_platform::screen_rate::a_window_goes_through_direct3d_on_a_screen_of_60_hz_or_less_alone`,
  `test: reims-vgpu-vulkan::rt_platform::screen_rate::a_window_follows_its_screen_with_no_ask_at_a_draw`,
  `test: reims-vgpu-vulkan::rt_platform::direct_window::a_window_s_frames_end_as_its_screen_s_way_changes_on_vulkan`,
  `test: native::sdl_thread::ui::a_window_keeps_its_screen_and_layout_while_the_host_has_none`,
  `test: reims-vgpu-vulkan::rt_platform::direct_window::asks::a_driver_that_could_not_be_read_is_asked_again_as_the_screen_wakes_on_vulkan`,
  `test: reims-vgpu-vulkan::rt_platform::direct_window::a_window_s_frames_go_through_direct3d_on_vulkan`,
  `test: reims-vgpu-vulkan::rt_platform::direct_window::a_failed_present_sends_the_windows_back_to_the_swapchain_on_vulkan`,
  `test: reims-vgpu-vulkan::rt_platform::direct_window::asks::the_driver_is_asked_beside_the_screens_with_no_focus_taken_on_vulkan`
- Until the guest's desktop first shows through its GPU driver, and after it
  goes (the firmware's and the boot's screens, and an x86-64 guest's
  installer and Recovery, which macOS draws there without the GPU), the
  guest's screen is drawn again only once the guest has changed it, and at
  most 60 times a second whatever the screen's refresh rate, as on macOS
  (The picture). On a Windows host, where QEMU cannot tell what the guest
  changed, it is drawn that often whether or not the guest changed it.
  `test: reims-vgpu-graphics::device::tests::redraws::a_host_that_cannot_tell_has_the_scanout_redrawn_60_times_a_second`
- It never tears and never makes the guest wait: MAILBOX with at least four
  images where the compositor offers it, else FIFO_LATEST_READY with as many
  where the GPU's driver and the compositor both have it (not on Windows for
  now), else FIFO; the
  render thread alone waits for an image, and a window the compositor stops
  showing slows only its own drawing. With FIFO, where the GPU's driver tells when a present
  shows, two frames at most wait behind the one on the screen, and one once
  the screen has shown 16 s of frames in step; a frame shown late has two
  wait again. While the screen shows none of them, no more are presented,
  so none is held with the guest's work behind it. Until the driver has
  told of a first frame shown, the window waits for none, and on macOS it
  never does. Through Direct3D, on Windows, one frame at most waits, and
  where a frame's draw takes more than half a refresh, as on a GPU the
  guest keeps full, the ones after it are drawn meanwhile and shown in
  turn, so that the window shows every frame the guest makes there.
  `manual`,
  `test: reims-vgpu-vulkan::rt_platform::direct_window::a_frame_drawn_ahead_of_its_turn_has_the_other_texture_on_vulkan`,
  `test: reims-vgpu-vulkan::swapchain::mailbox_is_taken_where_offered_then_fifo_latest_ready_then_fifo`,
  `test: reims-vgpu-vulkan::rt_platform::swapchain::a_window_presents_with_fifo_latest_ready_on_vulkan`,
  `test: reims-vgpu-vulkan::rt_platform::device::no_device_on_windows_is_opened_with_fifo_latest_ready`,
  `test: reims-vgpu-vulkan::swapchain::a_window_s_draws_take_turns_with_fifo_and_not_on_macos`,
  `test: reims-vgpu-vulkan::swapchain::a_fifo_window_draws_its_next_frame_as_the_last_one_shows`,
  `test: reims-vgpu-vulkan::swapchain::a_fifo_window_keeps_two_frames_waiting_where_one_shows_late`,
  `test: reims-vgpu-vulkan::swapchain::a_fifo_window_keeps_two_frames_waiting_where_some_show_a_little_late`,
  `test: reims-vgpu-vulkan::swapchain::a_fifo_window_presents_nothing_more_while_its_frames_do_not_show`,
  `test: reims-vgpu-vulkan::swapchain::a_fifo_window_s_draws_wait_only_once_the_driver_has_told_of_a_frame_shown`
- Sharp at any scale, fractional ones included: one drawable pixel per
  screen pixel, the swapchain made again whenever the window's pixels
  change, across screens and scale changes. `manual`
- The reims-graphics guest is told the scale of the screen the window is
  on, as on macOS (The picture): on Wayland the window's pixels a point; on
  X11 and on a Windows host, where SDL's sizes are pixels and a window has
  one pixel to each of them at any scale, the screen's content scale, SDL's
  display scale of the window (on X11 the desktop's `Xft.dpi` over 96, else
  GDK's scale; on Windows the monitor's scale setting, 150% telling the
  guest 180 in 120ths). The drawable, the image and the pointer stay in the
  window's pixels. So on a Windows screen at 150% an x86-64 guest starts
  HiDPI at every window size from 2048 × 1536 pixels, as on macOS (a
  2560 × 1600 screen's borderless window at 1280 × 800 points). A change of
  the screen's scale, or a move to a screen of another, tells the guest the
  new one.
  `test: native::sdl_thread::render::the_guest_is_told_its_screen_s_scale`,
  `test: sdl::units::a_window_s_scale_is_its_density_where_sizes_are_points_else_its_screen_s`,
  `test: geometry::the_layout_carries_the_screen_s_scale`, `manual` (a
  Windows host at 150%, X11 at a content scale above 1)
- The window resizes freely, keeping the guest's ratio between black bars.
  `test: geometry::keeps_the_guest_ratio`, `manual`
- It never resizes for the guest's mode, as on macOS: at a smaller mode it
  keeps its size and the image fills it, as above. `manual`
- A resize's end, on a Windows host, for a window that keeps no shape: once
  the person lets go of the edge, the window takes the next smaller size that is a multiple of 16 pixels
  wide and even high, the size whose pixels the guest is offered whole, so
  the image fills it with no black beside it, as a window on macOS resizes
  by those steps. The edge the person dragged gives up the difference: a
  drag of the left or top edge keeps the right or bottom edge where it was.
  The person's drag runs in a loop of Windows' own, and its size events
  reach the UI thread when it is over, so the size is set once, after the
  drag, and the window is laid out once, at that size. A maximized,
  full-screen or borderless window keeps the size Windows gave it, and so
  does one Windows arranged (snapped to a side or a corner of the screen,
  or stretched to its height: `IsWindowArranged`, where the host's user32
  has it). On Wayland and X11 the window keeps the person's size.
  `test: sdl::units::a_person_s_size_is_made_the_next_the_guest_is_offered_whole`,
  `test: sdl::units::a_left_or_top_edge_drag_trims_the_edge_dragged`,
  `manual` (on a Windows host: drag the right edge, then the left edge, of
  a window: each time the window's client area and the guest's mode are the
  same pixels afterwards, and the edge not dragged stays put; snap the
  window to half the screen: it keeps the half)
- On a Windows host whose screens are at different scales, a window opens at
  the size its own screen calls for, centred there: it is made on that
  screen, not moved to it from the main one, which would scale it again. A
  window the person drags to a screen of another scale keeps its size in
  pixels. One moved there without a drag (Win+Shift+Arrow), or whose
  screen's scale is changed, takes the size Windows gives it, and then the
  next smaller size the guest is offered whole. `manual` (on a Windows host
  with screens at 100% and 200%: a VM of two displays)
- A shape kept ("A shape kept" above), on a Windows host: the person's drag
  takes whole steps of the shape at every size it passes through. Windows'
  sizing loop sends the window `WM_SIZING` with the frame's rectangle as the
  pointer moves, before it sizes the window; SDL's message hook sees it
  first, and the window makes the rectangle the frame of the most whole
  steps inside it, led by the edge dragged (a side edge by the width, the
  top or bottom edge by the height, a corner by the fewer steps), never
  fewer than the window's smallest. The edges dragged give up the
  difference, and the others stay where they were. SDL is given no aspect
  ratio. A maximized, full-screen, borderless or arranged window keeps the
  size Windows gave it, its image the largest whole steps inside, centred;
  a size Windows sets otherwise (a move to a screen of another scale) is
  made whole steps once it is set.
  `test: native::windows::the_hook_keeps_a_shaped_window_s_drag_on_whole_steps`
  (the hook driven with `WM_SIZING` rectangles for each edge and corner, at
  100% and 150%, on a window of the test's own never shown),
  `test: sdl::units::a_windows_drag_keeps_the_shape_and_the_edges_not_dragged`,
  `manual` (an on-screen drag of each edge and corner on a Windows host's
  desktop, by SendInput at 150%, of the window
  `test: reims-vgpu::graphics::rt_window::on_vulkan_a_shaped_window_stays_up_for_a_drag`
  holds open: the client area whole steps after each move, the release and
  2 s later, the edges not dragged in place)
- A shape kept, on X11: SDL's aspect ratio, the shape's as both bounds
  (`PAspect`), and the shape's step as the window manager's resize
  increments over a base size of none (`PResizeInc`, `PBaseSize`, set
  through Xlib, which SDL has no call for), so a window manager that honours
  ICCCM's size hints sizes the person's drag in whole steps. Under one that
  does not, a size off the steps shows the largest whole steps inside it,
  centred, never scaled off the shape, and once the person lets go (no
  mouse button held, as X11 tells, read every 50 ms while the window waits)
  the window takes the most whole steps inside the size the drag left. A
  maximized or full-screen window keeps the size it is given, its image the
  largest whole steps inside, centred.
  `test: native::linux::x11_steps::a_shape_s_step_is_the_increments_over_no_base`,
  `test: native::linux::x11_steps::size_hints_is_xlib_s_layout`,
  `test: sdl::units::a_shaped_size_is_whole_steps_in_pixels_at_any_scale`,
  `manual` (drags in a VM on lavapipe, Mesa 26.3.1, of the window
  `test: reims-vgpu::graphics::rt_window::on_vulkan_a_shaped_window_stays_up_for_a_drag`
  holds open: under openbox 3.6.1 on Xvfb 21.1.26, which honours the
  hints, each lower corner grip and the bottom edge, whole steps after each
  move, the release and 2 s later; with no window manager, sizes set with
  a button held, kept until the release and then the most whole steps
  inside)
- A shape kept, on Wayland: the compositor's size during a drag is the
  largest the window may take (xdg-shell's resizing state), and the window
  takes the most whole steps not above it at once, in points whose pixels
  are those steps at the window's scale. So a drag of an edge can make the
  window smaller but not larger (the other side would have to pass the
  compositor's size); a corner's drag makes it larger. SDL tells no tiled
  state on Wayland, so a window the compositor tiles takes whole steps
  inside the tile, which may leave the tile's edge, rather than the tile's
  size with the image centred. A maximized or full-screen window keeps the
  compositor's size, its image the largest whole steps inside, centred.
  Where the window's size does not change, a compositor may still draw its
  border at the size it asked for (sway does, as on an edge's drag
  outward): room of the compositor's beside the window, whose image keeps
  its whole steps.
  `test: sdl::units::a_shaped_size_is_whole_steps_in_pixels_at_any_scale`,
  `test: sdl::units::a_shaped_window_opens_at_whole_steps_at_any_scale`,
  `manual` (drags in a VM on lavapipe, Mesa 26.3.1, of the same window,
  under sway 1.12 on its X11 backend, nested in Xvfb 21.1.26: each corner
  and edge of its border, the size the window gives its surface whole
  steps after each move, the release and 2 s later, and a size sway sets
  (`resize set`) the most whole steps inside it)
- With several reims-graphics displays, each window is its own display's,
  offered its own mode, rate and scale and capped by its share of the
  scanout, and a window whose display the guest does not drive shows black,
  as on macOS (Opening). `manual` (a VM with two displays)
- Nothing is drawn while the window is hidden or minimized, nor before it
  and its layout exist; it redraws when it shows.
  `test: surface::a_hidden_window_is_drawn_when_it_shows`,
  `test: surface::nothing_is_drawn_before_the_window_and_layout`,
  `test: surface::what_asks_for_a_draw`
- A window resized or moved to a screen of another scale is drawn again at
  once, at its new size and scale, also while the guest draws nothing, as
  on macOS. On X11 with no compositing manager, a window partly covered and
  uncovered repaints the uncovered part at SDL's exposure, also while the
  guest draws nothing, as does one hidden or minimized and shown again
  within one batch of SDL's events: each time a batch's last show or hide
  shows the window, it is drawn.
  `test: surface::a_resized_layout_asks_a_draw_with_no_new_frame`,
  `test: surface::a_layout_at_another_scale_asks_a_draw_with_no_new_frame`,
  `test: surface::an_expose_of_a_shown_window_asks_a_draw`,
  `manual` (X11 with no compositing manager: cover part of the window with
  another during a boot's still screen and uncover it)
- Files dragged from the host's file manager onto a window on a Windows host,
  an X server or a Wayland compositor, for a launcher that names an endpoint:
  the window is a live drop target of its own, on Windows OLE's (`IDropTarget`,
  which reads `CF_HDROP`), on an X server XDND's (version 5, with sources of 3
  up; `text/uri-list`, asked for as the drag comes over the window: the local
  `file://` paths in it, each once, with no wait for the source), and on
  Wayland its own `wl_data_device`'s (`text/uri-list` and copy actions, read
  at enter over a nonblocking pipe while the drag is still held: the local
  `file://` paths in it, each once, and the offer finished only on a valid
  drop). A drag of no file or more than 64 is refused. It reports enter (with
  the paths), over, leave and drop as JSON to the loopback endpoint
  `REIMS_VGPU_WINDOW_HOST_DRAG_URL` (`http://127.0.0.1:<port>/<path>`), with
  `REIMS_VGPU_WINDOW_HOST_DRAG_TOKEN` as the bearer token. The pointer's
  place is its normalized position over the window's image. One worker
  thread sends the reports in order, each within 2 s and a drop within 10 s,
  and the window's thread waits for none. Every enter, leave and drop is
  sent, a leave too where the window goes with a drag over it; a move that
  still waits gives way to the next. The host shows a copy while the
  pointer is over the image, and is told of a copy as the files drop, before
  the launcher has the drop; never of a move, after which a file manager may
  delete the files. Where the launcher refuses the enter, or none is there,
  the host shows from then on that the files cannot drop there. A drop's
  answer names the effect (`copy`, `move`, `link` or `none`), for the log
  alone: where a drop fails or its answer names none, the person saw the
  files taken and they do not arrive, and the log says so. Telling them is
  the launcher's part. The log never has the token or a path. SDL's own drop
  events stay off on X11 and Windows, so SDL's drop target does not replace
  the window's; on Wayland they are on while a window takes files, as SDL has a
  data device of its own there. A compositor that gives a drag to both has the
  window's answer, and SDL's events of it are passed over. One that gives it to
  SDL's alone (KWin before Plasma 6.7, and Mutter where one of the VM's windows
  had the keyboard as the first of them opened) has SDL's: the launcher hears of
  such a drag only as it drops, an enter and the drop at once, and the person
  sees it accepted wherever it is over the window. A source that never gives its
  files is waited for for 5 s after the drop. With no endpoint, and on any other
  host, a window takes no files.
  Whatever listens on that port of the host gets the files' full paths and
  the token: a loopback address does not prove who is listening, and any
  program that takes the port before the launcher, another user's among
  them, gets the same reports.
  `test: host_drag::an_event_is_json_with_escaped_paths_and_no_token`,
  `test: host_drag::an_answer_names_the_effect_or_none`,
  `test: host_drag::only_a_literal_loopback_http_url_is_an_endpoint`,
  `test: host_drag::json_strings_escape_what_json_escapes`,
  `test: host_drag::drop_sessions_replace_leave_and_drop_the_active_drag`,
  `test: host_drag::a_drag_the_launcher_refuses_is_offered_nothing`,
  `test: host_drag::a_waiting_move_gives_way_and_no_other_event_does`,
  `test: host_drag::a_drop_is_posted_without_waiting_for_its_answer`,
  `test: host_drag::a_drops_answer_ends_at_its_effect_or_the_deadline`,
  `test: host_drag::a_non_finite_fraction_is_written_as_zero`,
  `test: drag_uri::a_uri_list_round_trips_spaces_unicode_and_escaped_bytes`,
  `test: drag_uri::comments_blank_lines_crlf_and_localhost_file_uris_are_accepted`,
  `test: drag_uri::remote_malformed_relative_and_non_file_lines_are_skipped`,
  `test: drag_uri::too_many_paths_refuses_the_whole_payload`,
  `test: native::linux::x11_dnd::files_dragged_over_a_window_are_told_to_the_launcher`,
  `test: native::linux::wayland_dnd::wayland_fixed_point_reads_pixels_and_fractions`,
  `test: native::linux::wayland_dnd::an_offer_carries_uri_list_case_insensitively`,
  `test: native::linux::wayland_dnd::a_pending_drop_finishes_after_leave_and_a_leave_before_drop_does_not`,
  `test: native::linux::wayland_dnd::a_drag_is_offered_a_copy_over_the_image_alone`,
  `test: native::linux::wayland_dnd::a_drop_whose_list_never_comes_is_given_up`,
  `test: native::linux::wayland_dnd::sdls::a_drop_that_sdl_alone_has_reaches_the_launcher`,
  `test: native::windows::drop::a_source_is_told_of_a_copy_or_nothing`,
  `test: env::the_host_drag_url_is_the_loopback_url_or_off`,
  `test: env::the_host_drag_token_is_the_trimmed_value_or_none`,
  `test: env::the_token_never_shows_in_debug`,
  `manual` (a drag from Explorer, and on a Linux desktop from its file manager
  onto a VM window: enter/over/leave/drop over the image, a cancelled drag, a
  drop whose launcher answers late, and a drag with no launcher at the
  endpoint; on GNOME Wayland verified with Nautilus for text, PNG, nested
  folders and a 32 MiB file; on compositors with no screen, sway 1.12 and KWin
  6.6 and 6.8, drags of a GTK 4 window's were taken, refused and left; still to
  do: no drag from Explorer has been made since the window stopped waiting for
  the drop's answer, on Linux X11 drags of GTK 3's and of Dolphin alone have
  come, and no drag of a file manager's on a KDE Plasma Wayland desktop)
- Files and folders dragged out of the guest, on a Windows host, an X server
  or a Wayland compositor, for a launcher that names a directory in
  `REIMS_VGPU_WINDOW_DRAG_OUT_DIR`: the window takes the guest's drag over as
  the host's own (on Windows OLE's, `CF_HDROP`; on an X server XDND's,
  `text/uri-list`; on Wayland a `wl_data_source` of `text/uri-list`, started
  from the window's surface with the left pointer press serial, its events
  arriving over later UI passes; a copy) of files and folders the launcher
  staged for it, and drops them where the person lets go. A folder goes out
  whole with its tree, empty folders included. The launcher writes `request`
  (`gen=<number>`, then a full path a line) and, once the files are whole,
  `ready` (`gen=<number>`); the window
  writes `taken` as it takes the request and `result`, `dropped` or `cancelled`
  (`src/drag_out.rs` has the format). Nothing in this repository writes
  requests, so with no launcher that does, the variable does nothing.
  The window takes a request only while the left button alone is held and
  the guest's pointer is within a point of an edge of the guest's desktop:
  a drag toward another display of the guest's, or in one, stays the
  guest's. It looks at each press and release of the button, and every
  50 ms while the drag is at the edge, and never waits for the files: until
  `ready`, and until a thread of the request's own has looked them through
  and marked them, the drag stays the guest's and the window goes on. They
  go out once the drag is at the edge then, with the button still down.
  A request that waits as the button goes down or up is answered
  `cancelled`, and so is a taken one whose button went up before its files
  went out, once that thread is done with them. A request goes out whole or
  not at all: at most 64 top-level files or folders, 4096 entries and 16 GiB
  together, that lie in the directory and are reached through no link, each
  regular file, those inside a folder too, marked on Windows as from the
  internet (the Mark of the Web) before the drag starts, and left as it is on
  Linux. In the guest the drag
  ends with nothing dropped: Escape is pressed there as the host's drag
  starts, and the button goes up after it. The VM's own windows take no drop
  of the host's drag (on Wayland SDL's drop events are off while the drag
  runs). Escape cancels the host's drag, and so does the
  window's end. While the host's drag runs, the guest runs
  and its picture goes on; X11 and Windows hold the window's input loop,
  while Wayland's continues across passes. On an X server no other program
  gets the pointer
  until the button goes up; then a target has 5 s to answer, and 5 s more to
  take the files. The pointer's shape does not say there whether a target
  takes them; the target's own window may. On Wayland the input is the guest's
  again as the person lets go, and the target has 60 s to say that it has the
  files.
  With the variable unset, and on a macOS host, a drag ends in the guest as
  ever; on a compositor with no `wl_data_device_manager` of version 3 a
  launcher's request is answered `cancelled`.
  `test: drag_out::a_request_is_taken_once_its_files_are_ready`,
  `test: drag_out::a_request_left_behind_is_cancelled`,
  `test: drag_out::a_refused_request_goes_nowhere`,
  `test: drag_out::a_taken_request_goes_out_once_marked_at_the_edge`,
  `test: drag_out::a_request_whose_press_ends_goes_nowhere`,
  `test: drag_out::only_regular_files_and_folders_in_the_directory_go_out`,
  `test: drag_out::a_folder_tree_carries_its_files_and_no_link`,
  `test: drag_out::no_link_goes_out`,
  `test: drag_out::no_junction_goes_out`,
  `test: native::windows::drag::a_file_is_marked_as_from_the_internet`,
  `test: drag_out::a_folder_goes_out_with_every_file_marked`,
  `test: drag_out::the_exchange_is_looked_at_only_in_a_drag_at_the_edge`,
  `test: drag_out::a_query_cancels_on_escape_or_the_end_drops_on_button_up_and_drags_while_held`,
  `test: input::a_drag_may_leave_the_guest_at_an_edge_with_the_left_button_alone`,
  `test: input::a_drag_toward_another_display_stays_in_the_guest`,
  `test: env::the_drag_out_directory_is_a_full_path_or_off`,
  `test: native::windows::drop::a_window_takes_no_drag_out_of_the_vm`,
  `test: native::windows::drag::the_hdrop_payload_is_the_header_then_wide_paths_and_a_last_nul`,
  `test: native::linux::x11_dnd::files_dragged_out_of_a_window_drop_on_another_program_s`,
  `test: native::linux::wayland_dnd::only_a_left_press_on_a_surface_starts_its_drag`,
  `test: native::linux::wayland_dnd::source::writing_a_uri_list_closes_the_pipe`,
  `test: native::linux::wayland_dnd::source::a_long_uri_list_goes_whole_through_a_non_blocking_pipe`,
  `test: native::linux::wayland_dnd::source::a_drag_out_ends_as_it_is_let_go_and_never_while_it_is_held`,
  `test: native::sdl_thread::input::a_drag_out_has_the_input_until_it_ended`,
  `manual` (on a Windows host: files staged by hand, dragged from the guest
  to an Explorer window and to the desktop, a folder of thousands of files,
  one let go before they are marked, cancelled with Escape, and the VM
  turned off in a drag; on a Linux desktop: the same to its file manager and
  the desktop; on GNOME Wayland verified with Nautilus for text, a nested
  folder, a PNG and a 32 MiB file; a GTK 4 window took one on sway 1.12 and on
  KWin 6.6 and 6.8 with no screen; still to do: none has been made by hand on
  Windows since folders go out and a thread of the request's own marks the
  files, on Linux X11 GTK 3 and Dolphin alone have taken a drop, and no file
  manager on a KDE Plasma Wayland desktop has)
- Nothing is presented while the compositor suspends the window (Wayland's
  suspended state, as KWin and Mutter set it for a covered window or one on
  another desktop): from SDL's occluded event until it is exposed again, the
  last of a batch of SDL's events deciding (a size change of a suspended
  window sends an exposure and an occlusion together), as
  on macOS; a draw waiting for an image is not made again meanwhile. A
  suspended window's FIFO present waits for a frame callback that does not
  come, on the window's presenting queue, which the guest's frames go through
  too: on every device it is the one queue the runtime submits all its work
  on. The guest's frames and present
  callbacks go on as before: the window draws the display's current frame
  when it shows, and holds none back.
  `test: sdl::shell::a_covered_window_stops_drawing_until_exposed`,
  `test: sdl::shell::the_last_show_or_hide_of_a_batch_decides`,
  `test: surface::a_hidden_window_takes_no_retry`, `manual`
- Pointer: absolute, over the image alone, held at the image's nearest edge
  in a drag; five buttons; a drag ends in the guest; the click that focuses
  the window is sent as any click is; a click outside the image starts
  nothing; nothing is sent before the guest has a mode.
  `test: native::sdl_thread::input::sdl_buttons_are_the_hosts_bits`,
  `test: native::sdl_thread::input::a_drag_ends_in_the_guest_outside_the_window`,
  `test: native::sdl_thread::input::the_click_that_focuses_the_window_is_sent`,
  `test: native::sdl_thread::input::a_click_in_the_image_is_sent_and_one_outside_starts_nothing`,
  `test: native::sdl_thread::input::outside_the_image_the_pointer_is_sent_only_in_a_drag`,
  `test: input::before_the_guest_has_a_mode_the_pointer_sends_nothing`,
  `test: input::moves_are_sent_where_the_guest_pixel_changes`
- With several reims-graphics displays, the pointer over a window reaches
  that window's display, as on macOS.
  `test: reims-vgpu::graphics::tests::displays::a_window_s_pointer_tells_the_guest_its_display_and_waits_for_its_cursor`,
  `test: reims-vgpu-graphics::device::tests::displays::a_crossing_holds_the_pointer_until_the_guest_s_cursor_is_there`,
  `test: reims-vgpu-graphics::device::tests::displays::the_image_over_the_edge_leaves_the_cursor_on_the_display_of_its_hot_spot`,
  `test: reims-vgpu-graphics::device::tests::motion::a_recording_s_hidden_cursor_crosses_to_every_display`,
  `test: reims-vgpu-graphics::device::tests::motion::a_recording_s_owed_crossing_is_carried_out_once_posted`,
  `manual` (a VM with two displays)
- With several reims-graphics displays, a drag (a button held) moving toward
  an edge of the image where the guest placed another display (System
  Settings, Displays, Arrange), within 32 points of it, goes on onto that
  display, as a Mac's cursor does, so it carries a guest window across. A
  move with no button held stays the window's. It leaves before the edge, as
  KWin holds a confined pointer short of it, and the guest's cursor goes on
  from where it is. The
  window locks the host's pointer where it was (SDL's relative mode,
  the compositor's pointer lock on Wayland), and its motion, at the
  desktop's own acceleration, moves the guest's cursor across the guest's
  desktop, onto whichever display it reaches, through that display's window,
  which draws the guest's cursor. The pointer is the window's again where it
  comes back over the window's own display, out of reach of that edge, the
  host's pointer let go there, over the guest's cursor. The drag's last button
  up while away lets the host's pointer go, and the window of the display the
  guest's cursor is on puts it over the cursor, so the two agree (SDL's warp:
  an X server's, and Windows'). In a Wayland session no window can put it
  there: Wayland lets a client place the pointer only over the surface it is
  over, and XWayland's warp moves XWayland's own pointer and not the
  compositor's (measured on KWin 6.8.3 with Xwayland 24.1.15). There the
  drag's end lets nothing go: the host's pointer stays locked and away, its
  moves, buttons and wheel going on to the guest's desktop wherever the
  guest's cursor is, later drags with them, until it comes back over the
  window's own display, out of reach of the edge, where it is let go over the
  guest's cursor. The release chord
  (Ctrl+Alt+Super), losing the keyboard (a click on another of the host's
  windows) or closing lets the host's pointer go where it was held, kept away
  after a drop too. Where the compositor
  refuses the lock, and with a guest that does not place its displays
  (`DISPLAY_BOUNDS`: a kext built before it, or an arm64 guest before its
  cursor first went to the display past the edge), the pointer stays held
  at the edge.
  `test: reims-vgpu::graphics::tests::displays::a_captured_pointer_past_the_shared_edge_goes_on_through_the_other_display_s_window`,
  `test: reims-vgpu-graphics::device::tests::displays::a_pointer_past_a_shared_edge_goes_onto_the_display_there`,
  `test: reims-vgpu-graphics::device::tests::displays::the_guest_s_arrangement_decides_which_edge_meets_which_display`,
  `test: reims-vgpu-graphics::device::tests::displays::only_a_guest_that_placed_its_displays_carries_the_pointer_past_an_edge`,
  `test: beyond::the_pointer_near_a_shared_edge_goes_on_onto_the_other_display`,
  `test: beyond::letting_go_while_away_gives_the_pointer_back_where_it_was_held`,
  `test: beyond::the_edge_is_within_reach_of_its_last_pixel`,
  `test: beyond::a_drag_s_end_while_away_tells_the_desktop_once_that_it_dropped`,
  `test: beyond::the_drop_s_point_is_over_the_guest_s_cursor_pixel`,
  `test: input::a_drag_at_a_shared_edge_goes_on_past_it_and_its_end_drops_there`,
  `test: native::sdl_thread::sdl::a_drop_places_the_pointer_only_outside_a_wayland_session`,
  `test: native::sdl_thread::input::letting_go_while_away_gives_the_pointer_back_where_it_was_held`,
  `test: native::sdl_thread::input::a_drop_over_another_display_stays_there_where_no_warp_moves_the_pointer`,
  `test: native::sdl_thread::input::a_second_drop_stays_away_and_a_drag_back_over_the_window_s_display_is_the_window_s`,
  `test: native::sdl_thread::input::letting_go_after_a_drop_kept_away_gives_the_pointer_back_where_it_was_held`,
  `test: handle::a_pointer_from_beyond_reaches_the_host_and_the_window_draws_the_cursor`,
  `test: handle::a_drop_from_beyond_is_posted_to_the_open_window_alone`,
  `test: reims-vgpu::graphics::tests::displays::a_drag_s_end_past_the_shared_edge_puts_the_host_s_pointer_on_the_guest_s_cursor`,
  `manual` (a VM with two displays: a Finder window dragged across and back,
  display 1 right of display 0 and left of it; on Wayland, a Finder window
  dropped on display 1 stays there, and the pointer comes back with the
  guest's cursor; walked hands-free on KWin 6.8.3 on an RX 7900 XTX, display
  1 right of display 0: the guest's cursor stayed on display 1 through three
  small moves after the drop, and the return over display 0 and the release
  chord after a second drop each gave the pointer back, potluck job
  96605)
- In a game, as on macOS (Pointer), while the window has the keyboard and the
  pointer is over the image: the window locks the host's pointer
  (SDL's relative mode, the compositor's pointer lock on Wayland) and hands
  the guest's mouse its unaccelerated motion (`SDL_MOUSE_RELATIVE_SYSTEM_SCALE`
  0 while it does: relative-pointer's unaccelerated motion on Wayland, XInput2's
  raw motion on X11), its buttons pressed meanwhile and the wheel's notches,
  until the guest shows its cursor, where the host's pointer is let go over
  it; a button comes up by the route it went down by; the release chord
  (Ctrl+Alt+Super), losing the keyboard and closing let it go where it was held,
  and the release chord keeps the absolute pointer until the guest next shows
  its cursor (Pointer). A guest that takes nothing for 5 s has the pointer let
  go too (Pointer). The title names the chord while the lock holds. Gone
  past a shared edge when the guest hides its cursor, the pointer drives the
  guest's mouse from there. Where the compositor refuses the lock, the pointer
  stays the absolute one until the window has lost the keyboard.
  `test: input::the_tablet_s_events_are_unchanged_outside_a_game`,
  `test: input::a_hidden_cursor_s_motion_drives_the_guest_s_mouse_until_it_shows`,
  `test: input::a_button_held_across_the_switch_comes_up_by_its_own_route`,
  `test: native::sdl_thread::input::letting_go_of_a_game_gives_the_pointer_back_where_it_was_held`,
  `test: input::a_cursor_hidden_until_the_mouse_moves_drives_nothing`,
  `test: native::sdl_thread::input::the_release_chord_leaves_the_rest_of_that_hide_to_the_tablet`,
  `test: reims-vgpu-graphics::device::tests::motion::motion_reaches_a_guest_that_took_it`,
  `test: reims-vgpu-graphics::device::tests::motion::a_crossing_s_hide_is_not_a_game_s`,
  `manual` (as on macOS, on a Linux host's guest boot)
- Keys by position, as evdev reports them, so the guest's layout applies and
  ISO keys arrive as on a real ISO keyboard. The volume and mute keys are the
  guest's, and on a Windows host the guest's alone while the keyboard grab
  holds (not Windows' too); the other media keys (play, next, previous,
  brightness) are dropped and stay the host's.
  `test: native::sdl_thread::keymap::scancodes_are_usb_usages`,
  `test: native::sdl_thread::keymap::keys_off_the_keyboard_page_are_dropped`,
  `test: native::windows::the_volume_keys_are_taken_and_the_other_media_keys_are_not`,
  `test: native::windows::a_volume_key_passed_on_late_goes_down_once_in_the_guest`,
  `test: native::windows::a_volume_key_the_hook_missed_goes_down_and_up_once_in_the_guest`,
  `test: native::windows::no_order_of_a_volume_key_s_hook_and_messages_leaves_it_down`,
  `manual` (a Windows host: mute, volume down and volume up change the
  guest's volume alone while the window holds the keyboard, and Windows'
  again after the release chord or when another window has focus; play and
  next track stay Windows')
- Caps Lock follows the host's, as on macOS (Keyboard).
  `test: native::sdl_thread::input::caps_lock_pressed_elsewhere_reaches_the_guest_with_the_keyboard`,
  `manual`
- Held keys repeat at the guest's rate; host repeats are dropped. No stuck
  keys: losing the keyboard, the release chord or closing lifts every key, and
  so does the compositor taking the keyboard while the window keeps its focus
  (on X11 another X client's keyboard grab, `FocusOut` in `NotifyGrab` mode,
  which SDL passes over), where the keys' ups never reach the window. KWin's
  Overview under XWayland sends no such event: after the release chord,
  Super+W leaves the guest's ⌘ down while the Overview is open (3.8 s
  measured on KWin 6.8.3), and it comes up as the Overview closes.
  `test: native::sdl_thread::input::host_repeats_are_dropped`,
  `test: native::sdl_thread::input::losing_the_keyboard_leaves_nothing_stuck`,
  `test: native::sdl_thread::input::closing_leaves_nothing_stuck`,
  `test: native::sdl_thread::input::the_compositor_taking_the_keyboard_leaves_nothing_stuck`,
  `test: native::sdl_thread::ui::another_client_s_grab_marks_the_keyboard_taken`,
  `test: native::sdl_thread::ui::the_hook_reads_a_focus_event_where_xlib_lays_it_out`,
  `test: native::sdl_thread::sdl::a_close_the_person_asks_for_lifts_every_key_and_keeps_the_grab`,
  `test: sdl::shell::a_close_sends_the_key_ups_before_it_asks_and_keeps_the_grab`,
  `manual` (KDE through XWayland: the release chord, then Super+W; the
  guest's ⌘ comes up as the Overview closes)
- On a Windows host, moving or sizing the window or opening its system menu
  lifts every key and button held in the guest as it starts, the grab kept,
  rather than once the person lets go of the window or the menu.
  `test: native::sdl_thread::input::a_modal_loop_s_start_leaves_nothing_stuck`,
  `test: native::windows::moving_sizing_and_the_system_menu_start_modal_loops`,
  `test: native::windows::the_hook_lets_sdl_handle_every_message`,
  `manual` (on a Windows host's guest boot: hold a key in the guest, then drag
  the title bar; the key's up reaches the guest as the drag starts)
- On a Windows host, the host's input method is off in every window, the
  second and later ones as the first: an input method that composes (a
  Japanese, Chinese or Korean one) composes none of the keys typed in a
  window, which reach the guest alone.
  `test: native::windows::every_window_opens_with_the_host_input_method_off`
- The keyboard grab: whenever the window has the keyboard, titled,
  borderless and full screen alike, with no click and no setting, the window
  holds the keyboard grab, so the compositor's own shortcuts reach the guest:
  Super alone, Super+V, Q, W, A, Tab and Space, Alt+Tab and Alt+F4
  (measured on KWin 6.8.3, Wayland and XWayland, 12 chords of 12). On
  Wayland it is the compositor's shortcuts inhibitor, under XWayland an X
  keyboard grab, and on a Windows host SDL's low-level keyboard hook, where
  the Windows key is that Super key (SDL's GUI key). A full screen window
  stays on screen at Alt+Tab, which is the guest's too, and on Windows
  Alt+F4 and the volume keys (mute, down, up) are the guest's alone while
  the grab holds. Nothing holds the pointer: the window stays resizable, and
  one click elsewhere leaves it. The release chord, Ctrl+Alt+Super
  (Ctrl+Alt+Win on Windows), gives the shell its shortcuts back until the
  window next gains the keyboard: on Windows, Alt+F4 then closes the window
  and the volume keys are Windows' again. The title names the chord while the
  grab holds the window's keyboard or a game's lock holds the pointer. The
  window's end lets the grab go. A VM or a picture that stands, for whatever
  the title says of it (its GPU lost, no room on the host's disk, a save, a
  hypervisor that gave up on it, a restart that waits for the GPU, a window
  with no surface), lets it go too, and a game's lock with it, until it goes
  on: a full screen that answers nothing then leaves the person the shell's
  shortcuts. So it is while the display's next frame has waited 3 s for the
  work that draws it, which the title then says. Win+L and Ctrl+Alt+Del stay
  Windows' own.
  On GNOME, its own Super+Escape, the key its question names, also gives
  the shell its shortcuts back until the window next gains the keyboard;
  SDL passes over the inhibitor's `inactive` event, so the title keeps
  naming the release chord meanwhile.
  `test: grab::the_keyboard_grab_is_held_with_no_click_but_on_macos`,
  `test: grab::the_release_chord_gives_the_shell_its_keys_until_the_next_focus`,
  `test: grab::a_vm_that_stands_leaves_the_shell_its_keys`,
  `test: input::a_vm_that_stands_holds_no_pointer`,
  `test: native::sdl_thread::ui::a_full_disk_is_told_in_the_title_and_a_question_that_resumes`,
  `test: native::sdl_thread::input::the_release_chord_gives_the_keyboard_back_until_the_window_next_gains_it`,
  `test: native::sdl_thread::sdl::alt_f4_closes_the_window_only_without_the_grab`,
  `test: native::windows::the_volume_keys_are_taken_and_the_other_media_keys_are_not`,
  `test: native::sdl_thread::sdl::each_change_of_the_grab_says_whether_sdl_holds_it`,
  `test: grab::the_title_names_the_release_chord_while_something_holds`,
  `test: sdl::shell::the_end_lets_go_of_the_grab`,
  `manual` (KDE Wayland and X11, titled and borderless, and a Windows
  host: the 12 chords reach the guest, volume keys change the guest's
  volume alone, a click elsewhere leaves, the release chord gives the shell
  its keys and volume keys back, regaining focus grabs again;
  GNOME asks once whether the window may take its shortcuts, the answer
  kept for the installed app's entry, and Super+Escape gives GNOME its
  shortcuts until the window is focused again)
- Scrolling: the wheel's lines at 10 points each, with its notches, in no
  gesture; the guest gets the device's own direction. An x86-64 guest's own
  devices get more, a touchpad's gesture under Wayland among it ("Scrolling").
  `test: native::sdl_thread::input::the_wheel_sends_the_devices_own_direction`
- Cursor: over the image the guest's glyph at the image's scale, the size
  the guest draws it: on Wayland with an image at the screen's own scale
  for HiDPI, and on X11 and a Windows host at the window's pixels, which
  SDL draws as they are (on a Windows screen at 150%, a guest shown a
  pixel to a screen pixel has its cursor at its own pixels, not half as
  large again); its pixels its own at a whole scale up, and averaged by area
  at any other, so no row or column of it is dropped or drawn wider than the
  next; without its clear margins on Windows, X11 and a Wayland screen at 100%,
  so macOS' arrow for a 2x screen, an image of 56 x 80 pixels, is at most 64 a
  side, as much as some displays show themselves with no wait for the
  compositor; an enlarged pointer keeps its size; hidden when the guest hides
  its own; the host's arrow over the bars and the title bar. Where the guest's
  cursor position changes with no pointer move of the window's in the second
  before, the window draws the cursor into the image where the guest puts it,
  and hides the host's over the image, as on macOS, its changes alone at most
  once a refresh of the window's screen.
  `test: sdl::cursor::a_cursor_is_handed_sdl_at_the_guest_s_size_in_sdl_s_units`,
  `test: native::sdl_thread::ui::sdl_draws_a_cursor_at_the_size_it_is_given`,
  `test: sdl::cursor::a_glyph_at_a_whole_scale_keeps_its_pixels`,
  `test: sdl::cursor::a_glyph_between_whole_scales_is_averaged_by_area`,
  `test: sdl::cursor::a_short_or_empty_glyph`,
  `test: sdl::cursor::a_cursor_s_clear_margins_go`,
  `test: handle::a_cursor_the_guest_moves_on_its_own_is_the_window_s_to_draw`,
  `test: reims-vgpu::graphics::tests::the_window_draws_the_cursor_the_guest_moves_on_its_own`,
  `test: reims-vgpu::graphics::sink::on_vulkan_the_cursor_s_pass_blends_the_glyph_over_the_frame`,
  `test: pace::the_cursor_is_drawn_at_most_once_a_refresh`,
  `test: surface::guest_cursor_moves_inside_one_refresh_are_drawn_once`,
  `manual` (a Windows host at 150%)
- With several displays' windows open, the cursor is set only by the window
  the pointer is in: SDL's cursor is the process's, so another window's guest
  changing its cursor, or that window's layout changing, leaves the cursor
  over the image the pointer is in as it is.
  `test: sdl::shell::a_window_the_pointer_is_not_in_leaves_the_cursor`,
  `manual` (a VM with two displays)
- Leaving: closing a window (its close button, the window system's close,
  Alt+F4 once the release chord has given the shell its keys, the task bar's
  on Windows) lets every key and button go, the key-ups reaching the guest
  first, then asks, with
  macOS's words and buttons (Leaving, above) in ASCII, Cancel the default
  for Return and Escape. On Linux the library asks in the window itself,
  with nothing installed on the host and the same on Wayland and X11 and
  every desktop: a dark panel centred over the frame, Cancel left of Turn
  Off, in an 8 by 8 pixel font each of whose pixels is a whole square of
  the screen's, a line about 12 points high at every scale, fractional
  ones and 4K included, and on X11 at the desktop's content scale (24
  pixels at 200%); Tab and the arrows move the focus, Space answers
  the focused button, a click answers the button it went down and up on,
  the host's arrow shows over the window, and on X11 a minimized window is
  restored and raised. On Wayland, where no window restores or raises
  itself, one of which nothing shows (minimized or covered, and closed from
  the task bar) asks in zenity's dialog first, and in the window where zenity
  is not installed. Where the window draws nothing (its GPU lost, its
  surface gone, or no swapchain), the question shows in a dialog instead: zenity's where
  zenity is installed, run as SDL runs it for a message box, else SDL's
  own X11 dialog. zenity's question is a window of another process, which
  the window does not own, so the display's end (the guest's own
  shutdown, the host's stop) ends it, as Cancel, and QEMU's own death
  ends it too: none stays on the screen after the VM. On Windows the
  system's message box, which the window owns, its OK named Turn Off,
  left of Cancel; the display's end ends it as Cancel too. Turn Off asks
  the host to end the VM; Cancel, or the question dismissed, leaves the
  window and the VM running, nothing held in the guest and the input
  released. From
  the close to the answer nothing of the window's input reaches the guest:
  not a key that goes down after the close let the keys go (F4 of Alt+F4
  on Windows, which SDL hands over after the close), nor the keys and
  clicks the question takes, nor their ups. Where no question can show,
  the close keeps the VM running and logs why; the VM is then turned off
  by the guest's own shutdown or the host's stop (reims-ctl stop). The one
  case known to reach it is a Linux host whose window draws no more (its
  GPU lost, or no swapchain) in a Wayland session without zenity, or with
  no X server. zenity's question and Windows' message box show on a
  thread of their own, so while either is up the windows' frames keep
  drawing and the library's UI thread runs on: another display's window
  takes its clicks and keys, and the guest's cursor and modes reach the
  windows. Only SDL's own X11 dialog holds the UI thread while it is up:
  the frames keep drawing, and the windows' events wait. When to ask is
  as on macOS. The window closes at the display's release, once its
  swapchain is gone.
  `test: close::a_close_asks_only_where_the_host_would_hear_of_it`,
  `test: close::only_turn_off_tells_the_host`,
  `test: sdl::shell::a_close_asks_where_the_host_hears_and_tells_it_once_turned_off`,
  `test: native::sdl_thread::input::a_cancelled_close_leaves_nothing_held_and_the_input_goes_on`,
  `test: native::sdl_thread::input::a_key_down_after_the_close_s_lift_never_reaches_the_guest`,
  `test: native::sdl_thread::question::the_question_s_words_are_macos_s_in_the_font`,
  `test: native::sdl_thread::question::the_font_scales_with_the_density`,
  `test: native::sdl_thread::question::the_question_is_laid_out_at_the_screen_s_scale`,
  `test: native::sdl_thread::question::return_and_escape_cancel_and_space_answers_the_focus`,
  `test: native::sdl_thread::question::a_click_answers_the_button_it_went_down_and_up_on`,
  `test: native::sdl_thread::question::a_save_under_way_shows_no_turn_off`,
  `test: surface::an_overlay_is_drawn_and_told_unshown_once`,
  `test: reims-vgpu::graphics::sink::the_window_s_overlay_is_drawn_over_everything_in_a_pass_of_its_own`,
  `test: native::sdl_thread::sdl::the_question_s_default_is_cancel`,
  `test: native::sdl_thread::sdl::a_window_nobody_sees_on_wayland_asks_in_a_dialog_first`,
  `test: native::sdl_thread::sdl::an_answer_is_turn_off_only_by_its_button`,
  `test: native::sdl_thread::dialog::the_display_s_end_ends_its_question_s_zenity`,
  `test: native::sdl_thread::dialog::a_question_ends_with_the_process_that_asked_it`,
  `test: native::sdl_thread::dialog::a_question_outlives_the_thread_that_opened_it`,
  `test: native::sdl_thread::dialog::the_display_s_end_ends_its_dialog_shown_or_not`,
  `test: native::sdl_thread::dialog::zenity_asks_with_sdl_s_arguments_and_its_stdout_answers`,
  `test: native::sdl_thread::dialog::zenity_s_answer_is_turn_off_only_by_its_button`,
  `test: native::sdl_thread::dialog::the_message_box_says_turn_off_left_of_cancel_the_default`,
  `test: native::windows::a_message_box_s_answer_is_turn_off_only_by_its_ok`,
  `manual` (the question on Wayland without zenity, X11 and Windows;
  Cancel, then Turn Off; on Windows with two displays, the other window
  taking clicks and keys while the question is up)
- On a Windows host, a restart, shutdown or sign-out of Windows doesn't turn
  the VM off unasked: the window holds it, and Windows' own screen, which
  lets the person cancel or go on anyway, says "macOS is running in this VM.
  Cancel, and shut macOS down first." While the VM is being saved it says "This
  VM is being saved, and turns off by itself." Once the VM has ended nothing
  holds Windows. The guest is told nothing, as the person may cancel. A VM
  with no window ends with Windows, which lets only a window hold it.
  `test: native::windows::a_window_holds_the_session_s_end_with_a_reason`,
  `manual` (Restart in the Start menu with a guest at its desktop; not walked
  yet, so Windows' screen is as Microsoft documents it)
- On a Linux host, a log-out, restart or shutdown doesn't cut the VM's power unasked: reims-ctl,
  beside QEMU, holds the lock the desktop heeds, whose words are "macOS is running in NAME. Shut
  macOS down first." (GNOME's and MATE's own dialog, logind's refusal in sway and the like), and in
  Plasma the window's own close asks. Where the session ends all the same, macOS is shut down
  first, for up to 30 s, window or none; a VM that is paused or at its firmware is turned off at
  once. QEMU's own end at a signal is as ever.
  `test: reims-ctl::shutdown_lock::each_desktop_gets_the_lock_it_heeds`,
  `test: reims-ctl::shutdown_lock::systemd_stops_the_process_before_qemu`,
  `test: reims-ctl::runtime::a_session_s_end_shuts_macos_down_and_waits_for_no_guest_that_cannot_answer`,
  `test: reims-ctl::runtime::a_session_s_end_beside_a_stop_under_way_ends_the_vm_once`,
  `manual` (Log Out in GNOME with a guest at its desktop: the dialog names the VM; not walked yet)
- A GPU the driver reports lost, which the library makes no new device for:
  the window stays open and keeps the last frame it showed, and draws no
  more. Its swapchain makes no Vulkan call on the lost device from then on,
  and none is made again; a window opened after the loss stays empty. Only
  the destroys at the window's end reach the device. The person is told, once
  a window that showed a frame, on every host OS: the title gains " - the GPU
  has stopped, the VM runs on"; the dialog a close asks in (never drawn in
  the window) says "The GPU has stopped", that the VM runs on and that
  `reims-ctl stop` shuts macOS down, and offers Turn Off
  beside Keep Running, the default (Windows' box names that one Cancel); and
  QEMU's stderr gets `reims-vgpu: window stopped: display N: <why>`, which
  reims-ctl's `show` and pane tell from. The guest runs on with its input, so
  it shuts down as it always does. A restart of macOS ends the VM instead,
  its window with it, as the VM would come up with no picture; reims-ctl shows
  why. A later close says the same as the dialog. While the VM is being saved
  no dialog comes.
  `test: reims-vgpu::graphics::tests::reset_walks::a_machine_s_reset_after_the_gpu_is_lost_ends_the_process`,
  `test: native::sdl_thread::ui::a_gpu_lost_under_a_window_is_told_in_the_log_the_title_and_a_dialog`,
  `test: present::a_device_lost_after_a_frame_is_told_the_person_once`,
  `test: close::a_lost_gpu_is_told_with_keep_running_the_default`,
  `test: present::a_lost_device_s_presenter_is_kept_and_asked_no_more`,
  `test: reims-vgpu-vulkan::rt_platform::swapchain::a_lost_device_s_swapchain_makes_no_vulkan_call_but_its_end_s_destroys_on_vulkan`,
  `test: reims-vgpu::graphics::rt_window::on_vulkan_a_lost_device_s_sink_asks_for_no_surface`,
  `manual` (a boot whose rt device is lost: a UHD 630 under Windows)
- A window that showed a frame and whose surface the window system then takes away, with the GPU
  well, comes back by itself: a new surface is asked for at once, after 8 ms and after 100 ms, and
  then once a second for as long as it takes, whether the guest draws or not. So is one where the
  window system refuses the old surface every swapchain for a second, unless the window has no
  pixels, as a minimized one. Meanwhile it keeps its
  last frame, the guest runs on with its input and sound, and QEMU's stderr is told nothing. From
  about 3 s on its title gains " - the picture stands still, trying again", until it shows again;
  another display's window keeps its own title. A window that never showed a frame still stays empty
  after a few tries, which reims-ctl's start says.
  `test: close::a_window_whose_picture_is_gone_says_so_in_its_title`,
  `test: present::a_window_that_showed_asks_each_second_until_it_shows_again`,
  `test: native::sdl_thread::ui::a_window_whose_surface_goes_for_seconds_shows_again_by_itself`,
  `test: present::a_device_lost_while_the_surface_is_gone_is_told_the_person`,
  `test: present::a_surface_refused_for_long_is_let_go_by_a_window_that_showed`,
  `test: reims-vgpu-vulkan::swapchain::a_surface_refused_for_a_second_says_so_and_a_minimized_window_s_never`,
  `test: reims-vgpu-vulkan::rt_platform::swapchain::a_lost_surface_s_swapchain_ends_its_draws_on_vulkan`
- A VM the host stopped because its disk is full (QEMU holds the write that found it so): the window
  keeps its last frame, so the person is told each time, on every host OS: the title gains " - the
  disk is full, the VM waits", and the dialog a close asks in says "This computer's disk is full",
  that nothing in the VM is lost, and to free some space. Resume, the default, runs the VM again, as
  `reims-ctl resume` does; where there is still no room the VM stops again and the dialog comes
  back. Turn Off beside it cuts the VM's power. A dialog dismissed resumes. A VM resumed from
  elsewhere, as by reims-ctl, takes the note out of the title, and the dialog still up then does
  nothing by Resume. With several displays the dialog is over one of their windows. While the VM is
  being saved no dialog comes.
  `test: close::a_vm_that_waits_for_room_is_told_with_resume_the_default`,
  `test: native::sdl_thread::ui::a_full_disk_is_told_in_the_title_and_a_question_that_resumes`,
  `test: native::sdl_thread::question::a_full_disk_s_question_offers_resume_and_turn_off`,
  `manual` (a boot with the VM's disk on a small file system, filled from the host: the title and the
  dialog, then room, Resume, and the title back)
- A VM that stands still because this computer's disk has not answered it for 25 s: the title gains
  " - this computer's disk does not answer, the VM waits", on every host OS, and loses it as the VM
  runs again, which it does by itself. No dialog comes, and Turn Off in a close's cuts the VM's power
  meanwhile: QEMU gives the disk 10 s more, and ends without it.
  `test: close::a_vm_that_waits_for_the_disk_is_told_in_the_title`,
  `test: reims-vgpu::graphics::tests::what_stands_the_vm_still_is_in_the_title`
- A VM the hypervisor gave up on (QEMU's `internal-error`): nothing resumes it, and the window keeps
  its last frame. The title gains " - the VM has stopped", and the dialog a close asks in comes by
  itself, "The VM has stopped": that this computer's hypervisor could not go on with it, and to turn
  it off and start it again, with Turn Off and Not Now, the default, which leaves the window as it
  is. A later close says the same. While the VM is being saved no dialog comes.
  `test: close::a_vm_the_hypervisor_gave_up_on_is_told_with_turn_off`,
  `test: native::sdl_thread::question::a_stopped_vm_s_question_offers_turn_off_and_a_late_one_s_ok`,
  `test: reims-vgpu::graphics::tests::what_stands_the_vm_still_is_in_the_title`
- Turn Off that does not end the VM, as where the host waits for the GPU or for a disk that went
  away: a close within 10 s of it tells the host again, and a later one says "The VM is still turning
  off" and that `reims-ctl stop --force` ends it at once, with OK alone.
  `test: close::a_turn_off_that_does_not_end_the_vm_is_told`
- The title of a VM that is being saved gains " - being saved" until the save ends, and that of one
  whose guest restarts while the GPU still runs the work from before it, from 2 s on, " - restarting,
  waiting for the GPU" until it has. Neither asks anything.
  `test: close::a_save_and_a_restart_that_waits_are_told_in_the_title`,
  `test: reims-vgpu::graphics::tests::a_reset_waits_on_while_its_gpu_work_completes`
- A Wayland compositor that ends under the VM (a crash, or a logout that keeps
  the VM) takes the window with it, and none comes back until the VM is
  started again. The VM runs on, every key and button held goes up, the
  library's UI thread waits at no cost, and QEMU's stderr gets one line,
  `reims-vgpu: no window: the desktop this VM's window was on has ended`, which
  reims-ctl's `show` and pane tell from.
  `test: native::sdl_thread::ui::once_the_desktop_ended_the_ui_thread_waits_for_work_not_in_sdl`,
  `manual` (sway killed under a VM)
- The host's screen stays on while the guest plays a video in a window that
  shows, as on macOS ("The picture"), on Windows hosts too: SDL asks the
  session over D-Bus, else the Wayland compositor or the X server, and on
  Windows the system. Where none takes it, the log says so once for each
  video and the screen follows the host's settings.
  `test: native::sdl_thread::ui::sdl_keeps_the_screen_on_while_a_video_shows`,
  `manual` (a film on a VM boot past the host's idle time)

Not on Linux: a menu bar, Dock icon or ⌘Tab entry (the compositor's task
bar shows the window, as `reims-vgpu`), the camera-housing fit, and, on X11,
a touchpad's gesture phases ("Scrolling").

## Not provided

- SDL3's window on macOS. It was never walked, was not exact while a drag
  resized a window that keeps a shape, and had every Mac install build SDL3
  with CMake. Every window on a Mac is AppKit's.
- Horizontal scrolling with QEMU's `usb-tablet`, which has no horizontal
  wheel: the firmware's, a guest without our kext's, and a VM with no window
  of ours.
- Fn/Globe: QEMU's USB keyboard cannot carry it.
- HDR output.
