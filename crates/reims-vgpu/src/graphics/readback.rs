//! A graphics display's window sink that reads its frames back to the host, for GPUs whose
//! Vulkan window-system integration loses the device (NVIDIA Pascal / GTX 10xx on Windows:
//! `vkQueueSubmit2` answers `ERROR_DEVICE_LOST` at the first write of a window's swapchain image,
//! and the runtime's device is gone for good).
//!
//! The draw is the headless one: [`ScanoutDraw::encode`] draws the display into a texture of our
//! own, here an off-screen one, not a swapchain's image; the frame is then read back with
//! [`RtTexture::read_pixels`] (rt's `getBytes:`, which copies the image into a buffer and waits
//! for the GPU) and handed to the window as pixels through GDI (`StretchDIBits`). No Vulkan
//! surface, swapchain or present is made: the window is the SDL one, its `HWND` the target's
//! native handle.
//!
//! Selected with `REIMS_VGPU_READBACK_PRESENT=1` (`graphics::scanout_sink`).

use std::sync::Arc;

use reims_vgpu_graphics::region::Region;
use reims_vgpu_vulkan::RtPlatform;
use reims_vgpu_vulkan::core::platform::Platform as _;
use reims_vgpu_vulkan::core::platform::command::CommandBuffer as _;
use reims_vgpu_vulkan::core::platform::device::GpuDevice as _;
use reims_vgpu_vulkan::core::platform::values::TextureDesc;
use reims_vgpu_vulkan::core::raise::OnFault;
use reims_vgpu_vulkan::rt_platform::RtObj;
use reims_vgpu_vulkan::rt_platform::texture::RtTexture;
use reims_vgpu_window::{
    Drawn, DrawnCursor, DrawnOverlay, FrameSink, PixelRect, Presenter, VulkanTarget, WindowSystem,
};

use super::sink::ScanoutDraw;
use super::{Presented, Shown};
use crate::entry;
use crate::entry::no_catch;

/// `MTLPixelFormatBGRA8Unorm`: the byte order Windows hands a 32-bit `BI_RGB` bitmap.
const BGRA8_UNORM: u64 = 80;
/// `MTLTextureUsageShaderRead` | `MTLTextureUsageRenderTarget`.
const USAGE: u64 = 1 | 4;

/// The sink of a graphics display that reads its frames back (the module doc).
pub(super) fn sink(
    platform: Arc<RtPlatform>,
    region: &Arc<Region>,
    shown: &Arc<Shown>,
    presented: &Arc<Presented<RtPlatform>>,
) -> Option<Arc<dyn FrameSink>> {
    let draw = ScanoutDraw::new(Arc::clone(&platform), region, shown, presented)?;
    Some(Arc::new(ReadbackSink {
        platform,
        draw: Arc::new(draw),
    }))
}

struct ReadbackSink {
    platform: Arc<RtPlatform>,
    draw: Arc<ScanoutDraw<RtPlatform>>,
}

impl FrameSink for ReadbackSink {
    fn presenter(&self, target: &dyn VulkanTarget) -> Option<Box<dyn Presenter>> {
        let hwnd = target.native_handle()?;
        Some(Box::new(ReadbackPresenter {
            platform: Arc::clone(&self.platform),
            draw: Arc::clone(&self.draw),
            hwnd,
            texture: None,
            size: (0, 0),
            pixels: Vec::new(),
            logged: false,
        }))
    }

    /// The window needs no Vulkan surface: every window system it has is one this presents to.
    fn presents_to(&self, _system: WindowSystem) -> Option<Result<(), String>> {
        Some(Ok(()))
    }
}

struct ReadbackPresenter {
    platform: Arc<RtPlatform>,
    draw: Arc<ScanoutDraw<RtPlatform>>,
    hwnd: isize,
    texture: Option<RtObj<RtTexture>>,
    size: (u64, u64),
    pixels: Vec<u8>,
    logged: bool,
}

impl ReadbackPresenter {
    fn make_texture(&self, width: u64, height: u64) -> Option<RtObj<RtTexture>> {
        let desc = self.platform.texture_descriptor(&TextureDesc {
            pixel_format: BGRA8_UNORM,
            width,
            height,
            usage: USAGE,
            resource_options: Some(0),
            ..TextureDesc::default()
        });
        no_catch(self.draw.device.new_texture(OnFault::Die, &desc))
    }
}

impl Presenter for ReadbackPresenter {
    fn draw(
        &mut self,
        drawable: (u64, u64),
        scale: f64,
        region: PixelRect,
        cursor: Option<&DrawnCursor>,
        overlay: Option<&DrawnOverlay>,
    ) -> Drawn {
        entry::run(|_| {
            let (width, height) = drawable;
            if width == 0 || height == 0 {
                return Drawn::Nothing;
            }
            self.draw.drawn(drawable, scale);
            if self.texture.is_none() || self.size != drawable {
                let Some(texture) = self.make_texture(width, height) else {
                    log::warn!(
                        target: "reims_vgpu::graphics",
                        "the read-back presenter made no off-screen texture of {width}x{height}: \
                         the window stays as it is"
                    );
                    return Drawn::Ended;
                };
                let row = usize::try_from(width.saturating_mul(4)).unwrap_or(0);
                let Some(len) = row.checked_mul(usize::try_from(height).unwrap_or(0)) else {
                    return Drawn::Ended;
                };
                self.pixels.resize(len, 0);
                self.texture = Some(texture);
                self.size = drawable;
            }
            if !self.logged {
                self.logged = true;
                log::info!(
                    target: "reims_vgpu::graphics",
                    "the window presents by read-back: each frame is drawn off-screen, read to \
                     the host and blitted through GDI, with no Vulkan swapchain ({width}x{height})"
                );
            }
            let Some(texture) = self.texture.as_ref() else {
                return Drawn::Ended;
            };
            let Some((command_buffer, presents)) =
                self.draw.encode(texture, region, cursor, overlay)
            else {
                return Drawn::Nothing;
            };
            presents.after(&command_buffer);
            no_catch(command_buffer.commit(OnFault::Die));
            // `getBytes:` needs the frame on the GPU before it reads it.
            no_catch(command_buffer.wait_until_completed(OnFault::Die));
            let row = usize::try_from(width.saturating_mul(4)).unwrap_or(0);
            texture.read_pixels(&mut self.pixels, row);
            blit(self.hwnd, &self.pixels, width, height);
            Drawn::Presented
        })
    }
}

/// Shows `pixels` (BGRA, `width` x `height`) in the client area of `hwnd`.
#[cfg(windows)]
fn blit(hwnd: isize, pixels: &[u8], width: u64, height: u64) {
    use windows_sys::Win32::Foundation::{HWND, RECT};
    use windows_sys::Win32::Graphics::Gdi::{
        BITMAPINFO, BITMAPINFOHEADER, BI_RGB, DIB_RGB_COLORS, GetDC, ReleaseDC, SRCCOPY,
        StretchDIBits,
    };
    use windows_sys::Win32::UI::WindowsAndMessaging::GetClientRect;

    if pixels.is_empty() {
        return;
    }
    let (Ok(w), Ok(h)) = (i32::try_from(width), i32::try_from(height)) else {
        return;
    };
    // SAFETY: the window's handle, live while SDL's window is (the presenter holds it for the
    // window's render thread, which ends before SDL's window), and a buffer of `w * h * 4` bytes
    // this draw filled.
    unsafe {
        let window = hwnd as HWND;
        let hdc = GetDC(window);
        if hdc.is_null() {
            return;
        }
        let mut client: RECT = std::mem::zeroed();
        if GetClientRect(window, &mut client) != 0 {
            let (cw, ch) = (client.right - client.left, client.bottom - client.top);
            if cw > 0 && ch > 0 {
                let mut info: BITMAPINFO = std::mem::zeroed();
                info.bmiHeader.biSize = std::mem::size_of::<BITMAPINFOHEADER>() as u32;
                info.bmiHeader.biWidth = w;
                // A negative height: the rows are stored top-down, as the display's are.
                info.bmiHeader.biHeight = -h;
                info.bmiHeader.biPlanes = 1;
                info.bmiHeader.biBitCount = 32;
                info.bmiHeader.biCompression = BI_RGB;
                StretchDIBits(
                    hdc,
                    0,
                    0,
                    cw,
                    ch,
                    0,
                    0,
                    w,
                    h,
                    pixels.as_ptr().cast(),
                    &info,
                    DIB_RGB_COLORS,
                    SRCCOPY,
                );
            }
        }
        ReleaseDC(window, hdc);
    }
}

#[cfg(not(windows))]
fn blit(_hwnd: isize, _pixels: &[u8], _width: u64, _height: u64) {}
