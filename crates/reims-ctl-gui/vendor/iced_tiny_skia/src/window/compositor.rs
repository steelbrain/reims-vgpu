use crate::core::{Color, Rectangle, Size};
use crate::graphics::compositor::{self, Information};
use crate::graphics::damage;
use crate::graphics::error::{self, Error};
use crate::graphics::{self, Shell, Viewport};
use crate::{Layer, Renderer, Settings};

use std::collections::VecDeque;
use std::num::NonZeroU32;

pub struct Compositor {
    context: softbuffer::Context<Box<dyn compositor::Display>>,
    settings: Settings,
}

pub struct Surface {
    window: softbuffer::Surface<
        Box<dyn compositor::Display>,
        Box<dyn compositor::Window>,
    >,
    clip_mask: tiny_skia::Mask,
    layer_stack: VecDeque<Vec<Layer>>,
    background_color: Color,
    max_age: u8,
}

impl crate::graphics::Compositor for Compositor {
    type Renderer = Renderer;
    type Surface = Surface;

    async fn with_backend(
        settings: graphics::Settings,
        display: impl compositor::Display,
        _compatible_window: impl compositor::Window,
        _shell: Shell,
        backend: Option<&str>,
    ) -> Result<Self, Error> {
        match backend {
            None | Some("tiny-skia") | Some("tiny_skia") => {
                Ok(new(settings.into(), display))
            }
            Some(backend) => Err(Error::GraphicsAdapterNotFound {
                backend: "tiny-skia",
                reason: error::Reason::DidNotMatch {
                    preferred_backend: backend.to_owned(),
                },
            }),
        }
    }

    fn create_renderer(&self) -> Self::Renderer {
        Renderer::new(
            self.settings.default_font,
            self.settings.default_text_size,
        )
    }

    fn create_surface<W: compositor::Window + Clone>(
        &mut self,
        window: W,
        width: u32,
        height: u32,
    ) -> Self::Surface {
        let window = softbuffer::Surface::new(
            &self.context,
            Box::new(window.clone()) as _,
        )
        .expect("Create softbuffer surface for window");

        let mut surface = Surface {
            window,
            clip_mask: tiny_skia::Mask::new(1, 1).expect("Create clip mask"),
            layer_stack: VecDeque::new(),
            background_color: Color::BLACK,
            max_age: 0,
        };

        if width > 0 && height > 0 {
            self.configure_surface(&mut surface, width, height);
        }

        surface
    }

    fn configure_surface(
        &mut self,
        surface: &mut Self::Surface,
        width: u32,
        height: u32,
    ) {
        surface
            .window
            .resize(
                NonZeroU32::new(width).expect("Non-zero width"),
                NonZeroU32::new(height).expect("Non-zero height"),
            )
            .expect("Resize surface");

        surface.clip_mask =
            tiny_skia::Mask::new(width, height).expect("Create clip mask");
        surface.layer_stack.clear();
    }

    fn information(&self) -> Information {
        Information {
            adapter: String::from("CPU"),
            backend: String::from("tiny-skia"),
        }
    }

    fn present(
        &mut self,
        renderer: &mut Self::Renderer,
        surface: &mut Self::Surface,
        viewport: &Viewport,
        background_color: Color,
        on_pre_present: impl FnOnce(),
    ) -> Result<(), compositor::SurfaceError> {
        present(
            renderer,
            surface,
            viewport,
            background_color,
            on_pre_present,
        )
    }

    fn screenshot(
        &mut self,
        renderer: &mut Self::Renderer,
        viewport: &Viewport,
        background_color: Color,
    ) -> Vec<u8> {
        screenshot(renderer, viewport, background_color)
    }
}

pub fn new(
    settings: Settings,
    display: impl compositor::Display,
) -> Compositor {
    #[allow(unsafe_code)]
    let context = softbuffer::Context::new(Box::new(display) as _)
        .expect("Create softbuffer context");

    Compositor { context, settings }
}

pub fn present(
    renderer: &mut Renderer,
    surface: &mut Surface,
    viewport: &Viewport,
    background_color: Color,
    on_pre_present: impl FnOnce(),
) -> Result<(), compositor::SurfaceError> {
    let physical_size = viewport.physical_size();

    let mut buffer = surface
        .window
        .buffer_mut()
        .map_err(|_| compositor::SurfaceError::Lost)?;

    let last_layers = {
        let age = buffer.age();

        surface.max_age = surface.max_age.max(age);
        surface.layer_stack.truncate(surface.max_age as usize);

        if age > 0 {
            surface.layer_stack.get(age as usize - 1)
        } else {
            None
        }
    };

    let damage = last_layers
        .and_then(|last_layers| {
            (surface.background_color == background_color).then(|| {
                damage::diff(
                    last_layers,
                    renderer.layers(),
                    |layer| vec![layer.bounds],
                    Layer::damage,
                )
            })
        })
        .unwrap_or_else(|| vec![Rectangle::with_size(viewport.logical_size())]);

    // reims-vgpu: Where the window draws in another buffer than the one that it
    // shows, as on Wayland, the system keeps that one whole, and is told what
    // changed since. A window that is copied to can have lost what it showed.
    let window = Rectangle::with_size(viewport.logical_size());
    let changes = (buffer.age() > 1).then(|| {
        surface
            .layer_stack
            .front()
            .filter(|_| surface.background_color == background_color)
            .map(|last_layers| {
                damage::diff(
                    last_layers,
                    renderer.layers(),
                    |layer| vec![layer.bounds],
                    Layer::damage,
                )
            })
            .map_or_else(|| vec![window], |changes| regions(changes, window))
    });

    if damage.is_empty() {
        if let Some(last_layers) = last_layers {
            surface.layer_stack.push_front(last_layers.clone());
        }
    } else {
        surface.layer_stack.push_front(renderer.layers().to_vec());
        surface.background_color = background_color;

        // reims-vgpu: `regions` in place of iced's `damage::group`.
        let damage = regions(damage, window);

        let mut pixels = tiny_skia::PixmapMut::from_bytes(
            bytemuck::cast_slice_mut(&mut buffer),
            physical_size.width,
            physical_size.height,
        )
        .expect("Create pixel map");

        renderer.draw(
            &mut pixels,
            &mut surface.clip_mask,
            viewport,
            &damage,
            background_color,
        );
    }

    on_pre_present();

    match changes {
        Some(changes) => buffer.present_with_damage(&damaged(
            changes,
            viewport.scale_factor(),
            physical_size,
        )),
        None => buffer.present(),
    }
    .map_err(|_| compositor::SurfaceError::Lost)
}

/// reims-vgpu: What a window of `size` pixels tells the system of `changes`: one
/// pixel where nothing changed, never nothing.
///
/// KWin takes no new buffer in for a commit without damage. Where it reads the
/// window's memory with no copy, through /dev/udmabuf, it then holds the buffer
/// before that one, and the next `buffer_mut` waits for it without end.
pub fn damaged(
    changes: Vec<Rectangle>,
    scale_factor: f32,
    size: Size<u32>,
) -> Vec<softbuffer::Rect> {
    let mut damage: Vec<_> = changes
        .into_iter()
        .filter_map(|region| pixels(region * scale_factor, size))
        .collect();

    if damage.is_empty() {
        damage.push(softbuffer::Rect {
            x: 0,
            y: 0,
            width: NonZeroU32::MIN,
            height: NonZeroU32::MIN,
        });
    }

    damage
}

/// reims-vgpu: The pixels of a window of `size` that `region` touches.
fn pixels(region: Rectangle, size: Size<u32>) -> Option<softbuffer::Rect> {
    let (x, y) = (region.x.max(0.0) as u32, region.y.max(0.0) as u32);
    let end = |at: f32, most: u32| (at.ceil() as u32).min(most);

    Some(softbuffer::Rect {
        x,
        y,
        width: NonZeroU32::new(
            end(region.x + region.width, size.width).checked_sub(x)?,
        )?,
        height: NonZeroU32::new(
            end(region.y + region.height, size.height).checked_sub(y)?,
        )?,
    })
}

/// reims-vgpu: The regions of `window` to draw for `damage`, joined wherever
/// one box about some of them costs less than each of them alone.
///
/// A region costs its area, and a path that its edge cuts is drawn through a mask
/// of the window's size, which takes as long as about an eighth of the window. A
/// scrolled page is some 50 changes, one for each line of text and each field:
/// here they are one box, and its scrollbar another. Two small changes far apart
/// stay two.
pub fn regions(damage: Vec<Rectangle>, window: Rectangle) -> Vec<Rectangle> {
    let each = window.area() / 8.0;
    let mut regions: Vec<Rectangle> = Vec::new();

    for region in damage {
        let Some(mut region) = region.intersection(&window) else {
            continue;
        };

        // A box that took one in may now be worth joining with another.
        while let Some(near) = regions.iter().position(|other| {
            region.union(other).area() <= region.area() + other.area() + each
        }) {
            region = region.union(&regions.swap_remove(near));
        }

        regions.push(region);
    }

    regions
}

pub fn screenshot(
    renderer: &mut Renderer,
    viewport: &Viewport,
    background_color: Color,
) -> Vec<u8> {
    let size = viewport.physical_size();

    let mut offscreen_buffer: Vec<u32> =
        vec![0; size.width as usize * size.height as usize];

    let mut clip_mask = tiny_skia::Mask::new(size.width, size.height)
        .expect("Create clip mask");

    renderer.draw(
        &mut tiny_skia::PixmapMut::from_bytes(
            bytemuck::cast_slice_mut(&mut offscreen_buffer),
            size.width,
            size.height,
        )
        .expect("Create offscreen pixel map"),
        &mut clip_mask,
        viewport,
        &[Rectangle::with_size(Size::new(
            size.width as f32,
            size.height as f32,
        ))],
        background_color,
    );

    offscreen_buffer.iter().fold(
        Vec::with_capacity(offscreen_buffer.len() * 4),
        |mut acc, pixel| {
            const A_MASK: u32 = 0xFF_00_00_00;
            const R_MASK: u32 = 0x00_FF_00_00;
            const G_MASK: u32 = 0x00_00_FF_00;
            const B_MASK: u32 = 0x00_00_00_FF;

            let a = ((A_MASK & pixel) >> 24) as u8;
            let r = ((R_MASK & pixel) >> 16) as u8;
            let g = ((G_MASK & pixel) >> 8) as u8;
            let b = (B_MASK & pixel) as u8;

            acc.extend([r, g, b, a]);
            acc
        },
    )
}
