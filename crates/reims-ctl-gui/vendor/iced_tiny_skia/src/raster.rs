use crate::core::image as raster;
use crate::core::{Rectangle, Size};
use crate::graphics;
use crate::pixels::{self, Area};

use rustc_hash::{FxHashMap, FxHashSet};
use std::cell::RefCell;
use std::collections::hash_map;

#[derive(Debug)]
pub struct Pipeline {
    cache: RefCell<Cache>,
}

impl Pipeline {
    pub fn new() -> Self {
        Self {
            cache: RefCell::new(Cache::default()),
        }
    }

    pub fn load(
        &self,
        handle: &raster::Handle,
    ) -> Result<raster::Allocation, raster::Error> {
        let mut cache = self.cache.borrow_mut();
        let image = cache.allocate(handle)?;

        #[allow(unsafe_code)]
        Ok(unsafe {
            raster::allocate(handle, Size::new(image.width(), image.height()))
        })
    }

    pub fn dimensions(&self, handle: &raster::Handle) -> Option<Size<u32>> {
        let mut cache = self.cache.borrow_mut();
        let image = cache.allocate(handle).ok()?;

        Some(Size::new(image.width(), image.height()))
    }

    pub fn draw(
        &mut self,
        handle: &raster::Handle,
        filter_method: raster::FilterMethod,
        bounds: Rectangle,
        opacity: f32,
        pixels: &mut tiny_skia::PixmapMut<'_>,
        transform: tiny_skia::Transform,
        clip_mask: Option<&tiny_skia::Mask>,
    ) {
        let mut cache = self.cache.borrow_mut();

        let Ok(image) = cache.allocate(handle) else {
            return;
        };

        let width_scale = bounds.width / image.width() as f32;
        let height_scale = bounds.height / image.height() as f32;

        let transform = transform.pre_scale(width_scale, height_scale);

        let quality = match filter_method {
            raster::FilterMethod::Linear => tiny_skia::FilterQuality::Bilinear,
            raster::FilterMethod::Nearest => tiny_skia::FilterQuality::Nearest,
        };

        pixels.draw_pixmap(
            (bounds.x / width_scale) as i32,
            (bounds.y / height_scale) as i32,
            image,
            &tiny_skia::PixmapPaint {
                quality,
                opacity,
                ..Default::default()
            },
            transform,
            clip_mask,
        );
    }

    /// reims-vgpu: [`Self::draw`] of an image that is not turned, in
    /// `physical_bounds`. It is scaled once for a size and copied from there.
    pub fn draw_scaled(
        &mut self,
        handle: &raster::Handle,
        filter_method: raster::FilterMethod,
        physical_bounds: Rectangle,
        opacity: f32,
        pixels: &mut tiny_skia::PixmapMut<'_>,
        area: Area,
    ) {
        let mut cache = self.cache.borrow_mut();
        let size = Size::new(
            physical_bounds.width.round() as u32,
            physical_bounds.height.round() as u32,
        );

        if let Some(image) = cache.scale(handle, filter_method, size) {
            pixels::draw(
                pixels,
                area,
                image,
                // Half a pixel goes to the first one, as in a path.
                (physical_bounds.x - 0.5).ceil() as i32,
                (physical_bounds.y - 0.5).ceil() as i32,
                opacity,
            );
        }
    }

    pub fn trim_cache(&mut self) {
        self.cache.borrow_mut().trim();
    }
}

#[derive(Debug, Default)]
struct Cache {
    entries: FxHashMap<raster::Id, Option<Entry>>,
    hits: FxHashSet<raster::Id>,
    /// reims-vgpu: The images as scaled for the last frame.
    scaled: FxHashMap<(raster::Id, Size<u32>), Scaled>,
}

#[derive(Debug)]
struct Scaled {
    image: tiny_skia::Pixmap,
    filter_method: raster::FilterMethod,
    used: bool,
}

impl Cache {
    pub fn allocate(
        &mut self,
        handle: &raster::Handle,
    ) -> Result<tiny_skia::PixmapRef<'_>, raster::Error> {
        let id = handle.id();

        if let hash_map::Entry::Vacant(entry) = self.entries.entry(id) {
            let image = match graphics::image::load(handle) {
                Ok(image) => image,
                Err(error) => {
                    let _ = entry.insert(None);

                    return Err(error);
                }
            };

            if image.width() == 0 || image.height() == 0 {
                return Err(raster::Error::Empty);
            }

            let mut buffer =
                vec![0u32; image.width() as usize * image.height() as usize];

            for (i, pixel) in image.pixels().enumerate() {
                let [r, g, b, a] = pixel.0;

                buffer[i] = bytemuck::cast(
                    tiny_skia::ColorU8::from_rgba(b, g, r, a).premultiply(),
                );
            }

            let _ = entry.insert(Some(Entry {
                width: image.width(),
                height: image.height(),
                pixels: buffer,
            }));
        }

        let _ = self.hits.insert(id);

        Ok(self
            .entries
            .get(&id)
            .unwrap()
            .as_ref()
            .map(|entry| {
                tiny_skia::PixmapRef::from_bytes(
                    bytemuck::cast_slice(&entry.pixels),
                    entry.width,
                    entry.height,
                )
                .expect("Build pixmap from image bytes")
            })
            .expect("Image should be allocated"))
    }

    fn scale(
        &mut self,
        handle: &raster::Handle,
        filter_method: raster::FilterMethod,
        size: Size<u32>,
    ) -> Option<tiny_skia::PixmapRef<'_>> {
        let key = (handle.id(), size);
        let there = self
            .scaled
            .get(&key)
            .is_some_and(|scaled| scaled.filter_method == filter_method);

        if !there {
            let mut image = tiny_skia::Pixmap::new(size.width, size.height)?;
            let source = self.allocate(handle).ok()?;

            let quality = match filter_method {
                raster::FilterMethod::Linear => {
                    tiny_skia::FilterQuality::Bilinear
                }
                raster::FilterMethod::Nearest => {
                    tiny_skia::FilterQuality::Nearest
                }
            };

            image.draw_pixmap(
                0,
                0,
                source,
                &tiny_skia::PixmapPaint {
                    quality,
                    ..Default::default()
                },
                tiny_skia::Transform::from_scale(
                    size.width as f32 / source.width() as f32,
                    size.height as f32 / source.height() as f32,
                ),
                None,
            );

            let _ = self.scaled.insert(
                key,
                Scaled {
                    image,
                    filter_method,
                    used: true,
                },
            );
        }

        let _ = self.hits.insert(key.0);
        let scaled = self.scaled.get_mut(&key)?;
        scaled.used = true;

        Some(scaled.image.as_ref())
    }

    fn trim(&mut self) {
        self.scaled
            .retain(|_, scaled| std::mem::take(&mut scaled.used));
        self.entries.retain(|key, _| self.hits.contains(key));
        self.hits.clear();
    }
}

#[derive(Debug)]
struct Entry {
    width: u32,
    height: u32,
    pixels: Vec<u32>,
}
