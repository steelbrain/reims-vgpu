//! The memory `--targets` has the pictures decoded into (framemd5.rs).

use std::collections::HashMap;
use std::sync::Arc;

use parking_lot::Mutex;
use reims_vgpu_video::vaapi::{
    Display, Frame, Target, TargetChecks, TargetCodec, TargetFor, TargetMemory, TargetShape,
};

/// The memories, and which picture each holds.
pub struct Targets {
    display: Display,
    codec: TargetCodec,
    checks: Arc<TargetChecks>,
    memories: Arc<Mutex<Memories>>,
    /// The pictures hashed from the memory, and those of formats the check
    /// did not pass, read back from the decoder's own surfaces.
    counts: [usize; 2],
}

#[derive(Default)]
struct Memories {
    /// Those no picture waits in, the last hashed from last.
    free: Vec<TargetMemory>,
    /// Those handed to a decode, by its access unit's id.
    given: HashMap<u64, TargetMemory>,
    /// Why a decode was handed none.
    refused: Option<String>,
}

impl Memories {
    fn import(&mut self, display: &Display, id: u64, shape: TargetShape) -> Result<Target, String> {
        let free = self.free.iter().rposition(|m| m.shape() == shape);
        let memory = match free {
            Some(at) => self.free.remove(at),
            None => TargetMemory::new(shape)?,
        };
        let target = memory.import(display)?;
        self.given.insert(id, memory);
        Ok(target)
    }
}

impl Targets {
    pub fn new(display: &Display, codec: TargetCodec) -> Result<Targets, String> {
        Ok(Targets {
            display: display.clone_ref(),
            codec,
            checks: Arc::new(TargetChecks::of(display, None)),
            memories: Arc::default(),
            counts: [0; 2],
        })
    }

    /// What access unit `id`'s decode asks its target of.
    pub fn target_for(&self, id: u64) -> Option<TargetFor> {
        let (display, codec) = (self.display.clone_ref(), self.codec);
        let (checks, memories) = (self.checks.clone(), self.memories.clone());
        Some(Box::new(move |shape, _| {
            checks.passed(codec, shape.format).ok()?;
            let mut memories = memories.lock();
            match memories.import(&display, id, shape) {
                Ok(target) => Some(target),
                Err(why) => {
                    memories.refused = Some(why);
                    None
                }
            }
        }))
    }

    /// `frame`'s crop from the memory it was decoded into, into `planes`,
    /// whose rows have `pad` spare bytes, and the memory overwritten;
    /// `false` where its decode was handed none, its format not passed.
    pub fn take(
        &mut self,
        frame: &Frame,
        planes: [&mut [u8]; 2],
        pad: usize,
    ) -> Result<bool, String> {
        let mut memories = self.memories.lock();
        if let Some(why) = memories.refused.take() {
            return Err(format!("no target: {why}"));
        }
        let mut memory = match (memories.given.remove(&frame.id()), frame.is_in_target()) {
            (Some(memory), true) => memory,
            (None, false) => {
                self.counts[1] += 1;
                return Ok(false);
            }
            (given, _) => {
                return Err(format!(
                    "frame {}: handed a target: {}, in one: {}",
                    frame.id(),
                    given.is_some(),
                    frame.is_in_target()
                ));
            }
        };
        frame.sync().map_err(|e| e.to_string())?;
        let (x, y) = frame.crop_origin();
        let (x, y) = (x as usize, y as usize);
        let width = frame.width() as usize;
        for (plane, bytes) in planes.into_iter().enumerate() {
            let sample = memory.shape().format.bytes_per_sample() as usize;
            let row = width * sample;
            let first = y >> plane;
            for (n, line) in bytes.chunks_mut(row + pad).enumerate() {
                line[..row].copy_from_slice(memory.samples(plane, x, first + n, width));
            }
        }
        memory.scribble();
        memories.free.push(memory);
        self.counts[0] += 1;
        Ok(true)
    }

    pub fn summary(&self) -> String {
        let [memory, own] = self.counts;
        format!("{memory} frames in targets overwritten once read, {own} in the decoder's own")
    }
}
