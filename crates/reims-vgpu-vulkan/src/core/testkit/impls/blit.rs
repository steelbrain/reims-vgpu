//! Fake: the `platform/blit.rs` traits over the fake models (architecture 13.2).
//!
//! Every blit command is ordered: each logs its selector and arguments (`fake::calllog`) and
//! consults the script (`fake::script`); see `fake::impls` for the outcome channels.

use std::ops::Range;

use super::super::calllog::Arg;
use super::super::objects::{Fk, kind};
use super::super::platform::FakePlatform;
use super::res_id;
use crate::core::platform::Encoded;
use crate::core::platform::blit::*;
use crate::core::raise::{OnFault, RaiseResult};
use crate::core::testkit::script::{Policy, Step};

/// The name the fake logs and scripts [`BlitEncoder::copy_from_guest_ram`] under, with the runs
/// (each run's start and end, in order), the destination and its offset: no selector of Metal's
/// names it. It copies where the device copies the guest's RAM
/// ([`World::copy_guest_ram`](super::super::objects::World::copy_guest_ram)), unless a scripted
/// value says otherwise.
pub const GUEST_RAM_TO_BUFFER: &str = "copyFromGuestRam:toBuffer:destinationOffset: (no Metal)";

/// The name the fake logs and scripts [`BlitEncoder::copy_from_guest_ram_at`] under, with the
/// destination, each run's byte of it, in order, and the runs, as [`GUEST_RAM_TO_BUFFER`] logs
/// them.
pub const GUEST_RAM_RUNS_TO_BUFFER: &str = "copyFromGuestRamRuns:toBuffer: (no Metal)";

/// The name the fake logs and scripts [`BlitEncoder::copy_to_guest_ram`] under, with the source,
/// each run's byte of it, in order, and the runs, as [`GUEST_RAM_TO_BUFFER`] logs them.
pub const BUFFER_TO_GUEST_RAM: &str = "copyFromBuffer:toGuestRamRuns: (no Metal)";

/// The runs as the fake logs them: each run's start and end, in order.
fn runs_arg(runs: &[Range<u64>]) -> Arg {
    Arg::U64s(runs.iter().flat_map(|r| [r.start, r.end]).collect())
}

impl Fk<kind::BlitEncoder> {
    /// A blit command: logged, with the script's death or raise answered as [`Fk::act`] answers
    /// them; refused, recording nothing, where the script answers nil for it ([`Step::Nil`], the
    /// platform's refusal of the command), else recorded. A copy between indirect command
    /// buffers is the exception: refused unless the script answers a value ([`Step::Value`]), as
    /// the Vulkan platform refuses every one.
    fn blit_act(&self, policy: Policy, sel: &'static str, args: Vec<Arg>) -> RaiseResult<Encoded> {
        let step = self.call(sel, args);
        step.throws(policy, sel)?;
        Ok(if step.is_nil() {
            Encoded::REFUSED
        } else {
            Encoded::RECORDED
        })
    }
}

impl BlitEncoder<FakePlatform> for Fk<kind::BlitEncoder> {
    fn copy_from_guest_ram(
        &self,
        on: OnFault,
        runs: &[Range<u64>],
        destination: &<FakePlatform as crate::core::platform::Platform>::Buffer,
        destination_offset: u64,
    ) -> RaiseResult<bool> {
        let copies = self.world().copies_guest_ram();
        let args = vec![
            runs_arg(runs),
            Arg::obj(destination),
            Arg::U64(destination_offset),
        ];
        self.thr(Policy::On(on), GUEST_RAM_TO_BUFFER, args, || copies)
    }

    fn copy_from_guest_ram_at(
        &self,
        on: OnFault,
        runs: &[(u64, Range<u64>)],
        destination: &<FakePlatform as crate::core::platform::Platform>::Buffer,
    ) -> RaiseResult<bool> {
        let copies = self.world().copies_guest_ram();
        let (at, runs): (Vec<u64>, Vec<Range<u64>>) = runs.iter().cloned().unzip();
        let args = vec![Arg::obj(destination), Arg::U64s(at), runs_arg(&runs)];
        self.thr(Policy::On(on), GUEST_RAM_RUNS_TO_BUFFER, args, || copies)
    }

    fn copy_to_guest_ram(
        &self,
        on: OnFault,
        source: &<FakePlatform as crate::core::platform::Platform>::Buffer,
        runs: &[(u64, Range<u64>)],
    ) -> RaiseResult<bool> {
        let copies = self.world().copies_guest_ram();
        let (at, runs): (Vec<u64>, Vec<Range<u64>>) = runs.iter().cloned().unzip();
        let args = vec![Arg::obj(source), Arg::U64s(at), runs_arg(&runs)];
        self.thr(Policy::On(on), BUFFER_TO_GUEST_RAM, args, || copies)
    }

    /// Each command is logged, then answered as the script says ([`Self::blit_act`]).
    fn encode(&self, on: OnFault, cmd: BlitCmd<'_, FakePlatform>) -> RaiseResult<Encoded> {
        let sel = cmd.selector();
        match cmd {
            BlitCmd::CopyBufferToTexture {
                source_buffer,
                source_offset,
                source_bytes_per_row,
                source_bytes_per_image,
                source_size,
                destination_texture,
                destination_slice,
                destination_level,
                destination_origin,
            } => self.blit_act(
                Policy::Caught,
                sel,
                vec![
                    Arg::obj(source_buffer),
                    Arg::U64(source_offset),
                    Arg::U64(source_bytes_per_row),
                    Arg::U64(source_bytes_per_image),
                    Arg::val(&source_size),
                    Arg::obj(destination_texture),
                    Arg::U64(destination_slice),
                    Arg::U64(destination_level),
                    Arg::val(&destination_origin),
                ],
            ),
            BlitCmd::CopyBufferToTextureOptions {
                source_buffer,
                source_offset,
                source_bytes_per_row,
                source_bytes_per_image,
                source_size,
                destination_texture,
                destination_slice,
                destination_level,
                destination_origin,
                options,
            } => self.blit_act(
                Policy::Caught,
                sel,
                vec![
                    Arg::opt(source_buffer),
                    Arg::U64(source_offset),
                    Arg::U64(source_bytes_per_row),
                    Arg::U64(source_bytes_per_image),
                    Arg::val(&source_size),
                    Arg::opt(destination_texture),
                    Arg::U64(destination_slice),
                    Arg::U64(destination_level),
                    Arg::val(&destination_origin),
                    Arg::U64(options),
                ],
            ),
            BlitCmd::CopyBufferToBuffer {
                source_buffer,
                source_offset,
                destination_buffer,
                destination_offset,
                size,
            } => self.blit_act(
                Policy::Caught,
                sel,
                vec![
                    Arg::opt(source_buffer),
                    Arg::U64(source_offset),
                    Arg::opt(destination_buffer),
                    Arg::U64(destination_offset),
                    Arg::U64(size),
                ],
            ),
            BlitCmd::CopyTextureToBuffer {
                source_texture,
                source_slice,
                source_level,
                source_origin,
                source_size,
                destination_buffer,
                destination_offset,
                destination_bytes_per_row,
                destination_bytes_per_image,
            } => self.blit_act(
                Policy::Caught,
                sel,
                vec![
                    Arg::obj(source_texture),
                    Arg::U64(source_slice),
                    Arg::U64(source_level),
                    Arg::val(&source_origin),
                    Arg::val(&source_size),
                    Arg::obj(destination_buffer),
                    Arg::U64(destination_offset),
                    Arg::U64(destination_bytes_per_row),
                    Arg::U64(destination_bytes_per_image),
                ],
            ),
            BlitCmd::CopyTextureToBufferOptions {
                source_texture,
                source_slice,
                source_level,
                source_origin,
                source_size,
                destination_buffer,
                destination_offset,
                destination_bytes_per_row,
                destination_bytes_per_image,
                options,
            } => self.blit_act(
                Policy::Caught,
                sel,
                vec![
                    Arg::opt(source_texture),
                    Arg::U64(source_slice),
                    Arg::U64(source_level),
                    Arg::val(&source_origin),
                    Arg::val(&source_size),
                    Arg::opt(destination_buffer),
                    Arg::U64(destination_offset),
                    Arg::U64(destination_bytes_per_row),
                    Arg::U64(destination_bytes_per_image),
                    Arg::U64(options),
                ],
            ),
            BlitCmd::CopyTextureRegion {
                source_texture,
                source_slice,
                source_level,
                source_origin,
                source_size,
                destination_texture,
                destination_slice,
                destination_level,
                destination_origin,
            } => self.blit_act(
                Policy::Caught,
                sel,
                vec![
                    Arg::obj(source_texture),
                    Arg::U64(source_slice),
                    Arg::U64(source_level),
                    Arg::val(&source_origin),
                    Arg::val(&source_size),
                    Arg::obj(destination_texture),
                    Arg::U64(destination_slice),
                    Arg::U64(destination_level),
                    Arg::val(&destination_origin),
                ],
            ),
            BlitCmd::CopyTextureRegionOptions {
                source_texture,
                source_slice,
                source_level,
                source_origin,
                source_size,
                destination_texture,
                destination_slice,
                destination_level,
                destination_origin,
                options,
            } => self.blit_act(
                Policy::Caught,
                sel,
                vec![
                    Arg::obj(source_texture),
                    Arg::U64(source_slice),
                    Arg::U64(source_level),
                    Arg::val(&source_origin),
                    Arg::val(&source_size),
                    Arg::obj(destination_texture),
                    Arg::U64(destination_slice),
                    Arg::U64(destination_level),
                    Arg::val(&destination_origin),
                    Arg::U64(options),
                ],
            ),
            BlitCmd::CopyTextureSlices {
                source_texture,
                source_slice,
                source_level,
                destination_texture,
                destination_slice,
                destination_level,
                slice_count,
                level_count,
            } => self.blit_act(
                Policy::Caught,
                sel,
                vec![
                    Arg::obj(source_texture),
                    Arg::U64(source_slice),
                    Arg::U64(source_level),
                    Arg::obj(destination_texture),
                    Arg::U64(destination_slice),
                    Arg::U64(destination_level),
                    Arg::U64(slice_count),
                    Arg::U64(level_count),
                ],
            ),
            BlitCmd::CopyIndirectCommandBuffer {
                source,
                source_range,
                destination,
                destination_index,
            } => {
                // Refused, as the Vulkan platform refuses it (it builds no copy between indirect
                // command buffers, `rt-unbuilt-icb`), unless the script answers a value for it.
                let step = self.call(
                    sel,
                    vec![
                        Arg::obj(source),
                        Arg::val(&source_range),
                        Arg::obj(destination),
                        Arg::U64(destination_index),
                    ],
                );
                step.throws(Policy::Caught, sel)?;
                Ok(if matches!(step, Step::Value(_)) {
                    Encoded::RECORDED
                } else {
                    Encoded::REFUSED
                })
            }
            BlitCmd::EndEncoding => self.blit_act(Policy::On(on), sel, vec![]),
            BlitCmd::FillBufferPattern4 {
                buffer,
                range,
                pattern,
            } => self.blit_act(
                Policy::Caught,
                sel,
                vec![Arg::obj(buffer), Arg::val(&range), Arg::U32(pattern)],
            ),
            BlitCmd::FillBuffer {
                buffer,
                range,
                value,
            } => self.blit_act(
                Policy::Caught,
                sel,
                vec![Arg::obj(buffer), Arg::val(&range), Arg::U8(value)],
            ),
            BlitCmd::FillTexture {
                texture,
                level,
                slice,
                region,
                bytes,
            } => self.blit_act(
                Policy::Caught,
                sel,
                vec![
                    Arg::obj(texture),
                    Arg::U64(level),
                    Arg::U64(slice),
                    Arg::val(&region),
                    Arg::Ptr(bytes.ptr().addr()),
                    Arg::U64(bytes.len()),
                ],
            ),
            BlitCmd::FillTextureColor {
                texture,
                level,
                slice,
                region,
                color,
                pixel_format,
            } => self.blit_act(
                Policy::Caught,
                sel,
                vec![
                    Arg::obj(texture),
                    Arg::U64(level),
                    Arg::U64(slice),
                    Arg::val(&region),
                    Arg::val(&color),
                    Arg::U64(pixel_format),
                ],
            ),
            BlitCmd::GenerateMipmaps { texture } => {
                self.blit_act(Policy::Caught, sel, vec![Arg::opt(texture)])
            }
            BlitCmd::InvalidateCompressedTexture { texture } => {
                self.blit_act(Policy::Caught, sel, vec![Arg::obj(texture)])
            }
            BlitCmd::InvalidateCompressedTextureSlice {
                texture,
                slice,
                level,
            } => self.blit_act(
                Policy::Caught,
                sel,
                vec![Arg::obj(texture), Arg::U64(slice), Arg::U64(level)],
            ),
            BlitCmd::OptimizeForCpu { texture } => {
                self.blit_act(Policy::Caught, sel, vec![Arg::obj(texture)])
            }
            BlitCmd::OptimizeForCpuSlice {
                texture,
                slice,
                level,
            } => self.blit_act(
                Policy::Caught,
                sel,
                vec![Arg::obj(texture), Arg::U64(slice), Arg::U64(level)],
            ),
            BlitCmd::OptimizeForGpu { texture } => {
                self.blit_act(Policy::Caught, sel, vec![Arg::obj(texture)])
            }
            BlitCmd::OptimizeForGpuSlice {
                texture,
                slice,
                level,
            } => self.blit_act(
                Policy::Caught,
                sel,
                vec![Arg::obj(texture), Arg::U64(slice), Arg::U64(level)],
            ),
            BlitCmd::OptimizeIndirectCommandBuffer {
                indirect_command_buffer,
                range,
            } => self.blit_act(
                Policy::Caught,
                sel,
                vec![Arg::obj(indirect_command_buffer), Arg::val(&range)],
            ),
            BlitCmd::ResetCommandsInBuffer { buffer, range } => self.blit_act(
                Policy::Caught,
                sel,
                vec![Arg::obj(buffer), Arg::val(&range)],
            ),
            BlitCmd::SynchronizeResource { resource } => self.blit_act(
                Policy::Caught,
                sel,
                vec![Arg::Obj(resource.as_ref().map(res_id))],
            ),
            BlitCmd::SynchronizeTexture {
                texture,
                slice,
                level,
            } => self.blit_act(
                Policy::Caught,
                sel,
                vec![Arg::obj(texture), Arg::U64(slice), Arg::U64(level)],
            ),
            BlitCmd::UpdateFence { fence } => {
                self.blit_act(Policy::Caught, "updateFence:", vec![Arg::obj(fence)])
            }
            BlitCmd::WaitForFence { fence } => {
                self.blit_act(Policy::Caught, "waitForFence:", vec![Arg::obj(fence)])
            }
        }
    }
}
