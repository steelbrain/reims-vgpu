//! The wait for room of NVENC's calls that take the GPU's memory ([`in_room`]).
//!
//! NVENC answers `NV_ENC_ERR_OUT_OF_MEMORY` where the GPU has no memory for what a call takes, and
//! from `nvEncOpenEncodeSessionEx` also where the host has as many encode sessions as its driver
//! allows. Either may pass within moments, and a frame an export loses is not sent again, so each
//! such call is asked again as a decoder is (`crate::nvidia::room`) before it is refused. What a
//! refusal then is, its caller says: the frame's error, never a picture.

use std::sync::Arc;

use crate::nvidia::cuda::Gpu;
use crate::nvidia::error::Error;
use crate::nvidia::nvdec::decoder::destroy_kept_on;
use crate::nvidia::on_demand::GpuSource;
use crate::nvidia::room::made_in_room;
use crate::nvidia::wait;

/// What a call of NVENC's that makes something in the GPU's memory takes: [`in_room`] alone gives
/// one, so no such call is made without its wait.
pub(crate) struct Asked(());

/// What `make` makes on `gpu`, had from `source`, asked again while the GPU has no memory for it
/// ([`made_in_room`]), the decoders kept for a later stream given up first. Each try is `make`'s
/// whole: what an earlier one made is gone before the next.
pub(crate) fn in_room<T>(
    source: &GpuSource,
    gpu: &Arc<Gpu>,
    what: &str,
    mut make: impl FnMut(&Asked) -> Result<T, Error>,
) -> Result<T, Error> {
    let said = || format!("NVENC's {what}, {}", gpu.memory_said());
    made_in_room(&**wait::runtime(), source.room(), said, |_| {
        match make(&Asked(())) {
            Err(error) if error.is_out_of_memory() && destroy_kept_on(gpu) => make(&Asked(())),
            made => made,
        }
    })
}
