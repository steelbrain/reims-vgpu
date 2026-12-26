//! On Windows, the line a Vulkan device's first loss adds after its own
//! (`reims_vgpu_vulkan::rt_platform::command::at_loss`): why each Direct3D device the video holds
//! on the lost device's DXGI adapter was removed, as `GetDeviceRemovedReason` answers
//! (`reims_vgpu_video::vaapi::removed_reasons`). `S_OK` from each says Windows reset nothing on
//! that adapter and the fault was the Vulkan device's own; `DXGI_ERROR_DEVICE_RESET` or
//! `DXGI_ERROR_DEVICE_HUNG` says the adapter's driver was reset. Where the video holds none there,
//! the line says so, and nothing is made to ask. The line is a diagnostic: nothing decides on it.
//! The loss itself is kept for the driver's trials, which run on no PC whose last run had one
//! (`super::vaapi::losses`).
//!
//! The answers' names and the line are written on every host, where the tests read them; the
//! wiring is Windows' ([`set`]).

/// The name of `result`, a `GetDeviceRemovedReason`'s answer: `S_OK`, or the DXGI error it is of
/// those its pages list (MinGW-w64's `winerror.h` gives their values), else its HRESULT in hex.
pub(crate) fn removed_name(result: i32) -> String {
    let name = match result.cast_unsigned() {
        0 => "S_OK",
        0x887A_0001 => "DXGI_ERROR_INVALID_CALL",
        0x887A_0005 => "DXGI_ERROR_DEVICE_REMOVED",
        0x887A_0006 => "DXGI_ERROR_DEVICE_HUNG",
        0x887A_0007 => "DXGI_ERROR_DEVICE_RESET",
        0x887A_0020 => "DXGI_ERROR_DRIVER_INTERNAL_ERROR",
        other => return format!("{other:#010x}"),
    };
    name.to_owned()
}

/// The line, with its newline, of `answers`: each device the video holds on the lost device's
/// adapter, by its kind, and its `GetDeviceRemovedReason`'s answer, in the order the video listed
/// them; `no D3D device held` where there is none.
pub(crate) fn removed_line(answers: &[(&str, i32)]) -> String {
    let said = if answers.is_empty() {
        "no D3D device held".to_owned()
    } else {
        let each = answers.iter().map(|&(device, result)| {
            let name = removed_name(result);
            format!("{device} {name}")
        });
        each.collect::<Vec<_>>().join(", ")
    };
    format!(
        "reims-vgpu: the video's Direct3D devices on the lost device's adapter, why each was \
         removed: {said}\n"
    )
}

/// Sets the line a Vulkan device's first loss adds (module doc), once a process.
#[cfg(windows)]
pub(crate) fn set() {
    let _ = super::vaapi::losses();
    reims_vgpu_vulkan::rt_platform::command::at_loss(at_loss);
}

/// The line of the lost device on the DXGI adapter of `luid`: none held where it names none.
#[cfg(windows)]
fn at_loss(luid: Option<[u8; 8]>) -> String {
    super::vaapi::losses().lost();
    let answers = luid.map(reims_vgpu_video::vaapi::removed_reasons);
    removed_line(&answers.unwrap_or_default())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Each answer `GetDeviceRemovedReason`'s pages list is named as its DXGI error, `S_OK` as
    /// itself, and any other in hex
    #[test]
    fn a_removed_reason_is_named_as_its_dxgi_error() {
        let named = [
            (0x0000_0000, "S_OK"),
            (0x887A_0001, "DXGI_ERROR_INVALID_CALL"),
            (0x887A_0005, "DXGI_ERROR_DEVICE_REMOVED"),
            (0x887A_0006, "DXGI_ERROR_DEVICE_HUNG"),
            (0x887A_0007, "DXGI_ERROR_DEVICE_RESET"),
            (0x887A_0020, "DXGI_ERROR_DRIVER_INTERNAL_ERROR"),
            (0x8007_000E, "0x8007000e"),
            (0x0000_0001, "0x00000001"),
        ];
        for (result, name) in named {
            assert_eq!(removed_name(u32::cast_signed(result)), name);
        }
    }

    /// The line names each device and its answer, in order, and says where none is held
    #[test]
    fn the_line_names_each_device_s_answer_or_none() {
        let hung = 0x887A_0006_u32.cast_signed();
        let answers = [
            ("Direct3D 12", 0),
            ("Direct3D 11 on 12", 0),
            ("Direct3D 11", hung),
        ];
        assert_eq!(
            removed_line(&answers),
            "reims-vgpu: the video's Direct3D devices on the lost device's adapter, why each was \
             removed: Direct3D 12 S_OK, Direct3D 11 on 12 S_OK, Direct3D 11 \
             DXGI_ERROR_DEVICE_HUNG\n"
        );
        assert_eq!(
            removed_line(&[]),
            "reims-vgpu: the video's Direct3D devices on the lost device's adapter, why each was \
             removed: no D3D device held\n"
        );
    }
}
