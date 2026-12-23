//! The bits of an H.264 or HEVC unit's RBSP, read and written, for the
//! examples that rewrite a stream (h264-craft, h264-poc1 and hevc-craft).

// No example uses all of it.
#![allow(dead_code)]

/// The RBSP of a NAL unit's bytes: its emulation prevention bytes left out.
pub fn unescape(data: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len());
    let mut zeros = 0;
    for &b in data {
        if zeros >= 2 && b == 3 {
            zeros = 0;
            continue;
        }
        zeros = if b == 0 { zeros + 1 } else { 0 };
        out.push(b);
    }
    out
}

/// An RBSP escaped (H.264's 7.4.1, HEVC's
/// 7.4.2): one that ends in a nonzero byte, as every unit
/// written here does, a stop bit or an alignment bit in its last byte.
pub fn escape(rbsp: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(rbsp.len() + 8);
    let mut zeros = 0;
    for &b in rbsp {
        if zeros >= 2 && b <= 3 {
            out.push(3);
            zeros = 0;
        }
        zeros = if b == 0 { zeros + 1 } else { 0 };
        out.push(b);
    }
    out
}

/// A reader of an RBSP, positions in bits from its first byte.
pub struct Reader<'a> {
    pub data: &'a [u8],
    pub pos: usize,
}

impl Reader<'_> {
    pub fn bit(&mut self) -> Result<bool, String> {
        let byte = self.data.get(self.pos / 8).ok_or("the unit ends early")?;
        let bit = (byte >> (7 - self.pos % 8)) & 1 == 1;
        self.pos += 1;
        Ok(bit)
    }

    pub fn bits(&mut self, n: u32) -> Result<u32, String> {
        let mut value = 0;
        for _ in 0..n {
            value = (value << 1) | u32::from(self.bit()?);
        }
        Ok(value)
    }

    pub fn skip(&mut self, n: usize) -> Result<(), String> {
        for _ in 0..n {
            self.bit()?;
        }
        Ok(())
    }

    pub fn ue(&mut self) -> Result<u32, String> {
        let mut zeros = 0;
        while !self.bit()? {
            zeros += 1;
            if zeros > 31 {
                return Err("bad Exp-Golomb code".into());
            }
        }
        let mut value = 1u64;
        for _ in 0..zeros {
            value = (value << 1) | u64::from(self.bit()?);
        }
        u32::try_from(value - 1).map_err(|e| e.to_string())
    }

    pub fn se(&mut self) -> Result<i32, String> {
        let code = self.ue()?;
        let magnitude = i32::try_from(code.div_ceil(2)).map_err(|e| e.to_string())?;
        Ok(if code % 2 == 1 { magnitude } else { -magnitude })
    }
}

pub fn get_bit(data: &[u8], pos: usize) -> bool {
    (data[pos / 8] >> (7 - pos % 8)) & 1 == 1
}

/// Bits being written.
#[derive(Default)]
pub struct Writer {
    pub bits: Vec<bool>,
}

impl Writer {
    pub fn bit(&mut self, value: bool) {
        self.bits.push(value);
    }

    pub fn bits(&mut self, n: u32, value: u32) {
        for i in (0..n).rev() {
            self.bits.push((value >> i) & 1 == 1);
        }
    }

    pub fn ue(&mut self, value: u32) {
        let code = u64::from(value) + 1;
        let len = 64 - code.leading_zeros();
        self.bits
            .extend(std::iter::repeat_n(false, len as usize - 1));
        for i in (0..len).rev() {
            self.bits.push((code >> i) & 1 == 1);
        }
    }

    pub fn se(&mut self, value: i32) {
        let code = if value > 0 {
            2 * value.unsigned_abs() - 1
        } else {
            2 * value.unsigned_abs()
        };
        self.ue(code);
    }

    pub fn copy(&mut self, data: &[u8], from: usize, to: usize) {
        self.bits.extend((from..to).map(|pos| get_bit(data, pos)));
    }

    /// The bits so far, zeros to the last byte's end.
    pub fn into_bytes(self) -> Vec<u8> {
        let mut out = vec![0u8; self.bits.len().div_ceil(8)];
        for (i, &bit) in self.bits.iter().enumerate() {
            if bit {
                out[i / 8] |= 0x80 >> (i % 8);
            }
        }
        out
    }

    /// A one, then zeros to the byte's end: `rbsp_trailing_bits()` and
    /// HEVC's `byte_alignment()` alike.
    pub fn finish(mut self) -> Vec<u8> {
        self.bits.push(true);
        self.into_bytes()
    }
}

/// The position of the RBSP's stop bit: its last 1.
pub fn stop_bit(rbsp: &[u8]) -> Result<usize, String> {
    let last = rbsp.iter().rposition(|&b| b != 0).ok_or("an empty RBSP")?;
    Ok(last * 8 + 7 - rbsp[last].trailing_zeros() as usize)
}
