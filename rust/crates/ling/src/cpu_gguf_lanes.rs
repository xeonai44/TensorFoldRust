//! Lane helpers shared by the exact GGUF block kernels; each is a plain load,
//! shuffle or widening with no rounding.
//!
//! Port of `zig/src/families/ling/cpu_gguf_lanes.zig` (44 lines). Zig's
//! `@Vector` helpers become fixed-size array operations, the portable
//! equivalent on stable Rust.

/// A little-endian u16 at `p`.
pub fn read_u16(p: &[u8]) -> u16 {
    u16::from_le_bytes(p[0..2].try_into().expect("two bytes"))
}

/// An IEEE binary16 bit pattern widened to f32.
fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exp = u32::from((bits >> 10) & 0x1f);
    let mant = u32::from(bits & 0x3ff);
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let value = mant as f32 * f32::from_bits(0x3380_0000);
        return if bits & 0x8000 != 0 { -value } else { value };
    }
    if exp == 31 {
        return f32::from_bits(sign | 0x7f80_0000 | (mant << 13));
    }
    f32::from_bits(sign | ((exp + 112) << 23) | (mant << 13))
}

/// A little-endian f16 at `p`, widened.
pub fn read_f16(p: &[u8]) -> f32 {
    f16_to_f32(read_u16(p))
}

/// Eight f32 from `p`.
pub fn load_f32x8(p: &[f32]) -> [f32; 8] {
    p[..8].try_into().expect("eight values")
}

/// The low eight u8 of sixteen.
pub fn low_half(v: [u8; 16]) -> [u8; 8] {
    v[..8].try_into().expect("eight values")
}

/// The high eight u8 of sixteen.
pub fn high_half(v: [u8; 16]) -> [u8; 8] {
    v[8..].try_into().expect("eight values")
}

/// Eight u8 widened to f32.
pub fn u8x8_to_f32x8(v: [u8; 8]) -> [f32; 8] {
    v.map(f32::from)
}

/// The low eight i8 of sixteen.
pub fn low_half_i8(v: [i8; 16]) -> [i8; 8] {
    v[..8].try_into().expect("eight values")
}

/// The high eight i8 of sixteen.
pub fn high_half_i8(v: [i8; 16]) -> [i8; 8] {
    v[8..].try_into().expect("eight values")
}

/// Eight i8 widened to f32.
pub fn i8x8_to_f32x8(v: [i8; 8]) -> [f32; 8] {
    v.map(f32::from)
}

/// A byte's bits as eight 16-or-0 lanes.
pub fn expand_bits8(byte: u8) -> [u8; 8] {
    const BIT_MASK: [u8; 8] = [1, 2, 4, 8, 16, 32, 64, 128];
    BIT_MASK.map(|m| if byte & m != 0 { 16 } else { 0 })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream has no walk for these helpers; this one pins each.
    #[test]
    fn the_lane_helpers_are_plain() {
        assert_eq!(read_u16(&[0x34, 0x12]), 0x1234);
        assert_eq!(read_f16(&[0x00, 0x3c]), 1.0);
        assert_eq!(read_f16(&[0x00, 0xbc]), -1.0);
        assert_eq!(
            load_f32x8(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]),
            [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
        );
        let wide: [u8; 16] = std::array::from_fn(|i| i as u8);
        assert_eq!(low_half(wide), [0, 1, 2, 3, 4, 5, 6, 7]);
        assert_eq!(high_half(wide), [8, 9, 10, 11, 12, 13, 14, 15]);
        assert_eq!(
            u8x8_to_f32x8([0, 255, 1, 2, 3, 4, 5, 6]),
            [0.0, 255.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
        );
        let signed: [i8; 16] = std::array::from_fn(|i| i as i8 - 8);
        assert_eq!(low_half_i8(signed), [-8, -7, -6, -5, -4, -3, -2, -1]);
        assert_eq!(high_half_i8(signed), [0, 1, 2, 3, 4, 5, 6, 7]);
        assert_eq!(
            i8x8_to_f32x8([-1, 1, -128, 127, 0, 2, 3, 4]),
            [-1.0, 1.0, -128.0, 127.0, 0.0, 2.0, 3.0, 4.0]
        );
        assert_eq!(expand_bits8(0b0000_0101), [16, 0, 16, 0, 0, 0, 0, 0]);
        assert_eq!(expand_bits8(0xff), [16; 8]);
        assert_eq!(expand_bits8(0), [0; 8]);
    }
}
