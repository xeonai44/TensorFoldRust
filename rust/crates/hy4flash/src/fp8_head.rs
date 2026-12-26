//! Hy4-flash's token embeddings and top head host byte math.
//!
//! Port of `zig/src/families/hy4_flash/fp8/head.zig` (277 lines). The pure
//! host surface is ported: `narrowExact`, `narrowRows`, `Head.byteCount` and
//! the stream count. `Embed`/`Top` device loading/forward and `narrowed`'s
//! device upload are CUDA runtime and omitted; `Head.byteCount` pins the same
//! byte total as `memory.topBytes`.
#![allow(non_upper_case_globals)]

use crate::fp8_config::Config;
use crate::fp8_partition as partition;

pub const streams: usize = 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    UnexpectedTensor,
    LossyHead,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::UnexpectedTensor => "UnexpectedTensor",
            Error::LossyHead => "LossyHead",
        })
    }
}

impl std::error::Error for Error {}

/// fp32 bits whose low half is zero, as their bf16: a widened bf16 comes back as it was; anything else is refused.
///
/// Upstream: `head.zig:169  fn narrowExact`.
///
/// # Errors
/// `LossyHead` when any low 16 bits are non-zero.
pub fn narrow_exact(b: u32) -> Result<u16, Error> {
    if b & 0xFFFF != 0 {
        return Err(Error::LossyHead);
    }
    Ok((b >> 16) as u16)
}

/// An fp32 tensor's bytes (an NVFP4 build's widened lm_head rows) narrowed to `out` bf16, refusing any lossy value.
///
/// Upstream: `head.zig:159  pub fn narrowRows`.
///
/// # Errors
/// `UnexpectedTensor` on a byte-length mismatch; `LossyHead` for any value
/// that is not an exact widened bf16.
pub fn narrow_rows(f32_bytes: &[u8], out: &mut [u16]) -> Result<(), Error> {
    if f32_bytes.len() != out.len() * 4 {
        return Err(Error::UnexpectedTensor);
    }
    for (i, o) in out.iter_mut().enumerate() {
        let b = u32::from_le_bytes([
            f32_bytes[i * 4],
            f32_bytes[i * 4 + 1],
            f32_bytes[i * 4 + 2],
            f32_bytes[i * 4 + 3],
        ]);
        *o = narrow_exact(b)?;
    }
    Ok(())
}

/// Both ends of the backbone on one rank (`Embed` + `Top`), matching `memory.topBytes` byte for byte.
///
/// Upstream: `head.zig:216  Head`.
#[derive(Clone, Copy, Debug)]
pub struct Head {
    pub rank: usize,
    pub world: usize,
}

impl Head {
    /// Upstream: `head.zig:233  Head.byteCount`.
    ///
    /// # Errors
    /// Propagates the vocabulary split refusal.
    pub fn byte_count(c: &Config, rank: usize, world: usize) -> Result<usize, crate::fp8_config::Error> {
        let share = partition::vocab(c, rank, world)?;
        let embed_bytes = 2 * c.vocab * c.hidden;
        let head_bytes = 2 * share.len * c.hidden;
        let norm_bytes = 2 * c.hidden;
        let hc_bytes = 4 * (c.hc_mult * c.hc_mult * c.hidden + c.hc_mult + 1);
        Ok(embed_bytes + head_bytes + norm_bytes + hc_bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fp8_config::{Why, parse};
    use crate::fp8_memory::top_bytes;
    use crate::fp8_partition as partition;

    /// Upstream: `head.zig:178  test "narrowExact returns a widened bf16 and refuses an fp32 with low bits"`.
    #[test]
    fn narrow_exact_returns_a_widened_bf16_and_refuses_an_fp32_with_low_bits() {
        assert_eq!(narrow_exact(0x3F80_0000), Ok(0x3F80));
        assert_eq!(narrow_exact(0xBF00_0000), Ok(0xBF00));
        assert_eq!(narrow_exact(0x3F80_0001), Err(Error::LossyHead));
    }

    /// Upstream: `head.zig:256  test "Head.byteCount matches memory.topBytes and tiles vocabulary across worlds 1, 2 and 4"`.
    #[test]
    fn head_byte_count_matches_memory_top_bytes_and_tiles_vocabulary() {
        let mut why = Why::default();
        let c = parse(
            std::str::from_utf8(include_bytes!("../fixtures/fp8_config.json")).expect("utf8"),
            &mut why,
        )
        .expect("release");
        for world in [1usize, 2, 4] {
            let mut covered = 0usize;
            for rank in 0..world {
                assert_eq!(
                    Head::byte_count(&c, rank, world).expect("byte count"),
                    top_bytes(&c, rank, world).expect("top bytes")
                );
                let sh = partition::vocab(&c, rank, world).expect("vocab share");
                assert_eq!(covered, sh.lo);
                covered += sh.len;
            }
            assert_eq!(covered, c.vocab);
        }
    }

    /// Port-added: `narrow_rows` reads little-endian widened bf16 rows and
    /// refuses a length mismatch or a lossy word.
    #[test]
    fn port_added_narrow_rows() {
        let bytes: Vec<u8> = [0x3F80_0000u32, 0xBF00_0000]
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .collect();
        let mut out = [0u16; 2];
        narrow_rows(&bytes, &mut out).expect("exact widened bf16");
        assert_eq!(out, [0x3F80, 0xBF00]);
        assert_eq!(narrow_rows(&bytes[..4], &mut out), Err(Error::UnexpectedTensor));
        let lossy = 0x3F80_0001u32.to_le_bytes();
        assert_eq!(narrow_rows(&lossy, &mut out[..1]), Err(Error::LossyHead));
    }
}
