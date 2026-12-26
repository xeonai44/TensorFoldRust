//! Weight panels for Xe2 DPAS. Each tile spans 16 output columns.
//!
//! Port of `zig/src/families/flashnext/xpu_weights.zig:1-148`'s host packing:
//! `PackJob::packRange`, `packTiles`, `dense`'s shape check and the inline
//! Xe2 compact-tile test. Device uploads and FP8 expert reads
//! (`xpu_weights.zig:67-133`) stay with the XPU runtime.

/// A packed projection's shape (xpu_weights.zig:8 Projection; device handles
/// stay with the XPU device).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Projection {
    pub n: usize,
    pub k: usize,
}

/// The host packing job over row-major affine-4 weights (xpu_weights.zig:16
/// PackJob).
pub struct PackJob<'a> {
    pub w_in: &'a [u8],
    pub s_in: &'a [u8],
    pub b_in: &'a [u8],
    pub w_out: &'a mut [u32],
    pub s_out: &'a mut [u16],
    pub b_out: &'a mut [u16],
    pub n: usize,
    pub groups: usize,
    pub nb_total: usize,
    pub per: usize,
}

impl PackJob<'_> {
    /// Upstream: `xpu_weights.zig:27  pub fn packRange`.
    pub fn pack_range(&mut self, nb_lo: usize, nb_hi: usize) {
        let groups = self.groups;
        let words = groups * 4;
        for nb in nb_lo..nb_hi {
            for g in 0..groups {
                let tg = nb * groups + g;
                let w_at = tg * 64;
                let s_at = tg * 16;
                for lane in 0..16 {
                    let col = nb * 16 + lane;
                    let (w0, w1, w2, w3, sv, bv) = if col < self.n {
                        let wbase = (col * words + g * 4) * 4;
                        let read = |at: usize| {
                            u32::from_le_bytes([
                                self.w_in[at],
                                self.w_in[at + 1],
                                self.w_in[at + 2],
                                self.w_in[at + 3],
                            ])
                        };
                        let sb_off = (col * groups + g) * 2;
                        let s = u16::from_le_bytes([self.s_in[sb_off], self.s_in[sb_off + 1]]);
                        let b = u16::from_le_bytes([self.b_in[sb_off], self.b_in[sb_off + 1]]);
                        (
                            read(wbase),
                            read(wbase + 4),
                            read(wbase + 8),
                            read(wbase + 12),
                            s,
                            b,
                        )
                    } else {
                        (0, 0, 0, 0, 0, 0)
                    };
                    self.w_out[w_at + lane] = w0;
                    self.w_out[w_at + 16 + lane] = w1;
                    self.w_out[w_at + 32 + lane] = w2;
                    self.w_out[w_at + 48 + lane] = w3;
                    self.s_out[s_at + lane] = sv;
                    self.b_out[s_at + lane] = bv;
                }
            }
        }
    }
}

/// Pack row-major `[n, k]` values of `bytes_per_value` bytes into coalesced
/// Xe2 DPAS tiles (xpu_weights.zig:83 packTiles).
pub fn pack_tiles<const BYTES_PER_VALUE: usize>(
    source: &[u8],
    output: &mut [u8],
    n: usize,
    k: usize,
) {
    let groups = k / 32;
    let words = 32 * BYTES_PER_VALUE / 4;
    for nb in 0..n.div_ceil(16) {
        for group in 0..groups {
            let tile = (nb * groups + group) * words * 16 * 4;
            for word in 0..words {
                for lane in 0..16 {
                    let col = 16 * nb + lane;
                    let dst = tile + (16 * word + lane) * 4;
                    if col < n {
                        let src = (col * k + group * 32) * BYTES_PER_VALUE + word * 4;
                        output[dst..dst + 4].copy_from_slice(&source[src..src + 4]);
                    } else {
                        output[dst..dst + 4].fill(0);
                    }
                }
            }
        }
    }
}

/// The dense BF16 tensor's packed byte length, refused unless the shape is
/// whole 32-value groups (xpu_weights.zig:99 dense's check).
///
/// # Errors
/// [`Error::UnexpectedTensor`] for an empty or misaligned shape or source.
pub fn dense_packed_bytes(n: usize, k: usize, source_len: usize) -> Result<usize, Error> {
    if n == 0 || k == 0 || k % 32 != 0 || source_len != n * k * 2 {
        return Err(Error::UnexpectedTensor);
    }
    Ok(n.div_ceil(16) * 16 * k * 2)
}

/// The weight loader's refusals (xpu_weights.zig's error set).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    UnexpectedTensor,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("UnexpectedTensor")
    }
}

impl std::error::Error for Error {}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors xpu_weights.zig:135.
    #[test]
    fn xe2_compact_tiles_retain_code_bytes_packed_pairs_and_the_tail_column() {
        let mut source = [0u8; 17 * 64];
        for (i, value) in source.iter_mut().enumerate() {
            *value = (i * 19 + i / 32) as u8;
        }
        let mut tiled = [0u8; 32 * 64];
        for bytes_per_value in [1usize, 2] {
            match bytes_per_value {
                1 => pack_tiles::<1>(&source, &mut tiled, 17, 64 / bytes_per_value),
                _ => pack_tiles::<2>(&source, &mut tiled, 17, 64 / bytes_per_value),
            }
            let words = 32 * bytes_per_value / 4;
            for row in 0..17 {
                for word in 0..16 {
                    let offset = ((row / 16) * 16 * 16
                        + (word / words) * words * 16
                        + (word % words) * 16
                        + row % 16)
                        * 4;
                    assert_eq!(
                        &source[row * 64 + word * 4..][..4],
                        &tiled[offset..offset + 4],
                        "bytes {bytes_per_value} row {row} word {word}"
                    );
                }
            }
            assert_eq!(&[0, 0, 0, 0], &tiled[16 * 64 + 4..][..4]);
        }
    }
}
