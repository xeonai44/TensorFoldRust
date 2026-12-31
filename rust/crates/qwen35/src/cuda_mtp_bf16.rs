//! A ModelOpt checkpoint's bf16 MTP layer as the drafter's affine-4 tables:
//! the host helpers that slice fc's halves, split a fused expert's gate/up
//! rows, pre-shift HF norms and quantize stacked matrices at load.
//!
//! Port of the host helpers of `zig/src/families/qwen3_5/cuda_mtp_bf16.zig`
//! (242 lines): `Parts` (`:17`, `init` `:22`, `deinit` `:35`, `put` `:42`,
//! `raw` `:49`), `columns` (`:55`), `half` (`:60`), `Loader.norm`'s
//! `bf16(1 + w)` rounding (`:85`–`:91`) and both inline walks (`:205`, `:221`).
//! `Loader`, `routedMlp`, `mlp` and `load` (`:64`–`:203`) allocate CUDA
//! buffers, pack through the engine and upload through `weights`, so they stay
//! device gaps.
//!
//! Labelled adaptations: owned `Vec` parts replace the allocator, and the
//! checked `elements`/`word_count`/`scale_count` bounds remain
//! [`MtpError::MtpMemorySizeOverflow`]; malformed slices/indices in `put`,
//! `columns` and `half` refuse [`MtpError::UnexpectedTensor`] instead of
//! trapping. `raw` returns the three typed slices (a safe byte view would need
//! `unsafe`), while [`Parts::raw_bytes`] materializes the same little-endian
//! words/scales/biases bytes the device packer takes.

use tensorfold_core::affine4_host::{self as host4, GROUP};

use crate::cuda_mtp_weights::{MtpError, checked_mul};

/// MLX affine-4 parts of `count` stacked n-by-k matrices: words
/// `[count][n][k/8]`, bf16 scales and biases `[..][k/64]`.
///
/// Upstream: `cuda_mtp_bf16.zig:17  const Parts`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Parts {
    pub words: Vec<u32>,
    pub scales: Vec<u16>,
    pub biases: Vec<u16>,
}

/// The three typed parts as the device packer reads them.
///
/// Upstream: `cuda_mtp_bf16.zig:49  fn raw` (a `[3][]const u8` byte view).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Raw<'a> {
    pub words: &'a [u32],
    pub scales: &'a [u16],
    pub biases: &'a [u16],
}

impl Parts {
    /// Upstream: `cuda_mtp_bf16.zig:22  fn init`.
    ///
    /// # Errors
    /// [`MtpError::MtpMemorySizeOverflow`] when the element, word or scale
    /// counts overflow.
    pub fn init(count: usize, n: usize, k: usize) -> Result<Parts, MtpError> {
        let elements = checked_mul(count, checked_mul(n, k)?)?;
        let word_count = elements / 8;
        let _ = checked_mul(word_count, std::mem::size_of::<u32>())?;
        let scale_count = elements / GROUP;
        let _ = checked_mul(scale_count, std::mem::size_of::<u16>())?;
        Ok(Parts {
            words: vec![0; word_count],
            scales: vec![0; scale_count],
            biases: vec![0; scale_count],
        })
    }

    /// Matrix `x` of the stack from bf16 rows `[n][k]` (`values`: `n * k` f32
    /// of scratch).
    ///
    /// Upstream: `cuda_mtp_bf16.zig:42  fn put`.
    ///
    /// # Errors
    /// [`MtpError::UnexpectedTensor`] when `rows`, `values`, or the stacked
    /// slice for `x` is too short.
    pub fn put(
        &mut self,
        x: usize,
        n: usize,
        k: usize,
        rows: &[u8],
        values: &mut [f32],
    ) -> Result<(), MtpError> {
        let elements = n.checked_mul(k).ok_or(MtpError::UnexpectedTensor)?;
        let row_bytes = elements.checked_mul(2).ok_or(MtpError::UnexpectedTensor)?;
        let v = values
            .get_mut(..elements)
            .ok_or(MtpError::UnexpectedTensor)?;
        let rows = rows.get(..row_bytes).ok_or(MtpError::UnexpectedTensor)?;
        for (i, o) in v.iter_mut().enumerate() {
            *o = host4::f32_of(u16::from_le_bytes([rows[2 * i], rows[2 * i + 1]]));
        }
        let g = elements / GROUP;
        let words_at = x
            .checked_mul(elements / 8)
            .ok_or(MtpError::UnexpectedTensor)?;
        let g_at = x.checked_mul(g).ok_or(MtpError::UnexpectedTensor)?;
        let words = self
            .words
            .get_mut(words_at..words_at + elements / 8)
            .ok_or(MtpError::UnexpectedTensor)?;
        let scales = self
            .scales
            .get_mut(g_at..g_at + g)
            .ok_or(MtpError::UnexpectedTensor)?;
        let biases = self
            .biases
            .get_mut(g_at..g_at + g)
            .ok_or(MtpError::UnexpectedTensor)?;
        host4::quantize(v, words, scales, biases);
        Ok(())
    }

    /// Upstream: `cuda_mtp_bf16.zig:49  fn raw`.
    #[must_use]
    pub fn raw(&self) -> Raw<'_> {
        Raw {
            words: &self.words,
            scales: &self.scales,
            biases: &self.biases,
        }
    }

    /// The same parts as little-endian bytes in `raw`'s order. Safe host
    /// stand-in for `std.mem.sliceAsBytes` on each slice.
    #[must_use]
    pub fn raw_bytes(&self) -> [Vec<u8>; 3] {
        let words = self.words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let scales = self.scales.iter().flat_map(|s| s.to_le_bytes()).collect();
        let biases = self.biases.iter().flat_map(|b| b.to_le_bytes()).collect();
        [words, scales, biases]
    }
}

/// Columns `[from, from + k)` of bf16 rows `[n][k2]` as rows `[n][k]` (fc's
/// halves).
///
/// Upstream: `cuda_mtp_bf16.zig:55  fn columns`.
///
/// # Errors
/// [`MtpError::UnexpectedTensor`] when the source or destination slice is
/// too short for the requested range.
pub fn columns(
    out: &mut [u8],
    rows: &[u8],
    n: usize,
    k2: usize,
    from: usize,
    k: usize,
) -> Result<(), MtpError> {
    if k2 == 0 || from.checked_add(k).is_none_or(|end| end > k2) {
        return Err(MtpError::UnexpectedTensor);
    }
    for r in 0..n {
        let dst_at = r.checked_mul(k * 2).ok_or(MtpError::UnexpectedTensor)?;
        let src_at = (r.checked_mul(k2).and_then(|v| v.checked_add(from)))
            .and_then(|v| v.checked_mul(2))
            .ok_or(MtpError::UnexpectedTensor)?;
        let src = rows
            .get(src_at..src_at + k * 2)
            .ok_or(MtpError::UnexpectedTensor)?;
        let dst = out
            .get_mut(dst_at..dst_at + k * 2)
            .ok_or(MtpError::UnexpectedTensor)?;
        dst.copy_from_slice(src);
    }
    Ok(())
}

/// Gate (rows `[0, ni)`) or up (rows `[ni, 2 ni)`) of expert `x` in HF's
/// fused `gate_up_proj [E][2 ni][d]`.
///
/// Upstream: `cuda_mtp_bf16.zig:60  fn half`.
///
/// # Errors
/// [`MtpError::UnexpectedTensor`] when `fused` is too short for expert `x`.
pub fn half(fused: &[u8], x: usize, ni: usize, d: usize, up: bool) -> Result<&[u8], MtpError> {
    let rows_at = x
        .checked_mul(2 * ni)
        .and_then(|v| v.checked_add(if up { ni } else { 0 }))
        .ok_or(MtpError::UnexpectedTensor)?;
    let start = rows_at
        .checked_mul(d)
        .and_then(|v| v.checked_mul(2))
        .ok_or(MtpError::UnexpectedTensor)?;
    let len = ni
        .checked_mul(d)
        .and_then(|v| v.checked_mul(2))
        .ok_or(MtpError::UnexpectedTensor)?;
    let end = start.checked_add(len).ok_or(MtpError::UnexpectedTensor)?;
    fused.get(start..end).ok_or(MtpError::UnexpectedTensor)
}

/// An RMSNorm's weights as the engine's norm kernels take them (`y = x * w`):
/// `bf16(1 + w)` of HF's zero-centred bf16 `w` (`cuda_mtp_bf16.zig:85-91`).
///
/// # Errors
/// [`MtpError::UnexpectedTensor`] when `rows` is not a whole number of bf16
/// values.
pub fn norm_bits(rows: &[u8]) -> Result<Vec<u16>, MtpError> {
    if rows.len() % 2 != 0 {
        return Err(MtpError::UnexpectedTensor);
    }
    let mut h = Vec::with_capacity(rows.len() / 2);
    for pair in rows.chunks_exact(2) {
        let w = host4::f32_of(u16::from_le_bytes([pair[0], pair[1]]));
        h.push(host4::bf16_of(w + 1.0));
    }
    Ok(h)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn as_bytes(rows: &[u16]) -> Vec<u8> {
        rows.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    /// Mirrors `cuda_mtp_bf16.zig:205  test "fc's halves are its column
    /// ranges, and gate is the first half of each fused expert"`.
    #[test]
    fn fc_halves_are_its_column_ranges_and_gate_is_the_first_half_of_each_fused_expert() {
        let rows: Vec<u16> = (0..3 * 256).map(|i| i as u16).collect();
        let row_bytes = as_bytes(&rows);
        let mut out = vec![0_u8; 3 * 128 * 2];
        columns(&mut out, &row_bytes, 3, 256, 128, 128).unwrap();
        for r in 0..3 {
            for c in 0..128 {
                let at = (r * 128 + c) * 2;
                let got = u16::from_le_bytes([out[at], out[at + 1]]);
                assert_eq!(got, (r * 256 + 128 + c) as u16);
            }
        }
        // E 2, 2 ni = 4 rows, d 64
        let fused: Vec<u16> = (0..2 * 2 * 4 * 64).map(|i| i as u16).collect();
        let bytes = as_bytes(&fused);
        let up1 = half(&bytes, 1, 2, 64, true).unwrap();
        let up1_vals: Vec<u16> = up1
            .chunks_exact(2)
            .map(|p| u16::from_le_bytes([p[0], p[1]]))
            .collect();
        // (1 * 4 + 2) * 64: expert 1's row ni
        assert_eq!(up1_vals[0], ((4 + 2) * 64) as u16);
        assert_eq!(up1.len(), 2 * 64 * 2);
        let gate0 = half(&bytes, 0, 2, 64, false).unwrap();
        let gate0_vals = u16::from_le_bytes([gate0[0], gate0[1]]);
        assert_eq!(gate0_vals, 0);
    }

    /// Mirrors `cuda_mtp_bf16.zig:221  test "a stacked part is the shared
    /// quantizer's codes, scales and biases of that matrix"`.
    #[test]
    fn a_stacked_part_is_the_shared_quantizers_codes_scales_and_biases() {
        let n = 2;
        let k = 128;
        let rows: Vec<u16> = (0..2 * n * k)
            .map(|i| {
                let x = (((i % 97) as i32) - 48) as f32 / 16.0;
                host4::bf16_of(x)
            })
            .collect();
        let mut p = Parts::init(2, n, k).unwrap();
        let mut values = vec![0.0_f32; n * k];
        let bytes = as_bytes(&rows);
        for x in 0..2 {
            p.put(x, n, k, &bytes[x * n * k * 2..][..n * k * 2], &mut values)
                .unwrap();
        }
        let v: Vec<f32> = rows[n * k..].iter().map(|&r| host4::f32_of(r)).collect();
        let mut words = vec![0_u32; n * k / 8];
        let mut scales = vec![0_u16; n * k / 64];
        let mut biases = vec![0_u16; n * k / 64];
        host4::quantize(&v, &mut words, &mut scales, &mut biases);
        assert_eq!(&words, &p.words[n * k / 8..]);
        assert_eq!(&scales, &p.scales[n * k / 64..]);
        assert_eq!(&biases, &p.biases[n * k / 64..]);
    }

    /// Port-added: checked sizes, raw byte view, norm pre-shift and malformed
    /// slice refusals.
    #[test]
    fn checked_parts_raw_bytes_norm_shift_and_short_slices_refuse() {
        assert_eq!(
            Parts::init(usize::MAX, 2, 2).unwrap_err(),
            MtpError::MtpMemorySizeOverflow
        );
        let mut p = Parts::init(1, 2, 128).unwrap();
        let raw = p.raw();
        assert_eq!(raw.words.len(), 2 * 128 / 8);
        assert_eq!(raw.scales.len(), 2 * 128 / 64);
        let bytes = p.raw_bytes();
        assert_eq!(bytes[0].len(), raw.words.len() * 4);
        assert_eq!(bytes[1].len(), raw.scales.len() * 2);
        assert_eq!(bytes[2].len(), raw.biases.len() * 2);
        let mut values = vec![0.0_f32; 2 * 128];
        assert_eq!(
            p.put(0, 2, 128, &[0_u8; 3], &mut values),
            Err(MtpError::UnexpectedTensor)
        );
        assert_eq!(
            p.put(1, 2, 128, &[0_u8; 2 * 128 * 2], &mut values),
            Err(MtpError::UnexpectedTensor)
        );
        assert_eq!(
            columns(&mut [0_u8; 4], &[0_u8; 8], 2, 2, 1, 2),
            Err(MtpError::UnexpectedTensor)
        );
        assert_eq!(
            half(&[0_u8; 4], 0, 2, 64, false),
            Err(MtpError::UnexpectedTensor)
        );
        // norm pre-shift: bf16(1 + w), with zero-centred 0 -> 1.0 and -1 -> 0
        let w = [0.0_f32, -1.0, 0.5, 2.0];
        let mut bytes = Vec::new();
        for x in w {
            bytes.extend_from_slice(&host4::bf16_of(x).to_le_bytes());
        }
        let h = norm_bits(&bytes).unwrap();
        assert_eq!(h[0], host4::bf16_of(1.0));
        assert_eq!(h[1], host4::bf16_of(0.0));
        assert_eq!(h[2], host4::bf16_of(1.5));
        assert_eq!(h[3], host4::bf16_of(3.0));
        assert_eq!(norm_bits(&[0_u8; 3]), Err(MtpError::UnexpectedTensor));
    }
}
