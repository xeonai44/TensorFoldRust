//! Hy4-flash's weights on one rank: projection shares packed for the lane,
//! and routed experts sliced to the rank's width.
//!
//! Port of the host pure half of
//! `zig/src/families/hy4_flash/fp8/weights.zig` (435 lines) plus the host
//! tests of `fp8/weights_test.zig` (148 lines). Device uploads
//! (`Weights.init/upload/weight/proj/...`, `mla`, `engram`) are CUDA gaps; the
//! host packers [`pack`] and [`host_experts`] are complete. Upstream's
//! allocator arguments and explicit `deinit` become owned `Vec`s.

use tensorfold_core::bf16_round;
use tensorfold_core::quant::fp8;
use tensorfold_cuda::fp8 as cuda_fp8;
use tensorfold_cuda::qmmf;
use tensorfold_safetensors::{DType, Tensor};

use crate::fp8_partition::Share;

/// Upstream: `weights.zig:19  pub const Rank`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rank {
    pub rank: usize,
    pub world: usize,
}

impl Default for Rank {
    fn default() -> Self {
        Rank { rank: 0, world: 1 }
    }
}

/// The module's host-pack refusals (upstream's error names).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    UnexpectedTensor,
    SplitOutOfRange,
    SplitNotOnBlocks,
    UnsupportedQuantization,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::UnexpectedTensor => "UnexpectedTensor",
            Error::SplitOutOfRange => "SplitOutOfRange",
            Error::SplitNotOnBlocks => "SplitNotOnBlocks",
            Error::UnsupportedQuantization => "UnsupportedQuantization",
        })
    }
}

impl std::error::Error for Error {}

/// A projection's share as the lane reads it: bf16 tiles, or e4m3 tiles with
/// fp32 scale tiles.
///
/// Upstream: `weights.zig:22  pub const Packed`.
#[derive(Clone, Debug, PartialEq)]
pub struct Packed {
    pub mode: qmmf::Mode,
    pub codes: Vec<u8>,
    pub scales: Vec<f32>,
    pub n: usize,
    pub k: usize,
}

/// One stored projection: bf16 alone, or e4m3 weight with a bf16/fp32
/// `scale_inv` (upstream `names.Proj`).
#[derive(Clone, Debug)]
pub enum Proj<'a> {
    Bf16(Tensor<'a>),
    Fp8 {
        weight: Tensor<'a>,
        scale_inv: Tensor<'a>,
    },
}

impl Proj<'_> {
    /// Upstream: `names.Proj.rows`.
    #[must_use]
    pub fn rows(&self) -> usize {
        match self {
            Proj::Bf16(t) => t.dim(0),
            Proj::Fp8 { weight, .. } => weight.dim(0),
        }
    }
}

/// Rows `rows` of a stored projection; parts stack by rows into one packed
/// projection.
///
/// Upstream: `weights.zig:37  pub const Part`.
#[derive(Clone, Debug)]
pub struct Part<'a> {
    pub p: Proj<'a>,
    pub rows: Share,
}

fn inputs(p: &Proj<'_>) -> usize {
    match p {
        Proj::Bf16(t) => t.dim(1),
        Proj::Fp8 { weight, .. } => weight.dim(1),
    }
}

/// The stored projection's shape and buffer check (upstream
/// `fp8_pack.zig:39  fn checkProj`).
fn check_proj(p: &Proj<'_>) -> Result<(), Error> {
    match p {
        Proj::Bf16(t) => {
            if t.rank() != 2 || t.dtype != DType::BF16 {
                return Err(Error::UnexpectedTensor);
            }
            let need = t
                .dim(0)
                .checked_mul(t.dim(1))
                .ok_or(Error::UnexpectedTensor)?;
            let bytes = need.checked_mul(2).ok_or(Error::UnexpectedTensor)?;
            if t.data.len() != bytes {
                return Err(Error::UnexpectedTensor);
            }
        }
        Proj::Fp8 { weight, scale_inv } => {
            let w = weight;
            let s = scale_inv;
            if w.rank() != 2
                || w.dtype != DType::F8E4M3
                || s.rank() != 2
                || s.dtype != DType::BF16
            {
                return Err(Error::UnexpectedTensor);
            }
            let w_bytes = w
                .dim(0)
                .checked_mul(w.dim(1))
                .ok_or(Error::UnexpectedTensor)?;
            let nb = fp8::blocks(w.dim(0));
            let kb = fp8::blocks(w.dim(1));
            let s_elems = nb.checked_mul(kb).ok_or(Error::UnexpectedTensor)?;
            let s_bytes = s_elems.checked_mul(2).ok_or(Error::UnexpectedTensor)?;
            if w.data.len() != w_bytes
                || s.dim(0) != nb
                || s.dim(1) != kb
                || s.data.len() != s_bytes
            {
                return Err(Error::UnexpectedTensor);
            }
        }
    }
    Ok(())
}

/// A stored scale_inv (bf16 or fp32) widened to fp32: exact.
///
/// Upstream: `weights.zig:42  fn widened`.
fn widened(t: &Tensor<'_>) -> Result<Vec<f32>, Error> {
    let n: usize = t.shape.iter().product();
    let mut out = vec![0f32; n];
    fp8::widen(t, &mut out, true).map_err(|_| Error::UnsupportedQuantization)?;
    Ok(out)
}

/// `packScalesAt` of rows `[row0, row0+n)` and inputs `[k0, k0+k)` of a
/// `rows x cols` matrix, from the whole's block scales
/// (`cuda/fp8.zig:38`; upstream calls it from `weights.zig:79`).
///
/// # Errors
/// [`Error::SplitOutOfRange`] for buffer, bounds, or group-alignment misses.
#[allow(clippy::too_many_arguments)]
pub fn pack_scales_at(
    out: &mut [f32],
    scale_inv: &[f32],
    rows: usize,
    cols: usize,
    row0: usize,
    k0: usize,
    n: usize,
    k: usize,
) -> Result<(), Error> {
    let npad = cuda_fp8::padded(n);
    let kg = k / qmmf::GROUP;
    let kb = cols.div_ceil(fp8::BLOCK);
    let rblocks = rows.div_ceil(fp8::BLOCK);
    if out.len() != npad * kg
        || scale_inv.len() != rblocks * kb
        || k % qmmf::GROUP != 0
        || row0 + n > rows
        || k0 + k > cols
        || k0 % qmmf::GROUP != 0
    {
        return Err(Error::SplitOutOfRange);
    }
    for t in 0..npad / 64 {
        for g in 0..kg {
            for c in 0..64 {
                let row = t * 64 + c;
                out[(t * kg + g) * 64 + c] = if row < n {
                    scale_inv[((row0 + row) / fp8::BLOCK) * kb + (k0 + g * qmmf::GROUP) / fp8::BLOCK]
                } else {
                    1.0
                };
            }
        }
    }
    Ok(())
}

/// `parts` stacked by rows, inputs `cols` (whole 64-value groups); each format
/// packed as stored, nothing requantized.
///
/// Upstream: `weights.zig:55  pub fn pack`.
///
/// # Errors
/// [`Error::UnexpectedTensor`] for no parts, mixed formats or mismatched
/// widths; [`Error::SplitOutOfRange`] for an empty or out-of-range row share;
/// [`Error::SplitNotOnBlocks`] for scale-tile rows or column cuts off 64.
pub fn pack(parts: &[Part<'_>], cols: Share) -> Result<Packed, Error> {
    let Some(first) = parts.first() else {
        return Err(Error::UnexpectedTensor);
    };
    check_proj(&first.p)?;
    let bf16_mode = matches!(first.p, Proj::Bf16(_));
    let mode = if bf16_mode {
        qmmf::Mode::Bf16
    } else {
        qmmf::Mode::Fp8g
    };
    let width = inputs(&first.p);
    let mut n: usize = 0;
    for q in parts {
        check_proj(&q.p)?;
        let same = matches!(q.p, Proj::Bf16(_)) == bf16_mode;
        if !same || inputs(&q.p) != width {
            return Err(Error::UnexpectedTensor);
        }
        let rows_end = q
            .rows
            .lo
            .checked_add(q.rows.len)
            .ok_or(Error::SplitOutOfRange)?;
        if q.rows.len == 0 || rows_end > q.p.rows() {
            return Err(Error::SplitOutOfRange);
        }
        if parts.len() > 1 && q.rows.len % 64 != 0 {
            return Err(Error::SplitNotOnBlocks);
        }
        n = n.checked_add(q.rows.len).ok_or(Error::SplitNotOnBlocks)?;
    }
    let cols_end = cols
        .lo
        .checked_add(cols.len)
        .ok_or(Error::SplitNotOnBlocks)?;
    if cols.len == 0
        || cols_end > width
        || cols.lo % qmmf::GROUP != 0
        || cols.len % qmmf::GROUP != 0
    {
        return Err(Error::SplitNotOnBlocks);
    }
    let k = cols.len;
    let npad = cuda_fp8::padded(n);
    let elem: usize = if bf16_mode { 2 } else { 1 };
    let mut rows = vec![0u8; n * k * elem];
    let mut at: usize = 0;
    for q in parts {
        let bytes = match &q.p {
            Proj::Bf16(t) => t.data,
            Proj::Fp8 { weight, .. } => weight.data,
        };
        for r in q.rows.lo..q.rows.lo + q.rows.len {
            let src = (r * width + cols.lo) * elem;
            let dst = at * k * elem;
            rows[dst..dst + k * elem].copy_from_slice(&bytes[src..src + k * elem]);
            at += 1;
        }
    }
    if bf16_mode {
        let words: Vec<u16> = rows
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect();
        let mut packed = vec![0u16; npad * k];
        qmmf::pack_bf16(&mut packed, &words, n, k);
        let mut codes = vec![0u8; npad * k * 2];
        for (i, w) in packed.iter().enumerate() {
            codes[2 * i..2 * i + 2].copy_from_slice(&w.to_le_bytes());
        }
        return Ok(Packed {
            mode,
            codes,
            scales: Vec::new(),
            n,
            k,
        });
    }
    let mut codes = vec![0u8; npad * k];
    cuda_fp8::pack_codes(&mut codes, &rows, n, k);
    let kg = k / qmmf::GROUP;
    let mut scales = vec![1.0f32; npad * kg];
    let mut row: usize = 0;
    for q in parts {
        let Proj::Fp8 { weight, scale_inv } = &q.p else {
            return Err(Error::UnexpectedTensor);
        };
        let inv = widened(scale_inv)?;
        if parts.len() == 1 {
            pack_scales_at(
                &mut scales,
                &inv,
                weight.dim(0),
                weight.dim(1),
                q.rows.lo,
                cols.lo,
                q.rows.len,
                k,
            )?;
        } else {
            let mut one = vec![1.0f32; cuda_fp8::padded(q.rows.len) * kg];
            pack_scales_at(
                &mut one,
                &inv,
                weight.dim(0),
                weight.dim(1),
                q.rows.lo,
                cols.lo,
                q.rows.len,
                k,
            )?;
            let tiles = q.rows.len / 64;
            let dst = (row / 64) * kg * 64;
            scales[dst..dst + tiles * kg * 64].copy_from_slice(&one[..tiles * kg * 64]);
        }
        row += q.rows.len;
    }
    Ok(Packed {
        mode,
        codes,
        scales,
        n,
        k,
    })
}

/// Horizontally concatenate two BF16 tensors `a[rows, a_cols]` and
/// `b[rows, b_cols]` and pack for `qmmf`.
///
/// Upstream: `fp8_pack.zig:135  pub fn packHConcat`.
///
/// # Errors
/// [`Error::UnexpectedTensor`] for a non-BF16, non-rank-2 or mismatched
/// tensor; [`Error::SplitOutOfRange`] for an empty or out-of-range row or
/// column share; [`Error::SplitNotOnBlocks`] when the joined input width is
/// not a whole number of 64-value groups.
pub fn pack_h_concat(
    a: Tensor<'_>,
    a_cols: Share,
    b: Tensor<'_>,
    b_cols: Share,
    rows: Share,
) -> Result<Packed, Error> {
    check_proj(&Proj::Bf16(a.clone()))?;
    check_proj(&Proj::Bf16(b.clone()))?;
    let n = rows.len;
    let k = a_cols
        .len
        .checked_add(b_cols.len)
        .ok_or(Error::SplitOutOfRange)?;
    if n == 0 || a_cols.len == 0 || b_cols.len == 0 {
        return Err(Error::SplitOutOfRange);
    }
    let r_end = rows.lo.checked_add(n).ok_or(Error::SplitOutOfRange)?;
    let a_end = a_cols
        .lo
        .checked_add(a_cols.len)
        .ok_or(Error::SplitOutOfRange)?;
    let b_end = b_cols
        .lo
        .checked_add(b_cols.len)
        .ok_or(Error::SplitOutOfRange)?;
    if r_end > a.dim(0)
        || r_end > b.dim(0)
        || a_end > a.dim(1)
        || b_end > b.dim(1)
    {
        return Err(Error::SplitOutOfRange);
    }
    if k % qmmf::GROUP != 0 {
        return Err(Error::SplitNotOnBlocks);
    }
    let aw = a.dim(1);
    let bw = b.dim(1);
    let npad = cuda_fp8::padded(n);
    let mut raw = vec![0u16; n * k];
    for i in 0..n {
        let r = rows.lo + i;
        let a_src = (r * aw + a_cols.lo) * 2;
        let b_src = (r * bw + b_cols.lo) * 2;
        for j in 0..a_cols.len {
            let at = a_src + j * 2;
            raw[i * k + j] = u16::from_le_bytes([a.data[at], a.data[at + 1]]);
        }
        for j in 0..b_cols.len {
            let at = b_src + j * 2;
            raw[i * k + a_cols.len + j] =
                u16::from_le_bytes([b.data[at], b.data[at + 1]]);
        }
    }
    let mut packed = vec![0u16; npad * k];
    qmmf::pack_bf16(&mut packed, &raw, n, k);
    let mut codes = vec![0u8; npad * k * 2];
    for (i, w) in packed.iter().enumerate() {
        codes[2 * i..2 * i + 2].copy_from_slice(&w.to_le_bytes());
    }
    Ok(Packed {
        mode: qmmf::Mode::Bf16,
        codes,
        scales: Vec::new(),
        n,
        k,
    })
}

/// A rank's dense FFN or shared expert: gate then up rows, down's inputs.
///
/// Upstream: `weights.zig:113  pub const Ffn`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ffn {
    pub gate_up: qmmf::Weight,
    pub up: Option<qmmf::Weight>,
    pub down: qmmf::Weight,
    pub width: usize,
}

/// A rank's routed-expert weights view (`weights.zig:115  pub const Moe`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Moe {
    pub router: u64,
    pub router_q: qmmf::Weight,
    pub bias: u64,
    pub down_shared: qmmf::Weight,
    pub down_shared_part: Option<qmmf::Weight>,
    pub ld_shards: usize,
    pub latent_up: qmmf::Weight,
    pub shared_down: qmmf::Weight,
    pub shared_width: usize,
    pub shared_gate: Option<qmmf::Weight>,
    pub shared_up: Option<qmmf::Weight>,
}

/// One layer's MLP on one rank (`weights.zig:132  pub const Mlp`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Mlp {
    pub norm: u64,
    pub post_norm: u64,
    pub post_norm_bf16: u64,
    pub dense: Option<Ffn>,
    pub moe: Option<Moe>,
}

/// The hosts-side lookup tensor name aliases held in host memory
/// (`weights.zig:140  pub const Engram`; device fields are the CUDA gap).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Engram {
    pub slot: usize,
    pub head_norms: u64,
    pub proj: qmmf::Weight,
    pub bias: Option<u64>,
    pub norm_keys: u64,
    pub norm_queries: u64,
    pub pre_gamma: u64,
    pub stream_scales: u64,
}

/// The packed FP8 expert layout's column block (`cuda/experts.zig:264`).
pub const FP8_EXPERTS_COLS: usize = 32;
/// The checkpoint scale block (`cuda/experts.zig:265`).
pub const FP8_EXPERTS_BLOCK: usize = 128;

/// The stored tensors `hostExperts` reads (upstream `names.Moe` subset).
#[derive(Clone, Debug)]
pub struct MoeTensors<'a> {
    pub gate_up: Tensor<'a>,
    pub gate_up_s: Tensor<'a>,
    pub down: Tensor<'a>,
    pub down_s: Tensor<'a>,
}

/// The experts of one layer as `cuda/experts.zig`'s fp8g layer takes them,
/// each sliced to one rank's width.
///
/// Upstream: `weights.zig:154  pub const HostExperts`.
#[derive(Clone, Debug, PartialEq)]
pub struct HostExperts {
    pub up: Vec<u32>,
    pub down: Vec<u32>,
    pub up_scale: Vec<f32>,
    pub down_scale: Vec<f32>,
}

/// e4m3 `[n, k]` of one expert as int32 `[n/32][k/32][32][2][4]`
/// (`cuda/experts.zig:319  Fp8Experts.packOne`).
///
/// # Errors
/// [`Error::UnexpectedTensor`] for a malformed shape or buffer.
pub fn fp8_pack_one(out: &mut [u32], w: &[u8], n: usize, k: usize) -> Result<(), Error> {
    if n % FP8_EXPERTS_BLOCK != 0
        || k % FP8_EXPERTS_BLOCK != 0
        || out.len() != n * k / 4
        || w.len() != n * k
    {
        return Err(Error::UnexpectedTensor);
    }
    let mut i = 0;
    for cb in 0..n / FP8_EXPERTS_COLS {
        for g in 0..k / 32 {
            for gq in 0..8 {
                for t in 0..4 {
                    for h in 0..2 {
                        for j in 0..4 {
                            let row = cb * FP8_EXPERTS_COLS + j * 8 + gq;
                            let word = row * (k / 4) + g * 8 + h * 4 + t;
                            let at = word * 4;
                            out[i] = u32::from_le_bytes([w[at], w[at + 1], w[at + 2], w[at + 3]]);
                            i += 1;
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

/// Gate and up interleaved per (column block, k32 group) as `make()` stacks
/// them: `[n/32][k/32][2][32][2][4]` (`cuda/experts.zig:331`).
///
/// # Errors
/// [`Error::UnexpectedTensor`] for malformed shapes or buffers.
pub fn fp8_pack_gate_up(
    out: &mut [u32],
    gate: &[u8],
    up: &[u8],
    n: usize,
    k: usize,
) -> Result<(), Error> {
    let half = n * k / 4;
    if out.len() != 2 * half {
        return Err(Error::UnexpectedTensor);
    }
    let mut g = vec![0u32; half];
    let mut u = vec![0u32; half];
    fp8_pack_one(&mut g, gate, n, k)?;
    fp8_pack_one(&mut u, up, n, k)?;
    let unit = 32 * 2 * 4;
    for b in 0..half / unit {
        out[(2 * b) * unit..][..unit].copy_from_slice(&g[b * unit..][..unit]);
        out[(2 * b + 1) * unit..][..unit].copy_from_slice(&u[b * unit..][..unit]);
    }
    Ok(())
}

fn bf16_at(bytes: &[u8], i: usize) -> f32 {
    bf16_round::value(u16::from_le_bytes([bytes[2 * i], bytes[2 * i + 1]]))
}

/// The fused routed experts sliced by rank: `gate_up_proj [E, 2w, L]` stacks
/// gate rows then up rows.
///
/// Upstream: `weights.zig:174  pub fn hostExperts`.
///
/// # Errors
/// [`Error::SplitNotOnBlocks`] for a share off the 128-row/input blocks or
/// outside the expert width; [`Error::UnexpectedTensor`] for mismatched
/// down/scale tensors.
pub fn host_experts(m: &MoeTensors<'_>, share: Share) -> Result<HostExperts, Error> {
    let e = m.gate_up.dim(0);
    let two = m.gate_up.dim(1);
    let l = m.gate_up.dim(2);
    let full = two / 2;
    let w = share.len;
    let b = FP8_EXPERTS_BLOCK;
    if w == 0 || share.lo % b != 0 || w % b != 0 || share.lo + w > full || l % b != 0 {
        return Err(Error::SplitNotOnBlocks);
    }
    if m.down.dim(0) != e || m.down.dim(1) != l || m.down.dim(2) != full {
        return Err(Error::UnexpectedTensor);
    }
    let lb = l / b;
    let fb = full / b;
    if m.gate_up.data.len() != e * two * l
        || m.down.data.len() != e * l * full
        || m.gate_up_s.data.len() < e * 2 * fb * lb * 2
        || m.down_s.data.len() < e * lb * fb * 2
    {
        return Err(Error::UnexpectedTensor);
    }
    let mut h = HostExperts {
        up: vec![0u32; e * w * l / 2],
        down: vec![0u32; e * w * l / 4],
        up_scale: vec![0.0f32; e * 2 * (w / b) * lb],
        down_scale: vec![0.0f32; e * lb * (w / b)],
    };
    let mut cols = vec![0u8; l * w];
    for x in 0..e {
        let gu = &m.gate_up.data[x * two * l..][..two * l];
        fp8_pack_gate_up(
            &mut h.up[x * w * l / 2..][..w * l / 2],
            &gu[share.lo * l..][..w * l],
            &gu[(full + share.lo) * l..][..w * l],
            w,
            l,
        )?;
        let dn = &m.down.data[x * l * full..][..l * full];
        for r in 0..l {
            cols[r * w..][..w].copy_from_slice(&dn[r * full + share.lo..][..w]);
        }
        fp8_pack_one(
            &mut h.down[x * w * l / 4..][..w * l / 4],
            &cols,
            l,
            w,
        )?;
        let us = x * 2 * (w / b) * lb;
        for half in 0..2 {
            for rb in 0..w / b {
                for cb in 0..lb {
                    let src = (x * 2 * fb + half * fb + share.lo / b + rb) * lb + cb;
                    h.up_scale[us + (half * (w / b) + rb) * lb + cb] =
                        bf16_at(m.gate_up_s.data, src);
                }
            }
        }
        let ds = x * lb * (w / b);
        for rb in 0..lb {
            for cb in 0..w / b {
                let src = (x * lb + rb) * fb + share.lo / b + cb;
                h.down_scale[ds + rb * (w / b) + cb] = bf16_at(m.down_s.data, src);
            }
        }
    }
    Ok(h)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fp8_partition::even;
    use tensorfold_safetensors::DType;

    fn tensor<'a>(dtype: DType, shape: &'a [usize], bytes: &'a [u8]) -> Tensor<'a> {
        Tensor {
            dtype,
            shape,
            data: bytes,
        }
    }

    fn fill(bytes: &mut [u8], seed: u8) {
        for (i, b) in bytes.iter_mut().enumerate() {
            *b = (i.wrapping_mul(131).wrapping_add(usize::from(seed))) as u8;
        }
    }

    /// Mirrors `weights_test.zig:24` "bf16 shares: rows stack and inputs slice
    /// before the lane's packing".
    #[test]
    fn bf16_shares_rows_stack_and_inputs_slice_before_the_lanes_packing() {
        let n = 256;
        let k = 192;
        let mut g = vec![0u16; n * k];
        let mut u = vec![0u16; n * k];
        for i in 0..n * k {
            g[i] = (i * 3 + 1) as u16;
            u[i] = (i * 5 + 2) as u16;
        }
        let gb: Vec<u8> = g.iter().flat_map(|v| v.to_le_bytes()).collect();
        let ub: Vec<u8> = u.iter().flat_map(|v| v.to_le_bytes()).collect();
        let shape = [n, k];
        let gt = tensor(DType::BF16, &shape, &gb);
        let ut = tensor(DType::BF16, &shape, &ub);
        let rows = Share { lo: 128, len: 128 };
        let cols = Share { lo: 64, len: 128 };
        let p = pack(
            &[
                Part {
                    p: Proj::Bf16(gt),
                    rows,
                },
                Part {
                    p: Proj::Bf16(ut),
                    rows,
                },
            ],
            cols,
        )
        .expect("pack");
        assert_eq!(p.mode, qmmf::Mode::Bf16);
        assert_eq!((p.n, p.k), (256, 128));
        assert!(p.scales.is_empty());
        let mut want_rows = vec![0u16; 256 * 128];
        for r in 0..256 {
            for c in 0..128 {
                let src = if r < 128 { &g } else { &u };
                want_rows[r * 128 + c] = src[(rows.lo + r % 128) * k + cols.lo + c];
            }
        }
        let mut want = vec![0u16; 256 * 128];
        qmmf::pack_bf16(&mut want, &want_rows, 256, 128);
        let want_bytes: Vec<u8> = want.iter().flat_map(|v| v.to_le_bytes()).collect();
        assert_eq!(p.codes, want_bytes);
    }

    /// Mirrors `weights_test.zig:53` "block-FP8 shares: codes repacked, bf16
    /// scale_inv widened into the share's tiles, stacked parts too".
    #[test]
    fn block_fp8_shares_codes_repacked_and_scales_widened_into_tiles() {
        let n = 384usize;
        let k = 256usize;
        let mut codes = [vec![0u8; n * k], vec![0u8; n * k]];
        fill(&mut codes[0], 3);
        fill(&mut codes[1], 77);
        let mut inv = [vec![0u16; 6], vec![0u16; 6]];
        for (p, s) in inv.iter_mut().enumerate() {
            for (i, v) in s.iter_mut().enumerate() {
                *v = bf16_round::bits(((i + 1 + 10 * p) as f32) * 0.25);
            }
        }
        let inv_bytes: [Vec<u8>; 2] = [
            inv[0].iter().flat_map(|v| v.to_le_bytes()).collect(),
            inv[1].iter().flat_map(|v| v.to_le_bytes()).collect(),
        ];
        let shape = [n, k];
        let inv_shape = [3usize, 2];
        let make = |p: usize| Proj::Fp8 {
            weight: tensor(DType::F8E4M3, &shape, &codes[p]),
            scale_inv: tensor(DType::BF16, &inv_shape, &inv_bytes[p]),
        };
        let rows = Share { lo: 128, len: 128 };
        let cols = Share { lo: 128, len: 128 };
        let one = pack(
            &[Part {
                p: make(0),
                rows,
            }],
            cols,
        )
        .expect("one");
        let mut sub = vec![0u8; 128 * 128];
        for r in 0..128 {
            sub[r * 128..][..128]
                .copy_from_slice(&codes[0][(rows.lo + r) * k + cols.lo..][..128]);
        }
        let mut want = vec![0u8; 128 * 128];
        cuda_fp8::pack_codes(&mut want, &sub, 128, 128);
        assert_eq!(one.codes, want);
        let mut whole = vec![0f32; 6];
        for (w, &b) in whole.iter_mut().zip(inv[0].iter()) {
            *w = bf16_round::value(b);
        }
        let mut tiles = vec![0f32; 128 * 2];
        pack_scales_at(&mut tiles, &whole, n, k, rows.lo, cols.lo, 128, 128).expect("scales");
        assert_eq!(one.scales, tiles);
        assert_eq!(one.scales[0], 4.0 * 0.25);
        let two = pack(
            &[
                Part {
                    p: make(0),
                    rows,
                },
                Part {
                    p: make(1),
                    rows: Share { lo: 256, len: 128 },
                },
            ],
            cols,
        )
        .expect("two");
        assert_eq!(two.n, 256);
        for r in 0..256usize {
            for gi in 0..2usize {
                let p = r / 128;
                let src_row = if p == 0 {
                    rows.lo + r
                } else {
                    256 + r - 128
                };
                let want_s = bf16_round::value(
                    inv[p][(src_row / 128) * 2 + (cols.lo + gi * 64) / 128],
                );
                assert_eq!(
                    want_s,
                    two.scales[(r / 64 * 2 + gi) * 64 + r % 64],
                    "row {r} group {gi}"
                );
            }
        }
    }

    /// Mirrors `weights_test.zig:109` "shares off the 64-value groups, past the
    /// rows, or mixed formats are refused".
    #[test]
    fn shares_off_the_64_value_groups_past_rows_or_mixed_formats_are_refused() {
        let w = vec![0u8; 256 * 128 * 2];
        let c = vec![0u8; 256 * 128];
        let s = [0x3f80u16; 2];
        let sb: Vec<u8> = s.iter().flat_map(|v| v.to_le_bytes()).collect();
        let b = Proj::Bf16(tensor(DType::BF16, &[256, 128], &w));
        let f = Proj::Fp8 {
            weight: tensor(DType::F8E4M3, &[256, 128], &c),
            scale_inv: tensor(DType::BF16, &[2, 1], &sb),
        };
        let all = Share { lo: 0, len: 128 };
        assert_eq!(
            pack(
                &[Part {
                    p: b.clone(),
                    rows: all
                }],
                Share { lo: 32, len: 64 }
            ),
            Err(Error::SplitNotOnBlocks)
        );
        assert_eq!(
            pack(
                &[Part {
                    p: b.clone(),
                    rows: Share { lo: 200, len: 128 }
                }],
                all
            ),
            Err(Error::SplitOutOfRange)
        );
        assert_eq!(
            pack(
                &[
                    Part {
                        p: b.clone(),
                        rows: all
                    },
                    Part {
                        p: f.clone(),
                        rows: all
                    }
                ],
                all
            ),
            Err(Error::UnexpectedTensor)
        );
        assert_eq!(
            pack(
                &[
                    Part {
                        p: f.clone(),
                        rows: Share { lo: 0, len: 96 }
                    },
                    Part { p: f, rows: all }
                ],
                all
            ),
            Err(Error::SplitNotOnBlocks)
        );
    }

    /// Mirrors `weights_test.zig:131` "fused experts: gate rows then up rows of
    /// gate_up_proj, down's inputs, each rank's blocks of both scales".
    #[test]
    fn fused_experts_gate_rows_then_up_rows_and_each_ranks_blocks() {
        let e = 2usize;
        let full = 256usize;
        let l = 128usize;
        let mut gu = vec![0u8; e * 2 * full * l];
        let mut dn = vec![0u8; e * l * full];
        fill(&mut gu, 5);
        fill(&mut dn, 91);
        let mut gus = vec![0u16; e * 4];
        let mut dns = vec![0u16; e * 2];
        for (i, v) in gus.iter_mut().enumerate() {
            *v = bf16_round::bits((i + 1) as f32);
        }
        for (i, v) in dns.iter_mut().enumerate() {
            *v = bf16_round::bits((100 + i) as f32);
        }
        let gus_b: Vec<u8> = gus.iter().flat_map(|v| v.to_le_bytes()).collect();
        let dns_b: Vec<u8> = dns.iter().flat_map(|v| v.to_le_bytes()).collect();
        let gu_shape = [e, 2 * full, l];
        let gus_shape = [e, 4, 1];
        let dn_shape = [e, l, full];
        let dns_shape = [e, 1, 2];
        let m = MoeTensors {
            gate_up: tensor(DType::F8E4M3, &gu_shape, &gu),
            gate_up_s: tensor(DType::BF16, &gus_shape, &gus_b),
            down: tensor(DType::F8E4M3, &dn_shape, &dn),
            down_s: tensor(DType::BF16, &dns_shape, &dns_b),
        };
        for rank in 0..2usize {
            let share = even(full, 128, rank, 2).expect("share");
            let h = host_experts(&m, share).expect("experts");
            let w = share.len;
            for x in 0..e {
                let base = x * 2 * full * l;
                let mut want = vec![0u32; w * l / 2];
                fp8_pack_gate_up(
                    &mut want,
                    &gu[base + share.lo * l..][..w * l],
                    &gu[base + (full + share.lo) * l..][..w * l],
                    w,
                    l,
                )
                .expect("gate up");
                assert_eq!(
                    &h.up[x * w * l / 2..][..w * l / 2],
                    &want[..],
                    "up expert {x} rank {rank}"
                );
                let mut cols = vec![0u8; l * w];
                for r in 0..l {
                    cols[r * w..][..w]
                        .copy_from_slice(&dn[x * l * full + r * full + share.lo..][..w]);
                }
                let mut wd = vec![0u32; l * w / 4];
                fp8_pack_one(&mut wd, &cols, l, w).expect("down");
                assert_eq!(
                    &h.down[x * w * l / 4..][..w * l / 4],
                    &wd[..],
                    "down expert {x} rank {rank}"
                );
                assert_eq!(h.up_scale[x * 2], (x * 4 + rank + 1) as f32);
                assert_eq!(h.up_scale[x * 2 + 1], (x * 4 + 2 + rank + 1) as f32);
                assert_eq!(h.down_scale[x], (100 + x * 2 + rank) as f32);
            }
        }
        assert_eq!(
            host_experts(
                &m,
                Share {
                    lo: 64,
                    len: 128
                }
            ),
            Err(Error::SplitNotOnBlocks)
        );
    }

    /// Mirrors `fp8_pack_test.zig:112` "stacked block-FP8 slices crossing
    /// 128x128 scale blocks in both dimensions hit every block transition".
    #[test]
    fn stacked_block_fp8_slices_crossing_scale_blocks_hit_every_transition() {
        let n = 256usize;
        let k = 256usize;
        let mut codes = [vec![0u8; n * k], vec![0u8; n * k]];
        fill(&mut codes[0], 11);
        fill(&mut codes[1], 43);
        let inv: [[u16; 4]; 2] = [
            [
                bf16_round::bits(1.0),
                bf16_round::bits(2.0),
                bf16_round::bits(3.0),
                bf16_round::bits(4.0),
            ],
            [
                bf16_round::bits(5.0),
                bf16_round::bits(6.0),
                bf16_round::bits(7.0),
                bf16_round::bits(8.0),
            ],
        ];
        let inv_b: [Vec<u8>; 2] = [
            inv[0].iter().flat_map(|v| v.to_le_bytes()).collect(),
            inv[1].iter().flat_map(|v| v.to_le_bytes()).collect(),
        ];
        let shape = [n, k];
        let inv_shape = [2usize, 2];
        let make = |p: usize| Proj::Fp8 {
            weight: tensor(DType::F8E4M3, &shape, &codes[p]),
            scale_inv: tensor(DType::BF16, &inv_shape, &inv_b[p]),
        };
        // Two 64-row slices starting at rows 100 and 127 with columns
        // [64, 192) cross row=128 and col=128 boundaries.
        let r0 = Share { lo: 100, len: 64 };
        let r1 = Share { lo: 127, len: 64 };
        let cols = Share { lo: 64, len: 128 };
        let packed = pack(
            &[
                Part {
                    p: make(0),
                    rows: r0,
                },
                Part {
                    p: make(1),
                    rows: r1,
                },
            ],
            cols,
        )
        .expect("packed");
        assert_eq!((packed.n, packed.k), (128, 128));
        assert_eq!(packed.scales.len(), 256);
        assert_eq!(packed.scales[27], 1.0);
        assert_eq!(packed.scales[28], 3.0);
        assert_eq!(packed.scales[64 + 27], 2.0);
        assert_eq!(packed.scales[64 + 28], 4.0);
        assert_eq!(packed.scales[128], 5.0);
        assert_eq!(packed.scales[129], 7.0);
        assert_eq!(packed.scales[192], 6.0);
        assert_eq!(packed.scales[193], 8.0);
        let mut want_scales = vec![0f32; 256];
        for i in 0..64 {
            want_scales[i] = if i < 28 { 1.0 } else { 3.0 };
            want_scales[64 + i] = if i < 28 { 2.0 } else { 4.0 };
            want_scales[128 + i] = if i < 1 { 5.0 } else { 7.0 };
            want_scales[192 + i] = if i < 1 { 6.0 } else { 8.0 };
        }
        assert_eq!(packed.scales, want_scales);
        let mut raw = vec![0u8; 128 * 128];
        for i in 0..64 {
            raw[i * 128..][..128]
                .copy_from_slice(&codes[0][(r0.lo + i) * k + cols.lo..][..128]);
            raw[(64 + i) * 128..][..128]
                .copy_from_slice(&codes[1][(r1.lo + i) * k + cols.lo..][..128]);
        }
        let mut want_codes = vec![0u8; 128 * 128];
        cuda_fp8::pack_codes(&mut want_codes, &raw, 128, 128);
        assert_eq!(packed.codes, want_codes);
    }

    /// Mirrors `fp8_pack_test.zig:170` "packHConcat concatenates two bf16
    /// column slices and packs for qmmf".
    #[test]
    fn pack_h_concat_concatenates_two_bf16_column_slices_and_packs_for_qmmf() {
        let mut left = vec![0u16; 128 * 96];
        let mut right = vec![0u16; 128 * 96];
        for i in 0..left.len() {
            left[i] = (i.wrapping_mul(7) + 3) as u16;
            right[i] = (i.wrapping_mul(11) + 5) as u16;
        }
        let lb: Vec<u8> = left.iter().flat_map(|v| v.to_le_bytes()).collect();
        let rb: Vec<u8> = right.iter().flat_map(|v| v.to_le_bytes()).collect();
        let shape = [128usize, 96];
        let lt = tensor(DType::BF16, &shape, &lb);
        let rt = tensor(DType::BF16, &shape, &rb);
        let rows = Share { lo: 32, len: 64 };
        let lc = Share { lo: 16, len: 64 };
        let rc = Share { lo: 32, len: 64 };
        let p = pack_h_concat(lt.clone(), lc, rt.clone(), rc, rows).expect("packHConcat");
        assert_eq!(p.mode, qmmf::Mode::Bf16);
        assert_eq!((p.n, p.k), (64, 128));
        assert!(p.scales.is_empty());
        let mut merged = vec![0u16; 64 * 128];
        for i in 0..64 {
            let r = rows.lo + i;
            merged[i * 128..][..64]
                .copy_from_slice(&left[r * 96 + lc.lo..][..64]);
            merged[i * 128 + 64..][..64]
                .copy_from_slice(&right[r * 96 + rc.lo..][..64]);
        }
        let mut want = vec![0u16; 128 * 128];
        qmmf::pack_bf16(&mut want, &merged, 64, 128);
        let want_bytes: Vec<u8> = want.iter().flat_map(|v| v.to_le_bytes()).collect();
        assert_eq!(p.codes, want_bytes);
        assert_eq!(
            pack_h_concat(
                lt.clone(),
                Share { lo: 0, len: 32 },
                rt.clone(),
                Share { lo: 0, len: 16 },
                rows
            ),
            Err(Error::SplitNotOnBlocks)
        );
        assert_eq!(
            pack_h_concat(
                lt,
                Share { lo: 64, len: 64 },
                rt,
                rc,
                rows
            ),
            Err(Error::SplitOutOfRange)
        );
    }

    /// Mirrors the remaining assertions of `fp8_pack_test.zig:199`
    /// "projection packing refuses empty parts, unaligned slices, mixed
    /// formats, and non-finite scales".
    #[test]
    fn projection_packing_refuses_empty_parts_and_non_finite_scales() {
        let w = vec![0u8; 256 * 128 * 2];
        let c = vec![0u8; 256 * 128];
        let all = Share { lo: 0, len: 128 };
        assert_eq!(pack(&[], all), Err(Error::UnexpectedTensor));
        for bad in [0x7fc0u16, 0x7f80] {
            let s = [0x3f80u16, bad];
            let sb: Vec<u8> = s.iter().flat_map(|v| v.to_le_bytes()).collect();
            let f = Proj::Fp8 {
                weight: tensor(DType::F8E4M3, &[256, 128], &c),
                scale_inv: tensor(DType::BF16, &[2, 1], &sb),
            };
            assert_eq!(
                pack(&[Part { p: f, rows: all }], all),
                Err(Error::UnsupportedQuantization)
            );
        }
        // A malformed BF16 projection (rank 1 / short buffer) is refused by
        // the ported `checkProj` rather than indexing out of bounds.
        let short = Proj::Bf16(tensor(DType::BF16, &[256, 128], &w[..100]));
        assert_eq!(
            pack(&[Part { p: short, rows: all }], all),
            Err(Error::UnexpectedTensor)
        );
    }
}
