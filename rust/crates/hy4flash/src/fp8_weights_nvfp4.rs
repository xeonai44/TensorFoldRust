//! An NVFP4 build's MLP host packing: lane shares of the stored projections
//! and routed experts packed as Nvfp4Experts takes them.
//!
//! Port of the host pure half of
//! `zig/src/families/hy4_flash/fp8/weights_nvfp4.zig` (180 lines) and its
//! tests in `fp8/weights_nvfp4_test.zig` (113 lines). Device uploads
//! (`lane`, `mlp`, `hostExperts`' device copy) are CUDA gaps; [`Lane4::pack`]
//! and [`pack_expert`] are complete. Different kernels: upstream's
//! `Nvfp4Experts.packOne/packGateUp/bytes` (`cuda/experts.zig:481-533`) and
//! `nvfp4.packWords/packScales` (`cuda/nvfp4.zig:24-56`) are mirrored
//! locally because their rust half has not landed.

use tensorfold_core::nvfp4_slice::{self, Source};
use tensorfold_core::quant::slice::Span;
use tensorfold_cuda::nvfp4;
use tensorfold_cuda::qmmf;

use crate::fp8_partition::Share;
use crate::fp8_weights;

/// The module's host-pack refusals.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    SplitNotOnBlocks,
    SplitOutOfRange,
    UnexpectedTensor,
    BadNvfp4,
    BadNvfp4Slice,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::SplitNotOnBlocks => "SplitNotOnBlocks",
            Error::SplitOutOfRange => "SplitOutOfRange",
            Error::UnexpectedTensor => "UnexpectedTensor",
            Error::BadNvfp4 => "BadNvfp4",
            Error::BadNvfp4Slice => "BadNvfp4Slice",
        })
    }
}

impl std::error::Error for Error {}

impl From<nvfp4_slice::Error> for Error {
    fn from(e: nvfp4_slice::Error) -> Self {
        match e {
            nvfp4_slice::Error::BadNvfp4 => Error::BadNvfp4,
            nvfp4_slice::Error::BadNvfp4Slice => Error::BadNvfp4Slice,
            _ => Error::UnexpectedTensor,
        }
    }
}

impl From<fp8_weights::Error> for Error {
    fn from(e: fp8_weights::Error) -> Self {
        match e {
            fp8_weights::Error::UnexpectedTensor => Error::UnexpectedTensor,
            fp8_weights::Error::SplitOutOfRange => Error::SplitOutOfRange,
            fp8_weights::Error::SplitNotOnBlocks => Error::SplitNotOnBlocks,
            fp8_weights::Error::UnsupportedQuantization => Error::BadNvfp4,
        }
    }
}

/// Upstream: `weights_nvfp4.zig:25  pub const Lane4`.
#[derive(Clone, Debug, PartialEq)]
pub struct Lane4 {
    pub words: Vec<u32>,
    pub tiles: Vec<u8>,
    pub global: f32,
    pub n: usize,
    pub k: usize,
}

fn span(s: Share) -> Span {
    Span {
        from: s.lo,
        to: s.lo + s.len,
    }
}

/// Codes `[n, k/2]` (low nibble first) as `qmm.pack` tiles them: int32 words
/// `[npad/64][k/64][8][32][2]`, rows past n zero
/// (`cuda/nvfp4.zig:24  pub fn packWords`).
///
/// # Errors
/// [`Error::UnexpectedTensor`] for a malformed shape or buffer.
pub fn pack_words(out: &mut [u32], codes: &[u8], n: usize, k: usize) -> Result<(), Error> {
    let npad = nvfp4::padded(n);
    let kg = k / qmmf::GROUP;
    if k % qmmf::GROUP != 0
        || out.len() != npad / 64 * kg * 512
        || codes.len() != n * k / 2
    {
        return Err(Error::UnexpectedTensor);
    }
    const OFFS: [usize; 8] = [0, 8, 16, 24, 1, 9, 17, 25];
    for (idx, o) in out.iter_mut().enumerate() {
        let v = idx & 1;
        let lane = (idx >> 1) & 31;
        let j = (idx >> 6) & 7;
        let tg = idx >> 9;
        let g = tg % kg;
        let row = (tg / kg) * 64 + j * 8 + (lane >> 2);
        let mut word: u32 = 0;
        if row < n {
            for (p, &off) in OFFS.iter().enumerate() {
                let input = g * 64 + 32 * v + 2 * (lane & 3) + off;
                let byte = codes[row * (k / 2) + input / 2];
                let nib: u32 = if input & 1 == 0 {
                    u32::from(byte & 0xF)
                } else {
                    u32::from(byte >> 4)
                };
                word |= nib << (4 * p);
            }
        }
        *o = word;
    }
    Ok(())
}

/// e4m3 scales `[n, k/16]` as a 64-column tile's scales together
/// `[npad/64][k/64][64][4]`, rows past n zero (`cuda/nvfp4.zig:48`).
///
/// # Errors
/// [`Error::UnexpectedTensor`] for a malformed shape or buffer.
pub fn pack_scales(out: &mut [u8], scales: &[u8], n: usize, k: usize) -> Result<(), Error> {
    let npad = nvfp4::padded(n);
    let kg = k / qmmf::GROUP;
    if k % qmmf::GROUP != 0
        || out.len() != npad * (k / 16)
        || scales.len() != n * (k / 16)
    {
        return Err(Error::UnexpectedTensor);
    }
    for t in 0..npad / 64 {
        for g in 0..kg {
            for c in 0..64 {
                let row = t * 64 + c;
                for q in 0..4 {
                    out[((t * kg + g) * 64 + c) * 4 + q] = if row < n {
                        scales[row * (k / 16) + g * 4 + q]
                    } else {
                        0
                    };
                }
            }
        }
    }
    Ok(())
}

/// `Nvfp4Experts.cols` (`cuda/experts.zig:358`).
pub const NVFP4_EXPERTS_COLS: usize = 32;
/// `Nvfp4Experts.words` (`cuda/experts.zig:359`).
pub const NVFP4_EXPERTS_WORDS: usize = 144;

/// Bytes of `count` experts' blocks for `n` outputs from `k` inputs:
/// `[E][n/32][k/32][parts][144]` int32 (`cuda/experts.zig:481`).
#[must_use]
pub fn expert_bytes(count: usize, n: usize, k: usize, parts: usize) -> usize {
    count * (n / NVFP4_EXPERTS_COLS) * (k / 32) * parts * NVFP4_EXPERTS_WORDS * 4
}

/// Where input `16h + 4t + q` of a lane's word sits: nibble
/// `2h + q/2 + 4(q%2)` (`cuda/experts.zig:487`).
#[must_use]
pub fn expert_slot(h: usize, q: usize) -> u32 {
    (4 * (2 * h + q / 2 + 4 * (q % 2))) as u32
}

fn pack_part(
    out: &mut [u32],
    parts: usize,
    part: usize,
    codes: &[u8],
    scales: &[u8],
    n: usize,
    k: usize,
) -> Result<(), Error> {
    let kg = k / 32;
    if n % NVFP4_EXPERTS_COLS != 0
        || k % 32 != 0
        || out.len() != n / NVFP4_EXPERTS_COLS * kg * parts * NVFP4_EXPERTS_WORDS
        || part >= parts
        || codes.len() != n * k / 2
        || scales.len() != n * k / 16
    {
        return Err(Error::UnexpectedTensor);
    }
    for cb in 0..n / NVFP4_EXPERTS_COLS {
        for g in 0..kg {
            let block_start = ((cb * kg + g) * parts + part) * NVFP4_EXPERTS_WORDS;
            let block = &mut out[block_start..block_start + NVFP4_EXPERTS_WORDS];
            for gq in 0..8 {
                for t in 0..4 {
                    for j in 0..4 {
                        let row = cb * NVFP4_EXPERTS_COLS + j * 8 + gq;
                        let mut w: u32 = 0;
                        for h in 0..2 {
                            for q in 0..4 {
                                let input = g * 32 + h * 16 + t * 4 + q;
                                let byte = codes[row * (k / 2) + input / 2];
                                let nib: u32 = if input & 1 == 0 {
                                    u32::from(byte & 0xF)
                                } else {
                                    u32::from(byte >> 4)
                                };
                                w |= nib << expert_slot(h, q);
                            }
                        }
                        block[(gq * 4 + t) * 4 + j] = w;
                    }
                }
            }
            for t in 0..4 {
                for h in 0..2 {
                    for j in 0..4 {
                        for c in 0..2 {
                            let row = cb * NVFP4_EXPERTS_COLS + j * 8 + t * 2 + c;
                            let at = ((t * 2 + h) * 4 + j) * 2 + c;
                            let word = 128 + at / 4;
                            let shift = 8 * (at % 4);
                            let byte = u32::from(scales[row * (k / 16) + g * 2 + h]);
                            block[word] =
                                (block[word] & !(0xFFu32 << shift)) | (byte << shift);
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

/// One expert's words `[n, k/2]` and e4m3 scales `[n, k/16]` as blocks
/// `[n/32][k/32][144]` (`cuda/experts.zig:491`).
///
/// # Errors
/// [`Error::UnexpectedTensor`] for a malformed shape or buffer.
pub fn pack_one(
    out: &mut [u32],
    codes: &[u8],
    scales: &[u8],
    n: usize,
    k: usize,
) -> Result<(), Error> {
    pack_part(out, 1, 0, codes, scales, n, k)
}

/// Gate and up interleaved as `[n/32][k/32][2][144]` (`cuda/experts.zig:496`).
///
/// # Errors
/// [`Error::UnexpectedTensor`] for a malformed shape or buffer.
#[allow(clippy::too_many_arguments)]
pub fn pack_gate_up(
    out: &mut [u32],
    gate_codes: &[u8],
    gate_scales: &[u8],
    up_codes: &[u8],
    up_scales: &[u8],
    n: usize,
    k: usize,
) -> Result<(), Error> {
    pack_part(out, 2, 0, gate_codes, gate_scales, n, k)?;
    pack_part(out, 2, 1, up_codes, up_scales, n, k)
}

impl Lane4 {
    /// Rows `rows` and inputs `cols` of `p`: inputs in whole 64-value groups
    /// (the lane's stage), scales intact.
    ///
    /// Upstream: `weights_nvfp4.zig:44  Lane4.pack`.
    ///
    /// # Errors
    /// [`Error::SplitNotOnBlocks`], [`Error::BadNvfp4Slice`],
    /// [`Error::BadNvfp4`], or [`Error::UnexpectedTensor`].
    pub fn pack(p: &Source<'_>, rows: Share, cols: Share) -> Result<Lane4, Error> {
        if cols.lo % qmmf::GROUP != 0 || cols.len % qmmf::GROUP != 0 {
            return Err(Error::SplitNotOnBlocks);
        }
        let l = nvfp4_slice::slice(p, span(rows), span(cols))?;
        if l.n == 0 || l.k == 0 || l.k % qmmf::GROUP != 0 {
            return Err(Error::UnexpectedTensor);
        }
        let npad = nvfp4::padded(l.n);
        let mut words = vec![0u32; npad / 64 * (l.k / qmmf::GROUP) * 512];
        let mut tiles = vec![0u8; npad * (l.k / 16)];
        pack_words(&mut words, &l.codes, l.n, l.k)?;
        pack_scales(&mut tiles, &l.scales, l.n, l.k)?;
        Ok(Lane4 {
            words,
            tiles,
            global: l.global,
            n: l.n,
            k: l.k,
        })
    }
}

/// The routed experts of one layer packed as Nvfp4Experts takes them.
///
/// Upstream: `weights_nvfp4.zig:77  pub const HostExperts`.
#[derive(Clone, Debug, PartialEq)]
pub struct HostExperts {
    pub up: Vec<u32>,
    pub down: Vec<u32>,
    pub up_scale: Vec<f32>,
    pub down_scale: Vec<f32>,
}

/// Which projection of an expert `host_experts` asks the checkpoint for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExpertProj {
    Gate,
    Up,
    Down,
}

/// Every expert's gate and up rows `share`, down's inputs `share` (whole
/// 32-input blocks keep scale groups whole).
///
/// Upstream: `weights_nvfp4.zig:93  pub fn hostExperts`.
///
/// # Errors
/// [`Error::SplitNotOnBlocks`] for a share off 32-row/input blocks or past
/// `width`, or the per-expert [`pack_expert`] refusal.
pub fn host_experts<'a, F>(
    experts: usize,
    width: usize,
    latent: usize,
    share: Share,
    mut expert: F,
) -> Result<HostExperts, Error>
where
    F: FnMut(usize, ExpertProj) -> Result<Source<'a>, Error>,
{
    let w = share.len;
    let l = latent;
    if w == 0 || share.lo % 32 != 0 || w % 32 != 0 || share.lo + w > width || l % 32 != 0 {
        return Err(Error::SplitNotOnBlocks);
    }
    let up_len = expert_bytes(1, w, l, 2) / 4;
    let down_len = expert_bytes(1, l, w, 1) / 4;
    let mut h = HostExperts {
        up: vec![0u32; experts * up_len],
        down: vec![0u32; experts * down_len],
        up_scale: vec![0.0f32; experts * 2],
        down_scale: vec![0.0f32; experts],
    };
    for e in 0..experts {
        let p = [
            expert(e, ExpertProj::Gate)?,
            expert(e, ExpertProj::Up)?,
            expert(e, ExpertProj::Down)?,
        ];
        let g = pack_expert(
            &p,
            share,
            &mut h.up[e * up_len..][..up_len],
            &mut h.down[e * down_len..][..down_len],
        )?;
        h.up_scale[e * 2] = g[0];
        h.up_scale[e * 2 + 1] = g[1];
        h.down_scale[e] = g[2];
    }
    Ok(h)
}

/// One expert's gate, up and down cut to `share` and packed into `up` and
/// `down`; their three global scales.
///
/// Upstream: `weights_nvfp4.zig:115  pub fn packExpert`.
///
/// # Errors
/// [`Error::BadNvfp4Slice`]/[`Error::BadNvfp4`]/[`Error::UnexpectedTensor`].
pub fn pack_expert(
    p: &[Source<'_>; 3],
    share: Share,
    up: &mut [u32],
    down: &mut [u32],
) -> Result<[f32; 3], Error> {
    let l = nvfp4_slice::shapes(&p[0])?.k;
    let rows = span(share);
    let all = Span { from: 0, to: l };
    let g = nvfp4_slice::slice(&p[0], rows, all)?;
    let u = nvfp4_slice::slice(&p[1], rows, all)?;
    let d = nvfp4_slice::slice(&p[2], all, rows)?;
    if up.len() != expert_bytes(1, share.len, l, 2) / 4
        || down.len() != expert_bytes(1, l, share.len, 1) / 4
    {
        return Err(Error::UnexpectedTensor);
    }
    pack_gate_up(up, &g.codes, &g.scales, &u.codes, &u.scales, share.len, l)?;
    pack_one(down, &d.codes, &d.scales, l, share.len)?;
    Ok([g.global, u.global, d.global])
}

#[cfg(test)]
mod tests {
    use super::*;
    use tensorfold_core::nvfp4_slice::Scales;
    use tensorfold_safetensors::{DType, Tensor};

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

    /// A ModelOpt NVFP4 projection `[n, k]` over `codes` and `scales` (e4m3
    /// bytes), global `g` (`weights_nvfp4_test.zig:27  const Made`).
    struct Made {
        codes: Vec<u8>,
        scales: Vec<u8>,
        global: [u8; 4],
        input: [u8; 4],
    }

    impl Made {
        fn init(n: usize, k: usize, seed: u8, g: f32) -> Made {
            let mut m = Made {
                codes: vec![0u8; n * k / 2],
                scales: vec![0u8; n * k / 16],
                global: g.to_le_bytes(),
                input: 1.0f32.to_le_bytes(),
            };
            fill(&mut m.codes, seed);
            for (i, s) in m.scales.iter_mut().enumerate() {
                *s = (0x30u32 + ((i * 7 + usize::from(seed)) % 0x20) as u32) as u8;
            }
            m
        }

        fn proj(&self, n: usize, k: usize) -> Source<'_> {
            Source {
                weight: Tensor {
                    dtype: DType::U8,
                    shape: Box::leak(Box::new([n, k / 2])),
                    data: &self.codes,
                },
                scales: Scales::Plain(Tensor {
                    dtype: DType::F8E4M3,
                    shape: Box::leak(Box::new([n, k / 16])),
                    data: &self.scales,
                }),
                global: tensor(DType::F32, &[], &self.global),
                input: Some(tensor(DType::F32, &[], &self.input)),
            }
        }
    }

    /// Mirrors `weights_nvfp4_test.zig:56` "a lane share by rows is the whole
    /// projection's tiles for those rows; inputs cut only on 64-value groups".
    #[test]
    fn a_lane_share_by_rows_is_the_whole_projections_tiles_for_those_rows() {
        let n = 256;
        let k = 192;
        let m = Made::init(n, k, 9, 0.25);
        let p = m.proj(n, k);
        let cols = Share { lo: 0, len: k };
        let whole = Lane4::pack(&p, Share { lo: 0, len: n }, cols).expect("whole");
        let half = Lane4::pack(&p, Share { lo: 128, len: 128 }, cols).expect("half");
        assert_eq!(half.global, 0.25);
        assert_eq!(
            &whole.words[whole.words.len() / 2..],
            &half.words[..],
            "words"
        );
        assert_eq!(
            &whole.tiles[whole.tiles.len() / 2..],
            &half.tiles[..],
            "tiles"
        );
        assert_eq!(
            Lane4::pack(&p, Share { lo: 0, len: n }, Share { lo: 32, len: 128 }),
            Err(Error::SplitNotOnBlocks)
        );
    }

    /// Mirrors `weights_nvfp4_test.zig:75` "an expert's rank shares are the
    /// whole expert's gate/up blocks, and down's inputs cut by the share".
    #[test]
    fn an_experts_rank_shares_are_the_whole_experts_blocks_and_downs_inputs_cut() {
        let width = 128;
        let latent = 64;
        let gate = Made::init(width, latent, 1, 0.5);
        let up = Made::init(width, latent, 2, 0.75);
        let down = Made::init(latent, width, 3, 1.5);
        let p = [
            gate.proj(width, latent),
            up.proj(width, latent),
            down.proj(latent, width),
        ];
        let mut up_all = vec![0u32; expert_bytes(1, width, latent, 2) / 4];
        let mut down_all = vec![0u32; expert_bytes(1, latent, width, 1) / 4];
        let g = pack_expert(
            &p,
            Share { lo: 0, len: width },
            &mut up_all,
            &mut down_all,
        )
        .expect("whole expert");
        assert_eq!(g, [0.5, 0.75, 1.5]);
        for world in [2usize, 4] {
            let w = width / world;
            let mut up_r = vec![0u32; expert_bytes(1, w, latent, 2) / 4];
            let mut down_r = vec![0u32; expert_bytes(1, latent, w, 1) / 4];
            let mut want_down = vec![0u32; down_r.len()];
            let mut codes = vec![0u8; latent * w / 2];
            let mut scales = vec![0u8; latent * w / 16];
            for r in 0..world {
                let share = Share { lo: r * w, len: w };
                pack_expert(&p, share, &mut up_r, &mut down_r).expect("rank expert");
                let at = share.lo / 32 * (up_r.len() / (w / 32));
                assert_eq!(&up_all[at..][..up_r.len()], &up_r[..], "up rank {r}");
                for row in 0..latent {
                    codes[row * w / 2..][..w / 2]
                        .copy_from_slice(&down.codes[row * width / 2 + share.lo / 2..][..w / 2]);
                    scales[row * w / 16..][..w / 16].copy_from_slice(
                        &down.scales[row * width / 16 + share.lo / 16..][..w / 16],
                    );
                }
                pack_one(&mut want_down, &codes, &scales, latent, w).expect("down");
                assert_eq!(&want_down[..], &down_r[..], "down rank {r}");
            }
        }
    }

    /// Mirrors `cuda/experts.zig:548` "a packed nvfp4 block puts each nibble
    /// and scale where nvfp4/experts.py's _pack does" (the local mirror of the
    /// kernel-side packer the port had to supply).
    #[test]
    fn a_packed_nvfp4_block_puts_each_nibble_and_scale_in_place() {
        let n = 64usize;
        let k = 64usize;
        let mut codes = vec![0u8; n * k / 2];
        for (i, c) in codes.iter_mut().enumerate() {
            *c = (i * 29 + 3) as u8;
        }
        let mut scales = vec![0u8; n * k / 16];
        for (i, c) in scales.iter_mut().enumerate() {
            *c = (i * 7 + 1) as u8;
        }
        let mut out = vec![0u32; n / 32 * (k / 32) * NVFP4_EXPERTS_WORDS];
        pack_one(&mut out, &codes, &scales, n, k).expect("pack");
        let w = NVFP4_EXPERTS_WORDS;
        let word = out[3 * w + (3 * 4 + 2) * 4 + 1];
        assert_eq!(
            u32::from(codes[43 * 32 + 59 / 2] >> 4),
            (word >> expert_slot(1, 3)) & 0xF
        );
        let block_bytes: Vec<u8> = out[3 * w + 128..][..16]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        assert_eq!(
            scales[44 * 4 + 3],
            block_bytes[((2 * 2 + 1) * 4 + 1) * 2]
        );
    }
}
