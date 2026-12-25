//! One GPU's NVFP4 routed experts packed on threads from the store's mapped
//! planes, through its pinned staging.
//!
//! Port of `zig/src/families/flashnext/cuda_modelopt_threads.zig` (287 lines)
//! and its host tests. The thread count, the packed planes' layout and the
//! threaded host packer are complete; the weight store, CUDA driver,
//! pinned staging and direct-gather loader wait for the flashnext CUDA
//! tranche.

use std::borrow::Cow;
use std::fmt;

use tensorfold_core::environment_read::{ReadEnvironment, read, value};
use tensorfold_core::nvfp4_csf::Plane;

pub const DEFAULT_THREADS: usize = 8;
pub const MAX_THREADS: usize = 32;
/// Pinned bytes a load stages at most, a whole number of experts' words at a time.
pub const STAGING_BYTES: usize = 192 << 20;
/// Upstream `cuda/experts.zig:359 Nvfp4Experts.cols`.
pub const COLS: usize = 32;
/// Upstream `cuda/experts.zig:360 Nvfp4Experts.words`.
pub const WORDS: usize = 144;

/// Why the loader refused (upstream's error set plus the environment's).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    InvalidEnvironment,
    UnexpectedTensor,
    UnsupportedQuantization,
    UnsupportedCsf,
    OutOfMemory,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Error::InvalidEnvironment => "InvalidEnvironment",
            Error::UnexpectedTensor => "UnexpectedTensor",
            Error::UnsupportedQuantization => "UnsupportedQuantization",
            Error::UnsupportedCsf => "UnsupportedCsf",
            Error::OutOfMemory => "OutOfMemory",
        })
    }
}

impl std::error::Error for Error {}

impl From<tensorfold_core::environment::Error> for Error {
    fn from(_: tensorfold_core::environment::Error) -> Self {
        Error::InvalidEnvironment
    }
}

/// TF_FLASHNEXT_LOAD_THREADS: unset, 8; otherwise 1 (loadShape's
/// one-expert loop) to 32 threads, anything else refused.
///
/// Upstream: `cuda_modelopt_threads.zig:17  pub fn parseThreads`.
pub fn parse_threads(v: Option<&str>) -> Result<usize, Error> {
    Ok(value::<usize>("TF_FLASHNEXT_LOAD_THREADS", v, DEFAULT_THREADS)?)
}

/// The same reading from the process environment.
///
/// Upstream: `cuda_modelopt_threads.zig:21  pub fn configured`.
pub fn configured() -> Result<usize, Error> {
    Ok(read::<usize>("TF_FLASHNEXT_LOAD_THREADS", DEFAULT_THREADS)?)
}

/// The same reading over an injected environment (upstream
/// `environment.read`).
pub fn configured_with<E: ReadEnvironment>(environment: &E) -> Result<usize, Error> {
    let raw = environment.get("TF_FLASHNEXT_LOAD_THREADS");
    parse_threads(raw.as_deref())
}

/// A projection's borrowed planes: FP4 codes, plain E4M3 scales or the CSF
/// planes, the global and its bytes.
///
/// Upstream: `cuda_modelopt_threads.zig:26  pub const View`.
#[derive(Clone, Copy, Debug)]
pub struct View<'a> {
    pub codes: &'a [u8],
    pub scales: &'a [u8],
    pub fixed: &'a [u8],
    pub exceptions: &'a [u8],
    pub global: f32,
    pub global_bytes: &'a [u8],
}

impl<'a> View<'a> {
    pub fn plain(codes: &'a [u8], scales: &'a [u8], global: f32) -> View<'a> {
        View {
            codes,
            scales,
            fixed: &[],
            exceptions: &[],
            global,
            global_bytes: &[],
        }
    }
}

/// Experts' packed words for `count` experts each `n` outputs from `k`
/// inputs and `parts` stacked matrices.
///
/// Upstream: `cuda/experts.zig:481  Nvfp4Experts.bytes` (bytes).
pub fn packed_bytes(count: usize, n: usize, k: usize, parts: usize) -> usize {
    count * (n / COLS) * (k / 32) * parts * WORDS * 4
}

/// Where input `16h + 4t + q` of a lane's word sits: nibble
/// `2h + q/2 + 4(q%2)` (fp4pair's field order).
///
/// Upstream: `cuda/experts.zig:487  Nvfp4Experts.slot`.
pub fn slot(h: usize, q: usize) -> u32 {
    (4 * (2 * h + q / 2 + 4 * (q % 2))) as u32
}

/// One expert's words `[n, k/2]` (low nibble first) and e4m3 scales
/// `[n, k/16]` as blocks `[n/32][k/32][144]` (`_pack`).
///
/// Upstream: `cuda/experts.zig:491  Nvfp4Experts.packOne`.
pub fn pack_one(out: &mut [u32], codes: &[u8], scales: &[u8], n: usize, k: usize) {
    pack_part(out, 1, 0, codes, scales, n, k);
}

/// Gate and up interleaved as `make()` stacks them, `[n/32][k/32][2][144]`,
/// packed in place (a loader packs thousands).
///
/// Upstream: `cuda/experts.zig:496  Nvfp4Experts.packGateUp`.
pub fn pack_gate_up(
    out: &mut [u32],
    gate_codes: &[u8],
    gate_scales: &[u8],
    up_codes: &[u8],
    up_scales: &[u8],
    n: usize,
    k: usize,
) {
    pack_part(out, 2, 0, gate_codes, gate_scales, n, k);
    pack_part(out, 2, 1, up_codes, up_scales, n, k);
}

/// `packOne` into matrix `part` of `parts` stacked per (column block, k32
/// group).
///
/// Upstream: `cuda/experts.zig:503  Nvfp4Experts.packPart`.
fn pack_part(
    out: &mut [u32],
    parts: usize,
    part: usize,
    codes: &[u8],
    scales: &[u8],
    n: usize,
    k: usize,
) {
    let kg = k / 32;
    assert!(n % COLS == 0 && k % 32 == 0);
    assert!(out.len() == n / COLS * kg * parts * WORDS);
    assert!(part < parts);
    assert!(codes.len() == n * k / 2 && scales.len() == n * k / 16);
    for cb in 0..n / COLS {
        for g in 0..kg {
            let block_start = ((cb * kg + g) * parts + part) * WORDS;
            for gq in 0..8 {
                for t in 0..4 {
                    for j in 0..4 {
                        let row = cb * COLS + j * 8 + gq;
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
                                w |= nib << slot(h, q);
                            }
                        }
                        out[block_start + (gq * 4 + t) * 4 + j] = w;
                    }
                }
            }
            // The scales tile: 16 bytes packed little-endian into the last
            // four words of the 144-word block.
            let mut sc = [0u8; 64];
            for t in 0..4 {
                for h in 0..2 {
                    for j in 0..4 {
                        for c in 0..2 {
                            let row = cb * COLS + j * 8 + t * 2 + c;
                            sc[((t * 2 + h) * 4 + j) * 2 + c] =
                                scales[row * (k / 16) + g * 2 + h];
                        }
                    }
                }
            }
            for i in 0..16 {
                out[block_start + 128 + i] =
                    u32::from_le_bytes(sc[i * 4..i * 4 + 4].try_into().expect("four bytes"));
            }
        }
    }
}

/// A view's row-major E4M3 scales `[n, k/16]`: the plain plane, or its CSF
/// planes decoded whole as `slice.slice` does.
///
/// Upstream: `cuda_modelopt_threads.zig:113  fn scalesOf`.
fn scales_of<'a>(v: &'a View<'a>, n: usize, k: usize) -> Result<Cow<'a, [u8]>, Error> {
    if !v.scales.is_empty() {
        return Ok(Cow::Borrowed(v.scales));
    }
    let plane = Plane::init(n, k / 16, v.fixed, v.exceptions)
        .map_err(|_| Error::UnsupportedCsf)?;
    let mut out = vec![0u8; n * (k / 16)];
    plane
        .decode(&mut out, 0, n, 0, k / 16)
        .map_err(|_| Error::UnsupportedCsf)?;
    Ok(Cow::Owned(out))
}

/// Experts `[lo, hi)` of `views` (gate, up, down each) packed as
/// `loadShape`'s loop packs them, into `up` and `down`.
#[allow(clippy::too_many_arguments)] // the work's exact parameter list
fn pack_range(
    views: &[View<'_>],
    up: &mut [u32],
    down: &mut [u32],
    width: usize,
    dims: usize,
    lo: usize,
    hi: usize,
    up_words: usize,
    down_words: usize,
) -> Result<(), Error> {
    for (j, i) in (lo..hi).enumerate() {
        let g = &views[3 * i];
        let u = &views[3 * i + 1];
        let o = &views[3 * i + 2];
        let gs = scales_of(g, width, dims)?;
        let us = scales_of(u, width, dims)?;
        let os = scales_of(o, dims, width)?;
        pack_gate_up(
            &mut up[j * up_words..(j + 1) * up_words],
            g.codes,
            &gs,
            u.codes,
            &us,
            width,
            dims,
        );
        pack_one(
            &mut down[j * down_words..(j + 1) * down_words],
            o.codes,
            &os,
            dims,
            width,
        );
    }
    Ok(())
}

/// Every expert's gate / up and down words, split over `n` threads; a
/// thread that cannot start leaves its part here.
///
/// Upstream: `cuda_modelopt_threads.zig:161  pub fn pack`.
pub fn pack(
    views: &[View<'_>],
    up: &mut [u32],
    down: &mut [u32],
    width: usize,
    dims: usize,
    n: usize,
) -> Result<(), Error> {
    let count = views.len() / 3;
    if count == 0
        || views.len() != 3 * count
        || up.len() % count != 0
        || down.len() % count != 0
    {
        return Err(Error::UnexpectedTensor);
    }
    let t_n = n.clamp(1, MAX_THREADS).min(count);
    let per = count.div_ceil(t_n);
    let up_words = up.len() / count;
    let down_words = down.len() / count;
    std::thread::scope(|scope| {
        let mut results = Vec::with_capacity(t_n);
        let mut up_rest = up;
        let mut down_rest = down;
        for t in 0..t_n {
            let lo = (t * per).min(count);
            let hi = ((t + 1) * per).min(count);
            let (chunk_up, rest_up) = up_rest.split_at_mut((hi - lo) * up_words);
            up_rest = rest_up;
            let (chunk_down, rest_down) = down_rest.split_at_mut((hi - lo) * down_words);
            down_rest = rest_down;
            results.push(scope.spawn(move || {
                pack_range(
                    views,
                    chunk_up,
                    chunk_down,
                    width,
                    dims,
                    lo,
                    hi,
                    up_words,
                    down_words,
                )
            }));
        }
        for result in results {
            result.join().expect("pack thread")?;
        }
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream cuda_modelopt_threads.zig:276.
    #[test]
    fn flash_next_expert_loader_tf_flashnext_load_threads_takes_1_to_32_and_refuses_the_rest() {
        assert_eq!(DEFAULT_THREADS, parse_threads(None).unwrap());
        assert_eq!(1, parse_threads(Some("1")).unwrap());
        assert_eq!(MAX_THREADS, parse_threads(Some("32")).unwrap());
        for bad in ["0", "33", "-1", "8x", ""] {
            assert_eq!(parse_threads(Some(bad)), Err(Error::InvalidEnvironment));
        }
    }

    /// Upstream cuda_modelopt_threads_test.zig:12.
    #[test]
    fn flash_next_expert_loader_experts_packed_on_threads_give_the_one_expert_loop_s_words_for_1_to_32_threads()
    {
        let width = 64;
        let dims = 64;
        let count = 33;
        let codes_n = width * dims / 2;
        let scales_n = width * dims / 16;
        let mut state: u64 = 0x5eed;
        let mut next_byte = || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (state >> 33) as u8
        };
        let planes: Vec<u8> = (0..3 * count * (codes_n + scales_n))
            .map(|_| next_byte())
            .collect();
        let mut views = Vec::with_capacity(3 * count);
        for j in 0..3 * count {
            let at = j * (codes_n + scales_n);
            views.push(View::plain(
                &planes[at..at + codes_n],
                &planes[at + codes_n..at + codes_n + scales_n],
                1.0,
            ));
        }
        let up_words = packed_bytes(1, width, dims, 2) / 4;
        let down_words = packed_bytes(1, dims, width, 1) / 4;
        let mut want_up = vec![0u32; count * up_words];
        let mut want_down = vec![0u32; count * down_words];
        for i in 0..count {
            let g = views[3 * i];
            let u = views[3 * i + 1];
            let o = views[3 * i + 2];
            pack_gate_up(
                &mut want_up[i * up_words..(i + 1) * up_words],
                g.codes,
                g.scales,
                u.codes,
                u.scales,
                width,
                dims,
            );
            pack_one(
                &mut want_down[i * down_words..(i + 1) * down_words],
                o.codes,
                o.scales,
                dims,
                width,
            );
        }
        for n in [1usize, 2, 3, 4, 8, 32] {
            let mut up = vec![0xdead_beefu32; count * up_words];
            let mut down = vec![0xdead_beefu32; count * down_words];
            pack(&views, &mut up, &mut down, width, dims, n).unwrap();
            assert_eq!(want_up, up);
            assert_eq!(want_down, down);
        }
    }

    /// Upstream cuda_modelopt_threads_test.zig:49.
    #[test]
    fn flash_next_expert_loader_a_pack_without_whole_experts_or_with_uneven_buffers_is_refused() {
        let empty = View {
            codes: &[],
            scales: &[],
            fixed: &[],
            exceptions: &[],
            global: 1.0,
            global_bytes: &[],
        };
        let views = [empty; 6];
        let mut up = [0u32; 7];
        let mut down = [0u32; 4];
        assert_eq!(
            pack(&views[0..0], &mut up, &mut down, 64, 64, 2),
            Err(Error::UnexpectedTensor)
        );
        assert_eq!(
            pack(&views[0..2], &mut up, &mut down, 64, 64, 2),
            Err(Error::UnexpectedTensor)
        );
        assert_eq!(
            pack(&views[0..6], &mut up, &mut down, 64, 64, 2),
            Err(Error::UnexpectedTensor)
        );
    }

    /// Port-added: `packOne` places each nibble and scale byte where
    /// nvfp4/experts.py's `_pack` does (upstream cuda/experts.zig:543).
    #[test]
    fn a_packed_nvfp4_block_puts_each_nibble_and_scale_where_the_reference_pack_does() {
        let n = 64;
        let k = 64;
        let codes: Vec<u8> = (0..n * k / 2).map(|i| (i * 29 + 3) as u8).collect();
        let scales: Vec<u8> = (0..n * k / 16).map(|i| (i * 7 + 1) as u8).collect();
        let mut out = vec![0u32; n / COLS * (k / 32) * WORDS];
        pack_one(&mut out, &codes, &scales, n, k);
        let block_index = 3; // column block 1, k32 group 1 in a k=64 matrix
        let w = out[block_index * WORDS + (3 * 4 + 2) * 4 + 1];
        assert_eq!(
            u32::from(codes[43 * 32 + 59 / 2] >> 4),
            (w >> slot(1, 3)) & 0xF
        );
        let block = &out[block_index * WORDS..][..WORDS];
        let mut sc = [0u8; 64];
        for i in 0..16 {
            sc[i * 4..i * 4 + 4].copy_from_slice(&block[128 + i].to_le_bytes());
        }
        assert_eq!(scales[44 * 4 + 3], sc[((2 * 2 + 1) * 4 + 1) * 2]);
    }
}
