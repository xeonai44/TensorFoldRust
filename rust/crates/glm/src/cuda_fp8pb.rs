//! FP8_PB_WO (e4m3 codes, fp32 128 x 128 block scales) as a rank's lane
//! weight: read, cut and packed on the host.
//!
//! Port of `zig/src/families/glm/cuda_fp8pb.zig` (231 lines, including its
//! five inline walks at `:90`, `:122`, `:171`, `:207` and `:221`). Only the
//! pure host bytes are ported: the checkpoint read and format admission, the
//! share geometry checks, and the cut/repack into the lane's fragment-order
//! codes and fp32 scale tiles. The device upload half is not part of this
//! host tranche.
//!
//! Labelled adaptations:
//! - [`Fp8pb::scales`] is an owned `Vec<f32>` decoded little-endian from the
//!   checkpoint's `weight_scale` bytes (upstream allocates `[]f32` and frees
//!   it in `deinit`; Rust drops it here).
//! - [`pack_codes`] and [`padded`] are reused from [`crate::cuda_mxfp8`],
//!   which carries the same `cuda.fp8` fragment order; the origin-aware
//!   `pack_scales_at` helper is local (upstream `cuda/fp8.zig:38
//!   packScalesAt`, absent from the Rust `tensorfold-cuda` fp8 module).

use tensorfold_core::checkpoint::{Checkpoint, CheckpointError};
use tensorfold_core::modelopt::Recipe;

use crate::cuda_formats::{self, Declared, Format, Stored};
use crate::cuda_mxfp8::{pack_codes, padded};

/// Inputs a kernel stage reads, one column scale each (`cuda/fp8.zig:14 group`).
pub const GROUP: usize = 64;

/// The FP8_PB_WO sharing refusals (upstream's error names).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    MissingTensor,
    BadFp8pb,
    BadFp8Share,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::MissingTensor => "MissingTensor",
            Error::BadFp8pb => "BadFp8pb",
            Error::BadFp8Share => "BadFp8Share",
        })
    }
}

impl std::error::Error for Error {}

impl From<CheckpointError> for Error {
    fn from(_: CheckpointError) -> Error {
        Error::MissingTensor
    }
}

/// An FP8_PB_WO projection as stored: e4m3 codes `[n, k]` borrowed from the
/// checkpoint and its fp32 128 x 128 block scales, decoded out of the file.
///
/// Upstream: `cuda_fp8pb.zig:10  pub const Fp8pb`.
#[derive(Clone, Debug, PartialEq)]
pub struct Fp8pb<'a> {
    pub n: usize,
    pub k: usize,
    pub codes: &'a [u8],
    pub scales: Vec<f32>,
}

impl<'a> Fp8pb<'a> {
    /// `module`'s weight and weight_scale (`[Rb, 1, Cb, 1]` or `[Rb, Cb]`),
    /// checked as `formats.of` checks them.
    ///
    /// Upstream: `cuda_fp8pb.zig:19  Fp8pb.read`.
    ///
    /// # Errors
    /// [`Error::MissingTensor`] when a checkpoint lookup fails,
    /// [`Error::BadFp8pb`] when the stored tensors are not FP8_PB_WO.
    pub fn read(ck: &'a Checkpoint, module: &str) -> Result<Fp8pb<'a>, Error> {
        let w = ck.get(&format!("{module}.weight"))?;
        let s = ck.get(&format!("{module}.weight_scale"))?;
        let stored = Stored {
            weight: cuda_formats::meta_of(&w),
            scale: Some(cuda_formats::meta_of(&s)),
            csf: false,
            csf0: None,
        };
        match cuda_formats::of(Declared::Mixed(Some(Recipe::Fp8PbWo)), stored) {
            Ok(Format::Fp8Pb) => {}
            _ => return Err(Error::BadFp8pb),
        }
        let count: usize = s.shape.iter().product();
        let mut scales = Vec::with_capacity(count);
        for j in 0..count {
            let at = 4 * j;
            let Some(bytes) = s.data.get(at..at + 4) else {
                return Err(Error::BadFp8pb);
            };
            scales.push(f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]));
        }
        Ok(Fp8pb {
            n: w.dim(0),
            k: w.dim(1),
            codes: w.data,
            scales,
        })
    }
}

/// Rows `[lo, hi)` and inputs `[klo, khi)` of a stored projection: one part
/// of a rank's lane weight.
///
/// Upstream: `cuda_fp8pb.zig:33  pub const Share`.
#[derive(Clone, Copy, Debug)]
pub struct Share<'a, 'b> {
    pub p: &'a Fp8pb<'b>,
    pub lo: usize,
    pub hi: usize,
    pub klo: usize,
    pub khi: usize,
}

/// The rows and inputs of `parts` stacked, and the bytes and floats its
/// packed codes and scale tiles take.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Sizes {
    pub n: usize,
    pub k: usize,
    pub codes: usize,
    pub scales: usize,
}

/// The rows and inputs of `parts` stacked, and the bytes and floats its packed
/// codes and scale tiles take.
///
/// Upstream: `cuda_fp8pb.zig:36  pub fn sizes`.
///
/// # Errors
/// [`Error::BadFp8Share`] for an empty list, a cut off the lane's 64-input
/// groups or 64-row tiles, a share past its tensor, widths that disagree, or
/// geometry that overflows.
pub fn sizes(parts: &[Share<'_, '_>]) -> Result<Sizes, Error> {
    if parts.is_empty() {
        return Err(Error::BadFp8Share);
    }
    let k = parts[0].khi.saturating_sub(parts[0].klo);
    let mut n: usize = 0;
    for s in parts {
        let inside = s.lo < s.hi && s.hi <= s.p.n && s.klo < s.khi && s.khi <= s.p.k;
        // the lane's 64-input groups and 64-row tiles: a cut off them would
        // mix two groups' scales or rows
        if !inside
            || s.khi - s.klo != k
            || s.klo % GROUP != 0
            || k % GROUP != 0
            || (s.hi - s.lo) % 64 != 0
        {
            return Err(Error::BadFp8Share);
        }
        n = n.checked_add(s.hi - s.lo).ok_or(Error::BadFp8Share)?;
    }
    let npad = n.checked_add(127).ok_or(Error::BadFp8Share)? / 128 * 128;
    if n > i32::MAX as usize || k > i32::MAX as usize || npad > i32::MAX as usize {
        return Err(Error::BadFp8Share);
    }
    let codes = npad.checked_mul(k).ok_or(Error::BadFp8Share)?;
    Ok(Sizes {
        n,
        k,
        codes,
        scales: codes / GROUP,
    })
}

/// `packScales` of rows `[row0, row0+n)` and inputs `[k0, k0+k)` of a
/// `rows x cols` matrix, from the whole's 128 x 128 block scales.
///
/// Upstream: `cuda/fp8.zig:38  pub fn packScalesAt`.
#[allow(clippy::too_many_arguments)] // upstream's parameter list
fn pack_scales_at(
    out: &mut [f32],
    scale_inv: &[f32],
    rows: usize,
    cols: usize,
    row0: usize,
    k0: usize,
    n: usize,
    k: usize,
) {
    let npad = padded(n);
    let kg = k / GROUP;
    let kb = cols.div_ceil(128);
    debug_assert_eq!(out.len(), npad * kg);
    debug_assert_eq!(scale_inv.len(), rows.div_ceil(128) * kb);
    debug_assert!(row0 + n <= rows && k0 + k <= cols && k0 % GROUP == 0 && k % GROUP == 0);
    for t in 0..npad / 64 {
        for g in 0..kg {
            for c in 0..64 {
                let row = t * 64 + c;
                out[(t * kg + g) * 64 + c] = if row < n {
                    scale_inv[((row0 + row) / 128) * kb + (k0 + g * GROUP) / 128]
                } else {
                    1.0
                };
            }
        }
    }
}

/// `parts` packed one after another in 64-row tiles as the lane's one weight
/// (`cuda.fp8`'s order); padding 0 and 1.
///
/// Upstream: `cuda_fp8pb.zig:53  pub fn pack`.
///
/// # Errors
/// [`Error::BadFp8Share`] for geometry [`sizes`] refuses or buffers whose
/// lengths do not match it.
pub fn pack(parts: &[Share<'_, '_>], codes: &mut [u8], scales: &mut [f32]) -> Result<(), Error> {
    let z = sizes(parts)?;
    if codes.len() != z.codes || scales.len() != z.scales {
        return Err(Error::BadFp8Share);
    }
    codes.fill(0);
    scales.fill(1.0);
    let kg = z.k / GROUP;
    let mut t0: usize = 0; // tiles written
    for s in parts {
        let n = s.hi - s.lo;
        let npad = padded(n);
        let mut cut = vec![0u8; n * z.k];
        for r in 0..n {
            let from = (s.lo + r) * s.p.k + s.klo;
            cut[r * z.k..][..z.k].copy_from_slice(&s.p.codes[from..from + z.k]);
        }
        let mut pc = vec![0u8; npad * z.k];
        pack_codes(&mut pc, &cut, n, z.k);
        let mut ps = vec![0f32; npad * kg];
        pack_scales_at(&mut ps, &s.p.scales, s.p.n, s.p.k, s.lo, s.klo, n, z.k);
        let tiles = n / 64;
        codes[t0 * 64 * z.k..][..tiles * 64 * z.k].copy_from_slice(&pc[..tiles * 64 * z.k]);
        scales[t0 * kg * 64..][..tiles * kg * 64].copy_from_slice(&ps[..tiles * kg * 64]);
        t0 += tiles;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use tensorfold_core::shard_edit::{self, New};
    use tensorfold_safetensors::DType;

    static NEXT_DIR: AtomicUsize = AtomicUsize::new(0);

    struct TempDir(PathBuf);

    impl TempDir {
        fn new() -> TempDir {
            let id = NEXT_DIR.fetch_add(1, Ordering::SeqCst);
            let dir = std::env::temp_dir()
                .join(format!("tensorfold-glm-fp8pb-{}-{id}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).expect("temp dir");
            TempDir(dir)
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    /// A packed weight's scale for row `r`, input group `g` (`cuda.fp8`'s
    /// tiles `[npad/64][kg][64]`).
    fn tile_scale(tiles: &[f32], kg: usize, r: usize, g: usize) -> f32 {
        tiles[(r / 64 * kg + g) * 64 + r % 64]
    }

    fn fp8pb_of<'a>(codes: &'a [u8], scales: &[f32], n: usize, k: usize) -> Fp8pb<'a> {
        Fp8pb {
            n,
            k,
            codes,
            scales: scales.to_vec(),
        }
    }

    /// Mirrors `cuda_fp8pb.zig:90` test "an FP8_PB_WO projection reads its
    /// block scales as stored, in either shape".
    #[test]
    fn an_fp8_pb_wo_projection_reads_its_block_scales_as_stored_in_either_shape() {
        let mut codes = [0u8; 192 * 256];
        for (j, c) in codes.iter_mut().enumerate() {
            *c = (j * 13 + 5) as u8;
        }
        let inv = [1.5f32, 2.5, 3.5, 4.5];
        let mut inv_bytes = [0u8; 16];
        for (i, v) in inv.iter().enumerate() {
            inv_bytes[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
        let shape_w = [192usize, 256];
        let shape_4 = [2usize, 1, 2, 1];
        let shape_2 = [2usize, 2];
        let bad_shape = [1usize, 2];
        let tensors = [
            New {
                name: "a.weight",
                dtype: DType::F8E4M3,
                shape: &shape_w,
                bytes: &codes,
            },
            New {
                name: "a.weight_scale",
                dtype: DType::F32,
                shape: &shape_4,
                bytes: &inv_bytes,
            },
            New {
                name: "b.weight",
                dtype: DType::F8E4M3,
                shape: &shape_w,
                bytes: &codes,
            },
            New {
                name: "b.weight_scale",
                dtype: DType::F32,
                shape: &shape_2,
                bytes: &inv_bytes,
            },
            New {
                name: "c.weight",
                dtype: DType::F8E4M3,
                shape: &shape_w,
                bytes: &codes,
            },
            New {
                name: "c.weight_scale",
                dtype: DType::F32,
                shape: &bad_shape,
                bytes: &inv_bytes[..8],
            },
        ];
        let tmp = TempDir::new();
        shard_edit::create(&tmp.0.join("model.safetensors"), &[], &tensors).expect("shard");
        let ck = Checkpoint::open(&tmp.0).expect("checkpoint");
        for m in ["a", "b"] {
            let p = Fp8pb::read(&ck, m).unwrap();
            assert_eq!(192, p.n);
            assert_eq!(256, p.k);
            assert_eq!(&codes[..], p.codes);
            assert_eq!(&inv[..], &p.scales[..]);
        }
        assert_eq!(Err(Error::BadFp8pb), Fp8pb::read(&ck, "c").map(|_| ()));
    }

    /// Mirrors `cuda_fp8pb.zig:122` test "a rank's FP8_PB_WO share packs as
    /// cuda.fp8 packs the rows and inputs it holds, a cut inside a block too".
    #[test]
    fn a_ranks_fp8_pb_wo_share_packs_as_cuda_fp8_packs_the_rows_and_inputs_it_holds_a_cut_inside_a_block_too()
     {
        let n = 192;
        let k = 256;
        let mut codes = vec![0u8; n * k];
        for (j, c) in codes.iter_mut().enumerate() {
            *c = (j * 29 + 3) as u8;
        }
        let inv = [1.5f32, 2.5, 3.5, 4.5];
        let p = fp8pb_of(&codes, &inv, n, k);
        // rows [64, 192): a q_b or gate/up share starting inside the first
        // 128-row block
        {
            let parts = [Share {
                p: &p,
                lo: 64,
                hi: 192,
                klo: 0,
                khi: k,
            }];
            let z = sizes(&parts).unwrap();
            let mut got_c = vec![0u8; z.codes];
            let mut got_s = vec![0f32; z.scales];
            pack(&parts, &mut got_c, &mut got_s).unwrap();
            let mut want_c = vec![0u8; padded(128) * k];
            pack_codes(&mut want_c, &codes[64 * k..], 128, k);
            assert_eq!(want_c, got_c);
            for r in 0..128 {
                for g in 0..k / 64 {
                    assert_eq!(
                        inv[((64 + r) / 128) * 2 + g * 64 / 128],
                        tile_scale(&got_s, k / 64, r, g)
                    );
                }
            }
        }
        // inputs [128, 256) of every row: an o_proj or down share, its 192
        // rows padded to 256
        {
            let share = [Share {
                p: &p,
                lo: 0,
                hi: n,
                klo: 128,
                khi: k,
            }];
            let z = sizes(&share).unwrap();
            assert_eq!(256 * 128, z.codes);
            let mut got_c = vec![0u8; z.codes];
            let mut got_s = vec![0f32; z.scales];
            pack(&share, &mut got_c, &mut got_s).unwrap();
            let mut cut = vec![0u8; n * 128];
            for r in 0..n {
                cut[r * 128..][..128].copy_from_slice(&codes[r * k + 128..][..128]);
            }
            let mut want_c = vec![0u8; 256 * 128];
            pack_codes(&mut want_c, &cut, n, 128);
            assert_eq!(want_c, got_c);
            for r in 0..256 {
                for g in 0..2 {
                    let want = if r < n { inv[(r / 128) * 2 + 1] } else { 1.0 };
                    assert_eq!(want, tile_scale(&got_s, 2, r, g));
                }
            }
        }
    }

    /// Mirrors `cuda_fp8pb.zig:171` test "stacked shares follow each other in
    /// 64-row tiles, the stack's padding rows zero with scale one".
    #[test]
    fn stacked_shares_follow_each_other_in_64_row_tiles_the_stacks_padding_rows_zero_with_scale_one()
     {
        let k = 128;
        let mut a_codes = vec![0u8; 192 * k];
        for (j, c) in a_codes.iter_mut().enumerate() {
            *c = (j * 7 + 1) as u8;
        }
        let mut b_codes = vec![0u8; 128 * k];
        for (j, c) in b_codes.iter_mut().enumerate() {
            *c = (j * 11 + 2) as u8;
        }
        let a_inv = [2f32, 3.0];
        let b_inv = [5f32];
        let a = fp8pb_of(&a_codes, &a_inv, 192, k);
        let b = fp8pb_of(&b_codes, &b_inv, 128, k);
        // [gate | up]-like: 64 rows of a from inside its second block, then
        // 128 rows of b: 192 rows padded to 256
        let parts = [
            Share {
                p: &a,
                lo: 128,
                hi: 192,
                klo: 0,
                khi: k,
            },
            Share {
                p: &b,
                lo: 0,
                hi: 128,
                klo: 0,
                khi: k,
            },
        ];
        let z = sizes(&parts).unwrap();
        assert_eq!(192, z.n);
        let mut got_c = vec![0u8; z.codes];
        let mut got_s = vec![0f32; z.scales];
        pack(&parts, &mut got_c, &mut got_s).unwrap();
        let mut both = vec![0u8; 192 * k];
        both[..64 * k].copy_from_slice(&a_codes[128 * k..][..64 * k]);
        both[64 * k..].copy_from_slice(&b_codes);
        let mut want_c = vec![0u8; 256 * k];
        pack_codes(&mut want_c, &both, 192, k);
        assert_eq!(want_c, got_c);
        for r in 0..256 {
            for g in 0..2 {
                let want = if r < 64 {
                    3.0
                } else if r < 192 {
                    5.0
                } else {
                    1.0
                };
                assert_eq!(want, tile_scale(&got_s, 2, r, g));
            }
        }
    }

    /// Mirrors `cuda_fp8pb.zig:207` test "a share off the lane's 64-input
    /// groups or 64-row tiles, or past its tensor, is refused".
    #[test]
    fn a_share_off_the_lanes_64_input_groups_or_64_row_tiles_or_past_its_tensor_is_refused() {
        let codes = [0u8; 128 * 128];
        let inv = [1f32];
        let p = fp8pb_of(&codes, &inv, 128, 128);
        let bad = |lo, hi, klo, khi| {
            sizes(&[Share {
                p: &p,
                lo,
                hi,
                klo,
                khi,
            }])
        };
        assert_eq!(Err(Error::BadFp8Share), bad(0, 128, 32, 128));
        assert_eq!(Err(Error::BadFp8Share), bad(0, 100, 0, 128));
        assert_eq!(Err(Error::BadFp8Share), bad(64, 192, 0, 128));
        let two = [
            Share {
                p: &p,
                lo: 0,
                hi: 64,
                klo: 0,
                khi: 128,
            },
            Share {
                p: &p,
                lo: 0,
                hi: 64,
                klo: 0,
                khi: 64,
            },
        ];
        assert_eq!(Err(Error::BadFp8Share), sizes(&two));
        assert_eq!(Err(Error::BadFp8Share), sizes(&[]));
        let mut small = [0u8; 8];
        let mut tiles = [0f32; 2];
        let one = [Share {
            p: &p,
            lo: 0,
            hi: 64,
            klo: 0,
            khi: 128,
        }];
        assert_eq!(Err(Error::BadFp8Share), pack(&one, &mut small, &mut tiles));
    }

    /// Mirrors `cuda_fp8pb.zig:221` test "block FP8 shares reject overflowing
    /// stacked or padded geometry before packing".
    #[test]
    fn block_fp8_shares_reject_overflowing_stacked_or_padded_geometry_before_packing() {
        let max = usize::MAX;
        let p = fp8pb_of(&[], &[], max, 64);
        let reversed = [Share {
            p: &p,
            lo: 128,
            hi: 64,
            klo: 0,
            khi: 64,
        }];
        assert_eq!(Err(Error::BadFp8Share), sizes(&reversed));
        let many = max / 2 / 64 * 64;
        let part = Share {
            p: &p,
            lo: 0,
            hi: many,
            klo: 0,
            khi: 64,
        };
        let three = [part, part, part];
        assert_eq!(Err(Error::BadFp8Share), sizes(&three));
        let huge = [Share {
            p: &p,
            lo: 0,
            hi: max / 64 * 64,
            klo: 0,
            khi: 64,
        }];
        assert_eq!(Err(Error::BadFp8Share), sizes(&huge));
        let padded_hi = [Share {
            p: &p,
            lo: 0,
            hi: max / 128 * 128,
            klo: 0,
            khi: 64,
        }];
        assert_eq!(Err(Error::BadFp8Share), sizes(&padded_hi));
    }
}
