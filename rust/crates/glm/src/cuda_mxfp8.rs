//! MXFP8 (e4m3 codes, a UE8M0 power of two per 32 inputs) as a rank's lane
//! weight: read, cut and packed on the host.
//!
//! Port of `zig/src/families/glm/cuda_mxfp8.zig` (325 lines). The device
//! upload half (`wideRows`/`appendWide`) waits for the loader trait; the
//! stored projection, sharing, packing and widening checks are pure.

use tensorfold_core::checkpoint::{Checkpoint, CheckpointError};
use tensorfold_core::quant::fp8;
use tensorfold_safetensors::Tensor;

use crate::cuda_formats::{self, Declared, Format, Stored};

/// The MXFP8 sharing refusals (upstream's error names).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    MissingTensor,
    BadMxfp8,
    BadMxfp8Share,
    NotExact,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::MissingTensor => "MissingTensor",
            Error::BadMxfp8 => "BadMxfp8",
            Error::BadMxfp8Share => "BadMxfp8Share",
            Error::NotExact => "NotExact",
        })
    }
}

impl std::error::Error for Error {}

impl From<CheckpointError> for Error {
    fn from(_: CheckpointError) -> Error {
        Error::MissingTensor
    }
}

fn meta_of<'a>(t: &Tensor<'a>) -> tensorfold_core::nvfp4::Meta<'a> {
    tensorfold_core::nvfp4::Meta {
        dtype: t.dtype,
        shape: t.shape,
    }
}

/// An MXFP8 projection as stored: e4m3 codes [n, k] and its UE8M0 scale bytes
/// [n, k/32], the file's own bytes.
///
/// Upstream: `cuda_mxfp8.zig:8  pub const Mxfp8`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Mxfp8<'a> {
    pub n: usize,
    pub k: usize,
    pub codes: &'a [u8],
    pub scales: &'a [u8],
}

impl<'a> Mxfp8<'a> {
    /// `module`'s weight and weight_scale, checked as formats.of checks them.
    ///
    /// Upstream: `cuda_mxfp8.zig:15  pub fn read`.
    pub fn read(ck: &'a Checkpoint, module: &str) -> Result<Mxfp8<'a>, Error> {
        let w = ck.get(&format!("{module}.weight"))?;
        let s = ck.get(&format!("{module}.weight_scale"))?;
        let stored = Stored {
            weight: meta_of(&w),
            scale: Some(meta_of(&s)),
            csf: false,
            csf0: None,
        };
        match cuda_formats::of(Declared::Mixed(Some(tensorfold_core::modelopt::Recipe::Mxfp8)), stored) {
            Ok(Format::Mxfp8) => {}
            _ => return Err(Error::BadMxfp8),
        }
        Ok(Mxfp8 {
            n: w.dim(0),
            k: w.dim(1),
            codes: w.data,
            scales: s.data,
        })
    }
}

/// Rows [lo, hi) and inputs [klo, khi) of a stored projection: one part of a
/// rank's lane weight.
///
/// Upstream: `cuda_mxfp8.zig:27  pub const Share`.
#[derive(Clone, Copy, Debug)]
pub struct Share<'a, 'b> {
    pub p: &'a Mxfp8<'b>,
    pub lo: usize,
    pub hi: usize,
    pub klo: usize,
    pub khi: usize,
}

/// A rank's stacked parts: rows and inputs, and the bytes its packed codes
/// and scale tiles take.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Sizes {
    pub n: usize,
    pub k: usize,
    pub codes: usize,
    pub scales: usize,
}

/// The rows and inputs of `parts` stacked, and the bytes its packed codes and
/// scale tiles take.
///
/// Upstream: `cuda_mxfp8.zig:32  pub fn sizes`.
pub fn sizes(parts: &[Share<'_, '_>]) -> Result<Sizes, Error> {
    if parts.is_empty() {
        return Err(Error::BadMxfp8Share);
    }
    let k = parts[0].khi.saturating_sub(parts[0].klo);
    let mut n: usize = 0;
    for (idx, s) in parts.iter().enumerate() {
        let j = idx + 1;
        let inside = s.lo < s.hi
            && s.hi <= s.p.n
            && s.klo < s.khi
            && s.khi <= s.p.k;
        // a cut splits no scale byte's 32 inputs, 64-input stage or 64-row
        // tile; the last part may end inside its tile
        if !inside {
            return Err(Error::BadMxfp8Share);
        }
        let tiled = (s.hi - s.lo) % 64 == 0 || j == parts.len();
        if s.khi - s.klo != k || s.klo % GROUP != 0 || k % 64 != 0 || !tiled {
            return Err(Error::BadMxfp8Share);
        }
        n = n
            .checked_add(s.hi - s.lo)
            .ok_or(Error::BadMxfp8Share)?;
    }
    let npad = n
        .checked_add(127)
        .ok_or(Error::BadMxfp8Share)?
        / 128
        * 128;
    if n > i32::MAX as usize || k > i32::MAX as usize || npad > i32::MAX as usize {
        return Err(Error::BadMxfp8Share);
    }
    let codes = npad.checked_mul(k).ok_or(Error::BadMxfp8Share)?;
    Ok(Sizes {
        n,
        k,
        codes,
        scales: codes / 32,
    })
}

/// Inputs a scale byte covers (`cuda/mxfp8.zig:6 group`).
pub const GROUP: usize = 32;
/// Rows the kernel's tiles pad to (`cuda/fp8.zig:43 padded`).
pub fn padded(n: usize) -> usize {
    n.div_ceil(128) * 128
}

fn kin(lane: usize, byte: usize) -> usize {
    let p = 16 * (byte / 4) + 4 * (lane % 4) + byte % 4;
    16 * (p / 16) + 2 * ((p % 16) / 4) + p % 2 + 8 * ((p % 4) / 2)
}

/// e4m3 codes [n, k] in the kernel's order `[npad/64][k/64][8][32][2][8]`,
/// rows past n zero (the pure `cuda.fp8.packCodes` copy this crate needs
/// without a CUDA dependency).
pub fn pack_codes(out: &mut [u8], codes: &[u8], n: usize, k: usize) {
    let npad = padded(n);
    debug_assert!(out.len() == npad * k && codes.len() == n * k && k % 64 == 0);
    let mut i = 0;
    for t in 0..npad / 64 {
        for g in 0..k / 64 {
            for a in 0..8 {
                for lane in 0..32 {
                    for h in 0..2 {
                        for b in 0..8 {
                            let row = t * 64 + a * 8 + lane / 4;
                            let col = g * 64 + h * 32 + kin(lane, b);
                            out[i] = if row < n { codes[row * k + col] } else { 0 };
                            i += 1;
                        }
                    }
                }
            }
        }
    }
}

/// Row-major [n, k/32] bytes to [npad/64][k/64][64][2]; padded rows have
/// scale 1 (upstream `cuda/mxfp8.zig:12 packScales`).
pub fn pack_scales(out: &mut [u8], scales: &[u8], n: usize, k: usize) {
    let npad = padded(n);
    let kg = k / 64;
    debug_assert!(
        k % GROUP == 0 && k % 64 == 0 && out.len() == npad * (k / 32) && scales.len() == n * (k / 32)
    );
    for t in 0..npad / 64 {
        for g in 0..kg {
            for r in 0..64 {
                for h in 0..2 {
                    let row = t * 64 + r;
                    out[((t * kg + g) * 64 + r) * 2 + h] = if row < n {
                        scales[row * (k / 32) + g * 2 + h]
                    } else {
                        127
                    };
                }
            }
        }
    }
}

/// `parts` packed one after another in 64-row tiles as the lane's one weight
/// (`cuda.mxfp8`'s order); padding 0 and 127.
///
/// Upstream: `cuda_mxfp8.zig:45  pub fn pack`.
pub fn pack(
    parts: &[Share<'_, '_>],
    codes: &mut [u8],
    scales: &mut [u8],
) -> Result<(), Error> {
    let z = sizes(parts)?;
    if codes.len() != z.codes || scales.len() != z.scales {
        return Err(Error::BadMxfp8Share);
    }
    codes.fill(0);
    scales.fill(127);
    let sg = z.k / 32; // a row's scale bytes
    let mut t0: usize = 0; // tiles written
    for s in parts {
        let n = s.hi - s.lo;
        let npad = padded(n);
        let row_sg = s.p.k / 32;
        let mut cut = vec![0u8; n * z.k];
        let mut sc = vec![0u8; n * sg];
        for r in 0..n {
            let from = (s.lo + r) * s.p.k + s.klo;
            cut[r * z.k..][..z.k].copy_from_slice(&s.p.codes[from..from + z.k]);
            let sfrom = (s.lo + r) * row_sg + s.klo / 32;
            sc[r * sg..][..sg].copy_from_slice(&s.p.scales[sfrom..sfrom + sg]);
        }
        let mut pc = vec![0u8; npad * z.k];
        pack_codes(&mut pc, &cut, n, z.k);
        let mut ps = vec![0u8; npad * sg];
        pack_scales(&mut ps, &sc, n, z.k);
        let tiles = n.div_ceil(64); // the last part's partial tile with its padding rows
        codes[t0 * 64 * z.k..][..tiles * 64 * z.k]
            .copy_from_slice(&pc[..tiles * 64 * z.k]);
        scales[t0 * 64 * sg..][..tiles * 64 * sg]
            .copy_from_slice(&ps[..tiles * 64 * sg]);
        t0 += tiles;
    }
    Ok(())
}

/// The checked extent of rows widened to bf16, before allocation or indexing.
fn wide_count(p: &Mxfp8<'_>, lo: usize, hi: usize) -> Result<usize, Error> {
    if lo > hi || hi > p.n || p.k == 0 || p.k % 32 != 0 {
        return Err(Error::BadMxfp8Share);
    }
    let count = (hi - lo)
        .checked_mul(p.k)
        .ok_or(Error::BadMxfp8Share)?;
    let _ = count.checked_mul(2).ok_or(Error::BadMxfp8Share)?;
    Ok(count)
}

/// Rows [lo, hi) of `p` as bf16, each value e4m3 times its power of two;
/// error.NotExact when one is not a bf16.
///
/// Upstream: `cuda_mxfp8.zig:89  pub fn bf16Rows`.
pub fn bf16_rows(
    p: &Mxfp8<'_>,
    lo: usize,
    hi: usize,
    out: &mut [u16],
) -> Result<(), Error> {
    if out.len() != wide_count(p, lo, hi)? {
        return Err(Error::BadMxfp8Share);
    }
    let sg = p.k / 32;
    for r in lo..hi {
        for c in 0..p.k {
            let e = p.scales[r * sg + c / 32];
            if e == 0xff {
                return Err(Error::NotExact); // UE8M0's NaN
            }
            let v = fp8::e4m3(p.codes[r * p.k + c])
                * (2.0f64).powi(i32::from(e) - 127);
            let b = (v as f32).to_bits();
            if f64::from(f32::from_bits(b & 0xffff_0000)) != v {
                return Err(Error::NotExact);
            }
            out[(r - lo) * p.k + c] = (b >> 16) as u16;
        }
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
            let dir = std::env::temp_dir().join(format!(
                "tensorfold-glm-mxfp8-{}-{id}",
                std::process::id()
            ));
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

    /// e4m3 codes without NaN (0x7f, 0xff), from `seed`.
    fn codes_of(out: &mut [u8], seed: u8) {
        for (j, c) in out.iter_mut().enumerate() {
            let v = ((j * 29 + usize::from(seed)) & 0xff) as u8;
            *c = if v & 0x7f == 0x7f { v ^ 1 } else { v };
        }
    }

    /// Upstream: `cuda_mxfp8.zig:145`.
    #[test]
    fn an_mxfp8_projection_reads_its_codes_and_scale_bytes_as_stored_and_a_wrong_scale_shape_is_refused() {
        let mut codes = [0u8; 128 * 64];
        codes_of(&mut codes, 3);
        let mut sc = [0u8; 128 * 2];
        for (j, s) in sc.iter_mut().enumerate() {
            *s = (120 + j % 8) as u8;
        }
        let shape_w = [128usize, 64];
        let shape_s = [128usize, 2];
        let shape_bad = [128usize, 1];
        let tensors = [
            New {
                name: "a.weight",
                dtype: DType::F8E4M3,
                shape: &shape_w,
                bytes: &codes,
            },
            New {
                name: "a.weight_scale",
                dtype: DType::U8,
                shape: &shape_s,
                bytes: &sc,
            },
            New {
                name: "b.weight",
                dtype: DType::F8E4M3,
                shape: &shape_w,
                bytes: &codes,
            },
            New {
                name: "b.weight_scale",
                dtype: DType::U8,
                shape: &shape_bad,
                bytes: &sc[..128],
            },
        ];
        let tmp = TempDir::new();
        shard_edit::create(&tmp.0.join("model.safetensors"), &[], &tensors).expect("shard");
        let ck = Checkpoint::open(&tmp.0).expect("checkpoint");
        let p = Mxfp8::read(&ck, "a").unwrap();
        assert_eq!(128, p.n);
        assert_eq!(64, p.k);
        assert_eq!(&codes, p.codes);
        assert_eq!(&sc, p.scales);
        assert_eq!(Err(Error::BadMxfp8), Mxfp8::read(&ck, "b").map(|_| ()));
    }

    /// Upstream: `cuda_mxfp8.zig:177`.
    #[test]
    fn a_ranks_mxfp8_share_packs_as_cuda_mxfp8_packs_the_rows_and_inputs_it_holds_inputs_from_inside_a_64_input_stage()
    {
        let n = 192;
        let k = 256;
        let mut codes = vec![0u8; n * k];
        codes_of(&mut codes, 5);
        let mut sc = vec![0u8; n * k / 32];
        for (j, s) in sc.iter_mut().enumerate() {
            *s = (110 + j % 17) as u8;
        }
        let p = Mxfp8 {
            n,
            k,
            codes: &codes,
            scales: &sc,
        };
        // rows [64, 192) and inputs [32, 160): an o_proj or down share whose
        // origin is a scale byte, not a 64-input stage
        let share = [Share {
            p: &p,
            lo: 64,
            hi: 192,
            klo: 32,
            khi: 160,
        }];
        let z = sizes(&share).unwrap();
        let mut got_c = vec![0u8; z.codes];
        let mut got_s = vec![0u8; z.scales];
        pack(&share, &mut got_c, &mut got_s).unwrap();
        let mut cut = vec![0u8; 128 * 128];
        let mut cut_s = vec![0u8; 128 * 4];
        for r in 0..128 {
            cut[r * 128..][..128].copy_from_slice(&codes[(64 + r) * k + 32..][..128]);
            cut_s[r * 4..][..4].copy_from_slice(&sc[(64 + r) * 8 + 1..][..4]);
        }
        let mut want_c = vec![0u8; padded(128) * 128];
        pack_codes(&mut want_c, &cut, 128, 128);
        let mut want_s = vec![0u8; padded(128) * 4];
        pack_scales(&mut want_s, &cut_s, 128, 128);
        assert_eq!(want_c, got_c);
        assert_eq!(want_s, got_s);
    }

    /// Upstream: `cuda_mxfp8.zig:211`.
    #[test]
    fn stacked_mxfp8_parts_follow_each_other_in_64_row_tiles_the_stacks_padding_rows_zero_with_scale_127() {
        let k = 64;
        let mut a_codes = vec![0u8; 128 * k];
        codes_of(&mut a_codes, 7);
        let mut b_codes = vec![0u8; 64 * k];
        codes_of(&mut b_codes, 9);
        let mut a_sc = vec![121u8; 128 * 2];
        let b_sc = vec![124u8; 64 * 2];
        a_sc[2 * 100] = 119;
        let a = Mxfp8 {
            n: 128,
            k,
            codes: &a_codes,
            scales: &a_sc,
        };
        let b = Mxfp8 {
            n: 64,
            k,
            codes: &b_codes,
            scales: &b_sc,
        };
        // [q | k]-like: rows [64, 128) of a, then all of b: 128 rows, no
        // padding; then a third part pads to 256
        let parts = [
            Share {
                p: &a,
                lo: 64,
                hi: 128,
                klo: 0,
                khi: k,
            },
            Share {
                p: &b,
                lo: 0,
                hi: 64,
                klo: 0,
                khi: k,
            },
            Share {
                p: &a,
                lo: 0,
                hi: 64,
                klo: 0,
                khi: k,
            },
        ];
        let z = sizes(&parts).unwrap();
        assert_eq!(192, z.n);
        let mut got_c = vec![0u8; z.codes];
        let mut got_s = vec![0u8; z.scales];
        pack(&parts, &mut got_c, &mut got_s).unwrap();
        let mut all = vec![0u8; 192 * k];
        all[0..64 * k].copy_from_slice(&a_codes[64 * k..][..64 * k]);
        all[64 * k..][..64 * k].copy_from_slice(&b_codes);
        all[128 * k..][..64 * k].copy_from_slice(&a_codes[..64 * k]);
        let mut all_s = vec![0u8; 192 * 2];
        all_s[0..128].copy_from_slice(&a_sc[128..256]);
        all_s[128..256].copy_from_slice(&b_sc);
        all_s[256..384].copy_from_slice(&a_sc[0..128]);
        let mut want_c = vec![0u8; 256 * k];
        pack_codes(&mut want_c, &all, 192, k);
        let mut want_s = vec![0u8; 256 * 2];
        pack_scales(&mut want_s, &all_s, 192, k);
        assert_eq!(want_c, got_c);
        assert_eq!(want_s, got_s);
    }

    /// Upstream: `cuda_mxfp8.zig:249`.
    #[test]
    fn a_last_mxfp8_part_may_end_inside_its_64_row_tile_64_32_rows_pack_as_the_96_rows_packed_whole() {
        let k = 128;
        let mut a_codes = vec![0u8; 64 * k];
        codes_of(&mut a_codes, 11);
        let mut b_codes = vec![0u8; 32 * k];
        codes_of(&mut b_codes, 13);
        let mut a_sc = vec![0u8; 64 * 4];
        for (j, s) in a_sc.iter_mut().enumerate() {
            *s = (118 + j % 9) as u8;
        }
        let mut b_sc = vec![0u8; 32 * 4];
        for (j, s) in b_sc.iter_mut().enumerate() {
            *s = (121 + j % 5) as u8;
        }
        let a = Mxfp8 {
            n: 64,
            k,
            codes: &a_codes,
            scales: &a_sc,
        };
        let b = Mxfp8 {
            n: 32,
            k,
            codes: &b_codes,
            scales: &b_sc,
        };
        let parts = [
            Share {
                p: &a,
                lo: 0,
                hi: 64,
                klo: 0,
                khi: k,
            },
            Share {
                p: &b,
                lo: 0,
                hi: 32,
                klo: 0,
                khi: k,
            },
        ];
        let z = sizes(&parts).unwrap();
        assert_eq!(96, z.n);
        let mut got_c = vec![0u8; z.codes];
        let mut got_s = vec![0u8; z.scales];
        pack(&parts, &mut got_c, &mut got_s).unwrap();
        let mut all_c = vec![0u8; 96 * k];
        all_c[0..64 * k].copy_from_slice(&a_codes);
        all_c[64 * k..].copy_from_slice(&b_codes);
        let mut all_s = vec![0u8; 96 * 4];
        all_s[0..64 * 4].copy_from_slice(&a_sc);
        all_s[64 * 4..].copy_from_slice(&b_sc);
        let mut want_c = vec![0u8; z.codes];
        pack_codes(&mut want_c, &all_c, 96, k);
        let mut want_s = vec![0u8; z.scales];
        pack_scales(&mut want_s, &all_s, 96, k);
        assert_eq!(want_c, got_c);
        assert_eq!(want_s, got_s);
    }

    /// Upstream: `cuda_mxfp8.zig:292`.
    #[test]
    fn an_mxfp8_share_off_a_scale_byte_a_64_input_stage_or_a_64_row_tile_or_past_its_tensor_is_refused() {
        let codes = [0u8; 128 * 128];
        let sc = [127u8; 128 * 4];
        let p = Mxfp8 {
            n: 128,
            k: 128,
            codes: &codes,
            scales: &sc,
        };
        let bad = |lo, hi, klo, khi| {
            sizes(&[Share {
                p: &p,
                lo,
                hi,
                klo,
                khi,
            }])
        };
        assert_eq!(Err(Error::BadMxfp8Share), bad(0, 128, 16, 80));
        assert_eq!(Err(Error::BadMxfp8Share), bad(0, 128, 32, 128));
        let two = [
            Share {
                p: &p,
                lo: 0,
                hi: 100,
                klo: 0,
                khi: 128,
            },
            Share {
                p: &p,
                lo: 0,
                hi: 64,
                klo: 0,
                khi: 128,
            },
        ];
        assert_eq!(Err(Error::BadMxfp8Share), sizes(&two));
        assert_eq!(Err(Error::BadMxfp8Share), bad(64, 192, 0, 128));
        assert_eq!(Err(Error::BadMxfp8Share), sizes(&[]));
        let mut small = [0u8; 8];
        let mut tiles = [0u8; 2];
        let one = [Share {
            p: &p,
            lo: 0,
            hi: 64,
            klo: 0,
            khi: 128,
        }];
        assert_eq!(
            Err(Error::BadMxfp8Share),
            pack(&one, &mut small, &mut tiles)
        );
    }

    /// Upstream: `cuda_mxfp8.zig:311`.
    #[test]
    fn mxfp8_rows_widen_to_bf16_exactly_and_a_value_bf16_cannot_hold_is_refused() {
        let mut codes = [0x30u8; 32];
        codes[0] = 0x38;
        codes[1] = 0xb8;
        codes[2] = 0x3f;
        codes[3] = 0x01;
        codes[4] = 0x00;
        codes[5] = 0x7e;
        let mut sc = [127u8];
        let mut out = [0u16; 32];
        {
            let p = Mxfp8 {
                n: 1,
                k: 32,
                codes: &codes,
                scales: &sc,
            };
            bf16_rows(&p, 0, 1, &mut out).unwrap();
        }
        assert_eq!(0x3f80, out[0]); // 1.0
        assert_eq!(0xbf80, out[1]); // -1.0
        assert_eq!(0x3ff0, out[2]); // 1.875
        assert_eq!(0x3b00, out[3]); // 2^-9, e4m3's least subnormal
        assert_eq!(0, out[4]);
        for (bits, want) in [(0u8, 0u16), (0xff, 0)] {
            sc[0] = bits;
            let p = Mxfp8 {
                n: 1,
                k: 32,
                codes: &codes,
                scales: &sc,
            };
            assert_eq!(Err(Error::NotExact), bf16_rows(&p, 0, 1, &mut out));
            let _ = want;
        }
    }

    /// Upstream: `cuda_mxfp8.zig:341`.
    #[test]
    fn mxfp8_shares_reject_reversed_bounds_and_overflowing_stacked_or_padded_geometry_before_packing() {
        let max = usize::MAX;
        let p = Mxfp8 {
            n: max,
            k: 64,
            codes: &[],
            scales: &[],
        };
        let reversed = [Share {
            p: &p,
            lo: 128,
            hi: 64,
            klo: 0,
            khi: 64,
        }];
        assert_eq!(Err(Error::BadMxfp8Share), sizes(&reversed));
        let huge = [Share {
            p: &p,
            lo: 0,
            hi: max,
            klo: 0,
            khi: 64,
        }];
        assert_eq!(Err(Error::BadMxfp8Share), sizes(&huge));
        let many = max / 2 / 64 * 64;
        let part = Share {
            p: &p,
            lo: 0,
            hi: many,
            klo: 0,
            khi: 64,
        };
        let three = [part, part, part];
        assert_eq!(Err(Error::BadMxfp8Share), sizes(&three));
        let padded = [Share {
            p: &p,
            lo: 0,
            hi: max / 128 * 128,
            klo: 0,
            khi: 64,
        }];
        assert_eq!(Err(Error::BadMxfp8Share), sizes(&padded));
    }

    /// Upstream: `cuda_mxfp8.zig:357`.
    #[test]
    fn mxfp8_widening_validates_row_bounds_and_byte_extents_before_allocation() {
        let p = Mxfp8 {
            n: usize::MAX,
            k: 64,
            codes: &[],
            scales: &[],
        };
        assert_eq!(Err(Error::BadMxfp8Share), wide_count(&p, 2, 1));
        assert_eq!(
            Err(Error::BadMxfp8Share),
            wide_count(&p, 0, usize::MAX / 64)
        );
        let mut none: [u16; 0] = [];
        assert_eq!(
            Err(Error::BadMxfp8Share),
            bf16_rows(&p, 2, 1, &mut none)
        );
    }

    /// Port-added: mirrors `zig/src/cuda/mxfp8.zig:23`'s scale-byte packing walk.
    #[test]
    fn pack_scales_places_every_scale_byte_in_its_independent_32_input_group_including_padded_rows() {
        let n = 130;
        let k = 256;
        let mut scales = vec![0u8; n * (k / 32)];
        for (i, v) in scales.iter_mut().enumerate() {
            *v = (i * 13 + 7) as u8;
        }
        let mut out = vec![0u8; padded(n) * (k / 32)];
        pack_scales(&mut out, &scales, n, k);
        for row in 0..padded(n) {
            for g in 0..k / 32 {
                let at = (((row / 64) * (k / 64) + g / 2) * 64 + row % 64) * 2 + g % 2;
                let want = if row < n {
                    scales[row * (k / 32) + g]
                } else {
                    127
                };
                assert_eq!(want, out[at]);
            }
        }
    }
}
