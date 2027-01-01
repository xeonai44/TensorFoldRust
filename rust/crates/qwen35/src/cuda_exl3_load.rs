//! Host-side loading metadata for Qwen3.5 EXL3 checkpoints: the grouped
//! expert scratch sizing, the arena measure layout, and the pure tensor
//! conversions the CUDA loader performs before upload.
//!
//! Host subset of `zig/src/families/qwen3_5/cuda_exl3_weights.zig` (354
//! lines): `Kit.storageBytes` (`:40`), `Sink` measure/put alignment (`:57`),
//! `f16Rows` (`:82`), `shifted` (`:92`), `f32vec` (`:116`), `smallBf16`
//! (`:151`), the `router` bf16 row packing (`:160`), the shared-codebook
//! requirement of `experts` (`:198`–`:201`, `:229`) and the inline bf16/norm
//! walk (`:328`). The grouped `bytes` formula (`zig/src/cuda/exl3_grouped.zig:51`)
//! and its `plan` (`zig/src/cuda/exl3_experts.zig:60`) are mirrored here
//! because the Rust cuda crate does not carry those host formulas yet.
//!
//! Labelled adaptations: the engine arena is a host offset counter (`Sink`'s
//! non-measure pointers are arena-relative offsets, not addresses), tensor
//! bytes are borrowed slices with `UnexpectedTensor` on odd/short lengths
//! instead of unchecked `readInt` indexing, and the exhaustive 2^25/2^22 loop
//! of the inline `:328` walk is bounded to its listed boundary words because
//! `tensorfold-core`'s `bf16_round.rs` already mirrors the rounding oracle.
//! Kit/kernel loading, uploads, graph capture and all device launches stay
//! CUDA engine gaps.

use std::fmt;

use tensorfold_core::bf16_round;
use tensorfold_core::checkpoint::CheckpointError;
use tensorfold_core::exl3_format::f64_of_f16_bits;
use tensorfold_cuda::exl3::Codebook;

use crate::cuda_exl3_admit::AdmitError;
use crate::cuda_sm110::Geometry;
use crate::loop_weights::aligned;

/// The mul1 codebook marker (`cuda_exl3_weights.zig:15`), shared with the
/// admission validator.
pub const MUL1_MAGIC: u32 = crate::cuda_exl3_admit::MUL1_MAGIC;

/// Refusals of the host loader metadata and conversions.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LoadError {
    /// `ck.expect`/`ck.get` refused.
    Checkpoint(CheckpointError),
    /// `error.UnexpectedTensor`: odd byte count or a dtype/shape mismatch.
    UnexpectedTensor,
    /// `error.UnsupportedQwenQuantization`: experts disagree on the codebook
    /// or none was seen at all.
    UnsupportedQwenQuantization,
    /// `error.Exl3Shape`: a width exceeds i32 or the byte product overflowed.
    Exl3Shape,
    /// `error.TileNotBuilt`: `plan` or `tileBlocks` has no built variant.
    TileNotBuilt,
}

impl fmt::Display for LoadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            LoadError::Checkpoint(e) => e.fmt(f),
            LoadError::UnexpectedTensor => f.write_str("UnexpectedTensor"),
            LoadError::UnsupportedQwenQuantization => f.write_str("UnsupportedQwenQuantization"),
            LoadError::Exl3Shape => f.write_str("Exl3Shape"),
            LoadError::TileNotBuilt => f.write_str("TileNotBuilt"),
        }
    }
}

impl std::error::Error for LoadError {}

impl From<CheckpointError> for LoadError {
    fn from(e: CheckpointError) -> Self {
        LoadError::Checkpoint(e)
    }
}

impl From<AdmitError> for LoadError {
    fn from(e: AdmitError) -> Self {
        match e {
            AdmitError::Checkpoint(c) => LoadError::Checkpoint(c),
            AdmitError::UnexpectedTensor => LoadError::UnexpectedTensor,
            AdmitError::UnsupportedQwenQuantization => LoadError::UnsupportedQwenQuantization,
        }
    }
}

/// Member-tile blocks a grouped launch spans (`exl3_grouped.zig:103 tileBlocks`).
///
/// # Errors
/// [`LoadError::TileNotBuilt`] for any tile other than 16 or 64.
pub fn tile_blocks(tile: usize) -> Result<usize, LoadError> {
    match tile {
        16 => Ok(1),
        64 => Ok(4),
        _ => Err(LoadError::TileNotBuilt),
    }
}

/// The K split an EXL3 expert projection uses
/// (`exl3_experts.zig:60 plan`).
///
/// # Errors
/// [`LoadError::TileNotBuilt`] when no candidate divides `k` at `n % 128`.
pub fn exl3_plan(k: usize, n: usize, gateup: bool) -> Result<u32, LoadError> {
    let first = if gateup { 4 } else { 1 };
    for sk in [first, 2, 1] {
        if n % 128 == 0 && k % (16 * sk * 4) == 0 {
            return u32::try_from(sk).map_err(|_| LoadError::TileNotBuilt);
        }
    }
    Err(LoadError::TileNotBuilt)
}

/// `Grouped.bytes` (`exl3_grouped.zig:51`): the grouped expert scratch for
/// `pairs` rows, `k` input, `n` output, `tile` member tile, `sk` K split and
/// `mats` matrices.
///
/// # Errors
/// [`LoadError::TileNotBuilt`] for an unsupported tile;
/// [`LoadError::Exl3Shape`] for an i32 width or an overflowing byte count.
pub fn grouped_bytes(
    k: usize,
    n: usize,
    pairs: usize,
    tile: usize,
    sk: usize,
    mats: usize,
) -> Result<usize, LoadError> {
    tile_blocks(tile)?;
    let limit = i32::MAX as usize;
    if pairs > limit || k > limit || n > limit {
        return Err(LoadError::Exl3Shape);
    }
    let x = k.checked_mul(4).ok_or(LoadError::Exl3Shape)?;
    let z = n
        .checked_mul(sk)
        .and_then(|v| v.checked_mul(mats))
        .and_then(|v| v.checked_mul(4))
        .ok_or(LoadError::Exl3Shape)?;
    let per_pair = x.checked_add(z).ok_or(LoadError::Exl3Shape)?;
    pairs.checked_mul(per_pair).ok_or(LoadError::Exl3Shape)
}

/// `Kit.storageBytes` (`cuda_exl3_weights.zig:40`): the preallocated grouped
/// expert scratch for a geometry and decode row count, the max of the
/// gate/up (2 matrices) and down (1 matrix) plans at tile 64.
///
/// # Errors
/// [`LoadError::Exl3Shape`] when `rows * slots` overflows;
/// [`LoadError::TileNotBuilt`] when a projection has no K-split plan.
pub fn storage_bytes(g: &Geometry, rows: usize) -> Result<usize, LoadError> {
    let pairs = rows.checked_mul(g.slots()).ok_or(LoadError::Exl3Shape)?;
    let up_sk = exl3_plan(g.hidden, g.intermediate, true)?;
    let down_sk = exl3_plan(g.intermediate, g.hidden, false)?;
    let up = grouped_bytes(g.hidden, g.intermediate, pairs, 64, up_sk as usize, 2)?;
    let down = grouped_bytes(g.intermediate, g.hidden, pairs, 64, down_sk as usize, 1)?;
    Ok(up.max(down))
}

/// Host measure/put accounting (`cuda_exl3_weights.zig:57 Sink`).
///
/// In measure mode `alloc` returns 0 after advancing the aligned cursor, as
/// upstream; in load mode it returns the 256-byte aligned offset into the
/// (unported) engine arena. `measured` is upstream `measure`'s
/// `aligned(at) + 256` (`:319`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Sink {
    pub measure: bool,
    pub at: usize,
}

impl Sink {
    #[must_use]
    pub fn new(measure: bool) -> Sink {
        Sink { measure, at: 0 }
    }

    /// `Sink.alloc` (`:62`): align the cursor, advance by `bytes`, return 0
    /// in measure mode or the aligned offset otherwise.
    pub fn alloc(&mut self, bytes: usize) -> u64 {
        let at = aligned(self.at);
        self.at = at.saturating_add(bytes);
        if self.measure { 0 } else { at as u64 }
    }

    /// `Sink.put` (`:68`): allocate for `bytes` (the upload is device-only).
    pub fn put(&mut self, bytes: &[u8]) -> u64 {
        self.alloc(bytes.len())
    }

    /// `measure`'s final arena size (`:319`): `aligned(at) + 256`.
    #[must_use]
    pub fn measured(&self) -> usize {
        aligned(self.at).saturating_add(256)
    }
}

/// `f16Rows` (`cuda_exl3_weights.zig:82`): f16 values as stored (little
/// endian) to bf16 round-to-nearest-even.
///
/// # Errors
/// [`LoadError::UnexpectedTensor`] for an odd byte length.
pub fn f16_rows(bytes: &[u8]) -> Result<Vec<u16>, LoadError> {
    if bytes.len() % 2 != 0 {
        return Err(LoadError::UnexpectedTensor);
    }
    let mut out = Vec::with_capacity(bytes.len() / 2);
    for chunk in bytes.chunks_exact(2) {
        let h = u16::from_le_bytes([chunk[0], chunk[1]]);
        let value = f64_of_f16_bits(h) as f32;
        out.push(bf16_round::bits(value));
    }
    Ok(out)
}

/// `shifted` (`cuda_exl3_weights.zig:92`): HF's zero-centred RMSNorm weight
/// `bf16(1 + w)` for the engine's kernels.
///
/// # Errors
/// [`LoadError::UnexpectedTensor`] for an odd byte length.
pub fn shifted(bytes: &[u8]) -> Result<Vec<u16>, LoadError> {
    if bytes.len() % 2 != 0 {
        return Err(LoadError::UnexpectedTensor);
    }
    let mut out = Vec::with_capacity(bytes.len() / 2);
    for chunk in bytes.chunks_exact(2) {
        let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
        let w = bf16_round::value(bits);
        out.push(bf16_round::bits(1.0 + w));
    }
    Ok(out)
}

/// `f32vec` (`cuda_exl3_weights.zig:116`): a bf16 vector (`A_log`) widened
/// to the f32 words the kernels read.
///
/// # Errors
/// [`LoadError::UnexpectedTensor`] unless `bytes` is exactly `n` bf16 values.
pub fn f32_vec(bytes: &[u8], n: usize) -> Result<Vec<u32>, LoadError> {
    if n.checked_mul(2) != Some(bytes.len()) {
        return Err(LoadError::UnexpectedTensor);
    }
    let mut words = Vec::with_capacity(n);
    for chunk in bytes.chunks_exact(2) {
        let h = u16::from_le_bytes([chunk[0], chunk[1]]);
        words.push(u32::from(h) << 16);
    }
    Ok(words)
}

/// `smallBf16` (`cuda_exl3_weights.zig:151`): a small f16 matrix
/// `[n][k]` as row-major bf16 for dense rows.
///
/// # Errors
/// [`LoadError::UnexpectedTensor`] unless `bytes` is exactly `n * k` f16
/// values (or the product overflows / the bytes are odd).
pub fn small_bf16(bytes: &[u8], n: usize, k: usize) -> Result<Vec<u16>, LoadError> {
    let count = n.checked_mul(k).ok_or(LoadError::UnexpectedTensor)?;
    if count.checked_mul(2) != Some(bytes.len()) {
        return Err(LoadError::UnexpectedTensor);
    }
    f16_rows(bytes)
}

/// `router` (`cuda_exl3_weights.zig:160`): the router's `experts` f16 rows
/// followed by `shared_expert_gate`'s single row, packed as bf16
/// `[experts + 1][hidden]`.
///
/// # Errors
/// [`LoadError::UnexpectedTensor`] unless the two slices are exactly
/// `experts * hidden` and `hidden` f16 values.
pub fn router_rows(
    gate: &[u8],
    shared_gate: &[u8],
    experts: usize,
    hidden: usize,
) -> Result<Vec<u16>, LoadError> {
    let expected_gate = experts
        .checked_mul(hidden)
        .and_then(|v| v.checked_mul(2))
        .ok_or(LoadError::UnexpectedTensor)?;
    let expected_shared = hidden.checked_mul(2).ok_or(LoadError::UnexpectedTensor)?;
    if gate.len() != expected_gate || shared_gate.len() != expected_shared {
        return Err(LoadError::UnexpectedTensor);
    }
    let mut rows = f16_rows(gate)?;
    rows.extend(f16_rows(shared_gate)?);
    Ok(rows)
}

/// The shared-codebook gate of `experts` (`cuda_exl3_weights.zig:198`–`:201`
/// and `:229`): every expert's group codebook must agree and at least one
/// group must have been seen.
///
/// # Errors
/// [`LoadError::UnsupportedQwenQuantization`] when the list is empty or two
/// codebooks differ.
pub fn expert_codebook(groups: &[Codebook]) -> Result<Codebook, LoadError> {
    let mut seen: Option<Codebook> = None;
    for &cb in groups {
        match seen {
            Some(existing) if existing != cb => {
                return Err(LoadError::UnsupportedQwenQuantization);
            }
            Some(_) => {}
            None => seen = Some(cb),
        }
    }
    seen.ok_or(LoadError::UnsupportedQwenQuantization)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn geometry(hidden: usize, intermediate: usize, experts: usize, top_k: usize) -> Geometry {
        Geometry {
            hidden,
            intermediate,
            layers: 1,
            vocab: hidden,
            k_heads: 1,
            v_heads: 2,
            q_heads: 2,
            kv_heads: 1,
            linear: [true; 128],
            experts,
            top_k,
            exl3: true,
            ..Geometry::default()
        }
    }

    /// Port-added: pins the upstream `plan`/`Grouped.bytes`/`storageBytes`
    /// host formulas and their refusals.
    #[test]
    fn exl3_plan_grouped_bytes_and_storage_match_the_host_formulas() {
        assert_eq!(exl3_plan(128, 128, true), Ok(2));
        assert_eq!(exl3_plan(128, 128, false), Ok(1));
        assert_eq!(exl3_plan(256, 128, true), Ok(4));
        assert_eq!(exl3_plan(64, 128, true), Ok(1));
        assert_eq!(exl3_plan(32, 128, true), Err(LoadError::TileNotBuilt));
        assert_eq!(exl3_plan(128, 64, false), Err(LoadError::TileNotBuilt));

        assert_eq!(tile_blocks(16), Ok(1));
        assert_eq!(tile_blocks(64), Ok(4));
        assert_eq!(tile_blocks(32), Err(LoadError::TileNotBuilt));

        // k=128, n=128, pairs=4*(2+1)=12: up sk=2 mats=2 -> 512 + 2048 per pair;
        // down sk=1 mats=1 -> 512 + 512 per pair.
        assert_eq!(grouped_bytes(128, 128, 12, 64, 2, 2), Ok(30_720));
        assert_eq!(grouped_bytes(128, 128, 12, 64, 1, 1), Ok(12_288));
        assert_eq!(
            grouped_bytes(128, 128, 12, 32, 2, 2),
            Err(LoadError::TileNotBuilt)
        );
        assert_eq!(
            grouped_bytes(i32::MAX as usize + 1, 128, 1, 64, 1, 1),
            Err(LoadError::Exl3Shape)
        );
        assert_eq!(
            grouped_bytes(128, 128, i32::MAX as usize + 1, 64, 1, 1),
            Err(LoadError::Exl3Shape)
        );
        assert_eq!(
            grouped_bytes(usize::MAX, 128, 1, 64, 1, 1),
            Err(LoadError::Exl3Shape)
        );
        assert_eq!(
            grouped_bytes(128, 128, usize::MAX, 64, 1, 1),
            Err(LoadError::Exl3Shape)
        );

        let g = geometry(128, 128, 4, 2);
        assert_eq!(g.slots(), 3);
        assert_eq!(storage_bytes(&g, 4), Ok(30_720));
        // A geometry with no intermediate plan fails the same way upstream.
        let bad = geometry(64, 128, 4, 2);
        assert_eq!(storage_bytes(&bad, 4), Err(LoadError::TileNotBuilt));
    }

    /// Port-added: the `Sink` measure cursor aligns each put and settles at
    /// `aligned(at) + 256`, while load mode returns aligned offsets.
    #[test]
    fn sink_measure_and_load_offsets_follow_the_arena_alignment() {
        let mut measure = Sink::new(true);
        assert_eq!(measure.put(&[0u8; 3]), 0);
        assert_eq!(measure.put(&[0u8; 5]), 0);
        assert_eq!(measure.put(&[0u8; 0]), 0);
        assert_eq!(measure.put(&[0u8; 256]), 0);
        // 3 -> aligned(3)+5 = 261 -> aligned(261)+0 = 512 -> +256 = 768
        assert_eq!(measure.at, 768);
        assert_eq!(measure.measured(), 768 + 256);

        let mut load = Sink::new(false);
        assert_eq!(load.put(&[0u8; 3]), 0);
        assert_eq!(load.put(&[0u8; 5]), 256);
        assert_eq!(load.put(&[0u8; 0]), 512);
        assert_eq!(load.put(&[0u8; 256]), 512);
        assert_eq!(load.at, measure.at);
        assert_eq!(load.measured(), measure.measured());
    }

    fn f16_bytes(values: &[u16]) -> Vec<u8> {
        values.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    fn bf16_bytes(values: &[u16]) -> Vec<u8> {
        values.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    /// Mirrors `cuda_exl3_weights.zig:328`'s boundary words (bounded) and
    /// covers `f16Rows`, `shifted`, `f32vec`, `router` and `smallBf16`.
    #[test]
    fn norm_shift_f16_rows_widened_bf16_router_and_small_matrix_bits() {
        // The old wrapped oracle for every non-NaN boundary word of :336–:353.
        fn wrapped(x: f32) -> u16 {
            let u = x.to_bits();
            (u.wrapping_add(0x7fff).wrapping_add((u >> 16) & 1) >> 16) as u16
        }
        fn kept(u: u32) {
            let v = f32::from_bits(u);
            let h = bf16_round::bits(v);
            if !v.is_nan() {
                assert_eq!(wrapped(v), h, "word {u:#010x}");
            } else {
                assert!(bf16_round::value(h).is_nan());
                assert_eq!(u >> 31, u32::from(h >> 15));
            }
        }
        for i in 0..(1u32 << 12) {
            // sign, exponent 0 or 255, a spread of mantissas incl. the tie edges
            let top: u32 = if i & 1 << 11 != 0 { 0x7f80_0000 } else { 0 };
            let mant = ((i & 0xff) << 15) | (i & 0x7);
            kept(((i >> 12) & 1) << 31 | top | mant.min(0x7f_ffff));
        }
        for hi in [
            0u32, 1, 2, 0x7f7f, 0x7f80, 0x8000, 0x8001, 0xff7f, 0xff80, 0xffff,
        ] {
            for lo in [0u32, 1, 0x7fff, 0x8000, 0x8001, 0xffff] {
                kept((hi << 16) | lo);
            }
        }
        let mut state = 1863u64;
        for _ in 0..4096 {
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            kept((z ^ (z >> 31)) as u32);
        }
        assert_eq!(wrapped(f32::from_bits(0x7fff_8001)), 0x8000);
        assert_eq!(wrapped(f32::from_bits(0xffff_8001)), 0x0000);
        for u in [
            0x7fff_8001u32,
            0xffff_8001,
            0x7fc0_0000,
            0xffff_ffff,
            0x7f80_0001,
            0xff80_0001,
            0x7fbf_ffff,
            0xffa0_0000,
        ] {
            kept(u);
        }

        // shifted: bf16(1 + w) on zero, signed zero, one, infinity, NaN and a tie.
        let shifted_in = bf16_bytes(&[0x0000, 0x8000, 0x3F80, 0x7F80, 0xFF80, 0x7FC0, 0x3F7F]);
        let shifted_out = shifted(&shifted_in).unwrap();
        assert_eq!(shifted_out[0], 0x3F80); // 1 + 0 = 1
        assert_eq!(shifted_out[1], 0x3F80); // 1 + -0 = 1
        assert_eq!(shifted_out[2], 0x4000); // 1 + 1 = 2
        assert_eq!(shifted_out[3], 0x7F80); // 1 + inf = inf
        assert_eq!(shifted_out[4], 0xFF80); // 1 + -inf = -inf
        assert!(bf16_round::value(shifted_out[5]).is_nan());
        assert_eq!(shifted_out[6], 0x4000); // 1 + (1 - 2^-8) ties to even 2
        assert_eq!(shifted(&[0u8; 3]), Err(LoadError::UnexpectedTensor));

        // f16Rows: exact half values and the special classes.
        let f16_in = f16_bytes(&[
            0x3C00, // 1.0
            0x4000, // 2.0
            0xBC00, // -1.0
            0x3800, // 0.5
            0x0000, // 0
            0x8000, // -0
            0x7C00, // +inf
            0xFC00, // -inf
            0x7E00, // NaN
        ]);
        let rows = f16_rows(&f16_in).unwrap();
        assert_eq!(
            &rows[..8],
            &[
                0x3F80, 0x4000, 0xBF80, 0x3F00, 0x0000, 0x8000, 0x7F80, 0xFF80
            ]
        );
        assert!(bf16_round::value(rows[8]).is_nan());
        assert_eq!(f16_rows(&[0u8; 5]), Err(LoadError::UnexpectedTensor));

        // f32vec: bf16 bits widened to f32 words; exact length required.
        let words = f32_vec(&bf16_bytes(&[0x3F80, 0xBF80, 0x0001]), 3).unwrap();
        assert_eq!(words, vec![0x3F80_0000, 0xBF80_0000, 0x0001_0000]);
        assert_eq!(
            f32_vec(&bf16_bytes(&[0x3F80, 0xBF80]), 3),
            Err(LoadError::UnexpectedTensor)
        );

        // router: [experts][hidden] f16 followed by [1][hidden] f16.
        let gate = f16_bytes(&[
            0x3C00, 0x4000, 0xBC00, 0x3800, 0x0000, 0x8000, 0x7C00, 0xFC00,
        ]);
        let shared = f16_bytes(&[0x3C00, 0xBC00, 0x4000, 0x3800]);
        let packed = router_rows(&gate, &shared, 2, 4).unwrap();
        assert_eq!(
            packed,
            vec![
                0x3F80, 0x4000, 0xBF80, 0x3F00, 0x0000, 0x8000, 0x7F80, 0xFF80, 0x3F80, 0xBF80,
                0x4000, 0x3F00
            ]
        );
        assert_eq!(
            router_rows(&gate, &shared[..6], 2, 4),
            Err(LoadError::UnexpectedTensor)
        );
        assert_eq!(
            router_rows(&gate[..14], &shared, 2, 4),
            Err(LoadError::UnexpectedTensor)
        );

        // smallBf16: a [2][2] f16 matrix as bf16; wrong counts/overflow refuse.
        let small = small_bf16(&f16_bytes(&[0x3C00, 0x4000, 0xBC00, 0x3800]), 2, 2).unwrap();
        assert_eq!(small, vec![0x3F80, 0x4000, 0xBF80, 0x3F00]);
        assert_eq!(
            small_bf16(&f16_bytes(&[0x3C00, 0x4000, 0xBC00]), 2, 2),
            Err(LoadError::UnexpectedTensor)
        );
        assert_eq!(
            small_bf16(&[0u8; 8], usize::MAX, 2),
            Err(LoadError::UnexpectedTensor)
        );

        assert_eq!(
            expert_codebook(&[Codebook::Mul1, Codebook::Mul1]),
            Ok(Codebook::Mul1)
        );
        assert_eq!(
            expert_codebook(&[Codebook::Mul1, Codebook::Mcg]),
            Err(LoadError::UnsupportedQwenQuantization)
        );
        assert_eq!(
            expert_codebook(&[]),
            Err(LoadError::UnsupportedQwenQuantization)
        );
        assert_eq!(MUL1_MAGIC, 0x83DC_D12D);
    }
}
