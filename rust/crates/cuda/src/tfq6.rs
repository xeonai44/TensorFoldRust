//! CUDA TFQ v6 dense host surface: the dense weight record, Col-TP slicing,
//! Split-K selection, shared-`su` group validation and the per-tensor
//! activation-flag checks used at load time.
//!
//! Port of the host half of `zig/src/cuda/tfq6.zig` (478 lines) and all of
//! `zig/src/cuda/tfq6_flags.zig` (52 lines). The compiled kernel module,
//! scratch reservations, launches and MoE runtime calls are device paths and
//! stay in the XPU/CUDA runtime layer. The host MoE metadata/compaction side
//! lives in [`crate::tfq6_moe`].

use tensorfold_core::tfq_tp::{self, TpError};
use tensorfold_core::tfq6_format::{self, Tfp6TensorMeta};

/// The TFQ6 host errors (upstream's error names across `tfq6.zig`,
/// `tfq6_flags.zig`, `tfq6_moe.zig` and `tfq6_store.zig`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    InvalidTfq6Shard,
    InvalidTfq6Rate,
    InvalidTfq6Geometry,
    Tfq6Overflow,
    UnalignedTpShard,
    IncompatibleSharedSuGroup,
    Tfq6MixedA8Group,
    Tfq6A8MoeUnsupported,
    Tfq6A8FlagRequired,
    Tfq6ScratchNotReserved,
    Tfq6PaddedNormUnsupported,
    Tfq6A16FusedNormUnsupported,
    Tfq6UnalignedChunkStride,
    DuplicateTfq6Tensor,
    MissingTfq6MoeShard,
}

impl From<TpError> for Error {
    fn from(e: TpError) -> Error {
        match e {
            TpError::UnalignedTpShard => Error::UnalignedTpShard,
            TpError::InvalidTfqBits => Error::InvalidTfq6Rate,
            TpError::InvalidTpConfig | TpError::InvalidMatrixGeometry => Error::InvalidTfq6Geometry,
        }
    }
}

impl From<tfq6_format::Error> for Error {
    fn from(e: tfq6_format::Error) -> Error {
        match e {
            tfq6_format::Error::InvalidTfq6Shard => Error::InvalidTfq6Shard,
            tfq6_format::Error::InvalidTfq6Rate => Error::InvalidTfq6Rate,
            tfq6_format::Error::InvalidTfq6Geometry => Error::InvalidTfq6Geometry,
            tfq6_format::Error::Tfq6Overflow => Error::Tfq6Overflow,
            tfq6_format::Error::Tfq6ChecksumMismatch => Error::InvalidTfq6Shard,
        }
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::InvalidTfq6Shard => "InvalidTfq6Shard",
            Error::InvalidTfq6Rate => "InvalidTfq6Rate",
            Error::InvalidTfq6Geometry => "InvalidTfq6Geometry",
            Error::Tfq6Overflow => "Tfq6Overflow",
            Error::UnalignedTpShard => "UnalignedTpShard",
            Error::IncompatibleSharedSuGroup => "IncompatibleSharedSuGroup",
            Error::Tfq6MixedA8Group => "Tfq6MixedA8Group",
            Error::Tfq6A8MoeUnsupported => "Tfq6A8MoeUnsupported",
            Error::Tfq6A8FlagRequired => "Tfq6A8FlagRequired",
            Error::Tfq6ScratchNotReserved => "Tfq6ScratchNotReserved",
            Error::Tfq6PaddedNormUnsupported => "Tfq6PaddedNormUnsupported",
            Error::Tfq6A16FusedNormUnsupported => "Tfq6A16FusedNormUnsupported",
            Error::Tfq6UnalignedChunkStride => "Tfq6UnalignedChunkStride",
            Error::DuplicateTfq6Tensor => "DuplicateTfq6Tensor",
            Error::MissingTfq6MoeShard => "MissingTfq6MoeShard",
        })
    }
}

impl std::error::Error for Error {}

/// One dense TFQ matrix `[n, k]` on device (zero external LUT; uniform
/// `rate_x2 in 3..12` or mixed).
///
/// Upstream: `tfq6.zig:34  pub const DenseWeight`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DenseWeight {
    pub name: [u8; 56],
    pub words: u64,
    pub scales: u64,
    pub su: u64,
    pub sv: u64,
    pub rowblk_rates: u64,
    pub rowblk_word_offs: u64,
    pub n: u32,
    pub k: u32,
    pub orig_n: u32,
    pub orig_k: u32,
    pub rate_x2: u8,
    pub flags: u32,
}

impl Default for DenseWeight {
    fn default() -> DenseWeight {
        DenseWeight {
            name: [0; 56],
            words: 0,
            scales: 0,
            su: 0,
            sv: 0,
            rowblk_rates: 0,
            rowblk_word_offs: 0,
            n: 0,
            k: 0,
            orig_n: 0,
            orig_k: 0,
            rate_x2: 0,
            flags: 0,
        }
    }
}

impl DenseWeight {
    /// Upstream: `tfq6.zig:55  isMixed`.
    #[must_use]
    pub fn is_mixed(&self) -> bool {
        self.rate_x2 == 0 && self.rowblk_rates != 0 && self.rowblk_word_offs != 0
    }

    /// Upstream: `tfq6.zig:58  prefersA8`.
    #[must_use]
    pub fn prefers_a8(&self) -> bool {
        self.flags & tfq6_format::FLAG_A8_HADAMARD != 0
    }

    /// Upstream: `tfq6.zig:61  effN`.
    #[must_use]
    pub fn eff_n(&self) -> u32 {
        if self.orig_n != 0 {
            self.orig_n
        } else {
            self.n
        }
    }

    /// Upstream: `tfq6.zig:64  effK`.
    #[must_use]
    pub fn eff_k(&self) -> u32 {
        if self.orig_k != 0 {
            self.orig_k
        } else {
            self.k
        }
    }

    /// Zero-copy 128-aligned Col-TP view of output rows `[from, from + count)`
    /// (uniform rates `3..12` & mixed).
    ///
    /// Upstream: `tfq6.zig:69  sliceRows`.
    ///
    /// # Errors
    /// The slice's or the matrix geometry's refusal.
    pub fn slice_rows(&self, from: u32, count: u32) -> Result<DenseWeight, Error> {
        let rr = tfq_tp::validate_aligned_slice(self.n, from, count)?;
        if self.k == 0 || (self.k % 128) != 0 {
            return Err(Error::InvalidTfq6Geometry);
        }
        let br0 = u64::from(rr.block_start());
        let nbc = u64::from(self.k >> 7);
        // a slice through a padded last block keeps only the rows the checkpoint has
        let kept = rr.count.min(self.eff_n().saturating_sub(rr.start));
        if self.is_mixed() {
            return Ok(DenseWeight {
                name: self.name,
                words: self.words,
                scales: self.scales + br0 * nbc * 2,
                su: self.su,
                sv: if self.sv != 0 {
                    self.sv + u64::from(rr.start) * 2
                } else {
                    0
                },
                rowblk_rates: self.rowblk_rates + br0,
                rowblk_word_offs: self.rowblk_word_offs + br0 * 8,
                n: rr.count,
                k: self.k,
                orig_n: kept,
                orig_k: self.eff_k(),
                rate_x2: 0,
                flags: self.flags,
            });
        }
        let rp = tfq6_format::rate_spec(u32::from(self.rate_x2))?;
        let w_off = br0 * nbc * u64::from(rp.block128_words());
        Ok(DenseWeight {
            name: self.name,
            words: self.words + w_off * 4,
            scales: self.scales + br0 * nbc * 2,
            su: self.su,
            sv: if self.sv != 0 {
                self.sv + u64::from(rr.start) * 2
            } else {
                0
            },
            rowblk_rates: self.rowblk_rates,
            rowblk_word_offs: self.rowblk_word_offs,
            n: rr.count,
            k: self.k,
            orig_n: kept,
            orig_k: self.eff_k(),
            rate_x2: self.rate_x2,
            flags: self.flags,
        })
    }
}

/// One projection target inside a shared-`su` group (`[q, k, v]`, `[qkv, z]`,
/// `[gate, up]`).
///
/// Upstream: `tfq6.zig:115  pub const GroupProj`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GroupProj {
    pub w: DenseWeight,
    pub out: u64,
    pub ldo: usize,
}

/// Picks Split-K factor in `1..8` to saturate SMs on low-batch decode while
/// bounding partials.
///
/// Upstream: `tfq6.zig:122  pickSplitK`.
#[must_use]
pub fn pick_split_k(n: u32, k: u32, rows: usize) -> u32 {
    if rows == 0 || rows > 4 || n < 128 || k < 256 {
        return 1;
    }
    let nbr = n >> 7;
    let nbc = k >> 7;
    let active = nbr * rows as u32;
    if active >= 128 {
        return 1;
    }
    let want = 128_u32.div_ceil(active);
    want.min(nbc).clamp(1, 8)
}

/// The shared geometry returned by [`validate_shared_group`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SharedGroup {
    pub k: u32,
    pub orig_k: u32,
    pub su: u64,
}

/// Validates that all sibling projections in a shared-`su` group share
/// identical `k`, `orig_k`, and `su`.
///
/// Upstream: `tfq6.zig:134  validateSharedGroup`.
///
/// # Errors
/// [`Error::InvalidTfq6Geometry`] for an empty group or invalid shape and
/// [`Error::IncompatibleSharedSuGroup`] for mismatched siblings.
pub fn validate_shared_group(group: &[GroupProj]) -> Result<SharedGroup, Error> {
    if group.is_empty() {
        return Err(Error::InvalidTfq6Geometry);
    }
    let _ = uniform_projections(group)?;
    let k0 = group[0].w.k;
    let ok0 = group[0].w.eff_k();
    let su0 = group[0].w.su;
    if k0 == 0 || (k0 % 128) != 0 {
        return Err(Error::InvalidTfq6Geometry);
    }
    for p in group {
        if p.w.k != k0 || p.w.eff_k() != ok0 || p.w.su != su0 {
            return Err(Error::IncompatibleSharedSuGroup);
        }
        if p.w.n == 0 || (p.w.n % 128) != 0 || p.ldo < p.w.eff_n() as usize {
            return Err(Error::InvalidTfq6Geometry);
        }
    }
    Ok(SharedGroup {
        k: k0,
        orig_k: ok0,
        su: su0,
    })
}

/// Whether every tensor in a MoE metadata list shares the same A8 flag.
///
/// Upstream: `tfq6_flags.zig:5  uniformMoe`.
///
/// # Errors
/// [`Error::InvalidTfq6Shard`] for an empty list,
/// [`Error::Tfq6MixedA8Group`] when the flags disagree. Upstream's stderr
/// diagnostic naming the first two tensors is not emitted.
pub fn uniform_moe(_layer: &str, metas: &[Tfp6TensorMeta]) -> Result<bool, Error> {
    let Some(first) = metas.first() else {
        return Err(Error::InvalidTfq6Shard);
    };
    let a8 = first.has_a8();
    for m in &metas[1..] {
        if m.has_a8() != a8 {
            return Err(Error::Tfq6MixedA8Group);
        }
    }
    Ok(a8)
}

/// Refuses mixed A8 flags among dense tensors sharing a `su` vector with the
/// same geometry.
///
/// Upstream: `tfq6_flags.zig:18  validateDenseMetas`.
///
/// # Errors
/// [`Error::Tfq6MixedA8Group`] when a shared-`su` sibling disagrees.
pub fn validate_dense_metas(_layer: &str, metas: &[Tfp6TensorMeta]) -> Result<(), Error> {
    for (i, a) in metas.iter().enumerate() {
        if !a.has_su() {
            continue;
        }
        for b in &metas[i + 1..] {
            if b.has_su()
                && a.su_off == b.su_off
                && a.c == b.c
                && a.orig_c() == b.orig_c()
                && a.has_a8() != b.has_a8()
            {
                return Err(Error::Tfq6MixedA8Group);
            }
        }
    }
    Ok(())
}

/// Whether every projection in a shared-`su` group shares the same A8 flag.
///
/// Upstream: `tfq6_flags.zig:30  uniformProjections`.
///
/// # Errors
/// [`Error::InvalidTfq6Geometry`] for an empty group,
/// [`Error::Tfq6MixedA8Group`] when the flags disagree.
pub fn uniform_projections(group: &[GroupProj]) -> Result<bool, Error> {
    let Some(first) = group.first() else {
        return Err(Error::InvalidTfq6Geometry);
    };
    let a8 = first.w.prefers_a8();
    for p in &group[1..] {
        if p.w.prefers_a8() != a8 {
            return Err(Error::Tfq6MixedA8Group);
        }
    }
    Ok(a8)
}

/// Refuses A8 MoE metadata that lacks a gate or names more than 1024 experts.
///
/// Upstream: `tfq6_flags.zig:43  validateMoeBackend`.
///
/// # Errors
/// [`Error::Tfq6A8MoeUnsupported`] when an A8 layer is ungated or exceeds the
/// batched expert ceiling; A16 metadata is always admitted.
pub fn validate_moe_backend(
    _layer: &str,
    _metas: &[Tfp6TensorMeta],
    a8: bool,
    has_gate: bool,
    experts: u32,
) -> Result<(), Error> {
    if !a8 {
        return Ok(());
    }
    if !has_gate || experts > 1024 {
        return Err(Error::Tfq6A8MoeUnsupported);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use tfq6_format::{FLAG_A8_HADAMARD, FLAG_HAS_SU};

    fn named(mut w: DenseWeight, name: &str) -> DenseWeight {
        w.name[..name.len()].copy_from_slice(name.as_bytes());
        w
    }

    fn meta_named(name: &str, c: u32, flags: u32) -> Tfp6TensorMeta {
        let mut m = Tfp6TensorMeta {
            c,
            flags,
            ..Tfp6TensorMeta::default()
        };
        m.name[..name.len()].copy_from_slice(name.as_bytes());
        m
    }

    /// Upstream: `tfq6_host_test.zig:164` "DenseWeight.sliceRows across all
    /// 10 rates, mixed, Split-K, and runGroupA8 checks".
    #[test]
    fn dense_slices_cover_all_rates_mixed_split_k_and_shared_group_checks() {
        for r2 in 3..13u8 {
            let w = DenseWeight {
                words: 0x100000,
                scales: 0x200000,
                su: 0x400000,
                sv: 0x500000,
                n: 512,
                k: 256,
                rate_x2: r2,
                flags: FLAG_A8_HADAMARD,
                ..DenseWeight::default()
            };
            let s = w.slice_rows(256, 256).unwrap();
            let blk_words = 256u64 * u64::from(r2);
            assert_eq!(s.words, 0x100000 + 2 * 2 * blk_words * 4);
            assert_eq!(s.scales, 0x200000 + 2 * 2 * 2);
            assert_eq!(s.su, 0x400000);
            assert_eq!(s.sv, 0x500000 + 256 * 2);
            assert!(s.prefers_a8());
            assert_eq!(w.slice_rows(64, 128), Err(Error::UnalignedTpShard));
        }

        let wm = DenseWeight {
            words: 0x100000,
            scales: 0x200000,
            su: 0x400000,
            sv: 0x500000,
            rowblk_rates: 0x600000,
            rowblk_word_offs: 0x601000,
            n: 512,
            k: 256,
            rate_x2: 0,
            ..DenseWeight::default()
        };
        let sm = wm.slice_rows(256, 256).unwrap();
        assert!(sm.is_mixed());
        assert_eq!(sm.rowblk_rates, 0x600000 + 2);
        assert_eq!(sm.rowblk_word_offs, 0x601000 + 2 * 8);
        assert_eq!(pick_split_k(4096, 14336, 1), 4);
        assert_eq!(pick_split_k(14336, 4096, 8), 1);

        let g_ok = [
            GroupProj {
                w: wm,
                out: 0x700000,
                ldo: 512,
            },
            GroupProj {
                w: sm,
                out: 0x800000,
                ldo: 256,
            },
        ];
        let sh = validate_shared_group(&g_ok).unwrap();
        assert_eq!(sh.k, 256);
        assert_eq!(sh.su, 0x400000);

        let mut bad_su = sm;
        bad_su.su = 0x400080;
        assert_eq!(
            validate_shared_group(&[
                GroupProj {
                    w: wm,
                    out: 0x700000,
                    ldo: 512,
                },
                GroupProj {
                    w: bad_su,
                    out: 0x800000,
                    ldo: 256,
                },
            ]),
            Err(Error::IncompatibleSharedSuGroup)
        );
    }

    /// Upstream: `tfq6_host_test.zig:345` "shared-input load validation accepts
    /// uniform A8 and A16".
    #[test]
    fn shared_input_load_validation_accepts_uniform_a8_and_a16() {
        let a = named(
            DenseWeight {
                words: 0x100000,
                scales: 0x200000,
                su: 0x300000,
                n: 128,
                k: 128,
                rate_x2: 6,
                ..DenseWeight::default()
            },
            "layers.7.self_attn.q_proj",
        );
        let b = named(a, "layers.7.self_attn.k_proj");
        let mut group = [
            GroupProj {
                w: a,
                out: 0x400000,
                ldo: 128,
            },
            GroupProj {
                w: b,
                out: 0x500000,
                ldo: 128,
            },
        ];
        validate_shared_group(&group).unwrap();
        assert!(!uniform_projections(&group).unwrap());
        for p in &mut group {
            p.w.flags = FLAG_A8_HADAMARD;
        }
        validate_shared_group(&group).unwrap();
        assert!(uniform_projections(&group).unwrap());
        group[1].w.flags = 0;
        assert_eq!(validate_shared_group(&group), Err(Error::Tfq6MixedA8Group));
        group[1].w.flags = FLAG_A8_HADAMARD;
        let sliced = group[1].w.slice_rows(0, 128).unwrap();
        assert!(sliced.prefers_a8());
        assert_eq!(sliced.name, group[1].w.name);
        let mut metas = [
            meta_named("layers.7.self_attn.q_proj", 128, FLAG_HAS_SU),
            meta_named("layers.7.self_attn.k_proj", 128, FLAG_HAS_SU),
        ];
        validate_dense_metas("dense_L07.tffp6", &metas).unwrap();
        for m in &mut metas {
            m.flags |= FLAG_A8_HADAMARD;
        }
        validate_dense_metas("dense_L07.tffp6", &metas).unwrap();
        metas[1].flags &= !FLAG_A8_HADAMARD;
        assert_eq!(
            validate_dense_metas("dense_L07.tffp6", &metas),
            Err(Error::Tfq6MixedA8Group)
        );
    }

    /// Upstream: `tfq6_host_test.zig:421` "a Col-TP slice keeps a padded last
    /// block's checkpoint rows, and no rows take no Split-K".
    #[test]
    fn col_tp_slice_keeps_padded_rows_and_zero_rows_take_no_split_k() {
        let w = DenseWeight {
            words: 0x100000,
            scales: 0x200000,
            n: 512,
            k: 256,
            orig_n: 500,
            rate_x2: 9,
            ..DenseWeight::default()
        };
        assert_eq!(w.slice_rows(256, 128).unwrap().eff_n(), 128);
        assert_eq!(w.slice_rows(384, 128).unwrap().eff_n(), 116);
        assert_eq!(w.slice_rows(256, 256).unwrap().eff_n(), 244);
        let mut full = w;
        full.orig_n = 0;
        assert_eq!(full.slice_rows(384, 128).unwrap().eff_n(), 128);
        assert_eq!(pick_split_k(4096, 14336, 0), 1);
    }

    /// Port-added: the flags module's remaining predicates (`uniformMoe`,
    /// `validateMoeBackend`) and the empty-group refusals.
    #[test]
    fn moe_flag_checks_and_empty_groups_refuse() {
        assert_eq!(
            uniform_moe("MoE metadata", &[]),
            Err(Error::InvalidTfq6Shard)
        );
        let plain = meta_named("e000.up", 128, FLAG_HAS_SU);
        let mut a8 = plain;
        a8.flags |= FLAG_A8_HADAMARD;
        assert!(!uniform_moe("MoE metadata", &[plain]).unwrap());
        assert!(uniform_moe("MoE metadata", &[a8]).unwrap());
        assert_eq!(
            uniform_moe("MoE metadata", &[plain, a8]),
            Err(Error::Tfq6MixedA8Group)
        );
        assert_eq!(
            validate_moe_backend("moe_L07.tffp6", &[a8, a8], true, true, 1024),
            Ok(())
        );
        assert_eq!(
            validate_moe_backend("moe_L07.tffp6", &[a8, a8], true, false, 2),
            Err(Error::Tfq6A8MoeUnsupported)
        );
        assert_eq!(
            validate_moe_backend("moe_L07.tffp6", &[a8, a8], true, true, 1025),
            Err(Error::Tfq6A8MoeUnsupported)
        );
        assert_eq!(
            validate_moe_backend("moe_L07.tffp6", &[plain, plain], false, false, 2),
            Ok(())
        );
        assert_eq!(uniform_projections(&[]), Err(Error::InvalidTfq6Geometry));
        assert_eq!(validate_shared_group(&[]), Err(Error::InvalidTfq6Geometry));
        // same su and c but different c width is not a shared-input mismatch
        let wide = meta_named("b", 256, FLAG_HAS_SU | FLAG_A8_HADAMARD);
        let narrow = meta_named("a", 128, FLAG_HAS_SU);
        validate_dense_metas("dense_L07.tffp6", &[narrow, wide]).unwrap();
    }
}
