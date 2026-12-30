//! Whether each of two ranks keeps half of the BF16 dense projections, and
//! what a rank's half holds on the device.
//!
//! Port of `zig/src/families/flashnext/cuda_dense_split.zig` (258 lines):
//! `setting`/`enabled` (`:27-33`), `applies` (`:36`), `heads` (`:47`),
//! `appliesDir` (`:51`), `axisOf` (`:59`), `residentBytes`/`residentBytesFor`
//! (`:67-72`) and `headBytes` (`:92`), with all five inline walks mirrored.
//!
//! Labelled adaptations: the allocator/`std.Io` parameters of `appliesDir`
//! become a `&Path` over the safe [`HeaderStore`]; `applies`/`heads` accept a
//! [`TensorStore`] trait in place of `anytype`; padding uses
//! `tensorfold_cuda::{nvfp4,fp8}::padded` (upstream
//! `cuda.nvfp4.padded`/`cuda.mxfp8.padded`, `modelopt.zig:14`/`mxfp8.zig:7`);
//! checked arithmetic returns [`Error::Overflow`] where upstream propagates
//! `std.math` overflow.

use std::path::Path;

use tensorfold_core::environment;
use tensorfold_core::environment_read;
use tensorfold_cuda::{fp8, nvfp4};
use tensorfold_safetensors::DType;

use crate::cuda_heads::{Heads, UnevenHeadSplit};
use crate::cuda_modelopt_experts::{Cut, UnevenExpertSplit};
use crate::cuda_projection_load::Axis;
use crate::cuda_prompt_wt::{Entry, GDN_VALUE_DIM, HeaderStore, OUT_K, StoreError};
use crate::heads_cut;

const NAME: &str = "TF_FLASHNEXT_SPLIT_DENSE";

// Upstream `cuda_dense_split.zig:15`: DeltaNet's out_proj and attention's
// o_proj take the same input width, so one cut serves both.
const _: () = assert!(GDN_VALUE_DIM == OUT_K);

/// The tensors the split is decided from: layer 0's DeltaNet out projection
/// and its shared expert's down projection (upstream `:21`).
pub const DECIDERS: [&str; 2] = [
    "language_model.model.layers.0.linear_attn.out_proj.weight",
    "language_model.model.layers.0.mlp.shared_expert.down_proj.weight",
];

/// The module's refusals (upstream's inline error names).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    MissingTensor,
    UnexpectedTensor,
    UnsupportedQuantization,
    UnevenHeadSplit,
    UnevenExpertSplit,
    InvalidEnvironment,
    BadIndex,
    BadSafetensors,
    Io,
    Overflow,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::MissingTensor => "MissingTensor",
            Error::UnexpectedTensor => "UnexpectedTensor",
            Error::UnsupportedQuantization => "UnsupportedQuantization",
            Error::UnevenHeadSplit => "UnevenHeadSplit",
            Error::UnevenExpertSplit => "UnevenExpertSplit",
            Error::InvalidEnvironment => "InvalidEnvironment",
            Error::BadIndex => "BadIndex",
            Error::BadSafetensors => "BadSafetensors",
            Error::Io => "Io",
            Error::Overflow => "Overflow",
        })
    }
}

impl std::error::Error for Error {}

impl From<environment::Error> for Error {
    fn from(_: environment::Error) -> Error {
        Error::InvalidEnvironment
    }
}

impl From<UnevenHeadSplit> for Error {
    fn from(_: UnevenHeadSplit) -> Error {
        Error::UnevenHeadSplit
    }
}

impl From<UnevenExpertSplit> for Error {
    fn from(_: UnevenExpertSplit) -> Error {
        Error::UnevenExpertSplit
    }
}

impl From<heads_cut::Error> for Error {
    fn from(e: heads_cut::Error) -> Error {
        match e {
            heads_cut::Error::UnevenHeadSplit => Error::UnevenHeadSplit,
            heads_cut::Error::UnexpectedTensor => Error::UnexpectedTensor,
        }
    }
}

impl From<StoreError> for Error {
    fn from(e: StoreError) -> Error {
        match e {
            StoreError::MissingTensor => Error::MissingTensor,
            StoreError::BadIndex => Error::BadIndex,
            StoreError::BadSafetensors => Error::BadSafetensors,
            StoreError::Io => Error::Io,
            StoreError::Overflow => Error::Overflow,
        }
    }
}

/// The checkpoint reads `applies` needs (upstream's `store: anytype` with
/// `has` and `tensor(name).dtype`).
pub trait TensorStore {
    fn has(&self, name: &str) -> bool;
    fn tensor_dtype(&self, name: &str) -> Result<DType, StoreError>;
}

impl TensorStore for HeaderStore {
    fn has(&self, name: &str) -> bool {
        HeaderStore::has(self, name)
    }

    fn tensor_dtype(&self, name: &str) -> Result<DType, StoreError> {
        HeaderStore::tensor_dtype(self, name)
    }
}

/// TF_FLASHNEXT_SPLIT_DENSE: unset, blank or 1 splits, 0 keeps every dense
/// projection whole.
///
/// Upstream: `cuda_dense_split.zig:27  pub fn setting`.
///
/// # Errors
/// [`environment::Error`] for malformed text.
pub fn setting(value: Option<&str>) -> Result<bool, environment::Error> {
    environment_read::value::<bool>(NAME, value, true)
}

/// The same reading from the process environment (`:31  pub fn enabled`).
///
/// # Errors
/// [`environment::Error`] for malformed text.
pub fn enabled() -> Result<bool, environment::Error> {
    environment_read::read::<bool>(NAME, true)
}

/// At two ranks with the setting on, a checkpoint whose deciders are BF16
/// splits; world 1 never reads the setting.
///
/// Upstream: `cuda_dense_split.zig:36  pub fn applies`.
///
/// # Errors
/// [`Error::InvalidEnvironment`] for a malformed setting, or a store header refusal.
pub fn applies<S: TensorStore + ?Sized>(store: &S, world: usize) -> Result<bool, Error> {
    if world != 2 || !enabled()? {
        return Ok(false);
    }
    for name in DECIDERS {
        if !store.has(name) {
            return Ok(false);
        }
    }
    for name in DECIDERS {
        let dt = store.tensor_dtype(name)?;
        if dt != DType::BF16 && dt != DType::F8E4M3 && dt != DType::U8 {
            return Ok(false);
        }
    }
    Ok(true)
}

/// The heads a rank computes of every model layer: half of each under the
/// split, else the whole layer.
///
/// Upstream: `cuda_dense_split.zig:47  pub fn heads`.
///
/// # Errors
/// As [`applies`].
pub fn heads<S: TensorStore + ?Sized>(store: &S, world: usize) -> Result<Heads, Error> {
    if applies(store, world)? {
        Ok(Heads::HALF)
    } else {
        Ok(Heads::FULL)
    }
}

/// Upstream: `cuda_dense_split.zig:51  pub fn appliesDir` over the safe
/// header-only store (no `std.Io`/allocator).
///
/// # Errors
/// [`HeaderStore::open`] fallbacks or [`applies`].
pub fn applies_dir(dir: &Path, world: usize) -> Result<bool, Error> {
    if world != 2 {
        return Ok(false);
    }
    let store = HeaderStore::open(dir)?;
    applies(&store, world)
}

/// How the split cuts a checkpoint projection by its name; `None`: kept whole
/// on every rank.
///
/// Upstream: `cuda_dense_split.zig:59  pub fn axisOf`.
#[must_use]
pub fn axis_of(name: &str) -> Option<Axis> {
    for suffix in [
        ".linear_attn.out_proj.weight",
        ".self_attn.o_proj.weight",
        ".mlp.shared_expert.gate_proj.weight",
        ".mlp.shared_expert.up_proj.weight",
        ".mlp.shared_expert.down_proj.weight",
    ] {
        if name.ends_with(suffix) {
            return Some(Axis::Rows);
        }
    }
    None
}

fn mul(a: u64, b: u64) -> Result<u64, Error> {
    a.checked_mul(b).ok_or(Error::Overflow)
}

fn add(a: u64, b: u64) -> Result<u64, Error> {
    a.checked_add(b).ok_or(Error::Overflow)
}

fn u64_of(v: usize) -> Result<u64, Error> {
    u64::try_from(v).map_err(|_| Error::Overflow)
}

/// Device bytes of one rank's cut of a BF16 `[n, k]` projection, its rows
/// padded as packBf16 pads them.
///
/// Upstream: `cuda_dense_split.zig:67  pub fn residentBytes`.
///
/// # Errors
/// Split, dtype or arithmetic refusals.
pub fn resident_bytes(n: usize, k: usize, axis: Axis, world: usize) -> Result<u64, Error> {
    resident_bytes_for(DType::BF16, n, k, axis, world)
}

/// Device bytes of one rank's cut of a BF16, MXFP8 or NVFP4 projection,
/// including scales and 128-row padding.
///
/// Upstream: `cuda_dense_split.zig:72  pub fn residentBytesFor`.
///
/// # Errors
/// [`Error::UnevenExpertSplit`] for a width/world the cut refuses;
/// [`Error::UnsupportedQuantization`] for any other dtype; [`Error::Overflow`]
/// past `u64`.
pub fn resident_bytes_for(
    dtype: DType,
    n: usize,
    dim1: usize,
    axis: Axis,
    world: usize,
) -> Result<u64, Error> {
    let k = if dtype == DType::U8 {
        n_checked_mul(dim1, 2)?
    } else {
        dim1
    };
    let part = Cut::init(if axis == Axis::Rows { n } else { k }, world, 0)?.width();
    let rows = if axis == Axis::Rows { part } else { n };
    let cols = if axis == Axis::Rows { k } else { part };
    match dtype {
        DType::BF16 => {
            let codes = mul(u64_of(nvfp4::padded(rows))?, u64_of(cols)?)?;
            mul(codes, 2)
        }
        DType::F8E4M3 => {
            let codes = mul(u64_of(fp8::padded(rows))?, u64_of(cols)?)?;
            add(codes, codes / 32)
        }
        DType::U8 => {
            let codes = mul(u64_of(nvfp4::padded(rows))?, u64_of(cols)?)? / 2;
            add(codes, codes / 8)
        }
        _ => Err(Error::UnsupportedQuantization),
    }
}

fn n_checked_mul(n: usize, by: usize) -> Result<usize, Error> {
    n.checked_mul(by).ok_or(Error::Overflow)
}

/// One rank's device bytes of a tensor the head split cuts (in-projection
/// parts, conv1d, A_log, dt_bias); `None`: none.
///
/// Upstream: `cuda_dense_split.zig:92  pub fn headBytes`.
///
/// # Errors
/// [`Error::UnevenHeadSplit`] for a world the heads do not split;
/// [`Error::UnexpectedTensor`] for a malformed conv1d or gate vector;
/// [`Error::Overflow`] past `u64`.
pub fn head_bytes(name: &str, e: &Entry, world: usize) -> Result<Option<u64>, Error> {
    let h = Heads::split(world)?;
    let bytes = u64_of(e.end.checked_sub(e.begin).ok_or(Error::UnexpectedTensor)?)?;
    for (class, parts) in [
        (".linear_attn", &heads_cut::DELTA_PARTS),
        (".self_attn", &heads_cut::ATTENTION_PARTS),
    ] {
        for (i, part) in parts.iter().enumerate() {
            if name.ends_with(&format!("{class}{part}.weight")) {
                if e.rank != 2
                    || (e.dtype != DType::BF16 && e.dtype != DType::F8E4M3 && e.dtype != DType::U8)
                {
                    return Ok(None);
                }
                let s = if class == ".linear_attn" {
                    heads_cut::delta(h, 0)?
                } else {
                    heads_cut::attention(h, 0)?
                };
                let dim1 = u64_of(e.dim(1))?;
                let kept = u64_of(s.ranges[i].rows())?;
                let out = match e.dtype {
                    DType::BF16 => {
                        let pad = if i == 0 {
                            u64_of(nvfp4::padded(s.n))? - u64_of(s.n)?
                        } else {
                            0
                        };
                        mul(mul(add(kept, pad)?, dim1)?, 2)?
                    }
                    DType::F8E4M3 => {
                        let pad = if i == 0 {
                            u64_of(fp8::padded(s.n))? - u64_of(s.n)?
                        } else {
                            0
                        };
                        let codes = mul(add(kept, pad)?, dim1)?;
                        add(codes, codes / 32)?
                    }
                    DType::U8 => {
                        // Per-part padding covers both equal-scale and distinct
                        // weight_scale_2 packing.
                        let codes = mul(u64_of(nvfp4::padded(s.ranges[i].rows()))?, dim1)?;
                        add(codes, codes / 8)?
                    }
                    _ => unreachable!(),
                };
                return Ok(Some(out));
            }
        }
    }
    if name.ends_with(".linear_attn.conv1d.weight") {
        let dim0 = u64_of(e.dim(0))?;
        if e.rank == 0 || e.dim(0) != Heads::FULL.conv_dim() || bytes % dim0 != 0 {
            return Err(Error::UnexpectedTensor);
        }
        return Ok(Some(mul(bytes / dim0, u64_of(h.conv_dim())?)?));
    }
    for suffix in [".linear_attn.A_log", ".linear_attn.dt_bias"] {
        if name.ends_with(suffix) {
            let dim0 = u64_of(e.dim(0))?;
            if e.rank != 1 || e.dim(0) != Heads::FULL.nv as usize || bytes % dim0 != 0 {
                return Err(Error::UnexpectedTensor);
            }
            return Ok(Some(mul(bytes / dim0, u64_of(h.nv as usize)?)?));
        }
    }
    Ok(None)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    static ENV_LOCK: Mutex<()> = Mutex::new(());

    struct EnvGuard;

    impl Drop for EnvGuard {
        fn drop(&mut self) {
            // SAFETY: every test touching the variable holds ENV_LOCK; the
            // guard restores it to unset at scope exit as upstream's defer does.
            unsafe { std::env::remove_var(NAME) };
        }
    }

    fn lock_env() -> (std::sync::MutexGuard<'static, ()>, EnvGuard) {
        let lock = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: ENV_LOCK is held and only this test module touches NAME.
        unsafe { std::env::remove_var(NAME) };
        (lock, EnvGuard)
    }

    fn set_env(value: &str) {
        // SAFETY: ENV_LOCK is held by the caller; the EnvGuard removes it.
        unsafe { std::env::set_var(NAME, value) };
    }

    /// A checkpoint of two tensors, each of one dtype: what `applies` reads
    /// (upstream `cuda_dense_split.zig:128 Fake`).
    struct Fake {
        dtypes: [DType; 2],
        present: bool,
    }

    impl TensorStore for Fake {
        fn has(&self, _name: &str) -> bool {
            self.present
        }

        fn tensor_dtype(&self, name: &str) -> Result<DType, StoreError> {
            let i = usize::from(name != DECIDERS[0]);
            Ok(self.dtypes[i])
        }
    }

    /// Mirrors `cuda_dense_split.zig:143`.
    #[test]
    fn the_dense_split_setting_is_on_unless_0_and_refuses_any_other_value() {
        assert!(setting(None).unwrap());
        assert!(setting(Some("1")).unwrap());
        assert!(!setting(Some("0")).unwrap());
        // an empty or whitespace-only value is unset, so it keeps the default on, as every other setting here does
        assert!(setting(Some("")).unwrap());
        assert!(setting(Some(" \t")).unwrap());
        assert_eq!(Err(environment::Error), setting(Some("2")));
        assert_eq!(Err(environment::Error), setting(Some("on")));
    }

    /// Mirrors `cuda_dense_split.zig:154`.
    #[test]
    fn the_dense_split_applies_at_two_ranks_to_bf16_mxfp8_and_nvfp4_layers_and_world_1_never_reads_the_setting()
     {
        let (_lock, _guard) = lock_env();
        let bf16 = Fake {
            dtypes: [DType::BF16, DType::BF16],
            present: true,
        };
        assert_eq!(applies(&bf16, 2), Ok(true));
        assert_eq!(applies(&bf16, 1), Ok(false));
        for dtype in [DType::F8E4M3, DType::U8] {
            assert_eq!(
                applies(
                    &Fake {
                        dtypes: [dtype, dtype],
                        present: true
                    },
                    2
                ),
                Ok(true)
            );
        }
        assert_eq!(
            applies(
                &Fake {
                    dtypes: [DType::BF16, DType::F8E4M3],
                    present: true
                },
                2
            ),
            Ok(true)
        );
        for dtypes in [
            [DType::U32, DType::U32],
            [DType::BF16, DType::U32],
            [DType::U32, DType::BF16],
        ] {
            assert_eq!(
                applies(
                    &Fake {
                        dtypes,
                        present: true
                    },
                    2
                ),
                Ok(false)
            );
        }
        assert_eq!(
            applies(
                &Fake {
                    dtypes: [DType::BF16, DType::BF16],
                    present: false
                },
                2
            ),
            Ok(false)
        );
        set_env("0");
        assert_eq!(applies(&bf16, 2), Ok(false));
        set_env("1");
        assert_eq!(applies(&bf16, 2), Ok(true));
        // the production reader takes the same blank-as-unset rule, so the split stays on
        set_env("");
        assert_eq!(applies(&bf16, 2), Ok(true));
        set_env(" \t");
        assert_eq!(applies(&bf16, 2), Ok(true));
        set_env("on");
        assert_eq!(applies(&bf16, 2), Err(Error::InvalidEnvironment));
        assert_eq!(applies(&bf16, 1), Ok(false));
        assert_eq!(applies_dir(Path::new("/nonexistent"), 1), Ok(false));
    }

    /// Mirrors `cuda_dense_split.zig:183`.
    #[test]
    fn every_model_layers_heads_are_whole_at_one_rank_half_each_at_two_under_the_split_and_whole_without_it()
     {
        let (_lock, _guard) = lock_env();
        let bf16 = Fake {
            dtypes: [DType::BF16, DType::BF16],
            present: true,
        };
        // the MTP head's layer loads at world 1 (cuda_prompt_load.zig loadLayerAt), so its heads are the whole layer's
        assert_eq!(heads(&bf16, 1), Ok(Heads::FULL));
        assert_eq!(heads(&bf16, 2), Ok(Heads::HALF));
        for dtype in [DType::F8E4M3, DType::U8] {
            assert_eq!(
                heads(
                    &Fake {
                        dtypes: [dtype, dtype],
                        present: true
                    },
                    2
                ),
                Ok(Heads::HALF)
            );
        }
        assert_eq!(
            heads(
                &Fake {
                    dtypes: [DType::U32, DType::U32],
                    present: true
                },
                2
            ),
            Ok(Heads::FULL)
        );
        set_env("0");
        assert_eq!(heads(&bf16, 2), Ok(Heads::FULL));
        assert_eq!(heads(&bf16, 1), Ok(Heads::FULL));
    }

    fn bf_entry(n: usize, cols: usize) -> Entry {
        Entry {
            dtype: DType::BF16,
            rank: 2,
            shape: [n, cols, 1, 1, 1],
            begin: 0,
            end: n * cols * 2,
        }
    }

    /// Mirrors `cuda_dense_split.zig:199`.
    #[test]
    fn the_head_splits_per_rank_bytes_are_stitched_parts_as_packed_once_half_the_conv_channels_half_the_gate_values()
     {
        let k = 2560;
        let root = "model.language_model.layers.0.linear_attn";
        // 5,120 + 3,072 + 24 + 24 = 8,240 rows, padded once to 8,320: the 80 pad rows go with in_proj_qkv's 5,120
        assert_eq!(
            head_bytes(
                &format!("{root}.in_proj_qkv.weight"),
                &bf_entry(10_240, k),
                2
            ),
            Ok(Some((5120 + 80) as u64 * k as u64 * 2))
        );
        assert_eq!(
            head_bytes(&format!("{root}.in_proj_z.weight"), &bf_entry(6144, k), 2),
            Ok(Some((3072 * k * 2) as u64))
        );
        assert_eq!(
            head_bytes(&format!("{root}.in_proj_b.weight"), &bf_entry(48, k), 2),
            Ok(Some((24 * k * 2) as u64))
        );
        assert_eq!(
            head_bytes(&format!("{root}.in_proj_a.weight"), &bf_entry(48, k), 2),
            Ok(Some((24 * k * 2) as u64))
        );
        let attn = "model.language_model.layers.3.self_attn";
        // 6,144 + 256 + 256 + 640 = 7,296 rows, a multiple of 128: no pad
        assert_eq!(
            head_bytes(&format!("{attn}.q_proj.weight"), &bf_entry(12_288, k), 2),
            Ok(Some((6144 * k * 2) as u64))
        );
        assert_eq!(
            head_bytes(&format!("{attn}.k_proj.weight"), &bf_entry(512, k), 2),
            Ok(Some((256 * k * 2) as u64))
        );
        assert_eq!(
            head_bytes(&format!("{attn}.v_proj.weight"), &bf_entry(512, k), 2),
            Ok(Some((256 * k * 2) as u64))
        );
        assert_eq!(
            head_bytes(
                &format!("{attn}.indexer.index_qk_proj.weight"),
                &bf_entry(640, k),
                2
            ),
            Ok(Some((640 * k * 2) as u64))
        );
        let conv = Entry {
            dtype: DType::BF16,
            rank: 3,
            shape: [10_240, 1, 4, 1, 1],
            begin: 0,
            end: 10_240 * 4 * 2,
        };
        assert_eq!(
            head_bytes(&format!("{root}.conv1d.weight"), &conv, 2),
            Ok(Some(5120 * 4 * 2))
        );
        let gates = Entry {
            dtype: DType::F32,
            rank: 1,
            shape: [48, 1, 1, 1, 1],
            begin: 0,
            end: 48 * 4,
        };
        assert_eq!(
            head_bytes(&format!("{root}.A_log"), &gates, 2),
            Ok(Some(24 * 4))
        );
        assert_eq!(
            head_bytes(&format!("{root}.dt_bias"), &gates, 2),
            Ok(Some(24 * 4))
        );
        // at one rank every share is the whole tensor
        assert_eq!(
            head_bytes(&format!("{root}.conv1d.weight"), &conv, 1),
            Ok(Some(10_240 * 4 * 2))
        );
        assert_eq!(
            head_bytes(&format!("{root}.A_log"), &gates, 1),
            Ok(Some(48 * 4))
        );
        // whole on both ranks, or affine: not the head split's to price
        for name in [
            format!("{root}.norm.weight"),
            format!("{attn}.q_norm.weight"),
            format!("{attn}.indexer.k_layernorm.weight"),
            format!("{attn}.o_proj.weight"),
            format!("{root}.out_proj.weight"),
        ] {
            assert_eq!(head_bytes(&name, &bf_entry(256, k), 2), Ok(None));
        }
        let fp8 = Entry {
            dtype: DType::F8E4M3,
            rank: 2,
            shape: [10_240, k, 1, 1, 1],
            begin: 0,
            end: 10_240 * k,
        };
        assert_eq!(
            head_bytes(&format!("{root}.in_proj_qkv.weight"), &fp8, 2),
            Ok(Some((5120 + 80) as u64 * k as u64 * 33 / 32))
        );
        let fp4 = Entry {
            dtype: DType::U8,
            rank: 2,
            shape: [10_240, k / 2, 1, 1, 1],
            begin: 0,
            end: 10_240 * (k / 2),
        };
        assert_eq!(
            head_bytes(&format!("{root}.in_proj_qkv.weight"), &fp4, 2),
            Ok(Some((5120 * (k / 2) * 9 / 8) as u64))
        );
        let fp4_b = Entry {
            dtype: DType::U8,
            rank: 2,
            shape: [48, k / 2, 1, 1, 1],
            begin: 0,
            end: 48 * (k / 2),
        };
        assert_eq!(
            head_bytes(&format!("{root}.in_proj_b.weight"), &fp4_b, 2),
            Ok(Some((128 * (k / 2) * 9 / 8) as u64))
        );
        let mut affine = bf_entry(10_240, k / 8);
        affine.dtype = DType::U32;
        assert_eq!(
            head_bytes(&format!("{root}.in_proj_qkv.weight"), &affine, 2),
            Ok(None)
        );
        assert_eq!(
            head_bytes(&format!("{root}.conv1d.weight"), &bf_entry(64, 4), 2),
            Err(Error::UnexpectedTensor)
        );
        assert_eq!(
            head_bytes(&format!("{root}.A_log"), &gates, 3),
            Err(Error::UnevenHeadSplit)
        );
    }

    /// Mirrors `cuda_dense_split.zig:242`.
    #[test]
    fn the_split_cuts_output_rows_for_mixer_and_shared_projections() {
        assert_eq!(
            axis_of("model.language_model.layers.0.linear_attn.out_proj.weight"),
            Some(Axis::Rows)
        );
        assert_eq!(
            axis_of("model.language_model.layers.3.self_attn.o_proj.weight"),
            Some(Axis::Rows)
        );
        assert_eq!(
            axis_of("model.language_model.layers.0.linear_attn.in_proj_qkv.weight"),
            None
        );
        assert_eq!(
            axis_of("model.language_model.layers.0.linear_attn.out_proj.weight_scale"),
            None
        );
        assert_eq!(
            axis_of("model.language_model.layers.0.mlp.gate.weight"),
            None
        );
        assert_eq!(
            resident_bytes(2560, 6144, Axis::Rows, 2),
            Ok(1280 * 6144 * 2)
        );
        for name in ["gate_proj", "up_proj", "down_proj"] {
            assert_eq!(
                axis_of(&format!(
                    "model.language_model.layers.0.mlp.shared_expert.{name}.weight"
                )),
                Some(Axis::Rows)
            );
        }
        assert_eq!(resident_bytes(640, 2560, Axis::Rows, 2), Ok(384 * 2560 * 2));
        assert_eq!(resident_bytes(2560, 640, Axis::Cols, 2), Ok(2560 * 320 * 2));
        assert_eq!(
            resident_bytes(2560, 6144, Axis::Cols, 1),
            Ok(2560 * 6144 * 2)
        );
        assert_eq!(
            resident_bytes(640, 2560, Axis::Rows, 3),
            Err(Error::UnevenExpertSplit)
        );
        assert_eq!(
            resident_bytes(2560, 6144, Axis::Cols, 0),
            Err(Error::UnevenExpertSplit)
        );
    }
}
