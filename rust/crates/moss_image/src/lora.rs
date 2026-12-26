//! MOSS-Image runtime LoRAs, never merged: core.runtime_lora checks each
//! adapter, the GPU adds it per projection.
//!
//! Port of `zig/src/families/moss_image/lora.zig` (564 lines): the host half
//! — the adapter choice, safe file names, the folder and cache-budget
//! environment defaults, the base projection identity, the exact bf16 factor
//! pieces, the fp32 scale gate, the refusal mapping and the LRU victim walk.
//! The CUDA `Bank`/`Factor` device buffers, cublasLt plans and the adapter
//! file reader ride the CUDA loader tranche.

use crate::host;
use std::collections::HashMap;
use tensorfold_core::runtime_lora::{self as rl, BaseIdentity};

/// A request's choice: an adapter's name in the folder and the strength it
/// runs at (upstream `lora.zig:15 Pick`).
#[derive(Clone, Debug, PartialEq)]
pub struct Pick {
    pub name: String,
    pub scale: f32,
}

/// A projection a LoRA may target: dotted name, weight and bias (0: none) on
/// the device, n out, k in, its stored bytes (upstream `lora.zig:18 Target`).
#[derive(Clone, Copy, Debug)]
pub struct Target<'a> {
    pub module: &'a str,
    pub w: u64,
    pub bias: u64,
    pub n: usize,
    pub k: usize,
    pub bytes: &'a [u8],
}

/// The refusals and host errors this host half maps (upstream's `Refusal`
/// error set plus the raw host errors the tests raise).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    LoraNotFound,
    LoraCacheFull,
    LoraUnreadable,
    LoraKeys,
    LoraMissingFactor,
    LoraModules,
    LoraScaleOverflow,
    BadAlpha,
    BadLoraName,
    BadLoraScale,
    DuplicateFactor,
    EmptyAdapter,
    InexactAdapterFactor,
    InvalidAdapterConfig,
    InvalidAlpha,
    InvalidRank,
    InvalidTargetModules,
    MalformedAdapterName,
    MismatchedTensorShape,
    MissingFactor,
    MissingTargetFactors,
    NonFiniteAdapter,
    TargetModuleNotAllowed,
    UnsupportedAdapterDType,
    UnsupportedAdapterType,
    UnsupportedLoRAVariant,
    UnsupportedTargetModules,
    UntargetedModule,
    OutOfMemory,
    SyntaxError,
    AccessDenied,
    InvalidEnvironment,
}

impl Error {
    fn name(self) -> &'static str {
        match self {
            Error::LoraNotFound => "LoraNotFound",
            Error::LoraCacheFull => "LoraCacheFull",
            Error::LoraUnreadable => "LoraUnreadable",
            Error::LoraKeys => "LoraKeys",
            Error::LoraMissingFactor => "LoraMissingFactor",
            Error::LoraModules => "LoraModules",
            Error::LoraScaleOverflow => "LoraScaleOverflow",
            Error::BadAlpha => "BadAlpha",
            Error::BadLoraName => "BadLoraName",
            Error::BadLoraScale => "BadLoraScale",
            Error::DuplicateFactor => "DuplicateFactor",
            Error::EmptyAdapter => "EmptyAdapter",
            Error::InexactAdapterFactor => "InexactAdapterFactor",
            Error::InvalidAdapterConfig => "InvalidAdapterConfig",
            Error::InvalidAlpha => "InvalidAlpha",
            Error::InvalidRank => "InvalidRank",
            Error::InvalidTargetModules => "InvalidTargetModules",
            Error::MalformedAdapterName => "MalformedAdapterName",
            Error::MismatchedTensorShape => "MismatchedTensorShape",
            Error::MissingFactor => "MissingFactor",
            Error::MissingTargetFactors => "MissingTargetFactors",
            Error::NonFiniteAdapter => "NonFiniteAdapter",
            Error::TargetModuleNotAllowed => "TargetModuleNotAllowed",
            Error::UnsupportedAdapterDType => "UnsupportedAdapterDType",
            Error::UnsupportedAdapterType => "UnsupportedAdapterType",
            Error::UnsupportedLoRAVariant => "UnsupportedLoRAVariant",
            Error::UnsupportedTargetModules => "UnsupportedTargetModules",
            Error::UntargetedModule => "UntargetedModule",
            Error::OutOfMemory => "OutOfMemory",
            Error::SyntaxError => "SyntaxError",
            Error::AccessDenied => "AccessDenied",
            Error::InvalidEnvironment => "InvalidEnvironment",
        }
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

impl std::error::Error for Error {}

/// Whether `e` is one of `Refusal`'s.
///
/// Upstream: `lora.zig:76  pub fn isRefusal`.
pub fn is_refusal(e: Error) -> bool {
    !matches!(
        e,
        Error::OutOfMemory
            | Error::SyntaxError
            | Error::AccessDenied
            | Error::InvalidEnvironment
    )
}

/// A host-side read or check failure as a refusal (out of memory kept as it
/// is): an unnamed one is LoraUnreadable.
///
/// Upstream: `lora.zig:82  fn refusal`.
pub fn refusal(e: Error) -> Error {
    if e == Error::OutOfMemory || is_refusal(e) {
        e
    } else {
        Error::LoraUnreadable
    }
}

/// `v` as a GEMM's fp32 scale (rounded once), refused past fp32's range,
/// where even zero factors would give NaN.
///
/// Upstream: `lora.zig:88  fn fp32Scale`.
pub fn fp32_scale(v: f64) -> Result<f32, Error> {
    let s = v as f32;
    if s.is_finite() {
        Ok(s)
    } else {
        Err(Error::LoraScaleOverflow)
    }
}

const MAX_PARTS: usize = 3;

/// `v` as bf16 pieces summing to it exactly, each cut toward zero (stays
/// finite); None if not held or subnormal.
///
/// Upstream: `lora.zig:95  fn cut`.
pub fn cut(v: f32) -> Option<[u16; MAX_PARTS]> {
    let mut rest = v;
    let mut out = [0u16; MAX_PARTS];
    for p in &mut out {
        *p = (rest.to_bits() >> 16) as u16;
        if *p & 0x7F80 == 0 && *p & 0x7F != 0 {
            return None;
        }
        // the bits below the cut: exact in f32
        rest -= host::widen(*p);
    }
    if rest == 0.0 { Some(out) } else { None }
}

/// A's values as bf16 pieces [parts, len] summing to them exactly.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Pieces {
    pub halves: Vec<u16>,
    pub parts: usize,
}

/// A's values (from the file, finite: core.runtime_lora checked) as bf16
/// pieces [parts, len] summing to them exactly.
///
/// Upstream: `lora.zig:112  fn pieces`.
pub fn pieces(values: &[f32]) -> Result<Pieces, Error> {
    let mut all = vec![0u16; MAX_PARTS * values.len()];
    let mut parts: usize = 1;
    for (i, &v) in values.iter().enumerate() {
        let p = cut(v).ok_or(Error::InexactAdapterFactor)?;
        for (j, &h) in p.iter().enumerate() {
            all[j * values.len() + i] = h;
            if h & 0x7FFF != 0 {
                parts = parts.max(j + 1);
            }
        }
    }
    all.truncate(parts * values.len());
    Ok(Pieces {
        halves: all,
        parts,
    })
}

fn env_path(value: &str) -> Result<&str, Error> {
    if value.bytes().any(|b| b < 0x20 || b == 0x7F) {
        return Err(Error::InvalidEnvironment);
    }
    Ok(value)
}

/// The LoRA folder from the environment value (`None` unset): `$TF_LORA_DIR`,
/// else `<checkpoint>/loras`.
///
/// Upstream: `lora.zig:131  pub fn folder`.
pub fn folder_with(checkpoint: &str, env_value: Option<&str>) -> Result<String, Error> {
    match env_value {
        Some(dir) => Ok(env_path(dir)?.to_string()),
        None => Ok(std::path::Path::new(checkpoint)
            .join("loras")
            .to_string_lossy()
            .into_owned()),
    }
}

/// The LoRA folder: `$TF_LORA_DIR`, else `<checkpoint>/loras`.
///
/// Upstream: `lora.zig:131  pub fn folder`.
pub fn folder(checkpoint: &str) -> Result<String, Error> {
    let raw = std::env::var("TF_LORA_DIR").ok();
    folder_with(checkpoint, raw.as_deref())
}

/// What cached adapters may hold on the device from `TF_LORA_CACHE_MIB`'s
/// value: unset or blank is 4096 MiB, a set count as given, 0 refused.
///
/// Upstream: `lora.zig:121  pub fn cacheBytes`.
pub fn cache_bytes_from(raw: Option<&str>) -> Result<usize, Error> {
    let value = raw.map(str::trim).unwrap_or("");
    let count: usize = if value.is_empty() {
        4096
    } else {
        value.parse().map_err(|_| Error::InvalidEnvironment)?
    };
    if count == 0 {
        return Err(Error::InvalidEnvironment);
    }
    count
        .checked_mul(1 << 20)
        .ok_or(Error::InvalidEnvironment)
}

/// What cached adapters may hold on the device: `$TF_LORA_CACHE_MIB`, else
/// 4096 MiB.
///
/// Upstream: `lora.zig:121  pub fn cacheBytes`.
pub fn cache_bytes() -> Result<usize, Error> {
    let raw = std::env::var("TF_LORA_CACHE_MIB").ok();
    cache_bytes_from(raw.as_deref())
}

/// Whether `name` is a safe file name in the folder: letters, digits, '.',
/// '_' and '-', no leading dot.
///
/// Upstream: `lora.zig:137  pub fn validName`.
pub fn valid_name(name: &str) -> bool {
    if name.is_empty() || name.len() > 128 || name.starts_with('.') {
        return false;
    }
    name.bytes().all(|c| {
        c.is_ascii_alphanumeric() || c == b'.' || c == b'_' || c == b'-'
    })
}

/// How many bytes from each end of a projection's weight the base identity
/// reads.
const SAMPLE_BYTES: usize = 4096;

/// Names, shapes and both ends of each weight's bytes; the middle is not
/// read.
///
/// Upstream: `lora.zig:148  fn baseIdentity`.
pub fn base_identity(
    shapes: &[rl::Target<'_>],
    targets: &HashMap<String, Target<'_>>,
) -> BaseIdentity {
    let mut h = tensorfold_core::runtime_sha256::Hash::init(
        tensorfold_core::runtime_sha256::Backend::Software,
    );
    h.update(b"tensorfold.moss_image.projections.v2\0");
    for s in shapes {
        let bytes = targets
            .get(s.module)
            .expect("the shapes name the targets' modules")
            .bytes;
        let mut w = [0u8; 24];
        w[0..8].copy_from_slice(&(s.n as u64).to_le_bytes());
        w[8..16].copy_from_slice(&(s.k as u64).to_le_bytes());
        w[16..24].copy_from_slice(&(bytes.len() as u64).to_le_bytes());
        h.update(s.module.as_bytes());
        h.update(b"\0BF16\0");
        h.update(&w);
        let n = SAMPLE_BYTES.min(bytes.len());
        h.update(&bytes[..n]);
        h.update(&bytes[bytes.len() - n..]);
    }
    BaseIdentity::from_digest(h.final_result())
}

/// One cached adapter's host-visible cache state (the device factor bank is
/// the CUDA tranche's).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Adapter {
    pub used: u64,
}

/// The least recently picked of `adapters` that the request at `tick`
/// doesn't pick, if any.
///
/// Upstream: `lora.zig:127  fn victim`.
pub fn victim(adapters: &[Adapter], tick: u64) -> Option<usize> {
    let mut best: Option<usize> = None;
    for (i, ad) in adapters.iter().enumerate() {
        if ad.used != tick
            && (best.is_none() || ad.used < adapters[best.expect("best exists")].used)
        {
            best = Some(i);
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;
    use tensorfold_core::runtime_lora::{Storage, Target as RlTarget};
    use tensorfold_safetensors::DType;

    /// Upstream: `lora.zig:437`.
    #[test]
    fn env_defaults_tf_lora_dir_unset_reads_checkpoint_loras_a_set_folder_as_given_control_characters_refused()
    {
        let default = folder_with("/fixture/moss", None).unwrap();
        let want = std::path::Path::new("/fixture/moss")
            .join("loras")
            .to_string_lossy()
            .into_owned();
        assert_eq!(want, default);
        let given = folder_with("/fixture/moss", Some("/fixture/my loras")).unwrap();
        assert_eq!("/fixture/my loras", given);
        assert_eq!(
            Err(Error::InvalidEnvironment),
            folder_with("/fixture/moss", Some("/fixture/two\nlines"))
        );
    }

    /// Upstream: `lora.zig:462`.
    #[test]
    fn env_defaults_tf_lora_cache_mib_unset_or_blank_is_4096_mib_a_set_count_as_given_0_refused() {
        assert_eq!(4096 << 20, cache_bytes_from(None).unwrap());
        assert_eq!(4096 << 20, cache_bytes_from(Some("")).unwrap());
        assert_eq!(1500 << 20, cache_bytes_from(Some("1500")).unwrap());
        assert_eq!(Err(Error::InvalidEnvironment), cache_bytes_from(Some("0")));
    }

    fn identity_of(weights: &[u8], n: usize, k: usize) -> [u8; 32] {
        let shapes = [RlTarget {
            module: "layers.0.proj.q",
            n,
            k,
            rank: 0,
            storage: Storage::Dense(DType::BF16),
        }];
        let mut targets = HashMap::new();
        targets.insert(
            "layers.0.proj.q".to_string(),
            Target {
                module: "layers.0.proj.q",
                w: 1,
                bias: 0,
                n,
                k,
                bytes: weights,
            },
        );
        base_identity(&shapes, &targets).digest
    }

    /// Upstream: `lora.zig:483`.
    #[test]
    fn base_identity_names_shapes_and_both_ends_of_each_weights_bytes_the_middle_is_not_read() {
        let mut weights = vec![1u8; 3 * SAMPLE_BYTES];
        let first = identity_of(&weights, 48, 128);
        weights[SAMPLE_BYTES + 7] = 2;
        assert_eq!(first, identity_of(&weights, 48, 128));
        weights[3] = 2;
        let head = identity_of(&weights, 48, 128);
        assert_ne!(first, head);
        let last = weights.len() - 1;
        weights[last] = 2;
        assert_ne!(head, identity_of(&weights, 48, 128));
        assert_ne!(
            identity_of(&weights, 48, 128),
            identity_of(&weights, 96, 64)
        );
    }

    /// Upstream: `lora.zig:504`.
    #[test]
    fn a_pieces_bf16_pieces_sum_to_the_f32_or_f16_value_exactly_finite_past_bf16s_largest_subnormal_tails_refused()
    {
        let sum = |p: [u16; MAX_PARTS]| {
            // largest first, as the GEMMs add them; each partial sum is exact
            host::widen(p[0]) + host::widen(p[1]) + host::widen(p[2])
        };
        // bf16 values take one piece
        assert_eq!(Some([0x3F80, 0, 0]), cut(1.0));
        // f16's 1 + 2^-10 needs two; bf16 rounding would give 1
        let f16v: f32 = 1.0 + 1.0 / 1024.0;
        let two = cut(f16v).unwrap();
        assert!(two[1] != 0 && two[2] == 0);
        assert_eq!(f16v, sum(two));
        // f32's largest and a neighbour: bf16 rounding makes both infinite,
        // the pieces stay finite and exact
        for bits in [0x7F7F_FFFFu32, 0x7F7F_FF00, 0xFF7F_FFFF] {
            let v = f32::from_bits(bits);
            assert!(host::widen(host::bf16(v)).is_infinite());
            let p = cut(v).unwrap();
            for h in p {
                assert!(host::widen(h).is_finite());
            }
            assert_eq!(v, sum(p));
        }
        // seeded f32 values over a wide range, and the cancellation a +
        // (-a') that bf16 rounding loses
        let mut state = 0x5069_6563u64;
        let mut next = || {
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        };
        for _ in 0..100_000 {
            let u = next();
            let f = ((u >> 11) as f64) / (1u64 << 53) as f64 * 2.0 - 1.0;
            let e = -90 + (next() % 191) as i32;
            let v: f32 = (f * 2f64.powi(e)) as f32;
            assert_eq!(v, sum(cut(v).unwrap()));
        }
        let a: f32 = 1.0 + 1.0 / 4096.0;
        assert_eq!(1.0 / 4096.0, sum(cut(a).unwrap()) - sum(cut(1.0).unwrap()));
        assert_eq!(0.0, host::round(a) - 1.0);
        // a subnormal piece (below bf16's smallest step, or one the GPU might
        // flush) is refused, not rounded
        assert_eq!(None, cut(f32::from_bits(0x0000_0001)));
        assert_eq!(None, cut(f32::from_bits(0x0001_0000)));
        assert_eq!(Some([0x8000, 0, 0]), cut(-0.0));
    }

    /// Upstream: `lora.zig:541`.
    #[test]
    fn refusal_a_host_side_failure_fails_the_request_alone_out_of_memory_stays_itself() {
        assert_eq!(Error::LoraUnreadable, refusal(Error::SyntaxError));
        assert_eq!(Error::LoraUnreadable, refusal(Error::AccessDenied));
        assert_eq!(
            Error::MismatchedTensorShape,
            refusal(Error::MismatchedTensorShape)
        );
        assert_eq!(Error::OutOfMemory, refusal(Error::OutOfMemory));
        assert!(is_refusal(Error::LoraUnreadable) && !is_refusal(Error::OutOfMemory));
    }

    /// Upstream: `lora.zig:549`.
    #[test]
    fn scales_alpha_rank_and_its_product_with_a_strength_are_refused_past_fp32s_range_exact_up_to_it() {
        let max = f32::MAX;
        assert_eq!(max, fp32_scale(f64::from(max)).unwrap());
        for v in [
            1e39f64,
            f64::from(max) * 2.0,
            -f64::from(max) * 2.0,
        ] {
            assert_eq!(Err(Error::LoraScaleOverflow), fp32_scale(v));
        }
    }

    /// Upstream: `lora.zig:555`.
    #[test]
    fn cache_the_least_recently_picked_adapter_goes_first_never_one_the_current_request_picks() {
        let mut ads = [
            Adapter { used: 4 },
            Adapter { used: 2 },
            Adapter { used: 5 },
        ];
        assert_eq!(Some(1), victim(&ads, 5));
        ads[1].used = 5;
        assert_eq!(Some(0), victim(&ads, 5));
        ads[0].used = 5;
        assert_eq!(None, victim(&ads, 5));
        assert_eq!(None, victim(&[], 1));
    }
}
