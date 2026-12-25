//! Curated catalog of runtime TF_* performance knobs classified by
//! bit-exactness safety for per-device autotuning.
//!
//! Port of `zig/src/platform/tune_catalog.zig` (184 lines).

use crate::environment::rule;
use crate::environment_read::parse;

/// Whether a knob's values preserve bit-exact output.
///
/// Upstream: `tune_catalog.zig:7  pub const ExactnessClass`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExactnessClass {
    OrderPreserving,
    OrderAffecting,
}

impl ExactnessClass {
    /// Upstream: `tune_catalog.zig:11  label` — `@tagName`.
    pub fn label(self) -> &'static str {
        match self {
            ExactnessClass::OrderPreserving => "order_preserving",
            ExactnessClass::OrderAffecting => "order_affecting",
        }
    }
}

/// The backends a knob applies to.
///
/// Upstream: `tune_catalog.zig:17  pub const BackendScope`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BackendScope {
    Cuda,
    Metal,
    Hip,
    All,
}

impl BackendScope {
    /// Upstream: `tune_catalog.zig:23  label` — `@tagName`.
    pub fn label(self) -> &'static str {
        match self {
            BackendScope::Cuda => "cuda",
            BackendScope::Metal => "metal",
            BackendScope::Hip => "hip",
            BackendScope::All => "all",
        }
    }
}

/// One cataloged performance knob.
///
/// Upstream: `tune_catalog.zig:30  pub const Knob`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Knob {
    pub name: &'static str,
    pub exactness: ExactnessClass,
    pub backend: BackendScope,
    pub candidates: &'static [&'static str],
    pub summary: &'static str,
}

/// Why an override was refused.
///
/// Upstream: `tune_catalog.zig:38  pub const OverrideValidationError`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OverrideValidationError {
    UnknownKnob,
    OrderAffectingBlocked,
    InvalidCandidateValue,
    InvalidEnvironmentValue,
}

impl OverrideValidationError {
    pub fn as_str(self) -> &'static str {
        match self {
            OverrideValidationError::UnknownKnob => "UnknownKnob",
            OverrideValidationError::OrderAffectingBlocked => "OrderAffectingBlocked",
            OverrideValidationError::InvalidCandidateValue => "InvalidCandidateValue",
            OverrideValidationError::InvalidEnvironmentValue => "InvalidEnvironmentValue",
        }
    }
}

impl std::fmt::Display for OverrideValidationError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl std::error::Error for OverrideValidationError {}

const FLAG_CANDIDATES: &[&str] = &["0", "1"];

/// Performance-relevant TF_* runtime knobs validated against
/// `platform/environment.zig`.
///
/// Upstream: `tune_catalog.zig:56  pub const knobs`.
pub static KNOBS: &[Knob] = &[
    Knob {
        name: "TF_CUDA_SCHED",
        exactness: ExactnessClass::OrderPreserving,
        backend: BackendScope::Cuda,
        candidates: &["auto", "spin", "yield", "blocking"],
        summary: "Host synchronization wait policy for CUDA streams",
    },
    Knob {
        name: "TF_QWEN_PDL",
        exactness: ExactnessClass::OrderPreserving,
        backend: BackendScope::Cuda,
        candidates: FLAG_CANDIDATES,
        summary: "Programmatic dependent launch overlap on Qwen CUDA lanes",
    },
    Knob {
        name: "TF_QWEN_DECODE_W2",
        exactness: ExactnessClass::OrderPreserving,
        backend: BackendScope::Cuda,
        candidates: FLAG_CANDIDATES,
        summary: "Warp-per-tile FP8 decode attention launch geometry",
    },
    Knob {
        name: "TF_QWEN_PROMPT_SPLITK",
        exactness: ExactnessClass::OrderPreserving,
        backend: BackendScope::Cuda,
        candidates: FLAG_CANDIDATES,
        summary: "Split-K SM distribution for short FP8 prompt chunks",
    },
    Knob {
        name: "TF_QWEN_PROMPT_COOP",
        exactness: ExactnessClass::OrderPreserving,
        backend: BackendScope::Cuda,
        candidates: FLAG_CANDIDATES,
        summary: "Cooperative warp sharing for medium FP8 prompt chunks",
    },
    Knob {
        name: "TF_QWEN_INT8_TILES",
        exactness: ExactnessClass::OrderPreserving,
        backend: BackendScope::Cuda,
        candidates: FLAG_CANDIDATES,
        summary: "Smaller int8 prompt GEMM tile grid for low-occupancy shapes",
    },
    Knob {
        name: "TF_QWEN_LAZY_SAVE",
        exactness: ExactnessClass::OrderPreserving,
        backend: BackendScope::Cuda,
        candidates: FLAG_CANDIDATES,
        summary: "Deferred prompt-state KV copy until cache overwrite",
    },
    Knob {
        name: "TF_QWEN_KV_SNAPSHOT_GPU",
        exactness: ExactnessClass::OrderPreserving,
        backend: BackendScope::Cuda,
        candidates: FLAG_CANDIDATES,
        summary: "Keep shared-prefix KV snapshots resident on device",
    },
    Knob {
        name: "TF_GLM_GRAPHS",
        exactness: ExactnessClass::OrderPreserving,
        backend: BackendScope::Cuda,
        candidates: FLAG_CANDIDATES,
        summary: "CUDA graph replay for GLM verify windows",
    },
    Knob {
        name: "TF_GLM_PDL",
        exactness: ExactnessClass::OrderPreserving,
        backend: BackendScope::Cuda,
        candidates: FLAG_CANDIDATES,
        summary: "Programmatic dependent launches on GLM CUDA forward",
    },
    Knob {
        name: "TF_GLM_HOST_CACHE",
        exactness: ExactnessClass::OrderPreserving,
        backend: BackendScope::Cuda,
        candidates: FLAG_CANDIDATES,
        summary: "Pinned host memory cache for GLM prompt states",
    },
    Knob {
        name: "TF_DFLASH_GRAPH",
        exactness: ExactnessClass::OrderPreserving,
        backend: BackendScope::Cuda,
        candidates: FLAG_CANDIDATES,
        summary: "CUDA graph replay for DFlash2 holds and live absorbs",
    },
    Knob {
        name: "TF_HY4_DFLY_GRAPH",
        exactness: ExactnessClass::OrderPreserving,
        backend: BackendScope::Cuda,
        candidates: FLAG_CANDIDATES,
        summary: "CUDA graph replay for DFly2 draft steps",
    },
    Knob {
        name: "TF_HY4_SWA_GRAPH",
        exactness: ExactnessClass::OrderPreserving,
        backend: BackendScope::Cuda,
        candidates: FLAG_CANDIDATES,
        summary: "CUDA graph replay for sliding-window decode layers",
    },
    Knob {
        name: "TF_MINIMAX_GRAPHS",
        exactness: ExactnessClass::OrderPreserving,
        backend: BackendScope::Cuda,
        candidates: FLAG_CANDIDATES,
        summary: "CUDA graph replay for one-stream decode verify windows",
    },
    Knob {
        name: "TF_FLASHNEXT_WINDOW_GRAPH",
        exactness: ExactnessClass::OrderPreserving,
        backend: BackendScope::Cuda,
        candidates: FLAG_CANDIDATES,
        summary: "CUDA graph replay for Flash Next verify windows",
    },
    Knob {
        name: "TF_FLASHNEXT_DECODE_GRAPH",
        exactness: ExactnessClass::OrderPreserving,
        backend: BackendScope::Cuda,
        candidates: FLAG_CANDIDATES,
        summary: "CUDA graph replay for Flash Next decode steps",
    },
    Knob {
        name: "TF_FLASHNEXT_WARM_AHEAD",
        exactness: ExactnessClass::OrderPreserving,
        backend: BackendScope::Cuda,
        candidates: FLAG_CANDIDATES,
        summary: "Prefetch Flash Next weights ahead of active pass",
    },
    Knob {
        name: "TF_DSV41_GRAPHS",
        exactness: ExactnessClass::OrderPreserving,
        backend: BackendScope::Cuda,
        candidates: FLAG_CANDIDATES,
        summary: "CUDA graph replay for DeepSeek-V4.1 decode passes",
    },
    Knob {
        name: "TF_DSV41_ENGRAM_PREFETCH",
        exactness: ExactnessClass::OrderPreserving,
        backend: BackendScope::Cuda,
        candidates: FLAG_CANDIDATES,
        summary: "Overlap DeepSeek-V4.1 Engram prefetch with execution",
    },
    Knob {
        name: "TF_DSV41_PREFETCH_AHEAD",
        exactness: ExactnessClass::OrderPreserving,
        backend: BackendScope::Cuda,
        candidates: FLAG_CANDIDATES,
        summary: "Async lookahead prefetch in DeepSeek-V4.1 forward",
    },
    Knob {
        name: "TF_NVFP4_DECODE_WARPS",
        exactness: ExactnessClass::OrderPreserving,
        backend: BackendScope::Cuda,
        candidates: &["1", "4"],
        summary: "NVFP4 decode launch warp geometry",
    },
    Knob {
        name: "TF_Q35_GROUP_PROJ",
        exactness: ExactnessClass::OrderPreserving,
        backend: BackendScope::Cuda,
        candidates: FLAG_CANDIDATES,
        summary: "Group same-input ModelOpt decode projections in one launch",
    },
    Knob {
        name: "TF_QWEN35_CHUNK_SOLO",
        exactness: ExactnessClass::OrderPreserving,
        backend: BackendScope::Cuda,
        candidates: &["4096", "8192"],
        summary: "Solo prompt pass chunk rows for Qwen3.5",
    },
    Knob {
        name: "TF_METAL4",
        exactness: ExactnessClass::OrderPreserving,
        backend: BackendScope::Metal,
        candidates: FLAG_CANDIDATES,
        summary: "Use Metal 4 command queues where supported",
    },
    Knob {
        name: "TF_FN_GX_GATEUP_MB2",
        exactness: ExactnessClass::OrderPreserving,
        backend: BackendScope::Metal,
        candidates: FLAG_CANDIDATES,
        summary: "Grouped gate/up dual-row decode with identical output bits",
    },
    Knob {
        name: "TF_FN_GX_SHARED",
        exactness: ExactnessClass::OrderPreserving,
        backend: BackendScope::Metal,
        candidates: FLAG_CANDIDATES,
        summary: "Grouped shared-round expert kernel preserving per-row bits",
    },
    Knob {
        name: "TF_FN_SSD_FORECAST",
        exactness: ExactnessClass::OrderPreserving,
        backend: BackendScope::Metal,
        candidates: &["0", "1", "2"],
        summary: "SSD read-ahead forecast policy for Flash Next",
    },
    Knob {
        name: "TF_INKLING2_BATCH_RESET",
        exactness: ExactnessClass::OrderPreserving,
        backend: BackendScope::Metal,
        candidates: FLAG_CANDIDATES,
        summary: "Batch reset bank copies without changing arithmetic",
    },
    Knob {
        name: "TF_INKLING2_PREFILL_CHUNKS",
        exactness: ExactnessClass::OrderPreserving,
        backend: BackendScope::Metal,
        candidates: FLAG_CANDIDATES,
        summary: "Skip undrawn prompt logits and defer host waits",
    },
    Knob {
        name: "TF_Q27_DFLASH_ABSORB_BATCH",
        exactness: ExactnessClass::OrderPreserving,
        backend: BackendScope::Metal,
        candidates: FLAG_CANDIDATES,
        summary: "Batch shared-round DFlash2 tap absorption across streams",
    },
    Knob {
        name: "TF_QWEN27_JOIN",
        exactness: ExactnessClass::OrderPreserving,
        backend: BackendScope::Metal,
        candidates: FLAG_CANDIDATES,
        summary: "Run decode-tail rows in pairs on Metal",
    },
    Knob {
        name: "TF_LOAD_PREFETCH",
        exactness: ExactnessClass::OrderPreserving,
        backend: BackendScope::All,
        candidates: &["0", "2", "4", "8"],
        summary: "Checkpoint loader reader-thread prefetch concurrency",
    },
    Knob {
        name: "TF_FLASHNEXT_LOAD_THREADS",
        exactness: ExactnessClass::OrderPreserving,
        backend: BackendScope::All,
        candidates: &["2", "4", "8", "16"],
        summary: "NVFP4 checkpoint loading worker thread count",
    },
    Knob {
        name: "TF_FLASHNEXT_PLE_IO",
        exactness: ExactnessClass::OrderPreserving,
        backend: BackendScope::All,
        candidates: &["mmap", "pread"],
        summary: "File I/O mechanism for PLE table reads",
    },
    Knob {
        name: "TF_CACHE_EVICT",
        exactness: ExactnessClass::OrderPreserving,
        backend: BackendScope::All,
        candidates: &["main", "decayed_resume"],
        summary: "RAM prompt-snapshot eviction policy",
    },
    Knob {
        name: "TF_GLM_VISION_FUSED",
        exactness: ExactnessClass::OrderAffecting,
        backend: BackendScope::Cuda,
        candidates: FLAG_CANDIDATES,
        summary: "Fused vision attention alters reduction order vs cuBLASLt",
    },
    Knob {
        name: "TF_PROMPT_ROWS",
        exactness: ExactnessClass::OrderAffecting,
        backend: BackendScope::Metal,
        candidates: &["256", "512", "1024", "2048"],
        summary: "Prompt frame row geometry can change reduction order",
    },
    Knob {
        name: "TF_DSV41_ROWS_CAP",
        exactness: ExactnessClass::OrderAffecting,
        backend: BackendScope::Cuda,
        candidates: &["8", "16", "32", "64"],
        summary: "Forward bucket row cap changes batching arithmetic",
    },
    Knob {
        name: "TF_Q27_GEMM",
        exactness: ExactnessClass::OrderAffecting,
        backend: BackendScope::Cuda,
        candidates: &["narrow"],
        summary: "Narrow GEMM tiling alters accumulation order",
    },
    Knob {
        name: "TF_ANE_COLUMNS",
        exactness: ExactnessClass::OrderAffecting,
        backend: BackendScope::Metal,
        candidates: &["0", "64", "128"],
        summary: "FP16 Neural Engine prompt offload changes precision",
    },
];

/// The cataloged knob named `name`, or none.
///
/// Upstream: `tune_catalog.zig:117  pub fn find`.
pub fn find(name: &str) -> Option<&'static Knob> {
    KNOBS.iter().find(|knob| knob.name == name)
}

/// A backend scope name (`cuda`, `metal`, `hip`, or `all`).
///
/// Upstream: `tune_catalog.zig:122  pub fn parseBackend`.
pub fn parse_backend(text: &str) -> Option<BackendScope> {
    match text {
        "cuda" => Some(BackendScope::Cuda),
        "metal" => Some(BackendScope::Metal),
        "hip" => Some(BackendScope::Hip),
        "all" => Some(BackendScope::All),
        _ => None,
    }
}

/// Whether `knob` applies when tuning `scope`.
///
/// Upstream: `tune_catalog.zig:131  pub fn matchesBackend`.
pub fn matches_backend(knob: &Knob, scope: BackendScope) -> bool {
    scope == BackendScope::All
        || knob.backend == BackendScope::All
        || knob.backend == scope
}

/// Whether `value` is one of `knob`'s candidates.
///
/// Upstream: `tune_catalog.zig:135  pub fn isCandidate`.
pub fn is_candidate(knob: &Knob, value: &str) -> bool {
    knob.candidates.contains(&value)
}

/// Whether the cataloged knob named `name` preserves bit-exact output.
///
/// Upstream: `tune_catalog.zig:140  pub fn isExactSafe`.
pub fn is_exact_safe(name: &str) -> bool {
    find(name).is_some_and(|knob| knob.exactness == ExactnessClass::OrderPreserving)
}

/// The number of order-preserving knobs applying to `scope`.
///
/// Upstream: `tune_catalog.zig:145  pub fn orderPreservingCount`.
pub fn order_preserving_count(scope: BackendScope) -> usize {
    KNOBS
        .iter()
        .filter(|knob| {
            knob.exactness == ExactnessClass::OrderPreserving
                && matches_backend(knob, scope)
        })
        .count()
}

/// Validates an override against the catalog, exactness policy, and
/// `platform/environment.zig` rules.
///
/// Upstream: `tune_catalog.zig:155  pub fn validateOverride`.
///
/// # Errors
/// [`OverrideValidationError`] for an unknown knob, a blocked
/// order-affecting knob, a value outside the candidates, or a value the
/// environment rule refuses.
pub fn validate_override(
    name: &str,
    value: &str,
    allow_order_affecting: bool,
) -> Result<(), OverrideValidationError> {
    let knob = find(name).ok_or(OverrideValidationError::UnknownKnob)?;
    if !allow_order_affecting
        && knob.exactness != ExactnessClass::OrderPreserving
    {
        return Err(OverrideValidationError::OrderAffectingBlocked);
    }
    if !is_candidate(knob, value) {
        return Err(OverrideValidationError::InvalidCandidateValue);
    }
    parse(knob.name, Some(value))
        .map_err(|_| OverrideValidationError::InvalidEnvironmentValue)?;
    let _ = rule(knob.name);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `tune_catalog.zig:163  test "every cataloged knob exists in
    /// environment.zig and every candidate passes validation"`.
    #[test]
    fn every_cataloged_knob_exists_in_environment_and_every_candidate_passes_validation() {
        let mut preserving_count = 0usize;
        let mut affecting_count = 0usize;
        for knob in KNOBS {
            let r = rule(knob.name);
            assert_eq!(knob.name, r.name);
            if knob.exactness == ExactnessClass::OrderPreserving {
                preserving_count += 1;
            } else {
                affecting_count += 1;
            }
            for &candidate in knob.candidates {
                assert!(parse(knob.name, Some(candidate)).is_ok(), "{}{candidate:?}", knob.name);
                assert!(validate_override(knob.name, candidate, true).is_ok());
                if knob.exactness == ExactnessClass::OrderPreserving {
                    assert!(validate_override(knob.name, candidate, false).is_ok());
                } else {
                    assert_eq!(
                        validate_override(knob.name, candidate, false),
                        Err(OverrideValidationError::OrderAffectingBlocked)
                    );
                }
            }
        }
        assert!(preserving_count > 0);
        assert!(affecting_count > 0);
        assert_eq!(
            validate_override("TF_NOT_IN_CATALOG", "1", true),
            Err(OverrideValidationError::UnknownKnob)
        );
        assert_eq!(
            validate_override("TF_CUDA_SCHED", "busywait", false),
            Err(OverrideValidationError::InvalidCandidateValue)
        );
    }

    /// Port-added: the compile-time table checks from `tune_catalog.zig:90`
    /// (TF_ prefix, nonempty unique candidates, unique knob names) and the
    /// backend helpers.
    #[test]
    fn the_catalog_names_are_unique_and_backend_helpers_match() {
        for (i, knob) in KNOBS.iter().enumerate() {
            assert!(knob.name.starts_with("TF_"), "{}", knob.name);
            assert!(!knob.candidates.is_empty(), "{}", knob.name);
            for (j, candidate) in knob.candidates.iter().enumerate() {
                assert!(!candidate.is_empty(), "{}", knob.name);
                assert!(
                    !knob.candidates[..j].contains(candidate),
                    "{} repeated {candidate}",
                    knob.name
                );
            }
            for previous in &KNOBS[..i] {
                assert_ne!(previous.name, knob.name);
            }
        }
        assert_eq!(parse_backend("cuda"), Some(BackendScope::Cuda));
        assert_eq!(parse_backend("metal"), Some(BackendScope::Metal));
        assert_eq!(parse_backend("hip"), Some(BackendScope::Hip));
        assert_eq!(parse_backend("all"), Some(BackendScope::All));
        assert_eq!(parse_backend("other"), None);
        assert_eq!(BackendScope::All.label(), "all");
        assert_eq!(ExactnessClass::OrderPreserving.label(), "order_preserving");
        assert_eq!(ExactnessClass::OrderAffecting.label(), "order_affecting");
        assert!(is_exact_safe("TF_CUDA_SCHED"));
        assert!(!is_exact_safe("TF_PROMPT_ROWS"));
        assert!(order_preserving_count(BackendScope::All) > 0);
    }
}
