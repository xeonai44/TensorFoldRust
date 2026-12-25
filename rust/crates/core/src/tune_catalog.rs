//! Curated catalog of runtime `TF_*` performance knobs classified by
//! bit-exactness safety for per-device autotuning.
//!
//! Port of `zig/src/platform/tune_catalog.zig` (148 lines). The allocator
//! arguments disappear in Rust; the catalog is a static table validated at
//! compile time upstream and by [`tests::every_cataloged_knob_exists_in_environment_rules_and_every_candidate_passes`]
//! here.

use crate::environment_read;

/// Whether a knob preserves bit-exact output (the same tokens and logit
/// hashes for every input) or changes reduction order
/// (`tune_catalog.zig:7  ExactnessClass`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExactnessClass {
    OrderPreserving,
    OrderAffecting,
}

impl ExactnessClass {
    /// The upstream tag spelling.
    pub fn label(self) -> &'static str {
        match self {
            ExactnessClass::OrderPreserving => "order_preserving",
            ExactnessClass::OrderAffecting => "order_affecting",
        }
    }
}

impl std::fmt::Display for ExactnessClass {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.label())
    }
}

/// Which backend a knob applies to (`tune_catalog.zig:15  BackendScope`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BackendScope {
    Cuda,
    Metal,
    Hip,
    All,
}

impl BackendScope {
    /// The upstream tag spelling.
    pub fn label(self) -> &'static str {
        match self {
            BackendScope::Cuda => "cuda",
            BackendScope::Metal => "metal",
            BackendScope::Hip => "hip",
            BackendScope::All => "all",
        }
    }
}

impl std::fmt::Display for BackendScope {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.label())
    }
}

/// One cataloged performance knob (`tune_catalog.zig:24  Knob`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Knob {
    pub name: &'static str,
    pub exactness: ExactnessClass,
    pub backend: BackendScope,
    pub candidates: &'static [&'static str],
    pub summary: &'static str,
}

/// Why an override is refused (`tune_catalog.zig:32  OverrideValidationError`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OverrideValidationError {
    UnknownKnob,
    OrderAffectingBlocked,
    InvalidCandidateValue,
    InvalidEnvironmentValue,
}

impl std::fmt::Display for OverrideValidationError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            OverrideValidationError::UnknownKnob => "UnknownKnob",
            OverrideValidationError::OrderAffectingBlocked => "OrderAffectingBlocked",
            OverrideValidationError::InvalidCandidateValue => "InvalidCandidateValue",
            OverrideValidationError::InvalidEnvironmentValue => "InvalidEnvironmentValue",
        })
    }
}

impl std::error::Error for OverrideValidationError {}

const FLAG_CANDIDATES: &[&str] = &["0", "1"];

/// Performance-relevant `TF_*` runtime knobs validated against
/// `platform/environment.zig` (`tune_catalog.zig:43  knobs`).
pub const KNOBS: [Knob; 41] = [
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

/// The knob `name` names (`tune_catalog.zig:111  find`).
pub fn find(name: &str) -> Option<Knob> {
    KNOBS.iter().copied().find(|k| k.name == name)
}

/// A backend scope from its tag spelling (`tune_catalog.zig:116  parseBackend`).
pub fn parse_backend(text: &str) -> Option<BackendScope> {
    match text {
        "cuda" => Some(BackendScope::Cuda),
        "metal" => Some(BackendScope::Metal),
        "hip" => Some(BackendScope::Hip),
        "all" => Some(BackendScope::All),
        _ => None,
    }
}

/// Whether `k` applies to `scope` (`tune_catalog.zig:125  matchesBackend`).
pub fn matches_backend(k: Knob, scope: BackendScope) -> bool {
    scope == BackendScope::All || k.backend == BackendScope::All || k.backend == scope
}

/// Whether `value` is one of the knob's candidates
/// (`tune_catalog.zig:129  isCandidate`).
pub fn is_candidate(k: Knob, value: &str) -> bool {
    k.candidates.contains(&value)
}

/// Whether `name` is a cataloged order-preserving knob
/// (`tune_catalog.zig:134  isExactSafe`).
pub fn is_exact_safe(name: &str) -> bool {
    find(name).is_some_and(|k| k.exactness == ExactnessClass::OrderPreserving)
}

/// Order-preserving knobs that apply to `scope`
/// (`tune_catalog.zig:139  orderPreservingCount`).
pub fn order_preserving_count(scope: BackendScope) -> usize {
    KNOBS
        .iter()
        .filter(|k| {
            k.exactness == ExactnessClass::OrderPreserving && matches_backend(**k, scope)
        })
        .count()
}

/// Validate an override against the catalog, exactness policy and
/// `platform/environment.zig` rules (`tune_catalog.zig:150  validateOverride`).
///
/// # Errors
/// [`OverrideValidationError::UnknownKnob`], [`OverrideValidationError::OrderAffectingBlocked`],
/// [`OverrideValidationError::InvalidCandidateValue`] or
/// [`OverrideValidationError::InvalidEnvironmentValue`].
pub fn validate_override(
    name: &str,
    value: &str,
    allow_order_affecting: bool,
) -> Result<(), OverrideValidationError> {
    let k = find(name).ok_or(OverrideValidationError::UnknownKnob)?;
    if !allow_order_affecting && k.exactness != ExactnessClass::OrderPreserving {
        return Err(OverrideValidationError::OrderAffectingBlocked);
    }
    if !is_candidate(k, value) {
        return Err(OverrideValidationError::InvalidCandidateValue);
    }
    environment_read::parse(k.name, Some(value))
        .map_err(|_| OverrideValidationError::InvalidEnvironmentValue)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::environment;

    /// Upstream: `tune_catalog.zig:110  test "every cataloged knob exists in
    /// environment.zig and every candidate passes validation"`.
    #[test]
    fn every_cataloged_knob_exists_in_environment_rules_and_every_candidate_passes() {
        let mut preserving_count = 0usize;
        let mut affecting_count = 0usize;
        for k in KNOBS {
            let r = environment::rule(k.name);
            assert_eq!(k.name, r.name);
            if k.exactness == ExactnessClass::OrderPreserving {
                preserving_count += 1;
            } else {
                affecting_count += 1;
            }
            for cand in k.candidates {
                environment_read::parse(k.name, Some(cand)).expect("environment parse");
                validate_override(k.name, cand, true).expect("valid override");
                if k.exactness == ExactnessClass::OrderPreserving {
                    validate_override(k.name, cand, false).expect("exact-safe override");
                } else {
                    assert_eq!(
                        validate_override(k.name, cand, false),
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

    /// Upstream: `tune_test.zig:23  test "catalog has 100% parity with
    /// platform/environment.zig rules"`.
    #[test]
    fn catalog_has_full_parity_with_environment_rules() {
        for k in KNOBS {
            assert_eq!(k.name, environment::rule(k.name).name);
            for cand in k.candidates {
                environment_read::parse(k.name, Some(cand)).expect("environment parse");
                validate_override(k.name, cand, true).expect("valid override");
            }
        }
        assert_eq!(
            validate_override("TF_PROMPT_ROWS", "512", false),
            Err(OverrideValidationError::OrderAffectingBlocked)
        );
        validate_override("TF_PROMPT_ROWS", "512", true).expect("order affecting allowed");
        assert_eq!(
            validate_override("TF_DOES_NOT_EXIST", "1", true),
            Err(OverrideValidationError::UnknownKnob)
        );
        assert_eq!(
            validate_override("TF_QWEN_PDL", "2", false),
            Err(OverrideValidationError::InvalidCandidateValue)
        );
    }

    /// Port-added: every catalog entry starts with `TF_`, has candidates, and
    /// no name or candidate is duplicated; the helpers agree with the table.
    #[test]
    fn catalog_invariants_and_scope_helpers_hold() {
        for (i, k) in KNOBS.iter().enumerate() {
            assert!(k.name.starts_with("TF_"), "{}", k.name);
            assert!(!k.candidates.is_empty(), "{}", k.name);
            for (j, prev) in KNOBS[..i].iter().enumerate() {
                assert_ne!(prev.name, k.name, "duplicate knob at {j}");
            }
            for (j, cand) in k.candidates.iter().enumerate() {
                assert!(!cand.is_empty(), "{}", k.name);
                for prev in &k.candidates[..j] {
                    assert_ne!(prev, cand, "duplicate candidate in {}", k.name);
                }
            }
        }
        assert_eq!(parse_backend("cuda"), Some(BackendScope::Cuda));
        assert_eq!(parse_backend("metal"), Some(BackendScope::Metal));
        assert_eq!(parse_backend("hip"), Some(BackendScope::Hip));
        assert_eq!(parse_backend("all"), Some(BackendScope::All));
        assert_eq!(parse_backend("vulkan"), None);
        let qwen = find("TF_QWEN_PDL").expect("knob");
        assert!(matches_backend(qwen, BackendScope::Cuda));
        assert!(matches_backend(qwen, BackendScope::All));
        assert!(!matches_backend(qwen, BackendScope::Metal));
        assert!(is_candidate(qwen, "1"));
        assert!(!is_candidate(qwen, "2"));
        assert!(is_exact_safe("TF_QWEN_PDL"));
        assert!(!is_exact_safe("TF_PROMPT_ROWS"));
        assert!(!is_exact_safe("TF_MISSING"));
        assert_eq!(
            order_preserving_count(BackendScope::Cuda),
            KNOBS
                .iter()
                .filter(|k| k.exactness == ExactnessClass::OrderPreserving
                    && matches_backend(**k, BackendScope::Cuda))
                .count()
        );
        assert_eq!(ExactnessClass::OrderAffecting.label(), "order_affecting");
        assert_eq!(BackendScope::Hip.label(), "hip");
    }
}
