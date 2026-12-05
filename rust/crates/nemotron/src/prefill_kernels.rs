//! The prompt-chunk kernels: each embedded file compiled as one library
//! with MLX's options, kernels found by name.
//!
//! Port of `zig/src/families/nemotron/prefill_kernels.zig` (139 lines) —
//! the family's own prefill set, shared with GLM's prompt chunks (upstream
//! imports it from there too).

use std::collections::HashMap;

use tensorfold_core::frags;
use tensorfold_metal::{CompileOptions, Device, Pipeline};

/// Upstream: prefill_kernels.zig:7  Kernels — the pipelines by full Metal
/// function name.
pub struct Kernels {
    pipelines: HashMap<String, Pipeline>,
}

impl Kernels {
    /// The pipeline of an entry point (its full Metal function name).
    ///
    /// Upstream: prefill_kernels.zig:12  `get` (panics by name).
    pub fn get(&self, name: &str) -> &Pipeline {
        self.pipelines
            .get(name)
            .unwrap_or_else(|| panic!("no prefill kernel {name}"))
    }

    /// The names that loaded (a live gate's inspection hook).
    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.pipelines.keys().map(|s| s.as_str())
    }
}

/// Every `[[kernel]] void NAME(` in a source.
///
/// Upstream: prefill_kernels.zig:27  `names`.
fn names(text: &str) -> Vec<&str> {
    let mark = "[[kernel]] void ";
    let mut out = Vec::new();
    let mut at: usize = 0;
    while let Some(i) = text[at..].find(mark) {
        let start = at + i + mark.len();
        let mut end = start;
        let bytes = text.as_bytes();
        while end < bytes.len() && (bytes[end].is_ascii_alphanumeric() || bytes[end] == b'_') {
            end += 1;
        }
        out.push(&text[start..end]);
        at = end;
    }
    out
}

/// One file's compile: its entry-point pipelines found by name (a templated
/// entry has no function of its own name).
struct Found {
    pipelines: HashMap<String, Pipeline>,
    failed: bool,
}

/// Upstream: prefill_kernels.zig:50  `Job.run` (one file, one library).
fn run(device: &Device, name: &str, text: &str) -> Found {
    objc::rc::autoreleasepool(|| {
        let source = frags::source(device, text);
        let lib = match tensorfold_metal::Library::from_source(device, &source, CompileOptions::mlx()) {
            Ok(l) => l,
            Err(_) => {
                eprintln!("prefill kernels {name}: compile failed");
                return Found { pipelines: HashMap::new(), failed: true };
            }
        };
        let mut pipelines = HashMap::new();
        for n in names(text) {
            // a templated entry has no function of its own name: only
            // instantiated kernels make pipelines
            if let Ok(p) = lib.pipeline(device, n, false) {
                pipelines.insert(n.to_string(), p);
            }
        }
        Found { pipelines, failed: false }
    })
}

/// The twelve files upstream compiles (kernels/metal/sources.zig's
/// `prefill`). The family's source hash rides these texts too
/// (kernels.zig:91).
pub(crate) const FILES: [(&str, &str); 12] = [
    ("attention_nax", include_str!("../../../kernels/metal/prefill/attention_nax.metal")),
    ("conv", include_str!("../../../kernels/metal/prefill/conv.metal")),
    ("gemm_nax", include_str!("../../../kernels/metal/prefill/gemm_nax.metal")),
    ("gemv", include_str!("../../../kernels/metal/prefill/gemv.metal")),
    ("glue", include_str!("../../../kernels/metal/prefill/glue.metal")),
    ("qmm_nax", include_str!("../../../kernels/metal/prefill/qmm_nax.metal")),
    ("scan", include_str!("../../../kernels/metal/prefill/scan.metal")),
    ("sort", include_str!("../../../kernels/metal/prefill/sort.metal")),
    ("embed_norm", include_str!("../../../kernels/metal/ops/embed_norm.metal")),
    ("elementwise", include_str!("../../../kernels/metal/ops/elementwise.metal")),
    ("route", include_str!("../../../kernels/metal/ops/route.metal")),
    ("qmv", include_str!("../../../kernels/metal/ops/qmv.metal")),
];

/// Compile every prefill and MLX-op file on worker threads.
///
/// Upstream: prefill_kernels.zig:78  `load` — one thread a file, joined
/// into one map (later files' definitions win, upstream's
/// last-definition-wins).
pub fn load(device: &Device) -> Result<Kernels, &'static str> {
    let found: Vec<Found> = std::thread::scope(|scope| {
        FILES
            .iter()
            .map(|(name, text)| {
                    scope.spawn(move || run(device, name, text))
            })
            .map(|h| h.join().expect("a prefill worker panicked"))
            .collect()
    });
    let mut pipelines = HashMap::new();
    for f in found {
        if f.failed {
            return Err("prefill kernel compile");
        }
        for (n, p) in f.pipelines {
            pipelines.insert(n, p); // later files win
        }
    }
    Ok(Kernels { pipelines })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: prefill_kernels.zig:124  "entry-point names retain source
    /// slices and order".
    #[test]
    fn entry_point_names_retain_source_slices_and_order() {
        let text = "[[kernel]] void alpha_1( [[kernel]] void beta2(";
        let found = names(text);
        assert_eq!(2, found.len());
        assert_eq!("alpha_1", found[0]);
        assert_eq!("beta2", found[1]);
    }

    /// Upstream: prefill_kernels.zig:134  "source without entry points
    /// returns an empty list".
    #[test]
    fn source_without_entry_points_returns_an_empty_list() {
        assert_eq!(0, names("// header only").len());
    }

    /// Upstream: prefill_kernels.zig:117  "every prompt-chunk source
    /// compiles at this macOS's Metal language" — and the sort kernels
    /// GLM's prompt path names exist.
    #[test]
    fn every_prompt_chunk_source_compiles_and_the_sort_kernels_exist() {
        let Some(gpu) = tensorfold_metal::Gpu::open() else {
            return;
        };
        let k = load(gpu.device()).unwrap();
        assert!(k.names().count() >= 3);
        for name in [
            "custom_kernel_tf_sort_count_uint32_t_int32_t_int32_t",
            "custom_kernel_tf_sort_starts_int32_t_int32_t_int32_t_int32_t",
            "custom_kernel_tf_sort_place_uint32_t_int32_t_int32_t_uint32_t_uint32_t",
        ] {
            k.get(name); // panics when missing
        }
    }
}
