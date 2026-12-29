//! Native geometry and a conservative whole-path budget are proved before a
//! device allocation or kernel load.
//!
//! Port of `zig/src/families/qwen4/native_admission.zig` (194 lines): the
//! geometry gate, the serve options, the whole-path plan, and the scratch's
//! per-layer bytes, with upstream's two admission walks.

use crate::config::Config;
use crate::fields::{Problem, UnsupportedQwen4};
use crate::cuda_attention::{self, AttentionError, Call, Geometry};
use crate::input_embedding::{self, Bytes, Residency};
use crate::mapped_admission;
use crate::moe_quant::{self, MoeError};
use crate::state_layout;

/// The serve backend (upstream native_admission.zig:5 Backend).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Backend {
    Metal,
    Cuda,
    Vulkan,
}

/// The admission's refusals.
#[derive(Debug)]
pub enum AdmissionError {
    Unsupported,
    Attention(AttentionError),
    Moe(MoeError),
    /// The whole path does not fit the budget (the problem's hint says why).
    Qwen4PathDoesNotFit,
}

impl std::fmt::Display for AdmissionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            AdmissionError::Unsupported => f.write_str("UnsupportedQwen4"),
            AdmissionError::Attention(e) => write!(f, "{e}"),
            AdmissionError::Moe(e) => write!(f, "{e}"),
            AdmissionError::Qwen4PathDoesNotFit => f.write_str("Qwen4PathDoesNotFit"),
        }
    }
}

impl std::error::Error for AdmissionError {}

impl From<UnsupportedQwen4> for AdmissionError {
    fn from(_: UnsupportedQwen4) -> Self {
        AdmissionError::Unsupported
    }
}

impl From<AttentionError> for AdmissionError {
    fn from(e: AttentionError) -> Self {
        AdmissionError::Attention(e)
    }
}

impl From<MoeError> for AdmissionError {
    fn from(e: MoeError) -> Self {
        AdmissionError::Moe(e)
    }
}

impl From<state_layout::LayoutError> for AdmissionError {
    fn from(_: state_layout::LayoutError) -> Self {
        AdmissionError::Unsupported
    }
}

/// The native geometry for a backend, every unsupported shape refused by
/// name before any device work (upstream native_admission.zig:6 check).
pub fn check(c: &Config, backend: Backend, p: &mut Problem) -> Result<Geometry, AdmissionError> {
    if c.streams < 2 || c.streams > 8 {
        return Err(p.reject("hc_count").into());
    }
    if c.hidden == 0 || c.hidden % 256 != 0 || c.hidden > i32::MAX as usize / (128 * c.streams) {
        return Err(p.reject("hidden_size").into());
    }
    if c.key_dim != 128 {
        return Err(p.reject("linear_key_head_dim").into());
    }
    if c.value_dim != 128 {
        return Err(p.reject("linear_value_head_dim").into());
    }
    if c.conv != 4 {
        return Err(p.reject("linear_conv_kernel_dim").into());
    }
    if c.experts != 0 {
        moe_quant::geometry(c)?;
    }
    let g = Geometry::of(c, p)?;
    if backend != Backend::Cuda && g.top > 512 {
        return Err(p.reject("indexer_budget").into());
    }
    if backend == Backend::Vulkan {
        if c.layers != 40
            || c.hidden != 2048
            || c.streams != 4
            || c.lowrank != 256
            || c.vocab != 248320
            || c.experts != 256
            || c.top_k != 8
            || c.intermediate != 512
        {
            return Err(p.reject("Vulkan Qwen4 Ultra layer geometry").into());
        }
        if g.heads != 16
            || g.kv != 2
            || g.index_heads != 4
            || g.rotary != 64
            || g.ratio != 4
            || g.top != 512
            || c.key_heads != 16
            || c.value_heads != 32
        {
            return Err(p.reject("Vulkan Qwen4 Ultra attention geometry").into());
        }
        if c.ple_count != 1
            || !c.ple[1]
            || c.ple_dim != 2048
            || c.ple_conv != 4
            || c.ngram != 3
            || c.ngram_parts != 128
            || c.quant.mode != crate::quant::Mode::Bf16
        {
            return Err(p.reject("Vulkan Qwen4 Ultra lexical and BF16 storage geometry").into());
        }
    }
    if g.top > i32::MAX as usize / (2 * 1024) {
        return Err(p.reject("indexer_budget").into());
    }
    if c.ple_count > 0 {
        let tail = (c.ple_conv - 1)
            .checked_mul(c.ngram)
            .ok_or_else(|| p.reject("ple_conv_kernel_size"))?;
        if tail > i32::MAX as usize / c.wide() {
            return Err(p.reject("ple_conv_kernel_size").into());
        }
    }
    Ok(g)
}

/// The serve's options (upstream native_admission.zig:30 Options).
#[derive(Clone, Debug, PartialEq)]
pub struct Options<'a> {
    pub variant: Option<&'a str>,
    pub capacity: usize,
    pub window: usize,
    pub streams: usize,
    pub budget: u64,
    pub config_digest: Option<[u8; 32]>,
    pub embedding_residency: Residency,
    pub embedding: Bytes,
    pub pinned_budget: u64,
    pub shared_pool: bool,
    pub mapped: Option<mapped_admission::Request>,
}

impl Default for Options<'_> {
    fn default() -> Options<'static> {
        Options {
            variant: None,
            capacity: 0,
            window: 16,
            streams: 1,
            budget: 0,
            config_digest: None,
            embedding_residency: Residency::Auto,
            embedding: Bytes::default(),
            pinned_budget: u64::MAX,
            shared_pool: false,
            mapped: None,
        }
    }
}

/// The most rows one batch takes: the 128 ceiling over window x streams
/// (upstream native_admission.zig:43 maxBatchRows).
pub fn max_batch_rows(o: &Options<'_>) -> Result<usize, AdmissionError> {
    let n = o
        .window
        .checked_mul(o.streams)
        .ok_or(AdmissionError::Qwen4PathDoesNotFit)?;
    Ok(128.min(n))
}

/// The whole path's admitted sizes (upstream native_admission.zig:46 Plan).
#[derive(Clone, Debug, PartialEq)]
pub struct Plan {
    pub rows: usize,
    pub scratch: usize,
    pub state: usize,
    pub last_logits: usize,
    pub auxiliary: usize,
    pub weights: u64,
    pub device: u64,
    pub embedding: Bytes,
}

impl Plan {
    /// Admit the geometry, the context, the window and the streams, size the
    /// scratch, the state and the logits, and compare the whole path (with
    /// the pinned embedding when pooled) against the budgets (upstream
    /// native_admission.zig:55 make).
    pub fn make(
        c: &Config,
        backend: Backend,
        weights: u64,
        o: &Options<'_>,
        p: &mut Problem,
    ) -> Result<Plan, AdmissionError> {
        let g = check(c, backend, p)?;
        if o.capacity == 0 || o.capacity > c.context || o.capacity > i32::MAX as usize {
            return Err(p.reject("--context").into());
        }
        if o.window == 0 || o.window > 16 {
            return Err(p.reject("--window").into());
        }
        if o.streams == 0 || o.streams > 128 {
            return Err(p.reject("--parallel").into());
        }
        let rows = max_batch_rows(o)?;
        let scratch = scratch_bytes(
            c,
            g,
            backend,
            &ScratchShape {
                rows,
                call_rows: o.window.min(o.capacity),
                logit_rows: rows,
                streams: o.streams,
                capacity: o.capacity,
            },
        )?;
        let layout = state_layout::Layout::of(c, o.capacity)?;
        let state = layout.device_bytes(o.window)?;
        let logits = c
            .vocab
            .checked_mul(2)
            .ok_or_else(|| p.reject("dimensions"))?;
        let slots = (o.streams as u64)
            .checked_mul(state.checked_add(logits).ok_or_else(|| p.reject("dimensions"))? as u64)
            .ok_or_else(|| p.reject("dimensions"))?;
        let indexed = c
            .kinds
            .iter()
            .take(c.layers)
            .any(|kind| kind == &crate::config::Kind::IndexedAttention);
        let auxiliary: usize = if indexed {
            (3 + c.rotary / 2)
                .checked_mul(4)
                .ok_or_else(|| p.reject("dimensions"))?
        } else {
            0
        };
        let total = (auxiliary as u64)
            .checked_add(weights)
            .and_then(|v| v.checked_add(scratch as u64))
            .and_then(|v| v.checked_add(slots))
            .ok_or_else(|| p.reject("dimensions"))?;
        let admitted = total
            .checked_add(if o.shared_pool { o.embedding.pinned } else { 0 })
            .ok_or_else(|| p.reject("dimensions"))?;
        if admitted > o.budget || o.embedding.pinned > o.pinned_budget {
            input_embedding::refusal(p, o.embedding, admitted, o.budget, o.pinned_budget);
            return Err(AdmissionError::Qwen4PathDoesNotFit);
        }
        Ok(Plan {
            rows,
            scratch,
            state,
            last_logits: logits,
            auxiliary,
            weights,
            device: total,
            embedding: o.embedding,
        })
    }
}

/// Rows of one forward's temporaries, the rows of each attention call, rows
/// given logits, and the streams it serves (upstream native_admission.zig:81
/// ScratchShape).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ScratchShape {
    pub rows: usize,
    pub call_rows: usize,
    pub logit_rows: usize,
    pub streams: usize,
    pub capacity: usize,
}

fn mul(values: &[usize]) -> Result<usize, AdmissionError> {
    let mut n: usize = 1;
    for v in values {
        n = n.checked_mul(*v).ok_or(AdmissionError::Qwen4PathDoesNotFit)?;
    }
    Ok(n)
}

/// Scratch for one layer's temporaries over `s.rows` rows (finishLayer
/// reuses them only after its residual write) (upstream
/// native_admission.zig:84 scratchBytes).
pub fn scratch_bytes(
    c: &Config,
    g: Geometry,
    backend: Backend,
    s: &ScratchShape,
) -> Result<usize, AdmissionError> {
    let mut columns = mul(&[c.wide(), 64])?;
    for n in [
        c.intermediate,
        c.lowrank,
        c.ple_dim,
        c.value_width(),
        c.conv_width(),
        g.projection_width(),
    ] {
        columns = columns
            .checked_add(n.checked_mul(8).ok_or(AdmissionError::Qwen4PathDoesNotFit)?)
            .ok_or(AdmissionError::Qwen4PathDoesNotFit)?;
    }
    let mut scratch = mul(&[s.rows, columns, 2])?;
    scratch = scratch
        .checked_add(mul(&[s.logit_rows, c.vocab, 2])?)
        .ok_or(AdmissionError::Qwen4PathDoesNotFit)?;
    if c.experts > 0 {
        let slots = s
            .rows
            .checked_mul(c.top_k)
            .ok_or(AdmissionError::Qwen4PathDoesNotFit)?;
        let expert_width = c
            .hidden
            .checked_add(c.intermediate)
            .ok_or(AdmissionError::Qwen4PathDoesNotFit)?;
        // Each slot has an i32 ID, BF16 weight, BF16 SwiGLU intermediate
        // and BF16 expert output.
        let slot_bytes = 6usize
            .checked_add(expert_width.checked_mul(2).ok_or(AdmissionError::Qwen4PathDoesNotFit)?)
            .ok_or(AdmissionError::Qwen4PathDoesNotFit)?;
        // Dense FFN storage covers the shared expert. Add router logits,
        // shared gate and mixed output y.
        let route_columns = (c.experts + 1)
            .checked_add(c.hidden)
            .ok_or(AdmissionError::Qwen4PathDoesNotFit)?;
        let route_bytes = mul(&[s.rows, route_columns, 2])?;
        scratch = scratch
            .checked_add(
                slots
                    .checked_mul(slot_bytes)
                    .ok_or(AdmissionError::Qwen4PathDoesNotFit)?,
            )
            .ok_or(AdmissionError::Qwen4PathDoesNotFit)?;
        scratch = scratch
            .checked_add(route_bytes.checked_add(7 * 15).ok_or(AdmissionError::Qwen4PathDoesNotFit)?)
            .ok_or(AdmissionError::Qwen4PathDoesNotFit)?;
    }
    if c.ple_count > 0 {
        let tail = (c.ple_conv - 1)
            .checked_mul(c.ngram)
            .ok_or(AdmissionError::Qwen4PathDoesNotFit)?;
        let count = mul(&[s.streams.min(s.rows), tail, c.wide()])?;
        scratch = scratch
            .checked_add(count.checked_mul(2).ok_or(AdmissionError::Qwen4PathDoesNotFit)?)
            .ok_or(AdmissionError::Qwen4PathDoesNotFit)?;
    }
    let call = Call {
        rows: s.call_rows,
        start: 0,
        capacity: s.capacity,
        eps: c.eps,
        gate: true,
    };
    if backend != Backend::Cuda {
        let z = crate::metal_attention::sizes(g, call)?;
        for i in [6usize, 7, 10, 13, 14, 15, 16, 17] {
            scratch = scratch
                .checked_add(z.bytes[i].checked_add(15).ok_or(AdmissionError::Qwen4PathDoesNotFit)?)
                .ok_or(AdmissionError::Qwen4PathDoesNotFit)?;
        }
    } else {
        let z = cuda_attention::sizes(g, call)?;
        for i in [1usize, 7, 10, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] {
            scratch = scratch
                .checked_add(z.bytes[i].checked_add(15).ok_or(AdmissionError::Qwen4PathDoesNotFit)?)
                .ok_or(AdmissionError::Qwen4PathDoesNotFit)?;
        }
    }
    Ok(scratch)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arena;

    fn tiny() -> Config {
        crate::config::parse(
            include_bytes!("../tests/fixtures/tiny-dense.json"),
            &mut Problem::new(),
        )
        .expect("the fixture admits")
    }

    /// The arena's minimal backend: no device.
    struct Mock;

    impl arena::Backend for Mock {
        type Buffer = ();
        type Error = std::convert::Infallible;
        fn allocation_bytes(n: usize) -> u64 {
            n as u64
        }
        fn allocate(&mut self, _n: usize) {}
        fn drain(&mut self) -> Result<(), Self::Error> {
            Ok(())
        }
        fn release(&mut self, _buffer: ()) {}
    }

    #[test]
    fn named_geometry_refusals_and_the_complete_device_path_precede_allocation() {
        // upstream native_admission.zig:116's test
        let mut p = Problem::new();
        let mut c = tiny();
        assert!(matches!(
            check(&c, Backend::Cuda, &mut p),
            Err(AdmissionError::Unsupported)
        ));
        assert_eq!(p.name(), "hidden_size");
        c.hidden = 256;
        c.key_dim = 128;
        c.value_dim = 128;
        c.head_dim = 256;
        c.index_dim = 128;
        c.rotary = 64;
        check(&c, Backend::Cuda, &mut p).unwrap();
        check(&c, Backend::Metal, &mut p).unwrap();
        let options = Options {
            capacity: 32,
            streams: 3,
            budget: u64::MAX,
            ..Options::default()
        };
        let plan = Plan::make(&c, Backend::Metal, 12345, &options, &mut p).unwrap();
        assert_eq!(plan.rows, 48);
        assert!(plan.device > plan.weights + plan.scratch as u64 + plan.state as u64);
        let short = Options {
            budget: plan.device - 1,
            ..options.clone()
        };
        assert!(matches!(
            Plan::make(&c, Backend::Metal, 12345, &short, &mut p),
            Err(AdmissionError::Qwen4PathDoesNotFit)
        ));
        let exact = Options {
            budget: plan.device,
            ..options.clone()
        };
        assert_eq!(Plan::make(&c, Backend::Metal, 12345, &exact, &mut p).unwrap(), plan);
        for backend in [Backend::Metal, Backend::Cuda] {
            let dense = Plan::make(&c, backend, 0, &options, &mut p).unwrap();
            c.experts = 256;
            c.top_k = 8;
            let routed = Plan::make(&c, backend, 0, &options, &mut p).unwrap();
            let charged = routed.scratch - dense.scratch;
            let mut mock = Mock;
            let mut a = arena::Arena::open(&mut mock, charged, charged as u64).unwrap();
            a.take(routed.rows, c.experts, arena::Kind::Bf16).unwrap(); // logits
            a.take(routed.rows, 1, arena::Kind::Bf16).unwrap(); // shared gate
            a.take(routed.rows, c.hidden, arena::Kind::Bf16).unwrap(); // mixed output y
            a.take(routed.rows, c.top_k, arena::Kind::I32).unwrap(); // picks
            a.take(routed.rows, c.top_k, arena::Kind::Bf16).unwrap(); // weights
            a.take(routed.rows, c.top_k * c.hidden, arena::Kind::Bf16).unwrap(); // expert output
            a.take(routed.rows, c.top_k * c.intermediate, arena::Kind::Bf16).unwrap(); // expert activations
            assert!(charged - a.used <= 7 * 15);
            assert_eq!(dense.auxiliary, routed.auxiliary);
            c.top_k = 9;
            assert!(matches!(
                Plan::make(&c, backend, 0, &options, &mut p),
                Err(AdmissionError::Moe(_))
            ));
            c.experts = 0;
            c.top_k = 0;
        }
        let bad_window = Options {
            window: 17,
            ..short
        };
        assert!(matches!(
            Plan::make(&c, Backend::Metal, 0, &bad_window, &mut p),
            Err(AdmissionError::Unsupported)
        ));
        assert_eq!(p.name(), "--window");
        c.lowrank = 1 << 20;
        let large = Plan::make(&c, Backend::Metal, 0, &options, &mut p).unwrap();
        assert!(large.scratch > large.rows * c.lowrank * 8);
    }

    #[test]
    fn pinned_budget_and_exact_device_host_breakdown_are_checked_before_allocation() {
        // upstream native_admission.zig:174's test
        let mut p = Problem::new();
        let c = crate::config::parse(
            include_bytes!("../tests/fixtures/native-dense.json"),
            &mut p,
        )
        .expect("the fixture admits");
        let mut o = Options {
            capacity: 32,
            budget: u64::MAX,
            pinned_budget: 1023,
            embedding: Bytes {
                stored: 1024,
                host_ram: 1024,
                pinned: 1024,
                ..Bytes::default()
            },
            ..Options::default()
        };
        assert!(matches!(
            Plan::make(&c, Backend::Cuda, 100, &o, &mut p),
            Err(AdmissionError::Qwen4PathDoesNotFit)
        ));
        assert!(p.fit_hint().contains("pinned 1024/1023B/"), "{}", p.fit_hint());
        assert!(p.fit_hint().contains("host-RAM payload 1024B/"));
        o.pinned_budget = 1024;
        let plan = Plan::make(&c, Backend::Cuda, 100, &o, &mut p).unwrap();
        assert_eq!(o.embedding, plan.embedding);
        o.budget = plan.device - 1;
        assert!(matches!(
            Plan::make(&c, Backend::Cuda, 100, &o, &mut p),
            Err(AdmissionError::Qwen4PathDoesNotFit)
        ));
        o.shared_pool = true;
        o.budget = plan.device + 1023;
        assert!(matches!(
            Plan::make(&c, Backend::Cuda, 100, &o, &mut p),
            Err(AdmissionError::Qwen4PathDoesNotFit)
        ));
        o.budget += 1;
        Plan::make(&c, Backend::Cuda, 100, &o, &mut p).unwrap();
        assert_eq!(
            Residency::Auto,
            Options {
                capacity: 32,
                budget: 1,
                ..Options::default()
            }
            .embedding_residency
        );
    }
}
