//! Native opening uses the shared cache before acquiring any calibration-only
//! storage or running a width sweep.
//!
//! Port of `zig/src/families/qwen3_5/cuda_cost_adapter.zig` (159 lines): the
//! host-only identity key construction, the cache-hit spot check and the
//! resolve/measure orchestration, plus the inline `TF_COST_KEY_TRACE` walk at
//! `:157`. The device `identify`/GPU-context probing and `warm` engine side are
//! the [`CostHost`] trait (see gaps in the module docs).
//!
//! Labelled adaptations:
//! - The `l`/`d` engine and drafter `anytype`s become [`CostHost`] methods
//!   (sampler run, prepare-mode/probe, cost table updates); the engine's GPU
//!   capability queries and checkpoint identity probing stay with the device
//!   engine and are passed in as [`KeyFacts`].
//! - JSON key parts keep upstream's field declaration order with an explicit
//!   compact writer; `eps` uses Rust's shortest `f32` display (the same values,
//!   a possible scientific-notation spelling difference from Zig's
//!   `std.json.Stringify` for tiny floats is a labelled hash-shape risk).
//! - `draftBytes`'s `d.c` field reflection becomes [`draft_object`] over
//!   pre-rendered field JSON in declaration order, with the optional `taps`
//!   slice already restricted to `n_taps`.
//! - The environment parse maps Zig's `error.InvalidEnvironment` to
//!   [`EnvError::InvalidEnvironment`] over the core registered environment rule.

use std::path::Path;

use tensorfold_core::environment_read;
use tensorfold_lanes::cost_cache;

use crate::cuda_startup_profile::{Clock, Times};
use crate::cuda_window_costs::{self as costs, Keys, Measured, Resolved};

pub use crate::cuda_cost_identity as file_identity;

/// Upstream: `cuda_cost_adapter.zig:9  pub const Kind`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Dflash,
    Mtp,
}

impl Kind {
    /// Upstream `@tagName(l.cost_kind)`.
    #[must_use]
    pub fn tag_name(self) -> &'static str {
        match self {
            Kind::Dflash => "dflash",
            Kind::Mtp => "mtp",
        }
    }
}

/// The environment parse failure (upstream `error.InvalidEnvironment`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EnvError {
    InvalidEnvironment,
}

impl std::fmt::Display for EnvError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("InvalidEnvironment")
    }
}

impl std::error::Error for EnvError {}

/// `TF_COST_KEY_TRACE`'s parse: unset/blank is `None`, a valid toggle gives
/// its value, malformed text is [`EnvError::InvalidEnvironment`].
///
/// Upstream: `cuda_cost_adapter.zig:157` (the inline test calls
/// `platform.environment.parse("TF_COST_KEY_TRACE", raw)`).
///
/// # Errors
/// [`EnvError::InvalidEnvironment`] for a value the registered row refuses.
pub fn parse_trace_toggle(raw: Option<&str>) -> Result<Option<u64>, EnvError> {
    environment_read::parse("TF_COST_KEY_TRACE", raw).map_err(|_| EnvError::InvalidEnvironment)
}

/// Whether `TF_COST_KEY_TRACE` is set (upstream `platform.environment.read(bool, ..., false)`).
#[must_use]
pub fn trace_enabled() -> bool {
    environment_read::read::<bool>("TF_COST_KEY_TRACE", false).unwrap_or(false)
}

/// The geometry's cost-key fields (upstream the anonymous geometry struct at
/// `cuda_cost_adapter.zig:23`).
#[derive(Clone, Copy, Debug)]
pub struct GeometryKey<'a> {
    pub pocket: usize,
    pub hidden: usize,
    pub intermediate: usize,
    pub layers: usize,
    pub vocab: usize,
    pub k_heads: usize,
    pub v_heads: usize,
    pub q_heads: usize,
    pub kv_heads: usize,
    pub eps: f32,
    pub tied: bool,
    pub context: usize,
    pub linear: &'a [bool],
    pub embed_bits: u8,
    pub head_bits: u8,
    pub proj_bits: &'a [u8],
    pub experts: usize,
    pub top_k: usize,
    pub expert_bits: u8,
}

fn bool_array(values: &[bool]) -> String {
    let mut out = String::from("[");
    for (i, v) in values.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(if *v { "true" } else { "false" });
    }
    out.push(']');
    out
}

fn u32_array(values: &[u32]) -> String {
    let mut out = String::from("[");
    for (i, v) in values.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(&v.to_string());
    }
    out.push(']');
    out
}

fn u8_array(values: &[u8]) -> String {
    let mut out = String::from("[");
    for (i, v) in values.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(&v.to_string());
    }
    out.push(']');
    out
}

impl GeometryKey<'_> {
    /// Upstream's `std.json.Stringify.valueAlloc(..., .{ .pocket = ..., ... })`.
    #[must_use]
    pub fn json(&self) -> String {
        format!(
            concat!(
                "{{\"pocket\":{},\"hidden\":{},\"intermediate\":{},\"layers\":{},\"vocab\":{},",
                "\"k_heads\":{},\"v_heads\":{},\"q_heads\":{},\"kv_heads\":{},\"eps\":{},",
                "\"tied\":{},\"context\":{},\"linear\":{},\"bits\":{{\"embed\":{},\"head\":{},",
                "\"proj\":{}}},\"experts\":{},\"top_k\":{},\"expert_bits\":{}}}"
            ),
            self.pocket,
            self.hidden,
            self.intermediate,
            self.layers,
            self.vocab,
            self.k_heads,
            self.v_heads,
            self.q_heads,
            self.kv_heads,
            self.eps,
            self.tied,
            self.context,
            bool_array(self.linear),
            self.embed_bits,
            self.head_bits,
            u8_array(self.proj_bits),
            self.experts,
            self.top_k,
            self.expert_bits
        )
    }
}

/// The policy part (upstream lines 28-29).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PolicyKey {
    pub capacity: u64,
    pub kv8: bool,
    pub verify: usize,
    pub window: usize,
}

impl PolicyKey {
    /// `capacity` is upstream's `if (reserved) |c| @max(c.cap, window_rows) else window_rows`.
    #[must_use]
    pub fn new(reserved_cap: Option<u64>, window_rows: usize, kv8: bool, verify: usize) -> PolicyKey {
        PolicyKey {
            capacity: match reserved_cap {
                Some(cap) => cap.max(window_rows as u64),
                None => window_rows as u64,
            },
            kv8,
            verify,
            window: window_rows,
        }
    }

    /// Upstream's policy `valueAlloc` object.
    #[must_use]
    pub fn json(&self) -> String {
        format!(
            "{{\"capacity\":{},\"kv8\":{},\"verify\":{},\"window\":{}}}",
            self.capacity, self.kv8, self.verify, self.window
        )
    }
}

/// The drafter facts part (upstream `{ trees, nodes }`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DrafterFacts {
    pub trees: bool,
    pub nodes: usize,
}

impl DrafterFacts {
    #[must_use]
    pub fn json(&self) -> String {
        format!("{{\"trees\":{},\"nodes\":{}}}", self.trees, self.nodes)
    }
}

/// The taps part (`l.e.taps[0..l.e.n_taps]`).
#[must_use]
pub fn taps_json(taps: &[u32]) -> String {
    u32_array(taps)
}

/// The no-descriptor drafter's bytes: `{ depth, trees, capacity }`.
#[must_use]
pub fn draft_plain(depth: usize, trees: bool, capacity: usize) -> String {
    format!("{{\"depth\":{depth},\"trees\":{trees},\"capacity\":{capacity}}}")
}

/// A descriptor drafter's object bytes from pre-rendered field JSON values in
/// declaration order (upstream `draftBytes`'s `inline for field_names`).
#[must_use]
pub fn draft_object(fields: &[(&str, String)]) -> String {
    let mut out = String::from("{");
    for (i, (name, value)) in fields.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push('"');
        out.push_str(name);
        out.push_str("\":");
        out.push_str(value);
    }
    out.push('}');
    out
}

/// The key trace's eleven part names (upstream `tracePart` names array).
pub const TRACE_NAMES: [&str; 11] = [
    "profile",
    "gpu",
    "driver",
    "geometry",
    "policy",
    "target-taps",
    "draft-kind",
    "draft-config",
    "draft-facts",
    "draft-checkpoint",
    "target-checkpoint",
];

/// The identity's inputs (the engine/drafter fields upstream reads).
pub struct KeyFacts<'a> {
    pub gpu: &'a str,
    pub release: &'a str,
    pub geometry: GeometryKey<'a>,
    pub policy: PolicyKey,
    pub taps: &'a [u32],
    pub kind: Kind,
    pub draft: &'a str,
    pub facts: DrafterFacts,
    pub checkpoint: [u8; 32],
    pub target: [u8; 32],
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// Upstream's eleven ordered identity parts (`cuda_cost_adapter.zig:36`).
#[must_use]
pub fn identity_parts(facts: &KeyFacts<'_>) -> Vec<String> {
    vec![
        "qwen35-cuda/wall-chain-greedy-v2".to_string(),
        facts.gpu.to_string(),
        facts.release.to_string(),
        facts.geometry.json(),
        facts.policy.json(),
        taps_json(facts.taps),
        facts.kind.tag_name().to_string(),
        facts.draft.to_string(),
        facts.facts.json(),
        hex(&facts.checkpoint),
        hex(&facts.target),
    ]
}

/// One traced part: its SHA-256 hex prefix (first twelve hex digits).
fn trace_part(name: &str, bytes: &[u8]) {
    use tensorfold_core::sha2::{Digest, Sha256};
    let mut h = Sha256::new();
    h.update(bytes);
    let digest = h.finalize();
    let text = hex(&digest);
    eprintln!("info: window cost key part {name} {}", &text[..12]);
}

/// The current and reference keys from the ordered parts (upstream
/// `lanes.cost_cache.keyTracing` + `referenceKey`).
///
/// # Errors
/// The running executable's I/O failure from `cost_cache::key`.
pub fn keys_from_parts(parts: &[String], trace: bool) -> Result<Keys, std::io::Error> {
    if trace {
        for (name, bytes) in TRACE_NAMES.iter().zip(parts.iter()) {
            trace_part(name, bytes.as_bytes());
        }
    }
    let refs: Vec<&str> = parts.iter().map(String::as_str).collect();
    Ok(Keys {
        current: cost_cache::key(&refs)?,
        reference: cost_cache::reference_key(&refs),
    })
}

/// Upstream: `cuda_cost_adapter.zig:22  pub fn identity` (the host part after
/// all device/engine facts have been collected).
///
/// # Errors
/// The running executable read or the trace toggle refusal.
pub fn identity(facts: &KeyFacts<'_>, trace: Option<bool>) -> Result<Keys, AdapterError<std::io::Error>> {
    let trace = match trace {
        Some(v) => v,
        None => trace_enabled(),
    };
    let parts = identity_parts(facts);
    keys_from_parts(&parts, trace).map_err(AdapterError::Host)
}

/// Why resolving/measuring the cost table failed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AdapterError<E> {
    UnsupportedWindowCosts,
    InvalidWindowMeasurements,
    Host(E),
}

impl<E: std::fmt::Display> std::fmt::Display for AdapterError<E> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            AdapterError::UnsupportedWindowCosts => f.write_str("UnsupportedWindowCosts"),
            AdapterError::InvalidWindowMeasurements => f.write_str("InvalidWindowMeasurements"),
            AdapterError::Host(e) => e.fmt(f),
        }
    }
}

impl<E: std::fmt::Debug + std::fmt::Display> std::error::Error for AdapterError<E> {}

/// The engine/drafter host surface the adapter drives (upstream's `l`, `d`,
/// `reserved` and `warm` `anytype`s).
pub trait CostHost {
    type Error;

    /// Upstream `l.e.window_rows`.
    fn window_rows(&self) -> usize;

    /// One sampler pass (upstream `Sampler.run`): sets `d.n_costs`, warms using
    /// its reserved cache when it has one (or allocates a temporary cache while
    /// charging the reserve phase), checks `n_costs == window_rows` and every
    /// `cost.width == rows + 1`, and returns the measured widths/phases.
    ///
    /// # Errors
    /// The host's incomplete/invalid measurement refusal or warm refusal.
    fn run_sampler(&mut self) -> Result<Measured, Self::Error>;

    /// Upstream's cache acquisition + `warm.prepareMode(..., false)` before a
    /// kept table's spot check: adds the preparation phases into `phases`
    /// (including any temporary cache allocation/free accounting that belongs
    /// before the probe).
    ///
    /// # Errors
    /// The host's cache/prepare refusal.
    fn enter_kept(&mut self, phases: &mut Times) -> Result<(), Self::Error>;

    /// Upstream `warm.probeWidth(io, e, cache, at)`: one quick reading of the
    /// middle width.
    ///
    /// # Errors
    /// The host's probe refusal.
    fn probe_kept(&mut self, at: usize) -> Result<f64, Self::Error>;

    /// Releases any temporary cache entered by [`CostHost::enter_kept`] and
    /// charges its freeing phase (upstream's post-`checkKept` free).
    fn leave_kept(&mut self, phases: &mut Times);

    /// Upstream `d.n_costs = 0`.
    fn clear_costs(&mut self);

    /// Upstream `d.setCost(rows, ms)`.
    fn set_cost(&mut self, rows: u32, ms: f64);
}

struct HostSampler<'a, H: CostHost>(&'a mut H);

impl<H: CostHost> costs::Sampler for HostSampler<'_, H> {
    type Error = H::Error;

    fn run(&mut self) -> Result<Measured, H::Error> {
        self.0.run_sampler()
    }
}

fn map_resolve<E>(err: costs::ResolveError<E>) -> AdapterError<E> {
    match err {
        costs::ResolveError::UnsupportedWindowCosts => AdapterError::UnsupportedWindowCosts,
        costs::ResolveError::InvalidWindowMeasurements => AdapterError::InvalidWindowMeasurements,
        costs::ResolveError::Sampler(e) => AdapterError::Host(e),
    }
}

/// A kept table stands while a quick probe of one width stays within drift;
/// one that does not stand is measured again (the probe and re-save half of
/// upstream's `checkKept`).
///
/// # Errors
/// [`AdapterError::InvalidWindowMeasurements`] when the retry is invalid, or
/// the host's probe/sampler refusal.
pub fn check_kept<H: CostHost>(
    host: &mut H,
    result: &mut Resolved,
    id: Option<&Keys>,
    root: Option<&Path>,
) -> Result<(), AdapterError<H::Error>> {
    let rows = host.window_rows();
    let at = rows / 2;
    if at == 0 {
        return Ok(());
    }
    let probed = host.probe_kept(at).map_err(AdapterError::Host)?;
    if tensorfold_lanes::cost_rule::entry_holds(result.measured.ms[at - 1], probed) {
        return Ok(());
    }
    let again = host.run_sampler().map_err(AdapterError::Host)?;
    if !costs::valid(&again.ms[..rows]) {
        return Err(AdapterError::InvalidWindowMeasurements);
    }
    result.measured.ms = again.ms;
    result.measured.phases.add(again.phases);
    result.hit = false;
    result.retried = true;
    if let Some(k) = id {
        let rows = rows as u32;
        costs::save_at(
            &k.current,
            &costs::record(k.current, rows, result.measured.ms),
            root,
        );
        costs::save_at(
            &k.reference,
            &costs::record(k.reference, rows, result.measured.ms),
            root,
        );
    }
    Ok(())
}

/// Upstream: `cuda_cost_adapter.zig:57  pub fn resolve`.
///
/// # Errors
/// The shared cache resolve refusals or the host's warm/sampler refusal.
pub fn resolve<H: CostHost, C: Clock + ?Sized>(
    host: &mut H,
    clock: &C,
    id: Option<&Keys>,
    root: Option<&Path>,
) -> Result<Times, AdapterError<H::Error>> {
    let rows = host.window_rows();
    let mut result = {
        let mut sampler = HostSampler(host);
        costs::resolve(clock, id, rows as u32, root, &mut sampler).map_err(map_resolve)?
    };
    if result.hit {
        host.enter_kept(&mut result.measured.phases)
            .map_err(AdapterError::Host)?;
        let checked = check_kept(host, &mut result, id, root);
        host.leave_kept(&mut result.measured.phases);
        checked?;
    }
    host.clear_costs();
    for (i, ms) in result.measured.ms[..rows].iter().enumerate() {
        host.set_cost((i + 1) as u32, *ms);
    }
    let phases = result.measured.phases;
    eprintln!(
        "CUDA window costs: {} {rows} widths{}{}",
        if result.hit { "cached" } else { "measured" },
        if result.retried { " (reference drift retry)" } else { "" },
        if id.is_none() {
            " (cache identity unavailable)"
        } else {
            ""
        }
    );
    Ok(phases)
}

/// Upstream: `cuda_cost_adapter.zig:52  pub fn measure`. `identity` returns
/// the key or `None` (upstream `identity(...) catch null`).
///
/// # Errors
/// As [`resolve`].
pub fn measure<H: CostHost, C: Clock + ?Sized>(
    host: &mut H,
    clock: &C,
    id: Option<&Keys>,
    root: Option<&Path>,
) -> Result<Times, AdapterError<H::Error>> {
    let started = clock.now_ns();
    let mut phases = Times {
        load: (clock.now_ns() - started).max(0),
        ..Times::default()
    };
    let inner = resolve(host, clock, id, root)?;
    phases.add(inner);
    Ok(phases)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;
    use std::path::PathBuf;
    use std::rc::Rc;

    /// Mirrors `cuda_cost_adapter.zig:157  test "TF_COST_KEY_TRACE: the
    /// platform parses unset, valid and malformed text"`.
    #[test]
    fn tf_cost_key_trace_parses_unset_valid_and_malformed_text() {
        assert_eq!(parse_trace_toggle(None), Ok(None));
        assert_eq!(parse_trace_toggle(Some("1")), Ok(Some(1)));
        assert_eq!(parse_trace_toggle(Some("on")), Err(EnvError::InvalidEnvironment));
    }

    fn geometry() -> GeometryKey<'static> {
        static LINEAR: [bool; 4] = [true, true, true, false];
        static PROJ: [u8; 4] = [4, 4, 4, 4];
        GeometryKey {
            pocket: 0,
            hidden: 4096,
            intermediate: 12288,
            layers: 4,
            vocab: 248320,
            k_heads: 16,
            v_heads: 32,
            q_heads: 16,
            kv_heads: 4,
            eps: 1e-6,
            tied: false,
            context: 262144,
            linear: &LINEAR,
            embed_bits: 4,
            head_bits: 4,
            proj_bits: &PROJ,
            experts: 0,
            top_k: 0,
            expert_bits: 4,
        }
    }

    /// Port-added: the identity parts keep upstream's fixed profile prefix,
    /// field order and eleven trace names; `keys_from_parts` hashes them and
    /// separates the executable from the reference key.
    #[test]
    fn identity_parts_keep_the_exact_order_and_keys_separate_builds() {
        let g = geometry();
        let policy = PolicyKey::new(Some(512), 256, false, 64);
        assert_eq!(policy.capacity, 512);
        assert_eq!(PolicyKey::new(None, 256, true, 64).capacity, 256);
        assert_eq!(
            policy.json(),
            "{\"capacity\":512,\"kv8\":false,\"verify\":64,\"window\":256}"
        );
        let draft = draft_object(&[
            ("depth", "3".to_string()),
            ("taps", "7".to_string()),
            ("trees", "true".to_string()),
        ]);
        assert_eq!(draft, "{\"depth\":3,\"taps\":7,\"trees\":true}");
        assert_eq!(draft_plain(4, true, 16), "{\"depth\":4,\"trees\":true,\"capacity\":16}");
        let facts = KeyFacts {
            gpu: "NVIDIA GB10",
            release: "sm121 cuda13000 23/2688/131072/128/16384 draft1 own",
            geometry: g,
            policy,
            taps: &[1, 2, 3],
            kind: Kind::Mtp,
            draft: &draft,
            facts: DrafterFacts { trees: true, nodes: 9 },
            checkpoint: [0xab; 32],
            target: [0xcd; 32],
        };
        let parts = identity_parts(&facts);
        assert_eq!(parts.len(), TRACE_NAMES.len());
        assert_eq!(parts[0], "qwen35-cuda/wall-chain-greedy-v2");
        assert_eq!(parts[1], "NVIDIA GB10");
        assert_eq!(parts[5], "[1,2,3]");
        assert_eq!(parts[6], "mtp");
        assert_eq!(parts[7], draft);
        assert_eq!(parts[8], "{\"trees\":true,\"nodes\":9}");
        assert_eq!(parts[9], "ab".repeat(32));
        assert_eq!(parts[10], "cd".repeat(32));
        assert!(parts[3].starts_with("{\"pocket\":0,\"hidden\":4096,"));
        assert!(parts[3].contains("\"linear\":[true,true,true,false]"));
        assert!(parts[3].ends_with("\"experts\":0,\"top_k\":0,\"expert_bits\":4}"));
        let k = keys_from_parts(&parts, false).unwrap();
        assert_eq!(k.reference, cost_cache::reference_key(&parts.iter().map(String::as_str).collect::<Vec<_>>()));
        assert_ne!(k.current, k.reference);
        let mut other = parts.clone();
        other[1] = "another gpu".to_string();
        assert_ne!(keys_from_parts(&other, false).unwrap().current, k.current);
    }

    struct TempRoot(PathBuf);

    impl TempRoot {
        fn new(name: &str) -> TempRoot {
            let dir = std::env::temp_dir().join(format!(
                "tf-qwen35-cost-adapter-{name}-{}-{}",
                std::process::id(),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap()
                    .as_nanos()
            ));
            std::fs::create_dir_all(&dir).unwrap();
            TempRoot(dir)
        }
    }

    impl Drop for TempRoot {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    struct StepClock(i128);
    impl Clock for StepClock {
        fn now_ns(&self) -> i128 {
            self.0
        }
    }

    #[derive(Default)]
    struct HostState {
        calls: usize,
        prepare_calls: usize,
        probe: f64,
        costs: Vec<(u32, f64)>,
        clears: usize,
        entered: bool,
        left: bool,
    }

    struct Host {
        rows: usize,
        state: Rc<RefCell<HostState>>,
        runs: Vec<Measured>,
    }

    impl CostHost for Host {
        type Error = &'static str;

        fn window_rows(&self) -> usize {
            self.rows
        }

        fn run_sampler(&mut self) -> Result<Measured, &'static str> {
            let mut s = self.state.borrow_mut();
            let Some(m) = self.runs.get(s.calls) else {
                return Err("runs exhausted");
            };
            s.calls += 1;
            if m.ms[..self.rows].iter().any(|x| *x <= 0.0 || !x.is_finite()) {
                return Err("invalid");
            }
            Ok(*m)
        }

        fn enter_kept(&mut self, phases: &mut Times) -> Result<(), Self::Error> {
            let mut s = self.state.borrow_mut();
            s.entered = true;
            s.prepare_calls += 1;
            phases.warmups += 11;
            Ok(())
        }

        fn probe_kept(&mut self, _at: usize) -> Result<f64, Self::Error> {
            Ok(self.state.borrow().probe)
        }

        fn leave_kept(&mut self, phases: &mut Times) {
            self.state.borrow_mut().left = true;
            phases.reserve += 3;
        }

        fn clear_costs(&mut self) {
            let mut s = self.state.borrow_mut();
            s.clears += 1;
            s.costs.clear();
        }

        fn set_cost(&mut self, rows: u32, ms: f64) {
            self.state.borrow_mut().costs.push((rows, ms));
        }
    }

    fn measured(values: &[f64], warmups: i128) -> Measured {
        let mut out = Measured::default();
        out.ms[..values.len()].copy_from_slice(values);
        out.phases.warmups = warmups;
        out
    }

    fn keys() -> Keys {
        let refs = vec!["p"];
        Keys {
            current: cost_cache::build_key(b"exe", &refs),
            reference: cost_cache::reference_key(&refs),
        }
    }

    /// Port-added: cold resolve measures + saves + fills the draft cost table;
    /// a hit prepares modes and probes; a drifted probe reruns the sampler once,
    /// keeps the new table and saves it back; phases and log fields follow
    /// `cuda_cost_adapter.zig:57-130`.
    #[test]
    fn resolve_measures_hits_and_retries_on_a_drifted_probe() {
        let root = TempRoot::new("resolve");
        let id = keys();
        let state = Rc::new(RefCell::new(HostState::default()));
        let mut host = Host {
            rows: 4,
            state: state.clone(),
            runs: vec![measured(&[10.0, 20.0, 30.0, 40.0], 5)],
        };
        let phases = resolve(&mut host, &StepClock(100), Some(&id), Some(&root.0)).unwrap();
        assert_eq!(phases.warmups, 5);
        assert_eq!(phases.load, 0);
        {
            let s = state.borrow();
            assert_eq!(s.calls, 1);
            assert_eq!(s.clears, 1);
            assert_eq!(s.costs.len(), 4);
            assert_eq!(s.costs[0], (1, 10.0));
            assert_eq!(s.costs[3], (4, 40.0));
            assert!(!s.entered);
        }

        // hit whose probe holds: no rerun, one prepare, costs restored
        let state = Rc::new(RefCell::new(HostState { probe: 21.0, ..HostState::default() }));
        let mut host = Host { rows: 4, state: state.clone(), runs: vec![] };
        let phases = resolve(&mut host, &StepClock(200), Some(&id), Some(&root.0)).unwrap();
        // upstream: a hit's result carries elapsed(io, started) (0 here) plus prepareMode
        assert_eq!(phases.calibration, 0);
        assert_eq!(phases.warmups, 11);
        assert_eq!(phases.reserve, 3);
        {
            let s = state.borrow();
            assert!(s.entered && s.left);
            assert_eq!(s.calls, 0);
            assert_eq!(s.prepare_calls, 1);
            assert_eq!(s.costs[0], (1, 10.0));
        }

        // hit whose probe drifts (21 vs 30 is within 15%? 30-21=9 > 4.5): rerun
        let state = Rc::new(RefCell::new(HostState { probe: 12.0, ..HostState::default() }));
        let mut host = Host {
            rows: 4,
            state: state.clone(),
            runs: vec![measured(&[9.0, 18.0, 5.0, 7.0], 2)],
        };
        let phases = resolve(&mut host, &StepClock(300), Some(&id), Some(&root.0)).unwrap();
        assert_eq!(phases.warmups, 11 + 2);
        {
            let s = state.borrow();
            assert_eq!(s.calls, 1);
            assert_eq!(s.costs[0], (1, 9.0));
            assert_eq!(s.costs[2], (3, 5.0));
        }
        // the retried table is now saved: the next lookup reads 9/18/5/7
        let kept = costs::load_at(&id.current, Some(&root.0)).unwrap();
        assert_eq!(kept.ms[..4], [9.0, 18.0, 5.0, 7.0]);
        let refreshed = costs::load_at(&id.reference, Some(&root.0)).unwrap();
        assert!(costs::accepted(&refreshed, id.reference, 4));

        // measure charges the load phase before resolve
        let state = Rc::new(RefCell::new(HostState::default()));
        let mut host = Host {
            rows: 4,
            state: state.clone(),
            runs: vec![measured(&[1.0, 2.0, 3.0, 4.0], 0)],
        };
        let phases = measure(&mut host, &StepClock(50), None, Some(&root.0)).unwrap();
        // a standing clock yields zero load and calibration phases
        assert_eq!(phases.calibration, 0);
        assert_eq!(phases.load, 0);
        assert_eq!(state.borrow().calls, 1);

        // a probe that makes the retry invalid refuses
        let state = Rc::new(RefCell::new(HostState { probe: 99.0, ..HostState::default() }));
        let mut host = Host { rows: 4, state, runs: vec![] };
        assert_eq!(
            resolve(&mut host, &StepClock(0), Some(&id), Some(&root.0)).unwrap_err(),
            AdapterError::Host("runs exhausted")
        );
        // unsupported window shape
        let state = Rc::new(RefCell::new(HostState::default()));
        let mut host = Host { rows: 65, state, runs: vec![] };
        assert_eq!(
            resolve(&mut host, &StepClock(0), None, Some(&root.0)).unwrap_err(),
            AdapterError::UnsupportedWindowCosts
        );
    }
}
