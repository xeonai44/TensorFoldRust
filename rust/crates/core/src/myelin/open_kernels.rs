//! Full-model GPU profile, declarative LaunchSpec directives, and Open
//! Non-Matmul Metal 4 kernel sandbox.
//!
//! Host subset of `zig/src/core/myelin/open_kernels.zig` (394 lines):
//! limits, `LaunchSpec` and its threadgroup resolution/validation,
//! `OpenKind` names/entry points, `OpenKey`, host `OpenJournalEntry`/
//! `OpenTarget` state with journal eviction and targets JSON, `ModelProfile`
//! trace aggregation/JSON over the host `gpu_profile::Trace`, `OpenEvalOutcome`
//! and `parseLaunchSpec`. Metal pipeline compilation, dispatch/open verify
//! and device benchmark loops stay device gaps.

use super::policy::write_json_string;
use crate::gpu_profile::{Class, Trace};
use std::sync::atomic::{AtomicU64, Ordering};

/// `open_kernels.zig:8  pub const max_open_kernels`.
pub const MAX_OPEN_KERNELS: usize = 32;
/// `open_kernels.zig:9  pub const max_open_journal`.
pub const MAX_OPEN_JOURNAL: usize = 8;

/// Declarative GPU launch override parsed from `// MYELIN_TG: X[,Y[,Z]]` and
/// `// MYELIN_TGEM: BYTES` directives
/// (`open_kernels.zig:12  pub const LaunchSpec`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LaunchSpec {
    pub has_tg: bool,
    pub tg_x: u32,
    pub tg_y: u32,
    pub tg_z: u32,
    pub tgem_bytes: u32,
}

impl LaunchSpec {
    /// Upstream `LaunchSpec{}` defaults (`tg_y = tg_z = 1`).
    #[must_use]
    pub fn new() -> LaunchSpec {
        LaunchSpec {
            has_tg: false,
            tg_x: 0,
            tg_y: 1,
            tg_z: 1,
            tgem_bytes: 0,
        }
    }

    /// `open_kernels.zig:20  pub fn resolveTg` (returns the `(x, y, z)` size
    /// tuple in place of `mtl.Size.of`).
    #[must_use]
    pub fn resolve_tg(&self, def_x: u32, def_y: u32, def_z: u32) -> (u32, u32, u32) {
        if !self.has_tg || self.tg_x == 0 {
            return (def_x, def_y, def_z);
        }
        (self.tg_x, self.tg_y.max(1), self.tg_z.max(1))
    }

    /// `open_kernels.zig:25  pub fn totalThreads`.
    #[must_use]
    pub fn total_threads(&self) -> u64 {
        if !self.has_tg {
            return 0;
        }
        u64::from(self.tg_x) * u64::from(self.tg_y.max(1)) * u64::from(self.tg_z.max(1))
    }
}

/// `open_kernels.zig:43  pub const OpenKind`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
pub enum OpenKind {
    #[default]
    NormXs = 0,
    NormInput = 1,
    MlpXs = 2,
    Xsum = 3,
    GdnPost = 4,
    AttnNorm = 5,
    AttnRope = 6,
    AttnGate = 7,
    MoeGlu = 8,
    Day0AddNorm = 9,
    Day0SiluMul = 10,
    Day0Gemv = 11,
    Day0GateUp = 12,
    Day0Gemm = 13,
    Day0Qmv = 14,
    Day0Qmm = 15,
}

impl OpenKind {
    /// `open_kernels.zig:63  pub fn name` (`@tagName`).
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            OpenKind::NormXs => "norm_xs",
            OpenKind::NormInput => "norm_input",
            OpenKind::MlpXs => "mlp_xs",
            OpenKind::Xsum => "xsum",
            OpenKind::GdnPost => "gdn_post",
            OpenKind::AttnNorm => "attn_norm",
            OpenKind::AttnRope => "attn_rope",
            OpenKind::AttnGate => "attn_gate",
            OpenKind::MoeGlu => "moe_glu",
            OpenKind::Day0AddNorm => "day0_add_norm",
            OpenKind::Day0SiluMul => "day0_silu_mul",
            OpenKind::Day0Gemv => "day0_gemv",
            OpenKind::Day0GateUp => "day0_gate_up",
            OpenKind::Day0Gemm => "day0_gemm",
            OpenKind::Day0Qmv => "day0_qmv",
            OpenKind::Day0Qmm => "day0_qmm",
        }
    }

    /// `open_kernels.zig:67  pub fn entryName`.
    #[must_use]
    pub const fn entry_name(self) -> &'static str {
        match self {
            OpenKind::NormXs => "custom_kernel_q27_norm_xs_bfloat16_t_bfloat16_t_bfloat16_t_floatc_int32_t_bfloat16_t_bfloat16_t_float",
            OpenKind::NormInput => "custom_kernel_q27_norm_input_bfloat16_t_bfloat16_t_floatc_int32_t_bfloat16_t_float",
            OpenKind::MlpXs => "custom_kernel_q27_mlp_xs_bfloat16_t_bfloat16_t_int32_t_bfloat16_t_float",
            OpenKind::Xsum => "custom_kernel_q27_xsum_bfloat16_t_int32_t_float",
            OpenKind::GdnPost => "tf_delta_gdn_post",
            OpenKind::AttnNorm => "q27_head_norm",
            OpenKind::AttnRope => "q27_rope",
            OpenKind::AttnGate => "q27_gate",
            OpenKind::MoeGlu => "q27_expert_glu",
            OpenKind::Day0AddNorm => "day0_fused_add_norm",
            OpenKind::Day0SiluMul => "day0_silu_mul",
            OpenKind::Day0Gemv => "day0_gemv_bf16",
            OpenKind::Day0GateUp => "day0_fused_gate_up_silu",
            OpenKind::Day0Gemm => "day0_gemm_bf16",
            OpenKind::Day0Qmv => "day0_qmv_affine",
            OpenKind::Day0Qmm => "day0_qmm_affine",
        }
    }
}

/// `open_kernels.zig:102  pub const OpenKey`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OpenKey {
    pub kind: OpenKind,
    pub k: u32,
    pub n: u32,
    pub xs: bool,
}

impl Default for OpenKey {
    fn default() -> OpenKey {
        OpenKey {
            kind: OpenKind::NormXs,
            k: 0,
            n: 0,
            xs: true,
        }
    }
}

/// `open_kernels.zig:109  pub const OpenJournalEntry` (Metal pipeline and
/// owned source omitted).
#[derive(Clone, Debug)]
pub struct OpenJournalEntry {
    pub source: Option<String>,
    pub launch: LaunchSpec,
    pub code_sha256: [u8; 64],
    pub tx_id: u64,
    pub us: f64,
    pub gain_pct: f64,
    pub tgem: u32,
    pub occ: u32,
    pub custom: bool,
    pub label_buf: [u8; 48],
    pub label_len: u8,
}

impl Default for OpenJournalEntry {
    fn default() -> OpenJournalEntry {
        OpenJournalEntry {
            source: None,
            launch: LaunchSpec::new(),
            code_sha256: [b'0'; 64],
            tx_id: 0,
            us: 0.0,
            gain_pct: 0.0,
            tgem: 0,
            occ: 0,
            custom: false,
            label_buf: [0; 48],
            label_len: 0,
        }
    }
}

impl OpenJournalEntry {
    #[must_use]
    pub fn label(&self) -> &[u8] {
        &self.label_buf[..usize::from(self.label_len).min(self.label_buf.len())]
    }

    #[must_use]
    pub fn source(&self) -> Option<&str> {
        self.source.as_deref()
    }
}

/// `open_kernels.zig:134  pub const OpenTarget` host state (pipeline handles
/// represented by the `evolved` flag and source strings).
#[derive(Debug)]
pub struct OpenTarget {
    pub id: u32,
    pub key: OpenKey,
    pub has_baseline: bool,
    /// Host proxy for `active_pipe != null`.
    pub evolved: bool,
    pub active_launch: LaunchSpec,
    pub journal: Vec<OpenJournalEntry>,
    pub baseline_source: Option<String>,
    pub active_source: Option<String>,
    pub base_sha256: [u8; 64],
    pub active_sha256: [u8; 64],
    pub label_buf: [u8; 48],
    pub label_len: u8,
    pub calls: AtomicU64,
    pub witness_calls: AtomicU64,
    pub tx_id: u64,
    pub baseline_us: f64,
    pub active_us: f64,
    pub gain_pct: f64,
    pub base_tgem: u32,
    pub active_tgem: u32,
    pub base_occ: u32,
    pub active_occ: u32,
    pub bit_exact: bool,
    pub custom: bool,
}

impl Default for OpenTarget {
    fn default() -> OpenTarget {
        OpenTarget {
            id: 0,
            key: OpenKey::default(),
            has_baseline: false,
            evolved: false,
            active_launch: LaunchSpec::new(),
            journal: Vec::new(),
            baseline_source: None,
            active_source: None,
            base_sha256: [b'0'; 64],
            active_sha256: [b'0'; 64],
            label_buf: [0; 48],
            label_len: 0,
            calls: AtomicU64::new(0),
            witness_calls: AtomicU64::new(0),
            tx_id: 0,
            baseline_us: 0.0,
            active_us: 0.0,
            gain_pct: 0.0,
            base_tgem: 0,
            active_tgem: 0,
            base_occ: 0,
            active_occ: 0,
            bit_exact: true,
            custom: false,
        }
    }
}

impl OpenTarget {
    /// `open_kernels.zig:168  pub fn label`.
    #[must_use]
    pub fn label(&self) -> &[u8] {
        if usize::from(self.label_len) > 0 {
            &self.label_buf[..usize::from(self.label_len).min(self.label_buf.len())]
        } else {
            b"BASELINE"
        }
    }

    /// `open_kernels.zig:172  pub fn pushJournal` (evicts the oldest at 8).
    pub fn push_journal(&mut self, entry: OpenJournalEntry) {
        if self.journal.len() == MAX_OPEN_JOURNAL {
            self.journal.remove(0);
        }
        self.journal.push(entry);
    }

    /// `open_kernels.zig:180  pub fn popJournal`.
    pub fn pop_journal(&mut self) -> Option<OpenJournalEntry> {
        self.journal.pop()
    }

    /// `open_kernels.zig:188  pub fn deinit` (Rust drops owned sources; the
    /// journal is cleared explicitly).
    pub fn deinit(&mut self) {
        self.journal.clear();
        self.baseline_source = None;
        self.active_source = None;
    }
}

/// Real full-model GPU timing breakdown captured from a single profiled
/// decode round via `core.gpu_profile.Trace`
/// (`open_kernels.zig:201  pub const ModelProfile`).
#[derive(Clone, Debug, PartialEq)]
pub struct ModelProfile {
    pub sampled_rounds: u64,
    pub ts_ms: i64,
    pub total_us: f64,
    pub class_us: [f64; Class::COUNT],
    pub class_calls: [u64; Class::COUNT],
}

impl Default for ModelProfile {
    fn default() -> ModelProfile {
        ModelProfile {
            sampled_rounds: 0,
            ts_ms: 0,
            total_us: 0.0,
            class_us: [0.0; Class::COUNT],
            class_calls: [0; Class::COUNT],
        }
    }
}

impl ModelProfile {
    /// `open_kernels.zig:211  pub fn captureFromTrace`.
    pub fn capture_from_trace(&mut self, tr: &Trace, ts_ms: i64) {
        let rounds = tr.rounds();
        if rounds == 0 {
            return;
        }
        let r = rounds as f64;
        let mut tot = 0.0;
        for kind in Class::ALL {
            let i = kind.index();
            self.class_calls[i] = tr.calls(kind) / rounds;
            self.class_us[i] = (tr.seconds(kind) * 1e6) / r;
            tot += self.class_us[i];
        }
        self.total_us = tot;
        self.sampled_rounds += rounds;
        self.ts_ms = ts_ms;
    }

    /// `open_kernels.zig:224  pub fn writeJson`.
    #[must_use]
    pub fn write_json(&self) -> String {
        let dense = self.class_us[Class::Dense.index()] + self.class_us[Class::Experts.index()];
        let gdn = self.class_us[Class::GdnPrepare.index()]
            + self.class_us[Class::GdnScan.index()]
            + self.class_us[Class::GdnGate.index()]
            + self.class_us[Class::StatePublish.index()];
        let attn = self.class_us[Class::AttentionPrepare.index()]
            + self.class_us[Class::Attention.index()];
        let norm_mlp = self.class_us[Class::Norm.index()]
            + self.class_us[Class::Xsum.index()]
            + self.class_us[Class::Activation.index()];
        let glue = self.class_us[Class::Embedding.index()]
            + self.class_us[Class::Copy.index()]
            + self.class_us[Class::Route.index()];
        let inv = if self.total_us > 0.0 {
            100.0 / self.total_us
        } else {
            0.0
        };
        let mut o = format!(
            "{{\"sampled\":{},\"rounds\":{},\"ts\":{},\"total_us\":{:.1},\"buckets\":{{\"matmuls_us\":{:.1},\"matmuls_pct\":{:.1},\"deltanet_us\":{:.1},\"deltanet_pct\":{:.1},\"attention_us\":{:.1},\"attention_pct\":{:.1},\"norm_mlp_us\":{:.1},\"norm_mlp_pct\":{:.1},\"glue_us\":{:.1},\"glue_pct\":{:.1}}},\"classes\":[",
            self.sampled_rounds > 0,
            self.sampled_rounds,
            self.ts_ms,
            self.total_us,
            dense,
            dense * inv,
            gdn,
            gdn * inv,
            attn,
            attn * inv,
            norm_mlp,
            norm_mlp * inv,
            glue,
            glue * inv
        );
        let mut first = true;
        for cls in Class::ALL {
            let i = cls.index();
            if self.class_calls[i] == 0 && self.class_us[i] == 0.0 {
                continue;
            }
            if !first {
                o.push(',');
            }
            first = false;
            o.push_str(&format!(
                "{{\"name\":\"{}\",\"calls\":{},\"us\":{:.1},\"pct\":{:.1}}}",
                cls.tag(),
                self.class_calls[i],
                self.class_us[i],
                self.class_us[i] * inv
            ));
        }
        o.push_str("]}");
        o
    }
}

/// `open_kernels.zig:240  pub const OpenCompileResult` (pipeline omitted).
#[derive(Clone, Debug)]
pub struct OpenCompileResult {
    pub launch: LaunchSpec,
    pub source_owned: String,
    pub code_sha256: [u8; 64],
    pub compile_ms: f64,
}

/// `open_kernels.zig:249  pub const OpenEvalOutcome`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct OpenEvalOutcome {
    pub passed_exact: bool,
    pub bit_exact: bool,
    pub max_abs_err: f32,
    pub baseline_us: f64,
    pub candidate_us: f64,
    pub gain_pct: f64,
    pub base_tgem: u32,
    pub cand_tgem: u32,
    pub base_occ: u32,
    pub cand_occ: u32,
}

/// Parses declarative `// MYELIN_TG: X[, Y[, Z]]` and `// MYELIN_TGEM: BYTES`
/// directives from Metal 4 source
/// (`open_kernels.zig:263  pub fn parseLaunchSpec`).
#[must_use]
pub fn parse_launch_spec(src: &str) -> LaunchSpec {
    let mut out = LaunchSpec::new();
    for raw in src.split('\n') {
        let line = raw.trim_matches(|c| c == ' ' || c == '\t' || c == '\r');
        if let Some(pos) = line.find("MYELIN_TG:") {
            let rest = line[pos + "MYELIN_TG:".len()..].trim_matches(|c| c == ' ' || c == '\t');
            let mut dims = [0u32, 1, 1];
            for (i, p) in rest.split(',').take(3).enumerate() {
                let tok = p.trim_matches(|c| c == ' ' || c == '\t' || c == ';');
                dims[i] = tok.parse::<u32>().unwrap_or(0);
            }
            if dims[0] > 0 {
                out.has_tg = true;
                out.tg_x = dims[0];
                out.tg_y = dims[1].max(1);
                out.tg_z = dims[2].max(1);
            }
        }
        if let Some(pos) = line.find("MYELIN_TGEM:") {
            let rest = line[pos + "MYELIN_TGEM:".len()..]
                .trim_matches(|c| c == ' ' || c == '\t' || c == ';');
            let end = rest.find([' ', '\t', ';']).unwrap_or(rest.len());
            if let Ok(v) = rest[..end].parse::<u32>() {
                out.tgem_bytes = v;
            }
        }
    }
    out
}

/// Validates declarative launch geometry fail-closed against pipeline
/// occupancy and Apple Silicon 32 KB TGEM cap
/// (`open_kernels.zig:295  pub fn validateLaunchSpec`).
#[must_use]
pub fn validate_launch_spec(spec: LaunchSpec, max_threads: usize) -> Option<&'static str> {
    if spec.has_tg {
        let tot = spec.total_threads();
        if tot == 0 {
            return Some("MYELIN_TG must specify positive threadgroup dimensions");
        }
        if tot > max_threads as u64 || tot > 1024 {
            return Some("MYELIN_TG exceeds pipeline maxTotalThreadsPerThreadgroup");
        }
    }
    if spec.tgem_bytes > 32768 {
        return Some("MYELIN_TGEM exceeds 32768-byte Apple Silicon threadgroup memory limit");
    }
    if spec.tgem_bytes % 16 != 0 {
        return Some("MYELIN_TGEM must be a multiple of 16 bytes");
    }
    None
}

/// `open_kernels.zig:352  pub fn writeOpenTargetsJson`.
#[must_use]
pub fn write_open_targets_json(targets: &[OpenTarget]) -> String {
    let mut o = String::from("[");
    for (i, t) in targets.iter().enumerate() {
        if i > 0 {
            o.push(',');
        }
        let calls = t.calls.load(Ordering::Relaxed);
        let wcalls = t.witness_calls.load(Ordering::Relaxed);
        let evolved = t.evolved;
        o.push_str(&format!(
            "{{\"id\":{},\"kind\":\"{}\",\"entry\":\"{}\",\"k\":{},\"n\":{},\"xs\":{},\"calls\":{},\"evolved\":{},\"custom\":{},\"witness_calls\":{},\"witness_proven\":{},\"journal_depth\":{},\"tx_id\":{},\"code_sha256\":\"{}\",\"baseline_us\":{:.2},\"active_us\":{:.2},\"gain_pct\":{:.2},\"base_tgem\":{},\"active_tgem\":{},\"base_occ\":{},\"active_occ\":{},\"launch_tg\":[{},{},{}],\"launch_tgem\":{},\"bit_exact\":{},\"label\":",
            t.id,
            t.key.kind.name(),
            t.key.kind.entry_name(),
            t.key.k,
            t.key.n,
            t.key.xs,
            calls,
            evolved,
            t.custom,
            wcalls,
            evolved && wcalls > 0,
            t.journal.len(),
            t.tx_id,
            String::from_utf8_lossy(&t.active_sha256),
            t.baseline_us,
            t.active_us,
            t.gain_pct,
            t.base_tgem,
            t.active_tgem,
            t.base_occ,
            t.active_occ,
            t.active_launch.tg_x,
            t.active_launch.tg_y,
            t.active_launch.tg_z,
            t.active_launch.tgem_bytes,
            t.bit_exact
        ));
        write_json_string(&mut o, t.label());
        o.push('}');
    }
    o.push(']');
    o
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `open_kernels.zig:339` test "declarative launch spec parser and
    /// fail-closed validator".
    #[test]
    fn declarative_launch_spec_parser_and_fail_closed_validator() {
        let s = parse_launch_spec(
            "// MYELIN_TG: 128, 2, 1\n// MYELIN_TGEM: 4096\nkernel void k() {}",
        );
        assert!(s.has_tg);
        assert_eq!(128, s.tg_x);
        assert_eq!(2, s.tg_y);
        assert_eq!(4096, s.tgem_bytes);
        assert_eq!(None, validate_launch_spec(s, 1024));
        assert!(validate_launch_spec(s, 128).is_some());
        let bad = parse_launch_spec("// MYELIN_TGEM: 65536\nkernel void k() {}");
        assert!(validate_launch_spec(bad, 1024).is_some());
    }

    /// Mirrors `open_kernels.zig:357` test "model profile aggregates GPU classes
    /// cleanly into buckets".
    #[test]
    fn model_profile_aggregates_gpu_classes_cleanly_into_buckets() {
        let tr = Trace::with_report_every(true, 0);
        tr.record(Class::Dense, 0.020);
        tr.record(Class::GdnScan, 0.006);
        tr.record(Class::Attention, 0.002);
        tr.record(Class::Norm, 0.0015);
        tr.record(Class::Activation, 0.0005);
        tr.round();
        let mut mp = ModelProfile::default();
        mp.capture_from_trace(&tr, 1234);
        assert_eq!(1, mp.sampled_rounds);
        let w = mp.write_json();
        assert!(w.contains("\"sampled\":true"));
        assert!(w.contains("\"matmuls_pct\":66.7"));
    }

    /// Port-added: launch resolution/validation messages, OpenKind wording,
    /// journal eviction and target JSON rendering.
    #[test]
    fn launch_resolution_kinds_journal_and_targets_json() {
        let def = LaunchSpec::new();
        assert_eq!((8, 4, 2), def.resolve_tg(8, 4, 2));
        assert_eq!(0, def.total_threads());
        let tg = LaunchSpec {
            has_tg: true,
            tg_x: 16,
            tg_y: 0,
            tg_z: 2,
            tgem_bytes: 32,
        };
        assert_eq!((16, 1, 2), tg.resolve_tg(8, 4, 2));
        assert_eq!(32, tg.total_threads());
        assert_eq!(None, validate_launch_spec(tg, 32));
        assert_eq!(
            Some("MYELIN_TG must specify positive threadgroup dimensions"),
            validate_launch_spec(
                LaunchSpec {
                    has_tg: true,
                    tg_x: 0,
                    ..LaunchSpec::new()
                },
                1024
            )
        );
        assert_eq!(
            Some("MYELIN_TG exceeds pipeline maxTotalThreadsPerThreadgroup"),
            validate_launch_spec(
                LaunchSpec {
                    has_tg: true,
                    tg_x: 2048,
                    ..LaunchSpec::new()
                },
                4096
            )
        );
        assert_eq!(
            Some("MYELIN_TGEM exceeds 32768-byte Apple Silicon threadgroup memory limit"),
            validate_launch_spec(
                LaunchSpec {
                    tgem_bytes: 32769,
                    ..LaunchSpec::new()
                },
                1024
            )
        );
        assert_eq!(
            Some("MYELIN_TGEM must be a multiple of 16 bytes"),
            validate_launch_spec(
                LaunchSpec {
                    tgem_bytes: 8,
                    ..LaunchSpec::new()
                },
                1024
            )
        );
        // parser: later TG directive wins, semicolons terminate TGEM, bad TG ignored
        let p = parse_launch_spec(
            "// MYELIN_TG: 4\n// MYELIN_TG: 64, ; // MYELIN_TGEM: 128 ;\n// MYELIN_TG: 0, 9",
        );
        assert_eq!((64, 1, 1), (p.tg_x, p.tg_y, p.tg_z));
        assert_eq!(128, p.tgem_bytes);
        assert_eq!("norm_xs", OpenKind::NormXs.name());
        assert_eq!("day0_qmm", OpenKind::Day0Qmm.name());
        assert_eq!("q27_expert_glu", OpenKind::MoeGlu.entry_name());
        assert!(OpenKind::NormXs.entry_name().starts_with("custom_kernel_q27_norm_xs"));

        let mut target = OpenTarget {
            id: 3,
            key: OpenKey {
                kind: OpenKind::AttnRope,
                k: 64,
                n: 128,
                xs: false,
            },
            evolved: true,
            active_launch: tg,
            baseline_us: 12.345,
            active_us: 10.0,
            gain_pct: 19.0,
            tx_id: 7,
            custom: true,
            ..OpenTarget::default()
        };
        target.calls.store(5, Ordering::Relaxed);
        target.witness_calls.store(2, Ordering::Relaxed);
        target.active_sha256 = [b'a'; 64];
        target.label_buf[..2].copy_from_slice(b"my");
        target.label_len = 2;
        assert_eq!(b"my", target.label());
        assert_eq!(b"BASELINE", OpenTarget::default().label());
        for i in 0..10u64 {
            let mut e = OpenJournalEntry {
                tx_id: i,
                ..OpenJournalEntry::default()
            };
            e.source = Some("src".to_owned());
            target.push_journal(e);
        }
        assert_eq!(MAX_OPEN_JOURNAL, target.journal.len());
        assert_eq!(2, target.journal[0].tx_id);
        assert_eq!(9, target.pop_journal().unwrap().tx_id);
        assert_eq!(None, OpenJournalEntry::default().source());

        let json = write_open_targets_json(&[target]);
        assert!(json.starts_with("[{\"id\":3,\"kind\":\"attn_rope\""));
        assert!(json.contains("\"entry\":\"q27_rope\""));
        assert!(json.contains("\"calls\":5"));
        assert!(json.contains("\"evolved\":true"));
        assert!(json.contains("\"witness_proven\":true"));
        assert!(json.contains("\"journal_depth\":7"));
        assert!(json.contains("\"launch_tg\":[16,0,2]"));
        assert!(json.contains("\"launch_tgem\":32"));
        assert!(json.contains("\"label\":\"my\""));
        assert_eq!("[]", write_open_targets_json(&[]));
    }
}
