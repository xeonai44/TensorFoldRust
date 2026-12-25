//! The execution witness's Qwen3.8-27B-class Metal path: 9B/27B text and drafted 27B + DFlash2.
//!
//! Port of `zig/src/native/qwen27_witness.zig` (306 lines) and its 11
//! device-free walks (`qwen27_witness_test.zig`). The host/model view
//! `bind` reads becomes [`HostView`]/[`DraftBindView`]; the rights are the
//! same. `serve`'s close wrapper rides the host's Engine seam (device gap).

use crate::config::Config;
use crate::dflash::config::{Config as DraftConfig, Variant};
use crate::dflash::operators::{Mode, Preparation};
use tensorfold_core::disk_identity::Profile;
use tensorfold_core::weights_witness::{self, Wanted, WitnessBackend};
use tensorfold_engine::open::Open;
use tensorfold_metal::built::Built;
use tensorfold_core::sha2::Sha256;
use std::path::Path;

/// The path of a qualified drafted Qwen3.8-27B Metal load (`text+dflash2`).
///
/// Upstream: `qwen27_witness.zig:11  pub const drafted_27b_path`.
pub const DRAFTED_27B_PATH: &str = "qwen3_5-27b/metal/tp1/mlx-q4g64/text+dflash2";

/// The path of a qualified geometry (`q.model.supported`), every module affine 4-bit in groups of 64; else null.
///
/// Upstream: `qwen27_witness.zig:14  pub fn pathOf`.
#[must_use]
pub fn path_of(c: &Config, widths_tag: u64) -> Option<&'static str> {
    if widths_tag != 0
        || c.looped
        || c.tied_head
        || c.ranks != 1
        || c.vocab != 248320
    {
        return None;
    }
    if c.experts == 0 && c.hidden == 4096 && c.layers == 32 {
        return Some("qwen3_5-9b/metal/tp1/mlx-q4g64/text");
    }
    if c.experts == 0 && c.hidden == 5120 && c.layers == 64 {
        return Some("qwen3_5-27b/metal/tp1/mlx-q4g64/text");
    }
    None
}

/// The path of a qualified drafted Qwen3.8-27B load with a stock DFlash2 drafter; else null.
///
/// Upstream: `qwen27_witness.zig:24  pub fn draftedPathOf`.
#[must_use]
pub fn drafted_path_of(
    c: &Config,
    widths_tag: u64,
    dc: &DraftConfig,
) -> Option<&'static str> {
    if widths_tag != 0
        || c.looped
        || c.tied_head
        || c.ranks != 1
        || c.vocab != 248320
    {
        return None;
    }
    if c.experts != 0 || c.hidden != 5120 || c.layers != 64 {
        return None;
    }
    if dc.variant != Variant::Dflash2 {
        return None;
    }
    dc.require_stock().ok()?;
    dc.bind(c.hidden, c.vocab, c.layers).ok()?;
    Some(DRAFTED_27B_PATH)
}

/// Loaded DFlash2 head, configuration, preparation, and drafting settings bound by `engine`.
///
/// Upstream: `qwen27_witness.zig:34  pub const DraftFacts`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DraftFacts {
    pub config: DraftConfig,
    pub mode: Mode,
    pub quantization_verified: bool,
    pub default_proposal_parity: bool,
    pub preparation_sha256: [u8; 32],
    pub prepared_kind: u8,
    pub prepared_count: u64,
    pub head_n: u64,
    pub head_k: u64,
    pub head_bits: u64,
    pub head_group: u64,
    pub head_tile: u64,
    pub head_raw: bool,
    pub head_remapped: bool,
    pub head_spans: [[u32; 2]; 2],
    pub tree_block: u64,
    pub absorb_batch: bool,
    pub nodes: u64,
    pub draft_slots: u64,
    pub adaptive_block: bool,
    pub slot_resume: bool,
    pub serial_copy_match: i64,
    pub copy_rows: u64,
}

fn val_bool(h: &mut Sha256, v: bool) {
    weights_witness::field(h, &[u8::from(v)]);
}
fn val_u8(h: &mut Sha256, v: u8) {
    weights_witness::field(h, &[v]);
}
fn val_u32(h: &mut Sha256, v: u32) {
    weights_witness::field(h, &v.to_le_bytes());
}
fn val_u64(h: &mut Sha256, v: u64) {
    weights_witness::field(h, &v.to_le_bytes());
}
fn val_i64(h: &mut Sha256, v: i64) {
    weights_witness::field(h, &v.to_le_bytes());
}
fn val_f32(h: &mut Sha256, v: f32) {
    weights_witness::field(h, &v.to_bits().to_le_bytes());
}
fn val_f64(h: &mut Sha256, v: f64) {
    weights_witness::field(h, &v.to_bits().to_le_bytes());
}
fn val_mode(h: &mut Sha256, m: Mode) {
    let v: u8 = match m {
        Mode::Bf16Reference => 0,
        Mode::PreparedQ4Reference => 1,
        Mode::PythonQ4g64 => 2,
    };
    val_u8(h, v);
}
fn val_variant(h: &mut Sha256, v: Variant) {
    let x: u8 = match v {
        Variant::Dflash2 => 0,
        Variant::V1 => 1,
    };
    val_u8(h, x);
}

fn hash_draft(h: &mut Sha256, d: &DraftFacts) {
    weights_witness::field(h, b"dflash-v1");
    let c = &d.config;
    val_variant(h, c.variant);
    val_u32(h, c.hidden);
    val_u32(h, c.intermediate);
    val_u32(h, c.layers);
    val_u32(h, c.vocab);
    val_u32(h, c.heads);
    val_u32(h, c.kv_heads);
    val_u32(h, c.head_dim);
    val_u32(h, c.target_layers);
    val_u32(h, c.block);
    val_u32(h, c.mask);
    val_u32(h, c.window);
    val_u32(h, c.group);
    val_u32(h, c.conv);
    val_u32(h, c.rank);
    val_u32(h, c.topk);
    val_f32(h, c.eps);
    val_f64(h, c.theta);
    let tap_count = c.tap_count.max(5).min(c.taps.len() as u32) as usize;
    for &tap in &c.taps[..tap_count] {
        val_u32(h, tap);
    }
    for &is_full in &c.full {
        val_bool(h, is_full);
    }
    val_u32(h, c.history);
    val_mode(h, d.mode);
    val_bool(h, d.quantization_verified);
    val_bool(h, d.default_proposal_parity);
    weights_witness::field(h, &d.preparation_sha256);
    val_u8(h, d.prepared_kind);
    val_u64(h, d.prepared_count);
    val_u64(h, d.head_n);
    val_u64(h, d.head_k);
    val_u64(h, d.head_bits);
    val_u64(h, d.head_group);
    val_u64(h, d.head_tile);
    val_bool(h, d.head_raw);
    val_bool(h, d.head_remapped);
    for span in d.head_spans {
        val_u32(h, span[0]);
        val_u32(h, span[1]);
    }
    val_u64(h, d.tree_block);
    val_bool(h, d.absorb_batch);
    val_u64(h, d.nodes);
    val_u64(h, d.draft_slots);
    val_bool(h, d.adaptive_block);
    val_bool(h, d.slot_resume);
    val_i64(h, d.serial_copy_match);
    val_u64(h, d.copy_rows);
}

/// What the path binds beside the weights: the libraries the load built, the GPU, the profile and the served shape.
///
/// Upstream: `qwen27_witness.zig:109  pub const Qwen27`.
pub struct Qwen27 {
    /// Every library and pipeline the load built, each with its compile options (`mtl.built`).
    pub kernels: [u8; 32],
    /// The chip, hashed with the OS build: the OS's compiler builds the GPU code.
    pub device: String,
    pub tensor_units: bool,
    pub profile: Profile<'static>,
    /// Context, streams, a pass's prompt rows, verify window, KV pages, K/V growth step, copies and the lone path.
    pub words: [u64; 8],
    /// Non-null when serving drafted Qwen3.8-27B + DFlash2.
    pub draft: Option<DraftFacts>,
    /// The load's library builds, watched from before the weights load until `bind`.
    pub built: Option<Built>,
}

impl Default for Qwen27 {
    fn default() -> Qwen27 {
        Qwen27 {
            kernels: [0; 32],
            device: String::new(),
            tensor_units: false,
            profile: Profile::new("qwen3_5", "metal"),
            words: [0; 8],
            draft: None,
            built: None,
        }
    }
}

impl WitnessBackend for Qwen27 {
    const DOMAIN: &'static str = "tensorfold qwen27 metal engine witness v1";

    fn stamp(&mut self, _paths: &mut Vec<std::path::PathBuf>) {}

    fn keep(&mut self, h: &mut Sha256) {
        weights_witness::field(h, &self.kernels);
        tensorfold_core::disk_identity::machine(h, &self.device);
        weights_witness::field(h, &[u8::from(self.tensor_units)]);
        tensorfold_core::disk_identity::profile(h, &self.profile);
        if let Some(d) = &self.draft {
            hash_draft(h, d);
        }
    }

    fn tail(&self) -> Vec<u8> {
        self.words.iter().flat_map(|v| v.to_ne_bytes()).collect()
    }
}

/// One engine's attestation over the Qwen27 backend.
pub type Witness = weights_witness::Witness<Qwen27>;

/// Before weights load: the opt-in flag, one Mac and text (with optional DFlash2 drafter); no SenseNova or steering.
///
/// Upstream: `qwen27_witness.zig:156  pub fn wanted`.
#[must_use]
pub fn wanted(o: &Open<'_>) -> bool {
    let w = Wanted {
        execution_witness: o.execution_witness,
        tp: o.tp,
        vision: o.vision.is_some(),
        glp: o.glp.is_some(),
        slide: o.slide,
        record: o.record.is_some(),
        learn: o.learn.is_some(),
        recall: o.recall,
        mtp_drafts: o.mtp_drafts,
        drafter: o.drafter,
    };
    weights_witness::wanted_with_drafter(&w) && o.model_type != "sensenova_loop"
}

/// Before the load: stamps every weight file and watches the libraries the load builds; null when `o` is off the path.
///
/// Upstream: `qwen27_witness.zig:161  pub fn begin`.
pub fn begin(o: &Open<'_>) -> Option<Witness> {
    if !wanted(o) {
        return None;
    }
    let drafter = if o.drafts { o.drafter } else { None };
    let mut w = weights_witness::Witness::open_or_failed_with_extra(
        o.dir,
        drafter.map(Path::new),
        Qwen27::default(),
    );
    if w.stamp_count() == 0 {
        return Some(w); // hash_failed already: nothing to watch
    }
    w.backend.built = Some(Built::new());
    if let Some(b) = w.backend.built.as_mut() {
        let _ = b.watch(); // refused while another load is watched: then void, and `bind` leaves the path
    }
    Some(w)
}

/// Stops watching builds, after any report in flight; null when the record is not whole or the watch was lost.
fn stop_watching(w: &mut Witness) -> Option<[u8; 32]> {
    let b = w.backend.built.as_mut()?;
    b.stop()
}

/// The facts the host gives once loaded, given directly for an undrafted path.
///
/// Upstream: `qwen27_witness.zig:176  pub fn set`.
pub fn set(
    w: &mut Witness,
    path: &'static str,
    kernel_digest: [u8; 32],
    device: &str,
    tensor_units: bool,
    words: [u64; 8],
) {
    w.path = Some(path);
    w.backend.kernels = kernel_digest;
    w.backend.device = device.to_string();
    w.backend.tensor_units = tensor_units;
    w.backend.words = words;
    w.backend.draft = None;
}

/// The facts the host gives once loaded, given directly for the drafted 27B + DFlash2 path.
///
/// Upstream: `qwen27_witness.zig:187  pub fn setDrafted`.
pub fn set_drafted(
    w: &mut Witness,
    path: &'static str,
    kernel_digest: [u8; 32],
    device: &str,
    tensor_units: bool,
    words: [u64; 8],
    draft: DraftFacts,
) {
    set(w, path, kernel_digest, device, tensor_units, words);
    w.backend.draft = Some(draft);
}

/// What `bindDraft` reads from the loaded draft model.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DraftBindView {
    pub config: DraftConfig,
    pub preparation: Preparation,
    pub prepared_count: usize,
    pub tiled_count: usize,
    pub tree_block: u32,
    pub absorb_batch: bool,
    pub head_n: u64,
    pub head_k: u64,
    pub head_bits: u64,
    pub head_group: u64,
    pub head_tile: u64,
    pub head_raw: bool,
    pub head_remapped: bool,
}

/// What `bind` reads from the loaded host (`qwen27_served.zig`).
#[derive(Clone, Debug)]
pub struct HostView {
    pub ane: bool,
    pub idle_release: bool,
    pub steer: bool,
    pub mtp: bool,
    pub sn_mtp: bool,
    pub vision: bool,
    pub config: Config,
    pub widths_tag: u64,
    pub device_name: String,
    pub tensor_units: bool,
    pub context_window: u64,
    pub slots: u64,
    pub chunk: u64,
    pub window: u64,
    pub paged: bool,
    pub kv_step: Option<u64>,
    pub copies: bool,
    pub lone: bool,
    pub nodes: u32,
    pub draft_slots: u32,
    pub draft_block_enabled: bool,
    pub slot_resume: bool,
    pub serial_copy_match: i64,
    pub copy_rows: u32,
    pub draft: Option<DraftBindView>,
}

impl HostView {
    pub fn of(config: Config) -> HostView {
        HostView {
            ane: false,
            idle_release: false,
            steer: false,
            mtp: false,
            sn_mtp: false,
            vision: false,
            config,
            widths_tag: 0,
            device_name: "host device".into(),
            tensor_units: true,
            context_window: 32768,
            slots: 4,
            chunk: 512,
            window: 16,
            paged: false,
            kv_step: None,
            copies: false,
            lone: false,
            nodes: 15,
            draft_slots: 8,
            draft_block_enabled: false,
            slot_resume: true,
            serial_copy_match: 5,
            copy_rows: 48,
            draft: None,
        }
    }
}

fn bind_draft(dm: &DraftBindView, h: &HostView) -> Option<DraftFacts> {
    dm.preparation.check().ok()?;
    if dm.preparation.mode == Mode::PythonQ4g64 {
        return None;
    }
    let prep_count = dm.prepared_count;
    let tiled_count = dm.tiled_count;
    let kind: u8 = match dm.preparation.mode {
        Mode::Bf16Reference => {
            if prep_count != 0 || tiled_count != 0 {
                return None;
            }
            0
        }
        Mode::PreparedQ4Reference => {
            if prep_count == dm.config.linear_count() && tiled_count == 0 {
                1
            } else if tiled_count == dm.config.linear_count() && prep_count == 0 {
                2
            } else {
                return None;
            }
        }
        Mode::PythonQ4g64 => return None,
    };
    let count: u64 = if kind == 1 {
        prep_count as u64
    } else if kind == 2 {
        tiled_count as u64
    } else {
        0
    };
    let remapped = dm.head_remapped;
    let spans = if remapped {
        crate::dflash::runtime_head::SPANS
    } else {
        [[0, 0], [0, 0]]
    };
    Some(DraftFacts {
        config: dm.config,
        mode: dm.preparation.mode,
        quantization_verified: dm.preparation.quantization_verified,
        default_proposal_parity: dm.preparation.default_proposal_parity,
        preparation_sha256: dm.preparation.source_sha256,
        prepared_kind: kind,
        prepared_count: count,
        head_n: dm.head_n,
        head_k: dm.head_k,
        head_bits: dm.head_bits,
        head_group: dm.head_group,
        head_tile: dm.head_tile,
        head_raw: dm.head_raw,
        head_remapped: remapped,
        head_spans: spans,
        tree_block: u64::from(dm.tree_block),
        absorb_batch: dm.absorb_batch,
        nodes: u64::from(h.nodes),
        draft_slots: u64::from(h.draft_slots),
        adaptive_block: h.draft_block_enabled,
        slot_resume: h.slot_resume,
        serial_copy_match: h.serial_copy_match,
        copy_rows: u64::from(h.copy_rows),
    })
}

/// After the load: true when host `h` (qwen27_served.zig) serves the path as loaded; the witness then holds its facts.
///
/// Upstream: `qwen27_witness.zig:267  pub fn bind`.
pub fn bind(w: &mut Witness, h: &HostView) -> bool {
    let kernels: [u8; 32] = if w.backend.built.is_none() {
        [0; 32]
    } else {
        match stop_watching(w) {
            Some(d) => d,
            None => return false,
        }
    };
    if h.ane || h.idle_release || h.steer || h.mtp || h.sn_mtp || h.vision {
        return false;
    }
    let name = h.device_name.clone();
    let words = [
        h.context_window,
        h.slots,
        h.chunk,
        h.window,
        u64::from(h.paged),
        h.kv_step.unwrap_or(0),
        u64::from(h.copies),
        u64::from(h.lone),
    ];
    if let Some(d) = &h.draft {
        if !w.has_extra {
            return false;
        }
        let dc = d.config;
        let Some(path) = drafted_path_of(&h.config, h.widths_tag, &dc) else {
            return false;
        };
        let Some(facts) = bind_draft(d, h) else {
            return false;
        };
        set_drafted(w, path, kernels, &name, h.tensor_units, words, facts);
        return true;
    }
    if w.has_extra {
        return false;
    }
    let Some(path) = path_of(&h.config, h.widths_tag) else {
        return false;
    };
    set(w, path, kernels, &name, h.tensor_units, words);
    true
}

/// A witness the host did not adopt (a refusal, a failure or another path), its watch stopped and freed.
///
/// Upstream: `qwen27_witness.zig:299  pub fn release`.
pub fn release(w: Option<Witness>) {
    if let Some(mut x) = w {
        if !x.adopted {
            let _ = stop_watching(&mut x);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicI8, Ordering};
    use std::sync::{Mutex, MutexGuard};
    use tensorfold_core::engine_witness::{Facts, Reason};
    use tensorfold_core::sha2::Digest;
    use tensorfold_core::profile::{Class, Entry, Switch, Syntax};

    static TEST_LOCK: Mutex<()> = Mutex::new(());
    fn lock() -> MutexGuard<'static, ()> {
        TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner())
    }

    static ENV: AtomicI8 = AtomicI8::new(0);
    fn env_read(_: &str) -> Option<String> {
        match ENV.load(Ordering::SeqCst) {
            1 => Some("1".into()),
            _ => None,
        }
    }

    static ROW: Entry = Entry {
        id: Switch::TfQwenKvPagesAll,
        families: &["qwen3_5"],
        backend: "metal",
        class: Class::Arithmetic,
        syntax: Syntax::One,
        effect: "test arithmetic",
        evidence: "test fixture",
        members: None,
        scopes: None,
        report_values: None,
        redact: false,
        stable: None,
        on_with: None,
    };

    struct TempDir {
        root: PathBuf,
    }
    impl TempDir {
        fn new(tag: &str) -> TempDir {
            static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
            let root = std::env::temp_dir().join(format!(
                "tf-qwen27-witness-{}-{}-{tag}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            let _ = std::fs::remove_dir_all(&root);
            std::fs::create_dir_all(&root).unwrap();
            TempDir { root }
        }
    }
    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.root);
        }
    }

    struct Checkpoint {
        tmp: TempDir,
    }
    impl Checkpoint {
        fn init(size: usize) -> Checkpoint {
            Checkpoint::init_config(r#"{"model_type":"qwen3_5"}"#, size)
        }
        fn init_config(config: &str, size: usize) -> Checkpoint {
            let tmp = TempDir::new("ckpt");
            std::fs::write(tmp.root.join("config.json"), config).unwrap();
            let c = Checkpoint { tmp };
            c.shard("model.safetensors", size, 0, None);
            c
        }
        fn dir(&self) -> &Path {
            &self.tmp.root
        }
        fn rewrite(&self, name: &str, data: &[u8]) {
            let path = self.tmp.root.join(name);
            let before = std::fs::metadata(&path).ok().and_then(|m| m.modified().ok());
            if let Some(parent) = path.parent() {
                std::fs::create_dir_all(parent).unwrap();
            }
            std::fs::write(&path, data).unwrap();
            if let Some(before) = before {
                let f = std::fs::OpenOptions::new().write(true).open(&path).unwrap();
                f.set_modified(before + std::time::Duration::from_secs(1)).unwrap();
            }
        }
        fn shard(&self, name: &str, size: usize, at: usize, byte: Option<u8>) {
            let header = format!(
                "{{\"w\":{{\"dtype\":\"U8\",\"shape\":[{size}],\"data_offsets\":[0,{size}]}}}}"
            );
            let mut bytes = Vec::with_capacity(8 + header.len() + size);
            bytes.extend_from_slice(&(header.len() as u64).to_le_bytes());
            bytes.extend_from_slice(header.as_bytes());
            bytes.resize(8 + header.len() + size, 0x11);
            if let Some(b) = byte {
                bytes[8 + header.len() + at] = b;
            }
            self.rewrite(name, &bytes);
        }
        fn rewrite_file(&self, name: &str, data: &[u8]) {
            self.rewrite(name, data);
        }
    }

    #[derive(Clone)]
    struct Mac {
        path: &'static str,
        kernels: [u8; 32],
        device: &'static str,
        tensor_units: bool,
        words: [u64; 8],
    }
    impl Default for Mac {
        fn default() -> Mac {
            Mac {
                path: "qwen3_5-27b/metal/tp1/mlx-q4g64/text",
                kernels: [0x4b; 32],
                device: "Apple M5 Max",
                tensor_units: true,
                words: [32768, 4, 512, 16, 0, 0, 1, 0],
            }
        }
    }

    fn base_draft_facts() -> DraftFacts {
        DraftFacts {
            config: DraftConfig::default(),
            mode: Mode::PreparedQ4Reference,
            quantization_verified: true,
            default_proposal_parity: false,
            preparation_sha256: [0x5a; 32],
            prepared_kind: 2,
            prepared_count: 47,
            head_n: u64::from(crate::dflash::runtime_head::WIDTH),
            head_k: 5120,
            head_bits: 4,
            head_group: 64,
            head_tile: 32,
            head_raw: true,
            head_remapped: true,
            head_spans: crate::dflash::runtime_head::SPANS,
            tree_block: 16,
            absorb_batch: false,
            nodes: 15,
            draft_slots: 8,
            adaptive_block: false,
            slot_resume: true,
            serial_copy_match: 5,
            copy_rows: 48,
        }
    }

    fn opened(dir: &Path, extra: Option<&Path>, mac: Mac, draft: Option<DraftFacts>) -> Witness {
        let mut w = weights_witness::Witness::open_with_extra(
            dir,
            extra,
            Qwen27::default(),
        )
        .unwrap();
        if let Some(d) = draft {
            set_drafted(
                &mut w,
                mac.path,
                mac.kernels,
                mac.device,
                mac.tensor_units,
                mac.words,
                d,
            );
        } else {
            set(
                &mut w,
                mac.path,
                mac.kernels,
                mac.device,
                mac.tensor_units,
                mac.words,
            );
        }
        w.backend.profile = Profile {
            family: "qwen3_5",
            backend: "metal",
            entries: std::slice::from_ref(&ROW),
            environment: env_read,
        };
        w
    }

    fn settle(w: &mut Witness) -> Facts {
        w.wait();
        w.facts()
    }

    fn dense27() -> Config {
        Config {
            hidden: 5120,
            intermediate: 17408,
            layers: 64,
            vocab: 248320,
            heads: 24,
            kv_heads: 4,
            head_dim: 256,
            k_heads: 16,
            v_heads: 48,
            dk: 128,
            dv: 128,
            conv_kernel: 4,
            eps: 1e-6,
            rope_dims: 64,
            rope_theta: 1e7,
            ranks: 1,
            ..Config::default()
        }
    }

    fn bind_host() -> HostView {
        HostView::of(dense27())
    }

    fn draft_model_view(prepared_count: usize, tiled_count: usize) -> DraftBindView {
        DraftBindView {
            config: DraftConfig::default(),
            preparation: Preparation {
                mode: Mode::PreparedQ4Reference,
                quantization_verified: true,
                default_proposal_parity: false,
                source_sha256: [0x3c; 32],
            },
            prepared_count,
            tiled_count,
            tree_block: 16,
            absorb_batch: false,
            head_n: u64::from(crate::dflash::runtime_head::WIDTH),
            head_k: 5120,
            head_bits: 4,
            head_group: 64,
            head_tile: 32,
            head_raw: false,
            head_remapped: true,
        }
    }

    /// Upstream: `qwen27_witness_test.zig` "execution witness: Qwen3.8-27B-class wants the flag, one Mac, text with optional drafter, and no SenseNova".
    #[test]
    fn wants_the_flag_one_mac_text_with_optional_drafter_and_no_sensenova() {
        let _g = lock();
        let mut on = Open::new(Path::new("m"), "qwen3_5");
        on.execution_witness = true;
        assert!(wanted(&on));
        let mut with_drafter = Open::new(Path::new("m"), "qwen3_5");
        with_drafter.execution_witness = true;
        with_drafter.drafter = Some("d");
        assert!(wanted(&with_drafter));
        let mut moe = Open::new(Path::new("m"), "qwen3_5_moe");
        moe.execution_witness = true;
        assert!(wanted(&moe));
        assert!(!wanted(&Open::new(Path::new("m"), "qwen3_5")));
        let mut sn = Open::new(Path::new("m"), "sensenova_loop");
        sn.execution_witness = true;
        assert!(!wanted(&sn));
        type OpMut = for<'a> fn(&mut Open<'a>);
        let variants: [OpMut; 6] = [
            |o| o.tp = 2,
            |o| o.vision = Some(tensorfold_engine::VisionOpen::default()),
            |o| o.mtp_drafts = Some(2),
            |o| o.learn = Some("x"),
            |o| o.glp = Some(tensorfold_engine::Feature::new(())),
            |o| {
                o.drafter = Some("d");
                o.glp = Some(tensorfold_engine::Feature::new(()));
            },
        ];
        for change in variants {
            let mut o = Open::new(Path::new("m"), "qwen3_5");
            o.execution_witness = true;
            change(&mut o);
            assert!(!wanted(&o));
        }
    }

    /// Upstream: `qwen27_witness_test.zig` "execution witness: 9B, 27B, and drafted 27B take their paths; MoE, mixed, tied and v1 drafts do not".
    #[test]
    fn paths_9b_27b_and_drafted_27b_take_their_paths_moe_mixed_tied_and_v1_drafts_do_not() {
        let _g = lock();
        let mut c = dense27();
        assert_eq!(path_of(&c, 0), Some("qwen3_5-27b/metal/tp1/mlx-q4g64/text"));
        assert_eq!(
            drafted_path_of(&c, 0, &DraftConfig::default()),
            Some(DRAFTED_27B_PATH)
        );
        let v1 = DraftConfig { variant: Variant::V1, ..DraftConfig::default() };
        assert_eq!(drafted_path_of(&c, 0, &v1), None);
        let b16 = DraftConfig { block: 16, ..DraftConfig::default() };
        assert_eq!(drafted_path_of(&c, 0, &b16), None);
        assert_eq!(drafted_path_of(&c, 0x1235, &DraftConfig::default()), None);
        assert_eq!(path_of(&c, 0x1235), None);
        c.tied_head = true;
        assert_eq!(path_of(&c, 0), None);
        assert_eq!(drafted_path_of(&c, 0, &DraftConfig::default()), None);
        let mut c = dense27();
        c.hidden = 4096;
        c.layers = 32;
        assert_eq!(path_of(&c, 0), Some("qwen3_5-9b/metal/tp1/mlx-q4g64/text"));
        assert_eq!(drafted_path_of(&c, 0, &DraftConfig::default()), None);
        c.layers = 64;
        assert_eq!(path_of(&c, 0), None);
        let mut c = dense27();
        c.hidden = 3072;
        c.layers = 48;
        c.experts = 256;
        assert_eq!(path_of(&c, 0), None);
        assert_eq!(drafted_path_of(&c, 0, &DraftConfig::default()), None);
        c.hidden = 2048;
        c.layers = 40;
        assert_eq!(path_of(&c, 0), None);
        let mut c = dense27();
        c.looped = true;
        assert_eq!(path_of(&c, 0), None);
        assert_eq!(drafted_path_of(&c, 0, &DraftConfig::default()), None);
        let mut c = dense27();
        c.ranks = 2;
        assert_eq!(path_of(&c, 0), None);
        assert_eq!(drafted_path_of(&c, 0, &DraftConfig::default()), None);
    }

    /// Upstream: `qwen27_witness_test.zig` "execution witness: drafted bind requires matching drafter stamps, valid prep/head, and excludes MTP".
    #[test]
    fn drafted_bind_requires_matching_drafter_stamps_valid_prep_head_and_excludes_mtp() {
        let _g = lock();
        let target = Checkpoint::init(4096);
        let drafter = Checkpoint::init(4096);
        let mut h = bind_host();
        h.draft = Some(draft_model_view(0, 47));
        let mut plain_w = weights_witness::Witness::open(target.dir(), Qwen27::default()).unwrap();
        assert!(!bind(&mut plain_w, &h));
        let mut w = weights_witness::Witness::open_with_extra(
            target.dir(),
            Some(drafter.dir()),
            Qwen27::default(),
        )
        .unwrap();
        assert!(bind(&mut w, &h));
        assert_eq!(w.path, Some(DRAFTED_27B_PATH));
        assert!(w.source().drafter());
        assert_eq!(w.backend.draft.unwrap().prepared_kind, 2);
        let mut dm = draft_model_view(0, 47);
        dm.tiled_count = 0;
        dm.prepared_count = 47;
        h.draft = Some(dm);
        assert!(bind(&mut w, &h));
        assert_eq!(w.backend.draft.unwrap().prepared_kind, 1);
        let mut dm = draft_model_view(0, 0);
        dm.preparation = Preparation { mode: Mode::Bf16Reference, ..dm.preparation };
        h.draft = Some(dm);
        assert!(bind(&mut w, &h));
        assert_eq!(w.backend.draft.unwrap().prepared_kind, 0);
        dm.tiled_count = 1;
        h.draft = Some(dm);
        assert!(!bind(&mut w, &h));
        dm.tiled_count = 0;
        dm.preparation = Preparation {
            mode: Mode::PythonQ4g64,
            quantization_verified: true,
            default_proposal_parity: true,
            source_sha256: [1; 32],
        };
        h.draft = Some(dm);
        assert!(!bind(&mut w, &h));
        dm.preparation = Preparation { mode: Mode::Bf16Reference, ..dm.preparation };
        h.draft = Some(dm);
        assert!(bind(&mut w, &h));
        h.mtp = true;
        assert!(!bind(&mut w, &h));
        h.mtp = false;
        h.draft = None;
        assert!(!bind(&mut w, &h));
    }

    /// Upstream: `qwen27_witness_test.zig` "execution witness: the load's library builds and pipelines are watched from begin until bind or release".
    #[test]
    fn the_loads_library_builds_and_pipelines_are_watched_from_begin_until_bind_or_release() {
        let _g = lock();
        let c = Checkpoint::init(4096);
        let mut off = Open::new(c.dir(), "qwen3_5");
        assert!(begin(&off).is_none());
        off.execution_witness = true;
        let w = begin(&off).unwrap();
        tensorfold_metal::built::report(b"kernel source", Some([0, 0, 0]));
        tensorfold_metal::built::report_pipeline("tf_pipe_a", false);
        assert_eq!(
            w.backend.built.as_ref().unwrap().digest_count(),
            2
        );
        release(Some(w));
        tensorfold_metal::built::report(b"after the release", Some([0, 0, 0]));
        tensorfold_metal::built::report_pipeline("after_release", true);
        let next = begin(&off).unwrap();
        assert!(!next.backend.built.as_ref().unwrap().is_missed());
        release(Some(next));
    }

    /// Upstream: `qwen27_witness_test.zig` "execution witness: GLP steering is refused before stamping and after the model loads".
    #[test]
    fn glp_steering_is_refused_before_stamping_and_after_the_model_loads() {
        let _g = lock();
        let c = Checkpoint::init(4096);
        let mut steered = Open::new(c.dir(), "qwen3_5");
        steered.execution_witness = true;
        steered.glp = Some(tensorfold_engine::Feature::new(()));
        assert!(begin(&steered).is_none());
        let mut w = opened(c.dir(), None, Mac::default(), None);
        let mut h = bind_host();
        assert!(bind(&mut w, &h));
        h.steer = true;
        assert!(!bind(&mut w, &h));
    }

    /// Upstream: `qwen27_witness_test.zig` "execution witness: a nested load's witness on the same thread is refused the watch, and both leave the path".
    #[test]
    fn a_nested_loads_witness_on_the_same_thread_is_refused_the_watch_and_both_leave_the_path() {
        let _g = lock();
        let c = Checkpoint::init(4096);
        let mut on = Open::new(c.dir(), "qwen3_5");
        on.execution_witness = true;
        let first = begin(&on).unwrap();
        let second = begin(&on).unwrap();
        assert!(second.backend.built.as_ref().unwrap().is_missed());
        tensorfold_metal::built::report(b"the nested load's build", Some([0, 0, 0]));
        release(Some(second));
        assert!(first.backend.built.as_ref().unwrap().is_missed());
        release(Some(first));
    }

    /// Upstream: `qwen27_witness_test.zig` "execution witness: a shard rewrite, the builds, the GPU, the shape and the profile change the 27B-class digest".
    #[test]
    fn a_shard_rewrite_the_builds_the_gpu_the_shape_and_the_profile_change_the_27b_class_digest() {
        let _g = lock();
        let c = Checkpoint::init(1 << 20);
        ENV.store(0, Ordering::SeqCst);
        let mut first = opened(c.dir(), None, Mac::default(), None);
        let base = first.digest().unwrap();
        assert_eq!(base, first.digest().unwrap());
        let variants = [
            Mac { path: "qwen3_5-9b/metal/tp1/mlx-q4g64/text", ..Mac::default() },
            Mac { kernels: [0x4c; 32], ..Mac::default() },
            Mac { device: "Apple M4 Max", ..Mac::default() },
            Mac { tensor_units: false, ..Mac::default() },
            Mac { words: [32768, 8, 512, 16, 0, 0, 1, 0], ..Mac::default() },
            Mac { words: [32768, 4, 512, 16, 1, 0, 1, 0], ..Mac::default() },
            Mac { words: [32768, 4, 512, 16, 0, 0, 1, 1], ..Mac::default() },
        ];
        for mac in variants {
            let mut other = opened(c.dir(), None, mac, None);
            assert_ne!(base, other.digest().unwrap());
        }
        ENV.store(1, Ordering::SeqCst);
        assert_ne!(base, first.digest().unwrap());
        ENV.store(0, Ordering::SeqCst);
        c.shard("model.safetensors", 1 << 20, 700_000, Some(0x12));
        assert!(matches!(first.digest(), Err(weights_witness::Error::FilesChanged)));
    }

    /// Upstream: `qwen27_witness_test.zig` "execution witness: drafted 27B detects auxiliary file, option, and pipeline mutations".
    #[test]
    fn drafted_27b_detects_auxiliary_file_option_and_pipeline_mutations() {
        let _g = lock();
        let target = Checkpoint::init(4096);
        let drafter = Checkpoint::init_config(r#"{"model_type":"qwen3"}"#, 65536);
        ENV.store(0, Ordering::SeqCst);
        let mac = Mac { path: DRAFTED_27B_PATH, ..Mac::default() };
        let mut w = opened(target.dir(), Some(drafter.dir()), mac.clone(), Some(base_draft_facts()));
        let base = w.digest().unwrap();
        let mut undrafted = opened(target.dir(), None, Mac::default(), None);
        assert_ne!(base, undrafted.digest().unwrap());
        for df in mutate_draft_variants() {
            let mut other = opened(target.dir(), Some(drafter.dir()), mac.clone(), Some(df));
            assert_ne!(base, other.digest().unwrap());
        }
        let alt = Checkpoint::init_config(
            r#"{"model_type":"qwen3","block_size":16}"#,
            65536,
        );
        let mut diff_cfg = opened(
            target.dir(),
            Some(alt.dir()),
            mac.clone(),
            Some(base_draft_facts()),
        );
        assert_ne!(base, diff_cfg.digest().unwrap());
        alt.rewrite_file("config.json", br#"{"model_type":"qwen3"}"#);
        assert!(matches!(diff_cfg.digest(), Err(weights_witness::Error::FilesChanged)));
        drafter.shard("model.safetensors", 65536, 12345, Some(0x22));
        assert!(matches!(w.digest(), Err(weights_witness::Error::FilesChanged)));
    }

    fn mutate_draft_variants() -> Vec<DraftFacts> {
        let base = base_draft_facts();
        let mut v = Vec::new();
        for field in 0..7 {
            let mut d = base;
            match field {
                0 => d.quantization_verified = !base.quantization_verified,
                1 => d.default_proposal_parity = !base.default_proposal_parity,
                2 => d.head_raw = !base.head_raw,
                3 => d.head_remapped = !base.head_remapped,
                4 => d.absorb_batch = !base.absorb_batch,
                5 => d.adaptive_block = !base.adaptive_block,
                _ => d.slot_resume = !base.slot_resume,
            }
            v.push(d);
        }
        let mut d = base;
        d.mode = Mode::Bf16Reference;
        v.push(d);
        let mut d = base;
        d.preparation_sha256[0] ^= 1;
        v.push(d);
        let mut d = base;
        d.prepared_kind = 1;
        v.push(d);
        let mut d = base;
        d.prepared_count = 46;
        v.push(d);
        let mut d = base;
        d.head_bits = 8;
        v.push(d);
        let mut d = base;
        d.head_spans[0][1] = 32;
        v.push(d);
        let mut d = base;
        d.tree_block = 8;
        v.push(d);
        let mut d = base;
        d.nodes = 7;
        v.push(d);
        let mut d = base;
        d.draft_slots = 2;
        v.push(d);
        let mut d = base;
        d.serial_copy_match = 3;
        v.push(d);
        let mut d = base;
        d.copy_rows = 16;
        v.push(d);
        let mut d = base;
        d.config.taps[0] = 6;
        v.push(d);
        let mut d = base;
        d.config.window = 4096;
        v.push(d);
        v
    }

    /// Upstream: `qwen27_witness_test.zig` "execution witness: indexed extra shards hash all shards and reject unindexed extra shards".
    #[test]
    fn indexed_extra_shards_hash_all_shards_and_reject_unindexed_extra_shards() {
        let _g = lock();
        let target = Checkpoint::init(4096);
        let indexed = TempDir::new("indexed");
        std::fs::write(indexed.root.join("config.json"), r#"{"model_type":"qwen3"}"#).unwrap();
        std::fs::write(
            indexed.root.join("model.safetensors.index.json"),
            r#"{"weight_map":{"a":"shard-a.safetensors","b":"shard-b.safetensors"}}"#,
        )
        .unwrap();
        let ic = Checkpoint { tmp: indexed };
        ic.shard("shard-a.safetensors", 4096, 0, None);
        ic.shard("shard-b.safetensors", 4096, 0, None);
        let mac = Mac { path: DRAFTED_27B_PATH, ..Mac::default() };
        let mut w = opened(
            target.dir(),
            Some(ic.dir()),
            mac.clone(),
            Some(base_draft_facts()),
        );
        let _ = w.digest().unwrap();
        ic.shard("shard-b.safetensors", 4096, 1024, Some(0x33));
        assert!(matches!(w.digest(), Err(weights_witness::Error::FilesChanged)));
        let unindexed = Checkpoint::init(4096);
        unindexed.shard("model-00001-of-00002.safetensors", 4096, 0, None);
        assert!(matches!(
            weights_witness::Witness::open_with_extra(
                target.dir(),
                Some(unindexed.dir()),
                Qwen27::default()
            ),
            Err(weights_witness::Error::UnindexedExtraShards)
        ));
        let mut failed = weights_witness::Witness::open_or_failed_with_extra(
            target.dir(),
            Some(unindexed.dir()),
            Qwen27::default(),
        );
        assert!(failed.source().drafter());
        assert_eq!(failed.source().facts(), Facts::Unknown(Reason::HashFailed));
    }

    /// Upstream: `qwen27_witness_test.zig` "execution witness: drafted and undrafted engines read known once begun and reload identical".
    #[test]
    fn drafted_and_undrafted_engines_read_known_once_begun_and_reload_identical() {
        let _g = lock();
        let c = Checkpoint::init(4096);
        let d = Checkpoint::init(4096);
        ENV.store(0, Ordering::SeqCst);
        let mut startup = opened(c.dir(), None, Mac::default(), None);
        assert_eq!(startup.facts(), Facts::Pending);
        startup.start();
        let first = match settle(&mut startup) {
            Facts::Known(k) => k,
            other => panic!("expected known {other:?}"),
        };
        assert_eq!(first.path, "qwen3_5-27b/metal/tp1/mlx-q4g64/text");
        assert!(!startup.source().drafter());
        let mac = Mac { path: DRAFTED_27B_PATH, ..Mac::default() };
        let mut drafted = opened(c.dir(), Some(d.dir()), mac.clone(), Some(base_draft_facts()));
        assert_eq!(drafted.facts(), Facts::Pending);
        assert!(drafted.source().drafter());
        drafted.start();
        let d1 = match settle(&mut drafted) {
            Facts::Known(k) => k,
            other => panic!("expected known {other:?}"),
        };
        assert_eq!(d1.path, DRAFTED_27B_PATH);
        let mut reloaded = opened(c.dir(), Some(d.dir()), mac, Some(base_draft_facts()));
        reloaded.start();
        let d2 = match settle(&mut reloaded) {
            Facts::Known(k) => k,
            other => panic!("expected known {other:?}"),
        };
        assert_eq!(d1.digest, d2.digest);
    }

    /// Upstream: `qwen27_witness_test.zig` "execution witness: the serial loop's copy capacity is the resolved value the drafted witness records".
    #[test]
    fn the_serial_loops_copy_capacity_is_the_resolved_value_the_drafted_witness_records() {
        let _g = lock();
        let mut a = Sha256::new();
        let mut b = Sha256::new();
        for (rows, h) in [(48u64, &mut a), (0u64, &mut b)] {
            let mut facts = base_draft_facts();
            facts.copy_rows = rows;
            let mut backend = Qwen27 { draft: Some(facts), ..Qwen27::default() };
            backend.keep(h);
        }
        let a: [u8; 32] = a.finalize().into();
        let b: [u8; 32] = b.finalize().into();
        assert_ne!(a, b);
    }
}
