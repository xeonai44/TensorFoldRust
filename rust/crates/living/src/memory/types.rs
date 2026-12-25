//! Living-memory bank's plain types: arch spec, raw state, units, teach input and reports.
//!
//! Port of `zig/src/living/memory/types.zig`.

use std::ffi::c_void;

use super::gate::UnitGate;
use super::whitener;

pub const SHARED_SYS_PREFIX: &str = "<|im_start|>system\n\
Facts and reference documents previously shared by the user. \
Answer accurately from these entries when relevant (keeping separate entries distinct). \
If a detail is not mentioned in these entries, say you do not know.\n";

pub const SHARED_SYS_SUFFIX: &str = "<|im_end|>\n";

/// Upstream: `types.zig:15  pub const Family`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Family {
    Qwen35,
    Qwen27,
    Nemotron,
    Llama,
    CudaHybrid,
    CudaAttn,
}

impl Family {
    pub fn name(self) -> &'static str {
        match self {
            Family::Qwen35 => "qwen3_5",
            Family::Qwen27 => "qwen27",
            Family::Nemotron => "nemotron",
            Family::Llama => "llama",
            Family::CudaHybrid => "cuda_hybrid",
            Family::CudaAttn => "cuda_attn",
        }
    }
}

/// Geometry & optimal compression settings of any hybrid / attention model for Folded Memory Weights.
///
/// Upstream: `types.zig:36  pub const ArchSpec`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ArchSpec {
    pub family: Family,
    pub hidden: usize,
    pub num_layers: usize,
    pub layer_lex: usize,
    pub layer_sem: usize,
    pub num_attn: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub rotary_dim: usize,
    pub rope_theta: f64,
    pub num_rec: usize,
    pub rec_heads: usize,
    pub rec_rows: usize,
    pub rec_cols: usize,
    pub conv_elems: usize,
}

impl ArchSpec {
    /// Every geometry field a saved unit depends on, as text: a bank loads only into the architecture that wrote it.
    ///
    /// Upstream: `types.zig:58  pub fn signature`.
    pub fn signature(&self) -> String {
        format!(
            "{};h{};l{};x{};s{};a{};kv{};hd{};r{};t{:x};n{};rh{};rr{};rc{};c{}",
            self.family.name(),
            self.hidden,
            self.num_layers,
            self.layer_lex,
            self.layer_sem,
            self.num_attn,
            self.kv_heads,
            self.head_dim,
            self.rotary_dim,
            self.rope_theta.to_bits(),
            self.num_rec,
            self.rec_heads,
            self.rec_rows,
            self.rec_cols,
            self.conv_elems,
        )
    }

    pub fn rec_state_elems(&self) -> usize {
        self.rec_heads * self.rec_rows * self.rec_cols
    }

    pub fn kv_layer_elems(&self, seq_len: usize) -> usize {
        self.kv_heads * seq_len * self.head_dim
    }
}

/// Backend-owned opaque snapshot handle returned by `Backend::build_snap`.
///
/// Upstream: `types.zig:78  pub const SnapHandle`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SnapHandle {
    pub saved: *mut c_void,
    pub at: u32,
}

/// CPU-side state for a family's adapter: KV `[kv_heads, len, head_dim]` BF16 post-RoPE, rec F32, conv BF16.
///
/// Upstream: `types.zig:85  pub const RawState`.
#[derive(Clone, Debug)]
pub struct RawState {
    pub len: u32,
    pub kv_k: Vec<Vec<u16>>,
    pub kv_v: Vec<Vec<u16>>,
    pub rec_state: Vec<Vec<f32>>,
    pub rec_conv: Vec<Vec<u16>>,
}

impl RawState {
    /// Upstream: `types.zig:93  pub fn init`.
    pub fn new(arch: ArchSpec, len: u32) -> RawState {
        let kv_elems = arch.kv_layer_elems(len as usize);
        let mut kv_k = Vec::with_capacity(arch.num_attn);
        let mut kv_v = Vec::with_capacity(arch.num_attn);
        for _ in 0..arch.num_attn {
            kv_k.push(vec![0u16; kv_elems]);
            kv_v.push(vec![0u16; kv_elems]);
        }
        let st_elems = arch.rec_state_elems();
        let mut rec_state = Vec::with_capacity(arch.num_rec);
        let mut rec_conv = Vec::with_capacity(arch.num_rec);
        for _ in 0..arch.num_rec {
            rec_state.push(vec![0f32; st_elems]);
            rec_conv.push(vec![0u16; arch.conv_elems]);
        }
        RawState {
            len,
            kv_k,
            kv_v,
            rec_state,
            rec_conv,
        }
    }
}

/// Family adapter vtable of four functions, built on each Metal backend's forward pass and snapshot save/restore.
///
/// Upstream: `types.zig:151  pub const Backend` (a context plus four callbacks;
/// the port's safe trait).
pub trait Backend {
    fn arch(&self) -> ArchSpec;

    /// Partial forward on `ids` through layer `layer_sem`, writing `[ids.len * hidden]` f32 into `out_lex` & `out_sem`.
    fn extract_hidden(
        &mut self,
        ids: &[u32],
        layer_lex: usize,
        layer_sem: usize,
        out_lex: &mut [f32],
        out_sem: &mut [f32],
    ) -> Result<(), String>;

    /// Full forward on `ids` from `base` (None = empty); writes only new KV rows and final recurrent states to `out`.
    fn compile_state(
        &mut self,
        base: Option<&RawState>,
        ids: &[u32],
        out: &mut RawState,
    ) -> Result<(), String>;

    /// Uploads composed `RawState` (prefix + active units) to a scratch cache, runs `suffix_ids`, returns a Snap.
    fn build_snap(&mut self, composed: &RawState, suffix_ids: &[u32]) -> Result<SnapHandle, String>;

    /// Destroy a Snap previously created by `build_snap`.
    fn drop_snap(&mut self, snap: SnapHandle);
}

/// One attention layer's K and V as the model computed them: BF16, K rotated at rows `prefix_len + t`.
///
/// Upstream: `types.zig:169  pub const KvLayerData`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct KvLayerData {
    pub k: Vec<u16>,
    pub v: Vec<u16>,
}

/// Upstream: `types.zig:179  pub const RecLayerData`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct RecLayerData {
    /// `[rec_heads * rec_rows * rec_cols]`: S_after - S_prefix, whole in F32 as computed.
    pub delta: Vec<f32>,
    /// `[conv_elems]` bf16, the body's conv state as computed (empty in the consolidated steering).
    pub conv: Vec<u16>,
}

/// Upstream: `types.zig:190  pub const Unit`.
#[derive(Clone, Debug)]
pub struct Unit {
    pub unit_id: u32,
    pub parent_id: u32,
    pub n_tokens: u32,
    pub gate: UnitGate,
    pub kv: Vec<KvLayerData>,
    pub rec: Vec<RecLayerData>,
}

/// Upstream: `types.zig:209  pub const CalPrompt`.
#[derive(Clone, Debug)]
pub struct CalPrompt {
    pub lex: whitener::Transformed,
    pub sem: whitener::Transformed,
}

/// Upstream: `types.zig:220  pub const TeachChunkInput`.
#[derive(Clone, Copy, Debug, Default)]
pub struct TeachChunkInput<'a> {
    pub parent_id: u32,
    /// Framed entry text tokens.
    pub body_ids: &'a [u32],
    /// Unique section body tokens.
    pub gate_ids: &'a [u32],
    /// Optional repeated doc title tokens (0.72x weight).
    pub title_ids: &'a [u32],
    /// Optional small-fact concept cue tokens.
    pub cue_ids: &'a [u32],
    pub is_small_fact: bool,
    /// Always-on standing policy/behavioral rule (bypasses episodic gate).
    pub is_standing: bool,
    /// Consolidated cross-section entity/spec digest for a multi-chunk parent.
    pub is_digest: bool,
    /// Held out of routing until its lesson is published (`Bank::publish_parent`).
    pub staged: bool,
}

/// Upstream: `types.zig:237  pub const ConsolidateReport`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ConsolidateReport {
    pub units: u32,
    pub pruned_superseded: u32,
    pub consolidated_policies: u32,
    pub clusters: u32,
    pub compacted_deltas: u32,
    pub bytes: u64,
}
