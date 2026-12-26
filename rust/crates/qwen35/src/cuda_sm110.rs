//! SM110's Qwen development build serves the measured default path only: the
//! serving-mode admission/refusals (`cuda_sm110_modes.zig`), the startup
//! guard's host rule (`cuda_sm110_open.zig`) and the dense 27B geometry's
//! `sm110Product` gate (`cuda_geometry.zig`).
//!
//! The CUDA `Context`/driver capability probe and `native.openLanes` weight
//! loading are device-side gaps (ADR-239).

use serde_json::Value;
use tensorfold_core::qwen35_layers;

/// The Qwen serving modes SM110 qualifies or refuses.
///
/// Upstream: `cuda_sm110_modes.zig:7  pub const Modes`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Modes<'a> {
    pub slide: bool,
    pub dspine: bool,
    pub dspine_window: Option<&'a str>,
    pub kv8: bool,
    pub prompt_int8: bool,
    pub rope_yarn: bool,
    pub kv_pages: Option<&'a str>,
    pub kv_pages_all: Option<&'a str>,
    pub kv_share: Option<&'a str>,
    pub request_starts: Option<&'a str>,
    pub kv_page_test: Option<&'a str>,
    pub keep_late: Option<&'a str>,
    pub no_trees: Option<&'a str>,
    pub draft_nodes: Option<&'a str>,
}

/// Why SM110 refused a Qwen mode/geometry.
///
/// Upstream: `cuda_sm110_modes.zig:74  explain`'s error names.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[allow(clippy::enum_variant_names)]
pub enum Sm110Error {
    ProductDrafter,
    SlideUnqualified,
    DspineUnqualified,
    DspineWindowUnqualified,
    Fp8KvUnqualified,
    Int8PromptUnqualified,
    RopeYarnUnqualified,
    KvPagesUnqualified,
    KvPagesAllUnqualified,
    KvShareUnqualified,
    RequestStartsUnqualified,
    KvPageTestUnqualified,
    KeepLateUnqualified,
    NoTreesUnqualified,
    DraftNodesUnqualified,
}

impl Sm110Error {
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Sm110Error::ProductDrafter => "Sm110ProductDrafter",
            Sm110Error::SlideUnqualified => "QwenSm110SlideUnqualified",
            Sm110Error::DspineUnqualified => "QwenSm110DspineUnqualified",
            Sm110Error::DspineWindowUnqualified => "QwenSm110DspineWindowUnqualified",
            Sm110Error::Fp8KvUnqualified => "QwenSm110Fp8KvUnqualified",
            Sm110Error::Int8PromptUnqualified => "QwenSm110Int8PromptUnqualified",
            Sm110Error::RopeYarnUnqualified => "QwenSm110RopeYarnUnqualified",
            Sm110Error::KvPagesUnqualified => "QwenSm110KvPagesUnqualified",
            Sm110Error::KvPagesAllUnqualified => "QwenSm110KvPagesAllUnqualified",
            Sm110Error::KvShareUnqualified => "QwenSm110KvShareUnqualified",
            Sm110Error::RequestStartsUnqualified => "QwenSm110RequestStartsUnqualified",
            Sm110Error::KvPageTestUnqualified => "QwenSm110KvPageTestUnqualified",
            Sm110Error::KeepLateUnqualified => "QwenSm110KeepLateUnqualified",
            Sm110Error::NoTreesUnqualified => "QwenSm110NoTreesUnqualified",
            Sm110Error::DraftNodesUnqualified => "QwenSm110DraftNodesUnqualified",
        }
    }
}

impl std::fmt::Display for Sm110Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

impl std::error::Error for Sm110Error {}

/// The error words shared by the startup refusal and the modes guard.
///
/// Upstream: `cuda_sm110_modes.zig:74  pub fn explain`.
#[must_use]
pub fn explain(err: Sm110Error) -> Option<&'static str> {
    Some(match err {
        Sm110Error::ProductDrafter => {
            "sm_110 product: --drafter must point to a DFlash2 checkpoint"
        }
        Sm110Error::SlideUnqualified => {
            "--slide is not qualified for Qwen on sm_110; omit it"
        }
        Sm110Error::DspineUnqualified => {
            "DSpine --drafter is not qualified for Qwen on sm_110; use DFlash2"
        }
        Sm110Error::DspineWindowUnqualified => {
            "TF_DSPINE_WINDOW is not qualified for Qwen on sm_110; unset it"
        }
        Sm110Error::Fp8KvUnqualified => {
            "--kv-cache fp8 is not qualified for Qwen on sm_110; use bf16"
        }
        Sm110Error::Int8PromptUnqualified => {
            "--prompt-precision int8 is not qualified for Qwen on sm_110; use bf16"
        }
        Sm110Error::RopeYarnUnqualified => {
            "--rope-yarn is not qualified for Qwen on sm_110; omit it"
        }
        Sm110Error::KvPagesUnqualified => {
            "TF_QWEN_KV_PAGES is not qualified for Qwen on sm_110; unset it or use 0"
        }
        Sm110Error::KvPagesAllUnqualified => {
            "TF_QWEN_KV_PAGES_ALL=1 is not qualified for Qwen on sm_110; unset it"
        }
        Sm110Error::KvShareUnqualified => {
            "TF_QWEN_KV_SHARE is not qualified for Qwen on sm_110; unset it or use 0"
        }
        Sm110Error::RequestStartsUnqualified => {
            "TF_QWEN_REQUEST_STARTS=1 is not qualified for Qwen on sm_110; unset it"
        }
        Sm110Error::KvPageTestUnqualified => {
            "TF_QWEN_KV_PAGE_TEST is not qualified for Qwen on sm_110; unset it"
        }
        Sm110Error::KeepLateUnqualified => {
            "TF_QWEN_KEEP_LATE=1 is not qualified for Qwen on sm_110; unset it"
        }
        Sm110Error::NoTreesUnqualified => {
            "TF_NO_TREES is not qualified for Qwen on sm_110; unset it"
        }
        Sm110Error::DraftNodesUnqualified => {
            "TF_DRAFT_NODES is not qualified for Qwen on sm_110; unset it"
        }
    })
}

fn count(raw: Option<&str>) -> bool {
    match raw {
        None => false,
        Some(v) => v.parse::<usize>() != Ok(0),
    }
}

fn one(raw: Option<&str>) -> bool {
    raw == Some("1")
}

/// Whether any mode needs the device capability check.
///
/// Upstream: `cuda_sm110_modes.zig:63  fn needsDevice`.
#[must_use]
pub fn needs_device(modes: Modes<'_>) -> bool {
    modes.slide
        || modes.dspine
        || count(modes.dspine_window)
        || modes.kv8
        || modes.prompt_int8
        || modes.rope_yarn
        || count(modes.kv_pages)
        || one(modes.kv_pages_all)
        || count(modes.kv_share)
        || one(modes.request_starts)
        || modes.kv_page_test.is_some()
        || one(modes.keep_late)
        || modes.no_trees.is_some()
        || modes.draft_nodes.is_some()
}

/// The modes admission rule for compute capability `sm`.
///
/// Upstream: `cuda_sm110_modes.zig:39  pub fn check`.
///
/// # Errors
/// The first unqualified mode's [`Sm110Error`] on `sm == 110`.
pub fn check(sm: u32, modes: Modes<'_>) -> Result<(), Sm110Error> {
    if sm != 110 {
        return Ok(());
    }
    if modes.slide {
        return Err(Sm110Error::SlideUnqualified);
    }
    if modes.dspine {
        return Err(Sm110Error::DspineUnqualified);
    }
    if count(modes.dspine_window) {
        return Err(Sm110Error::DspineWindowUnqualified);
    }
    if modes.kv8 {
        return Err(Sm110Error::Fp8KvUnqualified);
    }
    if modes.prompt_int8 {
        return Err(Sm110Error::Int8PromptUnqualified);
    }
    if modes.rope_yarn {
        return Err(Sm110Error::RopeYarnUnqualified);
    }
    if count(modes.kv_pages) {
        return Err(Sm110Error::KvPagesUnqualified);
    }
    if one(modes.kv_pages_all) {
        return Err(Sm110Error::KvPagesAllUnqualified);
    }
    if count(modes.kv_share) {
        return Err(Sm110Error::KvShareUnqualified);
    }
    if one(modes.request_starts) {
        return Err(Sm110Error::RequestStartsUnqualified);
    }
    if modes.kv_page_test.is_some() {
        return Err(Sm110Error::KvPageTestUnqualified);
    }
    if one(modes.keep_late) {
        return Err(Sm110Error::KeepLateUnqualified);
    }
    if modes.no_trees.is_some() {
        return Err(Sm110Error::NoTreesUnqualified);
    }
    if modes.draft_nodes.is_some() {
        return Err(Sm110Error::DraftNodesUnqualified);
    }
    Ok(())
}

/// The startup guard's host half: run the serving-mode check, then (for an
/// SM110 drafter directory) refuse a DSpine declaration and require a
/// DFlash2 `dflash_config` on the built-110 product.
///
/// Upstream: `cuda_sm110_open.zig:8  pub fn check` + `cuda_sm110_modes.zig:30
/// checkDevice`.
///
/// # Errors
/// Any [`Sm110Error`] from the modes check, a drafter declaration, or the
/// product drafter requirement.
pub fn guard_check(
    sm: u32,
    modes: Modes<'_>,
    drafter_config_json: Option<&str>,
    built_sm110: bool,
) -> Result<(), Sm110Error> {
    if needs_device(modes) {
        check(sm, modes)?;
    }
    let Some(text) = drafter_config_json else {
        return Ok(());
    };
    if sm != 110 {
        return Ok(());
    }
    let doc: Value = serde_json::from_str(text).map_err(|_| Sm110Error::ProductDrafter)?;
    let dspine = tensorfold_core::dspine::declared(&doc);
    check(110, Modes { dspine, ..Modes::default() })?;
    if built_sm110 {
        let has_dflash = doc
            .as_object()
            .is_some_and(|o| o.contains_key("dflash_config"));
        if !has_dflash {
            return Err(Sm110Error::ProductDrafter);
        }
    }
    Ok(())
}

/// A layer's projection slots in `Geometry`'s order.
///
/// Upstream: `cuda_geometry.zig:15  pub const Slot`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub enum Slot {
    Gate = 0,
    Up = 1,
    Down = 2,
    Qkv = 3,
    Z = 4,
    A = 5,
    B = 6,
    Out = 7,
    Q = 8,
    K = 9,
    V = 10,
    O = 11,
}

/// A projection's storage kind.
///
/// Upstream: `cuda_geometry.zig:48  pub const Kind`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Kind {
    #[default]
    Affine,
    Nvfp4,
    Fp8,
    Bf16,
    Nvfp4W16,
    Fp8c,
}

/// A ModelOpt checkpoint's kind for every module.
///
/// Upstream: `cuda_geometry.zig:53  pub const Kinds`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Kinds {
    pub modelopt: bool,
    pub ct: bool,
    pub head: Kind,
    pub experts: Kind,
    pub proj: [[Kind; 12]; 128],
}

impl Default for Kinds {
    fn default() -> Kinds {
        Kinds {
            modelopt: false,
            ct: false,
            head: Kind::Affine,
            experts: Kind::Affine,
            proj: [[Kind::Affine; 12]; 128],
        }
    }
}

impl Kinds {
    #[must_use]
    pub fn of(&self, layer: usize, slot: Slot) -> Kind {
        self.proj[layer][slot as usize]
    }
}

/// The code width of every quantized module.
///
/// Upstream: `cuda_geometry.zig:38  pub const Widths`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Widths {
    pub embed: u8,
    pub head: u8,
    pub proj: [[u8; 12]; 128],
}

impl Default for Widths {
    fn default() -> Widths {
        Widths {
            embed: 4,
            head: 4,
            proj: [[4u8; 12]; 128],
        }
    }
}

impl Widths {
    #[must_use]
    pub fn of(&self, layer: usize, slot: Slot) -> u8 {
        self.proj[layer][slot as usize]
    }

    #[must_use]
    pub fn mixed(&self, layers: usize) -> bool {
        if self.embed != 4 || self.head != 4 {
            return true;
        }
        self.proj[..layers].iter().any(|row| row.iter().any(|&b| b != 4))
    }
}

/// A YaRN rope table (`cuda_rope.zig  Yarn`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Yarn {
    pub factor: f64,
    pub trained: usize,
    pub table: [f32; 33],
}

/// A checkpoint's rope (`cuda_rope.zig  Rope`): plain, or static YaRN.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum Rope {
    #[default]
    Plain,
    Yarn(Yarn),
}

/// The dense 27B geometry fields the SM110 product gate reads.
///
/// Upstream: `cuda_geometry.zig:61  pub const Geometry` (host slice).
#[derive(Clone, Copy, Debug)]
pub struct Geometry {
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
    pub rope_plain: bool,
    pub rope: Rope,
    pub loop_deltas: usize,
    pub loop_attentions: usize,
    pub linear: [bool; 128],
    pub arith: Arith,
    pub bits: Widths,
    pub kinds: Kinds,
    pub experts: usize,
    pub top_k: usize,
    pub expert_bits: u8,
    pub exl3: bool,
    pub tfq3: bool,
    pub tfq5: bool,
    pub bf16: bool,
    /// A pipeline stage's layers: `layers` of them from global layer `first`,
    /// of a model of `whole` (0: this one).
    pub first: usize,
    pub whole: usize,
    pub embeds: bool,
    pub heads: bool,
    pub loop_: Option<crate::loop_config::Config>,
    pub exlr8: bool,
}

impl Default for Geometry {
    fn default() -> Geometry {
        Geometry {
            pocket: 0,
            hidden: 0,
            intermediate: 0,
            layers: 0,
            vocab: 0,
            k_heads: 0,
            v_heads: 0,
            q_heads: 0,
            kv_heads: 0,
            eps: 0.0,
            tied: false,
            context: 0,
            rope_plain: true,
            rope: Rope::Plain,
            loop_deltas: 0,
            loop_attentions: 0,
            linear: [false; 128],
            arith: Arith::Qwen,
            bits: Widths::default(),
            kinds: Kinds::default(),
            experts: 0,
            top_k: 0,
            expert_bits: 4,
            exl3: false,
            tfq3: false,
            tfq5: false,
            bf16: false,
            first: 0,
            whole: 0,
            embeds: true,
            heads: true,
            loop_: None,
            exlr8: false,
        }
    }
}

/// The loop arithmetic mode (`loop_arith.zig  pub const Arith`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Arith {
    #[default]
    Qwen,
    SenseNova,
}

/// qwen35.cu's attention head width (`cuda_geometry.zig  pub const head_dim`).
pub const HEAD_DIM: usize = 256;
/// A linear-attention head's rows (`cuda_geometry.zig  pub const dk`).
pub const DK: usize = 128;
/// The linear attention's conv tap count (`cuda_geometry.zig  pub const taps`).
pub const TAPS: usize = 4;

impl Geometry {
    #[must_use]
    pub fn moe(&self) -> bool {
        self.experts != 0
    }

    /// A row's expert slots: its picks, then the shared expert.
    ///
    /// Upstream: `cuda_geometry.zig:166  pub fn slots`.
    #[must_use]
    pub fn slots(&self) -> usize {
        self.top_k + 1
    }

    /// Value-head width of the gated delta rule's rows (and of z and the out
    /// projection's input).
    ///
    /// Upstream: `cuda_geometry.zig:181  pub fn valueWidth`.
    #[must_use]
    pub fn value_width(&self) -> usize {
        self.v_heads * DK
    }

    /// Channels the causal convolution sees: q, k and v.
    ///
    /// Upstream: `cuda_geometry.zig:186  pub fn convWidth`.
    #[must_use]
    pub fn conv_width(&self) -> usize {
        (2 * self.k_heads + self.v_heads) * DK
    }

    /// Attention output width (q_heads of head_dim), the o projection's input.
    ///
    /// Upstream: `cuda_geometry.zig:190  pub fn attnWidth`.
    #[must_use]
    pub fn attn_width(&self) -> usize {
        self.q_heads * HEAD_DIM
    }

    /// Delta executions in the schedule.
    ///
    /// Upstream: `cuda_geometry.zig:203  pub fn deltas`.
    #[must_use]
    pub fn deltas(&self) -> usize {
        if self.loop_.is_some() {
            self.loop_deltas
        } else {
            self.physical_deltas()
        }
    }

    /// Delta executions in the physical layer schedule.
    ///
    /// Upstream: `cuda_geometry.zig:188  pub fn physicalDeltas`.
    #[must_use]
    pub fn physical_deltas(&self) -> usize {
        self.linear[self.first..self.first + self.layers]
            .iter()
            .filter(|&&is_delta| is_delta)
            .count()
    }

    /// Physical attention layers.
    ///
    /// Upstream: `cuda_geometry.zig:195  pub fn physicalAttentions`.
    #[must_use]
    pub fn physical_attentions(&self) -> usize {
        self.layers - self.physical_deltas()
    }

    /// Attention executions in the schedule.
    ///
    /// Upstream: `cuda_geometry.zig:230  pub fn attentions`.
    #[must_use]
    pub fn attentions(&self) -> usize {
        if self.loop_.is_some() {
            self.loop_attentions
        } else {
            self.physical_attentions()
        }
    }

    /// The execution schedule (`cuda_geometry.zig:206  pub fn schedule`).
    ///
    /// # Errors
    /// [`crate::Error::BadLoopConfig`] or [`crate::Error::ScheduleTooLarge`].
    pub fn schedule(&self) -> Result<crate::loop_schedule::Schedule, crate::Error> {
        crate::loop_schedule::build(
            &self.linear[self.first..self.first + self.layers],
            self.loop_,
        )
        .map_err(|e| match e {
            crate::loop_schedule::Error::BadLoopConfig => crate::Error::BadLoopConfig,
            crate::loop_schedule::Error::ScheduleTooLarge => crate::Error::ScheduleTooLarge,
            _ => crate::Error::BadLoopConfig,
        })
    }

    /// The same geometry with the loop count replaced, its schedule counts
    /// recomputed (`cuda_geometry.zig:210  pub fn withLoops`).
    ///
    /// # Errors
    /// [`crate::Error::BadLoops`] without a loop or outside 1..=4, or a
    /// loop schedule refusal.
    pub fn with_loops(&self, loops: usize) -> Result<Geometry, crate::Error> {
        let mut out = *self;
        let lp = self.loop_.ok_or(crate::Error::BadLoops)?;
        out.loop_ = Some(lp.with_loops(loops).map_err(|_| crate::Error::BadLoops)?);
        let s = crate::loop_schedule::build(
            &out.linear[..out.layers],
            out.loop_,
        )
        .map_err(|e| match e {
            crate::loop_schedule::Error::BadLoopConfig => crate::Error::BadLoopConfig,
            crate::loop_schedule::Error::ScheduleTooLarge => crate::Error::ScheduleTooLarge,
            _ => crate::Error::BadLoopConfig,
        })?;
        out.loop_deltas = s.deltas;
        out.loop_attentions = s.attentions;
        Ok(out)
    }

    /// Layers `[first, end)` of this whole model as a stage; it holds the
    /// embedding when it starts at layer 0 (`cuda_geometry.zig:224  pub fn stage`).
    ///
    /// # Errors
    /// [`crate::Error::BadStageRange`] for a looped model, an existing stage
    /// or an invalid range.
    pub fn stage(&self, first: usize, end: usize, heads: bool) -> Result<Geometry, crate::Error> {
        if self.loop_.is_some() || self.whole != 0 || first >= end || end > self.layers {
            return Err(crate::Error::BadStageRange);
        }
        let mut s = *self;
        s.first = first;
        s.layers = end - first;
        s.whole = self.layers;
        s.embeds = first == 0;
        s.heads = heads;
        Ok(s)
    }

    /// The whole model's geometry, of which this may be a stage.
    ///
    /// Upstream: `cuda_geometry.zig:217  pub fn model`.
    #[must_use]
    pub fn model(&self) -> Geometry {
        let mut m = *self;
        m.layers = if self.whole == 0 { self.layers } else { self.whole };
        m.first = 0;
        m.whole = 0;
        m.embeds = true;
        m.heads = true;
        m
    }

    /// Bytes of one linear layer's recurrence (fp32) and convolution tail
    /// (bf16): `recBytes` and `convBytes`.
    ///
    /// Upstream: `cuda_geometry.zig:235  pub fn recBytes` / `:238  pub fn convBytes`.
    #[must_use]
    pub fn rec_bytes(&self) -> usize {
        self.v_heads * DK * DK * 4
    }

    #[must_use]
    pub fn conv_bytes(&self) -> usize {
        (TAPS - 1) * self.conv_width() * 2
    }

    /// A stream's recurrences and tails.
    ///
    /// Upstream: `cuda_geometry.zig:242  pub fn stateBytes`.
    #[must_use]
    pub fn state_bytes(&self) -> usize {
        self.deltas() * (self.rec_bytes() + self.conv_bytes())
    }

    /// A row's record of a linear layer (`qwen35.cuh log_bytes`).
    ///
    /// Upstream: `cuda_geometry.zig:247  pub fn logRowBytes`.
    #[must_use]
    pub fn log_row_bytes(&self) -> usize {
        self.v_heads * 4
            + self.v_heads * DK * 4
            + self.k_heads * DK * 2
            + self.conv_bytes()
    }

    /// A stream's log of a window's `rows` rows.
    ///
    /// Upstream: `cuda_geometry.zig:252  pub fn logBytes`.
    #[must_use]
    pub fn log_bytes(&self, rows: usize) -> usize {
        rows * self.deltas() * self.log_row_bytes()
    }

    /// A stream's keys and values at a `cap`-token window: bf16 rows, or with
    /// `kv8` e4m3 rows and an fp32 scale each.
    ///
    /// Upstream: `cuda_geometry.zig:254  pub fn kvBytes`.
    #[must_use]
    pub fn kv_bytes(&self, cap: usize, kv8: bool) -> usize {
        let row = if kv8 { HEAD_DIM + 4 } else { HEAD_DIM * 2 };
        self.attentions() * 2 * self.kv_heads * cap * row
    }

    /// The dense Qwen3.8-27B shape (hidden 5120, 64 layers, no experts).
    ///
    /// Upstream: `cuda_geometry.zig:263  pub fn dense27`.
    #[must_use]
    pub fn dense27(&self) -> bool {
        self.hidden == 5120 && self.layers == 64 && self.experts == 0
    }

    /// The output and input widths of a layer projection, shared by loading
    /// and memory planning.
    ///
    /// Upstream: `cuda_geometry.zig:168  pub fn projectionShape`.
    #[must_use]
    pub fn projection_shape(&self, slot: Slot) -> [usize; 2] {
        match slot {
            Slot::Gate | Slot::Up => [self.intermediate, self.hidden],
            Slot::Down => [self.hidden, self.intermediate],
            Slot::Qkv => [self.conv_width(), self.hidden],
            Slot::Z => [self.value_width(), self.hidden],
            Slot::A | Slot::B => [self.v_heads, self.hidden],
            Slot::Out => [self.hidden, self.value_width()],
            Slot::Q => [2 * self.attn_width(), self.hidden],
            Slot::K | Slot::V => [self.kv_heads * HEAD_DIM, self.hidden],
            Slot::O => [self.hidden, self.attn_width()],
        }
    }

    /// The dense 27B geometry and weight recipes qualified for the Thor
    /// product.
    ///
    /// Upstream: `cuda_geometry.zig:140  pub fn sm110Product`.
    #[must_use]
    pub fn sm110_product(&self) -> bool {
        if self.hidden != 5120
            || self.layers != 64
            || self.intermediate != 17_408
            || self.vocab != 248_320
            || self.q_heads != 24
            || self.kv_heads != 4
            || self.k_heads != 16
            || self.v_heads != 48
            || self.eps != 1e-6
            || self.tied
            || self.moe()
            || self.pocket != 0
            || !self.rope_plain
        {
            return false;
        }
        for (i, &linear) in self.linear[..self.layers].iter().enumerate() {
            if linear != !qwen35_layers::every(qwen35_layers::DEFAULT_INTERVAL, i) {
                return false;
            }
        }
        if self.exl3 || self.tfq3 || self.tfq5 || self.bf16 || self.kinds.ct {
            return false;
        }
        if !self.kinds.modelopt {
            return !self.bits.mixed(self.layers);
        }
        if self.kinds.head != Kind::Nvfp4 {
            return false;
        }
        for i in 0..self.layers {
            for slot in [Slot::Gate, Slot::Up, Slot::Down] {
                if self.kinds.of(i, slot) != Kind::Nvfp4 {
                    return false;
                }
            }
            if self.linear[i] {
                for slot in [Slot::Qkv, Slot::Z, Slot::Out] {
                    if self.kinds.of(i, slot) != Kind::Fp8 {
                        return false;
                    }
                }
                for slot in [Slot::A, Slot::B] {
                    if self.kinds.of(i, slot) != Kind::Bf16 {
                        return false;
                    }
                }
            } else {
                for slot in [Slot::Q, Slot::K, Slot::V, Slot::O] {
                    if self.kinds.of(i, slot) != Kind::Fp8 {
                        return false;
                    }
                }
            }
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `cuda_sm110_modes.zig:105  test "SM110 accepts defaults, including explicit off values; other SMs retain every mode"`.
    #[test]
    fn sm110_accepts_defaults_including_explicit_off_values_other_sms_retain_every_mode() {
        check(110, Modes::default()).unwrap();
        check(
            110,
            Modes {
                kv_pages: Some("0"),
                kv_share: Some("0"),
                kv_pages_all: Some("0"),
                request_starts: Some("0"),
                keep_late: Some("0"),
                ..Modes::default()
            },
        )
        .unwrap();
        check(
            121,
            Modes {
                kv8: true,
                prompt_int8: true,
                kv_pages: Some("256"),
                keep_late: Some("1"),
                ..Modes::default()
            },
        )
        .unwrap();
        assert!(!needs_device(Modes {
            kv_pages: Some("0"),
            kv_share: Some("0"),
            kv_pages_all: Some("0"),
            request_starts: Some("0"),
            keep_late: Some("0"),
            ..Modes::default()
        }));
        assert!(needs_device(Modes { kv8: true, ..Modes::default() }));
    }

    /// Mirrors `cuda_sm110_modes.zig:113  test "SM110 refuses every unqualified Qwen serving mode with an explanation"`.
    #[test]
    fn sm110_refuses_every_unqualified_qwen_serving_mode_with_an_explanation() {
        let cases: [(Modes<'_>, Sm110Error); 14] = [
            (Modes { slide: true, ..Modes::default() }, Sm110Error::SlideUnqualified),
            (Modes { dspine: true, ..Modes::default() }, Sm110Error::DspineUnqualified),
            (Modes { dspine_window: Some("256"), ..Modes::default() }, Sm110Error::DspineWindowUnqualified),
            (Modes { kv8: true, ..Modes::default() }, Sm110Error::Fp8KvUnqualified),
            (Modes { prompt_int8: true, ..Modes::default() }, Sm110Error::Int8PromptUnqualified),
            (Modes { rope_yarn: true, ..Modes::default() }, Sm110Error::RopeYarnUnqualified),
            (Modes { kv_pages: Some("256"), ..Modes::default() }, Sm110Error::KvPagesUnqualified),
            (Modes { kv_pages_all: Some("1"), ..Modes::default() }, Sm110Error::KvPagesAllUnqualified),
            (Modes { kv_share: Some("32"), ..Modes::default() }, Sm110Error::KvShareUnqualified),
            (Modes { request_starts: Some("1"), ..Modes::default() }, Sm110Error::RequestStartsUnqualified),
            (Modes { kv_page_test: Some("256"), ..Modes::default() }, Sm110Error::KvPageTestUnqualified),
            (Modes { keep_late: Some("1"), ..Modes::default() }, Sm110Error::KeepLateUnqualified),
            (Modes { no_trees: Some("1"), ..Modes::default() }, Sm110Error::NoTreesUnqualified),
            (Modes { draft_nodes: Some("16"), ..Modes::default() }, Sm110Error::DraftNodesUnqualified),
        ];
        for (modes, err) in cases {
            assert_eq!(Err(err), check(110, modes));
            assert!(explain(err).unwrap().contains("sm_110"));
        }
        assert_eq!(
            Err(Sm110Error::NoTreesUnqualified),
            check(110, Modes { no_trees: Some("0"), ..Modes::default() })
        );
    }

    /// Mirrors `cuda_sm110_open_test.zig:19  test "SM110 startup refuses sharing without pages before the generic page requirement"`.
    /// The environment read and `native.openLanes` page check are replaced by
    /// the pure mode table; the order is the same.
    #[test]
    fn sm110_startup_refuses_sharing_without_pages_before_the_generic_page_requirement() {
        assert_eq!(
            Err(Sm110Error::KvShareUnqualified),
            check(110, Modes { kv_share: Some("32"), ..Modes::default() })
        );
    }

    /// Mirrors `cuda_sm110_open_test.zig:27  test "SM110 startup refuses slide and DSpine while admitting the DFlash2 declaration"`.
    #[test]
    fn sm110_startup_refuses_slide_and_dspine_while_admitting_the_dflash2_declaration() {
        assert_eq!(
            Err(Sm110Error::SlideUnqualified),
            guard_check(
                110,
                Modes { slide: true, ..Modes::default() },
                None,
                false
            )
        );
        let dflash = r#"{"dflash_config":{}}"#;
        guard_check(110, Modes::default(), Some(dflash), true).unwrap();
        let dspine = r#"{"dflash_config":{"selected_prefix_code_bridge":{}}}"#;
        assert_eq!(
            Err(Sm110Error::DspineUnqualified),
            guard_check(110, Modes::default(), Some(dspine), true)
        );
        assert_eq!(
            Err(Sm110Error::DspineWindowUnqualified),
            guard_check(
                110,
                Modes { dspine_window: Some("256"), ..Modes::default() },
                Some(dspine),
                true
            )
        );
    }

    fn dense27b() -> Geometry {
        let mut g = Geometry {
            pocket: 0,
            hidden: 5120,
            intermediate: 17_408,
            layers: 64,
            vocab: 248_320,
            q_heads: 24,
            kv_heads: 4,
            k_heads: 16,
            v_heads: 48,
            eps: 1e-6,
            tied: false,
            context: 8192,
            rope_plain: true,
            rope: Rope::Plain,
            loop_deltas: 0,
            loop_attentions: 0,
            linear: [false; 128],
            arith: Arith::Qwen,
            bits: Widths::default(),
            kinds: Kinds::default(),
            experts: 0,
            top_k: 0,
            expert_bits: 4,
            exl3: false,
            tfq3: false,
            tfq5: false,
            bf16: false,
            first: 0,
            whole: 0,
            embeds: true,
            heads: true,
            loop_: None,
            exlr8: false,
        };
        for i in 0..g.layers {
            g.linear[i] = i % 4 != 3;
        }
        g
    }

    /// Mirrors `cuda_sm110_open_test.zig:65  test "SM110 product admits the two dense 27B formats and refuses other geometry or weight recipes"`.
    #[test]
    fn sm110_product_admits_the_two_dense_27b_formats_and_refuses_other_geometry_or_weight_recipes() {
        let mut g = dense27b();
        assert!(g.sm110_product());
        g.bits.head = 8;
        assert!(!g.sm110_product());
        g.kinds = Kinds { modelopt: true, head: Kind::Nvfp4, ..Kinds::default() };
        for i in 0..g.layers {
            for slot in [Slot::Gate, Slot::Up, Slot::Down] {
                g.kinds.proj[i][slot as usize] = Kind::Nvfp4;
            }
            if g.linear[i] {
                for slot in [Slot::Qkv, Slot::Z, Slot::Out] {
                    g.kinds.proj[i][slot as usize] = Kind::Fp8;
                }
                for slot in [Slot::A, Slot::B] {
                    g.kinds.proj[i][slot as usize] = Kind::Bf16;
                }
            } else {
                for slot in [Slot::Q, Slot::K, Slot::V, Slot::O, Slot::Qkv, Slot::Z, Slot::Out] {
                    g.kinds.proj[i][slot as usize] = Kind::Fp8;
                }
                for slot in [Slot::A, Slot::B] {
                    g.kinds.proj[i][slot as usize] = Kind::Bf16;
                }
            }
        }
        assert!(g.sm110_product());
        g.kinds.proj[0][Slot::Down as usize] = Kind::Bf16;
        assert!(!g.sm110_product());
        g.kinds.proj[0][Slot::Down as usize] = Kind::Nvfp4;
        g.hidden = 4096;
        assert!(!g.sm110_product());
    }

    /// Mirrors `cuda_sm110_open_test.zig:85  test "SM110 product refuses a different recurrent key head count"`.
    #[test]
    fn sm110_product_refuses_a_different_recurrent_key_head_count() {
        let mut g = dense27b();
        g.k_heads = 8;
        assert!(!g.sm110_product());
    }

    /// Mirrors `cuda_sm110_open_test.zig:91  test "SM110 product refuses a different recurrent value head count"`.
    #[test]
    fn sm110_product_refuses_a_different_recurrent_value_head_count() {
        let mut g = dense27b();
        g.v_heads = 32;
        assert!(!g.sm110_product());
    }

    /// Mirrors `cuda_sm110_open_test.zig:97  test "SM110 product refuses a different normalization epsilon"`.
    #[test]
    fn sm110_product_refuses_a_different_normalization_epsilon() {
        let mut g = dense27b();
        g.eps = 1e-5;
        assert!(!g.sm110_product());
    }

    /// Mirrors `cuda_sm110_open_test.zig:103  test "SM110 product refuses tied embedding and output weights"`.
    #[test]
    fn sm110_product_refuses_tied_embedding_and_output_weights() {
        let mut g = dense27b();
        g.tied = true;
        assert!(!g.sm110_product());
    }

    /// Mirrors `cuda_sm110_open_test.zig:109  test "SM110 product refuses a different attention layer schedule"`.
    #[test]
    fn sm110_product_refuses_a_different_attention_layer_schedule() {
        let mut g = dense27b();
        g.linear[g.layers - 1] = true;
        assert!(!g.sm110_product());
    }
}
