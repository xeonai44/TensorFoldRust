//! Reviewed switch metadata and environment-first lookup; stable leaves every
//! existing family default intact.
//!
//! Port of `zig/src/core/profile.zig` (315 lines). The switch names and the
//! reviewed rows are converted exactly from the source text; the logic is
//! hand-ported.

use std::borrow::Cow;

pub use crate::startup_receipt;

/// The served profile (profile.zig:5).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Profile {
    Stable,
}

/// A switch's review class (profile.zig:6).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Class {
    Identical,
    Arithmetic,
    Experimental,
    Debug,
}

/// How a raw value is read (profile.zig:79).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Syntax {
    Count,
    One,
    Auto,
    Present,
    NotZero,
}

/// One backend and family set (profile.zig:80).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Scope {
    pub backend: &'static str,
    pub families: &'static [&'static str],
}

/// A named member of a grouped row (profile.zig:81).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Member {
    pub name: &'static str,
    pub syntax: Syntax,
    pub families: Option<&'static [&'static str]>,
}

impl Member {
    pub fn applies(&self, family: &str) -> bool {
        match self.families {
            None => true,
            Some(families) => families.contains(&family),
        }
    }

    pub fn differs(&self, raw: &str) -> bool {
        different(self.syntax, raw)
    }
}

/// Whether `raw` differs from the family default under `syntax`
/// (profile.zig:94).
fn different(syntax: Syntax, raw: &str) -> bool {
    match syntax {
        Syntax::One => raw == "1",
        Syntax::Count => raw.parse::<usize>().map(|n| n != 0).unwrap_or(true),
        Syntax::Auto => raw != "auto",
        Syntax::Present => true,
        Syntax::NotZero => raw != "0",
    }
}

/// One reviewed row (profile.zig:103 Entry).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Entry {
    pub id: Switch,
    /// A grouped row uses real member names for lookup, never its synthetic id.
    pub members: Option<&'static [Member]>,
    /// A group spanning more than one backend publishes its exact scopes here.
    pub scopes: Option<&'static [Scope]>,
    /// When present, these exact values alone differ from the family
    /// default; otherwise the syntax decides.
    pub report_values: Option<&'static [&'static str]>,
    pub redact: bool,
    pub families: &'static [&'static str],
    pub backend: &'static str,
    pub class: Class,
    pub effect: &'static str,
    pub evidence: &'static str,
    pub syntax: Syntax,
    pub stable: Option<&'static str>,
    /// Unset, the row counts as on ("1") while this switch is on.
    pub on_with: Option<Switch>,
}

impl Entry {
    /// The field defaults (profile.zig:103-120).
    pub const DEFAULT: Entry = Entry {
        id: Switch::TfCudaPoolAfterWarmup,
        members: None,
        scopes: None,
        report_values: None,
        redact: false,
        families: &[],
        backend: "cuda",
        class: Class::Identical,
        effect: "",
        evidence: "",
        syntax: Syntax::Count,
        stable: None,
        on_with: None,
    };

    pub fn name(&self) -> &'static str {
        self.id.name()
    }

    pub fn applies(&self, family: &str, backend: &str) -> bool {
        if let Some(scopes) = self.scopes {
            for scope in scopes {
                if scope.backend != backend {
                    continue;
                }
                if scope.families.contains(&family) {
                    return true;
                }
            }
            return false;
        }
        if self.backend != backend {
            return false;
        }
        self.families.contains(&family)
    }

    pub fn differs(&self, raw: &str) -> bool {
        if let Some(values) = self.report_values {
            return values.contains(&raw);
        }
        different(self.syntax, raw)
    }

    /// The row's value as served: its own when present, else "1" when
    /// `on_with`'s value (`by`) turns it on (profile.zig:148).
    pub fn served<'a>(&self, own: Option<&'a str>, by: Option<&'a str>) -> Option<&'a str> {
        if own.is_some() || self.on_with.is_none() {
            return own;
        }
        let v = by?;
        if !blank(v) && different(entry(self.on_with.expect("checked")).syntax, v) {
            Some("1")
        } else {
            None
        }
    }
}

/// The row for a switch; rows of one switch share its lookup
/// (profile.zig:260).
///
/// # Panics
/// When the registry lacks a switch (the invariant test rules it out).
pub fn entry(id: Switch) -> Entry {
    *ENTRIES
        .iter()
        .find(|e| e.id == id)
        .expect("every profile switch has a registry entry")
}

/// A present environment value wins byte for byte, even empty, zero, or
/// invalid for the family's parser (profile.zig:266).
pub fn resolve<'a>(
    profile: Profile,
    id: Switch,
    environment: Option<&'a str>,
) -> Option<Cow<'a, str>> {
    if let Some(v) = environment {
        return Some(Cow::Borrowed(v));
    }
    match profile {
        Profile::Stable => entry(id).stable.map(Cow::Borrowed),
    }
}

/// One switch's value as the environment serves it (profile.zig:274 get).
pub fn get(id: Switch) -> Option<String> {
    value(Profile::Stable, id)
}

/// [`get`] for a reader that parses the text: empty or whitespace-only text
/// reads as unset (profile.zig:279 given).
pub fn given(id: Switch) -> Option<String> {
    let v = get(id)?;
    if blank(&v) {
        resolve(Profile::Stable, id, None).map(Cow::into_owned)
    } else {
        Some(v)
    }
}

/// Empty or whitespace-only text, which a parsing reader takes as unset
/// (profile.zig:285).
fn blank(v: &str) -> bool {
    v.trim_matches([' ', '\t', '\r', '\n']).is_empty()
}

/// One switch's value for a profile chosen at runtime: the same
/// environment-first rule as [`get`] (profile.zig:290).
pub fn value(profile: Profile, id: Switch) -> Option<String> {
    if entry(id).members.is_some() {
        return None;
    }
    let raw = std::env::var(entry(id).name()).ok();
    resolve(profile, id, raw.as_deref()).map(Cow::into_owned)
}

/// The registry row a switch's environment name belongs to; none for a name
/// the table does not cover (profile.zig:297).
pub fn registered(name: &str) -> Option<Switch> {
    for id in Switch::ALL {
        // the grouped row's synthetic id is not a real environment name
        if name != "slide_learn_mode" && name == id.name() {
            return Some(id);
        }
    }
    for member in entry(Switch::SlideLearnMode).members.unwrap_or(&[]) {
        if name == member.name {
            return Some(Switch::SlideLearnMode);
        }
    }
    None
}

/// A runtime name lookup: a registered switch resolves through the profile,
/// any other name through the environment as before (profile.zig:307).
pub fn lookup(name: &str) -> Option<String> {
    let raw = std::env::var(name).ok();
    if let Some(id) = registered(name) {
        return resolve(Profile::Stable, id, raw.as_deref()).map(Cow::into_owned);
    }
    raw
}

/// A reviewed switch name (profile.zig:7 Switch).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Switch {
    TfCudaPoolAfterWarmup,
    TfCacheEvict,
    TfQwenKvPages,
    TfQwenKvPagesAll,
    TfQwenBytehingeEmbed,
    TfQwenKvShare,
    TfQwenKvHost,
    TfQwenRequestStarts,
    TfQwenPdl,
    TfQwenDecodeW2,
    TfQwenMergeWide,
    TfQwenPromptSplitk,
    TfQwenPromptSplitkVerify,
    TfQwenPromptCoop,
    TfQwenInt8Tiles,
    TfQwenLazySave,
    TfQwenLazySaveVerify,
    TfGlmRequestStarts,
    TfKvShare,
    TfKvPageDisk,
    TfFlashnextKvPages,
    TfFlashnextKvPagesAll,
    TfKvPages,
    TfGlmKvHost,
    TfGlmKvHostShared,
    TfGlmPromptTail,
    TfGlmGraphs,
    TfGlmHostCache,
    TfGlmPairExperts,
    TfGlmVisionHost,
    TfGlmVisionFused,
    TfGlmPdl,
    TfGlmPromptSteps,
    TfGlmShared,
    TensorfoldPromptCacheKeepOthers,
    TensorfoldKolibriKvPages,
    TensorfoldDoryKvPages,
    GemmaDraftBf16,
    TfAneColumns,
    TfPromptRows,
    TensorfoldGemma4KvPages,
    TensorfoldSpark25KvPages,
    TensorfoldLfm2KvPages,
    TensorfoldLfm3KvPages,
    TfNemotronMetalKvPages,
    TfQwen27MetalKvPages,
    TfQwen35MetalKvPages,
    TfQ27MtpGpuPick,
    SlideLearnMode,
    TfDsv41ExpertTopp,
    TfDsv41Nucleus,
    TfDsv41Context,
    TfDsv41Layers,
    TfDsv41OwnPrefill,
    TfDsv41PrefillPieces,
    TfDsv41Slots,
    TfDsv41PoolTokens,
    TfDsv41KvSplit,
    TfDsv41KvSplitUnionMib,
    TfDsv41NeedsPool,
    TfDsv41MhcDefer,
    TfDsv41Drafts,
    TfDsv41Sampling,
    TfDsv41Images,
    TfDsv41BiasVl,
    TfDsv41EngramDir,
    TfDsv41SchemaPrompt,
    TfDsv41RowsCap,
    TfDsv41ToolGrammar,
    TfDsv41CopyDrafter,
}

impl Switch {
    /// Every switch, in the registry's declaration order.
    pub const ALL: [Switch; 70] = [
        Switch::TfCudaPoolAfterWarmup,
        Switch::TfCacheEvict,
        Switch::TfQwenKvPages,
        Switch::TfQwenKvPagesAll,
        Switch::TfQwenBytehingeEmbed,
        Switch::TfQwenKvShare,
        Switch::TfQwenKvHost,
        Switch::TfQwenRequestStarts,
        Switch::TfQwenPdl,
        Switch::TfQwenDecodeW2,
        Switch::TfQwenMergeWide,
        Switch::TfQwenPromptSplitk,
        Switch::TfQwenPromptSplitkVerify,
        Switch::TfQwenPromptCoop,
        Switch::TfQwenInt8Tiles,
        Switch::TfQwenLazySave,
        Switch::TfQwenLazySaveVerify,
        Switch::TfGlmRequestStarts,
        Switch::TfKvShare,
        Switch::TfKvPageDisk,
        Switch::TfFlashnextKvPages,
        Switch::TfFlashnextKvPagesAll,
        Switch::TfKvPages,
        Switch::TfGlmKvHost,
        Switch::TfGlmKvHostShared,
        Switch::TfGlmPromptTail,
        Switch::TfGlmGraphs,
        Switch::TfGlmHostCache,
        Switch::TfGlmPairExperts,
        Switch::TfGlmVisionHost,
        Switch::TfGlmVisionFused,
        Switch::TfGlmPdl,
        Switch::TfGlmPromptSteps,
        Switch::TfGlmShared,
        Switch::TensorfoldPromptCacheKeepOthers,
        Switch::TensorfoldKolibriKvPages,
        Switch::TensorfoldDoryKvPages,
        Switch::GemmaDraftBf16,
        Switch::TfAneColumns,
        Switch::TfPromptRows,
        Switch::TensorfoldGemma4KvPages,
        Switch::TensorfoldSpark25KvPages,
        Switch::TensorfoldLfm2KvPages,
        Switch::TensorfoldLfm3KvPages,
        Switch::TfNemotronMetalKvPages,
        Switch::TfQwen27MetalKvPages,
        Switch::TfQwen35MetalKvPages,
        Switch::TfQ27MtpGpuPick,
        Switch::SlideLearnMode,
        Switch::TfDsv41ExpertTopp,
        Switch::TfDsv41Nucleus,
        Switch::TfDsv41Context,
        Switch::TfDsv41Layers,
        Switch::TfDsv41OwnPrefill,
        Switch::TfDsv41PrefillPieces,
        Switch::TfDsv41Slots,
        Switch::TfDsv41PoolTokens,
        Switch::TfDsv41KvSplit,
        Switch::TfDsv41KvSplitUnionMib,
        Switch::TfDsv41NeedsPool,
        Switch::TfDsv41MhcDefer,
        Switch::TfDsv41Drafts,
        Switch::TfDsv41Sampling,
        Switch::TfDsv41Images,
        Switch::TfDsv41BiasVl,
        Switch::TfDsv41EngramDir,
        Switch::TfDsv41SchemaPrompt,
        Switch::TfDsv41RowsCap,
        Switch::TfDsv41ToolGrammar,
        Switch::TfDsv41CopyDrafter,
    ];

    /// The environment name, exactly as the registry declares it.
    pub fn name(self) -> &'static str {
        match self {
            Switch::TfCudaPoolAfterWarmup => "TF_CUDA_POOL_AFTER_WARMUP",
            Switch::TfCacheEvict => "TF_CACHE_EVICT",
            Switch::TfQwenKvPages => "TF_QWEN_KV_PAGES",
            Switch::TfQwenKvPagesAll => "TF_QWEN_KV_PAGES_ALL",
            Switch::TfQwenBytehingeEmbed => "TF_QWEN_BYTEHINGE_EMBED",
            Switch::TfQwenKvShare => "TF_QWEN_KV_SHARE",
            Switch::TfQwenKvHost => "TF_QWEN_KV_HOST",
            Switch::TfQwenRequestStarts => "TF_QWEN_REQUEST_STARTS",
            Switch::TfQwenPdl => "TF_QWEN_PDL",
            Switch::TfQwenDecodeW2 => "TF_QWEN_DECODE_W2",
            Switch::TfQwenMergeWide => "TF_QWEN_MERGE_WIDE",
            Switch::TfQwenPromptSplitk => "TF_QWEN_PROMPT_SPLITK",
            Switch::TfQwenPromptSplitkVerify => "TF_QWEN_PROMPT_SPLITK_VERIFY",
            Switch::TfQwenPromptCoop => "TF_QWEN_PROMPT_COOP",
            Switch::TfQwenInt8Tiles => "TF_QWEN_INT8_TILES",
            Switch::TfQwenLazySave => "TF_QWEN_LAZY_SAVE",
            Switch::TfQwenLazySaveVerify => "TF_QWEN_LAZY_SAVE_VERIFY",
            Switch::TfGlmRequestStarts => "TF_GLM_REQUEST_STARTS",
            Switch::TfKvShare => "TF_KV_SHARE",
            Switch::TfKvPageDisk => "TF_KV_PAGE_DISK",
            Switch::TfFlashnextKvPages => "TF_FLASHNEXT_KV_PAGES",
            Switch::TfFlashnextKvPagesAll => "TF_FLASHNEXT_KV_PAGES_ALL",
            Switch::TfKvPages => "TF_KV_PAGES",
            Switch::TfGlmKvHost => "TF_GLM_KV_HOST",
            Switch::TfGlmKvHostShared => "TF_GLM_KV_HOST_SHARED",
            Switch::TfGlmPromptTail => "TF_GLM_PROMPT_TAIL",
            Switch::TfGlmGraphs => "TF_GLM_GRAPHS",
            Switch::TfGlmHostCache => "TF_GLM_HOST_CACHE",
            Switch::TfGlmPairExperts => "TF_GLM_PAIR_EXPERTS",
            Switch::TfGlmVisionHost => "TF_GLM_VISION_HOST",
            Switch::TfGlmVisionFused => "TF_GLM_VISION_FUSED",
            Switch::TfGlmPdl => "TF_GLM_PDL",
            Switch::TfGlmPromptSteps => "TF_GLM_PROMPT_STEPS",
            Switch::TfGlmShared => "TF_GLM_SHARED",
            Switch::TensorfoldPromptCacheKeepOthers => "TENSORFOLD_PROMPT_CACHE_KEEP_OTHERS",
            Switch::TensorfoldKolibriKvPages => "TENSORFOLD_KOLIBRI_KV_PAGES",
            Switch::TensorfoldDoryKvPages => "TENSORFOLD_DORY_KV_PAGES",
            Switch::GemmaDraftBf16 => "GEMMA_DRAFT_BF16",
            Switch::TfAneColumns => "TF_ANE_COLUMNS",
            Switch::TfPromptRows => "TF_PROMPT_ROWS",
            Switch::TensorfoldGemma4KvPages => "TENSORFOLD_GEMMA4_KV_PAGES",
            Switch::TensorfoldSpark25KvPages => "TENSORFOLD_SPARK25_KV_PAGES",
            Switch::TensorfoldLfm2KvPages => "TENSORFOLD_LFM2_KV_PAGES",
            Switch::TensorfoldLfm3KvPages => "TENSORFOLD_LFM3_KV_PAGES",
            Switch::TfNemotronMetalKvPages => "TF_NEMOTRON_METAL_KV_PAGES",
            Switch::TfQwen27MetalKvPages => "TF_QWEN27_METAL_KV_PAGES",
            Switch::TfQwen35MetalKvPages => "TF_QWEN35_METAL_KV_PAGES",
            Switch::TfQ27MtpGpuPick => "TF_Q27_MTP_GPU_PICK",
            Switch::SlideLearnMode => "slide_learn_mode",
            Switch::TfDsv41ExpertTopp => "TF_DSV41_EXPERT_TOPP",
            Switch::TfDsv41Nucleus => "TF_DSV41_NUCLEUS",
            Switch::TfDsv41Context => "TF_DSV41_CONTEXT",
            Switch::TfDsv41Layers => "TF_DSV41_LAYERS",
            Switch::TfDsv41OwnPrefill => "TF_DSV41_OWN_PREFILL",
            Switch::TfDsv41PrefillPieces => "TF_DSV41_PREFILL_PIECES",
            Switch::TfDsv41Slots => "TF_DSV41_SLOTS",
            Switch::TfDsv41PoolTokens => "TF_DSV41_POOL_TOKENS",
            Switch::TfDsv41KvSplit => "TF_DSV41_KV_SPLIT",
            Switch::TfDsv41KvSplitUnionMib => "TF_DSV41_KV_SPLIT_UNION_MIB",
            Switch::TfDsv41NeedsPool => "TF_DSV41_NEEDS_POOL",
            Switch::TfDsv41MhcDefer => "TF_DSV41_MHC_DEFER",
            Switch::TfDsv41Drafts => "TF_DSV41_DRAFTS",
            Switch::TfDsv41Sampling => "TF_DSV41_SAMPLING",
            Switch::TfDsv41Images => "TF_DSV41_IMAGES",
            Switch::TfDsv41BiasVl => "TF_DSV41_BIAS_VL",
            Switch::TfDsv41EngramDir => "TF_DSV41_ENGRAM_DIR",
            Switch::TfDsv41SchemaPrompt => "TF_DSV41_SCHEMA_PROMPT",
            Switch::TfDsv41RowsCap => "TF_DSV41_ROWS_CAP",
            Switch::TfDsv41ToolGrammar => "TF_DSV41_TOOL_GRAMMAR",
            Switch::TfDsv41CopyDrafter => "TF_DSV41_COPY_DRAFTER",
        }
    }
}

// The families each row serves (profile.zig:155-162).
const QWEN: &[&str] = &["qwen3_5", "qwen3_5_moe", "sensenova_loop"];
const NEMOTRON: &[&str] = &["nemotron_h", "nemotron_h_omni"];
const SLIDE_CUDA: &[&str] = &["nemotron_h", "nemotron_h_omni", "qwen3_5"];
const FLASH: &[&str] = &["qwen4_exp"];
const GLM: &[&str] = &["glm5_next", "glm_moe_dsa"];
pub const CUDA_CACHE: &[&str] = &["nemotron_h", "nemotron_h_omni", "nemo_speechlm", "glm5_next", "glm_moe_dsa", "minimax_m3_vl", "qwen3_5", "qwen3_5_moe", "sensenova_loop", "qwen4_exp", "kolibri1", "gemma4", "gemma4_unified", "spark2_5", "dory", "lfm2_moe", "muse_spark", "hy_v4_flash", "ricursive", "inkling2_loop", "lfm3"];

/// The reviewed rows (profile.zig:164 entries).
pub static ENTRIES: [Entry; 71] = [
    Entry {
        id: Switch::TfCudaPoolAfterWarmup,
        families: &["qwen3_5"],
        class: Class::Experimental,
        syntax: Syntax::One,
        report_values: Some(&["1"]),
        effect: "Size an idle device KV pool after Qwen DFlash2 warm-up",
        evidence: "Default off; host sizing checks; device capacity and token checks required",
        ..Entry::DEFAULT
    },
    Entry {
        id: Switch::TfCacheEvict,
        families: CUDA_CACHE,
        backend: "multiple",
        scopes: Some(&[Scope { backend: "cuda", families: CUDA_CACHE }, Scope { backend: "metal", families: &["nemotron_h", "qwen3_5", "qwen3_5_moe", "qwen4_exp", "glm5_next", "glm_moe_dsa", "minimax_m3_vl", "gemma4", "gemma4_unified", "spark2_5", "llama", "lfm2_moe", "lfm3", "lfm3_vl", "step5_vl", "kimi_k3", "kimi_k31"] }, Scope { backend: "xpu", families: &["nemotron_h", "lfm3", "qwen3_5", "gemma4"] }]),
        class: Class::Experimental,
        syntax: Syntax::Present,
        report_values: Some(&["decayed_resume"]),
        effect: "Opt into bounded resume credit for RAM snapshot eviction",
        evidence: "#3241; synthetic host rows gate; default main unchanged",
        ..Entry::DEFAULT
    },
    Entry {
        id: Switch::TfQwenRequestStarts,
        families: QWEN,
        class: Class::Arithmetic,
        syntax: Syntax::One,
        effect: "Opt into CUDA message-start prompt cuts",
        evidence: "#1334; default-off; GB10 six-turn: resumed equals fresh, one reply differs from unset",
        ..Entry::DEFAULT
    },
    Entry {
        id: Switch::TfQwenPdl,
        families: QWEN,
        backend: "cuda",
        class: Class::Identical,
        syntax: Syntax::One,
        report_values: Some(&["0", "1"]),
        effect: "Programmatic dependent launches on Qwen3.8's qmmf lanes and glue: unset, on for sm_12x alone; 0 off, 1 on from sm_90",
        evidence: "REV26; SASS gate and byte-identical contract cells; #4706: GB10 tokens unchanged",
        ..Entry::DEFAULT
    },
    Entry {
        id: Switch::TfQwenDecodeW2,
        families: QWEN,
        backend: "cuda",
        class: Class::Identical,
        syntax: Syntax::One,
        report_values: Some(&["1"]),
        effect: "Decode windows of 6-10 rows over a long whole fp8 cache take a warp-per-tile attention kernel",
        evidence: "#5309; default off; kernel contract cells byte-equal to tf_q35_attn_rows8; RTX 5090 tokens unchanged",
        ..Entry::DEFAULT
    },
    Entry {
        id: Switch::TfQwenMergeWide,
        families: QWEN,
        backend: "cuda",
        class: Class::Identical,
        syntax: Syntax::One,
        report_values: Some(&["1"]),
        effect: "Decode attention merges give each head value its own thread instead of 8 values to a lane of one warp",
        evidence: "#6161; default off; kernel contract cells byte-equal to tf_q35_attn_merge; RTX 5090 tokens unchanged",
        ..Entry::DEFAULT
    },
    Entry {
        id: Switch::TfQwenPromptSplitk,
        families: QWEN,
        backend: "cuda",
        class: Class::Identical,
        syntax: Syntax::One,
        report_values: Some(&["1"]),
        effect: "Prompt chunks of at most 64 rows over an fp8 KV cache spread their keys over every SM",
        evidence: "#5309; default off; kernel contract cells byte-equal to the tile kernel; RTX 5090 tokens unchanged",
        ..Entry::DEFAULT
    },
    Entry {
        id: Switch::TfQwenPromptSplitkVerify,
        families: QWEN,
        backend: "cuda",
        class: Class::Debug,
        syntax: Syntax::One,
        report_values: Some(&["1"]),
        effect: "Run the tile kernel beside every split or cooperative prompt chunk and stop on a differing bit",
        evidence: "#5309",
        ..Entry::DEFAULT
    },
    Entry {
        id: Switch::TfQwenPromptCoop,
        families: QWEN,
        backend: "cuda",
        class: Class::Identical,
        syntax: Syntax::One,
        report_values: Some(&["1"]),
        effect: "Prompt chunks of 49 to 1,536 rows over an fp8 KV cache share each 16-row fold over 2 to 4 warps",
        evidence: "#6036; default off; kernel contract cells byte-equal to the tile kernel",
        ..Entry::DEFAULT
    },
    Entry {
        id: Switch::TfQwenInt8Tiles,
        families: QWEN,
        backend: "cuda",
        class: Class::Identical,
        syntax: Syntax::One,
        report_values: Some(&["1"]),
        effect: "Int8 prompt GEMMs take a smaller tile where the 128 x 128 grid leaves SMs idle",
        evidence: "#6059; default off; kernel contract cells byte-equal to tf_w4a8_prefill",
        ..Entry::DEFAULT
    },
    Entry {
        id: Switch::TfQwenLazySave,
        families: QWEN,
        backend: "cuda",
        class: Class::Identical,
        syntax: Syntax::One,
        report_values: Some(&["1"]),
        effect: "Kept prompt states leave their key/value rows in the cache that wrote them until it rewrites them",
        evidence: "#5737; default off; host test images equal the eager copy's; RTX 5090 tokens and output unchanged",
        ..Entry::DEFAULT
    },
    Entry {
        id: Switch::TfQwenLazySaveVerify,
        families: QWEN,
        backend: "cuda",
        class: Class::Debug,
        syntax: Syntax::One,
        report_values: Some(&["1"]),
        effect: "Copy every lazy save's rows to the host too and compare them with the cache at each restore that copied none",
        evidence: "#5737",
        ..Entry::DEFAULT
    },
    Entry {
        id: Switch::TfGlmRequestStarts,
        families: &["glm5_next"],
        class: Class::Arithmetic,
        syntax: Syntax::One,
        effect: "Opt into CUDA message-start prompt cuts",
        evidence: "#2396; default-off; GB10 TP=2 receipts in #2404",
        ..Entry::DEFAULT
    },
    Entry {
        id: Switch::TfQwenKvPages,
        families: QWEN,
        class: Class::Identical,
        effect: "KV pool page size; memory and workload tradeoffs",
        evidence: "#1357",
        ..Entry::DEFAULT
    },
    Entry {
        id: Switch::TfQwenKvPagesAll,
        families: QWEN,
        class: Class::Debug,
        syntax: Syntax::One,
        effect: "Put the engine's own stream on pages too",
        evidence: "#1357",
        ..Entry::DEFAULT
    },
    Entry {
        id: Switch::TfQwenBytehingeEmbed,
        families: QWEN,
        backend: "cuda",
        class: Class::Identical,
        syntax: Syntax::One,
        report_values: Some(&["1"]),
        effect: "Pack the dense Qwen3.8-27B NVFP4 device embedding losslessly by row",
        evidence: "#6073; default off; the loader verifies every packed row against the checkpoint on the GPU",
        ..Entry::DEFAULT
    },
    Entry {
        id: Switch::TfQwenKvShare,
        families: QWEN,
        class: Class::Identical,
        effect: "Keep prompt pages and bounded recurrent snapshots",
        evidence: "#1357",
        ..Entry::DEFAULT
    },
    Entry {
        id: Switch::TfQwenKvHost,
        families: QWEN,
        class: Class::Identical,
        syntax: Syntax::One,
        effect: "Keep KV pages in mapped host memory; one stream, state runs on the device",
        evidence: "#2637",
        ..Entry::DEFAULT
    },
    Entry {
        id: Switch::TfKvPageDisk,
        families: GLM,
        backend: "cuda",
        class: Class::Identical,
        syntax: Syntax::One,
        effect: "Opt into exact per-page disk persistence under TF_KV_SHARE",
        evidence: "Default off pending device replay; checked page and recurrence bytes",
        ..Entry::DEFAULT
    },
    Entry {
        id: Switch::TfKvShare,
        families: &["gemma4", "gemma4_unified", "kolibri1", "spark2_5", "glm5_next", "glm_moe_dsa", "dory", "hy_v4_flash"],
        class: Class::Identical,
        effect: "Keep prompt states over the core KV pool",
        evidence: "#1657",
        ..Entry::DEFAULT
    },
    Entry {
        id: Switch::TfFlashnextKvPages,
        families: FLASH,
        class: Class::Experimental,
        effect: "KV pool page size; no profile qualifies it yet",
        evidence: "#1660",
        ..Entry::DEFAULT
    },
    Entry {
        id: Switch::TfFlashnextKvPagesAll,
        families: FLASH,
        class: Class::Debug,
        syntax: Syntax::One,
        effect: "Put every stream on pool pages for checks",
        evidence: "#1660",
        ..Entry::DEFAULT
    },
    Entry {
        id: Switch::TfKvPages,
        families: GLM,
        class: Class::Identical,
        syntax: Syntax::Auto,
        effect: "GLM KV pool pages; auto from two ranks with BF16, windows with FP8",
        evidence: "#1322",
        ..Entry::DEFAULT
    },
    Entry {
        id: Switch::TfKvPages,
        families: &["nemotron_h", "nemotron_h_omni"],
        class: Class::Identical,
        report_values: Some(&["0", "all"]),
        effect: "Nemotron KV pool pages by default; exact 0 disables, exact all pages every stream",
        evidence: "#781",
        ..Entry::DEFAULT
    },
    Entry {
        id: Switch::TfGlmKvHost,
        families: GLM,
        class: Class::Identical,
        syntax: Syntax::One,
        effect: "Keep the DSA layers' latent rows on pinned host pages",
        evidence: "#1795",
        ..Entry::DEFAULT
    },
    Entry {
        id: Switch::TfGlmKvHostShared,
        families: GLM,
        class: Class::Identical,
        syntax: Syntax::One,
        effect: "One copy of those host pages across the ranks on one host",
        evidence: "#1795",
        ..Entry::DEFAULT
    },
    Entry {
        id: Switch::TfGlmPromptTail,
        families: GLM,
        class: Class::Identical,
        syntax: Syntax::One,
        effect: "Keep a raw prompt's state at its last chunk start, from the chat states' budget",
        evidence: "#2226",
        ..Entry::DEFAULT
    },
    Entry {
        id: Switch::TfGlmGraphs,
        families: GLM,
        class: Class::Identical,
        syntax: Syntax::One,
        effect: "Replay verify windows as CUDA graphs on each rank",
        evidence: "#1490",
        ..Entry::DEFAULT
    },
    Entry {
        id: Switch::TfGlmHostCache,
        families: GLM,
        class: Class::Identical,
        syntax: Syntax::One,
        effect: "Keep kept prompt states in pinned host memory instead of on the device",
        evidence: "#2370",
        ..Entry::DEFAULT
    },
    Entry {
        id: Switch::TfGlmVisionHost,
        families: &["glm5_next"],
        class: Class::Identical,
        syntax: Syntax::One,
        effect: "Keep the vision tower's weights in pinned host memory, staged a unit at a time",
        evidence: "#2370",
        ..Entry::DEFAULT
    },
    Entry {
        id: Switch::TfGlmPairExperts,
        families: &["glm5_next"],
        class: Class::Identical,
        syntax: Syntax::One,
        effect: "Route two paired CUDA prompt chunks through 128-pair NVFP4 expert items",
        evidence: "REV25 E1; default-off; host gates; device A/B required",
        ..Entry::DEFAULT
    },
    Entry {
        id: Switch::TfGlmVisionFused,
        families: &["glm5_next"],
        class: Class::Arithmetic,
        syntax: Syntax::One,
        effect: "Run the vision tower's attention as vit's full-attention kernel; its sums run in another order than cuBLASLt's",
        evidence: "#3614",
        ..Entry::DEFAULT
    },
    Entry {
        id: Switch::TfGlmPdl,
        families: GLM,
        class: Class::Identical,
        report_values: Some(&["0"]),
        effect: "Exact 0 turns off the forward's dependent launches",
        evidence: "#2370",
        ..Entry::DEFAULT
    },
    Entry {
        id: Switch::TfGlmPromptSteps,
        families: GLM,
        class: Class::Identical,
        report_values: Some(&["0"]),
        effect: "Exact 0 runs rank 0's prompt passes whole, not in chunks",
        evidence: "#2370",
        ..Entry::DEFAULT
    },
    Entry {
        id: Switch::TfGlmShared,
        families: GLM,
        class: Class::Identical,
        report_values: Some(&["0"]),
        effect: "Exact 0 runs each of rank 0's windows in its own forward",
        evidence: "#2370",
        ..Entry::DEFAULT
    },
    Entry {
        id: Switch::TensorfoldPromptCacheKeepOthers,
        families: CUDA_CACHE,
        class: Class::Identical,
        syntax: Syntax::One,
        effect: "A new prompt state that fits only by evicting another conversation's is not kept",
        evidence: "#2346",
        ..Entry::DEFAULT
    },
    Entry {
        id: Switch::TensorfoldKolibriKvPages,
        families: &["kolibri1"],
        class: Class::Arithmetic,
        report_values: Some(&["0"]),
        effect: "Exact 0 disables requested pool pages; other text keeps the option",
        evidence: "#2370",
        ..Entry::DEFAULT
    },
    Entry {
        id: Switch::TensorfoldDoryKvPages,
        families: &["dory"],
        class: Class::Arithmetic,
        syntax: Syntax::NotZero,
        on_with: Some(Switch::TfKvShare),
        effect: "Present text except exact 0 selects pool pages instead of default windows",
        evidence: "#2370",
        ..Entry::DEFAULT
    },
    Entry {
        id: Switch::GemmaDraftBf16,
        families: &["gemma4", "gemma4_unified"],
        backend: "metal",
        class: Class::Debug,
        report_values: Some(&["all", "fc", "self_attn.q_proj", "self_attn.k_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.down_proj"]),
        effect: "Keep selected drafter stacks in stored BF16 instead of quantizing them",
        evidence: "#2370",
        ..Entry::DEFAULT
    },
    Entry {
        id: Switch::TfAneColumns,
        families: &["qwen3_5", "qwen4_exp"],
        backend: "metal",
        class: Class::Experimental,
        effect: "FP16 Neural Engine prompt columns; exact output not qualified",
        evidence: "#2370, #6467",
        ..Entry::DEFAULT
    },
    Entry {
        id: Switch::TfPromptRows,
        families: QWEN,
        backend: "metal",
        class: Class::Arithmetic,
        syntax: Syntax::Present,
        effect: "Explicit prompt frame capacity and kept-state key geometry",
        evidence: "#2370",
        ..Entry::DEFAULT
    },
    Entry {
        id: Switch::SlideLearnMode,
        families: SLIDE_CUDA,
        backend: "multiple",
        scopes: Some(&[Scope { backend: "cuda", families: SLIDE_CUDA }, Scope { backend: "metal", families: NEMOTRON }]),
        members: Some(&[Member { name: "TF_SLIDE_POCKET_KEY", syntax: Syntax::Auto, families: None }, Member { name: "TF_SLIDE_EDIT", syntax: Syntax::Present, families: Some(NEMOTRON) }, Member { name: "TF_SLIDE_PROBE", syntax: Syntax::Present, families: Some(NEMOTRON) }, Member { name: "TF_SLIDE_ROUTED", syntax: Syntax::Present, families: Some(NEMOTRON) }]),
        class: Class::Experimental,
        effect: "Pocket keying and presence-selected edit, probe or routed learning modes",
        evidence: "#2370",
        ..Entry::DEFAULT
    },
    Entry {
        id: Switch::TensorfoldGemma4KvPages,
        families: &["gemma4", "gemma4_unified"],
        class: Class::Identical,
        report_values: Some(&["0"]),
        effect: "Global caches lease pool pages by default; 0 keeps them linear",
        evidence: "#1619",
        ..Entry::DEFAULT
    },
    Entry {
        id: Switch::TensorfoldSpark25KvPages,
        families: &["spark2_5"],
        class: Class::Identical,
        report_values: Some(&["0"]),
        effect: "Full caches lease pool pages by default; 0 keeps them linear",
        evidence: "#1653",
        ..Entry::DEFAULT
    },
    Entry {
        id: Switch::TensorfoldLfm2KvPages,
        families: &["lfm2_moe"],
        class: Class::Identical,
        report_values: Some(&["0"]),
        effect: "Attention caches lease pool pages by default; 0 keeps fixed pages a stream",
        evidence: "#1503",
        ..Entry::DEFAULT
    },
    Entry {
        id: Switch::TensorfoldLfm3KvPages,
        families: &["lfm3"],
        class: Class::Identical,
        report_values: Some(&["0"]),
        effect: "Full-attention caches lease pool pages by default; 0 keeps fixed pages a stream",
        evidence: "#1508",
        ..Entry::DEFAULT
    },
    Entry {
        id: Switch::TfNemotronMetalKvPages,
        families: &["nemotron_h"],
        backend: "metal",
        class: Class::Identical,
        syntax: Syntax::One,
        effect: "Only exact 1 puts keys and values in the core pool's pages; unset, whole caches made at open",
        evidence: "#1537",
        ..Entry::DEFAULT
    },
    Entry {
        id: Switch::TfQwen27MetalKvPages,
        families: &["qwen3_5"],
        backend: "metal",
        class: Class::Arithmetic,
        syntax: Syntax::One,
        effect: "Only exact 1 puts the 27B's keys and values in core-pool pages; refused on Macs with tensor units",
        evidence: "#2370; class until a main-against-branch token-hash run on a Mac without tensor units",
        ..Entry::DEFAULT
    },
    Entry {
        id: Switch::TfQwen35MetalKvPages,
        families: QWEN,
        backend: "metal",
        class: Class::Arithmetic,
        syntax: Syntax::One,
        effect: "Only exact 1 puts the streams' keys and values in core-pool pages; unset, whole caches at load",
        evidence: "#2370; class until a main-against-branch token-hash run",
        ..Entry::DEFAULT
    },
    Entry {
        id: Switch::TfQ27MtpGpuPick,
        families: &["qwen3_5"],
        backend: "metal",
        class: Class::Arithmetic,
        syntax: Syntax::One,
        effect: "Only exact 1 fuses the 27B MTP absorb into one command buffer and picks drafts on the GPU",
        evidence: "class until a draft-on against draft-off token-hash run on a Mac without tensor units",
        ..Entry::DEFAULT
    },
    Entry {
        id: Switch::TfDsv41ExpertTopp,
        families: &["deepseek_v41"],
        class: Class::Experimental,
        syntax: Syntax::Present,
        effect: "Expert top-p routing mass",
        evidence: "#2370",
        ..Entry::DEFAULT
    },
    Entry {
        id: Switch::TfDsv41Nucleus,
        families: &["deepseek_v41"],
        class: Class::Arithmetic,
        syntax: Syntax::Present,
        effect: "Nucleus candidate count",
        evidence: "#2370",
        ..Entry::DEFAULT
    },
    Entry {
        id: Switch::TfDsv41Context,
        families: &["deepseek_v41"],
        class: Class::Arithmetic,
        syntax: Syntax::Present,
        effect: "Slot position limit",
        evidence: "#2370",
        ..Entry::DEFAULT
    },
    Entry {
        id: Switch::TfDsv41Layers,
        families: &["deepseek_v41"],
        class: Class::Debug,
        syntax: Syntax::Present,
        effect: "Loaded backbone layer subset",
        evidence: "#2370",
        ..Entry::DEFAULT
    },
    Entry {
        id: Switch::TfDsv41OwnPrefill,
        families: &["deepseek_v41"],
        class: Class::Experimental,
        syntax: Syntax::Present,
        effect: "Prompt prefill program; ranks must agree",
        evidence: "#2370",
        ..Entry::DEFAULT
    },
    Entry {
        id: Switch::TfDsv41PrefillPieces,
        families: &["deepseek_v41"],
        class: Class::Experimental,
        syntax: Syntax::Present,
        effect: "Host prompt-piece scheduler",
        evidence: "#2370",
        ..Entry::DEFAULT
    },
    Entry {
        id: Switch::TfDsv41Slots,
        families: &["deepseek_v41"],
        class: Class::Experimental,
        syntax: Syntax::Present,
        effect: "Live serving slots",
        evidence: "#2370",
        ..Entry::DEFAULT
    },
    Entry {
        id: Switch::TfDsv41PoolTokens,
        families: &["deepseek_v41"],
        class: Class::Arithmetic,
        syntax: Syntax::Present,
        effect: "Paged pool token capacity",
        evidence: "#2370",
        ..Entry::DEFAULT
    },
    Entry {
        id: Switch::TfDsv41KvSplit,
        families: &["deepseek_v41"],
        class: Class::Arithmetic,
        syntax: Syntax::Present,
        effect: "Split ownership of pool rows",
        evidence: "#2370",
        ..Entry::DEFAULT
    },
    Entry {
        id: Switch::TfDsv41KvSplitUnionMib,
        families: &["deepseek_v41"],
        class: Class::Arithmetic,
        syntax: Syntax::Present,
        effect: "Split pool union capacity",
        evidence: "#2370",
        ..Entry::DEFAULT
    },
    Entry {
        id: Switch::TfDsv41NeedsPool,
        families: &["deepseek_v41"],
        class: Class::Debug,
        syntax: Syntax::Present,
        effect: "Force pool geometry in the AOT asset planner only",
        evidence: "#2370",
        ..Entry::DEFAULT
    },
    Entry {
        id: Switch::TfDsv41MhcDefer,
        families: &["deepseek_v41"],
        class: Class::Experimental,
        syntax: Syntax::Present,
        effect: "Deferred mHC coefficient launches",
        evidence: "#2370",
        ..Entry::DEFAULT
    },
    Entry {
        id: Switch::TfDsv41Drafts,
        families: &["deepseek_v41"],
        class: Class::Experimental,
        syntax: Syntax::Present,
        effect: "DSpark drafting policy",
        evidence: "#2370",
        ..Entry::DEFAULT
    },
    Entry {
        id: Switch::TfDsv41Sampling,
        families: &["deepseek_v41"],
        class: Class::Experimental,
        syntax: Syntax::Present,
        effect: "Device sampler",
        evidence: "#2370",
        ..Entry::DEFAULT
    },
    Entry {
        id: Switch::TfDsv41Images,
        families: &["deepseek_v41"],
        class: Class::Experimental,
        syntax: Syntax::Present,
        effect: "Native image segments in the AOT plan",
        evidence: "#2370",
        ..Entry::DEFAULT
    },
    Entry {
        id: Switch::TfDsv41BiasVl,
        families: &["deepseek_v41"],
        class: Class::Experimental,
        syntax: Syntax::Present,
        effect: "Vision-bias calls in the AOT plan",
        evidence: "#2370",
        ..Entry::DEFAULT
    },
    Entry {
        id: Switch::TfDsv41EngramDir,
        families: &["deepseek_v41"],
        class: Class::Experimental,
        syntax: Syntax::Present,
        redact: true,
        effect: "Real Engram rows instead of synthetic rows",
        evidence: "#2370",
        ..Entry::DEFAULT
    },
    Entry {
        id: Switch::TfDsv41SchemaPrompt,
        families: &["deepseek_v41"],
        class: Class::Experimental,
        syntax: Syntax::Present,
        effect: "Response schema in the encoded prompt",
        evidence: "#2370",
        ..Entry::DEFAULT
    },
    Entry {
        id: Switch::TfDsv41RowsCap,
        families: &["deepseek_v41"],
        class: Class::Arithmetic,
        syntax: Syntax::Present,
        effect: "Rows in each forward bucket",
        evidence: "#2370",
        ..Entry::DEFAULT
    },
    Entry {
        id: Switch::TfDsv41ToolGrammar,
        families: &["deepseek_v41"],
        class: Class::Experimental,
        syntax: Syntax::Present,
        effect: "Legacy alias of the server-wide auto-tool grammar policy",
        evidence: "#2370",
        ..Entry::DEFAULT
    },
    Entry {
        id: Switch::TfDsv41CopyDrafter,
        families: &["deepseek_v41"],
        class: Class::Experimental,
        syntax: Syntax::Present,
        effect: "Adaptive suffix copy drafting in the lookup planner",
        evidence: "#2638",
        ..Entry::DEFAULT
    },
];

#[cfg(test)]
mod tests {
    use super::*;

    const BACKENDS: [&str; 4] = ["cuda", "metal", "hip", "xpu"];

    /// The registry's invariants, upstream's comptime checks
    /// (profile.zig:238-257): every switch has a row, the stable foundation
    /// supplies no default, and one switch's rows have disjoint scopes.
    #[test]
    fn every_switch_has_one_reviewed_row_and_disjoint_scopes() {
        for id in Switch::ALL {
            assert!(
                ENTRIES.iter().any(|e| e.id == id),
                "{} has no row",
                id.name()
            );
        }
        for (i, e) in ENTRIES.iter().enumerate() {
            assert_eq!(e.stable, None, "{} supplies a default", e.name());
            for previous in &ENTRIES[..i] {
                if previous.id != e.id {
                    continue;
                }
                for family in e.families {
                    for backend in BACKENDS {
                        assert!(
                            !(e.applies(family, backend) && previous.applies(family, backend)),
                            "{} has overlapping rows for {family} on {backend}",
                            e.name()
                        );
                    }
                }
            }
        }
    }

    /// A non-grouped row registers by its exact name, a grouped row by its
    /// members (profile_test.zig:19-35's registration).
    #[test]
    fn the_registry_registers_names_and_group_members() {
        for id in Switch::ALL {
            if entry(id).members.is_some() {
                assert_eq!(value(Profile::Stable, id), None, "{}", id.name());
                continue;
            }
            assert_eq!(registered(id.name()), Some(id), "{}", id.name());
        }
        assert_eq!(
            registered("TF_SLIDE_POCKET_KEY"),
            Some(Switch::SlideLearnMode)
        );
        assert_eq!(registered("not a switch"), None);
        // the grouped row's synthetic id is not a real name
        assert_eq!(registered("slide_learn_mode"), None);
    }

    /// The report semantics by syntax (profile_test.zig:74).
    #[test]
    fn reporting_follows_each_syntax() {
        let row = |syntax: Syntax| Entry {
            syntax,
            ..Entry::DEFAULT
        };
        // one: only exact 1 differs
        let one = row(Syntax::One);
        assert!(one.differs("1"));
        assert!(!one.differs("0"));
        assert!(!one.differs("2"));
        // count: a non-zero count differs, malformed text too
        let count = row(Syntax::Count);
        assert!(!count.differs("0"));
        assert!(count.differs("2"));
        assert!(count.differs("x"));
        // auto: only auto is the default
        let auto = row(Syntax::Auto);
        assert!(!auto.differs("auto"));
        assert!(auto.differs("1"));
        // present: any presence differs
        assert!(row(Syntax::Present).differs("anything"));
        // not_zero: only exact 0 is the default
        let nz = row(Syntax::NotZero);
        assert!(!nz.differs("0"));
        assert!(nz.differs("1"));
        // exact report values override the syntax
        let reported = Entry {
            report_values: Some(&["0", "1"]),
            ..Entry::DEFAULT
        };
        assert!(reported.differs("0"));
        assert!(reported.differs("1"));
        assert!(!reported.differs("2"));
    }

    /// A present environment value wins over the profile's default, byte for
    /// byte, even when empty (profile.zig:266).
    #[test]
    fn a_present_environment_value_wins_byte_for_byte() {
        let id = Switch::TfQwenRequestStarts;
        assert_eq!(resolve(Profile::Stable, id, Some("1")).as_deref(), Some("1"));
        assert_eq!(resolve(Profile::Stable, id, Some("")).as_deref(), Some(""));
        // no row supplies a stable default yet
        assert_eq!(resolve(Profile::Stable, id, None), None);
        // a blank value reads as unset for a parsing reader
        assert!(blank(" \t\r\n"));
        assert!(!blank("0"));
    }

    /// The served value follows `on_with`: unset counts as on while that
    /// switch is on (profile.zig:148).
    #[test]
    fn served_follows_the_on_with_switch() {
        let row = Entry {
            on_with: Some(Switch::TfKvShare),
            syntax: Syntax::NotZero,
            ..Entry::DEFAULT
        };
        assert_eq!(row.served(None, None), None);
        assert_eq!(row.served(None, Some("0")), None);
        assert_eq!(row.served(None, Some("1")), Some("1"));
        // its own value wins over the companion's
        assert_eq!(row.served(Some("5"), Some("1")), Some("5"));
    }

    static ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    fn env_string(name: &str) -> Option<String> {
        std::env::var(name).ok()
    }

    /// Save one variable and return a guard that restores it on drop.
    struct EnvGuard {
        name: &'static str,
        old: Option<String>,
    }

    impl EnvGuard {
        fn new(name: &'static str) -> EnvGuard {
            EnvGuard {
                name,
                old: env_string(name),
            }
        }
    }

    impl Drop for EnvGuard {
        fn drop(&mut self) {
            // SAFETY: every profile environment test holds ENV_LOCK, and this
            // restores the exact pre-test value before releasing it.
            unsafe {
                match &self.old {
                    Some(value) => std::env::set_var(self.name, value),
                    None => std::env::remove_var(self.name),
                }
            }
        }
    }

    fn set_env(name: &str, value: &str) {
        // SAFETY: callers hold ENV_LOCK for the duration of the mutation.
        unsafe { std::env::set_var(name, value) };
    }

    fn remove_env(name: &str) {
        // SAFETY: callers hold ENV_LOCK for the duration of the mutation.
        unsafe { std::env::remove_var(name) };
    }

    /// Mirrors profile_test.zig:8 "stable profile: live lookup is exactly the
    /// legacy libc lookup for every registered switch". Labelled adaptation:
    /// Rust owns environment strings, so byte equality replaces raw pointer
    /// equality.
    #[test]
    fn stable_profile_live_lookup_is_exactly_the_legacy_libc_lookup_for_every_registered_switch() {
        let _guard = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        for e in ENTRIES.iter() {
            if e.members.is_some() {
                continue;
            }
            let old = env_string(e.name());
            let current = get(e.id);
            match old {
                Some(raw) => {
                    assert!(current.is_some());
                    assert_eq!(raw, current.unwrap());
                }
                None => assert!(current.is_none()),
            }
        }
    }

    /// Mirrors profile_test.zig:23 "stable profile: registry scopes metadata
    /// and never supplies a default".
    #[test]
    fn stable_profile_registry_scopes_metadata_and_never_supplies_a_default() {
        for e in ENTRIES.iter() {
            assert_eq!(e.id, entry(e.id).id);
            assert!(!e.name().is_empty());
            assert!(!e.families.is_empty());
            assert!(!e.effect.is_empty());
            assert!(!e.evidence.is_empty());
            assert_eq!(e.stable, None);
            assert_eq!(resolve(Profile::Stable, e.id, None), None);
            if let Some(scopes) = e.scopes {
                for scope in scopes {
                    assert!(e.applies(scope.families[0], scope.backend));
                }
            } else {
                assert!(e.applies(e.families[0], e.backend));
            }
            assert!(!e.applies(e.families[0], "unknown-backend"));
            assert!(!e.applies("unknown-model", "cuda"));
        }
        assert_eq!(entry(Switch::TfQwenKvPagesAll).class, Class::Debug);
        assert_eq!(entry(Switch::TfFlashnextKvPages).class, Class::Experimental);
    }

    /// Mirrors profile_test.zig:39 "stable profile: shared paging variable
    /// has disjoint GLM and Nemotron reporting policies".
    #[test]
    fn stable_profile_shared_paging_variable_has_disjoint_glm_and_nemotron_reporting_policies() {
        let mut glm = 0usize;
        let mut nemotron = 0usize;
        let mut omni = 0usize;
        for e in ENTRIES.iter() {
            if e.id != Switch::TfKvPages {
                continue;
            }
            if e.applies("glm5_next", "cuda") {
                glm += 1;
                assert_eq!(e.syntax, Syntax::Auto);
                assert!(e.differs("on"));
                assert!(e.differs("off"));
                assert!(!e.differs("auto"));
            }
            if e.applies("nemotron_h", "cuda") {
                nemotron += 1;
                let values = e.report_values.expect("Nemotron report values");
                assert_eq!(values.len(), 2);
                assert_eq!(values[0], "0");
                assert_eq!(values[1], "all");
                for raw in ["0", "all"] {
                    assert!(e.differs(raw));
                }
                for raw in [
                    "", "on", "off", "1", "auto", "00", "+0", "ALL", "false",
                    " all ", "0\n",
                ] {
                    assert!(!e.differs(raw), "{raw:?}");
                }
            }
            if e.applies("nemotron_h_omni", "cuda") {
                omni += 1;
            }
            assert_eq!(e.class, Class::Identical);
            assert_eq!(e.stable, None);
        }
        assert_eq!(glm, 1);
        assert_eq!(nemotron, 1);
        assert_eq!(omni, 1);
    }

    /// Mirrors profile_test.zig:68 "stable profile: explicit off, empty,
    /// malformed and ordinary values are returned without coercion".
    #[test]
    fn stable_profile_explicit_off_empty_malformed_and_ordinary_values_are_returned_without_coercion() {
        for e in ENTRIES.iter() {
            for raw in [
                "", "0", "1", "0000", "+0", "256", "-1", "false", "nan", " 1 ",
                "bad\nvalue",
            ] {
                let got = resolve(Profile::Stable, e.id, Some(raw)).expect("a present value");
                assert_eq!(got, raw);
                assert!(matches!(got, Cow::Borrowed(_)));
                assert_eq!(got.as_ptr(), raw.as_ptr());
            }
        }
    }

    /// Mirrors profile_test.zig:76 "stable profile: reporting follows the
    /// original count and exact-one flag semantics".
    #[test]
    fn stable_profile_reporting_follows_the_original_count_and_exact_one_flag_semantics() {
        let count = entry(Switch::TfQwenKvShare);
        for v in ["0", "00", "+0"] {
            assert!(!count.differs(v));
        }
        for v in ["1", "256", "", "-1", "not-a-count"] {
            assert!(count.differs(v));
        }
        let flag = entry(Switch::TfQwenKvPagesAll);
        assert!(flag.differs("1"));
        for v in ["0", "", "01", "true", " 1 "] {
            assert!(!flag.differs(v));
        }
    }

    /// Mirrors profile_test.zig:86 "stable profile: GLM paging registers
    /// automatic policy without supplying or coercing its value".
    #[test]
    fn stable_profile_glm_paging_registers_automatic_policy_without_supplying_or_coercing_its_value() {
        let e = entry(Switch::TfKvPages);
        assert_eq!(e.syntax, Syntax::Auto);
        assert_eq!(e.class, Class::Identical);
        assert!(e.applies("glm5_next", "cuda"));
        assert!(!e.applies("qwen3_5", "cuda"));
        assert!(!e.applies("glm5_next", "metal"));
        assert!(!e.differs("auto"));
        for raw in ["off", "0", "on", "1", "all", "", "AUTO", "false", " 0 "] {
            assert!(e.differs(raw));
        }
    }

    /// Mirrors profile_test.zig:99 "stable profile: the GLM host KV tier
    /// registers as an exact-one switch a family, off unless set".
    #[test]
    fn stable_profile_the_glm_host_kv_tier_registers_as_an_exact_one_switch_a_family_off_unless_set() {
        for id in [Switch::TfGlmKvHost, Switch::TfGlmKvHostShared] {
            let e = entry(id);
            assert_eq!(e.class, Class::Identical);
            assert_eq!(e.syntax, Syntax::One);
            assert!(e.applies("glm5_next", "cuda"));
            assert!(!e.applies("qwen3_5", "cuda"));
            assert!(!e.applies("glm5_next", "mlx"));
            assert_eq!(e.evidence, "#1795");
            assert_eq!(resolve(Profile::Stable, id, None), None);
            assert!(e.differs("1"));
            for raw in ["0", "", "01", "true", " 1 "] {
                assert!(!e.differs(raw));
            }
        }
    }

    /// Mirrors profile_test.zig:112 "stable profile: GLM's raw prompt tail
    /// registers as an exact-one switch, off unless set".
    #[test]
    fn stable_profile_glms_raw_prompt_tail_registers_as_an_exact_one_switch_off_unless_set() {
        let e = entry(Switch::TfGlmPromptTail);
        assert_eq!(e.class, Class::Identical);
        assert_eq!(e.syntax, Syntax::One);
        assert!(e.applies("glm5_next", "cuda") && !e.applies("qwen3_5", "cuda"));
        assert_eq!(e.evidence, "#2226");
        assert_eq!(resolve(Profile::Stable, Switch::TfGlmPromptTail, None), None);
        assert!(e.differs("1"));
        for raw in ["0", "", "false", " 1 "] {
            assert!(!e.differs(raw));
        }
        assert_eq!(
            registered("TF_GLM_PROMPT_TAIL"),
            Some(Switch::TfGlmPromptTail)
        );
    }

    /// Mirrors profile_test.zig:124 "stable profile: the keep-others rule
    /// registers as an identical exact-one CUDA switch, off unless set".
    #[test]
    fn stable_profile_the_keep_others_rule_registers_as_an_identical_exact_one_cuda_switch_off_unless_set() {
        let e = entry(Switch::TensorfoldPromptCacheKeepOthers);
        assert_eq!(e.class, Class::Identical);
        assert_eq!(e.syntax, Syntax::One);
        assert!(
            e.applies("glm5_next", "cuda")
                && e.applies("nemotron_h", "cuda")
                && !e.applies("glm5_next", "metal")
        );
        assert!(!e.applies("deepseek_v41", "cuda"));
        assert_eq!(
            resolve(
                Profile::Stable,
                Switch::TensorfoldPromptCacheKeepOthers,
                None
            ),
            None
        );
        assert!(e.differs("1"));
        for raw in ["0", "", "true", " 1 "] {
            assert!(!e.differs(raw));
        }
        assert_eq!(
            registered("TENSORFOLD_PROMPT_CACHE_KEEP_OTHERS"),
            Some(Switch::TensorfoldPromptCacheKeepOthers)
        );
    }

    /// Mirrors profile_test.zig:138 "stable profile: a runtime name lookup
    /// covers the registry and leaves every other name to libc".
    #[test]
    fn stable_profile_a_runtime_name_lookup_covers_the_registry_and_leaves_every_other_name_to_libc() {
        let _guard = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        assert_eq!(registered("TF_GLM_KV_HOST"), Some(Switch::TfGlmKvHost));
        assert_eq!(registered("TF_QWEN_KV_PAGES"), Some(Switch::TfQwenKvPages));
        for name in [
            "TF_GLM_KV_HOST_GIB",
            "TF_UNREGISTERED_FIXTURE",
            "",
            "tf_glm_kv_host",
        ] {
            assert_eq!(registered(name), None);
        }
        assert_eq!(lookup("TF_PROFILE_FIXTURE_UNSET"), None);
        for e in ENTRIES.iter() {
            if e.members.is_none() {
                assert_eq!(get(e.id), lookup(e.name()), "{}", e.name());
            }
        }
    }

    /// Mirrors profile_test.zig:153 "stable profile: Dory paging is on unless
    /// the value is exactly zero".
    #[test]
    fn stable_profile_dory_paging_is_on_unless_the_value_is_exactly_zero() {
        let e = entry(Switch::TensorfoldDoryKvPages);
        assert_eq!(e.syntax, Syntax::NotZero);
        assert_eq!(e.class, Class::Arithmetic);
        assert!(e.applies("dory", "cuda"));
        assert!(!e.applies("dory", "metal"));
        assert_eq!(
            resolve(Profile::Stable, Switch::TensorfoldDoryKvPages, None),
            None
        );
        for raw in ["1", "", "on", "00"] {
            assert!(e.differs(raw));
        }
        assert!(!e.differs("0"));
    }

    /// Mirrors profile_test.zig:166 "stable profile: Gemma 4, Spark2.5,
    /// LFM2.5 and LFM3 paging is off only for exactly zero".
    #[test]
    fn stable_profile_gemma_4_spark25_lfm25_and_lfm3_paging_is_off_only_for_exactly_zero() {
        for id in [
            Switch::TensorfoldGemma4KvPages,
            Switch::TensorfoldSpark25KvPages,
            Switch::TensorfoldLfm2KvPages,
            Switch::TensorfoldLfm3KvPages,
        ] {
            let e = entry(id);
            let values = e.report_values.expect("report values");
            assert_eq!(values.len(), 1);
            assert_eq!(values[0], "0");
            assert_eq!(e.class, Class::Identical);
            assert_eq!(resolve(Profile::Stable, id, None), None);
            assert!(e.differs("0"));
            for raw in ["1", "", "00", "false", " 0 "] {
                assert!(!e.differs(raw));
            }
        }
        assert!(entry(Switch::TensorfoldGemma4KvPages).applies("gemma4_unified", "cuda"));
        assert!(entry(Switch::TensorfoldSpark25KvPages).applies("spark2_5", "cuda"));
        assert!(entry(Switch::TensorfoldLfm2KvPages).applies("lfm2_moe", "cuda"));
        assert!(!entry(Switch::TensorfoldLfm2KvPages).applies("lfm2_moe", "metal"));
        assert!(entry(Switch::TensorfoldLfm3KvPages).applies("lfm3", "cuda"));
        assert!(!entry(Switch::TensorfoldLfm3KvPages).applies("lfm3", "metal"));
    }

    /// Mirrors profile_test.zig:181 "stable profile: Nemotron's paging on
    /// Metal has its own scope".
    #[test]
    fn stable_profile_nemotrons_paging_on_metal_has_its_own_scope() {
        let e = entry(Switch::TfNemotronMetalKvPages);
        assert_eq!(e.syntax, Syntax::One);
        assert_eq!(e.backend, "metal");
        assert!(e.applies("nemotron_h", "metal"));
        assert!(!e.applies("nemotron_h", "cuda"));
        assert!(!e.applies("qwen3_5", "metal"));
        assert!(e.differs("1"));
        for raw in ["0", "", "01", "true", " 1 "] {
            assert!(!e.differs(raw));
        }
    }

    /// Mirrors profile_test.zig:194 "stable profile: every DeepSeek audit
    /// group has independent scoped metadata".
    #[test]
    fn stable_profile_every_deepseek_audit_group_has_independent_scoped_metadata() {
        struct Row {
            id: Switch,
            class: Class,
            evidence: &'static str,
        }
        let rows = [
            Row { id: Switch::TfDsv41ExpertTopp, class: Class::Experimental, evidence: "#2370" },
            Row { id: Switch::TfDsv41Nucleus, class: Class::Arithmetic, evidence: "#2370" },
            Row { id: Switch::TfDsv41Context, class: Class::Arithmetic, evidence: "#2370" },
            Row { id: Switch::TfDsv41Layers, class: Class::Debug, evidence: "#2370" },
            Row { id: Switch::TfDsv41OwnPrefill, class: Class::Experimental, evidence: "#2370" },
            Row { id: Switch::TfDsv41PrefillPieces, class: Class::Experimental, evidence: "#2370" },
            Row { id: Switch::TfDsv41Slots, class: Class::Experimental, evidence: "#2370" },
            Row { id: Switch::TfDsv41PoolTokens, class: Class::Arithmetic, evidence: "#2370" },
            Row { id: Switch::TfDsv41KvSplit, class: Class::Arithmetic, evidence: "#2370" },
            Row { id: Switch::TfDsv41KvSplitUnionMib, class: Class::Arithmetic, evidence: "#2370" },
            Row { id: Switch::TfDsv41NeedsPool, class: Class::Debug, evidence: "#2370" },
            Row { id: Switch::TfDsv41MhcDefer, class: Class::Experimental, evidence: "#2370" },
            Row { id: Switch::TfDsv41Drafts, class: Class::Experimental, evidence: "#2370" },
            Row { id: Switch::TfDsv41Sampling, class: Class::Experimental, evidence: "#2370" },
            Row { id: Switch::TfDsv41Images, class: Class::Experimental, evidence: "#2370" },
            Row { id: Switch::TfDsv41BiasVl, class: Class::Experimental, evidence: "#2370" },
            Row { id: Switch::TfDsv41EngramDir, class: Class::Experimental, evidence: "#2370" },
            Row { id: Switch::TfDsv41SchemaPrompt, class: Class::Experimental, evidence: "#2370" },
            Row { id: Switch::TfDsv41RowsCap, class: Class::Arithmetic, evidence: "#2370" },
            Row { id: Switch::TfDsv41ToolGrammar, class: Class::Experimental, evidence: "#2370" },
            Row { id: Switch::TfDsv41CopyDrafter, class: Class::Experimental, evidence: "#2638" },
        ];
        let count = ENTRIES
            .iter()
            .filter(|e| e.applies("deepseek_v41", "cuda"))
            .count();
        assert_eq!(rows.len(), count);
        for row in rows {
            let e = entry(row.id);
            assert_eq!(row.class, e.class);
            assert_eq!(Syntax::Present, e.syntax);
            assert_eq!(row.evidence, e.evidence);
            assert_eq!(1, e.families.len());
            assert!(e.applies("deepseek_v41", "cuda"));
            assert!(!e.applies("glm5_next", "cuda") && !e.applies("deepseek_v41", "metal"));
            assert_eq!(resolve(Profile::Stable, row.id, None), None);
            assert_eq!(registered(e.name()), Some(row.id));
            assert_eq!(row.id == Switch::TfDsv41EngramDir, e.redact);
            for raw in ["0", "1", "", " 1 "] {
                assert!(e.differs(raw));
                let got = resolve(Profile::Stable, row.id, Some(raw)).unwrap();
                assert_eq!(raw, got);
                assert_eq!(raw.as_ptr(), got.as_ptr());
            }
        }
    }

    /// Mirrors profile_test.zig:242 "stable profile: GLM's direct switches
    /// register their off and on directions without supplying a value".
    #[test]
    fn stable_profile_glms_direct_switches_register_their_off_and_on_directions_without_supplying_a_value() {
        for id in [
            Switch::TfGlmHostCache,
            Switch::TfGlmVisionHost,
            Switch::TfGlmPairExperts,
        ] {
            let e = entry(id);
            assert_eq!(e.syntax, Syntax::One);
            assert!(e.differs("1"));
            for raw in ["0", "", "01", "true", " 1 "] {
                assert!(!e.differs(raw));
            }
        }
        for id in [
            Switch::TfGlmPdl,
            Switch::TfGlmPromptSteps,
            Switch::TfGlmShared,
        ] {
            let e = entry(id);
            assert_eq!(1, e.report_values.expect("report values").len());
            assert!(e.differs("0"));
            for raw in ["1", "", "00", "false", " 0 "] {
                assert!(!e.differs(raw));
            }
        }
        for id in [
            Switch::TfGlmHostCache,
            Switch::TfGlmVisionHost,
            Switch::TfGlmPdl,
            Switch::TfGlmPromptSteps,
            Switch::TfGlmShared,
        ] {
            let e = entry(id);
            assert!(
                e.applies("glm5_next", "cuda")
                    && !e.applies("glm5_next", "metal")
                    && !e.applies("qwen3_5", "cuda")
            );
            assert_eq!(e.class, Class::Identical);
            assert_eq!(e.evidence, "#2370");
            assert_eq!(resolve(Profile::Stable, id, None), None);
            assert_eq!(registered(e.name()), Some(id));
        }
        {
            let id = Switch::TfGlmPairExperts;
            let e = entry(id);
            assert!(
                e.applies("glm5_next", "cuda")
                    && !e.applies("glm5_next", "metal")
                    && !e.applies("qwen3_5", "cuda")
            );
            assert_eq!(e.class, Class::Identical);
            assert_eq!(resolve(Profile::Stable, id, None), None);
            assert_eq!(registered(e.name()), Some(id));
        }
        for name in ["TF_GLM_PROF", "TF_GLM_LINK_WAIT"] {
            assert_eq!(registered(name), None);
        }
    }

    /// Mirrors profile_more_test.zig:6 "stable profile: missing family rows
    /// have the requested classes and exact scopes".
    #[test]
    fn stable_profile_missing_family_rows_have_the_requested_classes_and_exact_scopes() {
        let cases = [
            (Switch::TensorfoldKolibriKvPages, "kolibri1", "cuda", Class::Arithmetic),
            (Switch::TensorfoldDoryKvPages, "dory", "cuda", Class::Arithmetic),
            (Switch::GemmaDraftBf16, "gemma4", "metal", Class::Debug),
            (Switch::TfAneColumns, "qwen3_5", "metal", Class::Experimental),
            (Switch::TfAneColumns, "qwen4_exp", "metal", Class::Experimental),
            (Switch::TfPromptRows, "qwen3_5_moe", "metal", Class::Arithmetic),
        ];
        for (id, family, backend, class) in cases {
            let row = entry(id);
            assert_eq!(class, row.class);
            assert!(row.applies(family, backend));
            let other = if backend == "cuda" { "metal" } else { "cuda" };
            assert!(!row.applies(family, other));
            assert_eq!(row.stable, None);
            assert_eq!(resolve(Profile::Stable, id, None), None);
        }
        let kolibri = entry(Switch::TensorfoldKolibriKvPages);
        assert!(kolibri.differs("0"));
        for raw in ["", "1", "00", "on", "typo"] {
            assert!(!kolibri.differs(raw));
        }
        let dory = entry(Switch::TensorfoldDoryKvPages);
        assert!(!dory.differs("0"));
        for raw in ["", "1", "00", "on", "typo"] {
            assert!(dory.differs(raw));
        }
        let gemma = entry(Switch::GemmaDraftBf16);
        for raw in [
            "all",
            "fc",
            "self_attn.q_proj",
            "self_attn.k_proj",
            "self_attn.o_proj",
            "mlp.gate_proj",
            "mlp.down_proj",
        ] {
            assert!(gemma.differs(raw));
        }
        for raw in ["1", "0", "", "self_attn.v_proj", "mlp.up_proj"] {
            assert!(!gemma.differs(raw));
        }
        assert!(!entry(Switch::TfAneColumns).differs("0"));
        assert!(entry(Switch::TfAneColumns).differs("3072"));
        assert!(entry(Switch::TfPromptRows).differs("128"));
    }

    /// Mirrors profile_more_test.zig:38 "stable profile: one slide row has
    /// four real names and no synthetic environment lookup".
    #[test]
    fn stable_profile_one_slide_row_has_four_real_names_and_no_synthetic_environment_lookup() {
        let _guard = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let row = entry(Switch::SlideLearnMode);
        assert_eq!(row.class, Class::Experimental);
        let members = row.members.expect("slide members");
        assert_eq!(4, members.len());
        let count = ENTRIES
            .iter()
            .filter(|r| r.id == Switch::SlideLearnMode)
            .count();
        assert_eq!(1, count);
        assert_eq!(registered("slide_learn_mode"), None);
        assert_eq!(value(Profile::Stable, Switch::SlideLearnMode), None);
        for (i, member) in members.iter().enumerate() {
            assert_eq!(
                registered(member.name),
                Some(Switch::SlideLearnMode)
            );
            let actual = env_string(member.name);
            let got = lookup(member.name);
            assert_eq!(actual, got);
            assert!(member.applies("nemotron_h"));
            assert_eq!(i == 0, member.applies("qwen3_5"));
            if i == 0 {
                assert!(!member.differs("auto"));
                for raw in ["reply", "subject", "both"] {
                    assert!(member.differs(raw));
                }
            } else {
                for raw in ["", "0", "1", "anything"] {
                    assert!(member.differs(raw));
                }
            }
        }
        assert!(row.applies("nemotron_h", "metal"));
        assert!(row.applies("nemotron_h_omni", "cuda"));
        assert!(row.applies("qwen3_5", "cuda"));
        assert!(!row.applies("qwen3_5", "metal"));
        assert!(!row.applies("qwen3_5_moe", "cuda"));
        assert!(!entry(Switch::TfAneColumns).applies("qwen3_5_moe", "metal"));
        assert!(!row.applies("qwen4_exp", "cuda"));
    }

    /// Mirrors profile_more_test.zig:73 "stable profile: grouped lookups keep
    /// four simultaneous raw values separate".
    #[test]
    fn stable_profile_grouped_lookups_keep_four_simultaneous_raw_values_separate() {
        let _guard = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let members = entry(Switch::SlideLearnMode).members.expect("slide members");
        let values = ["subject", "0", "", "routed-fixture"];
        let guards: Vec<EnvGuard> = members
            .iter()
            .map(|member| EnvGuard::new(member.name))
            .collect();
        for (member, value) in members.iter().zip(values) {
            set_env(member.name, value);
        }
        for (member, value) in members.iter().zip(values) {
            let raw = env_string(member.name).expect("set variable");
            let got = lookup(member.name).expect("registered lookup");
            assert_eq!(value, got);
            assert_eq!(raw, got);
        }
        assert_eq!(value(Profile::Stable, Switch::SlideLearnMode), None);
        drop(guards);
    }

    /// Mirrors profile_more_test.zig:95 "stable profile: given reads empty or
    /// whitespace-only text as unset and hands every other value on byte for
    /// byte". Labelled adaptation: owned `String` compares bytes (pointer
    /// identity is checked in the borrowing `resolve` test).
    #[test]
    fn stable_profile_given_reads_empty_or_whitespace_only_text_as_unset_and_hands_every_other_value_on_byte_for_byte() {
        let _guard = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let name = "TF_KV_SHARE";
        let guard = EnvGuard::new(name);
        remove_env(name);
        assert_eq!(given(Switch::TfKvShare), None);
        for v in ["", " ", "\t", "\r\n", " \t\r\n"] {
            set_env(name, v);
            assert_eq!(get(Switch::TfKvShare).as_deref(), Some(v));
            assert_eq!(given(Switch::TfKvShare), None);
        }
        for v in ["0", "16", " 16", "x"] {
            set_env(name, v);
            let raw = env_string(name).expect("set variable");
            let got = given(Switch::TfKvShare).expect("a value");
            assert_eq!(v, got);
            assert_eq!(raw, got);
        }
        drop(guard);
    }
}
