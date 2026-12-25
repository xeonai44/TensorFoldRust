//! A TP rank's settings fingerprint, all-gathered before weights load: a
//! mismatch stops every rank.
//!
//! Port of `zig/src/families/glm/cuda_ranks.zig` (the hosting settings
//! reader, fingerprint, agreement check, hashing and media limits; the NCCL
//! gather and the live start probes wait for the CUDA transport tranche).

use std::path::Path;

use tensorfold_core::checkpoint_identity;
use tensorfold_core::environment_read;
use tensorfold_core::heat::{self, Bands};
use tensorfold_core::runtime_sha256::{Backend, Hash};

use crate::cuda_l2pf;

/// The most ranks a world holds: rank 0's greedy pick gathers every rank's
/// top-1 into one host array of this size (cuda_ranks.zig:223 max_world).
pub const MAX_WORLD: usize = 16;

/// Why a settings row refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BadSetting;

impl std::fmt::Display for BadSetting {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("BadSetting")
    }
}

impl std::error::Error for BadSetting {}

/// The forward's knobs a rank reads from its environment (the Python
/// family's names and defaults) (cuda_ranks.zig:10 Settings).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settings {
    pub shared_expert: bool,
    pub gather_post: bool,
    pub kv8: bool,
    pub pages: bool,
    pub prompt_fixed_k: bool,
    pub tiled: bool,
    pub split: bool,
    pub ring: bool,
    pub kda_wide: bool,
    pub kda_pad: bool,
    pub pieces: u32,
    pub solo: bool,
    pub keep_seqs: bool,
    pub pair: bool,
    pub pair_experts: bool,
    pub index_split: u32,
    pub heat: Option<Bands>,
    pub layers: u32,
    pub dense_bits: u8,
    pub head_bits: u8,
    pub roce_multi: bool,
    pub roce_wide: bool,
    pub kv_host: u8,
    pub kv_host_gib: f64,
    pub l2pf: cuda_l2pf::Options,
    pub kv_live_half: bool,
    pub graphs: bool,
    pub draft_split: bool,
}

impl Default for Settings {
    fn default() -> Settings {
        Settings {
            shared_expert: true,
            gather_post: true,
            kv8: false,
            pages: false,
            prompt_fixed_k: false,
            tiled: true,
            split: true,
            ring: false,
            kda_wide: true,
            kda_pad: false,
            pieces: 3,
            solo: false,
            keep_seqs: false,
            pair: true,
            pair_experts: false,
            index_split: 2048,
            heat: None,
            layers: 0,
            dense_bits: 16,
            head_bits: 16,
            roce_multi: false,
            roce_wide: false,
            kv_host: 0,
            kv_host_gib: 0.0,
            l2pf: cuda_l2pf::Options::default(),
            kv_live_half: false,
            graphs: false,
            draft_split: false,
        }
    }
}

fn set_problem(problem: &mut String, text: &str) -> BadSetting {
    problem.clear();
    problem.push_str(text);
    BadSetting
}

impl Settings {
    /// Whether three ranks or more split the DFlash2 drafter's MLP
    /// (dflash.mlpSplit's `wide`); two ranks always do (cuda_ranks.zig:41 draftWide).
    pub fn draft_wide(&self) -> bool {
        self.roce_wide || self.draft_split
    }

    /// The settings `get` gives, blank text as unset; `problem` names a
    /// value that is not one of the choices (cuda_ranks.zig:46 read).
    pub fn read<G: Fn(&str) -> Option<String>>(
        get: G,
        problem: &mut String,
    ) -> Result<Settings, BadSetting> {
        let wrapped = |name: &str| -> Option<String> {
            let v = get(name)?;
            if v.trim_matches([' ', '\t', '\r', '\n']).is_empty() {
                None
            } else {
                Some(v)
            }
        };
        Settings::read_set(&wrapped, problem)
    }

    /// `read` from a lookup with no blank text (cuda_ranks.zig:58 readSet).
    #[allow(clippy::field_reassign_with_default)] // the upstream reader fills one defaulted record field by field
    pub fn read_set<G: Fn(&str) -> Option<String>>(
        get: &G,
        problem: &mut String,
    ) -> Result<Settings, BadSetting> {
        let mut s = Settings::default();
        s.shared_expert =
            match crate::cuda_decode_settings::shared_expert(|n| get(n)) {
                Ok(v) => v,
                Err(e) => return Err(set_problem(problem, e.problem())),
            };
        s.gather_post = match crate::cuda_decode_settings::gather_post(|n| get(n)) {
            Ok(v) => v,
            Err(e) => return Err(set_problem(problem, e.problem())),
        };
        if let Some(v) = get("TF_GLM_PROMPT_K") {
            if v == "shape" {
                s.prompt_fixed_k = true;
            } else if v != "one" {
                return Err(set_problem(problem, "TF_GLM_PROMPT_K: one or shape"));
            }
        }
        // TF_GLM_PROMPT_TAIL: rank 0's prompt cache reads it (cuda_snaps' cacheRules); a typo is refused on every rank
        if let Some(v) = get("TF_GLM_PROMPT_TAIL")
            && v != "0"
            && v != "1"
        {
            return Err(set_problem(problem, "TF_GLM_PROMPT_TAIL: 0 or 1"));
        }
        if let Some(v) = get("TF_GLM_MM") {
            if v == "0" {
                s.tiled = false;
            } else if v != "1" {
                return Err(set_problem(problem, "TF_GLM_MM: 0 or 1"));
            }
        }
        if let Some(v) = get("TF_GLM_KDA_PAD") {
            if v == "1" {
                s.kda_pad = true;
            } else if v != "0" {
                return Err(set_problem(problem, "TF_GLM_KDA_PAD: 0 or 1"));
            }
        }
        if let Some(v) = get("TF_GLM_PREFILL_REDUCE") {
            if v == "split" {
                s.split = true;
            } else if v == "ring" {
                s.split = true;
                s.ring = true;
            } else if v == "gather" {
                s.split = false;
            } else {
                return Err(set_problem(
                    problem,
                    "TF_GLM_PREFILL_REDUCE: split, ring or gather",
                ));
            }
        }
        if let Some(v) = get("TF_GLM_KDA_DECODE_WIDE") {
            if v == "1" {
                s.kda_wide = true;
            } else if v == "0" {
                s.kda_wide = false;
            } else {
                return Err(set_problem(problem, "TF_GLM_KDA_DECODE_WIDE: 0 or 1"));
            }
        }
        if let Some(v) = get("TF_GLM_ROCE_MULTI") {
            if v == "1" {
                s.roce_multi = true;
            } else if v == "0" {
                s.roce_multi = false;
            } else {
                return Err(set_problem(problem, "TF_GLM_ROCE_MULTI: 0 or 1"));
            }
        }
        if let Some(v) = get("TF_ROCE") {
            s.roce_wide = v == "1";
        }
        if let Some(v) = get("TF_GLM_CHUNK_SOLO") {
            if v == "4096" {
                s.solo = true;
            } else if v == "2048" {
                s.solo = false;
            } else {
                return Err(set_problem(problem, "TF_GLM_CHUNK_SOLO: 2048 or 4096"));
            }
        }
        s.l2pf = match cuda_l2pf::Options::read(get, problem) {
            Ok(o) => o,
            Err(_) => return Err(BadSetting),
        };
        if let Some(v) = get("TF_GLM_PROMPT_PAIR") {
            if v == "1" {
                s.pair = true;
            } else if v == "0" {
                s.pair = false;
            } else {
                return Err(set_problem(problem, "TF_GLM_PROMPT_PAIR: 0 or 1"));
            }
        }
        if let Some(v) = get("TF_GLM_KEEP_SEQS") {
            if v == "1" {
                s.keep_seqs = true;
            } else if v == "0" {
                s.keep_seqs = false;
            } else {
                return Err(set_problem(problem, "TF_GLM_KEEP_SEQS: 0 or 1"));
            }
        }
        if let Some(v) = get("TF_GLM_PAIR_EXPERTS") {
            if v == "1" {
                s.pair_experts = true;
            } else if v == "0" {
                s.pair_experts = false;
            } else {
                return Err(set_problem(problem, "TF_GLM_PAIR_EXPERTS: 0 or 1"));
            }
        }
        if let Some(v) = get("TF_GLM_OVERLAP_PIECES") {
            let pieces = v.parse::<u32>().unwrap_or(0);
            if !(1..=8).contains(&pieces) {
                return Err(set_problem(problem, "TF_GLM_OVERLAP_PIECES: 1 to 8"));
            }
            s.pieces = pieces;
        }
        if let Some(v) = get("TF_GLM_INDEX_SPLIT") {
            let Ok(index_split) = v.parse::<u32>() else {
                return Err(set_problem(
                    problem,
                    "TF_GLM_INDEX_SPLIT: the position a prompt chunk's indexer rows split from, or 0 for never",
                ));
            };
            s.index_split = index_split;
        }
        if let Some(v) = get("TF_GLM_LAYERS") {
            let layers = v.parse::<u32>().unwrap_or(0);
            if layers == 0 {
                return Err(set_problem(
                    problem,
                    "TF_GLM_LAYERS: the first how many layers, 1 or more",
                ));
            }
            s.layers = layers;
        }
        for (name, is_dense) in [
            ("TF_GLM_DENSE_BITS", true),
            ("TF_GLM_HEAD_BITS", false),
        ] {
            let Some(v) = get(name) else { continue };
            let Ok(b) = v.parse::<u8>() else {
                return Err(set_problem(problem, &format!("{name}: 4, 6, 8 or 16")));
            };
            let chosen = match b {
                4 | 6 | 8 | 16 => b,
                0 => 16,
                _ => return Err(set_problem(problem, &format!("{name}: 4, 6, 8 or 16"))),
            };
            if is_dense {
                s.dense_bits = chosen;
            } else {
                s.head_bits = chosen;
            }
        }
        let high = get("TF_HEAT_HIGH");
        let low = get("TF_HEAT_LOW");
        s.heat = match heat::bands_from(high.as_deref(), low.as_deref()) {
            Ok(b) => b,
            Err(_) => {
                return Err(set_problem(
                    problem,
                    "TF_HEAT_HIGH and TF_HEAT_LOW: both or neither, in degrees, with low at or under high",
                ));
            }
        };
        if s.prompt_fixed_k && !s.tiled {
            return Err(set_problem(
                problem,
                "TF_GLM_PROMPT_K=shape requires TF_GLM_MM=1",
            ));
        }
        let graphs_raw = get("TF_GLM_GRAPHS");
        s.graphs = match environment_read::value::<bool>(
            "TF_GLM_GRAPHS",
            graphs_raw.as_deref(),
            false,
        ) {
            Ok(v) => v,
            Err(_) => return Err(set_problem(problem, "TF_GLM_GRAPHS: 0 or 1")),
        };
        if let Some(v) = get("TF_GLM_KV_HOST") {
            if v == "1" {
                s.kv_host = 1;
            } else if v != "0" {
                return Err(set_problem(problem, "TF_GLM_KV_HOST: 0 or 1"));
            }
        }
        if let Some(v) = get("TF_GLM_KV_HOST_SHARED") {
            if v == "1" && s.kv_host == 1 {
                s.kv_host = 2;
            } else if v != "0" {
                let msg = if v == "1" {
                    "TF_GLM_KV_HOST_SHARED=1 requires TF_GLM_KV_HOST=1"
                } else {
                    "TF_GLM_KV_HOST_SHARED: 0 or 1"
                };
                return Err(set_problem(problem, msg));
            }
        }
        if let Some(v) = get("TF_GLM_KV_HOST_GIB") {
            s.kv_host_gib = v.parse::<f64>().unwrap_or(0.0);
            if s.kv_host_gib <= 0.0 || s.kv_host_gib.is_nan() || s.kv_host_gib.is_infinite() || s.kv_host == 0 {
                return Err(set_problem(
                    problem,
                    "TF_GLM_KV_HOST_GIB: the host pages' GiB, more than 0, with TF_GLM_KV_HOST=1",
                ));
            }
        }
        if let Some(v) = get("TF_GLM_DRAFT_SPLIT") {
            if v == "1" {
                s.draft_split = true;
            } else if v != "0" {
                return Err(set_problem(problem, "TF_GLM_DRAFT_SPLIT: 0 or 1"));
            }
        }
        if let Some(v) = get("TF_GLM_KV_LIVE_HALF") {
            if v == "1" {
                s.kv_live_half = true;
            } else if v != "0" {
                return Err(set_problem(problem, "TF_GLM_KV_LIVE_HALF: 0 or 1"));
            }
        }
        // refused here, before the weights load: the wire's bootstrap meets at rank 0, its kernel comes from the image
        if s.roce_multi
            && (get("TF_TP_MASTER").is_none() || get("TF_TP_KERNEL_IMAGE").is_none())
        {
            return Err(set_problem(
                problem,
                "TF_GLM_ROCE_MULTI=1 requires TF_TP_MASTER and TF_TP_KERNEL_IMAGE",
            ));
        }
        if s.kda_pad && !s.tiled {
            return Err(set_problem(
                problem,
                "TF_GLM_KDA_PAD=1 requires TF_GLM_MM=1 (glm_mm is what reads the padded rows)",
            ));
        }
        Ok(s)
    }
}

/// A setting by name (null when unset): a registered switch through the
/// profile registry, the rest as before (cuda_ranks.zig:226 environment).
pub fn environment(name: &str) -> Option<String> {
    tensorfold_core::profile::lookup(name)
}

/// Whether the group brings up its own RoCE path: not where
/// TF_GLM_ROCE_MULTI=1 lends fabric/tp's wire (3+ ranks) (cuda_ranks.zig:231 ownRoce).
pub fn own_roce(s: Settings, world: usize) -> bool {
    !(s.roce_multi && world >= 3)
}

/// TF_GLM_CHUNK_SOLO with TF_GLM_ROCE_MULTI at three ranks or more (the wire
/// opens; TP=2 stays on NCCL): 8 pieces (cuda_ranks.zig:236 wirePieces).
pub fn wire_pieces<G: Fn(&str) -> Option<String>>(
    s: &mut Settings,
    world: usize,
    get: &G,
) {
    let set = get("TF_GLM_OVERLAP_PIECES")
        .is_some_and(|v| !v.trim_matches([' ', '\t', '\r', '\n']).is_empty());
    if !set && s.solo && s.roce_multi && world >= 3 {
        s.pieces = 8;
    }
}

/// The tools' form (tf-cuda-test): the world from TF_GLM_WORLD, their input
/// as it always was, not their own arguments (cuda_ranks.zig:242 toolPieces).
pub fn tool_pieces<G: Fn(&str) -> Option<String>>(s: &mut Settings, get: &G) {
    let Some(v) = get("TF_GLM_WORLD") else {
        return;
    };
    let Ok(world) = v.parse::<usize>() else {
        return;
    };
    wire_pieces(s, world, get);
}

/// What every rank must agree on, as bytes the communicator carries
/// (cuda_ranks.zig:248 Fingerprint).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Fingerprint {
    pub layout: u32,
    pub world: u32,
    pub rank: u32,
    pub kv8: u32,
    pub pages: u32,
    pub prompt_fixed_k: u32,
    pub tiled: u32,
    pub split: u32,
    pub kda_wide: u32,
    pub kda_pad: u32,
    pub kv_live_half: u32,
    pub pieces: u32,
    pub pair: u32,
    pub pair_experts: u32,
    pub layers: u32,
    pub mtp: u32,
    pub vision: u32,
    pub video_tokens: u32,
    pub max_images: u32,
    pub max_videos: u32,
    pub max_frames: u32,
    pub roce_multi: u32,
    pub roce_wide: u32,
    pub draft_split: u32,
    pub kv_host: u32,
    pub solo: u32,
    pub keep_seqs: u32,
    pub l2pf: [u32; 4],
    pub shared_expert: u32,
    pub gather_post: u32,
    pub bits: u32,
    pub capacity: u64,
    pub heat_high: f64,
    pub heat_low: f64,
    pub kv_host_gib: f64,
    pub config: [u8; 32],
    pub program: [u8; 32],
    pub checkpoint: [u8; 64],
}

/// The fingerprint fields in upstream's enum order
/// (cuda_ranks.zig:288 Field; at module scope because Rust has no
/// inherent associated types).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Field {
    Layout,
    Rank,
    World,
    KeepSeqs,
    Kv8,
    Pages,
    PromptFixedK,
    Tiled,
    Split,
    KdaWide,
    KdaPad,
    KvLiveHalf,
    Pieces,
    Pair,
    PairExperts,
    Layers,
    Mtp,
    Vision,
    VideoTokens,
    MaxImages,
    MaxVideos,
    MaxFrames,
    RoceMulti,
    RoceWide,
    DraftSplit,
    KvHost,
    Solo,
    L2pf,
    SharedExpert,
    GatherPost,
    Bits,
    Capacity,
    HeatHigh,
    HeatLow,
    KvHostGib,
    Config,
    Program,
    Checkpoint,
}

impl Fingerprint {
    #[allow(clippy::too_many_arguments)]
    pub fn of(
        world: usize,
        rank: usize,
        s: Settings,
        capacity: usize,
        mtp: bool,
        config: [u8; 32],
        program: [u8; 32],
        checkpoint_digest: [u8; 32],
    ) -> Fingerprint {
        Fingerprint {
            layout: 24,
            world: world as u32,
            rank: rank as u32,
            kv8: u32::from(s.kv8),
            pages: u32::from(s.pages),
            prompt_fixed_k: u32::from(s.prompt_fixed_k),
            tiled: u32::from(s.tiled),
            split: if !s.split {
                0
            } else if s.ring {
                2
            } else {
                1
            },
            kda_wide: u32::from(s.kda_wide),
            kda_pad: u32::from(s.kda_pad),
            kv_live_half: u32::from(s.kv_live_half),
            pieces: s.pieces,
            pair: u32::from(s.pair),
            pair_experts: u32::from(s.pair_experts),
            layers: s.layers,
            mtp: u32::from(mtp),
            vision: 0,
            video_tokens: 0,
            max_images: 0,
            max_videos: 0,
            max_frames: 0,
            roce_multi: u32::from(s.roce_multi),
            // two ranks ask by default, so a lone TF_ROCE=1 there is no difference
            roce_wide: u32::from(s.roce_wide && world >= 3),
            // two ranks split whatever it says
            draft_split: u32::from(s.draft_split && world >= 3),
            kv_host: s.kv_host as u32,
            solo: u32::from(s.solo),
            keep_seqs: u32::from(s.keep_seqs),
            l2pf: s.l2pf.words(),
            shared_expert: u32::from(s.shared_expert),
            gather_post: u32::from(s.gather_post),
            bits: (s.dense_bits as u32) << 8 | s.head_bits as u32,
            capacity: capacity as u64,
            heat_high: s.heat.map_or(0.0, |b| b.high_c),
            heat_low: s.heat.map_or(0.0, |b| b.low_c),
            kv_host_gib: s.kv_host_gib,
            config,
            program,
            checkpoint: hex_lower(&checkpoint_digest),
        }
    }
}

fn hex_lower(bytes: &[u8; 32]) -> [u8; 64] {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = [0u8; 64];
    for (i, b) in bytes.iter().enumerate() {
        out[2 * i] = HEX[(b >> 4) as usize];
        out[2 * i + 1] = HEX[(b & 0xf) as usize];
    }
    out
}

/// The first field where rank `r`'s fingerprint differs from rank 0's (or
/// holds the wrong rank), null when all agree (cuda_ranks.zig:380 mismatch).
pub fn mismatch(all: &[Fingerprint]) -> Option<Mismatch> {
    let first = all.first()?;
    for (r, f) in all.iter().enumerate() {
        if f.layout != first.layout {
            return Some(Mismatch {
                field: Field::Layout,
                rank: r,
            });
        }
        if f.rank != r as u32 {
            return Some(Mismatch {
                field: Field::Rank,
                rank: r,
            });
        }
        macro_rules! differs {
            ($field:ident, $variant:ident) => {
                if f.$field != first.$field {
                    return Some(Mismatch {
                        field: Field::$variant,
                        rank: r,
                    });
                }
            };
        }
        macro_rules! differs_bits {
            ($field:ident, $variant:ident) => {
                if f.$field.to_bits() != first.$field.to_bits() {
                    return Some(Mismatch {
                        field: Field::$variant,
                        rank: r,
                    });
                }
            };
        }
        differs!(kv8, Kv8);
        differs!(pages, Pages);
        differs!(prompt_fixed_k, PromptFixedK);
        differs!(world, World);
        differs!(tiled, Tiled);
        differs!(split, Split);
        differs!(kda_wide, KdaWide);
        differs!(kda_pad, KdaPad);
        differs!(kv_live_half, KvLiveHalf);
        differs!(pieces, Pieces);
        differs!(pair, Pair);
        differs!(pair_experts, PairExperts);
        differs!(layers, Layers);
        differs!(mtp, Mtp);
        differs!(vision, Vision);
        differs!(video_tokens, VideoTokens);
        differs!(max_images, MaxImages);
        differs!(max_videos, MaxVideos);
        differs!(max_frames, MaxFrames);
        differs!(roce_multi, RoceMulti);
        differs!(roce_wide, RoceWide);
        differs!(draft_split, DraftSplit);
        differs!(kv_host, KvHost);
        differs!(solo, Solo);
        differs!(keep_seqs, KeepSeqs);
        differs!(l2pf, L2pf);
        differs!(shared_expert, SharedExpert);
        differs!(gather_post, GatherPost);
        differs!(bits, Bits);
        differs!(capacity, Capacity);
        differs_bits!(heat_high, HeatHigh);
        differs_bits!(heat_low, HeatLow);
        differs_bits!(kv_host_gib, KvHostGib);
        differs!(config, Config);
        differs!(program, Program);
        differs!(checkpoint, Checkpoint);
    }
    None
}

/// The named disagreement (cuda_ranks.zig:377 Mismatch).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Mismatch {
    pub field: Field,
    pub rank: usize,
}

/// sha256 of a file's bytes (read whole: config.json, the executable)
/// (cuda_ranks.zig:431 hashFile).
pub fn hash_file(path: &Path) -> std::io::Result<[u8; 32]> {
    let bytes = std::fs::read(path)?;
    Ok(hash_bytes(&bytes))
}

/// sha256 of `bytes` (cuda_ranks.zig:437 hashBytes).
pub fn hash_bytes(bytes: &[u8]) -> [u8; 32] {
    let mut h = Hash::init(Backend::Software);
    h.update(bytes);
    h.final_result()
}

/// Whether TF_ROCE asks for the wide path at `world` ranks: two ranks
/// default on unless 0, three or more need 1 (cuda/roce.zig:39 asked).
pub fn roce_asked(world: usize, value: Option<&str>) -> bool {
    let Some(v) = value else {
        return world < 3;
    };
    if world < 3 {
        v != "0"
    } else {
        v == "1"
    }
}

/// The first peer rank this rank cannot reach, or none
/// (cuda/roce_layout.zig:20 firstUnreachable).
pub fn first_unreachable(
    rank: usize,
    world: usize,
    reaches: impl Fn(usize, usize) -> bool,
) -> Option<usize> {
    (0..world).find(|peer| *peer != rank && !reaches(rank, *peer))
}

/// The checkpoint digest a rank sends: its metadata and every shard byte,
/// read again only for a file that changed (cuda_ranks.zig:562 artifact).
pub fn artifact(dir: &Path) -> Result<[u8; 32], checkpoint_identity::Error> {
    checkpoint_identity::full_identity(dir)
}

/// The named field's explanation for the rank refusal (cuda_ranks.zig:510 explain).
pub fn explain(f: Field) -> &'static str {
    use Field as F;
    match f {
        F::Layout => "a different build of this check",
        F::Rank => "a rank number given twice or out of order",
        F::World => "the ranks were started with different world sizes",
        F::KeepSeqs => "TF_GLM_KEEP_SEQS",
        F::Kv8 => "--kv-cache fp8",
        F::Pages => "TF_KV_PAGES (unset or auto pages from two ranks)",
        F::PromptFixedK => "TF_GLM_PROMPT_K",
        F::Tiled => "TF_GLM_MM",
        F::Split => "TF_GLM_PREFILL_REDUCE",
        F::KdaWide => "TF_GLM_KDA_DECODE_WIDE",
        F::KdaPad => "TF_GLM_KDA_PAD",
        F::KvLiveHalf => "TF_GLM_KV_LIVE_HALF",
        F::Pieces => "TF_GLM_OVERLAP_PIECES",
        F::Pair => "TF_GLM_PROMPT_PAIR",
        F::PairExperts => "TF_GLM_PAIR_EXPERTS",
        F::Layers => "TF_GLM_LAYERS",
        F::Mtp => "--no-drafts given to some ranks and not others",
        F::Vision => "--vision (or its image tokens) given to some ranks and not others",
        F::VideoTokens => {
            "--vision-video-tokens (when not given: 64 on a rank with no video library, else 16384)"
        }
        F::MaxImages => "the image count limit",
        F::MaxVideos => "the video count limit",
        F::MaxFrames => "the frame limit",
        F::RoceMulti => "TF_GLM_ROCE_MULTI",
        F::RoceWide => "TF_ROCE=1 at three ranks or more (the RoCE gather and the drafter split)",
        F::DraftSplit => "TF_GLM_DRAFT_SPLIT=1 at three ranks or more (the drafter split)",
        F::KvHost => "TF_GLM_KV_HOST or TF_GLM_KV_HOST_SHARED",
        F::KvHostGib => "TF_GLM_KV_HOST_GIB",
        F::Solo => "TF_GLM_CHUNK_SOLO",
        F::L2pf => "TF_GLM_L2PF, _MB, _CTAS or _PACE_GBPS",
        F::SharedExpert => "TF_GLM_SHARED_EXPERT",
        F::GatherPost => "TF_GLM_GATHER_POST",
        F::Bits => "TF_GLM_DENSE_BITS or TF_GLM_HEAD_BITS",
        F::Capacity => "the sequence capacity (the context)",
        F::HeatHigh => "TF_HEAT_HIGH",
        F::HeatLow => "TF_HEAT_LOW",
        F::Config => "config.json",
        F::Program => "the executable",
        F::Checkpoint => "checkpoint metadata or shard bytes",
    }
}

/// The media limits a request admits (upstream `cuda_images.Limits`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Limits {
    pub image_tokens: u32,
    pub max_images: u32,
    pub video_tokens: u32,
    pub max_videos: u32,
    pub max_frames: u32,
}

/// The media fields a fingerprint carries (cuda_ranks.zig:553 mediaFingerprint).
pub fn media_fingerprint(f: &mut Fingerprint, limits: Limits) {
    f.vision = limits.image_tokens;
    f.video_tokens = limits.video_tokens;
    f.max_images = limits.max_images;
    f.max_videos = limits.max_videos;
    f.max_frames = limits.max_frames;
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;
    use std::collections::HashMap;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static NEXT_DIR: AtomicUsize = AtomicUsize::new(0);

    struct TempDir(std::path::PathBuf);
    impl TempDir {
        fn new(tag: &str) -> TempDir {
            let n = NEXT_DIR.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "tf-glm-ranks-{tag}-{}-{n}",
                std::process::id()
            ));
            std::fs::create_dir_all(&path).unwrap();
            TempDir(path)
        }
    }
    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn env(pairs: &[(&str, &str)]) -> impl Fn(&str) -> Option<String> + 'static {
        let map: HashMap<String, String> = pairs
            .iter()
            .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
            .collect();
        move |name| map.get(name).cloned()
    }

    fn fake() -> impl Fn(&str) -> Option<String> {
        env(&[
            ("TF_GLM_PREFILL_REDUCE", "gather"),
            ("TF_GLM_OVERLAP_PIECES", "2"),
            ("TF_HEAT_HIGH", "92"),
            ("TF_HEAT_LOW", "88"),
            ("TF_GLM_DENSE_BITS", "4"),
            ("TF_GLM_HEAD_BITS", "8"),
            ("TF_GLM_GRAPHS", "1"),
        ])
    }

    fn fingerprint(world: usize, rank: usize, s: Settings) -> Fingerprint {
        let h: [u8; 32] = [0; 32];
        Fingerprint::of(world, rank, s, 8192, true, h, h, hash_bytes(b"/same"))
    }

    /// Upstream cuda_ranks_test.zig:45's test.
    #[test]
    fn settings_from_the_environment_the_defaults_the_choices_and_a_refusal_naming_a_bad_value() {
        let mut problem = String::new();
        let s = Settings::read(fake(), &mut problem).unwrap();
        assert!(!s.split && s.kda_wide && s.pieces == 2);
        let heat = s.heat.unwrap();
        assert_eq!((heat.high_c, heat.low_c), (92.0, 88.0));
        assert_eq!((s.dense_bits, s.head_bits), (4, 8));
        assert!(s.graphs);
        let ringed = env(&[("TF_GLM_PREFILL_REDUCE", "ring")]);
        assert!(!Settings::read(&ringed, &mut problem).unwrap().graphs);
        let graphs_typo = env(&[("TF_GLM_GRAPHS", "on")]);
        assert_eq!(
            Settings::read(&graphs_typo, &mut problem),
            Err(BadSetting)
        );
        assert_eq!(problem, "TF_GLM_GRAPHS: 0 or 1");
        let bad = env(&[("TF_GLM_PREFILL_REDUCE", "sum")]);
        assert_eq!(Settings::read(&bad, &mut problem), Err(BadSetting));
        assert_eq!(
            problem,
            "TF_GLM_PREFILL_REDUCE: split, ring or gather"
        );
        let r = Settings::read(&ringed, &mut problem).unwrap();
        assert!(r.split && r.ring);
        assert_eq!(
            Fingerprint::of(2, 0, r, 8192, true, [0; 32], [0; 32], hash_bytes(b"/c")).split,
            2
        );
        let typo = env(&[("TF_GLM_DENSE_BITS", "abc")]);
        assert_eq!(Settings::read(&typo, &mut problem), Err(BadSetting)); // a typo is refused, not read as bf16
        assert_eq!(problem, "TF_GLM_DENSE_BITS: 4, 6, 8 or 16");
    }

    /// Upstream cuda_ranks_test.zig:63's test.
    #[test]
    fn fingerprints_agreeing_ranks_pass_the_first_differing_field_and_rank_are_named() {
        let h0: [u8; 32] = [1; 32];
        let h1: [u8; 32] = [2; 32];
        let snap = hash_bytes(b"/hub/snapshots/423acf37");
        let mut all = [
            Fingerprint::of(2, 0, Settings::default(), 8192, true, h0, h0, snap),
            Fingerprint::of(2, 1, Settings::default(), 8192, true, h0, h0, snap),
        ];
        assert_eq!(mismatch(&all), None);
        all[1].program = h1;
        assert_eq!(mismatch(&all).unwrap().field, Field::Program);
        all[1] = Fingerprint::of(
            2,
            1,
            Settings {
                split: false,
                ..Settings::default()
            },
            8192,
            true,
            h0,
            h0,
            snap,
        );
        assert_eq!(
            mismatch(&all),
            Some(Mismatch {
                field: Field::Split,
                rank: 1
            })
        );
        all[1] = Fingerprint::of(2, 0, Settings::default(), 8192, true, h0, h0, snap);
        assert_eq!(mismatch(&all).unwrap().field, Field::Rank);
        let heat_on = Settings {
            heat: Some(Bands {
                high_c: 92.0,
                low_c: 88.0,
            }),
            ..Settings::default()
        };
        all[1] = Fingerprint::of(2, 1, heat_on, 8192, true, h0, h0, snap);
        assert_eq!(mismatch(&all).unwrap().field, Field::HeatHigh);
        all[1] = Fingerprint::of(
            2,
            1,
            Settings {
                pages: true,
                ..Settings::default()
            },
            8192,
            true,
            h0,
            h0,
            snap,
        );
        assert_eq!(
            mismatch(&all),
            Some(Mismatch {
                field: Field::Pages,
                rank: 1
            })
        );
        all[1] = Fingerprint::of(
            2,
            1,
            Settings::default(),
            8192,
            true,
            h0,
            h0,
            hash_bytes(b"/hub/snapshots/other"),
        );
        assert_eq!(mismatch(&all).unwrap().field, Field::Checkpoint);
        all[1] = Fingerprint::of(2, 1, Settings::default(), 8192, false, h0, h0, snap);
        assert_eq!(
            mismatch(&all),
            Some(Mismatch {
                field: Field::Mtp,
                rank: 1
            })
        );
        all[1] = Fingerprint::of(2, 1, Settings::default(), 8192, true, h0, h0, snap);
        all[1].vision = 4096;
        assert_eq!(
            mismatch(&all),
            Some(Mismatch {
                field: Field::Vision,
                rank: 1
            })
        );
        all[1] = Fingerprint::of(
            2,
            1,
            Settings {
                dense_bits: 4,
                ..Settings::default()
            },
            8192,
            true,
            h0,
            h0,
            snap,
        );
        assert_eq!(
            mismatch(&all),
            Some(Mismatch {
                field: Field::Bits,
                rank: 1
            })
        );
    }

    /// Upstream cuda_ranks_test.zig:180's test.
    #[test]
    fn every_media_limit_is_part_of_the_ranks_agreement() {
        let base = Limits {
            image_tokens: 2048,
            max_images: 8,
            video_tokens: 4096,
            max_videos: 2,
            max_frames: 256,
        };
        type LimitChange = (&'static str, fn(&mut Limits));
        let changes: [LimitChange; 4] = [
            ("video_tokens", |l| l.video_tokens += 1),
            ("max_images", |l| l.max_images += 1),
            ("max_videos", |l| l.max_videos += 1),
            ("max_frames", |l| l.max_frames += 1),
        ];
        for (name, change) in changes {
            let mut a = fingerprint(2, 0, Settings::default());
            let mut b = fingerprint(2, 1, Settings::default());
            media_fingerprint(&mut a, base);
            media_fingerprint(&mut b, base);
            let all = [a, b];
            assert_eq!(mismatch(&all), None);
            let mut changed = base;
            change(&mut changed);
            let mut b2 = fingerprint(2, 1, Settings::default());
            media_fingerprint(&mut b2, changed);
            let all = [a, b2];
            assert!(mismatch(&all).is_some(), "{name}");
            assert_eq!(mismatch(&all).unwrap().rank, 1);
        }
    }

    /// Upstream cuda_ranks_test.zig:199's test.
    #[test]
    fn every_scheduling_and_identity_field_that_differs_stops_the_ranks() {
        let zero = fingerprint(2, 0, Settings::default());
        let one = fingerprint(2, 1, Settings::default());
        type Mutator = (Field, fn(&mut Fingerprint));
        let mut mutators: Vec<Mutator> = vec![
            (Field::Layout, |f| f.layout += 1),
            (Field::World, |f| f.world += 1),
            (Field::Rank, |f| f.rank += 1),
            (Field::Pages, |f| f.pages += 1),
            (Field::Split, |f| f.split += 1),
            (Field::KdaWide, |f| f.kda_wide += 1),
            (Field::KdaPad, |f| f.kda_pad += 1),
            (Field::KvLiveHalf, |f| f.kv_live_half += 1),
            (Field::Pieces, |f| f.pieces += 1),
            (Field::Solo, |f| f.solo += 1),
            (Field::KeepSeqs, |f| f.keep_seqs += 1),
            (Field::Pair, |f| f.pair += 1),
            (Field::Layers, |f| f.layers += 1),
            (Field::Mtp, |f| f.mtp += 1),
            (Field::Vision, |f| f.vision += 1),
            (Field::VideoTokens, |f| f.video_tokens += 1),
            (Field::MaxImages, |f| f.max_images += 1),
            (Field::MaxVideos, |f| f.max_videos += 1),
            (Field::MaxFrames, |f| f.max_frames += 1),
            (Field::RoceMulti, |f| f.roce_multi += 1),
            (Field::RoceWide, |f| f.roce_wide += 1),
            (Field::DraftSplit, |f| f.draft_split += 1),
            (Field::KvHost, |f| f.kv_host += 1),
            (Field::Capacity, |f| f.capacity += 1),
            (Field::HeatHigh, |f| f.heat_high += 1.0),
            (Field::HeatLow, |f| f.heat_low += 1.0),
            (Field::KvHostGib, |f| f.kv_host_gib += 1.0),
            (Field::Config, |f| f.config[0] = 1),
            (Field::Program, |f| f.program[0] = 1),
            (Field::Checkpoint, |f| f.checkpoint[0] = 1),
        ];
        for (field, mutate) in mutators.drain(..) {
            let mut all = [zero, one];
            mutate(&mut all[1]);
            assert_eq!(mismatch(&all).unwrap().field, field);
            all.swap(0, 1);
            all[0].rank = 0;
            all[1].rank = if field == Field::Rank { 0 } else { 1 };
            assert!(mismatch(&all).is_some(), "{field:?}");
        }
    }

    /// Upstream cuda_ranks_test.zig:218's test.
    #[test]
    fn ranks_with_different_tf_glm_mm_choices_disagree() {
        let h = [0u8; 32];
        let all = [
            Fingerprint::of(2, 0, Settings::default(), 8192, true, h, h, hash_bytes(b"/model")),
            Fingerprint::of(
                2,
                1,
                Settings {
                    tiled: false,
                    ..Settings::default()
                },
                8192,
                true,
                h,
                h,
                hash_bytes(b"/model"),
            ),
        ];
        assert!(mismatch(&all).is_some());
    }

    /// Upstream cuda_ranks_test.zig:224's test.
    #[test]
    fn tf_glm_kda_pad_is_0_by_default_1_or_0_refused_otherwise_and_without_glm_mm_and_all_ranks_must_agree()
    {
        let mut problem = String::new();
        let on = env(&[("TF_GLM_KDA_PAD", "1")]);
        let off = env(&[("TF_GLM_KDA_PAD", "0")]);
        let yes = env(&[("TF_GLM_KDA_PAD", "yes")]);
        let untiled = env(&[("TF_GLM_KDA_PAD", "1"), ("TF_GLM_MM", "0")]);
        assert!(!Settings::read(fake(), &mut problem).unwrap().kda_pad);
        assert!(!Settings::read(&off, &mut problem).unwrap().kda_pad);
        assert!(Settings::read(&on, &mut problem).unwrap().kda_pad);
        assert_eq!(Settings::read(&yes, &mut problem), Err(BadSetting));
        assert_eq!(problem, "TF_GLM_KDA_PAD: 0 or 1");
        assert_eq!(Settings::read(&untiled, &mut problem), Err(BadSetting));
        assert_eq!(
            problem,
            "TF_GLM_KDA_PAD=1 requires TF_GLM_MM=1 (glm_mm is what reads the padded rows)"
        );
        let h = [0u8; 32];
        let all = [
            Fingerprint::of(2, 0, Settings::default(), 8192, true, h, h, h),
            Fingerprint::of(
                2,
                1,
                Settings::read(&on, &mut problem).unwrap(),
                8192,
                true,
                h,
                h,
                h,
            ),
        ];
        assert_eq!(
            mismatch(&all),
            Some(Mismatch {
                field: Field::KdaPad,
                rank: 1
            })
        );
    }

    /// Upstream cuda_ranks_test.zig:253's test.
    #[test]
    fn tf_glm_prompt_tail_is_unset_or_empty_0_or_1_refused_otherwise() {
        let mut problem = String::new();
        _ = Settings::read(fake(), &mut problem).unwrap();
        _ = Settings::read(env(&[("TF_GLM_PROMPT_TAIL", "0")]), &mut problem).unwrap();
        _ = Settings::read(env(&[("TF_GLM_PROMPT_TAIL", "1")]), &mut problem).unwrap();
        _ = Settings::read(env(&[("TF_GLM_PROMPT_TAIL", "")]), &mut problem).unwrap();
        assert_eq!(
            Settings::read(env(&[("TF_GLM_PROMPT_TAIL", "yes")]), &mut problem),
            Err(BadSetting)
        );
        assert_eq!(problem, "TF_GLM_PROMPT_TAIL: 0 or 1");
    }

    /// Upstream cuda_ranks_test.zig:277's test.
    #[test]
    fn blank_settings_empty_or_whitespace_only_text_reads_as_unset_for_every_name_a_set_value_among_them_keeps_its_meaning_padded_text_is_refused()
    {
        let mut problem = String::new();
        let unset = Settings::read(env(&[]), &mut problem).unwrap();
        for text in ["", " ", "\t", "\r\n", " \t\r\n"] {
            let all_blank = |_: &str| -> Option<String> { Some(text.to_owned()) };
            assert_eq!(Settings::read(all_blank, &mut problem).unwrap(), unset);
        }
        let vars = RefCell::new(Vec::<(&str, &str)>::new());
        let blank = RefCell::new(Some(" "));
        let get = |key: &str| -> Option<String> {
            if let Some((_, v)) = vars.borrow().iter().find(|(k, _)| *k == key) {
                return Some((*v).to_owned());
            }
            blank.borrow().map(|b| b.to_owned())
        };
        *vars.borrow_mut() = vec![
            ("TF_GLM_MM", "0"),
            ("TF_GLM_PREFILL_REDUCE", "ring"),
            ("TF_GLM_L2PF_MB", "8"),
        ];
        let chosen = Settings::read(get, &mut problem).unwrap();
        assert!(!chosen.tiled && chosen.split && chosen.ring && chosen.l2pf.mb == 8 && chosen.heat.is_none());
        *blank.borrow_mut() = None;
        for padded in [" 1", "1 "] {
            *vars.borrow_mut() = vec![("TF_GLM_PROMPT_TAIL", padded)];
            assert_eq!(Settings::read(get, &mut problem), Err(BadSetting));
            assert_eq!(problem, "TF_GLM_PROMPT_TAIL: 0 or 1");
        }
        for name in ["TF_TP_MASTER", "TF_TP_KERNEL_IMAGE"] {
            *vars.borrow_mut() = vec![
                (name, " "),
                ("TF_GLM_ROCE_MULTI", "1"),
                ("TF_TP_MASTER", "127.0.0.1"),
                ("TF_TP_KERNEL_IMAGE", "tp_mailbox.fatbin"),
            ];
            assert_eq!(Settings::read(get, &mut problem), Err(BadSetting));
            assert_eq!(
                problem,
                "TF_GLM_ROCE_MULTI=1 requires TF_TP_MASTER and TF_TP_KERNEL_IMAGE"
            );
        }
        *vars.borrow_mut() = vec![("TF_HEAT_HIGH", "92"), ("TF_HEAT_LOW", "")];
        assert_eq!(Settings::read(get, &mut problem), Err(BadSetting));
        assert_eq!(
            problem,
            "TF_HEAT_HIGH and TF_HEAT_LOW: both or neither, in degrees, with low at or under high"
        );
    }

    fn digest_fixture(root: &Path, sub: &str, byte: u8) {
        let dir = root.join(sub);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("config.json"), "{}").unwrap();
        let header = r#"{"dense":{"dtype":"U8","shape":[4],"data_offsets":[0,4]}}"#;
        let mut bytes = Vec::with_capacity(8 + header.len() + 4);
        bytes.extend_from_slice(&(header.len() as u64).to_le_bytes());
        bytes.extend_from_slice(header.as_bytes());
        bytes.extend_from_slice(&[byte; 4]);
        std::fs::write(dir.join("model.safetensors"), bytes).unwrap();
    }

    /// Upstream cuda_ranks_test.zig:326's test.
    #[test]
    fn ranks_disagree_on_tensor_bytes_under_identical_headers_and_agree_on_a_copy_in_a_folder_of_the_same_name()
    {
        let tmp = TempDir::new("artifact");
        digest_fixture(&tmp.0, "a/model", 1);
        digest_fixture(&tmp.0, "b/model", 2);
        digest_fixture(&tmp.0, "c/model", 1);
        let paths = [tmp.0.join("a/model"), tmp.0.join("b/model"), tmp.0.join("c/model")];
        let h = [7u8; 32];
        let mut all = [
            Fingerprint::of(
                2,
                0,
                Settings::default(),
                8192,
                true,
                h,
                h,
                artifact(&paths[0]).unwrap(),
            ),
            Fingerprint::of(
                2,
                1,
                Settings::default(),
                8192,
                true,
                h,
                h,
                artifact(&paths[1]).unwrap(),
            ),
        ];
        assert_eq!(
            mismatch(&all),
            Some(Mismatch {
                field: Field::Checkpoint,
                rank: 1
            })
        );
        all[1] = Fingerprint::of(
            2,
            1,
            Settings::default(),
            8192,
            true,
            h,
            h,
            artifact(&paths[2]).unwrap(),
        );
        assert_eq!(mismatch(&all), None);
    }

    /// Upstream cuda_ranks_test.zig:344's test.
    #[test]
    fn tf_glm_chunk_solo_is_off_by_default_2048_or_4096_and_every_rank_must_agree() {
        let mut problem = String::new();
        assert!(!Settings::read(env(&[]), &mut problem).unwrap().solo);
        let on = env(&[("TF_GLM_CHUNK_SOLO", "4096")]);
        let on_s = Settings::read(&on, &mut problem).unwrap();
        assert!(on_s.solo);
        assert_eq!(
            Settings::read(env(&[("TF_GLM_CHUNK_SOLO", "1")]), &mut problem),
            Err(BadSetting)
        );
        assert_eq!(problem, "TF_GLM_CHUNK_SOLO: 2048 or 4096");
        let all = [fingerprint(2, 0, Settings::default()), fingerprint(2, 1, on_s)];
        assert_eq!(
            mismatch(&all),
            Some(Mismatch {
                field: Field::Solo,
                rank: 1
            })
        );
    }

    /// Upstream cuda_ranks_test.zig:366's test.
    #[test]
    fn tf_glm_overlap_pieces_is_unset_8_under_chunk_solo_4096_with_roce_multi_1_where_the_wire_opens_else_3_a_set_value_wins()
    {
        let at = |world: Option<&str>, pieces: Option<&str>| {
            let world = world.map(|w| w.to_owned());
            let pieces = pieces.map(|p| p.to_owned());
            move |key: &str| -> Option<String> {
                match key {
                    "TF_GLM_CHUNK_SOLO" => Some("4096".to_owned()),
                    "TF_GLM_ROCE_MULTI" => Some("1".to_owned()),
                    "TF_GLM_TP_MASTER" => Some("10.0.0.1".to_owned()),
                    "TF_GLM_KERNEL_IMAGE" => Some("tp_mailbox.fatbin".to_owned()),
                    "TF_TP_MASTER" => Some("10.0.0.1".to_owned()),
                    "TF_TP_KERNEL_IMAGE" => Some("tp_mailbox.fatbin".to_owned()),
                    "TF_GLM_WORLD" => world.clone(),
                    "TF_GLM_OVERLAP_PIECES" => pieces.clone(),
                    _ => None,
                }
            }
        };
        let mut problem = String::new();
        let wire = at(None, None);
        let both = at(None, None);
        let both_set = at(None, Some("3"));
        let mut at3 = Settings::read(&both, &mut problem).unwrap();
        wire_pieces(&mut at3, 3, &both);
        assert_eq!(at3.pieces, 8);
        let mut at2 = Settings::read(&both, &mut problem).unwrap();
        wire_pieces(&mut at2, 2, &both);
        assert_eq!(at2.pieces, 3);
        let mut set = Settings::read(&both_set, &mut problem).unwrap();
        wire_pieces(&mut set, 3, &both_set);
        assert_eq!(set.pieces, 3);
        assert_eq!(Settings::read(&wire, &mut problem).unwrap().pieces, 3);
        // blank override is unset; the tools' form takes its world from TF_GLM_WORLD
        let s = |key: &str| match key {
            "TF_GLM_CHUNK_SOLO" => Some("4096".to_owned()),
            "TF_GLM_ROCE_MULTI" => Some("1".to_owned()),
            "TF_GLM_WORLD" => Some("3".to_owned()),
            "TF_GLM_OVERLAP_PIECES" => Some(" ".to_owned()),
            _ => None,
        };
        let mut blank_s: Settings = Settings {
            solo: true,
            roce_multi: true,
            pieces: 3,
            ..Settings::default()
        };
        wire_pieces(&mut blank_s, 3, &s);
        assert_eq!(blank_s.pieces, 8);
        let mut tools: Settings = Settings {
            solo: true,
            roce_multi: true,
            pieces: 3,
            ..Settings::default()
        };
        tool_pieces(&mut tools, &s);
        assert_eq!(tools.pieces, 8);
        let none = |key: &str| match key {
            "TF_GLM_CHUNK_SOLO" => Some("4096".to_owned()),
            "TF_GLM_ROCE_MULTI" => Some("1".to_owned()),
            _ => None,
        };
        let mut none_s: Settings = Settings {
            solo: true,
            roce_multi: true,
            pieces: 3,
            ..Settings::default()
        };
        tool_pieces(&mut none_s, &none);
        assert_eq!(none_s.pieces, 3);
    }

    /// Upstream cuda_ranks_test.zig:411's test.
    #[test]
    fn tf_glm_kv_live_half_is_off_by_default_0_or_1_a_typo_refused_and_every_rank_must_agree() {
        let mut problem = String::new();
        assert!(!Settings::read(env(&[]), &mut problem).unwrap().kv_live_half);
        let on = env(&[("TF_GLM_KV_LIVE_HALF", "1")]);
        let on_s = Settings::read(&on, &mut problem).unwrap();
        assert!(on_s.kv_live_half);
        assert_eq!(
            Settings::read(env(&[("TF_GLM_KV_LIVE_HALF", "yes")]), &mut problem),
            Err(BadSetting)
        );
        assert_eq!(problem, "TF_GLM_KV_LIVE_HALF: 0 or 1");
        let all = [fingerprint(2, 0, Settings::default()), fingerprint(2, 1, on_s)];
        assert_eq!(
            mismatch(&all),
            Some(Mismatch {
                field: Field::KvLiveHalf,
                rank: 1
            })
        );
    }

    /// Upstream cuda_ranks_test.zig:433's test.
    #[test]
    fn prompt_k_experiment_is_explicit_and_all_ranks_must_agree() {
        let mut problem = String::new();
        let shape = env(&[("TF_GLM_PROMPT_K", "shape")]);
        let selected = Settings::read(&shape, &mut problem).unwrap();
        assert!(selected.prompt_fixed_k);
        assert!(!Settings::read(env(&[]), &mut problem).unwrap().prompt_fixed_k);
        assert!(!Settings::read(env(&[("TF_GLM_PROMPT_K", "one")]), &mut problem).unwrap().prompt_fixed_k);
        assert_eq!(
            Settings::read(
                env(&[("TF_GLM_PROMPT_K", "shape"), ("TF_GLM_MM", "0")]),
                &mut problem
            ),
            Err(BadSetting)
        );
        assert_eq!(
            Settings::read(env(&[("TF_GLM_PROMPT_K", "auto")]), &mut problem),
            Err(BadSetting)
        );
        let mut all = [fingerprint(2, 0, Settings::default()), fingerprint(2, 1, selected)];
        assert_eq!(mismatch(&all).unwrap().field, Field::PromptFixedK);
        all[0].prompt_fixed_k = 1;
        assert_eq!(mismatch(&all), None);
    }

    /// Upstream cuda_ranks_test.zig:465's test.
    #[test]
    fn tf_glm_prompt_pair_is_on_by_default_0_or_1_and_every_rank_must_agree() {
        let mut problem = String::new();
        assert!(Settings::read(env(&[]), &mut problem).unwrap().pair);
        let off = env(&[("TF_GLM_PROMPT_PAIR", "0")]);
        let off_s = Settings::read(&off, &mut problem).unwrap();
        assert!(!off_s.pair);
        assert_eq!(
            Settings::read(env(&[("TF_GLM_PROMPT_PAIR", "2")]), &mut problem),
            Err(BadSetting)
        );
        assert_eq!(problem, "TF_GLM_PROMPT_PAIR: 0 or 1");
        let all = [fingerprint(2, 0, Settings::default()), fingerprint(2, 1, off_s)];
        assert_eq!(
            mismatch(&all),
            Some(Mismatch {
                field: Field::Pair,
                rank: 1
            })
        );
    }

    /// Upstream cuda_ranks_test.zig:487's test.
    #[test]
    fn tf_glm_index_split_is_2048_by_default_0_for_never_a_position_and_a_refusal_naming_a_value_that_is_not_one()
    {
        let mut problem = String::new();
        assert_eq!(
            Settings::read(env(&[]), &mut problem).unwrap().index_split,
            2048
        );
        assert_eq!(
            Settings::read(env(&[("TF_GLM_INDEX_SPLIT", "0")]), &mut problem)
                .unwrap()
                .index_split,
            0
        );
        assert_eq!(
            Settings::read(env(&[("TF_GLM_INDEX_SPLIT", "32768")]), &mut problem)
                .unwrap()
                .index_split,
            32768
        );
        assert_eq!(
            Settings::read(env(&[("TF_GLM_INDEX_SPLIT", "64k")]), &mut problem),
            Err(BadSetting)
        );
        assert_eq!(
            problem,
            "TF_GLM_INDEX_SPLIT: the position a prompt chunk's indexer rows split from, or 0 for never"
        );
    }

    /// Upstream cuda_ranks_test.zig:510's test.
    #[test]
    fn tf_glm_roce_multi_is_off_by_default_1_and_0_and_refusals_naming_a_bad_value_or_what_the_wire_needs()
    {
        let mut problem = String::new();
        assert!(!Settings::read(env(&[]), &mut problem).unwrap().roce_multi);
        let on = env(&[
            ("TF_TP_MASTER", "10.0.0.1"),
            ("TF_TP_KERNEL_IMAGE", "tp_mailbox.fatbin"),
            ("TF_GLM_ROCE_MULTI", "1"),
        ]);
        assert!(Settings::read(&on, &mut problem).unwrap().roce_multi);
        assert!(!Settings::read(env(&[("TF_GLM_ROCE_MULTI", "0")]), &mut problem).unwrap().roce_multi);
        assert_eq!(
            Settings::read(env(&[("TF_GLM_ROCE_MULTI", "yes")]), &mut problem),
            Err(BadSetting)
        );
        assert_eq!(problem, "TF_GLM_ROCE_MULTI: 0 or 1");
        let lone = env(&[
            ("TF_TP_MASTER", "10.0.0.1"),
            ("TF_GLM_ROCE_MULTI", "1"),
        ]);
        assert_eq!(Settings::read(&lone, &mut problem), Err(BadSetting));
        assert_eq!(
            problem,
            "TF_GLM_ROCE_MULTI=1 requires TF_TP_MASTER and TF_TP_KERNEL_IMAGE"
        );
        let h = [0u8; 32];
        assert_eq!(
            Fingerprint::of(
                3,
                0,
                Settings {
                    roce_multi: true,
                    ..Settings::default()
                },
                8192,
                true,
                h,
                h,
                h
            )
            .roce_multi,
            1
        );
    }

    /// Upstream cuda_ranks_test.zig:543's test.
    #[test]
    fn tf_glm_kv_host_shared_and_gib_are_off_by_default_the_choices_and_refusals_naming_a_bad_value_or_a_missing_base()
    {
        let mut problem = String::new();
        assert_eq!(Settings::read(env(&[]), &mut problem).unwrap().kv_host, 0);
        assert_eq!(
            Settings::read(env(&[("TF_GLM_KV_HOST", "1")]), &mut problem)
                .unwrap()
                .kv_host,
            1
        );
        let shared = Settings::read(
            env(&[
                ("TF_GLM_KV_HOST", "1"),
                ("TF_GLM_KV_HOST_SHARED", "1"),
                ("TF_GLM_KV_HOST_GIB", "13"),
            ]),
            &mut problem,
        )
        .unwrap();
        assert_eq!(shared.kv_host, 2);
        assert_eq!(shared.kv_host_gib, 13.0);
        let refusals: [(Vec<(&str, &str)>, &str); 5] = [
            (
                vec![("TF_GLM_KV_HOST", "yes")],
                "TF_GLM_KV_HOST: 0 or 1",
            ),
            (
                vec![("TF_GLM_KV_HOST_SHARED", "1")],
                "TF_GLM_KV_HOST_SHARED=1 requires TF_GLM_KV_HOST=1",
            ),
            (
                vec![("TF_GLM_KV_HOST", "1"), ("TF_GLM_KV_HOST_SHARED", "2")],
                "TF_GLM_KV_HOST_SHARED: 0 or 1",
            ),
            (
                vec![("TF_GLM_KV_HOST_GIB", "13")],
                "TF_GLM_KV_HOST_GIB: the host pages' GiB, more than 0, with TF_GLM_KV_HOST=1",
            ),
            (
                vec![("TF_GLM_KV_HOST", "1"), ("TF_GLM_KV_HOST_GIB", "0")],
                "TF_GLM_KV_HOST_GIB: the host pages' GiB, more than 0, with TF_GLM_KV_HOST=1",
            ),
        ];
        for (vars, message) in refusals {
            assert_eq!(Settings::read(env(&vars), &mut problem), Err(BadSetting));
            assert_eq!(problem, message);
        }
        let h = [0u8; 32];
        let f = Fingerprint::of(2, 0, shared, 8192, true, h, h, h);
        assert_eq!(f.kv_host, 2);
        assert_eq!(f.kv_host_gib, 13.0);
        let all = [
            f,
            Fingerprint::of(
                2,
                1,
                Settings {
                    kv_host: 1,
                    ..Settings::default()
                },
                8192,
                true,
                h,
                h,
                h,
            ),
        ];
        assert_eq!(mismatch(&all).unwrap().field, Field::KvHost);
    }

    /// Upstream cuda_ranks_test.zig:580's test.
    #[test]
    fn tf_glm_l2pf_is_read_with_the_settings_carried_in_the_fingerprint_and_ranks_that_prefetch_differently_disagree()
    {
        let mut problem = String::new();
        let a = Settings::read(env(&[("TF_GLM_L2PF", "1")]), &mut problem).unwrap();
        assert!(a.l2pf.on);
        assert_eq!(
            Settings::read(env(&[("TF_GLM_L2PF", "2")]), &mut problem),
            Err(BadSetting)
        );
        assert_eq!(problem, "TF_GLM_L2PF: 0 or 1");
        let h = [0u8; 32];
        let mut all = [
            Fingerprint::of(2, 0, a, 8192, true, h, h, h),
            Fingerprint::of(2, 1, a, 8192, true, h, h, h),
        ];
        assert_eq!(all[0].l2pf, [1, 12, 2, 150]);
        assert_eq!(mismatch(&all), None);
        all[1].l2pf[3] = 0; // rank 1 unpaced
        assert_eq!(
            mismatch(&all),
            Some(Mismatch {
                field: Field::L2pf,
                rank: 1
            })
        );
    }

    /// Upstream cuda_ranks_roce_test.zig:11's test (the `cuda.roce.asked`
    /// pure rule).
    #[test]
    fn tf_roce_two_ranks_default_on_and_0_turns_them_off_three_or_more_need_1() {
        for v in [None, Some("1"), Some("yes")] {
            assert!(roce_asked(2, v));
        }
        assert!(!roce_asked(2, Some("0")));
        for world in [3usize, 4, 8] {
            for v in [None, Some("0"), Some("yes"), Some("")] {
                assert!(!roce_asked(world, v));
            }
            assert!(roce_asked(world, Some("1")));
        }
    }

    /// Upstream cuda_ranks_roce_test.zig:20's test.
    #[test]
    fn tf_roce_1_is_in_the_ranks_agreement_one_rank_with_it_and_one_without_refuse_each_other() {
        let wide = Settings {
            roce_wide: true,
            ..Settings::default()
        };
        let all = [
            fingerprint(4, 0, wide),
            fingerprint(4, 1, Settings::default()),
            fingerprint(4, 2, wide),
            fingerprint(4, 3, wide),
        ];
        assert_eq!(
            mismatch(&all),
            Some(Mismatch {
                field: Field::RoceWide,
                rank: 1
            })
        );
    }

    /// Upstream cuda_ranks_roce_test.zig:37's test.
    #[test]
    fn tf_roce_reads_into_the_settings_only_1_asks_the_wide_path() {
        let mut problem = String::new();
        for v in [None, Some("0"), Some("yes")] {
            let get = env(&v.map(|x| vec![("TF_ROCE", x)]).unwrap_or_default());
            assert!(!Settings::read(get, &mut problem).unwrap().roce_wide);
        }
        assert!(Settings::read(env(&[("TF_ROCE", "1")]), &mut problem).unwrap().roce_wide);
    }

    /// Upstream cuda_ranks_roce_test.zig:54's test.
    #[test]
    fn tf_glm_roce_multi_1_leaves_the_groups_own_roce_path_alone_at_two_ranks_and_takes_it_over_from_three()
    {
        let multi = Settings {
            roce_multi: true,
            ..Settings::default()
        };
        assert!(own_roce(multi, 2));
        for world in [3usize, 4] {
            assert!(!own_roce(multi, world));
        }
        for world in [2usize, 3, 4] {
            assert!(own_roce(Settings::default(), world));
        }
    }

    /// Upstream cuda_ranks_roce_test.zig:62's test.
    #[test]
    fn two_ranks_agree_whatever_tf_roce_says_only_three_or_more_compare_it() {
        let all = [
            fingerprint(
                2,
                0,
                Settings {
                    roce_wide: true,
                    ..Settings::default()
                },
            ),
            fingerprint(2, 1, Settings::default()),
        ];
        assert_eq!(mismatch(&all), None);
    }

    /// Upstream cuda_ranks_roce_test.zig:72's test (the pure reach probe,
    /// with the CUDA RoCE transport absent).
    #[test]
    fn roce_all_gather_reach_a_mesh_of_four_reaches_every_rank_a_ring_of_four_leaves_the_far_rank_out() {
        let check = |world: usize, switched: bool, rank: usize| {
            first_unreachable(rank, world, |r, p| {
                switched || (p + 1) % world == r || (r + 1) % world == p
            })
        };
        for r in 0..4 {
            assert_eq!(check(4, true, r), None);
        }
        for r in 0..4 {
            assert_eq!(check(4, false, r), Some((r + 2) % 4));
        }
        for r in 0..2 {
            assert_eq!(check(2, false, r), None);
        }
    }

    /// Upstream cuda_ranks_roce_test.zig:98's test.
    #[test]
    fn tf_glm_draft_split_is_off_by_default_1_or_0_refused_otherwise() {
        let mut problem = String::new();
        for v in [None, Some("0")] {
            let get = env(&v.map(|x| vec![("TF_GLM_DRAFT_SPLIT", x)]).unwrap_or_default());
            assert!(!Settings::read(get, &mut problem).unwrap().draft_split);
        }
        let on = env(&[("TF_GLM_DRAFT_SPLIT", "1")]);
        let s = Settings::read(&on, &mut problem).unwrap();
        assert!(s.draft_split && !s.roce_wide);
        assert_eq!(
            Settings::read(env(&[("TF_GLM_DRAFT_SPLIT", "yes")]), &mut problem),
            Err(BadSetting)
        );
        assert_eq!(problem, "TF_GLM_DRAFT_SPLIT: 0 or 1");
    }

    /// Upstream cuda_ranks_roce_test.zig:127's test.
    #[test]
    fn tf_glm_draft_split_1_is_in_the_ranks_agreement_at_three_ranks_or_more_and_two_ranks_agree_whatever_it_says()
    {
        let split = Settings {
            draft_split: true,
            ..Settings::default()
        };
        let all = [
            fingerprint(3, 0, split),
            fingerprint(3, 1, Settings::default()),
            fingerprint(3, 2, split),
        ];
        assert_eq!(
            mismatch(&all),
            Some(Mismatch {
                field: Field::DraftSplit,
                rank: 1
            })
        );
        let two = [fingerprint(2, 0, split), fingerprint(2, 1, Settings::default())];
        assert_eq!(mismatch(&two), None);
    }

    /// Upstream cuda_rank_settings_test.zig:12's test.
    #[test]
    fn tf_glm_pair_experts_is_off_by_default_0_or_1_and_every_rank_must_agree() {
        let mut problem = String::new();
        assert!(!Settings::read(env(&[]), &mut problem).unwrap().pair_experts);
        let on = env(&[("TF_GLM_PAIR_EXPERTS", "1")]);
        let on_s = Settings::read(&on, &mut problem).unwrap();
        assert!(on_s.pair_experts);
        assert!(!Settings::read(env(&[("TF_GLM_PAIR_EXPERTS", "0")]), &mut problem).unwrap().pair_experts);
        assert_eq!(
            Settings::read(env(&[("TF_GLM_PAIR_EXPERTS", "2")]), &mut problem),
            Err(BadSetting)
        );
        assert_eq!(problem, "TF_GLM_PAIR_EXPERTS: 0 or 1");
        let all = [fingerprint(2, 0, on_s), fingerprint(2, 1, Settings::default())];
        assert_eq!(
            mismatch(&all),
            Some(Mismatch {
                field: Field::PairExperts,
                rank: 1
            })
        );
    }

    /// Upstream cuda_rank_settings_test.zig:35's test.
    #[test]
    fn wire_pieces_a_blank_override_is_unset_the_tools_form_takes_its_world_from_tf_glm_world() {
        let at = |world: Option<&str>, pieces: Option<&str>| {
            let world = world.map(|v| v.to_owned());
            let pieces = pieces.map(|v| v.to_owned());
            move |key: &str| -> Option<String> {
                match key {
                    "TF_GLM_CHUNK_SOLO" => Some("4096".to_owned()),
                    "TF_GLM_ROCE_MULTI" => Some("1".to_owned()),
                    "TF_GLM_WORLD" => world.clone(),
                    "TF_GLM_OVERLAP_PIECES" => pieces.clone(),
                    _ => None,
                }
            }
        };
        let blank = at(None, Some(" "));
        let three = at(Some("3"), None);
        let none = at(None, None);
        let mut s = Settings {
            solo: true,
            roce_multi: true,
            pieces: 3,
            ..Settings::default()
        };
        wire_pieces(&mut s, 3, &blank);
        assert_eq!(s.pieces, 8);
        s.pieces = 3;
        tool_pieces(&mut s, &three);
        assert_eq!(s.pieces, 8);
        s.pieces = 3;
        tool_pieces(&mut s, &none);
        assert_eq!(s.pieces, 3);
    }

    /// Upstream cuda_rank_settings_test.zig:68's test.
    #[test]
    fn glm_gather_post_strict_default_on_setting_and_every_rank_agreement() {
        let mut problem = String::new();
        assert!(Settings::read(env(&[]), &mut problem).unwrap().gather_post);
        assert!(Settings::read(env(&[("TF_GLM_GATHER_POST", "1")]), &mut problem).unwrap().gather_post);
        let off = env(&[("TF_GLM_GATHER_POST", "0")]);
        let off_s = Settings::read(&off, &mut problem).unwrap();
        assert!(!off_s.gather_post);
        assert_eq!(
            Settings::read(env(&[("TF_GLM_GATHER_POST", "2")]), &mut problem),
            Err(BadSetting)
        );
        assert_eq!(problem, "TF_GLM_GATHER_POST: 0 or 1");
        let all = [fingerprint(2, 0, Settings::default()), fingerprint(2, 1, off_s)];
        assert_eq!(
            mismatch(&all),
            Some(Mismatch {
                field: Field::GatherPost,
                rank: 1
            })
        );
    }

    /// Upstream cuda_rank_settings_test.zig:93's test.
    #[test]
    fn glm_shared_expert_strict_default_on_setting_and_every_rank_agreement() {
        let mut problem = String::new();
        assert!(Settings::read(env(&[]), &mut problem).unwrap().shared_expert);
        assert!(Settings::read(env(&[("TF_GLM_SHARED_EXPERT", "1")]), &mut problem).unwrap().shared_expert);
        let off = env(&[("TF_GLM_SHARED_EXPERT", "0")]);
        let off_s = Settings::read(&off, &mut problem).unwrap();
        assert!(!off_s.shared_expert);
        assert_eq!(
            Settings::read(env(&[("TF_GLM_SHARED_EXPERT", "2")]), &mut problem),
            Err(BadSetting)
        );
        assert_eq!(problem, "TF_GLM_SHARED_EXPERT: 0 or 1");
        let all = [fingerprint(2, 0, Settings::default()), fingerprint(2, 1, off_s)];
        assert_eq!(
            mismatch(&all),
            Some(Mismatch {
                field: Field::SharedExpert,
                rank: 1
            })
        );
    }
}
