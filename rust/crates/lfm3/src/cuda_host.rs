//! LFM3's CUDA host planning: 512-position KV pages, each slot's rings and
//! conv states, the paged pool layout, rotary inverse frequencies, page-table
//! mapping, snapshot page accounting and native refusal wording.
//!
//! Host subset of `zig/src/families/lfm3/cuda_model.zig` (389 lines, four
//! inline tests), `cuda_native.zig` (70 lines, two inline tests) and the
//! `liquid` snapshot page-rounding formula (`liquid/cuda_snap.zig`). Device
//! allocations, kernels, CUDA streams/events and uploads stay device-bound;
//! this host port samples ordering through the `note` table write.

use tensorfold_core::kv_groups::{Group, Kind};
use tensorfold_core::kv_pool::Layout;
use tensorfold_core::rope_freq;

use crate::config::{
    self, HEAD_DIM, HIDDEN, KV_HEADS, LayerType, Rotary, SCHEDULE, SLIDING_WINDOW,
};

/// Positions a key/value page holds (`cuda_kernels.zig:15  pub const page`).
pub const PAGE: usize = 512;
/// Rows a prompt chunk takes (`cuda_model.zig:12  pub const prompt_rows`).
pub const PROMPT_ROWS: usize = 1024;
/// Rows a round of windows takes over every stream.
/// Upstream: `cuda_model.zig:14  pub const round_rows`.
pub const ROUND_ROWS: usize = 128;
/// Layers of each mixer kind in the admitted schedule.
const fn count(kind: LayerType) -> usize {
    let mut n = 0usize;
    let mut i = 0usize;
    while i < SCHEDULE.len() {
        let same = matches!(
            (SCHEDULE[i], kind),
            (LayerType::Conv, LayerType::Conv)
                | (LayerType::FullAttention, LayerType::FullAttention)
                | (LayerType::SlidingAttention, LayerType::SlidingAttention)
        );
        if same {
            n += 1;
        }
        i += 1;
    }
    n
}
/// Upstream: `cuda_model.zig:16  pub const conv_layers`.
pub const CONV_LAYERS: usize = count(LayerType::Conv);
/// Upstream: `cuda_model.zig:17  pub const full_layers`.
pub const FULL_LAYERS: usize = count(LayerType::FullAttention);
/// The layers whose keys and values live in pages.
/// Upstream: `cuda_model.zig:19  pub const paged_layers`.
pub const PAGED_LAYERS: usize = FULL_LAYERS;
/// Upstream: `cuda_model.zig:20  pub const sliding_layers`.
pub const SLIDING_LAYERS: usize = count(LayerType::SlidingAttention);
/// Elements a KV row holds (4 heads of 128).
/// Upstream: `cuda_model.zig:22  pub const kv_width`.
pub const KV_WIDTH: usize = KV_HEADS * HEAD_DIM;
/// Elements a page holds over every full layer's keys and values.
/// Upstream: `cuda_model.zig:23  pub const page_elems`.
pub const PAGE_ELEMS: usize = FULL_LAYERS * 2 * PAGE * KV_WIDTH;
/// A conv state's rows: the taps before the current row.
/// Upstream: `cuda_model.zig:25  pub const state_rows`.
pub const STATE_ROWS: usize = config::CONV_TAPS - 1;
/// Elements a slot's conv states hold: six Bx rows a conv layer.
/// Upstream: `cuda_model.zig:27  pub const slot_elems`.
pub const SLOT_ELEMS: usize = CONV_LAYERS * STATE_ROWS * HIDDEN;
/// Keys a sliding ring holds: a prompt chunk's rows before its first row
/// reads its window back.
/// Upstream: `cuda_model.zig:29  pub const ring`.
pub const RING: usize = (PROMPT_ROWS + SLIDING_WINDOW).div_ceil(64) * 64;
/// Elements a slot's rings hold: every sliding layer's keys and values.
/// Upstream: `cuda_model.zig:31  pub const ring_elems`.
pub const RING_ELEMS: usize = SLIDING_LAYERS * 2 * RING * KV_WIDTH;
/// Bytes a stream's fixed part takes: its conv states and sliding rings.
/// Upstream: `cuda_model.zig:100  pub const fixed_bytes = (slot_elems + ring_elems) * 2`.
pub const FIXED_BYTES: usize = (SLOT_ELEMS + RING_ELEMS) * 2;
/// A snapshot page: the unit the prompt-cache budget is cut into.
/// Upstream: `liquid/cuda_snap.zig:8  pub const page`.
pub const SNAP_PAGE: usize = 2 << 20;

/// Why the host table write refused (upstream `error{BadChain}`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadChain,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("BadChain")
    }
}

impl std::error::Error for Error {}

/// Positions a slot holds for a window of `context`: whole pages.
/// Upstream: `cuda_model.zig:94  pub fn positions`.
#[must_use]
pub fn positions(context: usize) -> usize {
    context.div_ceil(PAGE).saturating_mul(PAGE)
}

/// Bytes one stream's caches take at `context` positions: its pages, conv
/// states and rings.
/// Upstream: `cuda_model.zig:113  pub fn streamBytes`.
#[must_use]
pub fn stream_bytes(context: usize) -> usize {
    positions(context) / PAGE * PAGE_ELEMS * 2 + FIXED_BYTES
}

/// What the host's pool plans for a model at `context_positions`: a stream's
/// conv states, rings and table row, a token its rows of the six layers.
/// Upstream: `cuda_model.zig:119  pub fn layout`.
#[must_use]
pub fn layout(context_positions: usize) -> Layout {
    let per_slot = context_positions / PAGE;
    Layout::of_rows(
        Group {
            kind: Kind::Full,
            row: (KV_WIDTH * 2 * 2) as u64,
            layers: FULL_LAYERS as u32,
        },
        PAGE as u32,
        (FIXED_BYTES + per_slot * 4) as u64,
        0,
    )
}

/// RoPE's inverse frequencies as torch's float32 rows: `1 / theta^(2i/128)`
/// rotated, zero past them (cos 1, sin 0).
/// Upstream: `cuda_model.zig:322  pub fn inverseFrequencies`.
#[must_use]
pub fn inverse_frequencies(rot: Rotary) -> [f32; HEAD_DIM / 2] {
    let mut out = [0f32; HEAD_DIM / 2];
    // Upstream truncates through `?usize` (`@intFromFloat`), clamps only at
    // the array bound via `i >= angles`.
    let angles_f = rot.partial * HEAD_DIM as f32 / 2.0;
    let angles = if angles_f.is_finite() && angles_f > 0.0 {
        (angles_f as usize).min(HEAD_DIM / 2)
    } else {
        0
    };
    rope_freq::proportional(f64::from(rot.theta), HEAD_DIM, angles, &mut out);
    out
}

/// Bytes a kept state at `at` holds: whole snapshot pages (liquid's
/// `States::bytes`, `liquid/cuda_snap.zig:144`).
#[must_use]
pub fn snap_bytes(at: usize) -> u64 {
    let page_bytes = PAGE_ELEMS * 2;
    let n = FIXED_BYTES + at * (page_bytes / PAGE);
    (n + SNAP_PAGE - 1) as u64 / SNAP_PAGE as u64 * SNAP_PAGE as u64
}

/// The host page table and reach of a model (`cuda_model.zig` `Model`'s
/// `ids`/`caps`/`context`/`slots`/`pages` host fields).
///
/// Labelled adaptation: device buffers, stream and weights are omitted;
/// [`HostModel::note`] is the exact host half of `mapPages`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct HostModel {
    pub context: usize,
    pub slots: usize,
    pub pages: usize,
    pub ids: Vec<u32>,
    pub caps: Vec<usize>,
}

impl HostModel {
    /// Upstream: `cuda_model.zig:86  pub fn perSlot`.
    #[must_use]
    pub fn per_slot(&self) -> usize {
        self.context / PAGE
    }

    /// What the host's pool plans for this model's context.
    /// Upstream: `cuda_model.zig:119  pub fn layout`.
    #[must_use]
    pub fn layout(&self) -> Layout {
        layout(self.context)
    }

    /// `mapPages` on the host: the table's copy and the slot's reach; the
    /// entry its device copy starts at.
    /// Upstream: `cuda_model.zig:185  fn note`.
    ///
    /// # Errors
    /// [`Error::BadChain`] for a slot past the table, a write past its row or
    /// an arena page id past `pages`.
    pub fn note(&mut self, slot: usize, ids: &[u32], from: usize) -> Result<usize, Error> {
        let per = self.per_slot();
        if slot >= self.slots || from + ids.len() > per {
            return Err(Error::BadChain);
        }
        if ids.iter().any(|&id| id as usize >= self.pages) {
            return Err(Error::BadChain);
        }
        let at = slot * per + from;
        self.ids[at..at + ids.len()].copy_from_slice(ids);
        self.caps[slot] = (from + ids.len()) * PAGE;
        Ok(at)
    }
}

/// The family's declared model type (`cuda_native.zig:17`).
pub const MODEL_TYPE: &str = "lfm3";
/// Formats this CUDA entry reads (`cuda_native.zig:18`).
pub const FORMATS: [&str; 3] = ["mlx-q4g64", "modelopt-nvfp4", "fp8-block128"];
/// Default context (`cuda_native.zig:19`).
pub const DEFAULT_CONTEXT: i64 = 32768;
/// Maximum segments (`cuda_native.zig:20`).
pub const MAX_SEGMENTS: u32 = 1;
/// Open refusals are worded (`cuda_native.zig:21`).
pub const EXPLAINS_OPEN: bool = true;
pub const PROMPT_ROWS_NATIVE: u32 = PROMPT_ROWS as u32;
pub const SNAP_LOOKAHEAD: u32 = 0;
pub const WINDOW_ROWS_NATIVE: u32 = 16;

/// The server's explanation of a refusal from this family, or `None`.
/// Upstream: `cuda_native.zig:41  pub fn explain`.
#[must_use]
pub fn explain(err: &str) -> Option<String> {
    let text = match err {
        "PastContext" => {
            "the prompt and its reply exceed this server's context window: shorten it or lower max_tokens"
        }
        "NoFreeSlot" => "every stream's caches are in use: retry once another request ends",
        "NoDraftHead" => "LFM3 on CUDA has no draft head: it drafts from the prompt's own text",
        "Lfm3TextOnly" => {
            "LFM3-1.7B is a text model, and LFM3-VL's image tower is not built on CUDA yet: this request has images"
        }
        "StructuresUnsupported" => "structured output is not built for LFM3 on CUDA yet",
        "NonFiniteLogits" => {
            "the model's logits went non-finite at this row: the request is stopped rather than answered from them"
        }
        "CapturedKernels" => "LFM3 runs on the engine's own kernels: unset TENSORFOLD_CUDA_KERNELS",
        "UnsupportedLfm3Quantization" => {
            "LFM3 on CUDA reads the text exports at MLX 4 bits in groups of 64, ModelOpt NVFP4 and block FP8: its 6- and 8-bit MLX exports and LFM3-VL are not loaded yet"
        }
        "UnsupportedLfm3Config"
        | "UnsupportedLfm3Geometry"
        | "UnsupportedLfm3LayerSchedule"
        | "UnsupportedLfm3Rotary"
        | "UnsupportedLfm3Context"
        | "BadLfm3Config" => {
            "this lfm3 checkpoint's config is not LFM3-1.7B's, which this engine serves"
        }
        "ParallelPastRound" => {
            return Some(format!(
                "--parallel: LFM3 on CUDA holds at most {ROUND_ROWS} streams (a round's rows): serve --parallel {ROUND_ROWS} or fewer, or auto"
            ));
        }
        "ParallelPastMemory" => {
            "--parallel: the CUDA memory budget fits fewer LFM3 streams than asked (each stream's caches are allocated at load): lower --parallel or --context, serve --parallel auto, or adjust TENSORFOLD_MEMORY_RESERVE_GIB / TENSORFOLD_CUDA_MEMORY_LIMIT_GB"
        }
        "NoStreamFits" => {
            "the CUDA memory budget fits no LFM3 stream after the weights: lower --context, free device memory, or adjust TENSORFOLD_MEMORY_RESERVE_GIB / TENSORFOLD_CUDA_MEMORY_LIMIT_GB"
        }
        _ => return None,
    };
    Some(text.to_string())
}

/// The native prompt-cache hooks' snapshot bytes (`snap.bytes`).
/// Upstream: `liquid/cuda_native.zig:142  pub fn snap_bytes`.
#[must_use]
pub fn snap_bytes_hook(at: u32) -> u64 {
    snap_bytes(at as usize)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tensorfold_core::kv_pool;

    /// Mirrors `cuda_model.zig:340` "the admitted schedule: 13 conv, 6 full
    /// and 5 sliding layers; a page 6 MiB, a ring a chunk and a window".
    #[test]
    fn the_admitted_schedule_is_13_conv_6_full_and_5_sliding_with_a_6_mib_page_and_1280_ring() {
        assert_eq!(CONV_LAYERS, 13);
        assert_eq!(FULL_LAYERS, 6);
        assert_eq!(SLIDING_LAYERS, 5);
        assert_eq!(PAGE_ELEMS * 2, 6 << 20);
        assert_eq!(RING, 1280);
        assert_eq!(stream_bytes(1000), 2 * (6 << 20) + FIXED_BYTES);
        assert_eq!(SLOT_ELEMS * 2, 13 * 6 * 2048 * 2);
    }

    /// Mirrors `cuda_model.zig:350` "RoPE tables: full layers rotate 32 pairs
    /// at theta 1e6 over the full head dim, sliding ones all 64 at 1e4".
    #[test]
    fn rope_tables_rotate_32_pairs_full_and_all_64_sliding() {
        let full = inverse_frequencies(Rotary {
            theta: 1e6,
            partial: 0.5,
        });
        assert_eq!(full[0], 1.0);
        let want31 = 1.0 / 1e6f64.powf(62.0 / 128.0);
        assert!((f64::from(full[31]) - want31).abs() <= want31 * f64::from(f32::EPSILON));
        for &v in &full[32..] {
            assert_eq!(v, 0.0);
        }
        let sliding = inverse_frequencies(Rotary {
            theta: 1e4,
            partial: 1.0,
        });
        let want63 = 1.0 / 1e4f64.powf(126.0 / 128.0);
        assert!((f64::from(sliding[63]) - want63).abs() <= want63 * f64::from(f32::EPSILON));
    }

    /// Mirrors `cuda_model.zig:361` "the pool's layout: 12 KiB a token, a
    /// stream's conv states, rings and table row fixed".
    #[test]
    fn the_pools_layout_is_12_kib_a_token_with_conv_states_rings_and_table_row_fixed() {
        let m = HostModel {
            context: positions(32768),
            ..HostModel::default()
        };
        let l = m.layout();
        assert_eq!(l.page_bytes(), 6 << 20);
        assert_eq!(l.token_bytes, 12 << 10);
        let shape = l.shape();
        assert_eq!(shape.full.layers, FULL_LAYERS as u32);
        assert!(shape.named);
        assert_eq!(l.fixed_bytes, (FIXED_BYTES + 64 * 4) as u64);
        let p = kv_pool::plan(
            &l,
            &kv_pool::Budget {
                room: 20 << 30,
                engine: 0,
                lanes: 8,
                cache: 4 << 30,
                window: 32768 + 16,
                engine_paged: true,
                ..kv_pool::Budget::default()
            },
        )
        .unwrap();
        assert_eq!(p.lanes, 8);
        assert!(p.pages >= l.pages(32768 + 16));
    }

    /// Mirrors `cuda_model.zig:375` "leases map a slot's pages in position
    /// order; its reach ends at them; an id past the arena is refused".
    #[test]
    fn leases_map_a_slots_pages_in_position_order_and_refuse_bad_chains() {
        let mut m = HostModel {
            context: 4 * PAGE,
            slots: 2,
            pages: 16,
            ids: vec![0; 8],
            caps: vec![0; 2],
        };
        m.note(1, &[9, 3, 4], 0).unwrap();
        assert_eq!(&m.ids[4..7], &[9, 3, 4]);
        assert_eq!(m.caps[1], 3 * PAGE);
        assert_eq!(m.note(0, &[16], 0), Err(Error::BadChain));
        assert_eq!(m.note(0, &[1, 2, 3, 4, 5], 0), Err(Error::BadChain));
    }

    /// Mirrors `cuda_native.zig:59` "every refusal of its own is worded, the
    /// rest left to the server".
    #[test]
    fn every_refusal_of_its_own_is_worded_the_rest_left_to_the_server() {
        for e in [
            "PastContext",
            "NoFreeSlot",
            "NoDraftHead",
            "Lfm3TextOnly",
            "StructuresUnsupported",
            "NonFiniteLogits",
            "CapturedKernels",
            "UnsupportedLfm3Quantization",
            "UnsupportedLfm3Geometry",
            "ParallelPastRound",
            "ParallelPastMemory",
            "NoStreamFits",
        ] {
            assert!(explain(e).is_some(), "{e}");
        }
        assert!(explain("OutOfMemory").is_none());
    }

    /// Mirrors `cuda_native.zig:66` "the prompt cache's hooks compile against
    /// the store's vtable".
    #[test]
    fn the_prompt_cache_hooks_compile_against_the_stores_vtable() {
        let bytes: fn(u32) -> u64 = snap_bytes_hook;
        assert_eq!(snap_bytes(100), bytes(100));
    }
}
