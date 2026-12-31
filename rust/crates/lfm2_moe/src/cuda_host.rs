//! LFM2.5-24B-A2B's CUDA host planning: 512-position KV pages, each slot's
//! conv states, the paged pool layout, RoPE inverse frequencies, page-table
//! mapping, snapshot page accounting and native refusal wording.
//!
//! Host subset of `zig/src/families/lfm2_moe/cuda_model.zig` (352 lines,
//! three inline tests), `cuda_native.zig` (92 lines, three inline tests) and
//! the `liquid` snapshot page-rounding formula (`liquid/cuda_snap.zig`).
//! Device allocations, kernels, CUDA streams/events and uploads stay
//! device-bound; this host port samples ordering through the `note` table write.

use tensorfold_core::kv_groups::{Group, Kind};
use tensorfold_core::kv_pool::{self, Layout};
use tensorfold_core::rope_freq;

use crate::config::{Config, HEAD_DIM, HIDDEN, KV_HEADS, LAYERS};

/// Positions a key/value page holds (`cuda_kernels.zig:15  pub const page`).
pub const PAGE: usize = 512;
/// Rows a prompt chunk takes (`cuda_model.zig:12  pub const prompt_rows`).
pub const PROMPT_ROWS: usize = 1024;
/// Rows a round of windows takes over every stream.
/// Upstream: `cuda_model.zig:14  pub const round_rows`.
pub const ROUND_ROWS: usize = 128;
/// Conv layers (every layer that is not attention).
/// Upstream: `cuda_model.zig:16  pub const conv_layers`.
pub const CONV_LAYERS: usize = 30;
/// Attention layers of the admitted geometry.
/// Upstream: `cuda_model.zig:17  pub const attention_layers`.
pub const ATTENTION_LAYERS: usize = LAYERS - CONV_LAYERS;
/// The layers whose keys and values live in pages.
/// Upstream: `cuda_model.zig:19  pub const paged_layers`.
pub const PAGED_LAYERS: usize = ATTENTION_LAYERS;
/// Elements a KV row holds (8 heads of 64).
/// Upstream: `cuda_model.zig:21  pub const kv_width`.
pub const KV_WIDTH: usize = KV_HEADS * HEAD_DIM;
/// Elements a page holds over every attention layer's keys and values.
/// Upstream: `cuda_model.zig:22  pub const page_elems`.
pub const PAGE_ELEMS: usize = ATTENTION_LAYERS * 2 * PAGE * KV_WIDTH;
/// Elements a slot's conv states hold: two Bx rows a conv layer.
/// Upstream: `cuda_model.zig:24  pub const slot_elems`.
pub const SLOT_ELEMS: usize = CONV_LAYERS * 2 * HIDDEN;
/// Marks a prompt chunk taps; one more ends it.
/// Upstream: `cuda_model.zig:26  pub const max_taps`.
pub const MAX_TAPS: usize = 4;
/// A snapshot page: the unit the prompt-cache budget is cut into.
/// Upstream: `liquid/cuda_snap.zig:8  pub const page`.
pub const SNAP_PAGE: usize = 2 << 20;
/// A slot's fixed bytes outside its pages (its conv states).
/// Upstream: `cuda_model.zig:95  pub const fixed_bytes = slot_elems * 2`.
pub const FIXED_BYTES: usize = SLOT_ELEMS * 2;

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
/// Upstream: `cuda_model.zig:89  pub fn positions`.
#[must_use]
pub fn positions(context: usize) -> usize {
    // Upstream `(context + kern.page - 1) / kern.page * kern.page`.
    context.div_ceil(PAGE).saturating_mul(PAGE)
}

/// Bytes one stream's caches take at `context` positions: its pages and its
/// conv states.
/// Upstream: `cuda_model.zig:85  pub fn streamBytes`.
#[must_use]
pub fn stream_bytes(context: usize) -> usize {
    positions(context) / PAGE * PAGE_ELEMS * 2 + SLOT_ELEMS * 2
}

/// What the host's pool plans for a model at `context_positions`: a stream's
/// conv states and table row, a token its rows of the ten layers.
/// Upstream: `cuda_model.zig:101  pub fn layout`.
#[must_use]
pub fn layout(context_positions: usize) -> Layout {
    let per_slot = context_positions / PAGE;
    Layout::of_rows(
        Group {
            kind: Kind::Full,
            row: (KV_WIDTH * 2 * 2) as u64,
            layers: ATTENTION_LAYERS as u32,
        },
        PAGE as u32,
        (SLOT_ELEMS * 2 + per_slot * 4) as u64,
        0,
    )
}

/// RoPE's inverse frequencies as torch's float32 rows: `1 / theta^(2i/64)`.
/// Upstream: `cuda_model.zig:119  pub fn inverseFrequencies`.
#[must_use]
pub fn inverse_frequencies(theta: f32) -> [f32; HEAD_DIM / 2] {
    let mut out = [0f32; HEAD_DIM / 2];
    rope_freq::inverse_frequencies(f64::from(theta), HEAD_DIM, &mut out);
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
    /// Upstream: `cuda_model.zig:81  pub fn perSlot`.
    #[must_use]
    pub fn per_slot(&self) -> usize {
        self.context / PAGE
    }

    /// What the host's pool plans: a stream's conv states and table row, a
    /// token its rows of the ten layers.
    /// Upstream: `cuda_model.zig:101  pub fn layout`.
    #[must_use]
    pub fn layout(&self) -> Layout {
        layout(self.context)
    }

    /// `mapPages` on the host: the table's copy and the slot's reach; the
    /// entry its device copy starts at.
    /// Upstream: `cuda_model.zig:177  fn note`.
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

impl kv_pool::Table for HostModel {
    fn write(&mut self, ids: &[u32], from: usize) -> Result<(), Box<dyn std::error::Error>> {
        // Upstream's `Rec.write` calls `m.note(1, got[from..], from)`.
        self.note(1, &ids[from..], from).map(|_| ())?;
        Ok(())
    }
}

/// The family's declared model type (`cuda_native.zig:19`).
pub const MODEL_TYPE: &str = "lfm2_moe";
/// Formats this CUDA entry reads (`cuda_native.zig:20`).
pub const FORMATS: [&str; 1] = ["mlx-q4g64"];
/// Default context (`cuda_native.zig:21`).
pub const DEFAULT_CONTEXT: i64 = 32768;
/// Maximum segments (`cuda_native.zig:22`).
pub const MAX_SEGMENTS: u32 = 1;
/// Cut-invariant prefill offers request-start snapshots.
pub const SNAP_CUT_INVARIANT: bool = true;
/// Open refusals are worded (`cuda_native.zig:25`).
pub const EXPLAINS_OPEN: bool = true;
pub const PROMPT_ROWS_NATIVE: u32 = PROMPT_ROWS as u32;
pub const SNAP_LOOKAHEAD: u32 = 0;
pub const WINDOW_ROWS_NATIVE: u32 = 16;

/// Why the admitted layer pattern was refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LayerError {
    UnsupportedLfmGeometry,
}

impl std::fmt::Display for LayerError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("UnsupportedLfmGeometry")
    }
}

impl std::error::Error for LayerError {}

/// The attention layers the kernels' page arena holds: the admitted 10 of 40.
/// Upstream: `cuda_native.zig:46  fn checkLayers`.
///
/// # Errors
/// [`LayerError::UnsupportedLfmGeometry`] when the attention count is not 10.
pub fn check_layers(config: &Config) -> Result<(), LayerError> {
    let n = config.attention.iter().filter(|&&a| a).count();
    if n != ATTENTION_LAYERS {
        return Err(LayerError::UnsupportedLfmGeometry);
    }
    Ok(())
}

/// The server's explanation of a refusal from this family, or `None`.
/// Upstream: `cuda_native.zig:52  pub fn explain`.
#[must_use]
pub fn explain(err: &str) -> Option<String> {
    let text = match err {
        "PastContext" => {
            "the prompt and its reply exceed this server's context window: shorten it or lower max_tokens"
        }
        "NoFreeSlot" => "every stream's caches are in use: retry once another request ends",
        "NoDraftHead" => {
            "LFM2.5-24B-A2B on CUDA has no draft head: it drafts from the prompt's own text"
        }
        "LfmTextOnly" => "LFM2.5-24B-A2B is a text model: this request has images",
        "StructuresUnsupported" => "structured output is not built for LFM2.5-24B-A2B on CUDA yet",
        "NonFiniteLogits" => {
            "the model's logits went non-finite at this row: the request is stopped rather than answered from them"
        }
        "CapturedKernels" => {
            "LFM2.5-24B-A2B runs on the engine's own kernels: unset TENSORFOLD_CUDA_KERNELS"
        }
        "UnsupportedLfmQuantization" => {
            "LFM2.5-24B-A2B on CUDA reads MLX affine 4-bit checkpoints in groups of 64 (the embedding at 4, 6 or 8 bits): the 6- and 8-bit exports are served on Metal"
        }
        "UnsupportedLfmGeometry" | "UnsupportedLfmConfig" | "UnsupportedLfmRotary" => {
            "this lfm2_moe checkpoint's geometry is not LFM2.5-24B-A2B's, which this engine serves"
        }
        "ParallelPastRound" => {
            return Some(format!(
                "--parallel: LFM2.5-24B-A2B on CUDA holds at most {ROUND_ROWS} streams (a round's rows): serve --parallel {ROUND_ROWS} or fewer, or auto"
            ));
        }
        "ParallelPastMemory" => {
            "--parallel: the CUDA memory budget fits fewer LFM2.5-24B-A2B streams than asked (each stream's caches are allocated at load): lower --parallel or --context, serve --parallel auto, or adjust TENSORFOLD_MEMORY_RESERVE_GIB / TENSORFOLD_CUDA_MEMORY_LIMIT_GB"
        }
        "NoStreamFits" => {
            "the CUDA memory budget fits no LFM2.5-24B-A2B stream after the weights: lower --context, free device memory, or adjust TENSORFOLD_MEMORY_RESERVE_GIB / TENSORFOLD_CUDA_MEMORY_LIMIT_GB"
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
    use crate::config::FIXTURE;

    /// Mirrors `cuda_model.zig:297` "a page holds 512 positions of the ten
    /// attention layers' keys and values: 10 MiB".
    #[test]
    fn a_page_holds_512_positions_of_the_ten_attention_layers_keys_and_values() {
        assert_eq!(PAGE_ELEMS * 2, 10 << 20);
        assert_eq!(stream_bytes(1537), 4 * (10 << 20) + SLOT_ELEMS * 2);
        assert_eq!(positions(1537), 2048);
        let inv = inverse_frequencies(1e7);
        assert_eq!(inv[0], 1.0);
        assert!((inv[31] - (1.0 / 1e7f64.powf(62.0 / 64.0)) as f32).abs() < 1e-12);
    }

    /// Mirrors `cuda_model.zig:306` "the pool's layout: 20 KiB a token, a
    /// stream's conv states and table row fixed, no snapshot slots".
    #[test]
    fn the_pools_layout_is_20_kib_a_token_with_fixed_conv_states_and_table_row() {
        let m = HostModel {
            context: positions(32768),
            ..HostModel::default()
        };
        let l = m.layout();
        assert_eq!(l.page_bytes(), 10 << 20);
        assert_eq!(l.token_bytes, 20 << 10);
        let shape = l.shape();
        assert_eq!(shape.full.layers, ATTENTION_LAYERS as u32);
        assert!(shape.named);
        assert_eq!(l.fixed_bytes, (SLOT_ELEMS * 2 + 64 * 4) as u64);
        let p = kv_pool::plan(
            &l,
            &kv_pool::Budget {
                room: 40 << 30,
                engine: 0,
                lanes: 8,
                cache: 16 << 30,
                window: 32768 + 16,
                engine_paged: true,
                ..kv_pool::Budget::default()
            },
        )
        .unwrap();
        assert_eq!(p.lanes, 8);
        assert_eq!(p.snaps, 0);
        assert!(
            p.pages * l.page_bytes() as usize + p.copied as usize + 7 * l.fixed_bytes as usize
                <= 40 << 30
        );
        assert!(p.pages >= l.pages(32768 + 16));
    }

    /// Mirrors `cuda_model.zig:323` "leases map a slot's pages in position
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
        let mut pool = kv_pool::Pool::init(16, (PAGE_ELEMS * 2) as u64);
        let mut lease = kv_pool::Lease::default();
        pool.promise(&mut lease, 3).unwrap();
        pool.cover(&mut lease, 3, Some(&mut m)).unwrap();
        assert_eq!(&lease.ids, &m.ids[4..7]);
        assert_eq!(m.caps[1], 3 * PAGE);
        assert_eq!(pool.available(), 13);
        pool.finish(&mut lease);
        assert!(pool.idle() && pool.available() == 16);
        assert_eq!(m.note(0, &[16], 0), Err(Error::BadChain));
        assert_eq!(m.note(0, &[1, 2, 3, 4, 5], 0), Err(Error::BadChain));
    }

    /// Mirrors `cuda_native.zig:70` "every refusal of its own is worded, the
    /// rest left to the server".
    #[test]
    fn every_refusal_of_its_own_is_worded_the_rest_left_to_the_server() {
        for e in [
            "PastContext",
            "NoFreeSlot",
            "NoDraftHead",
            "LfmTextOnly",
            "StructuresUnsupported",
            "NonFiniteLogits",
            "CapturedKernels",
            "UnsupportedLfmQuantization",
            "UnsupportedLfmGeometry",
            "ParallelPastRound",
            "ParallelPastMemory",
            "NoStreamFits",
        ] {
            assert!(explain(e).is_some(), "{e}");
        }
        assert!(explain("OutOfMemory").is_none());
    }

    /// Mirrors `cuda_native.zig:77` "the admitted layer pattern has the
    /// arena's ten attention layers".
    #[test]
    fn the_admitted_layer_pattern_has_the_arenas_ten_attention_layers() {
        let mut config = crate::config::parse(FIXTURE).unwrap();
        check_layers(&config).unwrap();
        config.attention[0] = true;
        assert_eq!(
            check_layers(&config),
            Err(LayerError::UnsupportedLfmGeometry)
        );
    }

    /// Mirrors `cuda_native.zig:84` "the prompt cache's hooks compile against
    /// the store's vtable".
    #[test]
    fn the_prompt_cache_hooks_compile_against_the_stores_vtable() {
        let bytes: fn(u32) -> u64 = snap_bytes_hook;
        assert_eq!(snap_bytes(100), bytes(100));
    }
}
