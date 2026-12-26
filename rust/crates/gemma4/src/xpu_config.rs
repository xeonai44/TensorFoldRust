//! The XPU runner's view of the Gemma 4 E4B: the family's admitted geometry,
//! and the widths its kernels read.
//!
//! Port of `zig/src/families/gemma4/xpu_config.zig` (104 lines). The Level Zero
//! runner, kernels and buffers stay device-bound gaps.

use crate::config::{self, Config, Geometry, EPS, SOFTCAP, VOCAB};
use crate::widths::{Module, Width, GROUP};

/// The admitted E4B geometry (xpu_config.zig:7).
pub const GEO: Geometry = config::E4B;
pub const HIDDEN: usize = GEO.hidden;
pub const LAYERS: usize = GEO.layers;
pub const FF: usize = GEO.intermediate;
pub const HEADS: usize = GEO.query_heads;
pub const KV_HEADS: usize = GEO.sliding_kv_heads; // the global layers take the same count
pub const DIM_S: usize = config::SLIDING_DIM; // sliding layers' head
pub const DIM_G: usize = config::GLOBAL_DIM; // global layers' head
pub const WINDOW: usize = GEO.sliding_window;
/// The layers from here on read the K/V of an earlier one (xpu_config.zig:16
/// `cacheLayers()`).
pub const SHARED_FROM: usize = 24;
pub const PLE: usize = GEO.layer_input;
pub const PLE_ALL: usize = LAYERS * PLE;
pub const VOCAB_SIZE: usize = VOCAB;
pub const SOFTCAP_VALUE: f32 = SOFTCAP;
pub const EPS_VALUE: f32 = EPS;
/// Sliding K/V slots: the window plus a prefill block of 1024 (xpu_config.zig:22).
pub const RING: usize = 1536;

/// Whether `layer` is a global-attention layer (xpu_config.zig:24 `isGlobal`).
#[must_use]
pub fn is_global(layer: usize) -> bool {
    config::global(layer)
}

/// The physical K/V cache a layer reads: its own below [`SHARED_FROM`], else
/// the last layer of its type before it (xpu_config.zig:27 `kvSource`).
#[must_use]
pub fn kv_source(layer: usize) -> usize {
    config::cache_owner(layer, SHARED_FROM).expect("every E4B shared layer has a cache owner")
}

/// Why the XPU admission refused (xpu_config.zig:31 `Error`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    NotGemma4E4B,
    XpuWidthNotRead,
    Config(config::Error),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::NotGemma4E4B => f.write_str("NotGemma4E4B"),
            Error::XpuWidthNotRead => f.write_str("XpuWidthNotRead"),
            Error::Config(e) => e.fmt(f),
        }
    }
}

impl std::error::Error for Error {}

impl From<config::Error> for Error {
    fn from(e: config::Error) -> Self {
        Error::Config(e)
    }
}

/// The family's admission of `config.json`, then the widths the kernels read;
/// any other model is refused (xpu_config.zig:34 `admit`).
///
/// # Errors
/// The config refusal, [`Error::NotGemma4E4B`] for another geometry, or
/// [`Error::XpuWidthNotRead`] for a width the XPU kernels do not read.
pub fn admit(bytes: &[u8]) -> Result<Config, Error> {
    let c = config::parse(bytes)?;
    if c.geo.name != GEO.name {
        return Err(Error::NotGemma4E4B);
    }
    let w = &c.widths;
    if !four(w.embed) || !four(w.layer_table.ok_or(Error::XpuWidthNotRead)?) {
        return Err(Error::XpuWidthNotRead);
    }
    if let Some(p) = w.model_project {
        if !four(p) {
            return Err(Error::XpuWidthNotRead); // null: BF16, read by the dense kernel
        }
    }
    for i in 0..LAYERS {
        if let Some(g) = w.layer_gate[i] {
            if !four(g) {
                return Err(Error::XpuWidthNotRead);
            }
        }
        if let Some(p) = w.layer_project[i] {
            if !four(p) {
                return Err(Error::XpuWidthNotRead);
            }
        }
        for m in [Module::Gate, Module::Up, Module::Down] {
            if !four(w.of(i, m)) {
                return Err(Error::XpuWidthNotRead);
            }
        }
        // attention at 4 or 8 bits (an entry of the quantization table); q, k
        // and v are one fused projection
        let q = w.of(i, Module::Q);
        if !attention(q) || !attention(w.of(i, Module::O)) {
            return Err(Error::XpuWidthNotRead);
        }
        if i < SHARED_FROM {
            for m in [Module::K, Module::V] {
                if w.of(i, m) != q {
                    return Err(Error::XpuWidthNotRead);
                }
            }
        }
    }
    Ok(c)
}

fn four(w: Width) -> bool {
    w.bits == 4 && w.group == GROUP
}

fn attention(w: Width) -> bool {
    (w.bits == 4 || w.bits == 8) && w.group == GROUP
}

#[cfg(test)]
mod tests {
    use super::*;

    const FIXTURE: &str = include_str!("../tests/fixtures/config_e4b.json");
    const FIXTURE_31B: &str = include_str!("../tests/fixtures/config.json");
    const EIGHT: &str = "{\"bits\": 8, \"group_size\": 64, \"mode\": \"affine\"}";

    /// The fixture with `entries` added to both of its quantization tables
    /// (xpu_config.zig:64 `withEntries`).
    fn with_entries(entries: &str) -> String {
        let to = format!("\"mode\": \"affine\", {entries}");
        FIXTURE.replace("\"mode\": \"affine\"", &to)
    }

    fn expect_admitted(entries: &str) {
        let bytes = with_entries(entries);
        admit(bytes.as_bytes()).unwrap();
    }

    fn expect_refused(entries: &str, want: Error) {
        let bytes = with_entries(entries);
        assert_eq!(admit(bytes.as_bytes()).err(), Some(want), "{entries}");
    }

    const LM: &str = "\"language_model.model.";

    /// Mirrors xpu_config.zig:84: the E4B's config is admitted, with attention
    /// at 8 bits and the per-layer linears in BF16.
    #[test]
    fn the_e4bs_config_is_admitted_with_attention_at_8_bits_and_the_per_layer_linears_in_bf16() {
        admit(FIXTURE.as_bytes()).unwrap();
        expect_admitted(&format!(
            "{LM}layers.3.self_attn.q_proj\": {EIGHT}, {LM}layers.3.self_attn.k_proj\": {EIGHT}, {LM}layers.3.self_attn.v_proj\": {EIGHT}, {LM}layers.3.self_attn.o_proj\": {EIGHT}"
        ));
        expect_admitted(&format!("{LM}layers.30.self_attn.q_proj\": {EIGHT}")); // a layer that reads an earlier cache has no k or v
        expect_admitted(&format!(
            "{LM}per_layer_model_projection\": false, {LM}layers.2.per_layer_input_gate\": false"
        ));
        assert_eq!(SHARED_FROM, GEO.cache_layers());
        assert_eq!(kv_source(24), 22);
        assert_eq!(kv_source(29), 23);
        assert!(is_global(5) && !is_global(1));
    }

    /// Mirrors xpu_config.zig:92: widths the kernels do not read are refused
    /// by name.
    #[test]
    fn widths_the_kernels_do_not_read_are_refused_by_name() {
        expect_refused(&format!("{LM}embed_tokens\": {EIGHT}"), Error::XpuWidthNotRead);
        expect_refused(&format!("{LM}embed_tokens_per_layer\": {EIGHT}"), Error::XpuWidthNotRead);
        expect_refused(&format!("{LM}embed_tokens_per_layer\": false"), Error::XpuWidthNotRead);
        expect_refused(&format!("{LM}layers.0.mlp.up_proj\": {EIGHT}"), Error::XpuWidthNotRead);
        expect_refused(&format!("{LM}layers.4.per_layer_projection\": {EIGHT}"), Error::XpuWidthNotRead);
        expect_refused(&format!("{LM}layers.3.self_attn.q_proj\": {EIGHT}"), Error::XpuWidthNotRead); // fused with k and v
        expect_refused(
            &format!("{LM}layers.3.self_attn.o_proj\": {{\"bits\": 6, \"group_size\": 64, \"mode\": \"affine\"}}"),
            Error::XpuWidthNotRead,
        );
    }

    /// Mirrors xpu_config.zig:102: another Gemma 4 size is not the E4B.
    #[test]
    fn another_gemma_4_size_is_not_the_e4b() {
        assert_eq!(admit(FIXTURE_31B.as_bytes()).err(), Some(Error::NotGemma4E4B));
    }
}
