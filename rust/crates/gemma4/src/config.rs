//! Admission for Gemma 4 MLX affine checkpoints (31B, 12B and E4B): pinned
//! geometries and widths, each refusal named.
//!
//! Port of `families/gemma4/config.zig:4-63, 111-113` (the constants, the
//! geometry record and the three admitted models). The quantization table and
//! the parse follow.

/// The vocabulary every admitted model shares (config.zig:5).
pub const VOCAB: usize = 262144;
/// The sliding layers' head dim (config.zig:6).
pub const SLIDING_DIM: usize = 256;
/// The global layers' head dim (config.zig:7).
pub const GLOBAL_DIM: usize = 512;
/// The sliding window (config.zig:8).
pub const WINDOW: usize = 1024;
pub const EPS: f32 = 1e-6;
pub const SOFTCAP: f32 = 30.0;
pub const SLIDING_THETA: f64 = 10000.0;
pub const GLOBAL_THETA: f64 = 1000000.0;
/// Pairs the global layers' proportional RoPE rotates: partial_rotary_factor
/// 0.25 of 512 dims, in pairs (config.zig:14).
pub const GLOBAL_ROTATED: usize = 64;

/// Layers an admitted geometry has at most: the size of per-layer arrays
/// (config.zig:59).
pub const MAX_LAYERS: usize = 60;

/// Whether layer `index` is a global-attention one (config.zig:111).
pub fn global(index: usize) -> bool {
    index % 6 == 5
}

/// A model's sizes; everything else (head dims, vocab, RoPE) is the same in
/// each admitted one (config.zig:17 Geometry).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Geometry {
    pub name: &'static str,
    pub hidden: usize,
    pub layers: usize,
    pub intermediate: usize,
    pub query_heads: usize,
    pub sliding_kv_heads: usize,
    pub global_kv_heads: usize,
    pub sliding_window: usize,
    /// The E-series' per-layer input width (0: none).
    pub layer_input: usize,
    /// The trailing layers that read an earlier layer's cache.
    pub shared_layers: usize,
    /// Whether global layers have no v_proj (their values are their keys).
    pub keys_are_values: bool,
}

impl Geometry {
    /// The field defaults of a geometry record (config.zig:26-35).
    pub const DEFAULT: Geometry = Geometry {
        name: "",
        hidden: 0,
        layers: 0,
        intermediate: 0,
        query_heads: 0,
        sliding_kv_heads: 0,
        global_kv_heads: 0,
        sliding_window: WINDOW,
        layer_input: 0,
        shared_layers: 0,
        keys_are_values: true,
    };

    /// Whether this is the 12B's unified checkpoint: its image input is the
    /// patch embedder, not the 31B's tower (config.zig:37).
    pub fn unified(&self) -> bool {
        self.name == UNIFIED12B.name
    }

    /// The layers that own a cache (the first ones; the trailing
    /// `shared_layers` read [`cache_owner`]'s).
    pub fn cache_layers(&self) -> usize {
        self.layers - self.shared_layers
    }

    /// Layer `index`'s key heads (config.zig:47).
    pub fn kv_heads(&self, index: usize) -> usize {
        if global(index) {
            self.global_kv_heads
        } else {
            self.sliding_kv_heads
        }
    }

    /// The widest q a layer writes: every query head at the global head dim
    /// (config.zig:52).
    pub fn query_width(&self) -> usize {
        self.query_heads * GLOBAL_DIM
    }

    /// The widest k (or v) a layer writes, of a sliding and a global layer
    /// (config.zig:57).
    pub fn kv_width(&self) -> usize {
        (self.sliding_kv_heads * SLIDING_DIM).max(self.global_kv_heads * GLOBAL_DIM)
    }
}

/// Gemma 4 31B (model_type gemma4) (config.zig:66).
pub const DENSE31B: Geometry = Geometry {
    name: "31B",
    hidden: 5376,
    layers: 60,
    intermediate: 21504,
    query_heads: 32,
    sliding_kv_heads: 16,
    global_kv_heads: 4,
    ..Geometry::DEFAULT
};

/// Gemma 4 12B's text model (config.zig:68).
pub const UNIFIED12B: Geometry = Geometry {
    name: "12B",
    hidden: 3840,
    layers: 48,
    intermediate: 15360,
    query_heads: 16,
    sliding_kv_heads: 8,
    global_kv_heads: 1,
    ..Geometry::DEFAULT
};

/// Gemma 4 E4B (per-layer inputs and 18 layers reading an earlier cache)
/// (config.zig:70).
pub const E4B: Geometry = Geometry {
    name: "E4B",
    hidden: 2560,
    layers: 42,
    intermediate: 10240,
    query_heads: 8,
    sliding_kv_heads: 2,
    global_kv_heads: 2,
    sliding_window: 512,
    layer_input: 256,
    shared_layers: 18,
    keys_are_values: false,
};

#[cfg(test)]
mod tests {
    use super::*;

    /// Every admitted geometry fits the per-layer arrays (config.zig:62's
    /// comptime assert).
    #[test]
    fn every_geometry_fits_the_per_layer_arrays() {
        for g in [DENSE31B, UNIFIED12B, E4B] {
            assert!(g.layers <= MAX_LAYERS, "{}", g.name);
        }
    }

    /// The globals are every sixth layer from the fifth, the cache owners the
    /// leading ones, and the widths the head dims' widest (config.zig:37-57).
    #[test]
    fn the_geometry_derives_its_layers_and_widths() {
        assert!(!global(0) && !global(4) && global(5) && global(11));
        assert_eq!(E4B.cache_layers(), 42 - 18);
        assert_eq!(DENSE31B.cache_layers(), 60);
        assert_eq!(DENSE31B.kv_heads(0), 16);
        assert_eq!(DENSE31B.kv_heads(5), 4);
        assert_eq!(DENSE31B.query_width(), 32 * 512);
        assert_eq!(DENSE31B.kv_width(), 16 * 256);
        assert!(UNIFIED12B.unified());
        assert!(!DENSE31B.unified());
        const _: () = assert!(DENSE31B.keys_are_values && !E4B.keys_are_values);
    }
}
