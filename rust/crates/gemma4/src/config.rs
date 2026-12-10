//! Admission for Gemma 4 MLX affine checkpoints (31B, 12B and E4B): pinned
//! geometries and widths, each refusal named.
//!
//! Port of `families/gemma4/config.zig` (530 lines).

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

/// The config's refusals (config.zig:72 Error).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadGemmaConfig,
    BadGemmaContext,
    BadGemmaEos,
    GemmaMoeNotServed,
    GemmaUnifiedNotServed,
    GemmaPerLayerInputsNotServed,
    GemmaSharedKvNotServed,
    GemmaKeysNotValues,
    UnsupportedGemmaGeometry,
    UnsupportedGemmaRotary,
    UnsupportedGemmaQuantization,
    GemmaWidthNotRead,
    GemmaModuleUnquantized,
    Json,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::BadGemmaConfig => "BadGemmaConfig",
            Error::BadGemmaContext => "BadGemmaContext",
            Error::BadGemmaEos => "BadGemmaEos",
            Error::GemmaMoeNotServed => "GemmaMoeNotServed",
            Error::GemmaUnifiedNotServed => "GemmaUnifiedNotServed",
            Error::GemmaPerLayerInputsNotServed => "GemmaPerLayerInputsNotServed",
            Error::GemmaSharedKvNotServed => "GemmaSharedKvNotServed",
            Error::GemmaKeysNotValues => "GemmaKeysNotValues",
            Error::UnsupportedGemmaGeometry => "UnsupportedGemmaGeometry",
            Error::UnsupportedGemmaRotary => "UnsupportedGemmaRotary",
            Error::UnsupportedGemmaQuantization => "UnsupportedGemmaQuantization",
            Error::GemmaWidthNotRead => "GemmaWidthNotRead",
            Error::GemmaModuleUnquantized => "GemmaModuleUnquantized",
            Error::Json => "Json",
        })
    }
}

impl std::error::Error for Error {}

impl From<crate::widths::Error> for Error {
    fn from(e: crate::widths::Error) -> Self {
        match e {
            crate::widths::Error::UnsupportedGemmaQuantization => {
                Error::UnsupportedGemmaQuantization
            }
            crate::widths::Error::GemmaWidthNotRead => Error::GemmaWidthNotRead,
            crate::widths::Error::GemmaModuleUnquantized => Error::GemmaModuleUnquantized,
        }
    }
}

/// An admitted checkpoint's geometry, widths and context
/// (config.zig:86 Config).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Config {
    pub geo: Geometry,
    /// Each linear's MLX affine width (the config's quantization table).
    pub widths: crate::widths::Widths,
    pub context: usize,
    pub eos: [u32; 4],
    pub eos_count: usize,
}

impl Config {
    /// The config of the checkpoint directory `dir` (config.zig:94 read).
    ///
    /// # Errors
    /// The file's read or the config's refusal.
    pub fn read(dir: &std::path::Path) -> Result<Config, Error> {
        let bytes = std::fs::read(dir.join("config.json")).map_err(|_| Error::BadGemmaConfig)?;
        parse(&bytes)
    }

    /// The refusal of a backend that computes neither per-layer inputs nor
    /// shared caches, before it loads a weight (config.zig:103 requireDense).
    ///
    /// # Errors
    /// Each of the three E-series needs by name.
    pub fn require_dense(&self) -> Result<(), Error> {
        if self.geo.layer_input != 0 {
            return Err(Error::GemmaPerLayerInputsNotServed);
        }
        if self.geo.shared_layers != 0 {
            return Err(Error::GemmaSharedKvNotServed);
        }
        if !self.geo.keys_are_values {
            return Err(Error::GemmaKeysNotValues);
        }
        Ok(())
    }
}

/// The layer whose cache `index` reads when the layers from `first_shared` on
/// share: the last of its kind before them (config.zig:116 cacheOwner).
pub fn cache_owner(index: usize, first_shared: usize) -> Option<usize> {
    if index < first_shared {
        return Some(index);
    }
    let mut j = first_shared;
    while j > 0 {
        if global(j - 1) == global(index) {
            return Some(j - 1);
        }
        j -= 1;
    }
    None
}

/// A layer's head dim (config.zig:126 headDim).
pub fn head_dim(index: usize) -> usize {
    if global(index) {
        GLOBAL_DIM
    } else {
        SLIDING_DIM
    }
}

/// RoPE inverse frequencies for a layer kind, as f32 `[dim / 2]`: zero for the
/// pairs proportional RoPE leaves alone (config.zig:131 inverseFrequencies).
pub fn inverse_frequencies(is_global: bool, out: &mut [f32]) {
    let dim: f64 = if is_global {
        GLOBAL_DIM as f64
    } else {
        SLIDING_DIM as f64
    };
    let theta = if is_global {
        GLOBAL_THETA
    } else {
        SLIDING_THETA
    };
    for (i, f) in out.iter_mut().enumerate() {
        let rotated = !is_global || i < GLOBAL_ROTATED;
        *f = if rotated {
            (1.0 / theta.powf(2.0 * i as f64 / dim)) as f32
        } else {
            0.0
        };
    }
}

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

use serde_json::{Map, Value};

fn object(v: &Value) -> Result<&Map<String, Value>, Error> {
    v.as_object().ok_or(Error::BadGemmaConfig)
}

fn field<'a>(o: &'a Map<String, Value>, key: &str) -> Result<&'a Value, Error> {
    o.get(key).ok_or(Error::BadGemmaConfig)
}

fn number(v: &Value) -> Result<f64, Error> {
    v.as_f64().ok_or(Error::BadGemmaConfig)
}

fn integer(o: &Map<String, Value>, key: &str) -> Result<i64, Error> {
    field(o, key)?.as_i64().ok_or(Error::BadGemmaConfig)
}

fn optional_int(o: &Map<String, Value>, key: &str) -> i64 {
    o.get(key).and_then(Value::as_i64).unwrap_or(0)
}

/// The E-series keys against each other: both per-layer input sizes set, and
/// every shared layer has an owner to read (config.zig:167 eSeries).
fn e_series(text: &Map<String, Value>, layers: i64) -> Result<(), Error> {
    let shared = optional_int(text, "num_kv_shared_layers");
    if optional_int(text, "hidden_size_per_layer_input") <= 0
        || optional_int(text, "vocab_size_per_layer_input") <= 0
    {
        return Err(Error::BadGemmaConfig);
    }
    if layers < 1 || layers > MAX_LAYERS as i64 || shared < 0 || shared >= layers {
        return Err(Error::BadGemmaConfig);
    }
    let first = (layers - shared) as usize;
    for i in first..layers as usize {
        if cache_owner(i, first).is_none() {
            return Err(Error::BadGemmaConfig);
        }
    }
    Ok(())
}

fn is_string(v: Option<&Value>, expected: &str) -> bool {
    v.and_then(Value::as_str) == Some(expected)
}

fn is_true(o: &Map<String, Value>, key: &str) -> bool {
    o.get(key).and_then(Value::as_bool) == Some(true)
}

/// The widths of `quantization`, and of `quantization_config` when present,
/// which must name the same ones (config.zig:186 quantization).
fn quantization(root: &Map<String, Value>, geo: &Geometry) -> Result<crate::widths::Widths, Error> {
    let layer_input = geo.layer_input != 0;
    let values = !geo.keys_are_values;
    let w = crate::widths::read(
        object(
            root.get("quantization")
                .ok_or(Error::UnsupportedGemmaQuantization)?,
        )?,
        geo.layers,
        layer_input,
        values,
    )?;
    if let Some(q) = root.get("quantization_config") {
        if w != crate::widths::read(object(q)?, geo.layers, layer_input, values)? {
            return Err(Error::UnsupportedGemmaQuantization);
        }
    }
    Ok(w)
}

fn rope(
    o: &Map<String, Value>,
    kind: &str,
    kind_type: &str,
    theta: f64,
    partial: Option<f64>,
) -> Result<(), Error> {
    let r = object(field(o, kind)?)?;
    if !is_string(r.get("rope_type"), kind_type) {
        return Err(Error::UnsupportedGemmaRotary);
    }
    if number(field(r, "rope_theta")?)? != theta {
        return Err(Error::UnsupportedGemmaRotary);
    }
    if let Some(p) = partial
        && number(field(r, "partial_rotary_factor")?)? != p
    {
        return Err(Error::UnsupportedGemmaRotary);
    }
    Ok(())
}

fn eos_ids(v: &Value, c: &mut Config) -> Result<(), Error> {
    match v {
        Value::Number(n) => {
            let i = n.as_i64().ok_or(Error::BadGemmaEos)?;
            if i < 0 || i >= VOCAB as i64 {
                return Err(Error::BadGemmaEos);
            }
            if c.eos_count < c.eos.len() {
                c.eos[c.eos_count] = i as u32;
                c.eos_count += 1;
            }
            Ok(())
        }
        Value::Array(items) => {
            for x in items {
                eos_ids(x, c)?;
            }
            Ok(())
        }
        _ => Err(Error::BadGemmaEos),
    }
}

/// Reads gemma4's config.json (config.zig:217 parse).
///
/// # Errors
/// Any named refusal of the geometry, rotary, quantization, context or end
/// ids.
pub fn parse(bytes: &[u8]) -> Result<Config, Error> {
    let root: Value = serde_json::from_slice(bytes).map_err(|_| Error::Json)?;
    let root = object(&root)?;
    let unified = is_string(root.get("model_type"), "gemma4_unified");
    if !unified && !is_string(root.get("model_type"), "gemma4") {
        return Err(Error::BadGemmaConfig);
    }
    let text = object(field(root, "text_config")?)?;
    if unified && !is_string(text.get("model_type"), "gemma4_unified_text") {
        return Err(Error::GemmaUnifiedNotServed);
    }
    let e_series_shape = !unified
        && (optional_int(text, "hidden_size_per_layer_input") != 0
            || optional_int(text, "num_kv_shared_layers") != 0
            || !is_true(text, "attention_k_eq_v"));
    let geo = if unified {
        UNIFIED12B
    } else if e_series_shape {
        E4B
    } else {
        DENSE31B
    };
    if is_true(text, "enable_moe_block") {
        return Err(Error::GemmaMoeNotServed);
    }
    if e_series_shape {
        e_series(text, integer(text, "num_hidden_layers")?)?;
    }
    if is_true(text, "attention_k_eq_v") != geo.keys_are_values {
        return Err(Error::UnsupportedGemmaGeometry);
    }
    if is_true(text, "use_double_wide_mlp") || is_true(text, "attention_bias") {
        return Err(Error::UnsupportedGemmaGeometry);
    }
    if !is_string(text.get("hidden_activation"), "gelu_pytorch_tanh") {
        return Err(Error::UnsupportedGemmaGeometry);
    }
    if !is_true(text, "tie_word_embeddings") {
        return Err(Error::UnsupportedGemmaGeometry);
    }
    for (key, want) in [
        ("hidden_size", geo.hidden),
        ("vocab_size", VOCAB),
        ("num_hidden_layers", geo.layers),
        ("intermediate_size", geo.intermediate),
        ("num_attention_heads", geo.query_heads),
        ("num_key_value_heads", geo.sliding_kv_heads),
        ("head_dim", SLIDING_DIM),
        ("global_head_dim", GLOBAL_DIM),
        ("sliding_window", geo.sliding_window),
    ] {
        if integer(text, key)? != want as i64 {
            return Err(Error::UnsupportedGemmaGeometry);
        }
    }
    if optional_int(text, "hidden_size_per_layer_input") != geo.layer_input as i64 {
        return Err(Error::UnsupportedGemmaGeometry);
    }
    if optional_int(text, "num_kv_shared_layers") != geo.shared_layers as i64 {
        return Err(Error::UnsupportedGemmaGeometry);
    }
    if e_series_shape {
        if integer(text, "vocab_size_per_layer_input")? != VOCAB as i64 {
            return Err(Error::UnsupportedGemmaGeometry);
        }
        // E-series global layers take num_key_value_heads
        if let Some(heads) = text.get("num_global_key_value_heads")
            && !heads.is_null()
            && heads.as_i64() != Some(geo.global_kv_heads as i64)
        {
            return Err(Error::UnsupportedGemmaGeometry);
        }
    } else if integer(text, "num_global_key_value_heads")? != geo.global_kv_heads as i64 {
        return Err(Error::UnsupportedGemmaGeometry);
    }
    if number(field(text, "rms_norm_eps")?)? != 1e-6 {
        return Err(Error::UnsupportedGemmaGeometry);
    }
    if number(field(text, "final_logit_softcapping")?)? != f64::from(SOFTCAP) {
        return Err(Error::UnsupportedGemmaGeometry);
    }
    let types = field(text, "layer_types")?;
    let Some(types) = types.as_array() else {
        return Err(Error::UnsupportedGemmaGeometry);
    };
    if types.len() != geo.layers {
        return Err(Error::UnsupportedGemmaGeometry);
    }
    for (i, kind) in types.iter().enumerate() {
        if !is_string(
            Some(kind),
            if global(i) {
                "full_attention"
            } else {
                "sliding_attention"
            },
        ) {
            return Err(Error::UnsupportedGemmaGeometry);
        }
    }
    let ropes = object(field(text, "rope_parameters")?)?;
    rope(ropes, "sliding_attention", "default", SLIDING_THETA, None)?;
    rope(
        ropes,
        "full_attention",
        "proportional",
        GLOBAL_THETA,
        Some(0.25),
    )?;
    let widths = quantization(root, &geo)?;
    let context = integer(text, "max_position_embeddings")?;
    if !(1..=262144).contains(&context) {
        return Err(Error::BadGemmaContext);
    }
    let mut c = Config {
        geo,
        widths,
        context: context as usize,
        eos: [0; 4],
        eos_count: 0,
    };
    let eos = root
        .get("eos_token_id")
        .or(text.get("eos_token_id"))
        .ok_or(Error::BadGemmaEos)?;
    eos_ids(eos, &mut c)?;
    if c.eos_count == 0 {
        return Err(Error::BadGemmaEos);
    }
    Ok(c)
}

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

    const FIXTURE: &str = include_str!("../tests/fixtures/config.json");
    const FIXTURE_12B: &str = include_str!("../tests/fixtures/config_12b.json");
    const FIXTURE_E4B: &str = include_str!("../tests/fixtures/config_e4b.json");

    /// The 31B 4-bit checkpoint's config is admitted, with its context and end
    /// tokens (config.zig:346).
    #[test]
    fn the_31b_config_is_admitted() {
        let c = parse(FIXTURE.as_bytes()).unwrap();
        assert_eq!(c.geo.name, "31B");
        assert_eq!(c.geo, DENSE31B);
        assert_eq!(c.context, 262144);
        assert_eq!(c.eos[..c.eos_count], [1u32, 106, 50]);
    }

    /// The 12B's unified text model is admitted with its own geometry
    /// (config.zig:354).
    #[test]
    fn the_12b_unified_config_is_admitted() {
        let c = parse(FIXTURE_12B.as_bytes()).unwrap();
        assert_eq!(c.geo.name, "12B");
        assert_eq!(c.geo, UNIFIED12B);
        assert_eq!(c.geo.layers, 48);
        assert_eq!(c.context, 262144);
        assert_eq!(c.eos[..c.eos_count], [1u32, 106, 50]);
    }

    /// The E4B's per-layer inputs, shared caches and separate values are
    /// admitted as geometry (config.zig:363), and a backend serving none
    /// refuses each of its three needs by name (config.zig:377).
    #[test]
    fn the_e4b_config_is_admitted_and_require_dense_refuses_it() {
        let c = parse(FIXTURE_E4B.as_bytes()).unwrap();
        assert_eq!(c.geo.name, "E4B");
        assert_eq!(c.geo, E4B);
        assert_eq!(c.require_dense(), Err(Error::GemmaPerLayerInputsNotServed));
        let mut dense = c.clone();
        dense.geo.layer_input = 0;
        assert_eq!(dense.require_dense(), Err(Error::GemmaSharedKvNotServed));
        dense.geo.shared_layers = 0;
        assert_eq!(dense.require_dense(), Err(Error::GemmaKeysNotValues));
        dense.geo.keys_are_values = true;
        assert_eq!(dense.require_dense(), Ok(()));
    }

    /// The E4B's caches belong to its first 24 layers, every other geometry's
    /// to all (config.zig:416).
    #[test]
    fn the_cache_layers_follow_the_shared_tail() {
        assert_eq!(E4B.cache_layers(), 24);
        assert_eq!(DENSE31B.cache_layers(), 60);
        assert_eq!(UNIFIED12B.cache_layers(), 48);
    }

    /// The cache a shared layer reads is the last layer of its kind before
    /// the shared ones (config.zig:423).
    #[test]
    fn the_cache_owner_is_the_last_of_its_kind() {
        assert_eq!(cache_owner(3, 24), Some(3));
        // layer 24 is sliding (24 % 6 == 0): the last sliding before 24
        assert_eq!(cache_owner(24, 24), Some(22));
        // layer 29 is global (29 % 6 == 5): the last global before 24
        assert_eq!(cache_owner(29, 24), Some(23));
    }

    /// Layer kinds, head dims and the proportional RoPE table
    /// (config.zig:516).
    #[test]
    fn the_head_dims_and_rope_table_follow_the_layer_kind() {
        assert_eq!(head_dim(0), SLIDING_DIM);
        assert_eq!(head_dim(5), GLOBAL_DIM);
        let mut sliding = [0f32; SLIDING_DIM / 2];
        inverse_frequencies(false, &mut sliding);
        assert!(sliding.iter().all(|f| *f > 0.0));
        assert_eq!(sliding[0], 1.0);
        let mut global = [0f32; GLOBAL_DIM / 2];
        inverse_frequencies(true, &mut global);
        // the global layer rotates only the first 64 pairs
        assert!(global[..GLOBAL_ROTATED].iter().all(|f| *f > 0.0));
        assert!(global[GLOBAL_ROTATED..].iter().all(|f| *f == 0.0));
    }

    /// The fixture with `key` set to `value` (at the root when `root_eos`,
    /// else in the text tower, the root's own end ids removed first)
    /// (config.zig:271 boundaryFixture).
    fn boundary_fixture(base: &str, key: &str, value: &str, root_eos: bool) -> Vec<u8> {
        let mut doc: Value = serde_json::from_str(base).unwrap();
        let v: Value = serde_json::from_str(value).unwrap();
        if root_eos {
            doc.as_object_mut().unwrap().insert(key.to_owned(), v);
        } else {
            let obj = doc.as_object_mut().unwrap();
            if key == "eos_token_id" {
                obj.remove(key);
            }
            obj.get_mut("text_config")
                .unwrap()
                .as_object_mut()
                .unwrap()
                .insert(key.to_owned(), v);
        }
        serde_json::to_vec(&doc).unwrap()
    }

    /// The context is refused before any unsigned conversion in both
    /// geometries (config.zig:287).
    #[test]
    fn the_context_boundaries_refuse_before_conversion() {
        for base in [FIXTURE, FIXTURE_12B] {
            for value in [
                "-9223372036854775808",
                "-1",
                "0",
                "262145",
                "9223372036854775807",
            ] {
                assert_eq!(
                    parse(&boundary_fixture(
                        base,
                        "max_position_embeddings",
                        value,
                        false
                    ))
                    .err(),
                    Some(Error::BadGemmaContext),
                    "{value}"
                );
            }
            for value in ["1", "262144"] {
                let c = parse(&boundary_fixture(
                    base,
                    "max_position_embeddings",
                    value,
                    false,
                ))
                .unwrap();
                assert_eq!(c.context, value.parse::<usize>().unwrap());
            }
        }
    }

    /// The end ids are checked as a scalar and an array at the root and the
    /// text fallback (config.zig:304).
    #[test]
    fn the_eos_boundaries_are_checked_at_root_and_fallback() {
        for base in [FIXTURE, FIXTURE_12B] {
            for root_eos in [false, true] {
                for value in [
                    "-1",
                    "262144",
                    "4294967296",
                    "9223372036854775807",
                    "[-1]",
                    "[1,4294967296]",
                    "[0,1,2,3,-1]",
                    "[]",
                    "null",
                    "\"1\"",
                ] {
                    assert_eq!(
                        parse(&boundary_fixture(base, "eos_token_id", value, root_eos)).err(),
                        Some(Error::BadGemmaEos),
                        "{value} {root_eos}"
                    );
                }
                for value in ["0", "262143", "[0,262143]"] {
                    let c =
                        parse(&boundary_fixture(base, "eos_token_id", value, root_eos)).unwrap();
                    assert!(c.eos_count > 0);
                    assert!(c.eos[..c.eos_count].iter().all(|id| *id < VOCAB as u32));
                }
            }
        }
    }

    fn edited(from: &str, to: &str) -> Vec<u8> {
        FIXTURE.replace(from, to).into_bytes()
    }

    fn edited_12b(edits: &[(&str, &str)]) -> Vec<u8> {
        let mut bytes = FIXTURE_12B.to_owned();
        for (from, to) in edits {
            bytes = bytes.replace(from, to);
        }
        bytes.into_bytes()
    }

    fn edited_e4b(from: &str, to: &str) -> Vec<u8> {
        FIXTURE_E4B.replace(from, to).into_bytes()
    }

    /// Malformed E-series geometries are refused, and well-formed other sizes
    /// are not the E4B (config.zig:391).
    #[test]
    fn malformed_e_series_geometries_are_refused() {
        let cases: [(&str, &str, Error); 13] = [
            (
                "\"num_kv_shared_layers\": 18",
                "\"num_kv_shared_layers\": 42",
                Error::BadGemmaConfig,
            ),
            (
                "\"num_kv_shared_layers\": 18",
                "\"num_kv_shared_layers\": -1",
                Error::BadGemmaConfig,
            ),
            (
                "\"num_kv_shared_layers\": 18",
                "\"num_kv_shared_layers\": 41",
                Error::BadGemmaConfig,
            ),
            (
                "\"num_kv_shared_layers\": 18",
                "\"num_kv_shared_layers\": 37",
                Error::BadGemmaConfig,
            ),
            (
                "\"hidden_size_per_layer_input\": 256",
                "\"hidden_size_per_layer_input\": 0",
                Error::BadGemmaConfig,
            ),
            (
                "\"vocab_size_per_layer_input\": 262144",
                "\"vocab_size_per_layer_input\": 0",
                Error::BadGemmaConfig,
            ),
            (
                "\"num_kv_shared_layers\": 18",
                "\"num_kv_shared_layers\": 12",
                Error::UnsupportedGemmaGeometry,
            ),
            (
                "\"hidden_size_per_layer_input\": 256",
                "\"hidden_size_per_layer_input\": 128",
                Error::UnsupportedGemmaGeometry,
            ),
            (
                "\"vocab_size_per_layer_input\": 262144",
                "\"vocab_size_per_layer_input\": 1024",
                Error::UnsupportedGemmaGeometry,
            ),
            (
                "\"attention_k_eq_v\": false",
                "\"attention_k_eq_v\": true",
                Error::UnsupportedGemmaGeometry,
            ),
            (
                "\"num_global_key_value_heads\": null",
                "\"num_global_key_value_heads\": 4",
                Error::UnsupportedGemmaGeometry,
            ),
            (
                "\"sliding_window\": 512",
                "\"sliding_window\": 1024",
                Error::UnsupportedGemmaGeometry,
            ),
            (
                "\"num_hidden_layers\": 42",
                "\"num_hidden_layers\": 48",
                Error::UnsupportedGemmaGeometry,
            ),
        ];
        for (from, to, want) in cases {
            let bytes = edited_e4b(from, to);
            assert_ne!(bytes, FIXTURE_E4B.as_bytes());
            assert_eq!(parse(&bytes).err(), Some(want), "{from} -> {to}");
        }
    }

    /// A model type with the other geometry's sizes is refused
    /// (config.zig:434).
    #[test]
    fn a_model_type_with_the_other_geometry_is_refused() {
        let dense12b = edited_12b(&[(
            "\"model_type\": \"gemma4_unified\",",
            "\"model_type\": \"gemma4\",",
        )]);
        assert_eq!(
            parse(&dense12b).err(),
            Some(Error::UnsupportedGemmaGeometry)
        );
        let unified31b = edited(
            "\"model_type\": \"gemma4\"",
            "\"model_type\": \"gemma4_unified\"",
        );
        let unified31b_text = String::from_utf8(unified31b)
            .unwrap()
            .replace("\"gemma4_text\"", "\"gemma4_unified_text\"");
        assert_eq!(
            parse(unified31b_text.as_bytes()).err(),
            Some(Error::UnsupportedGemmaGeometry)
        );
        assert_eq!(
            parse(&edited_12b(&[(
                "\"num_hidden_layers\": 48",
                "\"num_hidden_layers\": 60"
            )]))
            .err(),
            Some(Error::UnsupportedGemmaGeometry)
        );
        assert_eq!(
            parse(&edited_12b(&[(
                "\"num_key_value_heads\": 8",
                "\"num_key_value_heads\": 16"
            )]))
            .err(),
            Some(Error::UnsupportedGemmaGeometry)
        );
    }

    /// Each other unified layout is refused by name (config.zig:451).
    #[test]
    fn each_other_unified_layout_is_refused() {
        let cases: [(&str, &str, Error); 5] = [
            (
                "\"model_type\": \"gemma4_unified_text\"",
                "\"model_type\": \"gemma4_text\"",
                Error::GemmaUnifiedNotServed,
            ),
            (
                "\"hidden_size_per_layer_input\": 0",
                "\"hidden_size_per_layer_input\": 256",
                Error::UnsupportedGemmaGeometry,
            ),
            (
                "\"num_kv_shared_layers\": 0",
                "\"num_kv_shared_layers\": 18",
                Error::UnsupportedGemmaGeometry,
            ),
            (
                "\"enable_moe_block\": false",
                "\"enable_moe_block\": true",
                Error::GemmaMoeNotServed,
            ),
            (
                "\"bits\": 4",
                "\"bits\": 7",
                Error::UnsupportedGemmaQuantization,
            ),
        ];
        for (from, to, want) in cases {
            let bytes = edited_12b(&[(from, to)]);
            assert_ne!(bytes, FIXTURE_12B.as_bytes());
            assert_eq!(parse(&bytes).err(), Some(want), "{from} -> {to}");
        }
    }

    /// Each other Gemma 4 layout is refused by name (config.zig:468).
    #[test]
    fn each_other_gemma4_layout_is_refused() {
        let cases: [(&str, &str, Error); 6] = [
            (
                "\"enable_moe_block\": false",
                "\"enable_moe_block\": true",
                Error::GemmaMoeNotServed,
            ),
            (
                "\"model_type\": \"gemma4\"",
                "\"model_type\": \"gemma4_unified\"",
                Error::GemmaUnifiedNotServed,
            ),
            (
                "\"attention_k_eq_v\": true",
                "\"attention_k_eq_v\": false",
                Error::BadGemmaConfig,
            ),
            (
                "\"num_kv_shared_layers\": 0",
                "\"num_kv_shared_layers\": 18",
                Error::BadGemmaConfig,
            ),
            (
                "\"hidden_size_per_layer_input\": 0",
                "\"hidden_size_per_layer_input\": 256",
                Error::UnsupportedGemmaGeometry,
            ),
            (
                "\"sliding_window\": 1024",
                "\"sliding_window\": 512",
                Error::UnsupportedGemmaGeometry,
            ),
        ];
        for (from, to, want) in cases {
            let bytes = edited(from, to);
            assert_ne!(bytes, FIXTURE.as_bytes());
            assert_eq!(parse(&bytes).err(), Some(want), "{from} -> {to}");
        }
    }

    /// Other widths are admitted per module, and quantization_config must
    /// agree (config.zig:486).
    #[test]
    fn other_widths_are_admitted_and_the_second_table_must_agree() {
        let eight = edited_12b(&[("\"bits\": 4", "\"bits\": 8")]); // both tables
        let c8 = parse(&eight).unwrap();
        assert_eq!(c8.widths.of(47, crate::widths::Module::Down).bits, 8);
        assert!(!c8.widths.all_fast(c8.geo.layers));
        assert!(parse(FIXTURE_12B.as_bytes()).unwrap().widths.all_fast(48));
        let entry = "\"group_size\": 64, \"language_model.model.layers.0.mlp.down_proj\": {\"bits\": 8, \"group_size\": 64},";
        let one = edited(
            "\"quantization\": {\n        \"group_size\": 64,",
            &format!("\"quantization\": {{{entry}"),
        );
        assert_ne!(one, FIXTURE.as_bytes());
        // quantization_config disagrees
        assert_eq!(parse(&one).err(), Some(Error::UnsupportedGemmaQuantization));
        let both = edited("\"group_size\": 64,", entry);
        let c = parse(&both).unwrap();
        assert_eq!(c.widths.of(0, crate::widths::Module::Down).bits, 8);
        assert_eq!(c.widths.of(1, crate::widths::Module::Down).bits, 4);
    }

    /// The E4B's global layers store a v_proj, so an entry for it is read
    /// (config.zig:506).
    #[test]
    fn the_e4b_global_v_proj_entry_is_read() {
        let entry = "\"group_size\": 64, \"language_model.model.layers.5.self_attn.v_proj\": {\"bits\": 8, \"group_size\": 64},";
        let bytes = edited_e4b("\"group_size\": 64,", entry);
        let c = parse(&bytes).unwrap();
        assert_eq!(c.widths.of(5, crate::widths::Module::V).bits, 8);
        assert_eq!(c.widths.of(4, crate::widths::Module::V).bits, 4);
    }
}
