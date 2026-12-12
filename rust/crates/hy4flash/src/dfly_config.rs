//! Admission for the fixed CUDA DFly2 graph; checkpoint metadata cannot
//! silently change its operators.
//!
//! Port of `zig/src/families/hy4_flash/fp8/dfly_config.zig` (59 lines).
//! Upstream writes the refused field to a side-channel message; the port's
//! error carries it.

use serde_json::{Map, Value};

/// The layers the draft graph draws from.
pub const LAYERS: [usize; 5] = [25, 29, 33, 37, 41];
pub const MASK_TOKEN: u32 = 120009;
pub const DRAFTS: usize = 5;
pub const TARGET_TOPK: usize = 2048;

/// The target's indexed-attention geometry.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Indexed {
    pub count: u32,
    pub nope: u32,
    pub rope: u32,
    pub v: u32,
    pub theta: f32,
}

/// A layer's attention kind.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LayerKind {
    Indexed,
    Other,
}

/// The target geometry the fixed graph is built for.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TargetConfig<'a> {
    pub hidden: u32,
    pub q_lora: u32,
    pub kv_lora: u32,
    pub vocab: u32,
    pub indexed: Indexed,
    pub index_groups: u32,
    pub index_ratio: u32,
    pub layers: usize,
    pub kind: &'a [LayerKind],
}

/// The graph's refusal, naming the field.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UnsupportedDraftConfig {
    pub field: &'static str,
}

impl std::fmt::Display for UnsupportedDraftConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{}: not supported by Hy4-flash's built-in CUDA DFly2 graph",
            self.field
        )
    }
}

impl std::error::Error for UnsupportedDraftConfig {}

fn fail<T>(field: &'static str) -> Result<T, UnsupportedDraftConfig> {
    Err(UnsupportedDraftConfig { field })
}

fn integer(
    top: &Map<String, Value>,
    key: &'static str,
    expected: usize,
) -> Result<(), UnsupportedDraftConfig> {
    match top.get(key) {
        Some(Value::Number(n)) if n.as_i64() == Some(expected as i64) => Ok(()),
        _ => fail(key),
    }
}

fn sources(top: &Map<String, Value>, key: &'static str) -> Result<(), UnsupportedDraftConfig> {
    let Some(Value::Array(items)) = top.get(key) else {
        return fail(key);
    };
    if items.len() != LAYERS.len() {
        return fail(key);
    }
    for (entry, expected) in items.iter().zip(LAYERS) {
        match entry {
            Value::Number(n) if n.as_i64() == Some(expected as i64) => {}
            _ => return fail(key),
        }
    }
    Ok(())
}

/// Whether a checkpoint's DFly2 metadata is the fixed graph's.
///
/// Upstream: `dfly_config.zig:27  pub fn check`.
///
/// # Errors
/// [`UnsupportedDraftConfig`] naming the first setting the graph cannot take.
pub fn check(top: &Map<String, Value>, c: &TargetConfig<'_>) -> Result<(), UnsupportedDraftConfig> {
    let Some(count) = top.get("dfly_num_hidden_layers") else {
        return Ok(());
    };
    let Some(count) = count.as_i64() else {
        return fail("dfly_num_hidden_layers");
    };
    if count < 0 {
        return fail("dfly_num_hidden_layers");
    }
    if count == 0 {
        return Ok(());
    }
    integer(top, "dfly_num_hidden_layers", LAYERS.len())?;
    integer(top, "dfly_mask_token_id", MASK_TOKEN as usize)?;
    integer(top, "dfly_target_index_topk", TARGET_TOPK)?;
    sources(top, "dfly_target_kv_layers")?;
    sources(top, "dfly_target_index_layer")?;
    match top.get("dfly_mtp_fusion") {
        Some(Value::String(s)) if s == "slot0" => {}
        _ => return fail("dfly_mtp_fusion"),
    }
    match top.get("dfly_enable_hidden_correction") {
        Some(Value::Bool(true)) => {}
        _ => return fail("dfly_enable_hidden_correction"),
    }
    if let Some(window) = top.get("dfly_context_local_window") {
        if !window.is_null() && window.as_i64() != Some(0) {
            return fail("dfly_context_local_window");
        }
    }
    if let Some(width) = top.get("dfly_intermediate_size") {
        if width.as_i64() != Some(9216) {
            return fail("dfly_intermediate_size");
        }
    }
    if let Some(spec) = top.get("speculative_config") {
        let Value::Object(spec) = spec else {
            return fail("speculative_config");
        };
        integer(spec, "num_speculative_tokens", DRAFTS)?;
        match spec.get("method") {
            Some(Value::String(s)) if s == "dfly" => {}
            _ => return fail("speculative_config.method"),
        }
    }
    if c.hidden != 3072
        || c.q_lora != 1024
        || c.kv_lora != 512
        || c.vocab <= MASK_TOKEN
        || c.indexed.count != 32
        || c.indexed.nope != 192
        || c.indexed.rope != 64
        || c.indexed.v != 256
        || c.indexed.theta != 10_000_000.0
        || c.index_groups != 512
        || c.index_ratio != 4
    {
        return fail("dfly_target_geometry");
    }
    for &layer in &LAYERS {
        if layer >= c.layers || c.kind[layer] != LayerKind::Indexed {
            return fail("dfly_target_kv_layers");
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn target() -> TargetConfig<'static> {
        static KIND: [LayerKind; 64] = [LayerKind::Indexed; 64];
        TargetConfig {
            hidden: 3072,
            q_lora: 1024,
            kv_lora: 512,
            vocab: 200000,
            indexed: Indexed {
                count: 32,
                nope: 192,
                rope: 64,
                v: 256,
                theta: 10_000_000.0,
            },
            index_groups: 512,
            index_ratio: 4,
            layers: 64,
            kind: &KIND,
        }
    }

    fn doc() -> Map<String, Value> {
        match json!({
            "dfly_num_hidden_layers": 5,
            "dfly_mask_token_id": 120009,
            "dfly_target_index_topk": 2048,
            "dfly_target_kv_layers": [25, 29, 33, 37, 41],
            "dfly_target_index_layer": [25, 29, 33, 37, 41],
            "dfly_mtp_fusion": "slot0",
            "dfly_enable_hidden_correction": true,
            "dfly_context_local_window": null,
            "dfly_intermediate_size": 9216,
            "speculative_config": { "num_speculative_tokens": 5, "method": "dfly" }
        }) {
            Value::Object(o) => o,
            _ => panic!("an object"),
        }
    }

    /// Upstream has no walk for the graph's admission; this one pins the
    /// admitted document, the absent and zero counts, and each refused field.
    #[test]
    fn the_fixed_graph_admits_only_its_own_metadata() {
        let c = target();
        check(&doc(), &c).expect("the fixed graph's metadata");
        check(&Map::new(), &c).expect("no metadata admits");
        let mut zero = doc();
        zero.insert("dfly_num_hidden_layers".into(), json!(0));
        check(&zero, &c).expect("zero turns the graph off");
        let mut negative = doc();
        negative.insert("dfly_num_hidden_layers".into(), json!(-1));
        assert_eq!(
            check(&negative, &c).expect_err("negative").field,
            "dfly_num_hidden_layers"
        );
        let mutations: [(&str, Value); 8] = [
            ("dfly_num_hidden_layers", json!(4)),
            ("dfly_mask_token_id", json!(1)),
            ("dfly_target_index_topk", json!(1)),
            ("dfly_target_kv_layers", json!([25, 29, 33, 37, 42])),
            ("dfly_mtp_fusion", json!("slot1")),
            ("dfly_enable_hidden_correction", json!(false)),
            ("dfly_intermediate_size", json!(1)),
            (
                "speculative_config",
                json!({ "num_speculative_tokens": 5, "method": "mtp" }),
            ),
        ];
        for (key, value) in mutations {
            let mut d = doc();
            d.insert(key.into(), value);
            assert!(check(&d, &c).is_err(), "{key}");
        }
        // the target geometry itself is part of the admission
        let mut wrong = c;
        wrong.hidden = 2048;
        assert_eq!(
            check(&doc(), &wrong).expect_err("geometry").field,
            "dfly_target_geometry"
        );
        let mut wrong = c;
        wrong.kind = &[LayerKind::Other; 64];
        assert_eq!(
            check(&doc(), &wrong).expect_err("layers").field,
            "dfly_target_kv_layers"
        );
        let mut window = doc();
        window.insert("dfly_context_local_window".into(), json!(8));
        assert_eq!(
            check(&window, &c).expect_err("window").field,
            "dfly_context_local_window"
        );
    }
}
