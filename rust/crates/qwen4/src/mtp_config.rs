//! Whether a Qwen4 config's MTP head is the one the native drafter runs;
//! plain decoding never asks.
//!
//! Port of `zig/src/families/qwen4/mtp_config.zig` (51 lines).

use crate::config::Config;
use crate::fields;

/// None: exactly one full-attention MTP layer on the model's own
/// embeddings, RoPE and final hidden rows; else the refusal's words
/// (upstream mtp_config.zig:7 refusal).
pub fn refusal(c: &Config) -> Option<&'static str> {
    if c.mtp_layers == 0 {
        return Some("the checkpoint declares no MTP layer (mtp_num_hidden_layers is 0)");
    }
    if c.experts == 0 {
        return Some("MTP drafting needs a routed Qwen4 checkpoint");
    }
    if c.mtp_layers != 1 {
        return Some("mtp_num_hidden_layers must be 1");
    }
    if let Some(v) = c.text.get("mtp_use_dedicated_embeddings") {
        if !(v.is_null() || v.as_bool() == Some(false)) {
            return Some("mtp_use_dedicated_embeddings must be false");
        }
    }
    let Some(m) = c.text.get("mtp") else {
        return None;
    };
    if m.is_null() {
        return None;
    }
    let Some(m) = m.as_object() else {
        return Some("mtp must be an object");
    };
    if let Some(v) = m.get("num_hidden_layers") {
        if v.as_i64() != Some(1) {
            return Some("mtp.num_hidden_layers must be 1");
        }
    }
    if let Some(v) = m.get("layer_types") {
        let ok = v
            .as_array()
            .filter(|a| a.len() == 1)
            .is_some_and(|a| fields::word(&a[0], "full_attention"));
        if !ok {
            return Some("mtp.layer_types must be [full_attention]");
        }
    }
    if let Some(v) = m.get("rope_theta") {
        let mut p = fields::Problem::new();
        let Ok(theta) = fields::number(v, "mtp.rope_theta", &mut p) else {
            return Some("mtp.rope_theta must be a number");
        };
        if theta != c.theta {
            return Some("mtp.rope_theta must equal the model's rope_theta");
        }
    }
    if let Some(v) = m.get("mtp_use_hidden_state_from_layer") {
        if !v.is_null() {
            return Some("mtp.mtp_use_hidden_state_from_layer must be null");
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config;
    use crate::mtp_fixture;

    #[test]
    fn the_published_head_is_admitted_any_other_shape_names_its_field() {
        // upstream mtp_config.zig:28's test
        let cases: [(&str, Option<&str>); 9] = [
            (
                "\"mtp_num_hidden_layers\": 1, \"mtp\": {\"hybrid\": true, \"layer_types\": [\"full_attention\"], \"num_hidden_layers\": 1, \"rope_theta\": 10000, \"mtp_use_hidden_state_from_layer\": null}, \"mtp_use_dedicated_embeddings\": false",
                None,
            ),
            ("\"mtp_num_hidden_layers\": 1", None),
            (
                "\"mtp_num_hidden_layers\": 0",
                Some("the checkpoint declares no MTP layer (mtp_num_hidden_layers is 0)"),
            ),
            ("\"mtp_num_hidden_layers\": 2", Some("mtp_num_hidden_layers must be 1")),
            (
                "\"mtp_num_hidden_layers\": 1, \"mtp_use_dedicated_embeddings\": true",
                Some("mtp_use_dedicated_embeddings must be false"),
            ),
            (
                "\"mtp_num_hidden_layers\": 1, \"mtp\": {\"layer_types\": [\"linear_attention\"]}",
                Some("mtp.layer_types must be [full_attention]"),
            ),
            (
                "\"mtp_num_hidden_layers\": 1, \"mtp\": {\"rope_theta\": 1}",
                Some("mtp.rope_theta must equal the model's rope_theta"),
            ),
            (
                "\"mtp_num_hidden_layers\": 1, \"mtp\": {\"num_hidden_layers\": 2}",
                Some("mtp.num_hidden_layers must be 1"),
            ),
            (
                "\"mtp_num_hidden_layers\": 1, \"mtp\": {\"mtp_use_hidden_state_from_layer\": 3}",
                Some("mtp.mtp_use_hidden_state_from_layer must be null"),
            ),
        ];
        for (fields_text, want) in cases {
            let text = mtp_fixture::config(fields_text).expect("the fixture text");
            let mut p = fields::Problem::new();
            let c = config::parse(text.as_bytes(), &mut p).expect("the fixture admits");
            let got = refusal(&c);
            match want {
                Some(w) => assert_eq!(Some(w), got, "{fields_text}"),
                None => assert!(got.is_none(), "{fields_text}: {got:?}"),
            }
        }
    }
}
