//! MLX overrides and weight-only ModelOpt recipes over the header-only quant
//! admission.
//!
//! Mirrors the remaining upstream walk of `zig/src/families/qwen4/config_test.zig:60`
//! "Qwen4 quant: MLX overrides and weight-only ModelOpt recipes" that the
//! existing `tests/config.rs` did not carry.

use tensorfold_qwen4::fields::{Problem, UnsupportedQwen4};
use tensorfold_qwen4::quant;

fn read_quant(text: &str) -> quant::Config {
    let value: serde_json::Value = serde_json::from_str(text).expect("the JSON parses");
    let object = value.as_object().expect("the root object");
    let mut p = Problem::new();
    quant::parse(object, object, &mut p).expect("the quant block admits")
}

#[test]
fn mlx_overrides_and_weight_only_modelopt_recipes() {
    // upstream config_test.zig:60's test
    let mlx = read_quant(
        r#"{"quantization":{"bits":8,"group_size":128,"model.layers.0.mlp.gate_proj":{"bits":4},"lm_head":false}}"#,
    );
    let mut p = Problem::new();
    assert_eq!(
        mlx.of("model.layers.0.mlp.up_proj", &mut p),
        Ok(quant::Recipe {
            format: quant::Format::Mlx8,
            group: 128
        })
    );
    assert_eq!(
        mlx.of("model.layers.0.mlp.gate_proj", &mut p),
        Ok(quant::Recipe {
            format: quant::Format::Mlx4,
            group: 64
        })
    );
    assert_eq!(
        mlx.of("lm_head", &mut p).unwrap().format,
        quant::Format::Bf16
    );

    let mo = read_quant(
        r#"{"quantization_config":{"quant_method":"modelopt","quant_algo":"MIXED_PRECISION","quantized_layers":{"model.layers.0.mlp.gate_proj":{"quant_algo":"W4A16_NVFP4","group_size":16},"model.layers.0.self_attn.q_proj":{"quant_algo":"FP8"}}}}"#,
    );
    let mut p = Problem::new();
    assert_eq!(
        mo.of("model.layers.0.mlp.gate_proj", &mut p)
            .unwrap()
            .format,
        quant::Format::Nvfp4
    );
    assert_eq!(
        mo.of("model.layers.0.self_attn.q_proj", &mut p)
            .unwrap()
            .format,
        quant::Format::Fp8
    );
    assert_eq!(
        mo.of("model.layers.0.mlp.up_proj", &mut p).unwrap().format,
        quant::Format::Bf16
    );
    let bad = serde_json::json!({"quantization":{"bits":4,"model.layers.0.mlp.gate_proj":{"bits":4},"language_model.model.layers.0.mlp.gate_proj":{"bits":8}}});
    let obj = bad.as_object().unwrap();
    let mut p = Problem::new();
    let q = quant::parse(obj, obj, &mut p).unwrap();
    assert_eq!(
        q.of("model.layers.0.mlp.gate_proj", &mut p),
        Err(UnsupportedQwen4)
    );
}
