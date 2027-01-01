//! nvidia/GLM-5.3-Flash-NVFP4's whole header: every linear is NVFP4 or BF16 as
//! `nvfp4::dims` reads it.
//!
//! Port of `zig/src/core/nvfp4_fixture_test.zig` (73 lines, 1 walk). The gzip'd
//! header fixture is copied byte-identically from
//! `zig/src/core/fixtures/glm53_flash_nvfp4/headers.json.gz`.

#![cfg(test)]

use crate::nvfp4::{self, Dims, Meta};
use flate2::read::GzDecoder;
use serde_json::Value;
use std::io::Read;
use tensorfold_safetensors::DType;

/// The fixture embedded exactly as upstream embeds it.
const HEADERS: &[u8] = include_bytes!("../fixtures/glm53_flash_nvfp4/headers.json.gz");

/// name -> (dtype, shape) from the gzip'd fixture.
fn meta(headers: &serde_json::Map<String, Value>, name: &str) -> Option<(DType, Vec<usize>)> {
    let pair = headers.get(name)?.as_array()?;
    let dims = pair.get(1)?.as_array()?;
    let dtype = DType::parse(pair.first()?.as_str()?)?;
    let shape = dims
        .iter()
        .map(|d| d.as_u64().and_then(|n| usize::try_from(n).ok()))
        .collect::<Option<Vec<_>>>()?;
    Some((dtype, shape))
}

/// `{module}.{suffix}` looked up in the header.
fn at(
    headers: &serde_json::Map<String, Value>,
    module: &str,
    suffix: &str,
) -> Option<(DType, Vec<usize>)> {
    meta(headers, &format!("{module}.{suffix}"))
}

/// Upstream `nvfp4_fixture_test.zig:32` "every NVFP4 linear of the checkpoint
/// reads as ModelOpt stores it, and the MTP layer stays BF16".
#[test]
fn every_nvfp4_linear_of_the_checkpoint_reads_as_modelopt_stores_it_and_the_mtp_layer_stays_bf16() {
    let mut json = Vec::new();
    GzDecoder::new(HEADERS)
        .read_to_end(&mut json)
        .expect("gunzip header fixture");
    let root: Value = serde_json::from_slice(&json).expect("parse header JSON");
    let headers = root.as_object().expect("header object");
    assert_eq!(147_661, headers.len());

    let mut quantized: usize = 0;
    let mut experts: usize = 0;
    for name in headers.keys() {
        if let Some(module) = name.strip_suffix(".weight_scale") {
            // no scale without its codes
            assert!(
                at(headers, module, "weight").is_some(),
                "weight_scale without weight: {name}"
            );
            continue;
        }
        let Some(module) = name.strip_suffix(".weight") else {
            continue;
        };
        let Some(scale) = at(headers, module, "weight_scale") else {
            continue;
        };
        let scale2 = at(headers, module, "weight_scale_2").expect("weight_scale_2 beside scale");
        let (weight_dtype, weight_shape) = meta(headers, name).expect("weight metadata");
        let weight = Meta {
            dtype: weight_dtype,
            shape: &weight_shape,
        };
        let scale_meta = Meta {
            dtype: scale.0,
            shape: &scale.1,
        };
        let scale2_meta = Meta {
            dtype: scale2.0,
            shape: &scale2.1,
        };
        let input = at(headers, module, "input_scale");
        let input_meta = input.as_ref().map(|(dtype, shape)| Meta {
            dtype: *dtype,
            shape,
        });
        let d = nvfp4::dims(weight, scale_meta, scale2_meta, input_meta)
            .unwrap_or_else(|err| panic!("{module}: {err}"));
        quantized += 1;
        assert!(module.contains(".mlp."), "not an MLP linear: {module}");
        assert!(
            !module.contains(".layers.45."),
            "MTP layer must stay BF16: {module}"
        );
        let down = module.ends_with("down_proj");
        if module.contains(".experts.") {
            experts += 1;
            let want = if down {
                Dims { n: 4096, k: 2048 }
            } else {
                Dims { n: 2048, k: 4096 }
            };
            assert_eq!(d, want, "{module}");
        } else {
            let want = if down {
                Dims { n: 4096, k: 12_288 }
            } else {
                Dims { n: 12_288, k: 4096 }
            };
            assert_eq!(d, want, "{module}");
        }
    }
    assert_eq!(42 * 288 * 3 + 3 * 3, quantized);
    assert_eq!(42 * 288 * 3, experts);

    // the MTP layer's routed experts are BF16 as stored (a family may re-pack
    // them for drafting)
    let mtp = meta(
        headers,
        "model.language_model.layers.45.mlp.experts.0.gate_proj.weight",
    )
    .expect("MTP expert weight");
    assert_eq!(mtp.0, DType::BF16);
    let mtp_scale = "model.language_model.layers.45.mlp.experts.0.gate_proj.weight_scale";
    assert!(meta(headers, mtp_scale).is_none());
}
