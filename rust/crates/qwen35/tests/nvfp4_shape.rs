//! NVFP4 shapes from header-only safetensors files: an empty tensor's width
//! can be anything, so no product overflows.
//!
//! Port of `zig/src/families/qwen3_5/weights/nvfp4_shape_test.zig` (42 lines).

use std::path::PathBuf;

use tensorfold_core::quant::nvfp4;
use tensorfold_qwen35::shard::Shard;

fn scratch(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "tf-qwen35-nvfp4-{tag}-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("clock")
            .as_nanos()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("scratch");
    dir
}

/// `<key>.weight` U8 and `<key>.weight_scale` E4M3 of these shapes, both empty,
/// and a finite one-value F32 global.
fn reason(weight: [u64; 2], scale: [u64; 2]) -> Option<&'static str> {
    let dir = scratch("shape");
    let header = format!(
        "{{\"p.weight\":{{\"dtype\":\"U8\",\"shape\":[{},{}],\"data_offsets\":[0,0]}},\
         \"p.weight_scale\":{{\"dtype\":\"F8_E4M3\",\"shape\":[{},{}],\"data_offsets\":[0,0]}},\
         \"p.weight_scale_2\":{{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}}}",
        weight[0], weight[1], scale[0], scale[1]
    );
    let mut bytes = Vec::with_capacity(8 + header.len() + 4);
    bytes.extend_from_slice(&(header.len() as u64).to_le_bytes());
    bytes.extend_from_slice(header.as_bytes());
    bytes.extend_from_slice(&1.0f32.to_bits().to_le_bytes());
    let path = dir.join("model.safetensors");
    std::fs::write(&path, &bytes).expect("write");
    let shard = Shard::open(&path).expect("open shard");
    let answer = nvfp4::unfit(
        shard.get("p.weight").expect("weight"),
        shard.get("p.weight_scale").expect("scale"),
        shard.get("p.weight_scale_2").expect("global"),
    );
    let _ = std::fs::remove_dir_all(&dir);
    answer
}

/// Mirrors `nvfp4_shape_test.zig:18`: NVFP4 shapes: an empty weight or scale
/// too wide for its products is refused by name, not wrapped.
#[test]
fn nvfp4_shapes_an_empty_weight_or_scale_too_wide_for_its_products_is_refused_by_name_not_wrapped()
{
    let too_wide = "an NVFP4 weight's K is past 2^64";
    let scales = "NVFP4 scales are [N, K/16]";
    let u32_bound = "an NVFP4 weight's N and K are each below 2^32";
    // K = 2 x 2^63 wraps to 0, a multiple of 32
    assert_eq!(reason([0, 1 << 63], [0, 0]), Some(too_wide));
    // the scale's 2^60 groups of 16 wrap to K = 0
    assert_eq!(reason([0, 0], [0, 1 << 60]), Some(scales));
    // N and K past what the kernels take as u32
    assert_eq!(reason([1 << 33, 0], [1 << 33, 0]), Some(u32_bound));
    assert_eq!(reason([0, 1 << 32], [0, 1 << 29]), Some(u32_bound));
}
