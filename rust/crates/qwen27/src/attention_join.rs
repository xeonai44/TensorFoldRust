//! Q27_JOIN: rows on keys they hold alike share q27_attn_tail's chunks in
//! pairs (attention_plan.Plan.pair).
//!
//! Port of `zig/src/families/qwen27/attention_join.zig` (25 lines).

use tensorfold_metal::library::CompileOptions;
use tensorfold_metal::{Device, Library, Pipeline};

/// Why the join could not be built: the library's or a pipeline's compile,
/// the geometry, or the switch's value.
#[derive(Debug)]
pub enum Error {
    Compile(String),
    Source,
    Shape,
    BadEnvironmentValue,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Compile(m) => f.write_str(m),
            Error::Source => f.write_str("AttentionSource"),
            Error::Shape => f.write_str("TargetAttentionShape"),
            Error::BadEnvironmentValue => f.write_str("BadEnvironmentValue"),
        }
    }
}

impl std::error::Error for Error {}

/// The join's pipelines -- pack_b, the tail and the two merges -- from a
/// library built by [`crate::simd_attention::joined`]
/// (attention_join.zig:5 pipelines).
///
/// # Errors
/// The compile's message for a missing kernel.
pub fn pipelines(device: &Device, library: &Library) -> Result<[Pipeline; 4], String> {
    let mut out = Vec::with_capacity(4);
    for name in [
        "q27_attn_pack_b",
        "q27_attn_tail",
        "q27_attn_merge",
        "q27_attn_merge_single",
    ] {
        out.push(library.pipeline(device, name, false)?);
    }
    Ok(out.try_into().ok().expect("four names"))
}

/// The join switch: exactly 0 or 1, default on (the environment's bool read).
fn join_on() -> Result<bool, Error> {
    match std::env::var("TF_QWEN27_JOIN") {
        Err(_) => Ok(true),
        Ok(v) if v == "0" => Ok(false),
        Ok(v) if v == "1" => Ok(true),
        _ => Err(Error::BadEnvironmentValue),
    }
}

/// The runner's join before M5 (TF_QWEN27_JOIN, on unless 0); none for the
/// M5's prefix-kernel plan or a full tile (attention_join.zig:14 build).
///
/// # Errors
/// The switch's value, the geometry, or the library's and a pipeline's
/// compile.
pub fn build(
    device: &Device,
    units: bool,
    group: u32,
    kv_heads: usize,
) -> Result<Option<[Pipeline; 4]>, Error> {
    if units || group > 8 || !join_on()? {
        return Ok(None);
    }
    let kv_heads = u32::try_from(kv_heads).map_err(|_| Error::Shape)?;
    let text = crate::simd_attention::joined(false, group, kv_heads).map_err(|_| Error::Source)?;
    let library =
        Library::from_source(device, &text, CompileOptions::mlx()).map_err(Error::Compile)?;
    pipelines(device, &library)
        .map(Some)
        .map_err(Error::Compile)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tensorfold_metal::Gpu;

    /// The join compiles its four pipelines on this GPU at the served group,
    /// and is skipped for tensor units or a group past eight
    /// (attention_join.zig:14).
    #[test]
    fn the_join_compiles_its_four_pipelines() {
        let Some(gpu) = Gpu::open() else {
            return;
        };
        let device = gpu.device();
        assert!(build(device, true, 6, 4).unwrap().is_none());
        assert!(build(device, false, 9, 4).unwrap().is_none());
        let pipes = build(device, false, 6, 4)
            .unwrap()
            .expect("the join compiles");
        assert_eq!(pipes.len(), 4);
    }
}
