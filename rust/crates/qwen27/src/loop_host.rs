//! Host selection rules of the looped SenseNova-Loop loader (`loop.zig`):
//! which tensors are repacked/rounded/skipped, and the input group a linear
//! projection takes on a tensor-unit GPU.
//!
//! Port of the host functions of `zig/src/families/qwen27/loop.zig` (573
//! lines): `repackedSenseNova` and `xsGroupFor`. The Metal loaders,
//! dispatchers and mHC hooks stay device-bound gaps, and the mHC config
//! fields (`mhc_iterations`, `shift_norms`, `mhc_pre_scale`) are not in the
//! ported Config, so `callCfgGroup`/`callCfg` remain gaps.

use crate::loop_affine::is_skipped_tensor;

const STACKED_MODULES: [&str; 9] = [
    ".mlp.gate_proj",
    ".mlp.up_proj",
    ".self_attn.q_proj",
    ".self_attn.k_proj",
    ".self_attn.v_proj",
    ".linear_attn.in_proj_qkv",
    ".linear_attn.in_proj_z",
    ".linear_attn.in_proj_b",
    ".linear_attn.in_proj_a",
];

/// Whether a tensor is repacked, dtype-rounded, or ignored during
/// SenseNova-Loop shard loading (`loop.zig:30  repackedSenseNova`).
///
/// Upstream: `loop.zig:30  pub fn repackedSenseNova`.
#[must_use]
pub fn repacked_sense_nova(name: &str, _rank: usize) -> bool {
    if is_skipped_tensor(name) {
        return true;
    }
    let Some(dot) = name.rfind('.') else {
        return false;
    };
    let leaf = &name[dot + 1..];
    if matches!(leaf, "qweight" | "qzeros" | "scales" | "input_scale") {
        return true;
    }
    if matches!(leaf, "A_log" | "dt_bias") {
        return true;
    }
    if leaf != "weight" {
        return false;
    }
    let module = &name[..dot];
    STACKED_MODULES
        .iter()
        .any(|suffix| module.ends_with(suffix))
}

/// The input group a linear projection takes (`loop.zig:153  xsGroupFor`):
/// none without tensor units; a run delegates to its members; a SenseNova
/// matrix takes 128 at 4-bit; a plain matrix takes 64 at group 64 with 4, 5,
/// 6 or 8 bits.
///
/// Upstream: `loop.zig:153  pub fn xsGroupFor`.
#[must_use]
pub fn xs_group_for(tensor_units: bool, sn: Option<u8>, group: u16, bits: u8, runs: &[u32]) -> u32 {
    if !tensor_units {
        return 0;
    }
    if !runs.is_empty() {
        return if runs.iter().any(|&g| g != 0) { 64 } else { 0 };
    }
    if let Some(sn_bits) = sn {
        return if sn_bits == 4 { 128 } else { 0 };
    }
    if group == 64 && matches!(bits, 4 | 5 | 6 | 8) {
        64
    } else {
        0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Port-added: loop.zig:30's repacked/rounded/skipped selection.
    #[test]
    fn port_added_sense_nova_tensor_lifecycle_selection() {
        assert!(repacked_sense_nova("model.language_model.layers.0.linear_attn.A_log", 1));
        assert!(repacked_sense_nova("model.language_model.layers.0.mlp.up_proj.weight", 2));
        assert!(repacked_sense_nova("model.language_model.layers.0.self_attn.v_proj.scales", 2));
        assert!(repacked_sense_nova("model.language_model.layers.0.self_attn.q_proj.input_scale", 1));
        assert!(repacked_sense_nova("model.language_model.layers.0.self_attn.q_proj.qweight", 2));
        assert!(repacked_sense_nova("model.language_model.loop_gate.logits", 1));
        assert!(!repacked_sense_nova("model.language_model.norm.weight", 1));
        assert!(!repacked_sense_nova("model.language_model.layers.3.self_attn.q_norm.weight", 1));
        assert!(!repacked_sense_nova("model.language_model.embed_tokens.weight", 2));
        assert!(!repacked_sense_nova("no_dot", 1));
    }

    /// Port-added: loop.zig:153's input group selection.
    #[test]
    fn port_added_xs_group_selection() {
        assert_eq!(0, xs_group_for(false, Some(4), 64, 4, &[]));
        assert_eq!(128, xs_group_for(true, Some(4), 64, 4, &[]));
        assert_eq!(0, xs_group_for(true, Some(8), 64, 4, &[]));
        assert_eq!(64, xs_group_for(true, None, 64, 4, &[]));
        assert_eq!(64, xs_group_for(true, None, 64, 5, &[]));
        assert_eq!(64, xs_group_for(true, None, 64, 6, &[]));
        assert_eq!(64, xs_group_for(true, None, 64, 8, &[]));
        assert_eq!(0, xs_group_for(true, None, 32, 4, &[]));
        assert_eq!(0, xs_group_for(true, None, 64, 16, &[]));
        assert_eq!(64, xs_group_for(true, Some(8), 64, 4, &[64]));
        assert_eq!(0, xs_group_for(true, Some(4), 64, 4, &[0, 0]));
    }
}
