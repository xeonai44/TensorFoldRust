//! Nemotron-H Puzzle (Bolt) checks: its kernel shapes, and the chips whose
//! kernels it has.
//!
//! Port of `zig/src/families/nemotron/config_bolt.zig` (70 lines).

use crate::config::{self, Config, Kind, Moe, Why};
use serde_json::Value;

/// The router gemv writes rows in tiles of 4; off the tile its last tile
/// clamps back and writes rows twice: refused (config_bolt.zig:20).
pub const EXPERT_TILE: usize = 4;

/// Bolt on the row kernels only: tensor-unit chips (M5) would tile its
/// projections for Lightning-sized lane kernels (config_bolt.zig:10).
///
/// # Errors
/// [`config::Error::BoltNeedsRowKernels`] on a tensor-unit chip.
pub fn device(c: &Config, tensor_units: bool) -> Result<(), config::Error> {
    if c.bolt && tensor_units {
        return Err(config::Error::BoltNeedsRowKernels);
    }
    Ok(())
}

/// The first MoE layer whose expert count is off the router gemv's row tile,
/// if any (config_bolt.zig:38 offTile).
pub fn off_tile(c: &Config) -> Option<usize> {
    (0..c.layers).find(|i| c.kinds[*i] == Kind::Moe && c.moe[*i].experts % EXPERT_TILE != 0)
}

/// Nemotron 3.5 Bolt 74B-A9B: per-layer experts 240-496, widths 1536-2560, a
/// 1,024 latent, shared 5,376, top-k 9 (config_bolt.zig:23 shapes).
///
/// # Errors
/// [`config::Error::UnsupportedShapes`] when a shape differs.
pub fn shapes(c: &Config) -> Result<(), config::Error> {
    let mut ok = c.hidden == 4096
        && c.vocab == 131072
        && c.mamba_heads == 128
        && c.mamba_head_dim == 64
        && c.groups == 8
        && c.state == 128
        && c.conv_kernel == 4
        && c.heads == 32
        && c.kv_heads == 2
        && c.head_dim == 128
        && c.top_k == 9
        && c.latent == 1024
        && c.shared_width == 5376;
    for i in 0..c.layers {
        if c.kinds[i] == Kind::Moe {
            let e = c.moe[i].experts;
            let wd = c.moe[i].width;
            if !(1..=config::LATENT_MAX_EXPERTS).contains(&e) || wd == 0 || wd % 128 != 0 {
                ok = false;
            }
        }
    }
    if let Some(i) = off_tile(c) {
        eprintln!(
            "layer {i} has {} experts; the router gemv takes counts in steps of {EXPERT_TILE}",
            c.moe[i].experts
        );
        ok = false;
    }
    if !ok {
        eprintln!(
            "this Nemotron-H Puzzle's shapes differ from the kernels built for Nemotron 3.5 Bolt 74B-A9B"
        );
        return Err(config::Error::UnsupportedShapes);
    }
    Ok(())
}

/// `nemotron_h_puzzle`'s block_configs: a block type per layer, each MoE layer
/// its own experts and width (one top-k) (config_bolt.zig:42 puzzle).
///
/// # Errors
/// [`config::Error::BadConfig`] for too many layers, a malformed block, a
/// second top-k, or a top-k past a layer's experts.
pub fn puzzle(c: &mut Config, blocks: &[Value], why: &mut Why) -> Result<(), config::Error> {
    if blocks.len() > config::MAX_LAYERS {
        why.set(format!(
            "config.json has {} layers; the native Nemotron engine reads up to {}",
            blocks.len(),
            config::MAX_LAYERS
        ));
        return Err(config::Error::BadConfig);
    }
    c.bolt = true;
    c.experts = 0;
    c.expert_width = 0;
    // the port's kinds are a vector where upstream's is a fixed array
    c.kinds.resize(config::MAX_LAYERS, Kind::Mamba);
    for (i, b) in blocks.iter().enumerate() {
        let Some(b) = b.as_object() else {
            return Err(config::Error::BadConfig);
        };
        let kind = config::kind_of(
            b.get("block_type")
                .and_then(Value::as_str)
                .ok_or(config::Error::BadConfig)?,
        )?;
        c.kinds[i] = kind;
        if kind != Kind::Moe {
            continue;
        }
        let m = Moe {
            experts: config::int(b, "n_routed_experts")?,
            width: config::int(b, "moe_intermediate_size")?,
        };
        let k = config::int(b, "num_experts_per_tok")?;
        if c.top_k == 0 {
            c.top_k = k;
        }
        if k != c.top_k {
            why.set(format!(
                "layer {i} routes to a different number of experts than the others; the engine reads one top-k"
            ));
            return Err(config::Error::BadConfig);
        }
        if k < 1 || k > m.experts {
            why.set(format!(
                "layer {i} picks {k} of its {} experts; top-k must be 1 to the layer's own expert count",
                m.experts
            ));
            return Err(config::Error::BadConfig);
        }
        c.moe[i] = m;
        c.experts = c.experts.max(m.experts);
        c.expert_width = c.expert_width.max(m.width);
    }
    c.layers = blocks.len();
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A Bolt config at the supported shapes.
    fn bolt() -> Config {
        let mut c = Config::new_for_tests();
        c.hidden = 4096;
        c.vocab = 131072;
        c.mamba_heads = 128;
        c.mamba_head_dim = 64;
        c.groups = 8;
        c.state = 128;
        c.conv_kernel = 4;
        c.heads = 32;
        c.kv_heads = 2;
        c.head_dim = 128;
        c.top_k = 9;
        c.latent = 1024;
        c.shared_width = 5376;
        c.layers = 2;
        c.kinds = vec![Kind::Mamba, Kind::Moe];
        c.moe[1] = Moe {
            experts: 240,
            width: 1536,
        };
        c.bolt = true;
        c
    }

    /// The shapes pass, a tensor-unit chip refuses a Bolt, and an off-tile
    /// expert count is named and refused (config_bolt.zig:10-38).
    #[test]
    fn the_bolt_shapes_and_device_gate() {
        let c = bolt();
        shapes(&c).unwrap();
        assert_eq!(off_tile(&c), None);
        assert_eq!(device(&c, true), Err(config::Error::BoltNeedsRowKernels));
        assert_eq!(device(&c, false), Ok(()));
        let mut off = bolt();
        off.moe[1].experts = 241;
        assert_eq!(off_tile(&off), Some(1));
        assert_eq!(shapes(&off), Err(config::Error::UnsupportedShapes));
        let mut short = bolt();
        short.shared_width = 4096;
        assert_eq!(shapes(&short), Err(config::Error::UnsupportedShapes));
    }

    /// The block configs fill the per-layer shapes and the aggregates, and a
    /// second top-k refuses (config_bolt.zig:42).
    #[test]
    fn the_puzzle_blocks_fill_the_per_layer_shapes() {
        let mut c = Config::new_for_tests();
        let mut why = Why::default();
        let blocks: Vec<Value> = serde_json::from_str(
            r#"[{"block_type":"mamba"},{"block_type":"moe","n_routed_experts":240,"moe_intermediate_size":1536,"num_experts_per_tok":9}]"#,
        )
        .unwrap();
        puzzle(&mut c, &blocks, &mut why).unwrap();
        assert!(c.bolt);
        assert_eq!(c.layers, 2);
        assert_eq!(c.experts, 240);
        assert_eq!(c.expert_width, 1536);
        assert_eq!(c.top_k, 9);
        assert_eq!(
            c.moe[1],
            Moe {
                experts: 240,
                width: 1536
            }
        );
        // a second MoE layer with another top-k refuses
        let blocks: Vec<Value> = serde_json::from_str(
            r#"[{"block_type":"moe","n_routed_experts":240,"moe_intermediate_size":1536,"num_experts_per_tok":9},{"block_type":"moe","n_routed_experts":240,"moe_intermediate_size":1536,"num_experts_per_tok":8}]"#,
        )
        .unwrap();
        assert_eq!(
            puzzle(&mut c, &blocks, &mut why),
            Err(config::Error::BadConfig)
        );
    }
}
