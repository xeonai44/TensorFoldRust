//! Gemma 4 dense weights: the host-side layout planning of the packed
//! linears, which tensors stay deferred in their files, and stack interleave.
//!
//! Port of `zig/src/families/gemma4/weights.zig` (594 lines) — the host half:
//! split-K, the linear/stack records, `later`, `interleaves` and the lane
//! layout. The Metal buffers, staging/copy loader and pipeline cache stay
//! device-bound gaps.

use tensorfold_core::lane_projection as lane;

use crate::config::Geometry;
use crate::fused_lane;
use crate::widths::GROUP;

/// Whether a path names one of the layer linears read later through a Stage
/// (weights.zig:124 `later`).
#[must_use]
pub fn later(name: &str, _size: usize) -> bool {
    let Some(dot) = name.rfind('.') else {
        return false;
    };
    let leaf = &name[dot + 1..];
    let linear = leaf == "weight" || leaf == "scales" || leaf == "biases";
    linear && name.contains(".layers.") && name[..dot].ends_with("_proj")
}

/// Python's `lane_qmm.split_k`: K slices fixed by the weight's shape, so
/// every window width keeps one summation order (weights.zig:87
/// `referenceSplit`).
#[must_use]
pub fn reference_split(n: usize, k: usize) -> usize {
    let tiles = n.div_ceil(32);
    let mut sk: usize = 1;
    while sk < 8 && tiles * sk < 1024 && (k / 64) / (sk * 2) >= 8 {
        sk *= 2;
    }
    sk
}

/// The split each shape streams fastest at on one row (weights.zig:95
/// `splitK`).
#[must_use]
pub fn split_k(geo: &Geometry, n: usize, k: usize) -> usize {
    if k == geo.hidden && n >= 2 * geo.intermediate {
        return 8;
    }
    if n == geo.hidden {
        return 4;
    }
    reference_split(n, k)
}

/// One packed linear (weights.zig:18 `Linear`), host fields only: the Metal
/// buffers `w`, `sb` and `raw` stay device-bound.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Linear {
    pub n: usize,
    pub k: usize,
    pub bits: u8,
    pub group: u16,
    pub col: usize,
    pub y_stride: Option<usize>,
    /// Opt-in, default off: 8-bit g64 takes the reg kernel (weights.zig:29).
    pub q8_reg: bool,
}

impl Linear {
    /// The reg kernel's widths (weights.zig:33 `reg`): 4/5/6-bit g64 (8-bit
    /// with `q8_reg`).
    #[must_use]
    pub fn reg(&self) -> bool {
        let bits_ok = self.bits == 4
            || self.bits == 5
            || self.bits == 6
            || (self.bits == 8 && self.q8_reg);
        self.group == GROUP && self.n % 32 == 0 && bits_ok
    }

    /// The lane layout of this linear (weights.zig:106 `layout`).
    #[must_use]
    pub fn layout(&self, geo: &Geometry) -> lane::Layout<'static> {
        let is_reg = self.reg();
        lane::Layout {
            n: self.n,
            k: self.k,
            format: lane::Format {
                bits: self.bits,
                group: self.group as usize,
            },
            sk: split_k(geo, self.n, self.k),
            precompute_sums: is_reg,
            reg: is_reg,
            y_stride: self.y_stride,
            ..Default::default()
        }
    }
}

/// The lane layout of `x` at `geo` (weights.zig:106 `layout`).
#[must_use]
pub fn layout(geo: &Geometry, x: &Linear) -> lane::Layout<'static> {
    x.layout(geo)
}

/// The same kernel with a layer's glue as its prologue for one-row windows
/// (weights.zig:111 `fusedLayout`). The kernel source text is device-built
/// and stays a gap; the defines and launch shape are host planning.
#[must_use]
pub fn fused_layout<'a>(geo: &Geometry, x: &Linear, fuse: u8) -> fused_lane::Layout<'a> {
    let l = layout(geo, x);
    fused_lane::Layout {
        projection: l,
        source: &[],
        defines: match fuse {
            1 => b"#define TF_FUSE 1\n",
            2 => b"#define TF_FUSE 2\n",
            _ => b"#define TF_FUSE 3\n",
        },
        x_rows: if fuse == 3 { 0 } else { 1 },
        epilogue: fuse == 2,
        threads: if fuse == 3 { 32 * l.sk } else { 256 },
    }
}

/// A q|k|v or gate|up stack: one Linear per run of equal widths, together
/// `n` wide (weights.zig:60 `Stack`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stack {
    pub runs: [Linear; 3],
    pub count: usize,
    pub n: usize,
    /// gate|up in one run, its rows interleaved in 16-row blocks; split,
    /// gate then up (weights.zig:65).
    pub interleaved: bool,
}

impl Stack {
    /// The runs this stack holds (weights.zig:67 `list`).
    #[must_use]
    pub fn list(&self) -> &[Linear] {
        &self.runs[..self.count]
    }
}

/// Whether gate|up packs as one run in alternate 16-row blocks (lane path);
/// the row path keeps gate rows, then up's (weights.zig:294 `interleaves`).
#[must_use]
pub fn interleaves(tensor_units: bool, runs: usize) -> bool {
    tensor_units && runs == 1
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{DENSE31B, UNIFIED12B};

    /// Mirrors weights.zig:553: the layers' linears stay in their files; the
    /// embed, norms and scalars stay in the shards.
    #[test]
    fn later_the_layers_linears_stay_in_their_files_the_embed_norms_and_scalars_stay_in_the_shards() {
        let pre = "language_model.model.layers.3.";
        for suffix in [
            "self_attn.q_proj.weight",
            "self_attn.k_proj.scales",
            "mlp.gate_proj.biases",
            "mlp.down_proj.weight",
        ] {
            let t = format!("{pre}{suffix}");
            assert!(later(&t, 2), "{t}");
        }
        for t in [
            "language_model.model.embed_tokens.weight".to_string(),
            "language_model.model.embed_tokens.scales".to_string(),
            "language_model.model.norm.weight".to_string(),
            format!("{pre}input_layernorm.weight"),
            format!("{pre}self_attn.q_norm.weight"),
            format!("{pre}layer_scalar"),
        ] {
            assert!(!later(&t, 1), "{t}");
        }
    }

    /// Mirrors weights.zig:563: gate|up interleaves on tensor units alone.
    #[test]
    fn gate_up_interleaves_on_tensor_units_alone_the_row_path_keeps_gate_rows_then_ups() {
        assert!(interleaves(true, 1));
        assert!(!interleaves(false, 1));
        assert!(!interleaves(true, 2));
    }

    /// Port-added: the split-K plan and reg widths of the dense 31B geometry.
    #[test]
    fn port_added_split_k_and_reg_widths_follow_the_shape_and_flags() {
        assert_eq!(8, split_k(&DENSE31B, 2 * DENSE31B.intermediate, DENSE31B.hidden));
        assert_eq!(4, split_k(&DENSE31B, DENSE31B.hidden, DENSE31B.hidden));
        assert_eq!(reference_split(128, 256), split_k(&DENSE31B, 128, 256));
        // referenceSplit's doubling stops at sk < 8 and when K/64/2 drops below 8
        assert_eq!(1, reference_split(128, 256)); // (256/64)/2 = 2 < 8
        assert_eq!(2, reference_split(1024, 1024)); // tiles 32; (16)/4=4 stop after 2
        let mut x = Linear {
            n: 64,
            k: 256,
            bits: 4,
            group: 64,
            ..Linear::default()
        };
        assert!(x.reg());
        x.n = 48;
        assert!(!x.reg());
        x.n = 64;
        x.bits = 8;
        assert!(!x.reg());
        x.q8_reg = true;
        assert!(x.reg());
        x.bits = 7;
        assert!(!x.reg());
        let l = layout(&UNIFIED12B, &x);
        assert_eq!(64, l.n);
        assert_eq!(256, l.k);
        assert_eq!(UNIFIED12B.hidden, UNIFIED12B.hidden);
    }
}
