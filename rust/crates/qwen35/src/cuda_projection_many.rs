//! Qwen3.8 grouped projections' host shape selection: same-input ModelOpt
//! projections fused for the GB10 prompt tiles, GDN a/b pairs and the large
//! BF16 prompt tile.
//!
//! Port of the host-portable shape predicates of
//! `zig/src/families/qwen3_5/cuda_projection_many.zig` (168 lines):
//! `qwen38PromptShape` (`:78`), `qwen38PairShape` (`:87`),
//! `qwen38LargePromptShape` (`:116`) and all three inline walks (`:95`,
//! `:124`, `:134`). The launch dispatch `projectMany` (`:9`), report
//! (`:63`) and `exl3Group` (`:146`) need the unported CUDA engine/kernels and
//! stay device gaps.
//!
//! Labelled adaptation: upstream `Proj` is the CUDA engine's tagged union;
//! here [`ProjShape`] carries only the tag and `(n, k)` the predicates read.

/// The stored projection shape a grouped launch advertises.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProjShape {
    /// `Proj.a4` (`qlinear.Affine4`): `n` output rows of `k` inputs.
    Affine4 { n: usize, k: usize },
    /// `Proj.an` (`qlinear.AffineN`): `n` output rows of `k` inputs.
    AffineN { n: usize, k: usize },
    /// `Proj.ql` (ModelOpt): `n` output rows of `k` inputs.
    Modelopt { n: usize, k: usize },
    /// `Proj.x3` (EXL3): `n` output rows of `k` inputs.
    Exl3 { n: usize, k: usize },
    /// `Proj.x8` (EXLR8): `n` output rows of `k` inputs.
    Exlr8 { n: usize, k: usize },
    /// `Proj.tfq3`: `n` output rows of `k` inputs.
    Tfq3 { n: usize, k: usize },
    /// `Proj.tfq5`: `n` output rows of `k` inputs.
    Tfq5 { n: usize, k: usize },
    /// `Proj.bf`: `n` output rows of `k` inputs.
    Bf16 { n: usize, k: usize },
}

impl ProjShape {
    /// `Proj.outputs()`: the projection's output width `n`.
    #[must_use]
    pub fn outputs(self) -> usize {
        match self {
            ProjShape::Affine4 { n, .. }
            | ProjShape::AffineN { n, .. }
            | ProjShape::Modelopt { n, .. }
            | ProjShape::Exl3 { n, .. }
            | ProjShape::Exlr8 { n, .. }
            | ProjShape::Tfq3 { n, .. }
            | ProjShape::Tfq5 { n, .. }
            | ProjShape::Bf16 { n, .. } => n,
        }
    }

    /// `Proj.inputs()`: the projection's input width `k`.
    #[must_use]
    pub fn inputs(self) -> usize {
        match self {
            ProjShape::Affine4 { k, .. }
            | ProjShape::AffineN { k, .. }
            | ProjShape::Modelopt { k, .. }
            | ProjShape::Exl3 { k, .. }
            | ProjShape::Exlr8 { k, .. }
            | ProjShape::Tfq3 { k, .. }
            | ProjShape::Tfq5 { k, .. }
            | ProjShape::Bf16 { k, .. } => k,
        }
    }
}

/// Fuses only Qwen3.8 short QKV and Delta shapes that passed same-stack A-B-A
/// screening on GB10 (`cuda_projection_many.zig:78  fn qwen38PromptShape`).
#[must_use]
pub fn qwen38_prompt_shape(ls: &[ProjShape], rows: usize) -> bool {
    if rows > 256 || (ls.len() != 3 && ls.len() != 4) {
        return false;
    }
    for l in ls {
        if !matches!(l, ProjShape::Affine4 { k, .. } if *k == 5120) {
            return false;
        }
    }
    if ls.len() == 3 {
        return ls[0].outputs() == 12288 && ls[1].outputs() == 1024 && ls[2].outputs() == 1024;
    }
    ls[0].outputs() == 10240
        && ls[1].outputs() == 6144
        && ls[2].outputs() == 48
        && ls[3].outputs() == 48
}

/// Large BF16 prompt DeltaNet inputs on the GB10's existing many tile; qkv
/// and z keep their own launches
/// (`cuda_projection_many.zig:87  fn qwen38PairShape`).
#[must_use]
pub fn qwen38_pair_shape(
    ls: &[ProjShape],
    rows: usize,
    prompt: bool,
    pdl: bool,
    int8: bool,
) -> bool {
    if !prompt || !pdl || int8 || rows < 2048 || ls.len() != 4 {
        return false;
    }
    for (l, n) in ls.iter().zip([10240usize, 6144, 48, 48]) {
        if !matches!(l, ProjShape::Affine4 { n: ln, k } if *k == 5120 && *ln == n) {
            return false;
        }
    }
    true
}

/// The large BF16 prompt tile admits only screened projection shapes
/// (`cuda_projection_many.zig:116  pub fn qwen38LargePromptShape`).
#[must_use]
pub fn qwen38_large_prompt_shape(n: usize, k: usize, rows: usize) -> bool {
    if rows < 2048 || k != 5120 {
        return false;
    }
    matches!(n, 48 | 1024 | 6144 | 10240 | 12288 | 17408)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn affine(n: usize) -> ProjShape {
        ProjShape::Affine4 { n, k: 5120 }
    }

    /// Mirrors `cuda_projection_many.zig:95` test "Qwen3.8 pair shape: only
    /// large BF16 GDN prompts on GB10 admit the a and b pair".
    #[test]
    fn qwen38_pair_shape_only_large_bf16_gdn_prompts_on_gb10() {
        let delta = [affine(10240), affine(6144), affine(48), affine(48)];
        for rows in [0usize, 16, 256, 2047, 2048, 4096] {
            for prompt in [false, true] {
                for pdl in [false, true] {
                    for int8 in [false, true] {
                        assert_eq!(
                            qwen38_pair_shape(&delta, rows, prompt, pdl, int8),
                            rows >= 2048 && prompt && pdl && !int8,
                            "rows {rows} prompt {prompt} pdl {pdl} int8 {int8}"
                        );
                    }
                }
            }
        }
        for i in 0..delta.len() {
            let mut other = delta;
            other[i] = ProjShape::Affine4 {
                n: delta[i].outputs(),
                k: 4096,
            };
            assert!(!qwen38_pair_shape(&other, 2048, true, true, false));
            other = delta;
            other[i] = ProjShape::Affine4 {
                n: delta[i].outputs() + 1,
                k: 5120,
            };
            assert!(!qwen38_pair_shape(&other, 2048, true, true, false));
            other[i] = ProjShape::Bf16 {
                n: delta[i].outputs(),
                k: 5120,
            };
            assert!(!qwen38_pair_shape(&other, 2048, true, true, false));
        }
        assert!(!qwen38_pair_shape(&delta[0..3], 2048, true, true, false));
        assert!(!qwen38_pair_shape(
            &[delta[0], delta[1], delta[2], delta[3], delta[3]],
            2048,
            true,
            true,
            false
        ));
    }

    /// Mirrors `cuda_projection_many.zig:124` test "Qwen3.8 fused prompt
    /// admits only screened BF16 projection shapes".
    #[test]
    fn qwen38_fused_prompt_admits_only_screened_shapes() {
        let qkv = [affine(12288), affine(1024), affine(1024)];
        let delta = [affine(10240), affine(6144), affine(48), affine(48)];
        let mlp = [affine(17408), affine(17408)];
        assert!(qwen38_prompt_shape(&qkv, 256));
        assert!(qwen38_prompt_shape(&delta, 17));
        assert!(!qwen38_prompt_shape(&qkv, 257));
        assert!(!qwen38_prompt_shape(&mlp, 128));
    }

    /// Mirrors `cuda_projection_many.zig:134` test "Qwen3.8 GB10 large prompt
    /// tile admits only screened projection shapes".
    #[test]
    fn qwen38_gb10_large_prompt_tile_admits_only_screened_shapes() {
        assert!(qwen38_large_prompt_shape(12288, 5120, 2048));
        assert!(qwen38_large_prompt_shape(17408, 5120, 4096));
        assert!(!qwen38_large_prompt_shape(12288, 5120, 1024));
        assert!(!qwen38_large_prompt_shape(5120, 17408, 2048));
    }

    /// Port-added: the prompt predicate rejects other tags, inputs and row
    /// bounds, and the large-tile whitelist is exact.
    #[test]
    fn qwen38_prompt_tags_inputs_and_large_tile_whitelist_are_exact() {
        let qkv = [affine(12288), affine(1024), affine(1024)];
        for i in 0..qkv.len() {
            let mut other = qkv;
            other[i] = ProjShape::Affine4 {
                n: qkv[i].outputs(),
                k: 4096,
            };
            assert!(!qwen38_prompt_shape(&other, 17));
            other[i] = ProjShape::Bf16 {
                n: qkv[i].outputs(),
                k: 5120,
            };
            assert!(!qwen38_prompt_shape(&other, 17));
        }
        assert!(!qwen38_prompt_shape(&[], 1));
        assert!(qwen38_prompt_shape(&qkv, 0));
        for n in [48usize, 1024, 6144, 10240, 12288, 17408] {
            assert!(qwen38_large_prompt_shape(n, 5120, 2048));
        }
        for n in [0usize, 47, 512, 5120, 8192, 17409] {
            assert!(!qwen38_large_prompt_shape(n, 5120, 2048));
        }
        assert!(!qwen38_large_prompt_shape(12288, 5120, 2047));
        assert_eq!(ProjShape::Modelopt { n: 7, k: 9 }.outputs(), 7);
        assert_eq!(ProjShape::Modelopt { n: 7, k: 9 }.inputs(), 9);
    }
}
