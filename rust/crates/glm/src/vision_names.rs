//! GLM-5.3-Flash's image tower tensors: names under either checkpoint prefix,
//! shapes and conv layouts (every backend).
//!
//! Port of `zig/src/families/glm/vision_names.zig` (188 lines): the whole
//! host plan, layout arrangement and transpose, with all seven upstream tests
//! mirrored from `vision_names_test.zig`.

use std::collections::HashMap;

use crate::vision_config as vc;

/// The tower's prefixes: the original checkpoint's, then mlx-vlm's.
///
/// Upstream: `vision_names.zig:5  pub const prefixes`.
pub const PREFIXES: [&str; 2] = ["model.visual.", "vision_tower."];

/// A top-level tower tensor's place, named as the Metal tower's fields.
///
/// Upstream: `vision_names.zig:8  pub const Part`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Part {
    PatchW,
    PatchB,
    PostNorm,
    DownW,
    DownB,
    MProj,
    MNormW,
    MNormB,
    MGate,
    MUp,
    MDown,
}

/// A block tensor's place, named as the Metal tower's block fields.
///
/// Upstream: `vision_names.zig:10  pub const BlockPart`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlockPart {
    Norm1,
    Norm2,
    QkvW,
    QkvB,
    ProjW,
    ProjB,
    QNorm,
    KNorm,
    GateW,
    GateB,
    UpW,
    UpB,
    DownW,
    DownB,
}

/// Where a tower tensor belongs in the tower.
///
/// Upstream: `vision_names.zig:12  pub const Place`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Place {
    Top(Part),
    Block { i: usize, part: BlockPart },
}

/// A tower tensor: its name after the prefix, its bf16 shape in the original
/// (PyTorch) layout and its place.
///
/// Upstream: `vision_names.zig:15  pub const Spec`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Spec {
    pub suffix: String,
    pub shape: Vec<usize>,
    pub place: Place,
}

/// The block tensor table (14 entries), before the per-layer suffix prefix.
const BLOCK: [(&str, BlockPart, &[usize]); 14] = [
    ("norm1.weight", BlockPart::Norm1, &[vc::HIDDEN as usize]),
    ("norm2.weight", BlockPart::Norm2, &[vc::HIDDEN as usize]),
    (
        "attn.qkv.weight",
        BlockPart::QkvW,
        &[3 * vc::HIDDEN as usize, vc::HIDDEN as usize],
    ),
    ("attn.qkv.bias", BlockPart::QkvB, &[3 * vc::HIDDEN as usize]),
    (
        "attn.proj.weight",
        BlockPart::ProjW,
        &[vc::HIDDEN as usize, vc::HIDDEN as usize],
    ),
    ("attn.proj.bias", BlockPart::ProjB, &[vc::HIDDEN as usize]),
    ("attn.q_norm.weight", BlockPart::QNorm, &[vc::HEAD_DIM as usize]),
    ("attn.k_norm.weight", BlockPart::KNorm, &[vc::HEAD_DIM as usize]),
    (
        "mlp.gate_proj.weight",
        BlockPart::GateW,
        &[vc::MLP_INTER as usize, vc::HIDDEN as usize],
    ),
    ("mlp.gate_proj.bias", BlockPart::GateB, &[vc::MLP_INTER as usize]),
    (
        "mlp.up_proj.weight",
        BlockPart::UpW,
        &[vc::MLP_INTER as usize, vc::HIDDEN as usize],
    ),
    ("mlp.up_proj.bias", BlockPart::UpB, &[vc::MLP_INTER as usize]),
    (
        "mlp.down_proj.weight",
        BlockPart::DownW,
        &[vc::HIDDEN as usize, vc::MLP_INTER as usize],
    ),
    (
        "mlp.down_proj.bias",
        BlockPart::DownB,
        &[vc::HIDDEN as usize],
    ),
];

/// The number of tower tensors: the head, every block and the tail.
///
/// Upstream: `vision_names.zig:41  pub const count`.
pub const COUNT: usize =
    2 + vc::DEPTH as usize * BLOCK.len() + 9;

/// Every tower tensor, in the Metal tower's buffer order.
///
/// Upstream: `vision_names.zig:44  pub const tensors` (comptime generated).
pub fn tensors() -> Vec<Spec> {
    let mut out = Vec::with_capacity(COUNT);
    // head
    out.push(Spec {
        suffix: "patch_embed.proj.weight".into(),
        shape: vec![
            vc::HIDDEN as usize,
            3,
            vc::TEMPORAL as usize,
            vc::PATCH as usize,
            vc::PATCH as usize,
        ],
        place: Place::Top(Part::PatchW),
    });
    out.push(Spec {
        suffix: "patch_embed.proj.bias".into(),
        shape: vec![vc::HIDDEN as usize],
        place: Place::Top(Part::PatchB),
    });
    // blocks
    for i in 0..vc::DEPTH as usize {
        for (suffix, part, shape) in BLOCK {
            out.push(Spec {
                suffix: format!("blocks.{i}.{suffix}"),
                shape: shape.to_vec(),
                place: Place::Block { i, part },
            });
        }
    }
    // tail
    let tail: [(&str, Part, Vec<usize>); 9] = [
        (
            "post_layernorm.weight",
            Part::PostNorm,
            vec![vc::HIDDEN as usize],
        ),
        (
            "downsample.weight",
            Part::DownW,
            vec![
                vc::OUT_HIDDEN as usize,
                vc::HIDDEN as usize,
                vc::MERGE as usize,
                vc::MERGE as usize,
            ],
        ),
        ("downsample.bias", Part::DownB, vec![vc::OUT_HIDDEN as usize]),
        (
            "merger.proj.weight",
            Part::MProj,
            vec![vc::OUT_HIDDEN as usize, vc::OUT_HIDDEN as usize],
        ),
        (
            "merger.post_projection_norm.weight",
            Part::MNormW,
            vec![vc::OUT_HIDDEN as usize],
        ),
        (
            "merger.post_projection_norm.bias",
            Part::MNormB,
            vec![vc::OUT_HIDDEN as usize],
        ),
        (
            "merger.gate_proj.weight",
            Part::MGate,
            vec![vc::MERGER_INTER as usize, vc::OUT_HIDDEN as usize],
        ),
        (
            "merger.up_proj.weight",
            Part::MUp,
            vec![vc::MERGER_INTER as usize, vc::OUT_HIDDEN as usize],
        ),
        (
            "merger.down_proj.weight",
            Part::MDown,
            vec![vc::OUT_HIDDEN as usize, vc::MERGER_INTER as usize],
        ),
    ];
    for (suffix, part, shape) in tail {
        out.push(Spec {
            suffix: suffix.into(),
            shape,
            place: Place::Top(part),
        });
    }
    out
}

fn index(suffix: &str) -> Option<usize> {
    tensors().iter().position(|t| t.suffix == suffix)
}

/// Why a tower read refused.
///
/// Upstream: `vision_names.zig`'s error set.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VisionNamesError {
    NoVisionTower,
    MixedVisionTower,
    PartialVisionTower,
    BadVisionShape,
    MissingTensor,
    UnexpectedTensor,
}

impl std::fmt::Display for VisionNamesError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            VisionNamesError::NoVisionTower => "NoVisionTower",
            VisionNamesError::MixedVisionTower => "MixedVisionTower",
            VisionNamesError::PartialVisionTower => "PartialVisionTower",
            VisionNamesError::BadVisionShape => "BadVisionShape",
            VisionNamesError::MissingTensor => "MissingTensor",
            VisionNamesError::UnexpectedTensor => "UnexpectedTensor",
        })
    }
}

impl std::error::Error for VisionNamesError {}

const WORDS: usize = COUNT.div_ceil(64);

fn set_bit(bits: &mut [u64; WORDS], at: usize) {
    bits[at / 64] |= 1u64 << (at % 64);
}

fn count_bits(bits: &[u64; WORDS]) -> usize {
    bits.iter().map(|w| w.count_ones() as usize).sum()
}

/// A checkpoint's names counted under each prefix, with the tower tensors each
/// prefix holds.
///
/// Upstream: `vision_names.zig:88  pub const Tally`.
#[derive(Clone, Debug)]
pub struct Tally {
    pub names: [usize; 2],
    pub held: [[u64; WORDS]; 2],
}

impl Default for Tally {
    fn default() -> Tally {
        Tally {
            names: [0; 2],
            held: [[0; WORDS]; 2],
        }
    }
}

impl Tally {
    /// Count one checkpoint tensor name under the prefixes it starts with.
    ///
    /// Upstream: `vision_names.zig:92  pub fn add`.
    pub fn add(&mut self, name: &str) {
        for (i, p) in PREFIXES.iter().enumerate() {
            if let Some(rest) = name.strip_prefix(p) {
                self.names[i] += 1;
                if let Some(at) = index(rest) {
                    set_bit(&mut self.held[i], at);
                }
            }
        }
    }

    /// The one prefix the whole tower is stored under; none, both or a partial
    /// tower refuses.
    ///
    /// Upstream: `vision_names.zig:102  pub fn tower`.
    ///
    /// # Errors
    /// [`VisionNamesError::MixedVisionTower`], [`VisionNamesError::NoVisionTower`]
    /// or [`VisionNamesError::PartialVisionTower`].
    pub fn tower(&self) -> Result<&'static str, VisionNamesError> {
        if self.names[0] > 0 && self.names[1] > 0 {
            return Err(VisionNamesError::MixedVisionTower);
        }
        let Some(i) = self.names.iter().position(|&n| n > 0) else {
            return Err(VisionNamesError::NoVisionTower);
        };
        if count_bits(&self.held[i]) < COUNT {
            return Err(VisionNamesError::PartialVisionTower);
        }
        Ok(PREFIXES[i])
    }
}

/// How a stored tensor's elements lie: as `Spec.shape`, or a conv kernel
/// channels-last as mlx-vlm saves it.
///
/// Upstream: `vision_names.zig:120  pub const Layout`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Layout {
    Original,
    ChannelsLast,
}

fn conv(spec: &Spec) -> bool {
    matches!(spec.place, Place::Top(Part::PatchW) | Place::Top(Part::DownW))
}

/// `stored`'s layout of `spec`'s tensor; null for any other shape (only the
/// two conv kernels have a second layout).
///
/// Upstream: `vision_names.zig:126  pub fn layoutOf`.
#[must_use]
pub fn layout_of(spec: &Spec, stored: &[usize]) -> Option<Layout> {
    let s = &spec.shape;
    if stored == s.as_slice() {
        return Some(Layout::Original);
    }
    if !conv(spec)
        || stored.len() != s.len()
        || stored[0] != s[0]
        || stored[stored.len() - 1] != s[1]
    {
        return None;
    }
    if stored[1..stored.len() - 1] == s[2..] {
        Some(Layout::ChannelsLast)
    } else {
        None
    }
}

/// The row transpose ([a][b] to [b][a]) putting a conv kernel in the layout
/// the towers read; null: read as stored.
///
/// Upstream: `vision_names.zig:135  pub fn transposeOf`.
#[must_use]
pub fn transpose_of(spec: &Spec, layout: Layout) -> Option<[usize; 2]> {
    if !conv(spec) {
        return None;
    }
    let s = &spec.shape;
    let taps = s[2..].iter().product::<usize>();
    let Place::Top(top) = spec.place else {
        return None;
    };
    match top {
        Part::PatchW => {
            if layout == Layout::ChannelsLast {
                Some([taps, s[1]])
            } else {
                None
            }
        }
        _ => {
            if layout == Layout::Original {
                Some([s[1], taps])
            } else {
                None
            }
        }
    }
}

/// For the conv kernel stored under `suffix` with shape `stored`, its row
/// transpose (null: none or not a kernel).
///
/// Upstream: `vision_names.zig:146  pub fn arrangement`.
///
/// # Errors
/// [`VisionNamesError::BadVisionShape`] for a conv kernel with a third shape.
pub fn arrangement(suffix: &str, stored: &[usize]) -> Result<Option<[usize; 2]>, VisionNamesError> {
    let Some(spec) = index(suffix).map(|i| tensors().remove(i)) else {
        return Ok(None);
    };
    if !conv(&spec) {
        return Ok(None);
    }
    let Some(layout) = layout_of(&spec, stored) else {
        return Err(VisionNamesError::BadVisionShape);
    };
    Ok(transpose_of(&spec, layout))
}

/// `src`'s rows of a * b elements into `dst`, each row's [a][b] transposed to
/// [b][a].
///
/// Upstream: `vision_names.zig:156  pub fn transposeRows`.
pub fn transpose_rows(dst: &mut [u16], src: &[u16], a: usize, b: usize) {
    assert!(dst.len() == src.len() && src.len() % (a * b) == 0);
    let mut r = 0;
    while r < src.len() {
        for i in 0..a {
            for j in 0..b {
                dst[r + j * a + i] = src[r + i * b + j];
            }
        }
        r += a * b;
    }
}

/// A stored tensor's dtype as the plan reads it.
///
/// Upstream: `vision_names_test.zig:6  const DType`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DType {
    Bf16,
    F16,
    U32,
}

/// What the tower plan needs of a source: its dtype and stored shape
/// (upstream's comptime `Src` with `.dtype` and `.shape`).
pub trait VisionSource: Clone {
    fn dtype(&self) -> DType;
    fn shape(&self) -> &[usize];
}

/// A tower tensor as stored: its spec, full name, source and layout.
///
/// Upstream: `vision_names.zig:166  pub fn Planned`.
#[derive(Clone, Debug)]
pub struct Planned<S> {
    pub spec: Spec,
    pub name: String,
    pub src: S,
    pub layout: Layout,
}

/// Every tower tensor under `prefix` in `srcs` (stored names to sources),
/// bf16 or refused.
///
/// Upstream: `vision_names.zig:169  pub fn plan`.
///
/// # Errors
/// [`VisionNamesError::MissingTensor`] or [`VisionNamesError::UnexpectedTensor`].
pub fn plan<S: VisionSource>(
    prefix: &str,
    srcs: &HashMap<String, S>,
) -> Result<Vec<Planned<S>>, VisionNamesError> {
    let all = tensors();
    let mut out = Vec::with_capacity(COUNT);
    for spec in all {
        let name = format!("{prefix}{}", spec.suffix);
        let Some(src) = srcs.get(&name) else {
            return Err(VisionNamesError::MissingTensor);
        };
        let layout = if src.dtype() == DType::Bf16 {
            layout_of(&spec, src.shape())
        } else {
            None
        };
        let Some(layout) = layout else {
            return Err(VisionNamesError::UnexpectedTensor);
        };
        out.push(Planned {
            spec,
            name,
            src: src.clone(),
            layout,
        });
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;

    const NAMINGS: [&str; 2] = ["model.visual.", "vision_tower."];
    const LM: [&str; 3] = [
        "language_model.model.embed_tokens.weight",
        "language_model.model.layers.0.self_attn.kv_b_proj.weight",
        "language_model.lm_head.weight",
    ];

    #[derive(Clone, Debug)]
    struct Src {
        dtype: DType,
        shape: Vec<usize>,
    }

    impl VisionSource for Src {
        fn dtype(&self) -> DType {
            self.dtype
        }
        fn shape(&self) -> &[usize] {
            &self.shape
        }
    }

    fn patch_last() -> Vec<usize> {
        vec![
            vc::HIDDEN as usize,
            vc::TEMPORAL as usize,
            vc::PATCH as usize,
            vc::PATCH as usize,
            3,
        ]
    }

    fn down_last() -> Vec<usize> {
        vec![
            vc::OUT_HIDDEN as usize,
            vc::MERGE as usize,
            vc::MERGE as usize,
            vc::HIDDEN as usize,
        ]
    }

    fn index_text(prefix: Option<&str>, skip: Option<&str>, extra: &[&str]) -> String {
        let mut names: Vec<String> = LM.iter().map(|s| (*s).to_string()).collect();
        if let Some(p) = prefix {
            for t in tensors() {
                if skip == Some(t.suffix.as_str()) {
                    continue;
                }
                names.push(format!("{p}{}", t.suffix));
            }
        }
        names.extend(extra.iter().map(|s| (*s).to_string()));
        let mut text = String::from("{\"metadata\": {\"total_size\": 1}, \"weight_map\": {");
        for (i, n) in names.iter().enumerate() {
            if i > 0 {
                text.push_str(", ");
            }
            text.push_str(&format!(
                "\"{n}\": \"model-0000{}-of-00003.safetensors\"",
                i % 3 + 1
            ));
        }
        text.push_str("}}");
        text
    }

    fn tower_of(text: &str) -> Result<&'static str, VisionNamesError> {
        let doc: Value = serde_json::from_str(text).unwrap();
        let mut tally = Tally::default();
        for k in doc["weight_map"].as_object().unwrap().keys() {
            tally.add(k);
        }
        tally.tower()
    }

    fn headers(prefix: &str, mlx: bool) -> HashMap<String, Src> {
        let mut out = HashMap::new();
        for n in LM {
            out.insert(
                n.to_string(),
                Src {
                    dtype: DType::U32,
                    shape: vec![8, 8],
                },
            );
        }
        let all = tensors();
        for t in all {
            let shape = if !mlx {
                t.shape.clone()
            } else if t.place == Place::Top(Part::PatchW) {
                patch_last()
            } else if t.place == Place::Top(Part::DownW) {
                down_last()
            } else {
                t.shape.clone()
            };
            out.insert(
                format!("{prefix}{}", t.suffix),
                Src {
                    dtype: DType::Bf16,
                    shape,
                },
            );
        }
        out
    }

    fn arranged(p: &Planned<Src>, stored: &[u16]) -> Vec<u16> {
        let mut out = stored.to_vec();
        if let Some([a, b]) = transpose_of(&p.spec, p.layout) {
            transpose_rows(&mut out, stored, a, b);
        }
        out
    }

    #[test]
    fn glm_vision_names_the_original_and_mlxv_lms_naming_plan_the_same_tower() {
        // upstream vision_names_test.zig:48
        let p0 = tower_of(&index_text(Some(NAMINGS[0]), None, &[])).unwrap();
        let p1 = tower_of(&index_text(Some(NAMINGS[1]), None, &[])).unwrap();
        assert_eq!(NAMINGS[0], p0);
        assert_eq!(NAMINGS[1], p1);
        let srcs0 = headers(p0, false);
        let srcs1 = headers(p1, true);
        let plans0 = plan(p0, &srcs0).unwrap();
        let plans1 = plan(p1, &srcs1).unwrap();
        assert_eq!(347, plans0.len());
        assert_eq!(
            "model.visual.blocks.0.attn.k_norm.weight",
            plans0[2 + 7].name
        );
        assert_eq!(
            "vision_tower.blocks.0.attn.k_norm.weight",
            plans1[2 + 7].name
        );
        for (x, y) in plans0.iter().zip(plans1.iter()) {
            assert_eq!(x.spec.suffix, y.spec.suffix);
            assert_eq!(&x.name[NAMINGS[0].len()..], &y.name[NAMINGS[1].len()..]);
            assert_eq!(x.src.dtype, y.src.dtype);
            assert_eq!(x.spec.shape, y.spec.shape);
            assert_eq!(
                std::mem::discriminant(&x.spec.place),
                std::mem::discriminant(&y.spec.place)
            );
            assert_eq!(Layout::Original, x.layout);
            let nx: usize = x.src.shape.iter().product();
            let ny: usize = y.src.shape.iter().product();
            assert_eq!(nx, ny);
        }
        assert_eq!(Layout::ChannelsLast, plans1[0].layout);
        assert_eq!(
            Layout::ChannelsLast,
            plans1[2 + vc::DEPTH as usize * 14 + 1].layout
        );
    }

    #[test]
    fn glm_vision_names_both_layouts_of_the_conv_kernels_reach_the_tower_as_the_same_elements() {
        // upstream vision_names_test.zig:85
        let p0 = NAMINGS[0];
        let p1 = NAMINGS[1];
        let srcs0 = headers(p0, false);
        let srcs1 = headers(p1, true);
        let plans0 = plan(p0, &srcs0).unwrap();
        let plans1 = plan(p1, &srcs1).unwrap();
        let rows = 3usize;
        let pw = 3 * vc::TEMPORAL as usize * vc::PATCH as usize * vc::PATCH as usize;
        let mut torch_p = vec![0u16; rows * pw];
        let mut mlx_p = vec![0u16; rows * pw];
        for (i, v) in torch_p.iter_mut().enumerate() {
            *v = ((i as u32).wrapping_mul(2_654_435_761) >> 7) as u16;
        }
        for o in 0..rows {
            for c in 0..3 {
                for t in 0..vc::TEMPORAL as usize {
                    for h in 0..vc::PATCH as usize {
                        for w in 0..vc::PATCH as usize {
                            mlx_p[o * pw
                                + ((t * vc::PATCH as usize + h) * vc::PATCH as usize + w) * 3
                                + c] = torch_p[o * pw
                                + ((c * vc::TEMPORAL as usize + t) * vc::PATCH as usize + h)
                                    * vc::PATCH as usize
                                + w];
                        }
                    }
                }
            }
        }
        assert_eq!(arranged(&plans0[0], &torch_p), arranged(&plans1[0], &mlx_p));
        assert_eq!(torch_p, arranged(&plans1[0], &mlx_p));
        let dw = vc::HIDDEN as usize * vc::MERGE as usize * vc::MERGE as usize;
        let mut torch_d = vec![0u16; rows * dw];
        let mut mlx_d = vec![0u16; rows * dw];
        for (i, v) in torch_d.iter_mut().enumerate() {
            *v = ((i as u32).wrapping_mul(40_503) >> 3) as u16;
        }
        for o in 0..rows {
            for c in 0..vc::HIDDEN as usize {
                for kh in 0..vc::MERGE as usize {
                    for kw in 0..vc::MERGE as usize {
                        mlx_d[o * dw
                            + (kh * vc::MERGE as usize + kw) * vc::HIDDEN as usize
                            + c] = torch_d[o * dw
                            + (c * vc::MERGE as usize + kh) * vc::MERGE as usize
                            + kw];
                    }
                }
            }
        }
        let down = 2 + vc::DEPTH as usize * 14 + 1;
        assert_eq!(
            arranged(&plans0[down], &torch_d),
            arranged(&plans1[down], &mlx_d)
        );
        assert_eq!(mlx_d, arranged(&plans0[down], &torch_d));
    }

    #[test]
    fn glm_vision_names_cudas_per_tensor_arrangement_matches_the_plans_and_refuses_a_third_kernel_shape() {
        // upstream vision_names_test.zig:125
        let all = tensors();
        let original = all[0].shape.clone();
        assert_eq!(Ok(None), arrangement("patch_embed.proj.weight", &original));
        assert_eq!(
            Ok(Some([392, 3])),
            arrangement("patch_embed.proj.weight", &patch_last())
        );
        assert_eq!(
            Ok(Some([vc::HIDDEN as usize, 4])),
            arrangement(
                "downsample.weight",
                &[vc::OUT_HIDDEN as usize, vc::HIDDEN as usize, 2, 2]
            )
        );
        assert_eq!(Ok(None), arrangement("downsample.weight", &down_last()));
        assert_eq!(Ok(None), arrangement("blocks.0.attn.qkv.weight", &[1, 2]));
        assert_eq!(
            Ok(None),
            arrangement("blocks.0.attn.qkv.weight_scale", &[1, 2])
        );
        assert_eq!(
            Err(VisionNamesError::BadVisionShape),
            arrangement(
                "patch_embed.proj.weight",
                &[vc::HIDDEN as usize, 3, 14, 14, 2]
            )
        );
        assert_eq!(
            Err(VisionNamesError::BadVisionShape),
            arrangement(
                "downsample.weight",
                &[vc::OUT_HIDDEN as usize, 2, vc::HIDDEN as usize, 2]
            )
        );
    }

    #[test]
    fn glm_vision_names_a_tower_under_both_prefixes_refuses() {
        // upstream vision_names_test.zig:140
        assert_eq!(
            Err(VisionNamesError::MixedVisionTower),
            tower_of(&index_text(
                Some("model.visual."),
                None,
                &["vision_tower.blocks.0.attn.proj.bias"]
            ))
        );
        assert_eq!(
            Err(VisionNamesError::MixedVisionTower),
            tower_of(&index_text(
                Some("vision_tower."),
                None,
                &["model.visual.patch_embed.proj.weight"]
            ))
        );
    }

    #[test]
    fn glm_vision_names_a_partial_tower_refuses_under_either_prefix() {
        // upstream vision_names_test.zig:150
        for p in NAMINGS {
            assert_eq!(
                Err(VisionNamesError::PartialVisionTower),
                tower_of(&index_text(Some(p), Some("blocks.23.mlp.down_proj.bias"), &[]))
            );
            assert_eq!(
                Err(VisionNamesError::PartialVisionTower),
                tower_of(&index_text(Some(p), Some("merger.down_proj.weight"), &[]))
            );
            let one = format!("{p}blocks.0.attn.k_norm.weight");
            assert_eq!(
                Err(VisionNamesError::PartialVisionTower),
                tower_of(&index_text(None, None, &[&one]))
            );
            let scale = format!("{p}blocks.0.attn.qkv.weight_scale");
            assert_eq!(Ok(p), tower_of(&index_text(Some(p), None, &[&scale])));
        }
    }

    #[test]
    fn glm_vision_names_a_text_only_index_has_no_tower() {
        // upstream vision_names_test.zig:164
        assert_eq!(
            Err(VisionNamesError::NoVisionTower),
            tower_of(&index_text(None, None, &[]))
        );
        assert_eq!(
            Err(VisionNamesError::NoVisionTower),
            tower_of(&index_text(
                None,
                None,
                &["visual.blocks.0.norm1.weight", "model.vision_tower.x"]
            ))
        );
    }

    #[test]
    fn glm_vision_names_the_plan_refuses_a_missing_mistyped_or_misshapen_tensor() {
        // upstream vision_names_test.zig:172
        let all = tensors();
        for p in NAMINGS {
            let mut srcs = headers(p, false);
            let qkv = format!("{p}blocks.5.attn.qkv.weight");
            srcs.get_mut(&qkv).unwrap().dtype = DType::F16;
            assert_eq!(
                Err(VisionNamesError::UnexpectedTensor),
                plan(p, &srcs).map(|_| ())
            );
            srcs.get_mut(&qkv).unwrap().dtype = DType::Bf16;
            srcs.get_mut(&qkv).unwrap().shape =
                vec![vc::HIDDEN as usize, 3 * vc::HIDDEN as usize];
            assert_eq!(
                Err(VisionNamesError::UnexpectedTensor),
                plan(p, &srcs).map(|_| ())
            );
            srcs.get_mut(&qkv).unwrap().shape = all[2 + 5 * 14 + 2].shape.clone();
            assert!(plan(p, &srcs).is_ok());
            let patch = format!("{p}patch_embed.proj.weight");
            srcs.get_mut(&patch).unwrap().shape = vec![
                vc::HIDDEN as usize,
                3,
                vc::PATCH as usize,
                vc::PATCH as usize,
                vc::TEMPORAL as usize,
            ];
            assert_eq!(
                Err(VisionNamesError::UnexpectedTensor),
                plan(p, &srcs).map(|_| ())
            );
            srcs.get_mut(&patch).unwrap().shape = all[0].shape.clone();
            srcs.remove(&format!("{p}downsample.bias"));
            assert_eq!(
                Err(VisionNamesError::MissingTensor),
                plan(p, &srcs).map(|_| ())
            );
        }
    }
}
