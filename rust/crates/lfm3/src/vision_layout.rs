//! LFM3-VL's 138 dense BF16 vision tensors: names, shapes and admission against a
//! checkpoint index, without Metal.
//!
//! Port of `zig/src/families/lfm3/vision_layout.zig` (119 lines). References are a
//! generic `Ref` the caller's index supplies (the upstream `Layout(Ref)`).

use std::collections::HashSet;

pub const WIDTH: usize = 1024;
pub const INTERMEDIATE: usize = 2560;
pub const DEPTH: usize = 14;
/// The official exports' `vision_tower.` and `multi_modal_projector.` tensors: all
/// admitted, none left over.
pub const TENSOR_COUNT: usize = 138;
/// The safetensors index's most dimensions (`safetensors.max_rank`).
pub const MAX_RANK: usize = 5;

/// What a checkpoint index holds for one tensor: the owner's handle to it, its header
/// and the bytes behind it.
/// Upstream: `vision_layout.zig:34  pub fn Found`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Found<Ref> {
    pub r#ref: Ref,
    pub bf16: bool,
    pub rank: usize,
    pub shape: [usize; MAX_RANK],
    pub offset: usize,
    pub bytes: usize,
    /// The length of the buffer the tensor sits in.
    pub storage: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Conv<Ref> {
    pub in_: Ref,
    pub out: Ref,
    pub spatial: Ref,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Attention<Ref> {
    pub q: Ref,
    pub k: Ref,
    pub v: Ref,
    pub out: Ref,
    pub q_norm: Ref,
    pub k_norm: Ref,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mixer<Ref> {
    Conv(Conv<Ref>),
    Attention(Attention<Ref>),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Layer<Ref> {
    pub operator_norm: Ref,
    pub ffn_norm: Ref,
    pub gate: Ref,
    pub up: Ref,
    pub down: Ref,
    pub mixer: Mixer<Ref>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Weights<Ref> {
    pub patch: Ref,
    pub norm: Ref,
    pub blocks: [Layer<Ref>; DEPTH],
    pub projector_norm: Ref,
    pub projector_norm_bias: Ref,
    pub linear1: Ref,
    pub bias1: Ref,
    pub linear2: Ref,
    pub bias2: Ref,
}

/// The checkpoint index the layout reads: `find(name)`, `None` when absent, and
/// `keys()`, every name it holds.
/// Upstream: `vision_layout.zig:76  load`'s `source` parameter.
pub trait Source<Ref: Copy> {
    fn find(&self, name: &str) -> Option<Found<Ref>>;
    fn keys(&self) -> Vec<String>;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    MissingTensor,
    UnexpectedLfm3VisionTensor,
    TensorBytes,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::MissingTensor => "MissingTensor",
            Error::UnexpectedLfm3VisionTensor => "UnexpectedLfm3VisionTensor",
            Error::TensorBytes => "TensorBytes",
        })
    }
}

impl std::error::Error for Error {}

struct Loader<'a, Ref: Copy, S: Source<Ref>> {
    source: &'a S,
    seen: HashSet<String>,
    marker: std::marker::PhantomData<Ref>,
}

impl<Ref: Copy, S: Source<Ref>> Loader<'_, Ref, S> {
    fn get(&mut self, prefix: &str, suffix: &str, shape: &[usize]) -> Result<Ref, Error> {
        let name = format!("{prefix}{suffix}");
        let t = self.source.find(&name).ok_or(Error::MissingTensor)?;
        if !t.bf16 || t.rank != shape.len() || t.shape[..t.rank] != *shape {
            return Err(Error::UnexpectedLfm3VisionTensor);
        }
        let mut bytes = 2usize;
        for &dim in shape {
            bytes = bytes.checked_mul(dim).ok_or(Error::TensorBytes)?;
        }
        let end = t.offset.checked_add(bytes).ok_or(Error::TensorBytes)?;
        if t.bytes != bytes || end > t.storage || t.offset % 4 != 0 {
            return Err(Error::TensorBytes);
        }
        self.seen.insert(name);
        Ok(t.r#ref)
    }
}

/// The tower's tensors from `source`.
/// Upstream: `vision_layout.zig:76  pub fn load`.
pub fn load<Ref: Copy, S: Source<Ref>>(source: &S) -> Result<Weights<Ref>, Error> {
    let mut l = Loader {
        source,
        seen: HashSet::new(),
        marker: std::marker::PhantomData,
    };
    let patch = l.get("vision_tower.", "patchifier.weight", &[WIDTH, 1536])?;
    let norm = l.get("vision_tower.", "embedding_norm.weight", &[WIDTH])?;
    let projector_norm = l.get("multi_modal_projector.", "layer_norm.weight", &[WIDTH])?;
    let projector_norm_bias = l.get("multi_modal_projector.", "layer_norm.bias", &[WIDTH])?;
    let linear1 = l.get("multi_modal_projector.", "linear_1.weight", &[4096, 4096])?;
    let bias1 = l.get("multi_modal_projector.", "linear_1.bias", &[4096])?;
    let linear2 = l.get("multi_modal_projector.", "linear_2.weight", &[2048, 4096])?;
    let bias2 = l.get("multi_modal_projector.", "linear_2.bias", &[2048])?;
    let mut blocks = Vec::with_capacity(DEPTH);
    for i in 0..DEPTH {
        let p = format!("vision_tower.layers.{i}.");
        let layer = Layer {
            operator_norm: l.get(&p, "operator_norm.weight", &[WIDTH])?,
            ffn_norm: l.get(&p, "ffn_norm.weight", &[WIDTH])?,
            gate: l.get(&p, "feed_forward.w1.weight", &[INTERMEDIATE, WIDTH])?,
            up: l.get(&p, "feed_forward.w3.weight", &[INTERMEDIATE, WIDTH])?,
            down: l.get(&p, "feed_forward.w2.weight", &[WIDTH, INTERMEDIATE])?,
            mixer: if i >= 2 && i % 2 == 0 {
                Mixer::Attention(Attention {
                    q: l.get(&p, "self_attn.q_proj.weight", &[WIDTH, WIDTH])?,
                    k: l.get(&p, "self_attn.k_proj.weight", &[512, WIDTH])?,
                    v: l.get(&p, "self_attn.v_proj.weight", &[512, WIDTH])?,
                    out: l.get(&p, "self_attn.out_proj.weight", &[WIDTH, WIDTH])?,
                    q_norm: l.get(&p, "self_attn.q_layernorm.weight", &[64])?,
                    k_norm: l.get(&p, "self_attn.k_layernorm.weight", &[64])?,
                })
            } else {
                Mixer::Conv(Conv {
                    in_: l.get(&p, "conv.in_proj.weight", &[3 * WIDTH, WIDTH])?,
                    out: l.get(&p, "conv.out_proj.weight", &[WIDTH, WIDTH])?,
                    spatial: l.get(&p, "conv.spatial_conv.weight", &[WIDTH, 3, 3, 1])?,
                })
            },
        };
        blocks.push(layer);
    }
    for name in source.keys() {
        if (name.starts_with("vision_tower.") || name.starts_with("multi_modal_projector."))
            && !l.seen.contains(&name)
        {
            return Err(Error::UnexpectedLfm3VisionTensor);
        }
    }
    if l.seen.len() != TENSOR_COUNT {
        return Err(Error::UnexpectedLfm3VisionTensor);
    }
    let blocks: [Layer<Ref>; DEPTH] = blocks
        .try_into()
        .map_err(|_| Error::UnexpectedLfm3VisionTensor)?;
    Ok(Weights {
        patch,
        norm,
        blocks,
        projector_norm,
        projector_norm_bias,
        linear1,
        bias1,
        linear2,
        bias2,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    type Ref = u32;
    type FoundRef = Found<Ref>;
    type Table = HashMap<String, FoundRef>;

    fn official() -> Table {
        let mut table: Table = HashMap::new();
        let mut offset = 0usize;
        let mut line_no: Ref = 0;
        for line in include_str!("../fixtures/vision_tensors.tsv").lines() {
            if line.is_empty() {
                continue;
            }
            let mut fields = line.split('\t');
            let name = fields.next().unwrap();
            assert_eq!(fields.next().unwrap(), "BF16");
            let mut found = FoundRef {
                r#ref: line_no,
                bf16: true,
                rank: 0,
                shape: [1; MAX_RANK],
                offset,
                bytes: 2,
                storage: 0,
            };
            for dim in fields.next().unwrap().split(',') {
                found.shape[found.rank] = dim.parse().unwrap();
                found.bytes *= found.shape[found.rank];
                found.rank += 1;
            }
            offset += found.bytes;
            table.insert(name.to_string(), found);
            line_no += 1;
        }
        assert_eq!(table.len(), TENSOR_COUNT);
        for found in table.values_mut() {
            found.storage = offset;
        }
        table
    }

    struct Index<'a> {
        table: &'a Table,
    }

    impl Source<Ref> for Index<'_> {
        fn find(&self, name: &str) -> Option<FoundRef> {
            self.table.get(name).copied()
        }
        fn keys(&self) -> Vec<String> {
            self.table.keys().cloned().collect()
        }
    }

    fn load_table(table: &Table) -> Result<Weights<Ref>, Error> {
        load(&Index { table })
    }

    fn ref_of(table: &Table, name: &str) -> Ref {
        table.get(name).unwrap().r#ref
    }

    /// Mirrors admission_test.zig:211 "LFM3 vision tensors: the official 138 load into
    /// the layout the tower kernels read".
    #[test]
    fn official_vision_tensors_load_into_the_tower_layout() {
        let mut table = official();
        let w = load_table(&table).unwrap();
        assert_eq!(w.patch, ref_of(&table, "vision_tower.patchifier.weight"));
        assert_eq!(w.norm, ref_of(&table, "vision_tower.embedding_norm.weight"));
        assert_eq!(w.bias2, ref_of(&table, "multi_modal_projector.linear_2.bias"));
        assert_eq!(
            w.projector_norm_bias,
            ref_of(&table, "multi_modal_projector.layer_norm.bias")
        );
        assert_eq!(
            w.blocks[13].down,
            ref_of(&table, "vision_tower.layers.13.feed_forward.w2.weight")
        );
        let Mixer::Conv(conv) = w.blocks[1].mixer else {
            panic!("layer 1 is conv");
        };
        assert_eq!(
            conv.spatial,
            ref_of(&table, "vision_tower.layers.1.conv.spatial_conv.weight")
        );
        let mut attention_count = 0;
        for (i, block) in w.blocks.iter().enumerate() {
            match &block.mixer {
                Mixer::Conv(_) => assert!(i < 2 || i % 2 == 1),
                Mixer::Attention(m) => {
                    assert!(i >= 2 && i % 2 == 0);
                    attention_count += 1;
                    let name = format!("vision_tower.layers.{i}.self_attn.k_layernorm.weight");
                    assert_eq!(m.k_norm, ref_of(&table, &name));
                }
            }
        }
        assert_eq!(attention_count, 6);
        // text tensors beside the tower are not its to refuse
        table.insert(
            "language_model.model.layers.0.operator_norm.weight".to_string(),
            table["vision_tower.layers.0.ffn_norm.weight"],
        );
        load_table(&table).unwrap();
    }

    /// Mirrors admission_test.zig:238 "LFM3 vision tensors: every missing tensor stops the
    /// load by name".
    #[test]
    fn every_missing_vision_tensor_stops_the_load() {
        let mut table = official();
        let names: Vec<String> = table.keys().cloned().collect();
        for name in names {
            let kept = table.remove(&name).unwrap();
            assert_eq!(load_table(&table), Err(Error::MissingTensor), "removing {name}");
            table.insert(name, kept);
        }
        load_table(&table).unwrap();
    }

    /// Mirrors admission_test.zig:257 "LFM3 vision tensors: an unexpected vision or
    /// projector tensor stops the load, one outside them does not".
    #[test]
    fn unexpected_vision_or_projector_tensor_stops_the_load() {
        let mut table = official();
        let template = table["vision_tower.layers.0.ffn_norm.weight"];
        for name in [
            "vision_tower.layers.14.operator_norm.weight",
            "vision_tower.layers.0.self_attn.q_proj.weight",
            "vision_tower.layers.2.conv.in_proj.weight",
            "vision_tower.patchifier.bias",
            "vision_tower.post_layernorm.weight",
            "multi_modal_projector.linear_3.weight",
            "vision_tower_extra",
        ] {
            table.insert(name.to_string(), template);
            let outcome = load_table(&table);
            table.remove(name);
            if name.starts_with("vision_tower_extra") {
                outcome.unwrap();
            } else {
                assert_eq!(
                    outcome,
                    Err(Error::UnexpectedLfm3VisionTensor),
                    "{name}"
                );
            }
        }
        load_table(&table).unwrap();
    }

    /// Mirrors admission_test.zig:280 "LFM3 vision tensors: a wrong type, shape, size or
    /// place stops the load".
    #[test]
    fn wrong_type_shape_size_or_place_stops_the_load() {
        let mut table = official();
        for name in [
            "vision_tower.patchifier.weight",
            "vision_tower.layers.0.conv.spatial_conv.weight",
            "vision_tower.layers.2.self_attn.k_proj.weight",
            "vision_tower.layers.13.feed_forward.w3.weight",
            "multi_modal_projector.linear_1.weight",
            "multi_modal_projector.linear_2.bias",
        ] {
            let good = table[name];
            let mut bad = good;
            bad.bf16 = false;
            table.insert(name.to_string(), bad);
            assert_eq!(load_table(&table), Err(Error::UnexpectedLfm3VisionTensor));
            bad = good;
            bad.shape[0] += 1;
            table.insert(name.to_string(), bad);
            assert_eq!(load_table(&table), Err(Error::UnexpectedLfm3VisionTensor));
            bad = good;
            bad.shape[bad.rank] = 1;
            bad.rank += 1;
            table.insert(name.to_string(), bad);
            assert_eq!(load_table(&table), Err(Error::UnexpectedLfm3VisionTensor));
            bad = good;
            bad.rank -= 1;
            table.insert(name.to_string(), bad);
            assert_eq!(load_table(&table), Err(Error::UnexpectedLfm3VisionTensor));
            bad = good;
            bad.bytes -= 2;
            table.insert(name.to_string(), bad);
            assert_eq!(load_table(&table), Err(Error::TensorBytes));
            bad = good;
            bad.offset += 2;
            table.insert(name.to_string(), bad);
            assert_eq!(load_table(&table), Err(Error::TensorBytes));
            bad = good;
            bad.storage = good.offset + good.bytes - 2;
            table.insert(name.to_string(), bad);
            assert_eq!(load_table(&table), Err(Error::TensorBytes));
            table.insert(name.to_string(), good);
        }
        load_table(&table).unwrap();
    }
}
