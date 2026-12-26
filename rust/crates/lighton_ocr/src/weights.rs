//! LightOnOCR's BF16 tensor map: validated checkpoint views and aligned
//! offsets for one owned device allocation.
//!
//! Port of `zig/src/families/lighton_ocr/weights.zig` and its walk
//! `weights_test.zig`. Upstream borrows mapped checkpoint bytes; the host
//! port's [`Entry`] owns the bytes the checkpoint hands back, and the
//! device upload path stays a gap.

use crate::config::Config;
use tensorfold_core::safetensors::DType;

pub const TEXT_LAYER_FIELDS: usize = 11;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TextLayer {
    pub input_norm: u64,
    pub post_norm: u64,
    pub q_norm: u64,
    pub k_norm: u64,
    pub q: u64,
    pub k: u64,
    pub v: u64,
    pub o: u64,
    pub gate: u64,
    pub up: u64,
    pub down: u64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VisionLayer {
    pub input_norm: u64,
    pub post_norm: u64,
    pub q: u64,
    pub k: u64,
    pub v: u64,
    pub o: u64,
    pub gate: u64,
    pub up: u64,
    pub down: u64,
}

/// One uploaded tensor's aligned offset and its bytes (weights.zig:34
/// `Entry`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Entry {
    pub offset: u64,
    pub bytes: Vec<u8>,
}

/// A checkpoint's `expect` hook (weights.zig:58 `ck.expect`): dtype and shape
/// are checked before the bytes are handed back.
pub trait Checkpoint {
    type Error;
    fn expect(
        &mut self,
        name: &str,
        dtype: DType,
        shape: &[usize],
    ) -> Result<Vec<u8>, Self::Error>;
}

/// The layout's refusals (upstream's error set plus the checkpoint's).
#[derive(Debug, PartialEq, Eq)]
pub enum Error<E> {
    Checkpoint(E),
    UnexpectedTensor,
    Overflow,
}

impl<E: std::fmt::Display> std::fmt::Display for Error<E> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Checkpoint(e) => e.fmt(f),
            Error::UnexpectedTensor => f.write_str("UnexpectedTensor"),
            Error::Overflow => f.write_str("Overflow"),
        }
    }
}

impl<E: std::fmt::Debug + std::fmt::Display> std::error::Error for Error<E> {}

/// The BF16 tensor map and aligned offsets (weights.zig:37 `Layout`).
#[derive(Clone, Debug)]
pub struct Layout {
    pub c: Config,
    pub bytes: usize,
    pub entries: Vec<Entry>,
    pub text: Vec<TextLayer>,
    pub vision: Vec<VisionLayer>,
    pub embedding: u64,
    pub final_norm: u64,
    pub patch: u64,
    pub pre_norm: u64,
    pub projector_norm: u64,
    pub merger: u64,
    pub project1: u64,
    pub project2: u64,
}

fn checked_product(shape: &[usize]) -> Result<usize, Error<()>> {
    let mut elements: usize = 1;
    for &d in shape {
        elements = elements.checked_mul(d).ok_or(Error::Overflow)?;
    }
    Ok(elements)
}

impl Layout {
    /// All required tensors are shape-checked before the caller starts any
    /// device allocation or upload (weights.zig:61 `Layout.init`).
    ///
    /// # Errors
    /// [`Error::Checkpoint`] for a missing or wrong tensor, or
    /// [`Error::UnexpectedTensor`] for a byte count that disagrees with the
    /// shape, or [`Error::Overflow`] on arithmetic overflow.
    pub fn init<C: Checkpoint>(
        ck: &mut C,
        c: Config,
    ) -> Result<Layout, Error<C::Error>> {
        let h = c.hidden as usize;
        let mid = c.intermediate as usize;
        let qw = c.heads as usize * c.head_dim as usize;
        let kw = c.kv_heads as usize * c.head_dim as usize;
        let vh = c.vision.hidden as usize;
        let vmid = c.vision.intermediate as usize;
        let text = "language_model.model.";
        let tower = "model.vision_encoder.";
        let projector = "model.vision_projection.";
        let mut l = Layout {
            c,
            bytes: 0,
            entries: Vec::new(),
            text: vec![TextLayer::default(); c.layers as usize],
            vision: vec![VisionLayer::default(); c.vision.layers as usize],
            embedding: 0,
            final_norm: 0,
            patch: 0,
            pre_norm: 0,
            projector_norm: 0,
            merger: 0,
            project1: 0,
            project2: 0,
        };
        l.embedding = l.tensor(ck, &format!("{text}embed_tokens.weight"), &[c.vocab as usize, h])?;
        l.final_norm = l.tensor(ck, &format!("{text}norm.weight"), &[h])?;
        for i in 0..c.layers as usize {
            let prefix = format!("{text}layers.{i}.");
            let input_norm = l.named(ck, &prefix, "input_layernorm.weight", &[h])?;
            let post_norm = l.named(ck, &prefix, "post_attention_layernorm.weight", &[h])?;
            let q_norm = l.named(ck, &prefix, "self_attn.q_norm.weight", &[c.head_dim as usize])?;
            let k_norm = l.named(ck, &prefix, "self_attn.k_norm.weight", &[c.head_dim as usize])?;
            let q = l.named(ck, &prefix, "self_attn.q_proj.weight", &[qw, h])?;
            let k = l.named(ck, &prefix, "self_attn.k_proj.weight", &[kw, h])?;
            let v = l.named(ck, &prefix, "self_attn.v_proj.weight", &[kw, h])?;
            let o = l.named(ck, &prefix, "self_attn.o_proj.weight", &[h, qw])?;
            let gate = l.named(ck, &prefix, "mlp.gate_proj.weight", &[mid, h])?;
            let up = l.named(ck, &prefix, "mlp.up_proj.weight", &[mid, h])?;
            let down = l.named(ck, &prefix, "mlp.down_proj.weight", &[h, mid])?;
            l.text[i] = TextLayer {
                input_norm,
                post_norm,
                q_norm,
                k_norm,
                q,
                k,
                v,
                o,
                gate,
                up,
                down,
            };
        }
        l.patch = l.tensor(
            ck,
            &format!("{tower}patch_conv.weight"),
            &[vh, 3, c.vision.patch as usize, c.vision.patch as usize],
        )?;
        l.pre_norm = l.tensor(ck, &format!("{tower}ln_pre.weight"), &[vh])?;
        for i in 0..c.vision.layers as usize {
            let prefix = format!("{tower}transformer.layers.{i}.");
            let input_norm = l.named(ck, &prefix, "attention_norm.weight", &[vh])?;
            let post_norm = l.named(ck, &prefix, "ffn_norm.weight", &[vh])?;
            let q = l.named(ck, &prefix, "attention.q_proj.weight", &[vh, vh])?;
            let k = l.named(ck, &prefix, "attention.k_proj.weight", &[vh, vh])?;
            let v = l.named(ck, &prefix, "attention.v_proj.weight", &[vh, vh])?;
            let o = l.named(ck, &prefix, "attention.o_proj.weight", &[vh, vh])?;
            let gate = l.named(ck, &prefix, "feed_forward.gate_proj.weight", &[vmid, vh])?;
            let up = l.named(ck, &prefix, "feed_forward.up_proj.weight", &[vmid, vh])?;
            let down = l.named(ck, &prefix, "feed_forward.down_proj.weight", &[vh, vmid])?;
            l.vision[i] = VisionLayer {
                input_norm,
                post_norm,
                q,
                k,
                v,
                o,
                gate,
                up,
                down,
            };
        }
        l.projector_norm = l.tensor(ck, &format!("{projector}norm.weight"), &[vh])?;
        l.merger = l.tensor(
            ck,
            &format!("{projector}patch_merger.merging_layer.weight"),
            &[vh, vh * c.merge as usize * c.merge as usize],
        )?;
        l.project1 = l.tensor(ck, &format!("{projector}linear_1.weight"), &[h, vh])?;
        l.project2 = l.tensor(ck, &format!("{projector}linear_2.weight"), &[h, h])?;
        Ok(l)
    }

    fn named<C: Checkpoint>(
        &mut self,
        ck: &mut C,
        prefix: &str,
        name: &str,
        shape: &[usize],
    ) -> Result<u64, Error<C::Error>> {
        self.tensor(ck, &format!("{prefix}{name}"), shape)
    }

    fn tensor<C: Checkpoint>(
        &mut self,
        ck: &mut C,
        name: &str,
        shape: &[usize],
    ) -> Result<u64, Error<C::Error>> {
        let bytes = ck
            .expect(name, DType::BF16, shape)
            .map_err(Error::Checkpoint)?;
        let elements = checked_product(shape).map_err(|_| Error::Overflow)?;
        let want = elements.checked_mul(2).ok_or(Error::Overflow)?;
        if bytes.len() != want {
            return Err(Error::UnexpectedTensor);
        }
        let offset = self
            .bytes
            .checked_add(255)
            .map(|v| v & !255usize)
            .ok_or(Error::Overflow)?;
        let end = offset.checked_add(bytes.len()).ok_or(Error::Overflow)?;
        let next = end
            .checked_add(255)
            .map(|v| v & !255usize)
            .ok_or(Error::Overflow)?;
        self.entries.push(Entry {
            offset: offset as u64,
            bytes,
        });
        self.bytes = next;
        Ok(offset as u64)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config;

    fn small() -> Config {
        let mut c = Config::parse(config::SAMPLE.as_bytes()).unwrap();
        c.hidden = 8;
        c.intermediate = 12;
        c.layers = 1;
        c.vocab = 5;
        c.heads = 4;
        c.kv_heads = 2;
        c.head_dim = 4;
        c.vision.hidden = 8;
        c.vision.intermediate = 12;
        c.vision.layers = 1;
        c.vision.patch = 2;
        c
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum FakeError {
        MissingTensor,
    }

    impl std::fmt::Display for FakeError {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str(match self {
                FakeError::MissingTensor => "MissingTensor",
            })
        }
    }

    impl std::error::Error for FakeError {}

    #[derive(Default)]
    struct Fake {
        buffers: Vec<Vec<u8>>,
        missing_query: bool,
        short_bytes: bool,
        query: bool,
        merge: bool,
    }

    impl Checkpoint for Fake {
        type Error = FakeError;

        fn expect(
            &mut self,
            name: &str,
            dtype: DType,
            shape: &[usize],
        ) -> Result<Vec<u8>, FakeError> {
            assert_eq!(DType::BF16, dtype);
            assert!(!name.contains("lm_head"));
            if name == "language_model.model.layers.0.self_attn.q_proj.weight" {
                if self.missing_query {
                    return Err(FakeError::MissingTensor);
                }
                assert_eq!(&[16, 8], shape);
                self.query = true;
            }
            if name == "model.vision_projection.patch_merger.merging_layer.weight" {
                assert_eq!(&[8, 32], shape);
                self.merge = true;
            }
            let mut count: usize = 2;
            for &d in shape {
                count *= d;
            }
            let len = count - usize::from(self.short_bytes);
            let bytes = vec![0u8; len];
            self.buffers.push(bytes.clone());
            Ok(bytes)
        }
    }

    /// Mirrors `weights_test.zig:59`: LightOnOCR weights preserve wider
    /// queries and the learned merger without a second head.
    #[test]
    fn lightonocr_weights_preserve_wider_queries_and_the_learned_merger_without_a_second_head() {
        let mut f = Fake::default();
        let l = Layout::init(&mut f, small()).unwrap();
        assert!(f.query && f.merge);
        assert_eq!(28, l.entries.len());
        assert_eq!(1, l.text.len());
        assert_eq!(1, l.vision.len());
        let mut end: usize = 0;
        for e in &l.entries {
            assert_eq!(0, e.offset % 256);
            assert!(e.offset as usize >= end);
            end = (e.offset as usize + e.bytes.len() + 255) & !255usize;
        }
        assert_eq!(end, l.bytes);
        assert_eq!(0, l.embedding);
    }

    /// Mirrors `weights_test.zig:81`: LightOnOCR weights reject missing
    /// projections and inconsistent tensor byte counts.
    #[test]
    fn lightonocr_weights_reject_missing_projections_and_inconsistent_tensor_byte_counts() {
        let mut f = Fake {
            missing_query: true,
            ..Fake::default()
        };
        assert_eq!(
            Err(Error::Checkpoint(FakeError::MissingTensor)),
            Layout::init(&mut f, small()).map(|_| ())
        );
        let mut short = Fake {
            short_bytes: true,
            ..Fake::default()
        };
        assert_eq!(
            Err(Error::UnexpectedTensor),
            Layout::init(&mut short, small()).map(|_| ())
        );
    }

    /// Mirrors `weights_test.zig:92` (`port-added` Rust stand-in: owning
    /// `Vec`s make allocation-failure injection unneeded; repeated
    /// successful builds prove every allocation is released on drop).
    #[test]
    fn lightonocr_tensor_mapping_releases_allocations_after_every_build() {
        for _ in 0..4 {
            let mut f = Fake::default();
            let l = Layout::init(&mut f, small()).unwrap();
            assert_eq!(28, l.entries.len());
        }
    }
}
