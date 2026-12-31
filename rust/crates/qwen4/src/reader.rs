//! Owned read-only checkpoint maps are admitted completely before any GPU
//! allocation or driver call.
//!
//! Port of `zig/src/families/qwen4/reader.zig` (102 lines). The EXLR8
//! release gate is the [`Release`] trait (upstream imports
//! `exlr8_release.zig` directly; the subsystem's own tranche supplies its
//! impl, and this crate ships a no-release one so the reader's control flow
//! stays exact).

use crate::config::Config;
use crate::fields::{Problem, UnsupportedQwen4};
use tensorfold_flashnext::ngram_geometry as ngram;
use crate::weights::{self, Header, Namespace, SharedExpert, Stats};
use std::path::Path;
use tensorfold_core::checkpoint::Checkpoint;
use tensorfold_safetensors::Tensor;

/// The EXLR8 release gate (upstream `exlr8_release.zig`'s `is`/`open`).
pub trait Release {
    /// Whether the directory is an EXLR8 release.
    fn is(dir: &Path) -> bool;
    /// Open it as the checkpoint.
    fn open(dir: &Path, c: &Config, p: &mut Problem) -> Result<Checkpoint, ReaderError>;
}

/// The build without the EXLR8 subsystem: no directory is a release.
pub struct NoRelease;

impl Release for NoRelease {
    fn is(_dir: &Path) -> bool {
        false
    }

    fn open(_dir: &Path, _c: &Config, _p: &mut Problem) -> Result<Checkpoint, ReaderError> {
        unreachable!("no release is ever open when none is")
    }
}

/// The reader's refusals: the named problem, the checkpoint's, the weights', the n-gram's.
#[derive(Debug)]
pub enum ReaderError {
    Unsupported,
    Checkpoint(String),
    Weights(weights::WeightsError),
    Ngram(ngram::NgramError),
}

impl std::fmt::Display for ReaderError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ReaderError::Unsupported => f.write_str("UnsupportedQwen4"),
            ReaderError::Checkpoint(e) => f.write_str(e),
            ReaderError::Weights(e) => write!(f, "{e}"),
            ReaderError::Ngram(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for ReaderError {}

impl From<UnsupportedQwen4> for ReaderError {
    fn from(_: UnsupportedQwen4) -> Self {
        ReaderError::Unsupported
    }
}

impl From<weights::WeightsError> for ReaderError {
    fn from(e: weights::WeightsError) -> Self {
        ReaderError::Weights(e)
    }
}

impl From<ngram::NgramError> for ReaderError {
    fn from(e: ngram::NgramError) -> Self {
        ReaderError::Ngram(e)
    }
}

impl From<tensorfold_core::checkpoint::OpenError> for ReaderError {
    fn from(e: tensorfold_core::checkpoint::OpenError) -> Self {
        ReaderError::Checkpoint(e.to_string())
    }
}

impl From<tensorfold_safetensors::Error> for ReaderError {
    fn from(e: tensorfold_safetensors::Error) -> Self {
        ReaderError::Checkpoint(e.to_string())
    }
}

/// The admitted checkpoint: its map, merged header, namespace and stats
/// (upstream reader.zig:9 Reader).
pub struct Reader {
    pub checkpoint: Checkpoint,
    pub header: Header,
    pub namespace: Namespace,
    pub stats: Stats,
}

impl Reader {
    pub fn open<R: Release>(
        dir: &Path,
        c: &Config,
        p: &mut Problem,
    ) -> Result<Reader, ReaderError> {
        Reader::open_layout::<R>(dir, c, SharedExpert::Safetensors, p)
    }

    /// The full open: the checkpoint (an EXLR8 release when the directory is
    /// one), the merged header (a duplicate name refuses), the namespace and
    /// norm policy, the weights' admission, then the constants' check
    /// (upstream reader.zig:19 openLayout).
    pub fn open_layout<R: Release>(
        dir: &Path,
        c: &Config,
        shared_expert: SharedExpert,
        p: &mut Problem,
    ) -> Result<Reader, ReaderError> {
        let checkpoint = if R::is(dir) {
            R::open(dir, c, p)?
        } else {
            Checkpoint::open(dir)?
        };
        let mut entries: Vec<(String, tensorfold_safetensors::safetensors::Entry)> = Vec::new();
        let mut seen = std::collections::HashSet::new();
        for (name, entry) in checkpoint.entries() {
            if !seen.insert(name.to_string()) {
                return Err(p.reject(name).into());
            }
            entries.push((name.to_string(), entry.clone()));
        }
        let header = Header::new(entries);
        let ns = namespace(&header, p)?;
        norm_policy(ns, c, p)?;
        let stats = weights::admit_layout(c, ns, &header, shared_expert, p)?;
        let mut out = Reader {
            checkpoint,
            header,
            namespace: ns,
            stats,
        };
        out.constants(c, p)?;
        Ok(out)
    }

    /// The checkpoint closes with the reader (upstream reader.zig:42
    /// close; the port drops the owned map).
    pub fn close(self) {}

    pub fn get(&self, name: &str) -> Result<Tensor<'_>, tensorfold_core::checkpoint::MissingTensor> {
        self.checkpoint
            .get(name)
            .map_err(tensorfold_core::checkpoint::MissingTensor::from)
    }

    /// Every scale and calibration constant finite, and every PLE layer's n-gram
    /// tables matching the geometry it was built with (upstream reader.zig:50
    /// constants).
    fn constants(&mut self, c: &Config, p: &mut Problem) -> Result<(), ReaderError> {
        for name in self.header.keys() {
            let scale = name.ends_with(".input_scale")
                || name.ends_with(".input_scale_2")
                || name.ends_with(".weight_scale_2")
                || (name.ends_with(".weight_scale")
                    && self.header.get(name).is_some_and(|e| {
                        e.dtype == tensorfold_safetensors::dtype::DType::F32
                    }));
            if scale {
                let t = self
                    .get(name)
                    .map_err(|e| ReaderError::Checkpoint(e.to_string()))?;
                let value = f32::from_le_bytes(t.data[0..4].try_into().expect("4 bytes"));
                if !value.is_finite() {
                    return Err(p.reject(name).into());
                }
            }
        }
        let mut ordinal: usize = 0;
        for layer in 0..c.layers {
            if !c.ple[layer] {
                continue;
            }
            let heads = (c.ngram - 1) * c.ngram_heads;
            let stem = format!(
                "{}layers.{layer}.ple.ple_embedding",
                self.namespace.prefix()
            );
            let multiplier_name = format!("{stem}.layer_multipliers");
            let multipliers = self
                .get(&multiplier_name)
                .map_err(|e| ReaderError::Checkpoint(e.to_string()))?;
            for i in 0..c.ngram {
                if integer(&multipliers, i) != ngram::multiplier(c.seed, ordinal, i, c.vocab)? as i64 {
                    return Err(p.reject(&multiplier_name).into());
                }
            }
            let sizes = self
                .get(&format!("{stem}.ngram_heads_vocab_sizes"))
                .map_err(|e| ReaderError::Checkpoint(e.to_string()))?;
            let offsets = self
                .get(&format!("{stem}.ngram_heads_offsets"))
                .map_err(|e| ReaderError::Checkpoint(e.to_string()))?;
            let mut prime: u64 = c.ngram_vocab as u64 - 1;
            for _ in 0..ordinal * heads {
                prime = ngram::next_prime(prime)?;
            }
            let mut offset: i64 = 0;
            for i in 0..heads {
                prime = ngram::next_prime(prime)?;
                if integer(&sizes, i) != prime as i64 || integer(&offsets, i) != offset {
                    return Err(p.reject(&stem).into());
                }
                offset = offset
                    .checked_add(prime as i64)
                    .ok_or(ngram::NgramError::Overflow)?;
            }
            ordinal += 1;
        }
        Ok(())
    }
}

/// The supplied HF model defines gamma; a converted MLX namespace does not
/// establish its exporter's norm rule (upstream reader.zig:85
/// normPolicy).
pub fn norm_policy(ns: Namespace, c: &Config, p: &mut Problem) -> Result<(), ReaderError> {
    if ns == Namespace::Mlx && !c.norm_explicit {
        return Err(p.reject("norm_weight_mode").into());
    }
    Ok(())
}

/// An i64 table element, little-endian (upstream reader.zig:89 integer).
fn integer(t: &Tensor<'_>, i: usize) -> i64 {
    i64::from_le_bytes(t.data[i * 8..][..8].try_into().expect("8 bytes"))
}

/// The one namespace whose embedding tensor is in the header (upstream
/// reader.zig:92 namespace).
pub fn namespace(header: &Header, p: &mut Problem) -> Result<Namespace, ReaderError> {
    let mut result: Option<Namespace> = None;
    for ns in [Namespace::Causal, Namespace::Conditional, Namespace::Mlx] {
        let key = format!("{}embed_tokens.weight", ns.prefix());
        if !header.contains(&key) {
            continue;
        }
        if result.is_some() {
            return Err(p.reject("embed_tokens.weight namespace").into());
        }
        result = Some(ns);
    }
    match result {
        Some(ns) => Ok(ns),
        None => Err(p.reject("embed_tokens.weight").into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tensorfold_safetensors::dtype::DType;
    use tensorfold_safetensors::safetensors::Entry;

    fn header_with(names: &[&str]) -> Header {
        Header::new(
            names
                .iter()
                .map(|n| {
                    (
                        n.to_string(),
                        Entry {
                            dtype: DType::BF16,
                            shape: vec![2, 2],
                            start: 0,
                            end: 8,
                        },
                    )
                })
                .collect(),
        )
    }

    #[test]
    fn the_namespace_is_the_one_embedding_prefix_and_ambiguity_refuses() {
        // upstream carries no test in the file; the walk pins the selection
        let mut p = Problem::new();
        assert!(matches!(
            namespace(&header_with(&["model.embed_tokens.weight"]), &mut p),
            Ok(Namespace::Causal)
        ));
        assert!(matches!(
            namespace(&header_with(&["language_model.model.embed_tokens.weight"]), &mut p),
            Ok(Namespace::Mlx)
        ));
        assert!(matches!(
            namespace(
                &header_with(&[
                    "model.embed_tokens.weight",
                    "language_model.model.embed_tokens.weight",
                ]),
                &mut p
            ),
            Err(ReaderError::Unsupported)
        ));
        assert_eq!(p.name(), "embed_tokens.weight namespace");
        assert!(matches!(namespace(&header_with(&[]), &mut p), Err(ReaderError::Unsupported)));
        assert_eq!(p.name(), "embed_tokens.weight");
    }

    #[test]
    fn the_mlx_namespace_needs_an_explicit_norm_mode() {
        // upstream reader.zig:85's rule
        let c = crate::config::parse(
            include_bytes!("../tests/fixtures/tiny-dense.json"),
            &mut Problem::new(),
        )
        .expect("the fixture admits");
        let mut p = Problem::new();
        assert_eq!(norm_policy(Namespace::Mlx, &c, &mut p).err().map(|e| format!("{e}")), Some("UnsupportedQwen4".into()));
        assert_eq!(p.name(), "norm_weight_mode");
        assert!(norm_policy(Namespace::Causal, &c, &mut p).is_ok());
    }

    fn temp_dir(tag: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "tf-qwen4-reader-{tag}-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// Mirrors `reader_test.zig:6  test "Qwen4 reader: real mapped checkpoint
    /// owns its storage and checks PLE hash payloads"`.
    #[test]
    fn real_checkpoint_owns_storage_and_checks_ple_hash_payloads() {
        let a = crate::config::parse(
            include_bytes!("../tests/fixtures/tiny-dense.json"),
            &mut Problem::new(),
        )
        .unwrap();
        let dir = temp_dir("real");
        let mut p = Problem::new();
        crate::reader_fixture::write(&dir, &a, false).unwrap();
        let reader = Reader::open::<NoRelease>(&dir, &a, &mut p).unwrap();
        assert!(reader.stats.matrices > 20);
        let t = reader.get("model.layers.0.mlp.gate_proj.weight").unwrap();
        assert_eq!(t.dtype, DType::BF16);
        assert_eq!(t.shape, &[32, 16]);
        reader.close();
        crate::reader_fixture::write(&dir, &a, true).unwrap();
        assert!(matches!(
            Reader::open::<NoRelease>(&dir, &a, &mut p),
            Err(ReaderError::Unsupported)
        ));
        assert_eq!(p.name(), "model.layers.0.ple.ple_embedding.layer_multipliers");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_integer_read_is_little_endian() {
        let bytes = 7i64.to_le_bytes();
        let t = Tensor {
            dtype: DType::I64,
            shape: &[1],
            data: &bytes,
        };
        assert_eq!(integer(&t, 0), 7);
    }
}
