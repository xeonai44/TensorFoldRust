//! The joint schema head from a checkpoint directory: the config checked,
//! every tensor's dtype and shape by name.
//!
//! Port of `zig/src/core/joint_schema/load.zig` (78 lines).

use crate::joint_schema::config::{self, Config, Problem};
use crate::joint_schema::tensors::{self, Weights};
use memmap2::Mmap;
use std::path::Path;
use tensorfold_safetensors::{DType, SafeTensors, Tensor};

pub const CONFIG_FILE: &str = "joint_head_config.json";
pub const WEIGHTS_FILE: &str = "joint_head.safetensors";

/// The mapped head: its tensors borrow the file's bytes until it drops.
///
/// Upstream: `load.zig:12  pub const Head`.
pub struct Head {
    /// Keeps the mapping the parsed header and weights borrow alive.
    _map: Mmap,
    st: SafeTensors<'static>,
    pub weights: Weights<'static>,
}

impl Head {
    /// The tensors the file holds.
    pub fn tensor_count(&self) -> usize {
        self.st.entries().len()
    }

    /// Upstream's explicit close: dropping the head releases the map.
    ///
    /// Upstream: `load.zig:19  pub fn close`.
    pub fn close(self) {}
}

/// Why a head was not loaded.
#[derive(Debug)]
pub enum Error {
    /// The config refused (its `Problem` says why).
    BadConfig,
    /// A tensor the head needs is absent.
    MissingTensor,
    /// A tensor's dtype or shape is wrong.
    BadTensor,
    /// The file holds a tensor the head does not have.
    ExtraTensor,
    /// A file could not be read.
    Io(std::io::Error),
    /// The safetensors image refused.
    Header(tensorfold_safetensors::Error),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::BadConfig => f.write_str("BadConfig"),
            Error::MissingTensor => f.write_str("MissingTensor"),
            Error::BadTensor => f.write_str("BadTensor"),
            Error::ExtraTensor => f.write_str("ExtraTensor"),
            Error::Io(e) => write!(f, "{e}"),
            Error::Header(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for Error {}

/// `dir`'s head config and weights; on a refusal `problem` names the field,
/// file or tensor.
///
/// Upstream: `load.zig:31  pub fn open`.
///
/// # Errors
/// The config's, a file's, the header's, or a tensor's refusal.
pub fn open(dir: &Path, problem: &mut Problem) -> Result<Head, Error> {
    let text = std::fs::read_to_string(dir.join(CONFIG_FILE)).map_err(|e| {
        problem.set(format!("{CONFIG_FILE}: {e}"));
        Error::Io(e)
    })?;
    let cfg = config::parse(&text, problem).map_err(|_| Error::BadConfig)?;
    let path = dir.join(WEIGHTS_FILE);
    let file = std::fs::File::open(&path).map_err(|e| {
        problem.set(format!("{WEIGHTS_FILE}: {e}"));
        Error::Io(e)
    })?;
    // Safety: the mapping is read-only and the head keeps it alive.
    let map = unsafe { Mmap::map(&file) }.map_err(|e| {
        problem.set(format!("{WEIGHTS_FILE}: {e}"));
        Error::Io(e)
    })?;
    let st = SafeTensors::parse(&map).map_err(|e| {
        problem.set(format!("{WEIGHTS_FILE}: {e}"));
        Error::Header(e)
    })?;
    // Safety: the parsed header borrows `map`, which the head keeps for as
    // long as the weights live (the same unbounded-view contract as
    // checkpoint.rs's shards).
    let st: SafeTensors<'static> = unsafe { std::mem::transmute(st) };
    let weights = check(&st, cfg, problem)?;
    Ok(Head { _map: map, st, weights })
}

/// The weights of `st` for `cfg`: a missing, extra, non-BF16 or misshaped
/// tensor refused by name.
///
/// Upstream: `load.zig:48  pub fn check`.
///
/// # Errors
/// [`Error::MissingTensor`], [`Error::BadTensor`] or [`Error::ExtraTensor`],
/// with `problem` naming the tensor.
pub fn check(
    st: &SafeTensors<'_>,
    cfg: Config,
    problem: &mut Problem,
) -> Result<Weights<'static>, Error> {
    let mut src = FileSource { st, problem };
    let w = tensors::fill(cfg, &mut src)?;
    if st.entries().len() == tensors::count(cfg) {
        return Ok(w);
    }
    // every expected name was found, so the surplus are names the head does
    // not have
    let mut listing = tensors::Listing::default();
    let _ = tensors::fill(cfg, &mut listing).expect("the listing takes every tensor");
    for name in st.names() {
        if !listing.names.iter().any(|n| n == name) {
            src.problem.set(format!("{WEIGHTS_FILE}: unexpected tensor {name}"));
            return Err(Error::ExtraTensor);
        }
    }
    unreachable!("the counts differ, so a name is surplus")
}

struct FileSource<'a, 'd, 'p> {
    st: &'a SafeTensors<'d>,
    problem: &'p mut Problem,
}

impl tensors::Source for FileSource<'_, '_, '_> {
    type Item = Tensor<'static>;
    type Error = Error;

    fn take(&mut self, name: &str, shape: &[usize]) -> Result<Tensor<'static>, Error> {
        let Some(t) = self.st.get(name) else {
            self.problem.set(format!("{WEIGHTS_FILE}: missing tensor {name}"));
            return Err(Error::MissingTensor);
        };
        if !t.is(DType::BF16, shape) {
            self.problem.set(format!(
                "{WEIGHTS_FILE}: {name} is {:?} {:?}, want BF16 {shape:?}",
                t.dtype, t.shape
            ));
            return Err(Error::BadTensor);
        }
        // Safety: the tensor's bytes are the mapped file's, which the head
        // keeps for as long as the weights live.
        Ok(unsafe { std::mem::transmute::<Tensor<'_>, Tensor<'static>>(t) })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::joint_schema::tiny;
    use std::path::PathBuf;

    fn scratch(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("tf-joint-load-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// One refusal: `edit` written, the open refused with `want`'s variant, the
    /// problem naming `needle`.
    fn refusal(tag: &str, edit: tiny::Edit<'_>, want: Error, needle: &str) {
        let dir = scratch(tag);
        tiny::write(&dir, tiny::CFG, edit).unwrap();
        let mut p = Problem::default();
        let got = open(&dir, &mut p).err().expect("the head is refused");
        assert_eq!(
            std::mem::discriminant(&got),
            std::mem::discriminant(&want),
            "for {tag}: {got:?}"
        );
        assert!(p.text.contains(needle), "refusal {:?} lacks {needle:?}", p.text);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// Mirrors `load_test.zig:11`: the generated tiny head loads with every
    /// tensor checked.
    #[test]
    fn the_generated_tiny_head_loads_with_every_tensor_checked() {
        let dir = scratch("tiny");
        tiny::write(&dir, tiny::CFG, tiny::Edit::None).unwrap();
        let mut p = Problem::default();
        let h = open(&dir, &mut p).unwrap();
        assert!(h.weights.cfg.eql(&tiny::CFG));
        assert_eq!(h.tensor_count(), 122);
        assert_eq!(h.weights.layers.len(), 4);
        assert_eq!(h.weights.evidence[1].attention.in_weight.dim(0), 3 * 32);
        h.close();
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// Mirrors `load_test.zig:28`: missing, extra, non-BF16 and misshaped
    /// tensors and bad configs are refused by name.
    #[test]
    fn malformed_heads_and_configs_are_refused_by_name() {
        refusal(
            "drop",
            tiny::Edit::Drop("layers.2.norm3.bias"),
            Error::MissingTensor,
            "missing tensor layers.2.norm3.bias",
        );
        refusal(
            "drop-scalar",
            tiny::Edit::Drop("residual_gate"),
            Error::MissingTensor,
            "missing tensor residual_gate",
        );
        refusal(
            "extra",
            tiny::Edit::Extra("lm_head.weight"),
            Error::ExtraTensor,
            "unexpected tensor lm_head.weight",
        );
        refusal(
            "dtype",
            tiny::Edit::Dtype("memory_projection.weight"),
            Error::BadTensor,
            "memory_projection.weight is F32",
        );
        refusal(
            "shape-attn",
            tiny::Edit::Shape("evidence_layers.1.attention.in_proj_weight"),
            Error::BadTensor,
            "evidence_layers.1.attention.in_proj_weight is",
        );
        refusal(
            "shape-scalar",
            tiny::Edit::Shape("residual_gate"),
            Error::BadTensor,
            "residual_gate is",
        );
        refusal(
            "shape-type",
            tiny::Edit::Shape("type_embedding.weight"),
            Error::BadTensor,
            "type_embedding.weight",
        );
        refusal(
            "heads",
            tiny::Edit::Config(
                "{\"hidden_size\":128,\"width\":32,\"routing_layers\":2,\"layers\":4,\"heads\":5,\"feedforward\":128}",
            ),
            Error::BadConfig,
            "not divisible by heads 5",
        );
        refusal(
            "missing-ff",
            tiny::Edit::Config(
                "{\"hidden_size\":128,\"width\":32,\"routing_layers\":2,\"layers\":4,\"heads\":4}",
            ),
            Error::BadConfig,
            "missing \"feedforward\"",
        );
        refusal(
            "unknown",
            tiny::Edit::Config(
                "{\"hidden_size\":128,\"width\":32,\"routing_layers\":2,\"layers\":4,\"heads\":4,\"feedforward\":128,\"x\":1}",
            ),
            Error::BadConfig,
            "\"x\"",
        );
        // a config whose layer count differs from the file: the first absent
        // layer is named
        let more = Config { layers: 5, ..tiny::CFG };
        let text = format!(
            "{{\"hidden_size\":128,\"width\":32,\"routing_layers\":2,\"layers\":{},\"heads\":4,\"feedforward\":128}}",
            more.layers
        );
        refusal(
            "more-layers",
            tiny::Edit::Config(&text),
            Error::MissingTensor,
            "layers.4.norm1.weight",
        );
    }

    /// Mirrors `load_test.zig:67`: the release's `joint_head.safetensors` loads
    /// as Clef-Flash's head (`TF_CLEF_DIR`).
    #[test]
    fn the_releases_joint_head_loads_as_clef_flashs_head() {
        let Ok(dir) = std::env::var("TF_CLEF_DIR") else {
            return; // no clef-flash checkpoint on this machine
        };
        let mut p = Problem::default();
        let h = open(Path::new(&dir), &mut p).unwrap_or_else(|e| panic!("joint schema load: {} ({e})", p.text));
        assert!(h.weights.cfg.eql(&Config::CLEF_FLASH));
        assert_eq!(h.tensor_count(), 122);
    }
}
