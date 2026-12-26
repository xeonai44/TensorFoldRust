//! A resident K3 graph owns prepared projections and expert tables;
//! checkpoint storage stays with its source.
//!
//! Port of `zig/src/families/kimi_k3/graph.zig` (113 lines). The pure host
//! admission (`native_shape`), the model-size estimate (`weight_bytes`) and
//! the embedded K3.1 fixture are ported. The resident Metal `Graph`
//! (`load`, `buffers`, `deinit`, `prepare`) stays a documented GPU/runtime gap.

use crate::config::Config;

/// The K3.1 fixture embedded by the family root
/// (upstream `graph.zig:9  pub const k31_fixture`).
pub const K31_FIXTURE: &[u8] = include_bytes!("../tests/fixtures/k31-config.json");

/// Why a config is not the served Kimi geometry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    UnsupportedKimiNativeGeometry,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("UnsupportedKimiNativeGeometry")
    }
}

impl std::error::Error for Error {}

/// Cut-down tests may reduce layers, vocabulary and expert count, while
/// retaining the served kernel geometry (upstream `graph.zig:45  pub fn nativeShape`).
///
/// # Errors
/// [`Error::UnsupportedKimiNativeGeometry`] for any other geometry.
pub fn native_shape(c: &Config) -> Result<(), Error> {
    let supported = Config {
        layers: c.layers,
        vocab: c.vocab,
        experts: c.experts,
        full_attn: c.full_attn.clone(),
        dsa: c.dsa,
        ..Config::default()
    };
    if *c != supported
        || c.layers == 0
        || c.layers > 93
        || c.vocab < 256
        || c.vocab > 163_840
        || c.vocab % 32 != 0
        || c.experts < 16
        || c.experts > 896
        || c.experts % 8 != 0
    {
        return Err(Error::UnsupportedKimiNativeGeometry);
    }
    for i in c.layers..128 {
        if c.full_attn.contains(&i) {
            return Err(Error::UnsupportedKimiNativeGeometry);
        }
    }
    Ok(())
}

/// Required source bytes and prepared bytes
/// (upstream `graph.zig:64  pub fn weightBytes`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WeightBytes {
    pub source: u64,
    pub prepared: u64,
}

/// Required source bytes, prepared projections and expert tables; counts
/// physical file padding separately
/// (upstream `graph.zig:64  pub fn weightBytes`).
///
/// # Errors
/// [`Error::UnsupportedKimiNativeGeometry`] from [`native_shape`].
#[cfg(target_os = "macos")]
pub fn weight_bytes(c: &Config) -> Result<WeightBytes, Error> {
    use crate::kernels::ExpertPtrs;
    use crate::store::DType;
    use crate::weights::{self, Spec};

    native_shape(c)?;
    let mut list: Vec<Spec> = Vec::new();
    let mut source: u64 = 0;
    let mut prepared: u64 = 0;
    for i in 0..c.layers {
        list.clear();
        weights::layer_specs(c, i, &mut list);
        for s in &list {
            let n = bytes(s);
            source += n;
            if s.rank == 2
                && s.dtype == DType::Bf16
                && s.shape[1] % 64 == 0
                && !s.name.contains("kv_b_proj")
                && s.shape[0] != 1
            {
                prepared += n;
            }
        }
        if c.is_moe(i) {
            list.clear();
            weights::expert_specs(c, i, 0, &mut list);
            for s in &list {
                source += bytes(s) * u64::from(c.experts);
            }
            prepared += u64::from(c.experts) * std::mem::size_of::<ExpertPtrs>() as u64;
        }
    }
    list.clear();
    weights::head_specs(c, &mut list);
    for s in &list {
        source += bytes(s);
    }
    prepared += u64::from(c.hidden) * u64::from(c.vocab) * 2;
    Ok(WeightBytes { source, prepared })
}

#[cfg(target_os = "macos")]
fn bytes(s: &crate::weights::Spec) -> u64 {
    u64::from(s.shape[0])
        * u64::from(s.shape[1])
        * u64::from(s.shape[2])
        * s.dtype.size() as u64
}

#[cfg(all(test, target_os = "macos"))]
mod tests {
    use super::*;

    /// Mirrors `graph.zig:107  test "Kimi resident admission prices every expert before loading the complete model"`.
    #[test]
    fn kimi_resident_admission_prices_every_expert_before_loading() {
        let c = Config::default();
        let n = weight_bytes(&c).unwrap();
        let experts: u64 = 1_446_456_066_048;
        assert!(n.source > experts);
        assert!(n.prepared > 0);
        let mut cut = c;
        cut.layers = 4;
        cut.experts = 16;
        cut.vocab = 512;
        cut.full_attn.clear();
        cut.full_attn.insert(3);
        let small = weight_bytes(&cut).unwrap();
        assert!(small.source + small.prepared < 16 << 30);
        cut.hidden -= 1;
        assert_eq!(
            Err(Error::UnsupportedKimiNativeGeometry),
            native_shape(&cut)
        );
    }
}
