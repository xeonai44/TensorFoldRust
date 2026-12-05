//! Model-independent DeltaNet pipelines. The caller supplies dimensions,
//! storage flags and state ownership.
//!
//! Port of `zig/src/core/deltanet_kernels.zig` (34 lines) — the ten
//! pipelines compiled from the byte-identical deltanet.metal, macOS-gated
//! (the Metal host).

#![cfg(target_os = "macos")]

use tensorfold_metal::library::{CompileOptions, Library};
use tensorfold_metal::{Device, Pipeline};

/// Why the DeltaNet set refused (upstream deltanet_kernels.zig's error set).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    Compile(String),
    UnsupportedGdnPipeline,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Compile(m) => write!(f, "compile: {m}"),
            Error::UnsupportedGdnPipeline => write!(f, "the DeltaNet pipeline's SIMD shape is unsupported"),
        }
    }
}

impl std::error::Error for Error {}

/// The five round pipelines (upstream deltanet_kernels.zig:4  Pipelines).
#[derive(Clone)]
pub struct Pipelines {
    pub pre: Pipeline,
    pub tree: Pipeline,
    pub replay: Pipeline,
    pub post: Pipeline,
    pub conv_commit: Pipeline,
}

/// The DeltaNet kernel set (upstream deltanet_kernels.zig:6  Kernels).
pub struct Kernels {
    pub pipelines: Pipelines,
    pub publish: Pipeline,
    pub clear: Pipeline,
    pub chain: Pipeline,
    pub chain_wide: Pipeline,
    pub publish_conv: Pipeline,
}

const SOURCE: &str = include_str!("../../../kernels/metal/core/deltanet.metal");

impl Kernels {
    pub fn init(device: &Device) -> Result<Kernels, Error> {
        let library =
            Library::from_source(device, SOURCE, CompileOptions::mlx()).map_err(Error::Compile)?;
        let names = [
            "pre", "tree", "replay", "post", "conv_commit", "publish", "clear", "chain",
            "publish_conv", "chain_wide",
        ];
        let mut pipelines: Vec<Pipeline> = Vec::with_capacity(names.len());
        for name in names {
            let p = library
                .pipeline(device, &format!("tf_delta_gdn_{name}"), false)
                .map_err(Error::Compile)?;
            pipelines.push(p);
        }
        // the chain's SIMD shape gates the whole set (upstream's check)
        if pipelines[7].simd_width() != 32 || pipelines[7].max_threads() < 128 {
            return Err(Error::UnsupportedGdnPipeline);
        }
        let mut it = pipelines.into_iter();
        let pre = it.next().unwrap();
        let tree = it.next().unwrap();
        let replay = it.next().unwrap();
        let post = it.next().unwrap();
        let conv_commit = it.next().unwrap();
        let publish = it.next().unwrap();
        let clear = it.next().unwrap();
        let chain = it.next().unwrap();
        let publish_conv = it.next().unwrap();
        let chain_wide = it.next().unwrap();
        Ok(Kernels {
            pipelines: Pipelines { pre, tree, replay, post, conv_commit },
            publish,
            clear,
            chain,
            publish_conv,
            chain_wide,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tensorfold_metal::Gpu;
    use std::sync::OnceLock;

    fn shared_gpu() -> &'static tensorfold_metal::Gpu {
        static GPU: OnceLock<tensorfold_metal::Gpu> = OnceLock::new();
        GPU.get_or_init(|| tensorfold_metal::Gpu::open().expect("no gpu"))
    }

    /// The ten pipelines compile on this device and the chain's SIMD shape
    /// holds (upstream's init, live).
    #[test]
    fn the_deltanet_pipelines_compile() {
        let Some(gpu) = Gpu::open() else {
            eprintln!("no gpu; the deltanet test skips");
            return;
        };
        let _ = shared_gpu();
        let k = Kernels::init(gpu.device()).unwrap();
        // the chain's shape the round walks pin
        assert_eq!(32, k.chain.simd_width());
        assert!(k.chain.max_threads() >= 128);
        // the five round pipelines plus the five side pipelines all live
        assert!(k.pipelines.pre.max_threads() > 0 && k.publish.max_threads() > 0);
        assert!(k.chain_wide.max_threads() > 0 && k.publish_conv.max_threads() > 0);
    }
}
