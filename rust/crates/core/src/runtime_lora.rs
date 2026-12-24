//! Runtime PEFT loading into immutable owned overlays; base weights are
//! never read or modified here.
//!
//! Port of `zig/src/core/runtime_lora.zig` (161 lines). Upstream's arena and
//! allocator arguments become owning collections; `Prepared` releases its
//! overlays on drop, so there is no `deinit`.

use crate::lora_merge::Side;
use crate::runtime_lora_config::Error as ConfigError;
use crate::runtime_lora_identity::KeyBuilder;
use crate::runtime_lora_overlay::{convert_factor, parse_name, validate_factor};
use crate::runtime_lora_target::TargetError;
use std::fmt;
use std::fs::File;
use std::io::Read;
use std::path::Path;
use tensorfold_safetensors::{Error as SafeTensorsError, SafeTensors, Tensor};

pub use crate::runtime_lora_config::{parse as parse_config, Config};
pub use crate::runtime_lora_identity::{
    base_projection_key, AdapterIdentity, BaseIdentity, CacheKey, BASE_PROJECTION_NAMESPACE,
    CACHE_NAMESPACE,
};
pub use crate::runtime_lora_overlay::Overlay;
pub use crate::runtime_lora_target::{Affine, Storage, Target};

/// The runtime loader's explicit refusals (upstream's propagated error set).
#[derive(Debug)]
pub enum Error {
    InvalidRank,
    InvalidAlpha,
    InvalidTargetModules,
    UnsupportedTargetModules,
    UnsupportedAdapterType,
    UnsupportedLoRAVariant,
    InvalidAdapterConfig,
    ConfigJson(serde_json::Error),
    UnsupportedGeometry,
    UnsupportedQuantization,
    DuplicateTarget,
    MalformedAdapterName,
    TargetModuleNotAllowed,
    UntargetedModule,
    DuplicateFactor,
    EmptyAdapter,
    MissingFactor,
    MissingTargetFactors,
    MismatchedTensorShape,
    UnsupportedAdapterDType,
    NonFiniteAdapter,
    InvalidBatchStride,
    InvalidBatchStorage,
    MissingOverlay,
    StreamTooLong,
    Io(std::io::Error),
    Safetensors(SafeTensorsError),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let name = match self {
            Error::InvalidRank => "InvalidRank",
            Error::InvalidAlpha => "InvalidAlpha",
            Error::InvalidTargetModules => "InvalidTargetModules",
            Error::UnsupportedTargetModules => "UnsupportedTargetModules",
            Error::UnsupportedAdapterType => "UnsupportedAdapterType",
            Error::UnsupportedLoRAVariant => "UnsupportedLoRAVariant",
            Error::InvalidAdapterConfig => "InvalidAdapterConfig",
            Error::UnsupportedGeometry => "UnsupportedGeometry",
            Error::UnsupportedQuantization => "UnsupportedQuantization",
            Error::DuplicateTarget => "DuplicateTarget",
            Error::MalformedAdapterName => "MalformedAdapterName",
            Error::TargetModuleNotAllowed => "TargetModuleNotAllowed",
            Error::UntargetedModule => "UntargetedModule",
            Error::DuplicateFactor => "DuplicateFactor",
            Error::EmptyAdapter => "EmptyAdapter",
            Error::MissingFactor => "MissingFactor",
            Error::MissingTargetFactors => "MissingTargetFactors",
            Error::MismatchedTensorShape => "MismatchedTensorShape",
            Error::UnsupportedAdapterDType => "UnsupportedAdapterDType",
            Error::NonFiniteAdapter => "NonFiniteAdapter",
            Error::InvalidBatchStride => "InvalidBatchStride",
            Error::InvalidBatchStorage => "InvalidBatchStorage",
            Error::MissingOverlay => "MissingOverlay",
            Error::StreamTooLong => "StreamTooLong",
            Error::ConfigJson(e) => return e.fmt(f),
            Error::Io(e) => return e.fmt(f),
            Error::Safetensors(e) => return e.fmt(f),
        };
        f.write_str(name)
    }
}

impl std::error::Error for Error {}

impl From<ConfigError> for Error {
    fn from(e: ConfigError) -> Self {
        match e {
            ConfigError::InvalidRank => Error::InvalidRank,
            ConfigError::InvalidAlpha => Error::InvalidAlpha,
            ConfigError::InvalidTargetModules => Error::InvalidTargetModules,
            ConfigError::UnsupportedTargetModules => Error::UnsupportedTargetModules,
            ConfigError::UnsupportedAdapterType => Error::UnsupportedAdapterType,
            ConfigError::UnsupportedLoRAVariant => Error::UnsupportedLoRAVariant,
            ConfigError::InvalidAdapterConfig => Error::InvalidAdapterConfig,
            ConfigError::Json(e) => Error::ConfigJson(e),
        }
    }
}

impl From<TargetError> for Error {
    fn from(e: TargetError) -> Self {
        match e {
            TargetError::UnsupportedGeometry => Error::UnsupportedGeometry,
            TargetError::UnsupportedQuantization => Error::UnsupportedQuantization,
        }
    }
}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Error::Io(e)
    }
}

impl From<SafeTensorsError> for Error {
    fn from(e: SafeTensorsError) -> Self {
        Error::Safetensors(e)
    }
}

/// A named tensor supplied to `prepare`.
///
/// Upstream: `runtime_lora.zig:24  pub const NamedTensor`.
#[derive(Clone, Debug)]
pub struct NamedTensor<'a> {
    pub name: &'a str,
    pub tensor: Tensor<'a>,
}

/// A prepared adapter's immutable, owned overlays and cache identity.
///
/// Upstream: `runtime_lora.zig:29  pub const Prepared`.
#[derive(Debug)]
pub struct Prepared {
    pub base: BaseIdentity,
    pub adapter: AdapterIdentity,
    pub cache_key: CacheKey,
    pub rank: usize,
    pub alpha: f64,
    pub scale: f64,
    pub overlays: Vec<Overlay>,
}

impl Prepared {
    /// Upstream: `runtime_lora.zig:44  pub fn find`.
    pub fn find(&self, module: &str) -> Option<&Overlay> {
        self.overlays.iter().find(|overlay| overlay.module == module)
    }

    /// Upstream: `runtime_lora.zig:49  pub fn apply`.
    ///
    /// # Errors
    /// [`Error::MissingOverlay`] when no overlay targets `module`; otherwise
    /// the overlay's batch geometry refusals.
    #[allow(clippy::too_many_arguments)]
    pub fn apply(
        &self,
        module: &str,
        x: &[f64],
        x_stride: usize,
        y: &mut [f64],
        y_stride: usize,
        rows: usize,
        work: &mut [f64],
    ) -> Result<(), Error> {
        let overlay = self.find(module).ok_or(Error::MissingOverlay)?;
        overlay.apply(x, x_stride, y, y_stride, rows, work)
    }
}

struct Pair<'a> {
    seen: bool,
    a: Option<Tensor<'a>>,
    b: Option<Tensor<'a>>,
}

/// Builds owned overlays from named PEFT tensors, validating targets, names,
/// pairs, dtypes, shapes and finiteness before any overlay is admitted.
///
/// Upstream: `runtime_lora.zig:65  pub fn prepare`.
///
/// # Errors
/// The config/target refusals, [`Error::DuplicateTarget`],
/// [`Error::MalformedAdapterName`], [`Error::TargetModuleNotAllowed`],
/// [`Error::UntargetedModule`], [`Error::DuplicateFactor`],
/// [`Error::EmptyAdapter`], [`Error::MissingFactor`],
/// [`Error::MissingTargetFactors`], [`Error::MismatchedTensorShape`],
/// [`Error::UnsupportedAdapterDType`] or [`Error::NonFiniteAdapter`].
pub fn prepare<'t>(
    base: BaseIdentity,
    adapter: AdapterIdentity,
    cfg: &Config,
    tensors: &[NamedTensor<'t>],
    targets: &[Target<'_>],
) -> Result<Prepared, Error> {
    cfg.validate()?;
    for (i, target) in targets.iter().enumerate() {
        target.validate()?;
        for other in &targets[..i] {
            if target.module == other.module {
                return Err(Error::DuplicateTarget);
            }
        }
    }
    let mut pairs: Vec<Pair<'t>> = Vec::with_capacity(targets.len());
    for _ in 0..targets.len() {
        pairs.push(Pair {
            seen: false,
            a: None,
            b: None,
        });
    }
    let mut adapters = 0usize;
    for named in tensors {
        let key = parse_name(named.name).ok_or(Error::MalformedAdapterName)?;
        if !cfg.targets(key.module) {
            return Err(Error::TargetModuleNotAllowed);
        }
        let Some(index) = targets
            .iter()
            .position(|target| target.module == key.module)
        else {
            return Err(Error::UntargetedModule);
        };
        let pair = &mut pairs[index];
        if !pair.seen {
            pair.seen = true;
            adapters += 1;
        }
        match key.side {
            Side::A => {
                if pair.a.is_some() {
                    return Err(Error::DuplicateFactor);
                }
                pair.a = Some(named.tensor.clone());
            }
            Side::B => {
                if pair.b.is_some() {
                    return Err(Error::DuplicateFactor);
                }
                pair.b = Some(named.tensor.clone());
            }
        }
    }
    if adapters == 0 {
        return Err(Error::EmptyAdapter);
    }
    for (target, pair) in targets.iter().zip(pairs.iter()) {
        if pair.seen && (pair.a.is_none() || pair.b.is_none()) {
            return Err(Error::MissingFactor);
        }
        if !pair.seen && cfg.target_modules.is_some() && cfg.targets(target.module) {
            return Err(Error::MissingTargetFactors);
        }
    }
    let mut overlays = Vec::with_capacity(adapters);
    for (target, pair) in targets.iter().zip(pairs.iter()) {
        if !pair.seen {
            continue;
        }
        let a = pair.a.as_ref().ok_or(Error::MissingFactor)?;
        let b = pair.b.as_ref().ok_or(Error::MissingFactor)?;
        validate_factor(a, cfg.rank, target.k)?;
        validate_factor(b, target.n, cfg.rank)?;
        let len_a = cfg
            .rank
            .checked_mul(target.k)
            .ok_or(Error::MismatchedTensorShape)?;
        let len_b = target
            .n
            .checked_mul(cfg.rank)
            .ok_or(Error::MismatchedTensorShape)?;
        let mut factors_a = vec![0.0f32; len_a];
        let mut factors_b = vec![0.0f32; len_b];
        convert_factor(a, cfg.rank, target.k, &mut factors_a)?;
        convert_factor(b, target.n, cfg.rank, &mut factors_b)?;
        overlays.push(Overlay {
            module: target.module.to_string(),
            n: target.n,
            k: target.k,
            rank: cfg.rank,
            scale: cfg.scale,
            storage: target.storage,
            a: factors_a,
            b: factors_b,
        });
    }
    overlays.sort_by(|left, right| left.module.as_bytes().cmp(right.module.as_bytes()));
    let mut key = KeyBuilder::init(base, adapter);
    for overlay in &overlays {
        key.add(
            overlay.module.as_bytes(),
            overlay.n,
            overlay.k,
            overlay.rank,
            overlay.scale,
            overlay.storage,
        );
    }
    let cache_key = key.finish(base, adapter);
    Ok(Prepared {
        base,
        adapter,
        cache_key,
        rank: cfg.rank,
        alpha: cfg.alpha,
        scale: cfg.scale,
        overlays,
    })
}

const CONFIG_LIMIT: u64 = 1 << 26;

fn read_limited(path: &Path, limit: u64) -> Result<Vec<u8>, Error> {
    let file = File::open(path)?;
    let mut bytes = Vec::new();
    file.take(limit.saturating_add(1))
        .read_to_end(&mut bytes)?;
    if bytes.len() as u64 > limit {
        return Err(Error::StreamTooLong);
    }
    Ok(bytes)
}

/// Loads `adapter_config.json` and `adapter_model.safetensors` from a PEFT
/// adapter directory into detached owned factors.
///
/// Upstream: `runtime_lora.zig:141  pub fn load`.
///
/// # Errors
/// The config, safetensors and preparation refusals, plus [`Error::Io`] and
/// [`Error::StreamTooLong`] from reading the adapter directory.
pub fn load(
    base: BaseIdentity,
    adapter_dir: &Path,
    targets: &[Target<'_>],
) -> Result<Prepared, Error> {
    let config_path = adapter_dir.join("adapter_config.json");
    let weights_path = adapter_dir.join("adapter_model.safetensors");
    let config_bytes = read_limited(&config_path, CONFIG_LIMIT)?;
    let cfg = parse_config(&config_bytes)?;
    let weights_bytes = std::fs::read(&weights_path)?;
    let adapter = AdapterIdentity::from_bytes(&config_bytes, &weights_bytes);
    let file = SafeTensors::parse(&weights_bytes)?;
    let mut tensors = Vec::with_capacity(file.entries().len());
    for (name, _) in file.entries() {
        let tensor = file
            .get(name)
            .ok_or(SafeTensorsError::BadSafetensors)?;
        tensors.push(NamedTensor {
            name: name.as_str(),
            tensor,
        });
    }
    prepare(base, adapter, &cfg, &tensors, targets)
}
