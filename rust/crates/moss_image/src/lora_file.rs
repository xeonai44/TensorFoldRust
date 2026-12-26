//! A MOSS-Image LoRA file on the host: kohya or PEFT names mapped to this
//! transformer, checked by `tensorfold_core::runtime_lora`.
//!
//! Port of `zig/src/families/moss_image/lora_file.zig` (139 lines). The
//! device factor upload stays with the CUDA loader tranche.

use crate::host;
use crate::lora::Target;
use std::collections::HashMap;
use tensorfold_core::runtime_lora::{self as rl, BaseIdentity};
use tensorfold_core::safetensors::{self as st, DType, SafeTensors, Tensor};

const PREFIXES: [&str; 6] = [
    "model.diffusion_model.",
    "diffusion_model.",
    "base_model.model.",
    "transformer.",
    "lora_unet_",
    "lora_transformer_",
];

/// Which factor of a module an adapter key holds (lora_file.zig:12 `Side`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Side {
    A,
    B,
    Alpha,
}

const SUFFIXES: [(&str, Side); 7] = [
    (".lora_down.weight", Side::A),
    (".lora_up.weight", Side::B),
    (".lora_A.weight", Side::A),
    (".lora_B.weight", Side::B),
    (".lora_A.default.weight", Side::A),
    (".lora_B.default.weight", Side::B),
    (".alpha", Side::Alpha),
];

/// A mapped adapter key: the module's dotted name and which factor it is
/// (lora_file.zig:21 `split`).
pub fn split(name: &str) -> Option<(&str, Side)> {
    let mut rest = name;
    // prefixes stack (`base_model.model.transformer.`): take them off while
    // one fits
    'strip: loop {
        for p in PREFIXES {
            if let Some(stripped) = rest.strip_prefix(p) {
                rest = stripped;
                continue 'strip;
            }
        }
        break;
    }
    for &(suffix, side) in &SUFFIXES {
        if let Some(module) = rest.strip_suffix(suffix) {
            return Some((module, side));
        }
    }
    None
}

/// The adapter's refusals (upstream's propagated error set plus the config
/// and safetensors errors).
#[derive(Debug)]
pub enum Error {
    BadAlpha,
    LoraNotFound,
    LoraKeys,
    LoraModules,
    LoraMissingFactor,
    UnsupportedLoRAVariant,
    LoraUnreadable,
    Io(std::io::Error),
    Safetensors(st::Error),
    Adapter(rl::Error),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::BadAlpha => f.write_str("BadAlpha"),
            Error::LoraNotFound => f.write_str("LoraNotFound"),
            Error::LoraKeys => f.write_str("LoraKeys"),
            Error::LoraModules => f.write_str("LoraModules"),
            Error::LoraMissingFactor => f.write_str("LoraMissingFactor"),
            Error::UnsupportedLoRAVariant => f.write_str("UnsupportedLoRAVariant"),
            Error::LoraUnreadable => f.write_str("LoraUnreadable"),
            Error::Io(e) => e.fmt(f),
            Error::Safetensors(e) => e.fmt(f),
            Error::Adapter(e) => e.fmt(f),
        }
    }
}

impl std::error::Error for Error {}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Error::Io(e)
    }
}

impl From<st::Error> for Error {
    fn from(e: st::Error) -> Self {
        Error::Safetensors(e)
    }
}

impl From<rl::Error> for Error {
    fn from(e: rl::Error) -> Self {
        Error::Adapter(e)
    }
}

/// One scalar alpha tensor's value (lora_file.zig:37 `scalar`).
///
/// # Errors
/// [`Error::BadAlpha`] for a tensor that is not one element of f32, bf16 or
/// f16.
pub fn scalar(t: &Tensor<'_>) -> Result<f64, Error> {
    let numel: usize = t.shape.iter().product();
    if numel != 1 {
        return Err(Error::BadAlpha);
    }
    match t.dtype {
        DType::F32 => {
            let bytes: [u8; 4] = t.data.get(..4).and_then(|b| b.try_into().ok()).ok_or(Error::BadAlpha)?;
            Ok(f64::from(f32::from_le_bytes(bytes)))
        }
        DType::BF16 => {
            let bytes: [u8; 2] = t.data.get(..2).and_then(|b| b.try_into().ok()).ok_or(Error::BadAlpha)?;
            Ok(f64::from(host::widen(u16::from_le_bytes(bytes))))
        }
        DType::F16 => {
            let bytes: [u8; 2] = t.data.get(..2).and_then(|b| b.try_into().ok()).ok_or(Error::BadAlpha)?;
            Ok(f64::from(tensorfold_core::day0_loader::f16_to_f32(
                u16::from_le_bytes(bytes),
            )))
        }
        _ => Err(Error::BadAlpha),
    }
}

fn read_optional(path: &std::path::Path) -> Result<Option<Vec<u8>>, Error> {
    match std::fs::read(path) {
        Ok(bytes) => Ok(Some(bytes)),
        Err(e)
            if matches!(
                e.kind(),
                std::io::ErrorKind::NotFound | std::io::ErrorKind::NotADirectory
            ) =>
        {
            Ok(None)
        }
        Err(e) => Err(Error::Io(e)),
    }
}

/// The adapter `name` in `dir` as `runtime_lora`'s overlays for `base` (the
/// file's exact values); fails its request (lora_file.zig:50 `read`).
///
/// # Errors
/// [`Error::LoraNotFound`], [`Error::LoraKeys`], [`Error::LoraModules`],
/// [`Error::UnsupportedLoRAVariant`], [`Error::LoraMissingFactor`],
/// [`Error::BadAlpha`] or the propagated config/prepare refusal.
pub fn read(
    dir: &str,
    name: &str,
    base: BaseIdentity,
    shapes: &[rl::Target<'_>],
    targets: &HashMap<String, Target<'_>>,
) -> Result<rl::Prepared, Error> {
    // a PEFT folder (adapter_config.json + adapter_model.safetensors), else
    // <name>.safetensors
    let folder = std::path::Path::new(dir).join(name);
    let peft_config = read_optional(&folder.join("adapter_config.json"))?;
    let path = if peft_config.is_some() {
        folder.join("adapter_model.safetensors")
    } else {
        std::path::Path::new(dir).join(format!("{name}.safetensors"))
    };
    let bytes = std::fs::read(&path).map_err(|_| Error::LoraNotFound)?;
    let file = SafeTensors::parse(&bytes)?;

    // Every factor under its PEFT name for this transformer's module (kohya's
    // spellings and prefixes mapped).
    let mut factors: Vec<(String, Tensor<'_>)> = Vec::new();
    let mut rank: Option<usize> = None;
    let mut alpha: Option<f64> = None;
    let mut mixed = false;
    let mut downs = 0usize;
    let mut alphas = 0usize;
    let mut missed = 0usize;
    for key in file.names() {
        let (module, side) = split(key).ok_or(Error::LoraKeys)?;
        let Some(t) = targets.get(module) else {
            eprintln!("lora {name}: {module} names no projection of this transformer");
            missed += 1;
            continue;
        };
        let tensor = file.get(key).expect("the name came from the file");
        match side {
            Side::Alpha => {
                let v = scalar(&tensor)?;
                if let Some(was) = alpha {
                    mixed = mixed || was != v;
                } else {
                    alpha = Some(v);
                }
                alphas += 1;
                continue;
            }
            Side::A => {
                downs += 1;
                if tensor.rank() == 2 {
                    if let Some(was) = rank {
                        mixed = mixed || was != tensor.dim(0);
                    } else {
                        rank = Some(tensor.dim(0));
                    }
                }
            }
            Side::B => {}
        }
        let suffix = if side == Side::A { "lora_A" } else { "lora_B" };
        factors.push((
            format!("base_model.model.{}.{suffix}.weight", t.module),
            tensor,
        ));
    }
    if missed > 0 {
        eprintln!(
            "lora {name}: {missed} of its tensors match no projection here (a LoRA for another model?)"
        );
        return Err(Error::LoraModules);
    }
    // PEFT: its own config; kohya: one rank and one alpha for all modules
    // (alpha = rank when it has none)
    let cfg: rl::Config = if let Some(text) = peft_config.as_deref() {
        rl::parse_config(text)
            .map_err(|e| Error::Adapter(rl::Error::from(e)))?
    } else {
        // an alpha on some modules and not others is two scales, as is a
        // second rank or alpha value
        if mixed || (alphas != 0 && alphas != downs) {
            eprintln!(
                "lora {name}: its modules differ in rank or alpha; one of each is what this engine reads"
            );
            return Err(Error::UnsupportedLoRAVariant);
        }
        let r = rank.ok_or(Error::LoraMissingFactor)?;
        if alpha.is_none() {
            eprintln!("lora {name}: no alpha and no adapter_config.json, so alpha = rank (scale 1)");
        }
        let al = alpha.unwrap_or(r as f64);
        rl::Config {
            rank: r,
            alpha: al,
            scale: al / r as f64,
            target_modules: None,
        }
    };
    let synth = if peft_config.is_none() {
        Some(format!(
            "{{\"peft_type\":\"LORA\",\"r\":{},\"lora_alpha\":{}}}",
            cfg.rank, cfg.alpha
        ))
    } else {
        None
    };
    let config_bytes = peft_config
        .as_deref()
        .or(synth.as_deref().map(str::as_bytes))
        .expect("one config exists");
    let id = rl::AdapterIdentity::from_bytes(config_bytes, &bytes);
    let named: Vec<rl::NamedTensor<'_>> = factors
        .iter()
        .map(|(n, t)| rl::NamedTensor {
            name: n,
            tensor: t.clone(),
        })
        .collect();
    rl::prepare(base, id, &cfg, &named, shapes).map_err(Error::Adapter)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lora::valid_name;

    /// Mirrors `lora_file.zig:126`: kohya and PEFT spellings, with and without
    /// the usual prefixes.
    #[test]
    fn adapter_keys_kohya_and_peft_spellings_with_and_without_the_usual_prefixes() {
        let (module, side) = split("diffusion_model.layers.3.proj.q.lora_down.weight").unwrap();
        assert_eq!("layers.3.proj.q", module);
        assert_eq!(Side::A, side);
        assert_eq!(
            Side::Alpha,
            split("diffusion_model.layers.3.proj.q.alpha").unwrap().1
        );
        assert_eq!(
            "layers.0.proj.ffn_down",
            split("base_model.model.layers.0.proj.ffn_down.lora_B.weight")
                .unwrap()
                .0
        );
        assert_eq!(
            "layers_0_proj_q",
            split("lora_unet_layers_0_proj_q.lora_up.weight").unwrap().0
        );
        assert_eq!(
            "layers.1.proj.o",
            split("base_model.model.transformer.layers.1.proj.o.lora_A.default.weight")
                .unwrap()
                .0
        );
        assert_eq!(None, split("layers.0.proj.q.weight"));
        assert!(valid_name("moss-8step_dmd.v2"));
        assert!(!valid_name("../etc"));
        assert!(!valid_name(".hidden"));
    }
}
