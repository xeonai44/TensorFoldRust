//! Raw-read tensors checked at pack build against their declared widths.
//!
//! Port of `zig/src/families/flashnext/pack_raw.zig:8-43`.

use crate::config::Config;
use crate::pack::Error;
use tensorfold_core::checkpoint::Checkpoint;

fn header<'a>(tensor: &'a tensorfold_safetensors::Tensor<'a>) -> crate::affine::Header<'a> {
    crate::affine::Header {
        dtype: tensor.dtype,
        shape: tensor.shape,
        bytes: tensor.data.len(),
    }
}

/// Check one module's stored affine triple against the width declared for
/// `key`. Missing any part means unquantized storage, which admission judges.
pub fn check(ck: &Checkpoint, config: &Config, key: &str, name: &str) -> Result<(), Error> {
    for part in ["weight", "scales", "biases"] {
        if !ck.contains(&format!("{name}.{part}")) {
            return Ok(());
        }
    }
    let weight = ck.get(&format!("{name}.weight")).map_err(|_| Error::MissingTensor)?;
    let scales = ck.get(&format!("{name}.scales")).map_err(|_| Error::MissingTensor)?;
    let biases = ck.get(&format!("{name}.biases")).map_err(|_| Error::MissingTensor)?;
    let spec = config.quantization(key).map_err(|_| Error::UnexpectedTensor)?.ok_or(Error::NotQuantized)?;
    crate::affine::matrix(header(&weight), header(&scales), header(&biases), spec)
        .map_err(|_| Error::UnexpectedTensor)?;
    Ok(())
}

const PROJS: [&str; 6] = [
    "switch_mlp.gate_proj",
    "switch_mlp.up_proj",
    "shared_expert.gate_proj",
    "shared_expert.up_proj",
    "switch_mlp.down_proj",
    "shared_expert.down_proj",
];

/// Check every raw-read module: layer/MTP experts, embedding, and n-gram tables.
#[allow(clippy::too_many_arguments)]
pub fn check_all(
    ck: &Checkpoint,
    ck_mtp: &Checkpoint,
    config: &Config,
    text_root: &str,
    mtp_root: &str,
    spelling: &str,
    ngram_count: usize,
    has_mtp: bool,
) -> Result<(), Error> {
    for i in 0..config.layers {
        for proj in PROJS {
            let name = format!("{text_root}model.layers.{i}.mlp.{proj}");
            check(ck, config, &name, &name)?;
        }
    }
    if has_mtp {
        for proj in PROJS {
            let key = format!("language_model.mtp.layers.0.mlp.{proj}");
            let name = format!("{mtp_root}.layers.0.mlp.{proj}");
            check(ck_mtp, config, &key, &name)?;
        }
    }
    let embed = format!("{text_root}model.embed_tokens");
    check(ck, config, &embed, &embed)?;
    for i in 0..config.layers {
        if !config.ple[i] {
            continue;
        }
        for k in 0..ngram_count {
            let name = format!(
                "{text_root}model.layers.{i}.ple.ple_embedding.ngram_embedding.{spelling}{k}"
            );
            check(ck, config, &name, &name)?;
        }
    }
    Ok(())
}
