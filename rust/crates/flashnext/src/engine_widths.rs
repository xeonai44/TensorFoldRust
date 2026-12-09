//! Widths of tensors the engine reads directly from the checkpoint:
//! experts, embedding, and n-gram tables.
//!
//! Port of `zig/src/families/flashnext/engine_widths.zig:8-105` and the host
//! half of `apply` (:113-131). The prompt attachment remains with the engine
//! runtime tranche.

use crate::config::{Config, MAX_LAYERS};
use serde_json::Value;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Experts {
    pub gu: [usize; 4],
    pub down: [usize; 4],
}

#[derive(Clone, Debug)]
pub struct Set {
    pub layers: [Option<Experts>; MAX_LAYERS],
    pub mtp: Option<Experts>,
    pub embed: Option<[usize; 2]>,
    pub ple: Option<[usize; 2]>,
    /// Every quantized matrix is 6/32: recorded kernels and fast paths stay on.
    pub uniform: bool,
}

impl Default for Set {
    fn default() -> Self {
        Self {
            layers: [None; MAX_LAYERS],
            mtp: None,
            embed: None,
            ple: None,
            uniform: true,
        }
    }
}

#[derive(Debug)]
pub enum Error {
    UnquantizedAffineTensor,
    ExpertGateUpWidths,
    NgramTableWidths,
    Config(crate::config::Error),
    Widths(crate::widths::Error),
    Warm(crate::engine_warm::WarmError),
    Attach(crate::prompt_w::AttachError),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::UnquantizedAffineTensor => {
                f.write_str("a directly read tensor has no affine width")
            }
            Self::ExpertGateUpWidths => f.write_str("an expert's gate and up widths differ"),
            Self::NgramTableWidths => f.write_str("n-gram table widths differ"),
            Self::Config(e) => write!(f, "{e}"),
            Self::Widths(e) => write!(f, "{e}"),
            Self::Warm(e) => write!(f, "{e}"),
            Self::Attach(e) => write!(f, "{e}"),
        }
    }
}
impl std::error::Error for Error {}
impl From<crate::config::Error> for Error {
    fn from(e: crate::config::Error) -> Self {
        Self::Config(e)
    }
}

fn width(config: &Config, path: &str) -> Result<[usize; 2], Error> {
    let got = config
        .quantization(path)?
        .ok_or(Error::UnquantizedAffineTensor)?;
    Ok([got.bits as usize, got.group])
}

fn same(x: [usize; 2], y: [usize; 2]) -> bool {
    x == y
}
fn or_null(x: [usize; 2]) -> Option<[usize; 2]> {
    if same(x, [6, 32]) { None } else { Some(x) }
}

/// One layer's experts: gate and up share a width because one kernel reads both.
pub fn experts_tfq3(
    config: &Config,
    stem: &str,
    tfq3_routed: bool,
) -> Result<Option<Experts>, Error> {
    const PROJS: [&str; 6] = [
        "switch_mlp.gate_proj",
        "switch_mlp.up_proj",
        "shared_expert.gate_proj",
        "shared_expert.up_proj",
        "switch_mlp.down_proj",
        "shared_expert.down_proj",
    ];
    let mut values = [[0usize; 2]; 6];
    for (j, (proj, out)) in PROJS.into_iter().zip(&mut values).enumerate() {
        let routed = j == 0 || j == 1 || j == 4;
        *out = if tfq3_routed && routed {
            [6, 32]
        } else {
            width(config, &format!("{stem}.mlp.{proj}"))?
        };
    }
    if !same(values[0], values[1]) || !same(values[2], values[3]) {
        return Err(Error::ExpertGateUpWidths);
    }
    if values.iter().all(|&value| same(value, [6, 32])) {
        return Ok(None);
    }
    Ok(Some(Experts {
        gu: [values[0][0], values[0][1], values[2][0], values[2][1]],
        down: [values[4][0], values[4][1], values[5][0], values[5][1]],
    }))
}

pub fn experts(config: &Config, stem: &str) -> Result<Option<Experts>, Error> {
    experts_tfq3(config, stem, false)
}

fn has_overrides(config: &Config) -> bool {
    config.quant.values().any(serde_json::Value::is_object)
}

fn six_uniform(config: &Config) -> bool {
    !has_overrides(config) && config.global_affine.bits == 6 && config.global_affine.group == 32
}

/// Whether a checkpoint directory is the uniform 6/32 format required by
/// programs that read only the recorded kernels.
pub fn uniform_dir(dir: &std::path::Path) -> Result<bool, Error> {
    let config = Config::read(dir.to_str().ok_or(Error::UnquantizedAffineTensor)?)?;
    Ok(six_uniform(&config))
}

pub fn read(config: &Config, spelling: &str) -> Result<Set, Error> {
    read_for(
        config,
        "language_model.",
        spelling,
        config.ngram_shards,
        &[],
        false,
        config.mtp.layers > 0,
    )
}

/// Read every direct tensor's width for the selected text root and n-gram layout.
pub fn read_for(
    config: &Config,
    text_root: &str,
    spelling: &str,
    ngram_count: usize,
    tfq3_layers: &[bool],
    tfq3_mtp: bool,
    has_mtp: bool,
) -> Result<Set, Error> {
    let mut set = Set::default();
    let mut any_tfq3 = tfq3_mtp;
    for (i, slot) in set.layers.iter_mut().enumerate().take(config.layers) {
        let is_tfq3 = tfq3_layers.get(i).copied().unwrap_or(false);
        any_tfq3 |= is_tfq3;
        *slot = experts_tfq3(config, &format!("{text_root}model.layers.{i}"), is_tfq3)?;
    }
    if has_mtp {
        set.mtp = experts_tfq3(config, "language_model.mtp.layers.0", tfq3_mtp)?;
    }
    set.embed = or_null(width(config, &format!("{text_root}model.embed_tokens"))?);
    for i in 0..config.layers {
        if !config.ple[i] {
            continue;
        }
        let stem = format!("{text_root}model.layers.{i}.ple.ple_embedding.ngram_embedding");
        let first = width(config, &format!("{stem}.{spelling}0"))?;
        for k in 1..ngram_count {
            let other = width(config, &format!("{stem}.{spelling}{k}"))?;
            if !same(first, other) {
                return Err(Error::NgramTableWidths);
            }
        }
        set.ple = or_null(first);
    }
    set.uniform = six_uniform(config) && !any_tfq3;
    Ok(set)
}

/// Widths from the engine's own config and index into `m`, the warm walk run;
/// true when all 6/32 (engine_widths.zig:113 apply). The prompt attachment
/// (`replay.prompt_w.attach`) is not ported yet.
///
/// # Errors
/// The width table's, the index's, the direct-read widths', or the warm
/// walk's refusal.
pub fn apply(
    c: &Config,
    map: &serde_json::Map<String, Value>,
    m: &mut crate::replay::Model,
    r: &mut crate::replay::Run,
    p: &mut crate::prompt::Prompt,
) -> Result<bool, Error> {
    // the table is validated here; the index's own widths are what readFor reads
    let _widths = crate::widths::Widths::init(c).map_err(Error::Widths)?;
    let tfq3_layers: Vec<bool> = m.layers.iter().map(|l| l.tfq3).collect();
    let text_root = crate::index::text_root(map)?;
    let spelling = crate::index::ngram_spelling(map);
    let layout = crate::index::ngram_layout(map, c)?;
    let ngram_count = crate::index::ngram_table_count(c, layout)?;
    let set = read_for(
        c,
        text_root,
        spelling,
        ngram_count,
        &tfq3_layers,
        m.has_mtp && m.mtp.tfq3,
        m.has_mtp,
    )?;
    for (layer, xw) in m.layers.iter_mut().zip(set.layers.iter()) {
        layer.xw = *xw;
    }
    if m.has_mtp {
        m.mtp.xw = set.mtp;
    }
    m.embed_w = set.embed;
    m.ple.w = set.ple;
    // the prompt's weights at their widths before the warm compile
    // (engine_widths.zig:128)
    crate::prompt_w::attach(p, m).map_err(Error::Attach)?;
    crate::engine_warm::all(r, m).map_err(Error::Warm)?;
    Ok(set.uniform)
}

#[cfg(test)]
mod tests {
    use super::*;

    const CHECKED_CONFIG: &str = include_str!("../fixtures/config.json");
    const QWEN4_CONFIG: &str = include_str!("../fixtures/qwen4_35b_4bit_config.json");

    fn with(bits: &str, group: &str, entries: &str) -> String {
        let declaration = format!("\"mode\": \"affine\", {entries}");
        CHECKED_CONFIG
            .replacen("\"mode\": \"affine\"", &declaration, 1)
            .replace("\"bits\": 6,", bits)
            .replace("\"group_size\": 32,", group)
    }

    fn read_set(bytes: &str) -> Result<Set, Error> {
        let config = crate::config::parse(bytes.as_bytes())?;
        read(&config, "shard_")
    }

    #[test]
    fn overrides_read_layer_by_layer() {
        let bytes = with(
            "\"bits\": 2,",
            "\"group_size\": 32,",
            r#""language_model.model.embed_tokens": {"bits": 8, "group_size": 64},
            "language_model.model.layers.3.mlp.shared_expert.gate_proj": {"bits": 8, "group_size": 128},
            "language_model.model.layers.3.mlp.shared_expert.up_proj": {"bits": 8, "group_size": 128},
            "language_model.model.layers.3.mlp.shared_expert.down_proj": {"bits": 8, "group_size": 128},
            "language_model.mtp.layers.0.mlp.switch_mlp.gate_proj": {"bits": 4, "group_size": 32},
            "language_model.mtp.layers.0.mlp.switch_mlp.up_proj": {"bits": 4, "group_size": 32}"#,
        );
        let set = read_set(&bytes).unwrap();
        assert!(!set.uniform);
        assert_eq!([2, 32, 8, 128], set.layers[3].unwrap().gu);
        assert_eq!([2, 32, 8, 128], set.layers[3].unwrap().down);
        assert_eq!([2, 32, 2, 32], set.layers[0].unwrap().gu);
        assert_eq!([4, 32, 2, 32], set.mtp.unwrap().gu);
        assert_eq!([2, 32, 2, 32], set.mtp.unwrap().down);
        assert_eq!([8, 64], set.embed.unwrap());
        assert_eq!([2, 32], set.ple.unwrap());
    }

    #[test]
    fn uniform_six_thirty_two_keeps_recorded_kernels() {
        let set = read_set(CHECKED_CONFIG).unwrap();
        assert!(set.uniform);
        assert!(set.embed.is_none() && set.ple.is_none() && set.mtp.is_none());
        assert!(set.layers.iter().all(Option::is_none));
    }

    #[test]
    fn mismatched_expert_gate_up_refuses() {
        let bytes = with(
            "\"bits\": 6,",
            "\"group_size\": 32,",
            r#""language_model.model.layers.0.mlp.switch_mlp.up_proj": {"bits": 4, "group_size": 64}"#,
        );
        assert!(matches!(read_set(&bytes), Err(Error::ExpertGateUpWidths)));
    }

    #[test]
    fn mismatched_ngram_tables_refuse() {
        let bytes = with(
            "\"bits\": 6,",
            "\"group_size\": 32,",
            r#""language_model.model.layers.1.ple.ple_embedding.ngram_embedding.shard_1": {"bits": 4, "group_size": 32}"#,
        );
        assert!(matches!(read_set(&bytes), Err(Error::NgramTableWidths)));
    }

    #[test]
    fn uniform_dir_refuses_non_uniform_or_overridden_checkpoints() {
        let cases = [
            ("\"bits\": 6,", "", true),
            ("\"bits\": 4,", "", false),
            (
                "\"bits\": 6,",
                r#""language_model.model.embed_tokens": {"bits": 8, "group_size": 64}"#,
                false,
            ),
        ];
        for (i, (bits, entries, want)) in cases.into_iter().enumerate() {
            let dir = std::env::temp_dir()
                .join(format!("flash-widths-uniform-{}-{i}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            let bytes = if entries.is_empty() {
                CHECKED_CONFIG.replace("\"bits\": 6,", bits)
            } else {
                with(bits, "\"group_size\": 32,", entries)
            };
            std::fs::write(dir.join("config.json"), bytes).unwrap();
            assert_eq!(want, uniform_dir(&dir).unwrap());
            let _ = std::fs::remove_dir_all(&dir);
        }
    }

    #[test]
    fn qwen4_per_head_widths_read_all_sixteen_tables() {
        let config = crate::config::parse(QWEN4_CONFIG.as_bytes()).unwrap();
        let set = read_for(&config, "", "", 16, &[], false, false).unwrap();
        assert!(!set.uniform);
        assert_eq!([4, 64], set.embed.unwrap());
        assert_eq!([4, 64], set.ple.unwrap());
        assert!(set.mtp.is_none());
        assert_eq!([4, 64, 4, 64], set.layers[0].unwrap().gu);
        assert_eq!([4, 64, 4, 64], set.layers[39].unwrap().down);

        let mixed = QWEN4_CONFIG.replacen(
            "\"mode\": \"affine\"",
            "\"mode\": \"affine\", \"model.layers.1.ple.ple_embedding.ngram_embedding.15\": {\"bits\": 8, \"group_size\": 64}",
            1,
        );
        let config = crate::config::parse(mixed.as_bytes()).unwrap();
        assert!(matches!(
            read_for(&config, "", "", 16, &[], false, false),
            Err(Error::NgramTableWidths)
        ));
    }

    const CHECKED_INDEX: &str = include_str!("../fixtures/index.json");

    fn weight_map() -> serde_json::Map<String, Value> {
        let index: serde_json::Value = serde_json::from_str(CHECKED_INDEX).unwrap();
        index["weight_map"].as_object().unwrap().clone()
    }

    /// `apply` fills the model's warm fields from the config and index and
    /// warms them; the uniform 6/32 checkpoint keeps every recorded kernel.
    #[test]
    fn apply_fills_the_models_warm_fields_and_warms_them() {
        let Some(gpu) = tensorfold_metal::Gpu::open() else {
            return;
        };
        let config = crate::config::parse(CHECKED_CONFIG.as_bytes()).unwrap();
        let mut r = crate::replay::Run::init(gpu);
        // two layers are enough to see the per-layer assignment
        let mut m = crate::replay::test_support::dummy_model(&mut r, 2, 0);
        let mut p = crate::prompt_w::prompt_fixture(&mut r, 2);
        let uniform = apply(&config, &weight_map(), &mut m, &mut r, &mut p).unwrap();
        assert!(uniform);
        assert_eq!(m.embed_w, None);
        assert!(m.layers.iter().all(|l| l.xw.is_none()));
    }

    /// A mixed-width declaration reaches the model's fields.
    #[test]
    fn apply_carries_a_mixed_width_into_the_model() {
        let Some(gpu) = tensorfold_metal::Gpu::open() else {
            return;
        };
        let bytes = with(
            "\"bits\": 2,",
            "\"group_size\": 32,",
            r#""language_model.model.embed_tokens": {"bits": 8, "group_size": 64}"#,
        );
        let config = crate::config::parse(bytes.as_bytes()).unwrap();
        let mut r = crate::replay::Run::init(gpu);
        let mut m = crate::replay::test_support::dummy_model(&mut r, 2, 0);
        let mut p = crate::prompt_w::prompt_fixture(&mut r, 2);
        let uniform = apply(&config, &weight_map(), &mut m, &mut r, &mut p).unwrap();
        assert!(!uniform);
        assert_eq!(m.embed_w, Some([8, 64]));
    }
}
