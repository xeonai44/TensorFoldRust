//! The one Inkling2 Mini DFlash2 checkpoint layout accepted by the CUDA drafter.
//!
//! Port of `zig/src/families/inkling2/cuda_dflash2_config.zig` (167 lines).
//! Pure host JSON and geometry validation; both inline upstream walks are
//! mirrored in the tests below. Labelled adaptations: `std.Io` becomes
//! `std::fs` (with the same 1 MiB config read limit), JSON is read through
//! `serde_json::Value`, errors are one enum, and the `gpa` allocator
//! parameters are dropped.

use serde_json::Value;

use crate::config as target_config;
use crate::loop_engine;

pub const HIDDEN: u32 = 2304;
pub const LAYERS_N: u32 = 5;
pub const Q_HEADS: u32 = 32;
pub const KV_HEADS: u32 = 8;
pub const HEAD_DIM: u32 = 128;
pub const QUERY_WIDTH: usize = Q_HEADS as usize * HEAD_DIM as usize;
pub const KV_WIDTH: usize = KV_HEADS as usize * HEAD_DIM as usize;
pub const INTERMEDIATE: u32 = 6912;
pub const CONV_GROUP_SIZE: u32 = 16;
pub const CONV_GROUPS: usize = HIDDEN as usize / CONV_GROUP_SIZE as usize;
pub const DYN_WIDTH: usize = 2 * CONV_GROUPS * 2;
pub const BLOCK_SIZE: u32 = 8;
pub const RANK: u32 = 256;
pub const TOP_K: u32 = 16;
pub const WINDOW_SIZE: u32 = 2048;
/// Upstream: `cuda_dflash2_config.zig:21  pub const ring_size`.
pub const RING_SIZE: usize = (WINDOW_SIZE as usize + BLOCK_SIZE as usize).next_multiple_of(128);
pub const PADDED_VOCAB: u32 = 201024;
pub const VALID_VOCAB: u32 = 200058;
pub const TAPS_N: usize = 4;

/// The config file read cap (`cuda_dflash2_config.zig:113,123  .limited(1 << 20)`).
pub const CONFIG_LIMIT: u64 = 1 << 20;

/// The module's refusals (upstream's error names plus JSON and file I/O).
#[derive(Debug)]
pub enum Error {
    BadDFlash2Config,
    NotDFlash2Config,
    UnsupportedDFlash2Config,
    DFlash2TargetMismatch,
    StreamTooLong,
    Io(std::io::Error),
    Json(serde_json::Error),
}

impl PartialEq for Error {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Error::Io(a), Error::Io(b)) => a.kind() == b.kind(),
            (a, b) => std::mem::discriminant(a) == std::mem::discriminant(b),
        }
    }
}

impl Eq for Error {}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::BadDFlash2Config => f.write_str("BadDFlash2Config"),
            Error::NotDFlash2Config => f.write_str("NotDFlash2Config"),
            Error::UnsupportedDFlash2Config => f.write_str("UnsupportedDFlash2Config"),
            Error::DFlash2TargetMismatch => f.write_str("DFlash2TargetMismatch"),
            Error::StreamTooLong => f.write_str("StreamTooLong"),
            Error::Io(e) => e.fmt(f),
            Error::Json(e) => e.fmt(f),
        }
    }
}

impl std::error::Error for Error {}

/// The admitted DFlash2 drafter layout.
///
/// Upstream: `cuda_dflash2_config.zig:26  pub const Config`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Config {
    pub layers: u32,
    pub heads: u32,
    pub kv_heads: u32,
    pub hidden: u32,
    pub ffn: u32,
    pub window: u32,
    pub block: u32,
    pub mask: u32,
    pub rank: u32,
    pub top_k: u32,
    pub conv_group_size: u32,
    pub taps: [u32; TAPS_N],
    pub theta: f32,
    pub eps: f32,
    pub softcap: f32,
}

impl Default for Config {
    fn default() -> Self {
        Config {
            layers: LAYERS_N,
            heads: Q_HEADS,
            kv_heads: KV_HEADS,
            hidden: HIDDEN,
            ffn: INTERMEDIATE,
            window: WINDOW_SIZE,
            block: BLOCK_SIZE,
            mask: 200056,
            rank: RANK,
            top_k: TOP_K,
            conv_group_size: CONV_GROUP_SIZE,
            taps: loop_engine::TAP_LAYERS,
            theta: 10000.0,
            eps: 1e-6,
            softcap: 30.0,
        }
    }
}

fn read_int(o: &serde_json::Map<String, Value>, key: &str) -> Result<u32, Error> {
    let Some(v) = o.get(key) else {
        return Err(Error::BadDFlash2Config);
    };
    let Some(n) = v.as_u64() else {
        return Err(Error::BadDFlash2Config);
    };
    if n == 0 || n > u64::from(u32::MAX) {
        return Err(Error::BadDFlash2Config);
    }
    Ok(n as u32)
}

fn read_float(o: &serde_json::Map<String, Value>, key: &str) -> Result<f32, Error> {
    let Some(v) = o.get(key) else {
        return Err(Error::BadDFlash2Config);
    };
    let Value::Number(n) = v else {
        return Err(Error::BadDFlash2Config);
    };
    if let Some(i) = n.as_i64() {
        return Ok(i as f32);
    }
    if let Some(u) = n.as_u64() {
        return Ok(u as f32);
    }
    n.as_f64()
        .map(|f| f as f32)
        .ok_or(Error::BadDFlash2Config)
}

impl Config {
    /// Parse and validate a DFlash2 `config.json`.
    ///
    /// Upstream: `cuda_dflash2_config.zig:43  pub fn parse`.
    ///
    /// # Errors
    /// [`Error::NotDFlash2Config`] for a non-DFlash2 architecture,
    /// [`Error::BadDFlash2Config`] for missing or malformed fields,
    /// [`Error::UnsupportedDFlash2Config`] for a geometry the CUDA drafter
    /// does not serve, and [`Error::Json`] for malformed JSON.
    pub fn parse(text: &[u8]) -> Result<Config, Error> {
        let doc: Value = serde_json::from_slice(text).map_err(Error::Json)?;
        let Value::Object(root) = &doc else {
            return Err(Error::BadDFlash2Config);
        };
        let arch = root
            .get("architectures")
            .ok_or(Error::NotDFlash2Config)?;
        let is_dflash2 = arch
            .as_array()
            .and_then(|a| a.first())
            .and_then(Value::as_str)
            .is_some_and(|name| name == "DFlash2DraftModel");
        if !is_dflash2 {
            return Err(Error::NotDFlash2Config);
        }
        let dc = root
            .get("dflash_config")
            .ok_or(Error::BadDFlash2Config)?
            .as_object()
            .ok_or(Error::BadDFlash2Config)?;
        let theta: f32 = if let Some(rp) = root.get("rope_parameters") {
            let rp = rp.as_object().ok_or(Error::BadDFlash2Config)?;
            read_float(rp, "rope_theta")?
        } else {
            read_float(root, "rope_theta")?
        };
        let mode = dc
            .get("selector_softcap_mode")
            .ok_or(Error::BadDFlash2Config)?;
        if mode.as_str() != Some("after_correction") {
            return Err(Error::UnsupportedDFlash2Config);
        }
        let mut c = Config {
            layers: read_int(root, "num_hidden_layers")?,
            heads: read_int(root, "num_attention_heads")?,
            kv_heads: read_int(root, "num_key_value_heads")?,
            hidden: read_int(root, "hidden_size")?,
            ffn: read_int(root, "intermediate_size")?,
            window: read_int(root, "sliding_window")?,
            block: read_int(dc, "block_size")?,
            mask: read_int(dc, "mask_token_id")?,
            rank: read_int(dc, "selector_rank")?,
            top_k: read_int(dc, "selector_top_k")?,
            conv_group_size: read_int(dc, "conv_group_size")?,
            theta,
            eps: read_float(root, "rms_norm_eps")?,
            softcap: read_float(dc, "final_logit_softcapping")?,
            ..Config::default()
        };
        let taps_v = dc
            .get("target_layer_ids")
            .ok_or(Error::BadDFlash2Config)?;
        let taps = taps_v
            .as_array()
            .filter(|a| a.len() == TAPS_N)
            .ok_or(Error::UnsupportedDFlash2Config)?;
        for (item, dst) in taps.iter().zip(c.taps.iter_mut()) {
            let item = item.as_i64().ok_or(Error::BadDFlash2Config)?;
            if !(0..=i64::from(u32::MAX)).contains(&item) {
                return Err(Error::BadDFlash2Config);
            }
            *dst = item as u32;
        }
        if read_int(root, "head_dim")? != HEAD_DIM
            || read_int(root, "vocab_size")? != PADDED_VOCAB
            || read_int(dc, "conv_kernel_size")? != 2
            || c.layers != LAYERS_N
            || c.heads != Q_HEADS
            || c.kv_heads != KV_HEADS
            || c.hidden != HIDDEN
            || c.ffn != INTERMEDIATE
            || c.window != WINDOW_SIZE
            || c.block != BLOCK_SIZE
            || c.rank != RANK
            || c.top_k != TOP_K
            || c.conv_group_size != CONV_GROUP_SIZE
            || c.mask >= PADDED_VOCAB
            || c.taps != loop_engine::TAP_LAYERS
        {
            return Err(Error::UnsupportedDFlash2Config);
        }
        Ok(c)
    }
}

fn read_limited(path: &std::path::Path) -> Result<Vec<u8>, Error> {
    use std::io::Read;
    let file = std::fs::File::open(path).map_err(Error::Io)?;
    let mut bytes = Vec::new();
    file.take(CONFIG_LIMIT + 1)
        .read_to_end(&mut bytes)
        .map_err(Error::Io)?;
    if bytes.len() as u64 > CONFIG_LIMIT {
        return Err(Error::StreamTooLong);
    }
    Ok(bytes)
}

/// Whether `dir` holds a `DFlash2DraftModel` config, never a `.safetensors`
/// file; any read or parse refusal reads false.
///
/// Upstream: `cuda_dflash2_config.zig:109  pub fn isDFlash2Dir`.
#[must_use]
pub fn is_dflash2_dir(dir: &str) -> bool {
    if dir.ends_with(".safetensors") {
        return false;
    }
    let path = std::path::Path::new(dir).join("config.json");
    let Ok(bytes) = read_limited(&path) else {
        return false;
    };
    Config::parse(&bytes).is_ok()
}

/// Read `dir/config.json` and check it against the Inkling2 Mini target.
///
/// Upstream: `cuda_dflash2_config.zig:120  pub fn readConfig`.
///
/// # Errors
/// [`Config::parse`]'s refusals, [`Error::Io`] or [`Error::StreamTooLong`]
/// for the config read, and [`Error::DFlash2TargetMismatch`] when `target`
/// is not Mini with the 48 scheduled visits, padded/valid vocabulary and
/// four DFlash2 taps.
pub fn read_config(dir: &str, target: &target_config::Config) -> Result<Config, Error> {
    let path = std::path::Path::new(dir).join("config.json");
    let bytes = read_limited(&path)?;
    let c = Config::parse(&bytes)?;
    if target.text.hidden != HIDDEN
        || target.text.visit_count() != 48
        || target.text.vocab != PADDED_VOCAB
        || target.text.unpadded_vocab != VALID_VOCAB
    {
        return Err(Error::DFlash2TargetMismatch);
    }
    let mtp = target.mtp.ok_or(Error::DFlash2TargetMismatch)?;
    if mtp.taps_n != TAPS_N as u32 || mtp.taps[..TAPS_N] != c.taps {
        return Err(Error::DFlash2TargetMismatch);
    }
    Ok(c)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    const VALID: &str =
        r#"{"architectures":["DFlash2DraftModel"],"head_dim":128,"hidden_size":2304,"intermediate_size":6912,
"num_attention_heads":32,"num_hidden_layers":5,"num_key_value_heads":8,"rms_norm_eps":1e-6,
"rope_parameters":{"rope_theta":10000.0},"sliding_window":2048,"vocab_size":201024,
"dflash_config":{"block_size":8,"conv_group_size":16,"conv_kernel_size":2,"final_logit_softcapping":30.0,
"mask_token_id":200056,"selector_rank":256,"selector_softcap_mode":"after_correction","selector_top_k":16,
"target_layer_ids":[5,23,41,48]}}"#;

    static NEXT_DIR: AtomicU64 = AtomicU64::new(0);

    struct TempDir {
        path: std::path::PathBuf,
    }

    impl TempDir {
        fn new(tag: &str) -> TempDir {
            let n = NEXT_DIR.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "inkling2-dflash2-{tag}-{}-{n}",
                std::process::id()
            ));
            std::fs::create_dir_all(&path).unwrap();
            TempDir { path }
        }

        fn str(&self) -> &str {
            self.path.to_str().unwrap()
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.path);
        }
    }

    /// Mirrors `cuda_dflash2_config.zig:142  test "CUDA DFlash2 config accepts only the served geometry"`.
    #[test]
    fn cuda_dflash2_config_accepts_only_the_served_geometry() {
        let c = Config::parse(VALID.as_bytes()).unwrap();
        assert_eq!(BLOCK_SIZE, c.block);
        assert_eq!(loop_engine::TAP_LAYERS, c.taps);
        assert_eq!(200056, c.mask);
        let bad = VALID.replace("\"block_size\":8", "\"block_size\":16");
        assert_eq!(
            Err(Error::UnsupportedDFlash2Config),
            Config::parse(bad.as_bytes())
        );
        let other = VALID.replace(
            "\"architectures\":[\"DFlash2DraftModel\"]",
            "\"architectures\":[\"OtherDraftModel\"]",
        );
        assert_eq!(
            Err(Error::NotDFlash2Config),
            Config::parse(other.as_bytes())
        );
    }

    /// Mirrors `cuda_dflash2_config.zig:155  test "CUDA DFlash2 target compatibility counts scheduled visits, not physical layers"`.
    #[test]
    fn cuda_dflash2_target_compatibility_counts_scheduled_visits_not_physical_layers() {
        let mut why = target_config::Why::default();
        let target = target_config::parse(
            include_bytes!("../tests/fixtures/mini_config.json"),
            &mut why,
        )
        .unwrap();
        assert_eq!(24, target.text.layers);
        assert_eq!(48, target.text.visit_count());
        let tmp = TempDir::new("target");
        std::fs::write(tmp.path.join("config.json"), VALID).unwrap();
        let c = read_config(tmp.str(), &target).unwrap();
        assert_eq!(loop_engine::TAP_LAYERS, c.taps);
    }

    /// Port-added walk: directory admission and target/read refusals.
    #[test]
    fn cuda_dflash2_directory_admission_and_refusals() {
        let tmp = TempDir::new("dir");
        assert!(!is_dflash2_dir(tmp.str()));
        std::fs::write(tmp.path.join("config.json"), VALID).unwrap();
        assert!(is_dflash2_dir(tmp.str()));
        assert!(!is_dflash2_dir(&format!("{}.safetensors", tmp.str())));
        let other = VALID.replace(
            "\"architectures\":[\"DFlash2DraftModel\"]",
            "\"architectures\":[\"OtherDraftModel\"]",
        );
        std::fs::write(tmp.path.join("config.json"), other).unwrap();
        assert!(!is_dflash2_dir(tmp.str()));

        let mut why = target_config::Why::default();
        let target =
            target_config::parse(include_bytes!("../tests/fixtures/mini_config.json"), &mut why)
                .unwrap();
        assert_eq!(
            Err(Error::NotDFlash2Config),
            read_config(tmp.str(), &target)
        );
        std::fs::write(tmp.path.join("config.json"), VALID).unwrap();
        let mut wrong = target;
        wrong.text.hidden = 2048;
        assert_eq!(
            Err(Error::DFlash2TargetMismatch),
            read_config(tmp.str(), &wrong)
        );
        let mut wrong = target;
        wrong.mtp = None;
        assert_eq!(
            Err(Error::DFlash2TargetMismatch),
            read_config(tmp.str(), &wrong)
        );
        let mut wrong = target;
        wrong.mtp.as_mut().unwrap().taps[0] = 6;
        assert_eq!(
            Err(Error::DFlash2TargetMismatch),
            read_config(tmp.str(), &wrong)
        );
    }
}
