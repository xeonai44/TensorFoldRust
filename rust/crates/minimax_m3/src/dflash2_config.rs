//! MiniMax-M3's DFlash2 drafter shape from `config.json`'s `dflash2`
//! object (`tools/convert.py` writes it).
//!
//! Host subset of `zig/src/families/minimax_m3/dflash2.zig` (`Config` `:22`,
//! `ring` `:42`, `read` `:47`, `max_block` `:96`, `absorb_rows` `:98`). The
//! drafter's Metal weights, pipelines and decode stay device-bound gaps.

use serde_json::{Map, Value};
use std::path::Path;

/// Rows a block takes (the trained block).
///
/// Upstream: `dflash2.zig:96  pub const max_block`.
pub const MAX_BLOCK: u32 = 8;

/// Context rows one absorb pass projects at most (a prompt chunk's).
///
/// Upstream: `dflash2.zig:98  const absorb_rows`.
pub const ABSORB_ROWS: usize = 2048;

/// The drafter's shape, its defaults matching `dflash2.zig:22-39`.
#[derive(Clone, Debug, PartialEq)]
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
    pub top: u32,
    pub group: u32,
    pub taps: [u32; 6],
    pub theta: f32,
    pub eps: f32,
}

impl Default for Config {
    fn default() -> Self {
        Config {
            layers: 5,
            heads: 64,
            kv_heads: 8,
            hidden: 6144,
            ffn: 12288,
            window: 2048,
            block: 8,
            mask: 200061,
            rank: 256,
            top: 32,
            group: 16,
            taps: [5, 16, 26, 37, 47, 58],
            theta: 5e6,
            eps: 1e-6,
        }
    }
}

impl Config {
    /// Ring slots of a layer's context: the window and a block past it, whole
    /// 128-key blocks.
    ///
    /// Upstream: `dflash2.zig:42  pub fn ring`.
    #[must_use]
    pub fn ring(&self) -> u32 {
        self.window.saturating_add(self.block).next_multiple_of(128)
    }

    /// `dir`'s config.json `dflash2` object; `None` when the key is absent.
    ///
    /// Upstream: `dflash2.zig:47  pub fn read`.
    ///
    /// # Errors
    /// The file's own error, a bad field (`BadDFlash2Config`), or an
    /// unsupported shape (`UnsupportedDFlash2`).
    pub fn read(dir: &Path) -> Result<Option<Config>, Error> {
        let bytes = std::fs::read(dir.join("config.json"))?;
        if bytes.len() > 1 << 22 {
            return Err(Error::TooLarge);
        }
        parse(&bytes)
    }
}

/// The drafter config's refusals.
#[derive(Debug)]
pub enum Error {
    BadDFlash2Config,
    UnsupportedDFlash2,
    TooLarge,
    Json(serde_json::Error),
    Io(std::io::Error),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::BadDFlash2Config => f.write_str("BadDFlash2Config"),
            Error::UnsupportedDFlash2 => f.write_str("UnsupportedDFlash2"),
            Error::TooLarge => f.write_str("StreamTooLong"),
            Error::Json(e) => e.fmt(f),
            Error::Io(e) => e.fmt(f),
        }
    }
}

impl std::error::Error for Error {}

impl From<serde_json::Error> for Error {
    fn from(e: serde_json::Error) -> Self {
        Error::Json(e)
    }
}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Error::Io(e)
    }
}

fn positive_int(o: &Map<String, Value>, key: &str) -> Result<u32, Error> {
    let v = o.get(key).ok_or(Error::BadDFlash2Config)?;
    let Some(i) = v.as_i64() else {
        return Err(Error::BadDFlash2Config);
    };
    if i <= 0 || i > i64::from(u32::MAX) {
        return Err(Error::BadDFlash2Config);
    }
    Ok(i as u32)
}

fn number(o: &Map<String, Value>, key: &str) -> Result<f32, Error> {
    let v = o.get(key).ok_or(Error::BadDFlash2Config)?;
    if let Some(i) = v.as_i64() {
        return Ok(i as f32);
    }
    if let Some(q) = v.as_f64() {
        return Ok(q as f32);
    }
    Err(Error::BadDFlash2Config)
}

/// Parse the `dflash2` object from config.json bytes.
///
/// Upstream: `dflash2.zig:47  Config.read` (after the file read).
pub fn parse(bytes: &[u8]) -> Result<Option<Config>, Error> {
    let doc: Value = serde_json::from_slice(bytes)?;
    let root = doc.as_object().ok_or(Error::BadDFlash2Config)?;
    let Some(d) = root.get("dflash2") else {
        return Ok(None);
    };
    let Some(o) = d.as_object() else {
        return Err(Error::BadDFlash2Config);
    };
    let mut c = Config {
        layers: positive_int(o, "num_hidden_layers")?,
        heads: positive_int(o, "num_attention_heads")?,
        kv_heads: positive_int(o, "num_key_value_heads")?,
        hidden: positive_int(o, "hidden_size")?,
        ffn: positive_int(o, "intermediate_size")?,
        window: positive_int(o, "sliding_window")?,
        block: positive_int(o, "block_size")?,
        mask: positive_int(o, "mask_token_id")?,
        rank: positive_int(o, "selector_rank")?,
        top: positive_int(o, "selector_top_k")?,
        group: positive_int(o, "conv_group_size")?,
        theta: number(o, "rope_theta")?,
        eps: number(o, "rms_norm_eps")?,
        ..Config::default()
    };
    let taps = o
        .get("target_layer_ids")
        .ok_or(Error::BadDFlash2Config)?
        .as_array()
        .ok_or(Error::BadDFlash2Config)?;
    if taps.len() != c.taps.len() {
        return Err(Error::UnsupportedDFlash2);
    }
    for (x, y) in taps.iter().zip(c.taps.iter_mut()) {
        let i = x.as_i64().ok_or(Error::BadDFlash2Config)?;
        if i < 0 || i > i64::from(u32::MAX) {
            return Err(Error::BadDFlash2Config);
        }
        *y = i as u32;
    }
    if positive_int(o, "head_dim")? != 128
        || positive_int(o, "conv_kernel_size")? != 2
        || c.layers > 8
        || c.block != 8
        || c.rank != 256
        || c.top != 32
        || c.heads % c.kv_heads != 0
        || c.hidden % c.group != 0
    {
        return Err(Error::UnsupportedDFlash2);
    }
    Ok(Some(c))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    const FULL: &str = r#"{
        "dflash2": {
            "num_hidden_layers": 5,
            "num_attention_heads": 64,
            "num_key_value_heads": 8,
            "hidden_size": 6144,
            "intermediate_size": 12288,
            "sliding_window": 2048,
            "block_size": 8,
            "mask_token_id": 200061,
            "selector_rank": 256,
            "selector_top_k": 32,
            "conv_group_size": 16,
            "rope_theta": 5000000.0,
            "rms_norm_eps": 1e-6,
            "head_dim": 128,
            "conv_kernel_size": 2,
            "target_layer_ids": [5, 16, 26, 37, 47, 58]
        }
    }"#;

    static NEXT: AtomicU64 = AtomicU64::new(0);

    fn temp_dir(tag: &str) -> std::path::PathBuf {
        let n = NEXT.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "tf-minimax-dflash2-{}-{}-{}",
            std::process::id(),
            tag,
            n
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// Port-added (upstream dflash2.zig has no inline walks): defaults and
    /// the 128-key ring rounding (`:22-44`).
    #[test]
    fn defaults_and_ring_round_to_whole_128_key_blocks() {
        let c = Config::default();
        assert_eq!(c.layers, 5);
        assert_eq!(c.heads, 64);
        assert_eq!(c.kv_heads, 8);
        assert_eq!(c.hidden, 6144);
        assert_eq!(c.ffn, 12288);
        assert_eq!(c.window, 2048);
        assert_eq!(c.block, 8);
        assert_eq!(c.mask, 200061);
        assert_eq!(c.rank, 256);
        assert_eq!(c.top, 32);
        assert_eq!(c.group, 16);
        assert_eq!(c.taps, [5, 16, 26, 37, 47, 58]);
        assert_eq!(c.theta, 5e6);
        assert_eq!(c.eps, 1e-6);
        assert_eq!(c.ring(), 2176);
        let small = Config {
            window: 2000,
            block: 8,
            ..c
        };
        assert_eq!(small.ring(), 2048);
        assert_eq!(MAX_BLOCK, 8);
        assert_eq!(ABSORB_ROWS, 2048);
    }

    /// Port-added: the full `dflash2` object parses, and an absent key is
    /// `None` (`:47-55`).
    #[test]
    fn the_release_object_parses_and_an_absent_key_is_none() {
        let c = parse(FULL.as_bytes()).unwrap().unwrap();
        assert_eq!(c, Config::default());
        assert_eq!(parse(b"{}").unwrap(), None);
        let dir = temp_dir("read");
        std::fs::write(dir.join("config.json"), FULL).unwrap();
        assert_eq!(Config::read(&dir).unwrap(), Some(Config::default()));
        std::fs::write(dir.join("config.json"), b"{}").unwrap();
        assert_eq!(Config::read(&dir).unwrap(), None);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Port-added: malformed fields, non-objects and bad tap arrays refuse by
    /// name (`:56-89`).
    #[test]
    fn malformed_and_unsupported_configs_refuse() {
        for (from, to) in [
            ("\"num_hidden_layers\": 5", "\"num_hidden_layers\": 0"),
            ("\"hidden_size\": 6144", "\"hidden_size\": 6144.5"),
            ("\"rope_theta\": 5000000.0", "\"rope_theta\": \"big\""),
            (
                "\"target_layer_ids\": [5, 16, 26, 37, 47, 58]",
                "\"target_layer_ids\": [5, 16]",
            ),
            ("[5, 16, 26, 37, 47, 58]", "[5, 16, 26, 37, 47, -1]"),
            ("[5, 16, 26, 37, 47, 58]", "[5, 16, 26, 37, 47, \"x\"]"),
            ("\"head_dim\": 128", "\"head_dim\": 96"),
            ("\"conv_kernel_size\": 2", "\"conv_kernel_size\": 3"),
            ("\"num_hidden_layers\": 5", "\"num_hidden_layers\": 9"),
            ("\"block_size\": 8", "\"block_size\": 7"),
            ("\"selector_rank\": 256", "\"selector_rank\": 128"),
            ("\"selector_top_k\": 32", "\"selector_top_k\": 16"),
            ("\"num_attention_heads\": 64", "\"num_attention_heads\": 63"),
            ("\"conv_group_size\": 16", "\"conv_group_size\": 7"),
            ("\"target_layer_ids\"", "\"target_layer_ids_missing\""),
        ] {
            let bytes = FULL.replace(from, to);
            assert_ne!(bytes, FULL, "{from}");
            assert!(parse(bytes.as_bytes()).is_err(), "{from} -> {to}");
        }
        assert!(matches!(
            parse(br#"{"dflash2": 3}"#),
            Err(Error::BadDFlash2Config)
        ));
        assert!(matches!(
            parse(
                FULL.replace("\"head_dim\": 128", "\"head_dim\": 96")
                    .as_bytes()
            ),
            Err(Error::UnsupportedDFlash2)
        ));
        assert!(matches!(
            parse(
                FULL.replace("[5, 16, 26, 37, 47, 58]", "[5, 16]")
                    .as_bytes()
            ),
            Err(Error::UnsupportedDFlash2)
        ));
        assert!(matches!(parse(b"not json"), Err(Error::Json(_))));
    }
}
