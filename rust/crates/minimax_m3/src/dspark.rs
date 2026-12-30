//! MiniMax-M3.1's DSpark drafter shape from `dspark/config.json` (or the
//! `dspark` object of a release config): defaults, config admission, ring
//! geometry and the drafter's host buffer plan.
//!
//! Port of the host slice of `zig/src/families/minimax_m3/dspark.zig`: `Config`
//! (`:21`–`:93`, including `ring` `:39` and `read` `:43`), `max_block` (`:96`),
//! `absorb_rows` (`:98`), the kernel `names` (`:168`), the scratch `fields`
//! list (`:172`), `Drafter::laneBytes` (`:264`–`:266`) and the host half of
//! `Drafter::init`'s scratch `sizes` (`:213`–`:215`). The Metal-backed
//! `load`/`Drafter` (`init` pipelines and buffers, vtable callbacks,
//! `absorbRows`/`encodeBlocks`/`attend`/`holdFn`/`warm`) needs a device and
//! stays unported. Upstream `dspark.zig` has no inline tests; the tests here
//! are port-added host walks.

use std::path::Path;

use serde_json::{Map, Value};

use crate::hold_batch;

/// Rows a block takes at most (the trained block is 7).
///
/// Upstream: `dspark.zig:96  pub const max_block`.
pub const MAX_BLOCK: u32 = 8;

/// Context rows one absorb pass projects at most (a prompt chunk's).
///
/// Upstream: `dspark.zig:98  const absorb_rows`.
pub const ABSORB_ROWS: usize = 2048;

/// The drafter's compute kernels, in pipeline order.
///
/// Upstream: `dspark.zig:168  const names`.
pub const KERNEL_NAMES: [&str; 5] = [
    "mm_norm16",
    "mm_draft_prep",
    "mm_draft_vec",
    "mm_markov_step",
    "mm_markov_pick",
];

/// The drafter's scratch buffers, in `init`'s allocation order.
///
/// Upstream: `dspark.zig:172  const fields`.
pub const FIELDS: [&str; 20] = [
    "ids", "resid", "x", "qkv", "q", "attn", "y", "gu", "act", "logits", "pm", "pl", "po", "best",
    "best_id", "seq", "fcx", "hctx", "kv", "sums",
];

/// The DSpark config reader's refusals.
///
/// Upstream: `dspark.zig:51  error.BadDSparkConfig`, `dspark.zig:85
/// error.UnsupportedDSpark`, plus the file/`std.json` errors and the labelled
/// 4 MiB read cap (`dspark.zig:46  .limited(1 << 22)`) and checked host
/// arithmetic (`scratch_sizes`).
#[derive(Debug)]
pub enum Error {
    BadDSparkConfig,
    UnsupportedDSpark,
    TooLarge,
    Overflow,
    Json(serde_json::Error),
    Io(std::io::Error),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::BadDSparkConfig => "BadDSparkConfig",
            Error::UnsupportedDSpark => "UnsupportedDSpark",
            Error::TooLarge => "TooLarge",
            Error::Overflow => "Overflow",
            Error::Json(e) => return e.fmt(f),
            Error::Io(e) => return e.fmt(f),
        })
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

/// The drafter's shape from config.json's `dspark` (tools/convert.py writes it).
///
/// Upstream: `dspark.zig:21  pub const Config`.
#[derive(Clone, Debug, PartialEq)]
pub struct Config {
    pub layers: u32,
    pub heads: u32,
    pub kv_heads: u32,
    pub hidden: u32,
    pub ffn: u32,
    pub window: u32,
    pub block: u32,
    pub noise: u32,
    pub rank: u32,
    pub taps: [u32; 5],
    pub rotary: u32,
    pub theta: f32,
    pub eps: f32,
    pub alpha: f32,
    pub limit: f32,
}

impl Default for Config {
    fn default() -> Self {
        Config {
            layers: 5,
            heads: 64,
            kv_heads: 4,
            hidden: 6144,
            ffn: 12288,
            window: 4096,
            block: 7,
            noise: 200058,
            rank: 256,
            taps: [3, 17, 31, 45, 59],
            rotary: 64,
            theta: 1e7,
            eps: 1e-6,
            alpha: 1.702,
            limit: 7.0,
        }
    }
}

impl Config {
    /// Ring slots of a layer's context: the window and a block past it, whole
    /// 128-key blocks.
    ///
    /// Upstream: `dspark.zig:39  pub fn ring`.
    #[must_use]
    pub fn ring(&self) -> u32 {
        // upstream uses `std.mem.alignForward(u32, c.window + c.block, 128)`;
        // the u64 arithmetic keeps an overflowing config from panicking while
        // matching it for every valid shape.
        let sum = u64::from(self.window) + u64::from(self.block);
        sum.div_ceil(128)
            .saturating_mul(128)
            .min(u64::from(u32::MAX)) as u32
    }

    /// `dir`'s pinned `config.json` `dspark` object; `None` when the key is
    /// absent.
    ///
    /// Upstream: `dspark.zig:43  pub fn read`.
    ///
    /// # Errors
    /// The file's own error, the parse's, or the config's refusal.
    pub fn read(dir: &Path) -> Result<Option<Config>, Error> {
        let bytes = std::fs::read(dir.join("config.json"))?;
        if bytes.len() > 1 << 22 {
            return Err(Error::TooLarge);
        }
        parse_dspark(&bytes)
    }

    /// Device bytes one stream's context takes.
    ///
    /// Upstream: `dspark.zig:264  Drafter.laneBytes`.
    #[must_use]
    pub fn lane_bytes(&self) -> usize {
        let c = self;
        c.layers as usize * 2 * c.ring() as usize * c.kv_heads as usize * 128 * 2
    }

    /// The drafter's scratch buffer sizes in [`FIELDS`] order for a target
    /// vocabulary of `vocab`.
    ///
    /// Upstream: `dspark.zig:213`–`:215` (`Drafter.init`'s `sizes`).
    ///
    /// # Errors
    /// `Overflow` when a shape would overflow `usize`.
    pub fn scratch_sizes(&self, vocab: usize) -> Result<[usize; 20], Error> {
        let c = self;
        let h = c.hidden as usize;
        let ffn = c.ffn as usize;
        let qw = mul(c.heads as usize, 128)?;
        let kvw = mul(c.kv_heads as usize, 128)?;
        let qkv_width = qw.checked_add(mul(2, kvw)?).ok_or(Error::Overflow)?;
        let r = mul(MAX_BLOCK as usize, hold_batch::MAX_BLOCKS)?;
        let one = MAX_BLOCK as usize;
        let nblk = (c.ring() as usize) / 128 + 1;
        let groups = vocab.checked_add(255).ok_or(Error::Overflow)? / 256;
        let per_head_nblk = mul(mul(c.heads as usize, one)?, nblk)?;
        let absorb_h = mul(ABSORB_ROWS, h)?;
        let absorb_h_bytes = mul(absorb_h, 2)?;
        let absorb_kvw = mul(mul(mul(ABSORB_ROWS, c.layers as usize)?, 2)?, mul(kvw, 2)?)?;
        let absorb_taps = mul(mul(absorb_h, c.taps.len())?, 4)? / 32;
        Ok([
            mul(r, 4)?,
            mul(mul(r, h)?, 4)?,
            mul(r, mul(h, 2)?)?,
            mul(mul(r, qkv_width)?, 2)?,
            mul(mul(r, qw)?, 2)?,
            mul(mul(r, qw)?, 2)?,
            mul(r, mul(h, 2)?)?,
            mul(mul(r, 2)?, mul(ffn, 2)?)?,
            mul(mul(r, ffn)?, 2)?,
            mul(mul(r, vocab)?, 2)?,
            mul(per_head_nblk, 4)?,
            mul(per_head_nblk, 4)?,
            mul(mul(per_head_nblk, 128)?, 4)?,
            mul(groups, 4)?,
            mul(groups, 4)?,
            mul(mul(hold_batch::MAX_BLOCKS, 16)?, 4)?,
            absorb_h_bytes,
            absorb_h_bytes,
            absorb_kvw,
            absorb_taps,
        ])
    }
}

fn mul(a: usize, b: usize) -> Result<usize, Error> {
    a.checked_mul(b).ok_or(Error::Overflow)
}

fn int(o: &Map<String, Value>, key: &str) -> Result<u32, Error> {
    let Some(Value::Number(n)) = o.get(key) else {
        return Err(Error::BadDSparkConfig);
    };
    let Some(i) = n.as_i64() else {
        return Err(Error::BadDSparkConfig);
    };
    if i <= 0 || i > i64::from(u32::MAX) {
        return Err(Error::BadDSparkConfig);
    }
    Ok(i as u32)
}

fn float(o: &Map<String, Value>, key: &str) -> Result<f32, Error> {
    let Some(Value::Number(n)) = o.get(key) else {
        return Err(Error::BadDSparkConfig);
    };
    if let Some(i) = n.as_i64() {
        return Ok(i as f32);
    }
    n.as_f64().map(|q| q as f32).ok_or(Error::BadDSparkConfig)
}

/// Parse `bytes` as a config document and return its `dspark` object, if any.
///
/// Upstream: `dspark.zig:48`–`:92` (`Config.read` after the file read).
///
/// # Errors
/// `BadDSparkConfig` for a malformed `dspark` object, `UnsupportedDSpark` for
/// a shape DSpark does not admit, or the JSON parse error.
pub fn parse_dspark(bytes: &[u8]) -> Result<Option<Config>, Error> {
    let doc: Value = serde_json::from_slice(bytes)?;
    let Value::Object(root) = &doc else {
        return Err(Error::BadDSparkConfig);
    };
    let Some(d) = root.get("dspark") else {
        return Ok(None);
    };
    let Value::Object(o) = d else {
        return Err(Error::BadDSparkConfig);
    };
    let mut c = Config {
        layers: int(o, "num_hidden_layers")?,
        heads: int(o, "num_attention_heads")?,
        kv_heads: int(o, "num_key_value_heads")?,
        hidden: int(o, "hidden_size")?,
        ffn: int(o, "dspark_ffn_hidden_size")?,
        window: int(o, "sliding_window")?,
        block: int(o, "dspark_block_size")?,
        noise: int(o, "dspark_noise_token_id")?,
        rank: int(o, "dspark_markov_rank")?,
        rotary: int(o, "rotary_dim")?,
        theta: float(o, "rope_theta")?,
        eps: float(o, "rms_norm_eps")?,
        alpha: float(o, "swiglu_alpha")?,
        limit: float(o, "swiglu_limit")?,
        ..Config::default()
    };
    let Some(Value::Array(items)) = o.get("dspark_target_layer_ids") else {
        return Err(Error::BadDSparkConfig);
    };
    if items.len() != c.taps.len() {
        return Err(Error::UnsupportedDSpark);
    }
    for (x, y) in items.iter().zip(&mut c.taps) {
        let Value::Number(n) = x else {
            return Err(Error::BadDSparkConfig);
        };
        let tap = n.as_i64().ok_or(Error::BadDSparkConfig)?;
        if tap < 0 || tap > i64::from(u32::MAX) {
            return Err(Error::BadDSparkConfig);
        }
        *y = tap as u32;
    }
    if int(o, "head_dim")? != 128
        || c.layers > MAX_BLOCK
        || c.block > MAX_BLOCK
        || c.rank != 256
        || c.heads % c.kv_heads != 0
    {
        return Err(Error::UnsupportedDSpark);
    }
    Ok(Some(c))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    const VALID: &str = r#"{
        "dspark": {
            "num_hidden_layers": 5,
            "num_attention_heads": 64,
            "num_key_value_heads": 4,
            "hidden_size": 6144,
            "dspark_ffn_hidden_size": 12288,
            "sliding_window": 4096,
            "dspark_block_size": 7,
            "dspark_noise_token_id": 200058,
            "dspark_markov_rank": 256,
            "dspark_target_layer_ids": [3, 17, 31, 45, 59],
            "rotary_dim": 64,
            "rope_theta": 10000000,
            "rms_norm_eps": 0.000001,
            "swiglu_alpha": 1.702,
            "swiglu_limit": 7.0,
            "head_dim": 128
        }
    }"#;

    fn replace(from: &str, to: &str) -> String {
        let out = VALID.replace(from, to);
        assert_ne!(out, VALID, "replacement did not match: {from}");
        out
    }

    /// Port-added host walk: the release defaults, ring rounding, lane bytes
    /// and the 20-entry scratch plan stay pinned to `dspark.zig`'s literals.
    #[test]
    fn defaults_ring_lane_bytes_and_scratch_sizes_match_the_release_shape() {
        let c = Config::default();
        assert_eq!(c.layers, 5);
        assert_eq!(c.heads, 64);
        assert_eq!(c.kv_heads, 4);
        assert_eq!(c.hidden, 6144);
        assert_eq!(c.ffn, 12288);
        assert_eq!(c.window, 4096);
        assert_eq!(c.block, 7);
        assert_eq!(c.noise, 200058);
        assert_eq!(c.rank, 256);
        assert_eq!(c.taps, [3, 17, 31, 45, 59]);
        assert_eq!(c.rotary, 64);
        assert_eq!(c.theta, 1e7);
        assert_eq!(c.eps, 1e-6);
        assert_eq!(c.alpha, 1.702);
        assert_eq!(c.limit, 7.0);
        // 4096 + 7 = 4103 rounds up to 33 * 128 = 4224
        assert_eq!(c.ring(), 4224);
        assert_eq!(MAX_BLOCK, 8);
        assert_eq!(ABSORB_ROWS, 2048);
        assert_eq!(KERNEL_NAMES.len(), 5);
        assert_eq!(FIELDS.len(), 20);
        assert_eq!(c.lane_bytes(), 5 * 2 * 4224 * 4 * 128 * 2);
        let s = c.scratch_sizes(200_064).unwrap();
        assert_eq!(s[0], 64 * 4);
        assert_eq!(s[1], 64 * 6144 * 4);
        assert_eq!(s[2], 64 * 6144 * 2);
        assert_eq!(s[3], 64 * (64 * 128 + 2 * 4 * 128) * 2);
        assert_eq!(s[7], 64 * 2 * 12288 * 2);
        assert_eq!(s[9], 64 * 200_064 * 2);
        assert_eq!(s[12], 64 * 8 * 34 * 128 * 4);
        assert_eq!(s[13], 782 * 4);
        assert_eq!(s[15], 8 * 16 * 4);
        assert_eq!(s[16], 2048 * 6144 * 2);
        assert_eq!(s[17], s[16]);
        assert_eq!(s[18], 2048 * 5 * 2 * 512 * 2);
        assert_eq!(s[19], 2048 * 6144 * 5 / 32 * 4);
        assert!(c.scratch_sizes(usize::MAX).is_err());
    }

    /// Port-added host walk: `parse_dspark` reads the `dspark` object, accepts
    /// integer-valued floats for floats, and refuses missing, malformed and
    /// unsupported shapes at the same points as `Config.read`.
    #[test]
    fn parse_admits_the_release_and_refuses_bad_or_unsupported_shapes() {
        let c = parse_dspark(VALID.as_bytes()).unwrap().unwrap();
        assert_eq!(c, Config::default());
        assert_eq!(parse_dspark(b"{}").unwrap(), None);
        assert!(matches!(
            parse_dspark(br#"{"dspark": 1}"#),
            Err(Error::BadDSparkConfig)
        ));
        assert!(matches!(parse_dspark(b"[]"), Err(Error::BadDSparkConfig)));
        assert!(matches!(parse_dspark(b"not json"), Err(Error::Json(_))));
        // a version with fewer layers, another window and float integer forms
        let small = replace("\"sliding_window\": 4096", "\"sliding_window\": 100")
            .replace("\"rope_theta\": 10000000", "\"rope_theta\": 1.5e7")
            .replace("\"num_hidden_layers\": 5", "\"num_hidden_layers\": 2");
        let c = parse_dspark(small.as_bytes()).unwrap().unwrap();
        assert_eq!(c.layers, 2);
        assert_eq!(c.ring(), 128);
        assert_eq!(c.theta, 1.5e7);
        assert_eq!(c.taps, [3, 17, 31, 45, 59]);

        let bad = [
            ("\"hidden_size\": 6144", "\"hidden_size\": 0"),
            ("\"hidden_size\": 6144", "\"hidden_size\": 6144.0"),
            ("\"hidden_size\": 6144", "\"hidden_size\": -1"),
            ("\"swiglu_limit\": 7.0", "\"swiglu_limit\": \"7\""),
            (
                "\"dspark_target_layer_ids\": [3, 17, 31, 45, 59]",
                "\"dspark_target_layer_ids\": [3, 17, 31, 45, -1]",
            ),
        ];
        for (from, to) in bad {
            let text = replace(from, to);
            assert!(
                matches!(parse_dspark(text.as_bytes()), Err(Error::BadDSparkConfig)),
                "{from} -> {to}"
            );
        }
        let unsupported: [(&str, &str); 6] = [
            ("\"head_dim\": 128", "\"head_dim\": 64"),
            ("\"num_hidden_layers\": 5", "\"num_hidden_layers\": 9"),
            ("\"dspark_block_size\": 7", "\"dspark_block_size\": 9"),
            ("\"dspark_markov_rank\": 256", "\"dspark_markov_rank\": 128"),
            ("\"num_attention_heads\": 64", "\"num_attention_heads\": 65"),
            (
                "\"dspark_target_layer_ids\": [3, 17, 31, 45, 59]",
                "\"dspark_target_layer_ids\": [3, 17]",
            ),
        ];
        for (from, to) in unsupported {
            let text = replace(from, to);
            assert!(
                matches!(parse_dspark(text.as_bytes()), Err(Error::UnsupportedDSpark)),
                "{from} -> {to}"
            );
        }
        let missing_taps = replace("\"dspark_target_layer_ids\": [3, 17, 31, 45, 59],", "");
        assert!(matches!(
            parse_dspark(missing_taps.as_bytes()),
            Err(Error::BadDSparkConfig)
        ));
        let missing_key = replace("\"rotary_dim\": 64,", "");
        assert!(matches!(
            parse_dspark(missing_key.as_bytes()),
            Err(Error::BadDSparkConfig)
        ));
    }

    struct TempDir(PathBuf);

    impl TempDir {
        fn new() -> TempDir {
            static NEXT: AtomicU64 = AtomicU64::new(0);
            let path = std::env::temp_dir().join(format!(
                "tf-minimax-dspark-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            std::fs::create_dir_all(&path).unwrap();
            TempDir(path)
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    /// Port-added host walk: `Config::read` opens `dir/config.json`, returns
    /// `None` without a `dspark` key, surfaces a missing file as `Io`, and
    /// refuses a document past the 4 MiB read limit.
    #[test]
    fn read_loads_config_json_and_refuses_missing_or_oversized_files() {
        let dir = TempDir::new();
        let path = dir.0.join("config.json");
        std::fs::write(&path, VALID).unwrap();
        assert_eq!(Config::read(&dir.0).unwrap(), Some(Config::default()));
        std::fs::write(&path, "{}").unwrap();
        assert_eq!(Config::read(&dir.0).unwrap(), None);
        std::fs::write(&path, vec![b' '; (1 << 22) + 1]).unwrap();
        assert!(matches!(Config::read(&dir.0), Err(Error::TooLarge)));
        std::fs::remove_file(&path).unwrap();
        assert!(matches!(Config::read(&dir.0), Err(Error::Io(_))));
    }
}
