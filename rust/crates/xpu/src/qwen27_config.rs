//! The XPU runner's fixed Qwen3.8-27B shape and layer pattern, checked at
//! load against config.json when there is one.
//!
//! Port of `zig/src/xpu/qwen27_config.zig` (199 lines), including all five
//! upstream tests.

use std::io::Read;
use std::path::Path;
use tensorfold_core::qwen35_layers;

/// Upstream: `qwen27_config.zig:6  pub const hidden`.
pub const HIDDEN: usize = 5120;
/// Upstream: `qwen27_config.zig:7  pub const intermediate`.
pub const INTERMEDIATE: usize = 17408;
/// Upstream: `qwen27_config.zig:8  pub const layers`.
pub const LAYERS: usize = 64;
/// Upstream: `qwen27_config.zig:9  pub const vocab`.
pub const VOCAB: usize = 248320;

/// Why the runner's config check refused.
///
/// Upstream: `qwen27_config.zig`'s error set plus the shared layer reader's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadQwenConfig,
    UnsupportedQwenShape,
    UnsupportedLayerPattern,
    ReadFailed,
    BadLayerTypes,
    UnsupportedLayerTypes,
    BadFullAttentionInterval,
    LayerTypesContradictFullAttentionInterval,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for Error {}

impl From<qwen35_layers::Error> for Error {
    fn from(e: qwen35_layers::Error) -> Self {
        match e {
            qwen35_layers::Error::BadLayerTypes => Error::BadLayerTypes,
            qwen35_layers::Error::UnsupportedLayerTypes => Error::UnsupportedLayerTypes,
            qwen35_layers::Error::BadFullAttentionInterval => Error::BadFullAttentionInterval,
            qwen35_layers::Error::LayerTypesContradictFullAttentionInterval => {
                Error::LayerTypesContradictFullAttentionInterval
            }
        }
    }
}

/// The widths and depth a TP degree's kernels and buffers are built for.
///
/// Upstream: `qwen27_config.zig:11  pub const TpShape`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TpShape {
    pub ff: u32,
    pub gk: u32,
    pub gv: u32,
    pub nqk: u32,
    pub vd: u32,
    pub nconv: u32,
    pub ga: u32,
    pub gb: u32,
    pub gdn_in: u32,
    pub aq: u32,
    pub akv: u32,
    pub od: u32,
    pub att_in: u32,
    pub st_q: usize,
    pub st_k: usize,
    pub st_v: usize,
    pub st_g: usize,
    pub st_b: usize,
    pub st_p: usize,
    pub stash: usize,
}

/// Upstream: `qwen27_config.zig:34  pub fn tpShapeFor`.
pub fn tp_shape_for(tp: u32) -> TpShape {
    let ff = INTERMEDIATE as u32 / tp;
    let gk = 16 / tp;
    let gv = 48 / tp;
    let nqk = gk * 128;
    let vd = gv * 128;
    let nconv = 2 * nqk + vd;
    let ga = nconv + vd;
    let gb = ga + gv;
    let gdn_in = (gb + gv).div_ceil(256) * 256;
    let aq = 24 / tp;
    let akv = 4 / tp;
    let od = aq * 256;
    let att_in = aq * 512 + 2 * akv * 256;
    let st_q: usize = 0;
    let st_k: usize = st_q + 16 * nqk as usize * 2;
    let st_v: usize = st_k + 16 * nqk as usize * 2;
    let st_g: usize = st_v + 16 * vd as usize * 2;
    let st_b: usize = st_g + 16 * gv as usize * 4;
    let st_p: usize = st_b + 16 * gv as usize * 4;
    let stash: usize = st_p + 16 * gdn_in as usize * 2;
    TpShape {
        ff,
        gk,
        gv,
        nqk,
        vd,
        nconv,
        ga,
        gb,
        gdn_in,
        aq,
        akv,
        od,
        att_in,
        st_q,
        st_k,
        st_v,
        st_g,
        st_b,
        st_p,
        stash,
    }
}

/// Whether layer `i` is full attention in the runner's one schedule: every
/// fourth.
///
/// Upstream: `qwen27_config.zig:80  pub fn isAttention`.
pub fn is_attention(i: usize) -> bool {
    qwen35_layers::every(4, i)
}

/// config.json's text tower (`text_config`, else the root): the runner's
/// shape, and its pattern by the shared rule.
///
/// Upstream: `qwen27_config.zig:85  pub fn check`.
pub fn check(json: &[u8]) -> Result<(), Error> {
    let doc: serde_json::Value = serde_json::from_slice(json).map_err(|_| Error::BadQwenConfig)?;
    let root = doc.as_object().ok_or(Error::BadQwenConfig)?;
    let tower = match root.get("text_config") {
        Some(v) if v.is_object() => v.as_object().expect("object"),
        _ => root,
    };
    let n = tower
        .get("num_hidden_layers")
        .and_then(|v| v.as_i64())
        .ok_or(Error::BadQwenConfig)?;
    if !(1..=128).contains(&n) {
        return Err(Error::BadQwenConfig);
    }
    let mut full = [false; 128];
    qwen35_layers::read(&mut full[..n as usize], tower)?;
    for (key, want) in [
        ("hidden_size", HIDDEN),
        ("intermediate_size", INTERMEDIATE),
        ("num_hidden_layers", LAYERS),
        ("vocab_size", VOCAB),
    ] {
        let v = tower.get(key).ok_or(Error::BadQwenConfig)?;
        if v.as_i64() != Some(want as i64) {
            return Err(Error::UnsupportedQwenShape);
        }
    }
    for (i, &f) in full[..LAYERS].iter().enumerate() {
        if f != is_attention(i) {
            return Err(Error::UnsupportedLayerPattern);
        }
    }
    Ok(())
}

/// `check` of `dir`/config.json, read whole (at most 16 MiB); a folder
/// without one keeps the fixed schedule unchecked.
///
/// Upstream: `qwen27_config.zig:103  pub fn admit`.
pub fn admit(dir: &Path) -> Result<(), Error> {
    let path = dir.join("config.json");
    let mut file = match std::fs::File::open(&path) {
        Ok(f) => f,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(_) => return Err(Error::ReadFailed),
    };
    let mut bytes = Vec::new();
    let mut chunk = [0u8; 1 << 16];
    loop {
        let got = file.read(&mut chunk).map_err(|_| Error::ReadFailed)?;
        if got == 0 {
            break;
        }
        if bytes.len() + got > 16 << 20 {
            return Err(Error::BadQwenConfig);
        }
        bytes.extend_from_slice(&chunk[..got]);
    }
    check(&bytes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    /// A 27B config.json with `layer_keys` (JSON members, or empty) in its
    /// text tower.
    fn config(layer_keys: &str) -> String {
        format!(
            "{{\"model_type\":\"qwen3_5\",\"text_config\":{{\"hidden_size\":5120,\"intermediate_size\":17408,\
\"num_hidden_layers\":64,\"vocab_size\":248320{layer_keys}}}}}"
        )
    }

    fn types(every: usize) -> String {
        let mut out = String::from(",\"layer_types\":[");
        for i in 0..LAYERS {
            if i > 0 {
                out.push(',');
            }
            out.push_str(if (i + 1) % every == 0 {
                "\"full_attention\""
            } else {
                "\"linear_attention\""
            });
        }
        out.push(']');
        out
    }

    fn temp_dir(tag: &str) -> std::path::PathBuf {
        static N: AtomicU64 = AtomicU64::new(0);
        let n = N.fetch_add(1, Ordering::Relaxed);
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let p = std::env::temp_dir().join(format!(
            "tf-xpu-qwen27-{tag}-{}-{n}-{nanos}",
            std::process::id()
        ));
        std::fs::create_dir_all(&p).expect("temp dir");
        p
    }

    /// Mirrors qwen27_config.zig:136: the 27B's config: the every-fourth
    /// pattern, from layer_types or the interval, is admitted.
    #[test]
    fn the_27bs_config_the_every_fourth_pattern_from_layer_types_or_the_interval_is_admitted() {
        let t4 = types(4);
        for json in [
            config(""),
            config(&t4),
            config(&format!("{t4},\"full_attention_interval\":4")),
            config(",\"layer_types\":null"),
            config(&format!(
                "{t4},\"full_attention_interval\":null"
            )),
        ] {
            assert_eq!(check(json.as_bytes()), Ok(()), "{json}");
        }
        assert_eq!(
            check(
                b"{\"hidden_size\":5120,\"intermediate_size\":17408,\"num_hidden_layers\":64,\"vocab_size\":248320}"
            ),
            Ok(())
        );
    }

    /// Mirrors qwen27_config.zig:141: another shape or schedule is refused, and
    /// a contradiction by the shared reader's name.
    #[test]
    fn another_shape_or_schedule_is_refused_and_a_contradiction_by_the_shared_readers_name() {
        assert_eq!(
            check(config(&types(2)).as_bytes()),
            Err(Error::UnsupportedLayerPattern)
        );
        assert_eq!(
            check(config(",\"full_attention_interval\":8").as_bytes()),
            Err(Error::UnsupportedLayerPattern)
        );
        assert_eq!(
            check(
                config(&format!("{},\"full_attention_interval\":2", types(4))).as_bytes()
            ),
            Err(Error::LayerTypesContradictFullAttentionInterval)
        );
        assert_eq!(
            check(config(",\"full_attention_interval\":0").as_bytes()),
            Err(Error::BadFullAttentionInterval)
        );
        let nine = "{\"text_config\":{\"hidden_size\":4096,\"intermediate_size\":12288,\"num_hidden_layers\":32,\"vocab_size\":248320}}";
        assert_eq!(
            check(nine.as_bytes()),
            Err(Error::UnsupportedQwenShape)
        );
        assert_eq!(
            check(b"{\"text_config\":{\"hidden_size\":5120}}"),
            Err(Error::BadQwenConfig)
        );
        assert_eq!(check(b"[]"), Err(Error::BadQwenConfig));
    }

    /// Mirrors qwen27_config.zig:157: admit: a folder without config.json,
    /// Hadamard-rotated or not, keeps the fixed every-fourth schedule
    /// unchecked.
    #[test]
    fn admit_a_folder_without_config_json_hadamard_rotated_or_not_keeps_the_fixed_every_fourth_schedule_unchecked()
    {
        let dir = temp_dir("empty");
        assert_eq!(admit(&dir), Ok(()));
        std::fs::write(dir.join("hadamard128"), b"").expect("write marker");
        assert_eq!(admit(&dir), Ok(()));
        for i in 0..LAYERS {
            assert_eq!((i + 1) % 4 == 0, is_attention(i));
        }
        std::fs::remove_dir_all(&dir).expect("cleanup");
    }

    /// Mirrors qwen27_config.zig:169: admit: a config.json of the runner's
    /// shape and schedule is admitted.
    #[test]
    fn admit_a_config_json_of_the_runners_shape_and_schedule_is_admitted() {
        let dir = temp_dir("good");
        let t4 = types(4);
        for json in [
            config(""),
            config(&t4),
            config(&format!("{t4},\"full_attention_interval\":4")),
        ] {
            std::fs::write(dir.join("config.json"), json.as_bytes()).expect("write config");
            assert_eq!(admit(&dir), Ok(()));
        }
        std::fs::write(dir.join("hadamard128"), b"").expect("write marker");
        assert_eq!(admit(&dir), Ok(()));
        std::fs::remove_dir_all(&dir).expect("cleanup");
    }

    /// Mirrors qwen27_config.zig:183: admit: a config.json of another shape or
    /// schedule is refused.
    #[test]
    fn admit_a_config_json_of_another_shape_or_schedule_is_refused() {
        let dir = temp_dir("bad");
        let t4 = types(4);
        let nine = "{\"text_config\":{\"hidden_size\":4096,\"intermediate_size\":12288,\"num_hidden_layers\":32,\"vocab_size\":248320}}";
        for (json, want) in [
            (config(&types(2)), Error::UnsupportedLayerPattern),
            (
                config(",\"full_attention_interval\":8"),
                Error::UnsupportedLayerPattern,
            ),
            (
                config(&format!("{t4},\"full_attention_interval\":4.5")),
                Error::BadFullAttentionInterval,
            ),
            (nine.to_string(), Error::UnsupportedQwenShape),
        ] {
            std::fs::write(dir.join("config.json"), json.as_bytes()).expect("write config");
            assert_eq!(admit(&dir), Err(want), "{json}");
        }
        std::fs::remove_dir_all(&dir).expect("cleanup");
    }

    /// Port-added: TP shapes derive the per-rank widths and stash offsets
    /// upstream's loader and kernels index.
    #[test]
    fn tp_shapes_derive_the_per_rank_widths_and_stash_offsets() {
        let one = tp_shape_for(1);
        assert_eq!(one.ff, 17408);
        assert_eq!(one.gk, 16);
        assert_eq!(one.gv, 48);
        assert_eq!(one.nqk, 2048);
        assert_eq!(one.vd, 6144);
        assert_eq!(one.nconv, 10240);
        assert_eq!(one.ga, 16384);
        assert_eq!(one.gb, 16432);
        assert_eq!(one.gdn_in, 16640);
        assert_eq!(one.aq, 24);
        assert_eq!(one.akv, 4);
        assert_eq!(one.od, 6144);
        assert_eq!(one.att_in, 14336);
        assert_eq!(one.st_k, 16 * 2048 * 2);
        assert_eq!(one.st_v, one.st_k * 2);
        assert_eq!(one.st_g, one.st_v + 16 * 6144 * 2);
        assert_eq!(one.stash, one.st_p + 16 * 16640 * 2);
        let two = tp_shape_for(2);
        assert_eq!(two.ff, 8704);
        assert_eq!(two.gk, 8);
        assert_eq!(two.gv, 24);
        assert_eq!(two.aq, 12);
        assert_eq!(two.akv, 2);
        let four = tp_shape_for(4);
        assert_eq!(four.ff, 4352);
        assert_eq!(four.gk, 4);
        assert_eq!(four.gv, 12);
        assert_eq!(four.aq, 6);
        assert_eq!(four.akv, 1);
    }
}
