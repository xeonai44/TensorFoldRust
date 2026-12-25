//! Qwen3.8-27B forward on Intel Xe2 over Level Zero: the runner's fixed
//! shape, offsets and options.
//!
//! Port of `zig/src/xpu/qwen27.zig` (572 lines). The device Runner, kernel
//! loading and forward walks are hardware-only and stay in the XPU runtime
//! layer; the shape constants, option parsing/reset and the two upstream
//! option walks are ported in a safe owned `RuntimeOptions` state.

use crate::limits;
use crate::qwen27_config as shape;
use std::path::Path;

/// Upstream: `qwen27.zig:24  pub const MAX_SLOTS`.
pub const MAX_SLOTS: usize = 16;
/// Upstream: `qwen27.zig:44  pub const D`.
pub const D: u32 = shape::HIDDEN as u32;
/// Upstream: `qwen27.zig:45  pub const FF`.
pub const FF: u32 = shape::INTERMEDIATE as u32;
/// Upstream: `qwen27.zig:46  pub const LAYERS`.
pub const LAYERS: usize = shape::LAYERS;
/// Upstream: `qwen27.zig:47  pub const VOCAB`.
pub const VOCAB: usize = shape::VOCAB;
/// Upstream: `qwen27.zig:48  pub const MASK_WORDS`.
pub const MASK_WORDS: usize = VOCAB.div_ceil(32);
/// Upstream: `qwen27.zig:49  pub var GS`.
pub const DEFAULT_GS: u32 = 64;
/// Upstream: `qwen27.zig:50  pub var TP`.
pub const DEFAULT_TP: u32 = 1;
/// Upstream: `qwen27.zig:51  pub const GDN_IN`.
pub const GDN_IN: u32 = 16640;
/// Upstream: `qwen27.zig:52  pub const ATT_IN`.
pub const ATT_IN: u32 = 14336;
/// Upstream: `qwen27.zig:53  pub var CHUNK`.
pub const DEFAULT_CHUNK: u32 = 1024;
/// Upstream: `qwen27.zig:64  pub var MAX_CTX`.
pub const DEFAULT_MAX_CTX: u32 = 4096;
/// Upstream: `qwen27.zig:65  pub const SPLIT`.
pub const SPLIT: u32 = 32;
/// Upstream: `qwen27.zig:66  pub const EPS`.
pub const EPS: f32 = 1e-6;

pub const ST_Q: usize = 0;
pub const ST_K: usize = ST_Q + 16 * 16 * 128 * 2;
pub const ST_V: usize = ST_K + 16 * 16 * 128 * 2;
pub const ST_G: usize = ST_V + 16 * 48 * 128 * 2;
pub const ST_B: usize = ST_G + 16 * 48 * 4;
pub const ST_P: usize = ST_B + 16 * 48 * 4;
pub const STASH: usize = ST_P + 16 * GDN_IN as usize * 2;
/// Upstream: `qwen27.zig:75  pub const TAP_LAYERS`.
pub const TAP_LAYERS: [usize; 5] = [5, 19, 33, 47, 61];

/// Upstream: `qwen27.zig:77  isAttention = shape.isAttention`.
pub fn is_attention(i: usize) -> bool {
    shape::is_attention(i)
}

/// Upstream: `qwen27.zig:55  pub fn tpShape`.
pub fn tp_shape(tp: u32) -> shape::TpShape {
    shape::tp_shape_for(tp)
}

/// Upstream: `qwen27.zig:58  pub fn maxRows`.
pub fn max_rows() -> u32 {
    DEFAULT_CHUNK + 128
}

/// Upstream: `qwen27.zig:58  pub fn maxRows` for an option chunk.
pub fn max_rows_with(chunk: u32) -> u32 {
    chunk + 128
}

/// Upstream: `qwen27.zig:61  pub fn chunkEnd`.
pub fn chunk_end(at: usize, len: usize) -> usize {
    if len - at < DEFAULT_CHUNK as usize + 128 {
        len
    } else {
        at + DEFAULT_CHUNK as usize
    }
}

/// Upstream: `forward.zig:173  pub inline fn gStride`.
pub fn g_stride(g: usize) -> usize {
    ((g + 7) & !7).max(32)
}

/// Upstream: `qwen27.zig:141  pub fn now`.
pub fn now() -> f64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

/// The runner's process-wide options (upstream's mutable globals).
///
/// Upstream: `qwen27.zig:79  pub var` option block.
#[derive(Clone, Debug, PartialEq)]
pub struct Options {
    pub dump_dir: Option<String>,
    pub dump_h: Option<i32>,
    pub a8_group: u32,
    pub kv8: i32,
    pub kv_i8: bool,
    pub attn_pref: u32,
    pub rot_on: i32,
    pub prefill_int4: bool,
    pub int4_sites: u32,
    pub prefill_int8: bool,
    pub a8_sites: u32,
    pub a8_rot: i32,
    pub a8_levels: i32,
    pub a8_sites4: u32,
    pub chunk: u32,
    pub tp: u32,
    pub max_ctx: u32,
}

impl Default for Options {
    fn default() -> Options {
        Options {
            dump_dir: None,
            dump_h: None,
            a8_group: 0,
            kv8: 0,
            kv_i8: false,
            attn_pref: 0,
            rot_on: 0,
            prefill_int4: false,
            int4_sites: 8,
            prefill_int8: false,
            a8_sites: 15,
            a8_rot: 0,
            a8_levels: 127,
            a8_sites4: 15,
            chunk: DEFAULT_CHUNK,
            tp: DEFAULT_TP,
            max_ctx: DEFAULT_MAX_CTX,
        }
    }
}

/// The runner's open errors.
///
/// Upstream: `qwen27.zig:295  pub fn initTp`'s error set (config and limits
/// included).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    RunnerOpen,
    BadQwenConfig,
    UnsupportedQwenShape,
    UnsupportedLayerPattern,
    BadLayerTypes,
    UnsupportedLayerTypes,
    BadFullAttentionInterval,
    LayerTypesContradictFullAttentionInterval,
    InvalidTpDegree,
    AttnPrefNotAMultipleOf32From64To4096,
    Int4NeedsRotatedWeightsAndInt8,
    BadChunk,
    BadContext,
    NoDevice,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for Error {}

impl From<shape::Error> for Error {
    fn from(e: shape::Error) -> Self {
        match e {
            shape::Error::BadQwenConfig => Error::BadQwenConfig,
            shape::Error::UnsupportedQwenShape => Error::UnsupportedQwenShape,
            shape::Error::UnsupportedLayerPattern => Error::UnsupportedLayerPattern,
            shape::Error::ReadFailed => Error::BadQwenConfig,
            shape::Error::BadLayerTypes => Error::BadLayerTypes,
            shape::Error::UnsupportedLayerTypes => Error::UnsupportedLayerTypes,
            shape::Error::BadFullAttentionInterval => Error::BadFullAttentionInterval,
            shape::Error::LayerTypesContradictFullAttentionInterval => {
                Error::LayerTypesContradictFullAttentionInterval
            }
        }
    }
}

/// Applies the XPU_* environment variables to `o` as upstream's `initTp`
/// does, from a supplied lookup (the process environment in production).
///
/// Upstream: `qwen27.zig:311-338`.
pub fn apply_env(o: &mut Options, get: &dyn Fn(&str) -> Option<String>) -> Result<(), Error> {
    if let Some(v) = get("XPU_DUMP") {
        o.dump_dir = Some(v);
    }
    if get("XPU_PREFILL_INT8").is_some() {
        o.prefill_int8 = true;
    }
    if get("XPU_KV_INT8").is_some() {
        o.kv_i8 = true;
    }
    if let Some(v) = get("XPU_ATTN_PREF") {
        o.attn_pref = v.trim().parse::<u32>().map_err(|_| Error::BadQwenConfig)?;
    }
    if o.attn_pref != 0
        && (o.attn_pref % 32 != 0 || o.attn_pref < 64 || o.attn_pref > 4096)
    {
        return Err(Error::AttnPrefNotAMultipleOf32From64To4096);
    }
    if get("XPU_PREFILL_INT4").is_some() {
        o.prefill_int4 = true;
    }
    if let Some(v) = get("XPU_PREFILL_INT4_SITES") {
        o.int4_sites = v.trim().parse::<u32>().map_err(|_| Error::BadQwenConfig)?;
    }
    if let Some(v) = get("XPU_KV8") {
        o.kv8 = v.trim().parse::<i32>().map_err(|_| Error::BadQwenConfig)?;
    }
    if get("XPU_A8_ROT").is_some() {
        o.a8_rot = 1;
    }
    if let Some(v) = get("XPU_A8_SITES4") {
        o.a8_sites4 = v.trim().parse::<u32>().map_err(|_| Error::BadQwenConfig)?;
    }
    let bits = match get("XPU_A8_BITS") {
        Some(v) => v.trim().parse::<u32>().map_err(|_| Error::BadQwenConfig)?,
        None => {
            if o.a8_levels == 7 {
                4
            } else {
                8
            }
        }
    };
    o.a8_levels = if bits == 4 { 7 } else { 127 };
    if let Some(v) = get("XPU_A8_SITES") {
        o.a8_sites = v.trim().parse::<u32>().map_err(|_| Error::BadQwenConfig)?;
    }
    if let Some(v) = get("XPU_A8") {
        let t = v.trim();
        o.a8_group = if t == "token" {
            u32::MAX
        } else {
            t.parse::<u32>().map_err(|_| Error::BadQwenConfig)?
        };
    }
    if let Some(v) = get("XPU_CHUNK") {
        o.chunk = limits::chunk(v.trim()).map_err(|_| Error::BadChunk)?;
    }
    Ok(())
}

/// The process's options and whether a runner is open.
///
/// Upstream: `qwen27.zig:108  var defaults`, `var live`, and the option
/// globals.
#[derive(Default)]
pub struct RuntimeOptions {
    pub current: Options,
    defaults: Option<Options>,
    live: bool,
}

impl RuntimeOptions {
    pub fn new() -> RuntimeOptions {
        RuntimeOptions {
            current: Options::default(),
            defaults: None,
            live: false,
        }
    }

    /// Returns the current options.
    pub fn options(&self) -> &Options {
        &self.current
    }

    /// Restores a saved options snapshot.
    pub fn restore(&mut self, o: Options) {
        self.current = o;
    }

    /// Loads `dir` onto `tp_arg` (1, 2 or 4; 0 reads `XPU_TP` else 1).
    ///
    /// Upstream: `qwen27.zig:294  pub fn initTp`. The device load stops after
    /// admission; hardware opening returns [`Error::NoDevice`] in this host
    /// port.
    pub fn open_with_env(
        &mut self,
        dir: &Path,
        context: u32,
        tp_arg: u32,
        env: &dyn Fn(&str) -> Option<String>,
    ) -> Result<(), Error> {
        if self.live {
            return Err(Error::RunnerOpen);
        }
        match self.defaults.clone() {
            Some(o) => self.restore(o),
            None => self.defaults = Some(self.current.clone()),
        }
        self.live = true;
        let result = (|| -> Result<(), Error> {
            let tp_deg: u32 = if tp_arg != 0 {
                tp_arg
            } else {
                match env("XPU_TP") {
                    Some(v) => v.trim().parse::<u32>().map_err(|_| Error::BadQwenConfig)?,
                    None => 1,
                }
            };
            if tp_deg != 1 && tp_deg != 2 && tp_deg != 4 {
                return Err(Error::InvalidTpDegree);
            }
            self.current.tp = tp_deg;
            apply_env(&mut self.current, env)?;
            self.current.max_ctx = limits::context(i64::from(context))
                .map_err(|_| Error::BadContext)?;
            shape::admit(dir)?;
            // The hadamard marker and the prefill_int4 gate, as initTp reads
            // them after config admission.
            self.current.rot_on = i32::from(dir.join("hadamard128").exists());
            if self.current.prefill_int4
                && (self.current.rot_on == 0 || !self.current.prefill_int8)
            {
                return Err(Error::Int4NeedsRotatedWeightsAndInt8);
            }
            // Upstream continues into Level Zero device opening and kernel
            // loading, which this host-only port does not provide.
            Err(Error::NoDevice)
        })();
        if result.is_err() {
            self.live = false;
        }
        result
    }

    /// Upstream: `qwen27.zig:304  pub fn init`'s `live` guard.
    pub fn close(&mut self) {
        self.live = false;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use std::sync::atomic::{AtomicU64, Ordering};

    fn temp_dir(tag: &str) -> std::path::PathBuf {
        static N: AtomicU64 = AtomicU64::new(0);
        let n = N.fetch_add(1, Ordering::Relaxed);
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let p = std::env::temp_dir().join(format!(
            "tf-xpu-runner-{tag}-{}-{n}-{nanos}",
            std::process::id()
        ));
        std::fs::create_dir_all(&p).expect("temp dir");
        p
    }

    /// Mirrors qwen27.zig:519: every open starts from the process's options,
    /// and a second runner is refused while one is open.
    #[test]
    fn every_open_starts_from_the_processs_options_and_a_second_runner_is_refused_while_one_is_open()
    {
        let mut state = RuntimeOptions::new();
        let before = state.current.clone();
        let defaults = before.clone();
        state.defaults = Some(defaults.clone());
        state.current.prefill_int8 = true;
        state.current.chunk = 64;
        state.current.kv_i8 = true;
        state.current.tp = 4;
        state.restore(defaults);
        assert!(!state.current.prefill_int8 && !state.current.kv_i8);
        assert_eq!(state.current.chunk, before.chunk);
        assert_eq!(state.current.tp, before.tp);
        state.live = true;
        let env = |_: &str| None;
        assert_eq!(
            state.open_with_env(Path::new("/nonexistent"), 4096, 0, &env),
            Err(Error::RunnerOpen)
        );
        state.close();
        state.defaults = None;
    }

    /// Mirrors qwen27.zig:539: xpu options: an open with XPU_ATTN_PREF unset
    /// after one with it set starts with prefix attention off.
    #[test]
    fn xpu_options_an_open_with_xpu_attn_pref_unset_after_one_with_it_set_starts_with_prefix_attention_off()
    {
        let dir = temp_dir("config");
        std::fs::write(dir.join("config.json"), b"[]").expect("write config");
        let mut state = RuntimeOptions::new();
        let mut env_set = HashMap::new();
        env_set.insert("XPU_ATTN_PREF".to_string(), "128".to_string());
        let get_set = |k: &str| env_set.get(k).cloned();
        assert_eq!(
            state.open_with_env(&dir, 4096, 0, &get_set),
            Err(Error::BadQwenConfig)
        );
        assert_eq!(state.current.attn_pref, 128);
        let get_unset = |_: &str| None;
        assert_eq!(
            state.open_with_env(&dir, 4096, 0, &get_unset),
            Err(Error::BadQwenConfig)
        );
        assert_eq!(state.current.attn_pref, 0);
        state.defaults = None;
        std::fs::remove_dir_all(&dir).expect("cleanup");
    }

    /// Port-added: shape offsets, stride rounding and chunk ends follow
    /// upstream's constants.
    #[test]
    fn shape_offsets_stride_rounding_and_chunk_ends_follow_the_constants() {
        assert_eq!(D, 5120);
        assert_eq!(FF, 17408);
        assert_eq!(LAYERS, 64);
        assert_eq!(VOCAB, 248320);
        assert_eq!(MASK_WORDS, 7760);
        assert_eq!(ST_Q, 0);
        assert_eq!(ST_K, 65536);
        assert_eq!(ST_V, 131072);
        assert_eq!(ST_G, ST_V + 16 * 48 * 128 * 2);
        assert_eq!(STASH, ST_P + 16 * 16640 * 2);
        assert_eq!(TAP_LAYERS, [5, 19, 33, 47, 61]);
        assert_eq!(max_rows(), 1152);
        assert_eq!(chunk_end(0, 100), 100);
        assert_eq!(chunk_end(0, 2000), 1024);
        assert_eq!(chunk_end(1024, 2000), 2000);
        assert_eq!(g_stride(4), 32);
        assert_eq!(g_stride(80), 80);
        assert_eq!(tp_shape(1).ff, 17408);
        assert!(is_attention(3));
        assert!(!is_attention(2));
        assert_eq!(EPS, 1e-6);
        assert_eq!(SPLIT, 32);
    }
}
