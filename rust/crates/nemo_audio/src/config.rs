//! Nemotron 3.5 Transcribe's audio side from config.json, and the geometry a
//! clip's samples take through it.
//!
//! Port of `zig/src/families/nemo_audio/config.zig` (231 lines). serde_json
//! stands in for `std.json`; the Zig explicit arena is Rust's own allocation.

use serde_json::{Map, Value};

/// One transformer stack: the ASR branch or the speaker branch's encoder.
///
/// Upstream: `config.zig:7  pub const Stack`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Stack {
    pub width: usize,
    pub heads: usize,
    pub layers: usize,
    pub ffn: usize,
    /// leading dims of each head that turn with RoPE (rotary_fraction of the
    /// head, all of it when unset)
    pub rot: usize,
    pub qk_norm: bool,
    pub base: f32,
}

impl Stack {
    /// Upstream: `config.zig:16  pub fn dim`.
    pub fn dim(self) -> usize {
        self.width / self.heads
    }
}

/// Upstream: `config.zig:21  pub const Config`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Config {
    pub asr: Stack,
    pub spk: Stack,
    /// the speaker branch's slots (`num_spks`)
    pub speakers: usize,
    /// the speaker head's hidden width (`tf_d_model`)
    pub head_width: usize,
    /// the language model's width (`perception.output_dim`)
    pub output: usize,
    /// a slot is active past it (`speaker_activity_threshold`)
    pub threshold: f32,
    /// `spk_kernel_scale`
    pub kernel_scale: f32,
    /// the speaker cache's scores: frames new to it (`scores_boost_latest`)
    pub boost_latest: f32,
    /// a slot's probability counts at least this much in its own frame
    /// scores (`pred_score_threshold`)
    pub score_clamp: f32,
    /// a slot with floor(this x its share of the cache) positive scores keeps
    /// only those (`min_pos_scores_rate`)
    pub min_pos_rate: f32,
    pub strong_rate: f32,
    pub weak_rate: f32,
    /// silence rows a slot keeps in the speaker cache
    /// (`spkcache_sil_frames_per_spk`)
    pub sil_per_speaker: usize,
}

impl Config {
    /// Upstream: `config.zig:36  pub const rate`.
    pub const RATE: usize = 16_000;
    /// window_stride 0.01 s (`config.zig:37  pub const hop`)
    pub const HOP: usize = 160;
    /// window_size 0.025 s (`config.zig:38  pub const window`)
    pub const WINDOW: usize = 400;
    /// Upstream: `config.zig:39  pub const fft`.
    pub const FFT: usize = 512;
    /// Upstream: `config.zig:40  pub const bins`.
    pub const BINS: usize = Self::FFT / 2 + 1;
    /// Upstream: `config.zig:41  pub const features`.
    pub const FEATURES: usize = 128;
    /// frames to a row (`feature stacking`) (`config.zig:42  pub const stack`)
    pub const STACK: usize = 8;
    /// What the dumps show beyond config.json: pre-emphasis, the log's guard,
    /// the per-feature normalisation's epsilon (`config.zig:44  pub const preemph`
    /// through `:46  pub const norm_eps`).
    pub const PREEMPH: f32 = 0.97;
    pub const LOG_GUARD: f32 = 1.0 / 16_777_216.0;
    pub const NORM_EPS: f32 = 1e-5;
    /// every LayerNorm (`config.zig:47  pub const eps`)
    pub const EPS: f32 = 1e-5;
    /// The windows the encoder takes a long clip in (dumps): 4000-frame cores
    /// with 400 frames of context each side (`config.zig:49  pub const core`,
    /// `:50  pub const context`).
    pub const CORE: usize = 4000;
    pub const CONTEXT: usize = 400;
    /// The speaker branch's streaming state between windows (dumps): its cache
    /// and queue rows (`config.zig:52  pub const cache_rows`,
    /// `:53  pub const fifo_rows`).
    pub const CACHE_ROWS: usize = 188;
    pub const FIFO_ROWS: usize = 40;
    /// A slot's frames under this probability never score in the speaker cache
    /// (arXiv 2507.18446, step 3) (`config.zig:55  pub const speech`).
    pub const SPEECH: f32 = 0.5;
    /// The audio a request may hold: the model card's one hour
    /// (`config.zig:57  pub const max_seconds`).
    pub const MAX_SECONDS: usize = 3600;

    /// The audio side, or [`Error::NoAudioEncoder`] for a config without one;
    /// [`Error::UnsupportedAudio`] names a setting off it.
    ///
    /// Upstream: `config.zig:60  pub fn parse`.
    ///
    /// # Errors
    /// The JSON, a malformed config, a checkpoint without an audio encoder,
    /// or a setting the encoder does not serve.
    pub fn parse(text: &[u8]) -> Result<Config, Error> {
        let doc: Value = serde_json::from_slice(text)?;
        let root = object(Some(&doc)).ok_or(Error::BadConfig)?;
        let per = object(root.get("perception")).ok_or(Error::NoAudioEncoder)?;
        let pe = object(root.get("pe_encoder_config")).ok_or(Error::NoAudioEncoder)?;
        preprocessor(object(per.get("preprocessor")).ok_or(Error::BadConfig)?)?;
        let diar = object(pe.get("diarization_model_cfg")).ok_or(Error::BadConfig)?;
        let mods = object(diar.get("sortformer_modules")).ok_or(Error::BadConfig)?;
        preprocessor(object(diar.get("preprocessor")).ok_or(Error::BadConfig)?)?;
        if !eql(pe.get("asr_normalize_type"), "per_feature")
            || !eql(pe.get("diar_normalize_type"), "NA")
        {
            return Err(Error::UnsupportedAudio);
        }
        if !eql(pe.get("speaker_feature_mode"), "thresholded") {
            return Err(Error::UnsupportedAudio);
        }
        let c = Config {
            asr: read_stack(object(pe.get("asr_encoder_cfg")).ok_or(Error::BadConfig)?)?,
            spk: read_stack(object(diar.get("encoder")).ok_or(Error::BadConfig)?)?,
            speakers: size(mods.get("num_spks"))?,
            head_width: size(mods.get("tf_d_model"))?,
            output: size(per.get("output_dim"))?,
            threshold: float(pe.get("speaker_activity_threshold"))? as f32,
            kernel_scale: float(pe.get("spk_kernel_scale"))? as f32,
            boost_latest: float(mods.get("scores_boost_latest"))? as f32,
            score_clamp: float(mods.get("pred_score_threshold"))? as f32,
            min_pos_rate: float(mods.get("min_pos_scores_rate"))? as f32,
            strong_rate: float(mods.get("strong_boost_rate"))? as f32,
            weak_rate: float(mods.get("weak_boost_rate"))? as f32,
            sil_per_speaker: size(mods.get("spkcache_sil_frames_per_spk"))?,
        };
        if c.min_pos_rate.is_nan() || c.min_pos_rate < 0.0 {
            return Err(Error::BadConfig);
        }
        if c.speakers != 8
            || c.head_width == 0
            || c.output == 0
            || c.speakers
                .saturating_mul(c.sil_per_speaker.saturating_add(1))
                > Self::CACHE_ROWS
        {
            return Err(Error::UnsupportedAudio);
        }
        Ok(c)
    }

    /// Mel frames the preprocessor gives n samples, the zero frame past the
    /// end included.
    ///
    /// Upstream: `config.zig:94  pub fn frames`.
    pub fn frames(n: usize) -> usize {
        n / Self::HOP + 1
    }

    /// The rows a clip of n samples gives the language model: its valid
    /// frames, eight to a row.
    ///
    /// Upstream: `config.zig:99  pub fn rows`.
    pub fn rows(n: usize) -> usize {
        (n / Self::HOP).div_ceil(Self::STACK)
    }

    /// The most rows a request's audio takes (one hour).
    ///
    /// Upstream: `config.zig:104  pub fn limit`.
    pub fn limit() -> u32 {
        Self::rows(Self::MAX_SECONDS * Self::RATE) as u32
    }
}

// The module-level spellings keep upstream's `Config.rate` call sites short.
pub const RATE: usize = Config::RATE;
pub const HOP: usize = Config::HOP;
pub const WINDOW: usize = Config::WINDOW;
pub const FFT: usize = Config::FFT;
pub const BINS: usize = Config::BINS;
pub const FEATURES: usize = Config::FEATURES;
pub const STACK: usize = Config::STACK;
pub const PREEMPH: f32 = Config::PREEMPH;
pub const LOG_GUARD: f32 = Config::LOG_GUARD;
pub const NORM_EPS: f32 = Config::NORM_EPS;
pub const EPS: f32 = Config::EPS;
pub const CORE: usize = Config::CORE;
pub const CONTEXT: usize = Config::CONTEXT;
pub const CACHE_ROWS: usize = Config::CACHE_ROWS;
pub const FIFO_ROWS: usize = Config::FIFO_ROWS;
pub const SPEECH: f32 = Config::SPEECH;
pub const MAX_SECONDS: usize = Config::MAX_SECONDS;

/// The config's refusals (upstream's error set plus the JSON parse).
///
/// Upstream: the error set of `config.zig:60  pub fn parse`.
#[derive(Debug)]
pub enum Error {
    BadConfig,
    NoAudioEncoder,
    UnsupportedAudio,
    Json(serde_json::Error),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::BadConfig => f.write_str("BadConfig"),
            Error::NoAudioEncoder => f.write_str("NoAudioEncoder"),
            Error::UnsupportedAudio => f.write_str("UnsupportedAudio"),
            Error::Json(e) => e.fmt(f),
        }
    }
}

impl std::error::Error for Error {}

impl From<serde_json::Error> for Error {
    fn from(e: serde_json::Error) -> Self {
        Error::Json(e)
    }
}

/// Mel frames the preprocessor gives n samples.
///
/// Upstream: `config.zig:94  pub fn frames`.
pub fn frames(n: usize) -> usize {
    Config::frames(n)
}

/// Rows the language model receives for n samples.
///
/// Upstream: `config.zig:99  pub fn rows`.
pub fn rows(n: usize) -> usize {
    Config::rows(n)
}

/// The most rows a request's audio takes.
///
/// Upstream: `config.zig:104  pub fn limit`.
pub fn limit() -> u32 {
    Config::limit()
}

/// Window i of a clip of `f` frames (`valid` of them valid): the frames it
/// reads and the rows of its output kept.
///
/// Upstream: `config.zig:110  pub const Window`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Window {
    pub start: usize,
    pub end: usize,
    pub rows: usize,
    pub lo: usize,
    pub hi: usize,
}

/// One window a 4000-frame core of the `valid` frames (4200 valid frames take
/// two, as the frames_4200 dump shows).
///
/// Upstream: `config.zig:113  pub fn windowCount`.
pub fn window_count(valid: usize) -> usize {
    valid.div_ceil(Config::CORE).max(1)
}

/// Window `i` of a clip of `f` frames with `valid` valid frames.
///
/// Upstream: `config.zig:117  pub fn window`.
pub fn window(f: usize, valid: usize, i: usize) -> Window {
    let core0 = i * Config::CORE;
    let start = core0.saturating_sub(Config::CONTEXT);
    let end = f.min(core0 + Config::CORE + Config::CONTEXT);
    let total = valid.div_ceil(Config::STACK);
    let lo = (core0 - start) / Config::STACK;
    let kept = f
        .min(core0 + Config::CORE)
        .saturating_sub(core0)
        .div_ceil(Config::STACK)
        .min(total - core0 / Config::STACK);
    // rows of nothing but frames past the valid end are left out, which a key
    // mask would do
    let rows = end.min(valid).saturating_sub(start).div_ceil(Config::STACK);
    Window {
        start,
        end,
        rows,
        lo,
        hi: lo + kept,
    }
}

/// Upstream: `config.zig:129  fn preprocessor`.
fn preprocessor(p: &Map<String, Value>) -> Result<(), Error> {
    if !eql(p.get("window"), "hann")
        || size(p.get("features"))? != Config::FEATURES
        || size(p.get("n_fft"))? != Config::FFT
        || size(p.get("sample_rate"))? != Config::RATE
    {
        return Err(Error::UnsupportedAudio);
    }
    if (float(p.get("window_size"))? - 0.025).abs() > 1e-9
        || (float(p.get("window_stride"))? - 0.01).abs() > 1e-9
    {
        return Err(Error::UnsupportedAudio);
    }
    if let Some(v) = p.get("frame_splicing")
        && size(Some(v))? != 1
    {
        return Err(Error::UnsupportedAudio);
    }
    Ok(())
}

/// Upstream: `config.zig:135  fn readStack`.
fn read_stack(o: &Map<String, Value>) -> Result<Stack, Error> {
    let width = size(o.get("d_model"))?;
    let heads = size(o.get("n_heads"))?;
    if width == 0 || heads == 0 || width % heads != 0 {
        return Err(Error::BadConfig);
    }
    let dim = width / heads;
    let fraction = if let Some(v) = o.get("rotary_fraction") {
        float(Some(v))?
    } else {
        1.0
    };
    let rot: usize = (dim as f64 * fraction) as usize;
    if !eql(o.get("self_attention_model"), "rope")
        || !eql(o.get("attn_mode"), "full")
        || !truthy(o.get("pre_block_norm"))
    {
        return Err(Error::UnsupportedAudio);
    }
    if size(o.get("subsampling_factor"))? != Config::STACK
        || truthy(o.get("qkv_bias"))
        || truthy(o.get("xscaling"))
    {
        return Err(Error::UnsupportedAudio);
    }
    // nemo_audio.cu turns 64 dims (`config.zig:144`)
    if rot != 64 || rot > dim || (dim != 64 && dim != 128) {
        return Err(Error::UnsupportedAudio);
    }
    let base = if let Some(v) = o.get("rope_base") {
        float(Some(v))?
    } else {
        10_000.0
    };
    Ok(Stack {
        width,
        heads,
        layers: size(o.get("n_layers"))?,
        ffn: (width as f64 * float(o.get("ff_expansion"))?) as usize,
        rot,
        qk_norm: truthy(o.get("qk_norm")),
        base: base as f32,
    })
}

fn object(v: Option<&Value>) -> Option<&Map<String, Value>> {
    match v? {
        Value::Object(o) => Some(o),
        _ => None,
    }
}

fn eql(v: Option<&Value>, s: &str) -> bool {
    matches!(v, Some(Value::String(x)) if x == s)
}

fn truthy(v: Option<&Value>) -> bool {
    matches!(v, Some(Value::Bool(true)))
}

fn size(v: Option<&Value>) -> Result<usize, Error> {
    let x = v.ok_or(Error::BadConfig)?;
    match x {
        Value::Number(n) => {
            let i = n.as_i64().ok_or(Error::BadConfig)?;
            if i < 0 {
                return Err(Error::BadConfig);
            }
            usize::try_from(i).map_err(|_| Error::BadConfig)
        }
        _ => Err(Error::BadConfig),
    }
}

fn float(v: Option<&Value>) -> Result<f64, Error> {
    let x = v.ok_or(Error::BadConfig)?;
    match x {
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                return Ok(i as f64);
            }
            n.as_f64().ok_or(Error::BadConfig)
        }
        _ => Err(Error::BadConfig),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `config.zig:179` "nemo audio rows: the dumps' clips".
    #[test]
    fn nemo_audio_rows_the_dumps_clips() {
        let clips = [
            (30560usize, 24usize),
            (56080, 44),
            (93680, 74),
            (470400, 368),
            (312160, 244),
            (547440, 428),
            (2087520, 1631),
        ];
        for (n, rows) in clips {
            assert_eq!(rows, Config::rows(n));
        }
        assert_eq!(45000u32, Config::limit());
    }

    /// Mirrors `config.zig:185` "nemo audio windows: the long clip's four, and
    /// one for a clip that fits".
    #[test]
    fn nemo_audio_windows_the_long_clips_four_and_one_for_a_clip_that_fits() {
        let f = Config::frames(2087520);
        assert_eq!(13048usize, f);
        assert_eq!(4usize, window_count(f - 1));
        let want = [
            Window {
                start: 0,
                end: 4400,
                rows: 550,
                lo: 0,
                hi: 500,
            },
            Window {
                start: 3600,
                end: 8400,
                rows: 600,
                lo: 50,
                hi: 550,
            },
            Window {
                start: 7600,
                end: 12400,
                rows: 600,
                lo: 50,
                hi: 550,
            },
            Window {
                start: 11600,
                end: 13048,
                rows: 181,
                lo: 50,
                hi: 181,
            },
        ];
        for (i, w) in want.into_iter().enumerate() {
            assert_eq!(w, window(f, f - 1, i));
        }
        assert_eq!(1usize, window_count(547440 / Config::HOP));
        assert_eq!(
            Window {
                start: 0,
                end: 3422,
                rows: 428,
                lo: 0,
                hi: 428,
            },
            window(3422, 3421, 0)
        );
    }

    /// Mirrors `config.zig:200` "nemo audio windows: a row of nothing but the
    /// zero frame is not encoded or kept".
    #[test]
    fn nemo_audio_windows_a_row_of_nothing_but_the_zero_frame_is_not_encoded_or_kept() {
        // 8 * 160 * 30 samples: 240 valid frames, the 241st (zero) frame alone
        // in row 30
        let n = 8 * 160 * 30;
        assert_eq!(30usize, Config::rows(n));
        let w = window(Config::frames(n), n / Config::HOP, 0);
        assert_eq!(30usize, w.rows);
        assert_eq!(30usize, w.hi);
    }

    /// Mirrors `config.zig:209` "nemo audio windows: 4200 valid frames take two
    /// windows, 500 rows and 25 kept".
    #[test]
    fn nemo_audio_windows_4200_valid_frames_take_two_windows_500_rows_and_25_kept() {
        assert_eq!(2usize, window_count(4200));
        let w0 = window(4201, 4200, 0);
        let w1 = window(4201, 4200, 1);
        assert_eq!(525usize, w0.rows);
        assert_eq!(500usize, w0.hi - w0.lo);
        assert_eq!(75usize, w1.rows);
        assert_eq!(25usize, w1.hi - w1.lo);
    }

    /// Mirrors `config.zig:219` "nemo audio windows: the kept rows cover every
    /// row once".
    #[test]
    fn nemo_audio_windows_the_kept_rows_cover_every_row_once() {
        for f in [2usize, 4001, 4401, 8000, 8401, 8801, 12345, 40001] {
            let valid = f - 1;
            let mut next: usize = 0;
            for i in 0..window_count(valid) {
                let w = window(f, valid, i);
                assert_eq!(next, w.start / Config::STACK + w.lo);
                assert!(w.hi <= w.rows);
                next += w.hi - w.lo;
            }
            assert_eq!(valid.div_ceil(8), next);
        }
    }

    fn stack_json() -> &'static str {
        r#"{"d_model":512,"n_heads":8,"n_layers":1,"ff_expansion":4.0,"rotary_fraction":1.0,"self_attention_model":"rope","attn_mode":"full","pre_block_norm":true,"subsampling_factor":8,"qkv_bias":false,"xscaling":false,"qk_norm":false,"rope_base":10000.0}"#
    }

    fn config_json() -> String {
        let pre = r#"{"window":"hann","features":128,"n_fft":512,"sample_rate":16000,"window_size":0.025,"window_stride":0.01,"frame_splicing":1}"#;
        let stack = stack_json();
        format!(
            r#"{{"perception":{{"preprocessor":{pre},"output_dim":2688}},"pe_encoder_config":{{"asr_normalize_type":"per_feature","diar_normalize_type":"NA","speaker_feature_mode":"thresholded","speaker_activity_threshold":0.5,"spk_kernel_scale":1.0,"asr_encoder_cfg":{stack},"diarization_model_cfg":{{"preprocessor":{pre},"encoder":{stack},"sortformer_modules":{{"num_spks":8,"tf_d_model":192,"scores_boost_latest":0.05,"pred_score_threshold":0.25,"min_pos_scores_rate":0.5,"strong_boost_rate":0.75,"weak_boost_rate":1.5,"spkcache_sil_frames_per_spk":1}}}}}}}}"#
        )
    }

    /// Port-added (upstream has no parse walk): admission reads every field
    /// and refuses the named shapes.
    #[test]
    fn nemo_audio_config_parse_admits_the_released_shape_and_names_its_refusals() {
        let c = Config::parse(config_json().as_bytes()).expect("the released shape parses");
        assert_eq!(c.asr.width, 512);
        assert_eq!(c.asr.dim(), 64);
        assert_eq!(c.asr.ffn, 2048);
        assert_eq!(c.spk.rot, 64);
        assert_eq!(c.speakers, 8);
        assert_eq!(c.head_width, 192);
        assert_eq!(c.output, 2688);
        assert_eq!(c.sil_per_speaker, 1);
        assert_eq!(Config::frames(16000), 101);
        assert_eq!(Config::rows(16000), 13);
        assert_eq!(frames(16000), 101);
        assert_eq!(rows(16000), 13);
        assert_eq!(limit(), 45000);

        assert!(matches!(Config::parse(b"not json"), Err(Error::Json(_))));
        assert!(matches!(Config::parse(b"[]"), Err(Error::BadConfig)));
        assert!(matches!(
            Config::parse(br#"{"perception":{}}"#),
            Err(Error::NoAudioEncoder)
        ));
        let bad_window = config_json().replace(r#""window":"hann""#, r#""window":"hamming""#);
        assert!(matches!(
            Config::parse(bad_window.as_bytes()),
            Err(Error::UnsupportedAudio)
        ));
        let bad_splicing = config_json().replace(r#""frame_splicing":1"#, r#""frame_splicing":2"#);
        assert!(matches!(
            Config::parse(bad_splicing.as_bytes()),
            Err(Error::UnsupportedAudio)
        ));
        let bad_rotation =
            config_json().replace(r#""rotary_fraction":1.0"#, r#""rotary_fraction":0.5"#);
        assert!(matches!(
            Config::parse(bad_rotation.as_bytes()),
            Err(Error::UnsupportedAudio)
        ));
        let bad_norm = config_json().replace(
            r#""asr_normalize_type":"per_feature""#,
            r#""asr_normalize_type":"all""#,
        );
        assert!(matches!(
            Config::parse(bad_norm.as_bytes()),
            Err(Error::UnsupportedAudio)
        ));
        let bad_speakers = config_json().replace(r#""num_spks":8"#, r#""num_spks":4"#);
        assert!(matches!(
            Config::parse(bad_speakers.as_bytes()),
            Err(Error::UnsupportedAudio)
        ));
        let bad_rate = config_json().replace(r#""sample_rate":16000"#, r#""sample_rate":8000"#);
        assert!(matches!(
            Config::parse(bad_rate.as_bytes()),
            Err(Error::UnsupportedAudio)
        ));
    }
}
