//! Qwen3-ASR admission (0.6B and 1.7B): the audio tower's and the Qwen3 language
//! model's geometry from config.json.
//!
//! Port of `zig/src/families/qwen3_asr/config.zig` (183 lines).

use serde_json::{Map, Value};

/// The tower's audio as the package reads it: 16 kHz mono, 25 ms frames every
/// 10 ms, 128 mel bins.
pub const SAMPLE_RATE: usize = 16000;
pub const N_FFT: usize = 400;
pub const HOP: usize = 160;
/// The three stride-2 convolutions' kernel: 3 x 3, padding 1.
pub const CONV_TAPS: usize = 3;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadQwen3AsrConfig,
    UnsupportedQwen3AsrConfig,
    UnsupportedQwen3AsrGeometry,
    UnsupportedQwen3AsrRotary,
}

impl Error {
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Error::BadQwen3AsrConfig => "BadQwen3AsrConfig",
            Error::UnsupportedQwen3AsrConfig => "UnsupportedQwen3AsrConfig",
            Error::UnsupportedQwen3AsrGeometry => "UnsupportedQwen3AsrGeometry",
            Error::UnsupportedQwen3AsrRotary => "UnsupportedQwen3AsrRotary",
        }
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

impl std::error::Error for Error {}

type Result<T> = std::result::Result<T, Error>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Audio {
    /// d_model.
    pub d: usize,
    pub layers: usize,
    pub heads: usize,
    pub ffn: usize,
    pub mels: usize,
    /// downsample_hidden_size.
    pub conv: usize,
    /// output_dim: the language model's width.
    pub out: usize,
    /// n_window: half a chunk, in frames.
    pub window: usize,
    /// n_window_infer: frames an attention window spans.
    pub window_infer: usize,
    /// max_source_positions.
    pub positions: usize,
    /// conv_chunksize.
    pub conv_chunks: usize,
}

impl Audio {
    #[must_use]
    pub fn head_dim(self) -> usize {
        self.d / self.heads
    }

    /// Mel bins after the three convolutions: ((m + 1) / 2 + 1) / 2 + 1) / 2.
    /// Upstream: `config.zig:29  pub fn convBins`.
    #[must_use]
    pub fn conv_bins(self) -> usize {
        self.mels.div_ceil(2).div_ceil(2).div_ceil(2)
    }

    /// Frames a chunk holds: 2 n_window.
    /// Upstream: `config.zig:34  pub fn chunkFrames`.
    #[must_use]
    pub fn chunk_frames(self) -> usize {
        2 * self.window
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Text {
    pub hidden: usize,
    pub layers: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub intermediate: usize,
    pub vocab: usize,
    pub eps: f32,
    pub theta: f64,
    pub context: usize,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Config {
    pub audio: Audio,
    pub text: Text,
    pub audio_token: u32,
    pub audio_start: u32,
    pub audio_end: u32,
}

fn object(v: Option<&Value>) -> Result<&Map<String, Value>> {
    v.and_then(Value::as_object).ok_or(Error::BadQwen3AsrConfig)
}

fn field<'a>(o: &'a Map<String, Value>, key: &str) -> Result<&'a Value> {
    o.get(key).ok_or(Error::BadQwen3AsrConfig)
}

fn integer(o: &Map<String, Value>, key: &str) -> Result<usize> {
    let v = field(o, key)?;
    match v.as_i64() {
        Some(i) if i >= 1 => usize::try_from(i).map_err(|_| Error::BadQwen3AsrConfig),
        _ => Err(Error::BadQwen3AsrConfig),
    }
}

fn id(o: &Map<String, Value>, key: &str) -> Result<u32> {
    u32::try_from(integer(o, key)?).map_err(|_| Error::BadQwen3AsrConfig)
}

fn float(o: &Map<String, Value>, key: &str) -> Result<f64> {
    match field(o, key)? {
        Value::Number(n) => n.as_f64().ok_or(Error::BadQwen3AsrConfig),
        _ => Err(Error::BadQwen3AsrConfig),
    }
}

fn expect(o: &Map<String, Value>, key: &str, want: &str) -> Result<()> {
    if field(o, key)?.as_str() == Some(want) {
        Ok(())
    } else {
        Err(Error::UnsupportedQwen3AsrConfig)
    }
}

fn flag(o: &Map<String, Value>, key: &str, want: bool) -> Result<()> {
    let Some(v) = o.get(key) else {
        return Ok(());
    };
    if v.as_bool() == Some(want) {
        Ok(())
    } else {
        Err(Error::UnsupportedQwen3AsrConfig)
    }
}

fn audio(o: &Map<String, Value>) -> Result<Audio> {
    expect(o, "model_type", "qwen3_asr_audio_encoder")?;
    expect(o, "activation_function", "gelu")?;
    flag(o, "scale_embedding", false)?;
    let a = Audio {
        d: integer(o, "d_model")?,
        layers: integer(o, "encoder_layers")?,
        heads: integer(o, "encoder_attention_heads")?,
        ffn: integer(o, "encoder_ffn_dim")?,
        mels: integer(o, "num_mel_bins")?,
        conv: integer(o, "downsample_hidden_size")?,
        out: integer(o, "output_dim")?,
        window: integer(o, "n_window")?,
        window_infer: integer(o, "n_window_infer")?,
        positions: integer(o, "max_source_positions")?,
        conv_chunks: integer(o, "conv_chunksize")?,
    };
    if a.d % a.heads != 0 || a.d % 8 != 0 || a.ffn % 8 != 0 || a.conv % 8 != 0 {
        return Err(Error::UnsupportedQwen3AsrGeometry);
    }
    // the package's per-chunk lengths assume a chunk of 100 frames (13 rows) and
    // windows of one or more whole chunks
    if a.chunk_frames() != 100
        || a.window_infer < a.chunk_frames()
        || a.window_infer % a.chunk_frames() != 0
    {
        return Err(Error::UnsupportedQwen3AsrGeometry);
    }
    if a.mels != 128 {
        return Err(Error::UnsupportedQwen3AsrGeometry);
    }
    Ok(a)
}

fn rope(o: &Map<String, Value>, head_dim: usize) -> Result<()> {
    expect(o, "rope_type", "default")?;
    let v = field(o, "mrope_section")?;
    let items = v.as_array().ok_or(Error::BadQwen3AsrConfig)?;
    let mut sum: usize = 0;
    for x in items {
        let i = x.as_i64().ok_or(Error::BadQwen3AsrConfig)?;
        if i < 0 {
            return Err(Error::BadQwen3AsrConfig);
        }
        sum += usize::try_from(i).map_err(|_| Error::BadQwen3AsrConfig)?;
    }
    if sum != head_dim / 2 {
        return Err(Error::UnsupportedQwen3AsrRotary);
    }
    Ok(())
}

fn text(o: &Map<String, Value>) -> Result<Text> {
    expect(o, "model_type", "qwen3")?;
    expect(o, "hidden_act", "silu")?;
    flag(o, "attention_bias", false)?;
    flag(o, "tie_word_embeddings", true)?;
    let t = Text {
        hidden: integer(o, "hidden_size")?,
        layers: integer(o, "num_hidden_layers")?,
        heads: integer(o, "num_attention_heads")?,
        kv_heads: integer(o, "num_key_value_heads")?,
        head_dim: integer(o, "head_dim")?,
        intermediate: integer(o, "intermediate_size")?,
        vocab: integer(o, "vocab_size")?,
        eps: float(o, "rms_norm_eps")? as f32,
        theta: float(o, "rope_theta")?,
        context: integer(o, "max_position_embeddings")?,
    };
    if t.heads % t.kv_heads != 0 || t.head_dim % 2 != 0 {
        return Err(Error::UnsupportedQwen3AsrGeometry);
    }
    rope(object(o.get("rope_scaling"))?, t.head_dim)?;
    Ok(t)
}

/// The config of a Qwen3-ASR checkpoint folder's config.json text.
/// Upstream: `config.zig:159  pub fn parse`.
pub fn parse(json: &str) -> Result<Config> {
    let doc: Value = serde_json::from_str(json).map_err(|_| Error::BadQwen3AsrConfig)?;
    let root = doc.as_object().ok_or(Error::BadQwen3AsrConfig)?;
    expect(root, "model_type", "qwen3_asr")?;
    let thinker = object(root.get("thinker_config"))?;
    let c = Config {
        audio: audio(object(thinker.get("audio_config"))?)?,
        text: text(object(thinker.get("text_config"))?)?,
        audio_token: id(thinker, "audio_token_id")?,
        audio_start: id(thinker, "audio_start_token_id")?,
        audio_end: id(thinker, "audio_end_token_id")?,
    };
    // the audio rows splice in at the LM's width
    if c.audio.out != c.text.hidden {
        return Err(Error::UnsupportedQwen3AsrGeometry);
    }
    Ok(c)
}

#[cfg(test)]
mod tests {
    use super::*;

    const BASE: &str = r#"{"model_type": "qwen3_asr", "thinker_config": {"audio_token_id": 151676, "audio_start_token_id": 151669,
 "audio_end_token_id": 151670, "audio_config": {"model_type": "qwen3_asr_audio_encoder",
 "activation_function": "gelu", "scale_embedding": false, "d_model": 896, "encoder_layers": 18,
 "encoder_attention_heads": 14, "encoder_ffn_dim": 3584, "num_mel_bins": 128, "downsample_hidden_size": 480,
 "output_dim": 1024, "n_window": 50, "n_window_infer": 800, "max_source_positions": 1500, "conv_chunksize": 500},
 "text_config": {"model_type": "qwen3", "hidden_act": "silu", "attention_bias": false, "tie_word_embeddings": true,
 "hidden_size": 1024, "num_hidden_layers": 28, "num_attention_heads": 16, "num_key_value_heads": 8, "head_dim": 128,
 "intermediate_size": 3072, "vocab_size": 151936, "rms_norm_eps": 1e-06, "rope_theta": 1000000,
 "max_position_embeddings": 65536, "rope_scaling": {"rope_type": "default", "mrope_section": [24, 20, 20]}}}}"#;

    /// Mirrors config_test.zig:21 "the 0.6B: tower and LM geometry, chunk frames, mel bins after the convolutions".
    #[test]
    fn the_0_6b_tower_and_lm_geometry() {
        let cfg = parse(BASE).unwrap();
        assert_eq!(cfg.audio.head_dim(), 64);
        assert_eq!(cfg.audio.conv_bins(), 16);
        assert_eq!(cfg.audio.chunk_frames(), 100);
        assert_eq!(cfg.text.kv_heads, 8);
        assert_eq!(cfg.text.theta, 1e6);
        assert_eq!(cfg.audio_token, 151676);
    }

    /// Mirrors config_test.zig:31 "refusals: another activation, M-RoPE sections not
    /// spanning the head, biased attention, other mel bins".
    #[test]
    fn refusals_name_the_config_geometry_and_rotary() {
        let cases = [
            ("\"activation_function\": \"gelu\"", "\"activation_function\": \"relu\"", "UnsupportedQwen3AsrConfig"),
            ("[24, 20, 20]", "[24, 20, 16]", "UnsupportedQwen3AsrRotary"),
            ("\"attention_bias\": false", "\"attention_bias\": true", "UnsupportedQwen3AsrConfig"),
            ("\"num_mel_bins\": 128", "\"num_mel_bins\": 80", "UnsupportedQwen3AsrGeometry"),
            ("\"n_window\": 50", "\"n_window\": 40", "UnsupportedQwen3AsrGeometry"),
            ("\"model_type\": \"qwen3_asr\"", "\"model_type\": \"qwen3\"", "UnsupportedQwen3AsrConfig"),
            ("\"output_dim\": 1024", "\"output_dim\": 2048", "UnsupportedQwen3AsrGeometry"),
            ("\"n_window_infer\": 800", "\"n_window_infer\": 50", "UnsupportedQwen3AsrGeometry"),
            ("\"n_window_infer\": 800", "\"n_window_infer\": 850", "UnsupportedQwen3AsrGeometry"),
        ];
        for (from, to, want) in cases {
            let text = BASE.replace(from, to);
            assert_eq!(parse(&text).unwrap_err().name(), want);
        }
    }

    /// Mirrors config_test.zig:51 "the 1.7B: admitted, the tower's rows at the LM's width".
    #[test]
    fn the_1_7b_is_admitted_with_rows_at_the_lm_width() {
        let swaps = [
            ("\"d_model\": 896", "\"d_model\": 1024"),
            ("\"encoder_layers\": 18", "\"encoder_layers\": 24"),
            ("\"encoder_attention_heads\": 14", "\"encoder_attention_heads\": 16"),
            ("\"encoder_ffn_dim\": 3584", "\"encoder_ffn_dim\": 4096"),
            ("\"output_dim\": 1024", "\"output_dim\": 2048"),
            ("\"hidden_size\": 1024", "\"hidden_size\": 2048"),
            ("\"intermediate_size\": 3072", "\"intermediate_size\": 6144"),
        ];
        let mut text = BASE.to_string();
        for (from, to) in swaps {
            text = text.replace(from, to);
        }
        let cfg = parse(&text).unwrap();
        assert_eq!(cfg.audio.head_dim(), 64);
        assert_eq!(cfg.audio.out, cfg.text.hidden);
        assert_eq!(cfg.text.head_dim, 128);
        assert_eq!(cfg.audio.out, 2048);
    }
}
