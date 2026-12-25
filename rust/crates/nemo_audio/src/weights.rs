//! The audio encoder's `perception.*` tensors as stored (bf16) in one
//! allocation, plus DFT, rotary and speaker tables.
//!
//! Port of `zig/src/families/nemo_audio/weights.zig` (311 lines). The host
//! tranche keeps the planner's tensor checks and offsets, the generated
//! tables and the unread-tensor rule; the CUDA `DeviceBuffer` allocation,
//! upload and pointer shift belong to the device tranche, so the port's
//! offsets are relative to the allocation's start.

use std::collections::HashSet;
use std::path::Path;

use tensorfold_core::DType;
use tensorfold_core::checkpoint::{Checkpoint, OpenError};

use crate::config::{Config, Stack};

/// Upstream: `weights.zig:11  const prefix`.
pub const PREFIX: &str = "perception.";
/// Upstream: `weights.zig:12  const asr_at`.
pub const ASR_AT: &str = "perception.encoder.asr_encoder.";
/// Upstream: `weights.zig:13  const spk_at`.
pub const SPK_AT: &str = "perception.encoder.diarization_model.encoder.";
/// Upstream: `weights.zig:14  const head_at`.
pub const HEAD_AT: &str = "perception.encoder.diarization_model.sortformer_modules.";
/// The rotary table's rows: the most rows one speaker call holds (its cache,
/// queue and a whole window).
///
/// Upstream: `weights.zig:16  pub const rope_rows`.
pub const ROPE_ROWS: usize = 1024;

/// Upstream: `weights.zig:18  pub const Layer`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Layer {
    pub norm1: u64,
    pub norm1_bias: u64,
    /// `[3 width, width]`, no bias: q rows, then k, then v, head by head
    pub qkv: u64,
    /// q weight, q bias, k weight, k bias `[dim]` (the ASR stack's)
    pub qk_norm: Option<[u64; 4]>,
    pub out: u64,
    pub out_bias: u64,
    pub norm2: u64,
    pub norm2_bias: u64,
    pub ff1: u64,
    pub ff1_bias: u64,
    pub ff2: u64,
    pub ff2_bias: u64,
}

/// Upstream: `weights.zig:33  pub const Tower`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Tower {
    /// `pre_encode.proj [width, 8 * 128]`, no bias
    pub pre: u64,
    pub embed: u64,
    pub embed_bias: u64,
    /// Upstream's `final`: a Rust keyword.
    pub final_: u64,
    pub final_bias: u64,
    /// bf16 `[rope_rows][32]`
    pub cos: u64,
    pub sin: u64,
    pub layers: Vec<Layer>,
}

/// The checkpoint tensors' layout in the encoder's one device allocation.
///
/// Upstream: `weights.zig:44  pub const Weights`. Upstream's `memory:
/// cuda.DeviceBuffer` is omitted (device tranche); every offset is relative to
/// the allocation's start, and `bytes` is its total size.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Weights {
    /// bf16 `[400]`
    pub window: u64,
    /// bf16 `[128][257]`
    pub fb: u64,
    /// f32 `[512]`
    pub dft_cos: u64,
    pub dft_sin: u64,
    pub asr: Tower,
    pub spk: Tower,
    /// `[head, spk width]`
    pub enc_proj: u64,
    pub enc_proj_bias: u64,
    /// `[8 head, head 3]`: the kernel-3 upsampling convolution, (channel, tap)
    /// columns
    pub up: u64,
    pub up_bias: u64,
    pub hidden: u64,
    pub hidden_bias: u64,
    /// `[8, head]`
    pub spks: u64,
    pub spks_bias: u64,
    /// learnable_sil_emb `[spk width]`
    pub sil: u64,
    pub asr_norm: u64,
    pub asr_norm_bias: u64,
    pub diar_norm: u64,
    pub diar_norm_bias: u64,
    /// bf16 `[8][asr width]`: speaker s's sinusoid at its position s
    pub kernel: u64,
    /// `[output, asr width]`
    pub proj: u64,
    pub proj_bias: u64,
    pub bytes: u64,
}

/// The weights loader's refusals (upstream's error set plus the shard open).
///
/// Upstream: `weights.zig:71  pub fn load`, `:119  fn place`, `:127  fn take`,
/// `:276  fn open`.
#[derive(Debug)]
pub enum Error {
    NoAudioEncoder,
    MissingTensor(String),
    UnexpectedTensor(String),
    UnreadTensor(String),
    Open(OpenError),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::NoAudioEncoder => f.write_str("NoAudioEncoder"),
            Error::MissingTensor(name) => write!(f, "checkpoint has no tensor {name}"),
            Error::UnexpectedTensor(name) => {
                write!(f, "{name}: the dtype or shape differs from the expected")
            }
            Error::UnreadTensor(name) => {
                write!(
                    f,
                    "the audio encoder has a tensor these kernels do not read: {name}"
                )
            }
            Error::Open(e) => e.fmt(f),
        }
    }
}

impl std::error::Error for Error {}

impl From<OpenError> for Error {
    fn from(e: OpenError) -> Self {
        Error::Open(e)
    }
}

/// The unread `perception.*` tensor prefixes the serving mode never calls
/// (`weights.zig:171-172`).
const UNREAD: [&str; 2] = [
    "encoder.diarization_model.preprocessor.",
    "encoder.diarization_model.sortformer_modules.hidden_to_spks.",
];

/// The `perception.*` shards of `dir`, or [`Error::NoAudioEncoder`] when none
/// of the folder's shards holds a perception tensor.
///
/// Upstream: `weights.zig:276  fn open`.
///
/// # Errors
/// The shard listing/open refusal or [`Error::NoAudioEncoder`].
pub fn open(dir: &Path) -> Result<Checkpoint, Error> {
    let ck = Checkpoint::open_prefix(dir, PREFIX)?;
    if ck.names().next().is_none() {
        return Err(Error::NoAudioEncoder);
    }
    Ok(ck)
}

/// `x` rounded to bf16 bits, round to nearest even (finite inputs).
///
/// Upstream: `weights.zig:232  fn bf16`.
pub fn bf16(x: f64) -> u16 {
    let f: f32 = x as f32;
    let u = f.to_bits();
    ((u.wrapping_add(0x7fff).wrapping_add((u >> 16) & 1)) >> 16) as u16
}

/// cos and sin of 2 pi j / 512, j < 512, as f32.
///
/// Upstream: `weights.zig:239  pub fn dft`.
pub fn dft() -> [Vec<f32>; 2] {
    let mut c = Vec::with_capacity(Config::FFT);
    let mut s = Vec::with_capacity(Config::FFT);
    for j in 0..Config::FFT {
        let t = 2.0 * std::f64::consts::PI * j as f64 / Config::FFT as f64;
        c.push(t.cos() as f32);
        s.push(t.sin() as f32);
    }
    [c, s]
}

/// bf16 cos and sin `[rope_rows][rot / 2]` of row p's angle
/// `p base^(-2i / rot)`, i < rot / 2.
///
/// Upstream: `weights.zig:251  pub fn rope`.
pub fn rope(s: &Stack) -> [Vec<u16>; 2] {
    let half = s.rot / 2;
    let mut c = vec![0u16; ROPE_ROWS * half];
    let mut n = vec![0u16; ROPE_ROWS * half];
    for p in 0..ROPE_ROWS {
        for i in 0..half {
            let inv = (f64::from(s.base)).powf(-2.0 * i as f64 / s.rot as f64);
            let t = p as f64 * inv;
            c[p * half + i] = bf16(t.cos());
            n[p * half + i] = bf16(t.sin());
        }
    }
    [c, n]
}

/// bf16 `[speakers][width]`: scale sin(s w_i) at column 2i and scale cos(s w_i)
/// at 2i + 1, `w_i = 10000^(-2i / width)`.
///
/// Upstream: `weights.zig:265  pub fn speakerKernel`.
pub fn speaker_kernel(speakers: usize, width: usize, scale: f32) -> Vec<u16> {
    let mut k = vec![0u16; speakers * width];
    for s in 0..speakers {
        for i in 0..width / 2 {
            let t = s as f64 * 10_000.0f64.powf(-2.0 * i as f64 / width as f64);
            k[s * width + 2 * i] = bf16(f64::from(scale) * t.sin());
            k[s * width + 2 * i + 1] = bf16(f64::from(scale) * t.cos());
        }
    }
    k
}

struct Planner<'a> {
    checkpoint: &'a Checkpoint,
    bytes: u64,
    taken: HashSet<String>,
}

impl<'a> Planner<'a> {
    /// Upstream: `weights.zig:119  fn place`.
    fn place(&mut self, len: usize) -> u64 {
        let at = self.bytes.div_ceil(256) * 256;
        self.bytes = at + len as u64;
        at
    }

    /// `name` as stored (bf16 of `shape`), an offset from the allocation's
    /// start.
    ///
    /// Upstream: `weights.zig:127  fn take`.
    fn take(&mut self, name: &str, shape: &[usize]) -> Result<u64, Error> {
        let t = self
            .checkpoint
            .stored(name)
            .ok_or_else(|| Error::MissingTensor(name.to_string()))?;
        if !t.is(DType::BF16, shape) {
            return Err(Error::UnexpectedTensor(name.to_string()));
        }
        self.taken.insert(name.to_string());
        Ok(self.place(t.data.len()))
    }

    /// Upstream: `weights.zig:140  fn takef`.
    fn takef(
        &mut self,
        at: &str,
        layer: usize,
        field: &str,
        shape: &[usize],
    ) -> Result<u64, Error> {
        let name = format!("{at}layers.{layer}.{field}");
        self.take(&name, shape)
    }

    /// Upstream: `weights.zig:184  fn tower`.
    fn tower(&mut self, at: &str, s: &Stack) -> Result<Tower, Error> {
        let n = s.width;
        let pre = self.take(
            &format!("{at}pre_encode.proj.weight"),
            &[n, Config::STACK * Config::FEATURES],
        )?;
        let embed = self.take(&format!("{at}embed_norm.weight"), &[n])?;
        let embed_bias = self.take(&format!("{at}embed_norm.bias"), &[n])?;
        let final_ = self.take(&format!("{at}final_norm.weight"), &[n])?;
        let final_bias = self.take(&format!("{at}final_norm.bias"), &[n])?;
        let angles = rope(s);
        let cos = self.place(angles[0].len() * 2);
        let sin = self.place(angles[1].len() * 2);
        let dim = s.dim();
        let mut layers = Vec::with_capacity(s.layers);
        for i in 0..s.layers {
            let norm1 = self.takef(at, i, "norm1.weight", &[n])?;
            let norm1_bias = self.takef(at, i, "norm1.bias", &[n])?;
            let qkv = self.takef(at, i, "attn.w_qkv.weight", &[3 * n, n])?;
            let qk_norm = if s.qk_norm {
                Some([
                    self.takef(at, i, "attn.q_norm.weight", &[dim])?,
                    self.takef(at, i, "attn.q_norm.bias", &[dim])?,
                    self.takef(at, i, "attn.k_norm.weight", &[dim])?,
                    self.takef(at, i, "attn.k_norm.bias", &[dim])?,
                ])
            } else {
                None
            };
            let out = self.takef(at, i, "attn.out_proj.weight", &[n, n])?;
            let out_bias = self.takef(at, i, "attn.out_proj.bias", &[n])?;
            let norm2 = self.takef(at, i, "norm2.weight", &[n])?;
            let norm2_bias = self.takef(at, i, "norm2.bias", &[n])?;
            let ff1 = self.takef(at, i, "ffn.net.0.weight", &[s.ffn, n])?;
            let ff1_bias = self.takef(at, i, "ffn.net.0.bias", &[s.ffn])?;
            let ff2 = self.takef(at, i, "ffn.net.3.weight", &[n, s.ffn])?;
            let ff2_bias = self.takef(at, i, "ffn.net.3.bias", &[n])?;
            layers.push(Layer {
                norm1,
                norm1_bias,
                qkv,
                qk_norm,
                out,
                out_bias,
                norm2,
                norm2_bias,
                ff1,
                ff1_bias,
                ff2,
                ff2_bias,
            });
        }
        Ok(Tower {
            pre,
            embed,
            embed_bias,
            final_,
            final_bias,
            cos,
            sin,
            layers,
        })
    }
}

impl Weights {
    /// The layout of `dir`'s perception tensors checked against `c`.
    ///
    /// Upstream: `weights.zig:71  pub fn load` (the device allocation and
    /// upload are skipped in the host tranche; the checkpoint keeps the bytes).
    ///
    /// # Errors
    /// [`Error::NoAudioEncoder`], a missing or wrong-shaped tensor, an unread
    /// perception tensor, or the shard open refusal.
    pub fn load(dir: &Path, c: &Config) -> Result<Weights, Error> {
        let ck = open(dir)?;
        Weights::plan(&ck, c)
    }

    /// The layout of an opened prefix-filtered checkpoint checked against `c`.
    ///
    /// Upstream: `weights.zig:145  fn plan`.
    ///
    /// # Errors
    /// [`Error::MissingTensor`], [`Error::UnexpectedTensor`] or
    /// [`Error::UnreadTensor`].
    pub fn plan(checkpoint: &Checkpoint, c: &Config) -> Result<Weights, Error> {
        let mut p = Planner {
            checkpoint,
            bytes: 0,
            taken: HashSet::new(),
        };
        let window = p.take(
            &format!("{PREFIX}preprocessor.featurizer.window"),
            &[Config::WINDOW],
        )?;
        let fb = p.take(
            &format!("{PREFIX}preprocessor.featurizer.fb"),
            &[1, Config::FEATURES, Config::BINS],
        )?;
        let twiddles = dft();
        let dft_cos = p.place(twiddles[0].len() * 4);
        let dft_sin = p.place(twiddles[1].len() * 4);
        let asr = p.tower(ASR_AT, &c.asr)?;
        let spk = p.tower(SPK_AT, &c.spk)?;
        let sw = c.spk.width;
        let hw = c.head_width;
        let enc_proj = p.take(&format!("{HEAD_AT}encoder_proj.weight"), &[hw, sw])?;
        let enc_proj_bias = p.take(&format!("{HEAD_AT}encoder_proj.bias"), &[hw])?;
        let up = p.take(
            &format!("{HEAD_AT}subpixel_upsample.weight"),
            &[Config::STACK * hw, hw, 3],
        )?;
        let up_bias = p.take(
            &format!("{HEAD_AT}subpixel_upsample.bias"),
            &[Config::STACK * hw],
        )?;
        let hidden = p.take(
            &format!("{HEAD_AT}first_hidden_to_hidden.weight"),
            &[hw, hw],
        )?;
        let hidden_bias = p.take(&format!("{HEAD_AT}first_hidden_to_hidden.bias"), &[hw])?;
        let spks = p.take(
            &format!("{HEAD_AT}single_hidden_to_spks.weight"),
            &[c.speakers, hw],
        )?;
        let spks_bias = p.take(
            &format!("{HEAD_AT}single_hidden_to_spks.bias"),
            &[c.speakers],
        )?;
        let sil = p.take(&format!("{HEAD_AT}learnable_sil_emb"), &[sw])?;
        let asr_norm = p.take(&format!("{PREFIX}encoder.asr_norm.weight"), &[c.asr.width])?;
        let asr_norm_bias = p.take(&format!("{PREFIX}encoder.asr_norm.bias"), &[c.asr.width])?;
        let diar_norm = p.take(&format!("{PREFIX}encoder.diar_norm.weight"), &[c.speakers])?;
        let diar_norm_bias = p.take(&format!("{PREFIX}encoder.diar_norm.bias"), &[c.speakers])?;
        let kernel_table = speaker_kernel(c.speakers, c.asr.width, c.kernel_scale);
        let kernel = p.place(kernel_table.len() * 2);
        let proj = p.take(&format!("{PREFIX}proj.weight"), &[c.output, c.asr.width])?;
        let proj_bias = p.take(&format!("{PREFIX}proj.bias"), &[c.output])?;
        // left unread: the speaker branch's own featurizer and hidden_to_spks,
        // which this serving mode never calls (`weights.zig:171`)
        for name in checkpoint.names() {
            if !name.starts_with(PREFIX) || p.taken.contains(name) {
                continue;
            }
            let rest = &name[PREFIX.len()..];
            if UNREAD.iter().any(|u| rest.starts_with(u)) {
                continue;
            }
            return Err(Error::UnreadTensor(name.to_string()));
        }
        Ok(Weights {
            window,
            fb,
            dft_cos,
            dft_sin,
            asr,
            spk,
            enc_proj,
            enc_proj_bias,
            up,
            up_bias,
            hidden,
            hidden_bias,
            spks,
            spks_bias,
            sil,
            asr_norm,
            asr_norm_bias,
            diar_norm,
            diar_norm_bias,
            kernel,
            proj,
            proj_bias,
            bytes: p.bytes,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    /// Mirrors `weights.zig:296` "nemo audio tables: bf16 rounding, the speaker
    /// kernel's first rows".
    #[test]
    fn nemo_audio_tables_bf16_rounding_the_speaker_kernels_first_rows() {
        assert_eq!(0x3f80u16, bf16(1.0));
        assert_eq!(0x3f80u16, bf16(1.00390625)); // a tie rounds to even
        assert_eq!(0x3f82u16, bf16(1.01171875));
        let k = speaker_kernel(8, 1280, 1.0);
        assert_eq!(0u16, k[0]); // sin 0
        assert_eq!(0x3f80u16, k[1]); // cos 0
        assert_eq!(bf16(1.0f64.sin()), k[1280]);
        let r = rope(&Stack {
            width: 512,
            heads: 8,
            layers: 1,
            ffn: 1,
            rot: 64,
            qk_norm: false,
            base: 10_000.0,
        });
        assert_eq!(bf16(3.0f64.cos()), r[0][3 * 32]);
        assert_eq!(
            bf16((3.0 * 10_000.0f64.powf(-2.0 / 64.0)).sin()),
            r[1][3 * 32 + 1]
        );
    }

    /// Port-added: the DFT tables and the speaker kernel's cosine/sine layout.
    #[test]
    fn nemo_audio_tables_dft_and_speaker_kernel_shape() {
        let d = dft();
        assert_eq!(d[0].len(), Config::FFT);
        assert_eq!(d[1].len(), Config::FFT);
        assert_eq!(d[0][0], 1.0);
        assert_eq!(d[1][0], 0.0);
        assert!((d[0][128]).abs() < 1e-6);
        assert_eq!(d[1][128], 1.0);
        let k = speaker_kernel(8, 1280, 1.0);
        assert_eq!(k.len(), 8 * 1280);
        assert_eq!(k[1280], bf16(1.0f64.sin()));
        assert_eq!(k[1281], bf16(1.0f64.cos()));
    }

    fn tiny_config() -> Config {
        let stack = Stack {
            width: 8,
            heads: 1,
            layers: 1,
            ffn: 4,
            rot: 64,
            qk_norm: false,
            base: 10_000.0,
        };
        Config {
            asr: stack,
            spk: stack,
            speakers: 8,
            head_width: 2,
            output: 1,
            threshold: 0.5,
            kernel_scale: 1.0,
            boost_latest: 0.05,
            score_clamp: 0.25,
            min_pos_rate: 0.5,
            strong_rate: 0.75,
            weak_rate: 1.5,
            sil_per_speaker: 1,
        }
    }

    fn tiny_tensors() -> Vec<(String, Vec<usize>)> {
        let mut t: Vec<(String, Vec<usize>)> = Vec::new();
        let mut add = |name: &str, shape: &[usize]| {
            t.push((name.to_string(), shape.to_vec()));
        };
        add(
            "perception.preprocessor.featurizer.window",
            &[Config::WINDOW],
        );
        add(
            "perception.preprocessor.featurizer.fb",
            &[1, Config::FEATURES, Config::BINS],
        );
        // the speaker branch's unread tensors are allowed and skipped
        add(
            "perception.encoder.diarization_model.preprocessor.featurizer.window",
            &[Config::WINDOW],
        );
        add(
            "perception.encoder.diarization_model.sortformer_modules.hidden_to_spks.weight",
            &[8, 2],
        );
        for (at, _label) in [(ASR_AT, "asr"), (SPK_AT, "spk")] {
            add(&format!("{at}pre_encode.proj.weight"), &[8, 1024]);
            add(&format!("{at}embed_norm.weight"), &[8]);
            add(&format!("{at}embed_norm.bias"), &[8]);
            add(&format!("{at}final_norm.weight"), &[8]);
            add(&format!("{at}final_norm.bias"), &[8]);
            add(&format!("{at}layers.0.norm1.weight"), &[8]);
            add(&format!("{at}layers.0.norm1.bias"), &[8]);
            add(&format!("{at}layers.0.attn.w_qkv.weight"), &[24, 8]);
            add(&format!("{at}layers.0.attn.out_proj.weight"), &[8, 8]);
            add(&format!("{at}layers.0.attn.out_proj.bias"), &[8]);
            add(&format!("{at}layers.0.norm2.weight"), &[8]);
            add(&format!("{at}layers.0.norm2.bias"), &[8]);
            add(&format!("{at}layers.0.ffn.net.0.weight"), &[4, 8]);
            add(&format!("{at}layers.0.ffn.net.0.bias"), &[4]);
            add(&format!("{at}layers.0.ffn.net.3.weight"), &[8, 4]);
            add(&format!("{at}layers.0.ffn.net.3.bias"), &[8]);
        }
        add(&format!("{HEAD_AT}encoder_proj.weight"), &[2, 8]);
        add(&format!("{HEAD_AT}encoder_proj.bias"), &[2]);
        add(&format!("{HEAD_AT}subpixel_upsample.weight"), &[16, 2, 3]);
        add(&format!("{HEAD_AT}subpixel_upsample.bias"), &[16]);
        add(&format!("{HEAD_AT}first_hidden_to_hidden.weight"), &[2, 2]);
        add(&format!("{HEAD_AT}first_hidden_to_hidden.bias"), &[2]);
        add(&format!("{HEAD_AT}single_hidden_to_spks.weight"), &[8, 2]);
        add(&format!("{HEAD_AT}single_hidden_to_spks.bias"), &[8]);
        add(&format!("{HEAD_AT}learnable_sil_emb"), &[8]);
        add("perception.encoder.asr_norm.weight", &[8]);
        add("perception.encoder.asr_norm.bias", &[8]);
        add("perception.encoder.diar_norm.weight", &[8]);
        add("perception.encoder.diar_norm.bias", &[8]);
        add("perception.proj.weight", &[1, 8]);
        add("perception.proj.bias", &[1]);
        t
    }

    fn scratch(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "tf-nemo-audio-weights-{name}-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn write_checkpoint(dir: &Path, tensors: &[(String, Vec<usize>)], dtype: &str) {
        let mut header = String::from("{");
        let mut offsets: usize = 0;
        for (i, (name, shape)) in tensors.iter().enumerate() {
            let elems: usize = shape.iter().product();
            let bytes = elems * if dtype == "BF16" { 2 } else { 4 };
            if i > 0 {
                header.push(',');
            }
            let dims: Vec<String> = shape.iter().map(usize::to_string).collect();
            header.push_str(&format!(
                "\"{name}\":{{\"dtype\":\"{dtype}\",\"shape\":[{}],\"data_offsets\":[{},{}]}}",
                dims.join(","),
                offsets,
                offsets + bytes
            ));
            offsets += bytes;
        }
        header.push('}');
        let mut img = Vec::with_capacity(8 + header.len() + offsets);
        img.extend_from_slice(&(header.len() as u64).to_le_bytes());
        img.extend_from_slice(header.as_bytes());
        img.resize(8 + header.len() + offsets, 0);
        std::fs::write(dir.join("model.safetensors"), img).unwrap();
    }

    /// Port-added: the planner lays out the perception tensors in upstream's
    /// order with 256-byte alignment, skips the two unread prefixes, and names
    /// the missing, wrong-shape, unread and no-encoder refusals.
    #[test]
    fn nemo_audio_weights_planner_layout_and_refusals() {
        let c = tiny_config();
        let dir = scratch("layout");
        let tensors = tiny_tensors();
        write_checkpoint(&dir, &tensors, "BF16");
        let w = Weights::load(&dir, &c).expect("the synthetic checkpoint plans");
        assert_eq!(w.window, 0);
        assert_eq!(w.fb, 1024);
        assert_eq!(w.dft_cos, 66_816);
        assert_eq!(w.dft_sin, 68_864);
        assert_eq!(w.asr.layers.len(), 1);
        assert_eq!(w.spk.layers.len(), 1);
        assert_eq!(w.asr.layers[0].qk_norm, None);
        assert_eq!(w.asr.pre % 256, 0);
        assert_eq!(w.kernel % 256, 0);
        assert!(w.proj > w.kernel);
        assert!(w.bytes > w.proj_bias);
        assert_eq!(w.bytes, w.proj_bias + 2);

        // a missing tensor names itself
        let mut missing = tensors.clone();
        missing.retain(|(n, _)| n != "perception.proj.bias");
        let dir2 = scratch("missing");
        write_checkpoint(&dir2, &missing, "BF16");
        assert!(matches!(
            Weights::load(&dir2, &c),
            Err(Error::MissingTensor(name)) if name == "perception.proj.bias"
        ));

        // a wrong dtype/shape is unexpected
        let dir3 = scratch("unexpected");
        write_checkpoint(&dir3, &tensors, "F32");
        assert!(matches!(
            Weights::load(&dir3, &c),
            Err(Error::UnexpectedTensor(_))
        ));
        let mut wrong_shape = tensors.clone();
        for (n, shape) in &mut wrong_shape {
            if n == "perception.proj.bias" {
                *shape = vec![2];
            }
        }
        let dir4 = scratch("wrong-shape");
        write_checkpoint(&dir4, &wrong_shape, "BF16");
        assert!(matches!(
            Weights::load(&dir4, &c),
            Err(Error::UnexpectedTensor(name)) if name == "perception.proj.bias"
        ));

        // an unread perception tensor refuses by name
        let mut unread = tensors.clone();
        unread.push(("perception.extra.weight".to_string(), vec![2]));
        let dir5 = scratch("unread");
        write_checkpoint(&dir5, &unread, "BF16");
        assert!(matches!(
            Weights::load(&dir5, &c),
            Err(Error::UnreadTensor(name)) if name == "perception.extra.weight"
        ));

        // no perception tensor at all is NoAudioEncoder
        let dir6 = scratch("none");
        write_checkpoint(&dir6, &[("llm.weight".to_string(), vec![4])], "BF16");
        assert!(matches!(
            Weights::load(&dir6, &c),
            Err(Error::NoAudioEncoder)
        ));

        // non-perception tensors beside the perception ones are ignored
        let mut extra = tensors.clone();
        extra.push(("llm.weight".to_string(), vec![4]));
        let dir7 = scratch("extra");
        write_checkpoint(&dir7, &extra, "BF16");
        assert!(Weights::load(&dir7, &c).is_ok());

        for d in [dir, dir2, dir3, dir4, dir5, dir6, dir7] {
            let _ = std::fs::remove_dir_all(d);
        }
    }
}
