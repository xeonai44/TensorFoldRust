//! ERNIE 5.5's model folder opened for loading: config.json read, every shard
//! mapped, headers held to the weight map.
//!
//! Port of `zig/src/families/ernie5_5/load.zig` (65 lines) and its host tests
//! `load_test.zig` (109 lines, 3 tests). Upstream's `fixture.zig` (135 lines)
//! test-folder writer lives under `#[cfg(test)]` below; the tests share it.

use std::collections::HashMap;
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};

use tensorfold_core::checkpoint::{Checkpoint, CheckpointError};
use tensorfold_core::CheckpointOpenError;
use tensorfold_safetensors::Entry;

use crate::config::{self, Config};
use crate::names;

/// config.json's read limit, as Kolibri's.
pub const CONFIG_LIMIT: usize = 1 << 22;

/// Why opening a folder failed (upstream's inferred error union).
#[derive(Debug)]
pub enum Error {
    Io(PathBuf, std::io::Error),
    ConfigTooLarge(PathBuf),
    Config(config::Error),
    Open(CheckpointOpenError),
    Checkpoint(CheckpointError),
    Names(names::Error),
    WeightMap,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Io(path, e) => write!(f, "{}: {e}", path.display()),
            Error::ConfigTooLarge(path) => {
                write!(f, "{}: config.json is larger than its read limit", path.display())
            }
            Error::Config(e) => e.fmt(f),
            Error::Open(e) => e.fmt(f),
            Error::Checkpoint(e) => e.fmt(f),
            Error::Names(e) => e.fmt(f),
            Error::WeightMap => f.write_str("WeightMap"),
        }
    }
}

impl std::error::Error for Error {}

impl From<config::Error> for Error {
    fn from(e: config::Error) -> Error {
        Error::Config(e)
    }
}

impl From<CheckpointError> for Error {
    fn from(e: CheckpointError) -> Error {
        Error::Checkpoint(e)
    }
}

impl From<names::Error> for Error {
    fn from(e: names::Error) -> Error {
        Error::Names(e)
    }
}

fn read_limited(path: &Path) -> Result<Vec<u8>, Error> {
    let file = File::open(path).map_err(|e| Error::Io(path.to_path_buf(), e))?;
    let mut buf = Vec::new();
    file.take(CONFIG_LIMIT as u64 + 1)
        .read_to_end(&mut buf)
        .map_err(|e| Error::Io(path.to_path_buf(), e))?;
    if buf.len() > CONFIG_LIMIT {
        return Err(Error::ConfigTooLarge(path.to_path_buf()));
    }
    Ok(buf)
}

/// `dir`/config.json parsed; a refusal names the file and its key in the log.
///
/// Upstream: `load.zig:15  pub fn readConfig`.
///
/// # Errors
/// The file's read refusal, or the config parser's refusal after logging its
/// problem text beside the path.
pub fn read_config(dir: &Path) -> Result<Config, Error> {
    let path = dir.join("config.json");
    let bytes = read_limited(&path)?;
    let text = std::str::from_utf8(&bytes).map_err(|_| Error::Config(config::Error::BadConfig))?;
    let mut p = config::Problem::default();
    config::parse(text, &mut p).map_err(|e| {
        if !p.text().is_empty() {
            eprintln!("{}: {}", path.display(), p.text());
        }
        Error::Config(e)
    })
}

/// Every shard's header merged and held to the weight map.
///
/// Upstream: `load.zig:27  pub fn checkHeaders`.
///
/// # Errors
/// [`names::Error::DuplicateName`] across shards or
/// [`names::Error::WeightReportTooLarge`] from the report walk.
pub fn check_headers(c: &Config, ck: &Checkpoint) -> Result<names::Report, Error> {
    let mut all: HashMap<String, Entry> = HashMap::new();
    for shard in ck.shards() {
        let mut one: HashMap<String, Entry> = HashMap::with_capacity(shard.entries.len());
        for (name, entry) in shard.entries {
            one.insert(name.clone(), entry.clone());
        }
        names::merge(&mut all, &one)?;
    }
    Ok(names::check(c, &all)?)
}

/// A folder whose config parsed and whose tensors are exactly the weight
/// map's, mapped read-only.
///
/// Upstream: `load.zig:33  pub const Folder`.
#[derive(Debug)]
pub struct Folder {
    pub config: Config,
    pub ck: Checkpoint,
}

impl Folder {
    /// Upstream: `load.zig:37  Folder.close`.
    pub fn close(self) {
        self.ck.close();
    }
}

fn first(list: &[String]) -> &str {
    if list.is_empty() { "-" } else { &list[0] }
}

/// `dir` opened; a tensor missing, of another dtype or shape, or not in the
/// map refuses it, the first of each named.
///
/// Upstream: `load.zig:46  pub fn open`.
///
/// # Errors
/// The config read/parse, checkpoint open, header merge/check, or
/// [`Error::WeightMap`] when the header report is not clean.
pub fn open(dir: &Path) -> Result<Folder, Error> {
    let c = read_config(dir)?;
    let ck = Checkpoint::open(dir).map_err(Error::Open)?;
    let r = match check_headers(&c, &ck) {
        Ok(r) => r,
        Err(e) => {
            ck.close();
            return Err(e);
        }
    };
    if !r.clean() {
        eprintln!(
            "{}: {} missing (first {}), {} of another dtype or shape (first {}), {} not in the weight map (first {})",
            dir.display(),
            r.missing.len(),
            first(&r.missing),
            r.wrong.len(),
            first(&r.wrong),
            r.unknown.len(),
            first(&r.unknown),
        );
        ck.close();
        return Err(Error::WeightMap);
    }
    Ok(Folder { config: c, ck })
}

/// The test-folder writer of `fixture.zig`: `config.json` and
/// `model.safetensors` with every tensor on a 16-byte boundary, filled by
/// `synth.fill` or (for the decisive folder) the decisive fill.
///
/// Upstream: `fixture.zig:1-135`. The production image builder
/// `tensorfold_core::checkpoint_fixture` aligns only the data region's start,
/// while upstream `fixture.zig` aligns every tensor's offset to 16 bytes, so
/// this test-only writer builds the header directly to keep that parity.
#[cfg(test)]
pub(crate) mod fixture {
    use std::fmt::Write as _;
    use std::fs::File;
    use std::io::{BufWriter, Write as _};
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicU64, Ordering};

    use tensorfold_safetensors::DType;

    use crate::config::{parse, Problem};
    use crate::synth::{self, Spec};

    type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

    /// Where each tensor's bytes start, and the data region after the padded
    /// header: 16 bytes, as checkpoint_fixture's.
    const ALIGNMENT: u64 = 16;
    /// The bytes filled and written at a time, so a release-wide tensor never
    /// sits whole in memory.
    const CHUNK: usize = 1 << 20;

    fn tag(d: DType) -> Result<&'static str> {
        match d {
            DType::BF16 => Ok("BF16"),
            DType::F32 => Ok("F32"),
            DType::F8E4M3 => Ok("F8_E4M3"),
            DType::F8E8M0 => Ok("F8_E8M0"),
            DType::I8 => Ok("I8"),
            _ => Err(synth::RuleError::SynthDtype.into()),
        }
    }

    fn size(s: &Spec) -> u64 {
        let mut n = s.dtype.size() as u64;
        for d in &s.dims {
            n *= *d;
        }
        n
    }

    fn ldexp(x: f32, e: i32) -> f32 {
        // Exact for the fill's normal bf16 values and the -7/-10 scales.
        (f64::from(x) * 2f64.powi(e)) as f32
    }

    /// bf16 values times 2^e: exact on the bf16 grid away from its smallest
    /// exponents.
    ///
    /// Upstream: `fixture.zig:50  fn scaleBf16`.
    fn scale_bf16(out: &mut [u8], e: i32) {
        for pair in out.chunks_exact_mut(2) {
            let v = u16::from_le_bytes([pair[0], pair[1]]);
            let x = f32::from_bits(u32::from(v) << 16);
            let y = ldexp(x, e);
            pair.copy_from_slice(&((y.to_bits() >> 16) as u16).to_le_bytes());
        }
    }

    /// The head: row v the embedding's row v + 1 at 2^-10.
    ///
    /// Upstream: `fixture.zig:60  fn headFill`.
    fn head_fill(s: &Spec, start: u64, out: &mut [u8]) -> Result<()> {
        if s.dims.len() != 2 {
            return Err(synth::RuleError::SynthShape.into());
        }
        let rows = s.dims[0];
        let cols = s.dims[1];
        if out.len() % s.dtype.size() != 0 {
            return Err(synth::RuleError::SynthShape.into());
        }
        let mut e = start;
        let mut o = 0usize;
        while o < out.len() {
            let c = e % cols;
            let take = usize::try_from(cols - c)?.min((out.len() - o) / 2);
            let src = ((e / cols + 1) % rows) * cols + c;
            synth::fill(
                "model.embed_tokens.weight",
                s.dtype,
                &s.dims,
                src,
                &mut out[o..o + take * 2],
            )?;
            e += take as u64;
            o += take * 2;
        }
        scale_bf16(out, -10);
        Ok(())
    }

    /// Elements `start` .. of `s` in a checkpoint far from ties, `topk`
    /// experts a token.
    ///
    /// Upstream: `fixture.zig:35  fn decisiveFill`.
    fn decisive_fill(s: &Spec, topk: u32, start: u64, out: &mut [u8]) -> Result<()> {
        if s.name.ends_with("lm_head.multimax_ts") {
            out.fill(0);
            return Ok(());
        }
        if s.name.ends_with("lm_head.weight") {
            return head_fill(s, start, out);
        }
        synth::fill(&s.name, s.dtype, &s.dims, start, out)?;
        if s.name.ends_with(".gate.weight") || s.name.ends_with(".gate.weight_1") {
            scale_bf16(out, -7);
        } else if s.name.ends_with("e_score_correction_bias") {
            let experts = usize::try_from(s.dims[0])?;
            let half = experts / 2;
            let mut rest: f32 = 0.0;
            let mut level = vec![0f32; experts];
            for (e, slot) in level.iter_mut().enumerate() {
                let i = if e < half { 2 * e } else { 2 * (e - half) + 1 };
                *slot = if (i as u64) < u64::from(topk) {
                    (topk - i as u32) as f32
                } else {
                    rest -= 1.0;
                    rest
                };
            }
            if out.len() % 4 != 0 {
                return Err(synth::RuleError::SynthShape.into());
            }
            let vals = out.len() / 4;
            if start + vals as u64 > experts as u64 {
                return Err(synth::RuleError::SynthShape.into());
            }
            for (idx, chunk) in out.chunks_exact_mut(4).enumerate() {
                let v = level[start as usize + idx];
                chunk.copy_from_slice(&v.to_le_bytes());
            }
        }
        Ok(())
    }

    /// `dir`/`name` holding `specs` in order, header first; `synth.fill`'s
    /// bytes, or `decisive_fill`'s when `topk` is set.
    ///
    /// Upstream: `fixture.zig:78  pub fn writeTensors`.
    pub(crate) fn write_tensors(
        dir: &Path,
        name: &str,
        specs: &[Spec],
        topk: Option<u32>,
    ) -> Result<()> {
        let mut header = String::from("{");
        let mut at: u64 = 0;
        for (i, s) in specs.iter().enumerate() {
            at += (ALIGNMENT - at % ALIGNMENT) % ALIGNMENT;
            write!(
                header,
                "{}\"{}\":{{\"dtype\":\"{}\",\"shape\":[",
                if i == 0 { "" } else { "," },
                s.name,
                tag(s.dtype)?
            )?;
            for (j, d) in s.dims.iter().enumerate() {
                write!(header, "{}{d}", if j == 0 { "" } else { "," })?;
            }
            let end = at + size(s);
            write!(
                header,
                "],\"data_offsets\":[{},{}]}}",
                at, end
            )?;
            at = end;
        }
        header.push('}');
        let pad = (ALIGNMENT - (8 + header.len() as u64) % ALIGNMENT) % ALIGNMENT;
        for _ in 0..pad {
            header.push(' ');
        }
        let header_len = header.len() as u64;

        let file = File::create(dir.join(name))?;
        let mut out = BufWriter::new(file);
        out.write_all(&header_len.to_le_bytes())?;
        out.write_all(header.as_bytes())?;
        let mut buf = vec![0u8; CHUNK];
        let mut at: u64 = 0;
        for s in specs {
            let begin = at + (ALIGNMENT - at % ALIGNMENT) % ALIGNMENT;
            let gap = usize::try_from(begin - at)?;
            if gap > 0 {
                out.write_all(&buf[..gap])?;
            }
            let total = size(s);
            let mut done: u64 = 0;
            while done < total {
                let n = usize::try_from((total - done).min(CHUNK as u64))?;
                let start = done / s.dtype.size() as u64;
                if let Some(k) = topk {
                    decisive_fill(s, k, start, &mut buf[..n])?;
                } else {
                    synth::fill(&s.name, s.dtype, &s.dims, start, &mut buf[..n])?;
                }
                out.write_all(&buf[..n])?;
                done += n as u64;
            }
            at = begin + total;
        }
        out.flush()?;
        Ok(())
    }

    /// `dir`/config.json as `json` and `dir`/model.safetensors with the
    /// config's weight map, decisive or synth's alone.
    ///
    /// Upstream: `fixture.zig:123  pub fn write`.
    pub(crate) fn write(dir: &Path, json: &str, decisive: bool) -> Result<()> {
        let mut problem = Problem::default();
        let c = parse(json, &mut problem)?;
        std::fs::write(dir.join("config.json"), json)?;
        let specs = synth::specs(&c)?;
        write_tensors(
            dir,
            "model.safetensors",
            &specs,
            if decisive { Some(c.moe.topk) } else { None },
        )
    }

    /// A unique scratch folder removed on drop (upstream's `testing.tmpDir`).
    pub(crate) struct TempDir {
        pub(crate) path: PathBuf,
    }

    impl TempDir {
        pub(crate) fn new(tag: &str) -> TempDir {
            static NEXT: AtomicU64 = AtomicU64::new(1);
            let path = std::env::temp_dir().join(format!(
                "tf-ernie55-{tag}-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            let _ = std::fs::remove_dir_all(&path);
            std::fs::create_dir_all(&path).expect("temp dir");
            TempDir { path }
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.path);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{parse, Problem};
    use crate::config_edit::{edited, SMALL};
    use crate::load::fixture;
    use crate::synth::{self, Spec};
    use tensorfold_safetensors::DType;

    fn dims_u64(shape: &[usize]) -> Vec<u64> {
        shape.iter().map(|&d| d as u64).collect()
    }

    fn expect_fill(ck: &Checkpoint, name: &str) {
        let got = ck.get(name).expect("tensor");
        let mut want = vec![0u8; got.data.len()];
        synth::fill(name, got.dtype, &dims_u64(got.shape), 0, &mut want).expect("fill");
        assert_eq!(want, got.data, "{name}");
    }

    fn bf16s(bytes: &[u8]) -> Vec<f32> {
        bytes
            .chunks_exact(2)
            .map(|b| {
                let bits = u16::from_le_bytes([b[0], b[1]]);
                f32::from_bits(u32::from(bits) << 16)
            })
            .collect()
    }

    fn ldexp(x: f32, e: i32) -> f32 {
        // Exact for the fill's normal bf16 values.
        (f64::from(x) * 2f64.powi(e)) as f32
    }

    /// Mirrors `load_test.zig:23  test "a written folder opens to exactly the weight map, every tensor on 16 bytes and the fill's bytes"`.
    #[test]
    fn a_written_folder_opens_to_exactly_the_weight_map_every_tensor_on_16_bytes_and_the_fills_bytes() {
        let tmp = fixture::TempDir::new("load-open");
        let json = edited(SMALL).expect("edited");
        fixture::write(&tmp.path, &json, false).expect("fixture");
        let f = open(&tmp.path).expect("open");
        assert_eq!(4, f.config.layers);
        let mut p = Problem::default();
        let c = parse(&json, &mut p).expect("parse");
        let specs = synth::specs(&c).expect("specs");
        let shards: Vec<_> = f.ck.shards().collect();
        assert_eq!(1, shards.len());
        assert_eq!(specs.len(), shards[0].entries.len());
        for (_, e) in shards[0].entries {
            assert_eq!(0, e.start % 16);
        }
        let sampled = [
            specs[0].name.as_str(),
            "model.layers.1.self_attn.core_attention.indexer.wq_b.weight",
            "model.layers.3.block_sparse_moe.experts.7.w2.weight_scale_inv",
            specs[specs.len() - 1].name.as_str(),
        ];
        for n in sampled {
            expect_fill(&f.ck, n);
        }
        f.close();
    }

    /// Mirrors `load_test.zig:48  test "a tensor missing, of another dtype or shape, or not in the map is named by the header check"`.
    #[test]
    fn a_tensor_missing_of_another_dtype_or_shape_or_not_in_the_map_is_named_by_the_header_check() {
        let tmp = fixture::TempDir::new("load-faults");
        let json = edited(SMALL).expect("edited");
        let mut p = Problem::default();
        let c = parse(&json, &mut p).expect("parse");
        let mut specs: Vec<Spec> = Vec::new();
        for mut s in synth::specs(&c).expect("specs") {
            if s.name == "model.norm.weight" {
                continue; // missing
            }
            if s.name == "model.layers.0.input_layernorm.weight" {
                s.dtype = DType::F32; // another dtype
            }
            if s.name == "model.layers.2.post_attention_layernorm.weight" {
                s.dims = vec![65]; // another shape
            }
            specs.push(s);
        }
        specs.push(Spec {
            name: "model.layers.0.extra.weight".to_string(),
            dtype: DType::BF16,
            dims: vec![4],
        }); // not in the map
        std::fs::write(tmp.path.join("config.json"), &json).expect("config");
        fixture::write_tensors(&tmp.path, "model.safetensors", &specs, None).expect("tensors");
        let ck = Checkpoint::open(&tmp.path).expect("open checkpoint");
        let r = check_headers(&c, &ck).expect("headers");
        assert!(!r.clean());
        assert_eq!(vec!["model.norm.weight".to_string()], r.missing);
        assert_eq!(2, r.wrong.len());
        assert_eq!("model.layers.0.input_layernorm.weight", r.wrong[0]);
        assert_eq!("model.layers.2.post_attention_layernorm.weight", r.wrong[1]);
        assert_eq!(vec!["model.layers.0.extra.weight".to_string()], r.unknown);
        ck.close();
    }

    /// Mirrors `load_test.zig:85  test "a decisive folder: MultiMax the identity, the head the embedding a row on at 2^-10, routers 2^-7, biases ranked"`.
    #[test]
    fn a_decisive_folder_has_multimax_the_identity_head_the_embedding_row_on_routers_scaled_and_biases_ranked()
    {
        let tmp = fixture::TempDir::new("load-decisive");
        let json = edited(SMALL).expect("edited");
        fixture::write(&tmp.path, &json, true).expect("fixture");
        let f = open(&tmp.path).expect("open");
        for &b in f.ck.get("model.lm_head.multimax_ts").expect("ts").data {
            assert_eq!(0u8, b);
        }
        let embed = bf16s(f.ck.get("model.embed_tokens.weight").expect("embed").data);
        let head = bf16s(f.ck.get("lm_head.weight").expect("head").data);
        let hidden = f.config.hidden as usize;
        let vocab = f.config.vocab as usize;
        for v in 0..vocab {
            for c in 0..hidden {
                assert_eq!(
                    ldexp(embed[((v + 1) % vocab) * hidden + c], -10),
                    head[v * hidden + c],
                    "v={v} c={c}"
                );
            }
        }
        expect_fill(&f.ck, "model.layers.1.self_attn.q_a_proj.weight");
        expect_fill(
            &f.ck,
            "model.layers.2.self_attn.core_attention.compressor.linear_wgate.weight",
        );
        let gate = f.ck.get("model.layers.1.block_sparse_moe.gate.weight_1").expect("gate");
        let mut plain = vec![0u8; gate.data.len()];
        synth::fill(
            "model.layers.1.block_sparse_moe.gate.weight_1",
            gate.dtype,
            &dims_u64(gate.shape),
            0,
            &mut plain,
        )
        .expect("fill");
        for (got, want) in bf16s(gate.data).iter().zip(bf16s(&plain).iter()) {
            assert_eq!(ldexp(*want, -7), *got);
        }
        let bias_bytes = f
            .ck
            .get("model.layers.3.block_sparse_moe.e_score_correction_bias")
            .expect("bias")
            .data;
        let bias: Vec<f32> = bias_bytes
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect();
        assert_eq!(vec![2.0, -1.0, -2.0, -3.0, 1.0, -4.0, -5.0, -6.0], bias);
        f.close();
    }
}
