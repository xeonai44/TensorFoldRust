//! Host pack validation extending [`crate::exl3_config`] for single-Mac Metal
//! EXL3 packs (no GPU).
//!
//! Port of `zig/src/families/inkling2/exl3_pack.zig` (530 lines) and its
//! host walks `exl3_pack_test.zig` (459 lines, 6 tests).
//!
//! Labelled adaptations:
//! - The Zig arena/`std.Io` interfaces become ordinary owned `Vec`/`String`
//!   fields and `std::fs` / `std::path::Path`.
//! - Safetensors header parsing/validation reuses the ported
//!   `tensorfold_core::safetensors::{header_size, parse_header}` (the crate's
//!   local `nvfp4_dense::DType` gained `I32` for the scalar `mul1` markers and
//!   maps the supported dtypes from that parser).
//! - The in-memory synthetic pack builder in the tests is a faithful port of
//!   `exl3_pack_test.zig`'s `writeSafetensors`/`buildTinyPack` with a safe
//!   `TempDir` guard instead of `std.testing.tmpDir`.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

use crate::config::{self, Quant};
use crate::exl3_config;
use crate::names;
use crate::nvfp4_dense::{DType, HeaderEntry};

/// Upstream: `exl3_pack.zig:10  pub const format_id`.
pub const FORMAT_ID: &str = exl3_config::FORMAT;
/// Upstream: `exl3_pack.zig:11  pub const min_bits`.
pub const MIN_BITS: u8 = 2;
/// Upstream: `exl3_pack.zig:12  pub const max_bits`.
pub const MAX_BITS: u8 = 4;

/// Upstream: `exl3_pack.zig:14  pub const Layout`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Layout {
    SingleDense,
    SplitDense,
}

/// Upstream: `exl3_pack.zig:16  pub const Options`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Options<'a> {
    pub vision: bool,
    pub cfg: bool,
    pub loops: Option<u32>,
    pub precision: Option<&'a str>,
}

/// Upstream: `exl3_pack.zig:23  pub const Batch`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Batch {
    pub start: u32,
    pub end: u32,
    pub file: String,
    pub bytes: u64,
}

/// Upstream: `exl3_pack.zig:30  pub const LayerManifest`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LayerManifest {
    pub layer: u32,
    pub batches: Vec<Batch>,
    pub k_by_expert: Option<Vec<u8>>,
}

/// Upstream: `exl3_pack.zig:36  pub const Manifest`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Manifest {
    pub layers: Vec<LayerManifest>,
}

/// Upstream: `exl3_pack.zig:45  pub const Summary`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Summary {
    pub layout: Layout,
    pub layers: u32,
    pub experts: u32,
    pub dense_tensors: usize,
    pub expert_shards: usize,
    pub width_counts: [u64; MAX_BITS as usize + 1],
    pub dense_bytes: u64,
    pub expert_bytes: u64,
    pub has_mtp: bool,
    pub mtp_bytes: u64,
}

/// The pack validator's refusals (upstream's inferred error set plus the
/// shared config/names errors and I/O).
#[derive(Debug)]
pub enum Error {
    UnsupportedQuant,
    NotInkling2Small,
    UnsupportedInkling2Geometry,
    UnsupportedInkling2Constants,
    UnsupportedPack,
    BadManifest,
    UnsupportedFormat,
    IncompletePack,
    UnsafePath,
    DuplicateExpert,
    MissingExpert,
    UnsupportedWidth,
    WidthMismatch,
    MissingTensor,
    WrongTensor,
    UnsupportedCodebook,
    BadSafetensors,
    ShardSizeMismatch,
    UnexpectedTensor,
    AmbiguousLayout,
    MissingManifest,
    BadDenseWeights,
    UnexpectedMtp,
    BadMtpWeights,
    PrecisionCount(plan::PrecisionCount),
    Config(config::Error),
    Names(names::Error),
    Io(std::io::Error),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::UnsupportedQuant => f.write_str("UnsupportedQuant"),
            Error::NotInkling2Small => f.write_str("NotInkling2Small"),
            Error::UnsupportedInkling2Geometry => f.write_str("UnsupportedInkling2Geometry"),
            Error::UnsupportedInkling2Constants => f.write_str("UnsupportedInkling2Constants"),
            Error::UnsupportedPack => f.write_str("UnsupportedPack"),
            Error::BadManifest => f.write_str("BadManifest"),
            Error::UnsupportedFormat => f.write_str("UnsupportedFormat"),
            Error::IncompletePack => f.write_str("IncompletePack"),
            Error::UnsafePath => f.write_str("UnsafePath"),
            Error::DuplicateExpert => f.write_str("DuplicateExpert"),
            Error::MissingExpert => f.write_str("MissingExpert"),
            Error::UnsupportedWidth => f.write_str("UnsupportedWidth"),
            Error::WidthMismatch => f.write_str("WidthMismatch"),
            Error::MissingTensor => f.write_str("MissingTensor"),
            Error::WrongTensor => f.write_str("WrongTensor"),
            Error::UnsupportedCodebook => f.write_str("UnsupportedCodebook"),
            Error::BadSafetensors => f.write_str("BadSafetensors"),
            Error::ShardSizeMismatch => f.write_str("ShardSizeMismatch"),
            Error::UnexpectedTensor => f.write_str("UnexpectedTensor"),
            Error::AmbiguousLayout => f.write_str("AmbiguousLayout"),
            Error::MissingManifest => f.write_str("MissingManifest"),
            Error::BadDenseWeights => f.write_str("BadDenseWeights"),
            Error::UnexpectedMtp => f.write_str("UnexpectedMtp"),
            Error::BadMtpWeights => f.write_str("BadMtpWeights"),
            Error::PrecisionCount(_) => f.write_str("PrecisionCount"),
            Error::Config(e) => e.fmt(f),
            Error::Names(e) => e.fmt(f),
            Error::Io(e) => e.fmt(f),
        }
    }
}

impl std::error::Error for Error {}

impl From<config::Error> for Error {
    fn from(e: config::Error) -> Self {
        Error::Config(e)
    }
}

impl From<names::Error> for Error {
    fn from(e: names::Error) -> Self {
        Error::Names(e)
    }
}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Error::Io(e)
    }
}

use crate::plan;

/// Serve-option refusals for text-only Inkling 2 Small EXL3 packs.
///
/// Upstream: `exl3_pack.zig:59  pub fn refusal`.
#[must_use]
pub fn refusal(o: Options<'_>) -> Option<&'static str> {
    if o.vision {
        return Some("inkling2 EXL3 pack is text-only; serve without --vision");
    }
    if o.cfg {
        return Some("inkling2 EXL3 pack: classifier-free guidance is unsupported");
    }
    if o.loops.is_some() {
        return Some("inkling2 Small has no core loop; serve without --loops");
    }
    if o.precision.is_some() {
        return Some(
            "inkling2 EXL3 pack precision is fixed to stored EXL3 mul1 experts and BF16 dense weights; serve without --precision",
        );
    }
    None
}

/// Exact non-looped Inkling 2 Small geometry and constants admitted for Metal
/// EXL3 serving.
///
/// Upstream: `exl3_pack.zig:68  pub fn admitSmallConfig`.
///
/// # Errors
/// The named refusal, with its sentence in `why`.
pub fn admit_small_config(c: &config::Config, why: &mut config::Why) -> Result<(), Error> {
    if c.quant != Quant::Exl3KortexaV1 {
        why.set(format!(
            "inkling2 Small EXL3 requires quantization_config format {FORMAT_ID}"
        ));
        return Err(Error::UnsupportedQuant);
    }
    let t = &c.text;
    if t.loop_.is_some() {
        why.set("inkling2 Small EXL3 expects a non-looped checkpoint (loop_config must be absent)");
        return Err(Error::NotInkling2Small);
    }
    if t.hidden as usize != exl3_config::HIDDEN
        || t.layers as usize != exl3_config::LAYERS
        || t.vocab as usize != exl3_config::VOCAB
        || t.unpadded_vocab as usize != exl3_config::VOCABULARY
        || t.window as usize != exl3_config::LOCAL_WINDOW
        || t.d_rel != config::D_REL
        || t.rel_extent as usize != exl3_config::LOCAL_WINDOW
        || (t.log_floor != 8192 && t.log_floor != 128000)
        || t.block as usize != exl3_config::BLOCK_SIZE
        || t.experts as usize != exl3_config::EXPERTS
        || t.topk as usize != exl3_config::TOPK
        || t.expert_inter as usize != exl3_config::INTERMEDIATE
        || t.max_context as usize != exl3_config::MAXIMUM_CONTEXT
    {
        why.set("inkling2 Small EXL3 geometry mismatch: expected 48 layers, hidden 4608, 384 experts, inter 2304");
        return Err(Error::UnsupportedInkling2Geometry);
    }
    for h in [t.local, t.global] {
        if h.q != 48 || h.kv != 8 || h.dim != config::HEAD_DIM {
            why.set("inkling2 Small EXL3 expects 48 query heads, 8 KV heads, head_dim 128");
            return Err(Error::UnsupportedInkling2Geometry);
        }
    }
    if t.eps != 1e-6_f32
        || t.log_alpha != 0.1_f32
        || t.qk_clip != 22.627_417_f32
        || t.rel_clip != 8.0_f32
        || t.route_scale != 8.0_f32
        || t.gate_cap != 4.0_f32
        || t.up_cap != 25.0_f32
        || t.logit_cap != 30.0_f32
    {
        why.set("inkling2 Small EXL3 constants differ from the published checkpoint");
        return Err(Error::UnsupportedInkling2Constants);
    }
    exl3_config::layer_plan(c).map_err(Error::PrecisionCount)?;
    Ok(())
}

fn clean_relative_path(path: &str) -> bool {
    if path.is_empty() || path.starts_with('/') || path.starts_with('\\') {
        return false;
    }
    if path.contains(['\\', ':', '\0']) {
        return false;
    }
    path.split('/')
        .all(|part| !part.is_empty() && part != "." && part != "..")
}

fn json_string<'a>(
    o: &'a serde_json::Map<String, serde_json::Value>,
    key: &str,
) -> Option<&'a str> {
    o.get(key).and_then(|v| v.as_str())
}

fn json_u32(o: &serde_json::Map<String, serde_json::Value>, key: &str) -> Option<u32> {
    let v = o.get(key)?;
    let n = v.as_u64()?;
    u32::try_from(n).ok()
}

fn json_u64(o: &serde_json::Map<String, serde_json::Value>, key: &str) -> Option<u64> {
    o.get(key)?.as_u64()
}

/// Parse and validate a `kortexa-inkling2-exl3-v1` `checkpoint.json`
/// manifest against `text`.
///
/// Upstream: `exl3_pack.zig:132  pub fn parseManifest`.
///
/// # Errors
/// The named refusal, with its sentence in `why`.
pub fn parse_manifest(
    json: &[u8],
    text: &config::Text,
    why: &mut config::Why,
) -> Result<Manifest, Error> {
    if text.loop_.is_some() {
        why.set("EXL3 pack manifest is refused for looped checkpoints");
        return Err(Error::UnsupportedPack);
    }
    if text.hidden % 16 != 0 || text.expert_inter % 16 != 0 {
        why.set("EXL3 pack requires hidden_size and intermediate_size divisible by 16");
        return Err(Error::BadManifest);
    }
    let doc: serde_json::Value = match serde_json::from_slice(json) {
        Ok(doc) => doc,
        Err(_) => {
            why.set("checkpoint.json is not valid JSON");
            return Err(Error::BadManifest);
        }
    };
    let Some(root) = doc.as_object() else {
        why.set("checkpoint.json root must be a JSON object");
        return Err(Error::BadManifest);
    };
    let fmt = json_string(root, "format").unwrap_or("");
    if fmt != FORMAT_ID {
        why.set(format!("checkpoint.json format must be {FORMAT_ID}"));
        return Err(Error::UnsupportedFormat);
    }
    let status = json_string(root, "status").unwrap_or("");
    if status != "complete" {
        why.set("checkpoint.json status is not complete");
        return Err(Error::IncompletePack);
    }
    let Some(layers_val) = root.get("layers") else {
        why.set("checkpoint.json has no layers object");
        return Err(Error::BadManifest);
    };
    let Some(layers_obj) = layers_val.as_object() else {
        why.set("checkpoint.json layers must be an object keyed by layer index");
        return Err(Error::BadManifest);
    };
    if layers_obj.len() != text.layers as usize {
        why.set(format!(
            "checkpoint.json layers count {} does not match config layers {}",
            layers_obj.len(),
            text.layers
        ));
        return Err(Error::BadManifest);
    }

    let mut out_layers = Vec::with_capacity(text.layers as usize);
    let mut covered = vec![false; text.experts as usize];
    for li in 0..text.layers as usize {
        let key = li.to_string();
        let Some(lv) = layers_obj.get(&key) else {
            why.set(format!("checkpoint.json is missing layer {li}"));
            return Err(Error::BadManifest);
        };
        let Some(lo) = lv.as_object() else {
            why.set(format!("checkpoint.json layer {li} must be an object"));
            return Err(Error::BadManifest);
        };
        if let Some(sv) = lo.get("status") {
            if sv.as_str() != Some("complete") {
                why.set(format!("checkpoint.json layer {li} status is not complete"));
                return Err(Error::IncompletePack);
            }
        }
        let Some(batches_val) = lo.get("batches") else {
            why.set(format!("checkpoint.json layer {li} has no batches array"));
            return Err(Error::BadManifest);
        };
        let Some(batches_arr) = batches_val.as_array().filter(|a| !a.is_empty()) else {
            why.set(format!(
                "checkpoint.json layer {li} batches must be a nonempty array"
            ));
            return Err(Error::BadManifest);
        };

        covered.fill(false);
        let mut batches = Vec::with_capacity(batches_arr.len());
        for (bi, bv) in batches_arr.iter().enumerate() {
            let Some(bo) = bv.as_object() else {
                why.set(format!(
                    "checkpoint.json layer {li} batch {bi} must be an object"
                ));
                return Err(Error::BadManifest);
            };
            let Some(start) = json_u32(bo, "start") else {
                why.set(format!(
                    "checkpoint.json layer {li} batch {bi} has invalid start"
                ));
                return Err(Error::BadManifest);
            };
            let Some(end) = json_u32(bo, "end") else {
                why.set(format!(
                    "checkpoint.json layer {li} batch {bi} has invalid end"
                ));
                return Err(Error::BadManifest);
            };
            if start >= end || end > text.experts {
                why.set(format!(
                    "checkpoint.json layer {li} batch {bi} range {start}..{end} is out of bounds"
                ));
                return Err(Error::BadManifest);
            }
            let file = json_string(bo, "file").unwrap_or("");
            if !clean_relative_path(file) {
                why.set(format!(
                    "checkpoint.json layer {li} batch {bi} has unsafe or empty file path"
                ));
                return Err(Error::UnsafePath);
            }
            let bytes = json_u64(bo, "bytes").unwrap_or(0);
            if bytes == 0 {
                why.set(format!(
                    "checkpoint.json layer {li} batch {bi} must declare positive bytes"
                ));
                return Err(Error::BadManifest);
            }
            for e in start..end {
                let slot = &mut covered[e as usize];
                if *slot {
                    why.set(format!(
                        "checkpoint.json layer {li} expert {e} is covered more than once"
                    ));
                    return Err(Error::DuplicateExpert);
                }
                *slot = true;
            }
            batches.push(Batch {
                start,
                end,
                file: file.to_owned(),
                bytes,
            });
        }
        for (e, ok) in covered.iter().enumerate() {
            if !ok {
                why.set(format!("checkpoint.json layer {li} is missing expert {e}"));
                return Err(Error::MissingExpert);
            }
        }

        let k_by_expert = if let Some(kv) = lo.get("K_by_expert") {
            let Some(items) = kv.as_array().filter(|a| a.len() == text.experts as usize) else {
                why.set(format!(
                    "checkpoint.json layer {li} K_by_expert length does not match experts"
                ));
                return Err(Error::BadManifest);
            };
            let mut ks = Vec::with_capacity(text.experts as usize);
            for (e, item) in items.iter().enumerate() {
                let Some(n) = item.as_i64() else {
                    why.set(format!(
                        "checkpoint.json layer {li} expert {e} declares unsupported bit width"
                    ));
                    return Err(Error::UnsupportedWidth);
                };
                if n < i64::from(MIN_BITS) || n > i64::from(MAX_BITS) {
                    why.set(format!(
                        "checkpoint.json layer {li} expert {e} declares unsupported bit width"
                    ));
                    return Err(Error::UnsupportedWidth);
                }
                ks.push(n as u8);
            }
            Some(ks)
        } else {
            None
        };
        out_layers.push(LayerManifest {
            layer: li as u32,
            batches,
            k_by_expert,
        });
    }
    Ok(Manifest { layers: out_layers })
}

fn file_exists(path: &Path) -> Result<bool, Error> {
    match File::open(path) {
        Ok(file) => {
            drop(file);
            Ok(true)
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(e) => Err(Error::Io(e)),
    }
}

struct OpenedHeader {
    header: names::Header,
    header_len: usize,
    file_size: u64,
}

fn local_dtype(dtype: tensorfold_core::safetensors::DType) -> Option<DType> {
    use tensorfold_core::safetensors::DType as S;
    match dtype {
        S::U8 => Some(DType::U8),
        S::F32 => Some(DType::F32),
        S::F8E4M3 => Some(DType::F8E4M3),
        S::BF16 => Some(DType::BF16),
        S::I16 => Some(DType::I16),
        S::F16 => Some(DType::F16),
        S::I32 => Some(DType::I32),
        _ => None,
    }
}

fn read_safetensors_header(path: &Path) -> Result<OpenedHeader, Error> {
    let mut f = File::open(path)?;
    let size = f.metadata()?.len();
    let size_usize = usize::try_from(size).map_err(|_| Error::BadSafetensors)?;
    let mut prefix = [0u8; 8];
    f.read_exact(&mut prefix)
        .map_err(|_| Error::BadSafetensors)?;
    let hlen = tensorfold_core::safetensors::header_size(u64::from_le_bytes(prefix), size)
        .map_err(|_| Error::BadSafetensors)?;
    let mut json = vec![0u8; hlen];
    f.read_exact(&mut json).map_err(|_| Error::BadSafetensors)?;
    let data_len = size_usize
        .checked_sub(8 + hlen)
        .ok_or(Error::BadSafetensors)?;
    let text = std::str::from_utf8(&json).map_err(|_| Error::BadSafetensors)?;
    let parsed = tensorfold_core::safetensors::parse_header(text, data_len)
        .map_err(|_| Error::BadSafetensors)?;
    let mut header = names::Header::new();
    for (name, e) in parsed {
        let dtype = local_dtype(e.dtype).ok_or(Error::BadSafetensors)?;
        header.insert(
            name,
            HeaderEntry {
                dtype,
                rank: e.shape.len(),
                shape: e.shape,
                begin: e.start as u64,
                end: e.end as u64,
            },
        );
    }
    Ok(OpenedHeader {
        header,
        header_len: hlen,
        file_size: size,
    })
}

fn expect_scale(
    hdr: &names::Header,
    name: &str,
    dim: usize,
    why: &mut config::Why,
) -> Result<(), Error> {
    let Some(e) = hdr.get(name) else {
        why.set(format!("expert shard is missing {name}"));
        return Err(Error::MissingTensor);
    };
    if e.dtype != DType::F16 || e.rank != 1 || e.shape[0] != dim {
        why.set(format!(
            "expert shard scale {name} has unexpected dtype or shape"
        ));
        return Err(Error::WrongTensor);
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn validate_projection(
    file: &mut File,
    data_offset: u64,
    hdr: &names::Header,
    expert: u32,
    proj: &str,
    k: usize,
    n: usize,
    declared_bits: Option<u8>,
    why: &mut config::Why,
) -> Result<u8, Error> {
    let t_name = format!("experts.{expert}.{proj}.trellis");
    let Some(te) = hdr.get(&t_name) else {
        why.set(format!("expert shard is missing {t_name}"));
        return Err(Error::MissingTensor);
    };
    if te.dtype != DType::I16 || te.rank != 3 || te.shape[0] != k / 16 || te.shape[1] != n / 16 {
        why.set(format!(
            "expert trellis {t_name} has unexpected dtype or shape"
        ));
        return Err(Error::WrongTensor);
    }
    if te.shape[2] == 0 || te.shape[2] % 16 != 0 {
        why.set(format!(
            "expert trellis {t_name} last dim must be 16 * bits (whole widths 2..4)"
        ));
        return Err(Error::UnsupportedWidth);
    }
    let bits_usize = te.shape[2] / 16;
    if bits_usize < MIN_BITS as usize || bits_usize > MAX_BITS as usize {
        why.set(format!(
            "expert trellis {t_name} width {bits_usize} is outside 2..4 bits"
        ));
        return Err(Error::UnsupportedWidth);
    }
    let bits = bits_usize as u8;
    let width = tensorfold_core::exl3_format::Width {
        halves: u16::from(bits) * 2,
    };
    if width.tile_words() != te.shape[2] {
        return Err(Error::UnsupportedWidth);
    }
    if let Some(want) = declared_bits {
        if want != bits {
            why.set(format!(
                "expert {expert} {proj} width {bits} disagrees with manifest K_by_expert {want}"
            ));
            return Err(Error::WidthMismatch);
        }
    }

    let su_name = format!("experts.{expert}.{proj}.suh");
    expect_scale(hdr, &su_name, k, why)?;
    let sv_name = format!("experts.{expert}.{proj}.svh");
    expect_scale(hdr, &sv_name, n, why)?;

    let m_name = format!("experts.{expert}.{proj}.mul1");
    let Some(me) = hdr.get(&m_name) else {
        why.set(format!(
            "expert shard is missing mul1 codebook marker {m_name}"
        ));
        return Err(Error::UnsupportedCodebook);
    };
    if me.dtype != DType::I32 || me.rank != 0 || me.end - me.begin != 4 {
        why.set(format!("expert marker {m_name} must be a scalar I32"));
        return Err(Error::UnsupportedCodebook);
    }
    let mut raw = [0u8; 4];
    file.seek(SeekFrom::Start(data_offset + me.begin))
        .map_err(|_| Error::BadSafetensors)?;
    file.read_exact(&mut raw)
        .map_err(|_| Error::BadSafetensors)?;
    let marker = u32::from_le_bytes(raw);
    if marker != tensorfold_core::exl3_format::MUL1_MUL {
        why.set(format!(
            "expert marker {m_name} has value 0x{marker:x}, expected mul1 (0x{:x})",
            tensorfold_core::exl3_format::MUL1_MUL
        ));
        return Err(Error::UnsupportedCodebook);
    }
    Ok(bits)
}

fn validate_expert_shard(
    path: &Path,
    batch: &Batch,
    text: &config::Text,
    k_by_expert: Option<&[u8]>,
    width_counts: &mut [u64; MAX_BITS as usize + 1],
    why: &mut config::Why,
) -> Result<u64, Error> {
    let opened = read_safetensors_header(path)?;
    if opened.file_size != batch.bytes {
        why.set(format!(
            "expert shard {} size {} does not match manifest bytes {}",
            batch.file, opened.file_size, batch.bytes
        ));
        return Err(Error::ShardSizeMismatch);
    }
    let expected_count = (batch.end - batch.start) as usize * 8;
    if opened.header.len() != expected_count {
        why.set(format!(
            "expert shard {} has {} tensors, expected {expected_count}",
            batch.file,
            opened.header.len()
        ));
        return Err(Error::UnexpectedTensor);
    }
    let mut f = File::open(path)?;
    let data_off = 8 + opened.header_len as u64;
    let h = text.hidden as usize;
    let m = text.expert_inter as usize;
    for e_usize in batch.start..batch.end {
        let e = e_usize;
        let want = k_by_expert.map(|ks| ks[e as usize]);
        let b13 = validate_projection(
            &mut f,
            data_off,
            &opened.header,
            e,
            "w13",
            h,
            2 * m,
            want,
            why,
        )?;
        let b2 = validate_projection(&mut f, data_off, &opened.header, e, "w2", m, h, want, why)?;
        width_counts[b13 as usize] += 1;
        width_counts[b2 as usize] += 1;
    }
    Ok(opened.file_size)
}

/// Inspect and validate an on-disk `kortexa-inkling2-exl3-v1` pack directory
/// without loading weight data.
///
/// Upstream: `exl3_pack.zig:418  pub fn inspectDir`.
///
/// # Errors
/// The named refusal, with its sentence in `why`.
pub fn inspect_dir(dir: &Path, why: &mut config::Why) -> Result<Summary, Error> {
    let single_manifest = dir.join("experts").join("checkpoint.json");
    let split_manifest = dir.join("checkpoint.json");
    let has_single = file_exists(&single_manifest)?;
    let has_split = file_exists(&split_manifest)?;
    if has_single && has_split {
        why.set("pack directory has both checkpoint.json and experts/checkpoint.json");
        return Err(Error::AmbiguousLayout);
    }
    if !has_single && !has_split {
        why.set("pack directory has neither checkpoint.json nor experts/checkpoint.json");
        return Err(Error::MissingManifest);
    }
    let layout = if has_single {
        Layout::SingleDense
    } else {
        Layout::SplitDense
    };
    let cfg_path = if layout == Layout::SingleDense {
        dir.join("config.json")
    } else {
        dir.join("auxiliary").join("config.json")
    };
    let cfg_json = std::fs::read(&cfg_path)?;
    if cfg_json.len() > (1 << 24) {
        return Err(Error::Io(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "config.json exceeds 16 MiB",
        )));
    }
    let parsed_cfg = config::parse(&cfg_json, why)?;
    if parsed_cfg.quant != Quant::Exl3KortexaV1 {
        why.set(format!(
            "EXL3 pack config.json must declare quantization_config format {FORMAT_ID}"
        ));
        return Err(Error::UnsupportedQuant);
    }
    if parsed_cfg.text.loop_.is_some() {
        why.set("EXL3 pack requires a non-looped Inkling 2 checkpoint");
        return Err(Error::UnsupportedPack);
    }

    let manifest_path = if layout == Layout::SingleDense {
        single_manifest
    } else {
        split_manifest
    };
    let manifest_json = std::fs::read(&manifest_path)?;
    if manifest_json.len() > (64 << 20) {
        return Err(Error::Io(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "checkpoint.json exceeds 64 MiB",
        )));
    }
    let manifest = parse_manifest(&manifest_json, &parsed_cfg.text, why)?;

    let mut dense_header = names::Header::new();
    let mut dense_bytes: u64 = 0;
    if layout == Layout::SingleDense {
        let dense_path = dir.join("model-dense.safetensors");
        let opened = read_safetensors_header(&dense_path)?;
        dense_header = opened.header;
        dense_bytes = opened.file_size;
    } else {
        let global_path = dir.join("dense").join("global.safetensors");
        let g_open = read_safetensors_header(&global_path)?;
        names::merge(&mut dense_header, &g_open.header)?;
        dense_bytes += g_open.file_size;
        for li in 0..parsed_cfg.text.layers {
            let fname = format!("layer-{li:02}.safetensors");
            let lpath = dir.join("dense").join(fname);
            let l_open = read_safetensors_header(&lpath)?;
            names::merge(&mut dense_header, &l_open.header)?;
            dense_bytes += l_open.file_size;
        }
    }
    let dense_report = names::check(&parsed_cfg, &dense_header, names::File::DenseText)?;
    if !dense_report.clean() {
        why.set(format!(
            "dense text weights failed validation: {} missing, {} wrong, {} unknown",
            dense_report.missing.len(),
            dense_report.wrong.len(),
            dense_report.unknown.len()
        ));
        return Err(Error::BadDenseWeights);
    }

    let expert_root = if layout == Layout::SingleDense {
        dir.join("experts")
    } else {
        dir.to_path_buf()
    };
    let mut summary = Summary {
        layout,
        layers: parsed_cfg.text.layers,
        experts: parsed_cfg.text.experts,
        dense_tensors: dense_report.expected,
        expert_shards: 0,
        width_counts: [0; MAX_BITS as usize + 1],
        dense_bytes,
        expert_bytes: 0,
        has_mtp: false,
        mtp_bytes: 0,
    };
    for lm in &manifest.layers {
        for batch in &lm.batches {
            let spath = expert_root.join(&batch.file);
            summary.expert_bytes += validate_expert_shard(
                &spath,
                batch,
                &parsed_cfg.text,
                lm.k_by_expert.as_deref(),
                &mut summary.width_counts,
                why,
            )?;
            summary.expert_shards += 1;
        }
    }

    let mtp_path = if layout == Layout::SingleDense {
        dir.join("mtp.safetensors")
    } else {
        dir.join("auxiliary").join("mtp.safetensors")
    };
    if file_exists(&mtp_path)? {
        if parsed_cfg.mtp.is_none() {
            why.set("mtp.safetensors is present but config.json has no mtp_config");
            return Err(Error::UnexpectedMtp);
        }
        let m_open = read_safetensors_header(&mtp_path)?;
        let m_report = names::check(&parsed_cfg, &m_open.header, names::File::Mtp)?;
        if !m_report.clean() {
            why.set(format!(
                "mtp.safetensors failed validation: {} missing, {} wrong, {} unknown",
                m_report.missing.len(),
                m_report.wrong.len(),
                m_report.unknown.len()
            ));
            return Err(Error::BadMtpWeights);
        }
        summary.has_mtp = true;
        summary.mtp_bytes = m_open.file_size;
    }
    Ok(summary)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    const REAL: &[u8] = include_bytes!("../tests/fixtures/config.json");
    const MINI: &[u8] = include_bytes!("../tests/fixtures/mini_config.json");

    const TINY_EXL3_CONFIG: &str = r#"{
  "architectures": ["Inkling2ForConditionalGeneration"],
  "model_type": "inkling2",
  "eos_token_id": 2,
  "quantization_config": {"quant_method": "exl3", "format": "kortexa-inkling2-exl3-v1"},
  "text_config": {
    "model_max_length": 4096,
    "hidden_size": 32,
    "num_hidden_layers": 6,
    "vocab_size": 64,
    "unpadded_vocab_size": 60,
    "num_attention_heads": 2,
    "num_key_value_heads": 1,
    "head_dim": 128,
    "swa_num_attention_heads": 2,
    "swa_num_key_value_heads": 1,
    "swa_head_dim": 128,
    "sliding_window_size": 16,
    "d_rel": 16,
    "rel_extent": 16,
    "log_scaling_n_floor": 16,
    "log_scaling_alpha": 0.1,
    "rms_norm_eps": 1e-6,
    "qk_l2_clip_threshold": 22.627416997969522,
    "rel_l2_clip_threshold": 8.0,
    "local_layer_ids": [0, 1, 2, 3, 4],
    "sconv_kernel_size": 4,
    "n_layers_per_attn_res_block": 6,
    "n_routed_experts": 4,
    "num_experts_per_tok": 2,
    "n_shared_experts": 0,
    "intermediate_size": 32,
    "mlp_gate_softcap": 4.0,
    "mlp_up_softcap": 25.0,
    "route_scale": 8.0,
    "final_logit_softcapping": 30.0,
    "use_gate_bias": true
  },
  "vision_config": {
    "hidden_size": 32,
    "num_hidden_layers": 1,
    "num_attention_heads": 2,
    "native_patch_size": 2,
    "adapter_merge_size": 2,
    "posemb_grid_size": 2,
    "mlp_ratio": 2.0,
    "projection_hidden_dim": 32,
    "projector_bias": false
  },
  "mtp_config": {
    "hidden_size": 32,
    "num_hidden_layers": 1,
    "num_attention_heads": 2,
    "num_key_value_heads": 1,
    "head_dim": 128,
    "intermediate_size": 64,
    "rope_theta": 1000000.0,
    "sliding_window_size": 16,
    "local_layer_ids": [0],
    "block_size": 8,
    "markov_rank": 16,
    "markov_head_type": "rnn_hidden",
    "target_layer_ids": [5, 6]
  }
}"#;
    const MODELOPT_CONFIG: &str = r#"{"quant_method": "modelopt", "quant_algo": "NVFP4"}"#;
    const EXL3_OUTER: &str = r#"{"quant_method": "exl3", "format": "kortexa-inkling2-exl3-v1"}"#;

    #[derive(Clone, PartialEq, Eq)]
    struct TensorSpec {
        name: String,
        dtype: DType,
        dims: Vec<u64>,
        bytes: Option<Vec<u8>>,
    }

    fn dtype_name(d: DType) -> &'static str {
        match d {
            DType::BF16 => "BF16",
            DType::F16 => "F16",
            DType::F32 => "F32",
            DType::I16 => "I16",
            DType::I32 => "I32",
            DType::U8 => "U8",
            DType::F8E4M3 => "F8_E4M3",
        }
    }

    fn dtype_bytes(d: DType) -> usize {
        match d {
            DType::U8 | DType::F8E4M3 => 1,
            DType::BF16 | DType::F16 | DType::I16 => 2,
            DType::F32 | DType::I32 => 4,
        }
    }

    fn write_safetensors(dir: &Path, sub_path: &str, specs: &[TensorSpec]) -> u64 {
        let path = dir.join(sub_path);
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).unwrap();
        }
        let mut hdr = String::from("{");
        let mut data: Vec<u8> = Vec::new();
        for (idx, sp) in specs.iter().enumerate() {
            if idx > 0 {
                hdr.push(',');
            }
            let elems: usize = sp.dims.iter().product::<u64>() as usize;
            let nbytes = elems * dtype_bytes(sp.dtype);
            let begin = data.len();
            if let Some(raw) = &sp.bytes {
                assert_eq!(nbytes, raw.len());
                data.extend_from_slice(raw);
            } else {
                data.resize(data.len() + nbytes, 0);
            }
            let end = data.len();
            hdr.push_str(&format!(
                "{}:{{\"dtype\":\"{}\",\"shape\":[",
                serde_json::to_string(&sp.name).unwrap(),
                dtype_name(sp.dtype)
            ));
            for (di, d) in sp.dims.iter().enumerate() {
                if di > 0 {
                    hdr.push(',');
                }
                hdr.push_str(&d.to_string());
            }
            hdr.push_str(&format!("],\"data_offsets\":[{begin},{end}]}}"));
        }
        hdr.push('}');
        let mut out = Vec::new();
        out.extend_from_slice(&(hdr.len() as u64).to_le_bytes());
        out.extend_from_slice(hdr.as_bytes());
        out.extend_from_slice(&data);
        let len = out.len() as u64;
        std::fs::write(path, out).unwrap();
        len
    }

    #[derive(Default)]
    struct SpecSink {
        specs: Vec<TensorSpec>,
    }

    impl names::Sink for SpecSink {
        fn put(&mut self, name: &str, dtype: DType, dims: &[u64]) -> Result<(), names::Error> {
            self.specs.push(TensorSpec {
                name: name.to_owned(),
                dtype,
                dims: dims.to_vec(),
                bytes: None,
            });
            Ok(())
        }
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Fault {
        None,
        ModeloptConfig,
        IncompleteManifest,
        WrongFormat,
        MissingExpert,
        DuplicateExpert,
        UnsafePath,
        ShardSizeMismatch,
        WrongMarkerValue,
        McgCodebook,
        BadBitsFive,
        HalfBits,
        KMismatch,
        ExtraShardTensor,
        ExtraDenseExpert,
        MissingDenseTensor,
        AmbiguousLayout,
    }

    fn build_tiny_pack(dir: &Path, layout: Layout, fault: Fault) {
        let cfg_text: String = if fault == Fault::ModeloptConfig {
            let replaced = TINY_EXL3_CONFIG.replace(EXL3_OUTER, MODELOPT_CONFIG);
            assert_ne!(replaced, TINY_EXL3_CONFIG);
            replaced
        } else {
            TINY_EXL3_CONFIG.to_owned()
        };
        let mut why = config::Why::default();
        let cfg = config::parse(cfg_text.as_bytes(), &mut why).unwrap();
        if layout == Layout::SingleDense {
            std::fs::write(dir.join("config.json"), cfg_text.as_bytes()).unwrap();
        } else {
            std::fs::create_dir_all(dir.join("auxiliary")).unwrap();
            std::fs::write(
                dir.join("auxiliary").join("config.json"),
                cfg_text.as_bytes(),
            )
            .unwrap();
        }

        let mut dense_sink = SpecSink::default();
        names::all(&cfg, &[], names::File::DenseText, &mut dense_sink).unwrap();
        if fault == Fault::MissingDenseTensor {
            dense_sink.specs.pop();
        }
        if fault == Fault::ExtraDenseExpert {
            dense_sink.specs.push(TensorSpec {
                name: "model.llm.layers.0.mlp.experts.w13_weight".to_owned(),
                dtype: DType::U8,
                dims: vec![1],
                bytes: None,
            });
        }
        if layout == Layout::SingleDense {
            write_safetensors(dir, "model-dense.safetensors", &dense_sink.specs);
        } else {
            let mut global: Vec<TensorSpec> = Vec::new();
            let mut per_layer: [Vec<TensorSpec>; 6] = std::array::from_fn(|_| Vec::new());
            for sp in dense_sink.specs {
                let pref = "model.llm.layers.";
                if let Some(rest) = sp.name.strip_prefix(pref) {
                    let dot = rest.find('.').unwrap();
                    let li: usize = rest[..dot].parse().unwrap();
                    per_layer[li].push(sp);
                } else {
                    global.push(sp);
                }
            }
            write_safetensors(dir, "dense/global.safetensors", &global);
            for (li, specs) in per_layer.iter().enumerate() {
                let sub = format!("dense/layer-{li:02}.safetensors");
                write_safetensors(dir, &sub, specs);
            }
        }

        let mut mtp_sink = SpecSink::default();
        names::all(&cfg, &[], names::File::Mtp, &mut mtp_sink).unwrap();
        let mtp_sub = if layout == Layout::SingleDense {
            "mtp.safetensors"
        } else {
            "auxiliary/mtp.safetensors"
        };
        write_safetensors(dir, mtp_sub, &mtp_sink.specs);

        let bits_by_expert: [u8; 4] = [2, 3, 3, 4];
        let expert_prefix = if layout == Layout::SingleDense {
            "experts/"
        } else {
            ""
        };
        let mut manifest = String::new();
        let fmt_str = if fault == Fault::WrongFormat {
            "other-exl3-v1"
        } else {
            FORMAT_ID
        };
        let status_str = if fault == Fault::IncompleteManifest {
            "in_progress"
        } else {
            "complete"
        };
        manifest.push_str(&format!(
            "{{\"format\":\"{fmt_str}\",\"status\":\"{status_str}\",\"layers\":{{"
        ));

        let mul1_ok = tensorfold_core::exl3_format::MUL1_MUL.to_le_bytes();
        let mul1_bad = 0x1234_5678u32.to_le_bytes();

        for li in 0..6usize {
            if li > 0 {
                manifest.push(',');
            }
            let mut b0_specs: Vec<TensorSpec> = Vec::new();
            let mut b1_specs: Vec<TensorSpec> = Vec::new();
            for (e, &expert_bits) in bits_by_expert.iter().enumerate() {
                let dst: &mut Vec<TensorSpec> = if e < 2 { &mut b0_specs } else { &mut b1_specs };
                let mut w_dim: u64 = u64::from(expert_bits) * 16;
                if li == 0 && e == 0 && fault == Fault::BadBitsFive {
                    w_dim = 5 * 16;
                }
                if li == 0 && e == 0 && fault == Fault::HalfBits {
                    w_dim = 40;
                }
                for (pn, pk, pn_dim) in [("w13", 32u64, 64u64), ("w2", 32u64, 32u64)] {
                    dst.push(TensorSpec {
                        name: format!("experts.{e}.{pn}.trellis"),
                        dtype: DType::I16,
                        dims: vec![pk / 16, pn_dim / 16, w_dim],
                        bytes: None,
                    });
                    dst.push(TensorSpec {
                        name: format!("experts.{e}.{pn}.suh"),
                        dtype: DType::F16,
                        dims: vec![pk],
                        bytes: None,
                    });
                    dst.push(TensorSpec {
                        name: format!("experts.{e}.{pn}.svh"),
                        dtype: DType::F16,
                        dims: vec![pn_dim],
                        bytes: None,
                    });
                    let m_kind = if li == 0 && e == 0 && fault == Fault::McgCodebook {
                        "mcg"
                    } else {
                        "mul1"
                    };
                    let m_bytes: Vec<u8> = if li == 0 && e == 0 && fault == Fault::WrongMarkerValue
                    {
                        mul1_bad.to_vec()
                    } else {
                        mul1_ok.to_vec()
                    };
                    dst.push(TensorSpec {
                        name: format!("experts.{e}.{pn}.{m_kind}"),
                        dtype: DType::I32,
                        dims: vec![],
                        bytes: Some(m_bytes),
                    });
                }
            }
            if li == 0 && fault == Fault::ExtraShardTensor {
                b0_specs.push(TensorSpec {
                    name: "experts.0.w13.extra".to_owned(),
                    dtype: DType::U8,
                    dims: vec![1],
                    bytes: None,
                });
            }
            let rel0 = format!("layers/{li:02}/experts-000-001.safetensors");
            let rel1 = format!("layers/{li:02}/experts-002-003.safetensors");
            let sz0 = write_safetensors(dir, &format!("{expert_prefix}{rel0}"), &b0_specs);
            let sz1 = write_safetensors(dir, &format!("{expert_prefix}{rel1}"), &b1_specs);

            let b1_start: u32 = if li == 0 && fault == Fault::MissingExpert {
                3
            } else if li == 0 && fault == Fault::DuplicateExpert {
                1
            } else {
                2
            };
            let rel0_out: String = if li == 0 && fault == Fault::UnsafePath {
                "../escape.safetensors".to_owned()
            } else {
                rel0
            };
            let sz0_out = if li == 0 && fault == Fault::ShardSizeMismatch {
                sz0 + 1
            } else {
                sz0
            };
            let k0: u8 = if li == 0 && fault == Fault::KMismatch {
                3
            } else {
                bits_by_expert[0]
            };
            manifest.push_str(&format!(
                "\"{li}\":{{\"layer\":{li},\"status\":\"complete\",\"K_by_expert\":[{k0},{},{},{}],\"batches\":[",
                bits_by_expert[1], bits_by_expert[2], bits_by_expert[3]
            ));
            manifest.push_str(&format!(
                "{{\"start\":0,\"end\":2,\"file\":\"{rel0_out}\",\"bytes\":{sz0_out}}},"
            ));
            manifest.push_str(&format!(
                "{{\"start\":{b1_start},\"end\":4,\"file\":\"{rel1}\",\"bytes\":{sz1}}}]}}"
            ));
        }
        manifest.push_str("}}");
        let m_sub = if layout == Layout::SingleDense {
            "experts/checkpoint.json"
        } else {
            "checkpoint.json"
        };
        std::fs::write(dir.join(m_sub), manifest.as_bytes()).unwrap();
        if fault == Fault::AmbiguousLayout {
            std::fs::write(dir.join("checkpoint.json"), manifest.as_bytes()).unwrap();
        }
    }

    struct TempDir {
        path: PathBuf,
    }

    impl TempDir {
        fn new() -> TempDir {
            static SERIAL: AtomicU64 = AtomicU64::new(0);
            let n = SERIAL.fetch_add(1, Ordering::Relaxed);
            let path =
                std::env::temp_dir().join(format!("tf-inkling2-exl3-{}-{n}", std::process::id()));
            let _ = std::fs::remove_dir_all(&path);
            std::fs::create_dir_all(&path).unwrap();
            TempDir { path }
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.path);
        }
    }

    /// Upstream: `exl3_pack_test.zig:317`.
    #[test]
    fn admit_small_config_admits_inkling_2_small_exl3_and_refuses_modelopt_mini_or_altered_geometry()
     {
        let mut why = config::Why::default();
        let modelopt_small = config::parse(REAL, &mut why).unwrap();
        assert!(matches!(
            admit_small_config(&modelopt_small, &mut why),
            Err(Error::UnsupportedQuant)
        ));
        assert!(why.text().contains(FORMAT_ID));

        let mut small = modelopt_small;
        small.quant = Quant::Exl3KortexaV1;
        admit_small_config(&small, &mut why).unwrap();

        let mut small_floor128k = small;
        small_floor128k.text.log_floor = 128000;
        admit_small_config(&small_floor128k, &mut why).unwrap();

        let mut mini = config::parse(MINI, &mut why).unwrap();
        mini.quant = Quant::Exl3KortexaV1;
        assert!(matches!(
            admit_small_config(&mini, &mut why),
            Err(Error::NotInkling2Small)
        ));
        assert!(why.text().contains("non-looped"));

        let mut bad = small;
        bad.text.experts = 256;
        assert!(matches!(
            admit_small_config(&bad, &mut why),
            Err(Error::UnsupportedInkling2Geometry)
        ));
        let mut bad_floor = small;
        bad_floor.text.log_floor = 4096;
        assert!(matches!(
            admit_small_config(&bad_floor, &mut why),
            Err(Error::UnsupportedInkling2Geometry)
        ));
        let mut bad_const = small;
        bad_const.text.logit_cap = 20.0;
        assert!(matches!(
            admit_small_config(&bad_const, &mut why),
            Err(Error::UnsupportedInkling2Constants)
        ));
    }

    /// Upstream: `exl3_pack_test.zig:347`.
    #[test]
    fn refusal_rejects_vision_loops_precision_and_cfg_on_text_only_exl3_packs() {
        assert_eq!(refusal(Options::default()), None);
        assert!(
            refusal(Options {
                vision: true,
                ..Options::default()
            })
            .unwrap()
            .contains("--vision")
        );
        assert!(
            refusal(Options {
                loops: Some(3),
                ..Options::default()
            })
            .unwrap()
            .contains("--loops")
        );
        assert!(
            refusal(Options {
                precision: Some("fp8"),
                ..Options::default()
            })
            .unwrap()
            .contains("--precision")
        );
        assert!(
            refusal(Options {
                cfg: true,
                ..Options::default()
            })
            .is_some()
        );
    }

    /// Upstream: `exl3_pack_test.zig:355`.
    #[test]
    fn inspect_dir_validates_both_single_dense_and_split_dense_synthetic_exl3_packs_with_mixed_2_to_4_bit_widths()
     {
        for layout in [Layout::SingleDense, Layout::SplitDense] {
            let tmp = TempDir::new();
            build_tiny_pack(&tmp.path, layout, Fault::None);
            let mut why = config::Why::default();
            let summary = inspect_dir(&tmp.path, &mut why).unwrap();
            assert_eq!(layout, summary.layout);
            assert_eq!(6u32, summary.layers);
            assert_eq!(4u32, summary.experts);
            assert_eq!(12usize, summary.expert_shards);
            assert_eq!(12u64, summary.width_counts[2]);
            assert_eq!(24u64, summary.width_counts[3]);
            assert_eq!(12u64, summary.width_counts[4]);
            assert!(summary.has_mtp);
            assert!(summary.dense_bytes > 0 && summary.expert_bytes > 0 && summary.mtp_bytes > 0);
        }
    }

    /// Upstream: `exl3_pack_test.zig:378`.
    #[test]
    fn inspect_dir_refuses_incomplete_unsafe_wrong_codebook_wrong_width_and_corrupted_packs() {
        let cases: [(Fault, Error); 16] = [
            (Fault::ModeloptConfig, Error::UnsupportedQuant),
            (Fault::IncompleteManifest, Error::IncompletePack),
            (Fault::WrongFormat, Error::UnsupportedFormat),
            (Fault::MissingExpert, Error::MissingExpert),
            (Fault::DuplicateExpert, Error::DuplicateExpert),
            (Fault::UnsafePath, Error::UnsafePath),
            (Fault::ShardSizeMismatch, Error::ShardSizeMismatch),
            (Fault::WrongMarkerValue, Error::UnsupportedCodebook),
            (Fault::McgCodebook, Error::UnsupportedCodebook),
            (Fault::BadBitsFive, Error::UnsupportedWidth),
            (Fault::HalfBits, Error::UnsupportedWidth),
            (Fault::KMismatch, Error::WidthMismatch),
            (Fault::ExtraShardTensor, Error::UnexpectedTensor),
            (Fault::ExtraDenseExpert, Error::BadDenseWeights),
            (Fault::MissingDenseTensor, Error::BadDenseWeights),
            (Fault::AmbiguousLayout, Error::AmbiguousLayout),
        ];
        fn family(e: &Error) -> &'static str {
            match e {
                Error::UnsupportedQuant => "UnsupportedQuant",
                Error::IncompletePack => "IncompletePack",
                Error::UnsupportedFormat => "UnsupportedFormat",
                Error::MissingExpert => "MissingExpert",
                Error::DuplicateExpert => "DuplicateExpert",
                Error::UnsafePath => "UnsafePath",
                Error::ShardSizeMismatch => "ShardSizeMismatch",
                Error::UnsupportedCodebook => "UnsupportedCodebook",
                Error::UnsupportedWidth => "UnsupportedWidth",
                Error::WidthMismatch => "WidthMismatch",
                Error::UnexpectedTensor => "UnexpectedTensor",
                Error::BadDenseWeights => "BadDenseWeights",
                Error::AmbiguousLayout => "AmbiguousLayout",
                _ => "other",
            }
        }
        for (fault, want) in cases {
            let tmp = TempDir::new();
            build_tiny_pack(&tmp.path, Layout::SingleDense, fault);
            let mut why = config::Why::default();
            let Err(err) = inspect_dir(&tmp.path, &mut why) else {
                panic!("fault {fault:?} was accepted");
            };
            assert_eq!(family(&want), family(&err), "fault {fault:?}: {err}");
            assert!(!why.text().is_empty(), "fault {fault:?}");
        }
    }

    /// Upstream: `exl3_pack_test.zig:412`.
    #[test]
    fn exl3_config_source_admission_exl3_layer_plan_and_drift_refusal() {
        let raw: serde_json::Value = serde_json::from_slice(REAL).unwrap();
        let text_json = serde_json::to_string(&raw["text_config"]).unwrap();
        let manifest = format!(
            "{{\"format\":\"kortexa-inkling2-exl3-v1\",\"status\":\"complete\",\"text_config\":{text_json}}}"
        );
        let c = exl3_config::admit_source(manifest.as_bytes(), REAL).unwrap();
        let p = exl3_config::layer_plan(&c).unwrap();
        assert_eq!(48u32, p.n);
        assert_eq!(8u32, p.count(plan::Kind::Global));
        assert_eq!(40u32, p.count(plan::Kind::Local));
        for l in &p.layers[..p.n as usize] {
            assert_eq!(plan::Precision::Exl3, l.precision);
        }

        // Changing an arithmetic field only in the manifest must be refused.
        let mut drifted_raw = raw.clone();
        drifted_raw["text_config"]["rms_norm_eps"] = serde_json::json!(0.1);
        let drifted_text = serde_json::to_string(&drifted_raw["text_config"]).unwrap();
        let drifted = format!(
            "{{\"format\":\"kortexa-inkling2-exl3-v1\",\"status\":\"complete\",\"text_config\":{drifted_text}}}"
        );
        assert!(matches!(
            exl3_config::admit_source(drifted.as_bytes(), REAL),
            Err(exl3_config::Error::InklingSourceMismatch)
        ));

        // names.all with .exl3 omits routed expert tensors while keeping dense weights.
        struct ExpertCounter {
            total: usize,
            experts: usize,
        }
        impl names::Sink for ExpertCounter {
            fn put(&mut self, name: &str, _: DType, _: &[u64]) -> Result<(), names::Error> {
                self.total += 1;
                if name.contains(".mlp.experts.") {
                    self.experts += 1;
                }
                Ok(())
            }
        }
        let formats = [plan::Precision::Exl3; 48];
        let mut ec = ExpertCounter {
            total: 0,
            experts: 0,
        };
        names::all(&c, &formats, names::File::Model, &mut ec).unwrap();
        assert!(ec.total > 996);
        assert_eq!(0, ec.experts);
    }

    /// Upstream: `exl3_pack_test.zig:452` (gated by `TF_INKLING2_EXL3_DIR`).
    #[test]
    fn real_inkling_2_small_exl3_pack_headers_validate_cleanly() {
        let Some(dir) = std::env::var_os("TF_INKLING2_EXL3_DIR") else {
            return;
        };
        let mut why = config::Why::default();
        let summary = inspect_dir(Path::new(&dir), &mut why).unwrap();
        assert_eq!(48u32, summary.layers);
        assert_eq!(384u32, summary.experts);
        assert_eq!(996usize, summary.dense_tensors);
    }
}
