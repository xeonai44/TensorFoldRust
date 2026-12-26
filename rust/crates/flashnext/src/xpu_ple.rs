//! Layer 1's Per-Layer N-Gram Embedding (PLE) table for XPU: host RAM mmap +
//! multi-threaded gather.
//!
//! Port of `zig/src/families/flashnext/xpu_ple.zig:1-550`'s host parts: the
//! affine-4 dequantizer, the n-gram hash and its `lastIds`, the FP8 row
//! gather, the config spec reader and the inline FP8 test. The mmap table,
//! host thread pool and `Ngram` gather (`xpu_ple.zig:175-550`) wait for the
//! XPU runtime and are not ported.

use std::path::Path;

use serde_json::Value;
use tensorfold_core::bf16_round::bits as to_bf16;
use tensorfold_core::exlr8_codec::e4m3_value;

pub const MAX_N: usize = 8;
pub const MAX_HEADS: usize = 64;
pub const MAX_SHARDS: usize = 128;
pub const LAYER: usize = 1;

const GOLDEN: u64 = 0x9E37_79B9_7F4A_7C15;
const MIX1: u64 = 0xBF58_476D_1CE4_E5B9;
const MIX2: u64 = 0x94D0_49BB_1331_11EB;
const PRIME_STEP: u64 = 10_007;

/// The PLE reader's refusals (xpu_ple.zig's error set).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    UnexpectedTensor,
    MissingTensor,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::UnexpectedTensor => "UnexpectedTensor",
            Error::MissingTensor => "MissingTensor",
        })
    }
}

impl std::error::Error for Error {}

fn f32_from_bf16(bytes: &[u8], i: usize) -> f32 {
    let at = 2 * i;
    f32::from_bits(u32::from(u16::from_le_bytes([bytes[at], bytes[at + 1]])) << 16)
}

/// Dequantize one MLX affine 4-bit group-32 row (`token`) of width `dims`
/// into `out` (bf16 bits), folding `w_scale` (xpu_ple.zig:23 dequantRow).
///
/// # Errors
/// [`Error::UnexpectedTensor`] for a width that is not a whole number of
/// 32-value groups, a mismatched output, or a row past the stored tensors.
pub fn dequant_row(
    weight: &[u8],
    scales: &[u8],
    biases: &[u8],
    dims: usize,
    token: usize,
    w_scale: f32,
    out: &mut [u16],
) -> Result<(), Error> {
    if dims == 0 || dims % 32 != 0 || out.len() != dims {
        return Err(Error::UnexpectedTensor);
    }
    let groups = dims / 32;
    let words = dims / 8;
    let woff = token * words * 4;
    let soff = token * groups * 2;
    if woff + words * 4 > weight.len()
        || soff + groups * 2 > scales.len()
        || soff + groups * 2 > biases.len()
    {
        return Err(Error::UnexpectedTensor);
    }
    for g in 0..groups {
        let scale = f32_from_bf16(&scales[soff..], g);
        let bias = f32_from_bf16(&biases[soff..], g);
        for i in 0..4 {
            let at = woff + (g * 4 + i) * 4;
            let word = u32::from_le_bytes([
                weight[at],
                weight[at + 1],
                weight[at + 2],
                weight[at + 3],
            ]);
            for j in 0..8 {
                let q = ((word >> (j * 4)) & 0xF) as f32;
                let raw = to_bf16(q * scale + bias);
                out[g * 32 + i * 8 + j] = if w_scale == 1.0 {
                    raw
                } else {
                    to_bf16(f32::from_bits(u32::from(raw) << 16) * w_scale)
                };
            }
        }
    }
    Ok(())
}

/// The n-gram hashing layout (xpu_ple.zig:44 Hash).
#[derive(Clone, Debug)]
pub struct Hash {
    pub n: usize,
    pub per: usize,
    pub heads: usize,
    pub eos: i64,
    pub dh: usize,
    pub shards: usize,
    pub sizes: [i64; MAX_HEADS],
    pub offsets: [i64; MAX_HEADS],
    pub mult: [i64; MAX_N],
    pub starts: [i64; MAX_SHARDS + 1],
}

/// The config fields `Hash.init` reads.
#[derive(Clone, Copy, Debug)]
pub struct HashArgs {
    pub vocab: u64,
    pub ngram: usize,
    pub per: usize,
    pub base: u64,
    pub divisor: u64,
    pub shards: usize,
    pub seed: u64,
    pub eos: i64,
    pub ple_dim: usize,
    pub ple_index: usize,
}

impl Hash {
    /// Upstream: `xpu_ple.zig:58  pub fn init`.
    ///
    /// # Errors
    /// [`Error::UnexpectedTensor`] for a bad ngram count, per/head count,
    /// shard count, base, divisor, or PLE dimension.
    pub fn init(args: HashArgs) -> Result<Hash, Error> {
        if args.ngram < 2
            || args.ngram > MAX_N
            || args.per == 0
            || args.shards == 0
            || args.shards > MAX_SHARDS
        {
            return Err(Error::UnexpectedTensor);
        }
        if args.base < 2 || args.divisor == 0 {
            return Err(Error::UnexpectedTensor);
        }
        let heads = (args.ngram - 1) * args.per;
        if heads > MAX_HEADS || args.ple_dim == 0 || args.ple_dim % heads != 0 {
            return Err(Error::UnexpectedTensor);
        }
        let mut h = Hash {
            n: args.ngram,
            per: args.per,
            heads,
            eos: args.eos,
            dh: args.ple_dim / heads,
            shards: args.shards,
            sizes: [0; MAX_HEADS],
            offsets: [0; MAX_HEADS],
            mult: [0; MAX_N],
            starts: [0; MAX_SHARDS + 1],
        };
        let mut total: i64 = 0;
        for head in 0..heads {
            let size = nth_prime_after(args.base - 1, args.ple_index * heads + head + 1) as i64;
            h.sizes[head] = size;
            h.offsets[head] = total;
            total += size;
        }
        let divisor = args.divisor as i64;
        let shard_n = args.shards as i64;
        let padded = div_ceil(total, divisor) * divisor;
        let base = padded.div_euclid(shard_n);
        let extra = padded.rem_euclid(shard_n) as usize;
        let mut acc: i64 = 0;
        for (i, start) in h.starts[..args.shards].iter_mut().enumerate() {
            *start = acc;
            acc += base + i64::from(i < extra);
        }
        h.starts[args.shards] = acc;
        let half = (u64::MAX / 2)
            .checked_div(args.vocab.max(1))
            .unwrap_or(0)
            .max(1);
        let seed = args
            .seed
            .wrapping_add(PRIME_STEP.wrapping_mul(args.ple_index as u64));
        for (i, m) in h.mult[..args.ngram].iter_mut().enumerate() {
            let mixed = splitmix64(seed.wrapping_add(GOLDEN.wrapping_mul((i + 1) as u64)));
            *m = (2 * (mixed % half) + 1) as i64;
        }
        Ok(h)
    }

    /// Upstream: `xpu_ple.zig:88  pub fn locate`.
    ///
    /// # Errors
    /// [`Error::UnexpectedTensor`] for a row outside the sharded table.
    pub fn locate(&self, row: i64) -> Result<(usize, usize), Error> {
        if row < 0 || row >= self.starts[self.shards] {
            return Err(Error::UnexpectedTensor);
        }
        let mut lo: usize = 0;
        let mut hi = self.shards;
        while lo + 1 < hi {
            let mid = (lo + hi) / 2;
            if self.starts[mid] <= row {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        Ok((lo, (row - self.starts[lo]) as usize))
    }
}

fn splitmix64(value: u64) -> u64 {
    let mut v = value.wrapping_add(GOLDEN);
    v = (v ^ (v >> 30)).wrapping_mul(MIX1);
    v = (v ^ (v >> 27)).wrapping_mul(MIX2);
    v ^ (v >> 31)
}

fn is_prime(value: u64) -> bool {
    if value < 2 {
        return false;
    }
    if value % 2 == 0 {
        return value == 2;
    }
    let mut d: u64 = 3;
    while d <= value / d {
        if value % d == 0 {
            return false;
        }
        d += 2;
    }
    true
}

fn nth_prime_after(start: u64, count: usize) -> u64 {
    let mut prime = start;
    for _ in 0..count {
        prime += 1;
        while !is_prime(prime) {
            prime += 1;
        }
    }
    prime
}

fn div_ceil(a: i64, b: i64) -> i64 {
    (a + b - 1).div_euclid(b)
}

/// The n-gram heads' table rows for one token (xpu_ple.zig:140 lastIds).
///
/// # Errors
/// [`Error::UnexpectedTensor`] for a history or output of the wrong length.
pub fn last_ids(
    h: &Hash,
    history: &[i64],
    token: i64,
    out: &mut [i64],
) -> Result<(), Error> {
    if history.len() != h.n - 1 || out.len() != h.heads {
        return Err(Error::UnexpectedTensor);
    }
    let mut seq = [0i64; MAX_N];
    seq[..history.len()].copy_from_slice(history);
    seq[history.len()] = token;
    let width = h.n;
    let mut eos_at = [0i64; MAX_N];
    for (i, slot) in eos_at.iter_mut().enumerate().take(width) {
        *slot = if seq[i] == h.eos { i as i64 } else { -1 };
    }
    let mut acc = [0i64; MAX_N];
    acc[0] = eos_at[0];
    for i in 1..width {
        acc[i] = acc[i - 1].max(eos_at[i]);
    }
    let mut before = [0i64; MAX_N];
    before[0] = -1;
    before[1..width].copy_from_slice(&acc[..width - 1]);
    let mut shifted = [0i64; MAX_N];
    let pos: i64 = (width - 1) as i64;
    let in_segment = pos - (before[width - 1] + 1);
    for (shift, slot) in shifted.iter_mut().enumerate().take(h.n) {
        let source = pos - shift as i64;
        let taken = seq[source.max(0) as usize];
        let keep = in_segment >= shift as i64 && source >= 0;
        *slot = if keep { taken } else { h.eos };
    }
    let mut at: usize = 0;
    for ngram in 2..=h.n {
        let mut mixed = shifted[0].wrapping_mul(h.mult[0]);
        for p in 1..ngram {
            mixed ^= shifted[p].wrapping_mul(h.mult[p]);
        }
        for _ in 0..h.per {
            out[at] = mixed.rem_euclid(h.sizes[at]) + h.offsets[at];
            at += 1;
        }
    }
    Ok(())
}

/// The PLE config spec (xpu_ple.zig:234 NgramSpec).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NgramSpec {
    pub vocab: u64,
    pub ngram: usize,
    pub per: usize,
    pub base: u64,
    pub divisor: u64,
    pub shards: usize,
    pub seed: u64,
    pub eos: i64,
    pub ple_dim: usize,
    pub ple_index: usize,
}

fn json_u64(v: &Value) -> Result<u64, Error> {
    match v {
        Value::Number(n) => n.as_u64().ok_or(Error::UnexpectedTensor),
        _ => Err(Error::UnexpectedTensor),
    }
}

fn opt_u64(o: &serde_json::Map<String, Value>, name: &str, default: u64) -> Result<u64, Error> {
    match o.get(name) {
        None | Some(Value::Null) => Ok(default),
        Some(v) => json_u64(v),
    }
}

/// Read the config spec from a model directory (xpu_ple.zig:247 readSpec).
///
/// # Errors
/// [`Error::UnexpectedTensor`] for a malformed spec, [`Error::MissingTensor`]
/// for a missing field or unreadable config.
pub fn read_spec(dir: &Path) -> Result<NgramSpec, Error> {
    let bytes = std::fs::read(dir.join("config.json")).map_err(|_| Error::MissingTensor)?;
    parse_spec(&bytes)
}

/// Parse a config.json document as the PLE spec (xpu_ple.zig:247 readSpec).
///
/// # Errors
/// As [`read_spec`].
pub fn parse_spec(bytes: &[u8]) -> Result<NgramSpec, Error> {
    let root: Value = serde_json::from_slice(bytes).map_err(|_| Error::UnexpectedTensor)?;
    let root = root.as_object().ok_or(Error::UnexpectedTensor)?;
    let text = match root.get("text_config") {
        Some(Value::Object(o)) if !o.is_empty() => o,
        _ => root,
    };
    let layers = match text.get("num_hidden_layers") {
        Some(v) => json_u64(v)?,
        None => return Err(Error::MissingTensor),
    };
    if layers <= LAYER as u64 {
        return Err(Error::UnexpectedTensor);
    }
    let hidden = match text.get("hidden_size") {
        Some(v) => json_u64(v)?,
        None => return Err(Error::MissingTensor),
    };
    let ids = match text.get("ple_layer_ids") {
        Some(Value::Array(items)) => items,
        Some(_) => return Err(Error::UnexpectedTensor),
        None => return Err(Error::MissingTensor),
    };
    let mut seen = [false; 512];
    let mut ple_index: usize = 0;
    let mut found = false;
    for item in ids {
        let id = json_u64(item)?;
        if id == 0 || id > layers || id > seen.len() as u64 {
            return Err(Error::UnexpectedTensor);
        }
        if id == (LAYER + 1) as u64 {
            found = true;
        }
        if !seen[(id - 1) as usize] && id - 1 < LAYER as u64 {
            ple_index += 1;
        }
        seen[(id - 1) as usize] = true;
    }
    if !found {
        return Err(Error::UnexpectedTensor);
    }
    let eos: i64 = match text.get("eos_token_id") {
        Some(Value::Null) | None => 0,
        Some(Value::Array(items)) => {
            if items.is_empty() {
                return Err(Error::UnexpectedTensor);
            }
            i64::try_from(json_u64(&items[0])?).map_err(|_| Error::UnexpectedTensor)?
        }
        Some(v) => i64::try_from(json_u64(v)?).map_err(|_| Error::UnexpectedTensor)?,
    };
    let vocab = match text.get("vocab_size") {
        Some(v) => json_u64(v)?,
        None => return Err(Error::MissingTensor),
    };
    Ok(NgramSpec {
        vocab,
        ngram: opt_u64(text, "ngram_size", 3)? as usize,
        per: opt_u64(text, "heads_per_ngram", 8)? as usize,
        base: opt_u64(text, "ngram_vocab_size_base", 20_000_000)?,
        divisor: opt_u64(text, "make_ngram_vocab_size_divisible_by", 128)?,
        shards: opt_u64(text, "split_ngram_parts", 128)? as usize,
        seed: opt_u64(text, "seed", 1234)?,
        eos,
        ple_dim: opt_u64(text, "ple_embed_dim", hidden)? as usize,
        ple_index,
    })
}

/// One FP8 PLE row into bf16 bits with its scalar weight scale
/// (xpu_ple.zig:334 fp8Row).
///
/// # Errors
/// [`Error::UnexpectedTensor`] for an empty width, a mismatched output or a
/// row past the stored table.
pub fn fp8_row(weights: &[u8], dim: usize, row: usize, scale: f32, out: &mut [u16]) -> Result<(), Error> {
    if dim == 0 || out.len() != dim || row >= weights.len() / dim {
        return Err(Error::UnexpectedTensor);
    }
    for (&value, result) in weights[row * dim..][..dim].iter().zip(out.iter_mut()) {
        *result = to_bf16(e4m3_value(value) * scale);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors xpu_ple.zig:341.
    #[test]
    fn fp8_ple_gathers_the_selected_row_and_applies_the_scalar_scale() {
        let mut out = [0u16; 4];
        let rows = [0u8, 0, 0, 0, 0x38, 0xb8, 0x01, 0x7e];
        fp8_row(&rows, 4, 1, 0.5, &mut out).unwrap();
        assert_eq!(&[0x3f00, 0xbf00, 0x3a80, 0x4360], &out);
        assert_eq!(
            Err(Error::UnexpectedTensor),
            fp8_row(&rows, 4, 2, 0.5, &mut out)
        );
    }
}
