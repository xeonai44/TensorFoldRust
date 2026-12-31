//! Flash Next packs built in Rust from the checkpoint match the dump tools
//! byte for byte, with no model load.
//!
//! Port of `zig/src/families/flashnext/pack.zig` (595 lines) — the pure
//! packing half this tranche: the lane pipeline's word permutation, the
//! group-major scale/bias pairs, the centered norms, the n-gram table
//! starts, and the draft vocabulary ids. The full `build` walk over the
//! checkpoint's layers follows once the engine's tensor reads land.

use tensorfold_core::checkpoint::Checkpoint;
use tensorfold_core::DType;

use crate::affine::Spec;

/// Why a pack step refused (upstream's error set, the pure half).
#[derive(Debug, PartialEq)]
pub enum Error {
    NotQuantized,
    UnexpectedTensor,
    MixedAffine,
    UnsupportedLaneWidth,
    DenseRouterNotBf16,
    AmbiguousNormStorage,
    BadDraftVocab,
    DraftIdPastVocab,
    DraftVocabExhausted,
    InvalidAffineMetadataPrecision,
    PackedCodeOutOfBounds,
    MissingTensor,
    NgramTableScale,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let text = match self {
            Error::NotQuantized => "the linear is not quantized",
            Error::UnexpectedTensor => "unexpected tensor",
            Error::MixedAffine => "the members carry mixed affine specs",
            Error::UnsupportedLaneWidth => "unsupported lane width",
            Error::DenseRouterNotBf16 => "the dense router is not bf16",
            Error::AmbiguousNormStorage => "the norm storage is ambiguous",
            Error::BadDraftVocab => "bad draft vocab",
            Error::DraftIdPastVocab => "a draft id is past the vocabulary",
            Error::DraftVocabExhausted => "the draft vocab is exhausted",
            Error::InvalidAffineMetadataPrecision => "invalid affine metadata precision",
            Error::PackedCodeOutOfBounds => "the packed code is out of bounds",
            Error::MissingTensor => "the checkpoint has no tensor",
            Error::NgramTableScale => "an n-gram table scale must be one finite, nonzero value",
        };
        write!(f, "{text}")
    }
}

impl std::error::Error for Error {}

/// A checkpoint quantized linear's three tensors with its verified affine
/// spec (upstream `pack.zig:20  Q`).
#[derive(Clone, Copy, Debug)]
pub struct Q<'a> {
    pub w: &'a [u8],
    pub s: &'a [u8],
    pub b: &'a [u8],
    pub rows: usize,
    pub k: usize,
    pub kw: usize,
    pub spec: Spec,
}

/// Upstream: pack.zig:31  qlinear — the checkpoint's quantized linear with
/// its verified affine spec.
pub fn qlinear<'a>(
    ck: &'a Checkpoint,
    cfg: &crate::config::Config,
    path: &str,
) -> Result<Q<'a>, Error> {
    let spec = cfg
        .quantization(path)
        .map_err(|_| Error::PackedCodeOutOfBounds)?
        .ok_or(Error::NotQuantized)?;
    let w = ck
        .get(&format!("{path}.weight"))
        .map_err(|_| Error::MissingTensor)?;
    let s = ck
        .get(&format!("{path}.scales"))
        .map_err(|_| Error::MissingTensor)?;
    let b = ck
        .get(&format!("{path}.biases"))
        .map_err(|_| Error::MissingTensor)?;
    if w.dtype != DType::U32 || w.shape.len() != 2 {
        return Err(Error::UnexpectedTensor);
    }
    if s.dtype != DType::BF16 || s.shape.len() != 2 || b.dtype != DType::BF16 || b.shape.len() != 2 {
        return Err(Error::UnexpectedTensor);
    }
    let rows = w.shape[0];
    let kw = w.shape[1];
    if rows != s.shape[0] || rows != b.shape[0] {
        return Err(Error::UnexpectedTensor);
    }
    if kw * 32 % spec.bits as usize != 0 {
        return Err(Error::UnexpectedTensor);
    }
    let k = kw * 32 / spec.bits as usize;
    if k % spec.group != 0 || s.shape[1] != k / spec.group || b.shape[1] != k / spec.group {
        return Err(Error::UnexpectedTensor);
    }
    Ok(Q { w: w.data, s: s.data, b: b.data, rows, k, kw, spec })
}

/// The lane pipeline's word permutation: rows tiled nt at a time, a group's
/// words innermost (lane_qmm.tile_weight).
///
/// Upstream: pack.zig:48  tileWeight.
pub fn tile_weight(flat: &[u8], rows: usize, kw: usize, nt: usize, w: usize) -> Vec<u8> {
    // the checkpoint's tensors sit at arbitrary byte offsets (the pinned
    // shard's data region starts 1 mod 8); every host read is unaligned-safe
    let word = |i: usize| -> u32 {
        u32::from_le_bytes([
            flat[i * 4],
            flat[i * 4 + 1],
            flat[i * 4 + 2],
            flat[i * 4 + 3],
        ])
    };
    let mut out = vec![0u8; flat.len()];
    let groups = kw / w;
    for t in 0..rows / nt {
        for g in 0..groups {
            for j in 0..nt {
                for c in 0..w {
                    let bits = word((t * nt + j) * kw + g * w + c);
                    let at = ((t * groups + g) * nt + j) * w + c;
                    out[at * 4..at * 4 + 4].copy_from_slice(&bits.to_le_bytes());
                }
            }
        }
    }
    out
}

/// (K/GS, N, 2) bf16 (scale, bias) pairs, group-major, over a
/// row-concatenated stack (lane_qmm.pack_scales).
///
/// Upstream: pack.zig:61  packScales.
pub fn pack_scales(members: &[Q<'_>]) -> Vec<u8> {
    let rows: usize = members.iter().map(|m| m.rows).sum();
    let kg = members[0].s.len() / members[0].rows / 2;
    let mut out = vec![0u8; kg * rows * 4];
    let mut at: usize = 0;
    for m in members {
        let s16 = |i: usize| u16::from_le_bytes([m.s[i * 2], m.s[i * 2 + 1]]);
        let b16 = |i: usize| u16::from_le_bytes([m.b[i * 2], m.b[i * 2 + 1]]);
        for g in 0..kg {
            for j in 0..m.rows {
                let pair_at = (g * rows + at + j) * 2;
                out[pair_at * 2..pair_at * 2 + 2]
                    .copy_from_slice(&s16(j * kg + g).to_le_bytes());
                out[pair_at * 2 + 2..pair_at * 2 + 4]
                    .copy_from_slice(&b16(j * kg + g).to_le_bytes());
            }
        }
        at += m.rows;
    }
    out
}

/// f32 bits to bf16 bits, round-half-even: the cast MLX's bf16 store does.
/// Infinities and NaNs keep their top half.
///
/// Upstream: pack.zig:102  f32ToBf16.
pub fn f32_to_bf16(bits: u32) -> u16 {
    let rounded = bits
        .wrapping_add(0x7FFF)
        .wrapping_add((bits >> 16) & 1);
    (rounded >> 16) as u16
}

/// bf16 bits to f32.
///
/// Upstream: pack.zig:99  bf16ToF32.
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// IEEE half bits to f32 (the std `f16` is unstable; upstream's
/// @floatCast of the bitcast half).
fn half_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) & 1) as u32;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let frac = (bits & 0x3FF) as u32;
    if exp == 0 {
        if frac == 0 {
            return f32::from_bits(sign << 31);
        }
        // subnormal: normalize
        let mut e: i32 = -1;
        let mut f = frac;
        while f & 0x400 == 0 {
            f <<= 1;
            e -= 1;
        }
        f &= 0x3FF;
        let exp32 = (127 - 15 + e + 1) as u32;
        return f32::from_bits((sign << 31) | (exp32 << 23) | (f << 13));
    }
    if exp == 0x1F {
        return f32::from_bits((sign << 31) | 0x7F80_0000 | (frac << 13));
    }
    let exp32 = exp + 127 - 15;
    f32::from_bits((sign << 31) | (exp32 << 23) | (frac << 13))
}

/// A centered norm scale is the f32 round trip of decode's 1 + w, after the
/// loader's -1 only when gamma is stored.
///
/// Upstream: pack.zig:107  centeredScale.
pub fn centered_scale(ck: &Checkpoint, path: &str, around_one: bool) -> Result<Vec<u8>, Error> {
    let t = ck.get(path).map_err(|_| Error::MissingTensor)?;
    if t.dtype != DType::BF16 {
        return Err(Error::UnexpectedTensor);
    }
    let in16 = |i: usize| u16::from_le_bytes([t.data[i * 2], t.data[i * 2 + 1]]);
    let mut out = vec![0u8; t.data.len() / 2 * 4];
    for i in 0..t.data.len() / 2 {
        let mut v: f32 = bf16_to_f32(in16(i));
        if around_one {
            v -= 1.0; // the loader's stored form, which decode.py adds one back to
        }
        let bits = (1.0f32 + v).to_bits();
        out[i * 4..i * 4 + 4].copy_from_slice(&bits.to_le_bytes());
    }
    Ok(out)
}

/// Gamma versus gamma - 1 follows the attn hc_norm means, and an ambiguous
/// checkpoint is refused.
///
/// Upstream: pack.zig:121  normsAroundOne.
pub fn norms_around_one(ck: &Checkpoint, cfg: &crate::config::Config, wide: usize) -> Result<bool, Error> {
    norms_around_one_with(ck, cfg, wide, "language_model.")
}

fn norms_around_one_with(
    ck: &Checkpoint,
    cfg: &crate::config::Config,
    wide: usize,
    text_root: &str,
) -> Result<bool, Error> {
    if cfg.layers < 8 {
        return Ok(false); // model.py:353: fewer than 8 anchors decides nothing and stores around zero
    }
    let mut means: Vec<f64> = Vec::new();
    for i in 0..cfg.layers {
        let name = format!("{text_root}model.layers.{i}.attn_hyper_connection.hc_norm.weight");
        let t = ck.get(&name).map_err(|_| Error::MissingTensor)?;
        if t.dtype != DType::BF16 || t.shape[0] != wide {
            return Err(Error::UnexpectedTensor);
        }
        // the shard's tensors sit at 8-byte file offsets, but the mapped
        // view's start is page-aligned — the cast is fine; the real
        // checkpoint's data offsets may still be odd, so read unaligned
        assert_eq!(t.data.len() % 2, 0, "bf16 halves");
        let sum: f64 = t
            .data
            .chunks_exact(2)
            .map(|b| bf16_to_f32(u16::from_le_bytes([b[0], b[1]])) as f64)
            .sum();
        means.push(sum / (t.data.len() / 2) as f64);
    }
    let above = means.iter().filter(|&&m| m > 0.5).count();
    means.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let median = means[means.len() / 2];
    let share = above as f64 / means.len() as f64;
    let around_one = share >= 0.9 && (0.75..=1.5).contains(&median);
    let around_zero = share <= 0.1 && (-0.5..=0.25).contains(&median);
    if !around_one && !around_zero {
        return Err(Error::AmbiguousNormStorage);
    }
    Ok(around_one)
}

/// The n-gram tables' group starts: 8 groups of ceil(shards/8), each start
/// the rows before it (PleTables, embed.py).
///
/// Upstream: pack.zig:322  pleStarts.
pub fn ple_starts(
    ck: &Checkpoint,
    cfg: &crate::config::Config,
    ple_layer: usize,
    text_root: &str,
    spelling: &str,
    layout: crate::index::NgramLayout,
) -> Result<Vec<u8>, Error> {
    let groups = 8usize;
    let total = crate::index::ngram_table_count(cfg, layout).map_err(|_| Error::UnexpectedTensor)?;
    let per = total.div_ceil(groups);
    let reference = if layout == crate::index::NgramLayout::PerHead && total == 16 && cfg.ngram == 3 {
        Some(crate::config::ple_ref(cfg).map_err(|_| Error::UnexpectedTensor)?)
    } else {
        None
    };
    let mut starts: Vec<u32> = Vec::with_capacity(groups);
    let mut at: usize = 0;
    for g in 0..groups {
        starts.push(at as u32);
        for s in 0..per {
            let id = g * per + s;
            if id >= total {
                break;
            }
            let t = ck
                .get(&format!(
                    "{text_root}model.layers.{ple_layer}.ple.ple_embedding.ngram_embedding.{spelling}{id}.weight"
                ))
                .map_err(|_| Error::MissingTensor)?;
            if let Some(r) = reference {
                if t.shape[0] != r.sizes[id] as usize {
                    return Err(Error::UnexpectedTensor);
                }
            }
            at += t.shape[0];
        }
    }
    let mut out = vec![0u8; groups * 4];
    for (i, v) in starts.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
    }
    Ok(out)
}

/// An optional n-gram table scale is one finite, nonzero bf16 or f32 value
/// (upstream pack.zig:288  tableScale).
fn table_scale(ck: &Checkpoint, name: &str) -> Result<(), Error> {
    if !ck.contains(name) {
        return Ok(());
    }
    let tensor = ck.get(name).map_err(|_| Error::MissingTensor)?;
    let value = match tensor.dtype {
        DType::BF16 if tensor.data.len() == 2 => {
            bf16_to_f32(u16::from_le_bytes(tensor.data[..2].try_into().map_err(|_| Error::UnexpectedTensor)?))
        }
        DType::F32 if tensor.data.len() == 4 => {
            f32::from_le_bytes(tensor.data[..4].try_into().map_err(|_| Error::UnexpectedTensor)?)
        }
        _ => return Err(Error::NgramTableScale),
    };
    if value.is_finite() && value != 0.0 {
        Ok(())
    } else {
        Err(Error::NgramTableScale)
    }
}

/// Draft vocabulary ids are sorted and padded to a multiple of 64, and an
/// id past the vocabulary is refused.
///
/// Upstream: pack.zig:337  draftIdList.
pub fn draft_id_list(path: &str, vocab: usize) -> Result<Vec<u32>, Error> {
    let text = std::fs::read_to_string(path).map_err(|_| Error::BadDraftVocab)?;
    let mut listed: std::collections::HashSet<u32> = std::collections::HashSet::new();
    for token in text.split_whitespace() {
        let id: u32 = token.parse().map_err(|_| Error::BadDraftVocab)?;
        if id >= vocab as u32 {
            return Err(Error::DraftIdPastVocab);
        }
        listed.insert(id);
    }
    if listed.is_empty() {
        return Err(Error::BadDraftVocab);
    }
    let mut extra: Vec<u32> = Vec::new();
    let mut candidate: u32 = 0;
    while (listed.len() + extra.len()) % 64 != 0 {
        if candidate >= vocab as u32 {
            return Err(Error::DraftVocabExhausted); // a pad past the vocabulary would gather past lm_head
        }
        if !listed.contains(&candidate) {
            extra.push(candidate);
        }
        candidate += 1;
    }
    let mut all: Vec<u32> = listed.into_iter().collect();
    all.extend(extra);
    all.sort_unstable();
    Ok(all)
}

/// The MTP draft head: lm_head's rows gathered by the id list (upstream
/// pack.zig:363  putDraftHead's gather, before the lane pipeline).
/// The gathered head's three buffers.
pub type Gathered = (Vec<u8>, Vec<u8>, Vec<u8>);

pub fn gather_draft_head(lm_head: &Q<'_>, ids: &[u32]) -> Result<Gathered, Error> {
    let rows = ids.len();
    let kw = lm_head.kw;
    let kg = lm_head.s.len() / lm_head.rows / 2;
    let mut wq = vec![0u8; rows * kw * 4];
    let mut s = vec![0u8; rows * kg * 2];
    let mut b = vec![0u8; rows * kg * 2];
    // the shard's tensor bytes are the mmap's; the offsets need not land on
    // 4-byte boundaries (a rank-five vision entry before the head shifts
    // them), so the reads go through from_le_bytes, not an aligned cast
    let w_word = |i: usize| -> u32 {
        u32::from_le_bytes(lm_head.w[i * 4..i * 4 + 4].try_into().unwrap())
    };
    let s_half = |i: usize| -> u16 {
        u16::from_le_bytes(lm_head.s[i * 2..i * 2 + 2].try_into().unwrap())
    };
    let b_half = |i: usize| -> u16 {
        u16::from_le_bytes(lm_head.b[i * 2..i * 2 + 2].try_into().unwrap())
    };
    let src_words = lm_head.w.len() / 4;
    let src_halves = lm_head.s.len() / 2;
    for (r, &id) in ids.iter().enumerate() {
        if id as usize * kw + kw > src_words || id as usize * kg + kg > src_halves {
            return Err(Error::DraftIdPastVocab);
        }
        for c in 0..kw {
            wq[(r * kw + c) * 4..(r * kw + c) * 4 + 4]
                .copy_from_slice(&w_word(id as usize * kw + c).to_le_bytes());
        }
        for g in 0..kg {
            s[(r * kg + g) * 2..(r * kg + g) * 2 + 2]
                .copy_from_slice(&s_half(id as usize * kg + g).to_le_bytes());
            b[(r * kg + g) * 2..(r * kg + g) * 2 + 2]
                .copy_from_slice(&b_half(id as usize * kg + g).to_le_bytes());
        }
    }
    Ok((wq, s, b))
}


/// The build's log (upstream pack.zig:11  Report).
#[derive(Debug, Default)]
pub struct Report {
    pub decode_tensors: usize,
    pub mlx_tensors: usize,
    pub mtp_mlx_tensors: usize,
    pub norms_around_one: bool,
    pub draft_ids: usize,
}

/// The checkpoint's quantized linear's part (upstream's Part enum over
/// Q's three tensors).
fn q_part<'a>(q: &'a Q<'a>, part: Part) -> &'a [u8] {
    match part {
        Part::Weight => q.w,
        Part::Scales => q.s,
        Part::Biases => q.b,
    }
}

#[derive(Clone, Copy)]
enum Part {
    Weight,
    Scales,
    Biases,
}

/// Row-concatenated members in the checkpoint's own MLX layout: a pure
/// byte move per member (upstream pack.zig:110  concatPart).
fn concat_part(members: &[Q<'_>], part: Part) -> Vec<u8> {
    let n: usize = members.iter().map(|m| q_part(m, part).len()).sum();
    let mut out = vec![0u8; n];
    let mut at = 0usize;
    for m in members {
        let bytes = q_part(m, part);
        out[at..at + bytes.len()].copy_from_slice(bytes);
        at += bytes.len();
    }
    out
}

/// One lane projection's two pack tensors: `.wq` tiled (or MLX's layout
/// untiled), `.sbt` group-major pairs, and the `.runs`/`.members` tables when
/// the stack is not one uniform 6/32 tiled run. Delegates to the ported
/// `pack_lane::put_lane` so mixed widths split into runs and a group of 128
/// is read as 64 (upstream pack.zig:123 putLane / pack_lane.zig:135 putLane).
fn put_lane(
    out: &mut crate::pack_io::Out,
    name: &str,
    members: &[Q<'_>],
) -> Result<(), Error> {
    use crate::pack_lane::{PackError, PutError, RunError};
    use tensorfold_safetensors::Tensor;

    let w_shapes: Vec<[usize; 2]> = members.iter().map(|m| [m.rows, m.kw]).collect();
    let t_shapes: Vec<[usize; 2]> = members
        .iter()
        .map(|m| [m.rows, m.k / m.spec.group])
        .collect();
    let list: Vec<crate::pack_lane::Q<'_>> = members
        .iter()
        .enumerate()
        .map(|(i, m)| crate::pack_lane::Q {
            w: Tensor {
                dtype: tensorfold_safetensors::DType::U32,
                shape: &w_shapes[i],
                data: m.w,
            },
            s: Tensor {
                dtype: tensorfold_safetensors::DType::BF16,
                shape: &t_shapes[i],
                data: m.s,
            },
            b: Tensor {
                dtype: tensorfold_safetensors::DType::BF16,
                shape: &t_shapes[i],
                data: m.b,
            },
            rows: m.rows,
            k: m.k,
            kw: m.kw,
            spec: m.spec,
        })
        .collect();
    crate::pack_lane::put_lane(out, name, &list).map_err(|e| match e {
        PutError::Pack(PackError::LaneRowsNotFours) => Error::UnsupportedLaneWidth,
        PutError::Run(
            RunError::EmptyLaneStack
            | RunError::TooManyLaneMembers
            | RunError::TooManyLaneRuns,
        ) => Error::MixedAffine,
        PutError::Widen(crate::pack_widen::Error::UnexpectedTensor) => Error::UnexpectedTensor,
        PutError::Widen(
            crate::pack_widen::Error::NarrowsBits
            | crate::pack_widen::Error::GroupDoesNotDivide
            | crate::pack_widen::Error::UnsupportedQuantization
            | crate::pack_widen::Error::InexactRegroup,
        ) => Error::MixedAffine,
    })
}

/// The down projection and the inject rows as one matrix: one width as
/// stored, two widened exactly to the wider (upstream pack.zig:160 hcDown).
///
/// # Errors
/// [`Error::MixedAffine`] for widths that cannot widen exactly;
/// [`Error::UnexpectedTensor`] for mismatched shapes or an empty list.
pub fn hc_down(members: &[Q<'_>]) -> Result<crate::pack_widen::OwnedQ, Error> {
    crate::pack_widen::fuse_q(members).map_err(map_widen)
}

fn map_widen(e: crate::pack_widen::Error) -> Error {
    match e {
        crate::pack_widen::Error::NarrowsBits
        | crate::pack_widen::Error::GroupDoesNotDivide
        | crate::pack_widen::Error::UnsupportedQuantization
        | crate::pack_widen::Error::InexactRegroup => Error::MixedAffine,
        crate::pack_widen::Error::UnexpectedTensor => Error::UnexpectedTensor,
    }
}

/// The hc boundary's decode tensors: the centered scale and the down/up
/// linears (upstream pack.zig:150  putHc).
#[allow(clippy::too_many_arguments)] // upstream putHc's own shape
fn put_hc(
    out: &mut crate::pack_io::Out,
    ck: &Checkpoint,
    cfg: &crate::config::Config,
    name: &str,
    stem: &str,
    inject: bool,
    allow_fused: bool,
    around_one: bool,
    wide: usize,
) -> Result<(), Error> {
    let mut down_paths = vec![format!("{stem}.input_mix_weight_down")];
    let mut fused_inject = false;
    if inject {
        let inject_path = format!("{stem}.block_inject_weight");
        let has_inject = ["weight", "scales", "biases"]
            .iter()
            .any(|part| ck.contains(&format!("{inject_path}.{part}")));
        if has_inject {
            down_paths.push(inject_path);
        } else if allow_fused {
            fused_inject = true;
        } else {
            return Err(Error::MissingTensor);
        }
    }
    let mut down: Vec<Q<'_>> = Vec::new();
    for p in &down_paths {
        down.push(qlinear(ck, cfg, p)?);
    }
    if fused_inject && down[0].rows != cfg.hc_lowrank + cfg.hc_count {
        return Err(Error::UnexpectedTensor);
    }
    let merged = hc_down(&down)?; // a pair of two widths widens to the wider (QWeights.of)
    let rows = merged.rows;
    let scale = centered_scale(
        ck,
        &format!("{stem}.hc_norm.weight"),
        around_one,
    )?;
    out.put(&format!("{name}.scale"), "F32", &[wide], scale);
    out.put(
        &format!("{name}.down.w"),
        "U32",
        &[rows, merged.kw],
        merged.w.clone(),
    );
    out.put(
        &format!("{name}.down.s"),
        "BF16",
        &[rows, merged.s.len() / rows / 2],
        merged.s.clone(),
    );
    out.put(
        &format!("{name}.down.b"),
        "BF16",
        &[rows, merged.b.len() / rows / 2],
        merged.b.clone(),
    );
    let up = qlinear(ck, cfg, &format!("{stem}.input_mix_weight_up"))?;
    out.put(
        &format!("{name}.up.w"),
        "U32",
        &[up.rows, up.kw],
        up.w.to_vec(),
    );
    out.put(
        &format!("{name}.up.s"),
        "BF16",
        &[up.rows, up.s.len() / up.rows / 2],
        up.s.to_vec(),
    );
    out.put(
        &format!("{name}.up.b"),
        "BF16",
        &[up.rows, up.b.len() / up.rows / 2],
        up.b.to_vec(),
    );
    if merged.spec.bits != 6 || merged.spec.group != 32 || up.spec.bits != 6 || up.spec.group != 32 {
        let widths: Vec<u8> = [
            merged.spec.bits as u32,
            merged.spec.group as u32,
            up.spec.bits as u32,
            up.spec.group as u32,
        ]
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect();
        out.put(&format!("{name}.widths"), "U32", &[4], widths);
    }
    Ok(())
}

/// A gate's rows stored bf16, or an affine linear dequantized on the host
/// as code * scale + bias per group (upstream pack.zig:188  Dense +
/// denseRows).
struct Dense {
    bytes: Vec<u8>,
    rows: usize,
    cols: usize,
}

fn dense_rows(
    ck: &Checkpoint,
    cfg: &crate::config::Config,
    stem: &str,
) -> Result<Dense, Error> {
    let w = ck
        .get(&format!("{stem}.weight"))
        .map_err(|_| Error::MissingTensor)?;
    if w.dtype == DType::BF16 && w.shape.len() == 2 {
        return Ok(Dense {
            bytes: w.data.to_vec(),
            rows: w.shape[0],
            cols: w.shape[1],
        });
    }
    if w.dtype != DType::U32 || w.shape.len() != 2 {
        return Err(Error::DenseRouterNotBf16);
    }
    let spec = cfg
        .quantization(stem)
        .map_err(|_| Error::DenseRouterNotBf16)?
        .ok_or(Error::DenseRouterNotBf16)?;
    let s = ck
        .get(&format!("{stem}.scales"))
        .map_err(|_| Error::MissingTensor)?;
    let b = ck
        .get(&format!("{stem}.biases"))
        .map_err(|_| Error::MissingTensor)?;
    let shape = crate::affine::matrix(
        crate::affine::Header { dtype: w.dtype, shape: w.shape, bytes: w.data.len() },
        crate::affine::Header { dtype: s.dtype, shape: s.shape, bytes: s.data.len() },
        crate::affine::Header { dtype: b.dtype, shape: b.shape, bytes: b.data.len() },
        spec,
    )
    .map_err(|e| match e {
        crate::affine::MetadataError::InvalidAffineMetadataPrecision => {
            Error::InvalidAffineMetadataPrecision
        }
        _ => Error::UnexpectedTensor,
    })?;
    let es = s.dtype.size();
    let mut out = vec![0u8; shape.n * shape.k * 2];
    let words_per_row = shape.words * 4;
    for r in 0..shape.n {
        let row = &w.data[r * words_per_row..r * words_per_row + words_per_row];
        for c in 0..shape.k {
            let g = c / spec.group;
            let s_at = (r * shape.groups + g) * es;
            let scale: f32 = match s.dtype {
                DType::BF16 => bf16_to_f32(u16::from_le_bytes(
                    s.data[s_at..s_at + 2].try_into().unwrap(),
                )),
                DType::F16 => half_to_f32(u16::from_le_bytes(
                    s.data[s_at..s_at + 2].try_into().unwrap(),
                )),
                DType::F32 => f32::from_le_bytes(
                    s.data[s_at..s_at + 4].try_into().unwrap(),
                ),
                _ => return Err(Error::InvalidAffineMetadataPrecision),
            };
            let bias: f32 = match b.dtype {
                DType::BF16 => bf16_to_f32(u16::from_le_bytes(
                    b.data[s_at..s_at + 2].try_into().unwrap(),
                )),
                DType::F16 => half_to_f32(u16::from_le_bytes(
                    b.data[s_at..s_at + 2].try_into().unwrap(),
                )),
                DType::F32 => f32::from_le_bytes(
                    b.data[s_at..s_at + 4].try_into().unwrap(),
                ),
                _ => return Err(Error::InvalidAffineMetadataPrecision),
            };
            let v: f32 =
                crate::affine::code(spec, row, c).map_err(|_| Error::UnexpectedTensor)? as f32
                    * scale
                    + bias;
            let bits = v.to_bits();
            let exp = bits & 0x7F80_0000;
            let rounded: u32 = if exp == 0x7F80_0000 {
                bits
            } else {
                bits.wrapping_add(0x7FFF).wrapping_add((bits >> 16) & 1)
            };
            out[(r * shape.k + c) * 2..(r * shape.k + c) * 2 + 2]
                .copy_from_slice(&((rounded >> 16) as u16).to_le_bytes());
        }
    }
    Ok(Dense { bytes: out, rows: shape.n, cols: shape.k })
}

/// A router's rows are the gate then the shared-expert gate, dequantized
/// on the host when affine-stored (upstream pack.zig:239  putRouter).
fn put_router(
    out: &mut crate::pack_io::Out,
    ck: &Checkpoint,
    cfg: &crate::config::Config,
    name: &str,
    gate_stem: &str,
    shared_stem: &str,
) -> Result<(), Error> {
    let gate = dense_rows(ck, cfg, gate_stem)?;
    let shared = dense_rows(ck, cfg, shared_stem)?;
    if gate.cols != shared.cols {
        return Err(Error::UnexpectedTensor);
    }
    let rows = gate.rows + shared.rows;
    let mut bytes = gate.bytes;
    bytes.extend_from_slice(&shared.bytes);
    out.put(name, "BF16", &[rows, gate.cols], bytes);
    Ok(())
}

/// A depthwise conv weight is channel-major [C, W], transposed from
/// [W, 1, C], and widened to f32 for the ple gate (upstream pack.zig:252
/// putConvSlice).
fn put_conv_slice(
    out: &mut crate::pack_io::Out,
    ck: &Checkpoint,
    name: &str,
    path: &str,
    widen_f32: bool,
) -> Result<(), Error> {
    let t = ck.get(path).map_err(|_| Error::MissingTensor)?;
    if t.shape.len() != 3 || (t.dtype != DType::BF16 && t.dtype != DType::F32) {
        return Err(Error::UnexpectedTensor);
    }
    let es = if t.dtype == DType::BF16 { 2 } else { 4 };
    let (d0, d1, d2) = (t.shape[0], t.shape[1], t.shape[2]);
    if d2 == 1 {
        // [C, W, 1]: channel-major rows as the kernel binds them
        if !widen_f32 {
            out.put(name, if t.dtype == DType::BF16 { "BF16" } else { "F32" }, &[d0, d1], t.data.to_vec());
            return Ok(());
        }
        if t.dtype != DType::BF16 {
            return Err(Error::UnexpectedTensor);
        }
        let mut bytes = vec![0u8; d0 * d1 * 4];
        for ch in 0..d0 {
            for tap in 0..d1 {
                let at = (ch * d1 + tap) * 2;
                let bits = bf16_to_f32(u16::from_le_bytes(
                    t.data[at..at + 2].try_into().unwrap(),
                )).to_bits();
                bytes[(ch * d1 + tap) * 4..(ch * d1 + tap) * 4 + 4]
                    .copy_from_slice(&bits.to_le_bytes());
            }
        }
        out.put(name, "F32", &[d0, d1], bytes);
        return Ok(());
    }
    if d1 != 1 {
        return Err(Error::UnexpectedTensor);
    }
    // [W, 1, C]: the same channels in the packed spelling, transposed into channel-major rows
    let (w, c) = (d0, d2);
    if !widen_f32 {
        let mut bytes = vec![0u8; c * w * es];
        for ch in 0..c {
            for tap in 0..w {
                let src = (tap * c + ch) * es;
                bytes[(ch * w + tap) * es..(ch * w + tap) * es + es]
                    .copy_from_slice(&t.data[src..src + es]);
            }
        }
        out.put(name, if t.dtype == DType::BF16 { "BF16" } else { "F32" }, &[c, w], bytes);
        return Ok(());
    }
    if t.dtype != DType::BF16 {
        return Err(Error::UnexpectedTensor);
    }
    let mut bytes = vec![0u8; c * w * 4];
    for ch in 0..c {
        for tap in 0..w {
            let at = (tap * c + ch) * 2;
            let bits = bf16_to_f32(u16::from_le_bytes(
                t.data[at..at + 2].try_into().unwrap(),
            )).to_bits();
            bytes[(ch * w + tap) * 4..(ch * w + tap) * 4 + 4]
                .copy_from_slice(&bits.to_le_bytes());
        }
    }
    out.put(name, "F32", &[c, w], bytes);
    Ok(())
}

/// One export_mlx_proj-style projection: `.mw` the checkpoint's packed
/// words, `.ms`/`.mb` its scales and biases (upstream pack.zig:582
/// putMlxProjection).
fn put_mlx_projection(
    out: &mut crate::pack_io::Out,
    ck: &Checkpoint,
    cfg: &crate::config::Config,
    name: &str,
    members: &[&str],
    stem: &str,
) -> Result<(), Error> {
    let mut list: Vec<Q<'_>> = Vec::new();
    for n in members {
        list.push(qlinear(ck, cfg, &format!("{stem}.{n}"))?);
    }
    mlx_projection(out, name, &list)
}

/// The members' MLX bytes in member order; 6/32 alone keeps its 2-D shapes,
/// other widths go flat with a `.parts` table of each member's rows, bits
/// and group (upstream pack.zig:511 mlxProjection).
///
/// # Errors
/// [`Error::UnexpectedTensor`] for an empty projection or a member whose
/// table width disagrees with its rows.
pub fn mlx_projection(
    out: &mut crate::pack_io::Out,
    name: &str,
    list: &[Q<'_>],
) -> Result<(), Error> {
    let Some(first) = list.first() else {
        return Err(Error::UnexpectedTensor);
    };
    let mut rows = 0usize;
    for m in list {
        rows = rows.checked_add(m.rows).ok_or(Error::UnexpectedTensor)?;
    }
    let six = list
        .iter()
        .all(|m| m.spec.bits == 6 && m.spec.group == 32);
    let w = concat_part(list, Part::Weight);
    let s = concat_part(list, Part::Scales);
    let b = concat_part(list, Part::Biases);
    let groups = first.s.len() / first.rows / 2;
    if six {
        out.put(&format!("{name}.mw"), "U32", &[rows, first.kw], w);
        out.put(&format!("{name}.ms"), "BF16", &[rows, groups], s);
        out.put(&format!("{name}.mb"), "BF16", &[rows, groups], b);
        return Ok(());
    }
    // the uniform packs keep their bytes and shapes; members of other widths go flat, in member order
    out.put(&format!("{name}.mw"), "U32", &[w.len() / 4], w);
    out.put(&format!("{name}.ms"), "BF16", &[s.len() / 2], s);
    out.put(&format!("{name}.mb"), "BF16", &[b.len() / 2], b);
    let mut parts = Vec::with_capacity(list.len() * 12);
    for m in list {
        parts.extend_from_slice(&(m.rows as u32).to_le_bytes());
        parts.extend_from_slice(&u32::from(m.spec.bits).to_le_bytes());
        parts.extend_from_slice(&(m.spec.group as u32).to_le_bytes());
    }
    out.put(&format!("{name}.parts"), "U32", &[list.len(), 3], parts);
    Ok(())
}

/// The mtp.* decode tensors: the MTP layer's hc/att/moe classes, its
/// norms, and the draft head over the id list (upstream pack.zig:599
/// putMtp).
fn put_mtp(
    out: &mut crate::pack_io::Out,
    ck: &Checkpoint,
    cfg: &crate::config::Config,
    ids: &[u32],
    report: &Report,
    wide: usize,
) -> Result<(), Error> {
    let layer_stem = "language_model.mtp.layers.0";
    put_hc(out, ck, cfg, "mtp.ahc", &format!("{layer_stem}.attn_hyper_connection"), true, false, report.norms_around_one, wide)?;
    put_hc(out, ck, cfg, "mtp.mhc", &format!("{layer_stem}.mlp_hyper_connection"), true, false, report.norms_around_one, wide)?;
    put_router(out, ck, cfg, "mtp.moe.router", &format!("{layer_stem}.mlp.gate"), &format!("{layer_stem}.mlp.shared_expert_gate"))?;
    let proj_names = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.indexer.index_qk_proj"];
    let mut proj_members: Vec<Q<'_>> = Vec::new();
    for n in proj_names {
        proj_members.push(qlinear(ck, cfg, &format!("{layer_stem}.{n}"))?);
    }
    put_lane(out, "mtp.att.proj", &proj_members)?;
    let o = qlinear(ck, cfg, &format!("{layer_stem}.self_attn.o_proj"))?;
    put_lane(out, "mtp.att.o", std::slice::from_ref(&o))?;
    for (n, pack_name) in [("q_norm.weight", "qn"), ("k_norm.weight", "kn")] {
        let scale = centered_scale(ck, &format!("{layer_stem}.self_attn.{n}"), report.norms_around_one)?;
        out.put(&format!("mtp.att.{pack_name}"), "F32", &[cfg.head_dim], scale);
    }
    for (n, pack_name) in [("q_layernorm.weight", "iqn"), ("k_layernorm.weight", "pool")] {
        let scale = centered_scale(ck, &format!("{layer_stem}.self_attn.indexer.{n}"), report.norms_around_one)?;
        out.put(&format!("mtp.att.{pack_name}"), "F32", &[cfg.index_dim], scale);
    }
    put_hc(out, ck, cfg, "mtp.mix", "language_model.mtp.hyper_connection_mixer", false, false, report.norms_around_one, wide)?;
    let fce = qlinear(ck, cfg, "language_model.mtp.fc_embedding")?;
    put_lane(out, "mtp.fce", std::slice::from_ref(&fce))?;
    let fch = qlinear(ck, cfg, "language_model.mtp.fc_hidden")?;
    put_lane(out, "mtp.fch", std::slice::from_ref(&fch))?;
    let enorm = centered_scale(ck, "language_model.mtp.pre_fc_norm_embedding.weight", report.norms_around_one)?;
    out.put("mtp.enorm.scale", "F32", &[cfg.hidden], enorm);
    let hnorm = centered_scale(ck, "language_model.mtp.pre_fc_norm_hidden.weight", report.norms_around_one)?;
    out.put("mtp.hnorm.scale", "F32", &[wide], hnorm);
    let head = qlinear(ck, cfg, "language_model.lm_head")?;
    let (wq, s, b) = gather_draft_head(&head, ids)?;
    let gathered = Q {
        w: &wq,
        s: &s,
        b: &b,
        rows: ids.len(),
        k: head.k,
        kw: head.kw,
        spec: head.spec,
    };
    put_lane(out, "mtp.draft", std::slice::from_ref(&gathered))?;
    Ok(())
}

/// Build the three packs into `out_dir`. A null draft vocab omits the mtp
/// tensors. Dims come from the checkpoint (upstream pack.zig:386  build).
pub fn build(
    model_dir: &std::path::Path,
    out_dir: &std::path::Path,
    draft_vocab: Option<&str>,
) -> Result<Report, Error> {
    let root = tensorfold_core::digest_cache::environment_root().map_err(|_| Error::UnexpectedTensor)?;
    build_with_cache(model_dir, out_dir, draft_vocab, root.as_deref())
}

/// Build the three packs into `out_dir`, recording source digests under
/// `root` (upstream pack.zig:337 buildWithCache).
pub fn build_with_cache(
    model_dir: &std::path::Path,
    out_dir: &std::path::Path,
    draft_vocab: Option<&str>,
    root: Option<&std::path::Path>,
) -> Result<Report, Error> {
    let cfg = crate::config::Config::read(model_dir.to_str().ok_or(Error::UnexpectedTensor)?)
        .map_err(|_| Error::UnexpectedTensor)?;
    let identity = crate::pack_io::identity_with_content(
        model_dir.to_str().ok_or(Error::UnexpectedTensor)?,
        root,
        true,
    )
    .map_err(|_| Error::UnexpectedTensor)?;
    // The parsed index is dropped before any output buffer is built
    // (upstream 17476af67). Only the derived source properties survive.
    let (text_root, spelling, ngram_layout, has_mtp, mtp_root) = {
        let index_text = std::fs::read_to_string(model_dir.join("model.safetensors.index.json"))
            .map_err(|_| Error::UnexpectedTensor)?;
        let parsed: serde_json::Value = serde_json::from_str(&index_text).map_err(|_| Error::UnexpectedTensor)?;
        let weight_map = parsed
            .get("weight_map")
            .and_then(|v| v.as_object())
            .ok_or(Error::UnexpectedTensor)?;
        (
            crate::index::text_root(weight_map).map_err(|_| Error::UnexpectedTensor)?,
            crate::index::ngram_spelling(weight_map),
            crate::index::ngram_layout(weight_map, &cfg).map_err(|_| Error::UnexpectedTensor)?,
            cfg.mtp.layers > 0 && crate::index::has_mtp(weight_map),
            crate::index::mtp_root(weight_map),
        )
    };
    let allow_fused = text_root.is_empty();
    // Bare text checkpoints have no vision tensors to skip; prefixed ones
    // retain the language_model-only filtered open.
    let ck = if allow_fused {
        Checkpoint::open(model_dir).map_err(|_| Error::UnexpectedTensor)?
    } else {
        Checkpoint::open_prefix(model_dir, text_root).map_err(|_| Error::UnexpectedTensor)?
    };
    let wide = cfg.wide().map_err(|_| Error::UnexpectedTensor)?;
    let mut report = Report {
        norms_around_one: norms_around_one_with(&ck, &cfg, wide, text_root)?,
        ..Default::default()
    };
    let ngram_count = crate::index::ngram_table_count(&cfg, ngram_layout)
        .map_err(|_| Error::UnexpectedTensor)?;
    crate::pack_raw::check_all(
        &ck,
        &ck,
        &cfg,
        text_root,
        mtp_root,
        spelling,
        ngram_count,
        has_mtp,
    )?;

    // pack.safetensors: the decode layout, tensor for tensor as build_pack emits it.
    let mut decode = crate::pack_io::Out::init();
    let eps: Vec<u8> = cfg.eps.to_le_bytes().to_vec();
    decode.put("eps", "F32", &[1], eps);
    for i in 0..cfg.layers {
            let stem = format!("{text_root}model.layers.{i}");
        put_hc(&mut decode, &ck, &cfg, &format!("L{i}.ahc"), &format!("{stem}.attn_hyper_connection"), true, allow_fused, report.norms_around_one, wide)?;
        put_hc(&mut decode, &ck, &cfg, &format!("L{i}.mhc"), &format!("{stem}.mlp_hyper_connection"), true, allow_fused, report.norms_around_one, wide)?;
        put_router(&mut decode, &ck, &cfg, &format!("L{i}.moe.router"), &format!("{stem}.mlp.gate"), &format!("{stem}.mlp.shared_expert_gate"))?;
            if cfg.kind(i).map_err(|_| Error::UnexpectedTensor)? == crate::config::Kind::LinearAttention {
            let in_names = ["linear_attn.in_proj_qkv", "linear_attn.in_proj_z", "linear_attn.in_proj_b", "linear_attn.in_proj_a"];
            let mut in_members: Vec<Q<'_>> = Vec::new();
            for n in in_names {
                in_members.push(qlinear(&ck, &cfg, &format!("{stem}.{n}"))?);
            }
            put_lane(&mut decode, &format!("L{i}.gdn.in"), &in_members)?;
            let out_proj = qlinear(&ck, &cfg, &format!("{stem}.linear_attn.out_proj"))?;
            put_lane(&mut decode, &format!("L{i}.gdn.out"), std::slice::from_ref(&out_proj))?;
            put_conv_slice(&mut decode, &ck, &format!("L{i}.gdn.conv"), &format!("{stem}.linear_attn.conv1d.weight"), false)?;
            let alog = ck.get(&format!("{stem}.linear_attn.A_log")).map_err(|_| Error::MissingTensor)?;
            if alog.shape.len() != 1 || (alog.dtype != DType::BF16 && alog.dtype != DType::F32) {
                return Err(Error::UnexpectedTensor);
            }
            // Gdn ALOG and DT are bf16 in the pack, copied when stored as bf16 and rounded from f32 otherwise.
            let mut alog16 = vec![0u8; alog.shape[0] * 2];
            if alog.dtype == DType::BF16 {
                alog16.copy_from_slice(alog.data);
            } else {
                for j in 0..alog.shape[0] {
                    let bits = u32::from_le_bytes(alog.data[j * 4..j * 4 + 4].try_into().unwrap());
                    alog16[j * 2..j * 2 + 2].copy_from_slice(&f32_to_bf16(bits).to_le_bytes());
                }
            }
            decode.put(&format!("L{i}.gdn.alog"), "BF16", &[alog.shape[0]], alog16);
            let dt = ck.get(&format!("{stem}.linear_attn.dt_bias")).map_err(|_| Error::MissingTensor)?;
            if dt.shape.len() != 1 || (dt.dtype != DType::BF16 && dt.dtype != DType::F32) {
                return Err(Error::UnexpectedTensor);
            }
            let mut dt16 = vec![0u8; dt.shape[0] * 2];
            if dt.dtype == DType::BF16 {
                dt16.copy_from_slice(dt.data);
            } else {
                for j in 0..dt.shape[0] {
                    let bits = u32::from_le_bytes(dt.data[j * 4..j * 4 + 4].try_into().unwrap());
                    dt16[j * 2..j * 2 + 2].copy_from_slice(&f32_to_bf16(bits).to_le_bytes());
                }
            }
            decode.put(&format!("L{i}.gdn.dt"), "BF16", &[dt.shape[0]], dt16);
            let norm = ck.get(&format!("{stem}.linear_attn.norm.weight")).map_err(|_| Error::MissingTensor)?;
            if norm.dtype != DType::BF16 || norm.shape.len() != 1 {
                return Err(Error::UnexpectedTensor);
            }
            decode.put(&format!("L{i}.gdn.norm"), "BF16", &[norm.shape[0]], norm.data.to_vec());
        } else {
            let proj_names = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.indexer.index_qk_proj"];
            let mut proj_members: Vec<Q<'_>> = Vec::new();
            for n in proj_names {
                proj_members.push(qlinear(&ck, &cfg, &format!("{stem}.{n}"))?);
            }
            put_lane(&mut decode, &format!("L{i}.att.proj"), &proj_members)?;
            let o = qlinear(&ck, &cfg, &format!("{stem}.self_attn.o_proj"))?;
            put_lane(&mut decode, &format!("L{i}.att.o"), std::slice::from_ref(&o))?;
            for (n, pack_name) in [("q_norm.weight", "qn"), ("k_norm.weight", "kn")] {
                let scale = centered_scale(&ck, &format!("{stem}.self_attn.{n}"), report.norms_around_one)?;
                decode.put(&format!("L{i}.att.{pack_name}"), "F32", &[cfg.head_dim], scale);
            }
            for (n, pack_name) in [("q_layernorm.weight", "iqn"), ("k_layernorm.weight", "pool")] {
                let scale = centered_scale(&ck, &format!("{stem}.self_attn.indexer.{n}"), report.norms_around_one)?;
                decode.put(&format!("L{i}.att.{pack_name}"), "F32", &[cfg.index_dim], scale);
            }
        }
    }
    put_hc(&mut decode, &ck, &cfg, "mix", &format!("{text_root}model.hyper_connection_mixer"), false, false, report.norms_around_one, wide)?;
    let head = qlinear(&ck, &cfg, &format!("{text_root}lm_head"))?;
    put_lane(&mut decode, "head", std::slice::from_ref(&head))?;
    let mut ple_layer: Option<usize> = None;
    for (i, ple) in cfg.ple.iter().enumerate().take(cfg.layers) {
        if *ple {
            ple_layer = Some(i);
        }
    }
    if let Some(pl) = ple_layer {
            let stem = format!("{text_root}model.layers.{pl}");
        let key = qlinear(&ck, &cfg, &format!("{stem}.ple.key_proj"))?;
        let value = qlinear(&ck, &cfg, &format!("{stem}.ple.value_proj"))?;
        put_lane(&mut decode, "ple.kv", &[key, value])?;
        for (n, pack_name) in [("norm_key.weight", "ks"), ("norm_query.weight", "qs"), ("norm_conv.weight", "cs")] {
            let scale = centered_scale(&ck, &format!("{stem}.ple.{n}"), report.norms_around_one)?;
            decode.put(&format!("ple.{pack_name}"), "F32", &[wide], scale);
        }
        put_conv_slice(&mut decode, &ck, "ple.conv", &format!("{stem}.ple.conv1d.weight"), true)?;
        table_scale(&ck, &format!("{stem}.ple.ple_embedding.ngram_embedding.weight_scale"))?;
        let starts = ple_starts(&ck, &cfg, pl, text_root, spelling, ngram_layout)?;
        decode.put("ple.starts", "U32", &[8], starts);
    }
    if let Some(vocab_path) = draft_vocab.filter(|_| has_mtp) {
        let ids = draft_id_list(vocab_path, cfg.vocab)?;
        report.draft_ids = ids.len();
        put_mtp(&mut decode, &ck, &cfg, &ids, &report, wide)?;
        decode.put("mtp.draft_ids", "U32", &[ids.len()], ids.iter().flat_map(|v| v.to_le_bytes()).collect());
    }
    report.decode_tensors = decode.names.len();
    decode
        .write(&out_dir.join("pack.safetensors").to_string_lossy(), &identity)
        .map_err(|_| Error::UnexpectedTensor)?;

    // pack_mlx.safetensors: the prompt path's projections in the checkpoint's own MLX layout.
    let mut mlx = crate::pack_io::Out::init();
    for i in 0..cfg.layers {
        let stem = format!("{text_root}model.layers.{i}");
            if cfg.kind(i).map_err(|_| Error::UnexpectedTensor)? == crate::config::Kind::LinearAttention {
            put_mlx_projection(&mut mlx, &ck, &cfg, &format!("L{i}.gdn.in"), &["linear_attn.in_proj_qkv", "linear_attn.in_proj_z", "linear_attn.in_proj_b", "linear_attn.in_proj_a"], &stem)?;
            put_mlx_projection(&mut mlx, &ck, &cfg, &format!("L{i}.gdn.out"), &["linear_attn.out_proj"], &stem)?;
        } else {
            put_mlx_projection(&mut mlx, &ck, &cfg, &format!("L{i}.att.proj"), &["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.indexer.index_qk_proj"], &stem)?;
            put_mlx_projection(&mut mlx, &ck, &cfg, &format!("L{i}.att.o"), &["self_attn.o_proj"], &stem)?;
        }
    }
    if let Some(pl) = ple_layer {
            let stem = format!("{text_root}model.layers.{pl}");
        put_mlx_projection(&mut mlx, &ck, &cfg, "ple.kv", &["ple.key_proj", "ple.value_proj"], &stem)?;
    }
    report.mlx_tensors = mlx.names.len();
    mlx
        .write(&out_dir.join("pack_mlx.safetensors").to_string_lossy(), &identity)
        .map_err(|_| Error::UnexpectedTensor)?;

    // pack_mtp_mlx.safetensors: the MTP head's prompt projections, independent of the draft vocabulary.
    if has_mtp {
        let mut mtp_mlx = crate::pack_io::Out::init();
        let mtp_stem = "language_model.mtp.layers.0";
        put_mlx_projection(&mut mtp_mlx, &ck, &cfg, "mtp.att.proj", &["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.indexer.index_qk_proj"], mtp_stem)?;
        put_mlx_projection(&mut mtp_mlx, &ck, &cfg, "mtp.fce", &["fc_embedding"], "language_model.mtp")?;
        put_mlx_projection(&mut mtp_mlx, &ck, &cfg, "mtp.fch", &["fc_hidden"], "language_model.mtp")?;
        report.mtp_mlx_tensors = mtp_mlx.names.len();
        mtp_mlx
            .write(&out_dir.join("pack_mtp_mlx.safetensors").to_string_lossy(), &identity)
            .map_err(|_| Error::UnexpectedTensor)?;
    }
    Ok(report)
}


#[cfg(test)]
mod tests {
    use super::*;

    /// A seeded `Q` over the test-only lane synthetic (upstream
    /// pack_widen_test.zig:10 synthetic).
    fn synthetic(seed: u8, rows: usize, k: usize, bits: u8, group: usize) -> Q<'static> {
        let q = crate::pack_lane::synthetic(seed, rows, k, bits, group);
        Q {
            w: q.w.data,
            s: q.s.data,
            b: q.b.data,
            rows: q.rows,
            k: q.k,
            kw: q.kw,
            spec: q.spec,
        }
    }

    /// The test's own FP64 dequantizer (upstream `core/quant/mlx.zig`
    /// reference): code * scale + bias per group, exact bf16 values.
    fn dequant(q: &Q<'_>) -> Vec<f64> {
        fn word(bytes: &[u8], at: usize) -> u32 {
            u32::from_le_bytes(bytes[at * 4..at * 4 + 4].try_into().unwrap())
        }
        fn code_at(bytes: &[u8], row_word: usize, bit: usize) -> u64 {
            let at = row_word + (bit >> 5);
            let lo = u64::from(word(bytes, at));
            let hi = if (bit & 31) != 0 && (at + 2) * 4 <= bytes.len() {
                u64::from(word(bytes, at + 1))
            } else {
                0
            };
            (lo | (hi << 32)) >> (bit & 31)
        }
        fn bf16(bits: u16) -> f64 {
            f64::from(f32::from_bits(u32::from(bits) << 16))
        }
        let group = q.spec.group;
        let bits = usize::from(q.spec.bits);
        let mask = (1u64 << bits) - 1;
        let groups = q.k / group;
        let mut out = Vec::with_capacity(q.rows * q.k);
        for r in 0..q.rows {
            for c in 0..q.k {
                let code = code_at(q.w, r * q.kw * 4 / 4, c * bits) & mask;
                let g = (r * groups + c / group) * 2;
                let scale = bf16(u16::from_le_bytes(q.s[g..g + 2].try_into().unwrap()));
                let bias = bf16(u16::from_le_bytes(q.b[g..g + 2].try_into().unwrap()));
                out.push(code as f64 * scale + bias);
            }
        }
        out
    }

    fn same_bits(want: &[f64], got: &[f64]) {
        assert_eq!(want.len(), got.len());
        for (x, y) in want.iter().zip(got) {
            assert_eq!(x.to_bits(), y.to_bits());
        }
    }

    /// Upstream: `pack_hc_test.zig:15  test "oQ4e's 4/64 down with a 5/64 inject packs as one 5/64 matrix holding the same values"`.
    #[test]
    fn hc_down_widens_a_mixed_pair_to_the_wider_width_and_keeps_the_same_values() {
        let down = synthetic(11, 64, 1024, 4, 64);
        let inject = synthetic(12, 32, 1024, 5, 64);
        let both = hc_down(&[down, inject]).unwrap();
        assert_eq!(both.spec.bits, 5);
        assert_eq!(both.spec.group, 64);
        assert_eq!(both.rows, 96);
        let got = dequant(&both.as_q());
        same_bits(&dequant(&down), &got[..64 * 1024]);
        same_bits(&dequant(&inject), &got[64 * 1024..]);
        // one width keeps its bytes: the uniform pair is a plain row concatenation
        let same = hc_down(&[down, synthetic(13, 32, 1024, 4, 64)]).unwrap();
        assert_eq!(down.w, &same.w[..down.w.len()]);
    }

    /// Upstream: `pack_hc_test.zig:33  test "the up projection's 320 inputs can't be stored in groups of 128, so it packs at its stored width"`.
    #[test]
    fn affine_matrix_refuses_320_inputs_at_group_128_and_reads_them_at_group_64() {
        let w_shape = [64usize, 80];
        let s_shape = [64usize, 3];
        let t_shape = [64usize, 5];
        fn header<'a>(
            shape: &'a [usize],
            dtype: tensorfold_safetensors::DType,
            cols: usize,
        ) -> crate::affine::Header<'a> {
            crate::affine::Header {
                dtype,
                shape,
                bytes: 64 * cols * dtype.size(),
            }
        }
        // 8-bit codes over 320 inputs are 80 words a row; three groups of 128 would need 96
        let at128 = crate::affine::matrix(
            header(&w_shape, tensorfold_safetensors::DType::U32, 80),
            header(&s_shape, tensorfold_safetensors::DType::BF16, 3),
            header(&s_shape, tensorfold_safetensors::DType::BF16, 3),
            Spec::init(8, 128).unwrap(),
        );
        assert_eq!(at128, Err(crate::affine::MetadataError::InvalidAffineShape));
        let at64 = crate::affine::matrix(
            header(&w_shape, tensorfold_safetensors::DType::U32, 80),
            header(&t_shape, tensorfold_safetensors::DType::BF16, 5),
            header(&t_shape, tensorfold_safetensors::DType::BF16, 5),
            Spec::init(8, 64).unwrap(),
        )
        .unwrap();
        assert_eq!(at64.k, 320);
    }

    /// Upstream: `pack_hc_test.zig:45  test "a prompt projection of several widths keeps each member's bytes in order and tells their widths"`.
    #[test]
    fn mlx_projection_keeps_mixed_member_bytes_in_order_and_writes_parts() {
        let mut out = crate::pack_io::Out::init();
        let q = synthetic(21, 64, 256, 3, 64);
        let v = synthetic(22, 32, 256, 8, 128);
        mlx_projection(&mut out, "L3.att.proj", &[q, v]).unwrap();
        let at = |names: &[String], name: &str| names.iter().position(|x| x == name).unwrap();
        let mw_at = at(&out.names, "L3.att.proj.mw");
        let mw = &out.blobs[mw_at];
        assert_eq!(q.w, &mw[..q.w.len()]);
        assert_eq!(v.w, &mw[q.w.len()..]);
        assert_eq!(out.shapes[mw_at], vec![mw.len() / 4]);
        let parts_at = at(&out.names, "L3.att.proj.parts");
        let mut want_parts = Vec::new();
        for v in [64u32, 3, 64, 32, 8, 128] {
            want_parts.extend_from_slice(&v.to_le_bytes());
        }
        assert_eq!(out.blobs[parts_at], want_parts);
        // 6/32 members write the pinned 2-D shapes and no table
        let six = [synthetic(23, 32, 256, 6, 32), synthetic(24, 32, 256, 6, 32)];
        mlx_projection(&mut out, "L7.att.proj", &six).unwrap();
        let seven = at(&out.names, "L7.att.proj.mw");
        assert_eq!(out.shapes[seven], vec![64, 48]);
        for n in &out.names {
            assert_ne!(n, "L7.att.proj.parts");
        }
    }

    /// The port's own pin: tileWeight's permutation and packScales'
    /// group-major pairs.
    #[test]
    fn tile_weight_and_pack_scales_pin() {
        // 2 rows tiled nt=2 at a time, kw=4, w=2: two groups a row
        // row 0: words [0, 1 | 2, 3], row 1: [4, 5 | 6, 7]
        let words: Vec<u32> = (0..8).collect();
        let flat: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let packed = tile_weight(&flat, 2, 4, 2, 2);
        let pw: Vec<u32> = packed
            .chunks_exact(4)
            .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
            .collect();
        // tile 0 (rows 0-1), group 0: row 0's [0, 1] then row 1's [4, 5]
        assert_eq!(0, pw[0]);
        assert_eq!(1, pw[1]);
        assert_eq!(4, pw[2]);
        assert_eq!(5, pw[3]);
        // tile 0, group 1: row 0's [2, 3] then row 1's [6, 7]
        assert_eq!(2, pw[4]);
        assert_eq!(3, pw[5]);
        assert_eq!(6, pw[6]);
        assert_eq!(7, pw[7]);

        // packScales: two members (2 rows, 2 groups each), group-major
        let s0: Vec<u8> = [1u16, 2, 3, 4].iter().flat_map(|v| v.to_le_bytes()).collect();
        let b0: Vec<u8> = [10u16, 20, 30, 40].iter().flat_map(|v| v.to_le_bytes()).collect();
        let s1: Vec<u8> = [5u16, 6, 7, 8].iter().flat_map(|v| v.to_le_bytes()).collect();
        let b1: Vec<u8> = [50u16, 60, 70, 80].iter().flat_map(|v| v.to_le_bytes()).collect();
        let q0 = Q { w: &[], s: &s0, b: &b0, rows: 2, k: 64, kw: 1, spec: Spec::init(6, 32).unwrap() };
        let q1 = Q { w: &[], s: &s1, b: &b1, rows: 2, k: 64, kw: 1, spec: Spec::init(6, 32).unwrap() };
        let packed = pack_scales(&[q0, q1]);
        let p16: Vec<u16> = packed
            .chunks_exact(2)
            .map(|b| u16::from_le_bytes(b.try_into().unwrap()))
            .collect();
        // the checkpoint's scales are row-major [row][group]: group 0
        // gathers m0's (1, 10), (3, 30) then m1's (5, 50), (7, 70)
        assert_eq!(1, p16[0]);
        assert_eq!(10, p16[1]);
        assert_eq!(3, p16[2]);
        assert_eq!(30, p16[3]);
        assert_eq!(5, p16[4]);
        assert_eq!(50, p16[5]);
        // group 1: m0's (2, 20), (4, 40) then m1's (6, 60), (8, 80)
        assert_eq!(2, p16[8]);
        assert_eq!(20, p16[9]);
        assert_eq!(8, p16[14]);
        assert_eq!(80, p16[15]);
    }

    /// The centered scale: around_one subtracts and adds one back; around
    /// zero stores the raw value widened.
    #[test]
    fn the_centered_scale_round_trips() {
        let gamma: Vec<u16> = [0x3F80u16, 0x4000, 0x3F00].to_vec(); // 1.0, 2.0, 0.5
        let bytes: Vec<u8> = gamma.iter().flat_map(|v| v.to_le_bytes()).collect();
        let n = 3usize;
        let header = format!(
            "{{\"test.weight\":{{\"dtype\":\"BF16\",\"shape\":[{n}],\"data_offsets\":[0,{}]}}}}",
            n * 2
        );
        let dir = std::env::temp_dir().join(format!("flash-centered-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        // the safetensors convention: the header space-pads so the data
        // starts 4-byte aligned, and the padded length is what's recorded
        let mut padded = header.clone();
        while (8 + padded.len()) % 4 != 0 {
            padded.push(' ');
        }
        let mut file_data = Vec::new();
        file_data.extend_from_slice(&(padded.len() as u64).to_le_bytes());
        file_data.extend_from_slice(padded.as_bytes());
        file_data.extend_from_slice(&bytes);
        std::fs::write(dir.join("model.safetensors"), &file_data).unwrap();
        let ck = Checkpoint::open(&dir).unwrap();
        let around_one = centered_scale(&ck, "test.weight", true).unwrap();
        let out32: Vec<f32> = around_one
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect();
        assert_eq!(1.0, out32[0]); // 1 + (1 - 1)
        assert_eq!(2.0, out32[1]); // 1 + (2 - 1)
        assert_eq!(0.5, out32[2]); // 1 + (0.5 - 1)
        let around_zero = centered_scale(&ck, "test.weight", false).unwrap();
        let out32: Vec<f32> = around_zero
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect();
        assert_eq!(2.0, out32[0]); // 1 + 1
        assert_eq!(3.0, out32[1]); // 1 + 2
        assert_eq!(1.5, out32[2]); // 1 + 0.5
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The draft vocabulary: sorted, padded to 64, past-vocab refused.
    #[test]
    fn the_draft_vocab_sorts_pads_and_refuses() {
        let dir = std::env::temp_dir().join(format!("flash-draft-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("draft_ids.txt");
        // 70 listed ids pad to 128 with the lowest unused; the whole list
        // sorts, so the 58 pads (0..58) lead and the listed follow
        std::fs::write(&path, (100u32..170).map(|i| i.to_string()).collect::<Vec<_>>().join("\n")).unwrap();
        let ids = draft_id_list(path.to_str().unwrap(), 1000).unwrap();
        assert_eq!(128, ids.len()); // padded to a multiple of 64
        assert_eq!(0, ids[0]); // the pads sort first
        assert_eq!(57, ids[57]); // the last pad
        assert_eq!(100, ids[58]); // the first listed
        assert_eq!(169, ids[127]); // the last listed
        // an id past the vocabulary refuses
        std::fs::write(&path, "500\n2000\n").unwrap();
        assert_eq!(Err(Error::DraftIdPastVocab), draft_id_list(path.to_str().unwrap(), 1000));
        // empty refuses
        std::fs::write(&path, "").unwrap();
        assert_eq!(Err(Error::BadDraftVocab), draft_id_list(path.to_str().unwrap(), 1000));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The f32/bf16 conversions: round-half-even, infinities keep their
    /// top half.
    #[test]
    fn the_bf16_conversions_pin() {
        assert_eq!(0x3F80, f32_to_bf16(1.0f32.to_bits()));
        assert_eq!(0x4000, f32_to_bf16(2.0f32.to_bits()));
        // round-half-even: 1.0 + 2^-8 (the tie, low half exactly 0x8000)
        // rounds down to the even mantissa 0x3F80
        assert_eq!(0x3F80, f32_to_bf16((1.0f32 + 2.0f32.powi(-8)).to_bits()));
        // 1.0 + 2^-8 + 2^-9 (past the tie) rounds up
        assert_eq!(0x3F81, f32_to_bf16((1.0f32 + 3.0f32 * 2.0f32.powi(-9)).to_bits()));
        // below the tie rounds down: 1.0 + 2^-9
        assert_eq!(0x3F80, f32_to_bf16((1.0f32 + 2.0f32.powi(-9)).to_bits()));
        // infinity keeps its top half
        assert_eq!(0x7F80, f32_to_bf16(f32::INFINITY.to_bits()));
        // bf16 to f32: the top half
        assert_eq!(1.0, bf16_to_f32(0x3F80));
        assert_eq!(f32::INFINITY, bf16_to_f32(0x7F80));
    }

    fn lane_q(q: crate::pack_lane::Q<'static>) -> Q<'static> {
        Q {
            w: q.w.data,
            s: q.s.data,
            b: q.b.data,
            rows: q.rows,
            k: q.k,
            kw: q.kw,
            spec: q.spec,
        }
    }

    /// A group-128 quantized linear is accepted at its declared width; the
    /// stale `Group128NotPacked` refusal is gone (upstream pack.zig:43
    /// qlinearAt has no group-128 branch).
    #[test]
    fn qlinear_reads_a_group_128_linear_at_its_declared_width() {
        let dir = std::env::temp_dir().join(format!("flash-pack-g128-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        // 2 rows, K = 256, 8-bit group 128: 64 words a row, 2 groups a row
        let rows = 2usize;
        let k = 256usize;
        let words: Vec<u8> = (0..rows * 64)
            .flat_map(|i| (i as u32).to_le_bytes())
            .collect();
        let table: Vec<u8> = (0..rows * 2)
            .flat_map(|i| (0x3F80u16 + i as u16).to_le_bytes())
            .collect();
        let header = format!(
            "{{\"w.weight\":{{\"dtype\":\"U32\",\"shape\":[{rows},64],\"data_offsets\":[0,{}]}},\
             \"w.scales\":{{\"dtype\":\"BF16\",\"shape\":[{rows},2],\"data_offsets\":[{},{}]}},\
             \"w.biases\":{{\"dtype\":\"BF16\",\"shape\":[{rows},2],\"data_offsets\":[{},{}]}}}}",
            words.len(),
            words.len(),
            words.len() + table.len(),
            words.len() + table.len(),
            words.len() + 2 * table.len(),
        );
        let mut padded = header;
        while (8 + padded.len()) % 4 != 0 {
            padded.push(' ');
        }
        let mut image = Vec::new();
        image.extend_from_slice(&(padded.len() as u64).to_le_bytes());
        image.extend_from_slice(padded.as_bytes());
        image.extend_from_slice(&words);
        image.extend_from_slice(&table);
        image.extend_from_slice(&table);
        std::fs::write(dir.join("model.safetensors"), &image).unwrap();

        let fixture = include_str!("../fixtures/config.json")
            .replace("\"group_size\": 32", "\"group_size\": 128")
            .replace("\"bits\": 6", "\"bits\": 8");
        let cfg = crate::config::parse(fixture.as_bytes()).unwrap();
        assert_eq!((8, 128), (cfg.global_affine.bits, cfg.global_affine.group));
        let ck = Checkpoint::open(&dir).unwrap();
        let q = qlinear(&ck, &cfg, "w").unwrap();
        assert_eq!((2usize, 256usize, 64usize), (q.rows, k, q.kw));
        assert_eq!((8u8, 128usize), (q.spec.bits, q.spec.group));
        assert_eq!(words.len(), q.w.len());
        assert_eq!(table.len(), q.s.len());
        assert_eq!(table.len(), q.b.len());

        // a scale table that disagrees with K / group is still refused
        let bad = include_str!("../fixtures/config.json")
            .replace("\"group_size\": 32", "\"group_size\": 64")
            .replace("\"bits\": 6", "\"bits\": 8");
        let bad_cfg = crate::config::parse(bad.as_bytes()).unwrap();
        assert!(matches!(
            qlinear(&ck, &bad_cfg, "w"),
            Err(Error::UnexpectedTensor)
        ));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The pack's lane writer regroups a group-128 member to the lane's 64
    /// and writes the `.runs` table naming the width, mirroring upstream
    /// `pack_lane_test.zig:79` (the 6/64 + 6/128 one-run regroup).
    #[test]
    fn put_lane_regroups_group_128_and_writes_the_runs_table() {
        let a = lane_q(crate::pack_lane::synthetic(4, 32, 256, 6, 64));
        let b = lane_q(crate::pack_lane::synthetic(5, 32, 256, 6, 128));
        let mut out = crate::pack_io::Out::init();
        put_lane(&mut out, "L3.att.proj", &[a, b]).unwrap();
        let at = |name: &str| out.names.iter().position(|n| n == name).unwrap();
        assert_eq!(3, out.names.len());
        let sbt = at("L3.att.proj.sbt");
        assert_eq!(&[4usize, 64, 2], out.shapes[sbt].as_slice());
        let runs: Vec<u32> = out.blobs[at("L3.att.proj.runs")]
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(vec![6, 64, 64], runs);
        assert!(out.names.iter().all(|n| !n.ends_with(".members")));
        assert!(out.names.iter().all(|n| !n.ends_with(".r0.wq")));

        // a uniform 6/32 tiled lane keeps its plain names and writes no table
        let plain = [
            lane_q(crate::pack_lane::synthetic(6, 32, 256, 6, 32)),
            lane_q(crate::pack_lane::synthetic(7, 32, 256, 6, 32)),
        ];
        let mut out = crate::pack_io::Out::init();
        put_lane(&mut out, "L7.att.proj", &plain).unwrap();
        assert_eq!(vec!["L7.att.proj.wq", "L7.att.proj.sbt"], out.names);
        assert_eq!(&[8usize, 64, 2], out.shapes[1].as_slice());
    }
}
