//! CUDA TFQ v6 MoE host surface: the layer record, EP-in-TP expert slicing,
//! shard gate discovery, metadata binding and host-side compaction of
//! rank-owned experts, plus the bucketing/scratch geometry formulas.
//!
//! Port of the host half of `zig/src/cuda/tfq6_moe.zig` (409 lines). The
//! upload-to-device path (`uploadMoePathSlice`, `uploadMoeLayerSlice`) and
//! every kernel launch live in `tfq6_moe_launch.zig` and stay device gaps.

use crate::tfq6::{self, Error};
use tensorfold_core::tfq6_format::{self, ExpertMeta, Tfp6Shard, Tfp6TensorMeta};

pub const TILE_BM_MID: u32 = 8;
pub const TILE_BM_PREFILL: u32 = 16;
pub const MAX_BATCH_EXPERTS: u32 = 1024;
pub const SKIP_EXPERT_ID: u32 = 0xFFFF_FFFF;
pub const TILE_BYTES: usize = 16;
pub const DEFAULT_BATCH_SLOTS: usize = 4096;

/// Device view of one TFQ routed MoE layer (zero LUT; per-expert &
/// per-projection mixed rates `3..12`).
///
/// Upstream: `tfq6_moe.zig:20  pub const MoeLayer`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MoeLayer {
    pub words: u64,
    pub scales: u64,
    pub su_sv: u64,
    pub metas: u64,
    pub dims: u32,
    pub inter: u32,
    pub experts: u32,
    pub first_expert: u32,
    pub total_experts: u32,
    pub has_gate: bool,
    pub prefers_a8: bool,
}

/// Computes `(first, count)` expert partition for EP-in-TP rank `rank` of
/// `world`.
///
/// Upstream: `tfq6_moe.zig:102  expertSlice`.
///
/// # Errors
/// [`Error::InvalidTfq6Geometry`] for a zero world or total, a rank outside
/// the world, or an empty partition.
pub fn expert_slice(total: usize, world: usize, rank: usize) -> Result<(usize, usize), Error> {
    if world == 0 || rank >= world || total == 0 {
        return Err(Error::InvalidTfq6Geometry);
    }
    let base_n = total / world;
    let rem = total % world;
    let first = rank * base_n + rank.min(rem);
    let count = base_n + usize::from(rank < rem);
    if count == 0 {
        return Err(Error::InvalidTfq6Geometry);
    }
    Ok((first, count))
}

/// Whether the shard carries a gate projection (`e000.gate`).
///
/// Upstream: `tfq6_moe.zig:112  shardHasGate`.
///
/// # Errors
/// [`Error::InvalidTfq6Geometry`] for zero declared experts.
pub fn shard_has_gate(parsed: &Tfp6Shard<'_>, total_experts: u32) -> Result<bool, Error> {
    if total_experts == 0 {
        return Err(Error::InvalidTfq6Geometry);
    }
    Ok(parsed.find("e000.gate").is_some())
}

/// Projects the tensor's word offset, refusing out-of-range descriptors
/// (labelled adaptation: upstream's validated shard slices are in range).
fn src_words(src: &[u32], off: u64, len: usize) -> Result<&[u32], Error> {
    let start = usize::try_from(off).map_err(|_| Error::InvalidTfq6Shard)?;
    let end = start.checked_add(len).ok_or(Error::InvalidTfq6Shard)?;
    src.get(start..end).ok_or(Error::InvalidTfq6Shard)
}

fn src_halfs(src: &[u16], off: u32, len: usize) -> Result<&[u16], Error> {
    let start = off as usize;
    let end = start.checked_add(len).ok_or(Error::InvalidTfq6Shard)?;
    src.get(start..end).ok_or(Error::InvalidTfq6Shard)
}

fn append_words(out: &mut Vec<u8>, words: &[u32]) {
    for &w in words {
        out.extend_from_slice(&w.to_le_bytes());
    }
}

fn append_halves(out: &mut Vec<u8>, halves: &[u16]) {
    for &h in halves {
        out.extend_from_slice(&h.to_le_bytes());
    }
}

/// Builds `ExpertMeta[count]` for rank-owned experts `[first..first+count)`
/// from a validated `TFQ` MoE shard.
///
/// Upstream: `tfq6_moe.zig:117  buildMoeMetas`.
///
/// # Errors
/// [`Error::InvalidTfq6Geometry`] for a bad geometry, padded projections,
/// out-of-range expert ranges or mixed rates;
/// [`Error::InvalidTfq6Shard`] for a missing expert projection;
/// [`Error::Tfq6MixedA8Group`] for mixed A8 flags.
pub fn build_moe_metas(
    parsed: &Tfp6Shard<'_>,
    total_experts: u32,
    dims: u32,
    inter: u32,
    first: u32,
    count: u32,
) -> Result<Vec<ExpertMeta>, Error> {
    if count == 0 || dims == 0 || inter == 0 || (dims % 128) != 0 || (inter % 128) != 0 {
        return Err(Error::InvalidTfq6Geometry);
    }
    if first.checked_add(count).ok_or(Error::InvalidTfq6Geometry)? > total_experts {
        return Err(Error::InvalidTfq6Geometry);
    }
    let has_gate = shard_has_gate(parsed, total_experts)?;
    let _ = tfq6::uniform_moe("MoE metadata", &parsed.metas)?;
    let mut out = Vec::with_capacity(count as usize);
    for li in 0..count {
        let e = first + li;
        let up_name = format!("e{e:03}.up");
        let down_name = format!("e{e:03}.down");
        let mu = parsed.find(&up_name).ok_or(Error::InvalidTfq6Shard)?;
        let md = parsed.find(&down_name).ok_or(Error::InvalidTfq6Shard)?;
        // the MoE kernels take no original widths, so padded projections are
        // refused as the backends' packers do
        if mu.is_mixed()
            || md.is_mixed()
            || mu.r != inter
            || mu.c != dims
            || md.r != dims
            || md.c != inter
            || padded(mu)
            || padded(md)
        {
            return Err(Error::InvalidTfq6Geometry);
        }
        let mg = if has_gate {
            let gate_name = format!("e{e:03}.gate");
            Some(parsed.find(&gate_name).ok_or(Error::InvalidTfq6Shard)?)
        } else {
            None
        };
        if let Some(m) = mg {
            if m.is_mixed() || m.r != inter || m.c != dims || padded(m) {
                return Err(Error::InvalidTfq6Geometry);
            }
        }
        out.push(expert_meta(mg, mu, md));
    }
    Ok(out)
}

fn padded(m: &Tfp6TensorMeta) -> bool {
    m.orig_r() != m.r || m.orig_c() != m.c
}

/// Binds the S_u/S_v calibration, scales and rate for each projection in the
/// native kernel ABI.
///
/// Upstream: `tfq6_moe.zig:156  expertMeta`.
#[must_use]
pub fn expert_meta(
    gate: Option<&Tfp6TensorMeta>,
    mu: &Tfp6TensorMeta,
    md: &Tfp6TensorMeta,
) -> ExpertMeta {
    let mut em = ExpertMeta {
        up_word_off: mu.word_off,
        down_word_off: md.word_off,
        up_sc_off: mu.sc_off,
        down_sc_off: md.sc_off,
        up_su_off: if mu.has_su() { mu.su_off } else { 0 },
        up_sv_off: if mu.has_sv() { mu.sv_off } else { 0 },
        down_su_off: if md.has_su() { md.su_off } else { 0 },
        down_sv_off: if md.has_sv() { md.sv_off } else { 0 },
        up_rate_x2: mu.rate_x2,
        down_rate_x2: md.rate_x2,
        ..ExpertMeta::default()
    };
    let mut fl: u32 = (u32::from(mu.has_su()) << 2)
        | (u32::from(mu.has_sv()) << 3)
        | (u32::from(md.has_su()) << 4)
        | (u32::from(md.has_sv()) << 5);
    if let Some(mg) = gate {
        em.gate_word_off = mg.word_off;
        em.gate_sc_off = mg.sc_off;
        em.gate_su_off = if mg.has_su() { mg.su_off } else { 0 };
        em.gate_sv_off = if mg.has_sv() { mg.sv_off } else { 0 };
        em.gate_rate_x2 = mg.rate_x2;
        fl |= u32::from(mg.has_su()) | (u32::from(mg.has_sv()) << 1);
        if mg.has_a8() && mu.has_a8() && md.has_a8() {
            fl |= 64;
        }
    } else if mu.has_a8() && md.has_a8() {
        fl |= 64;
    }
    em.flags = fl;
    em
}

/// A compacted rank-owned slice of a TFQ MoE shard.
///
/// Upstream: `tfq6_moe.zig:180  pub const CompactedMoeSlice`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompactedMoeSlice {
    pub words: Vec<u8>,
    pub scales: Vec<u8>,
    pub su_sv: Vec<u8>,
    pub metas: Vec<ExpertMeta>,
    pub has_gate: bool,
    pub prefers_a8: bool,
}

/// A compacted scale or S_u/S_v offset in halves; aliased checkpoint ranges
/// can compact past the descriptor's u32.
fn offset32(bytes: usize) -> Result<u32, Error> {
    u32::try_from(bytes / 2).map_err(|_| Error::Tfq6Overflow)
}

/// Compacts rank-owned experts `[first..first+count)` on host, preserving
/// shared `gate_su_off == up_su_off` aliasing.
///
/// Upstream: `tfq6_moe.zig:202  compactMoeSlice`.
///
/// # Errors
/// As [`build_moe_metas`]; [`Error::Tfq6Overflow`] when a compacted offset
/// overflows `u32`; [`Error::InvalidTfq6Shard`] for out-of-range source
/// descriptors.
pub fn compact_moe_slice(
    parsed: &Tfp6Shard<'_>,
    total_experts: u32,
    dims: u32,
    inter: u32,
    first: u32,
    count: u32,
) -> Result<CompactedMoeSlice, Error> {
    let has_gate = shard_has_gate(parsed, total_experts)?;
    let _ = tfq6::uniform_moe("MoE metadata", &parsed.metas)?;
    let sliced = build_moe_metas(parsed, total_experts, dims, inter, first, count)?;

    let src_sc = &parsed.scales;
    let src_susv = &parsed.su_sv;
    let src_w = &parsed.weights;

    let mut own_w: Vec<u8> = Vec::new();
    let mut own_sc: Vec<u8> = Vec::new();
    let mut own_susv: Vec<u8> = Vec::new();
    let mut own_metas = Vec::with_capacity(count as usize);

    let sc_gu = tfq6_format::mat_scales(inter, dims) as usize;
    let sc_dn = tfq6_format::mat_scales(dims, inter) as usize;
    let all_a8 = tfq6::uniform_moe("MoE metadata", &parsed.metas)?;
    for em in &sliced {
        let u_wc = tfq6_format::tensor_u32_words(inter, dims, em.up_rate_x2)? as usize;
        let d_wc = tfq6_format::tensor_u32_words(dims, inter, em.down_rate_x2)? as usize;
        let mut nm = *em;
        if em.has_gate() {
            let g_wc = tfq6_format::tensor_u32_words(inter, dims, em.gate_rate_x2)? as usize;
            nm.gate_word_off = (own_w.len() / 4) as u64;
            append_words(&mut own_w, src_words(src_w, em.gate_word_off, g_wc)?);
        } else {
            nm.gate_word_off = 0;
            nm.gate_rate_x2 = 0;
        }
        nm.up_word_off = (own_w.len() / 4) as u64;
        append_words(&mut own_w, src_words(src_w, em.up_word_off, u_wc)?);
        nm.down_word_off = (own_w.len() / 4) as u64;
        append_words(&mut own_w, src_words(src_w, em.down_word_off, d_wc)?);

        if em.has_gate() {
            nm.gate_sc_off = offset32(own_sc.len())?;
            append_halves(&mut own_sc, src_halfs(src_sc, em.gate_sc_off, sc_gu)?);
        } else {
            nm.gate_sc_off = 0;
        }
        nm.up_sc_off = offset32(own_sc.len())?;
        append_halves(&mut own_sc, src_halfs(src_sc, em.up_sc_off, sc_gu)?);
        nm.down_sc_off = offset32(own_sc.len())?;
        append_halves(&mut own_sc, src_halfs(src_sc, em.down_sc_off, sc_dn)?);

        let shared_gu_su = em.has_gate()
            && (em.flags & 1) != 0
            && (em.flags & 4) != 0
            && em.gate_su_off == em.up_su_off;
        if em.has_gate() && (em.flags & 1) != 0 {
            nm.gate_su_off = offset32(own_susv.len())?;
            append_halves(
                &mut own_susv,
                src_halfs(src_susv, em.gate_su_off, dims as usize)?,
            );
        } else {
            nm.gate_su_off = 0;
        }
        if em.has_gate() && (em.flags & 2) != 0 {
            nm.gate_sv_off = offset32(own_susv.len())?;
            append_halves(
                &mut own_susv,
                src_halfs(src_susv, em.gate_sv_off, inter as usize)?,
            );
        } else {
            nm.gate_sv_off = 0;
        }
        if (em.flags & 4) != 0 {
            if shared_gu_su {
                nm.up_su_off = nm.gate_su_off;
            } else {
                nm.up_su_off = offset32(own_susv.len())?;
                append_halves(
                    &mut own_susv,
                    src_halfs(src_susv, em.up_su_off, dims as usize)?,
                );
            }
        }
        if (em.flags & 8) != 0 {
            nm.up_sv_off = offset32(own_susv.len())?;
            append_halves(
                &mut own_susv,
                src_halfs(src_susv, em.up_sv_off, inter as usize)?,
            );
        }
        if (em.flags & 16) != 0 {
            nm.down_su_off = offset32(own_susv.len())?;
            append_halves(
                &mut own_susv,
                src_halfs(src_susv, em.down_su_off, inter as usize)?,
            );
        }
        if (em.flags & 32) != 0 {
            nm.down_sv_off = offset32(own_susv.len())?;
            append_halves(
                &mut own_susv,
                src_halfs(src_susv, em.down_sv_off, dims as usize)?,
            );
        }
        own_metas.push(nm);
    }
    Ok(CompactedMoeSlice {
        words: own_w,
        scales: own_sc,
        su_sv: own_susv,
        metas: own_metas,
        has_gate,
        prefers_a8: all_a8,
    })
}

/// Exact tight upper bound on emitted work-tiles across `[0, experts)` plus
/// the non-owned EP-in-TP bucket.
///
/// Upstream: `tfq6_moe.zig:309  maxTiles`.
///
/// # Errors
/// [`Error::InvalidTfq6Geometry`] for zero `tile_bm`,
/// [`Error::Tfq6Overflow`] when the products leave `u32`.
pub fn max_tiles(rows: u32, top_k: u32, experts: u32, tile_bm: u32) -> Result<u32, Error> {
    if tile_bm == 0 {
        return Err(Error::InvalidTfq6Geometry);
    }
    let total = rows.checked_mul(top_k).ok_or(Error::Tfq6Overflow)?;
    if total == 0 {
        return Ok(0);
    }
    let buckets = experts.checked_add(1).ok_or(Error::Tfq6Overflow)?;
    let k = total.min(buckets);
    Ok((total - k) / tile_bm + k)
}

/// Upstream: `tfq6_moe.zig:319  tilesRegionBytes`.
///
/// # Errors
/// [`Error::Tfq6Overflow`] when the byte product leaves `usize`.
pub fn tiles_region_bytes(max_slots: usize) -> Result<usize, Error> {
    max_slots.checked_mul(TILE_BYTES).ok_or(Error::Tfq6Overflow)
}

/// Upstream: `tfq6_moe.zig:323  batchScratchBytes`.
///
/// # Errors
/// [`Error::Tfq6Overflow`] when the byte sum leaves `usize`.
pub fn batch_scratch_bytes(max_slots: usize) -> Result<usize, Error> {
    let tiles = tiles_region_bytes(max_slots)?;
    let slots = max_slots.checked_mul(4).ok_or(Error::Tfq6Overflow)?;
    tiles.checked_add(slots).ok_or(Error::Tfq6Overflow)
}

/// Upstream: `tfq6_moe.zig:327  pickTileBm`.
#[must_use]
pub fn pick_tile_bm(rows: usize, _top_k: u32, _experts: u32) -> u32 {
    if rows < 16 {
        TILE_BM_MID
    } else {
        TILE_BM_PREFILL
    }
}

/// Upstream: `tfq6_moe.zig:334  ergoSplitScratchCapRows`.
#[must_use]
pub fn ergo_split_scratch_cap_rows(
    moe_act_bytes: usize,
    dims: u32,
    inter: u32,
    top_k: u32,
) -> usize {
    if top_k == 0 || dims == 0 || inter == 0 {
        return 0;
    }
    let Some(act_per_row) = (top_k as usize).checked_mul(inter as usize * 2) else {
        return 0;
    };
    let Some(ey_per_row) = (top_k as usize).checked_mul(dims as usize * 4) else {
        return 0;
    };
    let Some(per_row) = act_per_row.checked_add(ey_per_row) else {
        return 0;
    };
    if per_row == 0 || moe_act_bytes < per_row {
        return 0;
    }
    let mut cap = moe_act_bytes / per_row;
    while cap > 0 {
        let aligned = (cap * act_per_row).div_ceil(256) * 256;
        if aligned + cap * ey_per_row <= moe_act_bytes {
            return cap;
        }
        cap -= 1;
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;
    use tensorfold_core::tfq6_format::{
        self, FLAG_A8_HADAMARD, FLAG_HAS_SU as F_SU, FLAG_HAS_SV as F_SV, Tfp6Header,
        Tfp6TensorMeta,
    };
    use tensorfold_core::xxhash64;

    const GATE_UP: [&str; 3] = ["gate", "up", "down"];
    const RATES: [u32; 6] = [3, 5, 8, 9, 11, 12];

    struct Rng(u64);
    impl Rng {
        fn next_u32(&mut self) -> u32 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (self.0 >> 32) as u32
        }
        fn f32(&mut self) -> f32 {
            (self.next_u32() >> 8) as f32 / (1u32 << 24) as f32
        }
    }

    /// The finite-half source for scales and S_u/S_v: bits in [0x3400, 0x3fff].
    fn finite_half(r: &mut Rng) -> u16 {
        0x3400 + (r.next_u32() % 0x0C00) as u16
    }

    struct Spec {
        suffix: &'static str,
        r: u32,
        c: u32,
        rate: u32,
        sc_n: usize,
        is_up: bool,
    }

    fn build_test_moe_shard(
        num_experts: u32,
        dims: u32,
        inter: u32,
        has_gate: bool,
        share_gu_su: bool,
        seed: u64,
    ) -> Vec<u8> {
        let mut rng = Rng(seed);
        let per_e: usize = if has_gate { 3 } else { 2 };
        let total = num_experts as usize * per_e;
        let sc_gu = tfq6_format::mat_scales(inter, dims) as usize;
        let sc_dn = tfq6_format::mat_scales(dims, inter) as usize;

        let mut metas: Vec<Tfp6TensorMeta> = Vec::with_capacity(total);
        let mut scales: Vec<u16> = Vec::new();
        let mut susv: Vec<u16> = Vec::new();
        let mut words: Vec<u32> = Vec::new();

        for e in 0..num_experts as usize {
            let s3 = [
                Spec {
                    suffix: "gate",
                    r: inter,
                    c: dims,
                    rate: RATES[(e + 2) % RATES.len()],
                    sc_n: sc_gu,
                    is_up: false,
                },
                Spec {
                    suffix: "up",
                    r: inter,
                    c: dims,
                    rate: RATES[e % RATES.len()],
                    sc_n: sc_gu,
                    is_up: true,
                },
                Spec {
                    suffix: "down",
                    r: dims,
                    c: inter,
                    rate: RATES[(e + 1) % RATES.len()],
                    sc_n: sc_dn,
                    is_up: false,
                },
            ];
            let s2 = [
                Spec {
                    suffix: "up",
                    r: inter,
                    c: dims,
                    rate: RATES[e % RATES.len()],
                    sc_n: sc_gu,
                    is_up: true,
                },
                Spec {
                    suffix: "down",
                    r: dims,
                    c: inter,
                    rate: RATES[(e + 1) % RATES.len()],
                    sc_n: sc_dn,
                    is_up: false,
                },
            ];
            let specs: &[Spec] = if has_gate { &s3 } else { &s2 };
            let mut gate_su_off: u32 = 0;
            for sp in specs {
                let wc = tfq6_format::tensor_u32_words(sp.r, sp.c, sp.rate).unwrap() as usize;
                let w_off = words.len() as u64;
                for _ in 0..wc {
                    words.push(rng.next_u32());
                }
                let sc_off = scales.len() as u32;
                for _ in 0..sp.sc_n {
                    scales.push(finite_half(&mut rng));
                }
                let su_off = if has_gate && share_gu_su && sp.is_up {
                    gate_su_off
                } else {
                    let off = susv.len() as u32;
                    for _ in 0..sp.c {
                        susv.push(finite_half(&mut rng));
                    }
                    if has_gate && sp.suffix == "gate" {
                        gate_su_off = off;
                    }
                    off
                };
                let sv_off = susv.len() as u32;
                for _ in 0..sp.r {
                    susv.push(finite_half(&mut rng));
                }
                let mut m = Tfp6TensorMeta {
                    r: sp.r,
                    c: sp.c,
                    orig_r: sp.r,
                    orig_c: sp.c,
                    rate_x2: sp.rate,
                    flags: F_SU | F_SV | FLAG_A8_HADAMARD,
                    sc_off,
                    su_off,
                    sv_off,
                    word_off: w_off,
                    word_count: wc as u64,
                    ..Tfp6TensorMeta::default()
                };
                let name = format!("e{e:03}.{}", sp.suffix);
                m.name[..name.len()].copy_from_slice(name.as_bytes());
                m.weight_xxh64 = xxhash64::hash(
                    0,
                    &words[w_off as usize..][..wc]
                        .iter()
                        .flat_map(|w| w.to_le_bytes())
                        .collect::<Vec<u8>>(),
                );
                metas.push(m);
            }
        }

        let off_meta: u64 = 64;
        let off_scales = tfq6_format::align_up16k(off_meta + total as u64 * 128);
        let off_su_sv = tfq6_format::align_up16k(off_scales + scales.len() as u64 * 2);
        let off_weights = tfq6_format::align_up16k(off_su_sv + susv.len() as u64 * 2);
        let size = tfq6_format::align_up16k(off_weights + words.len() as u64 * 4) as usize;
        let mut buf = vec![0u8; size];
        let hdr = Tfp6Header {
            magic: tfq6_format::MAGIC_TFP6,
            version: tfq6_format::FORMAT_VERSION,
            num_tensors: total as u32,
            flags: FLAG_A8_HADAMARD,
            off_meta,
            off_scales,
            off_su_sv,
            off_weights,
            total_scale_halfs: scales.len() as u64,
            total_weight_words: words.len() as u64,
        };
        buf[..64].copy_from_slice(&hdr.to_le_bytes());
        for (i, m) in metas.iter().enumerate() {
            let at = off_meta as usize + i * 128;
            buf[at..at + 128].copy_from_slice(&m.to_le_bytes());
        }
        for (i, &h) in scales.iter().enumerate() {
            let at = off_scales as usize + i * 2;
            buf[at..at + 2].copy_from_slice(&h.to_le_bytes());
        }
        for (i, &h) in susv.iter().enumerate() {
            let at = off_su_sv as usize + i * 2;
            buf[at..at + 2].copy_from_slice(&h.to_le_bytes());
        }
        for (i, &w) in words.iter().enumerate() {
            let at = off_weights as usize + i * 4;
            buf[at..at + 4].copy_from_slice(&w.to_le_bytes());
        }
        buf
    }

    fn patch_meta_u32(raw: &mut [u8], off_meta: u64, index: usize, field_off: usize, value: u32) {
        let at = off_meta as usize + index * 128 + field_off;
        raw[at..at + 4].copy_from_slice(&value.to_le_bytes());
    }

    fn halfs(bytes: &[u8]) -> Vec<u16> {
        bytes
            .chunks_exact(2)
            .map(|p| u16::from_le_bytes([p[0], p[1]]))
            .collect()
    }

    fn words(bytes: &[u8]) -> Vec<u32> {
        bytes
            .chunks_exact(4)
            .map(|p| u32::from_le_bytes([p[0], p[1], p[2], p[3]]))
            .collect()
    }

    struct SimTile {
        expert: u32,
        off: u32,
        nb: u32,
    }

    fn simulate_bucket_tokens(
        picks: &[i32],
        rows: u32,
        top_k: u32,
        pick_stride: u32,
        experts: u32,
        tile_bm: u32,
    ) -> (Vec<SimTile>, Vec<u32>) {
        let total = rows as usize * top_k as usize;
        let nbuckets = experts as usize + 1;
        let mut cnt = vec![0u32; nbuckets];
        for s in 0..total {
            let row = s / top_k as usize;
            let slot = s - row * top_k as usize;
            let eid = picks[row * pick_stride as usize + slot];
            let b = if eid >= 0 && (eid as u32) < experts {
                eid as usize
            } else {
                experts as usize
            };
            cnt[b] += 1;
        }
        let mut off = vec![0u32; nbuckets];
        let mut tiles = Vec::new();
        let mut acc: u32 = 0;
        for e in 0..nbuckets {
            off[e] = acc;
            let c = cnt[e];
            let exp_id = if e < experts as usize {
                e as u32
            } else {
                SKIP_EXPERT_ID
            };
            let mut m = 0;
            while m < c {
                tiles.push(SimTile {
                    expert: exp_id,
                    off: acc + m,
                    nb: tile_bm.min(c - m),
                });
                m += tile_bm;
            }
            acc += c;
        }
        let mut slots = vec![0u32; total];
        for s in 0..total {
            let row = s / top_k as usize;
            let slot = s - row * top_k as usize;
            let eid = picks[row * pick_stride as usize + slot];
            let b = if eid >= 0 && (eid as u32) < experts {
                eid as usize
            } else {
                experts as usize
            };
            slots[off[b] as usize] = s as u32;
            off[b] += 1;
        }
        (tiles, slots)
    }

    /// Upstream: `tfq6_host_test.zig:220` "MoE EP-in-TP compaction preserves
    /// shared su_off and exact CPU A16/A8 math".
    #[test]
    fn moe_ep_in_tp_compaction_preserves_shared_su_and_cpu_a8_math() {
        let total_experts: u32 = 6;
        let dims: u32 = 128;
        let inter: u32 = 128;
        let mut rng = Rng(0x7F66_6002);
        let mut x = [0f32; 128];
        for v in &mut x {
            *v = rng.f32() * 2.0 - 1.0;
        }

        for has_gate in [true, false] {
            let raw = build_test_moe_shard(
                total_experts,
                dims,
                inter,
                has_gate,
                true,
                if has_gate { 0xA1 } else { 0xB2 },
            );
            let parsed = tfq6_format::validate_tfp6_shard(&raw).unwrap();
            let full_metas =
                build_moe_metas(&parsed, total_experts, dims, inter, 0, total_experts).unwrap();
            assert_eq!(shard_has_gate(&parsed, total_experts).unwrap(), has_gate);
            for world in [1usize, 2, 3] {
                for rank in 0..world {
                    let (first, count) = expert_slice(total_experts as usize, world, rank).unwrap();
                    let sl = compact_moe_slice(
                        &parsed,
                        total_experts,
                        dims,
                        inter,
                        first as u32,
                        count as u32,
                    )
                    .unwrap();
                    assert_eq!(sl.has_gate, has_gate);
                    assert!(sl.prefers_a8);
                    let cw = words(&sl.words);
                    let csc = halfs(&sl.scales);
                    let csusv = halfs(&sl.su_sv);
                    for (li, cm) in sl.metas.iter().enumerate().take(count) {
                        let ge = first + li;
                        let cm = *cm;
                        if has_gate {
                            assert_eq!(sl.metas[li].gate_su_off, sl.metas[li].up_su_off);
                        }
                        let fm = full_metas[ge];
                        let uwc = tfq6_format::tensor_u32_words(inter, dims, fm.up_rate_x2).unwrap()
                            as usize;
                        let usc = tfq6_format::mat_scales(inter, dims) as usize;
                        let mut y_full = [0f64; 128];
                        let mut y_comp = [0f64; 128];
                        tfq6_format::matvec_ref(
                            &parsed.weights[fm.up_word_off as usize..][..uwc],
                            &parsed.scales[fm.up_sc_off as usize..][..usc],
                            inter,
                            dims,
                            fm.up_rate_x2,
                            Some(&parsed.su_sv[fm.up_su_off as usize..][..dims as usize]),
                            Some(&parsed.su_sv[fm.up_sv_off as usize..][..inter as usize]),
                            &x,
                            true,
                            &mut y_full,
                        )
                        .unwrap();
                        tfq6_format::matvec_ref(
                            &cw[cm.up_word_off as usize..][..uwc],
                            &csc[cm.up_sc_off as usize..][..usc],
                            inter,
                            dims,
                            cm.up_rate_x2,
                            Some(&csusv[cm.up_su_off as usize..][..dims as usize]),
                            Some(&csusv[cm.up_sv_off as usize..][..inter as usize]),
                            &x,
                            true,
                            &mut y_comp,
                        )
                        .unwrap();
                        assert_eq!(y_full, y_comp);
                    }
                }
            }
        }
    }

    /// Upstream: `tfq6_host_test.zig:267` "MoE bucketing geometry, maxTiles
    /// bound, and EP-in-TP sentinel permutation".
    #[test]
    fn moe_bucketing_geometry_max_tiles_bound_and_sentinel_permutation() {
        assert_eq!(pick_tile_bm(4, 8, 128), 8);
        assert_eq!(pick_tile_bm(8, 8, 192), 8);
        assert_eq!(pick_tile_bm(16, 8, 192), 16);
        assert_eq!(pick_tile_bm(256, 8, 128), 16);
        assert_eq!(batch_scratch_bytes(4096).unwrap(), 4096 * 20);
        assert!(ergo_split_scratch_cap_rows(8 << 20, 4608, 2304, 8) >= 16);

        let mut rng = Rng(0x7F66_6003);
        let cases: [(u32, u32, u32, u32); 5] = [
            (1, 8, 64, 8),
            (4, 8, 128, 8),
            (8, 8, 192, 8),
            (16, 8, 192, 16),
            (256, 8, 128, 16),
        ];
        for (rows, top_k, experts, bm) in cases {
            let mut picks = vec![0i32; rows as usize * top_k as usize];
            for p in &mut picks {
                let r = rng.next_u32() % (experts + 16);
                *p = if r < experts { r as i32 } else { -1 };
            }
            let (tiles, slots) = simulate_bucket_tokens(&picks, rows, top_k, top_k, experts, bm);
            let bound = max_tiles(rows, top_k, experts, bm).unwrap();
            assert!((tiles.len() as u32) <= bound);

            let mut seen = vec![false; picks.len()];
            for tl in &tiles {
                assert!(tl.nb >= 1 && tl.nb <= bm);
                for j in 0..tl.nb {
                    let s = slots[(tl.off + j) as usize] as usize;
                    assert!(!seen[s]);
                    seen[s] = true;
                    let eid = picks[s];
                    if tl.expert == SKIP_EXPERT_ID {
                        assert!(eid < 0 || eid as u32 >= experts);
                    } else {
                        assert_eq!(tl.expert as i32, eid);
                    }
                }
            }
            assert!(seen.iter().all(|&ok| ok));
        }
    }

    /// Upstream: `tfq6_host_test.zig:319` "compaction refuses mixed checkpoint
    /// flags before EP slicing".
    #[test]
    fn compaction_refuses_mixed_checkpoint_flags_before_ep_slicing() {
        let mut raw = build_test_moe_shard(2, 128, 128, true, true, 0xA806);
        let (off_meta, flags_list) = {
            let parsed = tfq6_format::validate_tfp6_shard(&raw).unwrap();
            (
                parsed.header.off_meta,
                parsed.metas.iter().map(|m| m.flags).collect::<Vec<_>>(),
            )
        };
        for (i, &flags) in flags_list.iter().enumerate() {
            patch_meta_u32(&mut raw, off_meta, i, 76, flags & !FLAG_A8_HADAMARD);
        }
        let a16 = compact_moe_slice(
            &tfq6_format::validate_tfp6_shard(&raw).unwrap(),
            2,
            128,
            128,
            0,
            1,
        )
        .unwrap();
        assert!(!a16.prefers_a8);
        for (i, &flags) in flags_list.iter().enumerate() {
            patch_meta_u32(&mut raw, off_meta, i, 76, flags | FLAG_A8_HADAMARD);
        }
        let a8 = compact_moe_slice(
            &tfq6_format::validate_tfp6_shard(&raw).unwrap(),
            2,
            128,
            128,
            0,
            1,
        )
        .unwrap();
        assert!(a8.prefers_a8);
        for (i, &flags) in flags_list.iter().enumerate() {
            patch_meta_u32(&mut raw, off_meta, i, 76, flags & !FLAG_A8_HADAMARD);
            let mixed = tfq6_format::validate_tfp6_shard(&raw).unwrap();
            assert_eq!(
                compact_moe_slice(&mixed, 2, 128, 128, 0, 1),
                Err(Error::Tfq6MixedA8Group)
            );
            patch_meta_u32(&mut raw, off_meta, i, 76, flags);
        }
        let parsed = tfq6_format::validate_tfp6_shard(&raw).unwrap();
        tfq6::validate_moe_backend("moe_L07.tffp6", &parsed.metas, true, true, 2).unwrap();
        tfq6::validate_moe_backend("moe_L07.tffp6", &parsed.metas, false, false, 2).unwrap();
        assert_eq!(
            tfq6::validate_moe_backend("moe_L07.tffp6", &parsed.metas, true, false, 2),
            Err(Error::Tfq6A8MoeUnsupported)
        );
    }

    /// Upstream: `tfq6_host_test.zig:400` "MoE metadata refuses padded
    /// projections, which the MoE kernels do not bound".
    #[test]
    fn moe_metadata_refuses_padded_projections() {
        let mut raw = build_test_moe_shard(2, 128, 128, true, true, 0xA807);
        let (off_meta, shapes) = {
            let parsed = tfq6_format::validate_tfp6_shard(&raw).unwrap();
            let off = parsed.header.off_meta;
            build_moe_metas(&parsed, 2, 128, 128, 0, 2).unwrap();
            (
                off,
                parsed.metas.iter().map(|m| (m.r, m.c)).collect::<Vec<_>>(),
            )
        };
        for (i, &(r, c)) in shapes.iter().enumerate() {
            for rows in [true, false] {
                if rows {
                    patch_meta_u32(&mut raw, off_meta, i, 64, r - 1);
                } else {
                    patch_meta_u32(&mut raw, off_meta, i, 68, c - 1);
                }
                let padded = tfq6_format::validate_tfp6_shard(&raw).unwrap();
                assert_eq!(
                    build_moe_metas(&padded, 2, 128, 128, 0, 2),
                    Err(Error::InvalidTfq6Geometry)
                );
                patch_meta_u32(&mut raw, off_meta, i, 64, r);
                patch_meta_u32(&mut raw, off_meta, i, 68, c);
            }
        }
    }

    /// Port-added: partition refusals and checked bucketing bounds.
    #[test]
    fn expert_slice_and_bucketing_bounds_refuse() {
        assert_eq!(expert_slice(6, 0, 0), Err(Error::InvalidTfq6Geometry));
        assert_eq!(expert_slice(6, 2, 2), Err(Error::InvalidTfq6Geometry));
        assert_eq!(expert_slice(0, 1, 0), Err(Error::InvalidTfq6Geometry));
        assert_eq!(expert_slice(1, 2, 1), Err(Error::InvalidTfq6Geometry));
        assert_eq!(expert_slice(6, 2, 1), Ok((3, 3)));
        assert_eq!(expert_slice(7, 3, 1), Ok((3, 2)));
        assert_eq!(max_tiles(0, 8, 4, 8), Ok(0));
        assert_eq!(max_tiles(1, 8, 4, 0), Err(Error::InvalidTfq6Geometry));
        assert_eq!(max_tiles(u32::MAX, 2, 4, 8), Err(Error::Tfq6Overflow));
        assert_eq!(max_tiles(1, 8, u32::MAX, 8), Err(Error::Tfq6Overflow));
        assert_eq!(max_tiles(1, 8, 100, 8), Ok(8));
        assert_eq!(batch_scratch_bytes(usize::MAX), Err(Error::Tfq6Overflow));
        assert_eq!(ergo_split_scratch_cap_rows(0, 128, 128, 8), 0);
        assert_eq!(ergo_split_scratch_cap_rows(1 << 20, 0, 128, 8), 0);
        let _ = (
            GATE_UP,
            DEFAULT_BATCH_SLOTS,
            TILE_BM_MID,
            TILE_BM_PREFILL,
            MAX_BATCH_EXPERTS,
        );
    }
}
