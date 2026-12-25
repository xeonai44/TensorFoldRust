//! TFQ5 (`tfq-profiles-v1`) profile resolution, GiB budget planning,
//! 128-aligned TP byte ranges, and XXH64 checks.
//!
//! Port of `zig/src/cli/pull_tfq5_plan.zig` (452 lines).

use super::manifest::{
    ALIGN_16K, BLOCK_ALIGN, Manifest, PresetEntry, RateEntry, TensorEntry, TpDim, align16k,
    align8,
};
use super::Error;

/// Upstream: `pull_tfq5_plan.zig:18  pub const max_run_bytes`.
pub const MAX_RUN_BYTES: u64 = 16 << 20;

/// One node's Tensor-Parallel rank and world (`--node R/N`).
///
/// Upstream: `pull_tfq5_plan.zig:21  pub const NodeSpec`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NodeSpec {
    pub rank: u32,
    pub world: u32,
}

impl Default for NodeSpec {
    fn default() -> NodeSpec {
        NodeSpec { rank: 0, world: 1 }
    }
}

impl NodeSpec {
    /// Upstream: `pull_tfq5_plan.zig:25  pub fn parse`.
    ///
    /// # Errors
    /// [`Error::BadTfq5Node`] for a missing slash, a non-number or `rank >= world`.
    pub fn parse(text: &[u8]) -> Result<NodeSpec, Error> {
        let slash = text
            .iter()
            .position(|b| *b == b'/')
            .ok_or(Error::BadTfq5Node)?;
        let r = std::str::from_utf8(&text[..slash])
            .ok()
            .and_then(|s| s.parse::<u32>().ok())
            .ok_or(Error::BadTfq5Node)?;
        let w = std::str::from_utf8(&text[slash + 1..])
            .ok()
            .and_then(|s| s.parse::<u32>().ok())
            .ok_or(Error::BadTfq5Node)?;
        if w == 0 || r >= w {
            return Err(Error::BadTfq5Node);
        }
        Ok(NodeSpec { rank: r, world: w })
    }
}

/// Upstream: `pull_tfq5_plan.zig:37  pub const TpSlice`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TpSlice {
    pub tp_dim: TpDim,
    pub br0: u32,
    pub br1: u32,
    pub bc0: u32,
    pub bc1: u32,
    pub r_local: u32,
    pub c_local: u32,
    pub orig_r_local: u32,
    pub orig_c_local: u32,
    pub nbr_total: u32,
    pub nbc_total: u32,
}

impl TpSlice {
    /// Upstream: `pull_tfq5_plan.zig:51  pub fn isFull`.
    #[must_use]
    pub fn is_full(&self) -> bool {
        self.br0 == 0
            && self.br1 == self.nbr_total
            && self.bc0 == 0
            && self.bc1 == self.nbc_total
    }
}

/// Computes exact 128-aligned Col-TP or Row-TP super-block bounds for `(rank, world)`.
///
/// Upstream: `pull_tfq5_plan.zig:56  pub fn computeTpSlice`.
///
/// # Errors
/// [`Error::InvalidTfq5Geometry`] for a zero or unaligned dimension.
pub fn compute_tp_slice(
    r: u32,
    c: u32,
    orig_r: u32,
    orig_c: u32,
    tp_dim: TpDim,
    node: NodeSpec,
) -> Result<TpSlice, Error> {
    if r == 0 || c == 0 || r % BLOCK_ALIGN != 0 || c % BLOCK_ALIGN != 0 {
        return Err(Error::InvalidTfq5Geometry);
    }
    let nbr = r / BLOCK_ALIGN;
    let nbc = c / BLOCK_ALIGN;
    let full = |tp_dim: TpDim| TpSlice {
        tp_dim,
        br0: 0,
        br1: nbr,
        bc0: 0,
        bc1: nbc,
        r_local: r,
        c_local: c,
        orig_r_local: orig_r,
        orig_c_local: orig_c,
        nbr_total: nbr,
        nbc_total: nbc,
    };
    if node.world <= 1 || tp_dim == TpDim::None {
        return Ok(full(TpDim::None));
    }
    if tp_dim == TpDim::Col {
        if nbr < node.world {
            return Ok(full(TpDim::None));
        }
        let br0 = ((u64::from(nbr) * u64::from(node.rank)) / u64::from(node.world)) as u32;
        let br1 = ((u64::from(nbr) * u64::from(node.rank + 1)) / u64::from(node.world)) as u32;
        let r_loc = (br1 - br0) * BLOCK_ALIGN;
        let hi = orig_r.min(br1 * BLOCK_ALIGN);
        let lo = br0 * BLOCK_ALIGN;
        return Ok(TpSlice {
            tp_dim: TpDim::Col,
            br0,
            br1,
            bc0: 0,
            bc1: nbc,
            r_local: r_loc,
            c_local: c,
            orig_r_local: hi.saturating_sub(lo),
            orig_c_local: orig_c,
            nbr_total: nbr,
            nbc_total: nbc,
        });
    }
    if nbc < node.world {
        return Ok(full(TpDim::None));
    }
    let bc0 = ((u64::from(nbc) * u64::from(node.rank)) / u64::from(node.world)) as u32;
    let bc1 = ((u64::from(nbc) * u64::from(node.rank + 1)) / u64::from(node.world)) as u32;
    let c_loc = (bc1 - bc0) * BLOCK_ALIGN;
    let hi = orig_c.min(bc1 * BLOCK_ALIGN);
    let lo = bc0 * BLOCK_ALIGN;
    Ok(TpSlice {
        tp_dim: TpDim::Row,
        br0: 0,
        br1: nbr,
        bc0,
        bc1,
        r_local: r,
        c_local: c_loc,
        orig_r_local: orig_r,
        orig_c_local: hi.saturating_sub(lo),
        nbr_total: nbr,
        nbc_total: nbc,
    })
}

/// Upstream: `pull_tfq5_plan.zig:99  pub const ProfileSpec`.
#[derive(Clone, Debug, PartialEq)]
pub enum ProfileSpec {
    BudgetGib(f64),
    UniformRateX2(u8),
    Preset(String),
}

/// Parses `--tfq` / `--tfq5`: RAM budget (`512g`), grade (`45`/`tfq-40`), rate (`2.5b`), or tier (`ultra`..`micro`).
///
/// Upstream: `pull_tfq5_plan.zig:106  pub fn parseProfileSpec`.
///
/// # Errors
/// [`Error::BadTfq5Profile`] for an empty, oversized, malformed or out-of-range spec.
pub fn parse_profile_spec(raw: &str) -> Result<ProfileSpec, Error> {
    let s = raw.trim_matches([' ', '\t', '\r', '\n']);
    if s.is_empty() || s.len() > 64 {
        return Err(Error::BadTfq5Profile);
    }
    if !s
        .bytes()
        .all(|ch| ch.is_ascii_alphanumeric() || matches!(ch, b'.' | b'-' | b'_'))
    {
        return Err(Error::BadTfq5Profile);
    }
    if let Some(v) = parse_suffix_num(s, &["gib", "gb", "g"]) {
        if !v.is_finite() || v <= 0.0 {
            return Err(Error::BadTfq5Profile);
        }
        return Ok(ProfileSpec::BudgetGib(v));
    }
    if let Some(v) = parse_suffix_num(s, &["bpw", "b"]) {
        let x2_f = (v * 2.0).round();
        if !v.is_finite() || (x2_f - v * 2.0).abs() > 1e-4 {
            return Err(Error::BadTfq5Profile);
        }
        let x2 = x2_f as i32;
        if !(3..=10).contains(&x2) {
            return Err(Error::BadTfq5Profile);
        }
        return Ok(ProfileSpec::UniformRateX2(x2 as u8));
    }
    let stripped = strip_tfq_prefix(s);
    if s.contains("..") || stripped.is_empty() {
        return Err(Error::BadTfq5Profile);
    }
    if stripped.bytes().all(|c| c.is_ascii_digit()) {
        return parse_codec_grade(stripped)
            .map(ProfileSpec::UniformRateX2)
            .ok_or(Error::BadTfq5Profile);
    }
    Ok(ProfileSpec::Preset(stripped.to_string()))
}

fn strip_tfq_prefix(s: &str) -> &str {
    if s.len() > 4
        && s.is_char_boundary(3)
        && s.is_char_boundary(4)
        && s[..3].eq_ignore_ascii_case("tfq")
        && (s.as_bytes()[3] == b'-' || s.as_bytes()[3] == b'_')
    {
        &s[4..]
    } else {
        s
    }
}

fn parse_codec_grade(s: &str) -> Option<u8> {
    if s.len() != 2 || !s.bytes().all(|c| c.is_ascii_digit()) {
        return None;
    }
    let g: u8 = s.parse().ok()?;
    if !(15..=50).contains(&g) || g % 5 != 0 {
        return None;
    }
    Some(g / 5)
}

fn parse_suffix_num(s: &str, suffixes: &[&str]) -> Option<f64> {
    for suf in suffixes {
        if s.len() <= suf.len() {
            continue;
        }
        let head = s[..s.len() - suf.len()].trim_end_matches([' ', '\t']);
        if head.is_empty() {
            continue;
        }
        if !s[s.len() - suf.len()..].eq_ignore_ascii_case(suf) {
            continue;
        }
        return head.parse::<f64>().ok();
    }
    None
}

/// Upstream: `pull_tfq5_plan.zig:172  pub const Allocation`.
#[derive(Clone, Debug, PartialEq)]
pub struct Allocation {
    pub rates: Vec<u8>,
    pub estimated_bytes: u64,
    pub avg_bpw: f64,
    pub budget_exceeded: bool,
}

/// Exact payload byte cost (weights + scales + su + sv + block_meta) of tensor slice at `rate`.
///
/// Upstream: `pull_tfq5_plan.zig:180  pub fn tensorSliceBytes`.
///
/// # Errors
/// [`Error::InvalidTfq5Geometry`] from the slice.
pub fn tensor_slice_bytes(
    t: &TensorEntry,
    re: &RateEntry,
    node: NodeSpec,
) -> Result<u64, Error> {
    let sl = compute_tp_slice(t.r, t.c, t.orig_r, t.orig_c, t.tp_dim, node)?;
    let nbr_loc = u64::from(sl.br1 - sl.br0);
    let nbc_loc = u64::from(sl.bc1 - sl.bc0);
    let w_bytes: u64;
    let bm_bytes: u64;
    if re.per_rowblk_rate {
        let mut sum: u64 = 0;
        for br in sl.br0..sl.br1 {
            let rb = u64::from(*re.rowblk_rates.get(br as usize).ok_or(Error::InvalidTfq5Geometry)?);
            sum = sum
                .checked_add(nbc_loc * 256 * rb * 4)
                .ok_or(Error::InvalidTfq5Geometry)?;
        }
        w_bytes = sum;
        bm_bytes = align8(nbr_loc) + (nbr_loc + 1) * 8;
    } else {
        w_bytes = nbr_loc
            .checked_mul(nbc_loc)
            .and_then(|v| v.checked_mul(256))
            .and_then(|v| v.checked_mul(u64::from(re.rate_x2)))
            .and_then(|v| v.checked_mul(4))
            .ok_or(Error::InvalidTfq5Geometry)?;
        bm_bytes = 0;
    }
    let sc_bytes = nbr_loc * nbc_loc * 2;
    let su_bytes: u64 = if re.su_byte_off.is_some() {
        u64::from(sl.c_local) * 2
    } else {
        0
    };
    let sv_bytes: u64 = if re.sv_byte_off.is_some() {
        u64::from(sl.r_local) * 2
    } else {
        0
    };
    w_bytes
        .checked_add(sc_bytes)
        .and_then(|v| v.checked_add(su_bytes))
        .and_then(|v| v.checked_add(sv_bytes))
        .and_then(|v| v.checked_add(bm_bytes))
        .ok_or(Error::InvalidTfq5Geometry)
}

/// Resolves preset, uniform rate (`3.0b`), or GiB budget (`96g`) to per-tensor `rate_x2` assignments.
///
/// Upstream: `pull_tfq5_plan.zig:200  pub fn resolveAllocation`.
///
/// # Errors
/// The profile's or a rate's refusal.
pub fn resolve_allocation(
    m: &Manifest,
    profile_str: &str,
    node: NodeSpec,
) -> Result<Allocation, Error> {
    let spec = parse_profile_spec(profile_str)?;
    let mut chosen = vec![0u8; m.tensors.len()];
    let mut fixed: u64 = align16k(64 + m.tensors.len() as u64 * 128) + 2 * ALIGN_16K;
    if let Some(tb) = &m.tables {
        fixed = fixed.checked_add(tb.bytes).ok_or(Error::InvalidTfq5Geometry)?;
    }
    for rs in &m.residuals {
        fixed = fixed.checked_add(rs.bytes).ok_or(Error::InvalidTfq5Geometry)?;
    }
    match spec {
        ProfileSpec::UniformRateX2(r2) => {
            let mut total = fixed;
            for (i, t) in m.tensors.iter().enumerate() {
                let re = t.find_rate(r2).ok_or(Error::RateNotAvailable)?;
                chosen[i] = re.rate_x2;
                total = total
                    .checked_add(tensor_slice_bytes(t, re, node)?)
                    .ok_or(Error::InvalidTfq5Geometry)?;
            }
            let avg = avg_bpw(m, &chosen)?;
            Ok(Allocation {
                rates: chosen,
                estimated_bytes: total,
                avg_bpw: avg,
                budget_exceeded: false,
            })
        }
        ProfileSpec::Preset(pname) => {
            let pr = find_preset(&m.profiles, &pname).ok_or(Error::UnknownTfq5Profile)?;
            let mut total = fixed;
            for (i, t) in m.tensors.iter().enumerate() {
                let r2 = pick_preset_rate(t, &pr, m.num_layers);
                chosen[i] = r2;
                let re = t.find_rate(r2).ok_or(Error::RateNotAvailable)?;
                total = total
                    .checked_add(tensor_slice_bytes(t, re, node)?)
                    .ok_or(Error::InvalidTfq5Geometry)?;
            }
            let avg = avg_bpw(m, &chosen)?;
            Ok(Allocation {
                rates: chosen,
                estimated_bytes: total,
                avg_bpw: avg,
                budget_exceeded: false,
            })
        }
        ProfileSpec::BudgetGib(gib) => solve_budget(m, gib, fixed, chosen, node),
    }
}

fn solve_budget(
    m: &Manifest,
    target_gib: f64,
    fixed: u64,
    mut chosen: Vec<u8>,
    node: NodeSpec,
) -> Result<Allocation, Error> {
    let budget_bytes = (target_gib * ((1u64 << 30) as f64)).round() as u64;
    let mut idx = vec![0usize; m.tensors.len()];
    let mut cur = fixed;
    for (i, t) in m.tensors.iter().enumerate() {
        idx[i] = 0;
        chosen[i] = t.rates[0].rate_x2;
        cur = cur
            .checked_add(tensor_slice_bytes(t, &t.rates[0], node)?)
            .ok_or(Error::InvalidTfq5Geometry)?;
    }
    let exceeded = cur > budget_bytes;
    if !exceeded {
        loop {
            let mut best_i: Option<usize> = None;
            let mut best_eff: f64 = -1.0;
            let mut best_delta: u64 = 0;
            for (i, t) in m.tensors.iter().enumerate() {
                if idx[i] + 1 >= t.rates.len() {
                    continue;
                }
                let lo = &t.rates[idx[i]];
                let hi = &t.rates[idx[i] + 1];
                let b_lo = tensor_slice_bytes(t, lo, node)?;
                let b_hi = tensor_slice_bytes(t, hi, node)?;
                let delta: u64 = if b_hi > b_lo { b_hi - b_lo } else { 1 };
                if cur.saturating_add(delta) > budget_bytes {
                    continue;
                }
                let d_snr = if hi.snr_db > lo.snr_db && lo.snr_db > 0.0 {
                    hi.snr_db - lo.snr_db
                } else {
                    6.0206 * (hi.bpw - lo.bpw).max(0.05)
                };
                let params = f64::from(t.orig_r) * f64::from(t.orig_c);
                let eff = (d_snr * params * sensitivity(t, m.num_layers)) / delta as f64;
                if best_i.is_none()
                    || eff > best_eff
                    || (eff == best_eff && delta < best_delta)
                {
                    best_i = Some(i);
                    best_eff = eff;
                    best_delta = delta;
                }
            }
            let Some(bi) = best_i else {
                break;
            };
            idx[bi] += 1;
            chosen[bi] = m.tensors[bi].rates[idx[bi]].rate_x2;
            cur += best_delta;
        }
    }
    Ok(Allocation {
        rates: chosen.clone(),
        estimated_bytes: cur,
        avg_bpw: avg_bpw(m, &chosen)?,
        budget_exceeded: exceeded,
    })
}

fn sensitivity(t: &TensorEntry, num_layers: u32) -> f64 {
    let role = t.role.to_ascii_lowercase();
    let base: f64 = match role.as_str() {
        "head" => 1.65,
        "embed" => 1.60,
        "attn" => 1.45,
        "down" => 1.30,
        "gate" | "moe" => 1.05,
        "up" => 1.00,
        _ => 1.10,
    };
    if let Some(li) = t.layer_idx {
        if num_layers > 0 && (li <= 1 || li + 2 >= num_layers) {
            return base * 1.35;
        }
    }
    base
}

fn pick_preset_rate(t: &TensorEntry, pr: &PresetEntry, num_layers: u32) -> u8 {
    if pr.prefer_mixed && t.find_rate(0).is_some() {
        return 0;
    }
    let mut want: u8 = pr.default_rate_x2;
    let mut explicit = false;
    for tr in &pr.tensor_rates {
        if tr.name == t.name {
            want = tr.rate_x2;
            explicit = true;
            break;
        }
    }
    if !explicit {
        for rr in &pr.role_rates {
            if rr.role.eq_ignore_ascii_case(&t.role) {
                want = rr.rate_x2;
                break;
            }
        }
        if pr.boundary_boost_x2 > 0 && num_layers > 2 {
            if let Some(li) = t.layer_idx {
                if li == 0 || li + 1 == num_layers {
                    want = 10.min(want.saturating_add(pr.boundary_boost_x2));
                }
            }
        }
    }
    if want == 0 && t.find_rate(0).is_some() {
        return 0;
    }
    let has_uni = t.rates.iter().any(|re| re.rate_x2 > 0);
    let want_f = f64::from(want);
    let mut best: Option<&RateEntry> = None;
    for re in &t.rates {
        if has_uni && re.rate_x2 == 0 {
            continue;
        }
        match best {
            None => best = Some(re),
            Some(b) => {
                let d_re = (re.bpw * 2.0 - want_f).abs();
                let d_be = (b.bpw * 2.0 - want_f).abs();
                if d_re < d_be
                    || (d_re == d_be && re.bpw * 2.0 >= want_f && b.bpw * 2.0 < want_f)
                {
                    best = Some(re);
                }
            }
        }
    }
    best.map_or(0, |b| b.rate_x2)
}

fn find_preset(profiles: &[PresetEntry], name: &str) -> Option<PresetEntry> {
    let key = strip_tfq_prefix(name);
    for p in profiles {
        if p.name.eq_ignore_ascii_case(key) {
            return Some(p.clone());
        }
    }
    // Same-tier legacy aliases only; never silently downgrade to a lower quality tier.
    let alts: &[&str] = if key.eq_ignore_ascii_case("pro") {
        &["high"]
    } else if key.eq_ignore_ascii_case("high") {
        &["pro"]
    } else if key.eq_ignore_ascii_case("micro") {
        &["tiny"]
    } else if key.eq_ignore_ascii_case("tiny") {
        &["micro"]
    } else if key.eq_ignore_ascii_case("mid") || key.eq_ignore_ascii_case("home") {
        &["balanced", "home"]
    } else if key.eq_ignore_ascii_case("balanced") {
        &["home", "mid"]
    } else {
        &[]
    };
    for alt in alts {
        for p in profiles {
            if p.name.eq_ignore_ascii_case(alt) {
                return Some(p.clone());
            }
        }
    }
    None
}

fn avg_bpw(m: &Manifest, chosen: &[u8]) -> Result<f64, Error> {
    let mut tot_p: f64 = 0.0;
    let mut weighted: f64 = 0.0;
    for (t, r2) in m.tensors.iter().zip(chosen.iter().copied()) {
        let p = f64::from(t.orig_r) * f64::from(t.orig_c);
        tot_p += p;
        let re = t.find_rate(r2).ok_or(Error::RateNotAvailable)?;
        weighted += re.bpw * p;
    }
    Ok(if tot_p > 0.0 { weighted / tot_p } else { 0.0 })
}

/// Upstream: `pull_tfq5_plan.zig:359  pub const ByteRange`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ByteRange {
    pub off: u64,
    pub len: u64,
}

/// Upstream: `pull_tfq5_plan.zig:361  pub const TensorRangePlan`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorRangePlan {
    pub slice: TpSlice,
    pub words: Vec<ByteRange>,
    pub scales: Vec<ByteRange>,
    pub su: Option<ByteRange>,
    pub sv: Option<ByteRange>,
    pub words_total: u64,
    pub scales_total: u64,
}

/// Computes exact coalesced HTTP `Range:` slices for one tensor at `(rate, node)`.
///
/// Upstream: `pull_tfq5_plan.zig:374  pub fn planTensorRanges`.
///
/// # Errors
/// [`Error::InvalidTfq5Geometry`] from the slice or a short rate table.
pub fn plan_tensor_ranges(
    t: &TensorEntry,
    re: &RateEntry,
    node: NodeSpec,
) -> Result<TensorRangePlan, Error> {
    let sl = compute_tp_slice(t.r, t.c, t.orig_r, t.orig_c, t.tp_dim, node)?;
    let nbc_loc = u64::from(sl.bc1 - sl.bc0);
    let mut raw_w: Vec<ByteRange> = Vec::new();
    let mut raw_sc: Vec<ByteRange> = Vec::new();
    let mut w_tot: u64 = 0;
    let mut sc_tot: u64 = 0;
    for br in sl.br0..sl.br1 {
        let rate = if re.per_rowblk_rate {
            *re.rowblk_rates
                .get(br as usize)
                .ok_or(Error::InvalidTfq5Geometry)?
        } else {
            re.rate_x2
        };
        let blk_b: u64 = 256 * u64::from(rate) * 4;
        let w_off: u64 = if re.per_rowblk_rate {
            let ro = *re
                .rowblk_word_offs
                .get(br as usize)
                .ok_or(Error::InvalidTfq5Geometry)?;
            re.words_byte_off
                .checked_add(ro * 4)
                .and_then(|v| v.checked_add(u64::from(sl.bc0) * blk_b))
                .ok_or(Error::InvalidTfq5Geometry)?
        } else {
            re.words_byte_off
                .checked_add(
                    (u64::from(br) * u64::from(sl.nbc_total) + u64::from(sl.bc0)) * blk_b,
                )
                .ok_or(Error::InvalidTfq5Geometry)?
        };
        let w_len = nbc_loc.checked_mul(blk_b).ok_or(Error::InvalidTfq5Geometry)?;
        raw_w.push(ByteRange {
            off: w_off,
            len: w_len,
        });
        w_tot += w_len;

        let sc_off = re
            .scales_byte_off
            .checked_add(
                (u64::from(br) * u64::from(sl.nbc_total) + u64::from(sl.bc0)) * 2,
            )
            .ok_or(Error::InvalidTfq5Geometry)?;
        let sc_len = nbc_loc * 2;
        raw_sc.push(ByteRange {
            off: sc_off,
            len: sc_len,
        });
        sc_tot += sc_len;
    }
    let su_r = re.su_byte_off.map(|off| ByteRange {
        off: off + u64::from(sl.bc0) * u64::from(BLOCK_ALIGN) * 2,
        len: u64::from(sl.c_local) * 2,
    });
    let sv_r = re.sv_byte_off.map(|off| ByteRange {
        off: off + u64::from(sl.br0) * u64::from(BLOCK_ALIGN) * 2,
        len: u64::from(sl.r_local) * 2,
    });
    Ok(TensorRangePlan {
        slice: sl,
        words: coalesce_ranges(&raw_w, MAX_RUN_BYTES),
        scales: coalesce_ranges(&raw_sc, MAX_RUN_BYTES),
        su: su_r,
        sv: sv_r,
        words_total: w_tot,
        scales_total: sc_tot,
    })
}

/// Coalesces zero-gap adjacent byte ranges while each run stays `<= max_len`.
///
/// Upstream: `pull_tfq5_plan.zig:415  pub fn coalesceRanges`.
#[must_use]
pub fn coalesce_ranges(input: &[ByteRange], max_len: u64) -> Vec<ByteRange> {
    let mut out: Vec<ByteRange> = Vec::new();
    for r in input {
        if r.len == 0 {
            continue;
        }
        if let Some(last) = out.last_mut() {
            if last.off + last.len == r.off && last.len + r.len <= max_len {
                last.len += r.len;
                continue;
            }
        }
        out.push(*r);
    }
    out
}

/// Exact XXH64 hash matching `tfq_profiles.py` (`seed = 0`).
///
/// Upstream: `pull_tfq5_plan.zig:432  pub fn xxh64`.
#[must_use]
pub fn xxh64(data: &[u8]) -> u64 {
    tensorfold_core::xxhash64::hash(0, data)
}

/// Verifies `data` against optional expected XXH64 hash.
///
/// Upstream: `pull_tfq5_plan.zig:437  pub fn verifyHash`.
///
/// # Errors
/// [`Error::ChecksumMismatch`] when an expected hash is set and differs.
pub fn verify_hash(data: &[u8], expected: Option<u64>) -> Result<u64, Error> {
    let got = xxh64(data);
    if let Some(exp) = expected {
        if got != exp {
            return Err(Error::ChecksumMismatch);
        }
    }
    Ok(got)
}

/// Strictly verifies pulled TFQ5 weight bytes against `weight_xxh64`, `block_xxh64`, or `rowblk_xxh64`.
///
/// Upstream: `pull_tfq5_plan.zig:444  pub fn verifyTensorWords`.
///
/// # Errors
/// [`Error::ChecksumMismatch`] for a wrong length or hash.
pub fn verify_tensor_words(
    w_bytes: &[u8],
    re: &RateEntry,
    sl: &TpSlice,
) -> Result<u64, Error> {
    let mut expected_len: u64 = 0;
    let nbc_loc = u64::from(sl.bc1 - sl.bc0);
    for br in sl.br0..sl.br1 {
        let rb: u64 = if re.per_rowblk_rate {
            u64::from(
                *re.rowblk_rates
                    .get(br as usize)
                    .ok_or(Error::InvalidTfq5Geometry)?,
            )
        } else {
            u64::from(re.rate_x2)
        };
        expected_len += nbc_loc * 256 * rb * 4;
    }
    if w_bytes.len() as u64 != expected_len {
        return Err(Error::ChecksumMismatch);
    }
    let local_hash = xxh64(w_bytes);
    if sl.is_full() {
        if let Some(exp) = re.weight_xxh64 {
            if local_hash != exp {
                return Err(Error::ChecksumMismatch);
            }
        }
        return Ok(local_hash);
    }
    if re.block_xxh64.len()
        == u64::from(sl.nbr_total) as usize * u64::from(sl.nbc_total) as usize
    {
        let mut pos: usize = 0;
        for br in sl.br0..sl.br1 {
            let rate = if re.per_rowblk_rate {
                *re.rowblk_rates
                    .get(br as usize)
                    .ok_or(Error::InvalidTfq5Geometry)?
            } else {
                re.rate_x2
            };
            let blk_b = 256 * usize::from(rate) * 4;
            for bc in sl.bc0..sl.bc1 {
                let idx = br as u64 * u64::from(sl.nbc_total) + u64::from(bc);
                let exp = *re
                    .block_xxh64
                    .get(idx as usize)
                    .ok_or(Error::InvalidTfq5Geometry)?;
                if xxh64(&w_bytes[pos..pos + blk_b]) != exp {
                    return Err(Error::ChecksumMismatch);
                }
                pos += blk_b;
            }
        }
        return Ok(local_hash);
    }
    if re.rowblk_xxh64.len() == sl.nbr_total as usize
        && sl.bc0 == 0
        && sl.bc1 == sl.nbc_total
    {
        let mut pos: usize = 0;
        for br in sl.br0..sl.br1 {
            let rate = if re.per_rowblk_rate {
                *re.rowblk_rates
                    .get(br as usize)
                    .ok_or(Error::InvalidTfq5Geometry)?
            } else {
                re.rate_x2
            };
            let rb_b = sl.nbc_total as usize * 256 * usize::from(rate) * 4;
            let exp = *re
                .rowblk_xxh64
                .get(br as usize)
                .ok_or(Error::InvalidTfq5Geometry)?;
            if xxh64(&w_bytes[pos..pos + rb_b]) != exp {
                return Err(Error::ChecksumMismatch);
            }
            pos += rb_b;
        }
        return Ok(local_hash);
    }
    Ok(local_hash)
}
