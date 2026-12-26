//! Opt-in 4-bit/64 MTP draft head quantized in memory at load from an
//! 8-bit/64 GLM lm_head.
//!
//! Port of the host-testable parts of `zig/src/families/glm/draft_head_q4.zig`
//! (247 lines): the setting, the byte layout, the group quantizer (serial and
//! parallel) and the host decision/synthesis path (owned buffers instead of
//! a Metal device buffer). The Metal `device.buffer` allocation and the
//! `wts.Weights` mutation ride the Metal weights tape; the host
//! `maybe_make` performs the same checks and synthesis into owned storage.

use tensorfold_core::affine4;
use tensorfold_core::environment_read::{self, ReadEnvironment};

use crate::affine;

/// The setting's registered name (`draft_head_q4.zig:12`).
pub const NAME: &str = "GLM_DRAFT_HEAD_Q4";

/// The format every GLM kernel is generated for (`affine.zig:8`).
const FMT: affine::Width = affine::Width { bits: 4, group: 64 };

/// Upstream: `draft_head_q4.zig:8  const max_workers`.
const MAX_WORKERS: usize = 16;

/// Why a 4-bit group refused (`draft_head_q4.zig:101`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Q4Error {
    NonFiniteAffineInput,
    NonFiniteAffineRange,
}

impl std::fmt::Display for Q4Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Q4Error::NonFiniteAffineInput => "NonFiniteAffineInput",
            Q4Error::NonFiniteAffineRange => "NonFiniteAffineRange",
        })
    }
}

impl std::error::Error for Q4Error {}

/// Parse `GLM_DRAFT_HEAD_Q4`: unset, blank or `0` is off; `1` enables
/// in-memory 4-bit draft head synthesis.
///
/// Upstream: `draft_head_q4.zig:14  pub fn enabled`.
///
/// # Errors
/// [`tensorfold_core::environment::Error`] for malformed text.
pub fn enabled(raw: Option<&str>) -> Result<bool, tensorfold_core::environment::Error> {
    environment_read::value::<bool>(NAME, raw, false)
}

/// Read `GLM_DRAFT_HEAD_Q4` from the process environment (default off).
///
/// Upstream: `draft_head_q4.zig:19  pub fn fromEnvironment`.
///
/// # Errors
/// [`tensorfold_core::environment::Error`] for malformed text.
pub fn from_environment() -> Result<bool, tensorfold_core::environment::Error> {
    environment_read::read::<bool>(NAME, false)
}

/// The injectable form of [`from_environment`].
///
/// # Errors
/// [`tensorfold_core::environment::Error`] for malformed text.
pub fn from_environment_with<E: ReadEnvironment>(
    env: &E,
) -> Result<bool, tensorfold_core::environment::Error> {
    let raw = env.get(NAME);
    environment_read::value::<bool>(NAME, raw.as_deref(), false)
}

/// Aligned shared-buffer byte size required to pack an [n, k] matrix at
/// 4-bit/64.
///
/// Upstream: `draft_head_q4.zig:31  pub fn bytesNeeded`.
#[must_use]
pub fn bytes_needed(n: u32, k: u32) -> usize {
    let wb = affine::w_bytes(n as usize, k as usize, FMT);
    let sb = affine::s_bytes(n as usize, k as usize, FMT);
    let s_off = wb.next_multiple_of(256);
    let b_off = (s_off + sb).next_multiple_of(256);
    (b_off + sb).next_multiple_of(256)
}

/// The dequantized 4-bit packing of one group range: serial order matches
/// `quantizeGroups`.
///
/// Upstream: `draft_head_q4.zig:112  fn quantizeGroups`.
///
/// # Errors
/// [`Q4Error::NonFiniteAffineInput`] for a non-finite 8-bit scale/bias,
/// [`Q4Error::NonFiniteAffineRange`] for a degenerate 4-bit scale.
#[allow(clippy::too_many_arguments)]
pub fn quantize_groups(
    src_w: &[u8],
    src_s: &[u16],
    src_b: &[u16],
    dst_w: &mut [u32],
    dst_s: &mut [u16],
    dst_b: &mut [u16],
    first: usize,
    last: usize,
) -> Result<(), Q4Error> {
    for g in first..last {
        let s8 = affine4::as_float(src_s[g]);
        let b8 = affine4::as_float(src_b[g]);
        if !s8.is_finite() || !b8.is_finite() {
            return Err(Q4Error::NonFiniteAffineInput);
        }
        let mut vals = [0f32; 64];
        let mut lower = f32::INFINITY;
        let mut upper = f32::NEG_INFINITY;
        let q8 = &src_w[g * 64..g * 64 + 64];
        for (i, &q) in q8.iter().enumerate() {
            let v = s8 * f32::from(q) + b8;
            vals[i] = v;
            lower = lower.min(v);
            upper = upper.max(v);
        }
        let mut bias = if lower.abs() > upper.abs() { lower } else { upper };
        let mut scale = ((upper - lower) / 15.0).max(1e-7);
        if bias >= 0.0 {
            scale = -scale;
        }
        let zero = (bias / scale).round();
        if zero != 0.0 {
            scale = bias / zero;
        } else {
            bias = 0.0;
        }
        if !scale.is_finite() || scale == 0.0 {
            return Err(Q4Error::NonFiniteAffineRange);
        }
        dst_s[g] = affine4::as_bf16(scale);
        dst_b[g] = affine4::as_bf16(bias);
        let w = &mut dst_w[g * 8..g * 8 + 8];
        w.fill(0);
        for (idx, &v) in vals.iter().enumerate() {
            let code = ((v - bias) / scale)
                .round()
                .clamp(0.0, 15.0);
            let code = code as u32;
            w[idx / 8] |= code << (4 * (idx % 8));
        }
    }
    Ok(())
}

/// Upstream: `draft_head_q4.zig:95  fn quantizeParallel` over contiguous
/// group ranges; every thread's range is disjoint, the outputs owned slices.
///
/// # Errors
/// Any range's [`Q4Error`]; the first in worker order.
pub fn quantize_parallel(
    src_w: &[u8],
    src_s: &[u16],
    src_b: &[u16],
    dst_w: &mut [u32],
    dst_s: &mut [u16],
    dst_b: &mut [u16],
    groups: usize,
) -> Result<(), Q4Error> {
    let cpus = std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get);
    let workers = MAX_WORKERS.min(cpus).min((groups / 4096).max(1)).max(1);
    let per = groups.div_ceil(workers);
    if workers == 1 {
        return quantize_groups(src_w, src_s, src_b, dst_w, dst_s, dst_b, 0, groups.min(per));
    }
    let results: Vec<Result<(), Q4Error>> = std::thread::scope(|scope| {
        let mut handles = Vec::new();
        let w_iter = dst_w.chunks_mut(per * 8);
        let s_iter = dst_s.chunks_mut(per);
        let b_iter = dst_b.chunks_mut(per);
        let sw_iter = src_w.chunks(per * 64);
        let ss_iter = src_s.chunks(per);
        let sb_iter = src_b.chunks(per);
        for (t, (((((wc, sc), bc), swc), ssc), sbc)) in w_iter
            .zip(s_iter)
            .zip(b_iter)
            .zip(sw_iter)
            .zip(ss_iter)
            .zip(sb_iter)
            .enumerate()
        {
            let n = sc.len();
            handles.push((
                t,
                scope.spawn(move || {
                    quantize_groups(swc, ssc, sbc, wc, sc, bc, 0, n)
                }),
            ));
        }
        let mut out = vec![Ok(()); workers];
        for (t, h) in handles {
            out[t] = h.join().unwrap_or(Err(Q4Error::NonFiniteAffineRange));
        }
        out
    });
    for r in results {
        r?;
    }
    Ok(())
}

/// A host-draft-head source: the 8-bit/64 head matrix and the state the
/// Metal `wts.Weights` carries (`w.head`, `w.mtp`, `w.draft_head`,
/// `w.bytes`, `w.buffers`, `c.tp`).
///
/// Upstream: the fields of `wts.Weights` and `cfg.Config` that `maybeMake`
/// reads (`draft_head_q4.zig:39`).
#[derive(Clone, Debug, Default)]
pub struct WeightState {
    pub head: Option<Head>,
    pub tp: u32,
    pub has_mtp: bool,
    pub draft_head: Option<DraftHead>,
    pub bytes: usize,
    pub buffers: usize,
}

/// An 8-bit/64 affine head as stored (`wts.Weights.head`'s fields).
#[derive(Clone, Debug)]
pub struct Head {
    pub n: u32,
    pub k: u32,
    pub bits: u8,
    pub group: u16,
    pub more: u8,
    /// MLX 8-bit words: [n, k] u8.
    pub w: Vec<u8>,
    pub s: Vec<u16>,
    pub b: Vec<u16>,
}

/// A synthesized 4-bit/64 draft head in owned storage (the Metal buffer's
/// host stand-in).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DraftHead {
    pub words: Vec<u32>,
    pub scales: Vec<u16>,
    pub biases: Vec<u16>,
    pub n: u32,
    pub k: u32,
    pub bits: u8,
    pub group: u16,
}

/// Build a 4-bit/64 `w.draft_head` from an 8-bit/64 `w.head` when opted in,
/// `--drafter` is absent, and memory fits.
///
/// Upstream: `draft_head_q4.zig:39  pub fn maybeMake`.
///
/// # Errors
/// [`Q4Error`] for non-finite affine inputs in the 8-bit head.
pub fn maybe_make(
    w: &mut WeightState,
    on: bool,
    external_drafter: bool,
    used: usize,
    limit: usize,
) -> Result<(), Q4Error> {
    if !on || external_drafter || w.tp != 1 || !w.has_mtp || w.draft_head.is_some() {
        return Ok(());
    }
    let Some(h) = w.head.clone() else { return Ok(()) };
    if h.more != 0 || h.bits != 8 || h.group != 64 || h.n == 0 || h.k == 0 || h.k % 64 != 0 {
        return Ok(());
    }
    let wb = affine::w_bytes(h.n as usize, h.k as usize, FMT);
    let sb = affine::s_bytes(h.n as usize, h.k as usize, FMT);
    let need = bytes_needed(h.n, h.k);
    if used.saturating_add(need) > limit {
        return Ok(());
    }
    let ng = h.k as usize / 64;
    let groups = h.n as usize * ng;
    let mut words = vec![0u32; wb / 4];
    let mut scales = vec![0u16; sb / 2];
    let mut biases = vec![0u16; sb / 2];
    let dst_w: &mut [u32] = &mut words[..groups * 8];
    let dst_s: &mut [u16] = &mut scales[..groups];
    let dst_b: &mut [u16] = &mut biases[..groups];
    quantize_parallel(&h.w[..groups * 64], &h.s[..groups], &h.b[..groups], dst_w, dst_s, dst_b, groups)?;
    w.draft_head = Some(DraftHead {
        words,
        scales,
        biases,
        n: h.n,
        k: h.k,
        bits: 4,
        group: 64,
    });
    w.bytes += need;
    w.buffers += 1;
    Ok(())
}

/// Read `GLM_DRAFT_HEAD_Q4` first so malformed text fails closed, then
/// synthesize `w.draft_head` when active.
///
/// Upstream: `draft_head_q4.zig:24  pub fn maybeMakeFromEnv`.
///
/// # Errors
/// [`tensorfold_core::environment::Error`] or [`Q4Error`].
pub fn maybe_make_from_env<E: ReadEnvironment>(
    env: &E,
    w: &mut WeightState,
    external_drafter: bool,
    used: usize,
    limit: usize,
) -> Result<(), EnvQ4Error> {
    let on = from_environment_with(env).map_err(EnvQ4Error::Environment)?;
    maybe_make(w, on, external_drafter, used, limit).map_err(EnvQ4Error::Q4)
}

/// The two refusals of [`maybe_make_from_env`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EnvQ4Error {
    Environment(tensorfold_core::environment::Error),
    Q4(Q4Error),
}

impl std::fmt::Display for EnvQ4Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            EnvQ4Error::Environment(_) => f.write_str("InvalidEnvironment"),
            EnvQ4Error::Q4(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for EnvQ4Error {}

/// A test environment: `name -> value`.
pub struct MapEnv(pub Vec<(&'static str, String)>);

impl ReadEnvironment for MapEnv {
    fn get(&self, name: &str) -> Option<String> {
        self.0
            .iter()
            .find(|(k, _)| *k == name)
            .map(|(_, v)| v.clone())
    }
}

#[cfg(test)]
/// A test head of `n` x `k` 8-bit/64 affine groups with the upstream's
/// byte pattern (`draft_head_q4.zig:139  fn makeTestHeadWeights`), on host.
fn make_test_head(n: u32, k: u32) -> Head {
    let count = n as usize * k as usize;
    let groups = count / 64;
    let mut w = vec![0u8; count];
    for (i, b) in w.iter_mut().enumerate() {
        *b = (i.wrapping_mul(37).wrapping_add(13)) as u8;
    }
    Head {
        n,
        k,
        bits: 8,
        group: 64,
        more: 0,
        w,
        s: vec![affine4::as_bf16(0.01); groups],
        b: vec![affine4::as_bf16(-1.27); groups],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quantize_groups_packs_4_bit_codes_within_8_bit_group_range_and_parallel_matches_serial() {
        // upstream draft_head_q4.zig:144
        let ng = 2;
        let rows = 4096;
        let groups = rows * ng;
        let mut sw = vec![0u8; groups * 64];
        let mut ss = vec![0u16; groups];
        let mut sb = vec![0u16; groups];
        let mut state: u32 = 42;
        for g in 0..groups {
            ss[g] = affine4::as_bf16(0.01);
            sb[g] = affine4::as_bf16(-1.27);
            for i in 0..64 {
                state = state.wrapping_mul(1103515245).wrapping_add(12345);
                sw[g * 64 + i] = (state >> 16) as u8;
            }
        }
        let mut dw0 = vec![0u32; groups * 8];
        let mut ds0 = vec![0u16; groups];
        let mut db0 = vec![0u16; groups];
        let mut dw1 = vec![0u32; groups * 8];
        let mut ds1 = vec![0u16; groups];
        let mut db1 = vec![0u16; groups];
        quantize_groups(&sw, &ss, &sb, &mut dw0, &mut ds0, &mut db0, 0, groups).unwrap();
        quantize_parallel(&sw, &ss, &sb, &mut dw1, &mut ds1, &mut db1, groups).unwrap();
        assert_eq!(dw0, dw1);
        assert_eq!(ds0, ds1);
        assert_eq!(db0, db1);
        for i in 0..64 {
            let want = affine4::as_float(ss[0]) * f32::from(sw[i]) + affine4::as_float(sb[0]);
            let code = (dw0[i / 8] >> (4 * (i % 8))) & 0xf;
            let got = affine4::as_float(ds0[0]) * code as f32 + affine4::as_float(db0[0]);
            assert!((want - got).abs() < 0.15, "{i}: want {want} got {got}");
        }
        assert_eq!(356_843_520, bytes_needed(154880, 4096));
        let mut w = WeightState {
            head: Some(Head {
                n: 154880,
                k: 4096,
                bits: 8,
                group: 64,
                more: 0,
                w: Vec::new(),
                s: Vec::new(),
                b: Vec::new(),
            }),
            ..WeightState::default()
        };
        // no MTP: nothing synthesized
        maybe_make(&mut w, true, false, 0, 1 << 40).unwrap();
        assert!(w.draft_head.is_none());
        w.has_mtp = true;
        let need = bytes_needed(154880, 4096);
        maybe_make(&mut w, true, false, 1000, 1000 + need - 1).unwrap();
        assert!(w.draft_head.is_none());
        w.head.as_mut().unwrap().bits = 4;
        maybe_make(&mut w, true, false, 0, 1 << 40).unwrap();
        assert!(w.draft_head.is_none());
        // host synthesis path (the Metal buffer is replaced by owned storage)
        let n = 16;
        let k = 128;
        let mut wm = WeightState {
            head: Some(make_test_head(n, k)),
            tp: 1,
            has_mtp: true,
            draft_head: None,
            bytes: 0,
            buffers: 3,
        };
        let need = bytes_needed(n, k);
        maybe_make(&mut wm, false, false, 100, 100 + need).unwrap();
        assert!(wm.draft_head.is_none() && wm.bytes == 0 && wm.buffers == 3);
        maybe_make(&mut wm, true, true, 100, 100 + need).unwrap();
        assert!(wm.draft_head.is_none() && wm.bytes == 0 && wm.buffers == 3);
        maybe_make(&mut wm, true, false, 100, 100 + need).unwrap();
        assert!(wm.draft_head.is_some());
        assert_eq!(wm.draft_head.as_ref().unwrap().bits, 4);
        assert_eq!(wm.bytes, need);
        assert_eq!(wm.buffers, 4);
    }

    #[test]
    fn glm_draft_head_q4_defaults_off_refuses_bad_text_and_skips_synthesis_when_drafter_is_set() {
        // upstream draft_head_q4.zig:215 (process env reads replaced by an
        // injectable map through the shared environment reader)
        for raw in [None, Some(""), Some("   "), Some("0")] {
            assert!(!enabled(raw).unwrap());
        }
        assert!(enabled(Some("1")).unwrap());
        assert!(enabled(Some("yes")).is_err());
        assert!(enabled(Some("2")).is_err());
        let why = environment_read::describe(NAME, "yes");
        assert!(why.starts_with("GLM_DRAFT_HEAD_Q4=\"yes\":"));
        let n = 16;
        let k = 128;
        let need = bytes_needed(n, k);
        let fresh = |bufs| WeightState {
            head: Some(make_test_head(n, k)),
            tp: 1,
            has_mtp: true,
            draft_head: None,
            bytes: 0,
            buffers: bufs,
        };
        let mut w0 = fresh(3);
        let bad = MapEnv(vec![(NAME, "yes".to_owned())]);
        assert_eq!(
            maybe_make_from_env(&bad, &mut w0, false, 0, 1 << 40),
            Err(EnvQ4Error::Environment(tensorfold_core::environment::Error))
        );
        let unset = MapEnv(Vec::new());
        maybe_make_from_env(&unset, &mut w0, false, 0, need).unwrap();
        assert!(w0.draft_head.is_none() && w0.bytes == 0 && w0.buffers == 3);
        let zero = MapEnv(vec![(NAME, "0".to_owned())]);
        maybe_make_from_env(&zero, &mut w0, false, 0, need).unwrap();
        assert!(w0.draft_head.is_none() && w0.bytes == 0 && w0.buffers == 3);
        let one = MapEnv(vec![(NAME, "1".to_owned())]);
        maybe_make_from_env(&one, &mut w0, true, 0, need).unwrap();
        assert!(w0.draft_head.is_none() && w0.bytes == 0 && w0.buffers == 3);
        maybe_make_from_env(&one, &mut w0, false, 0, need).unwrap();
        assert!(w0.draft_head.is_some());
        assert_eq!(w0.draft_head.as_ref().unwrap().bits, 4);
        assert_eq!(w0.bytes, need);
        assert_eq!(w0.buffers, 4);
    }
}
