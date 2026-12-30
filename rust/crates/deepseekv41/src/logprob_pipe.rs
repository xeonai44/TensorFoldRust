//! Raw head columns gathered in vocabulary order; reply logprobs use the
//! full, untempered target distribution.
//!
//! Port of `zig/src/families/deepseek_v41/logprob_pipe.zig` (90 lines):
//! [`score`] normalizes fp32 head values in fp64 and returns an
//! [`LogprobRow`]; [`Capture`] all-gathers each rank's vocabulary slice in rank
//! order (padding uneven shares) and keeps rank 0's full rows. The upstream
//! `Device` vtable of raw addresses becomes a safe [`Device`] trait; the host
//! test device registers its rows in owned buffers and resolves addresses by
//! range instead of dereferencing pointers (labelled adaptation).

use tensorfold_engine::MAX_TOP;
use tensorfold_fabric::tp::collective::{Collective, DType, Error as CollectiveError, Stream};
use tensorfold_lanes::LogprobRow;

use crate::partition;

/// The refusals of the logprob pipe.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    /// Empty rows, a token past the row, `k > MAX_TOP`, or a row past the capture.
    LogprobRow,
    /// A NaN or positive-infinity logit.
    NonFiniteLogit,
    /// No finite maximum exists (every logit is -infinity).
    NoFiniteLogit,
    /// The vocabulary share refused (`partition::share`).
    Partition(partition::Error),
    /// The rank collective refused an all-gather or check.
    Collective(CollectiveError),
    /// A device hook was given an address outside its owned buffers.
    Device,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::LogprobRow => f.write_str("LogprobRow"),
            Error::NonFiniteLogit => f.write_str("NonFiniteLogit"),
            Error::NoFiniteLogit => f.write_str("NoFiniteLogit"),
            Error::Partition(e) => e.fmt(f),
            Error::Collective(e) => e.fmt(f),
            Error::Device => f.write_str("Device"),
        }
    }
}

impl std::error::Error for Error {}

impl From<partition::Error> for Error {
    fn from(e: partition::Error) -> Self {
        Error::Partition(e)
    }
}

impl From<CollectiveError> for Error {
    fn from(e: CollectiveError) -> Self {
        Error::Collective(e)
    }
}

/// The device side of the capture: scratch slots, row padding, a download
/// and the collective's stream.
///
/// Upstream: `logprob_pipe.zig:6  pub const Device`.
pub trait Device {
    /// Scratch slot `slot` of at least `bytes` (grown, kept): its address.
    fn scratch(&mut self, slot: u32, bytes: usize) -> Result<u64, Error>;
    /// Copy `cols` floats of `src` into `out`, padding the rest of `stride`
    /// with -infinity.
    fn pad(&mut self, src: u64, cols: usize, stride: usize, out: u64) -> Result<(), Error>;
    /// Copy the bytes at `src` into `dst`.
    fn download(&mut self, src: u64, dst: &mut [u8]) -> Result<(), Error>;
    /// The stream the collective runs on.
    fn stream(&self) -> Stream;
}

/// Rank 0's retained host rows and the scratch an all-gather needs.
///
/// Upstream: `logprob_pipe.zig:18  pub const Capture`.
#[derive(Clone, Debug, Default)]
pub struct Capture {
    pub values: Vec<f32>,
    pub padded: Vec<f32>,
    pub vocab: usize,
}

impl Capture {
    /// All ranks call alike before a sampler or grammar can alter the logits;
    /// only rank 0 retains host rows.
    ///
    /// Upstream: `logprob_pipe.zig:30  pub fn gather`.
    ///
    /// # Errors
    /// [`Error::Partition`] for an unshareable vocabulary, [`Error::Collective`]
    /// from the all-gather or its check, or [`Error::Device`] from a hook.
    pub fn gather<D: Device + ?Sized>(
        &mut self,
        comm: Collective,
        d: &mut D,
        lg: u64,
        n: usize,
        vocab: u32,
    ) -> Result<(), Error> {
        let world = comm.world();
        let rank = comm.rank();
        let own = partition::share(vocab, rank as usize, world as usize)?;
        let stride = partition::share(vocab, 0, world as usize)?.len;
        let stream = d.stream();
        self.vocab = vocab as usize;
        self.values.clear();
        self.padded.clear();
        if rank == 0 {
            self.values.resize(n * vocab as usize, 0.0);
            self.padded.resize(world as usize * stride as usize, 0.0);
        }
        let recv = d.scratch(0, 4 * world as usize * stride as usize)?;
        let send = if own.len < stride {
            d.scratch(1, 4 * stride as usize)?
        } else {
            0
        };
        let mut row_bytes = vec![0u8; 4 * world as usize * stride as usize];
        for r in 0..n {
            let source = lg + 4 * r as u64 * u64::from(own.len);
            if own.len < stride {
                d.pad(source, own.len as usize, stride as usize, send)?;
            }
            let src = if own.len < stride { send } else { source };
            comm.all_gather(src, recv, stride as usize, DType::F32, stream)?;
            if rank != 0 {
                continue;
            }
            d.download(recv, &mut row_bytes)?;
            comm.check()?;
            for (i, slot) in self.padded.iter_mut().enumerate() {
                let at = 4 * i;
                let mut b = [0u8; 4];
                b.copy_from_slice(&row_bytes[at..at + 4]);
                *slot = f32::from_ne_bytes(b);
            }
            for w in 0..world as usize {
                let part = partition::share(vocab, w, world as usize)?;
                let at = r * vocab as usize + part.lo as usize;
                let src = w * stride as usize;
                let len = part.len as usize;
                self.values[at..at + len].copy_from_slice(&self.padded[src..src + len]);
            }
        }
        Ok(())
    }

    /// One retained row's logprobs for `token` and the best `k`.
    ///
    /// Upstream: `logprob_pipe.zig:64  pub fn row`.
    ///
    /// # Errors
    /// `LogprobRow` for an empty capture, a row past the retained rows, a
    /// token past the capture or `k > MAX_TOP`; see [`score`].
    pub fn row(&self, r: usize, token: u32, k: u8) -> Result<LogprobRow, Error> {
        if self.vocab == 0 || r >= self.values.len() / self.vocab {
            return Err(Error::LogprobRow);
        }
        score(&self.values[r * self.vocab..(r + 1) * self.vocab], token, k)
    }
}

/// Stable float64 normalization of the actual FP32 head values, rounded only
/// at the public Row boundary.
///
/// Upstream: `logprob_pipe.zig:72  pub fn score`.
///
/// # Errors
/// `LogprobRow` for an empty row, a token past the row or `k > MAX_TOP`;
/// `NonFiniteLogit` for a NaN or +infinity logit; `NoFiniteLogit` when no
/// finite maximum exists.
pub fn score(values: &[f32], token: u32, k: u8) -> Result<LogprobRow, Error> {
    if values.is_empty() || token as usize >= values.len() || k as usize > MAX_TOP {
        return Err(Error::LogprobRow);
    }
    let mut maximum: f64 = f64::NEG_INFINITY;
    for &v in values {
        if v.is_nan() || v == f32::INFINITY {
            return Err(Error::NonFiniteLogit);
        }
        maximum = maximum.max(f64::from(v));
    }
    if !maximum.is_finite() {
        return Err(Error::NoFiniteLogit);
    }
    let mut sum: f64 = 0.0;
    for &v in values {
        sum += (f64::from(v) - maximum).exp();
    }
    let mass = sum.ln();
    let want = usize::from(k).min(values.len());
    let pick = values[token as usize];
    let mut out = LogprobRow {
        token,
        logprob: ((f64::from(pick) - maximum) - mass) as f32,
        count: 0,
        ids: [0; MAX_TOP],
        logprobs: [0.0; MAX_TOP],
        rank: 0,
    };
    for (id, &v) in values.iter().enumerate() {
        if v >= pick {
            out.rank += 1;
        }
        let mut at = 0usize;
        while at < usize::from(out.count) && values[out.ids[at] as usize] >= v {
            at += 1;
        }
        if at >= want {
            continue;
        }
        let end = usize::from(out.count).min(want - 1);
        let mut j = end;
        while j > at {
            out.ids[j] = out.ids[j - 1];
            j -= 1;
        }
        out.ids[at] = u32::try_from(id).expect("index fits u32");
        out.count = (usize::from(out.count) + 1).min(want) as u8;
    }
    for i in 0..usize::from(out.count) {
        let id = out.ids[i] as usize;
        out.logprobs[i] = ((f64::from(values[id]) - maximum) - mass) as f32;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tensorfold_fabric::tp::host::{self, BodyError};

    /// One host rank's device buffers: scratch slots plus the uploaded logits
    /// rows. Addresses are resolved by the buffer's own range, never
    /// dereferenced (the safe replacement for `sampling_pipe.HostDevice`).
    struct HostDevice {
        bufs: [Vec<u8>; 8],
        rows: Vec<u8>,
    }

    impl HostDevice {
        fn new() -> HostDevice {
            HostDevice {
                bufs: std::array::from_fn(|_| Vec::new()),
                rows: Vec::new(),
            }
        }

        fn upload_f32(&mut self, values: &[f32]) -> u64 {
            self.rows.clear();
            for &v in values {
                self.rows.extend_from_slice(&v.to_ne_bytes());
            }
            self.rows.as_ptr() as u64
        }

        fn find(&self, addr: u64, len: usize) -> Option<&[u8]> {
            for buf in std::iter::once(&self.rows).chain(self.bufs.iter()) {
                let base = buf.as_ptr() as u64;
                if addr >= base {
                    let off = (addr - base) as usize;
                    if let Some(end) = off.checked_add(len) {
                        if end <= buf.len() {
                            return Some(&buf[off..end]);
                        }
                    }
                }
            }
            None
        }

        fn find_mut(&mut self, addr: u64, len: usize) -> Option<&mut [u8]> {
            for buf in &mut self.bufs {
                let base = buf.as_ptr() as u64;
                if addr >= base {
                    let off = (addr - base) as usize;
                    if let Some(end) = off.checked_add(len) {
                        if end <= buf.len() {
                            return Some(&mut buf[off..end]);
                        }
                    }
                }
            }
            None
        }
    }

    impl Device for HostDevice {
        fn scratch(&mut self, slot: u32, bytes: usize) -> Result<u64, Error> {
            let buf = self.bufs.get_mut(slot as usize).ok_or(Error::Device)?;
            if buf.len() < bytes {
                buf.resize(bytes, 0);
            }
            Ok(buf.as_ptr() as u64)
        }

        fn pad(&mut self, src: u64, cols: usize, stride: usize, out: u64) -> Result<(), Error> {
            let row = self.find(src, 4 * cols).ok_or(Error::Device)?.to_vec();
            let dst = self.find_mut(out, 4 * stride).ok_or(Error::Device)?;
            let neg_inf = f32::NEG_INFINITY.to_ne_bytes();
            for i in 0..stride {
                dst[4 * i..4 * i + 4].copy_from_slice(&neg_inf);
            }
            dst[..4 * cols].copy_from_slice(&row);
            Ok(())
        }

        fn download(&mut self, src: u64, dst: &mut [u8]) -> Result<(), Error> {
            let s = self.find(src, dst.len()).ok_or(Error::Device)?;
            dst.copy_from_slice(s);
            Ok(())
        }

        fn stream(&self) -> Stream {
            0
        }
    }

    fn be(e: impl std::fmt::Display) -> BodyError {
        e.to_string().into()
    }

    /// An independently sorted, float64 probability reference.
    ///
    /// Upstream: `logprob_test.zig:10  pub fn reference`.
    fn reference(values: &[f32], token: u32, k: u8) -> LogprobRow {
        let mut ids: Vec<u32> = (0..values.len() as u32).collect();
        ids.sort_by(|&x, &y| {
            let (vx, vy) = (values[x as usize], values[y as usize]);
            if vx > vy || (vx == vy && x < y) {
                std::cmp::Ordering::Less
            } else {
                std::cmp::Ordering::Greater
            }
        });
        let max = f64::from(values[ids[0] as usize]);
        let mut total = 0.0f64;
        for &id in &ids {
            total += (f64::from(values[id as usize]) - max).exp();
        }
        let count = values.len().min(usize::from(k));
        let mut out = LogprobRow {
            token,
            logprob: ((f64::from(values[token as usize]) - max).exp() / total).ln() as f32,
            count: count as u8,
            ids: [0; MAX_TOP],
            logprobs: [0.0; MAX_TOP],
            rank: 0,
        };
        for &v in values {
            if v >= values[token as usize] {
                out.rank += 1;
            }
        }
        for (at, &id) in ids[..count].iter().enumerate() {
            out.ids[at] = id;
            out.logprobs[at] = ((f64::from(values[id as usize]) - max).exp() / total).ln() as f32;
        }
        out
    }

    /// Upstream: `logprob_test.zig:24  pub fn equal`.
    fn equal(expected: LogprobRow, actual: LogprobRow) {
        assert_eq!(expected.token, actual.token);
        assert_eq!(expected.count, actual.count);
        assert_eq!(expected.rank, actual.rank);
        if expected.logprob.is_infinite() {
            assert_eq!(expected.logprob, actual.logprob);
        } else {
            assert!(
                (expected.logprob - actual.logprob).abs() <= 0.000002,
                "{expected:?} vs {actual:?}"
            );
        }
        let n = usize::from(expected.count);
        assert_eq!(
            &expected.ids[..n],
            &actual.ids[..n],
            "{expected:?} vs {actual:?}"
        );
        for (e, v) in expected.logprobs[..n].iter().zip(&actual.logprobs[..n]) {
            if e.is_infinite() {
                assert_eq!(e, v);
            } else {
                assert!((e - v).abs() <= 0.000002, "{e} vs {v}");
            }
        }
    }

    struct Case {
        values: Vec<f32>,
        rows: usize,
        world: u32,
        planted: bool,
    }

    fn rank_body(comm: Collective, rank: u32, c: &Case) -> Result<(), BodyError> {
        let vocab = c.values.len() / c.rows;
        let part = partition::share(vocab as u32, rank as usize, c.world as usize).map_err(be)?;
        let lo = part.lo as usize;
        let len = part.len as usize;
        let mut own = Vec::with_capacity(c.rows * len);
        for r in 0..c.rows {
            own.extend_from_slice(&c.values[r * vocab + lo..][..len]);
        }
        let mut host = HostDevice::new();
        let lg = host.upload_f32(&own);
        let mut capture = Capture::default();
        capture
            .gather(comm, &mut host, lg, c.rows, vocab as u32)
            .map_err(be)?;
        if rank != 0 {
            assert!(capture.values.is_empty());
            return Ok(());
        }
        assert_eq!(c.values, capture.values);
        for r in 0..c.rows {
            let values = &c.values[r * vocab..][..vocab];
            for k in [0u8, 1, 20] {
                for token in [
                    0u32,
                    part.len - 1,
                    (part.len as usize).min(vocab - 1) as u32,
                    (vocab - 1) as u32,
                ] {
                    let expected = reference(values, token, k);
                    equal(expected, capture.row(r, token, k).map_err(be)?);
                }
            }
        }
        // A shard-local normalizer and a lost global ID must fail this independent check.
        if c.planted {
            let full = &c.values[..vocab];
            let expected = reference(full, 0, 20);
            let wrong = score(&full[..len], 0, 20).map_err(be)?;
            assert!((wrong.logprob - expected.logprob).abs() > 0.1);
            let right = capture.row(0, (vocab - 1) as u32, 20).map_err(be)?;
            assert!(right.ids[0] >= part.len);
        }
        Ok(())
    }

    /// Mirrors `logprob_test.zig:83` test "DeepSeek logprobs: gathered TP2
    /// rows, uneven TP3/4 and top-k match the independent float64 distribution".
    #[test]
    fn gathered_tp2_rows_uneven_tp3_tp4_and_top_k_match_the_independent_float64_distribution() {
        let vocab = 1280usize;
        let mut values = vec![0.0f32; 4 * vocab];
        for r in 0..4 {
            for (i, v) in values[r * vocab..][..vocab].iter_mut().enumerate() {
                let n = ((i * 17 + r * 53) % 100) as i32;
                *v = n as f32 / 16.0 - 3.0;
            }
        }
        values[0] = 10.0;
        values[vocab - 1] = 12.0;
        values[vocab + 639] = 20.0;
        values[vocab + 640] = 20.0;
        for v in &mut values[2 * vocab..3 * vocab] {
            *v += 10000.0;
        }
        for v in &mut values[3 * vocab..][..vocab / 2] {
            *v = f32::NEG_INFINITY;
        }
        for world in [1u32, 2, 3, 4] {
            let c = Case {
                values: values.clone(),
                rows: 4,
                world,
                planted: world == 2,
            };
            host::run(world, c, rank_body).expect("host run");
        }
    }

    /// Mirrors `logprob_test.zig:103` test "DeepSeek logprobs: large offsets,
    /// minus infinity, ties and malformed head rows".
    #[test]
    fn large_offsets_minus_infinity_ties_and_malformed_head_rows() {
        let v = [-f32::INFINITY, 1e20, 1e20, 1e20];
        let row = score(&v, 2, 20).expect("row");
        assert!(
            (row.logprob - (-(3.0f64).ln()) as f32).abs() <= 0.000001,
            "{}",
            row.logprob
        );
        assert_eq!(&[1, 2, 3, 0], &row.ids[..usize::from(row.count)]);
        assert_eq!(3, row.rank);
        assert_eq!(
            score(&[f32::NAN, 0.0], 0, 1).unwrap_err(),
            Error::NonFiniteLogit
        );
        assert_eq!(
            score(&[f32::INFINITY, 0.0], 0, 1).unwrap_err(),
            Error::NonFiniteLogit
        );
        assert_eq!(
            score(&[f32::NEG_INFINITY], 0, 1).unwrap_err(),
            Error::NoFiniteLogit
        );
        assert_eq!(score(&[0.0], 1, 1).unwrap_err(), Error::LogprobRow);
        assert_eq!(score(&[0.0], 0, 21).unwrap_err(), Error::LogprobRow);
    }

    /// Port-added: an empty capture and a row past the retained rows refuse
    /// `LogprobRow`, matching `row`'s guards.
    #[test]
    fn empty_capture_and_missing_row_refuse_logprob_row() {
        let capture = Capture::default();
        assert_eq!(capture.row(0, 0, 1).unwrap_err(), Error::LogprobRow);
        let capture = Capture {
            values: vec![1.0, 2.0],
            padded: Vec::new(),
            vocab: 2,
        };
        assert_eq!(capture.row(1, 0, 1).unwrap_err(), Error::LogprobRow);
        assert_eq!(capture.row(0, 2, 1).unwrap_err(), Error::LogprobRow);
        assert!(capture.row(0, 1, 1).is_ok());
    }
}
