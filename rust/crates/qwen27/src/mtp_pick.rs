//! TF_Q27_MTP_GPU_PICK: the MTP head's draft pick from a GPU top-1 row, and
//! its chance bit-equal to the CPU pick's.
//!
//! Port of `zig/src/families/qwen27/mtp_pick.zig` (176 lines). The pure
//! `mtp.pick` helper lives beside the picker here; the Metal `mtp.zig` head
//! remains the device gap.

use tensorfold_core::bf16_topk::{self, Error as TopKError, Params, Row, MAX_ROWS as TOPK_MAX_ROWS};

/// A logits row's pick and its probability under the head's softmax.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pick {
    pub token: u32,
    pub chance: f32,
}

/// Rows one top-k dispatch takes: a wider pass keeps the CPU pick.
pub const MAX_ROWS: usize = TOPK_MAX_ROWS;

/// Why a pick was refused (`mtp_pick.zig`'s error set plus `mtp.zig`'s).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadLogits,
    NonfiniteLogits,
    BadTopKResult,
    BadTopKShape,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::BadLogits => "BadLogits",
            Error::NonfiniteLogits => "NonfiniteLogits",
            Error::BadTopKResult => "BadTopKResult",
            Error::BadTopKShape => "BadTopKShape",
        })
    }
}

impl std::error::Error for Error {}

impl From<TopKError> for Error {
    fn from(e: TopKError) -> Error {
        match e {
            TopKError::NonfiniteTopK => Error::NonfiniteLogits,
            TopKError::BadTopKShape => Error::BadTopKShape,
            TopKError::BadTopKResult => Error::BadTopKResult,
        }
    }
}

/// The top-1 launch for `rows` logits rows of `vocab` values each.
///
/// Upstream: `mtp_pick.zig:11  pub fn params`.
#[must_use]
pub fn params(rows: u32, vocab: u32) -> Params {
    Params {
        rows,
        vocab,
        k: 1,
        stride: vocab,
    }
}

/// The CPU pick: the argmax token and one over the sum of exp(v - top) over
/// every value in row order (upstream `mtp.zig:27  pub fn pick`).
///
/// # Errors
/// [`Error::BadLogits`] for an empty row, [`Error::NonfiniteLogits`] for a
/// nonfinite value.
pub fn pick(values: &[u16]) -> Result<Pick, Error> {
    let token = crate::session::argmax(values).map_err(|e| match e {
        crate::session::Error::BadLogits => Error::BadLogits,
        crate::session::Error::NonfiniteLogits => Error::NonfiniteLogits,
    })?;
    let top = f32::from_bits((values[token as usize] as u32) << 16);
    let mut sum: f64 = 0.0;
    for &v in values {
        let x = f32::from_bits((v as u32) << 16);
        sum += f64::from(x - top).exp();
    }
    Ok(Pick {
        token,
        chance: (1.0 / sum) as f32,
    })
}

/// Each BF16 value's softmax term against one top value, computed once: the
/// sum's terms and order stay the CPU pick's.
pub struct Memo {
    terms: Vec<f64>,
    marks: Vec<u32>,
    pub stamp: u32,
    top: Option<u16>,
}

impl Memo {
    /// Upstream: `mtp_pick.zig:22  pub fn init`.
    ///
    /// # Errors
    /// Never for the fixed table sizes; kept as a `Result` to mirror the
    /// upstream allocation signature.
    pub fn init() -> Result<Memo, Error> {
        Ok(Memo {
            terms: vec![0.0; 1 << 16],
            marks: vec![0; 1 << 16],
            stamp: 0,
            top: None,
        })
    }

    fn aim(&mut self, top: u16) {
        if self.top == Some(top) {
            return;
        }
        self.top = Some(top);
        if self.stamp == u32::MAX {
            self.marks.fill(0);
            self.stamp = 0;
        }
        self.stamp += 1;
    }

    /// One over the sum of exp(v - top), every value in row order, as the CPU
    /// pick adds them.
    ///
    /// Upstream: `mtp_pick.zig:44  pub fn chance`.
    pub fn chance(&mut self, values: &[u16], top: u16) -> f32 {
        self.aim(top);
        let high = f32::from_bits((top as u32) << 16);
        let mut sum: f64 = 0.0;
        for &v in values {
            let idx = usize::from(v);
            if self.marks[idx] != self.stamp {
                self.marks[idx] = self.stamp;
                let x = f32::from_bits((v as u32) << 16);
                self.terms[idx] = f64::from(x - high).exp();
            }
            sum += self.terms[idx];
        }
        (1.0 / sum) as f32
    }
}

/// The pick from a logits row's top-1 result; a nonfinite row fails as the CPU
/// pick does.
///
/// Upstream: `mtp_pick.zig:62  pub fn fromRow`.
///
/// # Errors
/// [`Error::BadLogits`] for an oversized row, [`Error::NonfiniteLogits`] for
/// a nonfinite row, [`Error::BadTopKResult`] when the result misreads its row.
pub fn from_row(row: &Row, values: &[u16], memo: &mut Memo) -> Result<Pick, Error> {
    let vocab = u32::try_from(values.len()).map_err(|_| Error::BadLogits)?;
    let p = params(1, vocab);
    let entries = bf16_topk::decode(row, p).map_err(Error::from)?;
    let top: u16 = ((entries[0].score.to_bits()) >> 16) as u16;
    if values[entries[0].token as usize] != top {
        return Err(Error::BadTopKResult);
    }
    Ok(Pick {
        token: entries[0].token,
        chance: memo.chance(values, top),
    })
}

/// One fused pass's order: rows in, the head, picks and saves, then a single
/// commit. Zig's `anytype` context is the [`Fused`] trait.
///
/// Upstream: `mtp_pick.zig:74  pub fn fused`.
///
/// # Errors
/// The context's own refusal; a failed step never reaches `commit`.
pub fn fused<C: Fused>(ctx: &mut C) -> Result<C::Out, C::Error> {
    ctx.before()?;
    let out = ctx.head()?;
    ctx.after(&out)?;
    ctx.commit()?;
    Ok(out)
}

/// The fused pass's context methods.
pub trait Fused {
    type Out;
    type Error;
    fn before(&mut self) -> Result<(), Self::Error>;
    fn head(&mut self) -> Result<Self::Out, Self::Error>;
    fn after(&mut self, out: &Self::Out) -> Result<(), Self::Error>;
    fn commit(&mut self) -> Result<(), Self::Error>;
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Recorder {
        log: Vec<u8>,
        fail: u8,
    }

    #[derive(Debug, PartialEq, Eq)]
    enum TestError {
        Injected,
    }

    impl Recorder {
        fn new(fail: u8) -> Recorder {
            Recorder {
                log: Vec::new(),
                fail,
            }
        }
        fn note(&mut self, c: u8) -> Result<(), TestError> {
            if self.fail == c {
                return Err(TestError::Injected);
            }
            self.log.push(c);
            Ok(())
        }
    }

    impl Fused for Recorder {
        type Out = u32;
        type Error = TestError;
        fn before(&mut self) -> Result<(), TestError> {
            self.note(b'g')
        }
        fn head(&mut self) -> Result<u32, TestError> {
            self.note(b'h')?;
            Ok(7)
        }
        fn after(&mut self, out: &u32) -> Result<(), TestError> {
            assert_eq!(&7, out);
            self.note(b'p')
        }
        fn commit(&mut self) -> Result<(), TestError> {
            self.note(b'c')
        }
    }

    /// Mirrors mtp_pick.zig:106.
    #[test]
    fn qwen27_mtp_pick_a_fused_absorb_gathers_runs_the_head_picks_and_saves_then_commits_once() {
        let mut r = Recorder::new(0);
        assert_eq!(fused(&mut r), Ok(7));
        assert_eq!(b"ghpc", r.log.as_slice());
        for &at in b"ghp" {
            let mut bad = Recorder::new(at);
            assert_eq!(fused(&mut bad), Err(TestError::Injected));
            assert!(!bad.log.contains(&b'c'));
        }
    }

    fn expect_same(values: &[u16], memo: &mut Memo) {
        let cpu = pick(values).unwrap();
        let row = bf16_topk::oracle(values, 1).unwrap();
        let gpu = from_row(&row, values, memo).unwrap();
        assert_eq!(cpu.token, gpu.token);
        assert_eq!(cpu.chance.to_bits(), gpu.chance.to_bits());
    }

    /// A small deterministic xorshift PRNG for the upstream's seeded rounds.
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            x
        }
        fn int(&mut self, max_exclusive: u32) -> u32 {
            (self.next() % u64::from(max_exclusive)) as u32
        }
        fn u16(&mut self) -> u16 {
            self.int(1 << 16) as u16
        }
        fn range_at_most(&mut self, lo: u16, hi: u16) -> u16 {
            lo + self.int(u32::from(hi - lo) + 1) as u16
        }
    }

    /// Mirrors mtp_pick.zig:125.
    #[test]
    fn qwen27_mtp_pick_the_top_1_contract_picks_the_cpus_token_and_chance_ties_and_signed_zeros_included()
     {
        let mut memo = Memo::init().unwrap();
        let cases: [&[u16]; 6] = [
            &[0xc000, 0x3f80, 0x3f80, 0xbf80], // the first of a tie
            &[0x8000, 0x0000, 0x8000],         // -0 and +0 tie, so the first wins
            &[0x0000, 0x8000],
            &[0x0001, 0x0002, 0x0002], // subnormal values order by value
            &[0x8002, 0x8001, 0x8001],
            &[0xbf80],
        ];
        for c in cases {
            expect_same(c, &mut memo);
        }
        let mut rng = Rng(0x2716);
        let mut values = [0u16; 4096];
        for round in 0..64 {
            for v in &mut values {
                // few distinct values in the odd rounds, so ties at the top are common
                let raw = if round % 2 == 1 {
                    rng.range_at_most(0x3f80, 0x3f84)
                } else {
                    rng.u16()
                };
                *v = if raw & 0x7f80 == 0x7f80 {
                    raw & 0xbfff
                } else {
                    raw
                };
            }
            expect_same(&values, &mut memo);
        }
    }

    /// Mirrors mtp_pick.zig:151.
    #[test]
    fn qwen27_mtp_pick_a_nonfinite_row_fails_as_the_cpu_pick_does_and_a_result_that_misreads_its_row_is_refused()
     {
        let mut memo = Memo::init().unwrap();
        for values in [
            &[0x3f80u16, 0x7fc1][..],
            &[0x7f80, 0x3f80],
            &[0xff80, 0x3f80],
        ] {
            assert_eq!(pick(values), Err(Error::NonfiniteLogits));
            let row = bf16_topk::oracle(values, 1).unwrap();
            assert_eq!(
                from_row(&row, values, &mut memo),
                Err(Error::NonfiniteLogits)
            );
        }
        let values = [0x3f80u16, 0x4000];
        let mut row = bf16_topk::oracle(&values, 1).unwrap();
        row.entries[0].token = 0;
        assert_eq!(
            from_row(&row, &values, &mut memo),
            Err(Error::BadTopKResult)
        );
    }

    /// Mirrors mtp_pick.zig:166.
    #[test]
    fn qwen27_mtp_pick_a_memo_reused_across_tops_never_keeps_a_term_from_the_last_top() {
        let mut memo = Memo::init().unwrap();
        expect_same(&[0x3f80, 0x4000], &mut memo);
        expect_same(&[0x3f80, 0x4040], &mut memo);
        expect_same(&[0x3f80, 0x4000], &mut memo);
        memo.stamp = u32::MAX;
        expect_same(&[0x3f80, 0x4080], &mut memo);
        assert_eq!(1, memo.stamp);
    }
}
