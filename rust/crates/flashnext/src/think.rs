//! A thinking budget on Flash Next's GPU-side rounds: once it is spent, the
//! think close lands as a forced span.
//!
//! Port of `zig/src/families/flashnext/think.zig:1-147` (host planning and
//! span words). The Metal dispatches `force` and `span` (`think.zig:63`,
//! `think.zig:75`) are not launched here; the kernels themselves are carried
//! in `verdict.rs`.

/// A request's budget: reply tokens inside the think block, the last of them
/// the close's first (0: no budget).
///
/// Upstream: `think.zig:7  pub const Think`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Think {
    pub budget: u32,
    pub close: Vec<u32>,
    pub end: Option<u32>,
}

/// The close's tokens at most (upstream `think.zig:10  MAX_CLOSE`).
pub const MAX_CLOSE: usize = 16;
/// Where the span's words start in the rounds' arena, past the history's
/// (verdict.rs reads them there; upstream `think.zig:12  AR_SPAN`).
pub const AR_SPAN: usize = 808;

/// The budget's refusals (upstream's inferred error set).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ThinkError {
    ThinkCloseTooLong,
    TpProtocol,
}

impl std::fmt::Display for ThinkError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            ThinkError::ThinkCloseTooLong => "ThinkCloseTooLong",
            ThinkError::TpProtocol => "TpProtocol",
        })
    }
}

impl std::error::Error for ThinkError {}

/// The budget as the host reads a reply: whether the close may still land, and
/// at which reply token it starts (upstream `think.zig:15  Watch`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Watch {
    pub close: Vec<u32>,
    pub end: Option<u32>,
    /// The reply token the close's first replaces (budget - 1).
    pub cut: u64,
    /// Reply tokens read so far.
    pub seen: u64,
    /// While set, every round runs fz_force and fz_span (they catch up on what
    /// landed).
    pub armed: bool,
}

impl Watch {
    /// Upstream: `think.zig:22  pub fn init`.
    ///
    /// # Errors
    /// [`ThinkError::ThinkCloseTooLong`] past [`MAX_CLOSE`].
    pub fn init(t: &Think) -> Result<Watch, ThinkError> {
        if t.close.len() > MAX_CLOSE {
            return Err(ThinkError::ThinkCloseTooLong);
        }
        Ok(Watch {
            close: t.close.clone(),
            end: t.end,
            cut: u64::from(t.budget.saturating_sub(1)),
            armed: t.budget > 0 && !t.close.is_empty(),
            seen: 0,
        })
    }

    /// The reply's first token: the close's first in place of the target's
    /// when the budget is one token (upstream `think.zig:29  first`).
    pub fn first(&mut self, pick: u32) -> u32 {
        let t = if self.armed && self.cut == 0 {
            self.close[0]
        } else {
            pick
        };
        self.read(&[t]);
        t
    }

    /// A round's landed tokens, in order; true when one of them is the close's
    /// (no draft rule learns from that round; upstream `think.zig:36  read`).
    pub fn read(&mut self, toks: &[u32]) -> bool {
        let mut hit = false;
        for &t in toks {
            let i = self.seen;
            self.seen += 1;
            if !self.armed {
                continue;
            }
            if i >= self.cut {
                hit = true;
                self.armed = i + 1 < self.cut + self.close.len() as u64;
            } else if self.end == Some(t) {
                self.armed = false;
            }
        }
        hit
    }

    /// The span's words (verdict.rs) for the rounds after the first token at
    /// `at0`; zero once the close is done (upstream `think.zig:50  arm`).
    pub fn arm(&self, ar: &mut [i32], at0: usize) {
        let f = &mut ar[AR_SPAN..AR_SPAN + 4 + MAX_CLOSE];
        f.fill(0);
        if !self.armed {
            return;
        }
        f[0] = (at0 + self.cut as usize) as i32;
        f[1] = self.end.map_or(-1, |e| e as i32);
        f[2] = self.close.len() as i32;
        f[3] = at0 as i32;
        for (i, &t) in self.close.iter().enumerate() {
            f[4 + i] = t as i32;
        }
    }
}

/// The budget's words in rank 0's request to rank 1 (follow.zig): budget,
/// think end + 1 (0: none), close length, close (upstream `think.zig:86  words`).
#[must_use]
pub fn words(t: &Think) -> usize {
    3 + t.close.len()
}

/// Upstream: `think.zig:90  pub fn put`.
pub fn put(t: &Think, out: &mut [u32]) {
    out[0] = t.budget;
    out[1] = t.end.map_or(0, |e| e + 1);
    out[2] = t.close.len() as u32;
    out[3..3 + t.close.len()].copy_from_slice(&t.close);
}

/// The budget in a request's words (its close a view of them; upstream
/// `think.zig:98  pub fn take`).
///
/// # Errors
/// [`ThinkError::TpProtocol`] for a short or malformed word list.
pub fn take(input: &[u32]) -> Result<Think, ThinkError> {
    if input.len() < 3
        || input[2] as usize > MAX_CLOSE
        || input.len() < 3 + input[2] as usize
    {
        return Err(ThinkError::TpProtocol);
    }
    let n = input[2] as usize;
    Ok(Think {
        budget: input[0],
        end: if input[1] == 0 {
            None
        } else {
            Some(input[1] - 1)
        },
        close: input[3..3 + n].to_vec(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn think(budget: u32, close: &[u32], end: Option<u32>) -> Think {
        Think {
            budget,
            close: close.to_vec(),
            end,
        }
    }

    /// Mirrors think.zig:103.
    #[test]
    fn the_close_starts_at_the_budgets_last_token_and_lands_whole_a_round_that_holds_it_is_marked() {
        let mut w = Watch::init(&think(4, &[7, 8, 9], Some(8))).unwrap();
        assert_eq!(100, w.first(100));
        assert!(!w.read(&[101, 102]));
        let mut ar = [0i32; 1024];
        w.arm(&mut ar, 50);
        assert_eq!(&[53, 8, 3, 50, 7, 8, 9, 0], &ar[AR_SPAN..][..8]);
        assert!(w.read(&[7, 8]) && w.armed);
        assert!(w.read(&[9, 5, 6]) && !w.armed);
        assert!(!w.read(&[8]));
        w.arm(&mut ar, 50);
        assert_eq!(0, ar[AR_SPAN]);
    }

    /// Mirrors think.zig:117.
    #[test]
    fn a_think_end_before_the_budget_cancels_the_close_a_one_token_budget_closes_from_the_first_token() {
        let mut w = Watch::init(&think(10, &[7, 8, 9], Some(8))).unwrap();
        let _ = w.first(5);
        assert!(!w.read(&[6, 8, 4]) && !w.armed);
        let mut one = Watch::init(&think(1, &[7, 8, 9], Some(8))).unwrap();
        assert_eq!(7, one.first(8));
        assert!(one.armed && one.read(&[8, 9]) && !one.armed);
        let mut lone = Watch::init(&think(1, &[7], None)).unwrap();
        assert_eq!(7, lone.first(3));
        assert!(!lone.armed);
        let none = Watch::init(&Think::default()).unwrap();
        assert!(!none.armed);
        let long = vec![1u32; MAX_CLOSE + 1];
        assert_eq!(
            Err(ThinkError::ThinkCloseTooLong),
            Watch::init(&think(3, &long, None))
        );
    }

    /// Mirrors think.zig:133.
    #[test]
    fn rank_1_reads_the_budget_rank_0_wrote() {
        let t = think(256, &[198, 248069, 271], Some(248069));
        let mut buf = [0u32; 8];
        put(&t, &mut buf[..words(&t)]);
        let back = take(&buf[..words(&t)]).unwrap();
        assert_eq!(t.budget, back.budget);
        assert_eq!(t.end, back.end);
        assert_eq!(t.close, back.close);
        put(&Think::default(), &mut buf[..3]);
        let none = take(&buf[..3]).unwrap();
        assert!(none.budget == 0 && none.end.is_none() && none.close.is_empty());
        assert_eq!(Err(ThinkError::TpProtocol), take(&buf[..2]));
        buf[2] = (MAX_CLOSE + 1) as u32;
        assert_eq!(Err(ThinkError::TpProtocol), take(&buf));
    }
}
