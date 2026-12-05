//! Deterministic BF16 picks and verified-tree result decoding.
//!
//! Port of `zig/src/core/tree_round.zig` (193 lines) — the target round's
//! ABI records, the checks, the CPU oracle, and the result decode whose
//! guards pin the GPU kernel's bytes.

/// Rows per round.
pub const MAX_ROWS: usize = 16;
/// An unused pick's token.
pub const INVALID_TOKEN: u32 = u32::MAX;

/// Why a round's shape, buffer or result refused (upstream tree_round.zig's
/// error set).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    BadRoundShape,
    BadRoundResult,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let text = match self {
            Error::BadRoundShape => "the round's shape is unsupported",
            Error::BadRoundResult => "the round's result bytes are malformed",
        };
        write!(f, "{text}")
    }
}

impl std::error::Error for Error {}

/// One row's pick (upstream tree_round.zig:5  Pick; the C layout).
#[derive(Clone, Copy, Debug, PartialEq, Default)]
#[repr(C)]
pub struct Pick {
    pub token: u32,
    pub nonfinite: u32,
}

impl Pick {
    pub fn new(token: u32) -> Pick {
        Pick { token, nonfinite: 0 }
    }
}

/// The argmax's shape (upstream tree_round.zig:6  Argmax).
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
pub struct Argmax {
    pub rows: u32,
    pub vocab: u32,
    pub stride: u32,
}

/// The match's shape (upstream tree_round.zig:7  Match).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[repr(C)]
pub struct Match {
    pub rows: u32,
    pub vocab: u32,
    pub budget: u32,
    pub eos_count: u32,
}

/// The round's status (upstream tree_round.zig:8  Status).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Status {
    Ok = 0,
    Nonfinite = 1,
    BadTree = 2,
    BadPick = 3,
}

impl Status {
    fn from_int(v: u32) -> Option<Status> {
        match v {
            0 => Some(Status::Ok),
            1 => Some(Status::Nonfinite),
            2 => Some(Status::BadTree),
            3 => Some(Status::BadPick),
            _ => None,
        }
    }
}

/// The round's stop reason (upstream tree_round.zig:9  Stop).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Stop {
    Bonus = 0,
    Length = 1,
    Eos = 2,
    Invalid = 3,
}

impl Stop {
    fn from_int(v: u32) -> Option<Stop> {
        match v {
            0 => Some(Stop::Bonus),
            1 => Some(Stop::Length),
            2 => Some(Stop::Eos),
            3 => Some(Stop::Invalid),
            _ => None,
        }
    }
}

/// The GPU's result record (upstream tree_round.zig:10  Result — the
/// port names it RoundResult, std's Result is in scope; the C
/// layout the kernel writes).
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
pub struct RoundResult {
    pub status: u32,
    pub stop: u32,
    pub nonfinite: u32,
    pub consumed_count: u32,
    pub emitted_count: u32,
    pub matched_count: u32,
    pub bonus_emitted: u32,
    pub pending_valid: u32,
    pub pending_token: u32,
    pub reserved: u32,
    pub path: [u32; MAX_ROWS],
    pub tokens: [u32; MAX_ROWS],
}

impl Default for RoundResult {
    fn default() -> Self {
        RoundResult {
            status: 0,
            stop: 0,
            nonfinite: 0,
            consumed_count: 0,
            emitted_count: 0,
            matched_count: 0,
            bonus_emitted: 0,
            pending_valid: 0,
            pending_token: 0,
            reserved: 0,
            path: [0; MAX_ROWS],
            tokens: [0; MAX_ROWS],
        }
    }
}

/// The decoded round (upstream tree_round.zig:26  Decoded; the slices ride
/// the result's arrays).
#[derive(Debug)]
pub struct Decoded {
    pub status: Status,
    pub stop: Stop,
    pub nonfinite: u32,
    pub path: Vec<u32>,
    pub tokens: Vec<u32>,
    pub matched: u32,
    pub bonus: Option<u32>,
    pub pending: Option<u32>,
}

/// The argmax's shape (upstream tree_round.zig:36  checkArgmax).
pub fn check_argmax(p: Argmax) -> Result<(), Error> {
    if p.rows == 0
        || p.rows as usize > MAX_ROWS
        || p.vocab == 0
        || p.stride < p.vocab
    {
        return Err(Error::BadRoundShape);
    }
    Ok(())
}

/// The match's shape (upstream tree_round.zig:40  checkMatch).
pub fn check_match(p: Match) -> Result<(), Error> {
    if p.rows == 0
        || p.rows as usize > MAX_ROWS
        || p.vocab == 0
        || p.eos_count as usize > MAX_ROWS
    {
        return Err(Error::BadRoundShape);
    }
    Ok(())
}

/// One row's deterministic bf16 pick (upstream tree_round.zig:44
/// rowArgmax): the first maximum wins; nonfinite rows invalidate.
pub fn row_argmax(words: &[u16]) -> Pick {
    let mut pick = Pick::default();
    let mut best = f32::NEG_INFINITY;
    for (id, &bits) in words.iter().enumerate() {
        let value = f32::from_bits((bits as u32) << 16);
        if !value.is_finite() {
            pick.nonfinite |= if value.is_nan() {
                1
            } else if value > 0.0 {
                2
            } else {
                4
            };
        } else if pick.token == INVALID_TOKEN || value > best {
            best = value;
            pick.token = id as u32;
        }
    }
    if pick.nonfinite != 0 {
        pick.token = INVALID_TOKEN;
    }
    pick
}

fn invalid(status: Status, mask: u32) -> RoundResult {
    RoundResult {
        status: status as u32,
        stop: Stop::Invalid as u32,
        nonfinite: mask,
        ..RoundResult::default()
    }
}

/// The tree match's CPU oracle (upstream tree_round.zig:52  oracle): the
/// verified path down the picks, the emitted tokens, the budget/eos cut,
/// and the bonus continuation.
pub fn oracle(
    p: Match,
    tokens: &[u32],
    parents: &[i32],
    picks: &[Pick],
    eos: &[u32],
) -> Result<RoundResult, Error> {
    check_match(p)?;
    if tokens.len() != p.rows as usize
        || parents.len() != p.rows as usize
        || picks.len() != p.rows as usize
        || eos.len() != p.eos_count as usize
    {
        return Err(Error::BadRoundShape);
    }
    for (row, (&token, &parent)) in tokens.iter().zip(parents.iter()).enumerate() {
        if token >= p.vocab
            || (if row == 0 {
                parent != -1
            } else {
                parent < 0 || parent >= row as i32
            })
        {
            return Ok(invalid(Status::BadTree, 0));
        }
    }
    for &token in eos {
        if token >= p.vocab {
            return Ok(invalid(Status::BadTree, 0));
        }
    }
    let mut mask: u32 = 0;
    let mut bad_pick = false;
    for pick in picks {
        mask |= pick.nonfinite & 7;
        bad_pick = bad_pick
            || (pick.nonfinite & !7u32 != 0)
            || (pick.nonfinite == 0 && pick.token >= p.vocab);
    }
    if bad_pick {
        return Ok(invalid(Status::BadPick, mask));
    }
    if mask != 0 {
        return Ok(invalid(Status::Nonfinite, mask));
    }
    let mut path = [0u32; MAX_ROWS];
    let mut count = 1usize;
    while count < p.rows as usize {
        let node = path[count - 1] as usize;
        let mut child: Option<usize> = None;
        for (row, (&token, &parent)) in tokens.iter().zip(parents.iter()).enumerate() {
            if parent == node as i32 && token == picks[node].token {
                child = Some(row);
                break;
            }
        }
        match child {
            Some(c) => path[count] = c as u32,
            None => break,
        }
        count += 1;
    }
    let mut emitted = [0u32; MAX_ROWS];
    for i in 1..count {
        emitted[i - 1] = tokens[path[i] as usize];
    }
    emitted[count - 1] = picks[path[count - 1] as usize].token;
    let mut take = (count).min(p.budget as usize);
    let mut stop = if take == p.budget as usize {
        Stop::Length
    } else {
        Stop::Bonus
    };
    for (i, &token) in emitted[..take].iter().enumerate() {
        if eos.contains(&token) {
            take = i + 1;
            stop = Stop::Eos;
            break;
        }
    }
    let mut result = RoundResult {
        stop: stop as u32,
        consumed_count: take as u32,
        emitted_count: take as u32,
        matched_count: (take).min(count - 1) as u32,
        ..RoundResult::default()
    };
    result.path[..take].copy_from_slice(&path[..take]);
    result.tokens[..take].copy_from_slice(&emitted[..take]);
    result.bonus_emitted = (take > 0 && take == count) as u32;
    result.pending_valid = (stop == Stop::Bonus) as u32;
    if result.pending_valid != 0 {
        result.pending_token = emitted[take - 1];
    }
    Ok(result)
}

/// The result decode whose guards pin the kernel's bytes (upstream
/// tree_round.zig:101  decode).
pub fn decode(result: &RoundResult, p: Match) -> Result<Decoded, Error> {
    check_match(p)?;
    let status = Status::from_int(result.status).ok_or(Error::BadRoundResult)?;
    let stop = Stop::from_int(result.stop).ok_or(Error::BadRoundResult)?;
    let n = result.emitted_count as usize;
    if result.reserved != 0
        || result.nonfinite > 7
        || n > MAX_ROWS
        || n > p.budget as usize
        || result.consumed_count as usize != n
        || result.consumed_count > p.rows
        || result.matched_count > result.emitted_count
        || result.bonus_emitted > 1
        || result.pending_valid > 1
    {
        return Err(Error::BadRoundResult);
    }
    if status != Status::Ok {
        if stop != Stop::Invalid
            || n != 0
            || result.matched_count != 0
            || result.bonus_emitted != 0
            || result.pending_valid != 0
            || result.pending_token != 0
        {
            return Err(Error::BadRoundResult);
        }
        if (status == Status::Nonfinite) != (result.nonfinite != 0) && status != Status::BadPick {
            return Err(Error::BadRoundResult);
        }
    } else {
        if stop == Stop::Invalid
            || result.nonfinite != 0
            || result.bonus_emitted as usize != n - result.matched_count as usize
        {
            return Err(Error::BadRoundResult);
        }
        if stop == Stop::Length && n != p.budget as usize {
            return Err(Error::BadRoundResult);
        }
        if stop == Stop::Eos && n == 0 {
            return Err(Error::BadRoundResult);
        }
        if (stop == Stop::Bonus) != (result.pending_valid == 1) {
            return Err(Error::BadRoundResult);
        }
        if stop == Stop::Bonus && (result.bonus_emitted != 1 || n == 0) {
            return Err(Error::BadRoundResult);
        }
        if result.pending_valid == 1 && result.pending_token != result.tokens[n - 1] {
            return Err(Error::BadRoundResult);
        }
        if result.pending_valid == 0 && result.pending_token != 0 {
            return Err(Error::BadRoundResult);
        }
        if n > 0 && result.path[0] != 0 {
            return Err(Error::BadRoundResult);
        }
        for i in 0..n {
            let (row, token) = (result.path[i], result.tokens[i]);
            if row >= p.rows
                || token >= p.vocab
                || (i > 0 && row <= result.path[i - 1])
            {
                return Err(Error::BadRoundResult);
            }
        }
    }
    if result.path[n..].iter().any(|&row| row != 0) {
        return Err(Error::BadRoundResult);
    }
    if result.tokens[n..].iter().any(|&token| token != 0) {
        return Err(Error::BadRoundResult);
    }
    Ok(Decoded {
        status,
        stop,
        nonfinite: result.nonfinite,
        path: result.path[..n].to_vec(),
        tokens: result.tokens[..n].to_vec(),
        matched: result.matched_count,
        bonus: if result.bonus_emitted == 1 { Some(result.tokens[n - 1]) } else { None },
        pending: if result.pending_valid == 1 { Some(result.pending_token) } else { None },
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Terminal matched row stays unconsumed and malformed result is
    /// rejected (upstream tree_round.zig's first test).
    #[test]
    fn terminal_matched_row_stays_unconsumed() {
        let p = Match { rows: 3, vocab: 10, budget: 2, eos_count: 0 };
        let mut r = oracle(
            p,
            &[1, 2, 3],
            &[-1, 0, 1],
            &[Pick::new(2), Pick::new(3), Pick::new(4)],
            &[],
        )
        .unwrap();
        let d = decode(&r, p).unwrap();
        assert_eq!(&[0, 1], &d.path[..]);
        assert_eq!(&[2, 3], &d.tokens[..]);
        assert!(d.pending.is_none() && d.bonus.is_none());
        r.consumed_count = 3;
        assert_eq!(Err(Error::BadRoundResult), decode(&r, p).map(|_| ()));
    }

    /// Finite ties choose first token and nonfinite kinds invalidate a row
    /// (upstream tree_round.zig's second test).
    #[test]
    fn finite_ties_choose_first_token() {
        assert_eq!(
            Pick::new(0),
            row_argmax(&[0x8000, 0, 0x8000])
        );
        assert_eq!(Pick::new(1), row_argmax(&[0xbf80, 0x3f80, 0x3f80]));
        assert_eq!(
            Pick { token: INVALID_TOKEN, nonfinite: 7 },
            row_argmax(&[0x7fc1, 0x7f80, 0xff80, 0x3f80])
        );
        assert_eq!(
            Err(Error::BadRoundShape),
            check_argmax(Argmax { rows: 17, vocab: 1, stride: 1 })
        );
        assert_eq!(
            Err(Error::BadRoundShape),
            check_argmax(Argmax { rows: 1, vocab: 2, stride: 1 })
        );
        assert_eq!(
            Err(Error::BadRoundShape),
            check_match(Match { rows: 0, vocab: 1, budget: 1, eos_count: 0 })
        );
    }

    /// Bonus EOS and zero budget expose no continuation (upstream
    /// tree_round.zig's third test).
    #[test]
    fn bonus_eos_and_zero_budget_expose_no_continuation() {
        let tokens = [1u32, 2, 3];
        let parents = [-1i32, 0, 1];
        let picks = [Pick::new(2), Pick::new(3), Pick::new(4)];
        let mut p = Match { rows: 3, vocab: 10, budget: 20, eos_count: 0 };
        let r = oracle(p, &tokens, &parents, &picks, &[]).unwrap();
        let d = decode(&r, p).unwrap();
        assert_eq!(&[0, 1, 2], &d.path[..]);
        assert_eq!(&[2, 3, 4], &d.tokens[..]);
        assert_eq!(Some(4), d.pending);
        assert_eq!(Some(4), d.bonus);
        p.eos_count = 1;
        let r = oracle(p, &tokens, &parents, &picks, &[3]).unwrap();
        let terminal = decode(&r, p).unwrap();
        assert_eq!(&[0, 1], &terminal.path[..]);
        assert_eq!(&[2, 3], &terminal.tokens[..]);
        assert!(terminal.pending.is_none() && terminal.bonus.is_none());
        let r = oracle(p, &tokens, &parents, &picks, &[4]).unwrap();
        assert_eq!(Some(4), decode(&r, p).unwrap().bonus);
        assert_eq!(None, decode(&r, p).unwrap().pending);
        p.budget = 0;
        let r = oracle(p, &tokens, &parents, &picks, &[4]).unwrap();
        assert_eq!(0, decode(&r, p).unwrap().path.len());
        assert_eq!(0, decode(&r, p).unwrap().tokens.len());
    }

    /// Decoder rejects malformed flags counts tokens and unused storage
    /// (upstream tree_round.zig's fourth test).
    #[test]
    fn decoder_rejects_malformed_flags() {
        let p = Match { rows: 1, vocab: 10, budget: 20, eos_count: 0 };
        let good = oracle(p, &[1], &[-1], &[Pick::new(2)], &[]).unwrap();
        let mut bad = [good; 12];
        bad[0].status = 99;
        bad[1].stop = 99;
        bad[2].nonfinite = 1;
        bad[3].emitted_count = 17;
        bad[4].matched_count = 2;
        bad[5].bonus_emitted = 0;
        bad[6].pending_valid = 0;
        bad[7].pending_token = 3;
        bad[8].path[0] = 1;
        bad[9].tokens[0] = 10;
        bad[10].path[1] = 1;
        bad[11].tokens[1] = 1;
        for r in &bad {
            assert_eq!(Err(Error::BadRoundResult), decode(r, p).map(|_| ()));
        }
    }
}
