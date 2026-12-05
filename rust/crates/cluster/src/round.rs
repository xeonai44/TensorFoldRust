//! What the leader broadcasts each round: last round's rollbacks and
//! releases, then every row (decode windows and prompt rows).
//!
//! Port of `zig/src/cluster/round.zig` (107 lines). The wire layout is
//! byte-exact: kind byte, number, three counts, keeps at 8 bytes,
//! releases at 4, rows at 13 (the sample's byte last).

/// One row: feed `token` into slot `slot`'s cache at `index`; `sample`
/// rows come back as logits for the leader to draw (upstream round.zig:5
/// Row).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Row {
    pub slot: u32,
    pub token: u32,
    pub index: u32,
    pub sample: bool,
}

/// Trim slot `slot`'s caches to `len` tokens (the kept rows of its last
/// window) (upstream round.zig:13 Keep).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Keep {
    pub slot: u32,
    pub len: u32,
}

/// The command kinds (upstream round.zig:15 Kind).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Round = 1,
    Release = 2,
    Stop = 3,
}

impl Default for Kind {
    /// Upstream's first variant (round).
    fn default() -> Kind {
        Kind::Round
    }
}

impl Kind {
    fn from_u8(b: u8) -> Option<Kind> {
        match b {
            1 => Some(Kind::Round),
            2 => Some(Kind::Release),
            3 => Some(Kind::Stop),
            _ => None,
        }
    }
}

/// The leader's command (upstream round.zig:17 Command — the port's
/// owned Vecs where upstream slices an arena).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Command {
    pub kind: Kind,
    pub number: u64,
    pub keeps: Vec<Keep>,
    pub releases: Vec<u32>,
    pub rows: Vec<Row>,
}

impl Command {
    pub fn sampled(&self) -> usize {
        self.rows.iter().filter(|r| r.sample).count()
    }
}

/// The codec's failures (upstream round.zig:31 Error — the allocation
/// failures ride the port's allocator's abort).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RoundError {
    Short,
    Corrupt,
}

/// The wire's bytes (upstream round.zig:33 encode).
pub fn encode(c: &Command) -> Vec<u8> {
    let n = 1 + 8 + 12 + c.keeps.len() * 8 + c.releases.len() * 4 + c.rows.len() * 13;
    let mut out = vec![0u8; n];
    out[0] = c.kind as u8;
    out[1..9].copy_from_slice(&c.number.to_le_bytes());
    out[9..13].copy_from_slice(&(c.keeps.len() as u32).to_le_bytes());
    out[13..17].copy_from_slice(&(c.releases.len() as u32).to_le_bytes());
    out[17..21].copy_from_slice(&(c.rows.len() as u32).to_le_bytes());
    let mut at = 21usize;
    for k in &c.keeps {
        out[at..at + 4].copy_from_slice(&k.slot.to_le_bytes());
        out[at + 4..at + 8].copy_from_slice(&k.len.to_le_bytes());
        at += 8;
    }
    for r in &c.releases {
        out[at..at + 4].copy_from_slice(&r.to_le_bytes());
        at += 4;
    }
    for r in &c.rows {
        out[at..at + 4].copy_from_slice(&r.slot.to_le_bytes());
        out[at + 4..at + 8].copy_from_slice(&r.token.to_le_bytes());
        out[at + 8..at + 12].copy_from_slice(&r.index.to_le_bytes());
        out[at + 12] = r.sample as u8;
        at += 13;
    }
    out
}

/// Decode (upstream round.zig:62 decode — the exact length's gate, the
/// unknown kind's refusal).
pub fn decode(b: &[u8]) -> Result<Command, RoundError> {
    if b.len() < 21 {
        return Err(RoundError::Short);
    }
    let Some(kind) = Kind::from_u8(b[0]) else {
        return Err(RoundError::Corrupt);
    };
    let number = u64::from_le_bytes(b[1..9].try_into().expect("8 bytes"));
    let nk = u32::from_le_bytes(b[9..13].try_into().expect("4 bytes")) as usize;
    let nr = u32::from_le_bytes(b[13..17].try_into().expect("4 bytes")) as usize;
    let nw = u32::from_le_bytes(b[17..21].try_into().expect("4 bytes")) as usize;
    if b.len() != 21 + nk * 8 + nr * 4 + nw * 13 {
        return Err(RoundError::Corrupt);
    }
    let mut at = 21usize;
    let mut keeps = Vec::with_capacity(nk);
    for _ in 0..nk {
        keeps.push(Keep {
            slot: u32::from_le_bytes(b[at..at + 4].try_into().expect("4 bytes")),
            len: u32::from_le_bytes(b[at + 4..at + 8].try_into().expect("4 bytes")),
        });
        at += 8;
    }
    let mut releases = Vec::with_capacity(nr);
    for _ in 0..nr {
        releases.push(u32::from_le_bytes(b[at..at + 4].try_into().expect("4 bytes")));
        at += 4;
    }
    let mut rows = Vec::with_capacity(nw);
    for _ in 0..nw {
        rows.push(Row {
            slot: u32::from_le_bytes(b[at..at + 4].try_into().expect("4 bytes")),
            token: u32::from_le_bytes(b[at + 4..at + 8].try_into().expect("4 bytes")),
            index: u32::from_le_bytes(b[at + 8..at + 12].try_into().expect("4 bytes")),
            sample: b[at + 12] != 0,
        });
        at += 13;
    }
    Ok(Command {
        kind,
        number,
        keeps,
        releases,
        rows,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn commands_round_trip_and_refuse_bad_lengths() {
        // upstream round.zig:91's test
        let c = Command {
            kind: Kind::Round,
            number: 9,
            keeps: vec![Keep { slot: 1, len: 40 }],
            releases: vec![3],
            rows: vec![
                Row {
                    slot: 1,
                    token: 5,
                    index: 40,
                    sample: true,
                },
                Row {
                    slot: 2,
                    token: 7,
                    index: 0,
                    sample: false,
                },
            ],
        };
        let b = encode(&c);
        let d = decode(&b).unwrap();
        assert_eq!(c.number, d.number);
        assert_eq!(c.keeps, d.keeps);
        assert_eq!(c.releases, d.releases);
        assert_eq!(c.rows, d.rows);
        assert_eq!(d.sampled(), 1);
        assert_eq!(decode(&b[..b.len() - 1]), Err(RoundError::Corrupt));
        let mut bad = b.clone();
        bad[0] = 9;
        assert_eq!(decode(&bad), Err(RoundError::Corrupt));
    }
}
