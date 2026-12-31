//! Row windows' Engram warm jobs: the op-56 message codec of
//! `batch_engram.zig`'s host half.
//!
//! Port of `zig/src/families/deepseek_v41/batch_engram.zig` (`max_warm`
//! `:15`, `max_warm_ids` `:16`, `op_engram_warm` `:13`, `warmEngram`'s
//! message builder `:16`, `parseWarm` `:40`). The batch's forward hooks,
//! table reads and gate warm calls stay with the unported GPU batch.

/// Most warm asks in one op-56 message (`batch.zig:364  max_warm`).
pub const MAX_WARM: usize = 16;
/// Most token ids in one ask (`batch.zig:365  max_warm_ids`).
pub const MAX_WARM_IDS: usize = 16;
/// The batch message op for Engram warm asks (`batch.zig:363  op_engram_warm`).
pub const OP_ENGRAM_WARM: i64 = 56;

/// The message's refusal (upstream `error.BadPlan`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadPlan,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("BadPlan")
    }
}

impl std::error::Error for Error {}

/// One decoded warm ask: a slot, the committed position it reads after, and
/// its token ids (`iface.zig:233  pub const Warm`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Warm {
    pub slot: u32,
    pub start: u64,
    pub ids: Vec<u32>,
}

/// One ask the leader encodes (`iface.Warm`'s plain fields).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WarmAsk<'a> {
    pub slot: u32,
    pub start: u64,
    pub ids: &'a [u32],
}

/// Op 56's asks (`batch_engram.zig:40  pub fn parseWarm`): `[op, n,
/// (slot, start, m, ids[m]) * n]`, with `n <= 16`, each `m` in `1..=16`, no
/// trailing words.
///
/// Labelled adaptations: the decoded asks own their id vectors instead of
/// filling caller arrays and slices; a negative/oversized integer refuses
/// `BadPlan` where upstream's `@intCast` would trap. As upstream, the op word
/// itself is not checked here (the batch switch matched `op == 56`).
///
/// # Errors
/// [`Error::BadPlan`] for any malformed frame.
pub fn parse_warm(msg: &[i64]) -> Result<Vec<Warm>, Error> {
    if msg.len() < 2 {
        return Err(Error::BadPlan);
    }
    let n = usize::try_from(msg[1]).map_err(|_| Error::BadPlan)?;
    if n > MAX_WARM {
        return Err(Error::BadPlan);
    }
    let mut at = 2usize;
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        if at + 3 > msg.len() {
            return Err(Error::BadPlan);
        }
        let slot = u32::try_from(msg[at]).map_err(|_| Error::BadPlan)?;
        let start = u64::try_from(msg[at + 1]).map_err(|_| Error::BadPlan)?;
        let m = usize::try_from(msg[at + 2]).map_err(|_| Error::BadPlan)?;
        if m == 0 || m > MAX_WARM_IDS || at + 3 + m > msg.len() {
            return Err(Error::BadPlan);
        }
        let mut ids = Vec::with_capacity(m);
        for &x in &msg[at + 3..at + 3 + m] {
            ids.push(u32::try_from(x).map_err(|_| Error::BadPlan)?);
        }
        out.push(Warm { slot, start, ids });
        at += 3 + m;
    }
    if at != msg.len() {
        return Err(Error::BadPlan);
    }
    Ok(out)
}

/// The leader's op-56 message for `asks` (`batch_engram.zig:16  warmEngram`):
/// asks with no ids or a slot at/past `slots` are skipped, ids are cut to
/// sixteen, at most sixteen asks are sent, and no message is sent when nothing
/// remains.
///
/// Labelled adaptation: the upstream leader sends through `f.link` and the
/// caller still warms locally; this helper only builds the message, returning
/// `None` when upstream would send nothing (or an ask's start exceeds an
/// `i64`, which upstream's cast would trap).
#[must_use]
pub fn warm_message(asks: &[WarmAsk<'_>], slots: usize) -> Option<Vec<i64>> {
    let mut msg = vec![OP_ENGRAM_WARM, 0];
    let mut n = 0usize;
    for a in asks {
        if n == MAX_WARM || a.ids.is_empty() || a.slot as usize >= slots {
            continue;
        }
        let start = i64::try_from(a.start).ok()?;
        let m = a.ids.len().min(MAX_WARM_IDS);
        msg.push(i64::from(a.slot));
        msg.push(start);
        msg.push(i64::try_from(m).ok()?);
        for &id in &a.ids[..m] {
            msg.push(i64::from(id));
        }
        n += 1;
    }
    if n == 0 {
        return None;
    }
    msg[1] = i64::try_from(n).ok()?;
    Some(msg)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Port-added (upstream `batch_engram.zig` has no inline tests): pins the
    /// op-56 wire layout against `warmEngram`'s skip/cut rules and
    /// `parseWarm`'s decode.
    #[test]
    fn port_added_warm_message_skips_empty_and_out_of_range_asks_and_round_trips() {
        let long: Vec<u32> = (0..20u32).collect();
        let asks = [
            WarmAsk {
                slot: 0,
                start: 5,
                ids: &[1, 2, 3],
            },
            WarmAsk {
                slot: 1,
                start: 7,
                ids: &[],
            },
            WarmAsk {
                slot: 4,
                start: 9,
                ids: &[8],
            },
            WarmAsk {
                slot: 2,
                start: 11,
                ids: &long,
            },
        ];
        let msg = warm_message(&asks, 4).expect("message");
        assert_eq!(msg[0], OP_ENGRAM_WARM);
        assert_eq!(msg[1], 2);
        assert_eq!(&msg[2..9], &[0, 5, 3, 1, 2, 3, 2]);
        assert_eq!(&msg[9..12], &[11, 16, 0]);
        assert_eq!(msg.len(), 2 + (3 + 3) + (3 + 16));
        let parsed = parse_warm(&msg).expect("parse");
        assert_eq!(
            parsed,
            vec![
                Warm {
                    slot: 0,
                    start: 5,
                    ids: vec![1, 2, 3],
                },
                Warm {
                    slot: 2,
                    start: 11,
                    ids: long[..16].to_vec(),
                },
            ]
        );

        assert_eq!(warm_message(&[], 4), None);
        assert_eq!(
            warm_message(
                &[WarmAsk {
                    slot: 3,
                    start: 0,
                    ids: &[],
                }],
                4
            ),
            None
        );
        assert_eq!(
            warm_message(
                &[WarmAsk {
                    slot: 4,
                    start: 0,
                    ids: &[1],
                }],
                4
            ),
            None
        );
        assert_eq!(
            warm_message(
                &[WarmAsk {
                    slot: 0,
                    start: u64::MAX,
                    ids: &[1],
                }],
                4
            ),
            None
        );
        let single: Vec<Vec<u32>> = (0..20u8).map(|i| vec![u32::from(i)]).collect();
        let many: Vec<WarmAsk<'_>> = (0..20u8)
            .map(|i| WarmAsk {
                slot: 0,
                start: u64::from(i),
                ids: &single[usize::from(i)],
            })
            .collect();
        let capped = warm_message(&many, 1).expect("capped");
        assert_eq!(capped[1], 16);
        assert_eq!(parse_warm(&capped).expect("parse capped").len(), 16);
    }

    /// Port-added: the malformed op-56 frames `parseWarm` refuses.
    #[test]
    fn port_added_parse_warm_refuses_malformed_frames() {
        assert_eq!(parse_warm(&[]), Err(Error::BadPlan));
        assert_eq!(parse_warm(&[OP_ENGRAM_WARM]), Err(Error::BadPlan));
        assert_eq!(parse_warm(&[OP_ENGRAM_WARM, 17]), Err(Error::BadPlan));
        assert_eq!(parse_warm(&[OP_ENGRAM_WARM, -1]), Err(Error::BadPlan));
        assert_eq!(parse_warm(&[OP_ENGRAM_WARM, 1, 0, 1]), Err(Error::BadPlan));
        assert_eq!(
            parse_warm(&[OP_ENGRAM_WARM, 1, 0, 1, 0]),
            Err(Error::BadPlan)
        );
        assert_eq!(
            parse_warm(&[OP_ENGRAM_WARM, 1, 0, 1, 17, 0]),
            Err(Error::BadPlan)
        );
        assert_eq!(
            parse_warm(&[OP_ENGRAM_WARM, 1, 0, 1, 1, 7, 8]),
            Err(Error::BadPlan)
        );
        assert_eq!(
            parse_warm(&[OP_ENGRAM_WARM, 1, -1, 1, 1, 7]),
            Err(Error::BadPlan)
        );
        assert_eq!(
            parse_warm(&[OP_ENGRAM_WARM, 1, 0, -1, 1, 7]),
            Err(Error::BadPlan)
        );
        assert_eq!(
            parse_warm(&[OP_ENGRAM_WARM, 1, 0, 1, 1, -1]),
            Err(Error::BadPlan)
        );
        assert_eq!(
            parse_warm(&[OP_ENGRAM_WARM, 1, 0, 1, 1, 0x1_0000_0000]),
            Err(Error::BadPlan)
        );
        // as upstream's parseWarm, the op word is the switch's business
        assert_eq!(parse_warm(&[0, 0]), Ok(vec![]));
        assert_eq!(
            parse_warm(&[OP_ENGRAM_WARM, 1, 2, 3, 1, 9]).expect("one ask"),
            vec![Warm {
                slot: 2,
                start: 3,
                ids: vec![9],
            }]
        );
    }
}
