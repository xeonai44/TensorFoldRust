//! A Llama drafter request's own copies: where the text repeats, the lane
//! host's `SuffixLookup` answers first and the round is judged as a copy.
//!
//! Host half of `zig/src/families/llama/drafter.zig` (`Request.copies`,
//! `Request.propose` :388-:401, `Request.round` :536-:543) over the ported
//! `tensorfold_lanes::proposer::SuffixLookup`. The device drafting path
//! (Metal cache, chained steps, `out` fill after a copy miss) stays a
//! documented gap and is not part of this module.

use tensorfold_lanes::proposer::{Params, Proposer, SuffixLookup};

use crate::drafter::{Asked, Drafter, Request};

/// One request's host proposer state: the pure [`Request`] fields beside its
/// copy lookup and answer buffer (upstream `Request.copies`, `out`).
pub struct CopyRequest {
    /// The request accounting shared with [`crate::drafter::Request`].
    pub request: Request,
    /// The last proposal's tokens, borrowed until the next proposal.
    pub out: Vec<u32>,
    copies: SuffixLookup,
}

impl CopyRequest {
    /// A request whose copies come from the stream's own context with
    /// `min_match` (upstream `lanes.SuffixLookup.init(.{ .min_match = … })`,
    /// other parameters the lane default).
    ///
    /// # Errors
    /// The lane lookup's parameter refusals.
    pub fn new(min_match: i64) -> Result<Self, tensorfold_lanes::Error> {
        Ok(CopyRequest {
            request: Request::default(),
            out: Vec::new(),
            copies: SuffixLookup::new(Params {
                min_match,
                ..Params::default()
            })?,
        })
    }

    /// The request's continuation up to `max_draft` tokens, cut after an eos
    /// in the device path; an own-context copy answers first when the lookup
    /// proposes at least two tokens with a match of `copy_enter_match` or
    /// more (drafter.zig:376-:401).
    ///
    /// Labelled gap: when no copy answers and `want` would draft on the
    /// device, the host module returns the untouched empty answer without
    /// updating the probe/stand-aside state; the plain-round case (`want`
    /// zero) still counts one stood-aside round as upstream does.
    ///
    /// # Errors
    /// The lane lookup's `propose_after` refusal (context too long).
    pub fn propose(
        &mut self,
        d: &mut Drafter,
        context: &[u32],
        max_draft: i64,
    ) -> Result<&[u32], tensorfold_lanes::Error> {
        if let Some(a) = self.request.asked {
            if a.len == context.len() && a.max_draft == max_draft {
                return Ok(&self.out);
            }
        }
        self.out.clear();
        self.request.asked = Some(Asked {
            len: context.len(),
            max_draft,
        });
        self.request.returned = None;
        self.request.copied = false;
        if max_draft <= 0 || self.request.unfit || context.is_empty() {
            return Ok(&self.out);
        }
        // Where the text repeats itself, its own copies cost no drafter
        // steps: the lane core's gate, as for its own proposer.
        let drafted = self.copies.propose_after(context, &[], max_draft)?.to_vec();
        let last_match = self.copies.last_match();
        let len = drafted.len();
        if len >= 2 && last_match >= d.options.copy_enter_match {
            self.out = drafted;
            self.request.copied = true;
            return Ok(&self.out);
        }
        // No copy: the host's plain-round decision (drafter.zig:395-:400).
        let probe = self.request.aside + 1 >= self.request.gap;
        let n = self.request.want(d, max_draft, probe);
        if n == 0 {
            self.request.aside += 1;
        }
        Ok(&self.out)
    }

    /// Whether the last proposal was the copies' (upstream `Request.copied`).
    #[must_use]
    pub fn copied(&self) -> bool {
        self.request.copied
    }

    /// The round's outcome: `rows` the window's rows, `kept` its drafts
    /// landed (drafter.zig:536 `round`). A copied round observes the lane
    /// lookup with `offered = rows -| 1` and `accepted = kept`, touching no
    /// drafter history; any other round runs [`Request::round`].
    pub fn round(&mut self, d: &mut Drafter, rows: u32, kept: u32, now: impl FnOnce() -> f64) {
        if !self.request.copied {
            self.request.round(d, rows, kept, now);
            return;
        }
        self.request.rounds += 1;
        let asked = self.request.asked.take();
        if asked.is_none() {
            return;
        }
        self.copies
            .observe(i64::from(rows.saturating_sub(1)), i64::from(kept));
    }

    /// The lookup's accepted-token total, read from the lane proposer's
    /// public state fields (`tensorfold_lanes::events::Value::Int`), the
    /// quantity upstream's walk checks as `copies.accepted_tokens`.
    #[must_use]
    pub fn copies_accepted_tokens(&self) -> i64 {
        self.copies
            .state_fields()
            .and_then(|fields| {
                fields.into_iter().find_map(|(k, v)| match (k.as_str(), v) {
                    ("accepted_tokens", tensorfold_lanes::events::Value::Int(n)) => Some(n),
                    _ => None,
                })
            })
            .unwrap_or(0)
    }

    /// The lookup's last match length (upstream `copies.last_match`).
    #[must_use]
    pub fn copies_last_match(&self) -> i64 {
        self.copies.last_match()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::drafter::{Options, PRIOR_KEPT};

    /// Mirrors `drafter_test.zig:38  test "llama drafter: a request's own
    /// copies answer first where the text repeats, judged as copies, not as
    /// drafts"`.
    #[test]
    fn llama_drafter_a_requests_own_copies_answer_first_where_the_text_repeats() {
        let mut d = Drafter {
            options: Options {
                copy_enter_match: 4,
                ..Options::default()
            },
            ..Drafter::default()
        };
        let mut r = CopyRequest::new(4).expect("min_match 4 is admitted");
        let context = [7u32, 1, 2, 3, 4, 5, 6, 8, 9, 1, 2, 3, 4];
        let drafts = r
            .propose(&mut d, &context, 4)
            .expect("the copy lookup succeeds")
            .to_vec();
        assert!(r.copied());
        assert_eq!(vec![5, 6, 8, 9], drafts);
        r.round(&mut d, 5, 4, || 0.0);
        // judged as copies: the lookup accepts four tokens, the drafter's
        // own offer/landed history and prior stay untouched.
        assert_eq!(4, r.copies_accepted_tokens());
        assert_eq!(0, r.request.offered);
        assert_eq!(0, r.request.landed);
        assert!((r.request.kept - PRIOR_KEPT).abs() < 1e-9);
        assert_eq!(0.0, d.kept);
        assert_eq!(0.0, d.tried);
        assert_eq!(1, r.request.rounds);
        assert_eq!(None, r.request.asked);
        // the lookup keeps its last match (four tokens from 1,2,3,4)
        assert_eq!(4, r.copies_last_match());
    }

    /// Port-added: a copy below `copy_enter_match` does not answer, and a
    /// stream whose drafts cost more (`want` zero) takes a plain round with
    /// no copy observation; zero/empty asks return immediately; a copied
    /// round without an ask increments rounds but observes nothing.
    #[test]
    fn port_added_copy_gate_plain_rounds_and_empty_asks() {
        let mut d = Drafter {
            options: Options {
                copy_enter_match: 8,
                ..Options::default()
            },
            step_ms: Some(30.0),
            kept: 0.0,
            tried: 5.0,
            ..Drafter::default()
        };
        // measured history: four rows land in 1000 ms, so a 30 ms drafter
        // step pays no depth (`want` is zero).
        d.rounds.add(4.0, 1000.0);
        // a four-token match is under copy_enter_match 8
        let context = [7u32, 1, 2, 3, 4, 5, 6, 8, 9, 1, 2, 3, 4];
        let mut r = CopyRequest::new(4).expect("min_match 4 is admitted");
        // the request's own acceptance prior: no drafts landed yet
        r.request.kept = 0.0;
        r.request.tried = 5.0;
        let drafts = r.propose(&mut d, &context, 4).expect("lookup succeeds");
        assert!(drafts.is_empty());
        assert!(!r.copied());
        assert_eq!(1, r.request.aside, "a plain round stands aside once");
        assert_eq!(0, r.copies_accepted_tokens());
        // this round is not a copy: Request::round judges the ask normally
        r.round(&mut d, 1, 0, || 0.0);
        assert_eq!(0, r.request.offered);
        assert_eq!(1, r.request.rounds);

        // max_draft 0 and an empty context: asked recorded, no lookup call
        let mut r = CopyRequest::new(4).expect("min_match 4 is admitted");
        assert!(
            r.propose(&mut d, &context, 0)
                .expect("no lookup")
                .is_empty()
        );
        assert!(!r.copied());
        assert_eq!(
            Some(Asked {
                len: context.len(),
                max_draft: 0
            }),
            r.request.asked
        );
        assert!(r.propose(&mut d, &[], 4).expect("no lookup").is_empty());
        assert_eq!(
            Some(Asked {
                len: 0,
                max_draft: 4
            }),
            r.request.asked
        );

        // a copied request's round with no ask: rounds counted, nothing
        // observed (upstream's `defer asked = null` after the null check)
        let mut r = CopyRequest::new(4).expect("min_match 4 is admitted");
        let _ = r.propose(&mut d, &context, 4).expect("lookup succeeds");
        assert!(r.request.asked.is_some());
        r.request.asked = None;
        r.round(&mut d, 5, 4, || 0.0);
        assert_eq!(0, r.copies_accepted_tokens());
        assert_eq!(1, r.request.rounds);
    }
}
