//! A reply's end tokens under its grammar: with ignore_eos only an end
//! token that the grammar takes ends the reply.
//!
//! Port of `zig/src/server/eos_phase.zig` (94 lines).

/// The request's grammar at the next token (upstream eos_phase.zig:5
/// Phase).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Phase {
    /// no grammar
    #[default]
    None,
    /// waiting for the token after `after` (thinking on)
    After(u32),
    /// the grammar is on
    On,
}

impl Phase {
    /// The phase at the token after `t` (upstream eos_phase.zig:11 next).
    pub fn next(self, t: u32) -> Phase {
        match self {
            Phase::After(end) => {
                if t == end {
                    Phase::On
                } else {
                    self
                }
            }
            other => other,
        }
    }

    /// Whether `t`, at this phase, ends the reply: any end token, and with
    /// ignore_eos only one under the grammar (upstream eos_phase.zig:19
    /// ends).
    pub fn ends(self, ignore_eos: bool, eos: &[u32], t: u32) -> bool {
        (!ignore_eos || self == Phase::On) && eos.contains(&t)
    }

    /// Whether the reply keeps a trailing end token as content: the
    /// negation of `ends`' condition (upstream eos_phase.zig:24
    /// keepsTrailing).
    pub fn keeps_trailing(self, ignore_eos: bool) -> bool {
        ignore_eos && self != Phase::On
    }
}

/// A chunk's tokens that stream, and whether one of them ended the reply
/// (it does not stream) (upstream eos_phase.zig:30 Streamed).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Streamed<'a> {
    pub tokens: &'a [u32],
    pub ended: bool,
}

/// A chunk's tokens that stream from `phase`: up to the first that ends the
/// reply, each judged at its own phase (upstream eos_phase.zig:33
/// streamed).
pub fn streamed<'a>(phase: Phase, ignore_eos: bool, eos: &[u32], chunk: &'a [u32]) -> Streamed<'a> {
    let mut p = phase;
    for (i, t) in chunk.iter().enumerate() {
        if p.ends(ignore_eos, eos, *t) {
            return Streamed {
                tokens: &chunk[..i],
                ended: true,
            };
        }
        p = p.next(*t);
    }
    Streamed {
        tokens: chunk,
        ended: false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_chunks_end_token_is_judged_at_its_own_grammar_phase_so_one_before_the_grammar_streams() {
        // upstream eos_phase.zig:42's test
        let eos = [2u32];
        let close: u32 = 9; // the think close: the grammar takes the reply from the next token
        // thinking on, ignore_eos: an end token in the reasoning, the think
        // end, the answer, then the grammar's stop
        let chunk = [5u32, 2, close, 7, 2, 8];
        let got = streamed(Phase::After(close), true, &eos, &chunk);
        assert!(got.ended);
        assert_eq!(got.tokens, &chunk[..4]);
        // the chunk's last phase judging every token would end the stream at
        // the reasoning's end token instead
        let mut last = Phase::After(close);
        for t in chunk {
            last = last.next(t);
        }
        assert!(last == Phase::On && last.ends(true, &eos, chunk[1]));
        let wrong = streamed(last, true, &eos, &chunk);
        assert_eq!(wrong.tokens, &chunk[..1]);
    }

    #[test]
    fn the_content_tokens_keep_a_trailing_end_token_exactly_when_it_does_not_end_the_reply() {
        // upstream eos_phase.zig:58's test
        let eos = [2u32, 3];
        let t: u32 = 2; // an end token
        for p in [Phase::None, Phase::After(9), Phase::On] {
            for ignore_eos in [false, true] {
                assert_eq!(!p.ends(ignore_eos, &eos, t), p.keeps_trailing(ignore_eos));
            }
        }
        assert!(!Phase::On.keeps_trailing(true));
        assert!(Phase::None.keeps_trailing(true));
        assert!(Phase::After(9).keeps_trailing(true));
        for p in [Phase::None, Phase::After(9), Phase::On] {
            assert!(!p.keeps_trailing(false));
        }
    }

    #[test]
    fn without_ignore_eos_any_end_token_ends_the_stream_without_a_grammar_ignore_eos_keeps_them_all() {
        // upstream eos_phase.zig:78's test
        let eos = [2u32, 3];
        let chunk = [5u32, 3, 2];
        for p in [Phase::None, Phase::After(9), Phase::On] {
            let got = streamed(p, false, &eos, &chunk);
            assert!(got.ended);
            assert_eq!(got.tokens, &chunk[..1]);
        }
        for p in [Phase::None, Phase::After(9)] {
            let kept = streamed(p, true, &eos, &chunk);
            assert!(!kept.ended);
            assert_eq!(kept.tokens, &chunk);
        }
        let on = streamed(Phase::On, true, &eos, &chunk);
        assert!(on.ended);
        assert_eq!(on.tokens, &chunk[..1]);
    }
}
