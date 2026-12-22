//! Golden bytes of step messages, good and bad, for every user of the header to
//! test against (fixtures/).
//!
//! Port of `zig/src/fabric/step/fixtures.zig` (189 lines).

use crate::step_header::{self, Context, Header, Kind, Mode};
use crate::step_message::{self, Error, Limits, Message};
use crate::step_section::{Has, Op, Patch, RowEntry, Sampling, SnapOp, Snapshot, Stream};

/// What every fixture is judged against: a receiver's limits and the round and
/// group it expects.
pub const LIMITS: Limits = Limits { bytes: 512, streams: 4, rows: 8, context: 64 };
pub const CONTEXT: Context = Context { round: 3, group: 0x0A0B_0C0D };

fn head(kind: Kind) -> Header {
    Header { kind, round: CONTEXT.round, group: CONTEXT.group, ..Header::default() }
}

fn with_family(mut h: Header, f: u32) -> Header {
    h.family = f;
    h
}

fn with_mode(mut h: Header, m: Mode) -> Header {
    h.mode = m;
    h
}

/// A stream entry, its plain fields zeroed.
const fn s(
    id: u32,
    op: Op,
    first: u32,
    rows: u32,
    accepted: u32,
    resume_at: u32,
    generation: u32,
) -> Stream {
    Stream { id, op, first, rows, accepted, resume_at, generation }
}

/// The ring fixtures' round (fabric/stage/fixtures.zig): one stream of each op
/// but cancel, 7 rows, a cut at row 4.
pub const STREAMS: [Stream; 4] = [
    s(3, Op::Open, 0, 4, 0, 0, 0),
    s(7, Op::Continue, 10, 1, 2, 0, 1),
    s(9, Op::Resume, 32, 2, 0, 32, 2),
    s(12, Op::Close, 20, 0, 0, 0, 1),
];
pub const CUTS: [u32; 1] = [4];
const TOKENS: [u32; 9] = [10, 11, 12, 13, 14, 15, 16, 90, 91]; // the round's 7 ids, then a 2-id tail
const SIX_TOKENS: [u32; 6] = [1, 2, 3, 4, 5, 6];
const LATE_CUT: [u32; 1] = [7];
const BEGIN_PAGES: [u32; 3] = [4, 5, 6];
const BEGIN_SAMPLING: [Sampling; 1] = [Sampling {
    stream: 5,
    top_k: 40,
    seed: 42,
    temperature: 0.7,
    top_p: 0.9,
    min_p: 0.05,
    row0: 0,
    rows: 0,
    pos0: 0,
    has: Has(Has::SEED),
}];
const DROPS: [Snapshot; 3] = [
    Snapshot { op: SnapOp::Drop, stream: 0, id: 11, at: 0 },
    Snapshot { op: SnapOp::Drop, stream: 0, id: 12, at: 0 },
    Snapshot { op: SnapOp::Drop, stream: 0, id: 0x1_0000_0003, at: 0 },
];
const COPY_PAGE: [u32; 1] = [9];
const SAMPLE_SAMPLING: [Sampling; 2] = [
    // DeepSeek's 7-word form
    Sampling { stream: 0, top_k: 50, seed: 0, temperature: 0.8, top_p: 0.95, min_p: 0.0, row0: 3, rows: 2, pos0: 0, has: Has(0) },
    // 9 words
    Sampling { stream: 0, top_k: 0, seed: 99, temperature: 1.0, top_p: 0.0, min_p: 0.0, row0: 0, rows: 1, pos0: 12, has: Has(Has::SEED | Has::POS0) },
];
const BIG: [u8; 520] = [0x5A; 520];
static BEGIN_STREAM: [Stream; 1] = [s(5, Op::Open, 0, 0, 0, 0, 0)];
static RESTORE_STREAM: [Stream; 1] = [s(6, Op::Resume, 16, 4, 0, 16, 1)];
static ROWS_OFF_STREAM: [Stream; 1] = [s(5, Op::Open, 0, 2, 0, 0, 0)];
static RESTORE_SNAPSHOT: [Snapshot; 1] = [Snapshot { op: SnapOp::Restore, stream: 6, id: 21, at: 16 }];
static BAD_SAMPLING: [Sampling; 1] = [Sampling { stream: 5, top_k: 40, seed: 42, temperature: 0.7, top_p: 0.0, min_p: 0.0, row0: 0, rows: 0, pos0: 0, has: Has(0) }];
static BAD_PAGES: [Patch<'static>; 1] = [Patch { stream: 5, first: 0, kept: 4, ids: &BEGIN_PAGES }];
static BAD_SNAPSHOT: [Snapshot; 1] = [Snapshot { op: SnapOp::Drop, stream: 5, id: 11, at: 0 }];

/// One edit to a message before it is written.
pub enum Edit {
    /// Stream `i` replaced (the ring's round only).
    Stream(usize, Stream),
    Sampling(&'static [Sampling]),
    Pages(&'static [Patch<'static>]),
}

/// How a fixture's bytes are built.
pub enum Build {
    /// A message the writer takes.
    Good(Message<'static>),
    /// A message with one edit.
    With(Message<'static>, Edit),
    /// A good message's bytes with byte `at` set to `v`.
    Poke(Message<'static>, usize, u8),
}

/// One golden fixture: its name, its bytes and the refusal it should draw.
pub struct Fixture {
    pub name: &'static str,
    pub build: Build,
    /// None: a receiver takes it.
    pub want: Option<Error>,
}

impl Fixture {
    /// The fixture's bytes.
    ///
    /// # Errors
    /// The writer's refusal (a `want`ed one, for the bad fixtures).
    pub fn bytes<'o>(&self, out: &'o mut [u8]) -> Result<&'o [u8], Error> {
        match &self.build {
            Build::Good(m) => step_message::write(m, out),
            Build::Poke(m, at, v) => {
                let len = step_message::write(m, out)?.len();
                out[*at] = *v;
                Ok(&out[..len])
            }
            Build::With(m, edit) => match edit {
                Edit::Sampling(list) => step_message::write(&Message { sampling: list, ..*m }, out),
                Edit::Pages(list) => step_message::write(&Message { pages: list, ..*m }, out),
                Edit::Stream(i, st) => {
                    let mut streams = [Stream::default(); 4];
                    streams[..m.streams.len()].copy_from_slice(m.streams);
                    streams[*i] = *st;
                    let x = Message { streams: &streams, ..*m };
                    step_message::write(&x, out)
                }
            },
        }
    }
}

fn fx(name: &'static str, build: Build, want: Option<Error>) -> Fixture {
    Fixture { name, build, want }
}

/// Every fixture, good and bad.
#[allow(clippy::too_many_lines)]
pub fn all() -> Vec<Fixture> {
    let round = Message { header: head(Kind::Round), streams: &STREAMS, cuts: &CUTS, ..Message::default() };
    let round_tokens = Message {
        header: head(Kind::Round),
        streams: &STREAMS,
        tokens: &TOKENS,
        cuts: &CUTS,
        ..Message::default()
    };
    let keepalive = Message { header: head(Kind::Round), ..Message::default() };
    let begin = Message {
        header: with_family(head(Kind::State), 1),
        streams: &BEGIN_STREAM,
        sampling: &BEGIN_SAMPLING,
        pages: &[Patch { stream: 5, first: 0, kept: 1, ids: &BEGIN_PAGES }],
        ..Message::default()
    };
    let drops = Message { header: head(Kind::State), snapshots: &DROPS, ..Message::default() };
    let restore_chunk = Message {
        header: with_mode(head(Kind::Round), Mode::Prompt),
        streams: &RESTORE_STREAM,
        tokens: &[20, 21, 22, 23, 24],
        snapshots: &RESTORE_SNAPSHOT,
        ..Message::default()
    };
    let compact = Message {
        header: head(Kind::Round),
        rows: &[
            RowEntry { id: 1, rows: 1 },
            RowEntry { id: 2, rows: 1 },
            RowEntry { id: 4, rows: 1 },
        ],
        tokens: &[7, 8, 9],
        ..Message::default()
    };
    let copies = Message {
        header: head(Kind::State),
        copies: &[crate::step_section::Copy { from: 7, to: 9 }],
        pages: &[Patch { stream: 2, first: 3, kept: 0, ids: &COPY_PAGE }],
        ..Message::default()
    };
    let family = Message {
        header: with_family(head(Kind::Family), 7),
        family: b"fivex",
        ..Message::default()
    };
    let stop = Message { header: head(Kind::Stop), ..Message::default() };
    let sample = Message {
        header: with_family(head(Kind::Family), 20),
        sampling: &SAMPLE_SAMPLING,
        ..Message::default()
    };
    vec![
        fx("round.bin", Build::Good(round), None),
        fx("round_tokens.bin", Build::Good(round_tokens), None),
        fx("keepalive.bin", Build::Good(keepalive), None),
        fx("begin.bin", Build::Good(begin), None),
        fx("drops.bin", Build::Good(drops), None),
        fx("restore_chunk.bin", Build::Good(restore_chunk), None),
        fx("compact.bin", Build::Good(compact), None),
        fx("copies.bin", Build::Good(copies), None),
        fx("family.bin", Build::Good(family), None),
        fx("stop.bin", Build::Good(stop), None),
        fx("sample.bin", Build::Good(sample), None),
        fx("bad_magic.bin", Build::Poke(round, 0, 0), Some(Error::NotStepHeader)),
        fx("bad_version.bin", Build::Poke(round, 4, 2), Some(Error::BadVersion)),
        fx("bad_kind.bin", Build::Poke(round, 6, 9), Some(Error::BadKind)),
        fx("bad_mode.bin", Build::Poke(begin, 7, 1), Some(Error::BadMode)),
        fx("bad_keepalive_mode.bin", Build::Poke(keepalive, 7, 1), Some(Error::BadMode)),
        fx("bad_reserved_header.bin", Build::Poke(round, 50, 1), Some(Error::BadReserved)),
        fx(
            "too_large.bin",
            Build::Good(Message { header: head(Kind::Family), family: &BIG, ..Message::default() }),
            Some(Error::TooLarge),
        ),
        fx("bad_length_bytes.bin", Build::Poke(round, 32, 136 + 8), Some(Error::BadLength)),
        fx("bad_section_version.bin", Build::Poke(round, 65, 2), Some(Error::BadSectionVersion)),
        fx("bad_reserved_prefix.bin", Build::Poke(round, 66, 1), Some(Error::BadReserved)),
        fx("unknown_section.bin", Build::Poke(round, 64, 9), Some(Error::UnknownSection)),
        fx("unordered_sections.bin", Build::Poke(round_tokens, 232, 2), Some(Error::UnorderedSections)),
        fx("bad_padding.bin", Build::Poke(round_tokens, 228, 1), Some(Error::BadReserved)),
        fx("bad_sections.bin", Build::Poke(round, 20, 0b1110), Some(Error::BadSections)),
        fx(
            "both_row_maps.bin",
            Build::Good(Message {
                header: head(Kind::Round),
                streams: &STREAMS,
                rows: &[RowEntry { id: 1, rows: 1 }],
                ..Message::default()
            }),
            Some(Error::BothRowMaps),
        ),
        fx("bad_streams.bin", Build::Poke(round, 24, 3), Some(Error::BadStreams)),
        fx("bad_op.bin", Build::Poke(round, 64 + 8 + 4, 9), Some(Error::BadOp)),
        fx(
            "bad_open.bin",
            Build::With(round, Edit::Stream(0, s(3, Op::Open, 1, 4, 0, 0, 0))),
            Some(Error::BadOpen),
        ),
        fx(
            "bad_resume.bin",
            Build::With(round, Edit::Stream(2, s(9, Op::Resume, 32, 2, 0, 33, 2))),
            Some(Error::BadResume),
        ),
        fx(
            "rows_on_close.bin",
            Build::With(round, Edit::Stream(3, s(12, Op::Close, 20, 1, 0, 0, 1))),
            Some(Error::RowsOnClose),
        ),
        fx(
            "past_context.bin",
            Build::With(round, Edit::Stream(2, s(9, Op::Resume, 63, 2, 0, 32, 2))),
            Some(Error::PastContext),
        ),
        fx(
            "too_many_rows.bin",
            Build::With(round, Edit::Stream(0, s(3, Op::Open, 0, 6, 0, 0, 0))),
            Some(Error::TooManyRows),
        ),
        fx("bad_total.bin", Build::Poke(round, 28, 6), Some(Error::BadTotal)),
        fx(
            "rows_off_round.bin",
            Build::Good(Message {
                header: head(Kind::State),
                streams: &ROWS_OFF_STREAM,
                ..Message::default()
            }),
            Some(Error::RowsOffRound),
        ),
        fx(
            "sections_off_round.bin",
            Build::Good(Message { header: head(Kind::Stop), family: b"x", ..Message::default() }),
            Some(Error::SectionsOffRound),
        ),
        fx(
            "bad_tokens.bin",
            Build::Good(Message {
                header: head(Kind::Round),
                streams: &STREAMS,
                tokens: &SIX_TOKENS,
                cuts: &CUTS,
                ..Message::default()
            }),
            Some(Error::BadTokens),
        ),
        fx(
            "bad_cut.bin",
            Build::Good(Message {
                header: head(Kind::Round),
                streams: &STREAMS,
                cuts: &LATE_CUT,
                ..Message::default()
            }),
            Some(Error::BadCut),
        ),
        fx(
            "bad_sampling.bin",
            Build::With(
                begin,
                Edit::Sampling(&BAD_SAMPLING), // a seed with its bit clear
            ),
            Some(Error::BadSampling),
        ),
        fx(
            "bad_pages.bin",
            Build::With(
                begin,
                Edit::Pages(&BAD_PAGES),
            ),
            Some(Error::BadPages),
        ),
        fx("bad_snapshot_op.bin", Build::Poke(drops, 72, 9), Some(Error::BadSnapshotOp)),
        fx(
            "bad_snapshot.bin",
            Build::Good(Message {
                header: head(Kind::State),
                snapshots: &BAD_SNAPSHOT,
                ..Message::default()
            }),
            Some(Error::BadSnapshot),
        ),
        fx(
            "other_round.bin",
            Build::Good(Message {
                header: Header { kind: Kind::Round, round: 4, group: CONTEXT.group, ..Header::default() },
                ..Message::default()
            }),
            Some(Error::OtherRound),
        ),
        fx(
            "other_group.bin",
            Build::Good(Message {
                header: Header { kind: Kind::Round, round: CONTEXT.round, group: 1, ..Header::default() },
                ..Message::default()
            }),
            Some(Error::OtherGroup),
        ),
    ]
}

/// What a receiver makes of a fixture's bytes: Ok when it takes them, else the
/// error it refuses them with.
///
/// # Errors
/// The decode's or the expected-round check's refusal.
pub fn judge(bytes: &[u8]) -> Result<(), Error> {
    let s = step_message::decode(bytes, LIMITS)?;
    step_header::expect(s.header, CONTEXT).map_err(Error::from)
}

#[cfg(test)]
mod tests {
    use super::*;

    const OUT_ENV: &str = "TF_STEP_FIXTURES_OUT";

    fn golden(name: &str) -> Vec<u8> {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("fixtures/step");
        std::fs::read(dir.join(name)).unwrap()
    }

    /// Mirrors `fixtures_test.zig:28`: every message's golden bytes are what
    /// the writer writes today (`TF_STEP_FIXTURES_OUT` rewrites them).
    #[test]
    fn every_messages_golden_bytes_are_what_the_writer_writes_today() {
        if let Ok(dir) = std::env::var(OUT_ENV) {
            for f in all() {
                let mut buf = [0u8; 1024];
                let bytes = f.bytes(&mut buf).unwrap();
                std::fs::write(std::path::Path::new(&dir).join(f.name), bytes).unwrap();
            }
            return;
        }
        for f in all() {
            let mut buf = [0u8; 1024];
            let bytes = f.bytes(&mut buf).unwrap();
            assert_eq!(bytes, golden(f.name), "fixture {} changed", f.name);
        }
    }

    /// Mirrors `fixtures_test.zig:40`: each good fixture is taken and each bad
    /// one refused by its name.
    #[test]
    fn each_good_fixture_is_taken_and_each_bad_one_refused_by_its_name() {
        for f in all() {
            let got = judge(&golden(f.name));
            match f.want {
                Some(want) => assert_eq!(got.err(), Some(want), "fixture {}", f.name),
                None => {
                    if let Err(e) = got {
                        panic!("fixture {}: {e}", f.name);
                    }
                }
            }
        }
    }

    /// Mirrors `fixtures_test.zig:53`: every name is unique.
    #[test]
    fn every_name_is_unique() {
        let all = all();
        for (i, a) in all.iter().enumerate() {
            for b in &all[i + 1..] {
                assert_ne!(a.name, b.name);
            }
        }
    }
}
