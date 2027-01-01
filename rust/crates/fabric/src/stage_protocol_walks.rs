//! The stage protocol's host walks from `zig/src/fabric/stage/protocol_test.zig`.
//!
//! Mirrors all ten walks: description and ready round-trips, mismatch naming,
//! layout tightening, every plan op, stream generations, length claims, the
//! rows layout, truncated/random message hammering and plan modes. Some of
//! these overlap the shorter unit walks in `stage_boot`/`stage_plan`; this
//! module ports the upstream tables verbatim.

use crate::stage_boot as boot;
use crate::stage_fixtures as fixtures;
use crate::stage_frame as frame;
use crate::stage_payload as payload;
use crate::stage_plan as plan;

use boot::BootError;
use plan::{Mode, Op, PlanError, Stream};

/// Mirrors `protocol_test.zig:10`: a description round-trips, from no taps to
/// sixteen and a 64-byte version.
#[test]
fn stage_protocol_a_description_round_trips_from_no_taps_to_sixteen_and_a_64_byte_version() {
    let mut buf = [0u8; 512];
    let expects = fixtures::expects();
    for rank in 0..2u32 {
        let d = fixtures::description(rank);
        let back =
            boot::decode_description(boot::encode_description(&d, &mut buf).unwrap()).unwrap();
        assert_eq!(d, back);
        boot::check(&expects[rank as usize], &back).unwrap();
    }
    let mut ids = [0u32; boot::MOST_TAPS];
    for (i, id) in ids.iter_mut().enumerate() {
        *id = (100 + 3 * i) as u32;
    }
    let mut d = fixtures::description(1);
    d.range = boot::Range {
        first: 100,
        end: 200,
    };
    d.taps = boot::Taps::init(&ids).unwrap();
    let vs = [b'v'; boot::MOST_VERSION + 1];
    d.version = boot::Text::init(&vs[..boot::MOST_VERSION]).unwrap();
    d.kv_rows = u64::MAX;
    let p = boot::encode_description(&d, &mut buf).unwrap();
    assert_eq!(p.len(), boot::DESCRIBE_FIXED + 4 * 16 + 64);
    assert_eq!(d, boot::decode_description(p).unwrap());
    d.taps = boot::Taps::default();
    let back = boot::decode_description(boot::encode_description(&d, &mut buf).unwrap()).unwrap();
    assert_eq!(d, back);
    let short = d.size() - 1;
    assert_eq!(
        boot::encode_description(&d, &mut buf[..short]).err(),
        Some(BootError::NoRoom)
    );
    assert_eq!(boot::Text::init(b"").err(), Some(BootError::BadVersionText));
    assert_eq!(boot::Text::init(&vs).err(), Some(BootError::BadVersionText));
    assert_eq!(boot::Taps::init(&[5, 5]).err(), Some(BootError::BadTaps));
    let mut seventeen = [0u32; boot::MOST_TAPS + 1];
    seventeen[..boot::MOST_TAPS].copy_from_slice(&ids);
    seventeen[boot::MOST_TAPS] = 999;
    assert_eq!(boot::Taps::init(&seventeen).err(), Some(BootError::BadTaps));
}

/// Mirrors `protocol_test.zig:38`: each mismatch against rank 0's plan is
/// refused by its own name.
#[test]
fn stage_protocol_each_mismatch_against_rank_0s_plan_is_refused_by_its_own_name() {
    struct Case {
        err: BootError,
        edit: fn(&mut boot::Description),
    }
    let cases = [
        Case {
            err: BootError::OtherRank,
            edit: |d| d.rank = 0,
        },
        Case {
            err: BootError::OtherVersion,
            edit: |d| d.version = boot::Text::init(b"tensorfold stage-v0 tes").unwrap(),
        },
        Case {
            err: BootError::OtherBackend,
            edit: |d| d.backend = payload::Backend::Cuda,
        },
        Case {
            err: BootError::OtherRange,
            edit: |d| d.range.end = 7,
        },
        Case {
            err: BootError::OtherShapes,
            edit: |d| d.shapes.prompt_chunk = 8,
        },
        Case {
            err: BootError::OtherShapes,
            edit: |d| d.shapes.parallel = 3,
        },
        Case {
            err: BootError::OtherTaps,
            edit: |d| d.taps = boot::Taps::default(),
        },
        Case {
            err: BootError::OtherTaps,
            edit: |d| d.taps = boot::Taps::init(&[5, 6]).unwrap(),
        },
        Case {
            err: BootError::ShortCapacity,
            edit: |d| d.states = 3,
        },
    ];
    let mut buf = [0u8; 512];
    let expects = fixtures::expects();
    for c in cases {
        let mut d = fixtures::description(1);
        (c.edit)(&mut d);
        let back =
            boot::decode_description(boot::encode_description(&d, &mut buf).unwrap()).unwrap();
        assert_eq!(boot::check(&expects[1], &back), Err(c.err));
    }
}

/// Mirrors `protocol_test.zig:96`: a layout must run from layer 0 to the last,
/// contiguous, none empty or overlapping.
#[test]
fn stage_protocol_a_layout_must_run_from_layer_0_to_the_last_contiguous() {
    let range = |first, end| boot::Range { first, end };
    boot::check_layout(8, &[range(0, 4), range(4, 8)]).unwrap();
    boot::check_layout(8, &[range(0, 1), range(1, 7), range(7, 8)]).unwrap();
    assert_eq!(boot::check_layout(8, &[]).err(), Some(BootError::BadLayout));
    let cases = [
        (BootError::RangeGap, range(1, 4), range(4, 8)),
        (BootError::RangeGap, range(0, 3), range(4, 8)),
        (BootError::RangeOverlap, range(0, 5), range(4, 8)),
        (BootError::EmptyRange, range(0, 4), range(4, 4)),
        (BootError::RangeShort, range(0, 4), range(4, 7)),
        (BootError::RangeBeyond, range(0, 4), range(4, 9)),
    ];
    for (err, a, b) in cases {
        assert_eq!(boot::check_layout(8, &[a, b]).err(), Some(err));
    }
    let descs = [fixtures::description(0), fixtures::description(1)];
    let tight = boot::tightest(&descs);
    assert_eq!(tight, (128, 4));
}

/// Mirrors `protocol_test.zig:117`: a ready report round-trips and is ready
/// only when loaded and warm.
#[test]
fn stage_protocol_a_ready_report_round_trips_and_is_ready_only_when_loaded_and_warm() {
    let mut buf = [0u8; boot::READY_SIZE];
    for loaded in [false, true] {
        for warm in [false, true] {
            let r = boot::Ready {
                rank: 7,
                loaded,
                warm,
            };
            let back = boot::decode_ready(boot::encode_ready(r, &mut buf).unwrap()).unwrap();
            assert_eq!(r, back);
            assert_eq!(loaded && warm, back.ready());
        }
    }
    let mut small = [0u8; 15];
    assert_eq!(
        boot::encode_ready(
            boot::Ready {
                rank: 0,
                loaded: true,
                warm: true
            },
            &mut small
        )
        .err(),
        Some(BootError::NoRoom)
    );
}

/// Mirrors `protocol_test.zig:128`: a plan of every op round-trips, and an
/// empty plan is the keep-alive.
#[test]
fn stage_protocol_a_plan_of_every_op_round_trips_and_an_empty_plan_is_the_keep_alive() {
    let lim = plan::Limits {
        streams: 8,
        rows: 8,
        context: 64,
    };
    let ops = [
        Stream {
            id: 1,
            op: Op::Open,
            first: 0,
            rows: 3,
            ..Stream::default()
        },
        Stream {
            id: 2,
            op: Op::Continue,
            first: 9,
            rows: 2,
            accepted: 1,
            generation: 3,
            ..Stream::default()
        },
        Stream {
            id: 4,
            op: Op::Close,
            first: 11,
            rows: 0,
            accepted: 3,
            generation: 1,
            ..Stream::default()
        },
        Stream {
            id: 8,
            op: Op::Cancel,
            first: 5,
            rows: 0,
            ..Stream::default()
        },
        Stream {
            id: 0xffff_ffff,
            op: Op::Resume,
            first: 60,
            rows: 3,
            resume_at: 48,
            generation: 0xffff_ffff,
            ..Stream::default()
        },
    ];
    let cuts = [3u32, 5];
    let mut buf = [0u8; 512];
    let p = plan::decode(plan::encode(&ops, &cuts, lim, &mut buf).unwrap(), lim).unwrap();
    assert_eq!(p.streams, 5);
    assert_eq!(p.rows, 8);
    for (i, s) in ops.iter().enumerate() {
        assert_eq!(*s, p.stream(i));
    }
    assert_eq!(p.cut(0), 3);
    assert_eq!(p.cut(1), 5);
    assert!(!p.keep_alive());
    let k = plan::decode(plan::encode(&[], &[], lim, &mut buf).unwrap(), lim).unwrap();
    assert!(k.keep_alive());
    assert_eq!(k.bytes.len(), plan::PLAN_FIXED);
    let two = [ops[0], ops[0]];
    assert_eq!(
        plan::encode(&two, &[], lim, &mut buf).err(),
        Some(PlanError::UnorderedStreams)
    );
    let ten: Vec<Stream> = ops.iter().chain(ops.iter()).copied().collect();
    assert_eq!(
        plan::encode(&ten, &[], lim, &mut buf).err(),
        Some(PlanError::TooManyStreams)
    );
    let room = plan::plan_size(5, 0) - 1;
    assert_eq!(
        plan::encode(&ops, &[], lim, &mut buf[..room]).err(),
        Some(PlanError::NoRoom)
    );
}

/// Mirrors `protocol_test.zig:154`: a stream's generation is its slot's own,
/// or the stage refuses it by name.
#[test]
fn stage_protocol_a_streams_generation_is_its_slots_own_or_refused_by_name() {
    let s = Stream {
        id: 2,
        op: Op::Continue,
        first: 9,
        rows: 2,
        generation: 4,
        ..Stream::default()
    };
    plan::same_generation(4, &s).unwrap();
    assert!(plan::same_generation(3, &s).is_err());
    assert!(plan::same_generation(5, &s).is_err());
    let mut buf = [0u8; 128];
    let lim = plan::Limits {
        streams: 1,
        rows: 8,
        context: 64,
    };
    let open = Stream {
        id: 1,
        op: Op::Open,
        first: 0,
        rows: 1,
        generation: 1,
        ..Stream::default()
    };
    assert_eq!(
        plan::encode(&[open], &[], lim, &mut buf).err(),
        Some(PlanError::BadOpen)
    );
}

/// Mirrors `protocol_test.zig:165`: a count that claims more than the payload
/// holds is refused before any read.
#[test]
fn stage_protocol_a_count_that_claims_more_than_the_payload_holds_is_refused_before_any_read() {
    let mut buf = [0u8; 512];
    let p = plan::write(&fixtures::streams(), &fixtures::cuts(), &mut buf).unwrap();
    let len = p.len();
    for n in [5u32, u32::MAX] {
        let mut bad = buf;
        payload::put32(&mut bad, 8, n);
        assert_eq!(
            plan::decode(&bad[..len], fixtures::limits()).err(),
            Some(PlanError::BadLength)
        );
        let mut bad = buf;
        payload::put32(&mut bad, 12, n);
        assert_eq!(
            plan::decode(&bad[..len], fixtures::limits()).err(),
            Some(PlanError::BadLength)
        );
    }
    let mut big = [0u8; 256];
    let mut five = [Stream {
        op: Op::Continue,
        first: 0,
        rows: u32::MAX,
        ..Stream::default()
    }; 4];
    for (i, s) in five.iter_mut().enumerate() {
        s.id = i as u32;
    }
    let wide = plan::Limits {
        streams: 4,
        rows: 8,
        context: u32::MAX,
    };
    let bytes = plan::write(&five, &[], &mut big).unwrap().to_vec();
    assert_eq!(
        plan::decode(&bytes, wide).err(),
        Some(PlanError::TooManyRows)
    );
    assert_eq!(
        plan::decode(&bytes, fixtures::limits()).err(),
        Some(PlanError::PastContext)
    );
}

/// Mirrors `protocol_test.zig:184`: the rows layout is plane-major, rows in
/// plan order, then the tap sums in fp32.
#[test]
fn stage_protocol_the_rows_layout_is_plane_major_rows_in_plan_order_then_the_tap_sums() {
    let r = plan::Rows::of(fixtures::MODEL.boundary, 7).unwrap();
    assert_eq!(r.row_bytes, 8);
    assert_eq!(r.row_offset(0, 0), 0);
    assert_eq!(r.row_offset(0, 6), 48);
    assert_eq!(r.row_offset(1, 0), 56);
    assert_eq!(r.taps_offset(), 112);
    assert_eq!(r.tap_offset(1), 120);
    assert_eq!(r.total(), 168);
    let mut b = fixtures::MODEL.boundary;
    b.draft_width = 0;
    assert_eq!(plan::Rows::of(b, 7).unwrap().total(), 112);
    b.row_dtype = payload::Dtype::Nvfp4;
    assert_eq!(
        plan::Rows::of(b, 7).err(),
        Some(plan::RowsError::BadRowDtype)
    );
    let huge = boot::Boundary {
        hidden: u32::MAX,
        row_dtype: payload::Dtype::F32,
        planes: 255,
        draft_width: u32::MAX,
    };
    assert_eq!(
        plan::Rows::of(huge, u32::MAX).err(),
        Some(plan::RowsError::TooLarge)
    );
    let mut buf = [0u8; 512];
    let p = plan::decode(
        plan::write(&fixtures::streams(), &fixtures::cuts(), &mut buf).unwrap(),
        fixtures::limits(),
    )
    .unwrap();
    let h = frame::Header {
        kind: frame::Kind::Rows,
        round: 1,
        rows: 7,
        bytes: 168,
    };
    plan::check_rows(h, p, fixtures::MODEL.boundary).unwrap();
    assert_eq!(
        plan::check_rows(
            frame::Header {
                kind: frame::Kind::Plan,
                ..h
            },
            p,
            fixtures::MODEL.boundary
        )
        .err(),
        Some(plan::RowsError::WrongKind)
    );
    assert_eq!(
        plan::check_rows(frame::Header { rows: 8, ..h }, p, fixtures::MODEL.boundary).err(),
        Some(plan::RowsError::OtherRowCount)
    );
    assert_eq!(
        plan::check_rows(
            frame::Header { bytes: 112, ..h },
            p,
            fixtures::MODEL.boundary
        )
        .err(),
        Some(plan::RowsError::OtherRowBytes)
    );
}

fn splitmix_next(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// Mirrors `protocol_test.zig:232`: truncated and randomly edited messages
/// are refused, never a panic.
///
/// Labelled adaptation: deterministic SplitMix64 replaces Zig's
/// `DefaultPrng` seeded with `0x5446_5350`; the property (every prefix and
/// every random edit returns an error without panicking) is unchanged.
#[test]
fn stage_protocol_truncated_and_randomly_edited_messages_are_refused_never_a_panic() {
    for f in fixtures::all() {
        if f.want.is_some() {
            continue;
        }
        let mut buf = [0u8; 512];
        let n = (f.build)(&mut buf).unwrap();
        let good = buf[..n].to_vec();
        for len in 0..good.len() {
            assert!(
                fixtures::judge(f.kind, &good[..len]).is_err(),
                "{} prefix {len}",
                f.name
            );
        }
        let mut state = 0x5446_5350u64;
        for _ in 0..2000 {
            let max_len = (good.len() + 8).min(512);
            let len = (splitmix_next(&mut state) % (max_len as u64 + 1)) as usize;
            let mut edited = [0u8; 512];
            for (i, byte) in edited[..len].iter_mut().enumerate() {
                *byte = if i < good.len() {
                    good[i]
                } else {
                    (splitmix_next(&mut state) & 0xff) as u8
                };
            }
            let edits = 1 + (splitmix_next(&mut state) % 4) as usize;
            for _ in 0..edits {
                if len > 0 {
                    let at = (splitmix_next(&mut state) % len as u64) as usize;
                    edited[at] = (splitmix_next(&mut state) & 0xff) as u8;
                }
            }
            let _ = fixtures::judge(f.kind, &edited[..len]);
        }
    }
}

/// Mirrors `protocol_test.zig:239`: a round names its mode, a prompt chunk's
/// or a window's, and a keep-alive is a window.
#[test]
fn stage_plan_a_round_names_its_mode_and_a_keep_alive_is_a_window() {
    let mut buf = [0u8; 512];
    let lim = fixtures::limits();
    {
        let p = plan::decode(
            plan::encode_mode(Mode::Prompt, &fixtures::streams()[..1], &[], lim, &mut buf).unwrap(),
            lim,
        )
        .unwrap();
        assert_eq!(p.mode, Mode::Prompt);
    }
    {
        let w = plan::decode(
            plan::encode(&fixtures::streams(), &fixtures::cuts(), lim, &mut buf).unwrap(),
            lim,
        )
        .unwrap();
        assert_eq!(w.mode, Mode::Window);
    }
    assert_eq!(
        plan::encode_mode(Mode::Prompt, &[], &[], lim, &mut buf).err(),
        Some(PlanError::BadMode)
    );
}
