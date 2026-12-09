//! Golden bytes of every stage protocol message, good and bad, for a CUDA or
//! Metal stage to test against.
//!
//! Port of `zig/src/fabric/stage/fixtures.zig` (311 lines). The Zig
//! `anyerror` expectations are the errors' names here, and the comptime
//! closure builders are boxed closures.

use crate::stage_boot as boot;
use crate::stage_net as net;
use crate::stage_frame as frame;
use crate::stage_plan as plan;

/// The fixtures' toy model: 8 layers in two stages, 2 planes of 4 bf16
/// values a row, a drafter of width 2.
pub const MODEL: boot::Model<'static> = boot::Model {
    version: b"tensorfold stage-v0 test",
    kv_dtype: crate::stage_payload::Dtype::Bf16,
    layers: 8,
    boundary: boot::Boundary {
        hidden: 4,
        row_dtype: crate::stage_payload::Dtype::Bf16,
        planes: 2,
        draft_width: 2,
    },
    shapes: boot::Shapes {
        prompt_chunk: 4,
        max_rows: 8,
        parallel: 4,
        context: 64,
    },
    taps: &[1, 5],
};

/// Rank 0's plan: rank 0 on CUDA with layers 0..4, rank 1 on Metal with
/// layers 4..8.
pub fn expects() -> [boot::Expect<'static>; 2] {
    [
        boot::Expect {
            model: &MODEL,
            rank: 0,
            world: 2,
            backend: crate::stage_payload::Backend::Cuda,
            range: boot::Range { first: 0, end: 4 },
        },
        boot::Expect {
            model: &MODEL,
            rank: 1,
            world: 2,
            backend: crate::stage_payload::Backend::Metal,
            range: boot::Range { first: 4, end: 8 },
        },
    ]
}

/// The description rank `rank` sends when it matches the expectation.
pub fn description(rank: u32) -> boot::Description {
    let e = &expects()[rank as usize];
    boot::Description {
        rank,
        world: 2,
        version: boot::Text::init(MODEL.version).unwrap(),
        backend: e.backend,
        kv_dtype: MODEL.kv_dtype,
        range: e.range,
        boundary: MODEL.boundary,
        shapes: MODEL.shapes,
        taps: boot::Taps::init(&MODEL.taps[rank as usize..][..1]).unwrap(),
        kv_rows: if rank == 0 { 256 } else { 128 },
        states: 4,
    }
}

/// The round every plan and rows fixture is cut from: one stream of each op
/// but cancel, 7 rows, a cut at row 4.
pub fn streams() -> [plan::Stream; 4] {
    [
        plan::Stream { id: 3, op: plan::Op::Open, first: 0, rows: 4, ..plan::Stream::default() },
        plan::Stream { id: 7, op: plan::Op::Continue, first: 10, rows: 1, accepted: 2, generation: 1, resume_at: 0 },
        plan::Stream { id: 9, op: plan::Op::Resume, first: 32, rows: 2, accepted: 0, resume_at: 32, generation: 2 },
        plan::Stream { id: 12, op: plan::Op::Close, first: 20, rows: 0, accepted: 0, resume_at: 0, generation: 1 },
    ]
}

pub fn cuts() -> [u32; 1] {
    [4]
}

pub fn limits() -> plan::Limits {
    plan::Limits {
        streams: MODEL.shapes.parallel,
        rows: MODEL.shapes.max_rows,
        context: MODEL.shapes.context,
    }
}

/// The fixture's message kind (its name's prefix).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Describe,
    Ready,
    Plan,
    Rows,
}

/// A built fixture: its bytes in the caller's buffer, as a length.
pub type Build = Box<dyn Fn(&mut [u8]) -> Result<usize, String>>;

/// One golden fixture: its file name, kind, bytes, and the error a stage
/// refuses it with (None: accepted).
pub struct Fixture {
    pub name: &'static str,
    pub kind: Kind,
    pub build: Build,
    pub want: Option<&'static str>,
}

fn desc_with(rank: u32, edit: fn(&mut boot::Description)) -> Build {
    Box::new(move |out: &mut [u8]| {
        let mut d = description(rank);
        edit(&mut d);
        boot::encode_description(&d, out)
            .map(|p| p.len())
            .map_err(|e| e.to_string())
    })
}

fn plan_with(edit: fn(&mut [plan::Stream; 4], &mut [u32; 1])) -> Build {
    Box::new(move |out: &mut [u8]| {
        let mut s = streams();
        let mut c = cuts();
        edit(&mut s, &mut c);
        plan::write(&s, &c, out).map(|p| p.len()).map_err(|e| e.to_string())
    })
}

/// `base`'s bytes with byte `at` set to `v`.
fn poke(base: Build, at: usize, v: u8) -> Build {
    Box::new(move |out: &mut [u8]| {
        let n = base(out)?;
        out[at] = v;
        Ok(n)
    })
}

/// `base`'s bytes without the last `n`.
fn short(base: Build, n: usize) -> Build {
    Box::new(move |out: &mut [u8]| {
        let len = base(out)?;
        Ok(len - n)
    })
}

fn ready(r: boot::Ready) -> Build {
    Box::new(move |out: &mut [u8]| {
        boot::encode_ready(r, out).map(|p| p.len()).map_err(|e| e.to_string())
    })
}

fn keep_alive(out: &mut [u8]) -> Result<usize, String> {
    plan::write(&[], &[], out).map(|p| p.len()).map_err(|e| e.to_string())
}

/// A prompt chunk's round: stream 3 opens with its first 4 rows.
fn prompt(out: &mut [u8]) -> Result<usize, String> {
    plan::write_mode(plan::Mode::Prompt, &streams()[..1], &[], out)
        .map(|p| p.len())
        .map_err(|e| e.to_string())
}

fn too_many_streams(out: &mut [u8]) -> Result<usize, String> {
    let s: Vec<plan::Stream> = (0..5)
        .map(|i| plan::Stream {
            id: i,
            op: plan::Op::Continue,
            first: 1,
            rows: 1,
            ..plan::Stream::default()
        })
        .collect();
    plan::write(&s, &[], out).map(|p| p.len()).map_err(|e| e.to_string())
}

/// A rows frame for the round above: its 32-byte header, then a fixed
/// pattern.
fn rows_frame(rows: u32, bytes: u64) -> Build {
    Box::new(move |out: &mut [u8]| {
        let n = frame::SIZE + bytes as usize;
        if out.len() < n {
            return Err("NoRoom".to_string());
        }
        out[..frame::SIZE].copy_from_slice(&frame::encode(frame::Header {
            kind: frame::Kind::Rows,
            round: 1,
            rows,
            bytes,
        }));
        for (i, x) in out[frame::SIZE..n].iter_mut().enumerate() {
            *x = (i * 37 + 11) as u8;
        }
        Ok(n)
    })
}

fn nop(_: &mut [plan::Stream; 4], _: &mut [u32; 1]) {}

/// The fixture's kind from its name's prefix.
fn kind_of(name: &str) -> Kind {
    if name.starts_with("describe") {
        Kind::Describe
    } else if name.starts_with("ready") {
        Kind::Ready
    } else if name.starts_with("plan") {
        Kind::Plan
    } else {
        assert!(name.starts_with("rows"), "a fixture's name starts with its message");
        Kind::Rows
    }
}

fn fx(name: &'static str, build: Build, want: Option<&'static str>) -> Fixture {
    Fixture {
        name,
        kind: kind_of(name),
        build,
        want,
    }
}

/// Every fixture, its file name under `fixtures/`, and the error a stage
/// refuses it with (None: accepted).
pub fn all() -> Vec<Fixture> {
    vec![
        fx("describe_rank0.bin", desc_with(0, |_| {}), None),
        fx("describe_rank1.bin", desc_with(1, |_| {}), None),
        fx("describe_bad_magic.bin", poke(desc_with(1, |_| {}), 0, 0), Some("NotStagePayload")),
        fx("describe_bad_payload_version.bin", poke(desc_with(1, |_| {}), 4, 2), Some("BadPayloadVersion")),
        fx("describe_bad_length.bin", short(desc_with(1, |_| {}), 1), Some("BadLength")),
        fx("describe_bad_reserved.bin", poke(desc_with(1, |_| {}), 22, 1), Some("BadReserved")),
        fx("describe_bad_backend.bin", poke(desc_with(1, |_| {}), 16, 9), Some("BadBackend")),
        fx("describe_bad_row_dtype.bin", poke(desc_with(1, |_| {}), 18, 5), Some("BadRowDtype")),
        fx("describe_bad_version_text.bin", desc_with(1, |d| d.version.bytes[3] = 0x07), Some("BadVersionText")),
        fx("describe_bad_taps.bin", desc_with(1, |d| d.taps.ids[0] = 2), Some("BadTaps")),
        fx("describe_other_rank.bin", desc_with(1, |d| d.world = 3), Some("OtherRank")),
        fx("describe_other_version.bin", desc_with(1, |d| { let at = d.version.len as usize - 1; d.version.bytes[at] = b'X'; }), Some("OtherVersion")),
        fx("describe_other_backend.bin", desc_with(1, |d| d.backend = crate::stage_payload::Backend::Cuda), Some("OtherBackend")),
        fx("describe_other_kv_dtype.bin", desc_with(1, |d| d.kv_dtype = crate::stage_payload::Dtype::F8e4m3), Some("OtherKvDtype")),
        fx("describe_other_range.bin", desc_with(1, |d| d.range.first = 3), Some("OtherRange")),
        fx("describe_other_width.bin", desc_with(1, |d| d.boundary.hidden = 8), Some("OtherWidth")),
        fx("describe_other_dtype.bin", desc_with(1, |d| d.boundary.row_dtype = crate::stage_payload::Dtype::F16), Some("OtherDtype")),
        fx("describe_other_planes.bin", desc_with(1, |d| d.boundary.planes = 1), Some("OtherPlanes")),
        fx("describe_other_draft_width.bin", desc_with(1, |d| d.boundary.draft_width = 0), Some("OtherDraftWidth")),
        fx("describe_other_shapes.bin", desc_with(1, |d| d.shapes.context = 128), Some("OtherShapes")),
        fx("describe_other_taps.bin", desc_with(1, |d| d.taps.ids[0] = 6), Some("OtherTaps")),
        fx("describe_short_capacity.bin", desc_with(1, |d| d.kv_rows = 32), Some("ShortCapacity")),
        fx("ready_rank1.bin", ready(boot::Ready { rank: 1, loaded: true, warm: true }), None),
        fx("ready_cold.bin", ready(boot::Ready { rank: 1, loaded: true, warm: false }), Some("NotReady")),
        fx("ready_bad_flags.bin", poke(ready(boot::Ready { rank: 1, loaded: true, warm: true }), 12, 7), Some("BadFlags")),
        fx("ready_wrong_message.bin", poke(ready(boot::Ready { rank: 1, loaded: true, warm: true }), 6, 3), Some("WrongMessage")),
        fx("plan_keepalive.bin", Box::new(keep_alive), None),
        fx("plan_round.bin", plan_with(nop), None),
        fx("plan_bad_length.bin", short(plan_with(nop), 4), Some("BadLength")),
        fx("plan_bad_reserved.bin", poke(Box::new(keep_alive), 21, 1), Some("BadReserved")),
        fx("plan_prompt.bin", Box::new(prompt), None),
        fx("plan_bad_mode.bin", poke(plan_with(nop), 20, 2), Some("BadMode")),
        fx("plan_keepalive_mode.bin", poke(Box::new(keep_alive), 20, 1), Some("BadMode")),
        fx("plan_too_many_streams.bin", Box::new(too_many_streams), Some("TooManyStreams")),
        fx("plan_unordered.bin", plan_with(|s, _| s[1].id = 2), Some("UnorderedStreams")),
        fx("plan_bad_op.bin", poke(plan_with(nop), plan::PLAN_FIXED + 4, 6), Some("BadOp")),
        fx("plan_bad_open.bin", plan_with(|s, _| s[0].first = 5), Some("BadOpen")),
        fx("plan_open_generation.bin", plan_with(|s, _| s[0].generation = 1), Some("BadOpen")),
        fx("plan_bad_resume.bin", plan_with(|s, _| s[2].resume_at = 40), Some("BadResume")),
        fx("plan_rows_on_close.bin", plan_with(|s, _| s[3].rows = 1), Some("RowsOnClose")),
        fx("plan_past_context.bin", plan_with(|s, _| s[1].first = 64), Some("PastContext")),
        fx("plan_too_many_rows.bin", plan_with(|s, _| s[2].rows = 4), Some("TooManyRows")),
        fx("plan_bad_total.bin", poke(plan_with(nop), 16, 6), Some("BadTotal")),
        fx("plan_bad_cut.bin", plan_with(|_, c| c[0] = 7), Some("BadCut")),
        fx("rows_round.bin", rows_frame(7, ROUND_BYTES), None),
        fx("rows_other_count.bin", rows_frame(6, ROUND_BYTES), Some("OtherRowCount")),
        fx("rows_other_bytes.bin", rows_frame(7, ROUND_BYTES - 1), Some("OtherRowBytes")),
    ]
}

/// 2 planes x 7 rows x 4 bf16, then 7 rows x 2 fp32 tap sums.
pub const ROUND_BYTES: u64 = 2 * 7 * 4 * 2 + 7 * 2 * 4;

/// What a stage makes of a fixture's bytes: Ok when it takes them, else the
/// error it refuses them with.
pub fn judge(kind: Kind, bytes: &[u8]) -> Result<(), String> {
    match kind {
        Kind::Describe => {
            let d = boot::decode_description(bytes).map_err(|e| e.to_string())?;
            let expects = expects();
            boot::check(&expects[(d.rank as usize).min(1)], &d).map_err(|e| e.to_string())
        }
        Kind::Ready => {
            let r = boot::decode_ready(bytes).map_err(|e| e.to_string())?;
            if !r.ready() {
                return Err("NotReady".to_string());
            }
            Ok(())
        }
        Kind::Plan => {
            plan::decode(bytes, limits()).map(|_| ()).map_err(|e| e.to_string())
        }
        Kind::Rows => {
            if bytes.len() < frame::SIZE {
                return Err("BadLength".to_string());
            }
            let mut raw = [0u8; frame::SIZE];
            raw.copy_from_slice(&bytes[..frame::SIZE]);
            let h = frame::decode(&raw, 1 << 20).map_err(|e| e.to_string())?;
            let mut buf = [0u8; 1024];
            let s = streams();
            let c = cuts();
            let written = plan::write(&s, &c, &mut buf).map_err(|e| e.to_string())?;
            let len = written.len();
            let p = plan::decode(&buf[..len], limits()).map_err(|e| e.to_string())?;
            plan::check_rows(h, p, MODEL.boundary).map_err(|e| e.to_string())?;
            if bytes.len() - frame::SIZE != h.bytes as usize {
                return Err("BadLength".to_string());
            }
            Ok(())
        }
    }
}

/// `world` loopback ring peers whose listeners are already bound: each peer
/// names the port its listener holds, so a parallel test cannot take it
/// between the choice and the bind. The listeners are passed to `Ring::join`.
pub fn loopback_ring(
    world: usize,
) -> (&'static [crate::stage_ring::Peer<'static>], Vec<net::Fd>) {
    let listeners: Vec<net::Fd> = (0..world)
        .map(|_| net::listen("127.0.0.1", 0).expect("a loopback listener"))
        .collect();
    let peers: &'static [crate::stage_ring::Peer<'static>] = Box::leak(
        listeners
            .iter()
            .map(|fd| crate::stage_ring::Peer {
                host: "127.0.0.1",
                port: net::port(*fd).expect("the bound port"),
            })
            .collect::<Vec<_>>()
            .into_boxed_slice(),
    );
    (peers, listeners)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_golden_fixture_is_taken_or_refused_exactly_as_the_table_says() {
        // the upstream file's own table is the walk: each fixture's bytes
        // through the judge, its wanted refusal compared by name
        for fixture in all() {
            let mut buf = [0u8; 8192];
            let n = (fixture.build)(&mut buf).expect("the builder");
            let got = judge(fixture.kind, &buf[..n]);
            match fixture.want {
                Some(want) => assert_eq!(got.err().as_deref(), Some(want), "{}", fixture.name),
                None => assert_eq!(got, Ok(()), "{}", fixture.name),
            }
        }
    }
}
