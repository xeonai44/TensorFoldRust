//! A stage's boot and rounds on the ring for any engine: `Driver<B>` over an
//! engine binding `B`.
//!
//! Port of `zig/src/fabric/stage/driver.zig` (475 lines) — the boot part:
//! the records, the fingerprint, the echo check and the two boot rounds
//! with rank 0's checks. The round machinery (`Driver`, `Lead`, `Follow`,
//! the flights) lands with the engine binding.

use crate::stage_boot as boot;
use crate::stage_payload::Backend as BootBackend;
use crate::stage_plan as plan;
use crate::stage_ring::Ring;
use sha2::{Digest, Sha256};

/// The driver's refusals (upstream driver.zig:9 Error).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DriverError {
    StreamOpen,
    NoFreeSlot,
    UnknownStream,
    BadAccepted,
    OtherPosition,
    ResumeNotInV1,
    CutsNotInV1,
    OtherEcho,
    PromptParts,
    TooManyStreams,
    BadDepth,
    TooManyInFlight,
    NothingInFlight,
    StreamInFlight,
    RoundsInFlight,
    Ring(crate::stage_ring::RingError),
    Boot(boot::BootError),
    Plan(plan::PlanError),
    Rows(plan::RowsError),
}

impl std::fmt::Display for DriverError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            DriverError::Ring(e) => write!(f, "{e}"),
            DriverError::Boot(e) => write!(f, "{e}"),
            DriverError::Plan(e) => write!(f, "{e}"),
            DriverError::Rows(e) => write!(f, "{e}"),
            other => f.write_str(match other {
                DriverError::StreamOpen => "StreamOpen",
                DriverError::NoFreeSlot => "NoFreeSlot",
                DriverError::UnknownStream => "UnknownStream",
                DriverError::BadAccepted => "BadAccepted",
                DriverError::OtherPosition => "OtherPosition",
                DriverError::ResumeNotInV1 => "ResumeNotInV1",
                DriverError::CutsNotInV1 => "CutsNotInV1",
                DriverError::OtherEcho => "OtherEcho",
                DriverError::PromptParts => "PromptParts",
                DriverError::TooManyStreams => "TooManyStreams",
                DriverError::BadDepth => "BadDepth",
                DriverError::TooManyInFlight => "TooManyInFlight",
                DriverError::NothingInFlight => "NothingInFlight",
                DriverError::StreamInFlight => "StreamInFlight",
                DriverError::RoundsInFlight => "RoundsInFlight",
                _ => unreachable!(),
            }),
        }
    }
}

impl std::error::Error for DriverError {}

impl From<crate::stage_ring::RingError> for DriverError {
    fn from(e: crate::stage_ring::RingError) -> Self {
        DriverError::Ring(e)
    }
}

impl From<boot::BootError> for DriverError {
    fn from(e: boot::BootError) -> Self {
        DriverError::Boot(e)
    }
}

impl From<plan::PlanError> for DriverError {
    fn from(e: plan::PlanError) -> Self {
        DriverError::Plan(e)
    }
}

impl From<plan::RowsError> for DriverError {
    fn from(e: plan::RowsError) -> Self {
        DriverError::Rows(e)
    }
}

/// A stream's unsettled window: its first position and its rows
/// (upstream driver.zig:12 Window).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Window {
    pub start: u32,
    pub rows: u32,
}

/// The boundary's planes of rows in host memory, sent or filled in place
/// (upstream driver.zig:15 Hop; the fn pointers become the trait).
pub trait Hop {
    fn give(&mut self, rows: usize, bytes: &[u8]) -> Result<(), Box<dyn std::error::Error>>;
    fn take(&mut self, rows: usize, bytes: &mut [u8]) -> Result<(), Box<dyn std::error::Error>>;
}

/// What rank 0's caller asks of a stream in one round (upstream
/// driver.zig:22 Entry).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Entry {
    pub id: u32,
    pub op: plan::Op,
    pub rows: u32,
    pub accepted: u32,
}

/// The checkpoint's and layout's fingerprint: SHA-256 over config.json, the
/// engine version and every rank's range (upstream driver.zig:25
/// fingerprint).
pub fn fingerprint(version: &[u8], config: &[u8], ranges: &[boot::Range]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(config);
    h.update(version);
    for r in ranges {
        let mut b = [0u8; 8];
        b[0..4].copy_from_slice(&r.first.to_le_bytes());
        b[4..8].copy_from_slice(&r.end.to_le_bytes());
        h.update(b);
    }
    h.finalize().into()
}

/// The last stage's copy of rank 0's plan, which must be byte for byte the
/// one sent (upstream driver.zig:39 echoed).
#[allow(dead_code)] // the round Link calls it
fn echoed(ring: &mut Ring, round: u64, sent: &[u8], buf: &mut [u8]) -> Result<(), DriverError> {
    let h = ring.recv(crate::stage_frame::Kind::Plan, round, buf)?;
    if buf[..h.bytes as usize] != *sent {
        return Err(DriverError::OtherEcho);
    }
    Ok(())
}

/// Every stage's description (or ready report) in rank order, each against
/// rank 0's plan for it (upstream driver.zig:113 checkAll).
#[allow(clippy::too_many_arguments)] // upstream's own signature
pub fn check_all(
    all: &[u8],
    world: u32,
    model: &boot::Model<'_>,
    ranges: &[boot::Range],
    backend: BootBackend,
    describes: bool,
) -> Result<(), DriverError> {
    let mut at: usize = 0;
    for rank in 0..world {
        if describes {
            if all.len() < at + boot::DESCRIBE_FIXED {
                return Err(DriverError::Boot(boot::BootError::BadLength));
            }
            let n = boot::DESCRIBE_FIXED + 4 * all[at + 20] as usize + all[at + 21] as usize;
            if all.len() < at + n {
                return Err(DriverError::Boot(boot::BootError::BadLength));
            }
            let desc = boot::decode_description(&all[at..][..n])?;
            let want = boot::Expect {
                model,
                rank,
                world,
                backend,
                range: ranges[rank as usize],
            };
            boot::check(&want, &desc)?;
            at += n;
        } else {
            if all.len() < at + boot::READY_SIZE {
                return Err(DriverError::Boot(boot::BootError::BadLength));
            }
            let r = boot::decode_ready(&all[at..][..boot::READY_SIZE])?;
            if r.rank != rank || !r.ready() {
                return Err(DriverError::Boot(boot::BootError::BadFlags));
            }
            at += boot::READY_SIZE;
        }
    }
    if at != all.len() {
        return Err(DriverError::Boot(boot::BootError::BadLength));
    }
    Ok(())
}

/// Boot rounds 1 and 2: descriptions, then ready reports, each appended;
/// rank 0 checks all; the next round returned (upstream driver.zig:89
/// bootRing).
pub fn boot_ring(
    ring: &mut Ring,
    own: &boot::Description,
    model: &boot::Model<'_>,
    ranges: &[boot::Range],
    backend: BootBackend,
) -> Result<u64, DriverError> {
    boot::check_layout(model.layers, ranges)?;
    let world = ring.world;
    let most = world as usize
        * (boot::DESCRIBE_FIXED + 4 * boot::MOST_TAPS + boot::MOST_VERSION);
    let mut buf = vec![0u8; most];
    let mut mine = vec![0u8; boot::DESCRIBE_FIXED + 4 * boot::MOST_TAPS + boot::MOST_VERSION];
    let d = boot::encode_description(own, &mut mine)?;
    let d = d.to_vec();
    let mut ready = [0u8; boot::READY_SIZE];
    let rd = boot::encode_ready(
        boot::Ready {
            rank: own.rank,
            loaded: true,
            warm: true,
        },
        &mut ready,
    )?
    .to_vec();
    for (round, msg) in [d, rd].into_iter().enumerate() {
        let round = round as u64 + 1;
        if ring.rank == 0 {
            ring.send(crate::stage_frame::Kind::Plan, round, 0, &[&msg])?;
            let h = ring.recv(crate::stage_frame::Kind::Plan, round, &mut buf)?;
            check_all(&buf[..h.bytes as usize], world, model, ranges, backend, round == 1)?;
        } else {
            let h = ring.recv(crate::stage_frame::Kind::Plan, round, &mut buf)?;
            let got = h.bytes as usize;
            let mut all = buf[..got].to_vec();
            all.extend_from_slice(&msg);
            ring.send(crate::stage_frame::Kind::Plan, round, 0, &[&all])?;
        }
    }
    Ok(3)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stage_ring::{Options, Peer};
    use crate::stage_secret;
    use crate::stage_payload::Dtype;

    fn free_port() -> u16 {
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        l.local_addr().unwrap().port()
    }

    fn model<'a>(taps: &'a [u32]) -> boot::Model<'a> {
        boot::Model {
            version: b"1.2.3",
            kv_dtype: Dtype::Bf16,
            layers: 4,
            boundary: boot::Boundary {
                hidden: 256,
                row_dtype: Dtype::Bf16,
                planes: 2,
                draft_width: 4,
            },
            shapes: boot::Shapes {
                prompt_chunk: 128,
                max_rows: 8,
                parallel: 2,
                context: 1024,
            },
            taps,
        }
    }

    fn description(range: boot::Range, model: &boot::Model<'_>) -> boot::Description {
        boot::Description {
            rank: 0,
            world: 2,
            version: boot::Text::init(model.version).unwrap(),
            backend: BootBackend::Metal,
            kv_dtype: model.kv_dtype,
            range,
            boundary: model.boundary,
            shapes: model.shapes,
            taps: boot::Taps::default(),
            kv_rows: 1024,
            states: 2,
        }
    }

    #[test]
    fn the_fingerprint_binds_the_config_the_version_and_every_range() {
        // upstream driver.zig:25: the digest changes with each part
        let ranges = [boot::Range { first: 0, end: 2 }, boot::Range { first: 2, end: 4 }];
        let base = fingerprint(b"v1", b"{}", &ranges);
        assert_eq!(base, fingerprint(b"v1", b"{}", &ranges));
        assert_ne!(base, fingerprint(b"v2", b"{}", &ranges));
        assert_ne!(base, fingerprint(b"v1", b"{\"a\":1}", &ranges));
        assert_ne!(base, fingerprint(b"v1", b"{}", &[boot::Range { first: 0, end: 3 }, boot::Range { first: 3, end: 4 }]));
    }

    #[test]
    fn two_ranks_boot_on_a_ring_and_return_round_3() {
        // the real boot handshake: rank 0 plans and checks, rank 1 appends
        let peers: &'static [Peer<'static>] = Box::leak(
            vec![
                Peer { host: "127.0.0.1", port: free_port() },
                Peer { host: "127.0.0.1", port: free_port() },
            ]
            .into_boxed_slice(),
        );
        let key = stage_secret::from_bytes(b"a shared ring secret!").unwrap();
        let o0 = Options { timeout_ns: 3_000_000_000, ..Options::new(0, 2, peers, [7; 32], key) };
        let o1 = Options { timeout_ns: 3_000_000_000, ..Options::new(1, 2, peers, [7; 32], key) };
        let l0 = Ring::bind(o0).unwrap();
        let l1 = Ring::bind(o1).unwrap();
        let thread = std::thread::spawn(move || Ring::join(o0, l0));
        let mut r1 = Ring::join(o1, l1).unwrap();
        let mut r0 = thread.join().unwrap().unwrap();
        // the spawned boot needs 'static borrows
        let taps: &'static [u32] = &[2];
        let m = model(taps);
        let ranges: &'static [boot::Range] = Box::leak(
            vec![boot::Range { first: 0, end: 2 }, boot::Range { first: 2, end: 4 }].into_boxed_slice(),
        );
        let mut d0 = description(ranges[0], &m);
        d0.rank = 0;
        let mut d1 = description(ranges[1], &m);
        d1.rank = 1;
        // rank 1's range owns the model's tap
        d1.taps = boot::Taps::init(&[2]).unwrap();
        let follower = std::thread::spawn(move || boot_ring(&mut r1, &d1, &m, ranges, BootBackend::Metal));
        let round = boot_ring(&mut r0, &d0, &m, ranges, BootBackend::Metal).unwrap();
        assert_eq!(round, 3);
        assert_eq!(follower.join().unwrap(), Ok(3));
        r0.close();
    }
}
