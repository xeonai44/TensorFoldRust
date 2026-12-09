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
    OtherGeneration,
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
                DriverError::OtherGeneration => "OtherGeneration",
                DriverError::OtherGeneration => "OtherGeneration",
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


/// The engine binding a stage drives (upstream's comptime `B`): the engine
/// and its per-stream cache, the shapes it serves, and the device calls
/// the driver's rounds make.
pub trait Binding {
    type Engine;
    type Cache;

    /// The most streams one round takes.
    const MOST_STREAMS: usize;

    /// This stage's engine version (the boot's).
    const VERSION: &'static [u8];
    /// This stage's backend (the boot's).
    const BACKEND: BootBackend;

    /// A stream's cache of `context` positions.
    fn open(e: &mut Self::Engine, context: u32) -> Result<Self::Cache, DriverError>;
    /// Release a cache after its work drained.
    fn close(cache: Self::Cache);
    /// The cache's state back to its start.
    fn reset(e: &mut Self::Engine, cache: &mut Self::Cache) -> Result<(), DriverError>;
    /// The last window the cache decoded, if any.
    fn window(cache: &Self::Cache) -> Option<Window>;
    /// Keep only the first `accepted` rows of that window.
    fn rollback(e: &mut Self::Engine, cache: &mut Self::Cache, accepted: u32) -> Result<(), DriverError>;
    /// The committed position.
    fn position(cache: &Self::Cache) -> u32;
}

/// One stream's state on this stage: its cache and its state generation
/// (upstream driver.zig:141 Slot).
pub struct Slot<C> {
    pub cache: C,
    pub id: u32,
    pub used: bool,
    pub generation: u32,
}

/// A stage's streams: the same code on rank 0 and on every follower
/// (upstream driver.zig:144 Slots).
pub struct Slots<'e, B: Binding> {
    pub e: &'e mut B::Engine,
    pub all: Vec<Slot<B::Cache>>,
}

impl<'e, B: Binding> Slots<'e, B> {
    /// `n` caches of `context` positions.
    pub fn init(e: &'e mut B::Engine, n: usize, context: u32) -> Result<Slots<'e, B>, DriverError> {
        let mut all = Vec::with_capacity(n);
        for _ in 0..n {
            match B::open(e, context) {
                Ok(cache) => all.push(Slot {
                    cache,
                    id: 0,
                    used: false,
                    generation: 0,
                }),
                Err(e) => {
                    for slot in all {
                        B::close(slot.cache);
                    }
                    return Err(e);
                }
            }
        }
        Ok(Slots { e, all })
    }

    /// Release every cache (upstream driver.zig:162 deinit).
    pub fn deinit(self) {
        for slot in self.all {
            B::close(slot.cache);
        }
    }

    /// The live stream's slot.
    pub fn find(&self, id: u32) -> Option<usize> {
        self.all
            .iter()
            .position(|x| x.used && x.id == id)
    }

    /// The stream's previous window kept to its first `accepted` rows (a
    /// keep advances the generation) (upstream driver.zig:173 settle).
    fn settle(&mut self, at: usize, accepted: u32) -> Result<(), DriverError> {
        let Some(w) = B::window(&self.all[at].cache) else {
            return if accepted != 0 {
                Err(DriverError::BadAccepted)
            } else {
                Ok(())
            };
        };
        if accepted > w.rows {
            return Err(DriverError::BadAccepted);
        }
        B::rollback(self.e, &mut self.all[at].cache, accepted)?;
        self.all[at].generation = self.all[at].generation.wrapping_add(1);
        Ok(())
    }

    /// One stream entry before the round's forward: opened, kept and
    /// checked, or closed; its slot with rows (upstream driver.zig:181
    /// apply).
    pub fn apply(&mut self, st: &plan::Stream) -> Result<Option<usize>, DriverError> {
        match st.op {
            plan::Op::Open => {
                if self.find(st.id).is_some() {
                    return Err(DriverError::StreamOpen);
                }
                let Some(x) = self.all.iter().position(|x| !x.used) else {
                    return Err(DriverError::NoFreeSlot);
                };
                B::reset(self.e, &mut self.all[x].cache)?;
                self.all[x].id = st.id;
                self.all[x].used = true;
                self.all[x].generation = 0;
                check_generation(self.all[x].generation, st)?;
                Ok(Some(x))
            }
            plan::Op::Continue => {
                let x = self.find(st.id).ok_or(DriverError::UnknownStream)?;
                self.settle(x, st.accepted)?;
                check_generation(self.all[x].generation, st)?;
                if B::position(&self.all[x].cache) != st.first {
                    return Err(DriverError::OtherPosition);
                }
                Ok(if st.rows > 0 { Some(x) } else { None })
            }
            plan::Op::Close | plan::Op::Cancel => {
                let x = self.find(st.id).ok_or(DriverError::UnknownStream)?;
                check_generation(self.all[x].generation, st)?;
                self.all[x].used = false;
                Ok(None)
            }
            plan::Op::Resume => Err(DriverError::ResumeNotInV1),
        }
    }
}

/// A stage refuses a stream whose generation is not its slot's (upstream
/// plan.zig:36 sameGeneration, the driver's error).
fn check_generation(own: u32, s: &plan::Stream) -> Result<(), DriverError> {
    if s.generation != own {
        return Err(DriverError::OtherGeneration);
    }
    Ok(())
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

    /// A fake binding: its cache is a position and a window.
    struct FakeEngine;

    #[derive(Clone, Copy, Default)]
    struct FakeCache {
        pos: u32,
        window: Option<Window>,
        resets: u32,
    }

    struct Fake;

    impl Binding for Fake {
        type Engine = FakeEngine;
        type Cache = FakeCache;
        const MOST_STREAMS: usize = 4;
        const VERSION: &'static [u8] = b"fake";
        const BACKEND: BootBackend = BootBackend::Metal;

        fn open(_: &mut FakeEngine, _: u32) -> Result<FakeCache, DriverError> {
            Ok(FakeCache::default())
        }
        fn close(_: FakeCache) {}
        fn reset(_: &mut FakeEngine, cache: &mut FakeCache) -> Result<(), DriverError> {
            cache.resets += 1;
            cache.pos = 0;
            cache.window = None;
            Ok(())
        }
        fn window(cache: &FakeCache) -> Option<Window> {
            cache.window
        }
        fn rollback(_: &mut FakeEngine, cache: &mut FakeCache, accepted: u32) -> Result<(), DriverError> {
            if let Some(mut w) = cache.window {
                w.rows = accepted;
                cache.window = Some(w);
                cache.pos = w.start + accepted;
            }
            Ok(())
        }
        fn position(cache: &FakeCache) -> u32 {
            cache.pos
        }
    }

    #[test]
    fn the_slots_open_keep_and_close_as_the_plan_says() {
        let mut engine = FakeEngine;
        let mut slots = Slots::<Fake>::init(&mut engine, 2, 64).unwrap();
        // open a stream
        let open = plan::Stream { id: 5, op: plan::Op::Open, rows: 2, ..plan::Stream::default() };
        let at = slots.apply(&open).unwrap().unwrap();
        assert!(slots.all[at].used);
        assert_eq!(slots.all[at].cache.resets, 1);
        // the same open again refuses
        assert_eq!(slots.apply(&open).err(), Some(DriverError::StreamOpen));
        // a continue with a mismatched position refuses
        let cont = plan::Stream { id: 5, op: plan::Op::Continue, first: 9, rows: 2, ..plan::Stream::default() };
        assert_eq!(slots.apply(&cont).err(), Some(DriverError::OtherPosition));
        // a kept window settles to the accepted rows, advancing the generation
        // the post-keep position is the window's start plus the accepted rows
        slots.all[at].cache.pos = 5;
        slots.all[at].cache.window = Some(Window { start: 4, rows: 2 });
        let cont = plan::Stream { id: 5, op: plan::Op::Continue, first: 5, rows: 2, accepted: 1, generation: 1, ..plan::Stream::default() };
        let got = slots.apply(&cont).unwrap();
        assert_eq!(got, Some(at));
        assert_eq!(slots.all[at].generation, 1);
        // an accepted count past the window refuses
        let bad = plan::Stream { accepted: 9, ..cont };
        assert_eq!(slots.apply(&bad).err(), Some(DriverError::BadAccepted));
        // an unknown stream refuses
        let unknown = plan::Stream { id: 99, op: plan::Op::Close, ..plan::Stream::default() };
        assert_eq!(slots.apply(&unknown).err(), Some(DriverError::UnknownStream));
        // the generation must match
        let stale = plan::Stream { id: 5, op: plan::Op::Close, generation: 0, ..plan::Stream::default() };
        assert_eq!(slots.apply(&stale).err(), Some(DriverError::OtherGeneration));
        // a matching close frees it
        let close = plan::Stream { id: 5, op: plan::Op::Close, generation: 1, ..plan::Stream::default() };
        assert_eq!(slots.apply(&close).unwrap(), None);
        assert!(slots.find(5).is_none());
        // the resume op is not in v1
        let resume = plan::Stream { id: 6, op: plan::Op::Resume, first: 3, resume_at: 2, rows: 1, ..plan::Stream::default() };
        assert_eq!(slots.apply(&resume).err(), Some(DriverError::ResumeNotInV1));
        slots.deinit();
    }
}
