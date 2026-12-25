//! TP over hosts for a latent MoE: rank 0 runs the model and asks rank 1,
//! which holds only its expert shares, a layer.
//!
//! Port of `zig/src/families/nemotron/cuda_worker.zig` (434 lines) and its
//! host tests `cuda_worker_test.zig` (368 lines). Device/NCCL/checkpoint
//! serving half (`send`, `receive`, `end`, `serve`, `Follower` device
//! side) waits for the CUDA tranche; the job protocol, message framing,
//! header parser and follow loop are complete over safe traits.

use crate::config::Config;
use std::fmt;

/// Rows a job's first message carries after its header (a decode step's
/// one row); more go in a second message.
pub const SMALL_ROWS: usize = 1;
const MAGIC: u32 = 0x4a4f_4253;
const PASS_MAGIC: u32 = 0x5353_4150; // a window's header
const HEADER_BYTES: usize = 64;
pub const HEADER_WORDS: usize = HEADER_BYTES / 4;
/// Upstream `config.zig:7 max_layers` (the Rust Config's MAX_LAYERS is 64).
pub const MAX_LAYERS: usize = 96;
const MASK_WORDS: usize = MAX_LAYERS.div_ceil(32);
/// Upstream `cuda_state.zig:17 pass_rows = 2 * prefill_rows`.
pub const PASS_ROWS: usize = 2 * 2048;
/// Upstream `cuda_state.zig:20 max_rows` (a verify window's rows at most).
pub const MAX_ROWS: usize = 32;
/// Upstream `cuda_latent.zig:25 mtp_id`.
pub const MTP_ID: u32 = 1 << 16;

const _: () = assert!(4 + MASK_WORDS <= HEADER_WORDS);

/// The host job protocol's failures (upstream's error set plus the mock
/// device/link errors the host protocol propagates).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    BadJob,
    TensorParallelNotBuilt,
    RankStopped,
    NothingSent,
    SizeMismatch,
    Other(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::BadJob => f.write_str("BadJob"),
            Error::TensorParallelNotBuilt => f.write_str("TensorParallelNotBuilt"),
            Error::RankStopped => f.write_str("RankStopped"),
            Error::NothingSent => f.write_str("NothingSent"),
            Error::SizeMismatch => f.write_str("SizeMismatch"),
            Error::Other(name) => f.write_str(name),
        }
    }
}

impl std::error::Error for Error {}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
enum Job {
    Rows = 1,
    End = 2,
    Pass = 3,
}

/// A window's jobs under one header: a latent MoE layer each, in rising
/// layer order, all at its rows, none between.
///
/// Upstream: `cuda_worker.zig:32  pub const Pass`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Pass {
    pub mask: [u32; MASK_WORDS],
    pub jobs: u32,
    pub first: u32,
}

impl Pass {
    /// The pass over layer ids in the order rank 0 runs them; null for
    /// none, or for ids that do not rise.
    ///
    /// Upstream: `cuda_worker.zig:38  pub fn of`.
    pub fn of(ids: &[u32]) -> Option<Pass> {
        if ids.is_empty() {
            return None;
        }
        let mut p = Pass {
            mask: [0; MASK_WORDS],
            jobs: ids.len() as u32,
            first: ids[0],
        };
        for (k, &id) in ids.iter().enumerate() {
            if id as usize >= MAX_LAYERS || (k > 0 && id <= ids[k - 1]) {
                return None;
            }
            p.mask[id as usize / 32] |= 1u32 << (id % 32);
        }
        Some(p)
    }

    /// Upstream `cuda_worker.zig:62  pub fn has`.
    pub fn has(&self, id: u32) -> bool {
        (id as usize) < MAX_LAYERS && bit(self.mask, id as usize)
    }

    fn fill_header(&self, rows: usize, out: &mut [u32; 4 + MASK_WORDS]) {
        out[0] = PASS_MAGIC;
        out[1] = Job::Pass as u32;
        out[2] = self.jobs;
        out[3] = rows as u32;
        out[4..].copy_from_slice(&self.mask);
    }
}

fn bit(mask: [u32; MASK_WORDS], i: usize) -> bool {
    (mask[i / 32] >> (i % 32)) & 1 != 0
}

fn align_forward_usize(v: usize, align: usize) -> usize {
    v.div_ceil(align) * align
}

/// Byte offsets of a job's sections, `per` rows each, 256 apart: picks
/// (int32), latent rows (bf16), hidden rows (bf16).
///
/// Upstream: `cuda_worker.zig:72  fn sections`.
fn sections(c: &Config, per: usize) -> [usize; 3] {
    let picks = align_forward_usize(per * c.top_k * 4, 256);
    [
        0,
        picks,
        picks + align_forward_usize(per * c.latent * 2, 256),
    ]
}

/// Bytes of a job's sections for `rows` rows.
///
/// Upstream: `cuda_worker.zig:78  pub fn payloadBytes`.
pub fn payload_bytes(c: &Config, rows: usize) -> usize {
    sections(c, rows)[2] + rows * c.hidden * 2
}

/// Bytes of a job's first message: the header, then a small job's sections.
///
/// Upstream: `cuda_worker.zig:83  pub fn firstBytes`.
pub fn first_bytes(c: &Config) -> usize {
    HEADER_BYTES + payload_bytes(c, SMALL_ROWS)
}

/// Rank 0's job buffer: the first message, then a long job's sections.
///
/// Upstream: `cuda_worker.zig:88  pub fn jobBytes`.
pub fn job_bytes(c: &Config) -> usize {
    first_bytes(c) + payload_bytes(c, PASS_ROWS)
}

/// A window's jobs in flight on rank 0: rank 1 waits inside it from its
/// first job out until its pass's (or a job's) last reply.
///
/// Upstream: `cuda_worker.zig:117  pub const Flight`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Flight {
    /// its pass's jobs (0: a header a job)
    pub jobs: u32,
    pub sent: u32,
    pub received: u32,
}

impl Flight {
    /// Upstream `cuda_worker.zig:122  pub fn open`.
    pub fn open(self) -> bool {
        self.received < self.sent || (self.sent > 0 && self.received < self.jobs)
    }
}

/// A liveness line every rank stops through (upstream `stop` callback).
pub trait Stop {
    fn stop(&self, name: &str);
}

/// A window failed with `name`: while rank 1 waits inside it, every rank
/// stops through `stop`, unless it was captured.
///
/// Upstream: `cuda_worker.zig:129  pub fn settle`.
pub fn settle<S: Stop>(flight: Flight, captured: bool, name: &str, stop: &S) {
    if flight.open() && !captured {
        stop.stop(name);
    }
}

/// Device-side ops of `post`/`postEnd`: host memory standing in for the
/// job buffer (fill32 and copy between device addresses).
pub trait PostOps {
    fn fill32(&mut self, dst: usize, value: u32, count: usize) -> Result<(), Error>;
    fn copy(&mut self, dst: usize, src: usize, bytes: usize) -> Result<(), Error>;
}

/// The peer's NCCL line (upstream `Link.send`/`Link.recv`).
pub trait Link {
    fn send(&mut self, ptr: usize, bytes: usize) -> Result<(), Error>;
    fn recv(&mut self, ptr: usize, bytes: usize) -> Result<(), Error>;
}

/// Rank 0's job through `job`'s buffer (`o` fills and copies, `link`
/// sends): a pass's later jobs send their rows alone.
///
/// Upstream: `cuda_worker.zig:150  pub fn post`.
#[allow(clippy::too_many_arguments)] // upstream post's exact parameter list
pub fn post<O: PostOps, L: Link>(
    o: &mut O,
    link: &mut L,
    c: &Config,
    pass: Option<Pass>,
    flight: Option<&mut Flight>,
    job: usize,
    from: [usize; 3],
    id: u32,
    rows: usize,
) -> Result<(), Error> {
    let in_pass = pass.map(|p| p.has(id)).unwrap_or(false);
    let later = in_pass && id != pass.expect("in_pass needs a pass").first;
    if !later {
        let mut out = [0u32; 4 + MASK_WORDS];
        out[0] = MAGIC;
        out[1] = Job::Rows as u32;
        out[2] = id;
        out[3] = rows as u32;
        let count = if in_pass {
            let p = pass.expect("in_pass needs a pass");
            p.fill_header(rows, &mut out);
            4 + MASK_WORDS
        } else {
            4
        };
        for (i, &v) in out[..count].iter().enumerate() {
            o.fill32(job + i * 4, v, 1)?;
        }
    }
    let small = rows <= SMALL_ROWS;
    let base = if small {
        job + HEADER_BYTES
    } else {
        job + first_bytes(c)
    };
    let at = sections(c, if small { SMALL_ROWS } else { rows });
    o.copy(base + at[0], from[0], rows * c.top_k * 4)?;
    o.copy(base + at[1], from[1], rows * c.latent * 2)?;
    o.copy(base + at[2], from[2], rows * c.hidden * 2)?;
    if later {
        link.send(base, payload_bytes(c, if small { SMALL_ROWS } else { rows }))?;
    } else {
        link.send(job, first_bytes(c))?;
        if !small {
            link.send(base, payload_bytes(c, rows))?;
        }
    }
    if let Some(flight) = flight {
        flight.sent += 1;
    }
    Ok(())
}

/// Rank 0's end header through `job`'s buffer.
///
/// Upstream: `cuda_worker.zig:180  pub fn postEnd`.
pub fn post_end<O: PostOps, L: Link>(
    o: &mut O,
    link: &mut L,
    c: &Config,
    job: usize,
) -> Result<(), Error> {
    for (i, &v) in [MAGIC, Job::End as u32, 0, 0].iter().enumerate() {
        o.fill32(job + i * 4, v, 1)?;
    }
    link.send(job, first_bytes(c))
}

/// Rank 0: a job's reply from rank 1 into `ptr`, counted in `flight`.
///
/// Upstream: `cuda_worker.zig:196  pub fn collect`.
pub fn collect<L: Link>(
    link: &mut L,
    flight: Option<&mut Flight>,
    ptr: usize,
    bytes: usize,
) -> Result<(), Error> {
    link.recv(ptr, bytes)?;
    if let Some(flight) = flight {
        flight.received += 1;
    }
    Ok(())
}

/// What a header asks of rank 1: the end, one job, or a window pass's
/// jobs in rising layer order.
///
/// Upstream: `cuda_worker.zig:206  pub const Header`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Header {
    End,
    One { id: u32, rows: usize },
    Pass { rows: usize, mask: [u32; MASK_WORDS] },
}

/// A header rank 1 read, for a model of `layers` layers; a short or
/// malformed one is a bad job.
///
/// Upstream: `cuda_worker.zig:213  pub fn parse`.
pub fn parse(h: &[u32], layers: usize) -> Result<Header, Error> {
    if h.len() < HEADER_WORDS {
        return Err(Error::BadJob);
    }
    let rows = h[3] as usize;
    let sized = (1..=PASS_ROWS).contains(&rows);
    match h[0] {
        MAGIC => {
            if h[1] == Job::End as u32 {
                return Ok(Header::End);
            }
            if h[1] != Job::Rows as u32 || !sized {
                return Err(Error::BadJob);
            }
            Ok(Header::One { id: h[2], rows })
        }
        PASS_MAGIC => {
            if h[1] != Job::Pass as u32 || !sized {
                return Err(Error::BadJob);
            }
            let mut mask = [0u32; MASK_WORDS];
            mask.copy_from_slice(&h[4..4 + MASK_WORDS]);
            let mut jobs: usize = 0;
            for (w, &m) in mask.iter().enumerate() {
                let held: u32 = if layers >= (w + 1) * 32 {
                    !0u32
                } else if layers <= w * 32 {
                    0
                } else {
                    (1u32 << (layers - w * 32)) - 1
                };
                if m & !held != 0 {
                    return Err(Error::BadJob);
                }
                jobs += m.count_ones() as usize;
            }
            if jobs == 0 || jobs != h[2] as usize {
                return Err(Error::BadJob);
            }
            Ok(Header::Pass { rows, mask })
        }
        _ => Err(Error::BadJob),
    }
}

/// Messages rank 1 took from rank 0 (the end's too), headers it read on
/// the host, and the jobs they held.
///
/// Upstream: `cuda_worker.zig:244  pub const Count`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Count {
    pub jobs: usize,
    pub messages: usize,
    pub reads: usize,
}

/// Rank 1's device-facing side of `follow`.
pub trait Follower {
    fn recv(&mut self, ptr: usize, bytes: usize) -> Result<(), Error>;
    fn read(&mut self, ptr: usize) -> Result<[u32; HEADER_WORDS], Error>;
    fn run(&mut self, t: u32, at: [usize; 3], rows: usize) -> Result<(), Error>;
}

/// Rank 1's jobs until rank 0's end: `r` receives, reads a header on the
/// host and runs a layer's job (tests fake it).
///
/// Upstream: `cuda_worker.zig:248  pub fn follow`.
pub fn follow<R: Follower>(
    r: &mut R,
    c: &Config,
    blocks: &[Option<u32>],
    mtp: Option<u32>,
    first: usize,
    long: usize,
) -> Result<Count, Error> {
    let mut n = Count::default();
    loop {
        r.recv(first, first_bytes(c))?;
        let h = r.read(first)?;
        n.messages += 1;
        n.reads += 1;
        match parse(&h, blocks.len())? {
            Header::End => return Ok(n),
            Header::One { id, rows } => {
                let t = if id == MTP_ID {
                    mtp
                } else if (id as usize) < blocks.len() {
                    blocks[id as usize]
                } else {
                    None
                }
                .ok_or(Error::BadJob)?;
                take(r, c, t, rows, true, first, long, &mut n)?;
            }
            Header::Pass { rows, mask } => {
                // every layer it names has tables here before any of its
                // jobs is queued
                for (i, t) in blocks.iter().enumerate() {
                    if bit(mask, i) && t.is_none() {
                        return Err(Error::BadJob);
                    }
                }
                let mut headed = true;
                for (i, t) in blocks.iter().enumerate() {
                    if bit(mask, i) {
                        take(
                            r,
                            c,
                            t.expect("checked above"),
                            rows,
                            headed,
                            first,
                            long,
                            &mut n,
                        )?;
                        headed = false;
                    }
                }
            }
        }
    }
}

/// One job's rows, where a job of its size always lands: a headed small
/// job's came in the first message already.
///
/// Upstream: `cuda_worker.zig:276  fn take`.
#[allow(clippy::too_many_arguments)] // upstream take's exact parameter list
fn take<R: Follower>(
    r: &mut R,
    c: &Config,
    t: u32,
    rows: usize,
    headed: bool,
    first: usize,
    long: usize,
    n: &mut Count,
) -> Result<(), Error> {
    let small = rows <= SMALL_ROWS;
    let base = if small { first + HEADER_BYTES } else { long };
    if !small || !headed {
        r.recv(base, payload_bytes(c, if small { SMALL_ROWS } else { rows }))?;
        n.messages += 1;
    }
    let s = sections(c, if small { SMALL_ROWS } else { rows });
    r.run(t, [base + s[0], base + s[1], base + s[2]], rows)?;
    n.jobs += 1;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;
    use std::rc::Rc;

    fn super_config() -> Config {
        let mut c = Config::new_for_tests();
        c.top_k = 22;
        c.latent = 1024;
        c.hidden = 4096;
        c
    }

    fn super_config_max_rows() -> Config {
        super_config()
    }

    #[test]
    fn a_job_s_sections_and_messages() {
        let mut c = super_config();
        c.top_k = 22;
        c.latent = 1024;
        c.hidden = 4096;
        assert_eq!(sections(&c, 16), [0, 1536, 1536 + 16 * 2048]);
        assert_eq!(first_bytes(&c), 64 + 256 + 2048 + 8192);
        assert_eq!(sections(&c, 1821)[1] % 256, 0);
        assert_eq!(sections(&c, 1821)[2] % 256, 0);
    }

    #[derive(Default)]
    struct Dev {
        mem: Vec<u8>,
    }

    impl Dev {
        fn new(len: usize) -> Self {
            Dev {
                mem: vec![0u8; len],
            }
        }

        fn fill32(&mut self, dst: usize, value: u32, count: usize) {
            for i in 0..count {
                self.mem[dst + i * 4..dst + i * 4 + 4]
                    .copy_from_slice(&value.to_le_bytes());
            }
        }

        fn copy(&mut self, dst: usize, src: usize, bytes: usize) {
            self.mem.copy_within(src..src + bytes, dst);
        }
    }

    #[derive(Clone)]
    struct SenderOps {
        dev: Rc<RefCell<Dev>>,
    }

    impl PostOps for SenderOps {
        fn fill32(&mut self, dst: usize, value: u32, count: usize) -> Result<(), Error> {
            self.dev.borrow_mut().fill32(dst, value, count);
            Ok(())
        }
        fn copy(&mut self, dst: usize, src: usize, bytes: usize) -> Result<(), Error> {
            self.dev.borrow_mut().copy(dst, src, bytes);
            Ok(())
        }
    }

    struct SenderLink {
        dev: Rc<RefCell<Dev>>,
        wire: Rc<RefCell<Vec<Vec<u8>>>>,
    }

    impl Link for SenderLink {
        fn send(&mut self, ptr: usize, bytes: usize) -> Result<(), Error> {
            let dev = self.dev.borrow();
            self.wire
                .borrow_mut()
                .push(dev.mem[ptr..ptr + bytes].to_vec());
            Ok(())
        }
        fn recv(&mut self, _ptr: usize, _bytes: usize) -> Result<(), Error> {
            Ok(())
        }
    }

    struct Line {
        name: Rc<RefCell<Option<String>>>,
    }

    impl Stop for Line {
        fn stop(&self, name: &str) {
            *self.name.borrow_mut() = Some(name.to_owned());
        }
    }

    #[derive(Clone)]
    struct Seen {
        layer: u32,
        rows: usize,
        at: [usize; 3],
        bytes: [Vec<u8>; 3],
    }

    struct FollowerSim {
        dev: Rc<RefCell<Dev>>,
        wire: Rc<RefCell<Vec<Vec<u8>>>>,
        c: Config,
        line: Option<Rc<RefCell<Option<String>>>>,
        next: usize,
        seen: Vec<Seen>,
        heard: Option<String>,
    }

    impl FollowerSim {
        fn recv(&mut self, ptr: usize, bytes: usize) -> Result<(), Error> {
            let wire = self.wire.borrow();
            if self.next == wire.len() {
                self.heard = self
                    .line
                    .as_ref()
                    .and_then(|l| l.borrow().clone());
                return if self.heard.is_some() {
                    Err(Error::RankStopped)
                } else {
                    Err(Error::NothingSent)
                };
            }
            let m = &wire[self.next];
            self.next += 1;
            if m.len() != bytes {
                return Err(Error::SizeMismatch);
            }
            self.dev.borrow_mut().mem[ptr..ptr + bytes].copy_from_slice(m);
            Ok(())
        }

        fn read(&self, ptr: usize) -> Result<[u32; HEADER_WORDS], Error> {
            let dev = self.dev.borrow();
            let mut h = [0u32; HEADER_WORDS];
            for (i, w) in h.iter_mut().enumerate() {
                *w = u32::from_le_bytes(
                    dev.mem[ptr + i * 4..ptr + i * 4 + 4]
                        .try_into()
                        .expect("four bytes"),
                );
            }
            Ok(h)
        }

        fn run(&mut self, layer: u32, at: [usize; 3], rows: usize) -> Result<(), Error> {
            let c = self.c.clone();
            let mut bytes: [Vec<u8>; 3] = [Vec::new(), Vec::new(), Vec::new()];
            for (b, (p, n)) in bytes.iter_mut().zip(
                at.into_iter()
                    .zip([rows * c.top_k * 4, rows * c.latent * 2, rows * c.hidden * 2]),
            ) {
                *b = self.dev.borrow().mem[p..p + n].to_vec();
            }
            self.seen.push(Seen {
                layer,
                rows,
                at,
                bytes,
            });
            Ok(())
        }
    }

    impl Follower for FollowerSim {
        fn recv(&mut self, ptr: usize, bytes: usize) -> Result<(), Error> {
            FollowerSim::recv(self, ptr, bytes)
        }
        fn read(&mut self, ptr: usize) -> Result<[u32; HEADER_WORDS], Error> {
            FollowerSim::read(self, ptr)
        }
        fn run(&mut self, t: u32, at: [usize; 3], rows: usize) -> Result<(), Error> {
            FollowerSim::run(self, t, at, rows)
        }
    }

    const JOB: usize = 4 << 20;
    const LONG: usize = 1 << 20;

    struct Pair {
        c: Config,
        sender: Rc<RefCell<Dev>>,
        receiver: Rc<RefCell<Dev>>,
        wire: Rc<RefCell<Vec<Vec<u8>>>>,
        follower: FollowerSim,
    }

    impl Pair {
        fn init(c: Config) -> Pair {
            let send_bytes = JOB + first_bytes(&c) + payload_bytes(&c, MAX_ROWS);
            let receiver = Rc::new(RefCell::new(Dev::new(
                LONG + payload_bytes(&c, MAX_ROWS),
            )));
            let sender = Rc::new(RefCell::new(Dev::new(send_bytes)));
            let wire = Rc::new(RefCell::new(Vec::new()));
            let follower = FollowerSim {
                dev: Rc::new(RefCell::new(Dev::new(0))),
                wire: wire.clone(),
                c: c.clone(),
                line: None,
                next: 0,
                seen: Vec::new(),
                heard: None,
            };
            Pair {
                c,
                sender,
                receiver,
                wire,
                follower,
            }
        }

        /// Rank 0's rows for a job: bytes that differ by job, section and place.
        fn from(&self, k: usize, rows: usize) -> [usize; 3] {
            let c = &self.c;
            let at = [0usize, 1 << 20, 2 << 20];
            for ((a, n), s) in at
                .into_iter()
                .zip([rows * c.top_k * 4, rows * c.latent * 2, rows * c.hidden * 2])
                .zip(0..)
            {
                let mut dev = self.sender.borrow_mut();
                for i in 0..n {
                    dev.mem[a + i] =
                        (k.wrapping_mul(131) + s * 17 + i * 7 + i / 251) as u8;
                }
            }
            at
        }

        fn link(&self) -> SenderLink {
            SenderLink {
                dev: self.sender.clone(),
                wire: self.wire.clone(),
            }
        }

        fn post(
            &self,
            ids: &[u32],
            rows: usize,
            pass: Option<Pass>,
        ) -> Result<(), Error> {
            for (k, &id) in ids.iter().enumerate() {
                let mut o = SenderOps {
                    dev: self.sender.clone(),
                };
                let mut link = self.link();
                post(
                    &mut o,
                    &mut link,
                    &self.c,
                    pass,
                    None,
                    JOB,
                    self.from(k, rows),
                    id,
                    rows,
                )?;
            }
            Ok(())
        }

        fn follow(&mut self) -> Result<Count, Error> {
            let mut o = SenderOps {
                dev: self.sender.clone(),
            };
            let mut link = self.link();
            post_end(&mut o, &mut link, &self.c, JOB)?;
            self.follower.dev = self.receiver.clone();
            self.follower.next = 0;
            self.follower.seen.clear();
            self.follower.heard = None;
            let tables: Vec<Option<u32>> =
                (0..88).map(|i| (i % 2 == 1).then_some(i as u32)).collect();
            let n = follow(
                &mut self.follower,
                &self.c,
                &tables,
                Some(MTP_ID),
                0,
                LONG,
            )?;
            assert_eq!(self.wire.borrow().len(), self.follower.next);
            Ok(n)
        }
    }

    fn window(rows: usize, pass: bool) -> Result<Count, Error> {
        let c = super_config();
        let mut p = Pair::init(c);
        let ids: Vec<u32> = (0..40).map(|k| 2 * k + 1).collect();
        p.post(&ids, rows, if pass { Pass::of(&ids) } else { None })?;
        p.follow()
    }

    #[test]
    fn nemotron_tp_jobs_a_window_is_one_message_a_layer_and_one_header_read() {
        for rows in [1usize, 4, MAX_ROWS] {
            let long = usize::from(rows > SMALL_ROWS);
            let one = window(rows, false).unwrap();
            assert_eq!(
                Count {
                    jobs: 40,
                    messages: 40 * (1 + long) + 1,
                    reads: 41
                },
                one
            );
            let pass = window(rows, true).unwrap();
            assert_eq!(
                Count {
                    jobs: 40,
                    messages: 40 + long + 1,
                    reads: 2
                },
                pass
            );
        }
    }

    #[test]
    fn nemotron_tp_jobs_rank_1_runs_the_same_layers_rows_places_and_bytes_under_a_pass() {
        for rows in [1usize, 4, MAX_ROWS] {
            let c = super_config();
            let ids: Vec<u32> = (0..40).map(|k| 2 * k + 1).collect();
            let mut runs: [Pair; 2] = [Pair::init(c.clone()), Pair::init(c.clone())];
            for (i, pass) in [false, true].into_iter().enumerate() {
                runs[i].post(&ids, rows, if pass { Pass::of(&ids) } else { None })
                    .unwrap();
                runs[i].follow().unwrap();
            }
            let one = &runs[0].follower.seen;
            let pass = &runs[1].follower.seen;
            assert_eq!(ids.len(), pass.len());
            for (k, (&id, (a, b))) in ids.iter().zip(one.iter().zip(pass.iter())).enumerate() {
                assert_eq!(id, b.layer);
                assert_eq!(a.layer, b.layer);
                assert_eq!(rows, b.rows);
                assert_eq!(a.at, b.at);
                let want = Pair::init(c.clone());
                let src = want.from(k, rows);
                for ((x, y), s) in a.bytes.iter().zip(b.bytes.iter()).zip(src) {
                    assert_eq!(&want.sender.borrow().mem[s..s + x.len()], y.as_slice());
                    assert_eq!(x.as_slice(), y.as_slice());
                }
            }
        }
    }

    fn pass_wire(p: &mut Pair, ids: &[u32], rows: usize) -> Result<(), Error> {
        p.post(ids, rows, Pass::of(ids))?;
        let mut o = SenderOps {
            dev: p.sender.clone(),
        };
        let mut link = p.link();
        post_end(&mut o, &mut link, &p.c, JOB)
    }

    fn header_of(m: &[u8]) -> [u32; HEADER_WORDS] {
        let mut h = [0u32; HEADER_WORDS];
        for (i, w) in h.iter_mut().enumerate() {
            *w = u32::from_le_bytes(m[i * 4..i * 4 + 4].try_into().expect("four bytes"));
        }
        h
    }

    #[test]
    fn nemotron_tp_jobs_a_short_or_malformed_header_is_refused() {
        let c = super_config();
        let layers = 88usize;
        let ids: Vec<u32> = (0..40).map(|k| 2 * k + 1).collect();
        let mut p = Pair::init(c.clone());
        pass_wire(&mut p, &ids, 4).unwrap();
        let wire = p.wire.borrow();
        let good = header_of(&wire[0]);
        assert_eq!(
            Header::Pass {
                rows: 4,
                mask: match parse(&good, layers).unwrap() {
                    Header::Pass { mask, .. } => mask,
                    _ => panic!("expected pass"),
                }
            },
            parse(&good, layers).unwrap()
        );
        assert_eq!(
            Header::End,
            parse(&header_of(&wire[wire.len() - 1]), layers).unwrap()
        );
        assert_eq!(
            parse(&good[..HEADER_WORDS - 1], layers),
            Err(Error::BadJob)
        );
        let edits: [(usize, u32); 9] = [
            (0, 0x4a4f_4253),
            (0, 0),
            (1, 1),
            (2, 39),
            (2, 41),
            (3, 0),
            (3, 2 * 2048 + 1),
            (4, good[4] | 1),
            (6, good[6] | 1 << 24),
        ];
        for (at, value) in edits {
            let mut h = good;
            h[at] = value;
            assert_eq!(parse(&h, layers), Err(Error::BadJob));
        }
        let mut none = good;
        none[2] = 0;
        for m in &mut none[4..7] {
            *m = 0;
        }
        assert_eq!(parse(&none, layers), Err(Error::BadJob));
        assert_eq!(Pass::of(&[3, 3]), None);
        assert_eq!(Pass::of(&[5, 1]), None);
        assert_eq!(Pass::of(&[96]), None);
        assert_eq!(Pass::of(&[]), None);
        drop(wire);
        let mut q = Pair::init(c);
        pass_wire(&mut q, &[1, 2, 3], 1).unwrap();
        q.follower.dev = q.receiver.clone();
        q.follower.next = 0;
        q.follower.seen.clear();
        let tables: Vec<Option<u32>> = (0..88).map(|i| (i % 2 == 1).then_some(i as u32)).collect();
        let got = follow(&mut q.follower, &q.c, &tables, None, 0, LONG);
        assert_eq!(got, Err(Error::BadJob));
        assert_eq!(q.follower.next, 1);
        assert!(q.follower.seen.is_empty());
    }

    #[test]
    fn nemotron_tp_jobs_prompt_jobs_and_the_mtp_head_keep_a_header_each_as_before_passes() {
        let c = super_config_max_rows();
        for rows in [1usize, 7, MAX_ROWS] {
            let mut p = Pair::init(c.clone());
            let pass = Pass::of(&(0..40).map(|k| 2 * k + 1).collect::<Vec<_>>()).unwrap();
            p.post(&[3], rows, None).unwrap();
            p.post(&[MTP_ID], rows, Some(pass)).unwrap();
            let long = rows > SMALL_ROWS;
            assert_eq!(
                p.wire.borrow().len(),
                if long { 4 } else { 2 }
            );
            for (k, id) in [3u32, MTP_ID].into_iter().enumerate() {
                let wire = p.wire.borrow();
                let at = k * if long { 2 } else { 1 };
                let first = &wire[at];
                assert_eq!(first_bytes(&c), first.len());
                assert_eq!(
                    &header_of(first)[0..4],
                    &[0x4a4f_4253, 1, id, rows as u32]
                );
                if long {
                    assert_eq!(payload_bytes(&c, rows), wire[at + 1].len());
                }
                let rows_msg = if long { &wire[at + 1] } else { &first[64..] };
                let want = Pair::init(c.clone());
                let src = want.from(0, rows);
                assert_eq!(
                    &want.sender.borrow().mem[src[0]..src[0] + rows * c.top_k * 4],
                    &rows_msg[0..rows * c.top_k * 4]
                );
            }
            let n = p.follow().unwrap();
            assert_eq!(
                n,
                Count {
                    jobs: 2,
                    messages: if long { 5 } else { 3 },
                    reads: 3
                }
            );
            assert_eq!(PASS_ROWS, 4096);
            assert_eq!(p.follower.seen[1].layer, MTP_ID);
        }
    }

    #[test]
    fn nemotron_tp_jobs_a_job_outside_the_pass_s_layers_takes_its_own_header() {
        let c = super_config();
        let mut p = Pair::init(c);
        let ids: Vec<u32> = (0..40).map(|k| 2 * k + 1).collect();
        let pass = Pass::of(&ids[0..3]).unwrap();
        p.post(&ids[0..3], 4, Some(pass)).unwrap();
        p.post(&[7], 4, Some(pass)).unwrap();
        let n = p.follow().unwrap();
        assert_eq!(
            n,
            Count {
                jobs: 4,
                messages: 3 + 1 + 2 + 1,
                reads: 3
            }
        );
        for (s, id) in p.follower.seen.iter().zip([1u32, 3, 5, 7]) {
            assert_eq!(s.layer, id);
        }
    }

    fn fail_window(p: &mut Pair, line: &Line, rows: usize, fail: usize, back: usize) -> Result<(), Error> {
        let ids: Vec<u32> = (0..40).map(|k| 2 * k + 1).collect();
        let pass = Pass::of(&ids).unwrap();
        let mut flight = Flight {
            jobs: pass.jobs,
            ..Flight::default()
        };
        for (k, &id) in ids[..fail].iter().enumerate() {
            let mut o = SenderOps {
                dev: p.sender.clone(),
            };
            let mut link = p.link();
            post(
                &mut o,
                &mut link,
                &p.c,
                Some(pass),
                Some(&mut flight),
                JOB,
                p.from(k, rows),
                id,
                rows,
            )?;
            if k < back {
                let mut link = p.link();
                collect(&mut link, Some(&mut flight), 0, 0)?;
            }
        }
        settle(flight, false, "CudaLaunchFailed", line);
        if line.name.borrow().is_none() {
            let mut o = SenderOps {
                dev: p.sender.clone(),
            };
            let mut link = p.link();
            post_end(&mut o, &mut link, &p.c, JOB)?;
        }
        p.follower.dev = p.receiver.clone();
        p.follower.next = 0;
        p.follower.seen.clear();
        p.follower.heard = None;
        p.follower.line = Some(line.name.clone());
        Ok(())
    }

    #[test]
    fn nemotron_tp_jobs_a_window_failing_inside_its_jobs_stops_both_ranks_by_its_name_nothing_misread() {
        for rows in [1usize, 4] {
            for [f, b] in [[1usize, 1], [17, 17], [39, 39], [40, 39]] {
                let c = super_config();
                let mut p = Pair::init(c.clone());
                let line = Line {
                    name: Rc::new(RefCell::new(None)),
                };
                fail_window(&mut p, &line, rows, f, b).unwrap();
                let tables: Vec<Option<u32>> =
                    (0..88).map(|i| (i % 2 == 1).then_some(i as u32)).collect();
                let got = follow(
                    &mut p.follower,
                    &p.c,
                    &tables,
                    Some(MTP_ID),
                    0,
                    LONG,
                );
                assert_eq!(got, Err(Error::RankStopped));
                assert_eq!(
                    line.name.borrow().as_deref(),
                    Some("CudaLaunchFailed")
                );
                assert_eq!(p.follower.heard.as_deref(), Some("CudaLaunchFailed"));
                assert_eq!(p.wire.borrow().len(), p.follower.next);
                assert_eq!(p.follower.seen.len(), f);
                let want = Pair::init(c);
                for (k, (s, id)) in p
                    .follower
                    .seen
                    .iter()
                    .zip((0..40).map(|x| 2 * x + 1).take(f))
                    .enumerate()
                {
                    assert_eq!(s.layer, id as u32);
                    for (got_bytes, src) in s.bytes.iter().zip(want.from(k, rows)) {
                        assert_eq!(
                            &want.sender.borrow().mem[src..src + got_bytes.len()],
                            got_bytes.as_slice()
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn nemotron_tp_jobs_a_window_failing_before_its_first_job_after_its_last_reply_or_while_captured_stops_no_rank() {
        for [f, b] in [[0usize, 0], [40, 40]] {
            let c = super_config();
            let mut p = Pair::init(c);
            let line = Line {
                name: Rc::new(RefCell::new(None)),
            };
            fail_window(&mut p, &line, 4, f, b).unwrap();
            assert_eq!(*line.name.borrow(), None);
            let tables: Vec<Option<u32>> =
                (0..88).map(|i| (i % 2 == 1).then_some(i as u32)).collect();
            let n = follow(
                &mut p.follower,
                &p.c,
                &tables,
                Some(MTP_ID),
                0,
                LONG,
            )
            .unwrap();
            assert_eq!(n.jobs, f);
        }
        let line = Line {
            name: Rc::new(RefCell::new(None)),
        };
        settle(
            Flight {
                jobs: 40,
                sent: 3,
                received: 2,
            },
            true,
            "CudaLaunchFailed",
            &line,
        );
        assert_eq!(*line.name.borrow(), None);
        settle(
            Flight {
                sent: 1,
                ..Flight::default()
            },
            false,
            "CudaLaunchFailed",
            &line,
        );
        assert_eq!(
            line.name.borrow().as_deref(),
            Some("CudaLaunchFailed")
        );
    }
}
