//! The ranks' TCP link: rank 0 listens, the others connect once, every rank's
//! hello is checked, then rank 0 commands.
//!
//! Port of `zig/src/hip/comm/link.zig` (342 lines). The sockets are libc fds
//! as upstream's are; the key proof rides `tensorfold_core::rank_auth`.

use crate::agree::{self, Fault, Field, Identity};
use crate::policy::Policy;
use std::fmt;
use std::io;
use tensorfold_core::rank_auth::{self, AuthError, Purpose, Secret};

/// Upstream: `link.zig:13  pub const Error`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    SocketFailed,
    BindFailed,
    ConnectFailed,
    LinkClosed,
    BadRank,
    RanksDiffer,
    RankAuthWrongKey,
    RankAuthPeerHasKey,
    RankAuthPeerHasNoKey,
    RankAuthKeyRequired,
    RankAuthClosed,
    RankAuthTimeout,
    RankAuthNotARank,
    RankAuthBadClaim,
    NoRandom,
    SecretUnreadable,
    SecretNotAFile,
    SecretNotPrivate,
    SecretTooShort,
    SecretTooLong,
}

impl From<AuthError> for Error {
    fn from(e: AuthError) -> Self {
        match e {
            AuthError::RankAuthTimeout => Error::RankAuthTimeout,
            AuthError::RankAuthClosed => Error::RankAuthClosed,
            AuthError::RankAuthNotARank => Error::RankAuthNotARank,
            AuthError::RankAuthBadClaim => Error::RankAuthBadClaim,
            AuthError::RankAuthWrongKey => Error::RankAuthWrongKey,
            AuthError::RankAuthPeerHasKey => Error::RankAuthPeerHasKey,
            AuthError::RankAuthPeerHasNoKey => Error::RankAuthPeerHasNoKey,
            AuthError::RankAuthKeyRequired => Error::RankAuthKeyRequired,
            AuthError::NoRandom => Error::NoRandom,
            AuthError::SecretUnreadable => Error::SecretUnreadable,
            AuthError::SecretNotAFile => Error::SecretNotAFile,
            AuthError::SecretNotPrivate => Error::SecretNotPrivate,
            AuthError::SecretTooShort => Error::SecretTooShort,
            AuthError::SecretTooLong => Error::SecretTooLong,
        }
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Error::SocketFailed => "SocketFailed",
            Error::BindFailed => "BindFailed",
            Error::ConnectFailed => "ConnectFailed",
            Error::LinkClosed => "LinkClosed",
            Error::BadRank => "BadRank",
            Error::RanksDiffer => "RanksDiffer",
            Error::RankAuthWrongKey => "RankAuthWrongKey",
            Error::RankAuthPeerHasKey => "RankAuthPeerHasKey",
            Error::RankAuthPeerHasNoKey => "RankAuthPeerHasNoKey",
            Error::RankAuthKeyRequired => "RankAuthKeyRequired",
            Error::RankAuthClosed => "RankAuthClosed",
            Error::RankAuthTimeout => "RankAuthTimeout",
            Error::RankAuthNotARank => "RankAuthNotARank",
            Error::RankAuthBadClaim => "RankAuthBadClaim",
            Error::NoRandom => "NoRandom",
            Error::SecretUnreadable => "SecretUnreadable",
            Error::SecretNotAFile => "SecretNotAFile",
            Error::SecretNotPrivate => "SecretNotPrivate",
            Error::SecretTooShort => "SecretTooShort",
            Error::SecretTooLong => "SecretTooLong",
        })
    }
}

impl std::error::Error for Error {}

/// Upstream: `link.zig:22  pub const max_world`.
pub const MAX_WORLD: usize = 16;

/// The hello's first word, and its layout's version: a rank of another build
/// is refused before its fields are read.
const MAGIC: u32 = 0x4c48_4654;
const LAYOUT: u32 = 2;

/// Milliseconds rank 0 keeps telling late ranks that the group was refused
/// before it gives up on them.
const LINGER_MS: u64 = 5000;

/// Milliseconds a rank waits for rank 0's side of the key proof: rank 0 may
/// be busy with other connections.
const PROOF_MS: u64 = 600_000;

/// What a rank says when it joins: its place, its GPU and RCCL, and what it
/// runs.
///
/// Upstream: `link.zig:35  pub const Hello`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Hello {
    pub magic: u32,
    pub layout: u32,
    pub rank: u32,
    pub world: u32,
    pub gpu: u32,
    pub rccl: u32,
    pub ident: Identity,
}

impl Default for Hello {
    fn default() -> Hello {
        Hello {
            magic: MAGIC,
            layout: LAYOUT,
            rank: 0,
            world: 0,
            gpu: 0,
            rccl: 0,
            ident: Identity::default(),
        }
    }
}

impl Hello {
    fn to_bytes(self) -> [u8; 120] {
        let mut b = [0u8; 120];
        b[0..4].copy_from_slice(&self.magic.to_le_bytes());
        b[4..8].copy_from_slice(&self.layout.to_le_bytes());
        b[8..12].copy_from_slice(&self.rank.to_le_bytes());
        b[12..16].copy_from_slice(&self.world.to_le_bytes());
        b[16..20].copy_from_slice(&self.gpu.to_le_bytes());
        b[20..24].copy_from_slice(&self.rccl.to_le_bytes());
        b[24..56].copy_from_slice(&self.ident.program);
        b[56..88].copy_from_slice(&self.ident.config);
        b[88..120].copy_from_slice(&self.ident.weights);
        b
    }

    fn from_bytes(b: &[u8; 120]) -> Hello {
        let mut ident = Identity::default();
        ident.program.copy_from_slice(&b[24..56]);
        ident.config.copy_from_slice(&b[56..88]);
        ident.weights.copy_from_slice(&b[88..120]);
        Hello {
            magic: u32::from_le_bytes(b[0..4].try_into().expect("4")),
            layout: u32::from_le_bytes(b[4..8].try_into().expect("4")),
            rank: u32::from_le_bytes(b[8..12].try_into().expect("4")),
            world: u32::from_le_bytes(b[12..16].try_into().expect("4")),
            gpu: u32::from_le_bytes(b[16..20].try_into().expect("4")),
            rccl: u32::from_le_bytes(b[20..24].try_into().expect("4")),
            ident,
        }
    }
}

/// Rank 0's answer to a hello: `field` 0 when the group formed, else the
/// differing field + 1 and its rank.
///
/// Upstream: `link.zig:46  const Answer`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Answer {
    magic: u32,
    field: u32,
    rank: u32,
    pad: u32,
}

impl Answer {
    fn new() -> Answer {
        Answer {
            magic: MAGIC,
            field: 0,
            rank: 0,
            pad: 0,
        }
    }

    fn to_bytes(self) -> [u8; 16] {
        let mut b = [0u8; 16];
        b[0..4].copy_from_slice(&self.magic.to_le_bytes());
        b[4..8].copy_from_slice(&self.field.to_le_bytes());
        b[8..12].copy_from_slice(&self.rank.to_le_bytes());
        b[12..16].copy_from_slice(&self.pad.to_le_bytes());
        b
    }

    fn from_bytes(b: &[u8; 16]) -> Answer {
        Answer {
            magic: u32::from_le_bytes(b[0..4].try_into().expect("4")),
            field: u32::from_le_bytes(b[4..8].try_into().expect("4")),
            rank: u32::from_le_bytes(b[8..12].try_into().expect("4")),
            pad: u32::from_le_bytes(b[12..16].try_into().expect("4")),
        }
    }
}

/// ncclUniqueId: the opaque 128 bytes rank 0 makes and every rank passes to
/// its init.
///
/// Upstream: `rccl.zig:8  pub const UniqueId`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UniqueId {
    pub internal: [u8; 128],
}

impl Default for UniqueId {
    fn default() -> UniqueId {
        UniqueId { internal: [0; 128] }
    }
}

/// The first field where `h` differs from rank 0's `lead`, given the ranks
/// already `taken`; null when it may join.
///
/// Upstream: `link.zig:49  pub fn differs`.
pub fn differs(lead: Hello, h: Hello, taken: &[bool]) -> Option<Field> {
    if h.magic != MAGIC || h.layout != LAYOUT {
        return Some(Field::Layout);
    }
    if h.world != lead.world {
        return Some(Field::World);
    }
    if h.rank == 0 || h.rank >= lead.world || taken.get(h.rank as usize).copied().unwrap_or(true) {
        return Some(Field::Rank);
    }
    if h.gpu != lead.gpu {
        return Some(Field::Gpu);
    }
    if h.rccl != lead.rccl {
        return Some(Field::Rccl);
    }
    if h.ident.program != lead.ident.program {
        return Some(Field::Program);
    }
    if h.ident.config != lead.ident.config {
        return Some(Field::Config);
    }
    if h.ident.weights != lead.ident.weights {
        return Some(Field::Weights);
    }
    None
}

/// The result of opening a link (upstream's anonymous return struct).
///
/// Upstream: `link.zig:77  Error!struct { Link, rccl.UniqueId, [Policy.word_count]u32 }`.
#[derive(Debug)]
pub struct Opened {
    pub link: Link,
    pub id: UniqueId,
    pub policy: [u32; Policy::WORD_COUNT],
}

/// The ranks' TCP link (upstream `Link`).
///
/// Upstream: `link.zig:61  pub const Link`.
pub struct Link {
    pub rank: usize,
    pub world: usize,
    /// Rank 0: the follower of rank r + 1 at index r. A follower: rank 0's
    /// socket at index 0.
    pub fds: [libc::c_int; MAX_WORLD - 1],
}

impl fmt::Debug for Link {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Link")
            .field("rank", &self.rank)
            .field("world", &self.world)
            .finish()
    }
}

impl Link {
    /// Rank 0 listens on `host:port`, answers once every proven hello matches
    /// its own; `fault` names one that does not.
    ///
    /// Upstream: `link.zig:68  pub fn open`.
    #[allow(clippy::too_many_arguments)]
    pub fn open(
        host: &str,
        port: u16,
        id: UniqueId,
        hello: Hello,
        policy: [u32; Policy::WORD_COUNT],
        fault: &mut Fault,
        secret: &Secret,
    ) -> Result<Opened, Error> {
        Self::open_with_budget(host, port, id, hello, policy, fault, secret, PROOF_MS)
    }

    /// `open` with a shorter formation budget for host tests; production keeps
    /// `proof_ms`.
    ///
    /// Upstream: `link.zig:82  pub fn openWithBudget`.
    #[allow(clippy::too_many_arguments)]
    pub fn open_with_budget(
        host: &str,
        port: u16,
        id: UniqueId,
        hello: Hello,
        policy: [u32; Policy::WORD_COUNT],
        fault: &mut Fault,
        secret: &Secret,
        formation_ms: u64,
    ) -> Result<Opened, Error> {
        let rank = hello.rank;
        let world = hello.world;
        if world < 2 || world > MAX_WORLD as u32 || rank >= world {
            return Err(Error::BadRank);
        }
        let ip = host
            .parse::<std::net::Ipv4Addr>()
            .map_err(|_| Error::ConnectFailed)?;
        let addr = sockaddr_in(ip, port);
        let mut link = Link {
            rank: rank as usize,
            world: world as usize,
            fds: [-1; MAX_WORLD - 1],
        };
        if rank == 0 {
            link.lead(&addr, hello, fault, secret, formation_ms)?;
            let answer = Answer::new().to_bytes();
            for fd in link.fds[0..link.world - 1].iter().copied() {
                write_all(fd, &answer)?;
                write_all(fd, &id.internal)?;
                let mut words = [0u8; Policy::WORD_COUNT * 4];
                for (i, w) in policy.iter().enumerate() {
                    words[i * 4..][..4].copy_from_slice(&w.to_le_bytes());
                }
                write_all(fd, &words)?;
            }
            return Ok(Opened { link, id, policy });
        }
        let mut tries: usize = 0;
        loop {
            let fd = socket()?;
            if connect(fd, &addr) {
                link.fds[0] = fd;
                break;
            }
            unsafe { libc::close(fd) };
            if tries >= 6000 {
                return Err(Error::ConnectFailed);
            }
            tries += 1;
            std::thread::sleep(std::time::Duration::from_millis(100));
        }
        let result = (|| -> Result<Opened, Error> {
            rank_auth::connect(
                fd_follower(&link),
                secret,
                Purpose::Rocm,
                rank,
                world,
                PROOF_MS,
            )?;
            write_all(fd_follower(&link), &hello.to_bytes())?;
            let mut ab = [0u8; 16];
            read_all(fd_follower(&link), &mut ab)?;
            let answer = Answer::from_bytes(&ab);
            if answer.magic != MAGIC {
                *fault = Fault {
                    field: Field::Layout,
                    rank: 0,
                };
                return Err(Error::RanksDiffer);
            }
            if answer.field != 0 {
                let field = match answer.field {
                    1 => Field::Layout,
                    2 => Field::World,
                    3 => Field::Rank,
                    4 => Field::Gpu,
                    5 => Field::Rccl,
                    6 => Field::Program,
                    7 => Field::Config,
                    8 => Field::Weights,
                    _ => Field::Layout,
                };
                *fault = Fault {
                    field,
                    rank: answer.rank,
                };
                return Err(Error::RanksDiffer);
            }
            let mut got = UniqueId::default();
            read_all(fd_follower(&link), &mut got.internal)?;
            let mut wb = [0u8; Policy::WORD_COUNT * 4];
            read_all(fd_follower(&link), &mut wb)?;
            let mut theirs = [0u32; Policy::WORD_COUNT];
            for (i, w) in theirs.iter_mut().enumerate() {
                *w = u32::from_le_bytes(wb[i * 4..][..4].try_into().expect("4"));
            }
            Ok(Opened {
                link: Link {
                    rank: rank as usize,
                    world: world as usize,
                    fds: link.fds,
                },
                id: got,
                policy: theirs,
            })
        })();
        if result.is_err() {
            let fd = link.fds[0];
            if fd >= 0 {
                unsafe { libc::close(fd) };
            }
        }
        result
    }

    /// Rank 0 takes every hello; at the first that differs, every rank in (and
    /// any arriving soon after) is told.
    ///
    /// Upstream: `link.zig:145  fn lead`.
    fn lead(
        &mut self,
        addr: &libc::sockaddr_in,
        hello: Hello,
        fault: &mut Fault,
        secret: &Secret,
        formation_ms: u64,
    ) -> Result<(), Error> {
        let server = socket()?;
        let close_server = || unsafe {
            libc::close(server);
        };
        let one: libc::c_int = 1;
        if unsafe {
            libc::setsockopt(
                server,
                libc::SOL_SOCKET,
                libc::SO_REUSEADDR,
                (&one as *const libc::c_int).cast(),
                std::mem::size_of::<libc::c_int>() as libc::socklen_t,
            )
        } != 0
        {
            close_server();
            return Err(Error::SocketFailed);
        }
        let addr_len = std::mem::size_of::<libc::sockaddr_in>() as libc::socklen_t;
        if unsafe { libc::bind(server, (addr as *const libc::sockaddr_in).cast(), addr_len) } != 0 {
            close_server();
            return Err(Error::BindFailed);
        }
        if unsafe { libc::listen(server, 16) } != 0 {
            close_server();
            return Err(Error::BindFailed);
        }
        let formation_until = rank_auth::now_ms().saturating_add(formation_ms);
        let mut taken = [false; MAX_WORLD];
        taken[0] = true;
        let mut refused: Option<Fault> = None;
        let mut arrived: usize = 0;
        let mut linger_until: u64 = 0;
        while arrived < self.world - 1 {
            let left = formation_until.saturating_sub(rank_auth::now_ms());
            if left == 0 {
                if refused.is_some() {
                    break;
                }
                let world = self.world;
                for r in 1..world {
                    if taken[r] && self.fds[r - 1] >= 0 {
                        unsafe { libc::close(self.fds[r - 1]) };
                        self.fds[r - 1] = -1;
                    }
                }
                close_server();
                return Err(Error::LinkClosed);
            }
            let wait: i32 = left.min(if refused.is_none() {
                i32::MAX as u64
            } else {
                linger_until
                    .saturating_sub(rank_auth::now_ms())
                    .min(LINGER_MS)
            }) as i32;
            let maybe_fd = accept(server, wait)?;
            let Some(fd) = maybe_fd else {
                if refused.is_some() {
                    break;
                }
                let world = self.world;
                for r in 1..world {
                    if taken[r] && self.fds[r - 1] >= 0 {
                        unsafe { libc::close(self.fds[r - 1]) };
                        self.fds[r - 1] = -1;
                    }
                }
                close_server();
                return Err(Error::LinkClosed);
            };
            // a connection that proves no key takes no place and hears no
            // answer: it is closed and the wait goes on
            let left_ms = formation_until.saturating_sub(rank_auth::now_ms());
            let who = match rank_auth::accept(fd, secret, &[Purpose::Rocm], left_ms) {
                Ok(w) => w,
                Err(e) => {
                    let at = rank_auth::peer_text(fd);
                    let why = rank_auth::explain(&e).unwrap_or_else(|| e.to_string());
                    eprintln!(
                        "hip: a connection from {at} to the ranks' link proved no key and is ignored: {why}"
                    );
                    unsafe { libc::close(fd) };
                    continue;
                }
            };
            arrived += 1;
            let mut h = Hello::default();
            // upcast to the generic helper's world by slicing the array
            let field = match read_hello(fd, &mut h, formation_until) {
                Ok(()) => {
                    if h.rank != who.rank || h.world != who.world {
                        Some(Field::Rank)
                    } else {
                        differs(hello, h, &taken[..self.world])
                    }
                }
                Err(_) => Some(Field::Layout),
            };
            if refused.is_none() {
                if let Some(f) = field {
                    refused = Some(Fault {
                        field: f,
                        rank: h.rank,
                    });
                    linger_until = rank_auth::now_ms().saturating_add(LINGER_MS);
                    let r = refused.expect("just set");
                    for rank in 1..self.world {
                        if taken[rank] && self.fds[rank - 1] >= 0 {
                            tell(self.fds[rank - 1], r);
                            self.fds[rank - 1] = -1;
                        }
                    }
                } else {
                    taken[h.rank as usize] = true;
                    self.fds[h.rank as usize - 1] = fd;
                    continue;
                }
            }
            tell(fd, refused.expect("refused"));
        }
        close_server();
        if let Some(f) = refused {
            *fault = f;
            return Err(Error::RanksDiffer);
        }
        Ok(())
    }

    /// Upstream: `link.zig:215  pub fn close`.
    pub fn close(&mut self) {
        let n = if self.rank == 0 {
            self.world.saturating_sub(1)
        } else {
            1
        };
        for fd in &mut self.fds[..n] {
            if *fd >= 0 {
                unsafe { libc::close(*fd) };
                *fd = -1;
            }
        }
    }

    /// Rank 0: `words` to every follower, behind their count.
    ///
    /// Upstream: `link.zig:221  pub fn send`.
    pub fn send(&self, words: &[u32]) -> Result<(), Error> {
        let n: u32 = words.len() as u32;
        for fd in &self.fds[..self.world - 1] {
            write_all(*fd, &n.to_le_bytes())?;
            let mut bytes = Vec::with_capacity(words.len() * 4);
            for w in words {
                bytes.extend_from_slice(&w.to_le_bytes());
            }
            write_all(*fd, &bytes)?;
        }
        Ok(())
    }

    /// A follower: rank 0's next message, appended to `out` (cleared first).
    ///
    /// Upstream: `link.zig:230  pub fn recv`.
    pub fn recv(&self, out: &mut Vec<u32>) -> Result<(), Error> {
        let mut nb = [0u8; 4];
        read_all(self.fds[0], &mut nb)?;
        let n = u32::from_le_bytes(nb) as usize;
        out.clear();
        out.resize(n, 0);
        let mut bytes = vec![0u8; n * 4];
        read_all(self.fds[0], &mut bytes)?;
        for (i, w) in out.iter_mut().enumerate() {
            *w = u32::from_le_bytes(bytes[i * 4..][..4].try_into().expect("4"));
        }
        Ok(())
    }

    /// A startup step: each follower's outcome to rank 0, rank 0's verdict to
    /// all; a rank whose link closed refuses.
    ///
    /// Upstream: `link.zig:239  pub fn agree`.
    pub fn agree(&self, mine: agree::Step, how: agree::How) -> Result<agree::Verdict, Error> {
        if self.rank != 0 {
            write_all(self.fds[0], &step_bytes(&mine))?;
            let mut vb = [0u8; 128];
            read_all(self.fds[0], &mut vb)?;
            return Ok(verdict_from_bytes(&vb));
        }
        let mut steps = vec![agree::Step::default(); self.world];
        steps[0] = mine;
        for r in 1..self.world {
            let mut sb = [0u8; 120];
            match read_all(self.fds[r - 1], &mut sb) {
                Ok(()) => steps[r] = step_from_bytes(&sb),
                Err(_) => steps[r] = agree::Step::refuse(b"its link to rank 0 closed"),
            }
        }
        let v = agree::combine(&steps, how);
        let vb = verdict_bytes(&v);
        for fd in &self.fds[..self.world - 1] {
            let _ = write_all(*fd, &vb);
        }
        Ok(v)
    }
}

fn fd_follower(link: &Link) -> libc::c_int {
    link.fds[0]
}

fn step_bytes(s: &agree::Step) -> [u8; 120] {
    let mut b = [0u8; 120];
    b[0..4].copy_from_slice(&s.refused.to_le_bytes());
    b[4..8].copy_from_slice(&s.len.to_le_bytes());
    b[8..16].copy_from_slice(&s.values[0].to_le_bytes());
    b[16..24].copy_from_slice(&s.values[1].to_le_bytes());
    b[24..120].copy_from_slice(&s.why);
    b
}

fn step_from_bytes(b: &[u8; 120]) -> agree::Step {
    let mut why = [0u8; 96];
    why.copy_from_slice(&b[24..120]);
    agree::Step {
        refused: u32::from_le_bytes(b[0..4].try_into().expect("4")),
        len: u32::from_le_bytes(b[4..8].try_into().expect("4")),
        values: [
            u64::from_le_bytes(b[8..16].try_into().expect("8")),
            u64::from_le_bytes(b[16..24].try_into().expect("8")),
        ],
        why,
    }
}

fn verdict_bytes(v: &agree::Verdict) -> [u8; 128] {
    let mut b = [0u8; 128];
    b[0..4].copy_from_slice(&v.refused.to_le_bytes());
    b[4..8].copy_from_slice(&v.rank.to_le_bytes());
    b[8..16].copy_from_slice(&v.values[0].to_le_bytes());
    b[16..24].copy_from_slice(&v.values[1].to_le_bytes());
    b[24..28].copy_from_slice(&v.len.to_le_bytes());
    b[28..32].copy_from_slice(&v.pad.to_le_bytes());
    b[32..128].copy_from_slice(&v.why);
    b
}

fn verdict_from_bytes(b: &[u8; 128]) -> agree::Verdict {
    let mut why = [0u8; 96];
    why.copy_from_slice(&b[32..128]);
    agree::Verdict {
        refused: u32::from_le_bytes(b[0..4].try_into().expect("4")),
        rank: u32::from_le_bytes(b[4..8].try_into().expect("4")),
        values: [
            u64::from_le_bytes(b[8..16].try_into().expect("8")),
            u64::from_le_bytes(b[16..24].try_into().expect("8")),
        ],
        len: u32::from_le_bytes(b[24..28].try_into().expect("4")),
        pad: u32::from_le_bytes(b[28..32].try_into().expect("4")),
        why,
    }
}

/// A proven rank's hello, its layout checked before the rest is read; a rank
/// that stalls is not waited on.
///
/// Upstream: `link.zig:258  fn readHello`.
fn read_hello(fd: libc::c_int, h: &mut Hello, formation_until: u64) -> Result<(), Error> {
    let until = (rank_auth::now_ms().saturating_add(rank_auth::BUDGET_MS)).min(formation_until);
    let mut bytes = [0u8; 120];
    read_before(fd, &mut bytes[0..8], until)?;
    let head = &bytes[0..8];
    if u32::from_le_bytes(head[0..4].try_into().expect("4")) != MAGIC
        || u32::from_le_bytes(head[4..8].try_into().expect("4")) != LAYOUT
    {
        *h = Hello::from_bytes(&bytes);
        return Ok(());
    }
    read_before(fd, &mut bytes[8..], until)?;
    *h = Hello::from_bytes(&bytes);
    Ok(())
}

/// Fills `bytes` before `until` (auth.nowMs's clock); a peer that sends too
/// little in time counts as gone.
///
/// Upstream: `link.zig:267  fn readBefore`.
fn read_before(fd: libc::c_int, bytes: &mut [u8], until: u64) -> Result<(), Error> {
    let mut at = 0usize;
    while at < bytes.len() {
        let left = until.saturating_sub(rank_auth::now_ms());
        if left == 0 {
            return Err(Error::LinkClosed);
        }
        let mut fds = [libc::pollfd {
            fd,
            events: libc::POLLIN,
            revents: 0,
        }];
        // upstream casts left (milliseconds) straight to poll's timeout
        let n = unsafe { libc::poll(fds.as_mut_ptr(), 1, left as libc::c_int) };
        if n <= 0 {
            return Err(Error::LinkClosed);
        }
        let rc = unsafe { libc::read(fd, bytes[at..].as_mut_ptr().cast(), bytes.len() - at) };
        if rc < 0 {
            if io::Error::last_os_error().raw_os_error() == Some(libc::EINTR) {
                continue;
            }
            return Err(Error::LinkClosed);
        }
        if rc == 0 {
            return Err(Error::LinkClosed);
        }
        at += rc as usize;
    }
    Ok(())
}

/// Tells a rank that the group was refused, and why; it may already be gone.
///
/// Upstream: `link.zig:286  fn tell`.
fn tell(fd: libc::c_int, f: Fault) {
    let answer = Answer {
        magic: MAGIC,
        field: f.field as u32 + 1,
        rank: f.rank,
        pad: 0,
    };
    let _ = write_all(fd, &answer.to_bytes());
    unsafe { libc::close(fd) };
}

/// The next rank to connect, or null when none came within `ms`.
///
/// Upstream: `link.zig:292  fn accept`.
fn accept(server: libc::c_int, ms: i32) -> Result<Option<libc::c_int>, Error> {
    let mut fds = [libc::pollfd {
        fd: server,
        events: libc::POLLIN,
        revents: 0,
    }];
    loop {
        let n = unsafe { libc::poll(fds.as_mut_ptr(), 1, ms) };
        if n < 0 {
            if io::Error::last_os_error().raw_os_error() == Some(libc::EINTR) {
                continue;
            }
            return Err(Error::SocketFailed);
        }
        if n == 0 {
            return Ok(None);
        }
        break;
    }
    let rc = unsafe { libc::accept(server, std::ptr::null_mut(), std::ptr::null_mut()) };
    if rc < 0 {
        return Err(Error::SocketFailed);
    }
    Ok(Some(rc))
}

fn sockaddr_in(ip: std::net::Ipv4Addr, port: u16) -> libc::sockaddr_in {
    let mut addr: libc::sockaddr_in = unsafe { std::mem::zeroed() };
    addr.sin_family = libc::AF_INET as libc::sa_family_t;
    addr.sin_port = port.to_be();
    addr.sin_addr = libc::in_addr {
        s_addr: u32::from_ne_bytes(ip.octets()),
    };
    addr
}

fn socket() -> Result<libc::c_int, Error> {
    let rc = unsafe { libc::socket(libc::AF_INET, libc::SOCK_STREAM, 0) };
    if rc < 0 {
        return Err(Error::SocketFailed);
    }
    let one: libc::c_int = 1;
    unsafe {
        libc::setsockopt(
            rc,
            libc::IPPROTO_TCP,
            libc::TCP_NODELAY,
            (&one as *const libc::c_int).cast(),
            std::mem::size_of::<libc::c_int>() as libc::socklen_t,
        );
    }
    #[cfg(target_os = "macos")]
    unsafe {
        libc::setsockopt(
            rc,
            libc::SOL_SOCKET,
            libc::SO_NOSIGPIPE,
            (&one as *const libc::c_int).cast(),
            std::mem::size_of::<libc::c_int>() as libc::socklen_t,
        );
    }
    Ok(rc)
}

fn connect(fd: libc::c_int, addr: &libc::sockaddr_in) -> bool {
    unsafe {
        libc::connect(
            fd,
            (addr as *const libc::sockaddr_in).cast(),
            std::mem::size_of::<libc::sockaddr_in>() as libc::socklen_t,
        ) == 0
    }
}

fn write_all(fd: libc::c_int, bytes: &[u8]) -> Result<(), Error> {
    let mut at = 0usize;
    while at < bytes.len() {
        let flags = if cfg!(any(target_os = "linux", target_os = "android")) {
            libc::MSG_NOSIGNAL
        } else {
            0
        };
        let rc = unsafe { libc::send(fd, bytes[at..].as_ptr().cast(), bytes.len() - at, flags) };
        if rc < 0 {
            if io::Error::last_os_error().raw_os_error() == Some(libc::EINTR) {
                continue;
            }
            return Err(Error::LinkClosed);
        }
        if rc == 0 {
            return Err(Error::LinkClosed);
        }
        at += rc as usize;
    }
    Ok(())
}

fn read_all(fd: libc::c_int, bytes: &mut [u8]) -> Result<(), Error> {
    let mut at = 0usize;
    while at < bytes.len() {
        let rc = unsafe { libc::read(fd, bytes[at..].as_mut_ptr().cast(), bytes.len() - at) };
        if rc < 0 {
            if io::Error::last_os_error().raw_os_error() == Some(libc::EINTR) {
                continue;
            }
            return Err(Error::LinkClosed);
        }
        if rc == 0 {
            return Err(Error::LinkClosed);
        }
        at += rc as usize;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn free_port() -> u16 {
        let fd = unsafe { libc::socket(libc::AF_INET, libc::SOCK_STREAM, 0) };
        assert!(fd >= 0);
        let mut addr = sockaddr_in(std::net::Ipv4Addr::LOCALHOST, 0);
        assert_eq!(
            unsafe {
                libc::bind(
                    fd,
                    (&mut addr as *mut libc::sockaddr_in).cast(),
                    std::mem::size_of::<libc::sockaddr_in>() as libc::socklen_t,
                )
            },
            0
        );
        let mut len = std::mem::size_of::<libc::sockaddr_in>() as libc::socklen_t;
        assert_eq!(
            unsafe {
                libc::getsockname(fd, (&mut addr as *mut libc::sockaddr_in).cast(), &mut len)
            },
            0
        );
        unsafe { libc::close(fd) };
        u16::from_be(addr.sin_port)
    }

    fn hello(rank: u32, world: u32) -> Hello {
        Hello {
            magic: MAGIC,
            layout: LAYOUT,
            rank,
            world,
            gpu: 11,
            rccl: 22203,
            ident: Identity {
                program: [1; 32],
                config: [2; 32],
                weights: [3; 32],
            },
        }
    }

    /// Upstream: `loopback.zig:25  pub fn ignorePipe`.
    fn ignore_pipe() {
        // SAFETY: setting SIGPIPE to SIG_IGN is process-wide and thread-safe.
        unsafe { libc::signal(libc::SIGPIPE, libc::SIG_IGN) };
    }

    /// A rank of a test group: what it says at join, and what it got.
    ///
    /// Upstream: `link_test.zig:14  const Rank`.
    struct Rank {
        hello: Hello,
        port: u16,
        got: Option<Link>,
        err: Option<Error>,
        fault: Fault,
        words: [u32; Policy::WORD_COUNT],
        secret: Secret,
        steps: Vec<agree::Step>,
        verdicts: Vec<agree::Verdict>,
        leave: bool,
        formation_ms: Option<u64>,
    }

    impl Rank {
        fn new(hello: Hello) -> Rank {
            Rank {
                hello,
                port: 0,
                got: None,
                err: None,
                fault: Fault::default(),
                words: [0; Policy::WORD_COUNT],
                secret: Secret::NONE,
                steps: Vec::new(),
                verdicts: Vec::new(),
                leave: false,
                formation_ms: None,
            }
        }

        fn run(&mut self) {
            let id = UniqueId { internal: [7; 128] };
            let mut policy = [0u32; Policy::WORD_COUNT];
            policy.fill(100 + self.hello.rank);
            let out = match self.formation_ms {
                Some(ms) => Link::open_with_budget(
                    "127.0.0.1",
                    self.port,
                    id,
                    self.hello,
                    policy,
                    &mut self.fault,
                    &self.secret,
                    ms,
                ),
                None => Link::open(
                    "127.0.0.1",
                    self.port,
                    id,
                    self.hello,
                    policy,
                    &mut self.fault,
                    &self.secret,
                ),
            };
            let Opened {
                mut link,
                policy: words,
                ..
            } = match out {
                Ok(o) => o,
                Err(e) => {
                    self.err = Some(e);
                    return;
                }
            };
            self.words = words;
            if self.leave {
                link.close();
                return;
            }
            for s in &self.steps {
                match link.agree(*s, agree::How::Least) {
                    Ok(v) => self.verdicts.push(v),
                    Err(e) => {
                        self.err = Some(e);
                        link.close();
                        return;
                    }
                }
            }
            self.got = Some(link);
        }
    }

    /// Runs every rank of `ranks` on its own thread and waits for all.
    ///
    /// Upstream: `link_test.zig:49  fn group`.
    fn group(ranks: &mut [Rank]) {
        ignore_pipe();
        let port = free_port();
        for r in ranks.iter_mut() {
            r.port = port;
        }
        std::thread::scope(|s| {
            let handles: Vec<_> = ranks
                .iter_mut()
                .map(|r| {
                    s.spawn(move || {
                        r.run();
                    })
                })
                .collect();
            for h in handles {
                h.join().expect("thread");
            }
        });
        for r in ranks.iter_mut() {
            if let Some(mut l) = r.got.take() {
                l.close();
            }
        }
    }

    /// Upstream: `link_test.zig:66  test "ranks that match join, and every follower runs rank 0's policy words"`.
    #[test]
    fn ranks_that_match_join_and_every_follower_runs_rank_0s_policy_words() {
        let mut ranks = [
            Rank::new(hello(0, 3)),
            Rank::new(hello(1, 3)),
            Rank::new(hello(2, 3)),
        ];
        group(&mut ranks);
        for r in &ranks {
            assert_eq!(r.err, None);
            assert_eq!(r.words[0], 100);
        }
    }

    /// Upstream: `link_test.zig:80  test "a rank started with another world size is refused on every rank before RCCL starts"`.
    #[test]
    fn a_rank_started_with_another_world_size_is_refused_on_every_rank_before_rccl_starts() {
        let mut ranks = [Rank::new(hello(0, 2)), Rank::new(hello(1, 4))];
        group(&mut ranks);
        for r in &ranks {
            assert_eq!(r.err, Some(Error::RanksDiffer));
            assert_eq!(
                r.fault,
                Fault {
                    field: Field::World,
                    rank: 1
                }
            );
        }
    }

    /// Upstream: `link_test.zig:90  test "a rank with other weights is refused, and so is the rank that matched before it"`.
    #[test]
    fn a_rank_with_other_weights_is_refused_and_so_is_the_rank_that_matched_before_it() {
        let mut other = hello(2, 3);
        other.ident.weights[31] = 9;
        let mut ranks = [
            Rank::new(hello(0, 3)),
            Rank::new(hello(1, 3)),
            Rank::new(other),
        ];
        group(&mut ranks);
        for r in &ranks {
            assert_eq!(r.err, Some(Error::RanksDiffer));
        }
        assert_eq!(
            ranks[0].fault,
            Fault {
                field: Field::Weights,
                rank: 2
            }
        );
        assert_eq!(ranks[0].fault, ranks[2].fault);
    }

    /// Upstream: `link_test.zig:102  test "hellos differ field by field in a fixed order"`.
    #[test]
    fn hellos_differ_field_by_field_in_a_fixed_order() {
        let lead = hello(0, 2);
        let mut taken = [true, false];
        assert_eq!(differs(lead, hello(1, 2), &taken), None);
        let mut h = hello(1, 2);
        h.gpu = 12;
        assert_eq!(differs(lead, h, &taken), Some(Field::Gpu));
        h.world = 4;
        assert_eq!(differs(lead, h, &taken), Some(Field::World));
        h = hello(1, 2);
        h.ident.config[0] = 0;
        assert_eq!(differs(lead, h, &taken), Some(Field::Config));
        h = hello(1, 2);
        h.rccl = 22100;
        assert_eq!(differs(lead, h, &taken), Some(Field::Rccl));
        h = hello(1, 2);
        h.ident.program[5] = 0;
        assert_eq!(differs(lead, h, &taken), Some(Field::Program));
        h = hello(1, 2);
        h.layout = 1;
        assert_eq!(differs(lead, h, &taken), Some(Field::Layout));
        taken[1] = true;
        assert_eq!(differs(lead, hello(1, 2), &taken), Some(Field::Rank));
    }

    /// Upstream: `link_test.zig:127  test "startup steps: the least of each value on every rank, then one rank's refusal on every rank"`.
    #[test]
    fn startup_steps_the_least_of_each_value_on_every_rank_then_one_ranks_refusal_on_every_rank() {
        let ok0 = [agree::Step::ok([8, 30]), agree::Step::ok([1, 1])];
        let ok1 = [agree::Step::ok([6, 40]), agree::Step::ok([1, 1])];
        let no2 = [
            agree::Step::ok([7, 20]),
            agree::Step::refuse(b"--parallel 4 does not fit"),
        ];
        let mut ranks = [
            Rank::new(hello(0, 3)),
            Rank::new(hello(1, 3)),
            Rank::new(hello(2, 3)),
        ];
        ranks[0].steps = ok0.to_vec();
        ranks[1].steps = ok1.to_vec();
        ranks[2].steps = no2.to_vec();
        group(&mut ranks);
        for r in &ranks {
            assert_eq!(r.err, None);
            assert_eq!(r.verdicts[0].values, [6, 20]);
            assert_eq!(r.verdicts[1].refused, 1);
            assert_eq!(r.verdicts[1].rank, 2);
            assert_eq!(r.verdicts[1].reason(), b"--parallel 4 does not fit");
        }
    }

    /// Upstream: `link_test.zig:147  test "a rank that leaves before a step is that step's refusal on every rank that stays"`.
    #[test]
    fn a_rank_that_leaves_before_a_step_is_that_steps_refusal_on_every_rank_that_stays() {
        let one = [agree::Step::ok([1, 1])];
        let mut ranks = [
            Rank::new(hello(0, 3)),
            Rank::new(hello(1, 3)),
            Rank::new(hello(2, 3)),
        ];
        ranks[0].steps = one.to_vec();
        ranks[1].steps = one.to_vec();
        ranks[2].leave = true;
        group(&mut ranks);
        for r in &ranks[0..2] {
            assert_eq!(r.err, None);
            assert_eq!(r.verdicts[0].refused, 1);
            assert_eq!(r.verdicts[0].rank, 2);
            assert_eq!(r.verdicts[0].reason(), b"its link to rank 0 closed");
        }
    }

    /// Upstream: `link_test.zig:256  test "security: a stranger that says a rank's hello first hears nothing and takes no place"`.
    #[test]
    fn security_a_stranger_that_says_a_ranks_hello_first_hears_nothing_and_takes_no_place() {
        ignore_pipe();
        let key = Secret::from_bytes(b"the group's rank secret for the tests").expect("key");
        let mut lead_rank = Rank::new(hello(0, 2));
        let mut follower = Rank::new(hello(1, 2));
        let port = free_port();
        lead_rank.port = port;
        lead_rank.secret = key;
        follower.port = port;
        follower.secret = key;
        let lead = std::thread::spawn(move || {
            lead_rank.run();
            lead_rank
        });
        // rank 1's own hello, word for word: before the proof it took rank 1's place and was sent RCCL's id
        assert_eq!(stranger(port, &hello(1, 2).to_bytes()), 0);
        follower.run();
        let mut lead_rank = lead.join().expect("lead thread");
        assert_eq!(lead_rank.err, None);
        assert_eq!(follower.err, None);
        assert_eq!(follower.words[0], 100);
        if let Some(mut l) = lead_rank.got.take() {
            l.close();
        }
        if let Some(mut l) = follower.got.take() {
            l.close();
        }
    }

    /// Upstream: `link_test.zig:281  test "security: a rank with another key or with none is refused by name, and rank 0 still takes its own"`.
    #[test]
    fn security_a_rank_with_another_key_or_with_none_is_refused_by_name_and_rank_0_still_takes_its_own()
     {
        ignore_pipe();
        let key = Secret::from_bytes(b"the group's rank secret for the tests").expect("key");
        let port = free_port();
        let mut lead = Rank::new(hello(0, 2));
        lead.port = port;
        lead.secret = key;
        // run lead on a thread, sharing its result through the closure
        let (tx, rx) = std::sync::mpsc::channel();
        let handle = std::thread::spawn(move || {
            lead.run();
            tx.send(lead).unwrap();
        });
        let mut other = Rank::new(hello(1, 2));
        other.port = port;
        other.secret = Secret::from_bytes(b"another group's secret for the tests").expect("key");
        other.run();
        assert_eq!(other.err, Some(Error::RankAuthWrongKey));
        let mut bare = Rank::new(hello(1, 2));
        bare.port = port;
        bare.run();
        assert_eq!(bare.err, Some(Error::RankAuthPeerHasKey));
        let mut mine = Rank::new(hello(1, 2));
        mine.port = port;
        mine.secret = key;
        mine.run();
        let mut lead = rx.recv().expect("lead finished");
        handle.join().expect("lead thread");
        assert_eq!(mine.err, None);
        assert_eq!(lead.err, None);
        if let Some(mut l) = mine.got.take() {
            l.close();
        }
        if let Some(mut l) = lead.got.take() {
            l.close();
        }
    }

    /// Upstream: `link_test.zig:227  fn stranger`.
    fn stranger(port: u16, bytes: &[u8]) -> usize {
        let addr = sockaddr_in(std::net::Ipv4Addr::LOCALHOST, port);
        let mut tries = 0usize;
        let fd = loop {
            let rc = unsafe { libc::socket(libc::AF_INET, libc::SOCK_STREAM, 0) };
            if rc < 0 {
                panic!("SocketFailed");
            }
            if connect(rc, &addr) {
                break rc;
            }
            unsafe { libc::close(rc) };
            if tries >= 2000 {
                panic!("ConnectFailed");
            }
            tries += 1;
            std::thread::sleep(std::time::Duration::from_millis(5));
        };
        if !bytes.is_empty() {
            let rc = unsafe { libc::write(fd, bytes.as_ptr().cast(), bytes.len()) };
            if rc < 0 {
                unsafe { libc::close(fd) };
                return 0;
            }
        }
        let mut got = 0usize;
        let mut buf = [0u8; 256];
        loop {
            let rc = unsafe { libc::read(fd, buf.as_mut_ptr().cast(), buf.len()) };
            if rc <= 0 {
                break;
            }
            got += rc as usize;
        }
        unsafe { libc::close(fd) };
        got
    }
}
