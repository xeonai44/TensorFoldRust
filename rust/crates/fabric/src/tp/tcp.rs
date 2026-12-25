//! TCP between ranks with no RDMA (#2066): checked frame headers, deadlines
//! and no resend, rank-order sums.
//!
//! Port of `zig/src/fabric/tp/tcp.zig` (543 lines) with its `tcp_test.zig`
//! witnesses.

use super::collective::{check_peer, Collective, DType, DevicePtr, Error, Kind, Op, Stream, VTable};
use super::reference;
use super::sock::{self, Fd};
use crate::tp::host::{BodyError, RunError};
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};

pub const MAX_RANKS: usize = 8;
const MAGIC: u32 = 0x3154_5054; // "TPT1"
/// How long `abort` waits for room to queue its abort frame on each link.
const ABORT_SEND_NS: u64 = 50 * 1_000_000;
/// Linux marks a peer's plain hang-up only as POLLRDHUP.
#[cfg(any(target_os = "linux", target_os = "android"))]
const RDHUP: i16 = libc::POLLRDHUP;
#[cfg(not(any(target_os = "linux", target_os = "android")))]
const RDHUP: i16 = 0;
/// MSG_NOSIGNAL where the platform has it.
#[cfg(any(target_os = "linux", target_os = "android"))]
const NOSIGNAL: i32 = libc::MSG_NOSIGNAL;
#[cfg(not(any(target_os = "linux", target_os = "android")))]
const NOSIGNAL: i32 = 0;

const HEADER_LEN: usize = 40;

/// Upstream: `tcp.zig:16  const Call = enum(u8)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
enum Call {
    AllReduce = 1,
    AllGather = 2,
    AllGatherV = 3,
    Exchange = 4,
    Send = 5,
    Barrier = 6,
    Abort = 7,
}

/// Upstream: `tcp.zig:18  const Header = extern struct`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Header {
    magic: u32,
    call: u8,
    t: u8,
    op: u8,
    pad: u8,
    seq: u64,
    count: u64,
    bytes: u64,
    sender: u32,
    part: u32,
}

impl Header {
    fn bytes(&self) -> [u8; HEADER_LEN] {
        let mut b = [0u8; HEADER_LEN];
        b[0..4].copy_from_slice(&self.magic.to_ne_bytes());
        b[4] = self.call;
        b[5] = self.t;
        b[6] = self.op;
        b[7] = self.pad;
        b[8..16].copy_from_slice(&self.seq.to_ne_bytes());
        b[16..24].copy_from_slice(&self.count.to_ne_bytes());
        b[24..32].copy_from_slice(&self.bytes.to_ne_bytes());
        b[32..36].copy_from_slice(&self.sender.to_ne_bytes());
        b[36..40].copy_from_slice(&self.part.to_ne_bytes());
        b
    }

    fn parse(b: &[u8; HEADER_LEN]) -> Header {
        Header {
            magic: u32::from_ne_bytes(b[0..4].try_into().expect("4")),
            call: b[4],
            t: b[5],
            op: b[6],
            pad: b[7],
            seq: u64::from_ne_bytes(b[8..16].try_into().expect("8")),
            count: u64::from_ne_bytes(b[16..24].try_into().expect("8")),
            bytes: u64::from_ne_bytes(b[24..32].try_into().expect("8")),
            sender: u32::from_ne_bytes(b[32..36].try_into().expect("4")),
            part: u32::from_ne_bytes(b[36..40].try_into().expect("4")),
        }
    }
}

/// The first failure, kept for `check` (later calls are `Aborted`: the
/// streams are out of step).
///
/// Upstream: `tcp.zig:36  const Fail = enum(u8)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
enum Fail {
    None = 0,
    Aborted = 1,
    Invalid = 2,
    Timeout = 3,
    PeerFailed = 4,
    Backend = 5,
}

/// Upstream: `tcp.zig:39  pub const Options`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Options {
    /// A frame that has not come this long after its call started is `Timeout`.
    pub timeout_ns: u64,
}

impl Default for Options {
    fn default() -> Options {
        Options {
            timeout_ns: 10 * 1_000_000_000,
        }
    }
}

/// Upstream: `tcp.zig:44  pub const Rank`.
pub struct Rank {
    me: u32,
    world: u32,
    /// The socket to each peer (-1 at `me`).
    fds: [Fd; MAX_RANKS],
    opts: Options,
    sent: [u64; MAX_RANKS],
    got: [u64; MAX_RANKS],
    /// A frame to this peer is partly sent: no other frame may start on that link.
    mid: [bool; MAX_RANKS],
    /// Held for each send and for `abort`'s frames, so an abort frame never
    /// splits a frame (as `Fate.send_lock`).
    send_lock: AtomicBool,
    fail: AtomicU8,
    scratch: Vec<u8>,
    /// 0 unknown, 1 false, 2 true.
    var_agreed: AtomicU8,
    /// The part the next frames carry and expect: a staged call split alike
    /// on every rank (`stage.zig`).
    pub part: u32,
}

impl Rank {
    /// A rank over connected sockets (`fds[peer]`, -1 at `me`); it owns them
    /// from here and makes them non-blocking.
    ///
    /// Upstream: `tcp.zig:58  pub fn init`.
    pub fn init(me: u32, world: u32, fds: &[Fd], opts: Options) -> Rank {
        assert!(world >= 1 && world as usize <= MAX_RANKS && me < world && fds.len() == world as usize);
        let mut r = Rank {
            me,
            world,
            fds: [-1; MAX_RANKS],
            opts,
            sent: [0; MAX_RANKS],
            got: [0; MAX_RANKS],
            mid: [false; MAX_RANKS],
            send_lock: AtomicBool::new(false),
            fail: AtomicU8::new(Fail::None as u8),
            scratch: Vec::new(),
            var_agreed: AtomicU8::new(0),
            part: 0,
        };
        for (i, &fd) in fds.iter().enumerate() {
            r.fds[i] = if i == me as usize { -1 } else { fd };
            if i != me as usize && fd >= 0 {
                Self::non_blocking(fd);
            }
        }
        r
    }

    /// A macOS send can block despite MSG_DONTWAIT and raise SIGPIPE without
    /// SO_NOSIGPIPE, so: non-blocking sockets.
    fn non_blocking(fd: Fd) {
        let flags = unsafe { libc::fcntl(fd, libc::F_GETFL) };
        if flags >= 0 {
            unsafe {
                libc::fcntl(fd, libc::F_SETFL, flags | libc::O_NONBLOCK);
            }
        }
        #[cfg(target_os = "macos")]
        unsafe {
            let one: libc::c_int = 1;
            libc::setsockopt(
                fd,
                libc::SOL_SOCKET,
                libc::SO_NOSIGPIPE,
                &one as *const _ as *const c_void,
                std::mem::size_of::<libc::c_int>() as libc::socklen_t,
            );
        }
    }

    /// The rank's world size.
    pub fn world(&self) -> u32 {
        self.world
    }

    /// The rank's index.
    pub fn me(&self) -> u32 {
        self.me
    }

    /// The link timeout.
    pub fn timeout_ns(&self) -> u64 {
        self.opts.timeout_ns
    }

    /// Upstream: `tcp.zig:83  pub fn deinit`.
    pub fn deinit(&mut self) {
        for &fd in &self.fds[..self.world as usize] {
            if fd >= 0 {
                sock::close(fd);
            }
        }
        self.fds = [-1; MAX_RANKS];
        self.scratch = Vec::new();
    }

    /// Upstream: `tcp.zig:89  pub fn iface`.
    pub fn iface(&mut self) -> Collective {
        Collective {
            ptr: self as *mut Rank as *mut c_void,
            vtable: &VTABLE,
        }
    }

    fn self_<'a>(ptr: *mut c_void) -> &'a mut Rank {
        // SAFETY: every vtable pointer is a live `Rank`'s address; only the
        // rank's own thread mutates per-call state while `abort`/`check`
        // touch the atomics and lock-protected link state.
        unsafe { &mut *(ptr as *mut Rank) }
    }

    fn fail_value(&self) -> Fail {
        match self.fail.load(Ordering::Acquire) {
            1 => Fail::Aborted,
            2 => Fail::Invalid,
            3 => Fail::Timeout,
            4 => Fail::PeerFailed,
            5 => Fail::Backend,
            _ => Fail::None,
        }
    }

    fn error_of(f: Fail) -> Error {
        match f {
            Fail::None | Fail::Aborted => Error::Aborted,
            Fail::Invalid => Error::Invalid,
            Fail::Timeout => Error::Timeout,
            Fail::PeerFailed => Error::PeerFailed,
            Fail::Backend => Error::BackendFailed,
        }
    }

    fn lock(&self) {
        while self.send_lock.swap(true, Ordering::Acquire) {
            std::hint::spin_loop();
        }
    }

    fn unlock(&self) {
        self.send_lock.store(false, Ordering::Release);
    }

    /// `shut`, then the failure's error.
    fn close(&mut self, f: Fail) -> Error {
        self.shut(f);
        Self::error_of(f)
    }

    /// Keeps the first failure, queues an abort frame on every link with no
    /// frame half sent, and hangs up every socket.
    fn shut(&mut self, f: Fail) {
        let _ = self
            .fail
            .compare_exchange(Fail::None as u8, f as u8, Ordering::AcqRel, Ordering::Acquire);
        self.lock();
        let deadline = sock::now_ns().saturating_add(ABORT_SEND_NS);
        for i in 0..self.world as usize {
            let fd = self.fds[i];
            if fd < 0 {
                continue;
            }
            if !self.mid[i] {
                let h = Header {
                    magic: MAGIC,
                    call: Call::Abort as u8,
                    seq: self.sent[i],
                    sender: self.me,
                    ..Header::default()
                };
                let _ = sock::send_before(fd, &h.bytes(), deadline);
            }
            sock::hangup(fd);
        }
        self.unlock();
    }

    fn live(&self) -> Result<(), Error> {
        if self.fail_value() != Fail::None {
            return Err(Error::Aborted);
        }
        Ok(())
    }

    fn check(ptr: *mut c_void) -> Result<(), Error> {
        let this = Self::self_(ptr);
        let f = this.fail_value();
        if f != Fail::None {
            return Err(Self::error_of(f));
        }
        Ok(())
    }

    fn abort(ptr: *mut c_void) {
        Self::self_(ptr).shut(Fail::Aborted);
    }

    fn out_len(l: &Leg<'_>) -> usize {
        HEADER_LEN + l.out_prefix.len() + l.out.len()
    }

    /// The unsent rest of a leg's frame as up to three pieces.
    fn out_vecs(l: &Leg<'_>, iov: &mut [libc::iovec; 3]) -> usize {
        let parts: [&[u8]; 3] = [&l.out_hdr_bytes, l.out_prefix, l.out];
        let mut skip = l.sent;
        let mut k = 0usize;
        for p in parts {
            if skip >= p.len() {
                skip -= p.len();
                continue;
            }
            iov[k] = libc::iovec {
                iov_base: p[skip..].as_ptr() as *mut c_void,
                iov_len: p.len() - skip,
            };
            skip = 0;
            k += 1;
        }
        k
    }

    /// Every leg's frames both ways at once, so no rank blocks on a full
    /// buffer, until done, a refusal or the deadline.
    fn move_legs(&mut self, legs: &mut [Leg<'_>]) -> Result<(), Error> {
        let deadline = sock::now_ns().saturating_add(self.opts.timeout_ns);
        let mut watch = [false; MAX_RANKS];
        for p in 0..self.world as usize {
            watch[p] = p != self.me as usize && self.fds[p] >= 0;
        }
        for l in legs.iter() {
            watch[l.peer as usize] = false;
        }
        let mut pfd = [libc::pollfd {
            fd: -1,
            events: 0,
            revents: 0,
        }; 2 * MAX_RANKS];
        loop {
            self.live()?;
            let mut n = 0usize;
            for l in legs.iter() {
                if !l.sending && !l.receiving {
                    continue;
                }
                let mut ev: i16 = 0;
                if l.sending {
                    ev |= libc::POLLOUT;
                }
                if l.receiving {
                    ev |= libc::POLLIN;
                }
                pfd[n] = libc::pollfd {
                    fd: self.fds[l.peer as usize],
                    events: ev,
                    revents: 0,
                };
                n += 1;
            }
            if n == 0 {
                for l in legs.iter() {
                    if l.broken {
                        return Err(self.close(Fail::PeerFailed));
                    }
                }
                return Ok(());
            }
            let active = n;
            for p in 0..self.world as usize {
                if watch[p] {
                    pfd[n] = libc::pollfd {
                        fd: self.fds[p],
                        events: libc::POLLIN | RDHUP,
                        revents: 0,
                    };
                    n += 1;
                }
            }
            let now = sock::now_ns();
            if now >= deadline {
                return Err(self.close(Fail::Timeout));
            }
            let ms = (((deadline - now) / 1_000_000) + 1).min(100) as libc::c_int;
            if unsafe { libc::poll(pfd.as_mut_ptr(), n as libc::nfds_t, ms) } < 0 {
                continue;
            }
            self.live()?;
            let mut k = 0usize;
            for l in legs.iter_mut() {
                if !l.sending && !l.receiving {
                    continue;
                }
                let re = pfd[k].revents;
                k += 1;
                if l.sending && re & (libc::POLLOUT | libc::POLLERR | libc::POLLHUP) != 0 {
                    self.push(l)?;
                }
                if l.receiving && re & (libc::POLLIN | libc::POLLERR | libc::POLLHUP) != 0 {
                    self.pull(l)?;
                }
            }
            k = active;
            for (p, watching) in watch.iter_mut().enumerate().take(self.world as usize) {
                if *watching {
                    let rev = pfd[k].revents;
                    let mut w = *watching;
                    if rev != 0 {
                        self.peek(p as u32, &mut w, rev)?;
                    }
                    *watching = w;
                    k += 1;
                }
            }
        }
    }

    /// A peer outside this call: its abort frame ends the call; its next
    /// frame, a hang-up or an error stops the watch.
    fn peek(&mut self, p: u32, watching: &mut bool, revents: i16) -> Result<(), Error> {
        let mut hdr_bytes = [0u8; HEADER_LEN];
        let got = unsafe {
            libc::recv(
                self.fds[p as usize],
                hdr_bytes.as_mut_ptr() as *mut c_void,
                HEADER_LEN,
                libc::MSG_PEEK | libc::MSG_DONTWAIT,
            )
        };
        if got < 0 {
            let e = std::io::Error::last_os_error().raw_os_error().unwrap_or(0);
            *watching = e == libc::EAGAIN || e == libc::EINTR;
            return Ok(());
        }
        if got < HEADER_LEN as isize {
            *watching = got != 0 && revents & (libc::POLLHUP | RDHUP) == 0;
            return Ok(());
        }
        let h = Header::parse(&hdr_bytes);
        if h.magic == MAGIC && h.call == Call::Abort as u8 {
            return Err(self.close(Fail::Aborted));
        }
        *watching = false;
        Ok(())
    }

    fn push(&mut self, l: &mut Leg<'_>) -> Result<(), Error> {
        let mut bad = false;
        self.lock();
        if self.fail_value() != Fail::None {
            self.unlock();
            return Err(Error::Aborted);
        }
        if l.sent == 0 && self.mid[l.peer as usize] {
            bad = true;
        }
        while !bad && l.sent < Self::out_len(l) {
            let mut iov = [libc::iovec {
                iov_base: std::ptr::null_mut(),
                iov_len: 0,
            }; 3];
            let k = Self::out_vecs(l, &mut iov);
            let msg = libc::msghdr {
                msg_name: std::ptr::null_mut(),
                msg_namelen: 0,
                msg_iov: iov.as_mut_ptr(),
                msg_iovlen: k as _,
                msg_control: std::ptr::null_mut(),
                msg_controllen: 0,
                msg_flags: 0,
            };
            let sent = unsafe {
                libc::sendmsg(
                    self.fds[l.peer as usize],
                    &msg,
                    NOSIGNAL | libc::MSG_DONTWAIT,
                )
            };
            if sent < 0 {
                let e = std::io::Error::last_os_error().raw_os_error().unwrap_or(0);
                if e == libc::EINTR {
                    continue;
                }
                if e == libc::EAGAIN || e == libc::ENOBUFS || e == libc::ENOMEM {
                    self.mid[l.peer as usize] = l.sent > 0;
                    self.unlock();
                    return Ok(());
                }
                bad = true;
            } else if sent == 0 {
                bad = true;
            } else {
                l.sent += sent as usize;
            }
        }
        if bad {
            let p = l.peer as usize;
            self.mid[p] = self.mid[p] || l.sent > 0;
        } else {
            self.mid[l.peer as usize] = false;
            self.sent[l.peer as usize] += 1;
        }
        self.unlock();
        l.sending = false;
        if bad {
            l.broken = true;
            if !l.receiving {
                return Err(self.close(Fail::PeerFailed));
            }
        }
        Ok(())
    }

    fn pull(&mut self, l: &mut Leg<'_>) -> Result<(), Error> {
        let fd = self.fds[l.peer as usize];
        loop {
            let hlen = HEADER_LEN;
            let w = l.want;
            let plen = l.want_prefix.len();
            let (dst_ptr, dst_len) = if l.got < hlen {
                let off = l.got;
                (
                    l.in_hdr[off..].as_mut_ptr(),
                    hlen - off,
                )
            } else if l.got < hlen + plen {
                let off = l.got - hlen;
                (l.prefix_buf[off..plen].as_mut_ptr(), plen - off)
            } else if l.got < hlen + plen + l.into.len() {
                let off = l.got - hlen - plen;
                (l.into[off..].as_mut_ptr(), l.into.len() - off)
            } else {
                break;
            };
            let got = unsafe {
                libc::recv(
                    fd,
                    dst_ptr as *mut c_void,
                    dst_len,
                    libc::MSG_DONTWAIT,
                )
            };
            if got < 0 {
                let e = std::io::Error::last_os_error().raw_os_error().unwrap_or(0);
                if e == libc::EINTR {
                    continue;
                }
                if e == libc::EAGAIN {
                    return Ok(());
                }
                let f = if self.fail_value() != Fail::None {
                    Fail::Aborted
                } else {
                    Fail::PeerFailed
                };
                return Err(self.close(f));
            }
            if got == 0 {
                let f = if self.fail_value() != Fail::None {
                    Fail::Aborted
                } else {
                    Fail::PeerFailed
                };
                return Err(self.close(f));
            }
            let before = l.got;
            l.got += got as usize;
            if before < hlen && l.got >= hlen {
                let h = Header::parse(&l.in_hdr);
                if h.magic != MAGIC {
                    return Err(self.close(Fail::Invalid));
                }
                if h.call == Call::Abort as u8 {
                    return Err(self.close(Fail::Aborted));
                }
                if h.sender != l.peer
                    || h.seq != self.got[l.peer as usize]
                    || h.call != w.call
                    || h.t != w.t
                    || h.op != w.op
                    || h.count != w.count
                    || h.part != w.part
                    || h.bytes != (plen + l.into.len()) as u64
                {
                    return Err(self.close(Fail::Invalid));
                }
            }
            if plen > 0
                && before < hlen + plen
                && l.got >= hlen + plen
                && &l.prefix_buf[..plen] != l.want_prefix
            {
                return Err(self.close(Fail::Invalid));
            }
        }
        self.got[l.peer as usize] += 1;
        l.receiving = false;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn leg<'a>(
        &self,
        peer: u32,
        call: Call,
        t: DType,
        op: Op,
        count: usize,
        out: &'a [u8],
        into: &'a mut [u8],
    ) -> Leg<'a> {
        let h = Header {
            magic: MAGIC,
            call: call as u8,
            t: t as u8,
            op: op as u8,
            seq: self.sent[peer as usize],
            count: count as u64,
            bytes: out.len() as u64,
            sender: self.me,
            part: self.part,
            pad: 0,
        };
        Leg {
            peer,
            out_hdr_bytes: h.bytes(),
            out,
            out_prefix: &[],
            sent: 0,
            sending: true,
            broken: false,
            want: Header {
                magic: MAGIC,
                call: call as u8,
                t: t as u8,
                op: op as u8,
                seq: 0,
                count: count as u64,
                bytes: 0,
                sender: peer,
                part: self.part,
                pad: 0,
            },
            want_prefix: &[],
            into,
            receiving: true,
            in_hdr: [0u8; HEADER_LEN],
            got: 0,
            prefix_buf: [0u8; MAX_RANKS * 4],
        }
    }

    fn all_reduce(
        ptr: *mut c_void,
        s: DevicePtr,
        d: DevicePtr,
        count: usize,
        t: DType,
        op: Op,
        _: Stream,
    ) -> Result<(), Error> {
        let r = Self::self_(ptr);
        r.live()?;
        let n = count * t.size();
        let world = r.world as usize;
        let mut scratch = std::mem::take(&mut r.scratch);
        scratch.resize(n * (world + 1), 0);
        let res = (|| -> Result<(), Error> {
            // SAFETY: caller's input buffer holds n bytes.
            let mine = unsafe { bytes_at(s, n) };
            let base = scratch.as_mut_ptr();
            let mut legs: Vec<Leg<'_>> = Vec::new();
            for p in 0..world {
                if p == r.me as usize {
                    continue;
                }
                // SAFETY: each p's n-byte range is disjoint within scratch.
                let into = unsafe { disjoint(base, p * n, n) };
                legs.push(r.leg(p as u32, Call::AllReduce, t, op, count, mine, into));
            }
            r.move_legs(&mut legs)?;
            let me_off = r.me as usize * n;
            {
                let mine2 = unsafe { bytes_at(s, n) };
                scratch[me_off..me_off + n].copy_from_slice(mine2);
            }
            let views: Vec<&[u8]> = (0..world).map(|p| &scratch[p * n..(p + 1) * n]).collect();
            let mut sum = vec![0u8; n];
            if n > 0 {
                reference::reduce(&mut sum, &views, t, op);
            }
            // SAFETY: caller's output buffer holds n bytes.
            unsafe { bytes_at(d, n) }.copy_from_slice(&sum);
            Ok(())
        })();
        r.scratch = scratch;
        res
    }

    fn all_gather(
        ptr: *mut c_void,
        s: DevicePtr,
        d: DevicePtr,
        count: usize,
        t: DType,
        _: Stream,
    ) -> Result<(), Error> {
        let r = Self::self_(ptr);
        r.live()?;
        let n = count * t.size();
        let world = r.world as usize;
        // SAFETY: caller's out buffer is world * n bytes, input is n bytes.
        let out = unsafe { bytes_at(d, n * world) };
        let mine = unsafe { bytes_at(s, n) };
        let mut legs: Vec<Leg<'_>> = Vec::new();
        let base = out.as_mut_ptr();
        for p in 0..world {
            if p == r.me as usize {
                continue;
            }
            // SAFETY: each p's n-byte range is disjoint within out.
            let into = unsafe { disjoint(base, p * n, n) };
            legs.push(r.leg(p as u32, Call::AllGather, t, Op::Sum, count, mine, into));
        }
        r.move_legs(&mut legs)?;
        if n > 0 {
            // copies forward even if `s` aliases `d`
            let src = unsafe { bytes_at(s, n) };
            let dst = unsafe { bytes_at(d, n * world) };
            dst[r.me as usize * n..r.me as usize * n + n].copy_from_slice(src);
        }
        Ok(())
    }

    fn all_gather_v(
        ptr: *mut c_void,
        s: DevicePtr,
        d: DevicePtr,
        stride: usize,
        lens: DevicePtr,
        t: DType,
        _: Stream,
    ) -> Result<(), Error> {
        let r = Self::self_(ptr);
        r.live()?;
        let world = r.world as usize;
        let n = stride * t.size();
        let mut ls = [0i32; MAX_RANKS];
        // SAFETY: caller provides world i32 lens.
        let src_lens = unsafe { std::slice::from_raw_parts(lens as *const i32, world) };
        ls[..world].copy_from_slice(src_lens);
        for &x in &ls[..world] {
            if x < 0 || x as usize > n {
                return Err(r.close(Fail::Invalid));
            }
        }
        let mine_len = ls[r.me as usize] as usize;
        // SAFETY: caller's out buffer is world * n, input is mine_len bytes.
        let out = unsafe { bytes_at(d, n * world) };
        let mine = unsafe { bytes_at(s, mine_len) };
        let mut lbytes = Vec::with_capacity(world * 4);
        for &x in &ls[..world] {
            lbytes.extend_from_slice(&x.to_ne_bytes());
        }
        let mut legs: Vec<Leg<'_>> = Vec::new();
        let base = out.as_mut_ptr();
        for (p, &lp) in ls.iter().enumerate().take(world) {
            if p == r.me as usize {
                continue;
            }
            let len = lp as usize;
            // SAFETY: each p's n-byte range is disjoint within out.
            let into = unsafe { disjoint(base, p * n, len) };
            let mut l = r.leg(
                p as u32,
                Call::AllGatherV,
                t,
                Op::Sum,
                stride,
                mine,
                into,
            );
            l.out_prefix = &lbytes;
            let mut h = Header::parse(&l.out_hdr_bytes);
            h.bytes = (lbytes.len() + mine.len()) as u64;
            l.out_hdr_bytes = h.bytes();
            l.want_prefix = &lbytes;
            legs.push(l);
        }
        r.move_legs(&mut legs)?;
        if mine_len > 0 {
            let src = unsafe { bytes_at(s, mine_len) };
            let dst = unsafe { bytes_at(d, n * world) };
            let at = r.me as usize * n;
            dst[at..at + mine_len].copy_from_slice(src);
        }
        Ok(())
    }

    fn var_fits(_: *mut c_void, bytes: usize) -> bool {
        bytes > 0
    }

    /// One int all-gather of `var_fits(16)` the first time, then the kept answer.
    fn var_agreed(ptr: *mut c_void) -> Result<bool, Error> {
        let r = Self::self_(ptr);
        let cached = r.var_agreed.load(Ordering::Acquire);
        if cached != 0 {
            return Ok(cached == 2);
        }
        let mine: i32 = i32::from(Self::var_fits(ptr, 16));
        let mut all = [0i32; MAX_RANKS];
        Self::all_gather(
            ptr,
            (&mine as *const i32) as DevicePtr,
            all.as_mut_ptr() as DevicePtr,
            1,
            DType::I32,
            0,
        )?;
        let r = Self::self_(ptr);
        let ok = all[..r.world as usize].iter().min() == Some(&1);
        r.var_agreed.store(if ok { 2 } else { 1 }, Ordering::Release);
        Ok(ok)
    }

    /// Two ranks trade; as with NCCL, `s` and `d` must not overlap.
    fn exchange(
        ptr: *mut c_void,
        s: DevicePtr,
        d: DevicePtr,
        count: usize,
        t: DType,
        peer: u32,
        _: Stream,
    ) -> Result<(), Error> {
        let r = Self::self_(ptr);
        check_peer(r.me, r.world, peer)?;
        r.live()?;
        let n = count * t.size();
        let mine = unsafe { bytes_at(s, n) };
        let into = unsafe { bytes_at(d, n) };
        let mut legs = [r.leg(peer, Call::Exchange, t, Op::Sum, count, mine, into)];
        r.move_legs(&mut legs)
    }

    fn send(
        ptr: *mut c_void,
        buf: DevicePtr,
        count: usize,
        t: DType,
        peer: u32,
        _: Stream,
    ) -> Result<(), Error> {
        let r = Self::self_(ptr);
        check_peer(r.me, r.world, peer)?;
        r.live()?;
        let n = count * t.size();
        let mine = unsafe { bytes_at(buf, n) };
        let mut l = r.leg(peer, Call::Send, t, Op::Sum, count, mine, &mut []);
        l.receiving = false;
        let mut legs = [l];
        r.move_legs(&mut legs)
    }

    fn recv(
        ptr: *mut c_void,
        buf: DevicePtr,
        count: usize,
        t: DType,
        peer: u32,
        _: Stream,
    ) -> Result<(), Error> {
        let r = Self::self_(ptr);
        check_peer(r.me, r.world, peer)?;
        r.live()?;
        let n = count * t.size();
        let into = unsafe { bytes_at(buf, n) };
        let mut l = r.leg(peer, Call::Send, t, Op::Sum, count, &[], into);
        l.sending = false;
        let mut legs = [l];
        r.move_legs(&mut legs)
    }

    fn barrier(ptr: *mut c_void) -> Result<(), Error> {
        let r = Self::self_(ptr);
        r.live()?;
        let world = r.world as usize;
        let mut legs: Vec<Leg<'_>> = Vec::new();
        for p in 0..world {
            if p == r.me as usize {
                continue;
            }
            legs.push(r.leg(p as u32, Call::Barrier, DType::U8, Op::Sum, 0, &[], &mut []));
        }
        r.move_legs(&mut legs)
    }
}

struct Leg<'a> {
    peer: u32,
    out_hdr_bytes: [u8; HEADER_LEN],
    out: &'a [u8],
    out_prefix: &'a [u8],
    sent: usize,
    sending: bool,
    /// Our frame could not be sent: the call fails whatever the peer's frame says.
    broken: bool,
    want: Header,
    want_prefix: &'a [u8],
    into: &'a mut [u8],
    receiving: bool,
    in_hdr: [u8; HEADER_LEN],
    got: usize,
    prefix_buf: [u8; MAX_RANKS * 4],
}

static VTABLE: VTable = VTable {
    kind: Kind::Tcp,
    rank: Rank::rank_of,
    world: Rank::world_of,
    all_reduce: Rank::all_reduce,
    all_gather: Rank::all_gather,
    exchange: Rank::exchange,
    send: Rank::send,
    recv: Rank::recv,
    barrier: Rank::barrier,
    check: Rank::check,
    abort: Rank::abort,
    all_gather_v: Some(Rank::all_gather_v),
    var_fits: Some(Rank::var_fits),
    var_agreed: Some(Rank::var_agreed),
};

impl Rank {
    fn rank_of(ptr: *mut c_void) -> u32 {
        Self::self_(ptr).me
    }

    fn world_of(ptr: *mut c_void) -> u32 {
        Self::self_(ptr).world
    }
}

/// # Safety
/// `p` must point to `n` initialized bytes valid for the call.
unsafe fn bytes_at<'a>(p: DevicePtr, n: usize) -> &'a mut [u8] {
    if n == 0 {
        return &mut [];
    }
    // SAFETY: caller upholds the pointer and length contract above.
    unsafe { std::slice::from_raw_parts_mut(p as *mut u8, n) }
}

/// A mutable slice at `offset` bytes into `ptr` that the caller knows is
/// disjoint from every other live slice into the same allocation.
///
/// # Safety
/// `ptr` must point to an allocation covering `offset + len`, and no other
/// reference may overlap that range for the slice's lifetime.
unsafe fn disjoint<'a>(ptr: *mut u8, offset: usize, len: usize) -> &'a mut [u8] {
    if len == 0 {
        return &mut [];
    }
    // SAFETY: the caller guarantees the range is live and disjoint.
    unsafe { std::slice::from_raw_parts_mut(ptr.add(offset), len) }
}

/// Each pair of ranks' socket in one process over loopback (tests):
/// `fds[i][j]` is rank i's end to rank j.
///
/// Upstream: `tcp.zig:466  pub fn loopback`.
pub fn loopback(world: u32) -> Result<[[Fd; MAX_RANKS]; MAX_RANKS], sock::Error> {
    assert!(world as usize <= MAX_RANKS);
    let mut fds = [[-1; MAX_RANKS]; MAX_RANKS];
    let deadline = sock::now_ns() + 5 * 1_000_000_000;
    for i in 0..world as usize {
        for j in (i + 1)..world as usize {
            let l = sock::listen("127.0.0.1", 0)?;
            let mut addr: libc::sockaddr_in = unsafe { std::mem::zeroed() };
            let mut len = std::mem::size_of::<libc::sockaddr_in>() as libc::socklen_t;
            if unsafe {
                libc::getsockname(
                    l,
                    &mut addr as *mut _ as *mut libc::sockaddr,
                    &mut len,
                )
            } != 0
            {
                sock::close(l);
                return Err(sock::Error::SocketFailed);
            }
            let port = u16::from_be(addr.sin_port);
            let c = match sock::connect("127.0.0.1", port, deadline) {
                Ok(v) => v,
                Err(e) => {
                    sock::close(l);
                    return Err(e);
                }
            };
            let s = match sock::accept(l, deadline) {
                Ok(v) => v,
                Err(e) => {
                    sock::close(l);
                    sock::close(c);
                    return Err(e);
                }
            };
            sock::close(l);
            fds[i][j] = c;
            fds[j][i] = s;
        }
    }
    Ok(fds)
}

/// Runs `body` on `world` threads over loopback sockets; a rank that fails
/// aborts, and the first error returns.
///
/// Upstream: `tcp.zig:488  pub fn run`.
pub fn run<C, F>(
    world: u32,
    opts: Options,
    ctx: C,
    body: F,
) -> Result<(), RunError>
where
    C: Send + Sync,
    F: Fn(Collective, u32, &C) -> Result<(), BodyError> + Send + Sync,
{
    let fds = loopback(world).map_err(|e| RunError::Body(Box::new(e)))?;
    let errs: std::sync::Mutex<Vec<Option<BodyError>>> =
        std::sync::Mutex::new((0..world).map(|_| None).collect());
    std::thread::scope(|scope| -> Result<(), RunError> {
        let mut handles = Vec::new();
        for i in 0..world {
            let mut row = [-1; MAX_RANKS];
            row[..world as usize].copy_from_slice(&fds[i as usize][..world as usize]);
            let mut rank = Box::new(Rank::init(i, world, &row[..world as usize], opts));
            let body_ref = &body;
            let ctx_ref = &ctx;
            let errs_ref = &errs;
            let h = std::thread::Builder::new()
                .name(format!("tp-tcp-{i}"))
                .spawn_scoped(scope, move || {
                    let c = rank.iface();
                    if let Err(e) = body_ref(c, i, ctx_ref) {
                        c.abort();
                        errs_ref.lock().expect("errs")[i as usize] = Some(e);
                    }
                    rank.deinit();
                });
            match h {
                Ok(handle) => handles.push(handle),
                Err(e) => {
                    for h in handles {
                        if h.join().is_err() {
                            return Err(RunError::Panic);
                        }
                    }
                    return Err(RunError::Spawn(Box::new(e)));
                }
            }
        }
        for h in handles {
            if h.join().is_err() {
                return Err(RunError::Panic);
            }
        }
        Ok(())
    })?;
    let mut errs = errs.into_inner().expect("errs");
    for e in errs.iter_mut() {
        if let Some(e) = e.take() {
            return Err(RunError::Body(e));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    #![allow(clippy::needless_range_loop)]
    use super::*;
    use crate::tp::host::tests;

    const OPTS: Options = Options {
        timeout_ns: 5 * 1_000_000_000,
    };

    fn addr(b: &mut [u8]) -> DevicePtr {
        b.as_mut_ptr() as DevicePtr
    }

    fn named(e: &(dyn std::error::Error + 'static)) -> bool {
        matches!(
            e.downcast_ref::<Error>(),
            Some(
                Error::Aborted
                    | Error::Invalid
                    | Error::Timeout
                    | Error::PeerFailed
            )
        )
    }

    fn pair() -> [Rank; 2] {
        let fds = loopback(2).expect("loopback");
        [
            Rank::init(0, 2, &[-1, fds[0][1]], OPTS),
            Rank::init(1, 2, &[fds[1][0], -1], OPTS),
        ]
    }

    fn body_err<E: std::error::Error + Send + Sync + 'static>(e: E) -> BodyError {
        Box::new(e)
    }

    fn expect_err(res: Result<(), Error>, want: Error) {
        assert_eq!(res, Err(want));
    }

    /// Upstream: `tcp_test.zig:47  test "every call on two, three and four ranks over TCP equals the reference"`.
    #[test]
    fn every_call_on_two_three_four_ranks_over_tcp_equals_reference() {
        run(2, OPTS, (), tests::calls_go).expect("2");
        run(3, OPTS, (), tests::calls_go).expect("3");
        run(4, OPTS, (), tests::calls_go).expect("4");
    }

    /// Upstream: `tcp_test.zig:53  test "exchange, send and recv over TCP between two ranks, and in pairs of four"`.
    #[test]
    fn exchange_send_and_recv_over_tcp() {
        run(2, OPTS, (), tests::pairwise_go).expect("2");
        run(4, OPTS, (), tests::pairwise_go).expect("4");
    }

    /// Upstream: `tcp_test.zig:58  test "a desynchronised call over TCP is refused on every rank"`.
    #[test]
    fn a_desynchronised_call_over_tcp_is_refused_on_every_rank() {
        run(2, OPTS, (), tests::desync_go).expect("desync");
        run(2, OPTS, (), tests::var_desync_go).expect("var desync");
    }

    /// Upstream: `tcp_test.zig:64  const FieldDesync`.
    fn field_desync_go(c: Collective, rank: u32, field: &u8) -> Result<(), BodyError> {
        let mut a = [0u8; 8];
        let mut b = [0u8; 16];
        let r = match *field {
            0 => {
                if rank == 0 {
                    c.all_reduce(addr(&mut a), addr(&mut b), 8, DType::U8, Op::Sum, 0)
                } else {
                    c.all_gather(addr(&mut a), addr(&mut b), 8, DType::U8, 0)
                }
            }
            1 => c.all_reduce(
                addr(&mut a),
                addr(&mut b),
                8,
                DType::U8,
                if rank == 0 { Op::Sum } else { Op::Max },
                0,
            ),
            _ => c.all_reduce(
                addr(&mut a),
                addr(&mut b),
                4,
                if rank == 0 { DType::F16 } else { DType::Bf16 },
                Op::Sum,
                0,
            ),
        };
        match r {
            Ok(()) => Err(body_err(std::io::Error::other("ShouldHaveFailed"))),
            Err(e) if e == Error::Invalid || e == Error::Aborted => Ok(()),
            Err(e) => Err(body_err(e)),
        }
    }

    /// Upstream: `tcp_test.zig:82  test "ranks that differ only in the call, the op or the type are refused over TCP"`.
    #[test]
    fn ranks_that_differ_only_in_call_op_or_type_are_refused() {
        for f in 0..3u8 {
            run(2, OPTS, f, field_desync_go).expect("field desync");
        }
    }

    /// Upstream: `tcp_test.zig:88  const PartDesync`.
    fn part_desync_go(c: Collective, rank: u32, _: &()) -> Result<(), BodyError> {
        // Reach the concrete Rank the interface points at, as upstream casts.
        let r = unsafe { &mut *(c.ptr as *mut Rank) };
        r.part = rank;
        let mut a = [0u8; 8];
        let mut b = [0u8; 16];
        match c.all_gather(addr(&mut a), addr(&mut b), 8, DType::U8, 0) {
            Ok(()) => Err(body_err(std::io::Error::other("ShouldHaveFailed"))),
            Err(e) if e == Error::Invalid || e == Error::Aborted => Ok(()),
            Err(e) => Err(body_err(e)),
        }
    }

    /// Upstream: `tcp_test.zig:97  test "ranks that differ only in the part number are refused over TCP"`.
    #[test]
    fn ranks_that_differ_only_in_part_number_are_refused() {
        run(2, OPTS, (), part_desync_go).expect("part desync");
    }

    /// Upstream: `tcp_test.zig:101  test "abort over TCP frees a peer waiting in a collective"`.
    #[test]
    fn abort_over_tcp_frees_a_peer_waiting_in_a_collective() {
        run(2, OPTS, (), tests::aborts_go).expect("abort");
    }

    /// Upstream: `tcp_test.zig:105  test "a variable-length all-gather over TCP moves each rank's length"`.
    #[test]
    fn variable_length_all_gather_over_tcp_moves_each_ranks_length() {
        run(2, OPTS, 0u32, tests::var_gather_go).expect("2");
        run(3, OPTS, 0u32, tests::var_gather_go).expect("3");
    }

    fn kind_ok_go(c: Collective, _: u32, _: &()) -> Result<(), BodyError> {
        assert_eq!(Kind::Tcp, c.kind());
        c.barrier()?;
        Ok(())
    }

    /// Upstream: `tcp_test.zig:120  test "the TCP Kind names itself"`.
    #[test]
    fn the_tcp_kind_names_itself() {
        run(2, OPTS, (), kind_ok_go).expect("kind");
    }

    /// Upstream: `tcp_test.zig:126  const Late`.
    fn late_go(c: Collective, rank: u32, _: &()) -> Result<(), BodyError> {
        let mut a = [rank as u8; 16];
        let mut b = [0u8; 32];
        if rank == 1 {
            sock::sleep_ns(400 * 1_000_000);
            match c.all_gather(addr(&mut a), addr(&mut b), 16, DType::U8, 0) {
                Ok(()) => {
                    assert_eq!(&[0u8; 16], &b[..16]);
                    assert_eq!(&[1u8; 16], &b[16..32]);
                }
                Err(e) => {
                    let be: BodyError = Box::new(e);
                    assert!(named(be.as_ref()));
                }
            }
            match c.all_gather(addr(&mut a), addr(&mut b), 16, DType::U8, 0) {
                Ok(()) => return Err(body_err(std::io::Error::other("ShouldHaveFailed"))),
                Err(e) => {
                    let be: BodyError = Box::new(e);
                    assert!(named(be.as_ref()));
                }
            }
            return Ok(());
        }
        let t0 = sock::now_ns();
        expect_err(
            c.all_gather(addr(&mut a), addr(&mut b), 16, DType::U8, 0),
            Error::Timeout,
        );
        assert!(sock::now_ns() - t0 < 1_000_000_000);
        expect_err(c.check(), Error::Timeout);
        expect_err(
            c.all_gather(addr(&mut a), addr(&mut b), 16, DType::U8, 0),
            Error::Aborted,
        );
        Ok(())
    }

    /// Upstream: `tcp_test.zig:150  test "a frame that does not come by the deadline is Timeout, and the communicator is closed"`.
    #[test]
    fn a_missing_frame_by_deadline_is_timeout_and_closes_the_communicator() {
        run(
            2,
            Options {
                timeout_ns: 150 * 1_000_000,
            },
            (),
            late_go,
        )
        .expect("late");
    }

    /// Upstream: `tcp_test.zig:155  test "a peer that hangs up without an abort is PeerFailed"`.
    #[test]
    fn a_peer_hang_up_without_an_abort_is_peer_failed() {
        let fds = loopback(2).expect("loopback");
        let mut r0 = Rank::init(0, 2, &[-1, fds[0][1]], OPTS);
        sock::close(fds[1][0]);
        let mut a = [0u8; 8];
        let mut b = [0u8; 16];
        let interface = r0.iface();
        expect_err(
            interface.all_gather(addr(&mut a), addr(&mut b), 8, DType::U8, 0),
            Error::PeerFailed,
        );
        expect_err(interface.check(), Error::PeerFailed);
        r0.deinit();
    }

    fn cpu_ns() -> u64 {
        let mut ts: libc::timespec = unsafe { std::mem::zeroed() };
        unsafe {
            libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut ts);
        }
        ts.tv_sec as u64 * 1_000_000_000 + ts.tv_nsec as u64
    }

    /// Upstream: `tcp_test.zig:171  test "a peer outside the call that hangs up partway through a header is not polled in a busy loop"`.
    #[test]
    fn a_peer_that_hangs_up_partway_through_a_header_is_not_polled_in_a_busy_loop() {
        let fds = loopback(3).expect("loopback");
        let mut r0 = Rank::init(
            0,
            3,
            &[-1, fds[0][1], fds[0][2]],
            Options {
                timeout_ns: 300 * 1_000_000,
            },
        );
        assert!(sock::send_all(fds[2][0], b"0123456789").is_ok());
        sock::close(fds[2][0]);
        let mut b = [0u8; 8];
        let c0 = cpu_ns();
        let t0 = sock::now_ns();
        let interface = r0.iface();
        expect_err(
            interface.recv(addr(&mut b), 8, DType::U8, 1, 0),
            Error::Timeout,
        );
        assert!(cpu_ns() - c0 < (sock::now_ns() - t0) / 4);
        for fd in [fds[1][0], fds[1][2], fds[2][1]] {
            sock::close(fd);
        }
        r0.deinit();
    }

    /// Upstream: `tcp_test.zig:186  const Big`.
    fn big_go(c: Collective, rank: u32, _: &()) -> Result<(), BodyError> {
        let n = 4usize << 20;
        let mut mine = vec![0u8; n];
        let mut out = vec![0u8; n * c.world() as usize];
        reference::fill(&mut mine, DType::U8, rank, 99);
        c.all_gather(addr(&mut mine), addr(&mut out), n, DType::U8, 0)?;
        let mut want = vec![0u8; n];
        for q in 0..c.world() {
            reference::fill(&mut want, DType::U8, q, 99);
            assert_eq!(&want, &out[q as usize * n..(q as usize + 1) * n]);
        }
        let fl = n / 4;
        reference::fill(&mut mine, DType::F32, rank, 5);
        let mut ins = vec![0u8; n * c.world() as usize];
        for q in 0..c.world() {
            reference::fill(
                &mut ins[q as usize * n..(q as usize + 1) * n],
                DType::F32,
                q,
                5,
            );
        }
        let views: Vec<&[u8]> = (0..c.world())
            .map(|q| &ins[q as usize * n..(q as usize + 1) * n])
            .collect();
        reference::reduce(&mut want, &views, DType::F32, Op::Sum);
        c.all_reduce(addr(&mut mine), addr(&mut mine), fl, DType::F32, Op::Sum, 0)?;
        assert_eq!(&want, &mine);
        Ok(())
    }

    /// Upstream: `tcp_test.zig:213  test "frames far past the socket buffers move both ways at once, bit for bit"`.
    #[test]
    fn frames_far_past_socket_buffers_move_both_ways_at_once() {
        run(2, OPTS, (), big_go).expect("2");
        run(3, OPTS, (), big_go).expect("3");
    }

    #[derive(Clone, Copy)]
    struct RankPtr(*mut Rank);
    // SAFETY: tests hand each pointer to exactly one calling thread at a
    // time; `abort` is the one cross-thread call and uses atomics/locks.
    unsafe impl Send for RankPtr {}
    // SAFETY: as above; `iface` only takes the raw address.
    unsafe impl Sync for RankPtr {}
    impl RankPtr {
        fn iface(self) -> Collective {
            // SAFETY: the pointed-to Rank outlives the thread scope.
            unsafe { (*self.0).iface() }
        }
    }

    fn recv_from_other(r: RankPtr, peer: u32, out: &mut u8) {
        let mut buf = [0u8; 8];
        let c = r.iface();
        *out = match c.recv(addr(&mut buf), 8, DType::U8, peer, 0) {
            Ok(()) => 99,
            Err(Error::Aborted) => 1,
            Err(Error::Timeout) => 2,
            Err(Error::PeerFailed) => 3,
            Err(_) => 4,
        };
    }

    /// Upstream: `tcp_test.zig:220  test "abort from another thread wakes this rank's wait and the peer's, both as Aborted"`.
    #[test]
    fn abort_from_another_thread_wakes_both_waits_as_aborted() {
        let mut rs = pair();
        let p0 = RankPtr(&mut rs[0] as *mut Rank);
        let p1 = RankPtr(&mut rs[1] as *mut Rank);
        let mut e0 = 0u8;
        let mut e1 = 0u8;
        std::thread::scope(|s| {
            let h1 = s.spawn(|| recv_from_other(p1, 0, &mut e1));
            let h0 = s.spawn(|| recv_from_other(p0, 1, &mut e0));
            let ta = s.spawn(|| {
                sock::sleep_ns(50 * 1_000_000);
                p0.iface().abort();
            });
            ta.join().unwrap();
            h1.join().unwrap();
            h0.join().unwrap();
        });
        assert_eq!(1, e0);
        assert_eq!(1, e1);
        let c1 = RankPtr(&mut rs[1] as *mut Rank).iface();
        expect_err(c1.check(), Error::Aborted);
        rs[0].deinit();
        rs[1].deinit();
    }

    /// Upstream: `tcp_test.zig:240  test "an abort in the middle of a frame never lets the peer finish that call"`.
    #[test]
    fn abort_in_the_middle_of_a_frame_never_lets_the_peer_finish() {
        let mut rs = pair();
        let fd0 = rs[0].fds[1];
        let fd1 = rs[1].fds[0];
        for fd in [fd0, fd1] {
            for opt in [libc::SO_SNDBUF, libc::SO_RCVBUF] {
                let size: libc::c_int = 64 << 10;
                unsafe {
                    libc::setsockopt(
                        fd,
                        libc::SOL_SOCKET,
                        opt,
                        &size as *const _ as *const c_void,
                        std::mem::size_of::<libc::c_int>() as libc::socklen_t,
                    );
                }
            }
        }
        let n = 32usize << 20;
        let p0 = RankPtr(&mut rs[0] as *mut Rank);
        let p1 = RankPtr(&mut rs[1] as *mut Rank);
        let mut e0 = 0u8;
        let mut e1 = 0u8;
        std::thread::scope(|s| {
            let h = s.spawn(|| {
                sock::sleep_ns(50 * 1_000_000);
                p0.iface().abort();
            });
            let gather = |p: RankPtr, ok: &mut u8| {
                let c = p.iface();
                let mut mine = vec![7u8; n];
                let mut out = vec![0u8; 2 * n];
                *ok = match c.all_gather(addr(&mut mine), addr(&mut out), n, DType::U8, 0) {
                    Ok(()) => 0,
                    Err(Error::Aborted) => 1,
                    Err(Error::Invalid) => 2,
                    Err(Error::Timeout) => 3,
                    Err(Error::PeerFailed) => 4,
                    _ => 5,
                };
            };
            gather(p0, &mut e0);
            h.join().unwrap();
            gather(p1, &mut e1);
        });
        assert_eq!(1, e0);
        assert!((1..=4).contains(&e1));
        rs[0].deinit();
        rs[1].deinit();
    }

    /// Upstream: `tcp_test.zig:258  test "a frame that cannot be sent fails the call, even when the peer's frame arrives"`.
    #[test]
    fn a_frame_that_cannot_be_sent_fails_the_call_even_when_peers_arrives() {
        let mut rs = pair();
        unsafe {
            libc::shutdown(rs[0].fds[1], libc::SHUT_WR);
        }
        let p0 = RankPtr(&mut rs[0] as *mut Rank);
        let p1 = RankPtr(&mut rs[1] as *mut Rank);
        let mut e0 = 0u8;
        let mut e1 = 0u8;
        std::thread::scope(|s| {
            let h = s.spawn(|| {
                let c = p1.iface();
                let mut a = [7u8; 64];
                let mut b = [0u8; 128];
                e1 = match c.all_gather(addr(&mut a), addr(&mut b), 64, DType::U8, 0) {
                    Ok(()) => 0,
                    Err(Error::Aborted) => 1,
                    Err(Error::Invalid) => 2,
                    Err(Error::Timeout) => 3,
                    Err(Error::PeerFailed) => 4,
                    Err(_) => 5,
                };
            });
            {
                let c = p0.iface();
                let mut a = [7u8; 64];
                let mut b = [0u8; 128];
                e0 = match c.all_gather(addr(&mut a), addr(&mut b), 64, DType::U8, 0) {
                    Ok(()) => 0,
                    Err(Error::PeerFailed) => 4,
                    Err(_) => 9,
                };
            }
            h.join().unwrap();
        });
        assert_eq!(4, e0);
        let c = p0.iface();
        expect_err(c.check(), Error::PeerFailed);
        assert!((1..=4).contains(&e1));
        rs[0].deinit();
        rs[1].deinit();
    }

    /// Upstream: `tcp_test.zig:274  test "with three ranks, an abort ends a wait that does not involve the rank that aborted"`.
    #[test]
    fn with_three_ranks_an_abort_ends_an_unrelated_wait() {
        let fds = loopback(3).expect("loopback");
        let mut rs: Vec<Rank> = (0..3)
            .map(|i| Rank::init(i, 3, &fds[i as usize][..3], OPTS))
            .collect();
        let p0 = RankPtr(&mut rs[0] as *mut Rank);
        let p2 = RankPtr(&mut rs[2] as *mut Rank);
        let mut e0 = 0u8;
        std::thread::scope(|s| {
            let h = s.spawn(|| {
                sock::sleep_ns(50 * 1_000_000);
                p2.iface().abort();
            });
            recv_from_other(p0, 1, &mut e0);
            h.join().unwrap();
        });
        assert_eq!(1, e0);
        for r in rs.iter_mut() {
            r.deinit();
        }
    }
}
