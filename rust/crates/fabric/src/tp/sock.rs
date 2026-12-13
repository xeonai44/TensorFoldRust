//! TCP for the bootstrap and the fate channel: listen, accept and connect
//! with deadlines, whole sends and receives.
//!
//! Port of `zig/src/fabric/tp/sock.zig` (280 lines) over libc, as the source
//! is. The sibling `stage/net.zig` port (`stage_net.rs`) shares the clock and
//! sleep; this module keeps its own file's semantics (a wildcard listener,
//! blocking accepted sockets, the connect flags restored).

use std::mem::size_of;

pub type Fd = std::os::raw::c_int;

/// The link's refusals.
///
/// Upstream: `sock.zig:8  pub const Error`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    SocketFailed,
    AddressUnresolved,
    AddressInUse,
    AddressNotLocal,
    Timeout,
    Closed,
    Interrupted,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::SocketFailed => "SocketFailed",
            Error::AddressUnresolved => "AddressUnresolved",
            Error::AddressInUse => "AddressInUse",
            Error::AddressNotLocal => "AddressNotLocal",
            Error::Timeout => "Timeout",
            Error::Closed => "Closed",
            Error::Interrupted => "Interrupted",
        })
    }
}

impl std::error::Error for Error {}

/// MSG_NOSIGNAL where the platform has it (macOS sets SO_NOSIGPIPE instead).
#[cfg(any(target_os = "linux", target_os = "android"))]
const NOSIGNAL: std::os::raw::c_int = libc::MSG_NOSIGNAL;
#[cfg(not(any(target_os = "linux", target_os = "android")))]
const NOSIGNAL: std::os::raw::c_int = 0;

/// The monotonic clock in ns.
///
/// Upstream: `sock.zig:10  pub fn nowNs`.
pub fn now_ns() -> u64 {
    unsafe {
        let mut ts: libc::timespec = std::mem::zeroed();
        libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut ts);
        (ts.tv_sec as u64) * 1_000_000_000 + ts.tv_nsec as u64
    }
}

/// Sleep, retrying on interruption.
///
/// Upstream: `sock.zig:16  pub fn sleepNs`.
pub fn sleep_ns(ns: u64) {
    let mut ts = libc::timespec {
        tv_sec: (ns / 1_000_000_000) as libc::time_t,
        tv_nsec: (ns % 1_000_000_000) as _,
    };
    while unsafe { libc::nanosleep(&ts, &mut ts) } != 0 {}
}

fn set_int(fd: Fd, level: libc::c_int, name: libc::c_int, value: libc::c_int) {
    unsafe {
        libc::setsockopt(
            fd,
            level,
            name,
            &value as *const _ as *const libc::c_void,
            size_of::<libc::c_int>() as libc::socklen_t,
        );
    }
}

/// TCP_NODELAY (frames are tiny and latency matters) and keepalive (a
/// vanished host fails a read in ~90 s, not never).
///
/// Upstream: `sock.zig:22  fn tune`.
fn tune(fd: Fd) {
    set_int(fd, libc::IPPROTO_TCP, libc::TCP_NODELAY, 1);
    set_int(fd, libc::SOL_SOCKET, libc::SO_KEEPALIVE, 1);
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    set_int(fd, libc::SOL_SOCKET, libc::SO_NOSIGPIPE, 1);
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    set_int(fd, libc::IPPROTO_TCP, libc::TCP_KEEPALIVE, 30);
    #[cfg(any(target_os = "linux", target_os = "android"))]
    set_int(fd, libc::IPPROTO_TCP, libc::TCP_KEEPIDLE, 30);
    set_int(fd, libc::IPPROTO_TCP, libc::TCP_KEEPINTVL, 10);
    set_int(fd, libc::IPPROTO_TCP, libc::TCP_KEEPCNT, 6);
}

/// The IPv4 address and port `host` names.
///
/// Upstream: `sock.zig:50  fn resolve`.
fn resolve(host: &str, port: u16) -> Result<libc::sockaddr_in, Error> {
    if host.len() >= 256 {
        return Err(Error::AddressUnresolved);
    }
    let name = std::ffi::CString::new(host).map_err(|_| Error::AddressUnresolved)?;
    unsafe {
        let mut hints: libc::addrinfo = std::mem::zeroed();
        hints.ai_family = libc::AF_INET;
        hints.ai_socktype = libc::SOCK_STREAM;
        let mut res: *mut libc::addrinfo = std::ptr::null_mut();
        if libc::getaddrinfo(name.as_ptr(), std::ptr::null(), &hints, &mut res) != 0 {
            return Err(Error::AddressUnresolved);
        }
        // SAFETY: getaddrinfo with AF_INET/SOCK_STREAM returned an IPv4
        // socket address; it stays valid until freeaddrinfo.
        let mut addr = *((*res).ai_addr as *const libc::sockaddr_in);
        libc::freeaddrinfo(res);
        addr.sin_port = port.to_be();
        Ok(addr)
    }
}

/// Rank 0's listening socket on `host` (one of this machine's IPv4
/// addresses; "0.0.0.0": all of them) at `port`.
///
/// Upstream: `sock.zig:35  pub fn listen`.
pub fn listen(host: &str, port: u16) -> Result<Fd, Error> {
    let addr = resolve(host, port)?;
    let fd = unsafe { libc::socket(libc::AF_INET, libc::SOCK_STREAM, 0) };
    if fd < 0 {
        return Err(Error::SocketFailed);
    }
    unsafe {
        libc::fcntl(fd, libc::F_SETFD, libc::FD_CLOEXEC);
    }
    let one: libc::c_int = 1;
    unsafe {
        libc::setsockopt(
            fd,
            libc::SOL_SOCKET,
            libc::SO_REUSEADDR,
            &one as *const _ as *const libc::c_void,
            size_of::<libc::c_int>() as libc::socklen_t,
        );
    }
    let rc = unsafe {
        libc::bind(
            fd,
            &addr as *const _ as *const libc::sockaddr,
            size_of::<libc::sockaddr_in>() as libc::socklen_t,
        )
    };
    if rc != 0 {
        let errno = std::io::Error::last_os_error().raw_os_error();
        unsafe { libc::close(fd) };
        return Err(if errno == Some(libc::EADDRNOTAVAIL) {
            Error::AddressNotLocal
        } else {
            Error::AddressInUse
        });
    }
    if unsafe { libc::listen(fd, 64) } != 0 {
        unsafe { libc::close(fd) };
        return Err(Error::SocketFailed);
    }
    Ok(fd)
}

/// Where rank 0 listens; `fallback`: every interface, because `master` was
/// loopback without being written as one.
///
/// Upstream: `sock.zig:65  pub const Listen`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Listen<'h> {
    pub host: &'h str,
    pub fallback: bool,
}

/// `TF_TP_LISTEN` (`given`) as given, unresolved; else `master` as [`pick`]
/// decides from its resolved address.
///
/// Upstream: `sock.zig:68  pub fn listenHost`.
pub fn listen_host<'h>(given: Option<&'h str>, master: &'h str) -> Result<Listen<'h>, Error> {
    if let Some(l) = given {
        return Ok(Listen {
            host: l,
            fallback: false,
        });
    }
    let addr = resolve(master, 0)?;
    Ok(pick(master, addr.sin_addr.s_addr))
}

/// `master`, unless its address `addr` (network order) is loopback while
/// `master` names no loopback itself.
///
/// Upstream: `sock.zig:74  pub fn pick`.
pub fn pick(master: &str, addr: u32) -> Listen<'_> {
    let looped = addr.to_ne_bytes()[0] == 127;
    let written = master == "localhost" || master.starts_with("127.");
    if looped && !written {
        Listen {
            host: "0.0.0.0",
            fallback: true,
        }
    } else {
        Listen {
            host: master,
            fallback: false,
        }
    }
}

/// One connection before `deadline_ns` (monotonic).
///
/// Upstream: `sock.zig:81  pub fn accept`.
pub fn accept(fd: Fd, deadline_ns: u64) -> Result<Fd, Error> {
    loop {
        wait_readable(fd, deadline_ns)?;
        let conn = unsafe { libc::accept(fd, std::ptr::null_mut(), std::ptr::null_mut()) };
        if conn >= 0 {
            unsafe {
                libc::fcntl(conn, libc::F_SETFD, libc::FD_CLOEXEC);
            }
            tune(conn);
            return Ok(conn);
        }
    }
}

/// Connects to `host:port`, retrying every 50 ms (the master may not listen
/// yet) until `deadline_ns`.
///
/// Upstream: `sock.zig:94  pub fn connect`.
pub fn connect(host: &str, port: u16, deadline_ns: u64) -> Result<Fd, Error> {
    if host.len() >= 256 {
        return Err(Error::AddressUnresolved);
    }
    loop {
        if let Ok(addr) = resolve(host, port) {
            let fd = unsafe { libc::socket(libc::AF_INET, libc::SOCK_STREAM, 0) };
            if fd < 0 {
                return Err(Error::SocketFailed);
            }
            unsafe {
                libc::fcntl(fd, libc::F_SETFD, libc::FD_CLOEXEC);
            }
            if connect_before(fd, &addr, deadline_ns) {
                tune(fd);
                return Ok(fd);
            }
            unsafe { libc::close(fd) };
        }
        if now_ns() >= deadline_ns {
            return Err(Error::Timeout);
        }
        sleep_ns(50 * 1_000_000);
    }
}

/// Starts a non-blocking connect and waits for it, restoring the flags.
///
/// Upstream: `sock.zig:112  fn connectBefore`.
fn connect_before(fd: Fd, address: &libc::sockaddr_in, deadline: u64) -> bool {
    let flags = unsafe { libc::fcntl(fd, libc::F_GETFL) };
    if flags < 0 {
        return false;
    }
    if unsafe { libc::fcntl(fd, libc::F_SETFL, flags | libc::O_NONBLOCK) } < 0 {
        return false;
    }
    let rc = unsafe {
        libc::connect(
            fd,
            address as *const _ as *const libc::sockaddr,
            size_of::<libc::sockaddr_in>() as libc::socklen_t,
        )
    };
    let ok = if rc == 0 {
        true
    } else if std::io::Error::last_os_error().raw_os_error() != Some(libc::EINPROGRESS) {
        false
    } else if wait_writable(fd, deadline).is_ok() {
        let mut err: libc::c_int = 0;
        let mut size = size_of::<libc::c_int>() as libc::socklen_t;
        unsafe {
            libc::getsockopt(
                fd,
                libc::SOL_SOCKET,
                libc::SO_ERROR,
                &mut err as *mut _ as *mut libc::c_void,
                &mut size,
            ) == 0
                && err == 0
        }
    } else {
        false
    };
    unsafe {
        libc::fcntl(fd, libc::F_SETFL, flags);
    }
    ok
}

/// Until `fd` is ready for `events`, or Timeout at `deadline`.
fn wait(fd: Fd, events: libc::c_short, deadline: u64) -> Result<(), Error> {
    loop {
        let now = now_ns();
        if now >= deadline {
            return Err(Error::Timeout);
        }
        let mut p = [libc::pollfd {
            fd,
            events,
            revents: 0,
        }];
        let ms = (((deadline - now) / 1_000_000) + 1).min(1000) as libc::c_int;
        if unsafe { libc::poll(p.as_mut_ptr(), 1, ms) } > 0 {
            return Ok(());
        }
    }
}

/// Upstream: `sock.zig:126  fn waitWritable`.
fn wait_writable(fd: Fd, deadline: u64) -> Result<(), Error> {
    wait(fd, libc::POLLOUT, deadline)
}

/// Upstream: `sock.zig:147  fn waitReadable`.
fn wait_readable(fd: Fd, deadline_ns: u64) -> Result<(), Error> {
    wait(fd, libc::POLLIN, deadline_ns)
}

/// Every byte of `bytes` before `deadline`, or Closed when the peer is gone.
///
/// Upstream: `sock.zig:136  pub fn sendBefore`.
pub fn send_before(fd: Fd, bytes: &[u8], deadline: u64) -> Result<(), Error> {
    let mut at: usize = 0;
    while at < bytes.len() {
        wait_writable(fd, deadline)?;
        let n = unsafe {
            libc::send(
                fd,
                bytes[at..].as_ptr().cast(),
                bytes.len() - at,
                NOSIGNAL | libc::MSG_DONTWAIT,
            )
        };
        if n < 0 {
            let e = std::io::Error::last_os_error().raw_os_error();
            if e == Some(libc::EINTR) || e == Some(libc::EAGAIN) {
                continue;
            }
        }
        if n <= 0 {
            return Err(Error::Closed);
        }
        at += n as usize;
    }
    Ok(())
}

/// Every byte of `bytes`, or Closed.
///
/// Upstream: `sock.zig:159  pub fn sendAll`.
pub fn send_all(fd: Fd, bytes: &[u8]) -> Result<(), Error> {
    let mut off: usize = 0;
    while off < bytes.len() {
        let n = unsafe {
            libc::send(
                fd,
                bytes[off..].as_ptr().cast(),
                bytes.len() - off,
                NOSIGNAL,
            )
        };
        if n <= 0 {
            if n < 0 && std::io::Error::last_os_error().raw_os_error() == Some(libc::EINTR) {
                continue;
            }
            return Err(Error::Closed);
        }
        off += n as usize;
    }
    Ok(())
}

/// Fills `out` before `deadline_ns` (None: no deadline), or Closed at the
/// end of the stream.
///
/// Upstream: `sock.zig:172  pub fn recvExact`.
pub fn recv_exact(fd: Fd, out: &mut [u8], deadline_ns: Option<u64>) -> Result<(), Error> {
    let mut off: usize = 0;
    while off < out.len() {
        if let Some(d) = deadline_ns {
            wait_readable(fd, d)?;
        }
        let n = unsafe { libc::recv(fd, out[off..].as_mut_ptr().cast(), out.len() - off, 0) };
        if n <= 0 {
            if n < 0 && std::io::Error::last_os_error().raw_os_error() == Some(libc::EINTR) {
                continue;
            }
            return Err(Error::Closed);
        }
        off += n as usize;
    }
    Ok(())
}

/// A non-blocking send of the whole of `bytes` if the socket buffer has room
/// (false: dropped, or the peer is gone).
///
/// Upstream: `sock.zig:186  pub fn trySend`.
pub fn try_send(fd: Fd, bytes: &[u8]) -> bool {
    let n = unsafe {
        libc::send(
            fd,
            bytes.as_ptr().cast(),
            bytes.len(),
            NOSIGNAL | libc::MSG_DONTWAIT,
        )
    };
    n == bytes.len() as isize
}

/// Ends the stream both ways, the descriptor kept.
///
/// Upstream: `sock.zig:191  pub fn hangup`.
pub fn hangup(fd: Fd) {
    unsafe {
        libc::shutdown(fd, libc::SHUT_RDWR);
    }
}

/// Upstream: `sock.zig:195  pub fn close`.
pub fn close(fd: Fd) {
    unsafe {
        libc::close(fd);
    }
}

/// This host's identity (the kernel's boot id, else the host name): ranks
/// with equal ids share memory.
///
/// Upstream: `sock.zig:200  pub fn hostId`.
pub fn host_id(out: &mut [u8; 64]) -> &[u8] {
    out.fill(0);
    let fd = unsafe { libc::open(c"/proc/sys/kernel/random/boot_id".as_ptr(), libc::O_RDONLY) };
    if fd >= 0 {
        let n = unsafe { libc::read(fd, out.as_mut_ptr().cast(), out.len()) };
        unsafe { libc::close(fd) };
        if n > 0 {
            let text = &out[..n as usize];
            let start = text
                .iter()
                .position(|&b| b != b' ' && b != b'\n')
                .unwrap_or(text.len());
            let end = text
                .iter()
                .rposition(|&b| b != b' ' && b != b'\n')
                .map_or(start, |e| e + 1);
            return &text[start..end];
        }
    }
    if unsafe { libc::gethostname(out.as_mut_ptr().cast(), out.len()) } != 0 {
        return b"";
    }
    let end = out.iter().position(|&b| b == 0).unwrap_or(out.len());
    &out[..end]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bound_addr(fd: Fd) -> u32 {
        let mut addr: libc::sockaddr_in = unsafe { std::mem::zeroed() };
        let mut len = size_of::<libc::sockaddr_in>() as libc::socklen_t;
        assert_eq!(
            unsafe { libc::getsockname(fd, &mut addr as *mut _ as *mut libc::sockaddr, &mut len) },
            0
        );
        addr.sin_addr.s_addr
    }

    fn expect_listen(host: &str, fallback: bool, got: Listen<'_>) {
        assert_eq!(host, got.host);
        assert_eq!(fallback, got.fallback);
    }

    /// Upstream: `sock.zig:212  test "a listener and a client trade bytes and
    /// see the hang-up"`.
    #[test]
    fn a_listener_and_a_client_trade_bytes_and_see_the_hang_up() {
        let l = listen("127.0.0.1", 0).expect("a listener");
        let port = {
            let mut addr: libc::sockaddr_in = unsafe { std::mem::zeroed() };
            let mut len = size_of::<libc::sockaddr_in>() as libc::socklen_t;
            assert_eq!(
                unsafe {
                    libc::getsockname(l, &mut addr as *mut _ as *mut libc::sockaddr, &mut len)
                },
                0
            );
            u16::from_be(addr.sin_port)
        };
        let deadline = now_ns() + 5_000_000_000;
        let a = connect("localhost", port, deadline).expect("a client");
        let b = accept(l, deadline).expect("a connection");
        send_all(a, b"hello").expect("sent");
        let mut got = [0u8; 5];
        recv_exact(b, &mut got, Some(deadline)).expect("received");
        assert_eq!(&got, b"hello");
        assert_eq!(
            recv_exact(b, &mut got, Some(now_ns() + 20_000_000)),
            Err(Error::Timeout)
        );
        hangup(a);
        assert_eq!(recv_exact(b, &mut got, Some(deadline)), Err(Error::Closed));
        close(a);
        close(b);
        close(l);
    }

    /// Upstream: `sock.zig:233  test "listen: the named address alone, every
    /// address only when asked, and an address this machine lacks refused"`.
    #[test]
    fn listen_takes_the_named_address_alone_and_refuses_a_missing_one() {
        let one = listen("127.0.0.1", 0).expect("a listener");
        // Not 0.0.0.0.
        assert_eq!(bound_addr(one), u32::from_ne_bytes([127, 0, 0, 1]));
        close(one);
        let all = listen("0.0.0.0", 0).expect("a listener");
        assert_eq!(bound_addr(all), 0);
        close(all);
        // TEST-NET-1: on no machine.
        assert_eq!(listen("192.0.2.1", 0), Err(Error::AddressNotLocal));
        assert_eq!(
            listen("no-such-host.invalid", 0),
            Err(Error::AddressUnresolved)
        );
    }

    /// Upstream: `sock.zig:251  test "listen host: an IP master is the
    /// address, a hostname on loopback falls back to every interface,
    /// TF_TP_LISTEN wins"`.
    #[test]
    fn listen_host_picks_the_master_address_and_tf_tp_listen_wins() {
        let ip = |a: u8, b: u8, c: u8, d: u8| u32::from_ne_bytes([a, b, c, d]);
        // An IP literal master is where rank 0 listens.
        expect_listen("192.0.2.7", false, pick("192.0.2.7", ip(192, 0, 2, 7)));
        // A hostname /etc/hosts maps to 127.0.1.1 (Debian's default): every
        // interface, and a fallback to warn about.
        expect_listen("0.0.0.0", true, pick("node0", ip(127, 0, 1, 1)));
        // Loopback written as loopback stays loopback: one machine's ranks.
        expect_listen("localhost", false, pick("localhost", ip(127, 0, 0, 1)));
        expect_listen("127.0.0.1", false, pick("127.0.0.1", ip(127, 0, 0, 1)));
        // A hostname on a link address is that address.
        expect_listen("node0", false, pick("node0", ip(10, 0, 0, 1)));
        // TF_TP_LISTEN wins, unresolved and whatever master is.
        expect_listen(
            "0.0.0.0",
            false,
            listen_host(Some("0.0.0.0"), "no-such-host.invalid").expect("given wins"),
        );
        expect_listen(
            "192.0.2.9",
            false,
            listen_host(Some("192.0.2.9"), "localhost").expect("given wins"),
        );
        // Resolved for real: localhost binds loopback and nothing else.
        let at = listen_host(None, "localhost").expect("resolved");
        let l = listen(at.host, 0).expect("a listener");
        assert_eq!(bound_addr(l), u32::from_ne_bytes([127, 0, 0, 1]));
        close(l);
    }
}
