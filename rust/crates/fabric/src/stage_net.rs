//! TCP for the stage link on Linux and macOS: listen on one address,
//! connect and accept with deadlines, whole sends.
//!
//! Port of `zig/src/fabric/stage/net.zig` (201 lines) over libc, as the
//! source is.

use std::mem::size_of;

pub type Fd = std::os::raw::c_int;

/// The link's refusals (upstream net.zig:8 Error).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NetError {
    SocketFailed,
    AddressUnresolved,
    AddressInUse,
    WildcardAddress,
    Timeout,
    Closed,
}

impl std::fmt::Display for NetError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            NetError::SocketFailed => "SocketFailed",
            NetError::AddressUnresolved => "AddressUnresolved",
            NetError::AddressInUse => "AddressInUse",
            NetError::WildcardAddress => "WildcardAddress",
            NetError::Timeout => "Timeout",
            NetError::Closed => "Closed",
        })
    }
}

impl std::error::Error for NetError {}

/// MSG_NOSIGNAL where the platform has it (macOS sets SO_NOSIGPIPE instead).
#[cfg(any(target_os = "linux", target_os = "android"))]
const NOSIGNAL: std::os::raw::c_int = libc::MSG_NOSIGNAL;
#[cfg(not(any(target_os = "linux", target_os = "android")))]
const NOSIGNAL: std::os::raw::c_int = 0;

/// The monotonic clock in ns (upstream net.zig:13 nowNs).
pub fn now_ns() -> u64 {
    unsafe {
        let mut ts: libc::timespec = std::mem::zeroed();
        libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut ts);
        (ts.tv_sec as u64) * 1_000_000_000 + ts.tv_nsec as u64
    }
}

/// Sleep, retrying on interruption (upstream net.zig:19 sleepNs).
pub fn sleep_ns(ns: u64) {
    let mut ts = libc::timespec {
        tv_sec: (ns / 1_000_000_000) as libc::time_t,
        tv_nsec: (ns % 1_000_000_000) as _,
    };
    while unsafe { libc::nanosleep(&ts, &mut ts) } != 0 {}
}

fn set_int(
    fd: Fd,
    level: std::os::raw::c_int,
    name: std::os::raw::c_int,
    value: std::os::raw::c_int,
) {
    unsafe {
        libc::setsockopt(
            fd,
            level,
            name,
            &value as *const _ as *const libc::c_void,
            size_of::<std::os::raw::c_int>() as libc::socklen_t,
        );
    }
}

/// No Nagle (a decode row is one small frame), keepalive (a vanished host
/// fails a read), no SIGPIPE on a dead peer (upstream net.zig:25 tune).
fn tune(fd: Fd) {
    set_int(fd, libc::IPPROTO_TCP, libc::TCP_NODELAY, 1);
    set_int(fd, libc::SOL_SOCKET, libc::SO_KEEPALIVE, 1);
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    set_int(fd, libc::SOL_SOCKET, libc::SO_NOSIGPIPE, 1);
    #[cfg(any(target_os = "linux", target_os = "android"))]
    set_int(fd, libc::IPPROTO_TCP, libc::TCP_KEEPIDLE, 30);
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    set_int(fd, libc::IPPROTO_TCP, libc::TCP_KEEPALIVE, 30);
    #[cfg(any(target_os = "linux", target_os = "android"))]
    set_int(fd, libc::IPPROTO_TCP, libc::TCP_KEEPINTVL, 10);
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    set_int(fd, libc::IPPROTO_TCP, libc::TCP_KEEPINTVL, 10);
    set_int(fd, libc::IPPROTO_TCP, libc::TCP_KEEPCNT, 6);
}

/// A link never blocks in send or recv (upstream net.zig:39 nonBlocking).
fn non_blocking(fd: Fd) -> bool {
    unsafe {
        let flags = libc::fcntl(fd, libc::F_GETFL);
        flags >= 0 && libc::fcntl(fd, libc::F_SETFL, flags | libc::O_NONBLOCK) >= 0
    }
}

fn close_on_exec(fd: Fd) {
    unsafe {
        libc::fcntl(fd, libc::F_SETFD, libc::FD_CLOEXEC);
    }
}

/// The IPv4 address `host` names, in network order (upstream net.zig:49
/// resolve).
fn resolve(host: &str) -> Result<u32, NetError> {
    let Ok(name) = std::ffi::CString::new(host) else {
        return Err(NetError::AddressUnresolved);
    };
    unsafe {
        let mut hints: libc::addrinfo = std::mem::zeroed();
        hints.ai_family = libc::AF_INET;
        hints.ai_socktype = libc::SOCK_STREAM;
        let mut res: *mut libc::addrinfo = std::ptr::null_mut();
        if libc::getaddrinfo(name.as_ptr(), std::ptr::null(), &hints, &mut res) != 0 {
            return Err(NetError::AddressUnresolved);
        }
        let addr = (*res).ai_addr as *const libc::sockaddr_in;
        let ip = (*addr).sin_addr.s_addr;
        libc::freeaddrinfo(res);
        Ok(ip)
    }
}

fn sockaddr(ip: u32, port: u16) -> libc::sockaddr_in {
    let mut addr: libc::sockaddr_in = unsafe { std::mem::zeroed() };
    addr.sin_family = libc::AF_INET as libc::sa_family_t;
    addr.sin_port = port.to_be();
    addr.sin_addr.s_addr = ip;
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    {
        addr.sin_len = size_of::<libc::sockaddr_in>() as u8;
    }
    addr
}

fn addr_len() -> libc::socklen_t {
    size_of::<libc::sockaddr_in>() as libc::socklen_t
}

/// A listening socket on `host`'s address only (never every interface), at
/// `port` (0: the kernel picks one) (upstream net.zig:63 listen).
pub fn listen(host: &str, at: u16) -> Result<Fd, NetError> {
    let ip = resolve(host)?;
    if ip == 0 {
        // 0.0.0.0 would listen on every interface
        return Err(NetError::WildcardAddress);
    }
    let fd = unsafe { libc::socket(libc::AF_INET, libc::SOCK_STREAM, 0) };
    if fd < 0 {
        return Err(NetError::SocketFailed);
    }
    close_on_exec(fd);
    let one: std::os::raw::c_int = 1;
    unsafe {
        libc::setsockopt(
            fd,
            libc::SOL_SOCKET,
            libc::SO_REUSEADDR,
            &one as *const _ as *const libc::c_void,
            size_of::<std::os::raw::c_int>() as libc::socklen_t,
        );
    }
    let addr = sockaddr(ip, at);
    if unsafe { libc::bind(fd, &addr as *const _ as *const libc::sockaddr, addr_len()) } != 0 {
        unsafe { libc::close(fd) };
        return Err(NetError::AddressInUse);
    }
    if unsafe { libc::listen(fd, 8) } != 0 {
        unsafe { libc::close(fd) };
        return Err(NetError::SocketFailed);
    }
    Ok(fd)
}

/// The port a listening socket holds (upstream net.zig:79 port).
pub fn port(fd: Fd) -> Result<u16, NetError> {
    let mut addr: libc::sockaddr_in = unsafe { std::mem::zeroed() };
    let mut len = addr_len();
    if unsafe { libc::getsockname(fd, &mut addr as *mut _ as *mut libc::sockaddr, &mut len) } != 0 {
        return Err(NetError::SocketFailed);
    }
    Ok(u16::from_be(addr.sin_port))
}

/// One connection before `deadline` (monotonic ns) (upstream net.zig:87
/// accept).
pub fn accept(fd: Fd, deadline: u64) -> Result<Fd, NetError> {
    loop {
        wait(fd, libc::POLLIN, deadline)?;
        let conn = unsafe { libc::accept(fd, std::ptr::null_mut(), std::ptr::null_mut()) };
        if conn >= 0 {
            close_on_exec(conn);
            if !non_blocking(conn) {
                unsafe { libc::close(conn) };
                return Err(NetError::SocketFailed);
            }
            tune(conn);
            return Ok(conn);
        }
    }
}

/// Connects to `host:port`, retrying every 50 ms until `deadline`
/// (upstream net.zig:104 connect).
pub fn connect(host: &str, to: u16, deadline: u64) -> Result<Fd, NetError> {
    let ip = resolve(host)?;
    let addr = sockaddr(ip, to);
    loop {
        let fd = unsafe { libc::socket(libc::AF_INET, libc::SOCK_STREAM, 0) };
        if fd < 0 {
            return Err(NetError::SocketFailed);
        }
        close_on_exec(fd);
        if connect_before(fd, &addr, deadline) {
            tune(fd);
            return Ok(fd);
        }
        unsafe { libc::close(fd) };
        if now_ns() >= deadline {
            return Err(NetError::Timeout);
        }
        sleep_ns(50 * 1_000_000);
    }
}

/// Connects without blocking, leaving the socket non-blocking
/// (upstream net.zig:122 connectBefore).
fn connect_before(fd: Fd, addr: &libc::sockaddr_in, deadline: u64) -> bool {
    if !non_blocking(fd) {
        return false;
    }
    let rc = unsafe { libc::connect(fd, addr as *const _ as *const libc::sockaddr, addr_len()) };
    if rc == 0 {
        return true;
    }
    if std::io::Error::last_os_error().raw_os_error() != Some(libc::EINPROGRESS) {
        return false;
    }
    if wait(fd, libc::POLLOUT, deadline).is_err() {
        return false;
    }
    let mut err: std::os::raw::c_int = 0;
    let mut size = size_of::<std::os::raw::c_int>() as libc::socklen_t;
    let got = unsafe {
        libc::getsockopt(
            fd,
            libc::SOL_SOCKET,
            libc::SO_ERROR,
            &mut err as *mut _ as *mut libc::c_void,
            &mut size,
        )
    };
    got == 0 && err == 0
}

/// Until `fd` is ready for `events`, or Timeout at `deadline`; a hung-up peer
/// counts as ready (upstream net.zig:134 wait).
fn wait(fd: Fd, events: std::os::raw::c_short, deadline: u64) -> Result<(), NetError> {
    loop {
        let now = now_ns();
        if now >= deadline {
            return Err(NetError::Timeout);
        }
        let mut p = [libc::pollfd {
            fd,
            events,
            revents: 0,
        }];
        let ms = (((deadline - now) / 1_000_000) + 1).min(1000) as std::os::raw::c_int;
        if unsafe { libc::poll(p.as_mut_ptr(), 1, ms) } > 0 {
            return Ok(());
        }
    }
}

/// Every byte of `bytes` before `deadline`, or Closed when the peer is gone
/// (upstream net.zig:145 sendAll).
pub fn send_all(fd: Fd, bytes: &[u8], deadline: u64) -> Result<(), NetError> {
    let mut at: usize = 0;
    while at < bytes.len() {
        wait(fd, libc::POLLOUT, deadline)?;
        let n = unsafe {
            libc::send(
                fd,
                bytes[at..].as_ptr() as *const libc::c_void,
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
            return Err(NetError::Closed);
        }
        at += n as usize;
    }
    Ok(())
}

/// Fills `out` before `deadline`, or Closed at the end of the stream
/// (upstream net.zig:157 recvExact).
pub fn recv_exact(fd: Fd, out: &mut [u8], deadline: u64) -> Result<(), NetError> {
    let mut at: usize = 0;
    while at < out.len() {
        wait(fd, libc::POLLIN, deadline)?;
        let n = unsafe {
            libc::recv(
                fd,
                out[at..].as_mut_ptr() as *mut libc::c_void,
                out.len() - at,
                libc::MSG_DONTWAIT,
            )
        };
        if n < 0 {
            let e = std::io::Error::last_os_error().raw_os_error();
            if e == Some(libc::EINTR) || e == Some(libc::EAGAIN) {
                continue;
            }
        }
        if n <= 0 {
            return Err(NetError::Closed);
        }
        at += n as usize;
    }
    Ok(())
}

/// Ends the stream both ways, the descriptor kept (upstream net.zig:169
/// hangUp).
pub fn hang_up(fd: Fd) {
    unsafe {
        libc::shutdown(fd, libc::SHUT_RDWR);
    }
}

pub fn close(fd: Fd) {
    hang_up(fd);
    unsafe {
        libc::close(fd);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_listener_on_loopback_trades_bytes_times_out_and_sees_the_hang_up() {
        // upstream net.zig:178's test
        let l = listen("127.0.0.1", 0).unwrap();
        let deadline = now_ns() + 5_000_000_000;
        let a = connect("127.0.0.1", port(l).unwrap(), deadline).unwrap();
        let b = accept(l, deadline).unwrap();
        send_all(a, b"hello", deadline).unwrap();
        let mut got = [0u8; 5];
        recv_exact(b, &mut got, deadline).unwrap();
        assert_eq!(&got, b"hello");
        assert_eq!(
            recv_exact(b, &mut got, now_ns() + 20_000_000),
            Err(NetError::Timeout)
        );
        close(a);
        assert_eq!(recv_exact(b, &mut got, deadline), Err(NetError::Closed));
        close(b);
        close(l);
    }

    #[test]
    fn an_unknown_host_is_refused_and_a_connect_with_no_listener_times_out() {
        // upstream net.zig:194's test
        assert_eq!(
            listen("no-such-host.invalid", 0).err(),
            Some(NetError::AddressUnresolved)
        );
        assert_eq!(listen("0.0.0.0", 0).err(), Some(NetError::WildcardAddress));
        // A port just released can be taken by a parallel test before the
        // connect: retry until one stays free, so the timeout is asserted
        // only where it is the actual outcome.
        for _ in 0..8 {
            let l = listen("127.0.0.1", 0).unwrap();
            let free = port(l).unwrap();
            close(l);
            match connect("127.0.0.1", free, now_ns() + 50_000_000) {
                Err(NetError::Timeout) => return,
                Ok(fd) => close(fd),
                Err(e) => panic!("unexpected {e:?}"),
            }
        }
        panic!("no free loopback port found");
    }
}
