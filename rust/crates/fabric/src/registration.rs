//! A service's registration with its listen daemon ("MODE poll"), and
//! the daemons' STATUS lines, as protocol 1 defines.
//!
//! Port of `zig/src/fabric/registration.zig` (188 lines). The channel
//! is the only socket the fabric opens — a local Unix socket, never
//! TCP — and the daemon sends nothing after OK until the link drops
//! (BYE or a closed socket). The raw-fd calls mirror upstream's
//! `std.c` line for line.

use crate::layout;
use std::ffi::{c_char, c_int, c_void};

/// The registration's failures (upstream registration.zig:5's error set).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RegistrationError {
    InvalidName,
    NoDaemon,
    Busy,
    Refused,
    Io,
}

// The platform calls (upstream's std.c.socket/connect/write/read/poll/
// close/pipe; the sizes are the ABIs' — sun_path is 104 bytes on macOS
// and 108 on Linux).
unsafe extern "C" {
    fn socket(domain: c_int, kind: c_int, protocol: c_int) -> c_int;
    fn connect(fd: c_int, addr: *const c_void, len: u32) -> c_int;
    fn close(fd: c_int) -> c_int;
    fn write(fd: c_int, buf: *const c_void, n: usize) -> isize;
    fn read(fd: c_int, buf: *mut c_void, n: usize) -> isize;
    fn poll(fds: *mut PollFd, nfds: usize, timeout: c_int) -> c_int;
    #[cfg(test)]
    fn pipe(fds: *mut c_int) -> c_int;
}

const AF_UNIX: c_int = 1;
const SOCK_STREAM: c_int = 1;
const POLLIN: i16 = 0x001;

/// One watched descriptor (upstream's std.c.pollfd).
#[repr(C)]
struct PollFd {
    fd: c_int,
    events: i16,
    revents: i16,
}

/// A local Unix socket's address (upstream's std.c.sockaddr.un; the
/// path's length is the platform's).
#[repr(C)]
struct SockAddrUn {
    family: u16,
    path: [c_char; SUN_PATH_LEN],
}

#[cfg(target_os = "macos")]
const SUN_PATH_LEN: usize = 104;
#[cfg(not(target_os = "macos"))]
const SUN_PATH_LEN: usize = 108;

/// The registration channel: the daemon sends nothing after OK until
/// the link drops (upstream registration.zig:8 Registration — the
/// close stays explicit as upstream's, no Drop).
pub struct Registration {
    pub(crate) in_fd: c_int,
    pub(crate) out_fd: c_int,
}

impl Registration {
    /// Register with the listen daemon at MCDMA_RPCD_SOCKET, else
    /// /tmp/mcdma-rpcd.NAME.sock (upstream registration.zig:13 attach —
    /// a refused handshake closes the socket before the error returns).
    pub fn attach(name: &str) -> Result<Registration, RegistrationError> {
        if !layout::valid_name(name) {
            return Err(RegistrationError::InvalidName);
        }
        let path = socket_path(name).ok_or(RegistrationError::InvalidName)?;
        let Some(fd) = connect_unix(&path) else {
            return Err(RegistrationError::NoDaemon);
        };
        let r = Registration {
            in_fd: fd,
            out_fd: fd,
        };
        match r.handshake() {
            Ok(()) => Ok(r),
            Err(err) => {
                r.close();
                Err(err)
            }
        }
    }

    /// Send MODE poll and read the one-line answer: OK, or ERR busy
    /// while another service holds the link (upstream
    /// registration.zig:27 handshake).
    pub fn handshake(&self) -> Result<(), RegistrationError> {
        write_all(self.out_fd, b"MODE poll\n")?;
        let mut line = [0u8; 64];
        let answer = read_line(self.in_fd, &mut line)?;
        if answer == b"OK" {
            return Ok(());
        }
        if answer == b"ERR busy" {
            return Err(RegistrationError::Busy);
        }
        Err(RegistrationError::Refused)
    }

    /// Whether the daemon still holds the registration: anything
    /// readable means BYE or a closed socket (upstream
    /// registration.zig:37 alive).
    pub fn alive(&self) -> bool {
        let mut fds = [PollFd {
            fd: self.in_fd,
            events: POLLIN,
            revents: 0,
        }];
        let n = unsafe { poll(fds.as_mut_ptr(), 1, 0) };
        n == 0
    }

    /// Upstream's explicit close (registration.zig:43 close) — the
    /// port keeps it manual, no Drop.
    pub fn close(&self) {
        unsafe {
            close(self.in_fd);
            if self.out_fd != self.in_fd {
                close(self.out_fd);
            }
        }
    }
}

/// The listen daemon's socket for link `name`, honouring
/// MCDMA_RPCD_SOCKET as mcdma-rpcd does (upstream registration.zig:51
/// socketPath — the port's owned String where upstream prints into the
/// caller's buffer).
pub fn socket_path(name: &str) -> Option<String> {
    if let Ok(env) = std::env::var("MCDMA_RPCD_SOCKET")
        && !env.is_empty()
    {
        return Some(env);
    }
    Some(format!("/tmp/mcdma-rpcd.{name}.sock"))
}

/// Connect to the daemon's local Unix socket; the only socket the
/// fabric opens, and never TCP (upstream registration.zig:60
/// connectUnix).
fn connect_unix(path: &str) -> Option<c_int> {
    let mut addr = SockAddrUn {
        family: AF_UNIX as u16,
        path: [0; SUN_PATH_LEN],
    };
    let bytes = path.as_bytes();
    if bytes.len() >= addr.path.len() {
        return None;
    }
    for (i, b) in bytes.iter().enumerate() {
        addr.path[i] = *b as c_char;
    }
    let fd = unsafe { socket(AF_UNIX, SOCK_STREAM, 0) };
    if fd < 0 {
        return None;
    }
    if unsafe { connect(fd, &addr as *const SockAddrUn as *const c_void, SUN_PATH_LEN as u32) } != 0
    {
        unsafe { close(fd) };
        return None;
    }
    Some(fd)
}

fn write_all(fd: c_int, bytes: &[u8]) -> Result<(), RegistrationError> {
    let mut done = 0usize;
    while done < bytes.len() {
        let n = unsafe { write(fd, bytes[done..].as_ptr() as *const c_void, bytes.len() - done) };
        if n <= 0 {
            return Err(RegistrationError::Io);
        }
        done += n as usize;
    }
    Ok(())
}

/// Read one line a byte at a time, as the daemons write them; the
/// newline is dropped (upstream registration.zig:84 readLine — the
/// slice borrows the caller's buffer).
fn read_line(
    fd: c_int,
    buf: &mut [u8],
) -> Result<&[u8], RegistrationError> {
    let mut n = 0usize;
    while n < buf.len() {
        let mut c = [0u8; 1];
        if unsafe { read(fd, c.as_mut_ptr() as *mut c_void, 1) } != 1 {
            return Err(RegistrationError::Io);
        }
        if c[0] == b'\n' {
            return Ok(&buf[..n]);
        }
        buf[n] = c[0];
        n += 1;
    }
    Err(RegistrationError::Io)
}

/// One PEER line of a daemon's STATUS answer (upstream
/// registration.zig:97 Peer — the port's owned Strings where upstream
/// slices the line).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Peer {
    pub name: String,
    pub up: bool,
    pub calls: u64,
    pub failures: u64,
    pub mib: u64,
    pub req_mib: u64,
    pub rep_mib: u64,
    pub since: i64,
    pub device: String,
    pub service: Option<bool>,
    /// From mcdma-rpcd 2.0.0: the exchange interface, its UDP port, and
    /// roce or thunderbolt.
    pub via: String,
    pub port: u16,
    pub link: String,
}

/// Parse "PEER NAME up|down calls N failures N MiB N key=value ..." from
/// either daemon (upstream registration.zig:115 parsePeer — any
/// malformed word refuses the line).
pub fn parse_peer(line: &str) -> Option<Peer> {
    let mut it = line.split(' ').filter(|w| !w.is_empty());
    if it.next()? != "PEER" {
        return None;
    }
    let mut p = Peer {
        name: it.next()?.to_string(),
        ..Peer::default()
    };
    let state = it.next()?;
    if state != "up" && state != "down" {
        return None;
    }
    p.up = state == "up";
    for (key, set) in [
        ("calls", 0u8),
        ("failures", 1u8),
        ("MiB", 2u8),
    ] {
        if it.next()? != key {
            return None;
        }
        let value: u64 = it.next()?.parse().ok()?;
        match set {
            0 => p.calls = value,
            1 => p.failures = value,
            _ => p.mib = value,
        }
    }
    for kv in it {
        let eq = kv.find('=')?;
        let (key, value) = (&kv[..eq], &kv[eq + 1..]);
        match key {
            "req_mib" => p.req_mib = value.parse().ok()?,
            "rep_mib" => p.rep_mib = value.parse().ok()?,
            "since" => p.since = value.parse().ok()?,
            "device" => p.device = value.to_string(),
            "service" => p.service = Some(value == "attached"),
            "via" => p.via = value.to_string(),
            "link" => p.link = value.to_string(),
            "port" => p.port = value.parse().ok()?,
            _ => {}
        }
    }
    Some(p)
}

/// A pipe's two ends, for the tests (upstream registration.zig:142
/// pipePair).
#[cfg(test)]
fn pipe_pair() -> Result<[c_int; 2], RegistrationError> {
    let mut fds = [0 as c_int; 2];
    if unsafe { pipe(fds.as_mut_ptr()) } != 0 {
        return Err(RegistrationError::Io);
    }
    Ok(fds)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn registration_answers_ok_err_busy_or_anything_else_and_bye_ends_it() {
        // upstream registration.zig:148's test
        let answers = [b"OK\n" as &[u8], b"ERR busy\n", b"ERR unknown command\n"];
        for (i, answer) in answers.iter().enumerate() {
            let to_daemon = pipe_pair().unwrap();
            let from_daemon = pipe_pair().unwrap();
            write_all(from_daemon[1], answer).unwrap();
            let r = Registration {
                in_fd: from_daemon[0],
                out_fd: to_daemon[1],
            };
            let got = r.handshake();
            let mut sent = [0u8; 16];
            let n = unsafe { read(to_daemon[0], sent.as_mut_ptr() as *mut c_void, sent.len()) };
            assert_eq!(n, 10);
            assert_eq!(&sent[..10], b"MODE poll\n");
            match i {
                0 => {
                    got.unwrap();
                    assert!(r.alive());
                    write_all(from_daemon[1], b"BYE\n").unwrap();
                    assert!(!r.alive());
                }
                1 => assert_eq!(got, Err(RegistrationError::Busy)),
                _ => assert_eq!(got, Err(RegistrationError::Refused)),
            }
            for fd in [to_daemon[0], to_daemon[1], from_daemon[0], from_daemon[1]] {
                unsafe { close(fd) };
            }
        }
    }

    #[test]
    fn status_lines_from_both_daemons_parse_1_0_0_and_2_0_0() {
        // upstream registration.zig:174's test
        let c = parse_peer(
            "PEER worker-a up calls 12 failures 0 MiB 340 host=192.0.2.21 port=18620 device=rdma_mcrdma0 req_mib=4 rep_mib=64 since=1759500000",
        )
        .unwrap();
        assert_eq!(c.name, "worker-a");
        assert!(c.up && c.calls == 12 && c.mib == 340 && c.rep_mib == 64 && c.since == 1759500000);
        assert_eq!(c.device, "rdma_mcrdma0");
        assert_eq!(c.service, None);
        let l = parse_peer(
            "PEER worker-a down calls 0 failures 1 MiB 0 device=rocep1s0f1 req_mib=4 rep_mib=64 since=0 service=none",
        )
        .unwrap();
        assert!(!l.up && l.failures == 1 && l.service == Some(false));
        let v2 = parse_peer(
            "PEER q2 up calls 5 failures 0 MiB 1 via=en9 port=18620 device=rdma_mcrdma0 link=roce req_mib=4 rep_mib=64 since=1759532400",
        )
        .unwrap();
        assert!(v2.up && v2.port == 18620 && v2.rep_mib == 64);
        assert_eq!(v2.via, "en9");
        assert_eq!(v2.link, "roce");
        assert_eq!(parse_peer("VERSION mcdma-rpcd 1 2.0.0"), None);
        assert_eq!(parse_peer("PEER x sideways calls 0 failures 0 MiB 0"), None);
    }
}
