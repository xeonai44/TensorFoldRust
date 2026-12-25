//! Groups of threads joined over 127.0.0.1 for host tests: each rank holds the
//! collective link a served rank has.
//!
//! Port of the host helpers of `zig/src/hip/comm/loopback.zig` (73 lines).
//! The multi-rank `run` driver stays in `comm::link`'s own tests, which use
//! the same free port, hello and ignore-pipe helpers.

use crate::agree::{Fault, Identity};
use crate::comm::link::{Hello, Link, Opened, UniqueId};
use crate::policy::Policy;

/// A port nothing listens on now: bound once, read back and released.
///
/// Upstream: `loopback.zig:11  pub fn freePort`.
pub fn free_port() -> Result<u16, &'static str> {
    let fd = unsafe { libc::socket(libc::AF_INET, libc::SOCK_STREAM, 0) };
    if fd < 0 {
        return Err("SocketFailed");
    }
    let mut addr: libc::sockaddr_in = unsafe { std::mem::zeroed() };
    addr.sin_family = libc::AF_INET as libc::sa_family_t;
    addr.sin_port = 0;
    addr.sin_addr = libc::in_addr {
        s_addr: u32::from_ne_bytes([127, 0, 0, 1]),
    };
    if unsafe {
        libc::bind(
            fd,
            (&addr as *const libc::sockaddr_in).cast(),
            std::mem::size_of::<libc::sockaddr_in>() as libc::socklen_t,
        )
    } != 0
    {
        unsafe { libc::close(fd) };
        return Err("BindFailed");
    }
    let mut len = std::mem::size_of::<libc::sockaddr_in>() as libc::socklen_t;
    if unsafe { libc::getsockname(fd, (&mut addr as *mut libc::sockaddr_in).cast(), &mut len) } != 0
    {
        unsafe { libc::close(fd) };
        return Err("BindFailed");
    }
    unsafe { libc::close(fd) };
    Ok(u16::from_be(addr.sin_port))
}

/// Rank `rank` of `world`'s hello in a test group: one GPU kind, RCCL,
/// build and checkpoint for all.
///
/// Upstream: `loopback.zig:26  pub fn hello`.
pub fn hello(rank: u32, world: u32) -> Hello {
    Hello {
        rank,
        world,
        gpu: 11,
        rccl: 22203,
        ident: Identity {
            program: [1; 32],
            config: [2; 32],
            weights: [3; 32],
        },
        ..Hello::default()
    }
}

/// A write to a peer that left fails with an error instead of ending the test
/// process.
///
/// Upstream: `loopback.zig:40  pub fn ignorePipe`.
pub fn ignore_pipe() {
    // SAFETY: setting SIGPIPE to SIG_IGN is process-wide and thread-safe.
    unsafe { libc::signal(libc::SIGPIPE, libc::SIG_IGN) };
}

/// One rank's open over loopback with the default hello and no key.
///
/// Upstream: `loopback.zig:53`'s `Link.open` body.
pub fn open_rank(rank: u32, world: u32, port: u16) -> Result<Opened, crate::comm::link::Error> {
    let id = UniqueId::default();
    let policy = [0u32; Policy::WORD_COUNT];
    let mut fault = Fault::default();
    Link::open(
        "127.0.0.1",
        port,
        id,
        hello(rank, world),
        policy,
        &mut fault,
        &tensorfold_core::rank_auth::Secret::NONE,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn port_added_free_port_is_bindable_and_hello_names_the_rank_and_rccl() {
        let p = free_port().unwrap();
        assert!(p != 0);
        let h = hello(1, 2);
        assert_eq!(1, h.rank);
        assert_eq!(2, h.world);
        assert_eq!(22203, h.rccl);
    }
}
