//! Rank link authentication: both ends of a rank connection prove the
//! group's key before any other byte crosses.
//!
//! Port of `zig/src/platform/rank_auth.zig` (408 lines) — the key half:
//! the constants, the `Secret` family and `explain`. The hello/challenge
//! handshake over a socket is the next unit.

use crate::rank_key::{self, Key};

/// The setting that names the key file: the same contents on every rank of
/// a group that spans hosts.
pub const ENV_NAME: &str = "TF_RANK_SECRET_FILE";

/// The fewest secret bytes a rank key file holds: the acceptor proves
/// first, so a short key could be guessed offline.
pub const LEAST_BYTES: usize = 32;

/// An unproven connection's whole budget in milliseconds.
pub const BUDGET_MS: u64 = 10_000;

/// The connector's hello must arrive within this.
pub const FIRST_MS: u64 = 2_000;

/// How to make a key; every rank needs the same file.
pub const MAKE_KEY: &str = "head -c 32 /dev/urandom | base64 > FILE && chmod 600 FILE";

/// How a rank is given its key, named in every refusal a missing or
/// different key explains.
pub const SET_KEY: &str = concat!(
    "pass serve --rank-secret FILE (or set ",
    "TF_RANK_SECRET_FILE",
    ") on every rank, the same file on each; make one with: head -c 32 /dev/urandom | base64 > FILE && chmod 600 FILE"
);

/// The most ranks a hello may claim.
pub const MAX_WORLD: u32 = 1024;

/// The link a proof is for (upstream rank_auth.zig:34 Purpose).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Purpose {
    TpControl = 1,
    TpPlan = 2,
    Flashnext = 3,
    Rocm = 4,
    Liveness = 5,
}

impl Purpose {
    pub fn of(v: u32) -> Option<Purpose> {
        match v {
            1 => Some(Purpose::TpControl),
            2 => Some(Purpose::TpPlan),
            3 => Some(Purpose::Flashnext),
            4 => Some(Purpose::Rocm),
            5 => Some(Purpose::Liveness),
            _ => None,
        }
    }
}

/// The authentication's refusals (upstream rank_auth.zig:36 Error).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AuthError {
    RankAuthTimeout,
    RankAuthClosed,
    RankAuthNotARank,
    RankAuthBadClaim,
    RankAuthWrongKey,
    RankAuthPeerHasKey,
    RankAuthPeerHasNoKey,
    RankAuthKeyRequired,
    NoRandom,
    SecretUnreadable,
    SecretNotAFile,
    SecretNotPrivate,
    SecretTooShort,
    SecretTooLong,
}

impl std::fmt::Display for AuthError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            AuthError::RankAuthTimeout => "RankAuthTimeout",
            AuthError::RankAuthClosed => "RankAuthClosed",
            AuthError::RankAuthNotARank => "RankAuthNotARank",
            AuthError::RankAuthBadClaim => "RankAuthBadClaim",
            AuthError::RankAuthWrongKey => "RankAuthWrongKey",
            AuthError::RankAuthPeerHasKey => "RankAuthPeerHasKey",
            AuthError::RankAuthPeerHasNoKey => "RankAuthPeerHasNoKey",
            AuthError::RankAuthKeyRequired => "RankAuthKeyRequired",
            AuthError::NoRandom => "NoRandom",
            AuthError::SecretUnreadable => "SecretUnreadable",
            AuthError::SecretNotAFile => "SecretNotAFile",
            AuthError::SecretNotPrivate => "SecretNotPrivate",
            AuthError::SecretTooShort => "SecretTooShort",
            AuthError::SecretTooLong => "SecretTooLong",
        })
    }
}

impl std::error::Error for AuthError {}

impl From<rank_key::KeyError> for AuthError {
    fn from(e: rank_key::KeyError) -> Self {
        match e {
            rank_key::KeyError::SecretUnreadable => AuthError::SecretUnreadable,
            rank_key::KeyError::SecretNotAFile => AuthError::SecretNotAFile,
            rank_key::KeyError::SecretNotPrivate => AuthError::SecretNotPrivate,
            rank_key::KeyError::SecretTooShort => AuthError::SecretTooShort,
            rank_key::KeyError::SecretTooLong => AuthError::SecretTooLong,
            rank_key::KeyError::NoRandom => AuthError::NoRandom,
        }
    }
}

/// The key every unkeyed rank uses (public, so it proves nothing: it only
/// keeps one code path): SHA-256 of "TFRK no key v1" (upstream
/// rank_auth.zig:57).
pub const UNKEYED: Key = [
    0xfa, 0xb7, 0x82, 0x1e, 0xe5, 0xaa, 0x27, 0xce, 0x21, 0xc5, 0x3f, 0x75, 0x25, 0x8c, 0xb5, 0x90,
    0xd5, 0x04, 0x6e, 0xfd, 0x0a, 0x81, 0x33, 0xc2, 0x2f, 0x28, 0x90, 0x23, 0x4c, 0xca, 0x3b, 0x34,
];

/// The group's key, or none: ranks with none meet only on one host
/// (upstream rank_auth.zig:65 Secret).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Secret {
    pub key: Key,
    pub keyed: bool,
}

impl Secret {
    /// No key: the public placeholder.
    pub const NONE: Secret = Secret {
        key: UNKEYED,
        keyed: false,
    };

    pub fn from_bytes(bytes: &[u8]) -> Result<Secret, AuthError> {
        Ok(Secret {
            key: rank_key::from_bytes(bytes, LEAST_BYTES)?,
            keyed: true,
        })
    }

    pub fn from_file(path: &str) -> Result<Secret, AuthError> {
        Ok(Secret {
            key: rank_key::from_file(path, LEAST_BYTES)?,
            keyed: true,
        })
    }

    /// The key in the file TF_RANK_SECRET_FILE names, or NONE when it is
    /// unset or blank (upstream rank_auth.zig:80 fromEnv over
    /// environment.path).
    pub fn from_env() -> Result<Secret, AuthError> {
        let raw = std::env::var(ENV_NAME).ok();
        Secret::from_env_value(raw.as_deref())
    }

    /// `from_env` over an injected setting text: the registered path row
    /// refuses control characters before any file is opened, blank or unset
    /// is NONE, and any other text names a key file.
    pub fn from_env_value(raw: Option<&str>) -> Result<Secret, AuthError> {
        let text = crate::environment_read::path(ENV_NAME, raw)
            .map_err(|_| AuthError::SecretUnreadable)?;
        match text {
            Some(text) => Secret::from_file(text),
            None => Ok(Secret::NONE),
        }
    }
}

/// What a failed proof or an unusable key file means, naming the setting;
/// None for any other error (upstream rank_auth.zig:192 explain).
pub fn explain(e: &AuthError) -> Option<String> {
    Some(match e {
        AuthError::RankAuthKeyRequired => format!("ranks on more than one host need a shared key: {SET_KEY}"),
        AuthError::RankAuthWrongKey => format!("the other rank holds a different key: {SET_KEY}"),
        AuthError::RankAuthPeerHasKey => format!("the other rank has a key and this rank has none: {SET_KEY}"),
        AuthError::RankAuthPeerHasNoKey => format!("this rank has a key and the other rank has none: {SET_KEY}"),
        AuthError::RankAuthNotARank => "the peer does not speak rank authentication: every rank must run this build".into(),
        AuthError::RankAuthClosed => "the peer closed during the key proof: it runs another build, holds another key, or is not a rank".into(),
        AuthError::RankAuthTimeout => "the peer did not finish the key proof in time".into(),
        AuthError::RankAuthBadClaim => "the peer claimed a link, rank or world this rank does not take".into(),
        AuthError::SecretUnreadable => format!("{ENV_NAME} names a file this rank cannot read: it is missing or another user's"),
        AuthError::SecretNotAFile => format!("{ENV_NAME} must name a regular file"),
        AuthError::SecretNotPrivate => format!("{ENV_NAME} names a file other users can read or write: chmod 600 it"),
        AuthError::SecretTooShort => format!("{ENV_NAME} names a file with fewer than {LEAST_BYTES} bytes of secret: make one with {MAKE_KEY}"),
        AuthError::SecretTooLong => format!("{ENV_NAME} names a file over 4 KiB"),
        AuthError::NoRandom => "the system's random source could not be read for the key proof".into(),
    })
}


const MAGIC: &[u8; 8] = b"TFRKAUTH";
const ANSWER_MAGIC: &[u8; 8] = b"TFRKCHAL";
const VERSION: u32 = 1;
pub const HELLO_LEN: usize = 60;
pub const CHALLENGE_LEN: usize = 76;
const LINK_LABEL: &[u8] = b"TFRK link v1";
const SESSION_LABEL: &[u8] = b"TFRK session v1";

/// Which end a proof is from: one end's proof sent back is never the other's
/// (upstream rank_auth.zig:99 Role).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Role {
    Connector = b'C',
    Acceptor = b'A',
}

fn word(v: u32) -> [u8; 4] {
    v.to_le_bytes()
}

fn read32(b: &[u8]) -> u32 {
    u32::from_le_bytes(b[..4].try_into().expect("4 bytes"))
}

/// The `role` end's proof for the connector at `rank` of `world`: its
/// peer's nonce, then its own (upstream rank_auth.zig:112 proof).
#[allow(clippy::too_many_arguments)] // upstream's own signature
pub fn proof(
    k: &Key,
    role: Role,
    purpose: Purpose,
    rank: u32,
    world: u32,
    theirs: &rank_key::Nonce,
    mine: &rank_key::Nonce,
) -> rank_key::Proof {
    rank_key::mac(
        k,
        &[
            LINK_LABEL,
            &[role as u8],
            &word(purpose as u32),
            &word(rank),
            &word(world),
            theirs,
            mine,
        ],
    )
}

/// The key both ends keep after the proof: the connector's nonce, then
/// the acceptor's (upstream rank_auth.zig:118 session).
fn session(
    k: &Key,
    purpose: Purpose,
    connector: &rank_key::Nonce,
    acceptor: &rank_key::Nonce,
) -> Key {
    rank_key::mac(k, &[SESSION_LABEL, &word(purpose as u32), connector, acceptor])
}

/// The hello a connector at `rank` of `world` sends first
/// (upstream rank_auth.zig:124 hello).
pub fn hello(
    purpose: u32,
    rank: u32,
    world: u32,
    keyed: bool,
    mine: &rank_key::Nonce,
) -> [u8; HELLO_LEN] {
    let mut h = [0u8; HELLO_LEN];
    h[0..8].copy_from_slice(MAGIC);
    h[8..12].copy_from_slice(&word(VERSION));
    h[12..16].copy_from_slice(&word(purpose));
    h[16..20].copy_from_slice(&word(rank));
    h[20..24].copy_from_slice(&word(world));
    h[24..28].copy_from_slice(&word(u32::from(keyed)));
    h[28..60].copy_from_slice(mine);
    h
}

/// What a connection proved (upstream rank_auth.zig:88 Proven).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Proven {
    pub purpose: Purpose,
    pub rank: u32,
    pub world: u32,
    pub session: Key,
}

/// The connector's half, within `ms` (upstream rank_auth.zig:137
/// connect).
pub fn connect(
    fd: libc::c_int,
    secret: &Secret,
    purpose: Purpose,
    rank: u32,
    world: u32,
    ms: u64,
) -> Result<Key, AuthError> {
    connect_as(fd, secret, purpose, rank, world, ms, same_host(fd))
}

#[allow(clippy::too_many_arguments)] // upstream's own signature
fn connect_as(
    fd: libc::c_int,
    secret: &Secret,
    purpose: Purpose,
    rank: u32,
    world: u32,
    ms: u64,
    local: bool,
) -> Result<Key, AuthError> {
    if !secret.keyed && !local {
        return Err(AuthError::RankAuthKeyRequired);
    }
    let until = now_ms().saturating_add(ms);
    let mine = rank_key::nonce()?;
    send_all(
        fd,
        &hello(purpose as u32, rank, world, secret.keyed, &mine),
        until,
    )?;
    let mut ch = [0u8; CHALLENGE_LEN];
    recv_all(fd, &mut ch, until)?;
    if &ch[0..8] != ANSWER_MAGIC {
        return Err(AuthError::RankAuthNotARank);
    }
    let their_keyed = read32(&ch[8..12]) != 0;
    if their_keyed != secret.keyed {
        return Err(if their_keyed {
            AuthError::RankAuthPeerHasKey
        } else {
            AuthError::RankAuthPeerHasNoKey
        });
    }
    let theirs: rank_key::Nonce = ch[12..44].try_into().expect("32 bytes");
    if !rank_key::same(
        &ch[44..76].try_into().expect("32 bytes"),
        &proof(&secret.key, Role::Acceptor, purpose, rank, world, &mine, &theirs),
    ) {
        return Err(AuthError::RankAuthWrongKey);
    }
    send_all(
        fd,
        &proof(&secret.key, Role::Connector, purpose, rank, world, &theirs, &mine),
        until,
    )?;
    Ok(session(&secret.key, purpose, &mine, &theirs))
}

/// The acceptor's half for a link in `allowed`, within `ms` and the budget
/// (upstream rank_auth.zig:158 accept).
pub fn accept(
    fd: libc::c_int,
    secret: &Secret,
    allowed: &[Purpose],
    ms: u64,
) -> Result<Proven, AuthError> {
    accept_as(fd, secret, allowed, ms, same_host(fd))
}

fn accept_as(
    fd: libc::c_int,
    secret: &Secret,
    allowed: &[Purpose],
    ms: u64,
    local: bool,
) -> Result<Proven, AuthError> {
    let until = now_ms().saturating_add(ms.min(BUDGET_MS));
    // no key here, and the peer is on another host
    let stranger = !secret.keyed && !local;
    let mut h = [0u8; HELLO_LEN];
    // the hello's own short budget: a silent connection holds the serial
    // acceptor 2 s, not the whole budget
    if let Err(e) = recv_all(fd, &mut h, until.min(now_ms().saturating_add(FIRST_MS))) {
        return Err(if stranger { AuthError::RankAuthKeyRequired } else { e });
    }
    if &h[0..8] != MAGIC || read32(&h[8..12]) != VERSION {
        return Err(AuthError::RankAuthNotARank);
    }
    let purpose = Purpose::of(read32(&h[12..16])).ok_or(AuthError::RankAuthBadClaim)?;
    if !allowed.contains(&purpose) {
        return Err(AuthError::RankAuthBadClaim);
    }
    let rank = read32(&h[16..20]);
    let world = read32(&h[20..24]);
    if !(2..=MAX_WORLD).contains(&world) || rank == 0 || rank >= world {
        return Err(AuthError::RankAuthBadClaim);
    }
    let their_keyed = read32(&h[24..28]) != 0;
    let theirs: rank_key::Nonce = h[28..60].try_into().expect("32 bytes");
    let mine = rank_key::nonce()?;
    let mut ch = [0u8; CHALLENGE_LEN];
    ch[0..8].copy_from_slice(ANSWER_MAGIC);
    ch[8..12].copy_from_slice(&word(u32::from(secret.keyed)));
    ch[12..44].copy_from_slice(&mine);
    ch[44..76].copy_from_slice(&proof(
        &secret.key,
        Role::Acceptor,
        purpose,
        rank,
        world,
        &theirs,
        &mine,
    ));
    // the challenge tells a connector with a key that this end has none
    send_all(fd, &ch, until)?;
    if stranger {
        return Err(AuthError::RankAuthKeyRequired);
    }
    if their_keyed != secret.keyed {
        return Err(if their_keyed {
            AuthError::RankAuthPeerHasKey
        } else {
            AuthError::RankAuthPeerHasNoKey
        });
    }
    let mut got: rank_key::Proof = [0u8; 32];
    recv_all(fd, &mut got, until)?;
    if !rank_key::same(
        &got,
        &proof(&secret.key, Role::Connector, purpose, rank, world, &mine, &theirs),
    ) {
        return Err(AuthError::RankAuthWrongKey);
    }
    Ok(Proven {
        purpose,
        rank,
        world,
        session: session(&secret.key, purpose, &theirs, &mine),
    })
}

/// Milliseconds on the monotonic clock (upstream rank_auth.zig:213
/// nowMs).
pub fn now_ms() -> u64 {
    let mut ts: libc::timespec = unsafe { std::mem::zeroed() };
    if unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut ts) } != 0 || ts.tv_sec < 0 {
        return 0;
    }
    ts.tv_sec as u64 * 1_000 + ts.tv_nsec as u64 / 1_000_000
}

/// Wait for `events` on `fd` until `until` (a closed or failed socket also
/// returns, and the next call reports it) (upstream rank_auth.zig:220
/// wait).
fn wait(fd: libc::c_int, events: libc::c_short, until: u64) -> Result<(), AuthError> {
    loop {
        let t = now_ms();
        if t >= until {
            return Err(AuthError::RankAuthTimeout);
        }
        let mut fds = [libc::pollfd {
            fd,
            events,
            revents: 0,
        }];
        let n = unsafe { libc::poll(fds.as_mut_ptr(), 1, (until - t).min(1000) as _) };
        if n < 0 {
            return Err(AuthError::RankAuthClosed);
        }
        if n != 0 {
            return Ok(());
        }
    }
}

/// Receive exactly `out.len` bytes (upstream rank_auth.zig:230 recvAll).
fn recv_all(fd: libc::c_int, out: &mut [u8], until: u64) -> Result<(), AuthError> {
    let mut at: usize = 0;
    while at < out.len() {
        wait(fd, libc::POLLIN, until)?;
        let rc = unsafe {
            libc::recv(
                fd,
                out[at..].as_mut_ptr() as *mut libc::c_void,
                out.len() - at,
                libc::MSG_DONTWAIT,
            )
        };
        if rc > 0 {
            at += rc as usize;
            continue;
        }
        let e = std::io::Error::last_os_error().raw_os_error();
        if rc == 0 {
            return Err(AuthError::RankAuthClosed);
        }
        if e == Some(libc::EINTR) || e == Some(libc::EAGAIN) {
            continue;
        }
        return Err(AuthError::RankAuthClosed);
    }
    Ok(())
}

/// Send all bytes without SIGPIPE (upstream rank_auth.zig:247 sendAll).
fn send_all(fd: libc::c_int, bytes: &[u8], until: u64) -> Result<(), AuthError> {
    let mut at: usize = 0;
    while at < bytes.len() {
        wait(fd, libc::POLLOUT, until)?;
        #[cfg(any(target_os = "linux", target_os = "android"))]
        const NOSIGNAL: libc::c_int = libc::MSG_NOSIGNAL;
        #[cfg(not(any(target_os = "linux", target_os = "android")))]
        const NOSIGNAL: libc::c_int = 0;
        let rc = unsafe {
            libc::send(
                fd,
                bytes[at..].as_ptr() as *const libc::c_void,
                bytes.len() - at,
                NOSIGNAL | libc::MSG_DONTWAIT,
            )
        };
        if rc > 0 {
            at += rc as usize;
            continue;
        }
        let e = std::io::Error::last_os_error().raw_os_error();
        if rc == 0 {
            return Err(AuthError::RankAuthClosed);
        }
        if e == Some(libc::EINTR) || e == Some(libc::EAGAIN) {
            continue;
        }
        return Err(AuthError::RankAuthClosed);
    }
    Ok(())
}

/// A raw socket address (128 bytes).
type Address = [u8; 128];

/// The address family from its bytes: the BSDs put a length byte first
/// (upstream rank_auth.zig:266 family).
fn family(a: &Address) -> u32 {
    #[cfg(any(target_os = "macos", target_os = "ios", target_os = "freebsd"))]
    {
        a[1] as u32
    }
    #[cfg(not(any(target_os = "macos", target_os = "ios", target_os = "freebsd")))]
    {
        u16::from_ne_bytes([a[0], a[1]]) as u32
    }
}

fn loopback(ip: &[u8]) -> bool {
    if ip.len() == 4 {
        return ip[0] == 127;
    }
    if ip[..15].iter().all(|b| *b == 0) && ip[15] == 1 {
        return true;
    }
    // IPv4 in IPv6
    ip[..10].iter().all(|b| *b == 0) && ip[10] == 0xff && ip[11] == 0xff && ip[12] == 127
}

/// Whether a peer at `peer` is this host: a local socket, loopback, or the
/// address `mine` this end is reached at (upstream rank_auth.zig:277
/// sameAddress).
fn same_address(peer: &Address, mine: &Address) -> bool {
    let f = family(peer);
    if f == libc::AF_UNIX as u32 {
        return true;
    }
    let (ip, at): (&[u8], usize) = if f == libc::AF_INET as u32 {
        (&peer[4..8], 4)
    } else if f == libc::AF_INET6 as u32 {
        (&peer[8..24], 8)
    } else {
        return false;
    };
    if loopback(ip) {
        return true;
    }
    family(mine) == f && ip == &mine[at..][..ip.len()]
}

/// `fd`'s peer as text for a log line, or "an unknown address" (upstream
/// rank_auth.zig:287 peerText).
pub fn peer_text(fd: libc::c_int) -> String {
    let mut peer = [0u8; 128];
    let mut len: libc::socklen_t = 128;
    let rc = unsafe {
        libc::getpeername(fd, &mut peer as *mut _ as *mut libc::sockaddr, &mut len)
    };
    if rc != 0 {
        return "an unknown address".to_string();
    }
    address_text(&peer)
}

/// One address's text (upstream rank_auth.zig:294 addressText).
fn address_text(a: &Address) -> String {
    let f = family(a);
    if f == libc::AF_UNIX as u32 {
        return "a local socket".to_string();
    }
    if f == libc::AF_INET as u32 {
        return format!("{}.{}.{}.{}", a[4], a[5], a[6], a[7]);
    }
    if f != libc::AF_INET6 as u32 {
        return "an unknown address".to_string();
    }
    let mut out = String::from("[");
    for i in 0..8 {
        if i > 0 {
            out.push(':');
        }
        out.push_str(&format!("{:x}", u16::from_be_bytes([a[8 + 2 * i], a[9 + 2 * i]])));
    }
    out.push(']');
    out
}

/// Whether `fd`'s peer is on this host; a peer whose address cannot be
/// read counts as another host (upstream rank_auth.zig:307 sameHost).
fn same_host(fd: libc::c_int) -> bool {
    let mut peer = [0u8; 128];
    let mut mine = [0u8; 128];
    let mut peer_len: libc::socklen_t = 128;
    let mut mine_len: libc::socklen_t = 128;
    if unsafe { libc::getpeername(fd, &mut peer as *mut _ as *mut libc::sockaddr, &mut peer_len) }
        != 0
    {
        return false;
    }
    if unsafe { libc::getsockname(fd, &mut mine as *mut _ as *mut libc::sockaddr, &mut mine_len) }
        != 0
    {
        return false;
    }
    same_address(&peer, &mine)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_unkeyed_placeholder_is_the_documented_digest_and_the_secret_family_reads() {
        // the public placeholder: SHA-256 of "TFRK no key v1"
        use sha2::{Digest, Sha256};
        assert_eq!(UNKEYED, <[u8; 32]>::from(Sha256::digest(b"TFRK no key v1")));
        const { assert!(!Secret::NONE.keyed) }; // the placeholder proves nothing
        let k = Secret::from_bytes(b"a shared rank secret for the tests").unwrap();
        assert!(k.keyed);
        assert_ne!(k.key, UNKEYED);
        // a short secret refuses
        assert_eq!(Secret::from_bytes(b"short").err(), Some(AuthError::SecretTooShort));
        // the env: unset is none
        // SAFETY: the test process sets no concurrent readers of this variable.
        unsafe { std::env::remove_var(ENV_NAME) };
        assert_eq!(Secret::from_env().unwrap(), Secret::NONE);
        // the explanations name the setting
        let why = explain(&AuthError::RankAuthKeyRequired).unwrap();
        assert!(why.contains(ENV_NAME));
        assert!(explain(&AuthError::SecretNotPrivate).unwrap().contains("chmod 600"));
    }

    #[test]
    fn a_group_across_hosts_needs_a_key_and_each_end_is_told_so() {
        // upstream rank_auth.zig:319's test
        use std::os::unix::net::UnixStream;
        let k = Secret::from_bytes(b"a shared rank secret for the tests").unwrap();
        // no key at either end, the peer on another host: the connector
        // sends nothing, rank 0 names the setting
        for theirs in [Secret::NONE, k] {
            let (a, b) = UnixStream::pair().unwrap();
            let fd_a = std::os::unix::io::AsRawFd::as_raw_fd(&a);
            let fd_b = std::os::unix::io::AsRawFd::as_raw_fd(&b);
            let err = std::sync::Arc::new(std::sync::Mutex::new(None));
            let got = std::sync::Arc::clone(&err);
            let thread = std::thread::spawn(move || {
                let r = connect_as(fd_a, &theirs, Purpose::Rocm, 1, 2, 3000, false);
                *got.lock().unwrap() = r.err();
                unsafe { libc::shutdown(fd_a, libc::SHUT_WR) };
            });
            assert_eq!(
                accept_as(fd_b, &Secret::NONE, &[Purpose::Rocm], 3000, false),
                Err(AuthError::RankAuthKeyRequired)
            );
            thread.join().unwrap();
            assert_eq!(
                *err.lock().unwrap(),
                Some(if theirs.keyed {
                    AuthError::RankAuthPeerHasNoKey
                } else {
                    AuthError::RankAuthKeyRequired
                })
            );
        }
        // the same key at both ends meets across hosts
        let (a, b) = UnixStream::pair().unwrap();
        let fd_a = std::os::unix::io::AsRawFd::as_raw_fd(&a);
        let fd_b = std::os::unix::io::AsRawFd::as_raw_fd(&b);
        let err = std::sync::Arc::new(std::sync::Mutex::new(None));
        let got = std::sync::Arc::clone(&err);
        let thread = std::thread::spawn(move || {
            let r = connect_as(fd_a, &k, Purpose::Rocm, 1, 2, 3000, false);
            *got.lock().unwrap() = r.err();
        });
        let proven = accept_as(fd_b, &k, &[Purpose::Rocm], 3000, false).unwrap();
        thread.join().unwrap();
        assert_eq!(*err.lock().unwrap(), None);
        assert_eq!(proven.rank, 1);
        assert!(explain(&AuthError::RankAuthKeyRequired)
            .unwrap()
            .contains(ENV_NAME));
    }

    #[test]
    fn this_host_is_loopback_a_local_socket_or_the_address_the_connection_reached() {
        // upstream rank_auth.zig:352's test (the BSD structs written out)
        fn v4(a: u8, b: u8, c: u8, d: u8) -> Address {
            let mut out = [0u8; 128];
            let mut inaddr: libc::sockaddr_in = unsafe { std::mem::zeroed() };
            inaddr.sin_family = libc::AF_INET as libc::sa_family_t;
            inaddr.sin_addr.s_addr = u32::from_ne_bytes([a, b, c, d]);
            let bytes = unsafe {
                std::slice::from_raw_parts(
                    &inaddr as *const _ as *const u8,
                    std::mem::size_of::<libc::sockaddr_in>(),
                )
            };
            out[..bytes.len()].copy_from_slice(bytes);
            out
        }
        fn v6(ip: [u8; 16]) -> Address {
            let mut out = [0u8; 128];
            let mut inaddr: libc::sockaddr_in6 = unsafe { std::mem::zeroed() };
            inaddr.sin6_family = libc::AF_INET6 as libc::sa_family_t;
            inaddr.sin6_addr.s6_addr = ip;
            let bytes = unsafe {
                std::slice::from_raw_parts(
                    &inaddr as *const _ as *const u8,
                    std::mem::size_of::<libc::sockaddr_in6>(),
                )
            };
            out[..bytes.len()].copy_from_slice(bytes);
            out
        }
        let lan = v4(10, 0, 0, 5);
        assert!(same_address(&v4(127, 0, 0, 1), &lan));
        assert!(same_address(&v4(127, 9, 9, 9), &lan));
        assert!(same_address(&v4(10, 0, 0, 5), &lan));
        assert!(!same_address(&v4(10, 0, 0, 6), &lan));
        assert!(!same_address(&v4(10, 0, 0, 5), &v4(127, 0, 0, 1)));
        let mut one = [0u8; 16];
        one[15] = 1;
        let mut mapped = [0u8; 16];
        mapped[10] = 0xff;
        mapped[11] = 0xff;
        mapped[12] = 127;
        let mut far = [0u8; 16];
        far[0] = 0x20;
        far[15] = 7;
        assert!(same_address(&v6(one), &v6(far)));
        assert!(same_address(&v6(mapped), &v6(far)));
        assert!(same_address(&v6(far), &v6(far)));
        assert!(!same_address(&v6(far), &v6(one)));
        assert!(!same_address(&v6(far), &lan));
        let unknown: Address = [0; 128];
        assert!(!same_address(&unknown, &lan));
        let mut local: Address = [0; 128];
        let mut un: libc::sockaddr_un = unsafe { std::mem::zeroed() };
        un.sun_family = libc::AF_UNIX as libc::sa_family_t;
        let bytes = unsafe {
            std::slice::from_raw_parts(
                &un as *const _ as *const u8,
                std::mem::size_of::<libc::sockaddr_un>(),
            )
        };
        local[..bytes.len()].copy_from_slice(bytes);
        assert!(same_address(&local, &lan));
        // the same addresses as a refusal's log line names them
        assert_eq!(address_text(&lan), "10.0.0.5");
        assert_eq!(address_text(&v6(far)), "[2000:0:0:0:0:0:0:7]");
        assert_eq!(address_text(&local), "a local socket");
        assert_eq!(address_text(&unknown), "an unknown address");
        let (a, b) = std::os::unix::net::UnixStream::pair().unwrap();
        use std::os::unix::io::AsRawFd;
        assert!(same_host(a.as_raw_fd()) && same_host(b.as_raw_fd()));
    }
}
