//! A session's own prompt-cache scope, reached only with its token; a bundle
//! carries id and token digest.
//!
//! Port of `zig/src/server/handover.zig` (221 lines): the scope registry, its
//! refusals and the hex spellings. Zig's `std.Io.Mutex` and injected `io`
//! become `std::sync::Mutex` and `getrandom`; the nanosecond time keeps its
//! wide integer (`i128` for Zig's `i96`).

use std::fmt;
use std::sync::Mutex;

use sha2::{Digest as _, Sha256};

/// A scope's id: 16 random bytes.
pub type Id = [u8; 16];

/// The token that reaches it, shown once and never kept: 32 random bytes.
pub type Token = [u8; 32];

/// A token's SHA-256, which the registry keeps instead.
pub type Digest = [u8; 32];

/// A scope's token is honoured this long after the scope is made (or adopted
/// from a bundle).
///
/// Upstream: `handover.zig:10  pub const lifetime_ns`.
pub const LIFETIME_NS: i128 = 24 * 3_600 * 1_000_000_000;

/// Why a handover request is refused: its HTTP status and the code a client
/// sees. Never a quiet prefill.
///
/// Upstream: `handover.zig:13  pub const Refusal`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refusal {
    NotFound,
    Denied,
    ForeignBuild,
    Corrupt,
    NotLoaded,
    NoState,
}

impl Refusal {
    /// The HTTP status.
    ///
    /// Upstream: `handover.zig:21  pub fn status`.
    pub fn status(self) -> u16 {
        match self {
            Refusal::NotFound | Refusal::NoState => 404,
            Refusal::Denied => 403,
            Refusal::ForeignBuild | Refusal::NotLoaded => 409,
            Refusal::Corrupt => 422,
        }
    }

    /// The code a client sees.
    ///
    /// Upstream: `handover.zig:30  pub fn code`.
    pub fn code(self) -> &'static str {
        match self {
            Refusal::NotFound => "handover_not_found",
            Refusal::Denied => "handover_denied",
            Refusal::ForeignBuild => "handover_foreign_build",
            Refusal::Corrupt => "handover_corrupt",
            Refusal::NotLoaded => "handover_not_loaded",
            Refusal::NoState => "handover_no_state",
        }
    }
}

/// A new scope's id and token: the token is shown to its session once and
/// never kept.
///
/// Upstream: `handover.zig:35  pub const Made`.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct Made {
    pub id: Id,
    pub token: Token,
    pub scope: u64,
}

impl fmt::Debug for Made {
    /// The token is a secret: its debug form is redacted, so a log line
    /// cannot leak it.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Made")
            .field("id", &self.id)
            .field("token", &"<redacted>")
            .field("scope", &self.scope)
            .finish()
    }
}

/// The scope a request's id and token reach, or why not.
///
/// Upstream: `handover.zig:38  pub const Checked`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Checked {
    Scope(u64),
    Refused(Refusal),
}

/// One kept scope: its id, its token's digest, its scope value and its
/// expiry.
#[derive(Clone, Copy, Debug)]
struct Kept {
    id: Id,
    digest: Digest,
    scope: u64,
    expires: i128,
}

/// The registry's state under its lock.
#[derive(Debug)]
struct Inner {
    kept: Vec<Kept>,
    /// Scope values; 0 is the shared cache and is never handed out.
    next: u64,
}

impl Default for Inner {
    /// Scope values start at one: 0 is the shared cache.
    fn default() -> Inner {
        Inner {
            kept: Vec::new(),
            next: 1,
        }
    }
}

/// Scopes by id, each under its token, with the scope values handed out.
///
/// Upstream: `handover.zig:51  pub const Registry`.
#[derive(Debug, Default)]
pub struct Registry {
    inner: Mutex<Inner>,
}

impl Registry {
    /// A session's first request asked for a scope: a fresh id, token and
    /// scope value.
    ///
    /// Upstream: `handover.zig:61  pub fn make`.
    ///
    /// # Panics
    /// When the OS random source is unavailable (upstream's `io.random`
    /// cannot fail).
    pub fn make(&self, now: i128) -> Made {
        let mut made = Made {
            id: [0; 16],
            token: [0; 32],
            scope: 0,
        };
        getrandom::fill(&mut made.id).expect("the OS random source");
        getrandom::fill(&mut made.token).expect("the OS random source");
        let mut inner = self.inner.lock().expect("the handover registry lock");
        made.scope = take(&mut inner);
        inner.kept.push(Kept {
            id: made.id,
            digest: digest_of(made.token),
            scope: made.scope,
            expires: now + LIFETIME_NS,
        });
        made
    }

    /// An imported bundle's scope on this server; a second import of the
    /// same id keeps its scope value.
    ///
    /// Upstream: `handover.zig:73  pub fn adopt`.
    ///
    /// # Errors
    /// [`HandoverIdTaken`] when the id is kept under another digest.
    ///
    /// # Panics
    /// When the registry lock is poisoned.
    pub fn adopt(&self, id: Id, digest: Digest, now: i128) -> Result<u64, HandoverIdTaken> {
        let mut inner = self.inner.lock().expect("the handover registry lock");
        if let Some(i) = index(&inner, id) {
            if !constant_time_eq(&inner.kept[i].digest, &digest) {
                return Err(HandoverIdTaken);
            }
            inner.kept[i].expires = now + LIFETIME_NS;
            return Ok(inner.kept[i].scope);
        }
        let scope = take(&mut inner);
        inner.kept.push(Kept {
            id,
            digest,
            scope,
            expires: now + LIFETIME_NS,
        });
        Ok(scope)
    }

    /// The scope `id` names, if `token` is its own and the scope hasn't
    /// expired.
    ///
    /// Upstream: `handover.zig:87  pub fn check`.
    ///
    /// # Panics
    /// When the registry lock is poisoned.
    pub fn check(&self, id: Id, token: Token, now: i128) -> Checked {
        let inner = self.inner.lock().expect("the handover registry lock");
        let Some(i) = index(&inner, id) else {
            return Checked::Refused(Refusal::NotFound);
        };
        let k = inner.kept[i];
        if !constant_time_eq(&k.digest, &digest_of(token)) {
            return Checked::Refused(Refusal::Denied);
        }
        if now >= k.expires {
            return Checked::Refused(Refusal::Denied);
        }
        Checked::Scope(k.scope)
    }

    /// Forgets `id` (its token checked first): the scope value, so its cache
    /// entries and bundle can go too.
    ///
    /// Upstream: `handover.zig:98  pub fn drop`.
    ///
    /// # Panics
    /// When the registry lock is poisoned.
    pub fn drop(&self, id: Id, token: Token) -> Checked {
        let mut inner = self.inner.lock().expect("the handover registry lock");
        let Some(i) = index(&inner, id) else {
            return Checked::Refused(Refusal::NotFound);
        };
        if !constant_time_eq(&inner.kept[i].digest, &digest_of(token)) {
            return Checked::Refused(Refusal::Denied);
        }
        let scope = inner.kept[i].scope;
        inner.kept.swap_remove(i);
        Checked::Scope(scope)
    }

    /// Scopes whose time ran out, removed; their values appended to `out`
    /// for the cache to drop.
    ///
    /// Upstream: `handover.zig:109  pub fn expire`.
    ///
    /// # Panics
    /// When the registry lock is poisoned.
    pub fn expire(&self, now: i128, out: &mut Vec<u64>) {
        let mut inner = self.inner.lock().expect("the handover registry lock");
        let mut i = 0;
        while i < inner.kept.len() {
            if now < inner.kept[i].expires {
                i += 1;
                continue;
            }
            out.push(inner.kept[i].scope);
            inner.kept.swap_remove(i);
        }
    }
}

/// The kept scope named by `id`.
///
/// Upstream: `handover.zig:123  fn index`.
fn index(inner: &Inner, id: Id) -> Option<usize> {
    inner.kept.iter().position(|k| k.id == id)
}

/// The next scope value.
///
/// Upstream: `handover.zig:128  fn take`.
fn take(inner: &mut Inner) -> u64 {
    let s = inner.next;
    inner.next += 1;
    s
}

/// A token's digest.
///
/// Upstream: `handover.zig:135  pub fn digestOf`.
pub fn digest_of(token: Token) -> Digest {
    Sha256::digest(token).into()
}

/// Whether two digests are equal in time independent of their bytes.
fn constant_time_eq(a: &Digest, b: &Digest) -> bool {
    let mut diff = 0u8;
    for (x, y) in a.iter().zip(b) {
        diff |= x ^ y;
    }
    diff == 0
}

/// A fixed-size value from its lowercase or uppercase hex spelling (none:
/// wrong length or not hex).
///
/// Upstream: `handover.zig:142  pub fn parseHex`.
pub fn parse_hex<const N: usize>(spelled: &str) -> Option<[u8; N]> {
    if spelled.len() != N * 2 || !spelled.is_ascii() {
        return None;
    }
    let bytes = spelled.as_bytes();
    if !bytes.iter().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    let mut out = [0u8; N];
    for (i, o) in out.iter_mut().enumerate() {
        *o = u8::from_str_radix(&spelled[2 * i..2 * i + 2], 16).ok()?;
    }
    Some(out)
}

/// The lowercase hex spelling of `bytes`.
///
/// Upstream: `handover.zig:149  pub fn hex`.
pub fn hex(bytes: &[u8]) -> String {
    use std::fmt::Write as _;

    let mut out = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        write!(out, "{b:02x}").expect("a string write");
    }
    out
}

/// The id was adopted under another token's digest.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HandoverIdTaken;

impl fmt::Display for HandoverIdTaken {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("handover id taken")
    }
}

impl std::error::Error for HandoverIdTaken {}

/// The platform cannot hand a session over: --handover's bundles need POSIX
/// symlink refusal, no-follow opens and owner-only modes, and Windows refuses
/// it by name.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HandoverPlatform;

impl fmt::Display for HandoverPlatform {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("handover is not supported on this platform")
    }
}

impl std::error::Error for HandoverPlatform {}

/// Whether this platform serves handover bundles at all.
///
/// Upstream: `handover.zig:218  pub fn platform`.
///
/// # Errors
/// [`HandoverPlatform`] on Windows.
pub fn platform() -> Result<(), HandoverPlatform> {
    if cfg!(windows) {
        Err(HandoverPlatform)
    } else {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A registry whose scope values start at `next`, as a walk arranges it.
    fn starting_at(next: u64) -> Registry {
        Registry {
            inner: Mutex::new(Inner {
                kept: Vec::new(),
                next,
            }),
        }
    }

    /// Upstream: `handover.zig:153  test "a scope is reached only with its
    /// own unexpired token"`.
    #[test]
    fn a_scope_is_reached_only_with_its_own_unexpired_token() {
        let r = Registry::default();
        let a = r.make(0);
        let b = r.make(0);
        assert!(a.scope != 0 && b.scope != 0 && a.scope != b.scope);
        assert_eq!(r.check(a.id, a.token, 1), Checked::Scope(a.scope));
        assert_eq!(r.check(a.id, b.token, 1), Checked::Refused(Refusal::Denied));
        let mut unknown = a.id;
        unknown[0] ^= 0xff;
        assert_eq!(
            r.check(unknown, a.token, 1),
            Checked::Refused(Refusal::NotFound)
        );
        assert_eq!(
            r.check(a.id, a.token, LIFETIME_NS),
            Checked::Refused(Refusal::Denied)
        );
    }

    /// Upstream: `handover.zig:169  test "an adopted bundle keeps its id and
    /// digest under a scope of this server's own"`.
    #[test]
    fn an_adopted_bundle_keeps_its_id_and_digest() {
        let home = Registry::default();
        let away = starting_at(40);
        let made = home.make(0);
        let scope = away
            .adopt(made.id, digest_of(made.token), 5)
            .expect("adopted");
        assert_eq!(scope, 40);
        assert_eq!(away.check(made.id, made.token, 6), Checked::Scope(40));
        assert_eq!(away.adopt(made.id, digest_of(made.token), 7), Ok(scope));
        let mut other = made.token;
        other[3] ^= 1;
        assert_eq!(
            away.adopt(made.id, digest_of(other), 8),
            Err(HandoverIdTaken)
        );
    }

    /// Upstream: `handover.zig:186  test "drop and expire hand back the
    /// scope values to forget"`.
    #[test]
    fn drop_and_expire_hand_back_the_scope_values() {
        let r = Registry::default();
        let a = r.make(0);
        let b = r.make(100);
        assert_eq!(r.drop(a.id, b.token), Checked::Refused(Refusal::Denied));
        assert_eq!(r.drop(a.id, a.token), Checked::Scope(a.scope));
        assert_eq!(
            r.check(a.id, a.token, 1),
            Checked::Refused(Refusal::NotFound)
        );
        let mut gone = Vec::new();
        r.expire(LIFETIME_NS + 100, &mut gone);
        assert_eq!(gone, [b.scope]);
    }

    /// Upstream: `handover.zig:202  test "refusals carry the documented
    /// status and code"`.
    #[test]
    fn refusals_carry_the_documented_status_and_code() {
        assert_eq!(Refusal::ForeignBuild.status(), 409);
        assert_eq!(Refusal::NotLoaded.status(), 409);
        assert_eq!(Refusal::Corrupt.code(), "handover_corrupt");
        assert_eq!(Refusal::NoState.status(), 404);
    }

    /// Upstream: `handover.zig:209  test "hex round trip, and a bad spelling
    /// is null"`.
    #[test]
    fn hex_round_trips_and_a_bad_spelling_is_none() {
        let t: Token = [0xab; 32];
        let h = hex(&t);
        assert_eq!(parse_hex::<32>(&h), Some(t));
        assert_eq!(parse_hex::<32>(&h[..10]), None);
        assert_eq!(parse_hex::<16>("zzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzz"), None);
    }

    /// Upstream has no walk; this one pins that the debug form keeps the
    /// token out (a derived one would print it).
    #[test]
    fn the_made_debug_form_redacts_the_token() {
        let made = Made {
            id: [1; 16],
            token: [0xde; 32],
            scope: 5,
        };
        let text = format!("{made:?}");
        assert!(text.contains("<redacted>"), "{text}");
        assert!(!text.contains("222"), "{text}"); // 0xde
        assert!(text.contains("scope: 5"), "{text}");
    }

    /// Upstream has no walk; this one pins the platform gate.
    #[test]
    fn the_platform_gate_refuses_windows_only() {
        assert_eq!(
            platform(),
            if cfg!(windows) {
                Err(HandoverPlatform)
            } else {
                Ok(())
            }
        );
    }
}
