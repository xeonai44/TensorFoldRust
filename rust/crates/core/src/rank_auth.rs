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
    /// unset or blank (upstream rank_auth.zig:80 fromEnv; the platform's
    /// path expansion rides the environment tranche).
    pub fn from_env() -> Result<Secret, AuthError> {
        match std::env::var(ENV_NAME) {
            Ok(text) if !text.trim().is_empty() => Secret::from_file(&text),
            Ok(_) => Ok(Secret::NONE),
            Err(std::env::VarError::NotPresent) => Ok(Secret::NONE),
            Err(_) => Err(AuthError::SecretUnreadable),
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
}
