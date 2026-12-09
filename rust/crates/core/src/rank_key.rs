//! A rank group's shared key: the SHA-256 of an owner-only file, 32 random
//! bytes per nonce, HMAC-SHA256 over parts.
//!
//! Port of `zig/src/platform/rank_key.zig` (177 lines). The HMAC is written
//! over the ported SHA-256 (the Zig std supplies one); the mode check uses
//! `fstat` on every Unix (the source's Linux statx branch is a libc gap the
//! port's libc does not have).

use sha2::{Digest, Sha256};
use std::ffi::CString;
use std::io::Read;
use std::os::fd::FromRawFd;

/// The shared key.
pub type Key = [u8; 32];
/// A per-link random value.
pub type Nonce = [u8; 32];
/// An HMAC-SHA256 tag.
pub type Proof = [u8; 32];

/// The most bytes a key file holds.
pub const MOST_BYTES: usize = 4096;

/// The key module's refusals (upstream rank_key.zig:16 Error).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KeyError {
    SecretUnreadable,
    SecretNotAFile,
    SecretNotPrivate,
    SecretTooShort,
    SecretTooLong,
    NoRandom,
}

impl std::fmt::Display for KeyError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            KeyError::SecretUnreadable => "SecretUnreadable",
            KeyError::SecretNotAFile => "SecretNotAFile",
            KeyError::SecretNotPrivate => "SecretNotPrivate",
            KeyError::SecretTooShort => "SecretTooShort",
            KeyError::SecretTooLong => "SecretTooLong",
            KeyError::NoRandom => "NoRandom",
        })
    }
}

impl std::error::Error for KeyError {}

/// The key for the secret in `path`: its SHA-256, trailing whitespace
/// dropped. The file must be an owner-only regular file of `least` bytes
/// to 4 KiB (upstream rank_key.zig:19 fromFile).
pub fn from_file(path: &str, least: usize) -> Result<Key, KeyError> {
    let cpath = CString::new(path).map_err(|_| KeyError::SecretUnreadable)?;
    let fd = unsafe { libc::open(cpath.as_ptr(), libc::O_RDONLY | libc::O_CLOEXEC | libc::O_NONBLOCK) };
    if fd < 0 {
        return Err(KeyError::SecretUnreadable);
    }
    // the owner closes it on every return
    let mut file = unsafe { std::fs::File::from_raw_fd(fd) };
    let m = mode(fd)?;
    if m & 0o170000 != 0o100000 {
        return Err(KeyError::SecretNotAFile);
    }
    if m & 0o077 != 0 {
        return Err(KeyError::SecretNotPrivate);
    }
    let mut buf = [0u8; MOST_BYTES];
    let mut n: usize = 0;
    while n < buf.len() {
        let got = file.read(&mut buf[n..]).map_err(|_| KeyError::SecretUnreadable)?;
        if got == 0 {
            break;
        }
        n += got;
    }
    if n == buf.len() {
        let mut more = [0u8; 1];
        if file.read(&mut more).map_err(|_| KeyError::SecretUnreadable)? != 0 {
            return Err(KeyError::SecretTooLong);
        }
    }
    from_bytes(&buf[..n], least)
}

/// The descriptor's type and permission bits (upstream rank_key.zig:52
/// mode).
fn mode(fd: libc::c_int) -> Result<u32, KeyError> {
    let mut st: libc::stat = unsafe { std::mem::zeroed() };
    if unsafe { libc::fstat(fd, &mut st) } != 0 {
        return Err(KeyError::SecretUnreadable);
    }
    Ok(st.st_mode as u32)
}

/// The key for secret `bytes` (trailing whitespace dropped), refused under
/// `least` bytes (upstream rank_key.zig:65 fromBytes).
pub fn from_bytes(bytes: &[u8], least: usize) -> Result<Key, KeyError> {
    let s = bytes.trim_ascii_end();
    if s.len() < least {
        return Err(KeyError::SecretTooShort);
    }
    Ok(Sha256::digest(s).into())
}

/// 32 bytes from the kernel's random source (upstream rank_key.zig:76
/// nonce).
pub fn nonce() -> Result<Nonce, KeyError> {
    let mut n = [0u8; 32];
    let mut f = std::fs::File::open("/dev/urandom").map_err(|_| KeyError::NoRandom)?;
    f.read_exact(&mut n).map_err(|_| KeyError::NoRandom)?;
    Ok(n)
}

/// The HMAC-SHA256 of `parts` under the key (upstream rank_key.zig:92
/// mac).
pub fn mac(key: &Key, parts: &[&[u8]]) -> Proof {
    let mut ipad = [0x36u8; 64];
    let mut opad = [0x5cu8; 64];
    for (i, k) in key.iter().enumerate() {
        ipad[i] ^= k;
        opad[i] ^= k;
    }
    let mut inner = Sha256::new();
    inner.update(ipad);
    for p in parts {
        inner.update(p);
    }
    let inner = inner.finalize();
    let mut outer = Sha256::new();
    outer.update(opad);
    outer.update(inner);
    outer.finalize().into()
}

/// Whether two proofs are equal, in constant time (upstream
/// rank_key.zig:101 same).
pub fn same(got: &Proof, want: &Proof) -> bool {
    let mut diff = 0u8;
    for (a, b) in got.iter().zip(want) {
        diff |= a ^ b;
    }
    diff == 0
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn the_key_is_the_digest_of_the_trimmed_secret() {
        // the source's test file pins this through its callers; the walk
        // pins the digest and the length rule
        let key = from_bytes(b"0123456789abcdef0123\n", 16).unwrap();
        assert_eq!(key, <[u8; 32]>::from(Sha256::digest(b"0123456789abcdef0123")));
        assert_eq!(from_bytes(b"short secret \n", 16), Err(KeyError::SecretTooShort));
        // a file that is not owner-only refuses
        let dir = std::env::temp_dir().join(format!("tf-key-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("secret");
        let mut f = std::fs::File::create(&path).unwrap();
        f.write_all(b"0123456789abcdef0123\n").unwrap();
        f.sync_all().unwrap();
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600)).unwrap();
        let p = path.to_str().unwrap();
        assert_eq!(from_file(p, 16), Ok(key));
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o644)).unwrap();
        assert_eq!(from_file(p, 16), Err(KeyError::SecretNotPrivate));
        assert_eq!(from_file("/nonexistent/stage-secret", 16), Err(KeyError::SecretUnreadable));
        // a directory refuses as not a file
        std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o700)).unwrap();
        assert_eq!(from_file(dir.to_str().unwrap(), 16), Err(KeyError::SecretNotAFile));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_mac_binds_every_part_and_the_comparison_is_exact() {
        let key = from_bytes(b"0123456789abcdef", 16).unwrap();
        let a = mac(&key, &[b"TFST link v1", b"C", &[1, 0, 0, 0, 3, 0, 0, 0]]);
        assert!(same(&a, &mac(&key, &[b"TFST link v1", b"C", &[1, 0, 0, 0, 3, 0, 0, 0]])));
        assert!(!same(&a, &mac(&key, &[b"TFST link v1", b"A", &[1, 0, 0, 0, 3, 0, 0, 0]])));
        assert!(!same(&a, &mac(&key, &[b"TFST link v1", b"C", &[2, 0, 0, 0, 3, 0, 0, 0]])));
        let other = from_bytes(b"correct horse battery staple", 16).unwrap();
        assert!(!same(&a, &mac(&other, &[b"TFST link v1", b"C", &[1, 0, 0, 0, 3, 0, 0, 0]])));
        // the nonce is 32 fresh bytes
        let n1 = nonce().unwrap();
        let n2 = nonce().unwrap();
        assert_eq!(n1.len(), 32);
        assert_ne!(n1, n2);
    }
}
