//! The ring's shared secret: the rank key file (sys.rank_auth.key), and
//! each link's mutual HMAC proof over nonces.
//!
//! Port of `zig/src/fabric/stage/secret.zig` (145 lines) over the ported
//! core rank key.

pub use tensorfold_core::rank_key::{self as key, Key, Nonce, Proof};

/// The fewest secret bytes a stage key file holds: the ring's own 16, so a
/// ring that starts today keeps starting.
pub const LEAST_BYTES: usize = 16;

/// Which end of a link proves (upstream secret.zig:16 Role).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Role {
    Connector = b'C',
    Acceptor = b'A',
}

/// The key for the secret in a regular owner-only file of 16 B to 4 KiB
/// (upstream secret.zig:19 fromFile).
pub fn from_file(path: &str) -> Result<Key, key::KeyError> {
    key::from_file(path, LEAST_BYTES)
}

/// The key for secret bytes (trailing whitespace dropped), at least 16 of
/// them (upstream secret.zig:24 fromBytes).
pub fn from_bytes(bytes: &[u8]) -> Result<Key, key::KeyError> {
    key::from_bytes(bytes, LEAST_BYTES)
}

pub use key::nonce;
pub use key::same;

/// The proof the `role` end of a link (rank `rank` of `world`) sends: its
/// peer's nonce, then its own (upstream secret.zig:34 proof).
#[allow(clippy::too_many_arguments)] // upstream's own signature
pub fn proof(
    k: &Key,
    role: Role,
    rank: u32,
    world: u32,
    fingerprint: &[u8; 32],
    theirs: &Nonce,
    mine: &Nonce,
) -> Proof {
    let mut ints = [0u8; 8];
    ints[0..4].copy_from_slice(&rank.to_le_bytes());
    ints[4..8].copy_from_slice(&world.to_le_bytes());
    key::mac(
        k,
        &[b"TFST link v1", &[role as u8], &ints, fingerprint, theirs, mine],
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn proofs_bind_the_key_the_role_the_rank_the_fingerprint_and_both_nonces() {
        // upstream secret.zig:42's test
        let k = from_bytes(b"correct horse battery staple\n").unwrap();
        let other = from_bytes(b"correct horse battery staplf").unwrap();
        let fp = [7u8; 32];
        let a = nonce().unwrap();
        let b = nonce().unwrap();
        let p = proof(&k, Role::Connector, 1, 3, &fp, &a, &b);
        assert!(same(&p, &proof(&k, Role::Connector, 1, 3, &fp, &a, &b)));
        assert!(!same(&p, &proof(&other, Role::Connector, 1, 3, &fp, &a, &b)));
        assert!(!same(&p, &proof(&k, Role::Acceptor, 1, 3, &fp, &a, &b)));
        assert!(!same(&p, &proof(&k, Role::Connector, 2, 3, &fp, &a, &b)));
        assert!(!same(&p, &proof(&k, Role::Connector, 1, 3, &fp, &b, &a)));
        let mut fp2 = fp;
        fp2[0] ^= 1;
        assert!(!same(&p, &proof(&k, Role::Connector, 1, 3, &fp2, &a, &b)));
        assert_ne!(a, b);
    }

    #[test]
    fn a_proofs_bytes_are_the_ones_the_ring_has_always_sent() {
        // upstream secret.zig:60's test: the HMAC written out by hand
        let k = from_bytes(b"0123456789abcdef").unwrap();
        let fp = [7u8; 32];
        let theirs: Nonce = [1; 32];
        let mine: Nonce = [2; 32];
        let want = key::mac(
            &k,
            &[
                b"TFST link v1",
                b"C",
                &[1, 0, 0, 0, 3, 0, 0, 0],
                &fp,
                &theirs,
                &mine,
            ],
        );
        assert_eq!(proof(&k, Role::Connector, 1, 3, &fp, &theirs, &mine), want);
    }

    #[test]
    fn a_key_file_must_be_owner_only_and_hold_16_bytes_to_4_kib() {
        // upstream secret.zig:78's test
        assert_eq!(from_bytes(b"short secret \n").err(), Some(key::KeyError::SecretTooShort));
        assert_eq!(
            from_file("/nonexistent/stage-secret").err(),
            Some(key::KeyError::SecretUnreadable)
        );
        let dir = std::env::temp_dir().join(format!("tf-stage-secret-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("secret");
        let p = path.to_str().unwrap();
        use std::os::unix::fs::PermissionsExt;
        for (mode, ok) in [(0o600, true), (0o644, false), (0o640, false)] {
            let mut f = std::fs::File::create(&path).unwrap();
            f.write_all(b"0123456789abcdef0123\n").unwrap();
            f.sync_all().unwrap();
            drop(f);
            std::fs::set_permissions(&path, std::fs::Permissions::from_mode(mode)).unwrap();
            if ok {
                assert_eq!(from_file(p), from_bytes(b"0123456789abcdef0123"));
            } else {
                assert_eq!(from_file(p).err(), Some(key::KeyError::SecretNotPrivate));
            }
        }
        // over 4 KiB refuses
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600)).unwrap();
        std::fs::write(&path, vec![b'k'; 4097]).unwrap();
        assert_eq!(from_file(p).err(), Some(key::KeyError::SecretTooLong));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_16_byte_stage_key_still_loads_through_a_link_where_a_rank_key_needs_32() {
        // upstream secret.zig:105's test
        let dir = std::env::temp_dir().join(format!("tf-stage-least-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("secret");
        let link = dir.join("link");
        let p = path.to_str().unwrap();
        let l = link.to_str().unwrap();
        use std::os::unix::fs::PermissionsExt;
        let text = [b'k'; 32];
        for (len, stage, rank) in [(15usize, false, false), (16, true, false), (31, true, false), (32, true, true)] {
            std::fs::write(&path, &text[..len]).unwrap();
            std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600)).unwrap();
            if stage {
                assert_eq!(from_file(p), from_bytes(&text[..len]), "len {len}");
            } else {
                assert_eq!(from_file(p).err(), Some(key::KeyError::SecretTooShort), "len {len}");
            }
            let rank_read = tensorfold_core::rank_auth::Secret::from_file(p);
            if rank {
                assert_eq!(rank_read.map(|s| s.key).ok(), from_bytes(&text[..len]).ok(), "len {len}");
            } else {
                assert!(rank_read.is_err(), "len {len}");
            }
        }
        // the 16-byte key through a symbolic link, as a secret mount gives
        // it: the same key, with the same mode check
        std::fs::write(&path, &text[..16]).unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600)).unwrap();
        let _ = std::fs::remove_file(&link);
        std::os::unix::fs::symlink(&path, &link).unwrap();
        assert_eq!(from_file(p), from_file(l));
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o644)).unwrap();
        assert_eq!(from_file(l).err(), Some(key::KeyError::SecretNotPrivate));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
