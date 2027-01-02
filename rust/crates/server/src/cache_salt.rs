//! cache_salt: a kept prompt state is found only by a request with the same salt (its field, or its API key).
//!
//! Port of `zig/src/server/cache_salt.zig` (110 lines). The server's `tool_ids`
//! key is passed explicitly here rather than read off a `Server`, so the
//! routes can share it with [`crate::ids`] without a server type dependency.

use crate::errors::Refused;
use crate::ids::Key;
use serde_json::Value;

/// The longest salt a request may send.
///
/// Upstream: `most` (cache_salt.zig:11).
pub const MOST: usize = 1024;

/// The request's ``cache_salt``: its keyed hash, or 0 when absent; a non-empty string of at most `MOST` bytes.
///
/// Upstream: `field` (cache_salt.zig:15).
pub fn field(secret: &Key, body: &Value) -> Result<u64, Refused> {
    let v = match body.get("cache_salt") {
        None | Some(Value::Null) => return Ok(0),
        Some(v) => v,
    };
    match v {
        Value::String(s) if !s.is_empty() && s.len() <= MOST => {
            Ok(mix(secret, 0, "field", s.as_bytes()))
        }
        _ => Err(Refused::request(format!(
            "cache_salt must be a non-empty string of at most {MOST} bytes"
        ))),
    }
}

/// --cache-salt-per-key: the salt mixed with the matched API key's digest (no key matched: the salt as it is).
///
/// Upstream: `withKey` (cache_salt.zig:21).
pub fn with_key(secret: &Key, per_key: bool, salt: u64, digest: Option<[u8; 32]>) -> u64 {
    if !per_key {
        return salt;
    }
    let Some(d) = digest else { return salt };
    mix(secret, salt, "key", &d)
}

/// The request's salt as this server keys it: the field's hash, mixed with the matched API key's under the option.
///
/// Upstream: `ofRequest` (cache_salt.zig:29). The server call is a plain
/// `with_key`; the caller passes its own key, option and digest.
pub fn of_request(
    secret: &Key,
    cache_salt_per_key: bool,
    salt: u64,
    digest: Option<[u8; 32]>,
) -> u64 {
    with_key(secret, cache_salt_per_key, salt, digest)
}

/// The request's body `cache_salt` field resolved as this server keys it:
/// `field` then `of_request` (upstream `openai.plan` + `openai.runNamed`'s
/// `ofRequest(srv, field(...), conn.key_digest)`).
///
/// # Errors
/// [`Refused`] for a malformed `cache_salt` field.
pub fn request_salt(
    secret: &Key,
    cache_salt_per_key: bool,
    body: &Value,
    digest: Option<[u8; 32]>,
) -> Result<u64, Refused> {
    let salt = field(secret, body)?;
    Ok(of_request(secret, cache_salt_per_key, salt, digest))
}

/// HMAC-SHA-256 under the server's secret over a domain, the earlier salt and one part; never 0 (0 is no salt).
///
/// Upstream: `mix` (cache_salt.zig:34). Upstream updates the HMAC state with
/// the domain, the native-endian prior salt, the little-endian part length and
/// the part; the concatenation hashes the same bytes.
fn mix(secret: &Key, prior: u64, tag: &str, part: &[u8]) -> u64 {
    let domain = format!("tensorfold cache salt 1 {tag}");
    let len = (part.len() as u64).to_le_bytes();
    let joined = [
        domain.as_bytes(),
        &prior.to_ne_bytes(),
        &len,
        part,
    ]
    .concat();
    let digest = secret.sign_bytes(&joined);
    let out = u64::from_le_bytes(digest[0..8].try_into().unwrap());
    if out == 0 { 1 } else { out }
}

/// The salted copy: its first word marks it as RAM-only; later masked words retain every input bit.
///
/// Upstream: `salted` (cache_salt.zig:63).
pub fn salted(base: &[u32], salt: u64) -> Result<Vec<u32>, tensorfold_core::cache_salt_key::Error> {
    tensorfold_core::cache_salt_key::salted(base, salt)
}

/// `base` (the prompt's cache key) with its first words salted, or the refusal for an engine that keys by tokens alone.
///
/// Upstream: `key` (cache_salt.zig:47).
pub fn key(
    base: &[u32],
    salt: u64,
    cache_salt_supported: bool,
    backend_name: &str,
) -> Result<Vec<u32>, Refused> {
    if salt == 0 {
        return Ok(base.to_vec());
    }
    if !cache_salt_supported {
        return Err(Refused::request(format!(
            "cache_salt is not supported by backend '{backend_name}': its prompt cache does not key requests by salt"
        )));
    }
    salted(base, salt).map_err(|_| {
        Refused::request("cache_salt cannot mask a high-bit first cache-key word")
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::errors::Kind;
    use serde_json::json;

    /// Upstream: cache_salt.zig:67 "salts: absent is 0, a string hashes
    /// under the server's key, a malformed one is refused; keys mix in per key".
    #[test]
    fn salts_absent_is_0_a_string_hashes_under_the_servers_key_a_malformed_one_is_refused_keys_mix_in_per_key() {
        let k = Key::of(b"one server's secret");
        assert_eq!(field(&k, &json!({})).unwrap(), 0);
        assert_eq!(field(&k, &json!({"cache_salt": null})).unwrap(), 0);
        let x = field(&k, &json!({"cache_salt": "tenant-a"})).unwrap();
        let y = field(&k, &json!({"cache_salt": "tenant-b"})).unwrap();
        assert!(x != 0 && y != 0 && x != y);
        assert_eq!(x, field(&k, &json!({"cache_salt": "tenant-a"})).unwrap());
        let other = Key::of(b"another server's secret");
        assert_ne!(x, field(&other, &json!({"cache_salt": "tenant-a"})).unwrap());
        for b in [
            json!({"cache_salt": ""}),
            json!({"cache_salt": 7}),
            json!({"cache_salt": ["a"]}),
        ] {
            let err = field(&k, &b).unwrap_err();
            assert_eq!(err.kind, Kind::Request);
            assert!(!err.message.contains("tenant"));
        }
        let long = json!({"cache_salt": "s".repeat(MOST + 1)});
        let err = field(&k, &long).unwrap_err();
        assert_eq!(err.kind, Kind::Request);
        assert!(err.message.contains("1024"));
        let d1 = [1u8; 32];
        let d2 = [2u8; 32];
        assert_eq!(with_key(&k, false, x, Some(d1)), x);
        assert_eq!(with_key(&k, true, x, None), x);
        assert_ne!(with_key(&k, true, 0, Some(d1)), 0);
        assert_ne!(
            with_key(&k, true, 0, Some(d1)),
            with_key(&k, true, 0, Some(d2))
        );
        assert_ne!(
            with_key(&k, true, x, Some(d1)),
            with_key(&k, true, y, Some(d1))
        );
    }

    /// Upstream: cache_salt.zig:92 "salts per key: no salt a client sends
    /// reproduces another key's, nor a keyless request's, nor its own key's".
    #[test]
    fn salts_per_key_no_salt_a_client_sends_reproduces_another_keys_nor_a_keyless_requests_nor_its_own_keys() {
        let k = Key::of(b"one server's secret");
        let d1 = [1u8; 32];
        let d2 = [2u8; 32];
        let key2 = with_key(&k, true, 0, Some(d2));
        let key1 = with_key(&k, true, 0, Some(d1));
        let bytes = key2.to_le_bytes();
        for s in [
            String::from_utf8_lossy(&d2).to_string(),
            String::from_utf8_lossy(&bytes).to_string(),
            "key".to_string(),
            "field".to_string(),
            "tensorfold cache salt 1 key".to_string(),
            "tenant-a".to_string(),
        ] {
            let own = field(&k, &json!({"cache_salt": s})).unwrap();
            let on1 = with_key(&k, true, own, Some(d1));
            assert!(on1 != key2 && on1 != key1 && on1 != own && own != key2 && own != key1);
            assert_ne!(on1, with_key(&k, true, own, Some(d2)));
        }
    }

    /// Port-added: `key` refuses a token-keyed engine and a high-bit first
    /// word by name, and an unsalted base is returned unchanged.
    #[test]
    fn key_refuses_unsupported_and_high_bit_first_words_and_passes_unsalted_through() {
        let k = Key::of(b"one server's secret");
        let d2 = [2u8; 32];
        let image = [0x8000_0005u32, 1, 2, 3, 4];
        let err = key(&image, 0xa11ce, true, "m").unwrap_err();
        assert_eq!(err.kind, Kind::Request);
        assert!(err.message.contains("high-bit"));
        assert_eq!(key(&image, 0, false, "m").unwrap(), image);
        let err = key(&[1, 2], 0xa11ce, false, "tok").unwrap_err();
        assert_eq!(err.kind, Kind::Request);
        assert!(err.message.contains("backend 'tok'"));

        let salted_key = key(&[1, 2, 3, 4, 5], 0xa11ce, true, "m").unwrap();
        assert_ne!(salted_key[0] & 0x8000_0000, 0);

        // of_request is the with_key option on the server's key.
        assert_eq!(
            of_request(&k, true, 0, Some(d2)),
            with_key(&k, true, 0, Some(d2))
        );
    }
}
