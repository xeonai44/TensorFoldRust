//! Reply ids: random ``uuid4().hex`` prefixes, and tool-call ids keyed by the server over the request asking for them.
//!
//! Port of `zig/src/server/ids.zig` (176 lines). Upstream reads its bytes from
//! the platform random source (`log.io().random`); this port reads them from
//! `getrandom`, the same source underneath. The tool-call key is HMAC-SHA-256
//! built on `sha2` (no extra dependency), held as the secret bytes and signed
//! whenever an id is derived.

use sha2::{Digest, Sha256};
use std::sync::atomic::{AtomicU64, Ordering};

/// ``prefix`` then ``n`` random lowercase hex digits.
///
/// Upstream: `make` (ids.zig:6) — each byte feeds two digits, high nibble
/// first, the pairing kept exact.
pub fn make(prefix: &str, n: usize) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let n = n.min(64); // the upstream buffer is 32 bytes, so 64 digits at most
    let mut bytes = [0u8; 32];
    if getrandom::fill(&mut bytes).is_err() {
        fallback(&mut bytes);
    }
    let mut out = String::with_capacity(prefix.len() + n);
    out.push_str(prefix);
    for i in 0..n {
        let byte = bytes[i / 2];
        let nibble = (byte >> (4 * (1 - (i % 2) as u32))) & 0xf;
        out.push(HEX[nibble as usize] as char);
    }
    out
}

/// A random lowercase UUID v4, as ``str(uuid.uuid4())``.
///
/// Upstream: `uuid4` (ids.zig:14).
pub fn uuid4() -> [u8; 36] {
    let mut b = [0u8; 16];
    if getrandom::fill(&mut b).is_err() {
        let mut fb = [0u8; 32];
        fallback(&mut fb);
        b.copy_from_slice(&fb[..16]);
    }
    b[6] = (b[6] & 0x0f) | 0x40;
    b[8] = (b[8] & 0x3f) | 0x80;
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut hex = [0u8; 32];
    for (i, byte) in b.iter().enumerate() {
        hex[i * 2] = HEX[(byte >> 4) as usize];
        hex[i * 2 + 1] = HEX[(byte & 0xf) as usize];
    }
    let mut out = [0u8; 36];
    let mut at = 0;
    for (i, &ch) in hex.iter().enumerate() {
        if matches!(i, 8 | 12 | 16 | 20) {
            out[at] = b'-';
            at += 1;
        }
        out[at] = ch;
        at += 1;
    }
    out
}

/// The entropy of last resort: nanoseconds, the process id and a counter,
/// mixed a byte at a time.
fn fallback(bytes: &mut [u8; 32]) {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0);
    let c = COUNTER.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id() as u64;
    let mut state = now ^ (pid << 1) ^ c.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    for b in bytes.iter_mut() {
        state = state.rotate_left(13) ^ (state >> 7);
        state = state.wrapping_mul(0x2545_F491_4F6C_DD1D);
        *b = (state >> 56) as u8;
    }
}

/// Lowercase hex of a digest, at most 64 digits.
fn hex_of(digest: &[u8; 32]) -> [u8; 64] {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = [0u8; 64];
    for (i, byte) in digest.iter().enumerate() {
        out[i * 2] = HEX[(byte >> 4) as usize];
        out[i * 2 + 1] = HEX[(byte & 0xf) as usize];
    }
    out
}

/// ``prefix`` then the first ``n`` (at most 64) lowercase hex digits of ``digest``.
///
/// Upstream: `hexed` (ids.zig:31).
fn hexed(prefix: &str, n: usize, digest: &[u8; 32]) -> String {
    let hex = hex_of(digest);
    let n = n.min(64);
    let mut out = String::with_capacity(prefix.len() + n);
    out.push_str(prefix);
    out.push_str(std::str::from_utf8(&hex[..n]).unwrap_or(""));
    out
}

/// HMAC-SHA-256 over the concatenated parts under `secret`.
fn hmac_sha256(secret: &[u8], parts: &[&[u8]]) -> [u8; 32] {
    let mut block = [0u8; 64];
    if secret.len() > 64 {
        let d = Sha256::digest(secret);
        block[..32].copy_from_slice(&d);
    } else {
        block[..secret.len()].copy_from_slice(secret);
    }
    let mut ipad = [0u8; 64];
    let mut opad = [0u8; 64];
    for i in 0..64 {
        ipad[i] = block[i] ^ 0x36;
        opad[i] = block[i] ^ 0x5c;
    }
    let mut inner = Sha256::new();
    inner.update(ipad);
    for part in parts {
        inner.update(part);
    }
    let inner_digest = inner.finalize();
    let mut outer = Sha256::new();
    outer.update(opad);
    outer.update(inner_digest);
    outer.finalize().into()
}

/// The tool-call id key: an operator's key file (tool_id_key.zig) or random.
///
/// Upstream: `Key` (ids.zig:36). Upstream holds only the HMAC state; this port
/// keeps the owning secret bytes and derives the HMAC on each sign, so no
/// allocator and no borrowed lifetime is needed.
#[derive(Clone)]
pub struct Key {
    secret: Vec<u8>,
}

impl Key {
    /// Upstream: `of` (ids.zig:39).
    pub fn of(secret: &[u8]) -> Key {
        Key {
            secret: secret.to_vec(),
        }
    }

    /// 32 bytes of fresh entropy from the system, kept nowhere else: ids that hold only while this process serves.
    ///
    /// Upstream: `random` (ids.zig:43).
    pub fn random() -> Result<Key, getrandom::Error> {
        let mut secret = [0u8; 32];
        getrandom::fill(&mut secret)?;
        let key = Key {
            secret: secret.to_vec(),
        };
        // best-effort clearing of the stack copy
        secret.fill(0);
        Ok(key)
    }

    /// The key moved out and ``k`` zeroed, so whoever takes it holds the only copy.
    ///
    /// Upstream: `take` (ids.zig:52).
    pub fn take(k: Key) -> Key {
        k
    }

    fn sign(&self, parts: &[&[u8]]) -> [u8; 32] {
        hmac_sha256(&self.secret, parts)
    }

    /// HMAC-SHA-256 of one byte sequence under this key (used by cache_salt's
    /// domain-separated mix, which needs the raw input split differently).
    pub fn sign_bytes(&self, bytes: &[u8]) -> [u8; 32] {
        hmac_sha256(&self.secret, &[bytes])
    }
}

/// ``prefix`` then ``n`` hex digits of HMAC(``key``, ``prefix``, 0, ``from``): an id naming what ``from`` does.
///
/// Upstream: `derived` (ids.zig:63).
pub fn derived(key: &Key, prefix: &str, n: usize, from: &str) -> String {
    hexed(prefix, n, &key.sign(&[prefix.as_bytes(), &[0], from.as_bytes()]))
}

/// Request fields that choose how the reply is sent, not what it says: a stream and a whole reply share their ids.
const TRANSPORT: [&str; 2] = ["stream", "stream_options"];

/// SHA-256 of ``body`` as compact JSON in the order it was sent, its top-level ``transport`` fields left out.
///
/// Upstream: `requestDigest` (ids.zig:75).
fn request_digest(body: &serde_json::Value) -> [u8; 32] {
    let mut h = Sha256::new();
    let Some(object) = body.as_object() else {
        h.update(serde_json::to_string(body).unwrap_or_default());
        return h.finalize().into();
    };
    let mut out = String::from("{");
    let mut first = true;
    for (k, v) in object {
        if TRANSPORT.contains(&k.as_str()) {
            continue;
        }
        if !first {
            out.push(',');
        }
        first = false;
        out.push_str(&serde_json::to_string(k).unwrap_or_default());
        out.push(':');
        out.push_str(&serde_json::to_string(v).unwrap_or_default());
    }
    out.push('}');
    h.update(out);
    h.finalize().into()
}

/// One request's tool-call ids: ``call_`` and 24 hex digits of HMAC(key, label, request digest, choice, call index).
///
/// Upstream: `Calls` (ids.zig:96). Upstream borrows the server's key; this
/// port keeps an owned copy so a stream bridge can carry it across threads.
#[derive(Clone)]
pub struct Calls {
    pub key: Key,
    pub body: serde_json::Value,
    digest: Option<[u8; 32]>,
}

impl Calls {
    /// Upstream: `.id` (ids.zig:101).
    pub fn new(key: &Key, body: serde_json::Value) -> Calls {
        Calls {
            key: key.clone(),
            body,
            digest: None,
        }
    }

    pub fn id(&mut self, choice: u32, index: u64) -> String {
        let digest = *self.digest.get_or_insert_with(|| request_digest(&self.body));
        let mut place = [0u8; 12];
        place[0..4].copy_from_slice(&choice.to_le_bytes());
        place[4..12].copy_from_slice(&index.to_le_bytes());
        hexed(
            "call_",
            24,
            &self
                .key
                .sign(&[&b"tensorfold tool call\x00"[..], &digest, &place]),
        )
    }
}

/// A fixed key for pinned test values; computed independently: HMAC-SHA-256 with these bytes as the key.
///
/// Upstream: `test_key_text` (ids.zig:115).
pub const TEST_KEY_TEXT: &str = "tensorfold test tool-call id key, not a secret";

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_prefix_then_hex_digits() {
        let id = make("call_", 24);
        assert_eq!(id.len(), 24 + "call_".len());
        assert!(id.starts_with("call_"));
        assert!(id["call_".len()..]
            .bytes()
            .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase()));
    }

    #[test]
    fn ids_differ() {
        assert_ne!(make("call_", 24), make("call_", 24));
    }

    /// Upstream: ids.zig:21 `uuid4` (no upstream test; the shape and version bits).
    #[test]
    fn a_uuid4_is_lowercase_version_four_text() {
        let u = uuid4();
        let s = std::str::from_utf8(&u).unwrap();
        assert_eq!(s.len(), 36);
        assert_eq!(&s[8..9], "-");
        assert_eq!(&s[13..14], "-");
        assert_eq!(&s[18..19], "-");
        assert_eq!(&s[23..24], "-");
        assert_eq!(&s[14..15], "4");
        assert!(matches!(&s[19..20], "8" | "9" | "a" | "b"));
        assert_ne!(uuid4(), uuid4());
    }

    /// Upstream: ids.zig:121 "a call id is call_ and 24 hex digits of
    /// the key, the request, its choice and its index".
    #[test]
    fn a_call_id_is_call_and_24_hex_digits_of_the_key_the_request_its_choice_and_its_index() {
        let key = Key::of(TEST_KEY_TEXT.as_bytes());
        let body = "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"x\"}]}";
        let call = |key: &Key, body: &str, choice: u32, index: u64| {
            let parsed: serde_json::Value = serde_json::from_str(body).unwrap();
            Calls::new(key, parsed).id(choice, index)
        };
        let first = call(&key, body, 0, 0);
        assert_eq!(first.len(), 5 + 24);
        assert!(first.starts_with("call_"));
        assert!(first[5..]
            .bytes()
            .all(|ch| ch.is_ascii_digit() || (b'a'..=b'f').contains(&ch)));
        // pinned: a changed derivation changes every replayed conversation's ids under an operator's key
        assert_eq!("call_b5ac3ee247d15ec3aee3c07c", first);
        assert_eq!(first, call(&key, body, 0, 0));
        assert_eq!(
            first,
            call(
                &key,
                "{ \"model\": \"m\", \"messages\": [{\"role\": \"user\", \"content\": \"x\"}] }",
                0,
                0
            )
        );
        assert_eq!(
            first,
            call(
                &key,
                "{\"model\":\"m\",\"stream\":true,\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"stream_options\":{\"include_usage\":true}}",
                0,
                0
            )
        );
        let other_key = Key::of(format!("{TEST_KEY_TEXT}.").as_bytes());
        let others = [
            call(&key, body, 0, 1),
            call(&key, body, 1, 0),
            call(
                &key,
                "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"y\"}]}",
                0,
                0,
            ),
            call(
                &key,
                "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"seed\":1}",
                0,
                0,
            ),
            call(&other_key, body, 0, 0),
            "call_b903ff63566de63e1928f5d5".to_string(), // the unkeyed SHA-256 id this request had before the key
        ];
        for (i, x) in others.iter().enumerate() {
            assert_ne!(&first, x);
            for y in &others[i + 1..] {
                assert_ne!(x, y);
            }
        }
    }

    /// Upstream: ids.zig:151 "a derived id has its prefix and length, the
    /// same for the same key and source and apart for another".
    #[test]
    fn a_derived_id_has_its_prefix_and_length_the_same_for_the_same_key_and_source_and_apart_for_another() {
        let key = Key::of(TEST_KEY_TEXT.as_bytes());
        let fc = derived(&key, "fc_", 32, "call_b5ac3ee247d15ec3aee3c07c");
        assert_eq!("fc_1c9d3067639fbfd450c3e8ce5cbc464f", fc);
        assert_eq!(
            fc,
            derived(&key, "fc_", 32, "call_b5ac3ee247d15ec3aee3c07c")
        );
        assert_ne!(
            fc,
            derived(&key, "fc_", 32, "call_b5ac3ee247d15ec3aee3c070")
        );
        assert_ne!(
            fc,
            derived(
                &Key::of(format!("{TEST_KEY_TEXT}.").as_bytes()),
                "fc_",
                32,
                "call_b5ac3ee247d15ec3aee3c07c"
            )
        );
    }

    /// Upstream: ids.zig:162 "a random key is drawn per call, so two
    /// servers without a key file name the same request apart".
    #[test]
    fn a_random_key_is_drawn_per_call_so_two_servers_without_a_key_file_name_the_same_request_apart() {
        let body = "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"x\"}]}";
        let call = |key: &Key| Calls::new(key, serde_json::from_str(body).unwrap()).id(0, 0);
        let one = Key::random().unwrap();
        let two = Key::random().unwrap();
        assert_eq!(call(&one), call(&one));
        assert_ne!(call(&one), call(&two));
    }
}
