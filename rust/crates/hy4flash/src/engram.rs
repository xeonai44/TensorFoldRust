//! Engram row selection for Tencent's released Hy4-flash vocabulary map.
//!
//! Port of `zig/src/families/hy4_flash/engram.zig` (82 lines). The
//! `engram_hash_core.hashValues` helper it imports is the
//! `hashValues` walk in `zig/src/families/deepseek_v41/engram_hash.zig:146`;
//! that walk is mirrored locally as [`hash_values`] (identical to
//! `tensorfold-deepseekv41::engram_hash::hash_values`) so this crate needs no
//! family dependency.
//!
//! [`EngramConfig`] is the subset of `config.Text` fields `engram.zig` reads:
//! `engram_lookup_table_size`, `engram_pad_id`, `engram_seed`,
//! `engram_max_ngram_size`, `engram_n_head_per_ngram`,
//! `engram_layer_head_vocab_sizes.map` and `engramRows` (`config.zig:20-135`).

use std::collections::BTreeMap;


/// Local pure SHA-256 (FIPS 180-4), kept here so the crate adds no
/// dependency for the lookup table's digest check.
pub(crate) fn sha256(data: &[u8]) -> [u8; 32] {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut msg = Vec::with_capacity((data.len() + 72).div_ceil(64) * 64);
    msg.extend_from_slice(data);
    msg.push(0x80);
    while msg.len() % 64 != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());
    for chunk in msg.chunks_exact(64) {
        let mut w = [0u32; 64];
        for (i, word) in w.iter_mut().take(16).enumerate() {
            *word = u32::from_be_bytes(
                chunk[i * 4..i * 4 + 4]
                    .try_into()
                    .expect("four bytes"),
            );
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ (!e & g);
            let t1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        for (old, add) in h.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
            *old = old.wrapping_add(add);
        }
    }
    let mut out = [0u8; 32];
    for (i, word) in h.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

pub const ORDER: usize = 3;
pub const HEADS: usize = 8;
pub const COLUMNS: usize = (ORDER - 1) * HEADS;
pub const LOOKUP_SHA: &str = "87c7b2e1c2fc227ba7fdec4dd7a867533072eb2b73a85cc54189174ccfaf5f3f";

/// The engram's refusals (upstream's error set, plus `config.Text.engramRows`
/// and `std.math.add`'s `Overflow`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadEngramMap,
    UnknownEngramVocabulary,
    UnsupportedEngramHash,
    UnknownEngramLayer,
    BadEngramGeometry,
    Overflow,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::BadEngramMap => "BadEngramMap",
            Error::UnknownEngramVocabulary => "UnknownEngramVocabulary",
            Error::UnsupportedEngramHash => "UnsupportedEngramHash",
            Error::UnknownEngramLayer => "UnknownEngramLayer",
            Error::BadEngramGeometry => "BadEngramGeometry",
            Error::Overflow => "Overflow",
        })
    }
}

impl std::error::Error for Error {}

/// The `config.Text` fields `engram.zig` reads.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EngramConfig {
    pub lookup_table_size: u32,
    pub pad_id: u32,
    pub seed: u64,
    pub max_ngram_size: u32,
    pub n_head_per_ngram: u32,
    pub layer_head_vocab_sizes: BTreeMap<String, Vec<Vec<u32>>>,
}

impl Default for EngramConfig {
    fn default() -> Self {
        EngramConfig {
            // `Text.engram_lookup_table_size` defaults to 120818 (config.zig:69).
            lookup_table_size: 120_818,
            pad_id: 0,
            seed: 0,
            max_ngram_size: 0,
            n_head_per_ngram: 0,
            layer_head_vocab_sizes: BTreeMap::new(),
        }
    }
}

impl EngramConfig {
    /// The row count the config implies for `layer` (upstream
    /// `config.zig:91  pub fn engramRows`).
    ///
    /// # Errors
    /// [`Error::BadEngramGeometry`] for a missing or malformed layer map, or
    /// [`Error::Overflow`] when the row total does not fit.
    pub fn engram_rows(&self, layer: u32) -> Result<usize, Error> {
        let key = layer.to_string();
        let orders = self
            .layer_head_vocab_sizes
            .get(&key)
            .ok_or(Error::BadEngramGeometry)?;
        if self.max_ngram_size < 2 || orders.len() != (self.max_ngram_size - 1) as usize {
            return Err(Error::BadEngramGeometry);
        }
        let mut rows: usize = 0;
        for heads in orders {
            if heads.len() != self.n_head_per_ngram as usize {
                return Err(Error::BadEngramGeometry);
            }
            for &prime in heads {
                if prime < 2 {
                    return Err(Error::BadEngramGeometry);
                }
                rows = rows.checked_add(prime as usize).ok_or(Error::Overflow)?;
            }
        }
        Ok(rows)
    }
}

/// One hash equation for canonical history and the chain's window/lookback
/// adapter (upstream `engram_hash.zig:146  pub fn hashValues`, imported by
/// `engram.zig` as `engram_hash_core`).
pub fn hash_values(
    tokens: &[u32],
    mult: &[u64],
    primes: &[u32],
    offsets: &[u32],
    head_count: usize,
    out: &mut [u32],
) {
    let mut rolling: u64 = 0;
    for (shift, &token) in tokens.iter().enumerate() {
        rolling ^= u64::from(token).wrapping_mul(mult[shift]);
        if shift == 0 {
            continue;
        }
        for head in 0..head_count {
            let col = (shift - 1) * head_count + head;
            out[col] = (rolling % u64::from(primes[col]) + u64::from(offsets[col])) as u32;
        }
    }
}

/// The released lookup table's digest and pad row (upstream
/// `engram.zig:12  pub const TokenMap`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TokenMap<'a> {
    pub bytes: &'a [u8],
    pub pad: u32,
}

impl<'a> TokenMap<'a> {
    /// Check the table's size, pad id and digest and borrow it.
    ///
    /// Upstream: `engram.zig:16  pub fn open`.
    ///
    /// # Errors
    /// [`Error::BadEngramMap`] for a wrong byte length or pad id, or
    /// [`Error::UnknownEngramVocabulary`] for a table whose SHA-256 differs
    /// from [`LOOKUP_SHA`].
    pub fn open(bytes: &'a [u8], text: &EngramConfig) -> Result<TokenMap<'a>, Error> {
        let expected = (text.lookup_table_size as usize)
            .checked_mul(4)
            .ok_or(Error::BadEngramMap)?;
        if bytes.len() != expected || text.pad_id >= text.lookup_table_size {
            return Err(Error::BadEngramMap);
        }
        let digest = sha256(bytes);
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let mut hex = [0u8; 64];
        for (i, byte) in digest.iter().enumerate() {
            hex[2 * i] = HEX[(byte >> 4) as usize];
            hex[2 * i + 1] = HEX[(byte & 0x0F) as usize];
        }
        if hex.as_slice() != LOOKUP_SHA.as_bytes() {
            return Err(Error::UnknownEngramVocabulary);
        }
        Ok(TokenMap {
            bytes,
            pad: text.pad_id,
        })
    }

    /// The map's entry for `id`, or the pad row past the table (upstream
    /// `engram.zig:31  pub fn normalize`).
    pub fn normalize(&self, id: u32) -> u32 {
        let slots = self.bytes.len() / 4;
        let slot = if (id as usize) < slots {
            id as usize
        } else {
            return self.pad;
        };
        u32::from_le_bytes(
            self.bytes[slot * 4..slot * 4 + 4]
                .try_into()
                .expect("four bytes"),
        )
    }
}

/// One Engram layer's multipliers, primes and row offsets (upstream
/// `engram.zig:38  pub const Layer`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Layer {
    pub multipliers: [u64; ORDER],
    pub primes: [u32; COLUMNS],
    pub offsets: [u32; COLUMNS],
}

impl Layer {
    /// The layer's released multipliers and the config's per-head primes.
    ///
    /// Upstream: `engram.zig:43  pub fn open`.
    ///
    /// # Errors
    /// [`Error::UnsupportedEngramHash`] for a seed, n-gram order or head
    /// count other than the release's; [`Error::UnknownEngramLayer`] for a
    /// layer outside `{2, 12, 22, 32}` or missing from the config's map;
    /// [`Error::BadEngramGeometry`] / [`Error::Overflow`] from
    /// [`EngramConfig::engram_rows`].
    pub fn open(text: &EngramConfig, number: u32) -> Result<Layer, Error> {
        if text.seed != 0
            || text.max_ngram_size != ORDER as u32
            || text.n_head_per_ngram != HEADS as u32
        {
            return Err(Error::UnsupportedEngramHash);
        }
        // The reference PCG64 draws use the checked vocabulary's maximum ID
        // plus one, which is 92620 (engram.zig:46).
        let multipliers: [u64; ORDER] = match number {
            2 => [81853575799317, 39690085502883, 24229915018165],
            12 => [19457948045719, 44729556510419, 84779352922315],
            22 => [72974230057307, 21530602121221, 55998057243097],
            32 => [29128509562787, 16745155128523, 22474588302733],
            _ => return Err(Error::UnknownEngramLayer),
        };
        let _ = text.engram_rows(number)?;
        let key = number.to_string();
        let groups = text
            .layer_head_vocab_sizes
            .get(&key)
            .ok_or(Error::UnknownEngramLayer)?;
        let mut result = Layer {
            multipliers,
            primes: [0; COLUMNS],
            offsets: [0; COLUMNS],
        };
        let mut row: u32 = 0;
        for (n, group) in groups.iter().enumerate() {
            for (head, &prime) in group.iter().enumerate() {
                let col = n * HEADS + head;
                if col >= COLUMNS {
                    return Err(Error::BadEngramGeometry);
                }
                result.primes[col] = prime;
                result.offsets[col] = row;
                row = row.checked_add(prime).ok_or(Error::Overflow)?;
            }
        }
        Ok(result)
    }

    /// Normalize the token window and hash it (upstream `engram.zig:66
    /// pub fn hash`).
    pub fn hash(&self, map: &TokenMap<'_>, tokens: [u32; ORDER]) -> [u32; COLUMNS] {
        let mut normalized = [0u32; ORDER];
        for (token, value) in tokens.into_iter().zip(normalized.iter_mut()) {
            *value = map.normalize(token);
        }
        self.hash_normalized(normalized)
    }

    /// The hash of an already normalized token window (upstream
    /// `engram.zig:71  pub fn hashNormalized`).
    pub fn hash_normalized(&self, normalized: [u32; ORDER]) -> [u32; COLUMNS] {
        let mut rows = [0u32; COLUMNS];
        hash_values(
            &normalized,
            &self.multipliers,
            &self.primes,
            &self.offsets,
            HEADS,
            &mut rows,
        );
        rows
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture_text() -> EngramConfig {
        let value: serde_json::Value =
            serde_json::from_str(include_str!("../fixtures/config_fixture.json")).unwrap();
        let text = &value["text_config"];
        let mut layer_head_vocab_sizes = BTreeMap::new();
        for (key, groups) in text["engram_layer_head_vocab_sizes"].as_object().unwrap() {
            let groups = groups
                .as_array()
                .unwrap()
                .iter()
                .map(|group| {
                    group
                        .as_array()
                        .unwrap()
                        .iter()
                        .map(|prime| prime.as_u64().unwrap() as u32)
                        .collect()
                })
                .collect();
            layer_head_vocab_sizes.insert(key.clone(), groups);
        }
        EngramConfig {
            // Absent in the fixture: `Text.engram_lookup_table_size`'s
            // 120818 default (config.zig:69).
            lookup_table_size: text
                .get("engram_lookup_table_size")
                .and_then(|v| v.as_u64())
                .map(|v| v as u32)
                .unwrap_or(120_818),
            pad_id: text["engram_pad_id"].as_u64().unwrap() as u32,
            seed: text["engram_seed"].as_u64().unwrap(),
            max_ngram_size: text["engram_max_ngram_size"].as_u64().unwrap() as u32,
            n_head_per_ngram: text["engram_n_head_per_ngram"].as_u64().unwrap() as u32,
            layer_head_vocab_sizes,
        }
    }

    /// Upstream: `engram.zig:75` "the native Engram hash returns the
    /// upstream rows for a released token window".
    #[test]
    fn the_native_engram_hash_returns_the_upstream_rows_for_a_released_token_window() {
        let text = fixture_text();
        let layer = Layer::open(&text, 2).unwrap();
        let rows = layer.hash_normalized([1, 0, 91804]);
        let expected = [
            9395452, 11699939, 23502176, 32861672, 43851032, 53212976, 68274127, 73702352,
            91770608, 93761842, 110295210, 116456011, 133373173, 137621161, 154112274, 155288835,
        ];
        assert_eq!(rows, expected);
    }

    /// Port-added: every released layer opens with the config's primes and
    /// cumulative offsets, and all four layers agree with the fixture's
    /// `engram_layer_head_vocab_sizes` (engram.zig:43 `Layer.open`).
    #[test]
    fn every_released_layer_opens_with_cumulative_offsets() {
        let text = fixture_text();
        for (layer, multipliers) in [
            (2u32, [81853575799317u64, 39690085502883, 24229915018165]),
            (12, [19457948045719, 44729556510419, 84779352922315]),
            (22, [72974230057307, 21530602121221, 55998057243097]),
            (32, [29128509562787, 16745155128523, 22474588302733]),
        ] {
            let opened = Layer::open(&text, layer).unwrap();
            assert_eq!(opened.multipliers, multipliers);
            let mut row = 0u32;
            for col in 0..COLUMNS {
                assert_eq!(opened.offsets[col], row);
                row += opened.primes[col];
            }
            assert_eq!(
                row as usize,
                text.engram_rows(layer).unwrap(),
                "layer {layer} rows"
            );
            assert!(!text.layer_head_vocab_sizes.is_empty());
        }
        assert_eq!(text.engram_rows(2).unwrap(), 164_994_380);
        assert_eq!(text.engram_rows(12).unwrap(), 164_999_008);
        assert_eq!(text.engram_rows(22).unwrap(), 165_004_086);
        assert_eq!(text.engram_rows(32).unwrap(), 165_008_942);
    }

    /// Port-added: `Layer.open`'s hash/geometry/layer gates
    /// (engram.zig:44-56).
    #[test]
    fn layer_open_refuses_unsupported_hashes_and_unknown_layers() {
        let text = fixture_text();
        assert_eq!(
            Layer::open(
                &EngramConfig {
                    seed: 1,
                    ..text.clone()
                },
                2
            ),
            Err(Error::UnsupportedEngramHash)
        );
        assert_eq!(
            Layer::open(
                &EngramConfig {
                    max_ngram_size: 4,
                    ..text.clone()
                },
                2
            ),
            Err(Error::UnsupportedEngramHash)
        );
        assert_eq!(
            Layer::open(
                &EngramConfig {
                    n_head_per_ngram: 4,
                    ..text.clone()
                },
                2
            ),
            Err(Error::UnsupportedEngramHash)
        );
        assert_eq!(Layer::open(&text, 3), Err(Error::UnknownEngramLayer));
        let mut missing = text.clone();
        missing.layer_head_vocab_sizes.remove("2");
        // `engramRows` runs before the map lookup and refuses a missing layer
        // as geometry (engram.zig:57; config.zig:94).
        assert_eq!(Layer::open(&missing, 2), Err(Error::BadEngramGeometry));
    }

    /// Port-added: `TokenMap.open`'s size, pad and digest checks and
    /// `normalize`'s pad fallback (engram.zig:16-34). The released lookup
    /// table itself is not in the repository, so the digest check is
    /// exercised on a zero table of the right size.
    #[test]
    fn token_map_open_validates_size_pad_and_digest_and_normalize_falls_back_to_pad() {
        let text = fixture_text();
        assert_eq!(TokenMap::open(&[], &text).err(), Some(Error::BadEngramMap));
        let mut bad_pad = text.clone();
        bad_pad.pad_id = bad_pad.lookup_table_size;
        let table = vec![0u8; text.lookup_table_size as usize * 4];
        assert_eq!(
            TokenMap::open(&table, &bad_pad).err(),
            Some(Error::BadEngramMap)
        );
        assert_eq!(
            TokenMap::open(&table[..table.len() - 4], &text).err(),
            Some(Error::BadEngramMap)
        );
        assert_eq!(
            TokenMap::open(&table, &text).err(),
            Some(Error::UnknownEngramVocabulary)
        );

        let bytes = [1u8, 0, 0, 0, 2, 0, 0, 0];
        let map = TokenMap {
            bytes: &bytes,
            pad: 9,
        };
        assert_eq!(map.normalize(0), 1);
        assert_eq!(map.normalize(1), 2);
        assert_eq!(map.normalize(2), 9);
        assert_eq!(map.normalize(u32::MAX), 9);
        let normalized = Layer {
            multipliers: [3, 5, 7],
            primes: [17; COLUMNS],
            offsets: [0; COLUMNS],
        }
        .hash(&map, [1, 0, 2]);
        assert_eq!(
            normalized,
            Layer {
                multipliers: [3, 5, 7],
                primes: [17; COLUMNS],
                offsets: [0; COLUMNS],
            }
            .hash_normalized([2, 1, 9])
        );
    }
    /// Port-added: the local SHA-256 matches the standard FIPS vectors.
    #[test]
    fn local_sha256_matches_fips_vectors() {
        let hex = |d: [u8; 32]| -> String {
            d.iter().map(|b| format!("{b:02x}")).collect()
        };
        assert_eq!(
            hex(sha256(b"")),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            hex(sha256(b"abc")),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            hex(sha256(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq")),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
    }

}
