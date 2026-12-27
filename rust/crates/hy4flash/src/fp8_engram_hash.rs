//! Hy4-flash's Engram hash as transformers' hash_ngrams computes it, the release's multipliers written out.
//!
//! Port of `zig/src/families/hy4_flash/fp8/engram_hash.zig` (126 lines). The
//! release table, `check`, `checkMap`, `fold`, `window`, `ids` and `rows` are
//! fully host-side. Upstream's test block was empty; port-added tests pin the
//! table and hash behavior.
#![allow(non_upper_case_globals)]

use crate::fp8_config::{Config, Why, engram_heads, engram_layers, engram_orders};

pub const orders: usize = engram_orders; // 2-grams and 3-grams
pub const span: usize = orders + 1; // tokens an n-gram window holds: the current one and the two before it
pub const heads: usize = engram_heads;
pub const map_size: usize = 120818;
pub const compressed: i32 = 92620; // max(lookup_table) + 1: the bound the multipliers were drawn under
pub const seed: u64 = 0;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Layer {
    pub id: u32, // one-based, as config.json names it
    pub mult: [u64; span],
    pub sizes: [u32; heads],
    pub offsets: [u32; heads],
    pub rows: u32,
}

const fn layer(id: u32, mult: [u64; span], sizes: [u32; heads]) -> Layer {
    let mut offsets = [0u32; heads];
    let mut rows = 0u32;
    let mut h = 0usize;
    while h < heads {
        offsets[h] = rows;
        rows += sizes[h];
        h += 1;
    }
    Layer {
        id,
        mult,
        sizes,
        offsets,
        rows,
    }
}

/// Upstream: `engram_hash.zig:27  pub const layers`.
pub const LAYERS: [Layer; engram_layers] = [
    layer(
        2,
        [81853575799317, 39690085502883, 24229915018165],
        [
            10312007, 10312021, 10312039, 10312069, 10312091, 10312121, 10312123, 10312147, 10312177,
            10312187, 10312207, 10312213, 10312229, 10312241, 10312249, 10312259,
        ],
    ),
    layer(
        12,
        [19457948045719, 44729556510419, 84779352922315],
        [
            10312277, 10312283, 10312301, 10312343, 10312373, 10312397, 10312409, 10312453, 10312457,
            10312483, 10312507, 10312513, 10312531, 10312543, 10312567, 10312571,
        ],
    ),
    layer(
        22,
        [72974230057307, 21530602121221, 55998057243097],
        [
            10312613, 10312619, 10312633, 10312657, 10312681, 10312699, 10312723, 10312747, 10312759,
            10312789, 10312811, 10312823, 10312867, 10312873, 10312889, 10312903,
        ],
    ),
    layer(
        32,
        [29128509562787, 16745155128523, 22474588302733],
        [
            10312909, 10312919, 10312927, 10312957, 10312979, 10313011, 10313021, 10313057, 10313063,
            10313117, 10313123, 10313129, 10313161, 10313179, 10313189, 10313201,
        ],
    ),
];

/// Refuses a config whose Engram block isn't the release's: layer ids, every head's prime, the seed and map size.
///
/// Upstream: `engram_hash.zig:53  pub fn check`.
///
/// # Errors
/// `UnsupportedEngram` with `why` naming the first mismatch.
pub fn check(c: &Config, why: &mut Why) -> Result<(), crate::fp8_config::Error> {
    use crate::fp8_config::Error;
    if c.engram_seed != seed || c.engram_map != map_size {
        why.set(format!(
            "Engram seed {} over a {}-entry map: this family hashes the release's (seed 0, 120,818 entries)",
            c.engram_seed, c.engram_map
        ));
        return Err(Error::UnsupportedEngram);
    }
    for (s, l) in LAYERS.iter().enumerate() {
        if c.engram_ids[s] != l.id {
            why.set(format!(
                "Engram layer {} where the release has {}",
                c.engram_ids[s], l.id
            ));
            return Err(Error::UnsupportedEngram);
        }
        for (h, &p) in l.sizes.iter().enumerate() {
            if c.engram_sizes[s][h] != u64::from(p) {
                why.set(format!(
                    "Engram layer {} head {h}: {} rows where the release has {p}",
                    l.id, c.engram_sizes[s][h]
                ));
                return Err(Error::UnsupportedEngram);
            }
        }
    }
    Ok(())
}

/// The lookup_table (int32 [120,818]) the multipliers were drawn for: every id below 92,620, the largest at it.
///
/// Upstream: `engram_hash.zig:74  pub fn checkMap`.
///
/// # Errors
/// `UnsupportedEngram` when the byte length, any value's range, or the maximum
/// does not match the release's multipliers.
pub fn check_map(bytes: &[u8], why: &mut Why) -> Result<(), crate::fp8_config::Error> {
    use crate::fp8_config::Error;
    if bytes.len() != map_size * 4 {
        why.set(format!(
            "Engram lookup_table holds {} bytes, not {}",
            bytes.len(),
            map_size * 4
        ));
        return Err(Error::UnsupportedEngram);
    }
    let mut most: i32 = -1;
    for i in 0..map_size {
        let v = i32::from_le_bytes([bytes[i * 4], bytes[i * 4 + 1], bytes[i * 4 + 2], bytes[i * 4 + 3]]);
        if !(0..compressed).contains(&v) {
            why.set(format!(
                "Engram lookup_table maps token {i} to {v}, outside 0..{}",
                compressed - 1
            ));
            return Err(Error::UnsupportedEngram);
        }
        most = most.max(v);
    }
    if most + 1 != compressed {
        why.set(format!(
            "Engram lookup_table's largest id is {most}: its multipliers would differ from the release's"
        ));
        return Err(Error::UnsupportedEngram);
    }
    Ok(())
}

/// A token's normalized id: through the map, ids past it read as the pad token's.
///
/// Upstream: `engram_hash.zig:96  pub fn fold`.
#[must_use]
pub fn fold(map: &[u8], token: u32, pad: u32) -> u64 {
    let t = if (token as usize) < map_size {
        token as usize
    } else {
        pad as usize
    };
    let v = i32::from_le_bytes([map[t * 4], map[t * 4 + 1], map[t * 4 + 2], map[t * 4 + 3]]);
    v as u64
}

/// Row `i`'s n-gram window, current token first; a slot before its document's start (positions restart) is pad.
///
/// Upstream: `engram_hash.zig:102  pub fn window`.
///
/// # Panics
/// When `i >= tokens.len()` or `i >= positions.len()`.
#[must_use]
pub fn window(tokens: &[u32], positions: &[u32], i: usize, pad: u32) -> [u32; span] {
    let mut w = [0u32; span];
    for (o, slot) in w.iter_mut().enumerate() {
        *slot = if positions[i] >= o as u32 && i >= o {
            tokens[i - o]
        } else {
            pad
        };
    }
    w
}

/// The 16 heads' hash ids (each below its head's prime) of one window's normalized ids, current first.
///
/// Upstream: `engram_hash.zig:110  pub fn ids`.
#[must_use]
pub fn ids(l: &Layer, folded: [u64; span]) -> [u32; heads] {
    let mut mixed = [0u64; span];
    for o in 0..span {
        mixed[o] = folded[o].wrapping_mul(l.mult[o]);
    }
    let mut out = [0u32; heads];
    for r in 0..orders {
        let mut m = mixed[0];
        for &x in &mixed[1..r + 2] {
            m ^= x;
        }
        for h in 0..crate::fp8_config::engram_heads_per_order {
            let at = r * crate::fp8_config::engram_heads_per_order + h;
            out[at] = (m % u64::from(l.sizes[at])) as u32;
        }
    }
    out
}

/// Row `i`'s 16 rows in layer `l`'s table (head offsets added).
///
/// Upstream: `engram_hash.zig:122  pub fn rows`.
#[must_use]
pub fn rows(l: &Layer, map: &[u8], tokens: &[u32], positions: &[u32], i: usize, pad: u32) -> [u32; heads] {
    let w = window(tokens, positions, i, pad);
    let mut folded = [0u64; span];
    for (o, &t) in w.iter().enumerate() {
        folded[o] = fold(map, t, pad);
    }
    let mut out = ids(l, folded);
    for (r, o) in out.iter_mut().zip(l.offsets.iter()) {
        *r += *o;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fp8_config::{Why, parse};

    fn release() -> Config {
        let mut why = Why::default();
        parse(
            std::str::from_utf8(include_bytes!("../fixtures/fp8_config.json")).expect("utf8"),
            &mut why,
        )
        .expect("release parses")
    }

    /// Port-added (upstream `engram_hash.zig` had only an empty `test {}`):
    /// the release config passes `check`, and a changed seed/layer/size is refused.
    #[test]
    fn port_added_release_table_check() {
        let mut why = Why::default();
        let mut c = release();
        check(&c, &mut why).expect("release table matches");
        for l in &LAYERS {
            assert_eq!(l.rows, l.sizes.iter().sum::<u32>());
            let mut sum = 0u32;
            for (h, &s) in l.sizes.iter().enumerate() {
                assert_eq!(l.offsets[h], sum);
                sum += s;
            }
        }
        assert_eq!(LAYERS.map(|l| l.id), [2, 12, 22, 32]);
        c.engram_seed = 1;
        assert_eq!(check(&c, &mut why), Err(crate::fp8_config::Error::UnsupportedEngram));
        let mut c = release();
        c.engram_ids[1] = 13;
        assert!(check(&c, &mut why).is_err());
        let mut c = release();
        c.engram_sizes[0][0] += 1;
        assert!(check(&c, &mut why).is_err());
    }

    /// Port-added: `checkMap` length/range/maximum refusals and the
    /// `fold`/`window`/`ids`/`rows` row arithmetic.
    #[test]
    fn port_added_map_check_and_row_hash() {
        let mut why = Why::default();
        assert!(check_map(&[0u8; 8], &mut why).is_err());
        // invalid value at token 0
        let mut bad = vec![0u8; map_size * 4];
        bad[0..4].copy_from_slice(&(-1i32).to_le_bytes());
        assert!(check_map(&bad, &mut why).is_err());
        // all zero: maximum is 0, not compressed - 1
        assert!(check_map(&bad[4..].iter().copied().chain([0u8; 4]).collect::<Vec<_>>(), &mut why).is_err());
        // every id 0 except the last set to compressed - 1
        let mut good = vec![0u8; map_size * 4];
        let last = (map_size - 1) * 4;
        good[last..last + 4].copy_from_slice(&(compressed - 1).to_le_bytes());
        check_map(&good, &mut why).expect("valid map");

        // fold: past map_size folds through pad, and reads little-endian i32.
        let mut map = vec![0u8; map_size * 4];
        map[0..4].copy_from_slice(&7i32.to_le_bytes());
        map[4..8].copy_from_slice(&42i32.to_le_bytes());
        map[8..12].copy_from_slice(&3i32.to_le_bytes());
        assert_eq!(fold(&map, 0, 1), 7);
        assert_eq!(fold(&map, 1, 0), 42);
        assert_eq!(fold(&map, map_size as u32 + 5, 1), 42);

        let tokens = [0u32, 1, 2];
        let positions = [0u32, 1, 0]; // third token restarts a document
        assert_eq!(window(&tokens, &positions, 0, 1), [0, 1, 1]);
        assert_eq!(window(&tokens, &positions, 1, 1), [1, 0, 1]);
        assert_eq!(window(&tokens, &positions, 2, 1), [2, 1, 1]);

        let l = &LAYERS[0];
        let folded = [7u64, 42, 3];
        let hashed = ids(l, folded);
        for (h, &id) in hashed.iter().enumerate() {
            assert!(id < l.sizes[h]);
        }
        // 2-gram heads (0..8) share mixed[0] ^ mixed[1]; 3-gram (8..16) add mixed[2].
        let m2 = folded[0].wrapping_mul(l.mult[0]) ^ folded[1].wrapping_mul(l.mult[1]);
        let m3 = m2 ^ folded[2].wrapping_mul(l.mult[2]);
        for h in 0..8 {
            assert_eq!(hashed[h], (m2 % u64::from(l.sizes[h])) as u32);
            assert_eq!(hashed[h + 8], (m3 % u64::from(l.sizes[h + 8])) as u32);
        }
        let full = rows(l, &map, &tokens, &positions, 1, 1);
        for (h, &r) in full.iter().enumerate() {
            assert!(r >= l.offsets[h] && r < l.offsets[h] + l.sizes[h]);
        }
    }
}
