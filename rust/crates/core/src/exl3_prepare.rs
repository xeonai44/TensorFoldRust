//! The run-time weight forms built at load from named host tensors: linear
//! strips, routed + shared experts' tables.
//!
//! Port of `zig/src/core/exl3_prepare.zig` (168 lines). The 16-byte aligned
//! allocations become plain `Vec<u8>`: Rust's `Vec` gives no alignment
//! guarantee, so a consumer that needs one copies into an aligned staging
//! buffer.

/// Why a trellis or table refused.
///
/// Upstream's error set (`exl3_prepare.zig:6` and its functions).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadTrellis,
    BadStrips,
    NoExperts,
    ExpertShapesDiffer,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::BadTrellis => "bad trellis",
            Error::BadStrips => "bad strips",
            Error::NoExperts => "no experts",
            Error::ExpertShapesDiffer => "expert shapes differ",
        })
    }
}

impl std::error::Error for Error {}

/// Trellis int16 `[kt, nt, words]` -> int32 `[nt/8, kt, 8, words/2]`: each
/// 128-column block's tiles in K order.
///
/// Upstream: `exl3_prepare.zig:6  pub fn strips`.
pub fn strips(src: &[u8], kt: usize, nt: usize, words: usize) -> Result<Vec<u8>, Error> {
    if kt == 0 || nt == 0 || nt % 8 != 0 || words == 0 || words % 2 != 0 {
        return Err(Error::BadTrellis);
    }
    let tiles = kt.checked_mul(nt).ok_or(Error::BadTrellis)?;
    let count = tiles.checked_mul(words).ok_or(Error::BadTrellis)?;
    let bytes = count.checked_mul(2).ok_or(Error::BadTrellis)?;
    if src.len() != bytes {
        return Err(Error::BadTrellis);
    }
    // 8 tiles of one K row inside one 128-column block.
    let run = 8 * words * 2;
    let mut out = vec![0u8; src.len()];
    let blocks = nt / 8;
    for i in 0..blocks * kt {
        let nb = i / kt;
        let k = i % kt;
        out[i * run..][..run].copy_from_slice(&src[(k * nt + nb * 8) * words * 2..][..run]);
    }
    Ok(out)
}

/// Strips words -> dense3's lanes layout (dense3.cu `to_lanes_kernel`): per
/// strip, lane L's bits of each G-step group.
///
/// Upstream: `exl3_prepare.zig:24  pub fn lanes`.
pub fn lanes(strip_words: &[u8], kt: usize, k2: usize) -> Result<Vec<u8>, Error> {
    let g: usize = if k2 == 16 { 1 } else { 2 };
    // Bytes of a lane's run of one tile (4 K2 bits).
    let nb = k2 / 2;
    if kt == 0 || !(4..=16).contains(&k2) || k2 % 2 != 0 || kt % g != 0 || strip_words.is_empty() {
        return Err(Error::BadStrips);
    }
    let product = kt.checked_mul(k2).ok_or(Error::BadStrips)?;
    let strip = 128usize.checked_mul(product).ok_or(Error::BadStrips)?;
    if strip_words.len() % strip != 0 {
        return Err(Error::BadStrips);
    }
    let mut out = vec![0u8; strip_words.len()];
    // Bytes a tile (4 K2 words).
    let tile = 16 * k2;
    for s in 0..strip_words.len() / strip {
        let src = &strip_words[s * strip..][..strip];
        let dst = &mut out[s * strip..][..strip];
        for gi in 0..kt / g {
            // The group's first byte (source and destination).
            let g0 = gi * g * 8 * tile;
            for l in 0..32 {
                for tt in 0..8 * g {
                    for j in 0..nb {
                        // Stream byte in the source.
                        let sb = g0 + tt * tile + l * nb + j;
                        // Stream byte in the lane's run.
                        let lb = tt * nb + j;
                        // The lane's word.
                        let w = lb / 4;
                        // Stream byte in the destination.
                        let db = g0 + 4 * (((w / 4) * 32 + l) * 4 + w % 4) + (lb % 4);
                        dst[4 * (db / 4) + 3 - db % 4] = src[4 * (sb / 4) + 3 - sb % 4];
                    }
                }
            }
        }
    }
    Ok(out)
}

/// One expert of a projection: its trellis's device address and K2, its
/// scales as stored (fp16).
///
/// Upstream: `exl3_prepare.zig:51  pub const Expert`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Expert<'a> {
    pub trellis: u64,
    pub k2: i32,
    pub suh: &'a [u8],
    pub svh: &'a [u8],
}

/// A projection's tables: int64 addresses, int32 K2s, `suh [E, K]` and
/// `svh [E, N]` fp16.
///
/// Upstream: `exl3_prepare.zig:54  pub const Tables`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Tables {
    pub ptrs: Vec<i64>,
    pub k2s: Vec<i32>,
    pub suh: Vec<u8>,
    pub svh: Vec<u8>,
    pub k2_lo: i32,
    pub k2_hi: i32,
}

/// The tables of `experts` in order, the shared expert last; every `suh` /
/// `svh` must have the projection's K and N.
///
/// Upstream: `exl3_prepare.zig:72  pub fn tables`.
pub fn tables(experts: &[Expert<'_>]) -> Result<Tables, Error> {
    if experts.is_empty() {
        return Err(Error::NoExperts);
    }
    let kb = experts[0].suh.len();
    let nb = experts[0].svh.len();
    let count = experts.len();
    let suh_len = count.checked_mul(kb).ok_or(Error::BadTrellis)?;
    let svh_len = count.checked_mul(nb).ok_or(Error::BadTrellis)?;
    let mut t = Tables {
        ptrs: Vec::with_capacity(count),
        k2s: Vec::with_capacity(count),
        suh: vec![0u8; suh_len],
        svh: vec![0u8; svh_len],
        k2_lo: i32::MAX,
        k2_hi: 0,
    };
    for (i, e) in experts.iter().enumerate() {
        if e.suh.len() != kb || e.svh.len() != nb {
            return Err(Error::ExpertShapesDiffer);
        }
        t.ptrs.push(e.trellis as i64);
        t.k2s.push(e.k2);
        t.suh[i * kb..][..kb].copy_from_slice(e.suh);
        t.svh[i * nb..][..nb].copy_from_slice(e.svh);
        t.k2_lo = t.k2_lo.min(e.k2);
        t.k2_hi = t.k2_hi.max(e.k2);
    }
    Ok(t)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `exl3_prepare.zig:99  test "strips: each 128-column block's
    /// tiles in K order"`.
    #[test]
    fn strips_put_each_blocks_tiles_in_k_order() {
        let kt = 3;
        let nt = 16;
        let words = 2; // one int32 a tile, to keep the check readable
        let mut src = vec![0u8; kt * nt * words * 2];
        // Tile (k, n) holds the byte 16 k + n.
        for k in 0..kt {
            for n in 0..nt {
                src[(k * nt + n) * words * 2..][..words * 2].fill((16 * k + n) as u8);
            }
        }
        let out = strips(&src, kt, nt, words).expect("strips");
        // out[nb][k][j] = tile (k, 8 nb + j).
        for nb in 0..2 {
            for k in 0..kt {
                for j in 0..8 {
                    assert_eq!(
                        out[((nb * kt + k) * 8 + j) * words * 2],
                        (16 * k + 8 * nb + j) as u8
                    );
                }
            }
        }
        assert_eq!(strips(&src[..8], kt, nt, words), Err(Error::BadTrellis));
    }

    /// Upstream: `exl3_prepare.zig:116  test "lanes: the numpy reference's
    /// layout (to_lanes) at every dense3 width"`. The fixture
    /// `fixtures/lanes-ref.bin` is copied byte-identically from upstream.
    #[test]
    fn lanes_match_the_numpy_reference_at_every_width() {
        // For K2 4, 6, 8, 10, 12, 16: u32 K2, u32 NB, u32 KT, strips words,
        // lanes words.
        let fixture: &[u8] = include_bytes!("../fixtures/lanes-ref.bin");
        let mut rest = fixture;
        let mut cases = 0;
        while !rest.is_empty() {
            cases += 1;
            let word =
                |at: usize| u32::from_le_bytes(rest[at..at + 4].try_into().expect("four bytes"));
            let k2 = word(0) as usize;
            let nb = word(4) as usize;
            let kt = word(8) as usize;
            let bytes = 4 * nb * kt * 32 * k2;
            let src = &rest[12..][..bytes];
            let want = &rest[12 + bytes..][..bytes];
            let got = lanes(src, kt, k2).expect("lanes");
            assert_eq!(want, got.as_slice(), "k2 {k2}");
            rest = &rest[12 + 2 * bytes..];
        }
        assert_eq!(cases, 6);
    }

    /// Upstream: `exl3_prepare.zig:136  test "expert tables: addresses, K2s
    /// and stacked scales in order, the width range"`.
    #[test]
    fn expert_tables_stack_in_order() {
        let s1 = [1u8, 2, 3, 4];
        let s2 = [5u8, 6, 7, 8];
        let v1 = [9u8, 9];
        let v2 = [7u8, 7];
        let t = tables(&[
            Expert {
                trellis: 0x7f00_0000_1000,
                k2: 4,
                suh: &s1,
                svh: &v1,
            },
            Expert {
                trellis: 0x7f00_0002_0000,
                k2: 10,
                suh: &s2,
                svh: &v2,
            },
        ])
        .expect("tables");
        assert_eq!(t.ptrs, [0x7f00_0000_1000, 0x7f00_0002_0000]);
        assert_eq!(t.k2s, [4, 10]);
        assert_eq!(t.suh, [1, 2, 3, 4, 5, 6, 7, 8]);
        assert_eq!(t.svh, [9, 9, 7, 7]);
        assert!(t.k2_lo == 4 && t.k2_hi == 10);
        assert_eq!(
            tables(&[
                Expert {
                    trellis: 1,
                    k2: 4,
                    suh: &s1,
                    svh: &v1,
                },
                Expert {
                    trellis: 2,
                    k2: 4,
                    suh: &s2[..2],
                    svh: &v2,
                },
            ])
            .map(|t| t.k2s),
            Err(Error::ExpertShapesDiffer)
        );
    }

    /// Upstream: `exl3_prepare.zig:153  test "common EXL3 forms reject zero
    /// and overflowing geometry before division"`.
    #[test]
    fn zero_and_overflowing_geometry_refuse() {
        assert_eq!(lanes(&[], 0, 4), Err(Error::BadStrips));
        assert_eq!(strips(&[], usize::MAX, 8, 32), Err(Error::BadTrellis));
    }

    // Upstream's allocation-failure walk (exl3_prepare.zig:159) has no
    // Rust counterpart: a failed allocation aborts.
}
