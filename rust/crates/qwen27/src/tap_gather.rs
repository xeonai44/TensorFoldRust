//! Completed shared-memory tap planes gathered on the host without an extra
//! GPU submission.
//!
//! Port of `zig/src/families/qwen27/tap_gather.zig` (67 lines).

/// Why a gather refused (tap_gather.zig's own set; a size overflow reads as a
/// short buffer).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadTapGather,
    ShortTapGather,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::BadTapGather => "BadTapGather",
            Error::ShortTapGather => "ShortTapGather",
        })
    }
}

impl std::error::Error for Error {}

/// `count` planes (the drafter's tap count, at most eight) of each kept row,
/// packed row by row as the ring stores them (tap_gather.zig:4).
///
/// # Errors
/// [`Error::BadTapGather`] for no plane, more than eight, a written count past
/// the capacity, a kept path longer than written, or a stale row;
/// [`Error::ShortTapGather`] for short planes or output.
pub fn gather(
    planes: &[u8],
    capacity: usize,
    written: usize,
    width: usize,
    count: usize,
    rows: &[u32],
    out: &mut [u8],
) -> Result<(), Error> {
    if count == 0 || count > 8 {
        return Err(Error::BadTapGather);
    }
    let bytes = width.saturating_mul(2);
    let stride = bytes.saturating_mul(count);
    let source_size = capacity.saturating_mul(stride);
    let output_size = rows.len().saturating_mul(stride);
    if planes.len() < source_size || out.len() < output_size {
        return Err(Error::ShortTapGather);
    }
    if written > capacity || rows.len() > written {
        return Err(Error::BadTapGather);
    }
    for row in rows {
        if *row as usize >= written {
            return Err(Error::BadTapGather);
        }
    }
    for (i, row) in rows.iter().enumerate() {
        let row = *row as usize;
        for plane in 0..count {
            let src = (plane * capacity + row) * bytes;
            out[i * stride + plane * bytes..][..bytes].copy_from_slice(&planes[src..][..bytes]);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn u16s(v: &[u16]) -> Vec<u8> {
        v.iter().flat_map(|x| x.to_ne_bytes()).collect()
    }

    fn from_u16s(v: &[u8]) -> Vec<u16> {
        v.chunks_exact(2)
            .map(|c| u16::from_ne_bytes(c.try_into().unwrap()))
            .collect()
    }

    /// Upstream's first walk: a 32-row noncontiguous kept path keeps every
    /// plane, the sentinel tail is untouched, and a stale row or short output
    /// refuses (tap_gather.zig:18).
    #[test]
    fn the_tap_gather_preserves_every_plane_of_a_noncontiguous_path() {
        let mut planes = vec![0u16; 64 * 5 * 3];
        for p in 0..5 {
            for r in 0..64 {
                for c in 0..3 {
                    planes[(p * 64 + r) * 3 + c] =
                        ((p as u16 + 1) << 12) | ((r as u16) << 4) | c as u16;
                }
            }
        }
        let rows: Vec<u32> = (0..32).map(|i| 63 - i * 2).collect();
        let out = vec![0xababu16; 32 * 5 * 3 + 2];
        let planes_bytes = u16s(&planes);
        let mut out_bytes = u16s(&out);
        let len = 32 * 5 * 3 * 2;
        gather(&planes_bytes, 64, 64, 3, 5, &rows, &mut out_bytes[..len]).unwrap();
        let got = from_u16s(&out_bytes);
        for (i, r) in rows.iter().enumerate() {
            for p in 0..5 {
                for c in 0..3 {
                    assert_eq!(
                        got[(i * 5 + p) * 3 + c],
                        ((p as u16 + 1) << 12) | ((*r as u16) << 4) | c as u16
                    );
                }
            }
        }
        assert_eq!(&got[32 * 5 * 3..], &[0xabab, 0xabab]);
        assert_eq!(
            gather(&planes_bytes, 64, 64, 3, 5, &[64], &mut out_bytes),
            Err(Error::BadTapGather)
        );
        assert_eq!(
            gather(&planes_bytes, 64, 64, 3, 5, &rows, &mut out_bytes[..2]),
            Err(Error::ShortTapGather)
        );
    }

    /// Upstream's second walk: stale rows inside the capacity and oversized
    /// kept paths refuse, and the output is untouched (tap_gather.zig:42).
    #[test]
    fn stale_rows_and_oversized_paths_refuse_untouched() {
        let planes = vec![7u16; 64 * 5];
        let out = vec![0xababu16; 64 * 5];
        let bytes = u16s(&planes);
        let mut dst = u16s(&out);
        assert_eq!(
            gather(&bytes, 64, 2, 1, 5, &[2], &mut dst),
            Err(Error::BadTapGather)
        );
        assert_eq!(
            gather(&bytes, 64, 2, 1, 5, &[0, 1, 0], &mut dst),
            Err(Error::BadTapGather)
        );
        assert_eq!(dst, u16s(&out));
    }

    /// Upstream's third walk: all eight planes copy, each later row lands eight
    /// planes on, and a ninth plane, none, or a five-plane output refuses
    /// (tap_gather.zig:60).
    #[test]
    fn eight_planes_copy_at_the_eight_plane_stride() {
        let mut planes = vec![0u16; 8 * 40 * 4];
        for p in 0..8 {
            for r in 0..40 {
                for c in 0..4 {
                    planes[(p * 40 + r) * 4 + c] =
                        (((p as u16) + 1) << 12) | ((r as u16) << 4) | c as u16;
                }
            }
        }
        let rows = [0u32, 2, 3, 17, 18, 39];
        let out = vec![0xababu16; rows.len() * 8 * 4 + 2];
        let planes_bytes = u16s(&planes);
        let mut out_bytes = u16s(&out);
        let len = rows.len() * 8 * 4 * 2;
        gather(&planes_bytes, 40, 40, 4, 8, &rows, &mut out_bytes[..len]).unwrap();
        let got = from_u16s(&out_bytes);
        for (i, r) in rows.iter().enumerate() {
            for p in 0..8 {
                for c in 0..4 {
                    assert_eq!(
                        got[(i * 8 + p) * 4 + c],
                        (((p as u16) + 1) << 12) | ((*r as u16) << 4) | c as u16
                    );
                }
            }
        }
        assert_eq!(&got[rows.len() * 8 * 4..], &[0xabab, 0xabab]);
        assert_eq!(
            gather(
                &planes_bytes,
                40,
                40,
                4,
                8,
                &rows,
                &mut out_bytes[..rows.len() * 5 * 4 * 2]
            ),
            Err(Error::ShortTapGather)
        );
        assert_eq!(
            gather(&planes_bytes, 40, 40, 4, 9, &rows, &mut out_bytes),
            Err(Error::BadTapGather)
        );
        assert_eq!(
            gather(&planes_bytes, 40, 40, 4, 0, &rows, &mut out_bytes),
            Err(Error::BadTapGather)
        );
    }
}
