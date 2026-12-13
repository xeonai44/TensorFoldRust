//! Decode one zstd ELF payload without changing the fatbins the driver
//! loads.
//!
//! Port of `zig/src/core/contract/fatbin_zstd.zig` (83 lines) over `ruzstd`
//! (ADR-051): the standard library's inflate-style streaming decoder becomes
//! ruzstd's `StreamingDecoder`, and the frame header is read directly so an
//! advertised oversize image refuses before its window is allocated.

use crate::xxhash64;
use ruzstd::decoding::{BlockDecodingStrategy, FrameDecoder};

/// The largest image one payload may decode to.
///
/// Upstream: `fatbin_zstd.zig:3  const max_image`.
const MAX_IMAGE: usize = 1 << 28;

/// Why a zstd payload refused.
///
/// Upstream: `fatbin_zstd.zig:10  unpackLimit`'s error set.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadZstdFatbin,
    FatbinImageTooLarge,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::BadZstdFatbin => "bad zstd fatbin",
            Error::FatbinImageTooLarge => "fatbin image too large",
        })
    }
}

impl std::error::Error for Error {}

/// None for plain/other payloads; owned bytes for a zstd frame, with at most
/// seven zero alignment bytes after it.
///
/// Upstream: `fatbin_zstd.zig:6  pub fn unpack`.
///
/// # Errors
/// A malformed frame or an image past the cap.
pub fn unpack(bytes: &[u8]) -> Result<Option<Vec<u8>>, Error> {
    unpack_limit(bytes, MAX_IMAGE)
}

/// [`unpack`] with an explicit output cap.
///
/// Upstream: `fatbin_zstd.zig:10  fn unpackLimit`.
fn unpack_limit(bytes: &[u8], max_output: usize) -> Result<Option<Vec<u8>>, Error> {
    if bytes.len() < 4 || &bytes[..4] != b"\x28\xb5\x2f\xfd" {
        return Ok(None);
    }
    // The window is bounded by the hard image cap, as upstream passes it to
    // the frame; the caller's cap bounds the produced bytes.
    let mut decoder = FrameDecoder::new();
    decoder.set_max_window_size(MAX_IMAGE as u64);
    let mut source: &[u8] = bytes;
    decoder
        .init(&mut source)
        .map_err(|_| Error::BadZstdFatbin)?;
    if decoder.content_size() > max_output as u64 {
        return Err(Error::FatbinImageTooLarge);
    }
    // Buffered mode stages one complete decoded block without writing to the
    // result, so the cap refuses before the bytes are kept.
    let mut out = Vec::new();
    loop {
        while decoder.can_collect() == 0 && !decoder.is_finished() {
            decoder
                .decode_blocks(&mut source, BlockDecodingStrategy::UptoBlocks(1))
                .map_err(|_| Error::BadZstdFatbin)?;
        }
        if decoder.is_finished() && decoder.can_collect() == 0 {
            break;
        }
        let Some(block) = decoder.collect() else {
            break;
        };
        if block.len() > max_output - out.len() {
            return Err(Error::FatbinImageTooLarge);
        }
        out.extend_from_slice(&block);
    }
    let consumed = decoder.bytes_read_from_source() as usize;
    if bytes.len() - consumed > 7 || bytes[consumed..].iter().any(|&b| b != 0) {
        return Err(Error::BadZstdFatbin);
    }
    // The decoder reads the checksum but leaves its verification to us; the
    // low 32 bits of XXH64 over the output are the frame's content checksum.
    if let Some(want) = decoder.get_checksum_from_data() {
        let got: u32 = xxhash64::hash(0, &out) as u32;
        if want != got {
            return Err(Error::BadZstdFatbin);
        }
    }
    Ok(Some(out))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `fatbin_zstd.zig:45  test "zstd cap: compressed block
    /// expansion is refused cleanly"`.
    #[test]
    fn compressed_block_expansion_is_refused_cleanly() {
        let frame = b"\x28\xb5\x2f\xfd\x00\x00\x82\x00\x00B\x1d\x00\x00\xf1A\x00";
        let plain = unpack_limit(frame, 46).expect("decoded").expect("a frame");
        let mut want = [b'A'; 46];
        want[..16].fill(b'B');
        assert_eq!(plain, want);
        assert_eq!(unpack_limit(frame, 32), Err(Error::FatbinImageTooLarge));
        assert_eq!(unpack_limit(frame, 45), Err(Error::FatbinImageTooLarge));
    }

    /// Upstream: `fatbin_zstd.zig:57  test "zstd cap: exact-cap output permits
    /// an empty last block"`.
    #[test]
    fn exact_cap_output_permits_an_empty_last_block() {
        let frame = b"\x28\xb5\x2f\xfd\x00\x00\x02\x01\x00A\x01\x00\x00";
        let plain = unpack_limit(frame, 32).expect("decoded").expect("a frame");
        assert_eq!(plain, [b'A'; 32]);
    }

    /// Upstream: `fatbin_zstd.zig:65  test "zstd cap: the full advertised
    /// oversize witness refuses before allocation"`. The Zig walk injects an
    /// allocation failure; Rust aborts on one, so this pins the refusal.
    #[test]
    fn the_advertised_oversize_witness_refuses() {
        let mut frame = b"\x28\xb5\x2f\xfd\x80\x90\x0e\x00\x00\x10".to_vec();
        let mut left: usize = MAX_IMAGE - 16;
        while left > 0 {
            let n = left.min(131072);
            let header: u32 = ((n as u32) << 3) | 2;
            frame.extend_from_slice(&header.to_le_bytes()[..3]);
            frame.push(b'B');
            left -= n;
        }
        frame.extend_from_slice(b"\x1d\x00\x00\xf1A\x00");
        assert_eq!(unpack(&frame), Err(Error::FatbinImageTooLarge));
    }
}
