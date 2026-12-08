//! XNU rejects individual writes larger than INT_MAX.
//!
//! Port of `zig/src/core/chunked_write.zig` (36 lines).

/// Upper bound for a single write request, well under XNU's INT_MAX cap.
pub const MAX_WRITE_BYTES: usize = 1 << 28; // 256 MiB

const _: () = assert!(MAX_WRITE_BYTES < i32::MAX as usize);

/// The sink a chunk goes to (upstream's `sink.writeAll`).
pub trait WriteAll {
    type Error;
    fn write_all(&mut self, chunk: &[u8]) -> Result<(), Self::Error>;
}

/// The chunked write's refusals: a zero cap over a nonempty write.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ZeroWriteCap;

impl std::fmt::Display for ZeroWriteCap {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("ZeroWriteCap")
    }
}

impl std::error::Error for ZeroWriteCap {}

/// Write bounded chunks; sink errors pass through, and a nonempty write
/// with a zero cap refuses (upstream chunked_write.zig:14 writeChunked).
pub fn write_chunked<S: WriteAll>(
    sink: &mut S,
    bytes: &[u8],
    cap: usize,
) -> Result<(), S::Error>
where
    S::Error: From<ZeroWriteCap>,
{
    if cap == 0 && !bytes.is_empty() {
        return Err(ZeroWriteCap.into());
    }
    let mut at: usize = 0;
    while at < bytes.len() {
        let n = (bytes.len() - at).min(cap);
        sink.write_all(&bytes[at..][..n])?;
        at += n;
    }
    Ok(())
}

/// Write `bytes` to `path` in bounded chunks; write errors pass through
/// (upstream chunked_write.zig:26 writeFileChunked).
pub fn write_file_chunked(path: &std::path::Path, bytes: &[u8]) -> std::io::Result<()> {
    use std::io::Write;
    let mut file = std::fs::File::create(path)?;
    let mut at: usize = 0;
    while at < bytes.len() {
        let n = (bytes.len() - at).min(MAX_WRITE_BYTES);
        file.write_all(&bytes[at..][..n])?;
        at += n;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Default)]
    struct Record {
        chunks: Vec<usize>,
    }

    impl WriteAll for Record {
        type Error = ZeroWriteCap;
        fn write_all(&mut self, chunk: &[u8]) -> Result<(), ZeroWriteCap> {
            self.chunks.push(chunk.len());
            Ok(())
        }
    }

    #[test]
    fn the_chunks_are_bounded_and_a_zero_cap_refuses() {
        let mut sink = Record::default();
        write_chunked(&mut sink, &[0u8; 10], 4).unwrap();
        assert_eq!(sink.chunks, [4, 4, 2]);
        let mut sink = Record::default();
        assert_eq!(write_chunked(&mut sink, &[0u8; 1], 0), Err(ZeroWriteCap));
        assert!(sink.chunks.is_empty());
        // an empty write with a zero cap is fine
        write_chunked(&mut sink, &[], 0).unwrap();
    }
}
