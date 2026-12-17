//! Regression tests for bounded output writes.
//!
//! Port of `zig/src/core/chunked_write_test_file.zig` (79 lines). The
//! allocator-backed sink is a `Vec` behind the [`WriteAll`] trait, and the
//! threaded io and `tmpDir` of the file walk are `std::fs` and the system
//! temporary directory.

use crate::chunked_write::{self as cw, WriteAll};

/// A sink that refuses any chunk over its cap.
struct LimitedSink {
    buf: Vec<u8>,
    cap: usize,
}

/// The sink's refusals: over the cap, or the chunked writer's zero cap.
#[derive(Debug, PartialEq, Eq)]
enum WriteError {
    WriteTooLarge,
    ZeroWriteCap,
}

impl From<cw::ZeroWriteCap> for WriteError {
    fn from(_: cw::ZeroWriteCap) -> WriteError {
        WriteError::ZeroWriteCap
    }
}

impl WriteAll for LimitedSink {
    type Error = WriteError;

    fn write_all(&mut self, bytes: &[u8]) -> Result<(), WriteError> {
        if bytes.len() > self.cap {
            return Err(WriteError::WriteTooLarge);
        }
        self.buf.extend_from_slice(bytes);
        Ok(())
    }
}

impl LimitedSink {
    fn new(cap: usize) -> LimitedSink {
        LimitedSink {
            buf: Vec::new(),
            cap,
        }
    }
}

/// Upstream: `chunked_write_test_file.zig:19  test "a zero cap refuses a
/// nonempty buffer without progress"`.
#[test]
fn a_zero_cap_refuses_a_nonempty_buffer_without_progress() {
    let zero = 0;
    let mut sink = LimitedSink::new(zero);
    let data: [u8; 4] = [1, 2, 3, 4];
    assert_eq!(
        cw::write_chunked(&mut sink, &data, zero),
        Err(WriteError::ZeroWriteCap)
    );
    assert_eq!(sink.buf.len(), 0); // no write happened
    // an empty buffer is fine at a zero cap: nothing to write, nothing to refuse
    cw::write_chunked(&mut sink, &[], zero).unwrap();
    assert_eq!(sink.buf.len(), 0);
}

/// Upstream: `chunked_write_test_file.zig:32  test "chunked writes respect
/// the cap and preserve order"`.
#[test]
fn chunked_writes_respect_the_cap_and_preserve_order() {
    let cap = 64; // injected cap: the test never allocates the production 256 MiB
    let mut sink = LimitedSink::new(cap);
    let mut data = [0u8; 65];
    for (i, b) in data.iter_mut().enumerate() {
        *b = (i * 31 + 7) as u8;
    }
    cw::write_chunked(&mut sink, &data, cap).unwrap();
    assert_eq!(sink.buf.len(), data.len());
    assert_eq!(sink.buf, data);
}

/// Upstream: `chunked_write_test_file.zig:45  test "a sink-refused request
/// fails through the writer without flattening"`.
#[test]
fn a_sink_refused_request_fails_through_the_writer_without_flattening() {
    let mut sink = LimitedSink::new(16);
    let big = [1u8; 33];
    assert_eq!(
        cw::write_chunked(&mut sink, &big, 32),
        Err(WriteError::WriteTooLarge)
    );
}

/// Upstream: `chunked_write_test_file.zig:54  test "empty and exact-cap
/// buffers pass through"`.
#[test]
fn empty_and_exact_cap_buffers_pass_through() {
    let mut sink = LimitedSink::new(16);
    cw::write_chunked(&mut sink, b"", 16).unwrap();
    assert_eq!(sink.buf.len(), 0);

    let exact = [9u8; 16];
    cw::write_chunked(&mut sink, &exact, 16).unwrap();
    assert_eq!(sink.buf, exact);
}

/// Upstream: `chunked_write_test_file.zig:66  test "writeFileChunked
/// round-trips through the real file path"`.
#[test]
fn write_file_chunked_round_trips_through_the_real_file_path() {
    let dir = std::env::temp_dir().join(format!("tensorfold-cw-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("cw-roundtrip.bin");
    let data = b"bounded file output";
    cw::write_file_chunked(&path, data).unwrap();
    let result = std::fs::read(&path).unwrap();
    assert_eq!(result, data);
    std::fs::remove_dir_all(&dir).unwrap();
}
