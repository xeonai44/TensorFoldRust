//! Positional NVFP4 and FP8 row reads borrow the mapped shard's open file and
//! use the shared exact dequantizers.
//!
//! Port of `zig/src/families/flashnext/cuda_ple_reader.zig` (164 lines) and
//! both inline walks (`:66`, `:97`).
//!
//! Labelled adaptations / device gaps:
//! - `std.Io.File` positional reads become `std::fs::File` reads via
//!   `read_at` (Unix `FileExt`), with the same full-read/short-read contract.
//! - The two Zig constructors derive `codes_at`/`scales_at` from mapped-file
//!   pointers; safe Rust cannot subtract raw addresses, so callers construct
//!   [`Reader::new`] with explicit file offsets and a borrowed [`Table`]. The
//!   mmap-backed constructor is not needed by the host logic.
//! - The `hint` `fadvise(WILLNEED)` advisory is Linux-only OS advice with no
//!   observable return; it is a documented no-op here (no `libc` use).
//! - The heap-temp-buffer `FailingAllocator` OOM walk at `:124` has no
//!   safe-Rust analogue (infallible `Vec` allocation) and is skipped.
//! - Alias walks use test-only `unsafe` (as upstream and the sibling
//!   `cuda_ple_fp8` tests) to build the aliased `&mut [u16]` views; the reader
//!   refuses them before writing a byte.

use std::fs::File;
use std::os::unix::fs::FileExt;

use tensorfold_core::nvfp4_rows;

use crate::cuda_ple_fp8 as fp8;

/// Upstream: `cuda_ple_reader.zig:4  pub const Mode`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Mmap,
    Pread,
}

/// A row's bytes in the shard file.
///
/// Upstream: `cuda_ple_reader.zig:6  pub const Span`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Span {
    pub at: u64,
    pub len: u64,
}

/// The reader's refusals (upstream's inferred error set, plus file I/O).
#[derive(Debug)]
pub enum Error {
    BadNvfp4Rows,
    AliasedNvfp4Rows,
    BadFp8Rows,
    AliasedFp8Rows,
    PleShortRead,
    Io(std::io::Error),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::BadNvfp4Rows => f.write_str("BadNvfp4Rows"),
            Error::AliasedNvfp4Rows => f.write_str("AliasedNvfp4Rows"),
            Error::BadFp8Rows => f.write_str("BadFp8Rows"),
            Error::AliasedFp8Rows => f.write_str("AliasedFp8Rows"),
            Error::PleShortRead => f.write_str("PleShortRead"),
            Error::Io(e) => e.fmt(f),
        }
    }
}

impl std::error::Error for Error {}

impl PartialEq for Error {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Error::BadNvfp4Rows, Error::BadNvfp4Rows)
            | (Error::AliasedNvfp4Rows, Error::AliasedNvfp4Rows)
            | (Error::BadFp8Rows, Error::BadFp8Rows)
            | (Error::AliasedFp8Rows, Error::AliasedFp8Rows)
            | (Error::PleShortRead, Error::PleShortRead) => true,
            (Error::Io(a), Error::Io(b)) => a.kind() == b.kind(),
            _ => false,
        }
    }
}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Error::Io(e)
    }
}

/// The borrowed table a reader decodes through: an NVFP4 row table or an FP8
/// table with its LUT.
pub enum Table<'a, 'l> {
    Nvfp4(&'a nvfp4_rows::Table<'a>),
    Fp8(&'a fp8::Table<'a, 'l>),
}

/// Upstream: `cuda_ple_reader.zig:8  pub const Reader`.
pub struct Reader<'a, 'l> {
    pub file: File,
    pub codes_at: u64,
    pub scales_at: u64,
    pub table: Table<'a, 'l>,
}

impl<'a, 'l> Reader<'a, 'l> {
    /// An NVFP4 positional reader over `file` with explicit `codes_at`/
    /// `scales_at` file offsets (safe shape of upstream `init`).
    #[must_use]
    pub fn new(file: File, codes_at: u64, scales_at: u64, table: Table<'a, 'l>) -> Reader<'a, 'l> {
        Reader {
            file,
            codes_at,
            scales_at,
            table,
        }
    }

    /// An FP8 positional reader: an FP8 table has no scale bytes a row, so
    /// `scales_at` is zero.
    ///
    /// Upstream: `cuda_ple_reader.zig:19  pub fn initFp8`.
    #[must_use]
    pub fn init_fp8(file: File, codes_at: u64, table: &'a fp8::Table<'a, 'l>) -> Reader<'a, 'l> {
        Reader {
            file,
            codes_at,
            scales_at: 0,
            table: Table::Fp8(table),
        }
    }

    /// A row's codes, then its scales (empty for FP8).
    ///
    /// Upstream: `cuda_ple_reader.zig:24  pub fn spans`.
    #[must_use]
    pub fn spans(&self, row: usize) -> [Span; 2] {
        let (codes, scales): (u64, u64) = match &self.table {
            Table::Nvfp4(t) => ((t.width / 2) as u64, (t.width / 16) as u64),
            Table::Fp8(t) => (t.width() as u64, 0),
        };
        let row = row as u64;
        [
            Span {
                at: self.codes_at + row * codes,
                len: codes,
            },
            Span {
                at: self.scales_at + row * scales,
                len: scales,
            },
        ]
    }

    fn read_full(&self, out: &mut [u8], at: u64) -> Result<(), Error> {
        let mut done = 0usize;
        while done < out.len() {
            let n = self.file.read_at(&mut out[done..], at + done as u64)?;
            if n == 0 {
                return Err(Error::PleShortRead);
            }
            done += n;
        }
        Ok(())
    }

    /// A positional row read. Malformed/aliased requests refuse before any
    /// byte of `out` is written.
    ///
    /// Upstream: `cuda_ple_reader.zig:37  pub fn read`.
    ///
    /// # Errors
    /// [`Error::BadNvfp4Rows`]/[`Error::BadFp8Rows`] for a row past the table
    /// or a wrong output length, [`Error::AliasedNvfp4Rows`]/
    /// [`Error::AliasedFp8Rows`] when `out` overlaps the table's storage,
    /// [`Error::PleShortRead`] on a short file, or file I/O.
    pub fn read(&self, row: usize, out: &mut [u16]) -> Result<(), Error> {
        let dest_len = std::mem::size_of_val(out);
        let dest = out.as_ptr() as usize;
        match &self.table {
            Table::Nvfp4(t) => {
                if row >= t.rows || out.len() != t.width {
                    return Err(Error::BadNvfp4Rows);
                }
                if overlaps(dest, dest_len, t.codes.as_ptr() as usize, t.codes.len())
                    || overlaps(dest, dest_len, t.scales.as_ptr() as usize, t.scales.len())
                {
                    return Err(Error::AliasedNvfp4Rows);
                }
            }
            Table::Fp8(t) => {
                if row >= t.rows() || out.len() != t.width() {
                    return Err(Error::BadFp8Rows);
                }
                if overlaps(dest, dest_len, t.codes().as_ptr() as usize, t.codes().len())
                    || overlaps(
                        dest,
                        dest_len,
                        t.lut().values.as_ptr() as usize,
                        std::mem::size_of_val(&t.lut().values),
                    )
                {
                    return Err(Error::AliasedFp8Rows);
                }
            }
        }
        let at = self.spans(row);
        let codes_len = at[0].len as usize;
        let scales_len = at[1].len as usize;
        let size = codes_len + scales_len;
        let mut bytes = vec![0u8; size];
        let (codes_part, scales_part) = bytes.split_at_mut(codes_len);
        self.read_full(codes_part, at[0].at)?;
        if scales_len != 0 {
            self.read_full(scales_part, at[1].at)?;
        }
        match &self.table {
            Table::Nvfp4(t) => {
                let local = nvfp4_rows::Table {
                    codes: &bytes[..codes_len],
                    scales: &bytes[codes_len..],
                    width: t.width,
                    rows: 1,
                    global: t.global,
                };
                local.gather(&[0], out).map_err(|e| match e {
                    nvfp4_rows::Error::AliasedNvfp4Rows => Error::AliasedNvfp4Rows,
                    _ => Error::BadNvfp4Rows,
                })
            }
            Table::Fp8(t) => {
                fp8::decode_row(t.lut(), &bytes[..codes_len], out);
                Ok(())
            }
        }
    }

    /// The OS read-ahead hint: upstream Linux-only `fadvise(WILLNEED)`, a
    /// documented no-op in this safe host port.
    ///
    /// Upstream: `cuda_ple_reader.zig:58  pub fn hint`.
    pub fn hint(&self, _row: usize) {}
}

fn overlaps(a: usize, a_len: usize, b: usize, b_len: usize) -> bool {
    if a_len == 0 || b_len == 0 {
        return false;
    }
    if a <= b {
        b - a < a_len
    } else {
        a - b < b_len
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use tensorfold_core::quant::{convert, fp8 as core_fp8};
    use tensorfold_safetensors::DType;

    fn temp_file(name: &str, data: &[u8]) -> (PathBuf, File) {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let path = std::env::temp_dir().join(format!(
            "tf-flashnext-ple-reader-{name}-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::write(&path, data).unwrap();
        let file = File::open(&path).unwrap();
        (path, file)
    }

    /// Mirrors `cuda_ple_reader.zig:66  test "PLE positional reader: every
    /// code and scale encoding equals mapped dequantization"`. The aliased
    /// codes view is test-only `unsafe` (the reader refuses before writing).
    #[test]
    fn positional_reader_matches_mapped_nvfp4_dequantization() {
        let mut codes = [0u8; 256 * 8];
        let mut scales = [0u8; 256];
        for row in 0..256 {
            scales[row] = row as u8;
            for col in 0..8 {
                codes[row * 8 + col] = (2 * col + (2 * col + 1) * 16) as u8;
            }
        }
        let mut data = vec![0u8; 7 + codes.len() + scales.len()];
        data[..7].fill(0x42);
        data[7..7 + codes.len()].copy_from_slice(&codes);
        data[7 + codes.len()..].copy_from_slice(&scales);
        let (path, file) = temp_file("nvfp4", &data);
        let codes_ptr = codes.as_mut_ptr();
        let table = nvfp4_rows::Table {
            codes: &codes,
            scales: &scales,
            rows: 256,
            width: 16,
            global: 1.375,
        };
        let reader = Reader::new(file, 7, 7 + codes.len() as u64, Table::Nvfp4(&table));
        let spans = [
            Span {
                at: 7 + 9 * 8,
                len: 8,
            },
            Span {
                at: 7 + codes.len() as u64 + 9,
                len: 1,
            },
        ];
        assert_eq!(spans, reader.spans(9));
        for row in 0..256 {
            let mut want = [0u16; 16];
            let mut got = [0u16; 16];
            table.gather(&[row], &mut want).unwrap();
            reader.read(row, &mut got).unwrap();
            assert_eq!(want, got, "row {row}");
        }
        // SAFETY: test-only aliased view of the codes storage; read checks the
        // pointer ranges and returns AliasedNvfp4Rows before any write.
        let codes_alias = unsafe {
            std::slice::from_raw_parts_mut(codes_ptr as *mut u16, 16)
        };
        assert_eq!(Err(Error::AliasedNvfp4Rows), reader.read(0, codes_alias));
        assert_eq!(codes, {
            let mut expect = [0u8; 256 * 8];
            for row in 0..256 {
                for col in 0..8 {
                    expect[row * 8 + col] = (2 * col + (2 * col + 1) * 16) as u8;
                }
            }
            expect
        });
        let mut bad = [0xbeefu16; 16];
        assert_eq!(Err(Error::BadNvfp4Rows), reader.read(256, &mut bad));
        assert_eq!(bad, [0xbeefu16; 16]);
        assert_eq!(Err(Error::BadNvfp4Rows), reader.read(0, &mut bad[..15]));
        assert_eq!(bad, [0xbeefu16; 16]);
        std::fs::remove_file(path).unwrap();
    }

    /// Mirrors `cuda_ple_reader.zig:97  test "PLE positional reader: FP8 stack
    /// and heap rows match scalar bits and reject short reads"`. Labelled
    /// skip: the `width > 512` `FailingAllocator` out-of-memory walk (`:124`)
    /// has no safe-Rust analogue; the heap-width row read itself is mirrored.
    #[test]
    fn positional_reader_matches_fp8_scalar_bits_and_rejects_short_reads() {
        for width in [160usize, 517] {
            let scale: f32 = -0.371_234_56;
            let offset = 5usize;
            let lut = fp8::Lut::init(scale).unwrap();
            let mut codes = vec![0u8; 3 * width];
            let codes_ptr = codes.as_mut_ptr();
            for (i, code) in codes.iter_mut().enumerate() {
                *code = (i % 256) as u8;
            }
            let mut data = vec![0u8; offset + codes.len() - 1];
            data[..offset].fill(0x42);
            data[offset..].copy_from_slice(&codes[..codes.len() - 1]);
            let name = if width <= 512 { "stack-table" } else { "heap-table" };
            let (path, file) = temp_file(name, &data);
            let shape = [3usize, width];
            let weight = fp8::TensorView {
                dtype: DType::F8E4M3,
                shape: &shape,
                bytes: &codes,
            };
            let table = fp8::Table::init(weight, &lut).unwrap();
            let reader = Reader::init_fp8(file, offset as u64, &table);
            let at = reader.spans(1);
            assert_eq!(
                at[0],
                Span {
                    at: offset as u64 + width as u64,
                    len: width as u64
                }
            );
            assert_eq!(at[1].len, 0);
            let mut out = vec![0u16; width];
            for row in 0..2 {
                reader.read(row, &mut out).unwrap();
                for (code, bits) in codes[row * width..][..width].iter().zip(out.iter()) {
                    let value = core_fp8::e4m3(*code) as f32;
                    assert_eq!(convert::bf16(value * scale), *bits);
                }
            }
            out.fill(0xbeef);
            assert_eq!(Err(Error::PleShortRead), reader.read(2, &mut out));
            assert_eq!(Err(Error::BadFp8Rows), reader.read(3, &mut out));
            assert_eq!(Err(Error::BadFp8Rows), reader.read(0, &mut out[..width - 1]));
            assert!(out.iter().all(|&bits| bits == 0xbeef));
            // SAFETY: test-only aliased view of the codes storage; read checks
            // the pointer ranges and refuses before any write.
            let codes_alias = unsafe {
                std::slice::from_raw_parts_mut(codes_ptr as *mut u16, width)
            };
            assert_eq!(Err(Error::AliasedFp8Rows), reader.read(0, codes_alias));
            if width <= lut.values.len() {
                let before = lut.values;
                // SAFETY: test-only aliased view of the LUT's head; read checks
                // the pointer ranges and refuses before any write.
                let lut_alias = unsafe {
                    std::slice::from_raw_parts_mut(lut.values.as_ptr() as *mut u16, width)
                };
                assert_eq!(Err(Error::AliasedFp8Rows), reader.read(0, lut_alias));
                assert_eq!(before, lut.values);
            }
            std::fs::remove_file(path).unwrap();
        }
    }
}
