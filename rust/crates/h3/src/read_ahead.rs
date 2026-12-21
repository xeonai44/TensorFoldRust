//! Weight bytes read into the page cache before the GPU or a loader faults
//! their mapping, through core's checked reader.
//!
//! Port of `zig/src/families/h3/read_ahead.zig` (53 lines).

use tensorfold_core::checkpoint_read_ahead as ahead;

/// A byte range of one file; its path outlives the read
/// (read_ahead.zig:6).
pub type Span = ahead::Span;

/// Every span's bytes, cut into `chunk` pieces, with TF_LOAD_PREFETCH readers;
/// missing or short files fail (read_ahead.zig:9).
///
/// # Errors
/// A bad reader count, a bad span, or a read failure.
pub fn read(spans: &[Span]) -> Result<u64, ahead::Error> {
    let readers = ahead::readers()?;
    if readers == 0 {
        return Ok(0);
    }
    let mut pieces: Vec<Span> = Vec::new();
    for s in spans {
        let mut lo = s.lo;
        while lo < s.hi {
            let hi = lo + (ahead::CHUNK as u64).min(s.hi - lo);
            pieces.push(Span {
                path: s.path.clone(),
                lo,
                hi,
            });
            lo = hi;
        }
    }
    let mut reader = ahead::start(pieces, readers)?;
    reader.check()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `read_ahead.zig:14  test "h3 read ahead: every span's bytes
    /// across pieces and files, short or missing files refused, disabled reads
    /// skipped"`.
    #[test]
    fn every_spans_bytes_across_pieces_and_files_short_or_missing_refused() {
        let dir = std::env::temp_dir().join(format!("tf-h3-ahead-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let big = vec![1u8; ahead::CHUNK + 5];
        std::fs::write(dir.join("a"), &big).unwrap();
        std::fs::write(dir.join("b"), &big[..100]).unwrap();
        let a = dir.join("a");
        let b = dir.join("b");
        if ahead::readers().unwrap() == 0 {
            assert_eq!(
                read(&[Span {
                    path: b.clone(),
                    lo: 0,
                    hi: 101
                }])
                .unwrap(),
                0
            );
            std::fs::remove_dir_all(&dir).unwrap();
            return;
        }
        // a's span crosses a piece boundary: two pieces; b's is one; an empty
        // span reads nothing
        let spans = [
            Span {
                path: a.clone(),
                lo: 3,
                hi: (ahead::CHUNK + 5) as u64,
            },
            Span {
                path: b.clone(),
                lo: 0,
                hi: 100,
            },
            Span {
                path: b.clone(),
                lo: 7,
                hi: 7,
            },
        ];
        assert_eq!(read(&spans).unwrap(), (ahead::CHUNK + 2 + 100) as u64);
        assert_eq!(read(&[]).unwrap(), 0);
        assert!(
            read(&[Span {
                path: b.clone(),
                lo: 0,
                hi: 101
            }])
            .is_err()
        );
        std::fs::remove_file(dir.join("b")).unwrap();
        assert!(
            read(&[Span {
                path: b,
                lo: 0,
                hi: 1
            }])
            .is_err()
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
