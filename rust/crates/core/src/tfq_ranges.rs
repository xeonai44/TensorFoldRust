//! Payload ranges inside a quantized shard's sections: two records may not
//! share words, scales or table bytes.
//!
//! Port of `zig/src/core/tfq_ranges.zig` (35 lines).

/// A record's range in one section, in that section's units (words,
/// halves or bytes); `end` is bounds-checked first (upstream
/// tfq_ranges.zig:5 Range).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Range {
    pub section: u8,
    pub off: u64,
    pub len: u64,
}

/// Whether `a` and `b` share a unit of one section without being the same
/// range (an exact copy may be deduplicated) (upstream tfq_ranges.zig:8
/// partlyShared).
pub fn partly_shared(a: Range, b: Range) -> bool {
    if a.section != b.section || a.len == 0 || b.len == 0 {
        return false;
    }
    if a.off == b.off && a.len == b.len {
        return false;
    }
    a.off < b.off + b.len && b.off < a.off + a.len
}

/// The first record (by index) whose `K` ranges partly share a unit with
/// its own or an earlier record's, else None (upstream tfq_ranges.zig:14
/// firstShared).
pub fn first_shared<const K: usize, F: Fn(usize) -> [Range; K]>(
    n: usize,
    ranges_of: F,
) -> Option<usize> {
    for i in 0..n {
        let a = ranges_of(i);
        for x in 0..K {
            for y in x + 1..K {
                if partly_shared(a[x], a[y]) {
                    return Some(i);
                }
            }
        }
        for j in 0..i {
            let b = ranges_of(j);
            for ra in a {
                for rb in b {
                    if partly_shared(ra, rb) {
                        return Some(i);
                    }
                }
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_partial_overlap_is_shared_an_exact_copy_a_neighbour_another_section_or_an_empty_range_is_not() {
        // upstream tfq_ranges.zig:29's test
        let w = 0;
        assert!(partly_shared(Range { section: w, off: 0, len: 8 }, Range { section: w, off: 4, len: 8 }));
        assert!(partly_shared(Range { section: w, off: 0, len: 8 }, Range { section: w, off: 0, len: 4 }));
        assert!(!partly_shared(Range { section: w, off: 0, len: 8 }, Range { section: w, off: 0, len: 8 }));
        assert!(!partly_shared(Range { section: w, off: 0, len: 8 }, Range { section: w, off: 8, len: 8 }));
        assert!(!partly_shared(Range { section: w, off: 0, len: 8 }, Range { section: 1, off: 4, len: 8 }));
        assert!(!partly_shared(Range { section: w, off: 0, len: 0 }, Range { section: w, off: 0, len: 8 }));
        // the cross-record walk reports the later record
        let records = [
            [Range { section: 0, off: 0, len: 8 }],
            [Range { section: 0, off: 16, len: 8 }],
            [Range { section: 0, off: 4, len: 8 }],
        ];
        assert_eq!(first_shared(3, |i| records[i]), Some(2));
        assert_eq!(first_shared(2, |i| records[i]), None);
    }
}
