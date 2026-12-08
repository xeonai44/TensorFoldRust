//! A prompt chunk keeps one row's logits: past the last layer's keys and
//! values, only its tile feeds the head.
//!
//! Port of `zig/src/core/prompt_tail.zig` (64 lines).

/// Rows the tail keeps: one prompt GEMM row tile, so q, o and the MLP stay
/// on the prompt kernels (rows > 16).
pub const ROWS: usize = 128;

/// What decides the tail, as the family reports it (upstream
/// prompt_tail.zig:7 Facts).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Facts {
    /// The chunk's rows, and the parts it is cut into.
    pub total: usize,
    pub nseg: usize,
    /// Something besides the head reads the last layer's other rows:
    /// hidden readouts, hooks, taps, images.
    pub readers: bool,
    /// The family's last layer can run its q, attention, o and MLP over a
    /// row range.
    pub fits: bool,
}

impl Facts {
    /// The fields with upstream's defaults (no other readers, the layer fits).
    pub fn new(total: usize, nseg: usize) -> Facts {
        Facts {
            total,
            nseg,
            readers: false,
            fits: true,
        }
    }
}

/// The tail's first row, or None when the chunk runs its last layer over
/// every row (upstream prompt_tail.zig:19 start).
pub fn start(f: Facts) -> Option<usize> {
    if f.total <= ROWS || f.nseg != 1 {
        return None;
    }
    if f.readers || !f.fits {
        return None;
    }
    Some(f.total - ROWS)
}

/// What reads a prompt chunk's last layers past their state writes
/// (upstream prompt_tail.zig:26 Reads).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Reads {
    /// The chunk's logits are wanted: the prompt's last chunk.
    pub logits: bool,
    /// Something else reads its rows: taps, a head that absorbs them,
    /// prompt logprobs, dumps, lessons.
    pub readers: bool,
}

/// True when no row of the chunk is read: its last layers stop at their
/// state writes (upstream prompt_tail.zig:33 unread).
pub fn unread(r: Reads) -> bool {
    !r.logits && !r.readers
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_chunk_stops_at_its_state_writes_only_when_nothing_reads_it() {
        // upstream prompt_tail.zig:36's test
        assert!(unread(Reads { logits: false, readers: false }));
        assert!(!unread(Reads { logits: true, readers: false }));
        assert!(!unread(Reads { logits: false, readers: true }));
    }

    #[test]
    fn a_plain_chunk_past_one_tile_ends_on_the_tile_that_holds_its_kept_row() {
        // upstream prompt_tail.zig:42's test
        for total in [129usize, 512, 2048, 4096, 4097] {
            let s = start(Facts::new(total, 1)).expect("a tail");
            assert_eq!(total - 1, s + ROWS - 1);
        }
        assert_eq!(start(Facts::new(ROWS, 1)), None);
    }

    #[test]
    fn readers_a_layer_that_does_not_fit_and_a_cut_chunk_each_refuse_it() {
        // upstream prompt_tail.zig:51's test
        let open = Facts::new(4096, 1);
        assert!(start(open).is_some());
        assert_eq!(start(Facts { readers: true, ..open }), None);
        assert_eq!(start(Facts { fits: false, ..open }), None);
        assert_eq!(start(Facts { nseg: 2, ..open }), None);
    }
}
