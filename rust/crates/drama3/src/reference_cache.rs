//! One live KV prefix per lane, identified exactly through the tower's next-row dependency.
//!
//! Port of `zig/src/families/drama3/reference_cache.zig`'s
//! `prefillRows`, `Prefix` and `Snapshot` host parts (the GPU capture/restore
//! callbacks stay behind the `SnapshotGpu` trait).

use crate::common::CtxError;

/// The Drama 3 frame: eleven i32 columns (`frames.frames`).
pub type Frame = [i32; 11];

/// Stop on an existing chunk boundary with the tower lookahead inside the invariant prompt, keeping uncached cuts.
///
/// Upstream: `reference_cache.zig:5  pub fn prefillRows`.
#[must_use]
pub fn prefill_rows(total: usize, reference_rows: usize, chunk: usize) -> usize {
    if reference_rows < 2 || reference_rows >= total {
        return 0;
    }
    assert!(chunk > 0);
    (reference_rows - 1) / chunk * chunk
}

/// A lane's saved prefix identity (owned), or invalid.
///
/// Upstream: `reference_cache.zig:10  pub const Prefix`.
#[derive(Clone, Debug, Default)]
pub struct Prefix {
    /// saved rows plus one tower lookahead row; never borrows a request
    pub rows: Vec<Frame>,
    pub valid: bool,
}

impl Prefix {
    pub fn deinit(&mut self) {
        self.rows.clear();
        self.valid = false;
    }

    pub fn invalidate(&mut self) {
        self.valid = false;
    }

    /// Called before reset/prefill overwrites live KV; a miss invalidates even on allocation failure or cancel.
    ///
    /// Upstream: `reference_cache.zig:28  pub fn begin`.
    pub fn begin(&mut self, frames: &[Frame], saved_rows: usize) -> bool {
        if saved_rows > 0 {
            assert!(saved_rows < frames.len());
            let identity = &frames[..saved_rows + 1];
            if self.valid && self.rows.as_slice() == identity {
                return true;
            }
            self.invalidate();
            self.rows.clear();
            self.rows.extend_from_slice(identity);
        } else {
            self.invalidate();
            self.rows.clear();
        }
        false
    }

    /// Only after both the prefix prefill and recurrent-state copy have completed successfully.
    ///
    /// Upstream: `reference_cache.zig:42  pub fn saved`.
    pub fn saved(&mut self) {
        assert!(self.rows.len() >= 2);
        self.valid = true;
    }
}

/// GPU buffer operations the recurrent-state snapshot needs (reused pair, freed at close).
pub trait SnapshotGpu {
    fn alloc(&mut self, bytes: usize) -> Result<u64, CtxError>;
    fn flush(&mut self) -> Result<(), CtxError>;
    fn copy(&mut self, from: u64, to: u64, bytes: usize);
}

/// Recurrent state only; KV stays in its lane. Buffers are GPU-owned, reused, and freed on close even if partial.
///
/// Upstream: `reference_cache.zig:49  pub const Snapshot`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Snapshot {
    pub buffers: [u64; 2],
}

impl Snapshot {
    /// Upstream: `reference_cache.zig:52  pub fn capture`.
    ///
    /// # Errors
    /// The GPU's allocation or flush error.
    pub fn capture<G: SnapshotGpu>(
        &mut self,
        g: &mut G,
        live: [u64; 2],
        bytes: [usize; 2],
    ) -> Result<(), CtxError> {
        g.flush()?;
        for i in 0..2 {
            if self.buffers[i] == 0 {
                self.buffers[i] = g.alloc(bytes[i])?;
            }
        }
        for i in 0..2 {
            g.copy(live[i], self.buffers[i], bytes[i]);
        }
        g.flush()
    }

    /// Upstream: `reference_cache.zig:62  pub fn restore`.
    ///
    /// # Errors
    /// The GPU's flush error.
    pub fn restore<G: SnapshotGpu>(
        &self,
        g: &mut G,
        live: [u64; 2],
        bytes: [usize; 2],
    ) -> Result<(), CtxError> {
        for i in 0..2 {
            assert!(self.buffers[i] != 0);
            g.copy(self.buffers[i], live[i], bytes[i]);
        }
        g.flush()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `reference_cache.zig:74` "reference cache: boundary excludes tower lookahead and preserves original chunk cuts".
    #[test]
    fn boundary_excludes_tower_lookahead_and_preserves_original_chunk_cuts() {
        assert_eq!(prefill_rows(20, 10, 1), 9);
        assert_eq!(prefill_rows(20, 10, 4), 8);
        assert_eq!(prefill_rows(20, 4, 4), 0);
        for boundary in [0usize, 1, 20, 21, usize::MAX] {
            assert_eq!(prefill_rows(20, boundary, 1), 0);
        }
        for chunk in [1usize, 2, 4, 16] {
            for boundary in 2..20 {
                let rows = prefill_rows(20, boundary, chunk);
                assert!(rows < boundary);
                assert_eq!(rows % chunk, 0);
            }
        }
    }

    /// Upstream: `reference_cache.zig:90` "reference cache: exact owned identity covers every prefix and tower lookahead cell".
    #[test]
    fn exact_owned_identity_covers_every_prefix_and_tower_lookahead_cell() {
        let mut p = Prefix::default();
        let frames = [[7i32; 11]; 6];
        assert!(!p.begin(&frames, 3));
        p.saved();
        let mut changed = frames;
        changed[4][0] = 42;
        assert!(p.begin(&changed, 3));
        assert!(p.begin(&changed[..5], 3));
        for row in 0..4 {
            for col in 0..11 {
                changed = frames;
                changed[row][col] += 1;
                assert!(!p.begin(&changed, 3));
                p.saved();
                assert!(!p.begin(&frames, 3));
                p.saved();
            }
        }
        assert!(!p.begin(&frames, 2));
    }

    /// Upstream: `reference_cache.zig:114` "reference cache: default, partial replacement and allocation errors invalidate before overwrite".
    #[test]
    fn default_partial_replacement_and_allocation_errors_invalidate_before_overwrite() {
        let mut p = Prefix::default();
        let a = [[1i32; 11]; 5];
        let b = [[2i32; 11]; 5];
        let _ = p.begin(&a, 3);
        p.saved();
        assert!(p.begin(&a, 3));
        assert!(p.begin(&a, 3));
        assert!(!p.begin(&b, 0));
        assert!(!p.valid);
        assert!(!p.begin(&a, 3));
        p.saved();
        assert!(!p.begin(&b, 3));
        assert!(!p.valid);
        assert!(!p.begin(&a, 3));
        p.saved();
        p.invalidate();
        assert!(!p.begin(&a, 3));
    }

    struct TestGpu {
        buffers: Vec<Vec<u8>>,
        fail_at: Option<usize>,
    }

    impl SnapshotGpu for TestGpu {
        fn alloc(&mut self, bytes: usize) -> Result<u64, CtxError> {
            if self.fail_at == Some(self.buffers.len()) {
                return Err(Box::new(std::io::Error::other("OutOfMemory")));
            }
            self.buffers.push(vec![0u8; bytes]);
            Ok(self.buffers.len() as u64)
        }

        fn flush(&mut self) -> Result<(), CtxError> {
            Ok(())
        }

        fn copy(&mut self, from: u64, to: u64, bytes: usize) {
            let src = self.buffers[(from - 1) as usize][..bytes].to_vec();
            self.buffers[(to - 1) as usize][..bytes].copy_from_slice(&src);
        }
    }

    /// Upstream: `reference_cache.zig:177` "reference cache: switches reuse one snapshot pair and restore the latest recurrent state".
    #[test]
    fn switches_reuse_one_snapshot_pair_and_restore_the_latest_recurrent_state() {
        let mut g = TestGpu { buffers: Vec::new(), fail_at: None };
        let bytes = [4usize, 8];
        let live = [g.alloc(bytes[0]).unwrap(), g.alloc(bytes[1]).unwrap()];
        let mut snapshot = Snapshot::default();
        for voice in 1..33u8 {
            for b in &mut g.buffers[..2] {
                b.fill(voice);
            }
            snapshot.capture(&mut g, live, bytes).unwrap();
            assert_eq!(g.buffers.len(), 4);
            for b in &mut g.buffers[..2] {
                b.fill(0);
            }
            snapshot.restore(&mut g, live, bytes).unwrap();
            for b in &g.buffers[..2] {
                for &x in b {
                    assert_eq!(x, voice);
                }
            }
        }
    }

    /// Upstream: `reference_cache.zig:204` "reference cache: partial snapshot allocation stays owned and is reused or freed at close".
    #[test]
    fn partial_snapshot_allocation_stays_owned_and_is_reused_or_freed_at_close() {
        for retry in [false, true] {
            let mut g = TestGpu { buffers: Vec::new(), fail_at: None };
            let bytes = [4usize, 8];
            let live = [g.alloc(bytes[0]).unwrap(), g.alloc(bytes[1]).unwrap()];
            let mut snapshot = Snapshot::default();
            g.fail_at = Some(3);
            assert!(snapshot.capture(&mut g, live, bytes).is_err());
            assert_eq!(g.buffers.len(), 3);
            assert_eq!(snapshot.buffers[0], 3);
            assert_eq!(snapshot.buffers[1], 0);
            if retry {
                g.fail_at = None;
                snapshot.capture(&mut g, live, bytes).unwrap();
                assert_eq!(g.buffers.len(), 4);
            }
        }
    }
}
