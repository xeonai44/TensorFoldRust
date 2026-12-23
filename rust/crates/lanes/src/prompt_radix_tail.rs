//! Writable tails (C4, #2444): a checkpoint inside a page keeps that page's
//! valid rows as copies the store holds.
//!
//! Port of `zig/src/core/prompt_radix_tail.zig` (68 lines): the tail's make and
//! free; its resume-side hand-out rides with the Store's begin.

use crate::prompt_cache::Pages;
use crate::prompt_radix_parts::PartHooks;
use crate::prompt_radix_tree::{overlapping, Key, Tail, Tree};
use tensorfold_core::prompt_radix::Copy;

/// Why a tail could not be made: the store had no pages, or a copy failed.
#[derive(Debug)]
pub enum TailError {
    /// The pool gave no free pages.
    NoCachePages,
    /// The family's copy refused.
    Hook(crate::Error),
}

impl std::fmt::Display for TailError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            TailError::NoCachePages => f.write_str("NoCachePages"),
            TailError::Hook(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for TailError {}

impl Tree {
    /// The tail of a keep `r` rows past `edge`: a held page a prefix group,
    /// rows [0, r) copied from `partial`; fenced.
    ///
    /// Upstream: `prompt_radix_tail.zig:33  pub fn make`.
    #[expect(clippy::too_many_arguments, reason = "mirrors upstream's tail inputs")]
    pub fn make_tail(
        &mut self,
        hooks: &mut dyn PartHooks,
        owner: *mut core::ffi::c_void,
        first: u32,
        k: &Key<'_>,
        edge: usize,
        r: u32,
        partial: &[u32],
        pages: &mut dyn Pages,
    ) -> Result<Tail, TailError> {
        assert_eq!(partial.len(), self.per);
        assert!(r > 0 && (r as usize) < self.page);
        let key = k.tokens[edge..][..r as usize + self.ahead].to_vec();
        let images = overlapping(k.images, edge, edge + key.len()).to_vec();
        let mut ids = vec![0u32; self.per];
        self.holds.reserve(ids.len()).expect("the holds reserve");
        if !pages.hold(&mut ids) {
            return Err(TailError::NoCachePages);
        }
        for id in &ids {
            self.holds.adopt_held_assume_capacity(*id);
        }
        for (g, (src, dst)) in partial.iter().zip(ids.iter()).enumerate() {
            if let Err(e) = hooks.copy_rows(owner, first + g as u32, *src, *dst, r) {
                hooks.fence(owner); // queued copies into the pages complete before they go back
                for id in &ids {
                    self.holds.drop(pages, *id);
                }
                return Err(TailError::Hook(e));
            }
        }
        hooks.fence(owner); // the copies are the checkpoint's from now on
        Ok(Tail { r, key, images, ns: k.ns, ids })
    }

    /// A resume's tail copies into `out`, one a prefix group, to page `index`;
    /// each source held for the stream to finish.
    ///
    /// Upstream: `prompt_radix_tail.zig:63  pub fn handOut`.
    pub fn hand_out_tail(
        &mut self,
        tl: &Tail,
        first: u32,
        index: u32,
        out: &mut [Copy],
        pages: &mut dyn Pages,
    ) {
        for (g, (id, c)) in tl.ids.iter().zip(out).enumerate() {
            pages.retain(*id);
            *c = Copy { group: first + g as u32, index, src: *id, rows: tl.r };
        }
    }

    /// The tail's pages back to the tree's holds, and its slices freed.
    ///
    /// Upstream: `prompt_radix_tail.zig:55  pub fn free`.
    pub fn free_tail(&mut self, tl: Tail, pages: &mut dyn Pages) {
        for id in &tl.ids {
            self.holds.drop(pages, *id);
        }
    }
}
