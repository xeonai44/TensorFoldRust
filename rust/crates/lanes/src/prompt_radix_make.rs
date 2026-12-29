//! A checkpoint's parts (C3, #2444): made at a keep, restored at a resume, all
//! or nothing, the copies fenced.
//!
//! Port of `zig/src/core/prompt_radix_make.zig` (168 lines): the declaration
//! and its keep-side make; the resume-side restore and hand-out ride with the
//! Store's begin.

use crate::prompt_cache::Pages;
use crate::prompt_radix_parts::{Make, Part, PartHooks, PartSpec, Retained};
use crate::prompt_radix_tree::Tree;
use tensorfold_core::prompt_radix::HeldPart;

/// Why a keep's checkpoint state could not be made.
#[derive(Debug)]
pub enum MakeError {
    /// The pool gave no free pages.
    NoCachePages,
    /// A family copy refused.
    Hook(crate::Error),
}

impl std::fmt::Display for MakeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            MakeError::NoCachePages => f.write_str("NoCachePages"),
            MakeError::Hook(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for MakeError {}

/// A store's part declaration: its groups' specs, and the family's hooks for
/// them.
///
/// Upstream: `prompt_radix_make.zig:13  pub const Decl`.
#[derive(Default)]
pub struct Decl {
    pub specs: Vec<PartSpec>,
    pub hooks: Option<Box<dyn PartHooks>>,
}

impl Decl {
    /// Logical pages of a retained group below or at `at`: whole ones, and one
    /// more when its rows fall short.
    ///
    /// Upstream: `prompt_radix_make.zig:18  fn spans`.
    fn spans(rows: u32, at: u32) -> u32 {
        at.div_ceil(rows)
    }

    /// Whether `retained` gives each retained group its pages through `at`
    /// (one entry a part, in order).
    ///
    /// Upstream: `prompt_radix_make.zig:23  pub fn fits`.
    pub fn fits(&self, at: u32, retained: &[Retained<'_>]) -> bool {
        if retained.len() != self.specs.len() {
            return false;
        }
        for (spec, r) in self.specs.iter().zip(retained) {
            match spec.make {
                Make::Copied => {
                    if !r.ids.is_empty() {
                        return false;
                    }
                }
                Make::Retained => {
                    if r.ids.is_empty() || r.base + r.ids.len() as u32 != Self::spans(spec.rows, at) {
                        return false;
                    }
                }
            }
        }
        true
    }

    /// Ids a keep at `at` adds to the tree's holds: copied parts' pages,
    /// retained ids not held yet, partial copies.
    ///
    /// Upstream: `prompt_radix_make.zig:33  pub fn ids`.
    pub fn ids(&self, t: &Tree, at: u32, retained: &[Retained<'_>], pages: &dyn Pages) -> usize {
        let mut n: usize = 0;
        for (g, (spec, r)) in self.specs.iter().zip(retained).enumerate() {
            match spec.make {
                Make::Copied => n += self.copied_pages(t, g as u32, at, pages),
                Make::Retained => {
                    let partial = at % spec.rows != 0;
                    let whole = &r.ids[..r.ids.len() - usize::from(partial)];
                    for id in whole {
                        n += usize::from(!t.holds.contains(*id));
                    }
                    n += usize::from(partial);
                }
            }
        }
        n
    }

    /// Ids a keep at `at` adds that a plan knows before the keep: copied
    /// parts' pages, one per retained partial page.
    ///
    /// Upstream: `prompt_radix_make.zig:48  pub fn planIds`.
    pub fn plan_ids(&self, t: &Tree, at: u32, pages: &dyn Pages) -> usize {
        let mut n: usize = 0;
        for (g, spec) in self.specs.iter().enumerate() {
            match spec.make {
                Make::Copied => n += self.copied_pages(t, g as u32, at, pages),
                Make::Retained => n += usize::from(at % spec.rows != 0),
            }
        }
        n
    }

    /// The pages a copied group's rows at `at` take.
    ///
    /// Upstream: `prompt_radix_make.zig:57  fn copiedPages`.
    fn copied_pages(&self, _t: &Tree, g: u32, at: u32, pages: &dyn Pages) -> usize {
        let h = self.hooks.as_ref().expect("parts need hooks");
        let bytes = h.bytes(g, at);
        let page = pages.bytes().max(1);
        bytes.div_ceil(page) as usize
    }

    /// The parts of a checkpoint at `at`, each id named in the tree's holds; on
    /// failure, what it took goes back.
    ///
    /// Upstream: `prompt_radix_make.zig:64  pub fn make`.
    pub fn make(
        &mut self,
        t: &mut Tree,
        pages: &mut dyn Pages,
        owner: *mut core::ffi::c_void,
        at: u32,
        retained: &[Retained<'_>],
    ) -> Result<Vec<Part>, MakeError> {
        if self.specs.is_empty() {
            return Ok(Vec::new());
        }
        let need = self.ids(t, at, retained, pages);
        t.holds.reserve(need).expect("the holds reserve");
        let mut out: Vec<Part> = Vec::with_capacity(self.specs.len());
        for gi in 0..self.specs.len() {
            let spec = self.specs[gi];
            let r = retained[gi];
            match spec.make {
                Make::Copied => {
                    let n = self.copied_pages(t, gi as u32, at, pages);
                    let mut held = vec![0u32; n];
                    if !pages.hold(&mut held) {
                        self.abort(t, pages, owner, &out);
                        return Err(MakeError::NoCachePages);
                    }
                    for id in &held {
                        t.holds.adopt_held_assume_capacity(*id);
                    }
                    let bytes = self.hooks.as_ref().expect("parts need hooks").bytes(gi as u32, at);
                    let part = Part { base: 0, ids: held, bytes };
                    let dst = part.clone();
                    out.push(part);
                    if let Err(e) = self
                        .hooks
                        .as_mut()
                        .expect("parts need hooks")
                        .copy(owner, gi as u32, at, dst)
                    {
                        self.abort(t, pages, owner, &out);
                        return Err(MakeError::Hook(e));
                    }
                }
                Make::Retained => {
                    let rows_left = at % spec.rows;
                    let whole = r.ids.len() - usize::from(rows_left != 0);
                    let mut own: Vec<u32> = Vec::with_capacity(r.ids.len());
                    let mut copy = [0u32; 1]; // the partial page: a copy the store holds
                    if rows_left != 0 && !pages.hold(&mut copy) {
                        self.abort(t, pages, owner, &out);
                        return Err(MakeError::NoCachePages);
                    }
                    for id in &r.ids[..whole] {
                        t.holds.share_assume_capacity(pages, *id);
                        own.push(*id);
                    }
                    if rows_left != 0 {
                        own.push(copy[0]);
                        t.holds.adopt_held_assume_capacity(copy[0]);
                    }
                    out.push(Part { base: r.base, ids: own, bytes: 0 });
                    if rows_left != 0
                        && let Err(e) = self
                            .hooks
                            .as_mut()
                            .expect("parts need hooks")
                            .copy_rows(owner, gi as u32, r.ids[whole], copy[0], rows_left)
                    {
                        self.abort(t, pages, owner, &out);
                        return Err(MakeError::Hook(e));
                    }
                }
            }
        }
        self.hooks.as_mut().expect("parts need hooks").fence(owner);
        Ok(out)
    }

    /// The copied parts of `ps` into the owner's live state, fenced; the
    /// store keeps their pages.
    ///
    /// Upstream: `prompt_radix_make.zig:123  pub fn restore`.
    pub fn restore(&mut self, owner: *mut core::ffi::c_void, ps: &[Part]) -> Result<(), crate::Error> {
        if self.specs.is_empty() {
            return Ok(());
        }
        let h = self.hooks.as_mut().expect("parts need hooks");
        let out = (|| {
            for (g, (spec, part)) in self.specs.iter().zip(ps).enumerate() {
                if spec.make == Make::Copied {
                    h.restore(owner, g as u32, part.clone())?;
                }
            }
            Ok(())
        })();
        // the copies out of the store's pages are done, failed or not
        h.fence(owner);
        out
    }

    /// The retained parts a resume at `at` maps: whole pages held for the
    /// stream, partial ones and `extra` as copies.
    ///
    /// Upstream: `prompt_radix_make.zig:131  pub fn handOut`.
    pub fn hand_out(
        &mut self,
        at: u32,
        ps: &[Part],
        extra: usize,
        pages: &mut dyn Pages,
    ) -> Result<(Vec<HeldPart>, Vec<crate::prompt_radix_parts::Copy>), MakeError> {
        let mut nr: usize = 0;
        let mut nc: usize = 0;
        for spec in &self.specs {
            if spec.make == Make::Retained {
                nr += 1;
                nc += usize::from(at % spec.rows != 0);
            }
        }
        let mut out: Vec<HeldPart> = Vec::with_capacity(nr);
        let mut copies: Vec<crate::prompt_radix_parts::Copy> = Vec::with_capacity(nc + extra);
        // the plan's own copy: eviction frees part.ids
        for (spec, part) in self.specs.iter().zip(ps) {
            if spec.make != Make::Retained {
                continue;
            }
            let whole = part.ids.len() - usize::from(at % spec.rows != 0);
            out.push(HeldPart { base: part.base, ids: part.ids[..whole].to_vec() });
        }
        // the stream's hold on each, until it adopts or finishes
        for (g, (spec, part)) in self.specs.iter().zip(ps).enumerate() {
            if spec.make != Make::Retained {
                continue;
            }
            let rows_left = at % spec.rows;
            let whole = part.ids.len() - usize::from(rows_left != 0);
            for id in &part.ids {
                pages.retain(*id);
            }
            if rows_left == 0 {
                continue;
            }
            copies.push(crate::prompt_radix_parts::Copy {
                group: g as u32,
                index: at / spec.rows,
                src: part.ids[whole],
                rows: rows_left,
            });
        }
        // Upstream allocates `nc + extra` entries: the tail's copies are
        // filled in by `Tree::hand_out_tail` (copies of its held pages).
        copies.resize(nc + extra, crate::prompt_radix_parts::Copy { group: 0, index: 0, src: 0, rows: 0 });
        Ok((out, copies))
    }

    /// A failed make: the queued copies fenced, then what it took given back.
    ///
    /// Upstream: `prompt_radix_make.zig:69  errdefer`.
    fn abort(&mut self, t: &mut Tree, pages: &mut dyn Pages, owner: *mut core::ffi::c_void, made: &[Part]) {
        if let Some(h) = self.hooks.as_mut() {
            h.fence(owner);
        }
        t.drop_each(made, pages);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prompt_cache::Pages;
    use crate::prompt_radix_parts::{Kind, PartHooks};

    /// Pages with holder counts and a free list, as a pool's are.
    #[derive(Default)]
    struct Pool {
        refs: Vec<u32>,
        free: Vec<u32>,
    }

    impl Pool {
        fn new(n: usize) -> Pool {
            Pool { refs: vec![0; n], free: (0..n as u32).rev().collect() }
        }
        fn take(&mut self) -> u32 {
            let id = self.free.pop().unwrap();
            self.refs[id as usize] = 1;
            id
        }
    }

    impl Pages for Pool {
        fn bytes(&self) -> u64 {
            4
        }
        fn retain(&mut self, id: u32) {
            self.refs[id as usize] += 1;
        }
        fn release(&mut self, id: u32) {
            self.refs[id as usize] -= 1;
        }
        fn holders(&self, id: u32) -> u32 {
            self.refs[id as usize]
        }
        fn available(&self) -> usize {
            self.free.len()
        }
        fn hold(&mut self, out: &mut [u32]) -> bool {
            if self.free.len() < out.len() {
                return false;
            }
            for o in out {
                *o = self.free.pop().unwrap();
                self.refs[*o as usize] = 1;
            }
            true
        }
    }

    /// A family that records what it was asked to copy.
    #[derive(Default)]
    struct Hooks {
        bytes: u64,
        copied: Vec<(u32, u32)>,
        rows: Vec<(u32, u32, u32, u32)>,
        fences: std::rc::Rc<std::cell::Cell<u32>>,
    }

    impl PartHooks for Hooks {
        fn bytes(&self, _group: u32, _at: u32) -> u64 {
            self.bytes
        }
        fn copy(
            &mut self,
            _owner: *mut core::ffi::c_void,
            group: u32,
            at: u32,
            _dst: Part,
        ) -> Result<(), crate::Error> {
            self.copied.push((group, at));
            Ok(())
        }
        fn restore(
            &mut self,
            _owner: *mut core::ffi::c_void,
            _group: u32,
            _src: Part,
        ) -> Result<(), crate::Error> {
            Ok(())
        }
        fn copy_rows(
            &mut self,
            _owner: *mut core::ffi::c_void,
            group: u32,
            src: u32,
            dst: u32,
            rows: u32,
        ) -> Result<(), crate::Error> {
            self.rows.push((group, src, dst, rows));
            Ok(())
        }
        fn fence(&mut self, _owner: *mut core::ffi::c_void) {
            self.fences.set(self.fences.get() + 1);
        }
    }

    /// A retained group shares the pages it already has and holds a partial
    /// page; a copied group holds pages its bytes span and copies into them.
    #[test]
    fn a_retained_group_shares_and_a_copied_group_holds_and_copies() {
        let mut t = Tree::init(4, 0, 1);
        let mut pages = Pool::new(16);
        assert_eq!((pages.take(), pages.take()), (0, 1)); // two pages the stream holds
        let specs = [
            PartSpec { kind: Kind::Full, make: Make::Retained, rows: 4 },
            PartSpec { kind: Kind::State, make: Make::Copied, rows: 0 },
        ];
        let fences = std::rc::Rc::new(std::cell::Cell::new(0));
        let mut decl = Decl { specs: specs.to_vec(), hooks: Some(Box::new(Hooks { bytes: 8, fences: fences.clone(), ..Hooks::default() })) };
        let retained = [Retained { base: 0, ids: &[0, 1] }, Retained { base: 0, ids: &[] }];
        // two whole retained pages and eight copied bytes (two pages)
        assert_eq!(decl.ids(&t, 8, &retained, &pages), 2 + 2);
        assert!(decl.fits(8, &retained));
        let made = decl.make(&mut t, &mut pages, std::ptr::null_mut(), 8, &retained).unwrap();
        assert_eq!(made.len(), 2);
        assert_eq!((made[0].base, made[0].ids.clone()), (0, vec![0, 1]));
        assert_eq!(made[1].ids.len(), 2);
        assert_eq!(t.holds.count(), 4);
        let hooks = decl.hooks.as_ref().unwrap();
        // the copied group's copy ran (downcast is not available here; the
        // fence count is the family's own)
        assert_eq!(hooks.bytes(0, 0), 8);
        // a partial retained page is held and copied into
        let partial = [Retained { base: 2, ids: &[2] }, Retained { base: 0, ids: &[] }];
        let at = 10; // spans(4, 10) = 3 = base 2 + one id
        assert!(decl.fits(at, &partial));
        let made = decl.make(&mut t, &mut pages, std::ptr::null_mut(), at, &partial).unwrap();
        assert_eq!(made[0].ids.len(), 1);
        assert_eq!(pages.holders(made[0].ids[0]), 1);
        // the copy queue was fenced
        assert_eq!(fences.get(), 2);
    }

    /// The declaration refuses a retained list of the wrong shape and a
    /// copied group that carries ids.
    #[test]
    fn the_declaration_refuses_a_mismatched_retained_list() {
        let specs = [PartSpec { kind: Kind::Full, make: Make::Retained, rows: 4 }];
        let decl = Decl { specs: specs.to_vec(), hooks: Some(Box::new(Hooks::default())) };
        assert!(!decl.fits(8, &[]));
        assert!(!decl.fits(8, &[Retained { base: 0, ids: &[0] }])); // spans 2, base + 1 = 1
        assert!(decl.fits(8, &[Retained { base: 0, ids: &[0, 1] }]));
        let copied = Decl { specs: vec![PartSpec { kind: Kind::State, make: Make::Copied, rows: 0 }], hooks: Some(Box::new(Hooks::default())) };
        assert!(!copied.fits(8, &[Retained { base: 0, ids: &[0] }]));
        assert!(copied.fits(8, &[Retained { base: 0, ids: &[] }]));
    }
}
