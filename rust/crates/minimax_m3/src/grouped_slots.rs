//! The grouped expert pipelines' slots: made in order, and on an error only
//! the slots made are released, once each.
//!
//! Port of `zig/src/families/minimax_m3/grouped_slots.zig` (77 lines).

/// The kernels for slots 0, 1 and 2: 3, 4 and 8 bits (experts.metal).
pub const NAMES: [&str; 3] = [
    "mm_experts_grouped_q3",
    "mm_experts_grouped_q4",
    "mm_experts_grouped_q8",
];

/// Slots in use: Q3 and Q4 always, Q8 only with the TF_MINIMAX_Q8_GROUPED
/// opt-in.
///
/// Upstream: `grouped_slots.zig:8  pub fn count`.
pub fn count(q8: bool) -> usize {
    if q8 { 3 } else { 2 }
}

/// Makes the slots in order; a failed make drops the slots made (once each)
/// and leaves the rest unmade.
///
/// Upstream: `grouped_slots.zig:13  pub fn create`. Upstream's `errdefer`
/// release is the partially built vector's drop.
///
/// # Errors
/// The maker's own.
pub fn create<P, E>(q8: bool, mut make: impl FnMut(&str) -> Result<P, E>) -> Result<Vec<P>, E> {
    let mut made = Vec::with_capacity(count(q8));
    for &name in &NAMES[..count(q8)] {
        made.push(make(name)?);
    }
    Ok(made)
}

/// Releases what [`create`] made (Rust's `Drop` is upstream's `deinit`).
///
/// Upstream: `grouped_slots.zig:23  pub fn release`.
pub fn release<P>(slots: Vec<P>) {
    drop(slots);
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;
    use std::rc::Rc;

    #[derive(Default)]
    struct Counts {
        made: [u32; 3],
        freed: [u32; 3],
        stray: u32,
    }

    /// A pipeline that records its release; `slot` None stands for a slot
    /// never made.
    struct Fake {
        counts: Rc<RefCell<Counts>>,
        slot: Option<usize>,
    }

    impl Drop for Fake {
        fn drop(&mut self) {
            let mut c = self.counts.borrow_mut();
            match self.slot {
                Some(s) => c.freed[s] += 1,
                None => c.stray += 1,
            }
        }
    }

    struct Maker {
        counts: Rc<RefCell<Counts>>,
        fail_at: Option<usize>,
    }

    impl Maker {
        fn make(&mut self, name: &str) -> Result<Fake, &'static str> {
            let s = NAMES
                .iter()
                .position(|&n| n == name)
                .expect("a known kernel name");
            if self.fail_at == Some(s) {
                return Err("PipelineFailed");
            }
            self.counts.borrow_mut().made[s] += 1;
            Ok(Fake {
                counts: self.counts.clone(),
                slot: Some(s),
            })
        }
    }

    /// Mirrors grouped_slots.zig:51: a failed make releases each made slot once
    /// and never an unmade one.
    #[test]
    fn a_failed_make_releases_each_made_slot_once() {
        for q8 in [false, true] {
            for fail in 0..count(q8) {
                let counts = Rc::new(RefCell::new(Counts::default()));
                let mut maker = Maker {
                    counts: counts.clone(),
                    fail_at: Some(fail),
                };
                assert_eq!(
                    create(q8, |n| maker.make(n)).map(|_| ()),
                    Err("PipelineFailed")
                );
                let c = counts.borrow();
                for s in 0..3 {
                    assert_eq!(c.made[s], u32::from(s < fail));
                    assert_eq!(c.freed[s], c.made[s]);
                }
                assert_eq!(c.stray, 0);
            }
        }
    }

    /// Mirrors grouped_slots.zig:66: Q8 is made only with the opt-in, and
    /// release frees exactly what was made.
    #[test]
    fn q8_is_made_only_with_the_opt_in_and_release_frees_it() {
        for q8 in [false, true] {
            let counts = Rc::new(RefCell::new(Counts::default()));
            let mut maker = Maker {
                counts: counts.clone(),
                fail_at: None,
            };
            let slots = create(q8, |n| maker.make(n)).expect("the slots");
            {
                let c = counts.borrow();
                assert_eq!(c.made[2], u32::from(q8));
                assert_eq!(c.freed, [0, 0, 0]);
            }
            release(slots);
            let c = counts.borrow();
            assert_eq!(c.made, c.freed);
            assert_eq!(c.stray, 0);
        }
    }
}
