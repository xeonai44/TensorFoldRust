//! One partial constructor owner drains before freeing children, their
//! registry and their module parents.
//!
//! Port of `zig/src/families/qwen3_5/cuda_train_init.zig` (27 lines). Zig's
//! `Partial(T)` reaches a `Trainer`'s fields through `@field` reflection and
//! destroys the allocation with `gpa.destroy`; safe Rust cannot partially
//! destroy fields behind a raw pointer, so [`PartialTarget`] names each
//! cleanup phase and [`Partial`] drives them in the exact upstream order,
//! dropping the boxed owner last (the same point as `gpa.destroy(t)`).
//!
//! The upstream checks in `cuda_train_init_test.zig` (209 lines) and the
//! three `cuda_train.zig:557`/`:560`/`:564` constructor walks are device
//! recovery tests over a fake CUDA driver, child-process `_exit` sentinels
//! and a poisoned-allocation list. The host-portable part — which acquired
//! fields are released, and in which order, after a partial construction —
//! is exercised here with a recording target; the fake driver, `fork` and
//! pending-work exit sentinels remain blocked until the CUDA trainer exists.

/// The cleanup phases a partially built owner exposes during constructor
/// unwind (upstream `Partial.deinit`, `cuda_train_init.zig:9`).
///
/// Implementations should make already-released fields inert (or store them
/// in `Option`): the boxed owner's `Drop` still runs after these phases,
/// just as `gpa.destroy(t)` frees the container after its children.
pub trait PartialTarget {
    /// `t.drain()` (`cuda_train_init.zig:12`): finish accepted device work
    /// before releasing any owner it may still write.
    fn drain(&mut self);

    /// One acquired mapped field in upstream order (`:13-14`): host, ys,
    /// delta, push, tails.
    fn deinit_mapped(&mut self, index: usize);

    /// `for (t.owned.items) |*buffer| buffer.free()` (`:15`).
    fn free_owned_buffers(&mut self);

    /// `t.owned.deinit(gpa)` (`:16`): free the owned-buffer list after its
    /// elements.
    fn deinit_owned_list(&mut self);

    /// One acquired sequence state, `t.states[0..p.states]` (`:17`).
    fn deinit_state(&mut self, index: usize);

    /// `gpa.free(t.full)`, `light`, `w`, `resid` (`:18-21`).
    fn free_root_buffers(&mut self);

    /// `if (p.gk) t.gk.deinit()` (`:22`).
    fn deinit_gk(&mut self);

    /// `if (p.k) t.k.deinit()` (`:23`).
    fn deinit_k(&mut self);
}

/// The mapped fields `Partial.deinit` walks (`cuda_train_init.zig:13`).
pub const MAPPED_FIELDS: usize = 5;

/// The unwind guard upstream spells `Partial(T)` (`cuda_train_init.zig:2`).
///
/// `T` is boxed because upstream owns `t` from `gpa.create` through
/// `gpa.destroy`; on cleanup or drop, the phases run first and the box's
/// drop is the final destroy. A successful constructor calls
/// [`Partial::commit`] to disarm the guard and recover the owner.
pub struct Partial<T: PartialTarget> {
    target: Option<Box<T>>,
    k: bool,
    gk: bool,
    states: usize,
    mapped: usize,
}

impl<T: PartialTarget> Partial<T> {
    /// Start owning a freshly created owner (`var partial: Partial(T) = .{ .t = t }`).
    pub fn new(target: Box<T>) -> Partial<T> {
        Partial {
            target: Some(target),
            k: false,
            gk: false,
            states: 0,
            mapped: 0,
        }
    }

    /// `partial.k = true` (`cuda_train_init.zig:44`).
    pub fn arm_k(&mut self) {
        self.k = true;
    }

    /// `partial.gk = true` (`cuda_train_init.zig:46`).
    pub fn arm_gk(&mut self) {
        self.gk = true;
    }

    /// One state was constructed (`partial.states += 1`, `:47-48`).
    pub fn add_state(&mut self) {
        self.states += 1;
    }

    /// One mapped field was constructed (`partial.mapped += 1`, `:60-61`).
    pub fn add_mapped(&mut self) {
        self.mapped = (self.mapped + 1).min(MAPPED_FIELDS);
    }

    /// How many states the guard will release.
    pub fn states(&self) -> usize {
        self.states
    }

    /// How many mapped fields the guard will release.
    pub fn mapped(&self) -> usize {
        self.mapped
    }

    /// The exact cleanup order of `Partial.deinit` (`cuda_train_init.zig:9-25`).
    fn cleanup(&mut self) {
        if let Some(t) = self.target.as_mut() {
            t.drain();
            for i in 0..self.mapped.min(MAPPED_FIELDS) {
                t.deinit_mapped(i);
            }
            t.free_owned_buffers();
            t.deinit_owned_list();
            for i in 0..self.states {
                t.deinit_state(i);
            }
            t.free_root_buffers();
            if self.gk {
                t.deinit_gk();
            }
            if self.k {
                t.deinit_k();
            }
        }
        // The equivalent of `gpa.destroy(t)`: the box is dropped after its
        // children, registry and module parents are gone.
        self.target = None;
    }

    /// Unwind a failed construction (`errdefer partial.deinit()`). Consuming
    /// `self` mirrors upstream's single `errdefer` call; the guard's `Drop`
    /// becomes a no-op afterwards.
    pub fn deinit(mut self) {
        self.cleanup();
    }

    /// Disarm the unwind guard and return the completed owner (`return t`).
    pub fn commit(mut self) -> Box<T> {
        self.target
            .take()
            .expect("the guard owns the owner until commit")
    }
}

impl<T: PartialTarget> Drop for Partial<T> {
    /// A safe Rust constructor's early `?` return runs the same unwind as
    /// the explicit `errdefer partial.deinit()`.
    fn drop(&mut self) {
        self.cleanup();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;
    use std::rc::Rc;

    #[derive(Debug, Default)]
    struct Log {
        events: Vec<String>,
    }

    struct Fake {
        log: Rc<RefCell<Log>>,
        acquired_mapped: usize,
        acquired_states: usize,
        owned_buffers: usize,
    }

    impl Fake {
        fn record(&self, event: impl Into<String>) {
            self.log.borrow_mut().events.push(event.into());
        }
    }

    impl PartialTarget for Fake {
        fn drain(&mut self) {
            self.record("drain");
        }

        fn deinit_mapped(&mut self, index: usize) {
            assert!(
                index < self.acquired_mapped,
                "unacquired mapped field {index}"
            );
            self.record(format!("mapped:{index}"));
        }

        fn free_owned_buffers(&mut self) {
            for i in 0..self.owned_buffers {
                self.record(format!("owned_free:{i}"));
            }
        }

        fn deinit_owned_list(&mut self) {
            self.record("owned_list");
        }

        fn deinit_state(&mut self, index: usize) {
            assert!(index < self.acquired_states, "unacquired state {index}");
            self.record(format!("state:{index}"));
        }

        fn free_root_buffers(&mut self) {
            self.record("root_buffers");
        }

        fn deinit_gk(&mut self) {
            self.record("gk");
        }

        fn deinit_k(&mut self) {
            self.record("k");
        }
    }

    impl Drop for Fake {
        fn drop(&mut self) {
            self.record("destroy");
        }
    }

    fn fake(
        log: &Rc<RefCell<Log>>,
        mapped: usize,
        states: usize,
        owned_buffers: usize,
    ) -> Box<Fake> {
        Box::new(Fake {
            log: Rc::clone(log),
            acquired_mapped: mapped,
            acquired_states: states,
            owned_buffers,
        })
    }

    fn events(log: &Rc<RefCell<Log>>) -> Vec<String> {
        log.borrow().events.clone()
    }

    /// The host-portable core of `cuda_train_init.zig:9` and the
    /// `cuda_train.zig:560` failure walk: every acquired child, mapped
    /// field, state, root slice and module parent is released in order, and
    /// the owner is destroyed last.
    #[test]
    fn partial_unwind_releases_children_registry_and_modules_in_upstream_order() {
        let log = Rc::new(RefCell::new(Log::default()));
        let mut partial = Partial::new(fake(&log, 5, 3, 2));
        partial.arm_k();
        partial.arm_gk();
        for _ in 0..MAPPED_FIELDS {
            partial.add_mapped();
        }
        for _ in 0..3 {
            partial.add_state();
        }
        assert_eq!(5, partial.mapped());
        assert_eq!(3, partial.states());
        partial.deinit();
        assert_eq!(
            vec![
                "drain",
                "mapped:0",
                "mapped:1",
                "mapped:2",
                "mapped:3",
                "mapped:4",
                "owned_free:0",
                "owned_free:1",
                "owned_list",
                "state:0",
                "state:1",
                "state:2",
                "root_buffers",
                "gk",
                "k",
                "destroy",
            ],
            events(&log)
        );
    }

    /// A construction that failed before arming the modes, acquiring only
    /// some mapped fields/states and no owned buffers frees only what it
    /// owns (`cuda_train_init.zig:14`, `:17`, `:22-23`).
    #[test]
    fn partial_unwind_skips_unacquired_mapped_fields_states_and_guards() {
        let log = Rc::new(RefCell::new(Log::default()));
        let mut partial = Partial::new(fake(&log, 2, 1, 0));
        partial.add_mapped();
        partial.add_mapped();
        partial.add_state();
        partial.deinit();
        assert_eq!(
            vec![
                "drain",
                "mapped:0",
                "mapped:1",
                "owned_list",
                "state:0",
                "root_buffers",
                "destroy",
            ],
            events(&log)
        );

        // all five mapped fields are armed once, but never more than the
        // upstream five-field tuple (`cuda_train_init.zig:13`)
        let log = Rc::new(RefCell::new(Log::default()));
        let minimal = Partial::new(fake(&log, 0, 0, 0));
        drop(minimal);
        assert_eq!(
            vec!["drain", "owned_list", "root_buffers", "destroy"],
            events(&log)
        );
    }

    /// The accepted constructor path disarms cleanup and returns the owner;
    /// dropping that owner destroys it without unwinding its children
    /// (`return t`, `cuda_train_init.zig:25`).
    #[test]
    fn partial_commit_disarms_the_unwind_and_returns_the_owner() {
        let log = Rc::new(RefCell::new(Log::default()));
        let mut partial = Partial::new(fake(&log, 0, 0, 1));
        partial.arm_k();
        partial.arm_gk();
        partial.add_mapped();
        partial.add_state();
        let owner = partial.commit();
        assert!(events(&log).is_empty());
        drop(owner);
        assert_eq!(vec!["destroy"], events(&log));
    }

    /// `Partial.deinit` called explicitly by `errdefer`, followed by the
    /// guard's drop, cleans exactly once; an implicit drop on early return
    /// performs the same unwind.
    #[test]
    fn partial_explicit_deinit_and_drop_clean_up_once() {
        let log = Rc::new(RefCell::new(Log::default()));
        let mut partial = Partial::new(fake(&log, 1, 1, 1));
        partial.arm_k();
        partial.add_mapped();
        partial.add_state();
        partial.deinit();
        assert_eq!(
            vec![
                "drain",
                "mapped:0",
                "owned_free:0",
                "owned_list",
                "state:0",
                "root_buffers",
                "k",
                "destroy",
            ],
            events(&log)
        );

        let log = Rc::new(RefCell::new(Log::default()));
        let mut partial = Partial::new(fake(&log, 0, 0, 0));
        partial.arm_gk();
        drop(partial); // the safe equivalent of a `?` early return
        assert_eq!(
            vec!["drain", "owned_list", "root_buffers", "gk", "destroy"],
            events(&log)
        );
    }
}
