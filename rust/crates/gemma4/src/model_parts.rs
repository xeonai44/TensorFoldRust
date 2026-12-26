//! The late Model.load acquisitions, with GPU operations supplied by the
//! private boundary: pipelines, the sliding/global RoPE tables and their
//! inverse-frequency fill, unwinding every acquired handle on a failure.
//!
//! Port of `zig/src/families/gemma4/model_parts.zig` (11 lines) and its six
//! host walks (`model_parts_test.zig`). The real Metal Ops implementation is
//! device-bound.

/// The GPU operations the model's late load asks an owner for
/// (`model_parts.zig:2`'s comptime `Ops`). Handles are owned by the model's
/// fields once set; a failure releases every one already acquired.
pub trait Ops {
    type Error;
    type Handle;
    type Model;

    fn pipelines(ops: &mut Self, m: &mut Self::Model) -> Result<(), Self::Error>;
    fn release_pipelines(ops: &mut Self, m: &mut Self::Model);
    fn buffer(
        ops: &mut Self,
        m: &mut Self::Model,
        global: bool,
    ) -> Result<Self::Handle, Self::Error>;
    fn inverse(
        ops: &mut Self,
        m: &mut Self::Model,
        global: bool,
    ) -> Result<(), Self::Error>;
    fn deinit(ops: &mut Self, handle: Self::Handle);
    fn set_sliding(m: &mut Self::Model, handle: Self::Handle);
    fn set_global(m: &mut Self::Model, handle: Self::Handle);
    fn take_sliding(m: &mut Self::Model) -> Option<Self::Handle>;
    fn take_global(m: &mut Self::Model) -> Option<Self::Handle>;
}

/// Acquires the pipelines and both inverse-frequency tables, unwinding every
/// handle made if any step fails (model_parts.zig:2 `load`).
///
/// # Errors
/// The operations' own refusal from the first failing step.
pub fn load<O: Ops>(ops: &mut O, m: &mut O::Model) -> Result<(), O::Error> {
    let unwind = |ops: &mut O, m: &mut O::Model| {
        if let Some(h) = O::take_global(m) {
            O::deinit(ops, h);
        }
        if let Some(h) = O::take_sliding(m) {
            O::deinit(ops, h);
        }
        O::release_pipelines(ops, m);
    };
    if let Err(e) = O::pipelines(ops, m) {
        O::release_pipelines(ops, m);
        return Err(e);
    }
    let sliding = match O::buffer(ops, m, false) {
        Ok(h) => h,
        Err(e) => {
            O::release_pipelines(ops, m);
            return Err(e);
        }
    };
    O::set_sliding(m, sliding);
    let global = match O::buffer(ops, m, true) {
        Ok(h) => h,
        Err(e) => {
            unwind(ops, m);
            return Err(e);
        }
    };
    O::set_global(m, global);
    if let Err(e) = O::inverse(ops, m, false) {
        unwind(ops, m);
        return Err(e);
    }
    if let Err(e) = O::inverse(ops, m, true) {
        unwind(ops, m);
        return Err(e);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Failure {
        Injected,
    }

    /// The fake boundary of model_parts_test.zig:4, independently tracking
    /// the handles made, their released counts and the failing step.
    struct Fake {
        step: usize,
        fail: usize,
        made: usize,
        freed: Vec<usize>,
    }

    #[derive(Clone, Copy)]
    struct Handle {
        id: usize,
    }

    struct Model {
        mm: [Option<[Handle; 1]>; 3],
        inv_sliding: Option<Handle>,
        inv_global: Option<Handle>,
    }

    impl Model {
        fn new() -> Model {
            Model {
                mm: [None, None, None],
                inv_sliding: None,
                inv_global: None,
            }
        }
    }

    impl Ops for Fake {
        type Error = Failure;
        type Handle = Handle;
        type Model = Model;

        fn pipelines(ops: &mut Self, m: &mut Self::Model) -> Result<(), Failure> {
            for set in &mut m.mm {
                let handle = ops.acquire()?;
                *set = Some([handle]);
            }
            Ok(())
        }

        fn release_pipelines(ops: &mut Self, m: &mut Self::Model) {
            for set in &mut m.mm {
                if let Some(ps) = set.take() {
                    for h in ps {
                        Fake::deinit(ops, h);
                    }
                }
            }
        }

        fn buffer(
            ops: &mut Self,
            _m: &mut Self::Model,
            _global: bool,
        ) -> Result<Handle, Failure> {
            ops.acquire()
        }

        fn inverse(
            ops: &mut Self,
            _m: &mut Self::Model,
            _global: bool,
        ) -> Result<(), Failure> {
            ops.point()
        }

        fn deinit(ops: &mut Self, handle: Handle) {
            ops.freed[handle.id] += 1;
        }

        fn set_sliding(m: &mut Self::Model, handle: Handle) {
            m.inv_sliding = Some(handle);
        }

        fn set_global(m: &mut Self::Model, handle: Handle) {
            m.inv_global = Some(handle);
        }

        fn take_sliding(m: &mut Self::Model) -> Option<Handle> {
            m.inv_sliding.take()
        }

        fn take_global(m: &mut Self::Model) -> Option<Handle> {
            m.inv_global.take()
        }
    }

    impl Fake {
        fn new(fail: usize) -> Fake {
            Fake {
                step: 0,
                fail,
                made: 0,
                freed: vec![0; 8],
            }
        }

        fn point(&mut self) -> Result<(), Failure> {
            self.step += 1;
            if self.step == self.fail {
                return Err(Failure::Injected);
            }
            Ok(())
        }

        fn acquire(&mut self) -> Result<Handle, Failure> {
            self.point()?;
            let id = self.made;
            self.made += 1;
            Ok(Handle { id })
        }
    }

    fn boundary(fail: usize) {
        let mut ops = Fake::new(fail);
        let mut m = Model::new();
        let result = load(&mut ops, &mut m);
        let mut leaks = 0usize;
        for i in 0..ops.made {
            if ops.freed[i] == 0 {
                leaks += 1;
                ops.freed[i] += 1;
            }
        }
        assert_eq!(result, Err(Failure::Injected));
        assert_eq!(0, leaks);
        for &n in &ops.freed[..ops.made] {
            assert_eq!(1, n);
        }
    }

    /// Mirrors model_parts_test.zig:63: private pipeline failure has no
    /// published handle.
    #[test]
    fn private_pipeline_failure_has_no_published_handle() {
        boundary(1);
    }

    /// Mirrors model_parts_test.zig:66: sliding inverse allocation releases
    /// the private pipeline.
    #[test]
    fn sliding_inverse_allocation_releases_the_private_pipeline() {
        boundary(4);
    }

    /// Mirrors model_parts_test.zig:69: global inverse allocation releases
    /// the first table and private pipeline.
    #[test]
    fn global_inverse_allocation_releases_the_first_table_and_private_pipeline() {
        boundary(5);
    }

    /// Mirrors model_parts_test.zig:72: inverse operations unwind both tables
    /// and private pipeline.
    #[test]
    fn inverse_operations_unwind_both_tables_and_private_pipeline() {
        boundary(6);
        boundary(7);
    }

    /// Mirrors model_parts_test.zig:76: successful late load transfers all
    /// owners.
    #[test]
    fn successful_late_load_transfers_all_owners() {
        let mut ops = Fake::new(0);
        let mut m = Model::new();
        load(&mut ops, &mut m).unwrap();
        assert_eq!(5, ops.made);
        for &n in &ops.freed[..5] {
            assert_eq!(0, n);
        }
        let mut release = |h: Handle| {
            ops.freed[h.id] += 1;
        };
        for set in m.mm {
            for h in set.unwrap() {
                release(h);
            }
        }
        release(m.inv_sliding.take().unwrap());
        release(m.inv_global.take().unwrap());
        for &n in &ops.freed[..5] {
            assert_eq!(1, n);
        }
    }

    /// Mirrors model_parts_test.zig:91: later width pipeline failure releases
    /// all previously completed widths.
    #[test]
    fn later_width_pipeline_failure_releases_all_previously_completed_widths() {
        boundary(2);
        boundary(3);
    }
}
