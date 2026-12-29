//! Own a newly loaded model across the fallible post-load transformation.
//!
//! Port of `zig/src/families/glm/cuda_load_owner.zig` (47 lines). `finish`
//! (`:3`) and its inline failure/retry walk (`:30`) are host-portable and
//! ported here; `drain` (`:45`) wraps `cuda.completion.drain` over a
//! `cuda.Stream` and driver, which remains device-bound until the GLM CUDA
//! engine and completion layer are ported.

/// The release operation `finish` runs when the transformation fails
/// (upstream `loaded.deinit()` at `cuda_load_owner.zig:5`).
pub trait Deinit {
    fn deinit(&mut self);
}

/// Own a newly loaded model across a fallible post-load transformation:
/// a transform error releases the loaded weights before returning it
/// (upstream `errdefer w.deinit()` at `cuda_load_owner.zig:5`).
///
/// Upstream's `anytype` context/transform pair becomes a generic context
/// reference and a closure returning `Result<(), E>`, the only return shape
/// whose error arm fires `errdefer`. Rust's value moves replace Zig's
/// `var w = loaded; return w`.
pub fn finish<W, Ctx, E, F>(loaded: W, ctx: &mut Ctx, transform: F) -> Result<W, E>
where
    W: Deinit,
    F: FnOnce(&mut Ctx, &mut W) -> Result<(), E>,
{
    let mut w = loaded;
    if let Err(err) = transform(ctx, &mut w) {
        w.deinit();
        return Err(err);
    }
    Ok(w)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;
    use std::rc::Rc;

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum TransformError {
        OutOfMemory,
        EnqueueFailed,
        SyncFailed,
    }

    #[derive(Debug)]
    struct Fake {
        live: Cell<usize>,
        queued: Cell<bool>,
        drained: Cell<bool>,
        phase: usize,
    }

    struct Ctx<'a>(&'a Fake);

    struct Weights {
        f: Rc<Fake>,
    }

    impl Deinit for Weights {
        fn deinit(&mut self) {
            // Upstream's assertion (`cuda_load_owner.zig:17`): queued device
            // work must have been drained before scratch is released.
            assert!(!self.f.queued.get() || self.f.drained.get());
            self.f.live.set(self.f.live.get() - 1);
        }
    }

    fn transform(ctx: &mut Ctx<'_>, _: &mut Weights) -> Result<(), TransformError> {
        let f = ctx.0;
        if f.phase == 0 {
            return Err(TransformError::OutOfMemory);
        }
        f.queued.set(true);
        // The real tiler drains its stream, or terminates on an unrecoverable
        // context, before releasing scratch (the Zig `defer` at `:24` becomes
        // this pre-return drain).
        let result = match f.phase {
            1 => Err(TransformError::EnqueueFailed),
            2 => Err(TransformError::SyncFailed),
            _ => Ok(()),
        };
        f.drained.set(true);
        result
    }

    fn fake(phase: usize) -> Rc<Fake> {
        Rc::new(Fake {
            live: Cell::new(1),
            queued: Cell::new(false),
            drained: Cell::new(false),
            phase,
        })
    }

    /// Mirrors `cuda_load_owner.zig:30`: loaded weights are freed after a
    /// tiling failure at allocation, enqueue or wait, and a retry succeeds.
    #[test]
    fn loaded_weights_are_freed_after_a_tiling_failure_at_allocation_enqueue_or_wait_and_a_retry_succeeds()
     {
        for phase in 0..3 {
            let f = fake(phase);
            let mut ctx = Ctx(&f);
            let result = finish(Weights { f: Rc::clone(&f) }, &mut ctx, transform);
            let expected = match phase {
                0 => TransformError::OutOfMemory,
                1 => TransformError::EnqueueFailed,
                _ => TransformError::SyncFailed,
            };
            match result {
                Ok(_) => panic!("phase {phase} must fail"),
                Err(err) => assert_eq!(expected, err),
            }
            assert_eq!(0, f.live.get());

            let retry = fake(3);
            let mut ctx = Ctx(&retry);
            let mut w = finish(
                Weights {
                    f: Rc::clone(&retry),
                },
                &mut ctx,
                transform,
            )
            .unwrap();
            assert_eq!(1, retry.live.get());
            w.deinit();
            assert_eq!(0, retry.live.get());
        }
    }

    /// A successful transformation returns the still-live owner untouched;
    /// its later release is the caller's operation.
    #[test]
    fn a_successful_transform_keeps_the_loaded_weights_live_until_their_owner_releases_them() {
        let f = fake(3);
        let mut ctx = Ctx(&f);
        let mut w = finish(Weights { f: Rc::clone(&f) }, &mut ctx, transform).unwrap();
        assert_eq!(1, f.live.get());
        assert!(f.queued.get() && f.drained.get());
        w.deinit();
        assert_eq!(0, f.live.get());
    }
}
