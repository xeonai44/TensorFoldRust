//! The loader's initialized prefix owns every successful acquisition
//! until construction returns.
//!
//! Port of `zig/src/families/flashnext/load_prefix.zig` (5 lines).

/// A resource with a deinit the prefix owns until the construction returns.
pub trait Prefix {
    type Error;
    fn deinit(&mut self);
}

/// Run `construct` over `run`, de-initing the run if it fails
/// (upstream load_prefix.zig:3 build).
pub fn build<R: Prefix, T, C>(
    run: &mut R,
    context: C,
    construct: impl FnOnce(C, &mut R) -> Result<T, R::Error>,
) -> Result<T, R::Error> {
    match construct(context, run) {
        Ok(value) => Ok(value),
        Err(e) => {
            run.deinit();
            Err(e)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct R {
        freed: usize,
    }

    impl Prefix for R {
        type Error = &'static str;
        fn deinit(&mut self) {
            self.freed += 1;
        }
    }

    #[test]
    fn a_failed_construction_frees_the_prefix_and_a_success_keeps_it() {
        let mut run = R { freed: 0 };
        let ok: Result<u8, &'static str> = build(&mut run, 2u8, |ctx, _| Ok(ctx));
        assert_eq!(ok, Ok(2));
        assert_eq!(run.freed, 0);
        let bad: Result<u8, &'static str> = build(&mut run, 2u8, |_, _| Err("no"));
        assert_eq!(bad, Err("no"));
        assert_eq!(run.freed, 1);
    }
}
