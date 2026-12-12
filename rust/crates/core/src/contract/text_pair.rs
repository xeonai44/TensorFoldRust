//! Two allocated launch texts made in order: both come back, or neither is
//! kept.
//!
//! Port of `zig/src/core/contract/text_pair.zig` (40 lines). Rust's ownership
//! is upstream's `errdefer`: if the second make fails, the first text is
//! dropped before the error returns.

/// Makes the pair in order (upstream's `anytype` maker).
pub trait Pair {
    /// One allocated text.
    type Text;
    /// The maker's refusal.
    type Error;

    fn first(&self) -> Result<Self::Text, Self::Error>;
    fn second(&self) -> Result<Self::Text, Self::Error>;
}

/// `make.first()` then `make.second()`; a second that fails drops the first
/// before the error returns.
///
/// Upstream: `text_pair.zig:5  pub fn textPair`.
///
/// # Errors
/// The maker's own.
pub fn text_pair<P: Pair>(make: &P) -> Result<[P::Text; 2], P::Error> {
    let first = make.first()?;
    Ok([first, make.second()?])
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;
    use std::rc::Rc;

    struct Two;

    impl Pair for Two {
        type Text = String;
        type Error = &'static str;
        fn first(&self) -> Result<String, &'static str> {
            Ok("this GPU's text".to_string())
        }
        fn second(&self) -> Result<String, &'static str> {
            Ok("the pre-M5 text".to_string())
        }
    }

    /// The drop-counting stand-in for the allocator's accounting.
    struct Made(Rc<Cell<usize>>);

    impl Drop for Made {
        fn drop(&mut self) {
            self.0.set(self.0.get() + 1);
        }
    }

    struct Failing {
        fail_second: bool,
        dropped: Rc<Cell<usize>>,
    }

    impl Pair for Failing {
        type Text = Made;
        type Error = &'static str;
        fn first(&self) -> Result<Made, &'static str> {
            Ok(Made(self.dropped.clone()))
        }
        fn second(&self) -> Result<Made, &'static str> {
            if self.fail_second {
                Err("OutOfMemory")
            } else {
                Ok(Made(self.dropped.clone()))
            }
        }
    }

    /// Mirrors text_pair.zig:21: a failed first or second expansion leaves no
    /// text allocated. (Rust allocation failure aborts, so the release is
    /// pinned with a drop counter.)
    #[test]
    fn a_failed_second_releases_the_first() {
        let pair = text_pair(&Two).expect("both texts");
        assert_eq!(pair[0], "this GPU's text");
        assert_eq!(pair[1], "the pre-M5 text");

        let dropped = Rc::new(Cell::new(0));
        let fail = Failing {
            fail_second: true,
            dropped: dropped.clone(),
        };
        assert_eq!(text_pair(&fail).err(), Some("OutOfMemory"));
        assert_eq!(dropped.get(), 1, "the first text is freed");

        let ok = Failing {
            fail_second: false,
            dropped: dropped.clone(),
        };
        let pair = text_pair(&ok).expect("both texts");
        assert_eq!(dropped.get(), 1);
        drop(pair);
        assert_eq!(dropped.get(), 3);
    }
}
