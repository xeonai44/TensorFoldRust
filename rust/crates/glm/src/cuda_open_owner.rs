//! Own the image tower and feature buffers across every fallible post-image
//! startup phase.
//!
//! Port of `zig/src/families/glm/cuda_open_owner.zig` (8 lines). Safe Rust
//! cannot inspect an arbitrary `anytype` engine's optional `images` field;
//! [`OwnedImages`] exposes the take-and-clear operation and [`finish`] runs
//! the upstream `errdefer` cleanup when `after` returns an error. The GLM
//! CUDA native-open engine (`cuda_native.zig:284`) is unported, so engine
//! wiring stays a gap; the ownership rule is host-tested here.

/// An image tower/buffer owner released when startup fails after the image
/// phase (upstream `v.deinit()` at `cuda_open_owner.zig:5`).
pub trait ImageOwner {
    fn deinit(&mut self);
}

/// The engine fields `finish` reads and clears (`e.images` at
/// `cuda_open_owner.zig:3`).
pub trait OwnedImages {
    type Image: ImageOwner;

    /// Take the image owner and leave `None` in the engine field, as
    /// upstream's `e.images = null; v.deinit()` does.
    fn take_images(&mut self) -> Option<Self::Image>;
}

/// Run `after(args)`; if it fails, take the engine's image tower and release
/// it, leaving the field cleared, then return the original error (upstream
/// `errdefer` at `cuda_open_owner.zig:3-6`).
///
/// Labelled adaptation: upstream infers `after`'s return type and relies on
/// an error union for `errdefer`; the safe port requires `Result` so the
/// cleanup fires on exactly the error arm.
pub fn finish<E, A, T, R, F>(e: &mut E, args: A, after: F) -> Result<T, R>
where
    E: OwnedImages,
    F: FnOnce(A) -> Result<T, R>,
{
    match after(args) {
        Ok(value) => Ok(value),
        Err(err) => {
            if let Some(mut images) = e.take_images() {
                images.deinit();
            }
            Err(err)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;
    use std::rc::Rc;

    #[derive(Debug)]
    struct Log {
        events: Vec<&'static str>,
    }

    struct Images {
        log: Rc<RefCell<Log>>,
    }

    impl ImageOwner for Images {
        fn deinit(&mut self) {
            self.log.borrow_mut().events.push("images_deinit");
        }
    }

    impl Drop for Images {
        fn drop(&mut self) {
            self.log.borrow_mut().events.push("images_drop");
        }
    }

    struct Engine {
        images: Option<Images>,
    }

    impl OwnedImages for Engine {
        type Image = Images;

        fn take_images(&mut self) -> Option<Images> {
            self.images.take()
        }
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum OpenError {
        NoVisionTower,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    struct OpenArgs {
        rank0: bool,
    }

    /// A post-image startup failure clears `e.images` and releases the tower
    /// once, after `after` has finished (`cuda_open_owner.zig:3-6`).
    #[test]
    fn a_fallible_post_image_phase_releases_the_image_tower_and_clears_the_field() {
        let log = Rc::new(RefCell::new(Log { events: Vec::new() }));
        let mut e = Engine {
            images: Some(Images {
                log: Rc::clone(&log),
            }),
        };
        let result: Result<(), OpenError> = finish(&mut e, OpenArgs { rank0: true }, |a| {
            assert!(a.rank0);
            log.borrow_mut().events.push("after");
            Err(OpenError::NoVisionTower)
        });
        assert_eq!(Err(OpenError::NoVisionTower), result);
        assert!(e.images.is_none());
        assert_eq!(
            vec!["after", "images_deinit", "images_drop"],
            log.borrow().events
        );

        // A second failure sees no image tower and releases nothing twice.
        let again: Result<(), OpenError> = finish(&mut e, OpenArgs { rank0: false }, |_| {
            log.borrow_mut().events.push("after_again");
            Err(OpenError::NoVisionTower)
        });
        assert_eq!(Err(OpenError::NoVisionTower), again);
        assert_eq!(
            vec!["after", "images_deinit", "images_drop", "after_again",],
            log.borrow().events
        );
    }

    /// A successful post-image phase keeps the tower owned by the engine;
    /// the error path with no tower present is also harmless.
    #[test]
    fn a_successful_post_image_phase_leaves_the_image_tower_owned() {
        let log = Rc::new(RefCell::new(Log { events: Vec::new() }));
        let mut e = Engine {
            images: Some(Images {
                log: Rc::clone(&log),
            }),
        };
        let result: Result<u32, OpenError> = finish(&mut e, OpenArgs { rank0: true }, |a| {
            assert!(a.rank0);
            log.borrow_mut().events.push("after");
            Ok(7)
        });
        assert_eq!(Ok(7), result);
        assert!(e.images.is_some());
        assert_eq!(vec!["after"], log.borrow().events);
        drop(e);
        assert_eq!(vec!["after", "images_drop"], log.borrow().events);

        let mut empty = Engine { images: None };
        let failed: Result<(), OpenError> = finish(&mut empty, OpenArgs { rank0: false }, |_| {
            Err(OpenError::NoVisionTower)
        });
        assert_eq!(Err(OpenError::NoVisionTower), failed);
    }
}
