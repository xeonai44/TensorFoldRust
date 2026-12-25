//! The shared image rows belong to one prompt at a time; another prompt can rebuild them when it resumes.
//!
//! Port of `zig/src/families/glm/prompt_images.zig` (23 lines). The backend
//! seam is a trait with an optional stream owner key (the upstream
//! `image_owner: ?*Stream` compared by pointer identity); the lanes host keys
//! by a safe stream id.

use tensorfold_lanes::stream::Image;

/// The images (in prompt order) whose rows a pass from `from` still embeds: a restored state holds those ending by it.
///
/// Upstream: `prompt_images.zig:5  pub fn past`.
pub fn past<'a, 'b>(images: &'a [Image<'b>], from: usize) -> &'a [Image<'b>] {
    for (k, img) in images.iter().enumerate() {
        if (img.at as usize + img.tokens as usize) > from {
            return &images[k..];
        }
    }
    &images[images.len()..]
}

/// The backend image seam `prepare` drives (upstream's `anytype b` with
/// `image_owner`, `endImages` and `encodeImages`).
pub trait ImageSink {
    type Key: Copy + PartialEq;
    type Error;

    fn image_owner(&self) -> Option<Self::Key>;
    fn set_image_owner(&mut self, owner: Option<Self::Key>);
    fn end_images(&mut self);
    fn encode_images(&mut self, slot: u32, todo: &[Image<'_>]) -> Result<(), Self::Error>;
}

/// The images ending after `from` (the restore point, then each chunk's start) through the tower, unless held.
///
/// Upstream: `prompt_images.zig:13  pub fn prepare`.
pub fn prepare<S: ImageSink>(
    b: &mut S,
    stream: S::Key,
    images: &[Image<'_>],
    slot: u32,
    from: usize,
) -> Result<(), S::Error> {
    let todo = past(images, from);
    if todo.is_empty() || b.image_owner() == Some(stream) {
        return Ok(());
    }
    b.set_image_owner(None);
    b.end_images();
    b.encode_images(slot, todo)?;
    b.set_image_owner(Some(stream));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;

    fn pic(at: u32, tokens: u32) -> Image<'static> {
        Image {
            pixels: &[],
            gh: 0,
            gw: 0,
            at,
            tokens,
            content_size: None,
            hash: 0,
        }
    }

    #[derive(Default)]
    struct Tower {
        owner: RefCell<Option<usize>>,
        runs: RefCell<Vec<(u32, usize)>>,
        ends: RefCell<usize>,
        fail: Option<&'static str>,
    }

    impl ImageSink for Tower {
        type Key = usize;
        type Error = &'static str;
        fn image_owner(&self) -> Option<usize> {
            *self.owner.borrow()
        }
        fn set_image_owner(&mut self, owner: Option<usize>) {
            *self.owner.borrow_mut() = owner;
        }
        fn end_images(&mut self) {
            *self.ends.borrow_mut() += 1;
        }
        fn encode_images(&mut self, _slot: u32, todo: &[Image<'_>]) -> Result<(), &'static str> {
            if let Some(e) = self.fail {
                return Err(e);
            }
            self.runs.borrow_mut().push((
                todo.first().map_or(0, |i| i.at),
                todo.len(),
            ));
            Ok(())
        }
    }

    #[test]
    fn a_chunk_sends_the_tower_exactly_the_images_that_end_after_its_start() {
        // upstream prompt_images_test.zig:38
        let three = [pic(2, 3), pic(6, 4), pic(12, 3)]; // rows [2, 5), [6, 10) and [12, 15)
        for (at, first, n) in [
            (0u32, 2u32, 3usize),
            (5, 6, 2),
            (8, 6, 2),
            (10, 12, 1),
            (15, 0, 0),
        ] {
            let mut t = Tower {
                owner: RefCell::new(Some(999)),
                ..Tower::default()
            };
            prepare(&mut t, 1usize, &three, 0, at as usize).unwrap();
            let runs = t.runs.borrow().clone();
            let want: Vec<(u32, usize)> = if n == 0 { vec![] } else { vec![(first, n)] };
            assert_eq!(want, runs);
            let want_owner = if n == 0 { Some(999) } else { Some(1) };
            assert_eq!(want_owner, *t.owner.borrow());
        }
    }

    #[test]
    fn interleaved_image_prompts_send_the_tower_only_the_images_left_after_each_chunk_start() {
        // upstream prompt_images_test.zig:51
        let x_pics = [pic(1, 3), pic(6, 4), pic(14, 4)];
        let y_pics = [pic(0, 2), pic(9, 3), pic(20, 2)];
        let mut t = Tower::default();
        for (key, pics) in [(1usize, &x_pics[..]), (2usize, &y_pics[..])] {
            prepare(&mut t, key, pics, 0, 0).unwrap();
            prepare(&mut t, key, pics, 0, 0).unwrap();
        }
        for at in [8usize, 16] {
            for (key, pics) in [(1usize, &x_pics[..]), (2usize, &y_pics[..])] {
                prepare(&mut t, key, pics, 0, at).unwrap();
            }
        }
        assert_eq!(
            vec![(1, 3), (0, 3), (6, 2), (9, 2), (14, 1), (20, 1)],
            *t.runs.borrow()
        );
        assert_eq!(Some(2), *t.owner.borrow());
    }

    #[test]
    fn a_prompt_that_still_holds_the_shared_image_rows_sends_the_tower_nothing_at_any_chunk() {
        // upstream prompt_images_test.zig:79
        let three = [pic(2, 3), pic(6, 4), pic(12, 3)];
        let mut t = Tower {
            owner: RefCell::new(Some(1)),
            ..Tower::default()
        };
        for at in [0usize, 5, 8, 10, 15] {
            prepare(&mut t, 1usize, &three, 0, at).unwrap();
        }
        assert!(t.runs.borrow().is_empty());
        assert_eq!(Some(1), *t.owner.borrow());
        assert_eq!(0, *t.ends.borrow());
    }
}
