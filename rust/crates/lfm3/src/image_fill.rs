//! A prompt pass's images: opened once for the pass, spliced by every chunk,
//! freed when it closes.
//!
//! Port of `zig/src/families/lfm3/image_fill.zig` (47 lines) and its four
//! upstream tests from `image_fill_test.zig` (150 lines).

use tensorfold_lanes::{Error, Stream};

/// The engine's chunk, narrowed by a host cap: `max_rows == 0` leaves the
/// engine's cut.
/// Upstream: `image_fill.zig:6  pub fn rows`.
#[must_use]
pub fn rows(chunk: usize, max_rows: u32) -> usize {
    if max_rows == 0 {
        chunk
    } else {
        chunk.min(max_rows as usize)
    }
}

/// The pass's provider: begins the images from `from`, projects them there,
/// and ends them when the pass closes.
///
/// Upstream: `image_fill.zig:10  Fill(Provider, Images)`'s `Provider` struct
/// (`ctx`, `begin`, `end` function pointers); the port keeps those as a trait
/// with the context in `Self`.
pub trait Provider {
    /// The images value a chunk splices.
    type Images;

    /// The pass's images from `from` on: the provider projects them here,
    /// before the first chunk.
    ///
    /// # Errors
    /// The provider's refusal.
    fn begin(
        &mut self,
        stream: *const Stream<'_>,
        from: usize,
    ) -> Result<Option<Self::Images>, Error>;

    /// The pass is over: its rows go.
    fn end(&mut self, stream: *const Stream<'_>);
}

/// A pass's provider and its images, generic over the provider so the chunk
/// path runs without a device.
///
/// Upstream: `image_fill.zig:10  Fill`.
pub struct Fill<'a, P: Provider> {
    pub provider: Option<P>,
    pub stream: *const Stream<'a>,
    pub images: Option<P::Images>,
    pub open: bool,
}

impl<'a, P: Provider> Fill<'a, P> {
    /// A closed pass with `provider` and the stream whose images it opens.
    /// `stream` must stay live and unmoved while the pass is open (lanes'
    /// stream invariant).
    pub fn new(provider: P, stream: *const Stream<'a>) -> Self {
        Fill {
            provider: Some(provider),
            stream,
            images: None,
            open: false,
        }
    }

    /// The pass's images from `from` on: the provider projects them here,
    /// before the first chunk.
    /// Upstream: `image_fill.zig:22  pub fn begin`.
    ///
    /// # Errors
    /// The provider's refusal.
    pub fn begin(&mut self, from: usize) -> Result<(), Error> {
        debug_assert!(!self.open);
        self.open = true;
        if let Some(p) = self.provider.as_mut() {
            self.images = p.begin(self.stream, from)?;
        }
        Ok(())
    }

    /// One chunk's images: the pass's own, never a new projection.
    /// Upstream: `image_fill.zig:30  pub fn chunk`.
    pub fn chunk(&mut self, _at: usize, _end: usize) -> Option<&P::Images> {
        debug_assert!(self.open);
        self.images.as_ref()
    }

    /// The pass is over (its last chunk, a cancel, a failure or the stream
    /// leaving): its rows go.
    /// Upstream: `image_fill.zig:38  pub fn close`.
    pub fn close(&mut self) {
        if !self.open {
            return;
        }
        self.open = false;
        if self.images.is_some() {
            if let Some(p) = self.provider.as_mut() {
                p.end(self.stream);
            }
        }
        self.images = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tensorfold_lanes::stream::{Image, Spec};

    use crate::image_pass as pass;
    use crate::prefill_steps as steps;

    const IMAGES: [Image<'static>; 3] = [
        Image {
            pixels: &[],
            gh: 2,
            gw: 20,
            hash: 1,
            at: 100,
            tokens: 70,
            content_size: None,
        },
        Image {
            pixels: &[],
            gh: 2,
            gw: 20,
            hash: 2,
            at: 250,
            tokens: 40,
            content_size: None,
        },
        Image {
            pixels: &[],
            gh: 2,
            gw: 20,
            hash: 1,
            at: 300,
            tokens: 70,
            content_size: None,
        }, // the same bytes and grid
    ];

    /// Counts tower calls.
    /// Upstream: `image_fill_test.zig:11  const Tower`.
    #[derive(Default)]
    struct Tower {
        calls: usize,
    }

    impl Tower {
        fn project(&mut self, _im: &Image<'_>, _row: u32) {
            self.calls += 1;
        }
    }

    /// Upstream's `Images` is `{ spans: []const pass.Span }` pointing into the
    /// fake's fixed buffer; the port owns the copied spans in the value.
    #[derive(Clone, Debug)]
    struct Images {
        #[allow(dead_code)] // upstream records the projected spans; the tests read the fake's tower/begins/ends
        spans: Vec<pass::Span>,
    }

    /// Counts the provider's begin/end and projects through
    /// `image_pass.encode`.
    /// Upstream: `image_fill_test.zig:26  const Fake`.
    struct Fake {
        tower: Tower,
        begins: usize,
        ends: usize,
        from: usize,
        spans: Vec<pass::Span>,
    }

    impl Fake {
        fn new() -> Self {
            Fake {
                tower: Tower::default(),
                begins: 0,
                ends: 0,
                from: 0,
                spans: Vec::new(),
            }
        }
    }

    /// Upstream's `Provider` is the `ctx` + function-pointer pair; the port's
    /// provider trait carries the fake borrow as its context.
    struct FakeProvider<'a> {
        fake: &'a mut Fake,
    }

    impl Provider for FakeProvider<'_> {
        type Images = Images;

        fn begin(
            &mut self,
            stream: *const Stream<'_>,
            from: usize,
        ) -> Result<Option<Images>, Error> {
            let f = &mut *self.fake;
            f.begins += 1;
            f.from = from;
            // Safety: the pass's stream is live and unmoved while it is open
            // (lanes' stream invariant; the caller keeps the stream alive).
            let images = unsafe { (*stream).images };
            f.spans.clear();
            let Fake {
                tower,
                spans,
                ..
            } = f;
            pass::encode(images, from, spans, &mut |im, row| {
                tower.project(im, row);
                Ok::<(), Error>(())
            })?;
            Ok(Some(Images {
                spans: spans.clone(),
            }))
        }

        fn end(&mut self, _stream: *const Stream<'_>) {
            self.fake.ends += 1;
        }
    }

    type FakeFill<'a> = Fill<'a, FakeProvider<'a>>;

    /// Records each chunk and asks the pass for its images, as the backend's
    /// Run.run does.
    /// Upstream: `image_fill_test.zig:61  const Rec`.
    struct Rec<'a, 'b> {
        fill: &'a mut FakeFill<'b>,
        chunks: usize,
    }

    impl steps::Runner for Rec<'_, '_> {
        fn run(
            &mut self,
            _s: &mut Stream<'_>,
            at: usize,
            end: usize,
        ) -> Result<(), Error> {
            let _ = self.fill.chunk(at, end);
            self.chunks += 1;
            Ok(())
        }

        fn keep(&mut self, _: &mut Stream<'_>, _: u32) {}
    }

    fn make<'a>(ids: &'a [u32]) -> Stream<'a> {
        let mut spec = Spec::new("images", ids, 8);
        spec.images = &IMAGES;
        Stream::init(spec)
    }

    /// Runs a pass from `from` at `rows` a chunk through the real step loop.
    /// Upstream: `image_fill_test.zig:89  fn run` (returns the chunk count
    /// instead of the borrowed recorder).
    fn run_chunks(s: &mut Stream<'_>, from: usize, rows: usize, f: &mut Fake) -> usize {
        let mut state = Fill::new(FakeProvider { fake: f }, s as *const Stream<'_>);
        state.begin(from).unwrap();
        let chunks = {
            let mut r = Rec {
                fill: &mut state,
                chunks: 0,
            };
            let mut at = from;
            while !steps::step(&mut r, s, &mut at, rows, false).unwrap() {}
            r.chunks
        };
        state.close();
        chunks
    }

    /// Mirrors image_fill_test.zig:104 (LFM3 prefill images: 128-row chunks
    /// open the tower once and splice every chunk).
    #[test]
    fn lfm3_prefill_images_128_row_chunks_open_the_tower_once() {
        let ids: [u32; 400] = std::array::from_fn(|i| (i + 3) as u32);
        let mut s = make(&ids);
        let mut f = Fake::new();
        let chunks = run_chunks(&mut s, 0, rows(128, 0), &mut f);
        assert_eq!(1, f.begins);
        assert_eq!(1, f.ends);
        assert_eq!(4, chunks);
        assert_eq!(2, f.tower.calls); // the repeated image reuses the first one's rows
    }

    /// Mirrors image_fill_test.zig:118 (LFM3 prefill images: a host cap
    /// narrows chunks without another projection).
    #[test]
    fn lfm3_prefill_images_a_host_cap_narrows_chunks_without_another_projection() {
        let ids: [u32; 40] = std::array::from_fn(|i| (i + 3) as u32);
        let mut s = make(&ids);
        let mut f = Fake::new();
        let narrow = rows(128, 1);
        assert_eq!(1, narrow);
        let chunks = run_chunks(&mut s, 0, narrow, &mut f);
        assert_eq!(1, f.begins);
        assert_eq!(1, f.ends);
        assert_eq!(40, chunks);
        assert_eq!(2, f.tower.calls);
    }

    /// Mirrors image_fill_test.zig:131 (LFM3 prefill images: a warm pass from
    /// inside an image projects only what it reads).
    #[test]
    fn lfm3_prefill_images_a_warm_pass_from_inside_an_image_projects_only_what_it_reads() {
        let ids: [u32; 400] = std::array::from_fn(|i| (i + 3) as u32);
        let mut s = make(&ids);
        let mut f = Fake::new();
        let chunks = run_chunks(&mut s, 130, rows(128, 0), &mut f); // inside the first image's rows
        assert_eq!(1, f.begins);
        assert_eq!(1, f.ends);
        assert_eq!(130, f.from);
        assert_eq!(3, chunks);
        // the first image again (its span ends past 130), the second, then the
        // repeat reuses the first's rows
        assert_eq!(2, f.tower.calls);
    }

    /// Mirrors image_fill_test.zig:145 (LFM3 prefill images: a stream released
    /// mid-pass ends the pass once).
    #[test]
    fn lfm3_prefill_images_a_stream_released_mid_pass_ends_the_pass_once() {
        let ids: [u32; 400] = std::array::from_fn(|i| (i + 3) as u32);
        let mut s = make(&ids);
        let mut f = Fake::new();
        let mut state = Fill::new(FakeProvider { fake: &mut f }, &s as *const Stream<'_>);
        state.begin(0).unwrap();
        assert!(state.chunk(0, 128).is_some());
        state.close(); // releaseFn
        state.close(); // a second close is not another end
        assert_eq!(1, f.begins);
        assert_eq!(1, f.ends);
        let _ = &mut s; // the stream outlives the pass
    }
}
