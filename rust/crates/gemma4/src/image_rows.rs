//! Gemma 4 on CUDA: the images a prompt pass encodes, and the rows each
//! chunk splices, from where the pass resumes.
//!
//! Port of `zig/src/families/gemma4/cuda_image_rows.zig` (97 lines) and its
//! two inline tests. Only the host planning half is ported; the CUDA
//! encoder and buffers stay device-bound.

use tensorfold_lanes::stream::Image;

/// Why a chunk cannot splice its images.
///
/// Upstream: `cuda_image_rows.zig:27  error.GemmaImagesInChunk`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    GemmaImagesInChunk,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("GemmaImagesInChunk")
    }
}

impl std::error::Error for Error {}

/// Whether a pass resumed at `from` reads image `im`'s rows: they end past
/// it (a resume never cuts an image).
///
/// Upstream: `cuda_image_rows.zig:6  pub fn needed`.
#[must_use]
pub fn needed(im: Image<'_>, from: usize) -> bool {
    im.at as usize + im.tokens as usize > from
}

/// What `encode` drives: `enc.encode(im, row)` for each image the pass
/// reads (upstream's `anytype` encoder).
pub trait Encoder {
    type Error;

    /// Encode `im` at its first row `row` in a buffer laid out for every
    /// image.
    ///
    /// # Errors
    /// The encoder's refusal.
    fn encode(&mut self, im: Image<'_>, row: usize) -> Result<(), Self::Error>;
}

/// `enc.encode(im, row)` for each image the pass reads; `row` is its first
/// row in a buffer laid out for every image.
///
/// Upstream: `cuda_image_rows.zig:11  pub fn encode`.
///
/// # Errors
/// The encoder's refusal.
pub fn encode<E: Encoder + ?Sized>(
    images: &[Image<'_>],
    from: usize,
    enc: &mut E,
) -> Result<(), E::Error> {
    let mut row: usize = 0;
    for im in images {
        if needed(*im, from) {
            enc.encode(*im, row)?;
        }
        row += im.tokens as usize;
    }
    Ok(())
}

/// An image a chunk splices whole: its first row in the chunk, its rows, and
/// its first row in the buffer.
///
/// Upstream: `cuda_image_rows.zig:22  pub const Splice`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Splice {
    pub row: usize,
    pub rows: usize,
    pub off: usize,
}

/// The images chunk `[at, end)` splices into `out`, in prompt order; how
/// many.
///
/// Upstream: `cuda_image_rows.zig:27  pub fn splices`.
///
/// # Errors
/// [`Error::GemmaImagesInChunk`] when the chunk holds more whole images than
/// `out` has slots.
pub fn splices(
    images: &[Image<'_>],
    at: usize,
    end: usize,
    out: &mut [Splice],
) -> Result<usize, Error> {
    let mut n: usize = 0;
    let mut off: usize = 0;
    for im in images {
        if im.at as usize >= at && im.at as usize + im.tokens as usize <= end {
            if n == out.len() {
                return Err(Error::GemmaImagesInChunk);
            }
            out[n] = Splice {
                row: im.at as usize - at,
                rows: im.tokens as usize,
                off,
            };
            n += 1;
        }
        off += im.tokens as usize;
    }
    Ok(n)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::convert::Infallible;

    /// A stand-in encoder: each image's rows hold its index and row, and
    /// every call is counted.
    ///
    /// Upstream: `cuda_image_rows.zig:38  const Fake`.
    struct Fake<'a> {
        rows: &'a mut [u32],
        calls: usize,
        seen: [u32; 8],
    }

    impl Encoder for Fake<'_> {
        type Error = Infallible;

        fn encode(&mut self, im: Image<'_>, row: usize) -> Result<(), Infallible> {
            self.seen[self.calls] = im.at;
            self.calls += 1;
            for r in 0..im.tokens as usize {
                self.rows[row + r] = im.at * 1000 + r as u32;
            }
            Ok(())
        }
    }

    fn pass<'a>(
        images: &[Image<'_>],
        from: usize,
        rows: &'a mut [u32],
    ) -> Result<Fake<'a>, Infallible> {
        rows.fill(0xdead);
        let mut f = Fake {
            rows,
            calls: 0,
            seen: [0; 8],
        };
        encode(images, from, &mut f)?;
        Ok(f)
    }

    /// Mirrors `cuda_image_rows.zig:57`: a resumed pass encodes only the
    /// images past its resume, splicing a cold pass's rows.
    #[test]
    fn a_resumed_pass_encodes_only_the_images_past_its_resume_splicing_a_cold_passs_rows() {
        let px: &[f32] = &[];
        let images = [
            Image {
                pixels: px,
                gh: 6,
                gw: 6,
                at: 10,
                tokens: 4,
                content_size: None,
                hash: 0,
            },
            Image {
                pixels: px,
                gh: 6,
                gw: 6,
                at: 20,
                tokens: 4,
                content_size: None,
                hash: 0,
            },
            Image {
                pixels: px,
                gh: 6,
                gw: 6,
                at: 40,
                tokens: 4,
                content_size: None,
                hash: 0,
            },
        ];
        let mut cold_rows = [0u32; 12];
        let mut warm_rows = [0u32; 12];
        let cold = pass(&images, 0, &mut cold_rows).expect("cold pass");
        assert_eq!(3, cold.calls); // main encodes every image, resumed or not
        // a prompt resumed at 30 holds the first two images in its kept state:
        // only the third is encoded
        let warm = pass(&images, 30, &mut warm_rows).expect("warm pass");
        assert_eq!(1, warm.calls);
        assert_eq!(40, warm.seen[0]);
        // every chunk from the resume splices only encoded rows, and they are
        // the cold pass's
        let mut out = [Splice {
            row: 0,
            rows: 0,
            off: 0,
        }; 8];
        for [at, end] in [[30usize, 48], [48, 64]] {
            let n = splices(&images, at, end, &mut out).expect("splices");
            for sp in &out[..n] {
                assert_eq!(
                    &cold.rows[sp.off..][..sp.rows],
                    &warm.rows[sp.off..][..sp.rows]
                );
                assert!(warm.rows[sp.off] != 0xdead);
            }
        }
        // the resume right at an image's end keeps it out; one row earlier
        // would cut it, which resumeAt refuses
        assert!(!needed(images[1], 24) && needed(images[1], 23));
        let again = pass(&images, 0, &mut warm_rows).expect("cold pass again");
        assert_eq!(3, again.calls);
    }

    /// Mirrors `cuda_image_rows.zig:87`: a chunk splices the images it holds
    /// whole, at their buffer rows.
    #[test]
    fn a_chunk_splices_the_images_it_holds_whole_at_their_buffer_rows() {
        let px: &[f32] = &[];
        let images = [
            Image {
                pixels: px,
                gh: 6,
                gw: 6,
                at: 10,
                tokens: 4,
                content_size: None,
                hash: 0,
            },
            Image {
                pixels: px,
                gh: 6,
                gw: 6,
                at: 20,
                tokens: 4,
                content_size: None,
                hash: 0,
            },
        ];
        let mut out = [Splice {
            row: 0,
            rows: 0,
            off: 0,
        }; 1];
        assert_eq!(1, splices(&images, 16, 32, &mut out).expect("splices"));
        assert_eq!(
            Splice {
                row: 4,
                rows: 4,
                off: 4
            },
            out[0]
        );
        assert_eq!(
            splices(&images, 0, 32, &mut out),
            Err(Error::GemmaImagesInChunk)
        );
    }
}
