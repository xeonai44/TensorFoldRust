//! A prompt pass's images: each distinct one through the tower once, at the
//! rows its chunks splice.
//!
//! Port of `zig/src/families/lfm3/image_pass.zig` (51 lines) and its two
//! upstream tests from `image_pass_test.zig` (70 lines).

use tensorfold_lanes::stream::Image;

/// The fields a pending image exposes to the pass (`lanes::stream::Image` at
/// device time, a three-field fixture in the upstream test).
pub trait PromptImage {
    fn hash(&self) -> u64;
    fn at(&self) -> u32;
    fn tokens(&self) -> u32;
}

impl PromptImage for Image<'_> {
    fn hash(&self) -> u64 {
        self.hash
    }
    fn at(&self) -> u32 {
        self.at
    }
    fn tokens(&self) -> u32 {
        self.tokens
    }
}

/// An image's projected rows in the pass buffer, at a prompt position.
/// Upstream: `image_pass.zig:5  pub const Span`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Span {
    pub at: u32,
    pub rows: u32,
    pub source: u32,
}

/// The rows a pass resumed at `from` needs: each distinct image whose span ends
/// after it, once.
/// Upstream: `image_pass.zig:8  pub fn rows`.
#[must_use]
pub fn rows<I: PromptImage>(images: &[I], from: usize) -> usize {
    let mut total = 0usize;
    for (i, im) in images.iter().enumerate() {
        if im.at() as usize + im.tokens() as usize <= from {
            continue;
        }
        let mut seen = false;
        if im.hash() != 0 {
            for prior in &images[..i] {
                if prior.at() as usize + prior.tokens() as usize <= from
                    || prior.hash() != im.hash()
                {
                    continue;
                }
                seen = true;
                break;
            }
        }
        if !seen {
            total += im.tokens() as usize;
        }
    }
    total
}

/// Projects each pending distinct image once, in prompt order; a repeated image
/// reuses the first one's rows.
/// Upstream: `image_pass.zig:23  pub fn encode`.
///
/// # Errors
/// The projector's refusal.
pub fn encode<I: PromptImage, E>(
    images: &[I],
    from: usize,
    spans: &mut Vec<Span>,
    project: &mut impl FnMut(&I, u32) -> Result<(), E>,
) -> Result<(), E> {
    let mut firsts: Vec<First> = Vec::with_capacity(images.len());
    spans.reserve(images.len());
    let mut row: u32 = 0;
    for im in images {
        if im.at() as usize + im.tokens() as usize <= from {
            continue;
        }
        let mut source: Option<u32> = None;
        if im.hash() != 0 {
            for first in &firsts {
                if first.hash == im.hash() {
                    source = Some(first.row);
                    break;
                }
            }
        }
        let source = match source {
            Some(s) => s,
            None => {
                let s = row;
                project(im, row)?;
                row += im.tokens();
                firsts.push(First {
                    hash: im.hash(),
                    row: s,
                });
                s
            }
        };
        spans.push(Span {
            at: im.at(),
            rows: im.tokens(),
            source,
        });
    }
    Ok(())
}

struct First {
    hash: u64,
    row: u32,
}

#[cfg(test)]
mod tests {
    use super::*;

    const IMAGE_TEST_FIXTURE: [ImageEntry; 4] = [
        ImageEntry {
            hash: 1,
            at: 100,
            tokens: 70,
        },
        ImageEntry {
            hash: 2,
            at: 600,
            tokens: 70,
        },
        ImageEntry {
            hash: 1,
            at: 900,
            tokens: 70,
        },
        ImageEntry {
            hash: 0,
            at: 1000,
            tokens: 40,
        },
    ];

    struct ImageEntry {
        hash: u64,
        at: u32,
        tokens: u32,
    }

    impl PromptImage for ImageEntry {
        fn hash(&self) -> u64 {
            self.hash
        }
        fn at(&self) -> u32 {
            self.at
        }
        fn tokens(&self) -> u32 {
            self.tokens
        }
    }

    /// Counts tower calls and the rows they wrote.
    /// Upstream: `image_pass_test.zig:8  const Tower`.
    #[derive(Default)]
    struct Tower {
        calls: usize,
        rows: usize,
    }

    impl Tower {
        fn project(&mut self, im: &ImageEntry, row: u32) {
            self.calls += 1;
            self.rows = self.rows.max(row as usize + im.tokens as usize);
        }
    }

    /// Mirrors image_pass_test.zig:28 (LFM3 image pass: one tower call per
    /// distinct pending image, ordinary, narrowed and warm chunks).
    #[test]
    fn lfm3_image_pass_one_tower_call_per_distinct_pending_image() {
        // ordinary 128-row chunks, host-narrowed one-row chunks, and a kept
        // prefix inside an image
        let cases = [
            (128usize, 0usize, 3usize, 180usize, 4usize, 250usize),
            (1, 0, 3, 180, 4, 250),
            (17, 630, 3, 180, 3, 150),
            (128, 100, 3, 180, 4, 250),
            (128, 1070, 0, 0, 0, 0),
        ];
        for (chunk, from, calls, rows, spans_len, spliced_want) in cases {
            let mut spans: Vec<Span> = Vec::new();
            let mut tower = Tower::default();
            encode(&IMAGE_TEST_FIXTURE, from, &mut spans, &mut |im, row| {
                tower.project(im, row);
                Ok::<(), ()>(())
            })
            .unwrap();
            assert_eq!(calls, tower.calls);
            assert_eq!(rows, tower.rows);
            assert_eq!(spans_len, spans.len());
            assert_eq!(rows, rows_of(&IMAGE_TEST_FIXTURE, from));
            // the chunks that follow at this cut read the same spans: no chunk
            // reaches the tower again
            let mut spliced = 0usize;
            let mut at = from;
            while at < 1040 {
                let end = (at + chunk).min(1040);
                for span in &spans {
                    let first = at.max(span.at as usize);
                    let last = end.min(span.at as usize + span.rows as usize);
                    if first < last {
                        spliced += last - first;
                    }
                }
                at = end;
            }
            assert_eq!(spliced_want, spliced);
            assert_eq!(calls, tower.calls);
        }
    }

    /// Mirrors image_pass_test.zig:61 (LFM3 image pass: a warm prefix before
    /// the image keeps it out of the pass).
    #[test]
    fn lfm3_image_pass_a_warm_prefix_before_the_image_keeps_it_out() {
        let mut spans: Vec<Span> = Vec::new();
        let mut tower = Tower::default();
        encode(&IMAGE_TEST_FIXTURE, 170, &mut spans, &mut |im, row| {
            tower.project(im, row);
            Ok::<(), ()>(())
        })
        .unwrap(); // image 1's span ends at 170
        assert_eq!(3, tower.calls);
        assert_eq!(3, spans.len());
        assert_eq!(
            Span {
                at: 600,
                rows: 70,
                source: 0
            },
            spans[0]
        );
        assert_eq!(
            Span {
                at: 900,
                rows: 70,
                source: 70
            },
            spans[1]
        );
    }

    // the upstream test calls the free `rows` function `pass.rows`; alias it
    // inside the test module so the assertion reads identically
    fn rows_of<I: PromptImage>(images: &[I], from: usize) -> usize {
        rows(images, from)
    }
}
