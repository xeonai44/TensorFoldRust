//! A request's images on the dense engine: spans checked, encoded into the
//! lane's rows at its begin, cut by chunk, and the pure-host `rowsOf` chain
//! bounds.
//!
//! Port of the host-safe half of `zig/src/cuda_dense/images.zig` (88 lines)
//! and `pass.zig:150` `rowsOf` (plus its `Inject`/`Chain` records), with the
//! three mirrored walks `images_test.zig:27`, `:45` and `:99`. Device
//! `encode`/`splice` copies, the fake CUDA driver walks and the compile-time
//! recipe/tower contracts stay excluded.

use tensorfold_lanes::stream::Image;

/// One image's rows: prompt rows `[first, first + rows)`, its features from row `at` of the lane's buffer.
///
/// Upstream: `images.zig:10  pub const Span`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Span {
    pub first: usize,
    pub rows: usize,
    pub at: usize,
}

/// Image rows over a chain's embedding: chain rows `[row, row + rows)` take `src` `[rows, hidden]` bf16.
///
/// Upstream: `pass.zig:16  pub const Inject`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Inject {
    pub row: usize,
    pub rows: usize,
    pub src: u64,
}

/// A stream's rows in one forward: its slot, first position, tokens, and the image rows spliced over them.
///
/// Upstream: `pass.zig:19  pub const Chain`.
pub struct Chain<'a> {
    pub slot: usize,
    pub p0: usize,
    pub tokens: &'a [u32],
    pub images: &'a [Inject],
}

/// Rows a prompt chunk takes.
///
/// Upstream: `model.zig:13  pub const prompt_rows`.
pub const PROMPT_ROWS: usize = 2048;

/// Rows a round of windows takes over every stream.
///
/// Upstream: `model.zig:15  pub const round_rows`.
pub const ROUND_ROWS: usize = 128;

/// Refusals of the host image/chain planning.
///
/// Upstream: `error{DenseImageSpan}` and `error{BadChain, BadWindow}`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    DenseImageSpan,
    BadChain,
    BadWindow,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::DenseImageSpan => "DenseImageSpan",
            Error::BadChain => "BadChain",
            Error::BadWindow => "BadWindow",
        })
    }
}

impl std::error::Error for Error {}

/// A lane's images: their spans, the lane's feature buffer, and the injects of the chunk running now.
///
/// Upstream: `images.zig:13  pub const Held`.
#[derive(Clone, Debug, Default)]
pub struct Held {
    pub spans: Vec<Span>,
    pub local: Vec<Inject>,
    pub base: u64,
    pub hidden: usize,
}

impl Held {
    /// Images ascending and disjoint inside the prompt, every row of each `mark`, their tokens within `budget`.
    ///
    /// Upstream: `images.zig:21  Held.check`.
    ///
    /// # Errors
    /// [`Error::DenseImageSpan`] when any span is empty, out of order,
    /// overlapping, outside the prompt, off the image mark or past the budget.
    pub fn check(
        images: &[Image<'_>],
        prompt: &[u32],
        mark: u32,
        budget: usize,
    ) -> Result<(), Error> {
        let mut end: usize = 0;
        let mut total: usize = 0;
        for im in images {
            let first = im.at as usize;
            let tokens = im.tokens as usize;
            if tokens == 0 || first < end || first >= prompt.len() || tokens > prompt.len() - first
            {
                return Err(Error::DenseImageSpan);
            }
            end = first + tokens;
            total += tokens;
            if total > budget {
                return Err(Error::DenseImageSpan);
            }
            if prompt[first..end].iter().any(|&id| id != mark) {
                return Err(Error::DenseImageSpan);
            }
        }
        Ok(())
    }

    /// The spans of checked `images`: each image's feature rows after the ones before it in the buffer at `base`.
    ///
    /// Upstream: `images.zig:36  Held.init`.
    #[must_use]
    pub fn init(images: &[Image<'_>], base: u64, hidden: usize) -> Held {
        let mut spans = Vec::with_capacity(images.len());
        let mut at: usize = 0;
        for im in images {
            spans.push(Span {
                first: im.at as usize,
                rows: im.tokens as usize,
                at,
            });
            at += im.tokens as usize;
        }
        let local = vec![Inject::default(); images.len()];
        Held {
            spans,
            local,
            base,
            hidden,
        }
    }

    /// Bytes from `base` to span `sp`'s feature row `row`.
    fn offset(&self, sp: Span, row: usize) -> u64 {
        (sp.at + row) as u64 * self.hidden as u64 * 2
    }

    /// The injects of chunk rows `[at, end)`: each image's rows inside it, its source offset into that image's rows.
    ///
    /// Upstream: `images.zig:74  Held.intersect`.
    pub fn intersect(&mut self, at: usize, end: usize) -> &[Inject] {
        let mut n: usize = 0;
        for sp in self.spans.clone() {
            let first = at.max(sp.first);
            let last = end.min(sp.first + sp.rows);
            if last <= first {
                continue;
            }
            self.local[n] = Inject {
                row: first - at,
                rows: last - first,
                src: self.base + self.offset(sp, first - sp.first),
            };
            n += 1;
        }
        &self.local[..n]
    }
}

/// A forward's rows (a prompt chunk, or a round of windows): chain bounds and row totals.
///
/// Upstream: `pass.zig:150  pub fn rowsOf`. Labelled adaptation: the model's
/// `slots`/`caps` are passed explicitly instead of through the unported
/// device `Model`.
///
/// # Errors
/// [`Error::BadChain`] for an empty/out-of-range chain or image span and
/// [`Error::BadWindow`] for image rows outside a prompt, too many rows/chains
/// or heads past the rows.
pub fn rows_of(
    chains: &[Chain<'_>],
    prompt: bool,
    head0: usize,
    heads: usize,
    slots: usize,
    caps: &[usize],
) -> Result<usize, Error> {
    let mut rows: usize = 0;
    for ch in chains {
        let end = ch.p0.checked_add(ch.tokens.len()).ok_or(Error::BadChain)?;
        if ch.tokens.is_empty() || ch.slot >= slots || ch.slot >= caps.len() || end > caps[ch.slot]
        {
            return Err(Error::BadChain);
        }
        if !ch.images.is_empty() && !prompt {
            return Err(Error::BadWindow);
        }
        for im in ch.images {
            if im.rows == 0 || im.row >= ch.tokens.len() || im.rows > ch.tokens.len() - im.row {
                return Err(Error::BadChain);
            }
        }
        rows = rows.checked_add(ch.tokens.len()).ok_or(Error::BadWindow)?;
    }
    let limit = if prompt { PROMPT_ROWS } else { ROUND_ROWS };
    if rows > limit || (prompt && chains.len() != 1) {
        return Err(Error::BadWindow);
    }
    if chains.len() > ROUND_ROWS
        || heads > ROUND_ROWS
        || head0.checked_add(heads).ok_or(Error::BadWindow)? > rows
    {
        return Err(Error::BadWindow);
    }
    Ok(rows)
}

#[cfg(test)]
mod tests {
    use super::*;

    const MARK: u32 = 500;
    const HIDDEN: usize = 256;
    const ROW: usize = HIDDEN * 2;

    fn image(at: u32, tokens: u32) -> Image<'static> {
        Image {
            pixels: &[],
            gh: 4,
            gw: 4,
            at,
            tokens,
            content_size: None,
            hash: 0,
        }
    }

    fn prompt_of<'a>(buf: &'a mut [u32], images: &[Image<'_>]) -> &'a [u32] {
        buf.fill(7);
        for im in images {
            buf[im.at as usize..][..im.tokens as usize].fill(MARK);
        }
        buf
    }

    /// Mirrors `images_test.zig:27`.
    #[test]
    fn image_spans_are_ascending_disjoint_inside_the_prompt_on_image_marks_and_within_budget() {
        let mut buf = [0u32; 32];
        let two = [image(3, 8), image(20, 4)];
        let p = prompt_of(&mut buf, &two);
        assert_eq!(Ok(()), Held::check(&two, p, MARK, 12)); // the budget exactly
        assert_eq!(Ok(()), Held::check(&[], p, MARK, 0));
        assert_eq!(Err(Error::DenseImageSpan), Held::check(&two, p, MARK, 11));
        assert_eq!(
            Err(Error::DenseImageSpan),
            Held::check(&[image(20, 4), image(3, 8)], p, MARK, 64) // descending
        );
        assert_eq!(
            Err(Error::DenseImageSpan),
            Held::check(&[image(3, 8), image(10, 2)], p, MARK, 64) // overlapping
        );
        assert_eq!(
            Err(Error::DenseImageSpan),
            Held::check(&[image(30, 4)], p, MARK, 64) // past the prompt's end
        );
        assert_eq!(
            Err(Error::DenseImageSpan),
            Held::check(&[image(32, 1)], p, MARK, 64)
        );
        assert_eq!(
            Err(Error::DenseImageSpan),
            Held::check(&[image(3, 0)], p, MARK, 64)
        );
        assert_eq!(
            Err(Error::DenseImageSpan),
            Held::check(&[image(2, 8)], p, MARK, 64) // a text row inside the span
        );
        assert_eq!(
            Err(Error::DenseImageSpan),
            Held::check(&[image(3, 8)], p, MARK + 1, 64) // another mark
        );
        // adjacent
        let adjacent = [image(3, 8), image(11, 1)];
        let p = prompt_of(&mut buf, &adjacent);
        assert_eq!(Ok(()), Held::check(&adjacent, p, MARK, 64));
    }

    /// Mirrors `images_test.zig:45`.
    #[test]
    fn a_chunks_injects_are_the_image_rows_inside_it_cut_inside_at_the_first_and_at_the_last_row() {
        let images = [image(3, 8), image(20, 4)];
        let mut h = Held::init(&images, 0x10000, HIDDEN);
        assert!(h.spans[0].at == 0 && h.spans[1].at == 8);
        use Inject as In;
        assert_eq!(
            &[In {
                row: 3,
                rows: 8,
                src: 0x10000
            }],
            h.intersect(0, 16)
        );
        assert_eq!(
            &[In {
                row: 3,
                rows: 2,
                src: 0x10000
            }],
            h.intersect(0, 5)
        );
        assert_eq!(
            &[
                In {
                    row: 0,
                    rows: 6,
                    src: 0x10000 + 2 * ROW as u64,
                },
                In {
                    row: 15,
                    rows: 1,
                    src: 0x10000 + 8 * ROW as u64,
                },
            ],
            h.intersect(5, 21)
        );
        assert_eq!(
            &[In {
                row: 0,
                rows: 1,
                src: 0x10000 + 7 * ROW as u64
            }],
            h.intersect(10, 12)
        );
        assert_eq!(
            &[In {
                row: 2,
                rows: 1,
                src: 0x10000
            }],
            h.intersect(1, 4)
        );
        assert_eq!(0, h.intersect(11, 20).len());
        assert_eq!(0, h.intersect(0, 3).len());
        assert_eq!(
            &[In {
                row: 0,
                rows: 4,
                src: 0x10000 + 8 * ROW as u64
            }],
            h.intersect(20, 1024)
        );
        let mut none = Held::default();
        assert_eq!(0, none.intersect(0, 1024).len());
    }

    /// Mirrors `images_test.zig:99` "the splice's bounds".
    #[test]
    fn the_splices_bounds_keep_image_rows_inside_their_chain_and_only_in_a_prompt_chunk() {
        let caps = [4096usize, 4096];
        let ids = [MARK; 16];
        let inside = [
            Inject {
                row: 0,
                rows: 4,
                src: 1,
            },
            Inject {
                row: 12,
                rows: 4,
                src: 2,
            },
        ];
        let chain = [Chain {
            slot: 0,
            p0: 0,
            tokens: &ids,
            images: &inside,
        }];
        assert_eq!(Ok(16), rows_of(&chain, true, 15, 1, 2, &caps));
        for bad in [
            Inject {
                row: 13,
                rows: 4,
                src: 1,
            },
            Inject {
                row: 16,
                rows: 1,
                src: 1,
            },
            Inject {
                row: 0,
                rows: 0,
                src: 1,
            },
            Inject {
                row: usize::MAX,
                rows: 2,
                src: 1,
            },
        ] {
            let one = [bad];
            let chain = [Chain {
                slot: 0,
                p0: 0,
                tokens: &ids,
                images: &one,
            }];
            assert_eq!(Err(Error::BadChain), rows_of(&chain, true, 15, 1, 2, &caps));
        }
        // control
        let control = [Chain {
            slot: 1,
            p0: 7,
            tokens: &ids[..1],
            images: &[],
        }];
        assert_eq!(Ok(1), rows_of(&control, false, 0, 1, 2, &caps));
        let window = [Chain {
            slot: 1,
            p0: 7,
            tokens: &ids[..1],
            images: &inside[..1],
        }];
        assert_eq!(
            Err(Error::BadWindow),
            rows_of(&window, false, 0, 1, 2, &caps)
        );
    }
}
