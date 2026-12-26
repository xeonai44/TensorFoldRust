//! A request's ids and each position's rotary coordinates and router blocks.
//!
//! Port of `zig/src/families/uocr/prompt.zig` (208 lines).

use crate::config as cfg;

/// One position's rotary coordinates and router candidates: `mask` is a row
/// of `Prompt.masks`, or -1 for every block.
/// Upstream: `prompt.zig:6  pub const Coord`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Coord {
    pub tok: u32,
    pub page: u32,
    pub mask: i32,
}

/// Upstream: `prompt.zig:8  pub const Prompt`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Prompt {
    pub ids: Vec<u32>,
    /// Per position: its place inside its page (tok) and its page, the rotary's two axes.
    pub tok: Vec<u32>,
    pub page: Vec<u32>,
    /// Per position: the candidate row its router reads, or -1 for every remote block.
    pub mask: Vec<i32>,
    /// Candidate rows of `words` u32 (bit b: block b may be read): prompt rows, then decode's.
    pub masks: Vec<u32>,
    pub words: usize,
    pub pages: usize,
    /// Tokens each rotary page held up to the last image token (page 0 first).
    pub counts: Vec<u32>,
    /// Where the prompt left the coordinates, for the reply's positions.
    pub seed: Step,
}

impl Prompt {
    /// Upstream: `prompt.zig:34  pub fn len`.
    #[must_use]
    pub fn len(&self) -> usize {
        self.ids.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.ids.is_empty()
    }

    /// The candidate rows a launch reads, at least one row so the buffer is never empty.
    /// Upstream: `prompt.zig:39  pub fn maskRows`.
    #[must_use]
    pub fn mask_rows(&self) -> usize {
        (self.masks.len() / self.words.max(1)).max(1)
    }
}

/// The prompt for pages of `image_tokens` image tokens each, then `instruction`.
/// Upstream: `prompt.zig:45  pub fn build`.
///
/// # Errors
/// [`Error::UocrNoImage`] when the ids carry no image token.
pub fn build(image_tokens: &[usize], instruction: &[u32]) -> Result<Prompt, Error> {
    let mut ids = Vec::new();
    ids.push(cfg::BOS);
    for &n in image_tokens {
        ids.push(cfg::PAGE_TOKEN);
        ids.extend(std::iter::repeat_n(cfg::IMAGE_TOKEN, n));
    }
    ids.extend_from_slice(instruction);
    positions(ids)
}

/// Reply tokens: page 0's count until a `<PAGE>`; the k-th goes to page
/// min(k, last); rows read pages spanning k - 1.
/// Upstream: `prompt.zig:58  pub const Step`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Step {
    pub counts: Vec<u32>,
    pub page: u32,
    pub tok: u32,
    pub replies: u32,
    /// The rows decode's candidates start at, and how many there are.
    pub rows_at: u32,
    pub rows: u32,
}

impl Step {
    /// Upstream: `prompt.zig:67  pub fn init`.
    #[must_use]
    pub fn init(p: &Prompt) -> Step {
        p.seed.clone()
    }

    /// Upstream: `prompt.zig:71  pub fn next`.
    pub fn next(&mut self, id: u32) -> Coord {
        if id == cfg::PAGE_TOKEN {
            self.replies += 1;
            let last = self.counts.len().saturating_sub(1) as u32;
            self.page = self.replies.min(last);
            self.tok = self.counts[self.page as usize];
        } else {
            self.tok = self.tok.wrapping_add(1);
        }
        Coord {
            tok: self.tok,
            page: self.page,
            mask: if self.replies >= 1 && self.replies - 1 < self.rows {
                (self.rows_at + self.replies - 1) as i32
            } else {
                -1
            },
        }
    }
}

/// Prompt refusal. Upstream: `prompt.zig:82  error.UocrNoImage`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    UocrNoImage,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("UocrNoImage")
    }
}
impl std::error::Error for Error {}

/// A prompt from its ids (taking ownership); without an image token it is refused.
/// Upstream: `prompt.zig:82  pub fn positions`.
///
/// # Errors
/// [`Error::UocrNoImage`].
pub fn positions(ids: Vec<u32>) -> Result<Prompt, Error> {
    let n = ids.len();
    let Some(last) = ids.iter().rposition(|&id| id == cfg::IMAGE_TOKEN) else {
        return Err(Error::UocrNoImage);
    };
    let mut tok = vec![0u32; n];
    let mut page = vec![0u32; n];
    let mut mask = vec![0i32; n];

    // up to the last image token: page k from the k-th <PAGE>, each page counting its own tokens from 0
    let mut counts: Vec<u32> = vec![0];
    for (i, &id) in ids[..=last].iter().enumerate() {
        if id == cfg::PAGE_TOKEN {
            counts.push(0);
        }
        let cur = counts.len() - 1;
        tok[i] = counts[cur];
        page[i] = cur as u32;
        counts[cur] += 1;
        mask[i] = cur as i32 - 1;
    }
    let pages = counts.len() - 1;
    let nblk = n.div_ceil(cfg::BLOCK);
    let words = nblk.div_ceil(32);
    let decode_rows = decode_pages(&ids, pages);
    let mut masks = vec![0u32; (pages + decode_rows) * words];
    fill_masks(&ids, &mut masks, words, pages, decode_rows);

    let mut s = Step {
        counts: counts.clone(),
        tok: counts[0].wrapping_sub(1),
        page: 0,
        replies: 0,
        rows_at: pages as u32,
        rows: decode_rows as u32,
    };
    for (i, &id) in ids.iter().enumerate().skip(last + 1) {
        let c = s.next(id);
        tok[i] = c.tok;
        page[i] = c.page;
        // a prompt row reads the blocks holding its page's images, as every prompt position does
        mask[i] = if s.replies >= 1 && s.replies - 1 < pages as u32 {
            (s.replies - 1) as i32
        } else {
            -1
        };
    }
    Ok(Prompt {
        ids,
        tok,
        page,
        mask,
        masks,
        words,
        pages,
        counts,
        seed: s,
    })
}

/// Decode's page of each image token: marker-numbered, or (count - 1) / 273 before the first marker.
fn decode_page(cum: usize, run: usize) -> usize {
    if cum > 0 {
        cum - 1
    } else {
        (run - 1) / cfg::PAGE_IMAGE_TOKENS
    }
}

/// Decode rows: one for every page an image token takes under decode's numbering.
fn decode_pages(ids: &[u32], pages: usize) -> usize {
    let mut cum = 0usize;
    let mut run = 0usize;
    let mut most = pages;
    for &id in ids {
        cum += usize::from(id == cfg::PAGE_TOKEN);
        if id != cfg::IMAGE_TOKEN {
            continue;
        }
        run += 1;
        most = most.max(decode_page(cum, run) + 1);
    }
    most
}

fn set_bit(row: &mut [u32], b: usize) {
    row[b / 32] |= 1u32 << (b % 32);
}

/// Prompt rows: blocks holding page k's images. Decode rows: blocks whose
/// image pages (decode numbering) span k.
fn fill_masks(ids: &[u32], masks: &mut [u32], words: usize, pages: usize, decode_rows: usize) {
    let mut cum = 0usize;
    let mut run = 0usize;
    let mut b = 0usize;
    while b * cfg::BLOCK < ids.len() {
        let mut lo = usize::MAX;
        let mut hi = 0usize;
        let end = ids.len().min((b + 1) * cfg::BLOCK);
        for &id in &ids[b * cfg::BLOCK..end] {
            cum += usize::from(id == cfg::PAGE_TOKEN);
            if id != cfg::IMAGE_TOKEN {
                continue;
            }
            run += 1;
            if cum > 0 {
                set_bit(&mut masks[(cum - 1) * words..(cum - 1) * words + words], b);
            }
            let dp = decode_page(cum, run);
            lo = lo.min(dp);
            hi = hi.max(dp);
        }
        if lo > hi {
            b += 1;
            continue;
        }
        for k in lo..hi.min(decode_rows.saturating_sub(1)) + 1 {
            set_bit(&mut masks[(pages + k) * words..(pages + k) * words + words], b);
        }
        b += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `prompt.zig:171` (`port-added`: owning `Vec<u32>` inputs).
    #[test]
    fn page_coordinates_a_pages_markers_and_the_replys_pages() {
        const P: u32 = cfg::PAGE_TOKEN;
        const I: u32 = cfg::IMAGE_TOKEN;
        let mut p = positions(vec![0, P, I, I, 9, P, I, I, I, 10, 11]).unwrap();
        assert_eq!(p.tok, [0, 0, 1, 2, 3, 0, 1, 2, 3, 1, 2]);
        assert_eq!(p.page, [0, 1, 1, 1, 1, 2, 2, 2, 2, 0, 0]);
        assert_eq!(p.mask, [-1, 0, 0, 0, 0, 1, 1, 1, 1, -1, -1]);
        let mut s = Step::init(&p);
        let want = [
            Coord { tok: 3, page: 0, mask: -1 },
            Coord { tok: 4, page: 1, mask: 2 },
            Coord { tok: 5, page: 1, mask: 2 },
            Coord { tok: 4, page: 2, mask: 3 },
            Coord { tok: 4, page: 2, mask: -1 },
        ];
        for (id, w) in [12u32, P, 13, P, P].into_iter().zip(want) {
            assert_eq!(s.next(id), w);
        }
        let _ = &mut p;
    }

    /// Mirrors `prompt.zig:186`.
    #[test]
    fn a_marker_in_the_instruction_starts_the_replys_pages_and_images_before_any_marker_are_page_0s() {
        const P: u32 = cfg::PAGE_TOKEN;
        const I: u32 = cfg::IMAGE_TOKEN;
        let p = positions(vec![0, P, I, I, 7, P, 8, 9]).unwrap();
        assert_eq!(p.tok, [0, 0, 1, 2, 1, 3, 4, 5]);
        assert_eq!(p.page, [0, 1, 1, 1, 0, 1, 1, 1]);
        assert_eq!(p.mask, [-1, 0, 0, 0, -1, 0, 0, 0]);
        let q = positions(vec![0, I, I, I, P, I, I, 7, 8]).unwrap();
        assert_eq!(q.tok, [0, 1, 2, 3, 0, 1, 2, 4, 5]);
        assert_eq!(q.page, [0, 0, 0, 0, 1, 1, 1, 0, 0]);
        assert_eq!(q.mask, [-1, -1, -1, -1, 0, 0, 0, -1, -1]);
        assert_eq!(positions(vec![0, P, 5]), Err(Error::UocrNoImage));
    }
}
