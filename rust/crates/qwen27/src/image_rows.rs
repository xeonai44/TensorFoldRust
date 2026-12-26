//! A round's rows under M-RoPE: each window's rope positions from its slot's
//! images, and the rows image rows replace.
//!
//! Port of the host half of `zig/src/families/qwen27/image_rows.zig` (95
//! lines): `placeRows` and the upstream test over host slices. The Metal
//! `place` over `gpu_frame.Frame` buffers stays a device gap; the image rows
//! reference is modelled as a buffer-row token.

use tensorfold_core::image_rows::{cut, Span};
use tensorfold_core::qwen_vl_rope::Layout as RopeLayout;

use crate::round_plan::Round;

/// A prompt pass's images: the stream in `slot` takes `rows` at its spans
/// (image_rows.zig:11 `Images`; `rows` is the host buffer-row token).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Images<'a> {
    pub slot: u32,
    pub rows: usize,
    pub spans: &'a [Span],
}

/// What a round's forward reads beyond today's: M-RoPE's pair bounds (0:
/// plain), and image rows to take (image_rows.zig:14 `Placed`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Placed {
    pub h_end: u32,
    pub w_end: u32,
    pub images: Option<usize>,
}

/// `place` on the rope planes (`cap` rows apart) and takes as slices
/// (image_rows.zig:25 `placeRows`).
#[must_use]
pub fn place_rows(
    pos: &mut [i32],
    takes: &mut [i32],
    cap: usize,
    rope: &[RopeLayout],
    images: Option<Images<'_>>,
    sections: [usize; 3],
    round: &Round,
) -> Placed {
    let any = round.slots.iter().any(|&slot| rope[slot as usize].count > 0);
    if !any {
        return Placed::default();
    }
    let mut grid = false;
    let mut took = false;
    for ((&slot, window), &first) in round
        .slots
        .iter()
        .zip(round.windows.iter())
        .zip(round.firsts.iter())
    {
        let l = &rope[slot as usize];
        for i in 0..window.parents.len() {
            let row = first as usize + i;
            let p = round.feed_positions[row] as u32;
            let x = l.position(p);
            pos[row] = x[0];
            pos[cap + row] = x[1];
            pos[2 * cap + row] = x[2];
            grid = grid || x[1] != x[0] || x[2] != x[0];
            takes[row] = -1;
            if let Some(im) = images {
                if im.slot == slot {
                    for &s in im.spans {
                        if let Some(c) = cut(s, p as usize, p as usize + 1) {
                            takes[row] = c.row as i32;
                            took = true;
                        }
                    }
                }
            }
        }
    }
    let mut out = Placed {
        images: if took { images.map(|im| im.rows) } else { None },
        ..Placed::default()
    };
    if grid {
        out.h_end = (3 * sections[1]) as u32;
        out.w_end = (3 * sections[2]) as u32;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::round_plan::{Input, Round};
    use tensorfold_core::qwen_vl_rope::{Ids, Image};

    struct Fake {
        pos: Vec<i32>,
        takes: Vec<i32>,
    }

    fn fake_frame() -> Fake {
        Fake {
            pos: vec![0; 3 * 128],
            takes: vec![0; 128],
        }
    }

    fn place_on(f: &mut Fake, rope: &[RopeLayout], images: Option<Images<'_>>, round: &Round) -> Placed {
        for (dst, &p) in f.pos.iter_mut().zip(round.feed_positions.iter()) {
            *dst = p;
        }
        place_rows(
            &mut f.pos,
            &mut f.takes,
            128,
            rope,
            images,
            [11, 11, 10],
            round,
        )
    }

    /// Mirrors image_rows.zig:55: a text round keeps its positions; an image
    /// chunk gets planes, shifted text and its takes.
    #[test]
    fn a_text_round_keeps_its_positions_an_image_chunk_gets_planes_shifted_text_and_its_takes() {
        let ids = Ids {
            start: 50,
            image: 51,
            end: 52,
        };
        let prompt = [7u32, 50, 51, 51, 51, 51, 51, 51, 52, 9];
        let img = [Image {
            at: 2,
            gh: 4,
            gw: 6,
            tokens: 6,
        }];
        let mut rope = [RopeLayout::default(); 8];
        rope[1] = RopeLayout::init(&prompt, &img, ids, 2).unwrap();
        let mut f = fake_frame();
        let text_ids = [1u32, 2];
        let text = Round::init(
            &[Input {
                slot: 0,
                start: 5,
                capacity: 64,
                ids: &text_ids,
                parents: None,
            }],
            4,
            2,
            100,
        )
        .unwrap();
        assert_eq!(Placed::default(), place_on(&mut f, &rope, None, &text));
        let chunk = Round::init(
            &[Input {
                slot: 1,
                start: 0,
                capacity: 64,
                ids: &prompt,
                parents: None,
            }],
            4,
            2,
            100,
        )
        .unwrap();
        let spans = [Span {
            at: 2,
            n: 6,
            row: 30,
            image: 0,
        }];
        let images = Images {
            slot: 1,
            rows: 7,
            spans: &spans,
        };
        let placed = place_on(&mut f, &rope, Some(images), &chunk);
        assert_eq!(33, placed.h_end);
        assert_eq!(30, placed.w_end);
        assert_eq!(Some(7), placed.images);
        assert_eq!(&[0, 1, 2, 2, 2, 2, 2, 2, 5, 6], &f.pos[0..10]);
        assert_eq!(&[0, 1, 2, 2, 2, 3, 3, 3, 5, 6], &f.pos[128..138]);
        assert_eq!(&[0, 1, 2, 3, 4, 2, 3, 4, 5, 6], &f.pos[256..266]);
        assert_eq!(&[-1, -1, 30, 31, 32, 33, 34, 35, -1, -1], &f.takes[0..10]);
        let step_ids = [3u32];
        let step = Round::init(
            &[Input {
                slot: 1,
                start: 12,
                capacity: 64,
                ids: &step_ids,
                parents: None,
            }],
            4,
            2,
            100,
        )
        .unwrap();
        assert_eq!(Placed::default(), place_on(&mut f, &rope, None, &step));
        assert_eq!(9, f.pos[0]);
    }
}
