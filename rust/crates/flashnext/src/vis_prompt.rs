//! An image prompt in the replay engine: its tower rows, where they sit, and
//! its frame (shifted, or the standard one).
//!
//! Port of `zig/src/families/flashnext/vis_prompt.zig` (297 lines) and its
//! walk (upstream's inline tests). The Metal row buffer and compiled prep
//! pipeline are carried as generic owned slots (`() ` on the host planner) so
//! the position and frame logic stays device-free.

/// An image's tokens: the prompt slot of its first, how many, its merged
/// grid, and its first row of the tower's rows.
///
/// Upstream: `vis_prompt.zig:6  pub const Span`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Span {
    pub at: u32,
    pub n: u32,
    pub mh: u32,
    pub mw: u32,
    pub row: u32,
}

/// The prompt's frame refusals (upstream's `error.BadImageSpans`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadImageSpans,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("BadImageSpans")
    }
}

impl std::error::Error for Error {}

/// Upstream: `vis_prompt.zig:9  pub const VisPrompt` (rows and prep are the
/// caller's device handles; the host planner uses `()`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VisPrompt<B = (), P = ()> {
    pub rows: B,
    pub spans: Vec<Span>,
    pub pos3: Vec<i32>,
    pub frame_end: u32,
    pub delta: i32,
    pub prep: P,
}

impl<B, P> VisPrompt<B, P> {
    /// Slot `slot`'s three positions: the frame's below its end, else the
    /// slot plus `delta` on all three.
    ///
    /// Upstream: `vis_prompt.zig:18  pub fn at`.
    pub fn at(&self, slot: usize) -> [i32; 3] {
        if slot < self.frame_end as usize {
            [
                self.pos3[slot * 3],
                self.pos3[slot * 3 + 1],
                self.pos3[slot * 3 + 2],
            ]
        } else {
            let v = slot as i32 + self.delta;
            [v, v, v]
        }
    }

    /// Rows `[pos, pos + n)`: the recorded kernels' position (`t`) and the
    /// multimodal kernel's three.
    ///
    /// Upstream: `vis_prompt.zig:23  pub fn positions`.
    pub fn positions(&self, pos: usize, n: usize, out_pos: &mut [i32], out3: &mut [i32]) {
        for i in 0..n {
            let p = self.at(pos + i);
            out_pos[i] = p[0];
            out3[i * 3..][..3].copy_from_slice(&p);
        }
    }

    /// Blocks `[from, to)`: each block's first row's three positions at
    /// `out[b * 3 ..]`, as fz_idx_pool_pos reads them.
    ///
    /// Upstream: `vis_prompt.zig:32  pub fn blockPositions`.
    pub fn block_positions(&self, out: &mut [i32], from: usize, to: usize) {
        for b in from..to {
            let p = self.at(4 * b);
            out[b * 3..][..3].copy_from_slice(&p);
        }
    }

    /// The image rows among prompt rows `[pos, pos + n)`: (row in the chunk,
    /// row in `rows`, count) a span.
    ///
    /// Upstream: `vis_prompt.zig:38  pub fn overlap`.
    pub fn overlap(s: Span, pos: usize, n: usize) -> Option<[usize; 3]> {
        let lo = pos.max(s.at as usize);
        let hi = (pos + n).min(s.at as usize + s.n as usize);
        if lo >= hi {
            return None;
        }
        Some([
            lo - pos,
            s.row as usize + (lo - s.at as usize),
            hi - lo,
        ])
    }
}

/// The total every image's tokens run past `max(rows, cols)`: the frame moves
/// by it.
///
/// Upstream: `vis_prompt.zig:64  pub fn shiftOf`.
pub fn shift_of(spans: &[Span]) -> i64 {
    let mut shift: i64 = 0;
    for s in spans {
        shift += i64::from(s.n) - i64::from(s.mh.max(s.mw));
    }
    shift
}

/// A request image's merged grid, as the replay engine's stream image carries
/// it (`lanes.stream.Image`).
pub trait GridImage {
    fn tokens(&self) -> u32;
    fn gh(&self) -> u32;
    fn gw(&self) -> u32;
}

/// A request's frame for the cache key: its shift (0, the text frame, for
/// none), each image's merge read from its grid.
///
/// Upstream: `vis_prompt.zig:73  pub fn frameKey`.
pub fn frame_key<I: GridImage>(images: &[I]) -> u32 {
    let mut shift: u64 = 0;
    for img in images {
        if img.tokens() == 0 {
            continue;
        }
        let merge = (((img.gh() * img.gw() / img.tokens()) as f64).sqrt()) as u64;
        if merge == 0 {
            continue;
        }
        shift += u64::from(img.tokens())
            - (u64::from(img.gh()) / merge).max(u64::from(img.gw()) / merge);
    }
    shift as u32
}

/// `get_rope_index`'s positions below the last image's end, shifted so the
/// text after it rotates at its own slot.
///
/// Upstream: `vis_prompt.zig:85  pub fn frame`.
///
/// # Errors
/// [`Error::BadImageSpans`] for malformed or overlapping spans.
pub fn frame(spans: &[Span]) -> Result<Vec<i32>, Error> {
    frame_by(spans, shift_of(spans))
}

/// `get_rope_index`'s own positions (the standard frame): a prefix keeps them
/// as images follow; later rows take `delta`.
///
/// Upstream: `vis_prompt.zig:90  pub fn standardFrame`.
///
/// # Errors
/// [`Error::BadImageSpans`] for malformed or overlapping spans.
pub fn standard_frame(spans: &[Span]) -> Result<Vec<i32>, Error> {
    frame_by(spans, 0)
}

fn frame_by(spans: &[Span], shift: i64) -> Result<Vec<i32>, Error> {
    if spans.is_empty() {
        return Ok(Vec::new());
    }
    let mut end: usize = 0;
    for s in spans {
        if s.mh == 0
            || s.mw == 0
            || s.n == 0
            || u64::from(s.n) != u64::from(s.mh) * u64::from(s.mw)
            || (s.at as usize) < end
        {
            return Err(Error::BadImageSpans);
        }
        end = s.at as usize + s.n as usize;
        if end > i32::MAX as usize {
            return Err(Error::BadImageSpans);
        }
    }
    let mut out = vec![0i32; end * 3];
    let mut cur: i64 = 0; // transformers' current_pos
    let mut slot: usize = 0;
    for s in spans {
        while slot < s.at as usize {
            let v = (cur + shift) as i32;
            out[slot * 3..][..3].copy_from_slice(&[v, v, v]);
            cur += 1;
            slot += 1;
        }
        for k in 0..s.n as usize {
            let t = cur + shift;
            let row = (k / s.mw as usize) as i64;
            let col = (k % s.mw as usize) as i64;
            out[(slot + k) * 3..][..3]
                .copy_from_slice(&[t as i32, (t + row) as i32, (t + col) as i32]);
        }
        slot += s.n as usize;
        cur += i64::from(s.mh.max(s.mw));
    }
    Ok(out)
}

/// Decode rows past the final image use the standard frame's offset; cache
/// and sampling slots stay unchanged.
///
/// Upstream: `vis_prompt.zig:163  pub fn decodePositions`.
pub fn decode_positions(out: &mut [u32], delta: i32) {
    if delta != 0 {
        for p in out {
            *p = (*p as i64 + i64::from(delta)) as u32;
        }
    }
}

/// A larger session retains every old block position; extra decode blocks
/// follow the last image's offset.
///
/// Upstream: `vis_prompt.zig:171  pub fn moveBlocks`.
pub fn move_blocks(out: &mut [i32], old: &[i32], delta: i32) {
    out[..old.len()].copy_from_slice(old);
    for b in old.len() / 3..out.len() / 3 {
        let v = 4 * b as i32 + delta;
        out[b * 3..][..3].copy_from_slice(&[v, v, v]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn prompt(pos3: Vec<i32>, frame_end: u32, spans: &[Span], delta: i32) -> VisPrompt {
        VisPrompt {
            rows: (),
            spans: spans.to_vec(),
            pos3,
            frame_end,
            delta,
            prep: (),
        }
    }

    /// Upstream: `vis_prompt.zig:180`.
    #[test]
    fn the_shifted_frame_text_after_the_last_image_at_its_slot_the_images_tokens_on_its_grid() {
        let p = frame(&[Span {
            at: 3,
            n: 6,
            mh: 2,
            mw: 3,
            row: 0,
        }])
        .unwrap();
        assert_eq!(9 * 3, p.len());
        assert_eq!(&[3, 3, 3, 4, 4, 4, 5, 5, 5], &p[0..9]);
        assert_eq!(
            &[
                6, 6, 6, 6, 6, 7, 6, 6, 8, 6, 7, 6, 6, 7, 7, 6, 7, 8
            ],
            &p[9..27]
        );
        let v = prompt(p, 9, &[], 0);
        let mut t = [0i32; 2];
        let mut t3 = [0i32; 6];
        v.positions(9, 2, &mut t, &mut t3);
        assert_eq!(&[9, 10], &t);
        assert_eq!(&[9, 9, 9, 10, 10, 10], &t3);
    }

    /// Upstream: `vis_prompt.zig:200`.
    #[test]
    fn two_images_each_starts_where_transformers_running_position_left_the_text() {
        let spans = [
            Span {
                at: 1,
                n: 4,
                mh: 2,
                mw: 2,
                row: 0,
            },
            Span {
                at: 7,
                n: 2,
                mh: 1,
                mw: 2,
                row: 4,
            },
        ];
        let p = frame(&spans).unwrap();
        assert_eq!(&[2, 2, 2], &p[0..3]);
        assert_eq!(
            &[3, 3, 3, 3, 3, 4, 3, 4, 3, 3, 4, 4],
            &p[3..15]
        );
        assert_eq!(&[5, 5, 5, 6, 6, 6], &p[15..21]);
        assert_eq!(&[7, 7, 7, 7, 7, 8], &p[21..27]);
        assert_eq!(
            frame(&[Span {
                at: 0,
                n: 5,
                mh: 2,
                mw: 2,
                row: 0
            }]),
            Err(Error::BadImageSpans)
        );
    }

    /// Upstream: `vis_prompt.zig:217`.
    #[test]
    fn the_standard_frame_a_prefixs_positions_whatever_images_follow_rows_past_the_last_image_at_slot_plus_delta() {
        let one = [Span {
            at: 3,
            n: 6,
            mh: 2,
            mw: 3,
            row: 0,
        }];
        let two = [
            one[0],
            Span {
                at: 12,
                n: 4,
                mh: 2,
                mw: 2,
                row: 6,
            },
        ];
        let p1 = standard_frame(&one).unwrap();
        let p2 = standard_frame(&two).unwrap();
        assert_eq!(&p1[..], &p2[..p1.len()]);
        assert_eq!(&[0, 0, 0, 1, 1, 1, 2, 2, 2], &p1[0..9]);
        let s1 = frame(&one).unwrap();
        let s2 = frame(&two).unwrap();
        assert_ne!(&s1[..], &s2[..s1.len()]);
        let v1 = prompt(p1, 9, &one, -shift_of(&one) as i32);
        let v2 = prompt(p2, 16, &two, -shift_of(&two) as i32);
        for slot in 9..12 {
            assert_eq!(v1.at(slot), v2.at(slot));
        }
        assert_eq!([6, 6, 6], v1.at(9));
        assert_eq!([11, 11, 11], v2.at(16));
        let mut bp = [0i32; 5 * 3];
        v2.block_positions(&mut bp, 0, 5);
        assert_eq!(
            &[0, 0, 0, 3, 3, 4, 3, 4, 5, 9, 9, 9, 11, 11, 11],
            &bp
        );
    }

    struct Image {
        gh: u32,
        gw: u32,
        tokens: u32,
    }

    impl GridImage for Image {
        fn tokens(&self) -> u32 {
            self.tokens
        }
        fn gh(&self) -> u32 {
            self.gh
        }
        fn gw(&self) -> u32 {
            self.gw
        }
    }

    /// Upstream: `vis_prompt.zig:250`.
    #[test]
    fn the_frame_key_the_shift_so_one_image_sets_states_fit_only_its_own_frame() {
        let empty: [Image; 0] = [];
        assert_eq!(0, frame_key(&empty));
        assert_eq!(
            3,
            frame_key(&[Image {
                gh: 4,
                gw: 6,
                tokens: 6
            }])
        );
        assert_eq!(
            3,
            frame_key(&[
                Image {
                    gh: 4,
                    gw: 6,
                    tokens: 6
                },
                Image {
                    gh: 2,
                    gw: 4,
                    tokens: 2
                }
            ])
        );
    }

    /// Upstream: `vis_prompt.zig:259`.
    #[test]
    fn the_rows_of_a_span_a_chunk_holds() {
        let s = Span {
            at: 10,
            n: 20,
            mh: 4,
            mw: 5,
            row: 7,
        };
        assert_eq!(None, VisPrompt::<(), ()>::overlap(s, 0, 10));
        assert_eq!(Some([5, 7, 5]), VisPrompt::<(), ()>::overlap(s, 5, 10));
        assert_eq!(Some([0, 12, 15]), VisPrompt::<(), ()>::overlap(s, 15, 100));
    }

    /// Upstream: `vis_prompt.zig:266`.
    #[test]
    fn flash_next_standard_frame_malformed_spans_refuse_before_allocation_or_position_writes() {
        for s in [
            Span {
                at: 0,
                n: 0,
                mh: 0,
                mw: 0,
                row: 0,
            },
            Span {
                at: 0,
                n: 1,
                mh: 0,
                mw: 1,
                row: 0,
            },
            Span {
                at: 0,
                n: 1,
                mh: 65536,
                mw: 65536,
                row: 0,
            },
            Span {
                at: u32::MAX,
                n: 1,
                mh: 1,
                mw: 1,
                row: 0,
            },
        ] {
            assert_eq!(standard_frame(&[s]), Err(Error::BadImageSpans));
            assert_eq!(frame(&[s]), Err(Error::BadImageSpans));
        }
        let out_of_order = [
            Span {
                at: 4,
                n: 4,
                mh: 2,
                mw: 2,
                row: 0,
            },
            Span {
                at: 1,
                n: 1,
                mh: 1,
                mw: 1,
                row: 4,
            },
        ];
        assert_eq!(standard_frame(&out_of_order), Err(Error::BadImageSpans));
        assert_eq!(standard_frame(&[]).unwrap().len(), 0);
    }

    /// Upstream: `vis_prompt.zig:283`.
    #[test]
    fn flash_next_standard_frame_chunked_and_resumed_positions_equal_a_fresh_image_append() {
        let spans = [
            Span {
                at: 3,
                n: 6,
                mh: 2,
                mw: 3,
                row: 0,
            },
            Span {
                at: 12,
                n: 4,
                mh: 2,
                mw: 2,
                row: 6,
            },
        ];
        let first = standard_frame(&spans[0..1]).unwrap();
        let both = standard_frame(&spans).unwrap();
        let old = prompt(first, 9, &spans[0..1], -3);
        let fresh = prompt(both, 16, &spans, -5);
        let mut whole = [0i32; 24];
        let mut whole3 = [0i32; 72];
        fresh.positions(0, 24, &mut whole, &mut whole3);
        for chunk in [1usize, 2, 4, 7, 16] {
            let mut resumed = [0i32; 24];
            let mut resumed3 = [0i32; 72];
            old.positions(0, 12, &mut resumed[0..12], &mut resumed3[0..36]);
            let mut at: usize = 12;
            while at < 24 {
                let n = chunk.min(24 - at);
                fresh.positions(
                    at,
                    n,
                    &mut resumed[at..][..n],
                    &mut resumed3[at * 3..][..n * 3],
                );
                at += n;
            }
            assert_eq!(&whole, &resumed);
            assert_eq!(&whole3, &resumed3);
        }
        assert_eq!([6, 6, 6], fresh.at(9));
        assert_eq!([9, 9, 9], fresh.at(12));
        assert_eq!([19, 19, 19], fresh.at(24));
    }

    /// Upstream: `vis_prompt.zig:301`.
    #[test]
    fn flash_next_standard_frame_mixed_decode_windows_keep_independent_offsets_and_sampling_slots() {
        use crate::batch_meta::{Plan, Window};
        let windows = [
            Window {
                slot: 0,
                pos: 16,
                rows: 3,
            },
            Window {
                slot: 1,
                pos: 27,
                rows: 2,
            },
        ];
        let plan = Plan::init(&windows, 64).unwrap();
        let mut positions = plan.positions;
        decode_positions(&mut positions[plan.starts[0]..][..windows[0].rows as usize], -5);
        decode_positions(&mut positions[plan.starts[1]..][..windows[1].rows as usize], 0);
        assert_eq!(&[11, 12, 13, 27, 28], &positions[0..plan.total]);
        assert_eq!(&[17, 18, 19, 28, 29], &plan.keys[0..plan.total]);
        let mut solo = [16u32, 17, 18];
        decode_positions(&mut solo, -5);
        assert_eq!(&solo, &positions[0..3]);
    }

    /// Upstream: `vis_prompt.zig:313`.
    #[test]
    fn flash_next_standard_frame_session_growth_preserves_image_axes_and_extends_only_decode_blocks() {
        let spans = [Span {
            at: 3,
            n: 6,
            mh: 2,
            mw: 3,
            row: 0,
        }];
        let pos = standard_frame(&spans).unwrap();
        let vis = prompt(pos, 9, &spans, -3);
        let mut old = [0i32; 12];
        vis.block_positions(&mut old, 0, 4);
        let mut moved = [0i32; 24];
        move_blocks(&mut moved, &old, -3);
        let mut fresh = [0i32; 24];
        vis.block_positions(&mut fresh, 0, 8);
        assert_eq!(&fresh, &moved);
        assert_eq!(&[0, 0, 0, 3, 3, 4, 3, 4, 5, 9, 9, 9], &moved[0..12]);
        assert_eq!(
            &[13, 13, 13, 17, 17, 17, 21, 21, 21, 25, 25, 25],
            &moved[12..24]
        );
    }
}
