//! A lane round's plan on the device; launches depend only on its `Shape`,
//! so one graph serves any streams and caches.
//!
//! Host subset of `zig/src/families/qwen3_5/backend/hip/forward/plan.zig`
//! (the layout, plan-buffer fill and launch-argument offsets) and its two
//! pure host tests. The HIP buffers and upload stay device-bound gaps.

use crate::round_shape::Shape;

/// Where each array sits in the plan buffer, in 4-byte words (the 8-byte
/// arrays on even words) (`plan.zig:14  pub const Layout`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Layout {
    pub layers: usize,
    pub tokens: usize,
    pub pos: usize,
    pub slot: usize,
    pub first: usize,
    pub count: usize,
    pub keep: usize,
    pub desc: usize,
    pub snaps: usize,
    pub words: usize,
    pub rope: usize,
    pub rotary: usize,
}

fn align2(n: usize) -> usize {
    (n + 1) & !1usize
}

impl Layout {
    /// Upstream: `plan.zig:32  pub fn of`.
    #[must_use]
    pub fn of(rows: usize, slots: usize, layers: usize) -> Layout {
        let tokens = 0;
        let pos = rows;
        let slot = 2 * rows;
        let first = 3 * rows;
        let count = first + slots;
        let keep = count + slots;
        let desc = align2(keep + slots);
        let snaps = desc + 2 * slots;
        let rope = snaps + 4 * layers;
        let rotary = rope + 3 * rows;
        let words = rotary + rows;
        Layout {
            layers,
            tokens,
            pos,
            slot,
            first,
            count,
            keep,
            desc,
            snaps,
            words,
            rope,
            rotary,
        }
    }
}

/// Device bytes a plan of `rows` rows over `layers` layers holds
/// (`plan.zig:58  pub fn deviceBytes`).
#[must_use]
pub fn device_bytes(rows: usize, layers: usize) -> usize {
    4 * Layout::of(rows, rows + 1, layers).words
}

fn put64(w: &mut [u32], v: u64) {
    w[0] = v as u32;
    w[1] = (v >> 32) as u32;
}

/// One stream's window of a round: its descriptor, the slot its first row
/// takes, its tokens (`plan.zig:72  pub const Window`).
#[derive(Clone, Copy, Debug)]
pub struct Window<'a> {
    pub desc: u64,
    pub pos: usize,
    pub tokens: &'a [u32],
    pub shift: i32,
}

/// Writes the round into the pinned words: windows, the scratch slot's `pad`
/// rows, each linear layer's snapshots (`plan.zig:102  pub fn fill`).
pub fn fill(
    l: Layout,
    shape: Shape,
    windows: &[Window<'_>],
    scratch: u64,
    snaps: &[[u64; 2]],
    w: &mut [u32],
) {
    let slots = shape.slots as usize;
    let rows = shape.rows as usize;
    let mut at: usize = 0;
    for (s, win) in windows.iter().enumerate() {
        w[l.first + s] = at as u32;
        w[l.count + s] = win.tokens.len() as u32;
        w[l.keep + s] = u32::MAX;
        put64(&mut w[l.desc + 2 * s..], win.desc);
        for (i, &t) in win.tokens.iter().enumerate() {
            w[l.tokens + at + i] = t;
            w[l.pos + at + i] = (win.pos + i) as u32;
            w[l.slot + at + i] = s as u32;
            let rp = (win.pos + i) as i32 + win.shift;
            for axis in 0..3 {
                w[l.rope + 3 * (at + i) + axis] = rp as u32;
            }
            w[l.rotary + at + i] = rp as u32;
        }
        at += win.tokens.len();
    }
    // slots past the streams' are empty and the last is the scratch slot, where padding rows run from its start
    if slots >= 1 {
        for s in windows.len()..slots - 1 {
            w[l.first + s] = 0;
            w[l.count + s] = 0;
            w[l.keep + s] = u32::MAX;
            put64(&mut w[l.desc + 2 * s..], 0);
        }
        let pad = rows - at;
        w[l.first + slots - 1] = at as u32;
        w[l.count + slots - 1] = pad as u32;
        w[l.keep + slots - 1] = u32::MAX;
        put64(&mut w[l.desc + 2 * (slots - 1)..], scratch);
        for i in 0..pad {
            w[l.tokens + at + i] = 0;
            w[l.pos + at + i] = i as u32;
            w[l.slot + at + i] = (slots - 1) as u32;
            for axis in 0..3 {
                w[l.rope + 3 * (at + i) + axis] = i as u32;
            }
            w[l.rotary + at + i] = i as u32;
        }
    }
    for (i, pair) in snaps.iter().enumerate() {
        put64(&mut w[l.snaps + 4 * i..], pair[0]);
        put64(&mut w[l.snaps + 4 * i + 2..], pair[1]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `plan.zig:146` test "layout keeps the eight-byte arrays on even words".
    #[test]
    fn plan_layout_keeps_eight_byte_arrays_on_even_words() {
        let l = Layout::of(5, 4, 3);
        assert!(l.desc % 2 == 0 && l.snaps % 2 == 0);
        assert!(l.words >= l.snaps + 12);
        assert_eq!(4 * Layout::of(5, 6, 3).words, device_bytes(5, 3));
    }

    /// Mirrors `plan.zig:152` test "round rotary metadata keeps each lane's shift separate from physical cache positions".
    #[test]
    fn plan_round_rotary_metadata_separates_shift_from_cache_positions() {
        let l = Layout::of(5, 3, 0);
        assert!(l.words <= 128);
        let mut words = [0u32; 128];
        let windows = [
            Window {
                desc: 0x1000,
                pos: 10,
                tokens: &[5, 6],
                shift: -3,
            },
            Window {
                desc: 0x2000,
                pos: 20,
                tokens: &[7],
                shift: -9,
            },
        ];
        fill(
            l,
            Shape {
                rows: 5,
                slots: 3,
                span: 64,
            },
            &windows,
            0x3000,
            &[],
            &mut words,
        );
        assert_eq!([10, 11, 20, 0, 1], words[l.pos..][..5]);
        assert_eq!(
            [7, 7, 7, 8, 8, 8, 11, 11, 11, 0, 0, 0, 1, 1, 1],
            words[l.rope..][..15]
        );
        assert_eq!([7, 8, 11, 0, 1], words[l.rotary..][..5]);
    }
}
