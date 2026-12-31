//! Host row-record layout of the DeepSeek V4.1 Metal prompt chunk scratch:
//! where each row record's field runs among the records' ints.
//!
//! Host subset of `zig/src/families/deepseek_v41/metal/prompt_scratch.zig`
//! (`back` `:12`, `expert_rows` `:14`, `Rec` `:17`–`:40`) and its inline walk
//! (`:241`). `Scratch`'s Metal buffer, `init`, `layout`, `bytes`/`f32s`/
//! `i32s`, `metaAt`, `writeRows` and the prompt kernels stay device-bound.

/// Window rows before a chunk's first row in the linear window buffer
/// (`csa2_attn.zig:7  window` minus 1; `prompt_scratch.zig:12  back`).
pub const BACK: usize = 127;

/// Rows one routed-expert launch carries on the decode row kernels
/// (`prompt_scratch.zig:14  expert_rows`).
pub const EXPERT_ROWS: usize = 16;

/// Where each row record starts among the records' ints, for chunks of
/// `rows` rows (`prompt_scratch.zig:17  pub const Rec`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Rec {
    pub pos: usize,
    pub cpos: usize,
    pub dest: usize,
    pub vis: usize,
    pub wdest: usize,
    pub tdest: usize,
    pub swa: usize,
    pub comp: usize,
    pub iota: usize,
    pub ints: usize,
}

impl Rec {
    /// Upstream: `prompt_scratch.zig:29  Rec.of`.
    #[must_use]
    pub fn of(rows: usize) -> Rec {
        let pos = 0usize;
        let cpos = pos + rows;
        let dest = cpos + 2 * rows;
        let vis = dest + 2 * rows;
        let wdest = vis + 2 * rows;
        let tdest = wdest + 2 * rows;
        let swa = tdest + rows;
        let comp = swa + 8 * rows;
        let iota = comp + 8 * rows;
        let ints = iota + BACK + rows;
        Rec {
            pos,
            cpos,
            dest,
            vis,
            wdest,
            tdest,
            swa,
            comp,
            iota,
            ints,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `metal/prompt_scratch.zig:241` test "the records' places: each
    /// field a run of rows, the iota last".
    #[test]
    fn the_records_places_each_field_a_run_of_rows_the_iota_last() {
        let r = Rec::of(10);
        assert_eq!(r.pos, 0);
        assert_eq!(r.cpos, 10);
        assert_eq!(r.dest, 30);
        assert_eq!(r.vis, 50);
        assert_eq!(r.wdest, 70);
        assert_eq!(r.tdest, 90);
        assert_eq!(r.swa, 100);
        assert_eq!(r.comp, 180);
        assert_eq!(r.iota, 260);
        assert_eq!(r.ints, 260 + BACK + 10);
        assert_eq!(BACK, 127);
        assert_eq!(EXPERT_ROWS, 16);
    }
}
