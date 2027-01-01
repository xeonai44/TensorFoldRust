//! Host layout arithmetic for the GLM-5.3 Metal window buffers and dense
//! dispatch groups.
//!
//! Port of the pure host sizing and group planning of
//! `zig/src/families/glm_dsa/gpu.zig` (`max_rows`/`slots`/`max_experts`/
//! `gu_cap`/`prompt_rows`, `Groups`, `Packed.init`'s group lists,
//! `Prompt.init` and `Scratch.init` byte sizes). Metal buffer allocation,
//! uploads and kernel encoders stay device gaps.

use tensorfold_core::exlr8_pack::Range;

use crate::config::Config;

/// The most rows a window takes.
///
/// Upstream: `gpu.zig:83  pub const max_rows`.
pub const MAX_ROWS: usize = 16;

/// The picks a row routes: eight experts and the shared one.
///
/// Upstream: `gpu.zig:84  pub const slots`.
pub const SLOTS: usize = 9;

/// A window's distinct experts at most (every pick its own, and the shared one).
///
/// Upstream: `gpu.zig:86  pub const max_experts`.
pub const MAX_EXPERTS: usize = MAX_ROWS * 8 + 1;

/// The gate/up jobs before the down ones.
///
/// Upstream: `gpu.zig:87  pub const gu_cap`.
pub const GU_CAP: usize = MAX_EXPERTS * 2 * 16;

/// The rows a prompt window takes at most.
///
/// Upstream: `gpu.zig:90  pub const prompt_rows`.
pub const PROMPT_ROWS: usize = 512;

/// The DSA indexer's split count used by the partial-score scratch.
///
/// Upstream: `kernels.zig:78  pub const splits`.
pub const SPLITS: usize = 16;

/// A window row's `Row` extern struct: four `u32` fields.
///
/// Upstream: `kernels.zig:10  pub const Row`.
pub const ROW_BYTES: usize = 16;

/// An EXLR8 `Job` extern struct: twelve `u32` fields.
///
/// Upstream: `exlr8_job.zig:36  pub const Job`.
pub const JOB_BYTES: usize = 48;

/// The route buffer's size for each of the nine route slots.
///
/// Upstream: `gpu.zig:220  device.buffer(64 << 10, ...)`.
pub const ROUTE_BUFFER_BYTES: usize = 64 << 10;

/// A device buffer is allocated at least this many bytes.
///
/// Upstream: `gpu.zig:13`/`:153`/`:219` `@max(bytes.len, 16)`.
pub const MIN_BUFFER_BYTES: usize = 16;

/// A layout size could not be represented.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LayoutError {
    /// A product, sum or `u32` field overflowed.
    Overflow,
    /// Dense group input ranges index past the jobs list.
    DispatchMismatch,
}

impl std::fmt::Display for LayoutError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            LayoutError::Overflow => "Overflow",
            LayoutError::DispatchMismatch => "DispatchMismatch",
        })
    }
}

impl std::error::Error for LayoutError {}

fn add(a: usize, b: usize) -> Result<usize, LayoutError> {
    a.checked_add(b).ok_or(LayoutError::Overflow)
}

fn mul(a: usize, b: usize) -> Result<usize, LayoutError> {
    a.checked_mul(b).ok_or(LayoutError::Overflow)
}

fn usz(v: u32) -> usize {
    v as usize
}

/// A run of dense groups in the layer's group buffers.
///
/// Upstream: `gpu.zig:19  pub const Groups`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Groups {
    pub off: usize,
    pub count: usize,
    pub off8: usize,
    pub count8: usize,
}

/// The dense group lists `Packed.init` builds from a layer's dispatch
/// ranges and its dense jobs' output counts.
///
/// Upstream: `gpu.zig:32  Packed.init` (the group-list loop at `:37`-`:46`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DenseGroups {
    /// `(job, 32-row block)` pairs in dispatch order.
    pub group_list: Vec<[u32; 2]>,
    /// `(job, 8-row block)` pairs for narrow windows.
    pub list8: Vec<[u32; 2]>,
    /// One range per dispatch.
    pub ranges: Vec<Groups>,
}

/// Build the 32-row and 8-row dense group lists for `outs` (each dense job's
/// output count) over `dispatches`.
///
/// Upstream: `gpu.zig:37-46`.
///
/// # Errors
/// [`LayoutError::DispatchMismatch`] when a dispatch range names a job
/// outside `outs`, and [`LayoutError::Overflow`] when an offset or block
/// index does not fit.
pub fn dense_groups(outs: &[u32], dispatches: &[Range]) -> Result<DenseGroups, LayoutError> {
    let mut group_list: Vec<[u32; 2]> = Vec::new();
    let mut list8: Vec<[u32; 2]> = Vec::new();
    let mut ranges = Vec::with_capacity(dispatches.len());
    for r in dispatches {
        let off = mul(group_list.len(), 8)?;
        let off8 = mul(list8.len(), 8)?;
        let mut j = r.lo;
        while j < r.hi {
            let job = *outs.get(usz(j)).ok_or(LayoutError::DispatchMismatch)?;
            let n32 = add(usz(job), 31)? / 32;
            for b in 0..n32 {
                let b32 = u32::try_from(b).map_err(|_| LayoutError::Overflow)?;
                group_list.push([j, b32]);
            }
            let n8 = add(usz(job), 7)? / 8;
            for b in 0..n8 {
                let b32 = u32::try_from(b).map_err(|_| LayoutError::Overflow)?;
                list8.push([j, b32]);
            }
            j = j.checked_add(1).ok_or(LayoutError::Overflow)?;
        }
        let after = mul(group_list.len(), 8)?;
        let after8 = mul(list8.len(), 8)?;
        ranges.push(Groups {
            off,
            count: (after - off) / 8,
            off8,
            count8: (after8 - off8) / 8,
        });
    }
    Ok(DenseGroups {
        group_list,
        list8,
        ranges,
    })
}

/// Byte sizes for a prompt window's buffers.
///
/// Upstream: `gpu.zig:130  Prompt.init` (`sizes` at `:142`-`:151`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PromptSizes {
    pub tiles: u32,
    pub gu_cap: u32,
    pub h: usize,
    pub x: usize,
    pub rot: usize,
    pub proj: usize,
    pub q_resid: usize,
    pub qq: usize,
    pub qidx: usize,
    pub olat: usize,
    pub o: usize,
    pub keys: usize,
    pub score: usize,
    pub logits: usize,
    pub rows: usize,
    pub ids: usize,
    pub rows_mtp: usize,
    pub ids_mtp: usize,
    pub picks: usize,
    pub idx: usize,
    pub pick: usize,
    pub wts8: usize,
    pub gu: usize,
    pub act: usize,
    pub arot: usize,
    pub z: usize,
    pub wts: usize,
    pub sv: usize,
    pub suh: usize,
    pub members: usize,
    pub jobs: usize,
    pub dispatch: usize,
}

impl PromptSizes {
    /// The prompt window's tiles, gate/up capacity and buffer byte sizes.
    ///
    /// Upstream: `gpu.zig:131-152`.
    ///
    /// # Errors
    /// [`LayoutError::Overflow`] when a size or the `u32` tile/capacity fields
    /// overflow.
    pub fn of(c: &Config, context: u32) -> Result<Self, LayoutError> {
        let p = PROMPT_ROWS;
        let nh = usz(c.local_heads());
        let s = mul(p, SLOTS)?;
        let loc = mul(usz(c.local_halves()), 128)?;
        // (P * (topk + 1) + 31) / 32 + experts + 2
        let picks = add(usz(c.topk), 1)?;
        let tiles = add(add(add(mul(p, picks)?, 31)? / 32, usz(c.experts))?, 2)?;
        let tiles_u32 = u32::try_from(tiles).map_err(|_| LayoutError::Overflow)?;
        let cap_usize = mul(tiles, 32)?;
        let gu_cap = u32::try_from(cap_usize).map_err(|_| LayoutError::Overflow)?;
        let ctx = usz(context);
        let hidden = usz(c.hidden);
        let q_lora = usz(c.q_lora);
        let q_head = usz(c.q_head());
        let i_heads = usz(c.i_heads);
        let i_dim = usz(c.i_dim);
        let kv_lora = usz(c.kv_lora);
        let v_dim = usz(c.v_dim);
        let i_topk = usz(c.i_topk);
        let experts = usz(c.experts);
        let topk = usz(c.topk);
        let four = 4usize;
        let jobs = mul(add(cap_usize, mul(tiles, 48)?)?, JOB_BYTES)?;
        Ok(PromptSizes {
            tiles: tiles_u32,
            gu_cap,
            h: mul(mul(p, hidden)?, four)?,
            x: mul(mul(p, hidden)?, four)?,
            rot: mul(mul(p, 16384)?, four)?,
            proj: mul(mul(p, 2784)?, four)?,
            q_resid: mul(mul(p, q_lora)?, four)?,
            qq: mul(mul(mul(p, nh)?, q_head)?, four)?,
            qidx: mul(mul(mul(p, i_heads)?, i_dim)?, four)?,
            olat: mul(mul(mul(p, nh)?, kv_lora)?, four)?,
            o: mul(mul(mul(p, nh)?, v_dim)?, four)?,
            keys: mul(mul(p, i_topk)?, four)?,
            score: mul(mul(p, ctx)?, four)?,
            logits: mul(mul(p, experts)?, four)?,
            rows: mul(p, ROW_BYTES)?,
            ids: mul(p, four)?,
            pick: mul(mul(p, topk)?, four)?,
            rows_mtp: mul(p, ROW_BYTES)?,
            ids_mtp: mul(p, four)?,
            picks: mul(p, four)?,
            idx: mul(p, four)?,
            wts8: mul(mul(p, topk)?, four)?,
            gu: mul(mul(mul(s, 2)?, loc)?, four)?,
            act: mul(mul(s, loc)?, four)?,
            arot: mul(mul(s, loc)?, four)?,
            z: mul(mul(s, hidden)?, four)?,
            wts: mul(s, four)?,
            sv: mul(s, four)?,
            suh: mul(s, four)?,
            members: mul(mul(tiles, 64)?, four)?,
            jobs,
            dispatch: 32,
        })
    }
}

/// Byte sizes for a 16-row window's scratch buffers.
///
/// Upstream: `gpu.zig:200  Scratch.init` (`sizes` at `:209`-`:218`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScratchSizes {
    pub context: u32,
    pub h: usize,
    pub x: usize,
    pub proj: usize,
    pub q_resid: usize,
    pub rot: usize,
    pub q: usize,
    pub qidx: usize,
    pub qlat: usize,
    pub qrope: usize,
    pub score: usize,
    pub keys: usize,
    pub rows: usize,
    pub partial: usize,
    pub olat: usize,
    pub o: usize,
    pub y: usize,
    pub logits: usize,
    /// One 64 KiB buffer per route slot.
    pub route: [usize; SLOTS],
    pub gu: usize,
    pub act: usize,
    pub arot: usize,
    pub z: usize,
    pub wts: usize,
    pub sv: usize,
    pub suh: usize,
    pub moe_jobs: usize,
    pub members: usize,
    pub dispatch: usize,
}

impl ScratchSizes {
    /// The scratch window's buffer byte sizes.
    ///
    /// Upstream: `gpu.zig:201-220`.
    ///
    /// # Errors
    /// [`LayoutError::Overflow`] when a size does not fit `usize`.
    pub fn of(c: &Config, context: u32) -> Result<Self, LayoutError> {
        let r = MAX_ROWS;
        let nh = usz(c.local_heads());
        let p = mul(r, SLOTS)?;
        let four = 4usize;
        let hidden = usz(c.hidden);
        let q_lora = usz(c.q_lora);
        let q_head = usz(c.q_head());
        let i_heads = usz(c.i_heads);
        let i_dim = usz(c.i_dim);
        let kv_lora = usz(c.kv_lora);
        let rope = usz(c.rope);
        let v_dim = usz(c.v_dim);
        let i_topk = usz(c.i_topk);
        let experts = usz(c.experts);
        let moe_inter = usz(c.moe_inter);
        let ctx = usz(context);
        let partial = mul(mul(mul(r, nh)?, SPLITS)?, mul(514, four)?)?;
        let moe_jobs = mul(add(GU_CAP, mul(MAX_EXPERTS, 48)?)?, JOB_BYTES)?;
        let members = mul(mul(mul(MAX_EXPERTS, 2)?, r)?, four)?;
        Ok(ScratchSizes {
            context,
            h: mul(mul(r, hidden)?, four)?,
            x: mul(mul(r, hidden)?, four)?,
            proj: mul(mul(r, 2784)?, four)?,
            q_resid: mul(mul(r, q_lora)?, four)?,
            rot: mul(mul(r, 16384)?, four)?,
            q: mul(mul(mul(r, nh)?, q_head)?, four)?,
            qidx: mul(mul(mul(r, i_heads)?, i_dim)?, four)?,
            qlat: mul(mul(mul(r, nh)?, kv_lora)?, four)?,
            qrope: mul(mul(mul(r, nh)?, rope)?, four)?,
            score: mul(mul(r, ctx)?, four)?,
            keys: mul(mul(r, i_topk)?, four)?,
            rows: mul(r, ROW_BYTES)?,
            partial,
            olat: mul(mul(mul(r, nh)?, kv_lora)?, four)?,
            o: mul(mul(mul(r, nh)?, v_dim)?, four)?,
            y: mul(mul(mul(2, r)?, hidden)?, four)?,
            logits: mul(mul(r, experts)?, four)?,
            route: [ROUTE_BUFFER_BYTES; SLOTS],
            gu: mul(mul(mul(p, 2)?, moe_inter)?, four)?,
            act: mul(mul(p, moe_inter)?, four)?,
            arot: mul(mul(p, moe_inter)?, four)?,
            z: mul(mul(p, hidden)?, four)?,
            wts: mul(p, four)?,
            sv: mul(p, four)?,
            suh: mul(p, four)?,
            moe_jobs,
            members,
            dispatch: 32,
        })
    }
}

/// The byte count `device.buffer` is called with: `@max(size, 16)`.
///
/// Upstream: `gpu.zig:13`/`:153`/`:219`.
#[must_use]
pub fn buffer_bytes(size: usize) -> usize {
    size.max(MIN_BUFFER_BYTES)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Port-added: the prompt/scratch formulas match the default GLM-5.3
    /// geometry at context 4096, and the group planner mirrors `Packed.init`.
    #[test]
    fn port_added_prompt_scratch_sizes_and_dense_groups_match_upstream() {
        let c = Config::default();
        let p = PromptSizes::of(&c, 4096).unwrap();
        // P=512, topk=8, experts=256: (512*9+31)/32 + 256 + 2 = 144 + 258 = 402
        assert_eq!(p.tiles, 402);
        assert_eq!(p.gu_cap, 402 * 32);
        assert_eq!(p.h, 512 * 6144 * 4);
        assert_eq!(p.x, p.h);
        assert_eq!(p.rot, 512 * 16384 * 4);
        assert_eq!(p.proj, 512 * 2784 * 4);
        assert_eq!(p.q_resid, 512 * 2048 * 4);
        assert_eq!(p.qq, 512 * 64 * 256 * 4);
        assert_eq!(p.qidx, 512 * 32 * 128 * 4);
        assert_eq!(p.olat, 512 * 64 * 512 * 4);
        assert_eq!(p.o, 512 * 64 * 256 * 4);
        assert_eq!(p.keys, 512 * 2048 * 4);
        assert_eq!(p.score, 512 * 4096 * 4);
        assert_eq!(p.logits, 512 * 256 * 4);
        assert_eq!(p.rows, 512 * 16);
        assert_eq!(p.rows_mtp, p.rows);
        assert_eq!(p.ids, 2048);
        assert_eq!(p.pick, 512 * 8 * 4);
        assert_eq!(p.ids_mtp, 2048);
        assert_eq!(p.picks, 2048);
        assert_eq!(p.idx, 2048);
        assert_eq!(p.wts8, p.pick);
        assert_eq!(p.gu, 512 * 9 * 2 * 2048 * 4);
        assert_eq!(p.act, 512 * 9 * 2048 * 4);
        assert_eq!(p.arot, p.act);
        assert_eq!(p.z, 512 * 9 * 6144 * 4);
        assert_eq!(p.wts, 512 * 9 * 4);
        assert_eq!(p.sv, p.wts);
        assert_eq!(p.suh, p.wts);
        assert_eq!(p.members, 402 * 64 * 4);
        assert_eq!(p.jobs, (12864 + 402 * 48) * 48);
        assert_eq!(p.dispatch, 32);

        let s = ScratchSizes::of(&c, 4096).unwrap();
        assert_eq!(s.context, 4096);
        assert_eq!(s.h, 16 * 6144 * 4);
        assert_eq!(s.proj, 16 * 2784 * 4);
        assert_eq!(s.rot, 16 * 16384 * 4);
        assert_eq!(s.q, 16 * 64 * 256 * 4);
        assert_eq!(s.qrope, 16 * 64 * 64 * 4);
        assert_eq!(s.score, 16 * 4096 * 4);
        assert_eq!(s.rows, 16 * 16);
        assert_eq!(s.partial, 16 * 64 * 16 * 514 * 4);
        assert_eq!(s.y, 2 * 16 * 6144 * 4);
        assert_eq!(s.route, [65536; 9]);
        assert_eq!(s.gu, 16 * 9 * 2 * 2048 * 4);
        assert_eq!(s.act, 16 * 9 * 2048 * 4);
        assert_eq!(s.z, 16 * 9 * 6144 * 4);
        assert_eq!(s.wts, 16 * 9 * 4);
        assert_eq!(s.moe_jobs, (129 * 2 * 16 + 129 * 48) * 48);
        assert_eq!(s.members, 129 * 2 * 16 * 4);
        assert_eq!(s.dispatch, 32);

        // Two ranks: local heads 32 and local halves 8 shrink the per-rank
        // projections, expert scratch and q/k/v buffers; tiles are unchanged.
        let mut half = Config::default();
        crate::config::split(&mut half, 0, 2).unwrap();
        let hp = PromptSizes::of(&half, 4096).unwrap();
        assert_eq!(hp.tiles, p.tiles);
        assert_eq!(hp.qq, p.qq / 2);
        assert_eq!(hp.gu, p.gu / 2);
        let hs = ScratchSizes::of(&half, 4096).unwrap();
        assert_eq!(hs.q, s.q / 2);
        assert_eq!(hs.partial, s.partial / 2);
        assert_eq!(hs.gu, s.gu);

        let groups = dense_groups(
            &[64, 33, 1],
            &[Range { lo: 0, hi: 2 }, Range { lo: 2, hi: 3 }],
        )
        .unwrap();
        assert_eq!(
            groups.ranges,
            vec![
                Groups {
                    off: 0,
                    count: 4,
                    off8: 0,
                    count8: 13,
                },
                Groups {
                    off: 32,
                    count: 1,
                    off8: 104,
                    count8: 1,
                },
            ]
        );
        // Job 0: 64 outputs -> two 32-row blocks, eight 8-row blocks.
        assert_eq!(&groups.group_list[..4], &[[0, 0], [0, 1], [1, 0], [1, 1]]);
        assert_eq!(
            &groups.list8[..8],
            &[
                [0, 0],
                [0, 1],
                [0, 2],
                [0, 3],
                [0, 4],
                [0, 5],
                [0, 6],
                [0, 7]
            ]
        );
        assert_eq!(groups.list8[8], [1, 0]);
        assert_eq!(groups.list8[12], [1, 4]);
        assert_eq!(groups.group_list[4], [2, 0]);
        assert_eq!(groups.list8[13], [2, 0]);
        assert_eq!(groups.group_list.len(), 5);
        assert_eq!(groups.list8.len(), 14);

        assert_eq!(buffer_bytes(0), 16);
        assert_eq!(buffer_bytes(32), 32);
    }

    /// Port-added: overflow, mismatched dispatch lengths, out-of-range jobs
    /// and a zero context are handled without wrapping or panicking.
    #[test]
    fn port_added_layout_refuses_overflow_and_bad_dispatches() {
        let huge = Config {
            i_heads: u32::MAX,
            i_dim: u32::MAX,
            ..Config::default()
        };
        assert_eq!(PromptSizes::of(&huge, 4096), Err(LayoutError::Overflow));
        assert_eq!(ScratchSizes::of(&huge, 4096), Err(LayoutError::Overflow));

        let zero = Config {
            hidden: 0,
            experts: 0,
            ..Config::default()
        };
        let z = ScratchSizes::of(&zero, 0).unwrap();
        assert_eq!(z.score, 0);
        assert_eq!(buffer_bytes(z.score), 16);

        let r = [Range { lo: 0, hi: 1 }];
        assert_eq!(dense_groups(&[], &r), Err(LayoutError::DispatchMismatch));
        assert_eq!(
            dense_groups(&[64], &[Range { lo: 0, hi: 2 }]),
            Err(LayoutError::DispatchMismatch)
        );
        let empty = dense_groups(&[], &[]).unwrap();
        assert!(empty.group_list.is_empty());
        assert!(empty.list8.is_empty());
        assert!(empty.ranges.is_empty());
    }
}
