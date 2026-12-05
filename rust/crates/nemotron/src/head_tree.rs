//! The MTP head drafting a tree of lanes: the root step, then one step
//! a depth over every lane with children.
//!
//! Port of `zig/src/families/nemotron/head_tree.zig` (141 lines).
//! macOS-gated.

#![cfg(target_os = "macos")]

use tensorfold_lanes::shape::{self, Shape};
use tensorfold_metal::Buffer;

use crate::forward::{Draw, Enc, Forward};
use crate::layers;
use crate::mtp;
use crate::state::{Cache, MAX_ROWS, MAX_LEVELS};
use crate::tree;

/// The buffer's first n i32s (the scratch's tree tables' host writes).
fn i32s_mut(b: &mut Buffer, n: usize) -> &mut [i32] {
    // SAFETY: the slice's own bytes.
    unsafe { std::slice::from_raw_parts_mut(b.as_ptr().cast(), n) }
}

/// Each lane's place: the head row and top-k slot of its step (lanes
/// with children, by depth), else none (upstream head_tree.zig:15
/// Plan).
struct Plan {
    n: usize,
    stepped: usize,
    /// stepped lanes' order j: head row M0 + 1 + j, top-k slot 1 + j
    step: [i32; MAX_ROWS],
    /// the first j at each depth
    first: [usize; shape::MAX_DEPTH + 1],
    count: [usize; shape::MAX_DEPTH + 1],
    deepest: usize,
}

impl Plan {
    fn of(sh: &Shape) -> Plan {
        let mut p = Plan {
            n: sh.parents.len(),
            stepped: 0,
            step: [-1; MAX_ROWS],
            first: [0; shape::MAX_DEPTH + 1],
            count: [0; shape::MAX_DEPTH + 1],
            deepest: 0,
        };
        let mut parent_of_any = [false; MAX_ROWS];
        for (&q, &d) in sh.parents.iter().zip(sh.depths.iter()) {
            if q >= 0 {
                parent_of_any[q as usize] = true;
            }
            p.deepest = p.deepest.max(d as usize);
        }
        for d in 0..=p.deepest {
            p.first[d] = p.stepped;
            for (i, &ld) in sh.depths.iter().enumerate() {
                if ld as usize == d && parent_of_any[i] {
                    p.step[i] = p.stepped as i32;
                    p.stepped += 1;
                }
            }
            p.count[d] = p.stepped - p.first[d];
        }
        p
    }

    /// The top-k slot whose ranks a lane's token comes from: its
    /// parent's step (the root's is slot 0) (upstream head_tree.zig:42
    /// from).
    fn from(&self, sh: &Shape, i: usize) -> i32 {
        let q = sh.parents[i];
        if q < 0 {
            0
        } else {
            1 + self.step[q as usize]
        }
    }
}

/// Draft `sh` into `out` (lane i at out_off + 4 i) from hidden row `h`
/// and token `ids`; the cache keeps the root's row (upstream
/// head_tree.zig:49 draft).
#[allow(clippy::too_many_arguments)]
pub fn draft(
    head: &mut mtp::Head,
    e: &mut Enc,
    cache: &mut Cache,
    sh: &Shape,
    h: &Buffer,
    h_off: usize,
    ids: &Buffer,
    ids_off: usize,
    out: &Buffer,
    out_off: usize,
) {
    let f: Forward = head.forward();
    let d_bytes = head.c.hidden * 2;
    let p = Plan::of(sh);
    assert!(p.n >= 1 && p.n < MAX_ROWS && 1 + p.stepped < MAX_LEVELS);
    let m0 = cache.mtp_len;

    // the root: the chain's first step, its output row the depth-0 lanes' hidden input
    let root_out = head.scratch.ids.clone(); // a handle copy, upstream's value copy
    head.step_at(
        e,
        cache,
        h,
        h_off,
        ids,
        ids_off,
        Draw::Greedy,
        &root_out,
        0,
        Some(0),
    );
    copy_rows(head, e, &head.hid, 0, &head.hids, 0, 1);

    for d in 0..=p.deepest {
        // this depth's lanes take their parent's ranked tokens (into the
        // window, and the stepped ones' inputs)
        let mut entries = [[0i32; 4]; MAX_ROWS];
        let mut n = 0usize;
        for (i, (&ld, &r)) in sh.depths.iter().zip(sh.ranks.iter()).enumerate() {
            if ld as usize == d {
                entries[n] = [
                    p.from(sh, i),
                    r as i32,
                    (out_off / 4 + i) as i32,
                    p.step[i],
                ];
                n += 1;
            }
        }
        e.pipe(head.k.get("tf_lane_tokens"));
        e.buf(&cache.topk, 0, 0);
        e.set_bytes(crate::forward::bytes_of(&entries[..n.max(2)]), 1);
        e.buf(out, 0, 2);
        e.buf(&head.pass_ids, 0, 3);
        e.run([n, 1, 1], [64, 1, 1]);

        let rows = p.count[d];
        if rows == 0 {
            continue;
        }
        let j0 = p.first[d];
        // each stepped lane's hidden input: its parent step's output row
        let mut from_rows = [0u32; MAX_ROWS];
        let mut at = 0usize;
        for (i, &ld) in sh.depths.iter().enumerate() {
            if ld as usize == d && p.step[i] >= 0 {
                from_rows[at] = p.from(sh, i) as u32;
                at += 1;
            }
        }
        tree::gather(&f, e, &head.hids, 0, &from_rows[..rows], &head.pass_h);
        // ancestor tables by logical position after the root's row
        // (offset 0): the root, the lane's ancestors, itself — the pass's
        // host-side tables write, through the head's scratch
        {
            let s = &mut head.scratch;
            let paths = i32s_mut(&mut s.tpaths, MAX_ROWS * tree::MAX_DEPTH);
            let depths = i32s_mut(&mut s.tdepths, MAX_ROWS);
            for (i, &ld) in sh.depths.iter().enumerate() {
                if ld as usize == d && p.step[i] >= 0 {
                    let j = p.step[i] as usize;
                    depths[j] = (d + 1) as i32;
                    let mut lane: i32 = i as i32;
                    let mut k = d + 1;
                    while lane >= 0 {
                        paths[j * tree::MAX_DEPTH + k] = 1 + p.step[lane as usize];
                        lane = sh.parents[lane as usize];
                        k -= 1;
                    }
                    paths[j * tree::MAX_DEPTH] = 0;
                }
            }
        }
        head.prep(e, rows, &head.pass_h, 0, &head.pass_ids, j0 * 4);
        let kvs = [layers::Kvs {
            kv: cache.mtp.clone().unwrap(),
            len: m0,
            rows,
            tree: true,
            deepest: d + 1,
            write: Some(m0 + 1 + j0),
            tables: j0,
            gpu: None,
            gpu_tree: None,
            layer: 0,
        }];
        layers::attention(&f, e, &head.w.attention, &kvs, rows);
        f.norm(e, &head.scratch.delta, &head.w.norm2, rows, head.c.eps);
        layers::moe(&f, e, &head.w.moe, &head.w.final_, rows, head.c.eps);
        copy_rows(head, e, &head.scratch.x, 0, &head.hids, (1 + j0) * d_bytes, rows);
        f.coop(
            e,
            "draft",
            &head.w.draft,
            &head.scratch.x,
            0,
            &head.scratch.xs,
            &head.scratch.logits,
            rows,
        );
        head.top_rows(e, cache, rows, 1 + j0);
    }
    cache.mtp_len = m0 + 1;

    // the trunk for grafts: the rank-0 path's steps (the root, then each
    // chain lane with a chain child)
    let mut chain = [0usize; shape::MAX_DEPTH];
    let levels = shape::chain_lanes(sh, &mut chain);
    cache.trunk[0] = 0;
    for (k, &lane) in chain[..levels.saturating_sub(1)].iter().enumerate() {
        cache.trunk[k + 1] = (1 + p.step[lane]) as u8;
    }
    cache.levels = levels;
}

fn copy_rows(
    head: &mtp::Head,
    e: &mut Enc,
    src: &Buffer,
    src_off: usize,
    dst: &Buffer,
    dst_off: usize,
    rows: usize,
) {
    e.pipe(head.k.get("tf_copy_rows"));
    e.buf(src, src_off, 0);
    e.buf(dst, dst_off, 1);
    e.run([head.c.hidden, rows, 1], [256, 1, 1]);
}

#[cfg(test)]
mod tests {
    use super::Plan;
    use tensorfold_lanes::shape::Shape;

    /// A tree's stepped lanes by depth, and each lane's ranks from its
    /// parent's step (upstream head_tree.zig:128 — mirrored).
    #[test]
    fn the_plan_steps_lanes_by_depth() {
        let sh = Shape {
            parents: vec![-1, 0, -1, 1, 0],
            ranks: vec![0, 0, 1, 0, 1],
            depths: vec![0, 1, 0, 2, 1],
            expected: 0.0,
        };
        let p = Plan::of(&sh);
        assert_eq!(p.stepped, 2);
        assert_eq!(p.step[0], 0);
        assert_eq!(p.step[1], 1);
        assert_eq!(p.step[2], -1);
        assert_eq!(p.from(&sh, 2), 0);
        assert_eq!(p.from(&sh, 4), 1);
        assert_eq!(p.from(&sh, 3), 2);
    }
}
