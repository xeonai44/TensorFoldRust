//! Tree windows: each row's ancestors by depth, attention by logical
//! key position, the kept path's cache rows.
//!
//! Port of `zig/src/families/nemotron/tree.zig` (189 lines) — one
//! tranche beside its mutuals forward.rs and layers.rs (T145).
//! macOS-gated.

#![cfg(target_os = "macos")]

use tensorfold_metal::{Buffer, Pipeline};

use crate::forward::{bytes_of, Enc, Forward};
use crate::state::{Kv, Scratch, MAX_ROWS};

/// Ancestors kept a row (the tail kernel's MAXD) (upstream tree.zig:12).
pub const MAX_DEPTH: usize = 64;

/// A shared buffer's first n i32 (upstream's `.slice(i32, n)`; the port
/// casts the byte view — the scratch's shared storage).
fn words_mut(b: &mut Buffer, n: usize) -> &mut [i32] {
    unsafe { std::slice::from_raw_parts_mut(b.bytes_mut().as_mut_ptr() as *mut i32, n) }
}

/// Each row's depth and its ancestors' rows by depth into the scratch's
/// tables; the deepest row's depth (upstream tree.zig:15 tables — the
/// pass's one host-side write through the scratch pointer, which the
/// caller holds for the pass).
///
/// # Safety
///
/// `s` must point to a live scratch of the tree's own forward (the
/// caller holds it for the pass; the rows never exceed MAX_ROWS).
pub unsafe fn tables(s: *mut Scratch, parents: &[i32]) -> usize {
    let s = unsafe { &mut *s };
    let depths = words_mut(&mut s.tdepths, MAX_ROWS);
    let paths = words_mut(&mut s.tpaths, MAX_ROWS * MAX_DEPTH);
    let mut deepest = 0usize;
    for (r, &p) in parents.iter().enumerate() {
        assert!(p < r as i32, "a tree row's parent is before it");
        let d: usize = if p < 0 {
            0
        } else {
            depths[p as usize] as usize + 1
        };
        assert!(d < MAX_DEPTH, "a tree row's depth {d}");
        depths[r] = d as i32;
        if p >= 0 {
            // the parent's ancestors by depth (disjoint rows; memmove
            // semantics like upstream's @memcpy)
            paths.copy_within(
                p as usize * MAX_DEPTH..p as usize * MAX_DEPTH + d,
                r * MAX_DEPTH,
            );
        }
        paths[r * MAX_DEPTH + d] = r as i32;
        deepest = deepest.max(d);
    }
    deepest
}

/// A tree's attention: one shared pass over whole tiles before the
/// window, each row's path tail, merged in chunk order (upstream
/// tree.zig:32 attention).
#[allow(clippy::too_many_arguments)]
pub fn attention(
    f: &Forward,
    e: &mut Enc,
    kv: &Kv,
    len: usize,
    rows: usize,
    deepest: usize,
    partial: &Pipeline,
    first: usize,
) {
    let c = &f.c;
    let s = f.scratch();
    let g = c.heads / c.kv_heads;
    let hd = c.head_dim;
    let tile = 64usize;
    let chunk = 512usize;
    let pt = len / tile * tile;
    let nca = pt.div_ceil(chunk);
    let ncb = (len + deepest) / chunk - pt / chunk + 1;
    let strides = [
        (c.kv_heads * kv.capacity * hd) as i64,
        (kv.capacity * hd) as i64,
        hd as i64,
        1,
    ];
    let scale = (1.0 / (hd as f64).sqrt()) as f32;
    if pt > 0 {
        let tiles = rows.min(16);
        e.pipe(partial);
        e.buf(&s.qp, 0, 0);
        e.buf(&kv.k, 0, 1);
        e.bytes(&strides, 2);
        e.buf(&kv.v, 0, 3);
        e.bytes(&strides, 4);
        e.bytes(&scale, 5);
        e.bytes(
            &[
                pt as i32,
                nca as i32,
                rows as i32,
                0,
                (g * rows / 16) as i32,
            ],
            6,
        );
        e.buf(&s.po, 0, 7);
        e.buf(&s.pm, 0, 8);
        e.buf(&s.pl, 0, 9);
        e.run(
            [c.kv_heads * 32 * tiles, nca, rows.div_ceil(tiles)],
            [32 * tiles, 1, 1],
        );
    }
    let dims = [len as i32, pt as i32, nca as i32, ncb as i32, rows as i32];
    e.pipe(f.k.get("tf_tree_tail"));
    e.buf(&s.qp, 0, 0);
    e.buf(&kv.k, 0, 1);
    e.bytes(&strides, 2);
    e.buf(&kv.v, 0, 3);
    e.bytes(&strides, 4);
    e.bytes(&scale, 5);
    e.bytes(&dims, 6);
    e.buf(&s.tpaths, first * MAX_DEPTH * 4, 7);
    e.buf(&s.tdepths, first * 4, 8);
    e.buf(&s.po, 0, 9);
    e.buf(&s.pm, 0, 10);
    e.buf(&s.pl, 0, 11);
    e.buf(&s.tpo, 0, 12);
    e.buf(&s.tpm, 0, 13);
    e.buf(&s.tpl, 0, 14);
    e.run([c.kv_heads * 32, ncb, rows], [32, 1, 1]);

    e.pipe(f.k.get("tf_tree_merge"));
    e.buf(&s.po, 0, 0);
    e.buf(&s.pm, 0, 1);
    e.buf(&s.pl, 0, 2);
    e.buf(&s.tpo, 0, 3);
    e.buf(&s.tpm, 0, 4);
    e.buf(&s.tpl, 0, 5);
    e.bytes(&dims, 6);
    e.buf(&s.att, 0, 7);
    e.run([c.kv_heads * 32, g * rows, 1], [32, 1, 1]);
}

/// A GPU round's tree: its dims at byte offsets in `args`, chunks at
/// most; `dual`: chain and tree paths, one gated off (upstream
/// tree.zig:91 GpuTree).
#[derive(Clone)]
pub struct GpuTree {
    pub args: Buffer,
    pub tp: usize,
    pub tt: usize,
    pub nca: usize,
    pub ncb: usize,
    pub dual: Option<Dual>,
}

/// Gated threadgroup counts for the two paths: layer a's chain path at
/// entries 8a, 8a + 1, its tree path from 8a + 2 (upstream tree.zig:94
/// Dual — the port's raw view of the recording: the two paths' gates
/// slice disjoint regions of it while the round owns the memory, the
/// run_tiles seam).
#[derive(Clone)]
pub struct Dual {
    pub live: Buffer,
    /// this round's recorded counts (3 u32 an entry) — upstream
    /// `tmpl: []u32`
    pub tmpl: *mut u32,
    pub tmpl_len: usize,
}

impl Dual {
    /// (upstream tree.zig:98-101 gate)
    pub fn gate(&self, layer: usize, path: usize) -> crate::encoder::Gate<'_> {
        let base = 8 * layer + 2 * path;
        crate::encoder::Gate {
            live: &self.live,
            base,
            // the two paths' regions are disjoint: the chain path's two
            // entries first, the tree path's after (upstream slices from
            // 3 * base to the end)
            tmpl: Some(unsafe {
                std::slice::from_raw_parts_mut(self.tmpl.add(3 * base), self.tmpl_len - 3 * base)
            }),
            at: 0,
        }
    }
}

/// attention() with the window's tables (scratch.tpaths, tdepths) and
/// dims written on the GPU (upstream tree.zig:105 attentionGpu).
pub fn attention_gpu(f: &Forward, e: &mut Enc, kv: &Kv, rows: usize, partial: &Pipeline, gt: &GpuTree) {
    let c = &f.c;
    let s = f.scratch();
    let g = c.heads / c.kv_heads;
    let hd = c.head_dim;
    let strides = [
        (c.kv_heads * kv.capacity * hd) as i64,
        (kv.capacity * hd) as i64,
        hd as i64,
        1,
    ];
    let scale = (1.0 / (hd as f64).sqrt()) as f32;
    let tiles = rows.min(16);
    e.pipe(partial);
    e.buf(&s.qp, 0, 0);
    e.buf(&kv.k, 0, 1);
    e.bytes(&strides, 2);
    e.buf(&kv.v, 0, 3);
    e.bytes(&strides, 4);
    e.bytes(&scale, 5);
    e.buf(&gt.args, gt.tp, 6);
    e.buf(&s.po, 0, 7);
    e.buf(&s.pm, 0, 8);
    e.buf(&s.pl, 0, 9);
    e.run(
        [c.kv_heads * 32 * tiles, gt.nca, rows.div_ceil(tiles)],
        [32 * tiles, 1, 1],
    );
    e.pipe(f.k.get("tf_tree_tail"));
    e.buf(&s.qp, 0, 0);
    e.buf(&kv.k, 0, 1);
    e.bytes(&strides, 2);
    e.buf(&kv.v, 0, 3);
    e.bytes(&strides, 4);
    e.bytes(&scale, 5);
    e.buf(&gt.args, gt.tt, 6);
    e.buf(&s.tpaths, 0, 7);
    e.buf(&s.tdepths, 0, 8);
    e.buf(&s.po, 0, 9);
    e.buf(&s.pm, 0, 10);
    e.buf(&s.pl, 0, 11);
    e.buf(&s.tpo, 0, 12);
    e.buf(&s.tpm, 0, 13);
    e.buf(&s.tpl, 0, 14);
    e.run([c.kv_heads * 32, gt.ncb, rows], [32, 1, 1]);
    e.pipe(f.k.get("tf_tree_merge"));
    e.buf(&s.po, 0, 0);
    e.buf(&s.pm, 0, 1);
    e.buf(&s.pl, 0, 2);
    e.buf(&s.tpo, 0, 3);
    e.buf(&s.tpm, 0, 4);
    e.buf(&s.tpl, 0, 5);
    e.buf(&gt.args, gt.tt, 6);
    e.buf(&s.att, 0, 7);
    e.run([c.kv_heads * 32, g * rows, 1], [32, 1, 1]);
}

/// A kept tree path's key and value rows moved to the cache's next rows
/// (row len + path`[j]` to len + j) (upstream tree.zig:155 compact).
pub fn compact(f: &Forward, e: &mut Enc, kv: &Kv, len: usize, path: &[u32]) {
    let mut rows = [0i32; MAX_ROWS];
    for (j, &r) in path.iter().enumerate() {
        rows[j] = r as i32;
    }
    e.pipe(f.k.get("tf_kv_compact"));
    e.buf(&kv.k, 0, 0);
    e.buf(&kv.v, 0, 1);
    e.e.set_bytes(2, bytes_of(&rows[..path.len().max(8)]));
    e.bytes(
        &[
            len as u32,
            path.len() as u32,
            kv.capacity as u32,
            f.c.head_dim as u32,
        ],
        3,
    );
    e.run([f.c.head_dim, f.c.kv_heads, 1], [f.c.head_dim, 1, 1]);
}

/// Rows of D bf16 gathered by index into `dst` (dst row j = src row from
/// + rows`[j]`) (upstream tree.zig:167 gather).
pub fn gather(f: &Forward, e: &mut Enc, src: &Buffer, from: usize, rows: &[u32], dst: &Buffer) {
    let mut idx = [0i32; MAX_ROWS];
    for (j, &r) in rows.iter().enumerate() {
        idx[j] = (from + r as usize) as i32;
    }
    e.pipe(f.k.get("tf_gather_rows"));
    e.buf(src, 0, 0);
    e.buf(dst, 0, 1);
    e.e.set_bytes(2, bytes_of(&idx[..rows.len().max(8)]));
    e.run([f.c.hidden, rows.len(), 1], [256, 1, 1]);
}

/// Upstream: tree.zig:177-189 — the host walk behind tables(): depths
/// and ancestors by depth.
#[test]
fn tree_tables_depths_and_ancestors_by_depth() {
    let parents = [-1i32, 0, 0, 1, 3, 2];
    let mut depths = [0usize; 6];
    let mut at = [[0i32; 8]; 6];
    for (r, &p) in parents.iter().enumerate() {
        depths[r] = if p < 0 { 0 } else { depths[p as usize] + 1 };
        if p >= 0 {
            let src = at[p as usize]; // the parent's row, copied (Copy arrays)
            at[r][..depths[r]].copy_from_slice(&src[..depths[r]]);
        }
        at[r][depths[r]] = r as i32;
    }
    assert_eq!(3, depths[4]);
    assert_eq!(&[0, 1, 3, 4], &at[4][..4]);
    assert_eq!(&[0, 2, 5], &at[5][..3]);
}

/// The port's live gate: the pass's tree walk over a real scratch — the
/// depths, the ancestors' rows and the deepest row (upstream
/// tree.zig:15-29 tables, live).
#[test]
fn the_scratch_tables_walk_a_tree() {
    let Some(gpu) = tensorfold_metal::Gpu::open() else {
        eprintln!("no gpu; the tree-tables test skips");
        return;
    };
    let mut why = crate::config::Why::default();
    // the Lightning config (the state's test's own copy)
    const LIGHTNING_CONFIG: &str = r#"{"model_type": "nemotron_h", "hidden_size": 2688, "vocab_size": 131072, "mamba_num_heads": 64,
         "mamba_head_dim": 64, "n_groups": 8, "ssm_state_size": 128, "conv_kernel": 4, "num_attention_heads": 32,
         "num_key_value_heads": 2, "head_dim": 128, "n_routed_experts": 128, "num_experts_per_tok": 6,
         "moe_intermediate_size": 1856, "moe_shared_expert_intermediate_size": 3712, "routed_scaling_factor": 2.5,
         "layer_norm_epsilon": 1e-05, "eos_token_id": [2, 11], "layers_block_type": ["mamba", "moe", "attention"],
         "quantization": {"group_size": 64, "bits": 4}}"#;
    let c = crate::config::parse(LIGHTNING_CONFIG.as_bytes(), &mut why).expect("the Lightning config");
    let mut s = crate::state::Scratch::init(gpu.device(), &c, 8, 512);
    let parents = [-1i32, 0, 0, 1, 3, 2];
    let deepest = unsafe { tables(&mut s, &parents) };
    assert_eq!(3, deepest);
    let depths = words_mut(&mut s.tdepths, 8);
    assert_eq!(&[0, 1, 1, 2, 3, 2, 0, 0], &depths[..8]);
    let paths = words_mut(&mut s.tpaths, 6 * MAX_DEPTH);
    // a row's path: its ancestors by depth, then the row (depth + 1 rows)
    let row = |r: usize| &paths[r * MAX_DEPTH..r * MAX_DEPTH + depths[r] as usize + 1];
    assert_eq!(&[0, 1, 3, 4], row(4));
    assert_eq!(&[0, 2, 5], row(5));
}
