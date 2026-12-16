//! Index scores, picks and lists, bit for bit CUDA sparse_rows/topk_rows and
//! Metal sparse_rows; planted faults too.
//!
//! Port of `zig/src/core/index_rows.zig` (184 lines). Upstream's allocator
//! arguments go: the port's scratch vectors are `Vec`s. `@mulAdd` is
//! `f32::mul_add` (the same fused multiply-add), `std.mem.sort`'s unstable
//! order is `sort_unstable_by` with the same total comparator (equal keys
//! still order by id), and `std.math.nextAfter` in the walk is one ulp up.

use crate::nvfp4_round;

/// One row's width.
///
/// Upstream: `index_rows.zig:5  pub const dim`.
pub const DIM: usize = 128;

/// The exact rule, or one planted fault: Q not rounded, heads summed last to
/// first, ties to the higher ID, bf16 keys.
///
/// Upstream: `index_rows.zig:8  pub const Rule`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rule {
    Exact,
    QUnrounded,
    HeadsReversed,
    HigherId,
    Bf16Keys,
}

/// bf16 bits as f32.
fn bf(x: u16) -> f32 {
    f32::from_bits(u32::from(x) << 16)
}

/// Keys a row at `pos` scores: positions sink .. pos - local, at most `ld`.
///
/// Upstream: `index_rows.zig:15  pub fn count`.
pub fn count(pos: usize, sink: usize, local: usize, ld: usize) -> usize {
    (pos + 1).saturating_sub(sink + local).min(ld)
}

/// q's first heads over key rows from `sink` (head 0): fp32 fma chains,
/// ReLU, heads in order, times scale.
///
/// Upstream: `index_rows.zig:20  pub fn scores`.
#[allow(clippy::too_many_arguments)]
pub fn scores(
    q: &[u16],
    heads: usize,
    k: &[u16],
    ks: usize,
    sink: usize,
    scale: f32,
    rule: Rule,
    out: &mut [f32],
) {
    let mut qr = [0u16; 16 * DIM];
    let qh = &mut qr[..heads * DIM];
    qh.copy_from_slice(&q[..heads * DIM]);
    if rule != Rule::QUnrounded {
        // the routing query as NVFP4; attention keeps the original
        nvfp4_round::round_bf16(qh);
    }
    for (j, o) in out.iter_mut().enumerate() {
        let kr = &k[(sink + j) * ks..][..DIM];
        let mut acc = 0f32;
        for i in 0..heads {
            let h = if rule == Rule::HeadsReversed {
                heads - 1 - i
            } else {
                i
            };
            let mut dot = 0f32;
            for e in 0..DIM {
                dot = bf(qh[h * DIM + e]).mul_add(bf(kr[e]), dot);
            }
            if dot < 0.0 {
                dot = 0.0;
            }
            acc = if i == 0 { dot } else { acc + dot };
        }
        *o = acc * scale;
    }
}

/// A score's order key: -0 as +0, every NaN one key above +inf
/// (topk_rows.cuh order_key).
///
/// Upstream: `index_rows.zig:40  pub fn key`.
pub fn key(s: f32, rule: Rule) -> u32 {
    let x = if rule == Rule::Bf16Keys {
        bf(to_bf16(s))
    } else {
        s
    };
    if x.is_nan() {
        return 0xffff_ffff;
    }
    let b = if x == 0.0 { 0f32 } else { x }.to_bits();
    if b >> 31 != 0 { !b } else { b | 0x8000_0000 }
}

/// Upstream: `index_rows.zig:47  fn toBf16`.
fn to_bf16(x: f32) -> u16 {
    let b = x.to_bits();
    if x.is_nan() {
        return ((b >> 16) | 0x40) as u16;
    }
    b.wrapping_add(0x7fff)
        .wrapping_add((b >> 16) & 1)
        .wrapping_shr(16) as u16
}

/// The min(k, s.len) best of `s` (ties to the lower index), ascending into
/// out[0..k], -1 after; returns the count.
///
/// Upstream: `index_rows.zig:54  pub fn topk`.
pub fn topk(s: &[f32], k: usize, rule: Rule, out: &mut [i32]) -> usize {
    let mut idx: Vec<u32> = (0..s.len() as u32).collect();
    idx.sort_unstable_by(|&x, &y| {
        let kx = key(s[x as usize], rule);
        let ky = key(s[y as usize], rule);
        if kx != ky {
            return ky.cmp(&kx);
        }
        if rule == Rule::HigherId {
            y.cmp(&x)
        } else {
            x.cmp(&y)
        }
    });
    let take = k.min(s.len());
    idx[..take].sort_unstable();
    for (i, o) in out[..k].iter_mut().enumerate() {
        *o = if i < take { idx[i] as i32 } else { -1 };
    }
    take
}

/// Row at `pos`'s keys: every key up to sink + k + local, else the sinks, the
/// picks + sink, the local keys (positions).
///
/// Upstream: `index_rows.zig:76  pub fn list`.
pub fn list(
    pos: usize,
    top: &[i32],
    picked: usize,
    k: usize,
    sink: usize,
    local: usize,
    out: &mut [i32],
) -> usize {
    // upstream's `pos + 1 <= sink + k + local`
    let dense = pos < sink + k + local;
    let p = if dense { 0 } else { picked.min(k) };
    let n = (if dense { pos + 1 } else { sink + p + local }).min(out.len());
    for (i, o) in out[..n].iter_mut().enumerate() {
        let at = if dense || i < sink {
            i
        } else if i < sink + p {
            sink + top[i - sink] as usize
        } else {
            pos + 1 - local + (i - sink - p)
        };
        *o = at as i32;
    }
    n
}

/// Row at `pos`'s exact key list from bf16 queries and keys: scores, the top
/// `k` (lower ID on ties), then the list.
///
/// Upstream: `index_rows.zig:88  pub fn exactList`.
#[allow(clippy::too_many_arguments)]
pub fn exact_list(
    q: &[u16],
    heads: usize,
    keys: &[u16],
    ks: usize,
    pos: usize,
    sink: usize,
    local: usize,
    k: usize,
    scale: f32,
    out: &mut [i32],
) -> usize {
    let mut s = vec![0f32; count(pos, sink, local, usize::MAX)];
    scores(q, heads, keys, ks, sink, scale, Rule::Exact, &mut s);
    let mut top = vec![0i32; k];
    let picked = topk(&s, k, Rule::Exact, &mut top);
    list(pos, &top, picked, k, sink, local, out)
}

/// A row's list policy: sink keys, the top k scored keys and local keys.
///
/// Upstream: `index_rows.zig:99  pub const Policy`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Policy {
    pub sink: usize,
    pub k: usize,
    pub local: usize,
}

/// The device's list for a row (`len` keys in `dev`), whether it is the exact
/// rule's, and the exact list's length.
///
/// Upstream: `index_rows.zig:102  pub const Gate`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Gate {
    pub len: usize,
    pub exact: bool,
    pub want_len: usize,
}

/// Row `pos`'s exact gate: the device's list from its live policy and picks
/// against the rule under the pinned `want`.
///
/// Upstream: `index_rows.zig:105  pub fn gate`.
#[allow(clippy::too_many_arguments)]
pub fn gate(
    q: &[u16],
    heads: usize,
    keys: &[u16],
    ks: usize,
    pos: usize,
    live: Policy,
    top: &[i32],
    picked: usize,
    want: Policy,
    scale: f32,
    dev: &mut [i32],
) -> Gate {
    let n = list(pos, top, picked, live.k, live.sink, live.local, dev);
    let mut exact = vec![0i32; want.sink + want.k + want.local];
    let len = exact_list(
        q, heads, keys, ks, pos, want.sink, want.local, want.k, scale, &mut exact,
    );
    Gate {
        len: n,
        exact: dev[..n] == exact[..len],
        want_len: len,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `index_rows.zig:113  test "index rows: -0 and +0 one key, NaN
    /// above +inf, bf16 keys merge near scores; ties go to the lower index"`.
    #[test]
    fn zeros_share_a_key_nan_sits_above_inf_bf16_keys_merge_and_ties_go_low() {
        assert_eq!(key(0.0, Rule::Exact), key(-0.0, Rule::Exact));
        assert!(key(f32::NAN, Rule::Exact) > key(f32::INFINITY, Rule::Exact));
        assert!(key(-1.0, Rule::Exact) < key(-0.5, Rule::Exact));
        assert!(key(-0.5, Rule::Exact) < key(0.0, Rule::Exact));
        assert_ne!(key(1.0, Rule::Exact), key(1.0 + 1e-6, Rule::Exact));
        assert_eq!(key(1.0, Rule::Bf16Keys), key(1.0 + 1e-6, Rule::Bf16Keys));
        let mut out = [0i32; 3];
        let s = [1f32, 3.0, 2.0, 3.0, -0.0, 0.0];
        assert_eq!(topk(&s, 3, Rule::Exact, &mut out), 3);
        assert_eq!(out, [1, 2, 3]);
        // fewer scores than picks: -1 after them
        topk(&s[..2], 3, Rule::Exact, &mut out);
        assert_eq!(out, [0, 1, -1]);
        let z = [0f32, -0.0, 0.0];
        topk(&z, 2, Rule::HigherId, &mut out[..2]);
        assert_eq!(out[..2], [1, 2]);
    }

    /// Upstream: `index_rows.zig:129  test "index rows: a list holds every key
    /// up to the capacity, then sinks, picks + sink and local keys"`.
    #[test]
    fn a_list_holds_every_key_then_sinks_picks_and_local_keys() {
        let mut out = [0i32; 8];
        // 5 keys <= 1 + 2 + 2
        assert_eq!(list(4, &[], 0, 2, 1, 2, &mut out), 5);
        assert_eq!(out[..5], [0, 1, 2, 3, 4]);
        assert_eq!(list(9, &[0, 4], 2, 2, 1, 2, &mut out), 5);
        assert_eq!(out[..5], [0, 1, 5, 8, 9]);
        assert_eq!(count(9, 2, 2, 100), 6);
    }

    /// Upstream: `index_rows.zig:138  test "index rows: scores one ulp apart
    /// are not a tie; the exact list keeps the higher, and a swapped pick
    /// differs"`.
    #[test]
    fn scores_one_ulp_apart_are_not_a_tie_and_a_swapped_pick_differs() {
        let mut out = [0i32; 1];
        let one_up = f32::from_bits(1.0f32.to_bits() + 1);
        topk(&[1.0, one_up], 1, Rule::Exact, &mut out);
        assert_eq!(out[0], 1);
        // one query head, five key rows of dim 128 after one sink; key 3's dot
        // exceeds key 2's by one unit in its last term
        let mut q = [0u16; DIM];
        q[0] = 0x3f80; // 1.0
        let mut keys = [0u16; 6 * DIM];
        for (row, v) in [0x3f80u16, 0x3f80, 0x4000, 0x4001, 0x3f00, 0x3f00]
            .into_iter()
            .enumerate()
        {
            keys[row * DIM] = v;
        }
        let mut want = [0i32; 8];
        let n = exact_list(&q, 1, &keys, DIM, 5, 1, 2, 1, 1.0, &mut want);
        assert_eq!(want[..n], [0, 3, 4, 5]);
        // the lower of the two near scores
        let mut swapped = [0i32; 8];
        let m = list(5, &[1], 1, 1, 1, 2, &mut swapped);
        assert_ne!(want[..n], swapped[..m]);
    }

    /// A device that runs `live` correctly: its picks are the exact rule's
    /// under that policy (scores from live.sink).
    ///
    /// Upstream: `index_rows.zig:156  fn liveRow`.
    fn live_row(q: &[u16], keys: &[u16], pos: usize, live: Policy, top: &mut [i32]) -> usize {
        let mut s = vec![0f32; count(pos, live.sink, live.local, usize::MAX)];
        scores(q, 1, keys, DIM, live.sink, 1.0, Rule::Exact, &mut s);
        topk(&s, live.k, Rule::Exact, top)
    }

    /// Upstream: `index_rows.zig:163  test "index rows: the gate refuses a list
    /// built right under a planted policy, the equal-capacity sink/local swap
    /// too"`.
    #[test]
    fn the_gate_refuses_a_list_built_under_a_planted_policy() {
        // one query head and ten key rows; the pinned policy (2 sinks, top 2,
        // 3 local keys) leaves 3 keys to score at row 9
        let mut q = [0u16; DIM];
        q[0] = 0x3f80;
        let mut keys = [0u16; 10 * DIM];
        for (row, v) in [
            0x3f80u16, 0x3f80, 0x3f00, 0x4040, 0x3f80, 0x4000, 0x3e80, 0x3f00, 0x3f80, 0x3f80,
        ]
        .into_iter()
        .enumerate()
        {
            keys[row * DIM] = v;
        }
        let want = Policy {
            sink: 2,
            k: 2,
            local: 3,
        };
        let plants = [
            want, // no plant: the gate passes
            Policy {
                sink: 2,
                k: 2,
                local: 2,
            }, // local_short
            Policy {
                sink: 1,
                k: 2,
                local: 3,
            }, // sink_short
            // local_sink_swap's shape: other sink and local counts, the same
            // 7-key span
            Policy {
                sink: 3,
                k: 2,
                local: 2,
            },
        ];
        for (i, live) in plants.into_iter().enumerate() {
            let mut top = [0i32; 2];
            let picked = live_row(&q, &keys, 9, live, &mut top);
            let mut dev = [0i32; 8];
            let g = gate(
                &q, 1, &keys, DIM, 9, live, &top, picked, want, 1.0, &mut dev,
            );
            assert_eq!(i == 0, g.exact);
        }
    }
}
