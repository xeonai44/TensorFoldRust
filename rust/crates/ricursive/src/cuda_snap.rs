//! A stream's caches for the prompt cache: each sliding layer's last
//! window - 1 ring rows, each global's first `at`, planned as copy runs.
//!
//! Port of the host planning of `zig/src/families/ricursive/cuda_snap.zig`
//! (`Key`, `keyOf`, `sameKey`, `tail`, `bytes`, run planning of `each`). Device
//! buffers and the async copies need a CUDA driver and are not part of this
//! slice.

use crate::config::{self, Config};

/// What a state was made under: its layers, which of them are global, the
/// window and the KV width.
///
/// Upstream: `cuda_snap.zig:8  pub const Key`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Key {
    pub layers: u32,
    pub global: [bool; config::MAX_LAYERS],
    pub window: u32,
    pub kv_width: u32,
}

/// The key every state of a model at `c` carries.
///
/// Upstream: `cuda_snap.zig:11  pub fn keyOf`.
#[must_use]
pub fn key_of(c: &Config) -> Key {
    Key {
        layers: c.layers as u32,
        global: c.global,
        window: c.window as u32,
        kv_width: c.kv_width() as u32,
    }
}

/// Upstream: `cuda_snap.zig:15  pub fn sameKey`.
#[must_use]
pub fn same_key(a: &Key, b: &Key) -> bool {
    a == b
}

/// Positions a sliding ring keeps at `at`: a later row at `at` or past reads
/// keys from `at - window + 1` on.
///
/// Upstream: `cuda_snap.zig:23  fn tail`.
#[must_use]
pub fn tail(window: usize, at: usize) -> usize {
    at.min(window - 1)
}

/// Bytes a state at `at` takes.
///
/// Upstream: `cuda_snap.zig:27  pub fn bytes`.
#[must_use]
pub fn bytes(c: &Config, at: usize) -> u64 {
    let row = c.kv_width() * 2;
    let mut n: usize = 0;
    for i in 0..c.layers {
        n += 2 * (if c.global[i] { at } else { tail(c.window, at) }) * row;
    }
    n as u64
}

/// One layer's cache span as the copy planner reads it.
///
/// Mirrors `fwd.Arena.span`: a ring or a global layer's linear/page rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Span {
    pub k: u64,
    pub v: u64,
    pub rows: usize,
    pub row_bytes: usize,
    pub ring: bool,
}

/// One copy run: device address, snapshot offset, byte length.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Run {
    pub dev: u64,
    pub off: usize,
    pub len: usize,
}

/// Each layer's K then V rows of `slot` for positions `[first, at)`: one run a
/// run of consecutive rows, in order.
///
/// Upstream: `cuda_snap.zig:36  fn each`.
#[must_use]
pub fn plan_runs(
    spans: &[Span],
    window: usize,
    slot: usize,
    at: usize,
) -> Vec<Run> {
    let mut out = Vec::new();
    let mut off: usize = 0;
    for sp in spans {
        for base in [sp.k, sp.v] {
            let mut p = if sp.ring {
                at.saturating_sub(tail(window, at))
            } else {
                0
            };
            while p < at {
                let row = if sp.ring { p % sp.rows } else { p }; // a global layer's table is the identity
                let run = (at - p).min(sp.rows - row);
                out.push(Run {
                    dev: base + slot as u64 * sp.rows as u64 * sp.row_bytes as u64
                        + (row * sp.row_bytes) as u64,
                    off,
                    len: run * sp.row_bytes,
                });
                off += run * sp.row_bytes;
                p += run;
            }
        }
    }
    out
}

/// A page table walk for a model whose slots are projected to `slots` and span
/// bytes `span_bytes` for a global layer at `context`.
///
/// Port-added helper mirroring `cuda_model.Arena.bytes`.
#[must_use]
pub fn arena_span_bytes(
    c: &Config,
    layer: usize,
    slot: usize,
    _slots: usize,
    context: usize,
) -> u64 {
    let row = c.kv_width() * 2;
    let per = context.div_ceil(crate::cuda_model::PAGE_TOKENS);
    let rows = if c.global[layer] {
        per * crate::cuda_model::PAGE_TOKENS
    } else {
        crate::cuda_model::RING_ROWS
    };
    slot as u64 * rows as u64 * row as u64
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cuda_model::{PAGE_TOKENS, RING_ROWS, pages_of};

    fn release() -> Config {
        let mut c = crate::config::parse(crate::config::FIXTURE).unwrap();
        c.fp4_mlp = true;
        c
    }

    fn fake_spans(c: &Config, slots: usize, context: usize) -> Vec<Span> {
        let per = pages_of(context);
        let kvw = c.kv_width();
        let rb = kvw * 2;
        let mut spans = Vec::new();
        for (i, &global) in c.global[..c.layers].iter().enumerate() {
            let k = ((i as u64) + 1) << 40;
            let rows = if global {
                per * PAGE_TOKENS
            } else {
                RING_ROWS
            };
            let half = slots * rows * rb;
            spans.push(Span {
                k,
                v: k + half as u64,
                rows,
                row_bytes: rb,
                ring: !global,
            });
        }
        spans
    }

    /// Upstream: `cuda_snap.zig:113  test "ricursive cuda state: each ring's last 1,023 rows at their ring rows, wrapped in two runs; globals' first at rows"`.
    #[test]
    fn ricursive_cuda_state_each_rings_last_1023_rows_at_their_ring_rows_wrapped_in_two_runs_globals_first_at_rows()
    {
        let c = release();
        let spans = fake_spans(&c, 3, 8192);
        let rb = c.kv_width() * 2;
        let at = 3500usize;
        assert_eq!(rb, 2048);
        assert_eq!(
            bytes(&c, at),
            2 * (16 * at + 64 * 1023) as u64 * rb as u64
        );
        let runs = plan_runs(&spans, c.window, 2, at);
        assert_eq!(runs.len(), 2 * (16 + 64 * 2));
        // layer 0 is sliding: slot 2's ring starts 2 * 3,072 rows in; its K rows 2,477.. then 0..
        let k0 = spans[0].k + 2 * RING_ROWS as u64 * rb as u64;
        assert_eq!(
            (runs[0].dev, runs[0].off, runs[0].len),
            (
                k0 + ((at - 1023) * rb) as u64,
                0,
                (RING_ROWS - (at - 1023)) * rb
            )
        );
        assert_eq!(
            (runs[1].dev, runs[1].off, runs[1].len),
            (k0, runs[0].len, (at % RING_ROWS) * rb)
        );
        assert_eq!(
            runs[2].dev,
            spans[0].v + 2 * RING_ROWS as u64 * rb as u64 + ((at - 1023) * rb) as u64
        );
        // layer 4 is global: one run of K and one of V from the slot's first page (the identity table)
        assert!(c.global[4]);
        let g = &runs[4 * 4..4 * 4 + 2];
        assert_eq!(
            (g[0].dev, g[0].off, g[0].len),
            (
                spans[4].k + 2 * (pages_of(8192) * PAGE_TOKENS * rb) as u64,
                g[0].off,
                at * rb
            )
        );
        assert_eq!(
            g[1].dev,
            spans[4].v + 2 * (pages_of(8192) * PAGE_TOKENS * rb) as u64
        );
        let mut total = 0usize;
        for (i, r) in runs.iter().enumerate() {
            if i > 0 {
                assert_eq!(runs[i - 1].off + runs[i - 1].len, r.off);
            }
            total += r.len;
        }
        assert_eq!(total as u64, bytes(&c, at));
    }

    /// Upstream: `cuda_snap.zig:143  test "ricursive cuda state: before the window fills, a ring keeps every position from 0 in one run"`.
    #[test]
    fn ricursive_cuda_state_before_the_window_fills_a_ring_keeps_every_position_from_0_in_one_run() {
        let c = release();
        let spans = fake_spans(&c, 1, 4096);
        let at = 510usize;
        let runs = plan_runs(&spans, c.window, 0, at);
        assert_eq!(runs.len(), 2 * c.layers);
        for r in &runs {
            assert_eq!(r.len, at * 2048);
        }
        assert_eq!(bytes(&c, at), 2 * c.layers as u64 * at as u64 * 2048);
    }

    /// Upstream: `cuda_snap.zig:156  test "ricursive cuda state: the key names the shape; another shape's state is refused"`.
    #[test]
    fn ricursive_cuda_state_the_key_names_the_shape_another_shapes_state_is_refused() {
        let c = release();
        let mut other = c.clone();
        other.global[0] = true;
        assert!(same_key(&key_of(&c), &key_of(&c)));
        assert!(!same_key(&key_of(&c), &key_of(&other)));
        // a state keyed for `other` does not match `c` (restore's guard)
        assert!(!same_key(&key_of(&c), &key_of(&other)));
    }

    /// Port-added: the arena span helper agrees with the fake spans used in upstream's test.
    #[test]
    fn port_added_arena_span_bytes_agrees_with_fake_spans() {
        let c = release();
        let spans = fake_spans(&c, 3, 8192);
        for (i, sp) in spans.iter().enumerate().take(c.layers) {
            assert_eq!(
                arena_span_bytes(&c, i, 2, 3, 8192),
                2 * sp.rows as u64 * sp.row_bytes as u64
            );
            assert_eq!(
                sp.v - sp.k,
                3 * sp.rows as u64 * sp.row_bytes as u64
            );
        }
    }
}
