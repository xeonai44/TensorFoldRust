//! One ordered Q/K norm and RoPE launch, shared by full attention and
//! keys-only prompt tails.
//!
//! Port of the host dispatch ordering of `zig/src/families/qwen27/
//! attention_prepare.zig` (119 lines). Upstream binds Metal pipelines/buffers
//! through `mtl.ComputeEncoder`; the port keeps the launch sequence over a
//! small [`PrepareEncoder`] trait so the recorded order and argument records
//! are host-testable without a device.

/// The norm/RoPE argument record (upstream `glue.zig:17 QkNormRope`, 44
/// bytes).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[repr(C)]
pub struct QkNormRope {
    pub width: u32,
    pub heads: u32,
    pub kv_heads: u32,
    pub rows: u32,
    pub rotary: u32,
    pub key_stride: u32,
    pub eps: f32,
    pub theta: f32,
    pub h_end: u32,
    pub w_end: u32,
    pub plane: u32,
}

/// Upstream's `planning.Geometry` subset the prepare stage reads.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Geometry {
    pub dim: u32,
    pub heads: u32,
    pub kv_heads: u32,
    pub rotary: u32,
}

/// A bound buffer view (upstream `projection.Ref`'s buffer/offset).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Ref {
    pub buffer: u32,
    pub offset: usize,
}

impl Ref {
    pub const fn new(buffer: u32, offset: usize) -> Ref {
        Ref { buffer, offset }
    }
}

/// The prepare stage's inputs (upstream `attention.zig:242 Preprocess`, the
/// fields `encode` reads).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Preprocess {
    pub geometry: Geometry,
    pub rows: u32,
    pub qg: Ref,
    pub mixed: Ref,
    pub q_gain: Ref,
    pub k_gain: Ref,
    pub positions: Ref,
    pub norm_q: Ref,
    pub norm_k: Ref,
    pub query: Ref,
    pub rotated_key: Ref,
    pub key_row_stride: u32,
    pub eps: f32,
    pub theta: f64,
    pub h_end: u32,
    pub w_end: u32,
    pub plane: u32,
}

/// The scratch fields `cache` binds (upstream `scratch.get(...)`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ScratchRefs {
    pub nodes: Ref,
    pub q_rows: Ref,
    pub qa: Ref,
}

/// The binding fields `cache` binds (upstream `binding.get(...)`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BindingRefs {
    pub caches: Ref,
    pub meta: Ref,
}

/// The pack argument record's fields `cache` sets in the non-direct branch
/// (upstream's `args`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CacheArgs {
    pub dim: u32,
    pub kv_heads: u32,
    pub packed_rows: u32,
}

/// The plan row count `cache` reads.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PlanRows {
    pub rows: u32,
}

/// The encoder surface the prepare launch drives. Sizes are `(width, height,
/// depth)` as `Size.of`.
pub trait PrepareEncoder {
    fn set_pipeline(&mut self, pipeline: u32);
    fn set_buffer(&mut self, buffer: Ref, slot: usize);
    fn set_qk_norm_rope(&mut self, args: &QkNormRope, slot: usize);
    fn set_cache_args(&mut self, args: &CacheArgs, slot: usize);
    fn dispatch_groups(&mut self, grid: (usize, usize, usize), threads: (usize, usize, usize));
    fn dispatch_threads(&mut self, grid: (usize, usize, usize), threads: (usize, usize, usize));
    fn barrier(&mut self);
}

/// The fused norm and RoPE dispatch shared by full attention and keys-only
/// prompt tails.
///
/// Upstream: `attention_prepare.zig:4  pub fn encode`.
pub fn encode<E: PrepareEncoder>(
    e: &mut E,
    pipeline: u32,
    p: &Preprocess,
    keys_only: bool,
) {
    let g = p.geometry;
    e.set_pipeline(pipeline);
    for (i, r) in [
        p.qg,
        p.mixed,
        p.q_gain,
        p.k_gain,
        p.positions,
    ]
    .iter()
    .enumerate()
    {
        e.set_buffer(*r, i);
    }
    let args = QkNormRope {
        width: g.dim,
        heads: if keys_only { 0 } else { g.heads },
        kv_heads: g.kv_heads,
        rows: p.rows,
        rotary: g.rotary,
        key_stride: if p.key_row_stride == 0 {
            2 * g.kv_heads * g.dim
        } else {
            p.key_row_stride
        },
        eps: p.eps,
        theta: p.theta as f32,
        h_end: p.h_end,
        w_end: p.w_end,
        plane: p.plane,
    };
    e.set_qk_norm_rope(&args, 5);
    for (i, r) in [p.norm_q, p.norm_k, p.query, p.rotated_key]
        .iter()
        .enumerate()
    {
        e.set_buffer(*r, 6 + i);
    }
    let heads = if keys_only { 0 } else { g.heads };
    e.dispatch_groups(
        ((heads + g.kv_heads) as usize, p.rows as usize, 1),
        (64, 1, 1),
    );
    e.barrier();
}

/// The pack barrier stays in the consumer. No intermediate barrier, append or
/// pack follows a direct prepare.
///
/// Upstream: `attention_prepare.zig:16  pub fn direct`.
#[must_use]
pub fn direct(units: bool, fused: bool) -> bool {
    units && fused
}

/// The cache/packed-query prepare: direct when `prepared` is present, else
/// append then pack.
///
/// Upstream: `attention_prepare.zig:19  pub fn cache`.
#[allow(clippy::too_many_arguments)]
pub fn cache<E: PrepareEncoder>(
    e: &mut E,
    pipes: &[u32],
    prepared: Option<&Preprocess>,
    scratch: &ScratchRefs,
    binding: &BindingRefs,
    plan: &PlanRows,
    q: Ref,
    k: Ref,
    v: Ref,
    args: &CacheArgs,
) {
    if let Some(p) = prepared {
        let g = p.geometry;
        e.set_pipeline(pipes[12]);
        for (i, r) in [p.qg, p.mixed, p.q_gain, p.k_gain, p.positions]
            .iter()
            .enumerate()
        {
            e.set_buffer(*r, i);
        }
        let qk = QkNormRope {
            width: g.dim,
            heads: g.heads,
            kv_heads: g.kv_heads,
            rows: p.rows,
            rotary: g.rotary,
            key_stride: 2 * g.kv_heads * g.dim,
            eps: p.eps,
            theta: p.theta as f32,
            h_end: p.h_end,
            w_end: p.w_end,
            plane: p.plane,
        };
        e.set_qk_norm_rope(&qk, 5);
        for (i, r) in [
            p.norm_q,
            p.norm_k,
            p.query,
            p.rotated_key,
            binding.caches,
            binding.meta,
            scratch.nodes,
            scratch.q_rows,
            scratch.qa,
        ]
        .iter()
        .enumerate()
        {
            e.set_buffer(*r, 6 + i);
        }
        e.dispatch_groups(
            ((g.heads + 2 * g.kv_heads) as usize, p.rows as usize, 1),
            (64, 1, 1),
        );
    } else {
        e.set_pipeline(pipes[2]);
        for (i, r) in [k, v, binding.caches, binding.meta, scratch.nodes]
            .iter()
            .enumerate()
        {
            e.set_buffer(*r, i);
        }
        e.set_cache_args(args, 5);
        e.dispatch_threads(
            (args.dim as usize, args.kv_heads as usize, plan.rows as usize),
            (32, 4, 1),
        );
        e.set_pipeline(pipes[0]);
        for (i, r) in [q, scratch.q_rows, scratch.qa].iter().enumerate() {
            e.set_buffer(*r, i);
        }
        e.set_cache_args(args, 3);
        e.dispatch_threads(
            (
                args.dim as usize,
                args.packed_rows as usize,
                args.kv_heads as usize,
            ),
            (32, 4, 1),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::attention_input::{
        self, AttentionStage, Field, Fields, Ref as InRef, StageError, Sums, Weight, Weights,
    };

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Event {
        Q,
        Kv,
        Barrier,
        Fused,
        Append,
        Pack,
        Cache,
    }

    struct Recording {
        events: Vec<Event>,
        args: QkNormRope,
        pipeline: u32,
        grid: (usize, usize, usize),
        threads: (usize, usize, usize),
    }

    impl Default for Recording {
        fn default() -> Recording {
            Recording {
                events: Vec::new(),
                args: QkNormRope::default(),
                pipeline: 11,
                grid: (0, 0, 0),
                threads: (0, 0, 0),
            }
        }
    }

    impl Recording {
        fn add(&mut self, event: Event) {
            self.events.push(event);
        }
    }

    impl AttentionStage for Recording {
        fn quant(
            &mut self,
            weight: Weight,
            _input: InRef,
            _sums: Sums,
            _dims: InRef,
            out: InRef,
            _rows: u32,
        ) -> Result<(), StageError> {
            let _ = weight;
            self.add(if out.buffer == Field::QGate {
                Event::Q
            } else {
                Event::Kv
            });
            Ok(())
        }
        fn barrier(&mut self) {
            self.add(Event::Barrier);
        }
    }

    struct FieldsSource;

    impl Fields for FieldsSource {
        fn get(&self, field: Field) -> InRef {
            InRef {
                buffer: field,
                offset: 0,
            }
        }
    }

    impl PrepareEncoder for Recording {
        fn set_pipeline(&mut self, pipeline: u32) {
            self.pipeline = pipeline;
        }
        fn set_buffer(&mut self, _buffer: Ref, _slot: usize) {}
        fn set_qk_norm_rope(&mut self, args: &QkNormRope, _slot: usize) {
            self.args = *args;
        }
        fn set_cache_args(&mut self, _args: &CacheArgs, _slot: usize) {}
        fn dispatch_groups(&mut self, grid: (usize, usize, usize), threads: (usize, usize, usize)) {
            self.grid = grid;
            self.threads = threads;
            self.add(if self.pipeline == 12 {
                Event::Cache
            } else {
                Event::Fused
            });
        }
        fn dispatch_threads(
            &mut self,
            _grid: (usize, usize, usize),
            _threads: (usize, usize, usize),
        ) {
            self.add(if self.pipeline == 2 {
                Event::Append
            } else {
                Event::Pack
            });
        }
        fn barrier(&mut self) {
            self.add(Event::Barrier);
        }
    }

    fn preprocess(rows: u32) -> Preprocess {
        Preprocess {
            geometry: Geometry {
                dim: 256,
                heads: 24,
                kv_heads: 4,
                rotary: 64,
            },
            rows,
            eps: 1e-6,
            theta: 10_000_000.0,
            h_end: 12,
            w_end: 10,
            plane: rows,
            ..Default::default()
        }
    }

    /// Mirrors attention_prepare.zig:85: one fused norm and RoPE dispatch after
    /// projections and before append.
    #[test]
    fn one_fused_norm_and_rope_dispatch_after_projections_and_before_append() {
        assert_eq!(44, std::mem::size_of::<QkNormRope>());
        for rows in [1u32, 16, 2048] {
            for keys_only in [false, true] {
                let mut e = Recording::default();
                attention_input::project(
                    &mut e,
                    &Weights::default(),
                    &FieldsSource,
                    Sums {
                        ref_: InRef {
                            buffer: Field::Sums,
                            offset: 0,
                        },
                        stride: 0,
                    },
                    rows,
                    0,
                )
                .unwrap();
                let p = preprocess(rows);
                encode(&mut e, 11, &p, keys_only);
                e.add(Event::Append);
                assert_eq!(
                    e.events,
                    [
                        Event::Q,
                        Event::Kv,
                        Event::Barrier,
                        Event::Fused,
                        Event::Barrier,
                        Event::Append
                    ]
                );
                assert_eq!(if keys_only { 4 } else { 28 }, e.grid.0);
                assert_eq!(rows as usize, e.grid.1);
                assert_eq!(64, e.threads.0);
                assert_eq!(2048, e.args.key_stride);
                assert_eq!(rows, e.args.plane);
            }
        }
    }

    /// Mirrors attention_prepare.zig:102: fused M5 prepare writes cache and
    /// packed Q without append pack or intermediate barrier.
    #[test]
    fn fused_m5_prepare_writes_cache_and_packed_q_without_append_pack_or_intermediate_barrier() {
        let pipes: Vec<u32> = (0..13).collect();
        for units in [false, true] {
            for fused in [false, true] {
                let mut e = Recording::default();
                let p = preprocess(1);
                let args = CacheArgs {
                    dim: 256,
                    kv_heads: 4,
                    packed_rows: 16,
                };
                attention_input::project(
                    &mut e,
                    &Weights::default(),
                    &FieldsSource,
                    Sums {
                        ref_: InRef {
                            buffer: Field::Sums,
                            offset: 0,
                        },
                        stride: 0,
                    },
                    1,
                    0,
                )
                .unwrap();
                let is_direct = direct(units, fused);
                if !is_direct {
                    encode(&mut e, pipes[11], &p, false);
                }
                let scratch = ScratchRefs::default();
                let binding = BindingRefs::default();
                cache(
                    &mut e,
                    &pipes,
                    if is_direct { Some(&p) } else { None },
                    &scratch,
                    &binding,
                    &PlanRows { rows: 1 },
                    Ref::default(),
                    Ref::default(),
                    Ref::default(),
                    &args,
                );
                PrepareEncoder::barrier(&mut e); // first consumer, after all cache and QA writes
                let want: &[Event] = if is_direct {
                    &[
                        Event::Q,
                        Event::Kv,
                        Event::Barrier,
                        Event::Cache,
                        Event::Barrier,
                    ]
                } else {
                    &[
                        Event::Q,
                        Event::Kv,
                        Event::Barrier,
                        Event::Fused,
                        Event::Barrier,
                        Event::Append,
                        Event::Pack,
                        Event::Barrier,
                    ]
                };
                assert_eq!(want, e.events.as_slice());
                if is_direct {
                    assert_eq!(32, e.grid.0);
                    assert_eq!(64, e.threads.0);
                }
            }
        }
    }
}
