//! Borrowed buffers and caller-owned pipelines encode a round without
//! allocating, committing or reading back.
//!
//! Port of `zig/src/families/qwen27/gdn.zig` (180 lines) — the Span checks,
//! the round's buffer set, and the dispatch encodes. macOS-gated (the Metal
//! host).

#![cfg(target_os = "macos")]

use tensorfold_core::deltanet_kernels::Pipelines;
use crate::gdn_contract as abi;
use tensorfold_metal::{Buffer, Encoder, Pipeline};

use crate::gdn_plan::Plan;

/// Why a round encode refused (upstream gdn.zig's error set).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    BadGdnBuffer,
    BadGdnPlan,
    AliasedGdnState,
    UnsupportedGdnPipeline,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let text = match self {
            Error::BadGdnBuffer => "bad GDN buffer",
            Error::BadGdnPlan => "bad GDN plan",
            Error::AliasedGdnState => "two GDN buffers alias",
            Error::UnsupportedGdnPipeline => "the GDN pipeline's SIMD shape is unsupported",
        };
        write!(f, "{text}")
    }
}

impl std::error::Error for Error {}

/// A borrowed buffer's span (upstream gdn.zig:6  Span).
#[derive(Clone)]
pub struct Span {
    pub buffer: Buffer,
    pub offset: usize,
    pub bytes: usize,
}

impl Span {
    pub fn check(&self, required: usize) -> Result<(), Error> {
        abi::check_span(self.buffer.len(), self.offset, self.bytes, required, 2)
            .map_err(|_| Error::BadGdnBuffer)
    }

    pub fn bind(&self, e: &Encoder<'_>, index: usize) {
        e.set_buffer(&self.buffer, self.offset, index);
    }

    pub fn overlaps(&self, b: &Span) -> bool {
        std::ptr::eq(&self.buffer.inner, &b.buffer.inner)
            && self.offset < b.offset + b.bytes
            && b.offset < self.offset + self.bytes
    }
}

/// The round's buffer set (upstream gdn.zig:27  Buffers).
#[allow(clippy::module_name_repetitions)]
pub struct Buffers {
    pub qkv: Span,
    pub a: Span,
    pub b: Span,
    pub z: Span,
    pub conv_weight: Span,
    pub a_log: Span,
    pub dt: Span,
    pub norm: Span,
    pub history: Span,
    pub state: Span,
    pub query: Span,
    pub key: Span,
    pub value: Span,
    pub decay: Span,
    pub mixing: Span,
    pub tails: Span,
    pub snapshots: Span,
    pub recurrent: Span,
    pub output: Span,
    pub next_state: Span,
    pub next_history: Span,
    pub parents: Span,
    pub windows: Span,
    pub row_slots: Span,
    pub segments: Span,
    pub keeps: Span,
    pub kept_rows: Span,
}

impl Buffers {
    /// The spans against the dispatch's byte counts, the four-byte
    /// alignments, and the read/write aliasing rules (upstream gdn.zig:53
    /// check).
    pub fn check(
        &self,
        sizes: &abi::Bytes,
        kinds: abi::WeightKinds,
        p: &abi::Params,
        plan: &Plan,
    ) -> Result<(), Error> {
        let c = |elements: usize, copies: usize, width: usize| {
            abi::count_bytes(elements, copies, width).map_err(|_| Error::BadGdnBuffer)
        };
        self.qkv.check(sizes.qkv)?;
        for name in [&self.a, &self.b, &self.mixing] {
            name.check(sizes.heads)?;
        }
        self.z.check(sizes.value)?;
        self.conv_weight.check(sizes.conv_weight)?;
        self.a_log.check(sizes.a_log)?;
        self.dt.check(sizes.dt)?;
        self.norm.check(sizes.norm)?;
        for name in [&self.history, &self.next_history] {
            name.check(sizes.history)?;
        }
        for name in [&self.state, &self.next_state] {
            name.check(sizes.state)?;
        }
        for name in [&self.query, &self.key] {
            name.check(sizes.query)?;
        }
        for name in [&self.value, &self.recurrent, &self.output] {
            name.check(sizes.value)?;
        }
        self.decay.check(sizes.decay)?;
        self.tails.check(sizes.tails)?;
        self.snapshots.check(sizes.snapshots)?;
        self.parents.check(c(p.rows as usize, 1, 4)?)?;
        self.windows
            .check(c(p.rows as usize, p.taps as usize, 4)?)?;
        self.row_slots.check(c(p.rows as usize, 1, 4)?)?;
        self.segments
            .check(std::mem::size_of::<abi::Segment>().checked_mul(plan.segments.len()).ok_or(Error::BadGdnBuffer)?)?;
        self.keeps
            .check(std::mem::size_of::<abi::Keep>().checked_mul(plan.keeps.len()).ok_or(Error::BadGdnBuffer)?)?;
        self.kept_rows
            .check(c(plan.kept_rows.len(), 1, 4)?)?;
        for name in [
            &self.state,
            &self.next_state,
            &self.decay,
            &self.snapshots,
            &self.parents,
            &self.windows,
            &self.row_slots,
            &self.segments,
            &self.keeps,
            &self.kept_rows,
        ] {
            if name.offset % 4 != 0 {
                return Err(Error::BadGdnBuffer);
            }
        }
        if (kinds.conv == abi::Storage::F32 && self.conv_weight.offset % 4 != 0)
            || (kinds.a_log == abi::Storage::F32 && self.a_log.offset % 4 != 0)
            || (kinds.dt == abi::Storage::F32 && self.dt.offset % 4 != 0)
            || (kinds.norm == abi::Storage::F32 && self.norm.offset % 4 != 0)
        {
            return Err(Error::BadGdnBuffer);
        }
        let reads = [
            &self.qkv,
            &self.a,
            &self.b,
            &self.z,
            &self.conv_weight,
            &self.a_log,
            &self.dt,
            &self.norm,
            &self.history,
            &self.state,
            &self.parents,
            &self.windows,
            &self.row_slots,
            &self.segments,
            &self.keeps,
            &self.kept_rows,
        ];
        let writes = [
            &self.query,
            &self.key,
            &self.value,
            &self.decay,
            &self.mixing,
            &self.tails,
            &self.snapshots,
            &self.recurrent,
            &self.output,
            &self.next_state,
            &self.next_history,
        ];
        for (index, write) in writes.iter().enumerate() {
            for read in &reads {
                if write.overlaps(read) {
                    return Err(Error::AliasedGdnState);
                }
            }
            for other in &writes[..index] {
                if write.overlaps(other) {
                    return Err(Error::AliasedGdnState);
                }
            }
        }
        Ok(())
    }
}

/// The round's encode (upstream gdn.zig:96  Round; the pipelines are the
/// caller's DeltaNet set).
pub struct Round {
    pub p: abi::Params,
    pub b: Buffers,
    pub pipelines: Pipelines,
    pub segments: usize,
    pub conv_width: usize,
}

impl Round {
    pub fn init(
        shape: &abi::Shape,
        kinds: abi::WeightKinds,
        p: abi::Params,
        plan: &Plan,
        b: Buffers,
        pipelines: Pipelines,
    ) -> Result<Round, Error> {
        if plan.parents.len() != p.rows as usize
            || plan.segments.is_empty()
            || plan.keeps.len() != plan.segments.len()
        {
            return Err(Error::BadGdnPlan);
        }
        b.check(&abi::Bytes::init(shape, &p, kinds).map_err(|_| Error::BadGdnPlan)?, kinds, &p, plan)?;
        for pipeline in [
            &pipelines.pre,
            &pipelines.post,
            &pipelines.conv_commit,
        ] {
            if pipeline.simd_width() != 32 || pipeline.max_threads() < 32 {
                return Err(Error::UnsupportedGdnPipeline);
            }
        }
        for pipeline in [&pipelines.tree, &pipelines.replay] {
            if pipeline.simd_width() != 32 || pipeline.max_threads() < 128 {
                return Err(Error::UnsupportedGdnPipeline);
            }
        }
        Ok(Round {
            p,
            b,
            pipelines,
            segments: plan.segments.len(),
            conv_width: shape.conv,
        })
    }

    pub fn prepare(&self, e: &Encoder<'_>) {
        e.set_pipeline(&self.pipelines.pre);
        for (j, b) in [
            &self.b.qkv,
            &self.b.a,
            &self.b.b,
            &self.b.history,
            &self.b.conv_weight,
            &self.b.a_log,
            &self.b.dt,
            &self.b.windows,
            &self.b.row_slots,
        ]
        .iter()
        .enumerate()
        {
            b.bind(e, j);
        }
        e.set_value(&self.p, 9);
        for (j, b) in [
            &self.b.query,
            &self.b.key,
            &self.b.value,
            &self.b.decay,
            &self.b.mixing,
            &self.b.tails,
        ]
        .iter()
        .enumerate()
        {
            b.bind(e, 10 + j);
        }
        e.dispatch_groups(
            (1, (2 * self.p.nk + self.p.nv) as u64, self.p.rows as u64),
            (32, 1, 1),
        );
        e.barrier();
    }

    pub fn forward(&self, e: &Encoder<'_>) {
        e.set_pipeline(&self.pipelines.tree);
        for (j, b) in [
            &self.b.query,
            &self.b.key,
            &self.b.value,
            &self.b.decay,
            &self.b.mixing,
            &self.b.state,
            &self.b.parents,
            &self.b.segments,
        ]
        .iter()
        .enumerate()
        {
            b.bind(e, j);
        }
        e.set_value(&self.p, 8);
        for (j, b) in [&self.b.recurrent, &self.b.snapshots].iter().enumerate() {
            b.bind(e, 9 + j);
        }
        self.state_grid(e);
        e.barrier();
        e.set_pipeline(&self.pipelines.post);
        for (j, b) in [&self.b.recurrent, &self.b.z, &self.b.norm].iter().enumerate() {
            b.bind(e, j);
        }
        e.set_value(&self.p, 3);
        self.b.output.bind(e, 4);
        e.dispatch_groups((1, self.p.nv as u64, self.p.rows as u64), (32, 1, 1));
        e.barrier();
    }

    pub fn forward_chain(&self, e: &Encoder<'_>, chain: &Pipeline) {
        self.scan_chain(e, chain, false);
        self.gate(e);
        self.commit_conv(e);
    }

    /// `wide`: tf_delta_gdn_chain_wide's grid, 4 value columns a simdgroup
    /// (prompt chunks, dk = 128; upstream gdn.zig:127  scanChain).
    pub fn scan_chain(&self, e: &Encoder<'_>, chain: &Pipeline, wide: bool) {
        e.set_pipeline(chain);
        for (j, b) in [
            &self.b.query,
            &self.b.key,
            &self.b.value,
            &self.b.decay,
            &self.b.mixing,
            &self.b.state,
            &self.b.segments,
        ]
        .iter()
        .enumerate()
        {
            b.bind(e, j);
        }
        e.set_value(&self.p, 7);
        for (j, b) in [&self.b.recurrent, &self.b.next_state].iter().enumerate() {
            b.bind(e, 8 + j);
        }
        if wide {
            e.dispatch(
                (
                    32,
                    (self.p.dv / 4) as u64,
                    (self.p.nv * self.segments as u32) as u64,
                ),
                (32, 4, 1),
            );
        } else {
            self.state_grid(e);
        }
        e.barrier();
    }

    pub fn gate(&self, e: &Encoder<'_>) {
        e.set_pipeline(&self.pipelines.post);
        for (j, b) in [&self.b.recurrent, &self.b.z, &self.b.norm].iter().enumerate() {
            b.bind(e, j);
        }
        e.set_value(&self.p, 3);
        self.b.output.bind(e, 4);
        e.dispatch_groups((1, self.p.nv as u64, self.p.rows as u64), (32, 1, 1));
        e.barrier();
    }

    pub fn commit_conv(&self, e: &Encoder<'_>) {
        e.set_pipeline(&self.pipelines.conv_commit);
        for (j, b) in [
            &self.b.history,
            &self.b.qkv,
            &self.b.kept_rows,
            &self.b.keeps,
            &self.b.windows,
        ]
        .iter()
        .enumerate()
        {
            b.bind(e, j);
        }
        e.set_value(&self.p, 5);
        self.b.next_history.bind(e, 6);
        e.dispatch(
            (self.conv_width as u64, self.segments as u64, 1),
            (32, 1, 1),
        );
        e.barrier();
    }

    pub fn commit(&self, e: &Encoder<'_>) {
        e.set_pipeline(&self.pipelines.replay);
        for (j, b) in [
            &self.b.key,
            &self.b.value,
            &self.b.decay,
            &self.b.mixing,
            &self.b.state,
            &self.b.kept_rows,
            &self.b.keeps,
        ]
        .iter()
        .enumerate()
        {
            b.bind(e, j);
        }
        e.set_value(&self.p, 7);
        self.b.next_state.bind(e, 8);
        self.state_grid(e);
        e.barrier();
        e.set_pipeline(&self.pipelines.conv_commit);
        for (j, b) in [
            &self.b.history,
            &self.b.qkv,
            &self.b.kept_rows,
            &self.b.keeps,
            &self.b.windows,
        ]
        .iter()
        .enumerate()
        {
            b.bind(e, j);
        }
        e.set_value(&self.p, 5);
        self.b.next_history.bind(e, 6);
        e.dispatch(
            (self.conv_width as u64, self.segments as u64, 1),
            (32, 1, 1),
        );
        e.barrier();
    }

    fn state_grid(&self, e: &Encoder<'_>) {
        e.dispatch(
            (32, self.p.dv as u64, (self.p.nv * self.segments as u32) as u64),
            (32, 4, 1),
        );
    }
}
