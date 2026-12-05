//! Per-layer logs outlive verification; a single layer scratch slab is
//! reused by caller-ordered encoders.
//!
//! Port of `zig/src/families/qwen27/gdn_pool_gpu.zig` (292 lines) — the
//! per-layer pool over the shared DeltaNet kernels, the metadata upload,
//! and the forward/chain/commit/clear walks. macOS-gated. The profile
//! spans ride upstream's gpu_profile (Phase 3, dropped like GLM's); the
//! encodes land directly on the caller's encoder in the same order.

#![cfg(target_os = "macos")]

use tensorfold_core::deltanet_kernels::Kernels as DeltaKernels;
use tensorfold_metal::{Buffer, Device, Encoder, MTLResourceOptions};

use crate::gdn::{self, Span};
use crate::gdn_contract as abi;
use crate::gdn_plan::{validate_plan, Budget, Plan, PlanError};
use crate::glue_gpu::Ref;

/// Why a pool walk refused (upstream gdn_pool_gpu.zig's error set, with the
/// downstream walks' refusals mapped).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    BadGdnProjectionCapacity,
    ShortGdnMetadata,
    BadGdnPoolIndex,
    BadGdnBuffer,
    NotAcceptedChain,
    BadGdnHook,
    BadGdnPlan,
    BadGdnParams,
    BadGdnKernel,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let text = match self {
            Error::BadGdnProjectionCapacity => "the pool's capacity is not 16-aligned",
            Error::ShortGdnMetadata => "the metadata view is short for the plan",
            Error::BadGdnPoolIndex => "the layer or slot is out of the pool",
            Error::BadGdnBuffer => "a buffer view is out of its buffer",
            Error::NotAcceptedChain => "the round's chain is not an accepted chain",
            Error::BadGdnHook => "the hook's block or rows are out of the plan",
            Error::BadGdnPlan => "the round's plan is wrong for the pool",
            Error::BadGdnParams => "the round's params are wrong for the shape",
            Error::BadGdnKernel => "the shared DeltaNet kernels refused the round",
        };
        write!(f, "{text}")
    }
}

impl std::error::Error for Error {}

/// The pool's slabs (upstream gdn_pool_gpu.zig:10  Field).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
enum Field {
    State = 0,
    NextState = 1,
    History = 2,
    NextHistory = 3,
    Qkv = 4,
    Query = 5,
    Key = 6,
    Value = 7,
    Decay = 8,
    Mixing = 9,
    Snapshots = 10,
    Tails = 11,
    Recurrent = 12,
}

const FIELDS: usize = 13;

/// The frame's plan views, uploaded before every walk (upstream
/// gdn_pool_gpu.zig:12  Metadata).
#[derive(Clone)]
pub struct Metadata {
    pub parents: Ref,
    pub windows: Ref,
    pub row_slots: Ref,
    pub segments: Ref,
    pub keeps: Ref,
    pub kept_rows: Ref,
}

impl Metadata {
    fn views(&self) -> [(&Ref, &'static str); 6] {
        [
            (&self.parents, "parents"),
            (&self.windows, "windows"),
            (&self.row_slots, "row_slots"),
            (&self.segments, "segments"),
            (&self.keeps, "keeps"),
            (&self.kept_rows, "kept_rows"),
        ]
    }

    /// The plan's bytes into the frame's views (upstream gdn_pool_gpu.zig
    /// :18  upload).
    pub fn upload(&self, plan: &Plan) -> Result<(), Error> {
        let views = self.views();
        let plan_bytes: [&[u8]; 6] = [
            slice_bytes(plan.parents.as_slice()),
            slice_bytes(plan.windows.as_slice()),
            slice_bytes(plan.row_slots.as_slice()),
            slice_bytes(plan.segments.as_slice()),
            slice_bytes(plan.keeps.as_slice()),
            slice_bytes(plan.kept_rows.as_slice()),
        ];
        for ((r, _), bytes) in views.iter().zip(plan_bytes.iter()) {
            let len = r.buffer.len();
            if r.offset > len || bytes.len() > len - r.offset {
                return Err(Error::ShortGdnMetadata);
            }
        }
        let mut targets = [
            self.parents.clone(),
            self.windows.clone(),
            self.row_slots.clone(),
            self.segments.clone(),
            self.keeps.clone(),
            self.kept_rows.clone(),
        ];
        for (r, bytes) in targets.iter_mut().zip(plan_bytes.iter()) {
            r.buffer.bytes_mut()[r.offset..][..bytes.len()].copy_from_slice(bytes);
        }
        Ok(())
    }
}

/// A plan slice's bytes (upstream's sliceAsBytes).
fn slice_bytes<T>(slice: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(slice.as_ptr() as *const u8, std::mem::size_of_val(slice)) }
}

/// The scalar weights' spans and kinds (upstream gdn_pool_gpu.zig:33
/// Scalars).
#[derive(Clone)]
pub struct Scalars {
    pub conv: Span,
    pub a_log: Span,
    pub dt: Span,
    pub norm: Span,
    pub kinds: abi::WeightKinds,
}

impl Scalars {
    pub fn from(g: &crate::gpu_weights::Gdn) -> Result<Scalars, Error> {
        Ok(Scalars {
            conv: tensor_span(&g.conv),
            a_log: tensor_span(&g.a_log),
            dt: tensor_span(&g.dt),
            norm: tensor_span(&g.norm),
            kinds: abi::WeightKinds {
                conv: abi::storage(g.conv.dtype).map_err(|_| Error::BadGdnParams)?,
                a_log: abi::storage(g.a_log.dtype).map_err(|_| Error::BadGdnParams)?,
                dt: abi::storage(g.dt.dtype).map_err(|_| Error::BadGdnParams)?,
                norm: abi::storage(g.norm.dtype).map_err(|_| Error::BadGdnParams)?,
            },
        })
    }
}

/// The host plan and the frame's metadata views (upstream gdn_pool_gpu.zig
/// :42  DevicePlan).
pub struct DevicePlan<'a> {
    pub host: &'a Plan,
    pub metadata: Metadata,
}

/// z, a and b in their own rows, or (zba_stride > 0) views into one fused
/// zba row (upstream gdn_pool_gpu.zig:44  Refs).
pub struct Refs {
    pub z: Ref,
    pub a: Ref,
    pub b: Ref,
    pub output: Ref,
    pub scalars: Scalars,
    pub zba_stride: u32,
}

/// The per-layer pool (upstream gdn_pool_gpu.zig:48  Pool).
pub struct Pool {
    pub budget: Budget,
    buffers: [Buffer; FIELDS],
    pub kernels: DeltaKernels,
}

impl Pool {
    pub fn init(
        device: &Device,
        shape: abi::Shape,
        layers: usize,
        slots: usize,
        capacity: usize,
    ) -> Result<Pool, Error> {
        let budget =
            Budget::init(shape, layers, slots, capacity).map_err(|_| Error::BadGdnPlan)?;
        if capacity % 16 != 0 {
            return Err(Error::BadGdnProjectionCapacity);
        }
        let widths = [
            budget.state,
            budget.state,
            budget.history,
            budget.history,
            budget.projections,
            budget.query,
            budget.key,
            budget.value,
            budget.decay,
            budget.mixing,
            budget.snapshots,
            budget.conv_tails,
            capacity * budget.shape.value * 2,
        ];
        let options = MTLResourceOptions::StorageModeShared
            | MTLResourceOptions::HazardTrackingModeUntracked;
        let mut buffers: Vec<Buffer> = Vec::with_capacity(FIELDS);
        for bytes in widths {
            buffers.push(device.buffer_with_options(bytes.max(16), options));
        }
        for field in [Field::State, Field::History] {
            let i = field as usize;
            buffers[i].bytes_mut()[..widths[i]].fill(0);
        }
        let kernels = DeltaKernels::init(device).map_err(|_| Error::BadGdnKernel)?;
        Ok(Pool {
            budget,
            buffers: match <[Buffer; FIELDS]>::try_from(buffers) {
                Ok(array) => array,
                Err(_) => unreachable!("exactly FIELDS widths were pushed"),
            },
            kernels,
        })
    }

    /// The span's buffer (the pool's own handle; the snapshot borrows it).
    /// The pool's committed spans come from the state/history slabs.
    pub fn buffer_of<'a>(&'a self, span: &Span) -> &'a Buffer {
        // the span's offset identifies its slab (state and history are the
        // zeroed pair; the layer walks name them)
        for field in [Field::State, Field::History] {
            let b = &self.buffers[field as usize];
            if std::ptr::eq(b.as_ptr(), span.buffer.as_ptr()) {
                return b;
            }
        }
        // the committed spans only name state/history
        unreachable!("a committed span's slab left the pool")
    }

    /// Borrow committed bytes only after all encoded work has completed
    /// (upstream gdn_pool_gpu.zig:76  committed).
    pub fn committed(
        &self,
        layer: usize,
        slot: usize,
        recurrent: bool,
    ) -> Result<&[u8], Error> {
        let off = if recurrent {
            self.budget
                .state_offset(layer, slot)
                .map_err(|_| Error::BadGdnPoolIndex)?
        } else {
            self.budget
                .history_offset(layer, slot)
                .map_err(|_| Error::BadGdnPoolIndex)?
        };
        let bytes = if recurrent {
            self.budget.shape.state * 4
        } else {
            self.budget.shape.conv * 2
        };
        let buffer = &self.buffers
            [if recurrent { Field::State } else { Field::History } as usize];
        Ok(&buffer.bytes()[off..][..bytes])
    }

    /// Where a slot's committed state (recurrent) or conv history lives,
    /// for copies on the GPU (upstream gdn_pool_gpu.zig:81
    /// committedSpan).
    pub fn committed_span(
        &self,
        layer: usize,
        slot: usize,
        recurrent: bool,
    ) -> Result<Span, Error> {
        let off = if recurrent {
            self.budget
                .state_offset(layer, slot)
                .map_err(|_| Error::BadGdnPoolIndex)?
        } else {
            self.budget
                .history_offset(layer, slot)
                .map_err(|_| Error::BadGdnPoolIndex)?
        };
        let bytes = if recurrent {
            self.budget.shape.state * 4
        } else {
            self.budget.shape.conv * 2
        };
        Ok(Span {
            buffer: self.buffers[if recurrent { Field::State } else { Field::History } as usize]
                .clone(),
            offset: off,
            bytes,
        })
    }

    /// The layer's projected qkv slab (upstream gdn_pool_gpu.zig:90
    /// projected).
    pub fn projected(&self, layer: usize) -> Result<Ref, Error> {
        let span = self.layer_span(Field::Qkv, layer)?;
        Ok(Ref { buffer: span.buffer, offset: span.offset })
    }

    /// The one-round walk: metadata, prepare, scan (upstream
    /// gdn_pool_gpu.zig:95  forward).
    pub fn forward(
        &mut self,
        layer: usize,
        plan: &DevicePlan<'_>,
        refs: &Refs,
        e: &Encoder<'_>,
    ) -> Result<(), Error> {
        validate_plan(
            &self.budget.shape,
            self.budget.slots,
            self.budget.rows,
            plan.host,
        )
        .map_err(map_plan)?;
        let prepared = self.round(layer, plan, refs)?;
        plan.metadata.upload(plan.host)?;
        prepared.prepare(e);
        prepared.forward(e);
        Ok(())
    }

    /// Publish a fully kept chain after its per-position update; prompt
    /// chains take the wide scan (upstream gdn_pool_gpu.zig:106
    /// forwardChain).
    pub fn forward_chain(
        &mut self,
        layer: usize,
        plan: &DevicePlan<'_>,
        refs: &Refs,
        e: &Encoder<'_>,
        prompt: bool,
    ) -> Result<(), Error> {
        validate_plan(
            &self.budget.shape,
            self.budget.slots,
            self.budget.rows,
            plan.host,
        )
        .map_err(map_plan)?;
        for (segment, keep) in plan.host.segments.iter().zip(plan.host.keeps.iter()) {
            if keep.rows != segment.rows {
                return Err(Error::NotAcceptedChain);
            }
            for row in 0..segment.rows as usize {
                let expected = if row == 0 { -1 } else { row as i32 - 1 };
                if plan.host.parents[segment.first as usize + row] != expected {
                    return Err(Error::NotAcceptedChain);
                }
            }
        }
        let prepared = self.round(layer, plan, refs)?;
        plan.metadata.upload(plan.host)?;
        prepared.prepare(e);
        let wide =
            prompt && self.budget.shape.c.dk == 128 && self.budget.shape.c.dv % 4 == 0;
        prepared.scan_chain(
            e,
            if wide { &self.kernels.chain_wide } else { &self.kernels.chain },
            wide,
        );
        prepared.gate(e);
        prepared.commit_conv(e);
        let p = prepared.p;
        e.set_pipeline(&self.kernels.publish);
        prepared.b.next_state.bind(e, 0);
        prepared.b.next_history.bind(e, 1);
        e.set_buffer(&plan.metadata.keeps.buffer, plan.metadata.keeps.offset, 2);
        e.set_value(&p, 3);
        prepared.b.state.bind(e, 4);
        prepared.b.history.bind(e, 5);
        e.dispatch(
            (
                self.budget.shape.state as u64,
                plan.host.keeps.len() as u64,
                1,
            ),
            (32, 1, 1),
        );
        e.barrier();
        Ok(())
    }

    /// The commit walk: metadata then the device commits (upstream
    /// gdn_pool_gpu.zig:139  commit).
    pub fn commit(
        &mut self,
        layer: usize,
        plan: &DevicePlan<'_>,
        e: &Encoder<'_>,
    ) -> Result<(), Error> {
        validate_plan(
            &self.budget.shape,
            self.budget.slots,
            self.budget.rows,
            plan.host,
        )
        .map_err(map_plan)?;
        plan.metadata.upload(plan.host)?;
        self.commit_device(layer, plan, e)
    }

    /// Caller-generated keep descriptors remain on the GPU while the
    /// admitted host plan fixes dispatch bounds (upstream gdn_pool_gpu.zig
    /// :146  commitDevice).
    pub fn commit_device(
        &mut self,
        layer: usize,
        plan: &DevicePlan<'_>,
        e: &Encoder<'_>,
    ) -> Result<(), Error> {
        self.commit_scan(layer, plan, e)?;
        e.barrier();
        self.commit_publish(layer, plan, e)?;
        e.barrier();
        Ok(())
    }

    /// A commit's replay and conv window, unfenced; the replay writes in
    /// place when every keep stays in its slot (upstream gdn_pool_gpu.zig
    /// :153  commitScan).
    pub fn commit_scan(
        &mut self,
        layer: usize,
        plan: &DevicePlan<'_>,
        e: &Encoder<'_>,
    ) -> Result<(), Error> {
        validate_plan(
            &self.budget.shape,
            self.budget.slots,
            self.budget.rows,
            plan.host,
        )
        .map_err(map_plan)?;
        let kinds = abi::WeightKinds {
            conv: abi::Storage::Bf16,
            a_log: abi::Storage::Bf16,
            dt: abi::Storage::Bf16,
            norm: abi::Storage::Bf16,
        };
        let p = self
            .budget
            .shape
            .params(plan.host.parents.len(), self.budget.slots, kinds)
            .map_err(|_| Error::BadGdnParams)?;
        let state = self.layer_span(Field::State, layer)?;
        let history = self.layer_span(Field::History, layer)?;
        let next_history = self.layer_span(Field::NextHistory, layer)?;
        let m = &plan.metadata;
        e.set_pipeline(&self.kernels.pipelines.replay);
        self.layer_span(Field::Key, layer)?.bind(e, 0);
        self.layer_span(Field::Value, layer)?.bind(e, 1);
        self.layer_span(Field::Decay, layer)?.bind(e, 2);
        self.layer_span(Field::Mixing, layer)?.bind(e, 3);
        state.bind(e, 4);
        e.set_buffer(&m.kept_rows.buffer, m.kept_rows.offset, 5);
        e.set_buffer(&m.keeps.buffer, m.keeps.offset, 6);
        e.set_value(&p, 7);
        let out = if in_place(plan.host) {
            state
        } else {
            self.layer_span(Field::NextState, layer)?
        };
        e.set_buffer(&out.buffer, out.offset, 8);
        e.dispatch(
            (
                32,
                p.dv as u64,
                (p.nv as usize * plan.host.keeps.len()) as u64,
            ),
            (32, 4, 1),
        );
        e.set_pipeline(&self.kernels.pipelines.conv_commit);
        history.bind(e, 0);
        self.layer_span(Field::Qkv, layer)?.bind(e, 1);
        e.set_buffer(&m.kept_rows.buffer, m.kept_rows.offset, 2);
        e.set_buffer(&m.keeps.buffer, m.keeps.offset, 3);
        e.set_buffer(&m.windows.buffer, m.windows.offset, 4);
        e.set_value(&p, 5);
        next_history.bind(e, 6);
        e.dispatch(
            (self.budget.shape.conv as u64, plan.host.keeps.len() as u64, 1),
            (32, 1, 1),
        );
        Ok(())
    }

    /// After commitScan's fence: the new conv window (and the state, when
    /// it went to next_state) into place, unfenced (upstream
    /// gdn_pool_gpu.zig:196  commitPublish).
    pub fn commit_publish(
        &mut self,
        layer: usize,
        plan: &DevicePlan<'_>,
        e: &Encoder<'_>,
    ) -> Result<(), Error> {
        let kinds = abi::WeightKinds {
            conv: abi::Storage::Bf16,
            a_log: abi::Storage::Bf16,
            dt: abi::Storage::Bf16,
            norm: abi::Storage::Bf16,
        };
        let p = self
            .budget
            .shape
            .params(plan.host.parents.len(), self.budget.slots, kinds)
            .map_err(|_| Error::BadGdnParams)?;
        let state = self.layer_span(Field::State, layer)?;
        let history = self.layer_span(Field::History, layer)?;
        let next_history = self.layer_span(Field::NextHistory, layer)?;
        let m = &plan.metadata;
        if in_place(plan.host) {
            e.set_pipeline(&self.kernels.publish_conv);
            next_history.bind(e, 0);
            e.set_buffer(&m.keeps.buffer, m.keeps.offset, 1);
            e.set_value(&p, 2);
            history.bind(e, 3);
            e.dispatch(
                (self.budget.shape.conv as u64, plan.host.keeps.len() as u64, 1),
                (32, 1, 1),
            );
            return Ok(());
        }
        e.set_pipeline(&self.kernels.publish);
        self.layer_span(Field::NextState, layer)?.bind(e, 0);
        next_history.bind(e, 1);
        e.set_buffer(&m.keeps.buffer, m.keeps.offset, 2);
        e.set_value(&p, 3);
        state.bind(e, 4);
        history.bind(e, 5);
        e.dispatch(
            (
                self.budget.shape.state as u64,
                plan.host.keeps.len() as u64,
                1,
            ),
            (32, 1, 1),
        );
        Ok(())
    }

    /// A slot's state and history to zero (upstream gdn_pool_gpu.zig:232
    /// clearSlot).
    pub fn clear_slot(&mut self, slot: u32, e: &Encoder<'_>) -> Result<(), Error> {
        if slot as usize >= self.budget.slots {
            return Err(Error::BadGdnPoolIndex);
        }
        let k = abi::WeightKinds {
            conv: abi::Storage::Bf16,
            a_log: abi::Storage::Bf16,
            dt: abi::Storage::Bf16,
            norm: abi::Storage::Bf16,
        };
        let p = self
            .budget
            .shape
            .params(1, self.budget.slots, k)
            .map_err(|_| Error::BadGdnParams)?;
        e.set_pipeline(&self.kernels.clear);
        e.set_buffer(&self.buffers[Field::State as usize], 0, 0);
        e.set_buffer(&self.buffers[Field::History as usize], 0, 1);
        e.set_value(&p, 2);
        e.set_value(&slot, 3);
        e.dispatch(
            (
                self.budget.shape.state as u64,
                self.budget.layers as u64,
                1,
            ),
            (32, 1, 1),
        );
        e.barrier();
        Ok(())
    }

    /// The round's buffers and dispatch plan (upstream gdn_pool_gpu.zig:251
    /// round).
    fn round(
        &self,
        layer: usize,
        device_plan: &DevicePlan<'_>,
        refs: &Refs,
    ) -> Result<gdn::Round, Error> {
        let plan = device_plan.host;
        if plan.parents.len() > self.budget.rows {
            return Err(Error::BadGdnPoolIndex);
        }
        let mut p = self
            .budget
            .shape
            .params(plan.parents.len(), self.budget.slots, refs.scalars.kinds)
            .map_err(|_| Error::BadGdnParams)?;
        p.zba_stride = refs.zba_stride;
        let bytes =
            abi::Bytes::init(&self.budget.shape, &p, refs.scalars.kinds)
                .map_err(|_| Error::BadGdnParams)?;
        let m = &device_plan.metadata;
        let zs = refs.zba_stride as usize;
        let heads = self.budget.shape.c.v_heads;
        let tails = Ref { buffer: self.buffers[Field::Tails as usize].clone(), offset: 0 };
        let snapshots =
            Ref { buffer: self.buffers[Field::Snapshots as usize].clone(), offset: 0 };
        let recurrent =
            Ref { buffer: self.buffers[Field::Recurrent as usize].clone(), offset: 0 };
        let b = gdn::Buffers {
            qkv: self.layer_span(Field::Qkv, layer)?,
            a: ref_span(
                &refs.a,
                if zs == 0 { bytes.heads } else { ((p.rows as usize - 1) * zs + heads) * 2 },
            )?,
            b: ref_span(
                &refs.b,
                if zs == 0 { bytes.heads } else { ((p.rows as usize - 1) * zs + heads) * 2 },
            )?,
            z: ref_span(
                &refs.z,
                if zs == 0 {
                    bytes.value
                } else {
                    ((p.rows as usize - 1) * zs + self.budget.shape.value) * 2
                },
            )?,
            conv_weight: refs.scalars.conv.clone(),
            a_log: refs.scalars.a_log.clone(),
            dt: refs.scalars.dt.clone(),
            norm: refs.scalars.norm.clone(),
            history: self.layer_span(Field::History, layer)?,
            state: self.layer_span(Field::State, layer)?,
            query: self.layer_span(Field::Query, layer)?,
            key: self.layer_span(Field::Key, layer)?,
            value: self.layer_span(Field::Value, layer)?,
            decay: self.layer_span(Field::Decay, layer)?,
            mixing: self.layer_span(Field::Mixing, layer)?,
            tails: ref_span(&tails, bytes.tails)?,
            snapshots: ref_span(&snapshots, bytes.snapshots)?,
            recurrent: ref_span(&recurrent, bytes.value)?,
            output: ref_span(&refs.output, bytes.value)?,
            next_state: self.layer_span(Field::NextState, layer)?,
            next_history: self.layer_span(Field::NextHistory, layer)?,
            parents: ref_span(&m.parents, plan.parents.len() * 4)?,
            windows: ref_span(&m.windows, plan.windows.len() * 4)?,
            row_slots: ref_span(&m.row_slots, plan.row_slots.len() * 4)?,
            segments: ref_span(
                &m.segments,
                plan.segments.len() * std::mem::size_of::<abi::Segment>(),
            )?,
            keeps: ref_span(
                &m.keeps,
                plan.keeps.len() * std::mem::size_of::<abi::Keep>(),
            )?,
            kept_rows: ref_span(&m.kept_rows, plan.kept_rows.len() * 4)?,
        };
        gdn::Round::init(
            &self.budget.shape,
            refs.scalars.kinds,
            p,
            plan,
            b,
            self.kernels.pipelines.clone(),
        )
        .map_err(|_| Error::BadGdnKernel)
    }

    fn layer_span(&self, field: Field, layer: usize) -> Result<Span, Error> {
        if layer >= self.budget.layers {
            return Err(Error::BadGdnPoolIndex);
        }
        let buffer = &self.buffers[field as usize];
        let bytes = buffer.len() / self.budget.layers;
        Ok(Span {
            buffer: buffer.clone(),
            offset: layer * bytes,
            bytes,
        })
    }
}

fn map_plan(e: PlanError) -> Error {
    let _ = e;
    Error::BadGdnPlan
}

/// A checkpoint tensor's span (upstream gdn_pool_gpu.zig:326  tensorSpan).
fn tensor_span(t: &tensorfold_core::checkpoint_metal::Tensor) -> Span {
    Span { buffer: t.buffer.clone(), offset: t.offset, bytes: t.bytes }
}

/// Whether every keep stays in its slot (upstream gdn_pool_gpu.zig:331
/// inPlace).
fn in_place(plan: &Plan) -> bool {
    plan.keeps.iter().all(|keep| keep.state_slot == keep.next_slot)
}

/// A ref's bounds-checked span (upstream gdn_pool_gpu.zig:336  refSpan).
fn ref_span(r: &Ref, bytes: usize) -> Result<Span, Error> {
    let len = r.buffer.len();
    if r.offset > len || bytes > len - r.offset {
        return Err(Error::BadGdnBuffer);
    }
    Ok(Span { buffer: r.buffer.clone(), offset: r.offset, bytes })
}
