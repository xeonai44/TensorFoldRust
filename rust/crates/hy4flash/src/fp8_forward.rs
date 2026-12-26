//! Forward pass and DFly2 proposal dispatch for `hy4.cuda_model.Model`.
//!
//! Port of `zig/src/families/hy4_flash/fp8/forward.zig` (572 lines): the
//! module contains no host-testable logic. Every declaration is a CUDA call
//! sequence over `Model`, `AllKernels`, `Seq`, `cuda_layer`, `cuda_index`,
//! `cuda_engram`, `cuda_dfly`, `cuda_ihc` and `cuda_prof`; the graph
//! capture/replay, `forwardPartsInternal`, `draftDfly` and `initSwaSpans`
//! launch paths are the documented device gap.
