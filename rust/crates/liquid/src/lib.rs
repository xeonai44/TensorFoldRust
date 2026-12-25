//! Liquid families host side: CUDA lane chunk planning and snapshot page runs.
//!
//! Port of `zig/src/families/liquid/` pure host planning (cuda_lanes.zig page
//! math and chunk/tap cuts, cuda_snap.zig page runs). Device buffers, the CUDA
//! backend (`Backend`), native registry glue and the snapshot copy driver need a
//! live device and are not part of this slice.

pub mod lanes;
pub mod snap;
