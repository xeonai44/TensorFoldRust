//! Ripple's CUDA glue (ricursive.cu): its served launches, pending in
//! registry.cuda_pending until nvcc's records land.
//!
//! Port of `zig/src/core/contract/ricursive_cuda_records.zig` (19 lines).

use crate::contract::limits::CudaLaunch;
use crate::contract::registry_shared_attention::{CudaRecord, NONE};

/// The glue's launches, 256 threads each; usage zero (no compiled record
/// yet), so gate 5 refuses them until filled.
pub const CUDA: &[CudaRecord] = &[
    CudaRecord {
        launch: CudaLaunch {
            name: "ricursive tf_rc_embed",
            symbol: "tf_rc_embed",
            image: "ricursive",
            threads: 256,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: NONE,
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "ricursive tf_rc_add_norm",
            symbol: "tf_rc_add_norm",
            image: "ricursive",
            threads: 256,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: NONE,
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "ricursive tf_rc_gate",
            symbol: "tf_rc_gate",
            image: "ricursive",
            threads: 256,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: NONE,
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "ricursive tf_rc_silu_clamp",
            symbol: "tf_rc_silu_clamp",
            image: "ricursive",
            threads: 256,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: NONE,
        ..CudaRecord::DEFAULT
    },
];

#[test]
fn ripples_cuda_glue_records_one_served_launch_a_symbol_on_the_ricursive_image() {
    for (i, r) in CUDA.iter().enumerate() {
        assert!(r.launch.symbol.starts_with("tf_rc_"));
        assert_eq!(r.launch.image, "ricursive");
        for o in &CUDA[i + 1..] {
            assert_ne!(r.launch.symbol, o.launch.symbol);
        }
    }
}
