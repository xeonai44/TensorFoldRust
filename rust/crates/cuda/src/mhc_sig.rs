//! SenseNova two-stream mHC CUDA launch argument kinds in source order.
//!
//! Port of `zig/src/cuda/mhc_sig.zig` (26 lines). The argument-kind
//! machinery is the workspace's one copy, shared with [`crate::loop_sig`].

use crate::loop_sig::{Args, Kind, Sig};

pub const ENTER: Sig = Sig {
    symbol: "qwen35_mhc_enter",
    params: &[Kind::Ptr, Kind::Ptr, Kind::Ptr, Kind::I32, Kind::Ptr],
};

pub const ROUTE: Sig = Sig {
    symbol: "qwen35_mhc_route",
    params: &[
        Kind::Ptr,
        Kind::Ptr,
        Kind::Ptr,
        Kind::Ptr,
        Kind::Ptr,
        Kind::Ptr,
        Kind::I32,
        Kind::I32,
        Kind::F32,
        Kind::Ptr,
    ],
};

pub const MERGE: Sig = Sig {
    symbol: "qwen35_mhc_merge",
    params: &[
        Kind::Ptr,
        Kind::Ptr,
        Kind::Ptr,
        Kind::Ptr,
        Kind::I32,
        Kind::Ptr,
    ],
};

pub const LEAVE: Sig = Sig {
    symbol: "qwen35_mhc_leave",
    params: &[Kind::Ptr, Kind::Ptr, Kind::I32, Kind::Ptr],
};

pub const ALL: [Sig; 4] = [ENTER, ROUTE, MERGE, LEAVE];

/// Check a launch tuple's pointer and integer argument kinds at compile time
/// (call it in a const context, as upstream does at comptime).
///
/// Upstream: `mhc_sig.zig:11  pub fn check`.
///
/// # Panics
/// In a const context, a compile error: the argument count or kind differs.
pub const fn check<A: Args>(sig: &Sig) {
    let want = sig.params;
    let got = A::KINDS;
    assert!(want.len() == got.len(), "wrong mHC argument count");
    let mut i = 0;
    while i < want.len() {
        assert!(
            matches!(
                (want[i], got[i]),
                (Kind::Ptr, Kind::Ptr) | (Kind::I32, Kind::I32) | (Kind::F32, Kind::F32)
            ),
            "wrong mHC argument kind"
        );
        i += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // The matching tuples prove the check passes; a mismatched one would fail
    // the build, so it is not written (upstream's comptime test checks enter,
    // route and leave, not merge).
    const _: () = check::<(u64, u64, u64, i32, u64)>(&ENTER);
    const _: () = check::<(u64, u64, u64, u64, u64, u64, i32, i32, f32, u64)>(&ROUTE);
    const _: () = check::<(u64, u64, i32, u64)>(&LEAVE);

    /// Upstream's table has four entries, each naming its kinds.
    #[test]
    fn the_table_holds_every_signature() {
        assert_eq!(ALL.len(), 4);
        for sig in ALL {
            assert!(sig.symbol.starts_with("qwen35_mhc_"));
            assert!(!sig.params.is_empty());
        }
    }
}
