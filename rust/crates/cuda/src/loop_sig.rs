//! Looped Qwen3.8 adapter-glue CUDA launch argument kinds in source order.
//!
//! Port of `zig/src/cuda/loop_sig.zig` (34 lines).

/// A launch argument's kind.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Ptr,
    I32,
    F32,
}

/// One kernel's symbol and its arguments' kinds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Sig {
    pub symbol: &'static str,
    pub params: &'static [Kind],
}

pub const DOWN: Sig = Sig {
    symbol: "qwen35_loop_down",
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

pub const ENTRY: Sig = Sig {
    symbol: "qwen35_loop_entry",
    params: &[
        Kind::Ptr,
        Kind::Ptr,
        Kind::Ptr,
        Kind::Ptr,
        Kind::Ptr,
        Kind::Ptr,
        Kind::Ptr,
        Kind::Ptr,
        Kind::I32,
        Kind::I32,
        Kind::F32,
        Kind::F32,
        Kind::Ptr,
    ],
};

pub const MIX: Sig = Sig {
    symbol: "qwen35_loop_mix",
    params: &[
        Kind::Ptr,
        Kind::Ptr,
        Kind::Ptr,
        Kind::Ptr,
        Kind::Ptr,
        Kind::I32,
        Kind::I32,
        Kind::Ptr,
    ],
};

pub const LORA_DOWN: Sig = Sig {
    symbol: "qwen35_loop_lora_down",
    params: &[
        Kind::Ptr,
        Kind::Ptr,
        Kind::Ptr,
        Kind::I32,
        Kind::I32,
        Kind::Ptr,
    ],
};

pub const LORA_UP: Sig = Sig {
    symbol: "qwen35_loop_lora_up",
    params: &[
        Kind::Ptr,
        Kind::Ptr,
        Kind::Ptr,
        Kind::I32,
        Kind::I32,
        Kind::I32,
        Kind::I32,
        Kind::Ptr,
    ],
};

pub const SUM: Sig = Sig {
    symbol: "qwen35_loop_sum",
    params: &[Kind::Ptr, Kind::Ptr, Kind::Ptr, Kind::I32, Kind::Ptr],
};

pub const ALL: [Sig; 6] = [DOWN, ENTRY, MIX, LORA_DOWN, LORA_UP, SUM];

/// A launch argument's kind.
pub trait Arg {
    const KIND: Kind;
}

impl Arg for u64 {
    const KIND: Kind = Kind::Ptr;
}

impl Arg for i32 {
    const KIND: Kind = Kind::I32;
}

impl Arg for f32 {
    const KIND: Kind = Kind::F32;
}

/// A launch tuple's kinds.
pub trait Args {
    const KINDS: &'static [Kind];
}

impl Args for () {
    const KINDS: &'static [Kind] = &[];
}

macro_rules! args {
    ($($t:ident),+) => {
        impl<$($t: Arg),+> Args for ($($t,)+) {
            const KINDS: &'static [Kind] = &[$($t::KIND),+];
        }
    };
}

args!(A);
args!(A, B);
args!(A, B, C);
args!(A, B, C, D);
args!(A, B, C, D, E);
args!(A, B, C, D, E, F);
args!(A, B, C, D, E, F, G);
args!(A, B, C, D, E, F, G, H);
args!(A, B, C, D, E, F, G, H, I);
args!(A, B, C, D, E, F, G, H, I, J);
args!(A, B, C, D, E, F, G, H, I, J, K);
args!(A, B, C, D, E, F, G, H, I, J, K, L);
args!(A, B, C, D, E, F, G, H, I, J, K, L, M);

const fn same_kind(a: Kind, b: Kind) -> bool {
    matches!(
        (a, b),
        (Kind::Ptr, Kind::Ptr) | (Kind::I32, Kind::I32) | (Kind::F32, Kind::F32)
    )
}

/// Check a launch tuple's pointer and integer argument kinds at compile time
/// (call it in a const context, as upstream does at comptime).
///
/// Upstream: `loop_sig.zig:13  pub fn check`.
///
/// # Panics
/// In a const context, a compile error: the argument count or kind differs.
pub const fn check<A: Args>(sig: &Sig) {
    let want = sig.params;
    let got = A::KINDS;
    assert!(want.len() == got.len(), "wrong loop argument count");
    let mut i = 0;
    while i < want.len() {
        assert!(same_kind(want[i], got[i]), "wrong loop argument kind");
        i += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // The matching tuples prove the check passes; a mismatched one would fail
    // the build, so it is not written (upstream's comptime test).
    const _: () = check::<(u64, u64, u64, u64, u64, u64, i32, i32, f32, u64)>(&DOWN);
    const _: () = check::<(
        u64,
        u64,
        u64,
        u64,
        u64,
        u64,
        u64,
        u64,
        i32,
        i32,
        f32,
        f32,
        u64,
    )>(&ENTRY);
    const _: () = check::<(u64, u64, u64, u64, u64, i32, i32, u64)>(&MIX);
    const _: () = check::<(u64, u64, u64, i32, i32, u64)>(&LORA_DOWN);
    const _: () = check::<(u64, u64, u64, i32, i32, i32, i32, u64)>(&LORA_UP);
    const _: () = check::<(u64, u64, u64, i32, u64)>(&SUM);

    /// Upstream's table has six entries, each naming its kinds.
    #[test]
    fn the_table_holds_every_signature() {
        assert_eq!(ALL.len(), 6);
        for sig in ALL {
            assert!(sig.symbol.starts_with("qwen35_loop_"));
            assert!(!sig.params.is_empty());
        }
        assert_eq!(<() as Args>::KINDS, &[]);
        assert_eq!(<(u64, i32) as Args>::KINDS, &[Kind::Ptr, Kind::I32]);
    }
}
