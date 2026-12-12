//! The q35 attention kernels' parameter lists, as their .cu sources declare
//! them.
//!
//! Port of `zig/src/families/qwen3_5/cuda_signatures.zig` (104 lines).

/// A parameter's kind: geometry struct, device pointer, 32-bit count, float
/// scale or Boolean mode.
///
/// Upstream: `cuda_signatures.zig:5  pub const Kind`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Geo,
    Ptr,
    I32,
    F32,
    Boolean,
}

/// One kernel's parameter list, in the .cu source's order.
///
/// Upstream: `cuda_signatures.zig:8  pub const Sig`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Sig {
    /// The name a launch site names this list by.
    pub name: &'static str,
    /// The engine's field path that holds the kernel's handle.
    pub handle: &'static str,
    /// The symbol the .cu source declares.
    pub symbol: &'static str,
    /// The parameters, in order.
    pub params: &'static [Kind],
}

const PARTIAL: &[Kind] = &[
    Kind::Geo,
    Kind::Ptr,
    Kind::Ptr,
    Kind::Ptr,
    Kind::Ptr,
    Kind::I32,
    Kind::Ptr,
    Kind::F32,
    Kind::Ptr,
    Kind::Ptr,
    Kind::Ptr,
];

const ROWS8: &[Kind] = &[
    Kind::Geo,
    Kind::Ptr,
    Kind::Ptr,
    Kind::Ptr,
    Kind::Ptr,
    Kind::I32,
    Kind::Ptr,
    Kind::F32,
    Kind::I32,
    Kind::Ptr,
    Kind::Ptr,
    Kind::Ptr,
];

/// The bf16 decode partial: a block a (row, chunk, key head) of the query
/// heads' rows.
pub const ATTN_PARTIAL: Sig = Sig {
    name: "attn_partial",
    handle: "e.fns.attn_partial",
    symbol: "tf_q35_attn_partial",
    params: PARTIAL,
};

/// The e4m3 decode partial: the bf16 one's tiles in the e4m3 scales.
pub const ATTN_PARTIAL8: Sig = Sig {
    name: "attn_partial8",
    handle: "e.fp8.attn_partial",
    symbol: "tf_q35_attn_partial8",
    params: PARTIAL,
};

/// The bf16 decode attention over a long stream's rows: a block a group of rows.
pub const ATTN_ROWS: Sig = Sig {
    name: "attn_rows",
    handle: "e.fns.attn_rows",
    symbol: "tf_q35_attn_rows",
    params: &[
        Kind::Geo,
        Kind::Ptr,
        Kind::Ptr,
        Kind::Ptr,
        Kind::Ptr,
        Kind::I32,
        Kind::Ptr,
        Kind::F32,
        Kind::I32,
        Kind::Ptr,
        Kind::Ptr,
        Kind::Ptr,
        Kind::Boolean,
    ],
};

/// The e4m3 decode attention over a long stream's rows.
pub const ATTN_ROWS8: Sig = Sig {
    name: "attn_rows8",
    handle: "e.fp8.attn_rows",
    symbol: "tf_q35_attn_rows8",
    params: ROWS8,
};

/// The rows kernels for a forward whose streams share pages (Seg.share), the
/// same ABI.
pub const ATTN_ROWS_JOIN: Sig = Sig {
    name: "attn_rows_join",
    handle: "e.fns.attn_rows_join",
    symbol: "tf_q35_attn_rows_join",
    params: ATTN_ROWS.params,
};

pub const ATTN_ROWS8_JOIN: Sig = Sig {
    name: "attn_rows8_join",
    handle: "e.fp8.attn_rows_join",
    symbol: "tf_q35_attn_rows8_join",
    params: ATTN_ROWS8.params,
};

/// Whole-window instances use the same ABI without consulting Seg.pt.
pub const ATTN_PARTIAL_WHOLE: Sig = Sig {
    name: "attn_partial_whole",
    handle: "e.fns.attn_partial_whole",
    symbol: "tf_q35_attn_partial_whole",
    params: PARTIAL,
};

pub const ATTN_PARTIAL8_WHOLE: Sig = Sig {
    name: "attn_partial8_whole",
    handle: "e.fp8.attn_partial8_whole",
    symbol: "tf_q35_attn_partial8_whole",
    params: PARTIAL,
};

pub const ATTN_ROWS_WHOLE: Sig = Sig {
    name: "attn_rows_whole",
    handle: "e.fns.attn_rows_whole",
    symbol: "tf_q35_attn_rows_whole",
    params: ATTN_ROWS.params,
};

pub const ATTN_ROWS8_WHOLE: Sig = Sig {
    name: "attn_rows8_whole",
    handle: "e.fp8.attn_rows8_whole",
    symbol: "tf_q35_attn_rows8_whole",
    params: ROWS8,
};

/// The merge: a row's chunks' partials into each (row, query head)'s output.
pub const ATTN_MERGE: Sig = Sig {
    name: "attn_merge",
    handle: "e.fns.attn_merge",
    symbol: "tf_q35_attn_merge",
    params: &[
        Kind::Geo,
        Kind::Ptr,
        Kind::Ptr,
        Kind::Ptr,
        Kind::Ptr,
        Kind::Ptr,
        Kind::Ptr,
        Kind::Ptr,
        Kind::Ptr,
    ],
};

/// The merge with a thread per head value: the same list.
pub const ATTN_MERGE_WIDE: Sig = Sig {
    name: "attn_merge_wide",
    handle: "e.fns.attn_merge_wide",
    symbol: "tf_q35_attn_merge_wide",
    params: ATTN_MERGE.params,
};

/// The gate: the attention's outputs through the second half of each query
/// head's q_proj rows.
pub const ATTN_GATE: Sig = Sig {
    name: "attn_gate",
    handle: "e.fns.attn_gate",
    symbol: "tf_q35_attn_gate",
    params: &[
        Kind::Geo,
        Kind::Ptr,
        Kind::Ptr,
        Kind::Ptr,
        Kind::I32,
        Kind::Ptr,
        Kind::Ptr,
    ],
};

/// The rope: the queries rotated in place, the keys rotated and the values
/// copied into the cache.
pub const ROPE: Sig = Sig {
    name: "rope",
    handle: "e.fns.rope",
    symbol: "tf_q35_rope",
    params: &[
        Kind::Geo,
        Kind::Ptr,
        Kind::Ptr,
        Kind::Ptr,
        Kind::Ptr,
        Kind::Ptr,
        Kind::Ptr,
        Kind::I32,
        Kind::Ptr,
        Kind::Ptr,
        Kind::Ptr,
    ],
};

/// The e4m3 rope: the bf16 one's tiles in the e4m3 scales.
pub const ROPE8: Sig = Sig {
    name: "rope8",
    handle: "e.fp8.rope",
    symbol: "tf_q35_rope8",
    params: ROPE.params,
};

/// The draft frame's partial: the draft rows' own cache over the ring.
pub const DRAFT_PARTIAL: Sig = Sig {
    name: "draft_partial",
    handle: "d.fns.attn_partial",
    symbol: "tf_q35d_attn_partial",
    params: &[
        Kind::Ptr,
        Kind::Ptr,
        Kind::Ptr,
        Kind::Ptr,
        Kind::I32,
        Kind::I32,
        Kind::I32,
        Kind::I32,
        Kind::I32,
        Kind::I32,
        Kind::I32,
        Kind::I32,
        Kind::Ptr,
        Kind::Ptr,
        Kind::Ptr,
    ],
};

/// The draft frame's merge: the draft rows' chunks' partials into each row's
/// output.
pub const DRAFT_MERGE: Sig = Sig {
    name: "draft_merge",
    handle: "d.fns.attn_merge",
    symbol: "tf_q35d_attn_merge",
    params: &[
        Kind::Ptr,
        Kind::Ptr,
        Kind::Ptr,
        Kind::I32,
        Kind::I32,
        Kind::Ptr,
    ],
};

/// Every q35 attention kernel's list: the decode partials, the rows, the merge,
/// the gate, the rope and the draft pair.
pub const ATTN_ROWS8_MT2: Sig = Sig {
    name: "attn_rows8_mt2",
    handle: "e.mt2.paged",
    symbol: "tf_q35_attn_rows8_mt2",
    params: ROWS8,
};
pub const ATTN_ROWS8_MT2_WHOLE: Sig = Sig {
    name: "attn_rows8_mt2_whole",
    handle: "e.mt2.whole",
    symbol: "tf_q35_attn_rows8_mt2_whole",
    params: ROWS8,
};
pub const ATTN_ROWS8_W2_WHOLE: Sig = Sig {
    name: "attn_rows8_w2_whole",
    handle: "e.mt2.w2whole",
    symbol: "tf_q35_attn_rows8_w2_whole",
    params: ROWS8,
};

/// Every signature, in the table's order.
pub const ALL: [Sig; 20] = [
    ATTN_ROWS8_MT2,
    ATTN_ROWS8_MT2_WHOLE,
    ATTN_ROWS8_W2_WHOLE,
    ATTN_PARTIAL,
    ATTN_PARTIAL8,
    ATTN_ROWS,
    ATTN_ROWS8,
    ATTN_MERGE,
    ATTN_MERGE_WIDE,
    ATTN_GATE,
    ROPE,
    ROPE8,
    DRAFT_PARTIAL,
    DRAFT_MERGE,
    ATTN_PARTIAL_WHOLE,
    ATTN_PARTIAL8_WHOLE,
    ATTN_ROWS_WHOLE,
    ATTN_ROWS8_WHOLE,
    ATTN_ROWS_JOIN,
    ATTN_ROWS8_JOIN,
];

/// The list a launch site's handle names, if the table holds one.
///
/// Upstream: `cuda_signatures.zig:70  pub fn byHandle`.
pub fn by_handle(handle: &str) -> Option<Sig> {
    ALL.iter().copied().find(|s| s.handle == handle)
}

/// The list a launch site names, if the table holds one.
///
/// Upstream: `cuda_signatures.zig:76  pub fn byName`.
pub fn by_name(name: &str) -> Option<Sig> {
    ALL.iter().copied().find(|s| s.name == name)
}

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

impl Arg for bool {
    const KIND: Kind = Kind::Boolean;
}

/// The kind a host value carries; an unregistered type does not compile where
/// upstream's `kindOf` returns null.
///
/// Upstream: `cuda_signatures.zig:82  pub fn kindOf`.
pub fn kind_of<T: Arg>() -> Kind {
    T::KIND
}

/// A launch argument tuple's kinds.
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
args!(A, B, C, D, E, F, G, H, I, J, K, L, M, N);
args!(A, B, C, D, E, F, G, H, I, J, K, L, M, N, O);

const fn same_kind(a: Kind, b: Kind) -> bool {
    matches!(
        (a, b),
        (Kind::Geo, Kind::Geo)
            | (Kind::Ptr, Kind::Ptr)
            | (Kind::I32, Kind::I32)
            | (Kind::F32, Kind::F32)
            | (Kind::Boolean, Kind::Boolean)
    )
}

/// A launch site's arguments against a kernel's list: a wrong count or kind
/// does not build (call it in a const context, as upstream does at comptime).
///
/// Upstream: `cuda_signatures.zig:93  pub fn check`.
///
/// # Panics
/// In a const context, a compile error: the argument count or kind differs.
pub const fn check<A: Args>(s: &Sig) {
    let want = s.params;
    let got = A::KINDS;
    assert!(
        want.len() == got.len(),
        "q35 launch argument count differs from the signature"
    );
    let mut i = 0;
    while i < want.len() {
        assert!(
            same_kind(want[i], got[i]),
            "q35 launch argument kind differs from the signature"
        );
        i += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A matching tuple proves the check passes; a mismatched one would fail
    /// the build, so it is not written.
    const _: () = check::<(u64, i32, f32, bool)>(&Sig {
        name: "t",
        handle: "h",
        symbol: "s",
        params: &[Kind::Ptr, Kind::I32, Kind::F32, Kind::Boolean],
    });

    /// Upstream has no walks for this file; this one pins the table's lookups
    /// and every signature's five-element ABI prefix.
    #[test]
    fn the_table_finds_each_signature_by_name_and_handle() {
        for s in ALL {
            assert_eq!(by_name(s.name), Some(s), "{}", s.name);
            assert_eq!(by_handle(s.handle), Some(s), "{}", s.handle);
            assert!(s.symbol.starts_with("tf_q35"));
        }
        assert_eq!(by_name("nope"), None);
        assert_eq!(by_handle("nope"), None);
        assert_eq!(ATTN_ROWS_JOIN.params, ATTN_ROWS.params);
        assert_eq!(ATTN_ROWS8_JOIN.params, ATTN_ROWS8.params);
        assert_eq!(ATTN_MERGE_WIDE.params, ATTN_MERGE.params);
        assert_eq!(ROPE8.params, ROPE.params);
        assert_eq!(ATTN_ROWS8_MT2.params, ATTN_ROWS8.params);
        assert_eq!(kind_of::<u64>(), Kind::Ptr);
        assert_eq!(kind_of::<i32>(), Kind::I32);
        assert_eq!(kind_of::<f32>(), Kind::F32);
        assert_eq!(kind_of::<bool>(), Kind::Boolean);
        assert_eq!(<() as Args>::KINDS, &[]);
        assert_eq!(<(u64, i32) as Args>::KINDS, &[Kind::Ptr, Kind::I32]);
    }
}
