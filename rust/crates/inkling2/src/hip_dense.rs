//! Inkling 2's dense bf16 projections on HIP (`zig/kernels/hip/inkling2/dense.hip`):
//! shapes, checks and launches.
//!
//! Port of `zig/src/families/inkling2/hip_dense.zig` (134 lines). Device calls
//! go through [`hip_device::Device`]; the tests use the shared recording mock.
//!
//! Upstream's kernel-group ordering test (`hip.kernels.Group`) is not ported:
//! the HIP driver/kernel-group enum lives outside this crate slice.

use crate::config::{self, Heads};
use crate::hip_device::{self, Arg, Device, Ptr};

/// HIP-DOT-Q4's chains an output and the contiguous inputs each chain takes a
/// step: input e goes to (e / 32) % 4.
pub const CHAINS: u32 = 4;
pub const GROUP: u32 = 32;
/// A depth the kernel takes: a whole number of rounds, so every chain sums the
/// same count of groups.
pub const DEPTH_STEP: u32 = CHAINS * GROUP;
/// Most rows a call takes: the CUDA engine's 2,048-row prompt chunk.
pub const MAX_ROWS: u32 = 2048;
/// Most segments a call takes: q, k, v, rel, gate, sink and a global layer's k
/// and v taps.
pub const MAX_SEGMENTS: usize = 8;
/// Rows a weight read serves: each lane keeps one sum a row.
pub const GROUP_ROWS: u32 = 16;
/// Threads a block, and the output columns it takes: one a quad of lanes, each
/// lane one chain.
pub const THREADS: u32 = 256;
pub const BLOCK_COLUMNS: u32 = THREADS / CHAINS;

/// The dense projections' refusals (upstream's error set plus the HIP load
/// refusal).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    UnsupportedDenseDepth,
    Inkling2DenseShape,
    Inkling2DenseAlign,
    BuiltWithoutKernels,
    HipFailed,
    Invalid,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::UnsupportedDenseDepth => "UnsupportedDenseDepth",
            Error::Inkling2DenseShape => "Inkling2DenseShape",
            Error::Inkling2DenseAlign => "Inkling2DenseAlign",
            Error::BuiltWithoutKernels => "BuiltWithoutKernels",
            Error::HipFailed => "HipFailed",
            Error::Invalid => "Invalid",
        })
    }
}

impl std::error::Error for Error {}

impl From<hip_device::Error> for Error {
    fn from(e: hip_device::Error) -> Error {
        match e {
            hip_device::Error::HipFailed => Error::HipFailed,
            hip_device::Error::Invalid => Error::Invalid,
        }
    }
}

/// A checkpoint's dense projections as the launches serve them: the widths and
/// depths from its text config.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Geometry {
    pub hidden: u32,
    pub local: Heads,
    pub global: Heads,
    pub d_rel: u32,
    pub experts: u32,
}

/// One layer's attention projections' widths (outputs a row); the taps are a
/// global layer's alone.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Attention {
    pub q: u32,
    pub kv: u32,
    pub rel: u32,
    pub sink: u32,
    pub taps: u32,
}

impl Geometry {
    /// Upstream: `hip_dense.zig:32  pub fn attention`.
    pub fn attention(&self, global: bool) -> Attention {
        let h = if global { self.global } else { self.local };
        Attention {
            q: h.q * h.dim,
            kv: h.kv * h.dim,
            rel: h.q * self.d_rel,
            sink: h.q,
            taps: if global { h.kv * config::CONV_TAPS } else { 0 },
        }
    }

    /// wo's depth on a layer: its query heads times head_dim.
    ///
    /// Upstream: `hip_dense.zig:38  pub fn woDepth`.
    pub fn wo_depth(&self, global: bool) -> u32 {
        let h = if global { self.global } else { self.local };
        h.q * h.dim
    }
}

/// A checkpoint's dense geometry from its parsed text config, refusing by name,
/// `why` set, a depth the kernel lacks.
///
/// Upstream: `hip_dense.zig:45  pub fn geometry`.
pub fn geometry(t: &config::Text, why: &mut config::Why) -> Result<Geometry, Error> {
    if t.hidden % DEPTH_STEP != 0 {
        why.set(format!(
            "hidden_size {} is not a multiple of {}: HIP-DOT-Q4's four chains take whole 32-input chunks",
            t.hidden, DEPTH_STEP
        ));
        return Err(Error::UnsupportedDenseDepth);
    }
    for (h, prefix) in [(t.local, "swa_"), (t.global, "")] {
        if (h.q * h.dim) % DEPTH_STEP != 0 {
            why.set(format!(
                "{prefix}num_attention_heads {} x head_dim {} = {}, wo's depth, is not a multiple of {}: HIP-DOT-Q4's four chains take whole 32-input chunks",
                h.q, h.dim, h.q * h.dim, DEPTH_STEP
            ));
            return Err(Error::UnsupportedDenseDepth);
        }
    }
    Ok(Geometry {
        hidden: t.hidden,
        local: t.local,
        global: t.global,
        d_rel: t.d_rel,
        experts: t.experts,
    })
}

/// A launch: the served kernel, or a contract control (another order, products
/// rounded, x a row late, outputs swapped).
///
/// Upstream: `hip_dense.zig:59  pub const Plant`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Plant {
    Served,
    W32,
    Serial,
    Quarters,
    SeqJoin,
    Unfused,
    RowLate,
    Neighbour,
}

impl Plant {
    pub const ALL: [Plant; 8] = [
        Plant::Served,
        Plant::W32,
        Plant::Serial,
        Plant::Quarters,
        Plant::SeqJoin,
        Plant::Unfused,
        Plant::RowLate,
        Plant::Neighbour,
    ];

    pub fn index(self) -> usize {
        match self {
            Plant::Served => 0,
            Plant::W32 => 1,
            Plant::Serial => 2,
            Plant::Quarters => 3,
            Plant::SeqJoin => 4,
            Plant::Unfused => 5,
            Plant::RowLate => 6,
            Plant::Neighbour => 7,
        }
    }
}

/// Upstream: `hip_dense.zig:61  const names`.
pub const NAMES: [&str; 8] = [
    "tf_ink2_dense",
    "tf_ink2_dense_ctl_w32",
    "tf_ink2_dense_ctl_serial",
    "tf_ink2_dense_ctl_quarters",
    "tf_ink2_dense_ctl_seq_join",
    "tf_ink2_dense_ctl_unfused",
    "tf_ink2_dense_ctl_row_late",
    "tf_ink2_dense_ctl_neighbour",
];

/// The `inkling2_dense` image's launches: the served kernel, then the controls.
pub struct Kernels<D: Device> {
    pub mod_: D::Module,
    pub fns: [D::Function; 8],
}

impl<D: Device> Kernels<D> {
    /// Upstream: `hip_dense.zig:71  pub fn load`.
    pub fn load(ctx: &D::Context, image: &[u8]) -> Result<Kernels<D>, Error> {
        if image.is_empty() {
            return Err(Error::BuiltWithoutKernels);
        }
        let mod_ = D::load(ctx, image)?;
        let mut fns: [Option<D::Function>; 8] = [None; 8];
        for (i, name) in NAMES.iter().enumerate() {
            match D::function(&mod_, name) {
                Ok(f) => fns[i] = Some(f),
                Err(e) => {
                    D::unload(&mod_);
                    return Err(e.into());
                }
            }
        }
        Ok(Kernels {
            mod_,
            fns: fns.map(|f| f.expect("all functions loaded")),
        })
    }

    /// Upstream: `hip_dense.zig:80  pub fn unload`.
    pub fn unload(self) {
        D::unload(&self.mod_);
    }
}

/// How a segment's outputs are stored: rounded once to bf16, or the f32 sum.
///
/// Upstream: `hip_dense.zig:87  pub const Out`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Out {
    Bf16,
    F32,
}

impl Out {
    pub fn backing(self) -> u32 {
        match self {
            Out::Bf16 => 0,
            Out::F32 => 1,
        }
    }
}

/// One segment of a call (`dense.hip`'s Seg): x bf16 [rows][k], w bf16 [n][k],
/// out [rows][n] as `out`.
///
/// Upstream: `hip_dense.zig:90  pub const Segment`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Segment {
    pub x: Ptr,
    pub w: Ptr,
    pub out: Ptr,
    pub n: u32,
    pub out_f32: u32,
}

impl Segment {
    /// Upstream: `hip_dense.zig:97  pub fn of`.
    pub fn of(x: Ptr, w: Ptr, out: Ptr, n: u32, as_: Out) -> Segment {
        Segment {
            x,
            w,
            out,
            n,
            out_f32: as_.backing(),
        }
    }
}

const SEGMENT_BYTES: usize = 32;

fn put_segment(out: &mut Vec<u8>, s: &Segment) {
    hip_device::put_u64(out, s.x);
    hip_device::put_u64(out, s.w);
    hip_device::put_u64(out, s.out);
    hip_device::put_u32(out, s.n);
    hip_device::put_u32(out, s.out_f32);
}

/// Decodes one `Segment` from its 32 little-endian field bytes.
pub fn segment_from_bytes(b: &[u8]) -> Segment {
    Segment {
        x: hip_device::get_u64(b, 0),
        w: hip_device::get_u64(b, 8),
        out: hip_device::get_u64(b, 16),
        n: hip_device::get_u32(b, 24),
        out_f32: hip_device::get_u32(b, 28),
    }
}

fn encode_segments(all: &[Segment; MAX_SEGMENTS]) -> Vec<u8> {
    let mut out = Vec::with_capacity(MAX_SEGMENTS * SEGMENT_BYTES);
    for s in all {
        put_segment(&mut out, s);
    }
    out
}

/// Decodes the recorded segment array argument.
pub fn segments_from_bytes(b: &[u8]) -> [Segment; MAX_SEGMENTS] {
    let mut out = [Segment::default(); MAX_SEGMENTS];
    for (i, s) in out.iter_mut().enumerate() {
        *s = segment_from_bytes(&b[i * SEGMENT_BYTES..][..SEGMENT_BYTES]);
    }
    out
}

/// One launch's segments, all of depth k over the same rows.
pub struct Call<'a> {
    pub segments: &'a [Segment],
    pub rows: u32,
    pub k: u32,
}

/// Each segment's rows times its weight rows under HIP-DOT-Q4, in one launch.
///
/// Upstream: `hip_dense.zig:106  pub fn dense`.
pub fn dense<D: Device>(k: &Kernels<D>, s: D::Stream, c: Call<'_>) -> Result<(), Error> {
    dense_as(k, s, Plant::Served, c)
}

/// `dense` through a contract control's kernel (or the served one).
///
/// Upstream: `hip_dense.zig:111  pub fn denseAs`.
pub fn dense_as<D: Device>(
    k: &Kernels<D>,
    s: D::Stream,
    which: Plant,
    c: Call<'_>,
) -> Result<(), Error> {
    if c.k == 0 || c.k % DEPTH_STEP != 0 || c.k > i32::MAX as u32 {
        return Err(Error::UnsupportedDenseDepth);
    }
    if c.rows == 0 || c.rows > MAX_ROWS || c.segments.is_empty() || c.segments.len() > MAX_SEGMENTS
    {
        return Err(Error::Inkling2DenseShape);
    }
    let mut all = [Segment::default(); MAX_SEGMENTS];
    let mut columns: u64 = 0;
    for (i, x) in c.segments.iter().enumerate() {
        if x.n == 0 {
            return Err(Error::Inkling2DenseShape);
        }
        for p in [x.x, x.w, x.out] {
            if p % 16 != 0 {
                return Err(Error::Inkling2DenseAlign);
            }
        }
        columns += u64::from(x.n);
        all[i] = *x;
    }
    if columns > i64::from(i32::MAX) as u64 {
        return Err(Error::Inkling2DenseShape);
    }
    let args = [
        Arg::Bytes(encode_segments(&all)),
        Arg::I32(c.segments.len() as i32),
        Arg::I32(c.rows as i32),
        Arg::I32(c.k as i32),
    ];
    let grid = [
        columns.div_ceil(u64::from(BLOCK_COLUMNS)) as u32,
        c.rows.div_ceil(GROUP_ROWS),
        1,
    ];
    D::launch(&k.fns[which.index()], s, grid, [THREADS, 1, 1], &args).map_err(Error::from)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hip_device::Stream;
    use crate::hip_device::test_support::{self, Mock};

    const MINI: &[u8] = include_bytes!("../tests/fixtures/mini_config.json");
    const TINY_MINI: &[u8] = include_bytes!("../tests/fixtures/tiny_mini_config.json");
    type K = Kernels<Mock>;
    const STREAM: Stream = 32;

    fn parsed(json: &[u8]) -> config::Text {
        let mut why = config::Why::default();
        config::parse(json, &mut why).expect("fixture parses").text
    }

    fn mocked() -> K {
        test_support::reset();
        let mut fns = [0u64; 8];
        for (i, f) in fns.iter_mut().enumerate() {
            *f = 10 + i as u64;
        }
        K { mod_: 0, fns }
    }

    fn ints(launch: &test_support::Launch) -> [i32; 3] {
        [
            launch.args[1].i32(),
            launch.args[2].i32(),
            launch.args[3].i32(),
        ]
    }

    #[test]
    fn inkling2_dense_hip_minis_config_gives_q_3072_k_and_v_1024_rel_384_sink_24_and_taps_32_over_hidden_2304()
     {
        // Upstream hip_dense_test.zig:45
        let text = parsed(MINI);
        let mut why = config::Why::default();
        let g = geometry(&text, &mut why).unwrap();
        assert_eq!(g.hidden, 2304);
        assert_eq!(
            g.attention(false),
            Attention {
                q: 3072,
                kv: 1024,
                rel: 384,
                sink: 24,
                taps: 0
            }
        );
        assert_eq!(
            g.attention(true),
            Attention {
                q: 3072,
                kv: 1024,
                rel: 384,
                sink: 24,
                taps: 32
            }
        );
        assert_eq!(g.wo_depth(false), 3072);
        assert_eq!(g.wo_depth(true), 3072);
        assert_eq!(g.experts, 128);
    }

    #[test]
    fn inkling2_dense_hip_tiny_inkling2_minis_config_gives_q_512_k_and_v_256_rel_64_sink_4_and_taps_8_over_hidden_256()
     {
        // Upstream hip_dense_test.zig:58
        let text = parsed(TINY_MINI);
        let mut why = config::Why::default();
        let g = geometry(&text, &mut why).unwrap();
        assert_eq!(g.hidden, 256);
        assert_eq!(
            g.attention(false),
            Attention {
                q: 512,
                kv: 256,
                rel: 64,
                sink: 4,
                taps: 0
            }
        );
        assert_eq!(
            g.attention(true),
            Attention {
                q: 512,
                kv: 256,
                rel: 64,
                sink: 4,
                taps: 8
            }
        );
        assert_eq!(g.wo_depth(true), 512);
        assert_eq!(g.experts, 16);
    }

    #[test]
    fn inkling2_dense_hip_a_hidden_size_that_is_not_a_multiple_of_128_is_refused_by_name_naming_it()
    {
        // Upstream hip_dense_test.zig:69
        let mut text = parsed(MINI);
        for hidden in [2300u32, 2240, 100, 4100] {
            text.hidden = hidden;
            let mut why = config::Why::default();
            assert_eq!(geometry(&text, &mut why), Err(Error::UnsupportedDenseDepth));
            assert!(why.text().contains(&format!("hidden_size {hidden} ")));
            assert!(why.text().contains("multiple of 128"));
        }
        for hidden in [2176u32, 128, 2560] {
            text.hidden = hidden;
            let mut why = config::Why::default();
            assert_eq!(geometry(&text, &mut why).unwrap().hidden, hidden);
        }
    }

    #[test]
    fn inkling2_dense_hip_a_wo_depth_that_is_not_a_multiple_of_128_is_refused_by_name_naming_the_heads_field_and_the_depth()
     {
        // Upstream hip_dense_test.zig:86
        let cases = [
            (
                false,
                3u32,
                "swa_num_attention_heads 3 x head_dim 64",
                "= 192",
            ),
            (true, 5u32, "num_attention_heads 5 x head_dim 64", "= 320"),
        ];
        for (global, q, field, depth) in cases {
            let mut text = parsed(MINI);
            if global {
                text.global = Heads { q, kv: 1, dim: 64 };
            } else {
                text.local = Heads { q, kv: 1, dim: 64 };
            }
            let mut why = config::Why::default();
            assert_eq!(geometry(&text, &mut why), Err(Error::UnsupportedDenseDepth));
            assert!(why.text().contains(field), "{}", why.text());
            assert!(why.text().contains(depth), "{}", why.text());
            assert!(why.text().contains("wo's depth"), "{}", why.text());
        }
    }

    /// Mini's global-layer attention call: q, k, v, rel, gate, sink, then k's
    /// and v's taps, 8,664 columns.
    fn mini_attention() -> [Segment; 8] {
        let w = [3072u32, 1024, 1024, 384, 3072, 24, 32, 32];
        let mut s = [Segment::default(); 8];
        for (i, (x, n)) in s.iter_mut().zip(w).enumerate() {
            *x = Segment::of(
                0x10000 * (i as u64 + 1),
                0x20000000 + 0x1000000 * i as u64,
                0x40000000 + 0x100000 * i as u64,
                n,
                Out::Bf16,
            );
        }
        s
    }

    #[test]
    fn inkling2_dense_hip_a_call_launches_its_columns_over_blocks_and_its_rows_in_groups_of_16_every_segment_in_the_arguments()
     {
        // Upstream hip_dense_test.zig:111
        let kern = mocked();
        let segs = mini_attention();
        dense(
            &kern,
            STREAM,
            Call {
                segments: &segs,
                rows: 1,
                k: 2304,
            },
        )
        .unwrap();
        dense(
            &kern,
            STREAM,
            Call {
                segments: &segs,
                rows: 17,
                k: 2304,
            },
        )
        .unwrap();
        dense(
            &kern,
            STREAM,
            Call {
                segments: &segs,
                rows: MAX_ROWS,
                k: 2304,
            },
        )
        .unwrap();
        let wo = [Segment::of(0x1000, 0x2000, 0x3000, 2304, Out::Bf16)];
        dense(
            &kern,
            STREAM,
            Call {
                segments: &wo,
                rows: 16,
                k: 3072,
            },
        )
        .unwrap();
        let router = [Segment::of(0x1000, 0x2000, 0x3000, 128, Out::F32)];
        dense(
            &kern,
            STREAM,
            Call {
                segments: &router,
                rows: 4,
                k: 2304,
            },
        )
        .unwrap();
        let ls = test_support::launches();
        assert_eq!(ls.len(), 5);
        assert_eq!(ls[0].grid, [136, 1, 1]);
        assert_eq!(ls[1].grid, [136, 2, 1]);
        assert_eq!(ls[2].grid, [136, 128, 1]);
        assert_eq!(ls[3].grid, [36, 1, 1]);
        assert_eq!(ls[4].grid, [2, 1, 1]);
        for l in &ls {
            assert_eq!(l.block, [THREADS, 1, 1]);
        }
        assert_eq!(segments_from_bytes(ls[1].args[0].bytes()), segs);
        assert_eq!(ints(&ls[1]), [8, 17, 2304]);
        let decoded = segments_from_bytes(ls[3].args[0].bytes());
        assert_eq!(decoded[0], wo[0]);
        for x in &decoded[1..] {
            assert_eq!(*x, Segment::default());
        }
        assert_eq!(ints(&ls[4]), [1, 4, 2304]);
        assert_eq!(segments_from_bytes(ls[4].args[0].bytes())[0].out_f32, 1);
    }

    #[test]
    fn inkling2_dense_hip_each_control_launches_its_own_kernel_the_served_one_first() {
        // Upstream hip_dense_test.zig:139
        let kern = mocked();
        let segs = mini_attention();
        for p in Plant::ALL {
            dense_as(
                &kern,
                STREAM,
                p,
                Call {
                    segments: &segs,
                    rows: 4,
                    k: 2304,
                },
            )
            .unwrap();
        }
        let ls = test_support::launches();
        assert_eq!(ls.len(), Plant::ALL.len());
        for (i, l) in ls.iter().enumerate() {
            assert_eq!(l.function, 10 + i as u64);
        }
    }

    #[test]
    fn inkling2_dense_hip_a_call_with_no_rows_or_more_than_2048_no_or_more_than_8_segments_or_a_segment_of_no_columns_is_refused()
     {
        // Upstream hip_dense_test.zig:150
        let kern = mocked();
        let segs = mini_attention();
        let nine = [segs[0]; 9];
        for rows in [0u32, MAX_ROWS + 1] {
            assert_eq!(
                dense(
                    &kern,
                    STREAM,
                    Call {
                        segments: &segs,
                        rows,
                        k: 2304
                    }
                ),
                Err(Error::Inkling2DenseShape)
            );
        }
        assert_eq!(
            dense(
                &kern,
                STREAM,
                Call {
                    segments: &segs[..0],
                    rows: 1,
                    k: 2304
                }
            ),
            Err(Error::Inkling2DenseShape)
        );
        assert_eq!(
            dense(
                &kern,
                STREAM,
                Call {
                    segments: &nine,
                    rows: 1,
                    k: 2304
                }
            ),
            Err(Error::Inkling2DenseShape)
        );
        let mut empty = segs;
        empty[5].n = 0;
        assert_eq!(
            dense(
                &kern,
                STREAM,
                Call {
                    segments: &empty,
                    rows: 1,
                    k: 2304
                }
            ),
            Err(Error::Inkling2DenseShape)
        );
        assert_eq!(test_support::count(), 0);
    }

    #[test]
    fn inkling2_dense_hip_a_launch_depth_of_0_or_not_a_multiple_of_128_is_refused_by_name_any_multiple_runs()
     {
        // Upstream hip_dense_test.zig:165
        let kern = mocked();
        let segs = mini_attention();
        for depth in [0u32, 300, 2304 + 64, 127] {
            assert_eq!(
                dense(
                    &kern,
                    STREAM,
                    Call {
                        segments: &segs,
                        rows: 1,
                        k: depth
                    }
                ),
                Err(Error::UnsupportedDenseDepth)
            );
        }
        assert_eq!(test_support::count(), 0);
        dense(
            &kern,
            STREAM,
            Call {
                segments: &segs,
                rows: 1,
                k: 2304 + 128,
            },
        )
        .unwrap();
        assert_eq!(test_support::count(), 1);
    }

    #[test]
    fn inkling2_dense_hip_an_x_w_or_out_base_off_a_16_byte_boundary_is_refused_in_any_segment() {
        // Upstream hip_dense_test.zig:176
        let kern = mocked();
        for at in [0usize, 7] {
            for field in 0..3 {
                let mut segs = mini_attention();
                match field {
                    0 => segs[at].x += 8,
                    1 => segs[at].w += 8,
                    _ => segs[at].out += 8,
                }
                assert_eq!(
                    dense(
                        &kern,
                        STREAM,
                        Call {
                            segments: &segs,
                            rows: 1,
                            k: 2304
                        }
                    ),
                    Err(Error::Inkling2DenseAlign)
                );
            }
        }
        assert_eq!(test_support::count(), 0);
    }
}
