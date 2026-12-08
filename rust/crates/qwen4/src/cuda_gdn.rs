//! Qwen4 uses Flash Next's maintained 128-wide recurrence with runtime
//! heads, exact weight reads and explicit gating.
//!
//! Port of `zig/src/families/qwen4/cuda_gdn.zig` (121 lines) — the host
//! half: the parameters, the widened-storage flags, the buffer sizes and
//! the ten bindings' admission. The `Kernels` struct's CUDA loads and
//! launches (cuda_gdn.zig:68-121) ride the CUDA device tranche with the
//! rest of the hardware paths.

use tensorfold_core::weight_only::Range;

/// The output gate (upstream cuda_gdn.zig:4 Gate; the `c_int` ABI).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(i32)]
pub enum Gate {
    #[default]
    Silu = 0,
    Sigmoid = 1,
}

/// The control variants the test encodes select
/// (upstream cuda_gdn.zig:5's alias of gdn_control_source's).
pub use crate::gdn_control_source::Control;

/// One recurrence call's shape (upstream cuda_gdn.zig:6 Params; the
/// defaults are upstream's).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Params {
    pub rows: usize,
    pub keys: usize,
    pub values: usize,
    pub eps: f32,
    pub gate: Gate,
    /// a `u4` upstream: the low four bits of the u8
    pub weight_flags: u8,
    pub row_stride: usize,
}

impl Default for Params {
    fn default() -> Params {
        Params {
            rows: 0,
            keys: 0,
            values: 0,
            eps: 0.0,
            gate: Gate::Silu,
            weight_flags: 3,
            row_stride: 0,
        }
    }
}

/// Widened storage retains checkpoint dtypes at the convolution and norm
/// rounding nodes (upstream cuda_gdn.zig:8 weightFlags; bit 0 the norm,
/// bit 1 the norm's bf16, bit 2 the conv's bf16, bit 3 the conv's 16-bit
/// width).
pub fn weight_flags(conv_bf16: bool, norm_bf16: bool) -> u8 {
    (if norm_bf16 { 3 } else { 7 }) | (if conv_bf16 { 8 } else { 0 })
}

/// The buffers one call takes (upstream cuda_gdn.zig:11 Sizes).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Sizes {
    pub projection: usize,
    pub conv_state: usize,
    pub snapshots: usize,
    pub conv_weight: usize,
    pub state: usize,
    pub scalar: usize,
    pub norm: usize,
    pub output: usize,
    pub sums: usize,
}

/// The GDN refusals (upstream's set).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GdnError {
    Qwen4GdnShape,
    Qwen4GdnBuffer,
    Qwen4GdnAlignment,
    Qwen4GdnAlias,
}

impl std::fmt::Display for GdnError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            GdnError::Qwen4GdnShape => "Qwen4GdnShape",
            GdnError::Qwen4GdnBuffer => "Qwen4GdnBuffer",
            GdnError::Qwen4GdnAlignment => "Qwen4GdnAlignment",
            GdnError::Qwen4GdnAlias => "Qwen4GdnAlias",
        })
    }
}

impl std::error::Error for GdnError {}

/// The buffer sizes, every product checked (upstream cuda_gdn.zig:12
/// sizes).
pub fn sizes(p: Params) -> Result<Sizes, GdnError> {
    if p.rows == 0
        || p.rows > 128
        || p.keys == 0
        || p.values == 0
        || p.keys > p.values
        || p.values % p.keys != 0
        || !p.eps.is_finite()
        || p.eps <= 0.0
    {
        return Err(GdnError::Qwen4GdnShape);
    }
    if p.weight_flags & 4 != 0 && p.weight_flags & 2 == 0 {
        return Err(GdnError::Qwen4GdnShape);
    }
    let channels = p
        .keys
        .checked_mul(256)
        .and_then(|k| p.values.checked_mul(128).and_then(|v| k.checked_add(v)))
        .ok_or(GdnError::Qwen4GdnShape)?;
    let width = channels
        .checked_add(p.values.checked_mul(130).ok_or(GdnError::Qwen4GdnShape)?)
        .ok_or(GdnError::Qwen4GdnShape)?;
    if channels > i32::MAX as usize / 4 || width > i32::MAX as usize {
        return Err(GdnError::Qwen4GdnShape);
    }
    let state = p
        .values
        .checked_mul(128 * 128 * 4)
        .ok_or(GdnError::Qwen4GdnShape)?;
    let conv = channels.checked_mul(6).ok_or(GdnError::Qwen4GdnShape)?;
    if p.row_stride != 0 && (p.row_stride < state.max(conv) || p.row_stride % 16 != 0) {
        return Err(GdnError::Qwen4GdnShape);
    }
    Ok(Sizes {
        projection: p
            .rows
            .checked_mul(width)
            .and_then(|v| v.checked_mul(2))
            .ok_or(GdnError::Qwen4GdnShape)?,
        conv_state: channels.checked_mul(6).ok_or(GdnError::Qwen4GdnShape)?,
        conv_weight: channels
            .checked_mul(if p.weight_flags & 1 != 0 { 16 } else { 8 })
            .ok_or(GdnError::Qwen4GdnShape)?,
        state: p
            .values
            .checked_mul(128 * 128 * 4)
            .ok_or(GdnError::Qwen4GdnShape)?,
        snapshots: extent(p, state)?,
        scalar: p.values.checked_mul(4).ok_or(GdnError::Qwen4GdnShape)?,
        norm: if p.weight_flags & 2 != 0 { 512 } else { 256 },
        output: p
            .rows
            .checked_mul(p.values)
            .and_then(|v| v.checked_mul(256))
            .ok_or(GdnError::Qwen4GdnShape)?,
        sums: p
            .rows
            .checked_mul(p.values)
            .and_then(|v| v.checked_mul(16))
            .ok_or(GdnError::Qwen4GdnShape)?,
    })
}

/// The byte extent of `rows` row-slots of `bytes` (the stride between them)
/// (upstream cuda_gdn.zig:33 extent).
pub fn extent(p: Params, bytes: usize) -> Result<usize, GdnError> {
    if p.rows == 0 {
        return Err(GdnError::Qwen4GdnShape);
    }
    (p.rows - 1)
        .checked_mul(if p.row_stride == 0 { bytes } else { p.row_stride })
        .and_then(|v| v.checked_add(bytes))
        .ok_or(GdnError::Qwen4GdnShape)
}

/// A bound view: bytes, an offset and the admitted length (upstream's
/// `dest`/`projection`/`prior` anytype with their fields).
pub struct View<'a> {
    pub buffer: &'a mut [u8],
    pub offset: usize,
    pub len: usize,
}

/// The copy the convolution-tail save posts (upstream's `backend.copy`).
pub trait ConvCopy {
    /// The copy's error, which the save's own refusals join.
    type Error: From<GdnError>;
    #[allow(clippy::too_many_arguments)] // upstream's copy(dst, d, src, s, n) over two buffers
    fn copy(
        &mut self,
        dst: &mut [u8],
        d: usize,
        src: &[u8],
        s: usize,
        n: usize,
    ) -> Result<(), Self::Error>;
}

/// Save raw convolution inputs for every accepted prefix on the same
/// inference queue (upstream cuda_gdn.zig:38 saveConv): each row's three
/// taps, from the prior state's tail then the projection.
pub fn save_conv<B: ConvCopy>(
    backend: &mut B,
    p: Params,
    dest: &mut View<'_>,
    projection: &View<'_>,
    prior: &View<'_>,
) -> Result<(), B::Error> {
    let z = sizes(p)?;
    let width = z.conv_state / 3;
    let input_stride = z.projection / p.rows;
    let stride = if p.row_stride == 0 {
        z.conv_state
    } else {
        p.row_stride
    };
    if dest.len < extent(p, z.conv_state)?
        || projection.len < z.projection
        || prior.len < z.conv_state
    {
        return Err(GdnError::Qwen4GdnBuffer.into());
    }
    for r in 0..p.rows {
        for tap in 0..3 {
            let at = r + tap + 1;
            if at < 3 {
                backend.copy(
                    dest.buffer,
                    dest.offset + r * stride + tap * width,
                    prior.buffer,
                    prior.offset + at * width,
                    width,
                )?;
            } else {
                backend.copy(
                    dest.buffer,
                    dest.offset + r * stride + tap * width,
                    projection.buffer,
                    projection.offset + (at - 3) * input_stride,
                    width,
                )?;
            }
        }
    }
    Ok(())
}

fn overlaps(a: Range, b: Range) -> bool {
    if a.len == 0 || b.len == 0 {
        return false;
    }
    if a.address <= b.address {
        b.address - a.address < a.len
    } else {
        a.address - b.address < b.len
    }
}

/// The ten bindings' admission: sizes, alignment (the weights' rounding
/// nodes at 4 unless widened), and the output-side alias set, with the
/// one-row recurrence's state reuse allowed (upstream cuda_gdn.zig:53
/// validate).
pub fn validate(p: Params, ranges: [Range; 10]) -> Result<(), GdnError> {
    let s = sizes(p)?;
    let bytes = [
        s.projection,
        s.conv_state,
        s.conv_weight,
        s.state,
        s.scalar,
        s.scalar,
        s.norm,
        s.output,
        s.sums,
        s.snapshots,
    ];
    for (i, (range, need)) in ranges.iter().zip(bytes).enumerate() {
        if range.address == 0 || range.len < need {
            return Err(GdnError::Qwen4GdnBuffer);
        }
        if range.address.checked_add(range.len).is_none() {
            return Err(GdnError::Qwen4GdnBuffer);
        }
        let align_to: usize = if i == 0
            || i == 1
            || i == 7
            || (i == 2 && p.weight_flags & 1 == 0)
            || (i == 6 && p.weight_flags & 2 == 0)
        {
            2
        } else {
            4
        };
        if range.address % align_to != 0 {
            return Err(GdnError::Qwen4GdnAlignment);
        }
    }
    for i in 7..10 {
        for j in 0..i {
            // The recurrence may consume and publish exactly the same
            // state allocation after all input cells are loaded.
            if p.rows == 1
                && i == 9
                && j == 3
                && ranges[i].address == ranges[j].address
                && ranges[i].len == ranges[j].len
            {
                continue;
            }
            if overlaps(ranges[i], ranges[j]) {
                return Err(GdnError::Qwen4GdnAlias);
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn params() -> Params {
        Params {
            rows: 2,
            keys: 2,
            values: 4,
            eps: 1e-6,
            ..Params::default()
        }
    }

    #[test]
    fn the_weight_flags_name_the_widening_nodes() {
        assert_eq!(weight_flags(false, false), 7);
        assert_eq!(weight_flags(true, false), 15);
        assert_eq!(weight_flags(false, true), 3);
        assert_eq!(weight_flags(true, true), 11);
    }

    #[test]
    fn the_sizes_follow_the_heads_and_the_flags() {
        // channels = 2*256 + 4*128, width = channels + 4*130
        let p = params();
        let s = sizes(p).unwrap();
        let channels = 2 * 256 + 4 * 128;
        assert_eq!(s.conv_state, channels * 6);
        assert_eq!(s.projection, 2 * (channels + 4 * 130) * 2);
        assert_eq!(s.state, 4 * 128 * 128 * 4);
        assert_eq!(s.conv_weight, channels * 16); // weight_flags 3: bit 0 set, the 16-bit conv
        assert_eq!(s.norm, 512);
        assert_eq!(s.output, 2 * 4 * 256);
        assert_eq!(s.sums, 2 * 4 * 16);
        // the row stride must hold the larger of state and conv
        assert_eq!(sizes(Params { row_stride: 16, ..p }), Err(GdnError::Qwen4GdnShape));
        assert!(sizes(Params { row_stride: s.state + 16, ..p }).is_ok());
        // the shape gates
        assert_eq!(sizes(Params { rows: 0, ..p }), Err(GdnError::Qwen4GdnShape));
        assert_eq!(sizes(Params { keys: 8, values: 4, ..p }), Err(GdnError::Qwen4GdnShape));
        assert_eq!(sizes(Params { values: 5, ..p }), Err(GdnError::Qwen4GdnShape));
        assert_eq!(sizes(Params { eps: f32::NAN, ..p }), Err(GdnError::Qwen4GdnShape));
        // a conv widening needs its norm flag
        assert_eq!(
            sizes(Params { weight_flags: 4, ..p }),
            Err(GdnError::Qwen4GdnShape)
        );
    }

    #[test]
    fn the_extent_is_the_last_row_plus_its_bytes() {
        let p = params();
        let s = sizes(p).unwrap();
        assert_eq!(extent(p, s.state), Ok(2 * s.state));
        let strided = Params { row_stride: s.state + 16, ..p };
        assert_eq!(extent(strided, s.state), Ok(s.state + 16 + s.state));
        assert_eq!(extent(Params { rows: 0, ..p }, 1), Err(GdnError::Qwen4GdnShape));
    }

    #[test]
    fn the_ten_bindings_check_size_alignment_and_alias() {
        let p = params();
        let s = sizes(p).unwrap();
        let ok = [
            Range { address: 2, len: s.projection },
            Range { address: 1_000_002, len: s.conv_state },
            Range { address: 2_000_004, len: s.conv_weight },
            Range { address: 3_000_000, len: s.state },
            Range { address: 4_000_000, len: s.scalar },
            Range { address: 5_000_000, len: s.scalar },
            Range { address: 6_000_000, len: s.norm },
            Range { address: 7_000_000, len: s.output },
            Range { address: 8_000_000, len: s.sums },
            Range { address: 9_000_000, len: s.snapshots },
        ];
        assert_eq!(validate(p, ok), Ok(()));
        // a short and an unaddressed binding refuse
        let mut short = ok;
        short[3].len = s.state - 1;
        assert_eq!(validate(p, short), Err(GdnError::Qwen4GdnBuffer));
        let mut zero = ok;
        zero[0].address = 0;
        assert_eq!(validate(p, zero), Err(GdnError::Qwen4GdnBuffer));
        // a misaligned state refuses (it needs 4)
        let mut misaligned = ok;
        misaligned[3].address = 3_000_002;
        assert_eq!(validate(p, misaligned), Err(GdnError::Qwen4GdnAlignment));
        // the output may not alias an input...
        let mut alias = ok;
        alias[7].address = ok[0].address;
        assert_eq!(validate(p, alias), Err(GdnError::Qwen4GdnAlias));
        // ...except the one-row recurrence's exact state reuse (there the
        // snapshots' extent is exactly the state's)
        let one = Params { rows: 1, ..p };
        let s1 = sizes(one).unwrap();
        assert_eq!(s1.snapshots, s1.state);
        let mut reuse = ok;
        reuse[3].len = s1.state;
        reuse[9].address = ok[3].address;
        reuse[9].len = ok[3].len;
        assert_eq!(validate(one, reuse), Ok(()));
    }

    #[test]
    fn actual_cuda_owner_copies_every_raw_prefix_tail_with_strided_guards() {
        // upstream gdn_copy_test.zig:15's test
        #[derive(Debug, PartialEq, Eq)]
        enum SaveError {
            Gdn(GdnError),
            PlantedCopy,
        }

        impl From<GdnError> for SaveError {
            fn from(e: GdnError) -> Self {
                SaveError::Gdn(e)
            }
        }

        struct Backend {
            calls: usize,
            fail_at: Option<usize>,
        }

        impl ConvCopy for Backend {
            type Error = SaveError;
            fn copy(
                &mut self,
                dst: &mut [u8],
                d: usize,
                src: &[u8],
                s: usize,
                n: usize,
            ) -> Result<(), SaveError> {
                self.calls += 1;
                if Some(self.calls) == self.fail_at {
                    return Err(SaveError::PlantedCopy);
                }
                dst[d..][..n].copy_from_slice(&src[s..][..n]);
                Ok(())
            }
        }

        for rows in [1usize, 2, 3, 4, 16] {
            let p = Params {
                rows,
                keys: 1,
                values: 2,
                eps: 1e-6,
                row_stride: 131088,
                ..Params::default()
            };
            let z = sizes(p).unwrap();
            let mut x = vec![0u8; z.projection + 32];
            let mut prior = vec![0u8; z.conv_state + 32];
            let mut dest = vec![0u8; extent(p, z.conv_state).unwrap() + 32];
            let mut rng = tensorfold_core::test_rng::Rng::new(0x367);
            for b in x.iter_mut() {
                *b = (rng.float32() * 256.0) as u8;
            }
            for b in prior.iter_mut() {
                *b = (rng.float32() * 256.0) as u8;
            }
            dest.fill(0xa5);
            let mut backend = Backend {
                calls: 0,
                fail_at: None,
            };
            {
                let dest_len = dest.len() - 32;
                let mut dest_view = View {
                    buffer: &mut dest,
                    offset: 16,
                    len: dest_len,
                };
                let proj_view = View {
                    buffer: &mut x,
                    offset: 16,
                    len: z.projection,
                };
                let prior_view = View {
                    buffer: &mut prior,
                    offset: 16,
                    len: z.conv_state,
                };
                save_conv(&mut backend, p, &mut dest_view, &proj_view, &prior_view).unwrap();
            }
            assert_eq!(backend.calls, rows * 3);
            let w = z.conv_state / 3;
            for r in 0..rows {
                for t in 0..3 {
                    let at = r + t + 1;
                    let want: &[u8] = if at < 3 {
                        &prior[16 + at * w..][..w]
                    } else {
                        &x[16 + (at - 3) * (z.projection / rows)..][..w]
                    };
                    assert_eq!(
                        want,
                        &dest[16 + r * p.row_stride + t * w..][..w],
                        "row {r} tap {t}"
                    );
                }
            }
            for (i, byte) in dest.iter().enumerate() {
                let payload = i >= 16 && i < dest.len() - 16 && (i - 16) % p.row_stride < z.conv_state;
                if !payload {
                    assert_eq!(*byte, 0xa5, "guard at {i}");
                }
            }
            let calls = backend.calls;
            {
                let mut dest_view = View {
                    buffer: &mut dest,
                    offset: 0,
                    len: 0,
                };
                let proj_view = View {
                    buffer: &mut x,
                    offset: 0,
                    len: z.projection,
                };
                let prior_view = View {
                    buffer: &mut prior,
                    offset: 0,
                    len: z.conv_state,
                };
                assert_eq!(
                    save_conv(&mut backend, p, &mut dest_view, &proj_view, &prior_view),
                    Err(SaveError::Gdn(GdnError::Qwen4GdnBuffer))
                );
            }
            assert_eq!(backend.calls, calls);
            backend.fail_at = Some(calls + 2);
            {
                let dest_len = dest.len() - 32;
                let mut dest_view = View {
                    buffer: &mut dest,
                    offset: 0,
                    len: dest_len,
                };
                let proj_view = View {
                    buffer: &mut x,
                    offset: 0,
                    len: z.projection,
                };
                let prior_view = View {
                    buffer: &mut prior,
                    offset: 0,
                    len: z.conv_state,
                };
                assert_eq!(
                    save_conv(&mut backend, p, &mut dest_view, &proj_view, &prior_view),
                    Err(SaveError::PlantedCopy)
                );
            }
        }
    }

    #[test]
    fn bf16_convolution_rounds_before_silu_while_f32_convolution_does_not() {
        // upstream arithmetic_test.zig:79's test, its math.zig helpers
        // (bf/f/round/sig/silu) inlined with their citations
        fn bf(x: f32) -> u16 {
            tensorfold_core::contract::to_bf16(x) // math.zig:3
        }
        fn f(bits: u16) -> f32 {
            tensorfold_core::contract::from_bf16(bits) // math.zig:6
        }
        fn round(x: f32) -> f32 {
            f(bf(x)) // math.zig:9
        }
        fn sig(x: f32) -> f32 {
            // math.zig:12
            if x >= 0.0 {
                1.0 / (1.0 + (-x).exp())
            } else {
                x.exp() / (1.0 + x.exp())
            }
        }
        fn silu(x: f32) -> f32 {
            x * sig(x) // math.zig:15
        }
        let x: f32 = -0.609375;
        let w: f32 = -0.578125;
        let acc = x * w;
        assert_eq!(bf(silu(acc)), 0x3e54);
        assert_eq!(bf(silu(round(acc))), 0x3e53);
        assert_eq!(weight_flags(true, true), 11);
        assert_eq!(weight_flags(true, false), 15);
        assert_eq!(weight_flags(false, true), 3);
        assert_eq!(weight_flags(false, false), 7);
    }
}
