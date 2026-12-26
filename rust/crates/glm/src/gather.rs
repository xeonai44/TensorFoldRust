//! Gather tiles using the sorted row reduction, with each projection's own
//! affine format.
//!
//! Port of `zig/src/families/glm/gather.zig` (58 lines): the supported-format
//! predicate, tile bound, the `Dims` ABI and the encoder call over a safe host
//! recorder trait. The Metal `ComputeEncoder`/`Pipeline` instances are the
//! caller's (device) side.

use crate::affine::{self, Affine, Ref};

/// The two gather pipelines' names.
///
/// Upstream: `gather.zig:8  pub const names`.
pub const NAMES: [&str; 2] = ["glm_gather_glu", "glm_gather_down"];

/// The kernel's value struct (buffer index 4).
///
/// Upstream: `gather.zig:9  pub const Dims`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Dims {
    pub k: i32,
    pub n: i32,
    pub group: i32,
    pub bits: i32,
    pub up_group: i32,
    pub up_bits: i32,
    pub pairs: i32,
    pub repeat: i32,
    pub experts: i32,
    pub ldo: i32,
    pub lim: f32,
}

/// The gather's buffer refs: input, offsets, order and output.
///
/// Upstream: `gather.zig:23  pub const Io`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Io {
    pub x: Ref,
    pub offsets: Ref,
    pub order: Ref,
    pub out: Ref,
}

/// Whether `q` has a prompt gather: one width, groups of 32 or 64, a row
/// width the affine kernels read, n a positive multiple of 4 and k a
/// positive multiple of the group.
///
/// Upstream: `gather.zig:25  pub fn supported`.
#[must_use]
pub fn supported(q: &Affine) -> bool {
    q.more == 0
        && (q.group == 32 || q.group == 64)
        && affine::ROW_BITS.contains(&q.bits)
        && q.n > 0
        && q.n % 4 == 0
        && q.k > 0
        && q.k % u32::from(q.group) == 0
}

/// Upper bound on nonempty four-row tiles, including expert boundaries; extra
/// tiles return without a write.
///
/// Upstream: `gather.zig:31  pub fn tiles`.
#[must_use]
pub fn tiles(pairs: u32, experts: u32) -> u32 {
    if pairs == 0 || experts == 0 {
        0
    } else {
        pairs.min(pairs.div_ceil(4) + experts - 1)
    }
}

/// One encoder's calls, with identical bindings and constants for the
/// production encoder or a host recorder (upstream's `anytype e`).
pub trait GatherEncoder {
    fn set_pipeline(&mut self, name: &str);
    fn set_buffer(&mut self, r: Ref, at: usize);
    fn set_value(&mut self, d: Dims);
    fn dispatch_groups(&mut self, grid: [u32; 3], threads: [u32; 3]);
}

/// The production encoder or a host recorder, with identical bindings and
/// constants.
///
/// Upstream: `gather.zig:36  pub fn encode`.
#[allow(clippy::too_many_arguments)] // upstream gather.zig:36 encode shape
pub fn encode<E: GatherEncoder>(
    e: &mut E,
    pipe: &str,
    gate: &Affine,
    up: Option<&Affine>,
    io: Io,
    pairs: u32,
    experts: u32,
    repeat: u32,
    ldo: u32,
    lim: f32,
) {
    if pairs == 0 || experts == 0 {
        return;
    }
    let u = up.unwrap_or(gate);
    assert!(supported(gate) && supported(u));
    assert!(up.is_none() || (gate.n == u.n && gate.k == u.k));
    e.set_pipeline(pipe);
    for (i, r) in [io.x, gate.w, gate.s, gate.b].into_iter().enumerate() {
        e.set_buffer(r, i);
    }
    e.set_value(Dims {
        k: gate.k as i32,
        n: gate.n as i32,
        group: gate.group as i32,
        bits: gate.bits as i32,
        up_group: u.group as i32,
        up_bits: u.bits as i32,
        pairs: pairs as i32,
        repeat: repeat as i32,
        experts: experts as i32,
        ldo: ldo as i32,
        lim,
    });
    for (i, r) in [io.out, io.offsets, io.order, u.w, u.s, u.b]
        .into_iter()
        .enumerate()
    {
        e.set_buffer(r, 5 + i);
    }
    e.dispatch_groups(
        [gate.n.div_ceil(8), tiles(pairs, experts), 1],
        [64, 1, 1],
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::affine;
    use crate::wide::{self, Routed};

    fn q(bits: u8, group: u16) -> Affine {
        Affine {
            w: Ref::default(),
            s: Ref::default(),
            b: Ref::default(),
            n: 64,
            k: 128,
            bits,
            group,
            ..Affine::default()
        }
    }

    fn reference(id: usize) -> Ref {
        Ref {
            buf: id * 16,
            off: id * 32,
        }
    }

    #[derive(Default)]
    struct Recorder {
        refs: [Option<Ref>; 11],
        dims: Option<Dims>,
        pipe: Option<String>,
        grid: [u32; 3],
        threads: [u32; 3],
        calls: usize,
    }

    impl GatherEncoder for Recorder {
        fn set_pipeline(&mut self, name: &str) {
            self.pipe = Some(name.to_string());
        }
        fn set_buffer(&mut self, r: Ref, at: usize) {
            self.refs[at] = Some(r);
        }
        fn set_value(&mut self, d: Dims) {
            self.dims = Some(d);
        }
        fn dispatch_groups(&mut self, grid: [u32; 3], threads: [u32; 3]) {
            self.grid = grid;
            self.threads = threads;
            self.calls += 1;
        }
    }

    #[test]
    fn glm_gathers_every_affine_width_and_group_has_a_prompt_gather() {
        // upstream gather_test.zig:13
        for bits in affine::ROW_BITS {
            for group in [32u16, 64] {
                let one = q(bits, group);
                let choice = wide::routed(&one, &one, &one);
                assert_ne!(Routed::Rows, choice);
                if group == 64 && bits == 4 {
                    assert_eq!(Routed::Mm4, choice);
                }
                if group == 64 && bits == 2 {
                    assert_eq!(Routed::Mm2, choice);
                }
            }
        }
    }

    #[test]
    fn glm_gathers_gate_up_and_down_choose_their_own_widths_and_groups() {
        // upstream gather_test.zig:21
        for gb in affine::ROW_BITS {
            for ub in affine::ROW_BITS {
                for db in affine::ROW_BITS {
                    for gg in [32u16, 64] {
                        for ug in [32u16, 64] {
                            for dg in [32u16, 64] {
                                assert_ne!(
                                    Routed::Rows,
                                    wide::routed(&q(gb, gg), &q(ub, ug), &q(db, dg))
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn glm_gathers_unsupported_widths_groups_and_split_projections_stay_on_the_fallback() {
        // upstream gather_test.zig:28
        let good = q(4, 64);
        let mut split = good;
        split.more = 1;
        for bad in [q(7, 64), q(4, 16), q(4, 128), split] {
            assert_eq!(Routed::Rows, wide::routed(&bad, &good, &good));
            assert_eq!(Routed::Rows, wide::routed(&good, &bad, &good));
            assert_eq!(Routed::Rows, wide::routed(&good, &good, &bad));
        }
    }

    #[test]
    fn glm_gathers_the_real_encoder_binds_independent_projection_formats_and_every_buffer_offset() {
        // upstream gather_test.zig:65
        for gb in affine::ROW_BITS {
            for ub in affine::ROW_BITS {
                for gg in [32u16, 64] {
                    for ug in [32u16, 64] {
                        let mut gate = q(gb, gg);
                        gate.w = reference(1);
                        gate.s = reference(2);
                        gate.b = reference(3);
                        let mut up = q(ub, ug);
                        up.w = reference(8);
                        up.s = reference(9);
                        up.b = reference(10);
                        let io = Io {
                            x: reference(11),
                            out: reference(5),
                            offsets: reference(6),
                            order: reference(7),
                        };
                        let mut r = Recorder::default();
                        encode(&mut r, NAMES[0], &gate, Some(&up), io, 37, 5, 8, 80, 7.25);
                        assert_eq!(
                            Some(Dims {
                                k: 128,
                                n: 64,
                                group: gg as i32,
                                bits: gb as i32,
                                up_group: ug as i32,
                                up_bits: ub as i32,
                                pairs: 37,
                                repeat: 8,
                                experts: 5,
                                ldo: 80,
                                lim: 7.25,
                            }),
                            r.dims
                        );
                        for (i, v) in [io.x, gate.w, gate.s, gate.b].into_iter().enumerate() {
                            assert_eq!(Some(v), r.refs[i]);
                        }
                        for (i, v) in [io.out, io.offsets, io.order, up.w, up.s, up.b]
                            .into_iter()
                            .enumerate()
                        {
                            assert_eq!(Some(v), r.refs[5 + i]);
                        }
                        assert_eq!(Some(NAMES[0].to_string()), r.pipe);
                        assert_eq!([8, 14, 1], r.grid);
                        assert_eq!([64, 1, 1], r.threads);
                        assert_eq!(1, r.calls);
                    }
                }
            }
        }
    }

    #[test]
    fn glm_gathers_down_uses_its_own_format_and_scatters_through_the_same_order_without_another_temporary() {
        // upstream gather_test.zig:88
        for bits in affine::ROW_BITS {
            for group in [32u16, 64] {
                let mut down = q(bits, group);
                down.w = reference(1);
                down.s = reference(2);
                down.b = reference(3);
                let io = Io {
                    x: reference(4),
                    out: reference(5),
                    offsets: reference(6),
                    order: reference(7),
                };
                let mut r = Recorder::default();
                encode(
                    &mut r,
                    NAMES[1],
                    &down,
                    None,
                    io,
                    1,
                    256,
                    1,
                    256,
                    0.0,
                );
                let dims = r.dims.unwrap();
                assert_eq!(i32::from(bits), dims.bits);
                assert_eq!(i32::from(group), dims.group);
                assert_eq!(1, dims.repeat);
                assert_eq!(Some(io.out), r.refs[5]);
                assert_eq!(Some(io.order), r.refs[7]);
                assert_eq!([8, 1, 1], r.grid);
                encode(&mut r, NAMES[1], &down, None, io, 0, 256, 1, 256, 0.0);
                assert_eq!(1, r.calls);
            }
        }
    }
}
