//! Host bitwise parity walks for fused EXL3 SwiGLU + rotate_in.
//!
//! Upstream: `zig/src/families/inkling2/exl3_swiglu_rot_test.zig` (397 lines).
//! Mirrors the two host arithmetic parity walks:
//! - `:250` bitwise exact half parity across f16 and packed-words su at
//!   inter=1280, including the planted control that skipping the intermediate
//!   bf16 round must diverge.
//! - `:334` bitwise exact half parity on edge values (negatives, subnormals,
//!   large magnitudes) at inter=256 with two cap pairs.
//!
//! Walk `:221` (shader-source needles, ABI sizes and down_x scratch
//! non-aliasing) stays excluded because the compiled Metal source strings are
//! not present in this host crate; its ABI/aliasing checks are host-side only
//! geometry and are documented as a gap.
//!
//! Labelled adaptations:
//! - Owned `Vec` buffers replace Zig's explicit allocator calls; expert
//!   parameter buffers are owned by the local `ExpertParams` struct.
//! - Deterministic SplitMix64 replaces Zig's `DefaultPrng`; the walk compares
//!   the unfused and fused chains over identical generated inputs and checks a
//!   planted divergence, so no golden PRNG stream is pinned.
//! - `f16` values are carried as `u16` bit patterns and converted through
//!   `tensorfold_core` (`day0_loader::f16_to_f32`,
//!   `exl3_format::f64_of_f16_rounded`) because the pinned Rust toolchain has
//!   no stable `f16` primitive.
#![allow(clippy::needless_range_loop, clippy::too_many_arguments)]

use crate::bf16_round;

/// Upstream `exl3_swiglu_rot_test.zig:5` `hadamard_norm = 1 / sqrt(128)`.
const HAD: f32 = f32::from_bits(0x3db5_04f3);

#[derive(Clone, Copy, PartialEq, Eq)]
enum ScaleKind {
    F16,
    Words,
}

struct ExpertParams {
    sv_g: Vec<u16>,
    sv_g_kind: ScaleKind,
    bias_g: Option<Vec<u16>>,
    sv_u: Vec<u16>,
    sv_u_kind: ScaleKind,
    bias_u: Option<Vec<u16>>,
    su_d: Vec<u16>,
    su_d_kind: ScaleKind,
}

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_u32(&mut self) -> u32 {
        (self.next_u64() >> 32) as u32
    }

    fn next_u16(&mut self) -> u16 {
        self.next_u32() as u16
    }

    fn float(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) * (1.0 / 16_777_216.0)
    }
}

/// IEEE-754 binary32 to bfloat16 round-to-nearest-even, matching Metal
/// `bfloat(x)` (`:36`).
fn f32_to_bf16(x: f32) -> u16 {
    bf16_round::bits(x)
}

fn bf16_to_f32(bf: u16) -> f32 {
    bf16_round::value(bf)
}

fn f16_bits_to_f32(bits: u16) -> f32 {
    tensorfold_core::day0_loader::f16_to_f32(bits)
}

fn f32_to_f16_bits(x: f32) -> u16 {
    tensorfold_core::exl3_format::f64_of_f16_rounded(f64::from(x))
}

/// Exact mirror of `exl3_projection.metal::tf_exl3_scale` (`:59`).
fn exl3_scale(p: &[u16], i: usize, kind: ScaleKind) -> f32 {
    match kind {
        ScaleKind::Words => {
            if ((p[i / 16] >> (i % 16)) & 1) != 0 {
                -1.0
            } else {
                1.0
            }
        }
        ScaleKind::F16 => f16_bits_to_f32(p[i]),
    }
}

/// Exact 7-stage 128-point Hadamard butterfly mirroring
/// `exl3_projection.metal::tf_exl3_hadamard` (`:67`).
fn exl3_hadamard128(tile: &mut [f32; 128]) {
    let mut v = [[0f32; 4]; 32];
    for lane in 0..32 {
        for j in 0..4 {
            v[lane][j] = tile[lane + 32 * j];
        }
    }
    let mut d = 1usize;
    while d < 32 {
        let mut next = [[0f32; 4]; 32];
        for lane in 0..32 {
            for j in 0..4 {
                let peer = v[lane ^ d][j];
                next[lane][j] = if (lane & d) != 0 {
                    peer - v[lane][j]
                } else {
                    v[lane][j] + peer
                };
            }
        }
        v = next;
        d *= 2;
    }
    for lane in 0..32 {
        let a = v[lane][0];
        let b = v[lane][1];
        let c = v[lane][2];
        let dv = v[lane][3];
        let e = a + b;
        let f = a - b;
        let g = c + dv;
        let h = c - dv;
        tile[lane] = e + g;
        tile[lane + 32] = f + h;
        tile[lane + 64] = e - g;
        tile[lane + 96] = f - h;
    }
}

/// Exact mirror of `experts_exl3_units.metal::exl3_epi_term` (`:100`).
fn exl3_epi_term(val: f32, sv: &[u16], n: usize, kind: ScaleKind, bias: Option<&[u16]>) -> f32 {
    let mut out = (val * HAD) * exl3_scale(sv, n, kind);
    if let Some(b) = bias {
        out += f16_bits_to_f32(b[n]);
    }
    out
}

/// Exact mirror of `experts_exl3_units.metal::exl3_epi_swiglu` (`:107`).
fn exl3_epi_swiglu(gate_in: f32, up_in: f32, gate_cap: f32, up_cap: f32) -> f32 {
    let sigmoid = 1.0 / (1.0 + (-gate_in).exp());
    let gate = (gate_in / gate_cap).tanh() * gate_cap;
    let up = (up_in / up_cap).tanh() * up_cap;
    (gate * sigmoid) * up
}

/// Unfused chain: tf_exl3_units_swiglu -> bf16 act DRAM ->
/// tf_exl3_rotate_in(down) -> half down_x (`:115`).
fn run_unfused(
    sums_g: &[f32],
    sums_u: &[f32],
    ids: &[u32],
    experts: &[ExpertParams],
    inter: usize,
    gate_cap: f32,
    up_cap: f32,
    act_bf_dram: &mut [u16],
    down_x_out: &mut [u16],
) {
    let pairs = ids.len();
    for pair in 0..pairs {
        let ep = &experts[ids[pair] as usize];
        let mut base = 0usize;
        while base < inter {
            let mut vg = [0f32; 128];
            let mut vu = [0f32; 128];
            vg.copy_from_slice(&sums_g[pair * inter + base..pair * inter + base + 128]);
            vu.copy_from_slice(&sums_u[pair * inter + base..pair * inter + base + 128]);
            exl3_hadamard128(&mut vg);
            exl3_hadamard128(&mut vu);
            for c in 0..128 {
                let n = base + c;
                let rg = exl3_epi_term(vg[c], &ep.sv_g, n, ep.sv_g_kind, ep.bias_g.as_deref());
                let ru = exl3_epi_term(vu[c], &ep.sv_u, n, ep.sv_u_kind, ep.bias_u.as_deref());
                let y = exl3_epi_swiglu(
                    bf16_to_f32(f32_to_bf16(rg)),
                    bf16_to_f32(f32_to_bf16(ru)),
                    gate_cap,
                    up_cap,
                );
                act_bf_dram[pair * inter + n] = f32_to_bf16(y);
            }
            base += 128;
        }
    }
    for pair in 0..pairs {
        let ep = &experts[ids[pair] as usize];
        let mut base = 0usize;
        while base < inter {
            let mut vd = [0f32; 128];
            for c in 0..128 {
                let k = base + c;
                vd[c] = bf16_to_f32(act_bf_dram[pair * inter + k])
                    * exl3_scale(&ep.su_d, k, ep.su_d_kind);
            }
            exl3_hadamard128(&mut vd);
            for c in 0..128 {
                down_x_out[pair * inter + base + c] = f32_to_f16_bits(vd[c] * HAD);
            }
            base += 128;
        }
    }
}

/// Fused kernel simulation mirroring `tf_exl3_units_swiglu_rot`
/// threadgroup execution (`:164`).
fn run_fused(
    sums_g: &[f32],
    sums_u: &[f32],
    ids: &[u32],
    experts: &[ExpertParams],
    inter: usize,
    gate_cap: f32,
    up_cap: f32,
    round_act_bf16: bool,
    down_x_out: &mut [u16],
) {
    let pairs = ids.len();
    for pair in 0..pairs {
        let ep = &experts[ids[pair] as usize];
        let mut base = 0usize;
        while base < inter {
            let mut rot = [[0f32; 128]; 2];
            for sg in 0..2 {
                let mut v = [0f32; 128];
                let s_buf = if sg == 0 { sums_g } else { sums_u };
                v.copy_from_slice(&s_buf[pair * inter + base..pair * inter + base + 128]);
                exl3_hadamard128(&mut v);
                let (sv, kind, bias) = if sg == 0 {
                    (&ep.sv_g, ep.sv_g_kind, ep.bias_g.as_deref())
                } else {
                    (&ep.sv_u, ep.sv_u_kind, ep.bias_u.as_deref())
                };
                for c in 0..128 {
                    rot[sg][c] = exl3_epi_term(v[c], sv, base + c, kind, bias);
                }
            }
            let mut act_bf = [0u16; 128];
            let mut act_f32 = [0f32; 128];
            for t in 0..64 {
                let mut c = t;
                while c < 128 {
                    let y = exl3_epi_swiglu(
                        bf16_to_f32(f32_to_bf16(rot[0][c])),
                        bf16_to_f32(f32_to_bf16(rot[1][c])),
                        gate_cap,
                        up_cap,
                    );
                    act_bf[c] = f32_to_bf16(y);
                    act_f32[c] = y;
                    c += 64;
                }
            }
            let mut vd = [0f32; 128];
            for lane in 0..32 {
                for j in 0..4 {
                    let idx = lane + 32 * j;
                    let x = if round_act_bf16 {
                        bf16_to_f32(act_bf[idx])
                    } else {
                        act_f32[idx]
                    };
                    vd[idx] = x * exl3_scale(&ep.su_d, base + idx, ep.su_d_kind);
                }
            }
            exl3_hadamard128(&mut vd);
            for lane in 0..32 {
                for j in 0..4 {
                    let idx = lane + 32 * j;
                    down_x_out[pair * inter + base + idx] = f32_to_f16_bits(vd[idx] * HAD);
                }
            }
            base += 128;
        }
    }
}

/// Upstream `exl3_swiglu_rot_test.zig:250`.
#[test]
fn exl3_swiglu_rot_bitwise_exact_half_parity_across_f16_and_packed_words_su_at_inter_1280() {
    let inter = 1280usize;
    let pairs = 8usize;
    let num_experts = 6usize;
    let mut rng = Rng::new(0x5357_4947_4c55_0131);

    let mut sums_g = vec![0f32; pairs * inter];
    let mut sums_u = vec![0f32; pairs * inter];
    for (g, u) in sums_g.iter_mut().zip(sums_u.iter_mut()) {
        *g = (rng.float() * 2.0 - 1.0) * 40.0;
        *u = (rng.float() * 2.0 - 1.0) * 40.0;
    }

    let mut experts = Vec::with_capacity(num_experts);
    for e in 0..num_experts {
        let su_kind = if (e & 1) == 0 {
            ScaleKind::F16
        } else {
            ScaleKind::Words
        };
        let sv_g_kind = if e % 3 == 0 {
            ScaleKind::Words
        } else {
            ScaleKind::F16
        };
        let sv_u_kind = if e % 3 == 1 {
            ScaleKind::Words
        } else {
            ScaleKind::F16
        };
        let len_of = |kind: ScaleKind| {
            if kind == ScaleKind::Words {
                inter / 16
            } else {
                inter
            }
        };
        let fill_words = |rng: &mut Rng, kind: ScaleKind, len: usize, scale: f32| {
            let mut buf = vec![0u16; len];
            for w in buf.iter_mut() {
                *w = if kind == ScaleKind::Words {
                    rng.next_u16()
                } else {
                    f32_to_f16_bits((rng.float() * 2.0 - 1.0) * scale)
                };
            }
            buf
        };
        let sv_g = fill_words(&mut rng, sv_g_kind, len_of(sv_g_kind), 2.0);
        let sv_u = fill_words(&mut rng, sv_u_kind, len_of(sv_u_kind), 2.0);
        let su_d = fill_words(&mut rng, su_kind, len_of(su_kind), 3.0);
        let (bias_g, bias_u) = if e % 2 == 0 {
            let mut bg = vec![0u16; inter];
            let mut bu = vec![0u16; inter];
            for (b_g, b_u) in bg.iter_mut().zip(bu.iter_mut()) {
                *b_g = f32_to_f16_bits((rng.float() * 2.0 - 1.0) * 0.5);
                *b_u = f32_to_f16_bits((rng.float() * 2.0 - 1.0) * 0.5);
            }
            (Some(bg), Some(bu))
        } else {
            (None, None)
        };
        experts.push(ExpertParams {
            sv_g,
            sv_g_kind,
            bias_g,
            sv_u,
            sv_u_kind,
            bias_u,
            su_d,
            su_d_kind: su_kind,
        });
    }

    let ids = [0u32, 1, 2, 3, 4, 5, 1, 0];
    let mut act_dram = vec![0u16; pairs * inter];
    let mut ref_out = vec![0u16; pairs * inter];
    let mut fused_out = vec![0u16; pairs * inter];
    let mut unrounded_out = vec![0u16; pairs * inter];

    run_unfused(
        &sums_g,
        &sums_u,
        &ids,
        &experts,
        inter,
        30.0,
        60.0,
        &mut act_dram,
        &mut ref_out,
    );
    run_fused(
        &sums_g,
        &sums_u,
        &ids,
        &experts,
        inter,
        30.0,
        60.0,
        true,
        &mut fused_out,
    );
    assert_eq!(ref_out, fused_out);

    // Positive control: skipping the intermediate bf16 round must diverge
    // from unfused rotate_in(down).
    run_fused(
        &sums_g,
        &sums_u,
        &ids,
        &experts,
        inter,
        30.0,
        60.0,
        false,
        &mut unrounded_out,
    );
    let diffs = ref_out
        .iter()
        .zip(unrounded_out.iter())
        .filter(|(a, b)| a != b)
        .count();
    assert!(diffs > 0);
}

/// Upstream `exl3_swiglu_rot_test.zig:334`.
#[test]
fn exl3_swiglu_rot_bitwise_exact_half_parity_on_edge_values() {
    let inter = 256usize;
    let pairs = 8usize;
    let edge_vals = [
        0.0f32,
        -0.0,
        1e-7,
        -1e-7,
        f32::from_bits(0x0001_0000),
        f32::from_bits(0x8001_0000),
        f32::from_bits(0x3f80_8000),
        f32::from_bits(0x3f81_8000),
        1.0e-4,
        -1.0e-4,
        0.25,
        -0.25,
        3.5,
        -3.5,
        29.9,
        -29.9,
        120.0,
        -120.0,
        2000.0,
        -2000.0,
        65504.0,
        -65504.0,
        1.0e5,
        -1.0e5,
    ];
    let edge_f16_scales = [
        0x0000u16, 0x8000, 0x0001, 0x8001, 0x03ff, 0x0400, 0x3c00, 0xbc00, 0x4000, 0xc000, 0x5bff,
        0xdbff, 0x7bff, 0xfbff, 0x3555, 0xb555,
    ];
    let edge_sign_words = [
        0x0000u16, 0xffff, 0xaaaa, 0x5555, 0x0f0f, 0xf0f0, 0x1357, 0x9bdf,
    ];

    let mut sums_g = vec![0f32; pairs * inter];
    let mut sums_u = vec![0f32; pairs * inter];
    for p in 0..pairs {
        for c in 0..inter {
            sums_g[p * inter + c] = edge_vals[(p * 7 + c) % edge_vals.len()];
            sums_u[p * inter + c] = edge_vals[(p * 11 + c * 3 + 5) % edge_vals.len()];
        }
    }

    let mut sv_f16 = vec![0u16; inter];
    let mut sv_words = vec![0u16; inter / 16];
    let mut su_f16 = vec![0u16; inter];
    let mut su_words = vec![0u16; inter / 16];
    let mut bias_edge = vec![0u16; inter];
    for i in 0..inter {
        sv_f16[i] = edge_f16_scales[i % edge_f16_scales.len()];
        su_f16[i] = edge_f16_scales[(i * 5 + 3) % edge_f16_scales.len()];
        bias_edge[i] = edge_f16_scales[(i * 3 + 1) % 10];
    }
    for w in 0..inter / 16 {
        sv_words[w] = edge_sign_words[w % edge_sign_words.len()];
        su_words[w] = edge_sign_words[(w + 3) % edge_sign_words.len()];
    }

    let experts = [
        ExpertParams {
            sv_g: sv_f16.clone(),
            sv_g_kind: ScaleKind::F16,
            bias_g: Some(bias_edge.clone()),
            sv_u: sv_f16.clone(),
            sv_u_kind: ScaleKind::F16,
            bias_u: None,
            su_d: su_f16.clone(),
            su_d_kind: ScaleKind::F16,
        },
        ExpertParams {
            sv_g: sv_words.clone(),
            sv_g_kind: ScaleKind::Words,
            bias_g: None,
            sv_u: sv_words.clone(),
            sv_u_kind: ScaleKind::Words,
            bias_u: Some(bias_edge.clone()),
            su_d: su_words.clone(),
            su_d_kind: ScaleKind::Words,
        },
        ExpertParams {
            sv_g: sv_f16.clone(),
            sv_g_kind: ScaleKind::F16,
            bias_g: None,
            sv_u: sv_words.clone(),
            sv_u_kind: ScaleKind::Words,
            bias_u: None,
            su_d: su_words.clone(),
            su_d_kind: ScaleKind::Words,
        },
        ExpertParams {
            sv_g: sv_words.clone(),
            sv_g_kind: ScaleKind::Words,
            bias_g: Some(bias_edge.clone()),
            sv_u: sv_f16.clone(),
            sv_u_kind: ScaleKind::F16,
            bias_u: Some(bias_edge.clone()),
            su_d: su_f16.clone(),
            su_d_kind: ScaleKind::F16,
        },
    ];
    let ids = [0u32, 1, 2, 3, 1, 0, 3, 2];
    let mut act_dram = vec![0u16; pairs * inter];
    let mut ref_out = vec![0u16; pairs * inter];
    let mut fused_out = vec![0u16; pairs * inter];

    for [gate_cap, up_cap] in [[30.0f32, 60.0], [4.0, 4.0]] {
        run_unfused(
            &sums_g,
            &sums_u,
            &ids,
            &experts,
            inter,
            gate_cap,
            up_cap,
            &mut act_dram,
            &mut ref_out,
        );
        run_fused(
            &sums_g,
            &sums_u,
            &ids,
            &experts,
            inter,
            gate_cap,
            up_cap,
            true,
            &mut fused_out,
        );
        assert_eq!(ref_out, fused_out);
    }
}
