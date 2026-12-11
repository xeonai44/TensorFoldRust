//! Pure Inkling 2 Mini loop launch geometry and independent FP64 arithmetic.
//!
//! Port of `zig/src/families/inkling2/metal/loop_plan.zig` (171 lines).

pub const HIDDEN: usize = 2304;
pub const RANK: usize = 64;
pub const CORE_LAYERS: usize = 12;
pub const ROLES: usize = 4;
pub const MESSAGE_ENTRIES: usize = CORE_LAYERS * ROLES;
pub const EPS: f64 = 1e-6;
/// The message logits' scale, f32's `0x3caaaaab` widened.
pub const MESSAGE_SCALE: f64 = f32::from_bits(0x3caa_aaab) as f64;

/// Upstream: `loop_plan.zig:11  pub const RowsArgs`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RowsArgs {
    pub rows: u32,
}

/// A message tensor's role.
///
/// Upstream: `loop_plan.zig:13  pub const Role`.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    Q,
    K,
    V,
    Mlp,
}

/// The router and the loop gates take their split kernels from two rows; at
/// one row main's are faster, same bits.
///
/// Upstream: `loop_plan.zig:16  pub fn splitRows`.
pub fn split_rows(rows: usize) -> bool {
    rows >= 2
}

/// A loop kernel.
///
/// Upstream: `loop_plan.zig:19  pub const Kind`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Messages,
    Gates,
}

impl Kind {
    /// Upstream: `loop_plan.zig:23  pub fn symbol`.
    pub fn symbol(self) -> &'static str {
        match self {
            Kind::Messages => "tf_inkling2_loop_messages",
            Kind::Gates => "tf_inkling2_loop_gates",
        }
    }

    /// Upstream: `loop_plan.zig:29  pub fn label`.
    pub fn label(self) -> &'static str {
        match self {
            Kind::Messages => "metal inkling2 loop messages tf_inkling2_loop_messages",
            Kind::Gates => "metal inkling2 loop gates tf_inkling2_loop_gates",
        }
    }
}

/// One launch's matrix shape.
///
/// Upstream: `loop_plan.zig:37  pub const Call`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Call {
    pub rows: usize,
    pub n: usize,
    pub k: usize,
}

/// One launch's geometry.
///
/// Upstream: `loop_plan.zig:38  pub const Geometry`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Geometry {
    pub groups: usize,
    pub threads: u32,
    pub tg_memory: u32,
}

/// Whether a call's shape is the one the kernel takes.
///
/// Upstream: `loop_plan.zig:40  pub fn valid`.
pub fn valid(kind: Kind, c: Call) -> bool {
    if c.rows == 0 || c.rows > 256 {
        return false;
    }
    match kind {
        Kind::Messages => c.n == MESSAGE_ENTRIES * HIDDEN && c.k == HIDDEN,
        Kind::Gates => c.n == HIDDEN && c.k == RANK,
    }
}

/// The elements one launch writes.
///
/// Upstream: `loop_plan.zig:47  pub fn count`.
pub fn count(kind: Kind, c: Call) -> usize {
    match kind {
        Kind::Messages => c.rows * MESSAGE_ENTRIES * HIDDEN,
        Kind::Gates => c.rows * HIDDEN,
    }
}

/// The launch geometry.
///
/// Upstream: `loop_plan.zig:53  pub fn geometry`.
pub fn geometry(kind: Kind, c: Call) -> Geometry {
    Geometry {
        groups: match kind {
            Kind::Messages => c.rows * MESSAGE_ENTRIES,
            Kind::Gates => c.rows,
        },
        threads: 256,
        tg_memory: match kind {
            Kind::Messages => 144,
            Kind::Gates => 9552,
        },
    }
}

/// q/mlp and k/v each occupy even/odd rows of their separate 24xH tensors.
///
/// Upstream: `loop_plan.zig:67  pub fn queryRow`.
pub fn query_row(role: Role, layer: usize) -> usize {
    assert!(layer < CORE_LAYERS);
    2 * layer
        + match role {
            Role::Q | Role::K => 0,
            Role::V | Role::Mlp => 1,
        }
}

/// Whether a role reads the query/mlp tensor rather than the k/v one.
///
/// Upstream: `loop_plan.zig:74  pub fn usesQueryMessageTensor`.
pub fn uses_query_message_tensor(role: Role) -> bool {
    role == Role::Q || role == Role::Mlp
}

/// [`crate::tree_plan::round_bf16`]: the same nearest-even bf16 round upstream
/// repeats here (loop_plan.zig:79).
pub fn round_bf16(v: f64) -> f64 {
    crate::tree_plan::round_bf16(v)
}

/// The RMS normalisation scale of a hidden row.
///
/// Upstream: `loop_plan.zig:90  pub fn rmsScale`.
pub fn rms_scale(x: &[f32]) -> f64 {
    assert!(x.len() == HIDDEN);
    let mut ss: f64 = 0.0;
    for &v in x {
        let v = f64::from(v);
        ss += v * v;
    }
    1.0 / (ss / HIDDEN as f64 + EPS).sqrt()
}

/// One of the 48 messages. Banks contain their already-decoded BF16 values as
/// f32.
///
/// Upstream: `loop_plan.zig:98  pub fn message`.
pub fn message(
    bank0: &[f32],
    bank1: &[f32],
    q_mlp: &[f32],
    kv: &[f32],
    layer: usize,
    role: Role,
    out: &mut [f64],
) {
    assert!(bank0.len() == HIDDEN && bank1.len() == HIDDEN && out.len() == HIDDEN);
    assert!(q_mlp.len() == 2 * CORE_LAYERS * HIDDEN && kv.len() == q_mlp.len());
    let queries = if uses_query_message_tensor(role) {
        q_mlp
    } else {
        kv
    };
    let query = &queries[query_row(role, layer) * HIDDEN..][..HIDDEN];
    let inverse = [rms_scale(bank0), rms_scale(bank1)];
    let mut logits = [0f64; 2];
    let mut peak = f64::NEG_INFINITY;
    for s in 0..2 {
        let bank = if s == 0 { bank0 } else { bank1 };
        let mut dot: f64 = 0.0;
        for d in 0..HIDDEN {
            dot += f64::from(query[d]) * (f64::from(bank[d]) * inverse[s]);
        }
        logits[s] = dot * MESSAGE_SCALE;
        peak = peak.max(logits[s]);
    }
    let mut weights = [0f64; 2];
    let mut den: f64 = 0.0;
    for s in 0..2 {
        weights[s] = (logits[s] - peak).exp();
        den += weights[s];
    }
    for d in 0..HIDDEN {
        let beta0 = f64::from(bank0[d]) * inverse[0];
        let beta1 = f64::from(bank1[d]) * inverse[1];
        out[d] = weights[0] / den * beta0 + weights[1] / den * beta1;
    }
}

/// BF16(concat(rho(h), rho(m))) D projection and the BF16 zeta endpoint, with
/// FP64 sums.
///
/// Upstream: `loop_plan.zig:127  pub fn downProjection`.
pub fn down_projection(h: &[f32], m: &[f32], down: &[f32], zeta: &mut [f64; RANK]) {
    assert!(h.len() == HIDDEN && m.len() == HIDDEN && down.len() == RANK * 2 * HIDDEN);
    let ih = rms_scale(h);
    let im = rms_scale(m);
    let mut normalized = [0f64; 2 * HIDDEN];
    for d in 0..HIDDEN {
        normalized[d] = round_bf16(f64::from(h[d]) * ih);
        normalized[HIDDEN + d] = round_bf16(f64::from(m[d]) * im);
    }
    for (r, z) in zeta.iter_mut().enumerate() {
        let mut dot: f64 = 0.0;
        for (d, &x) in normalized.iter().enumerate() {
            dot += f64::from(down[r * 2 * HIDDEN + d]) * x;
        }
        *z = round_bf16(dot);
    }
}

/// The reference's four explicit binary32 blend nodes; FP64 carries values
/// between nodes.
///
/// Upstream: `loop_plan.zig:144  pub fn blend`.
pub fn blend(forget_value: f64, gain_value: f64, h: f64, m: f64) -> f64 {
    let f = forget_value as f32;
    let g = gain_value as f32;
    let state = h as f32;
    let message_value = m as f32;
    let keep: f32 = 1.0 - f;
    let left: f32 = keep * state;
    let right: f32 = g * message_value;
    let sum: f32 = left + right;
    f64::from(sum)
}

/// Full rank-64 gate. Matrix slices contain their exact BF16 values widened to
/// f32.
///
/// Upstream: `loop_plan.zig:157  pub fn gate`.
pub fn gate(h: &[f32], m: &[f32], down: &[f32], forget: &[f32], gain: &[f32], out: &mut [f64]) {
    assert!(h.len() == HIDDEN && m.len() == HIDDEN && out.len() == HIDDEN);
    assert!(forget.len() == HIDDEN * RANK && gain.len() == forget.len());
    let mut zeta = [0f64; RANK];
    down_projection(h, m, down, &mut zeta);
    for (d, o) in out.iter_mut().enumerate() {
        let mut fdot: f64 = 0.0;
        let mut gdot: f64 = 0.0;
        for (r, &z) in zeta.iter().enumerate() {
            fdot += f64::from(forget[d * RANK + r]) * z;
            gdot += f64::from(gain[d * RANK + r]) * z;
        }
        *o = blend(fdot.tanh(), gdot.tanh(), f64::from(h[d]), f64::from(m[d]));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream has no walks for this file; these pin the launch geometry, the
    /// row mapping, and the FP64 references.
    #[test]
    fn the_launch_geometry_follows_the_kind() {
        assert!(!split_rows(1));
        assert!(split_rows(2));
        let messages = Call {
            rows: 2,
            n: MESSAGE_ENTRIES * HIDDEN,
            k: HIDDEN,
        };
        assert!(valid(Kind::Messages, messages));
        assert_eq!(
            count(Kind::Messages, messages),
            2 * MESSAGE_ENTRIES * HIDDEN
        );
        let g = geometry(Kind::Messages, messages);
        assert_eq!(g.groups, 2 * MESSAGE_ENTRIES);
        assert_eq!((g.threads, g.tg_memory), (256, 144));
        let gates = Call {
            rows: 2,
            n: HIDDEN,
            k: RANK,
        };
        assert!(valid(Kind::Gates, gates));
        let g = geometry(Kind::Gates, gates);
        assert_eq!((g.groups, g.tg_memory), (2, 9552));
        assert!(!valid(Kind::Gates, Call { rows: 0, ..gates }));
        assert!(!valid(Kind::Gates, Call { rows: 257, ..gates }));
        assert!(!valid(Kind::Gates, Call { k: HIDDEN, ..gates }));
        assert!(Kind::Messages.label().contains(Kind::Messages.symbol()));
        assert!(Kind::Gates.label().contains(Kind::Gates.symbol()));
    }

    #[test]
    fn roles_map_to_their_tensor_rows() {
        assert_eq!(query_row(Role::Q, 0), 0);
        assert_eq!(query_row(Role::K, 0), 0);
        assert_eq!(query_row(Role::V, 0), 1);
        assert_eq!(query_row(Role::Mlp, 0), 1);
        assert_eq!(query_row(Role::Q, 3), 6);
        assert_eq!(query_row(Role::V, 3), 7);
        assert!(uses_query_message_tensor(Role::Q));
        assert!(uses_query_message_tensor(Role::Mlp));
        assert!(!uses_query_message_tensor(Role::K));
        assert!(!uses_query_message_tensor(Role::V));
    }

    #[test]
    fn the_references_are_the_fp64_arithmetic() {
        let x = vec![1.0f32; HIDDEN];
        assert!((rms_scale(&x) - 1.0 / (1.0 + EPS).sqrt()).abs() < 1e-15);

        let bank = vec![1.0f32; HIDDEN];
        let queries = vec![1.0f32; 2 * CORE_LAYERS * HIDDEN];
        let mut out = [0f64; HIDDEN];
        message(&bank, &bank, &queries, &queries, 0, Role::Q, &mut out);
        let inverse = rms_scale(&bank);
        assert!((out[0] - inverse).abs() < 1e-12);
        assert!((out[HIDDEN - 1] - inverse).abs() < 1e-12);

        assert_eq!(blend(0.5, 0.25, 0.75, 0.5), 0.5);

        let zeros = vec![0.0f32; HIDDEN];
        let down = vec![0.0f32; RANK * 2 * HIDDEN];
        let forget = vec![0.0f32; HIDDEN * RANK];
        let gain = vec![0.0f32; HIDDEN * RANK];
        let mut gated = [1f64; HIDDEN];
        gate(&zeros, &zeros, &down, &forget, &gain, &mut gated);
        assert!(gated.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn the_bf16_round_is_the_one_tree_plan_ports() {
        assert_eq!(round_bf16(1.0), crate::tree_plan::round_bf16(1.0));
        assert_eq!(round_bf16(0.1), crate::tree_plan::round_bf16(0.1));
        assert!(round_bf16(f64::NAN).is_nan());
    }
}
