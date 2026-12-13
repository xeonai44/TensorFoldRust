//! The opt-in ANE share's pack and merge as declared arithmetic:
//! geometries, fixtures, references and planted controls.
//!
//! Port of `zig/src/families/flashnext/ane_contract_math.zig` (249
//! lines). Every deterministic value is exact: the bf16/fp16 bit
//! conversions, the edge and non-finite fixture tables, the merge's
//! output interval, and the planted-control source edits.
//!
//! One deliberate divergence, recorded rather than hidden: the fixture's
//! *random* values come from the port's own deterministic generator
//! (SplitMix64 uniforms, a Box-Muller normal), not Zig's
//! `std.Random.DefaultPrng` stream. The port's machine has no Zig
//! toolchain to read `std.Random.floatNorm` from, and the fixtures feed
//! interval and tolerance comparisons (the merge's values against
//! [`merge_range`], the identical variant against the stock activation),
//! never value equality against a stored oracle. The edges, non-finite
//! entries and masks are exact either way.

use crate::prompt::PMAX;
use crate::shape::{FLASHNEXT_125B, QWEN4_35B};

/// Rows a slice (the share's program width); a prompt chunk runs
/// ceil(rows / 128) slices.
pub const WIDTH: usize = 128;

/// The prompt buffers' rows bound a chunk: 64 slices of 128.
pub const MAX_ROWS: usize = PMAX;

/// A share's two directions (upstream ane_contract_math.zig:10 Kind).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Pack,
    Merge,
}

/// A planted fault and the gate it must turn red: NaN flushed (1), an
/// input written (2), the partial slice's pad (3) (upstream
/// ane_contract_math.zig:12 Control).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Control {
    Production,
    Nan,
    Input,
    Tail,
}

/// An admitted shape: hidden H (the pack's plane height), the shared
/// width LD (the merge's row stride), ANE columns C (upstream
/// ane_contract_math.zig:15 Geometry).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Geometry {
    pub name: &'static str,
    pub hidden: usize,
    pub shared: usize,
    pub columns: usize,
}

pub const GEOMETRIES: [Geometry; 2] = [
    Geometry {
        name: "125B",
        hidden: FLASHNEXT_125B.hidden,
        shared: FLASHNEXT_125B.shared_width,
        columns: 384,
    },
    Geometry {
        name: "35B",
        hidden: QWEN4_35B.hidden,
        shared: QWEN4_35B.shared_width,
        columns: 256,
    },
];

/// One walk's shape: a share's kind, a geometry, and whether the merge's
/// inputs are bf16-exact (the identical variant).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Variant {
    pub kind: Kind,
    pub geometry: Geometry,
    pub identical: bool,
}

impl Variant {
    const fn new(kind: Kind, geometry: Geometry) -> Variant {
        Variant {
            kind,
            geometry,
            identical: false,
        }
    }
}

/// Every geometry's pack, merge and identical-merge (upstream
/// ane_contract_math.zig:23 variants).
pub const VARIANTS: [Variant; 6] = [
    Variant::new(Kind::Pack, GEOMETRIES[0]),
    Variant::new(Kind::Merge, GEOMETRIES[0]),
    Variant {
        kind: Kind::Merge,
        geometry: GEOMETRIES[0],
        identical: true,
    },
    Variant::new(Kind::Pack, GEOMETRIES[1]),
    Variant::new(Kind::Merge, GEOMETRIES[1]),
    Variant {
        kind: Kind::Merge,
        geometry: GEOMETRIES[1],
        identical: true,
    },
];

pub const REPLACED_TEXT: &str =
    "pf_act (the stock shared-expert activation) on the same bf16 gate and up";

/// The controls a variant runs: the planted four, or production alone for
/// the identical variant (upstream controlsOf).
pub fn controls_of(v: Variant) -> &'static [Control] {
    if v.identical {
        &[Control::Production]
    } else {
        &[
            Control::Production,
            Control::Nan,
            Control::Input,
            Control::Tail,
        ]
    }
}

/// The kernel a share's kind runs (upstream ane_contract_math.zig:34
/// function).
pub fn function(kind: Kind) -> &'static str {
    match kind {
        Kind::Pack => "fnext_ane_pack",
        Kind::Merge => "fnext_ane_merge",
    }
}

/// The walk's display name (upstream ane_contract_math.zig:38 label).
pub fn label(v: Variant, control: Control) -> String {
    let g = v.geometry;
    let tail = if v.identical {
        " identical inputs vs pf_act"
    } else {
        ""
    };
    format!(
        "{}flashnext ane {} {} H{} LD{} C{}{}{}{}",
        if control == Control::Production {
            ""
        } else {
            "control: "
        },
        function(v.kind),
        g.name,
        g.hidden,
        g.shared,
        g.columns,
        tail,
        if control == Control::Production {
            ""
        } else {
            " planted "
        },
        if control == Control::Production {
            String::new()
        } else {
            format!("{control:?}").to_lowercase()
        }
    )
}

/// The fixture's deterministic random source (see the module note: not
/// Zig's exact stream).
pub struct Rng {
    state: u64,
}

impl Rng {
    pub fn new(seed: u64) -> Rng {
        Rng { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        // SplitMix64
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// A uniform f32 in [0, 1) (24 random bits).
    pub fn float(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / (1u64 << 24) as f32
    }

    /// A uniform index below `n`.
    pub fn uint_less_than(&mut self, n: usize) -> usize {
        (self.next_u64() % n as u64) as usize
    }

    /// A standard normal f32 (Box-Muller; the module note).
    pub fn float_norm(&mut self) -> f32 {
        let u1 = self.float().max(f32::EPSILON);
        let u2 = self.float();
        (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
    }
}

/// n × 2^e (e in -10..10) away from fp16 subnormals: the cases assert
/// normal-range conversions only (upstream ane_contract_math.zig:45
/// normal).
fn normal(rng: &mut Rng, scale: f32) -> f32 {
    let steps = [2f32.powi(-10), 2f32.powi(-4), 1.0, 2f32.powi(4), 2f32.powi(10)];
    let v = rng.float_norm()
        * scale
        * steps[rng.uint_less_than(if scale > 1.0 { 3 } else { steps.len() })];
    if v.abs() < 2f32.powi(-14) {
        v.signum() * 2f32.powi(-14)
    } else {
        v
    }
}

/// bf16 bits, round to nearest even (upstream ane_contract_math.zig:51
/// bfBits).
pub fn bf_bits(v: f32) -> u16 {
    let u = v.to_bits();
    if v.is_nan() {
        return ((u >> 16) | 0x40) as u16;
    }
    ((u + 0x7fff + ((u >> 16) & 1)) >> 16) as u16
}

pub fn bf_value(h: u16) -> f32 {
    f32::from_bits((h as u32) << 16)
}

/// x rounded to bf16 as the kernels' fp32-to-bfloat conversions do
/// (nearest even).
pub fn bf(x: f64) -> f64 {
    bf_value(bf_bits(x as f32)) as f64
}

/// The fp16 bit pattern's value (upstream ane_contract_math.zig:66
/// halfValue; the port writes the IEEE half decode out since `f16` is
/// unstable).
pub fn half_value(h: u16) -> f32 {
    let sign = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
    let exp = ((h >> 10) & 0x1F) as i32;
    let frac = (h & 0x03FF) as f32 / 1024.0;
    if exp == 0 {
        sign * frac * (2.0f32).powi(-14)
    } else if exp == 31 {
        if frac != 0.0 {
            f32::NAN
        } else {
            f32::INFINITY * sign
        }
    } else {
        sign * (frac + 1.0) * (2.0f32).powi(exp - 15)
    }
}

/// f32 to fp16 bits, one round to nearest even (upstream's
/// `@floatCast(f16)`).
fn half_bits(v: f32) -> u16 {
    if v.is_nan() {
        return 0x7E00;
    }
    let sign = if v.is_sign_negative() { 0x8000u32 } else { 0 };
    let a = v.abs();
    if a >= 65520.0 {
        return (sign | 0x7C00) as u16;
    }
    if a < 6.1035156e-5 {
        let scaled = (a * (2f32).powi(24)).round(); // the subnormal spacing, 2^-24
        return (sign | (scaled as u32).min(0x03FF)) as u16;
    }
    let bits = a.to_bits();
    let exp = ((bits >> 23) & 0xFF) as i32 - 127;
    let frac = bits & 0x007F_FFFF;
    let mut h_exp = ((exp + 15) as u32) << 10;
    let mut h_frac = frac >> 13;
    let rem = frac & 0x1FFF;
    if rem > 0x1000 || (rem == 0x1000 && h_frac & 1 == 1) {
        h_frac += 1;
        if h_frac > 0x3FF {
            h_frac = 0;
            h_exp += 1 << 10;
        }
    }
    (sign | h_exp | h_frac) as u16
}

/// fp32 results under 2^-126 may flush to zero on the GPU: such an
/// endpoint widens to include zero (upstream ane_contract_math.zig:75
/// flush).
fn flush(v: [f64; 2]) -> [f64; 2] {
    [
        if v[0].abs() < 2f64.powi(-126) { v[0].min(0.0) } else { v[0] },
        if v[1].abs() < 2f64.powi(-126) { v[1].max(0.0) } else { v[1] },
    ]
}

/// The merge's output interval: fast exp (40 + 2|x| ulps), add, fast
/// division (2.5 ulps), bf16, exact product, bf16 (upstream
/// ane_contract_math.zig:80 mergeRange).
pub fn merge_range(g: f64, u: f64) -> [f64; 2] {
    let e = (-g).exp();
    let ee = (40.0 + 2.0 * g.abs()) * 2f64.powi(-23);
    let mut q = [f64::INFINITY, f64::NEG_INFINITY];
    for den in [(1.0 + e * (1.0 - ee)) * (1.0 - 2f64.powi(-24)), (1.0 + e * (1.0 + ee)) * (1.0 + 2f64.powi(-24))] {
        for k in [1.0 - 2.5 * 2f64.powi(-23), 1.0 + 2.5 * 2f64.powi(-23)] {
            q = [q[0].min(g / den * k), q[1].max(g / den * k)];
        }
    }
    if g < -80.0 {
        // fp32 exp overflows near 88.7: the quotient may be -0
        q = [q[0].min(0.0), q[1].max(0.0)];
    }
    let q = flush(q);
    let s = [bf(q[0]), bf(q[1])];
    let p = flush([s[0].min(s[1]) * u - 2f64.powi(-149), s[0].max(s[1]) * u + 2f64.powi(-149)]);
    [bf(p[0]), bf(p[1])]
}

struct Edit {
    from: &'static str,
    to: &'static str,
}

const PACK_LINE: &str = ": float16_t(0.0h);";
const MERGE_UP: &str = "const float u = float(bfloat16_t(PLANES[(uint(C) + i) * 128 + m]));";

fn edits(kind: Kind, control: Control) -> &'static [Edit] {
    use Control::*;
    use Kind::*;
    match (kind, control) {
        (Pack, Production) => &[],
        (Pack, Nan) => &[Edit {
            from: "float16_t(float(X[size_t(r) * H + k]))",
            to: "float16_t(metal::isnan(float(X[size_t(r) * H + k])) ? 0.0f : float(X[size_t(r) * H + k]))",
        }],
        (Pack, Input) => &[
            Edit {
                from: "const device bfloat16_t* X [[buffer(0)]]",
                to: "device bfloat16_t* X [[buffer(0)]]",
            },
            Edit {
                from: PACK_LINE,
                to: ": float16_t(0.0h);\n  if (k < H && r < bound) X[size_t(r) * H + k] = bfloat16_t(0.0f);",
            },
        ],
        (Pack, Tail) => &[Edit {
            from: PACK_LINE,
            to: ": float16_t(1.0h);",
        }],
        (Merge, Production) => &[],
        (Merge, Nan) => &[Edit {
            from: "const float g = float(bfloat16_t(PLANES[i * 128 + m]));",
            to: "const float g = metal::isnan(float(PLANES[i * 128 + m])) ? 0.0f : float(bfloat16_t(PLANES[i * 128 + m]));",
        }],
        (Merge, Input) => &[
            Edit {
                from: "const device float16_t* PLANES [[buffer(0)]]",
                to: "device float16_t* PLANES [[buffer(0)]]",
            },
            Edit {
                from: MERGE_UP,
                to: "const float u = float(bfloat16_t(PLANES[(uint(C) + i) * 128 + m]));\n  PLANES[i * 128 + m] = float16_t(0.0h);",
            },
        ],
        (Merge, Tail) => &[Edit {
            from: "if (i >= uint(C) || r >= bound) return;",
            to: "if (i >= uint(C)) return;",
        }],
    }
}

/// The shipped source with one control planted; each edit must match
/// exactly once or the control proves nothing (upstream
/// ane_contract_math.zig:114 source).
pub fn source(text: &str, kind: Kind, control: Control) -> Result<String, &'static str> {
    let mut out = text.to_string();
    for e in edits(kind, control) {
        if out.matches(e.from).count() != 1 {
            return Err("ControlNotPlanted");
        }
        out = out.replacen(e.from, e.to, 1);
    }
    Ok(out)
}

fn once(text: &str, needle: &str) -> Result<usize, &'static str> {
    if text.matches(needle).count() != 1 {
        return Err("NoActSource");
    }
    Ok(text.find(needle).unwrap())
}

/// pf_act and its pf_bsilu cut from the stock prompt library, compiled
/// alone as the identical-input baseline (upstream
/// ane_contract_math.zig:132 actSource).
pub fn act_source(prompt: &str) -> Result<String, &'static str> {
    let silu = once(prompt, "inline float pf_bsilu(")?;
    let silu_end = prompt[silu..]
        .find('\n')
        .map(|n| silu + n)
        .ok_or("NoActSource")?;
    let act = once(prompt, "[[kernel]] void pf_act(")?;
    let act_end = prompt[act..].find("\n}\n").map(|n| act + n).ok_or("NoActSource")?;
    Ok(format!(
        "#include <metal_stdlib>\nusing namespace metal;\n{}\n{}",
        &prompt[silu..silu_end],
        &prompt[act..act_end + 3]
    ))
}

/// One call's inputs: x bf16 `[rows]``[H]` (pack); fp16 planes `[slices]``[2C]``[128]`
/// and ACT's prior bf16 `[slices*128]``[LD]` (upstream ane_contract_math.zig:141
/// Fixture).
#[derive(Clone, Debug)]
pub struct Fixture {
    pub variant: Variant,
    pub rows: usize,
    pub used: usize,
    pub x: Vec<u16>,
    pub planes: Vec<u16>,
    pub act: Vec<u16>,
}

impl Fixture {
    pub fn init(v: Variant, rows: usize, nonfinite: bool, seed: u64) -> Fixture {
        let mut rng = Rng::new(seed);
        let geo = v.geometry;
        let c = geo.columns;
        let used = rows.div_ceil(WIDTH);
        let mut f = Fixture {
            variant: v,
            rows,
            used,
            x: Vec::new(),
            planes: Vec::new(),
            act: Vec::new(),
        };
        if v.kind == Kind::Pack {
            f.x = (0..rows * geo.hidden)
                .map(|_| bf_bits(normal(&mut rng, 1.0)))
                .collect();
            // 65280 (fp16-exact), 65536 and -65536 (past fp16's 65504: Inf),
            // 2^-14 (fp16's least normal), -0, +0
            f.x[0..6].copy_from_slice(&[0x477f, 0x4780, 0xc780, 0x3880, 0x8000, 0x0000]);
            if nonfinite {
                f.x[6..9].copy_from_slice(&[0x7fc0, 0x7f80, 0xff80]);
            }
            return f;
        }
        f.planes = (0..f.used * 2 * c * WIDTH)
            .map(|i| {
                let val = normal(&mut rng, if i / WIDTH % (2 * c) < c { 4.0 } else { 2.0 });
                half_bits(if v.identical {
                    bf_value(bf_bits(val))
                } else {
                    val
                })
            })
            .collect();
        // 65280 (bf16-exact) or fp16's largest, 65504
        let top: u16 = if v.identical { 0x7bf8 } else { 0x7bff };
        // (gate, up): top x 2^-10, -top x 1, -100 x 1, 20 x -3, 2^-14 x 2^-14
        let edges: [[u16; 2]; 5] = [
            [top, 0x1400],
            [top | 0x8000, 0x3c00],
            [0xd640, 0x3c00],
            [0x4d00, 0xc200],
            [0x0400, 0x0400],
        ];
        // NaN gate, +Inf gate, -Inf gate (NaN), Inf up, 0 x Inf (NaN), NaN up
        let bad: [[u16; 2]; 6] = [
            [0x7e00, 0x3c00],
            [0x7c00, 0x3c00],
            [0xfc00, 0x3c00],
            [0x3c00, 0x7c00],
            [0x0000, 0x7c00],
            [0x3c00, 0x7e00],
        ];
        for i in 0..edges.len() + bad.len() {
            if i < edges.len() || nonfinite {
                let e = if i < edges.len() { edges[i] } else { bad[i - edges.len()] };
                f.planes[i * WIDTH] = e[0];
                f.planes[(c + i) * WIDTH] = e[1];
            }
        }
        f.act = (0..f.used * WIDTH * geo.shared)
            .map(|i| {
                if i / geo.shared < rows && i % geo.shared < c {
                    0xffff
                } else {
                    bf_bits(normal(&mut rng, 1.0))
                }
            })
            .collect();
        f
    }

    pub fn count(&self) -> usize {
        let geo = self.variant.geometry;
        self.used
            * WIDTH
            * if self.variant.kind == Kind::Pack {
                geo.hidden
            } else {
                geo.shared
            }
    }

    /// Row r's merge operands at column i: the fp16 gate and up rounded to
    /// bf16, as the merge reads them (upstream ane_contract_math.zig:190
    /// operands).
    pub fn operands(&self, r: usize, i: usize) -> [f64; 2] {
        let c = self.variant.geometry.columns;
        let at = r / WIDTH * 2 * c * WIDTH + r % WIDTH;
        [
            bf(half_value(self.planes[at + i * WIDTH]) as f64),
            bf(half_value(self.planes[at + (c + i) * WIDTH]) as f64),
        ]
    }

    fn written(&self, idx: usize) -> Option<[usize; 2]> {
        let geo = self.variant.geometry;
        let r = idx / geo.shared;
        if r < self.rows && idx % geo.shared < geo.columns {
            Some([r, idx % geo.shared])
        } else {
            None
        }
    }

    fn expected(&self, idx: usize) -> f64 {
        let h = self.variant.geometry.hidden;
        if self.variant.kind == Kind::Pack {
            let r = idx / (h * WIDTH) * WIDTH + idx % WIDTH;
            return if r < self.rows {
                half_value(half_bits(bf_value(self.x[r * h + idx / WIDTH % h]))) as f64
            } else {
                0.0
            };
        }
        let Some(at) = self.written(idx) else {
            return bf_value(self.act[idx]) as f64;
        };
        let gu = self.operands(at[0], at[1]);
        bf(bf(gu[0] / (1.0 + (-gu[0]).exp())) * gu[1])
    }

    pub fn reference(&self, want: &mut [f64], mag: &mut [f64]) {
        for (idx, (w, m)) in want.iter_mut().zip(mag.iter_mut()).enumerate() {
            *w = self.expected(idx);
            *m = w.abs();
        }
    }

    /// The pack and every byte the merge must keep are exact; a merged
    /// value may sit anywhere in its interval (upstream
    /// ane_contract_math.zig:221 allowance).
    pub fn allowance(&self, want: &[f64], allow: &mut [f64]) {
        for (idx, l) in allow.iter_mut().enumerate() {
            let at = if self.variant.kind == Kind::Merge {
                self.written(idx)
            } else {
                None
            };
            let Some(at) = at else {
                *l = 0.0;
                continue;
            };
            let gu = self.operands(at[0], at[1]);
            let range = merge_range(gu[0], gu[1]);
            *l = (range[1] - want[idx]).max(want[idx] - range[0]);
        }
    }

    /// pf_act's operands for the identical-input baseline: bf16 gate and
    /// up `[rows]``[C]` (upstream ane_contract_math.zig:234 actInputs).
    pub fn act_inputs(&self, gate: &mut [u16], up: &mut [u16]) {
        let c = self.variant.geometry.columns;
        for r in 0..self.rows {
            for i in 0..c {
                let gu = self.operands(r, i);
                gate[r * c + i] = bf_bits(gu[0] as f32);
                up[r * c + i] = bf_bits(gu[1] as f32);
            }
        }
    }

    /// The merge's expected ACT: its prior bytes with pf_act's `[rows]``[C]`
    /// values in columns [0, C) (upstream ane_contract_math.zig:244
    /// image).
    pub fn image(&self, act: &[u16], out: &mut [u16]) {
        let geo = self.variant.geometry;
        out.copy_from_slice(&self.act);
        for r in 0..self.rows {
            out[r * geo.shared..][..geo.columns]
                .copy_from_slice(&act[r * geo.columns..][..geo.columns]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_bit_conversions_round_as_the_kernels_do() {
        // bf16: nearest even, NaN quieted; fp16: the same, with the
        // subnormal and overflow edges
        assert_eq!(bf_bits(1.0), 0x3F80);
        assert_eq!(bf_value(0x3F80), 1.0);
        assert_eq!(bf_bits(65280.0), 0x477F); // fp16-exact
        assert_eq!(bf_bits(65536.0), 0x4780); // past fp16's 65504
        assert_eq!(bf_bits(-65536.0), 0xC780);
        assert_eq!(bf_bits(f32::NAN) & 0x7FC0, 0x7FC0);
        assert_eq!(half_bits(1.0), 0x3C00);
        assert_eq!(half_value(0x3C00), 1.0);
        assert_eq!(half_bits(65504.0), 0x7BFF); // fp16's largest
        assert_eq!(half_bits(65536.0), 0x7C00); // Inf
        assert_eq!(half_bits(2f32.powi(-14)), 0x0400); // fp16's least normal
        assert_eq!(half_value(0x0400), 2f32.powi(-14));
        assert_eq!(half_bits(2f32.powi(-24)), 0x0001); // the least subnormal
        assert_eq!(half_value(0x0001) as f64, 2f64.powi(-24));
        assert_eq!(half_bits(-0.0), 0x8000);
        // bf is the round-trip through bf16
        assert_eq!(bf(1.5), 1.5);
        assert_eq!(bf(0.1), bf_value(bf_bits(0.1f32)) as f64);
    }

    #[test]
    fn the_merge_interval_brackets_the_exact_quotient() {
        // the exact bf(sum) bf(u/(1+e^-g)) u sits inside the interval
        for (g, u) in [(2.0f64, 3.0f64), (-5.0, 0.25), (0.5, 1.0), (-100.0, 1.0)] {
            let [lo, hi] = merge_range(g, u);
            let exact = bf(bf(g / (1.0 + (-g).exp())) * u);
            if g > -80.0 {
                assert!(lo <= exact && exact <= hi, "g {g} u {u}: {exact} in [{lo}, {hi}]");
            } else {
                // the exp overflow region widens to zero
                assert!(lo <= 0.0 && 0.0 <= hi);
            }
        }
    }

    #[test]
    fn the_planted_controls_edit_the_shipped_source_exactly_once() {
        // the edits table: each control's marker matches once in a
        // synthetic source carrying the production lines
        let pack = "float16_t(float(X[size_t(r) * H + k]))\nconst device bfloat16_t* X [[buffer(0)]]\n: float16_t(0.0h);";
        assert!(source(pack, Kind::Pack, Control::Production).is_ok());
        let planted = source(pack, Kind::Pack, Control::Nan).unwrap();
        assert!(planted.contains("metal::isnan"));
        // a marker that does not match exactly once proves nothing
        assert_eq!(source("nothing", Kind::Pack, Control::Nan), Err("ControlNotPlanted"));
        // the labels name the planted control
        let g = GEOMETRIES[0];
        assert_eq!(
            label(VARIANTS[0], Control::Production),
            format!("flashnext ane fnext_ane_pack {} H{} LD{} C{}", g.name, g.hidden, g.shared, g.columns)
        );
        assert!(label(VARIANTS[0], Control::Nan).starts_with("control: "));
        assert!(label(VARIANTS[0], Control::Nan).ends_with("planted nan"));
        assert!(label(VARIANTS[2], Control::Production).contains("identical inputs vs pf_act"));
        assert_eq!(controls_of(VARIANTS[2]), &[Control::Production]);
        assert_eq!(controls_of(VARIANTS[0]).len(), 4);
    }

    #[test]
    fn the_fixtures_are_deterministic_and_counted_by_their_kind() {
        // the same seed gives the same bytes; the count is the kind's span
        let v = VARIANTS[0];
        let a = Fixture::init(v, 16, false, 7);
        let b = Fixture::init(v, 16, false, 7);
        assert_eq!(a.x, b.x);
        assert_eq!(a.count(), a.used * WIDTH * v.geometry.hidden);
        // the pack's first six words are the pinned edge table
        assert_eq!(&a.x[..6], &[0x477f, 0x4780, 0xc780, 0x3880, 0x8000, 0x0000]);
        let nonfinite = Fixture::init(v, 16, true, 7);
        assert_eq!(&nonfinite.x[6..9], &[0x7fc0, 0x7f80, 0xff80]);
        // the merge's count is its shared span; its reference and
        // allowance line up with the interval
        let mv = VARIANTS[1];
        let f = Fixture::init(mv, 16, false, 9);
        assert_eq!(f.count(), f.used * WIDTH * mv.geometry.shared);
        let mut want = vec![0f64; f.count()];
        let mut mag = vec![0f64; want.len()];
        f.reference(&mut want, &mut mag);
        assert_eq!(mag, want.iter().map(|w| w.abs()).collect::<Vec<_>>());
        let mut allow = vec![0f64; want.len()];
        f.allowance(&want, &mut allow);
        let mut gate = vec![0u16; f.rows * mv.geometry.columns];
        let mut up = vec![0u16; gate.len()];
        f.act_inputs(&mut gate, &mut up);
        let mut image = vec![0u16; f.act.len()];
        f.image(&gate, &mut image);
        assert_eq!(&image[..mv.geometry.columns], &gate[..mv.geometry.columns]);
    }
}
