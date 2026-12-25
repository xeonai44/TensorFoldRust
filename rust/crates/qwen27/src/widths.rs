//! Affine widths of the modules the engine loads, admitted against the projection kernels this chip runs.
//!
//! Port of `zig/src/families/qwen27/widths.zig` (199 lines). `resolve` and
//! the non-looped `resolveModel`/BF16 fallback are ported; the looped AWQ
//! branch (`core.sensenova_loop.awq`) is not present in this crate and is
//! refused as [`Error::UnsupportedLoopedWidths`].

use tensorfold_core::wyhash::Wyhash;

use crate::affine;
use crate::config::{self, Config};

/// Affine or native/AWQ width of one module.
///
/// Upstream: `widths.zig:8  pub const Kind`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Kind {
    #[default]
    Affine,
    Bf16,
    Awq,
}

impl Kind {
    pub fn backing(self) -> u8 {
        match self {
            Kind::Affine => 0,
            Kind::Bf16 => 1,
            Kind::Awq => 2,
        }
    }
}

/// Upstream: `widths.zig:9  pub const Width`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Width {
    pub bits: u8,
    pub group: u16,
    pub kind: Kind,
}

impl Default for Width {
    fn default() -> Width {
        UNIFORM
    }
}

impl Width {
    pub fn new(bits: u8, group: u16, kind: Kind) -> Width {
        Width { bits, group, kind }
    }
}

/// The qualified format: today's kernels and launches, unchanged.
pub const UNIFORM: Width = Width {
    bits: 4,
    group: 64,
    kind: Kind::Affine,
};

/// Upstream: `widths.zig:13  pub fn isUniform`.
pub fn is_uniform(w: Width) -> bool {
    w.kind == Kind::Affine && w.bits == UNIFORM.bits && w.group == UNIFORM.group
}

/// A layer's projections; a layer stores entries for both mixers and uses those of its kind.
///
/// Upstream: `widths.zig:19  pub const Member`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub enum Member {
    Gate = 0,
    Up = 1,
    Down = 2,
    Qkv = 3,
    Z = 4,
    B = 5,
    A = 6,
    Out = 7,
    Q = 8,
    K = 9,
    V = 10,
    O = 11,
    Router = 12,
    SharedGate = 13,
    Egate = 14,
    Eup = 15,
    Edown = 16,
}

pub const MEMBERS: usize = Member::Edown as usize + 1;
/// The routed block's members: the router, the shared expert's gate and the stacked experts.
pub const ROUTED: [Member; 5] = [
    Member::Router,
    Member::SharedGate,
    Member::Egate,
    Member::Eup,
    Member::Edown,
];
/// The widths the kernel contract checks the routed block's kernels at, in groups of `routed_group`.
pub const ROUTED_BITS: [u8; 2] = [4, 8];
pub const ROUTED_GROUP: u16 = 64;

/// A member's module under its layer; with experts, `gate`, `up` and `down` are the shared expert's.
///
/// Upstream: `widths.zig:25  pub fn leaf`.
pub fn leaf(c: &Config, m: Member) -> &'static str {
    let moe = c.experts > 0;
    match m {
        Member::Gate => {
            if moe {
                "mlp.shared_expert.gate_proj"
            } else {
                "mlp.gate_proj"
            }
        }
        Member::Up => {
            if moe {
                "mlp.shared_expert.up_proj"
            } else {
                "mlp.up_proj"
            }
        }
        Member::Down => {
            if moe {
                "mlp.shared_expert.down_proj"
            } else {
                "mlp.down_proj"
            }
        }
        Member::Router => "mlp.gate",
        Member::SharedGate => "mlp.shared_expert_gate",
        Member::Egate => "mlp.switch_mlp.gate_proj",
        Member::Eup => "mlp.switch_mlp.up_proj",
        Member::Edown => "mlp.switch_mlp.down_proj",
        Member::Qkv => "linear_attn.in_proj_qkv",
        Member::Z => "linear_attn.in_proj_z",
        Member::B => "linear_attn.in_proj_b",
        Member::A => "linear_attn.in_proj_a",
        Member::Out => "linear_attn.out_proj",
        Member::Q => "self_attn.q_proj",
        Member::K => "self_attn.k_proj",
        Member::V => "self_attn.v_proj",
        Member::O => "self_attn.o_proj",
    }
}

/// Output rows and input width of a member (one expert's, for the stacked experts).
///
/// Upstream: `widths.zig:50  pub fn shape`.
pub fn shape(c: &Config, m: Member) -> [usize; 2] {
    match m {
        Member::Gate | Member::Up => [c.intermediate, c.hidden],
        Member::Down => [c.hidden, c.intermediate],
        Member::Router => [c.experts, c.hidden],
        Member::SharedGate => [1, c.hidden],
        Member::Egate | Member::Eup => [c.moe_intermediate, c.hidden],
        Member::Edown => [c.hidden, c.moe_intermediate],
        Member::Qkv => [c.gdn_qkv_dim(), c.hidden],
        Member::Z => [c.gdn_value_dim(), c.hidden],
        Member::B | Member::A => [c.v_heads, c.hidden],
        Member::Out => [c.hidden, c.gdn_value_dim()],
        Member::Q => [c.q_dim(), c.hidden],
        Member::K | Member::V => [c.kv_dim(), c.hidden],
        Member::O => [c.hidden, c.heads * c.head_dim],
    }
}

/// The device matrices of a layer: members fused into one output, in output-row order.
///
/// Upstream: `widths.zig:73  pub fn stacks`.
pub fn stacks(kind: config::Kind) -> &'static [&'static [Member]] {
    const LINEAR: &[&[Member]] = &[
        &[Member::Gate, Member::Up],
        &[Member::Down],
        &[Member::Qkv],
        &[Member::Z, Member::B, Member::A],
        &[Member::Out],
    ];
    const ATTENTION: &[&[Member]] = &[
        &[Member::Gate, Member::Up],
        &[Member::Down],
        &[Member::Q],
        &[Member::K, Member::V],
        &[Member::O],
    ];
    match kind {
        config::Kind::Linear => LINEAR,
        config::Kind::Attention => ATTENTION,
    }
}

/// A stack's products as [first, count]: one for a stack of one width, else one a member, as the reference runs them.
///
/// Upstream: `widths.zig:81  pub fn runs`.
pub fn runs(ws: &[Width], out: &mut [[usize; 2]]) -> Vec<[usize; 2]> {
    if ws[1..].iter().any(|w| *w != ws[0]) {
        let v: Vec<[usize; 2]> = (0..ws.len()).map(|i| [i, 1]).collect();
        out[..ws.len()].copy_from_slice(&v);
        return v;
    }
    out[0] = [0, ws.len()];
    vec![out[0]]
}

/// The widths' refusals (widths.zig's error names plus affine's).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    MissingAffineFormat,
    UnsupportedLoopedWidths,
    BadConfig,
    UnqualifiedQwenFormat,
    NotAffine,
    BadAffine,
    ConflictingAliases,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::MissingAffineFormat => "MissingAffineFormat",
            Error::UnsupportedLoopedWidths => "UnsupportedLoopedWidths",
            Error::BadConfig => "BadConfig",
            Error::UnqualifiedQwenFormat => "UnqualifiedQwenFormat",
            Error::NotAffine => "NotAffine",
            Error::BadAffine => "BadAffine",
            Error::ConflictingAliases => "ConflictingAliases",
        })
    }
}

impl std::error::Error for Error {}

impl From<affine::Error> for Error {
    fn from(e: affine::Error) -> Error {
        match e {
            affine::Error::BadAffine => Error::BadAffine,
            affine::Error::NotAffine => Error::NotAffine,
            affine::Error::ConflictingAliases => Error::ConflictingAliases,
        }
    }
}

/// Upstream: `widths.zig:88  pub const Widths`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Widths {
    pub layers: Vec<[Width; MEMBERS]>,
    pub embed: Width,
    pub head: Width,
}

impl Widths {
    /// Resolves only loaded modules, so draft-head (MTP) and vision overrides never decide admission.
    ///
    /// Upstream: `widths.zig:95  pub fn resolve`.
    pub fn resolve(f: &affine::Formats, c: Config) -> Result<Widths, Error> {
        if f.resolve(None)?.is_none() {
            return Err(Error::MissingAffineFormat);
        }
        let n = c.layers;
        let mut layers = vec![[UNIFORM; MEMBERS]; n];
        for (i, l) in layers.iter_mut().enumerate() {
            let k = c.kind(i);
            for stack in stacks(k) {
                for &m in *stack {
                    let name = format!("model.layers.{i}.{}", leaf(&c, m));
                    l[m as usize] = one(f, &name)?;
                }
            }
            if c.experts > 0 {
                for m in ROUTED {
                    let name = format!("model.layers.{i}.{}", leaf(&c, m));
                    l[m as usize] = one(f, &name)?;
                }
            }
        }
        let embed = if let Some(s) = f.resolve(Some("model.embed_tokens"))? {
            Width {
                bits: s.bits,
                group: s.group_size as u16,
                kind: Kind::Affine,
            }
        } else if c.looped {
            Width {
                bits: 16,
                group: 0,
                kind: Kind::Bf16,
            }
        } else {
            return Err(Error::UnqualifiedQwenFormat);
        };
        let head = if c.tied_head {
            embed
        } else {
            one(f, "lm_head")?
        };
        Ok(Widths { layers, embed, head })
    }

    /// Resolve native BF16 or AWQ w4g128 on looped models, or MLX affine everywhere else.
    ///
    /// Upstream: `widths.zig:126  pub fn resolveModel`. The looped AWQ branch
    /// needs `core.sensenova_loop.awq` (not in this crate); a looped model
    /// without quantization resolves its BF16 widths, and a looped model with
    /// AWQ refuses by name.
    pub fn resolve_model(json: &str, c: Config) -> Result<Widths, Error> {
        if !c.looped {
            let formats = affine::Formats::init(json.as_bytes())?;
            return Widths::resolve(&formats, c);
        }
        let parsed: serde_json::Value =
            serde_json::from_str(json).map_err(|_| Error::BadConfig)?;
        if !parsed.is_object() {
            return Err(Error::BadConfig);
        }
        let text = parsed
            .get("text_config")
            .and_then(|v| v.as_object())
            .unwrap_or_else(|| parsed.as_object().expect("object checked"));
        let quant = text
            .get("quantization")
            .or_else(|| text.get("quantization_config"))
            .or_else(|| parsed.get("quantization"))
            .or_else(|| parsed.get("quantization_config"));
        if quant.is_some_and(|q| q.as_object().is_some_and(|o| o.get("quant_method").is_some())) {
            // AWQ parsing lives in core's sensenova_loop module upstream.
            let is_awq = quant
                .and_then(|q| q.get("quant_method"))
                .and_then(|v| v.as_str())
                == Some("awq");
            if is_awq {
                return Err(Error::UnsupportedLoopedWidths);
            }
        }
        let formats = match affine::Formats::init(json.as_bytes()) {
            Ok(f) => f,
            Err(affine::Error::NotAffine) => return Err(Error::UnqualifiedQwenFormat),
            Err(e) => return Err(e.into()),
        };
        if formats.quant.is_some() {
            return Widths::resolve(&formats, c);
        }
        let bf16 = Width {
            bits: 16,
            group: 0,
            kind: Kind::Bf16,
        };
        Ok(Widths {
            layers: vec![[bf16; MEMBERS]; c.layers],
            embed: bf16,
            head: bf16,
        })
    }

    /// Every module 4-bit g64, for synthetic graphs.
    ///
    /// Upstream: `widths.zig:160  pub fn uniformAll`.
    pub fn uniform_all(layers: usize) -> Widths {
        Widths {
            layers: vec![[UNIFORM; MEMBERS]; layers],
            embed: UNIFORM,
            head: UNIFORM,
        }
    }

    pub fn of(&self, layer: usize, m: Member) -> Width {
        self.layers[layer][m as usize]
    }

    /// 0 when every module is 4-bit g64, else a nonzero hash of every module's width.
    ///
    /// Upstream: `widths.zig:172  pub fn tag`.
    pub fn tag(&self) -> u64 {
        let mut h = Wyhash::init(0x27);
        let mut mixed = false;
        let mut feed = |x: Width| {
            mixed = mixed || !is_uniform(x);
            if x.kind != Kind::Affine {
                h.update(&[x.kind.backing()]);
            }
            h.update(&[x.bits, x.group as u8, (x.group >> 8) as u8]);
        };
        for l in &self.layers {
            for &x in l {
                feed(x);
            }
        }
        for x in [self.embed, self.head] {
            feed(x);
        }
        if mixed { h.final_() | 1 } else { 0 }
    }
}

fn one(f: &affine::Formats, path: &str) -> Result<Width, Error> {
    let s = f.resolve(Some(path))?.ok_or(Error::UnqualifiedQwenFormat)?;
    Ok(Width {
        bits: s.bits,
        group: s.group_size as u16,
        kind: Kind::Affine,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const JSON: &str = r#"{"model_type":"qwen3_5","hidden_size":64,"intermediate_size":128,"num_hidden_layers":4,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":16,"vocab_size":96,"linear_num_key_heads":2,"linear_num_value_heads":4,"linear_key_head_dim":16,"linear_value_head_dim":16,"linear_conv_kernel_dim":4,"eos_token_id":[2,11],"quantization":{"bits":4,"group_size":32,"layers.0.linear_attn.in_proj_a":false}}"#;

    #[test]
    fn a_tied_head_takes_the_embeddings_width_not_the_format_an_lm_head_key_would_name() {
        // upstream weights_test.zig:203
        let text = r#"{"quantization":{"group_size":32,"bits":4,"model.embed_tokens":{"group_size":32,"bits":8},"lm_head":{"group_size":32,"bits":4}}}"#;
        let fmt = affine::Formats::init(text.as_bytes()).unwrap();
        let mut c = config::parse(JSON.as_bytes(), None).unwrap();
        let untied = Widths::resolve(&fmt, c.clone()).unwrap();
        assert_eq!(4, untied.head.bits);
        c.tied_head = true;
        let tied = Widths::resolve(&fmt, c).unwrap();
        assert_eq!(tied.embed, tied.head);
        assert_eq!(8, tied.head.bits);
    }

    #[test]
    fn member_leaves_shapes_stacks_runs_and_tags_follow_the_upstream_tables() {
        // port-added: covers widths.zig tables
        let c = config::parse(JSON.as_bytes(), None).unwrap();
        assert_eq!("mlp.gate_proj", leaf(&c, Member::Gate));
        assert_eq!("linear_attn.in_proj_qkv", leaf(&c, Member::Qkv));
        assert_eq!([128, 64], shape(&c, Member::Gate));
        assert_eq!([64, 128], shape(&c, Member::Down));
        assert_eq!(5, stacks(config::Kind::Linear).len());
        assert_eq!(5, stacks(config::Kind::Attention).len());
        let mut out = [[0usize; 2]; 8];
        let same = runs(&[UNIFORM, UNIFORM], &mut out);
        assert_eq!(vec![[0, 2]], same);
        let mixed = runs(
            &[
                UNIFORM,
                Width {
                    bits: 8,
                    group: 64,
                    kind: Kind::Affine,
                },
            ],
            &mut out,
        );
        assert_eq!(vec![[0, 1], [1, 1]], mixed);
        assert_eq!(0, Widths::uniform_all(2).tag());
        let mut w = Widths::uniform_all(2);
        w.embed.bits = 8;
        assert_ne!(0, w.tag());
        let bf16 = Width {
            bits: 16,
            group: 0,
            kind: Kind::Bf16,
        };
        let looped = Widths::resolve_model(r#"{"model_type":"qwen3_5"}"#, {
            let mut c = config::parse(JSON.as_bytes(), None).unwrap();
            c.looped = true;
            c
        })
        .unwrap();
        assert_eq!(bf16, looped.embed);
    }
}
