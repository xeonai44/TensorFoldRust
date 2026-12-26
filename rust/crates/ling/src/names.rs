//! Ling-3.1-flash's weight map: each tensor name the config implies, by role,
//! checked against an index.
//!
//! Port of `zig/src/families/ling/names.zig` (294 lines), `names_test.zig`
//! (170 lines) and `tiny_test.zig` (110 lines).

use std::collections::HashMap;

use crate::config::{Config, Kind, Quant};

/// Every role a stored tensor can have.
///
/// Upstream: `names.zig:8  pub const Role`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Role {
    Embed,
    FinalNorm,
    LmHead,
    AttnNorm,
    MlpNorm,
    KdaQ,
    KdaK,
    KdaV,
    KdaQConv,
    KdaKConv,
    KdaVConv,
    KdaB,
    KdaF,
    KdaG,
    KdaALog,
    KdaDtBias,
    KdaONorm,
    KdaO,
    MlaQ,
    MlaQA,
    MlaQANorm,
    MlaQB,
    MlaKvA,
    MlaKvANorm,
    MlaKvB,
    MlaGate,
    MlaO,
    DenseGate,
    DenseUp,
    DenseDown,
    Router,
    RouterBias,
    ExpertGate,
    ExpertUp,
    ExpertDown,
    SharedGate,
    SharedUp,
    SharedDown,
    MtpEnorm,
    MtpHnorm,
    MtpEh,
    MtpFinalNorm,
}

/// One stored tensor: its role, layer (none for the model's own), routed
/// expert, and whether it is a scale tensor.
///
/// Upstream: `names.zig:52  pub const Tensor`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Tensor {
    pub role: Role,
    pub layer: Option<u32>,
    pub expert: Option<u32>,
    pub scale: bool,
}

impl Tensor {
    fn of(role: Role, layer: Option<u32>) -> Tensor {
        Tensor {
            role,
            layer,
            expert: None,
            scale: false,
        }
    }
}

/// Why the weight map refused a name or an index.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    NoExpert,
    DuplicateName,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::NoExpert => "NoExpert",
            Error::DuplicateName => "DuplicateName",
        })
    }
}

impl std::error::Error for Error {}

/// linear: `.weight` plus its format's side tensors; weight: `.weight`
/// only; bare: the module's own name.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Form {
    Linear,
    Weight,
    Bare,
}

#[derive(Clone, Copy, Debug)]
struct Part {
    role: Role,
    path: &'static str,
    form: Form,
}

const NORMS: [Part; 2] = [
    Part {
        role: Role::AttnNorm,
        path: "input_layernorm",
        form: Form::Weight,
    },
    Part {
        role: Role::MlpNorm,
        path: "post_attention_layernorm",
        form: Form::Weight,
    },
];

const KDA: [Part; 13] = [
    Part {
        role: Role::KdaQ,
        path: "attention.q_proj",
        form: Form::Linear,
    },
    Part {
        role: Role::KdaK,
        path: "attention.k_proj",
        form: Form::Linear,
    },
    Part {
        role: Role::KdaV,
        path: "attention.v_proj",
        form: Form::Linear,
    },
    Part {
        role: Role::KdaQConv,
        path: "attention.q_conv1d",
        form: Form::Weight,
    },
    Part {
        role: Role::KdaKConv,
        path: "attention.k_conv1d",
        form: Form::Weight,
    },
    Part {
        role: Role::KdaVConv,
        path: "attention.v_conv1d",
        form: Form::Weight,
    },
    Part {
        role: Role::KdaB,
        path: "attention.b_proj",
        form: Form::Linear,
    },
    Part {
        role: Role::KdaF,
        path: "attention.f_proj",
        form: Form::Linear,
    },
    Part {
        role: Role::KdaG,
        path: "attention.g_proj",
        form: Form::Linear,
    },
    Part {
        role: Role::KdaALog,
        path: "attention.A_log",
        form: Form::Bare,
    },
    Part {
        role: Role::KdaDtBias,
        path: "attention.dt_bias",
        form: Form::Bare,
    },
    Part {
        role: Role::KdaONorm,
        path: "attention.o_norm",
        form: Form::Weight,
    },
    Part {
        role: Role::KdaO,
        path: "attention.o_proj",
        form: Form::Linear,
    },
];

const MLA_Q_LORA: [Part; 3] = [
    Part {
        role: Role::MlaQA,
        path: "attention.q_a_proj",
        form: Form::Linear,
    },
    Part {
        role: Role::MlaQANorm,
        path: "attention.q_a_layernorm",
        form: Form::Weight,
    },
    Part {
        role: Role::MlaQB,
        path: "attention.q_b_proj",
        form: Form::Linear,
    },
];

const MLA_Q_WHOLE: [Part; 1] = [Part {
    role: Role::MlaQ,
    path: "attention.q_proj",
    form: Form::Linear,
}];

const MLA: [Part; 4] = [
    Part {
        role: Role::MlaKvA,
        path: "attention.kv_a_proj_with_mqa",
        form: Form::Linear,
    },
    Part {
        role: Role::MlaKvANorm,
        path: "attention.kv_a_layernorm",
        form: Form::Weight,
    },
    Part {
        role: Role::MlaKvB,
        path: "attention.kv_b_proj",
        form: Form::Linear,
    },
    Part {
        role: Role::MlaO,
        path: "attention.dense",
        form: Form::Linear,
    },
];

const MLA_GATE: [Part; 1] = [Part {
    role: Role::MlaGate,
    path: "attention.g_proj",
    form: Form::Linear,
}];

const DENSE: [Part; 3] = [
    Part {
        role: Role::DenseGate,
        path: "mlp.gate_proj",
        form: Form::Linear,
    },
    Part {
        role: Role::DenseUp,
        path: "mlp.up_proj",
        form: Form::Linear,
    },
    Part {
        role: Role::DenseDown,
        path: "mlp.down_proj",
        form: Form::Linear,
    },
];

const ROUTER: [Part; 1] = [Part {
    role: Role::Router,
    path: "mlp.gate",
    form: Form::Linear,
}];

const ROUTER_BIAS: [Part; 1] = [Part {
    role: Role::RouterBias,
    path: "mlp.gate.expert_bias",
    form: Form::Bare,
}];

const SHARED: [Part; 3] = [
    Part {
        role: Role::SharedGate,
        path: "mlp.shared_experts.gate_proj",
        form: Form::Linear,
    },
    Part {
        role: Role::SharedUp,
        path: "mlp.shared_experts.up_proj",
        form: Form::Linear,
    },
    Part {
        role: Role::SharedDown,
        path: "mlp.shared_experts.down_proj",
        form: Form::Linear,
    },
];

const EXPERT: [Part; 3] = [
    Part {
        role: Role::ExpertGate,
        path: "gate_proj",
        form: Form::Linear,
    },
    Part {
        role: Role::ExpertUp,
        path: "up_proj",
        form: Form::Linear,
    },
    Part {
        role: Role::ExpertDown,
        path: "down_proj",
        form: Form::Linear,
    },
];

const MTP: [Part; 4] = [
    Part {
        role: Role::MtpEnorm,
        path: "enorm",
        form: Form::Weight,
    },
    Part {
        role: Role::MtpHnorm,
        path: "hnorm",
        form: Form::Weight,
    },
    Part {
        role: Role::MtpEh,
        path: "eh_proj",
        form: Form::Linear,
    },
    Part {
        role: Role::MtpFinalNorm,
        path: "final_layernorm",
        form: Form::Weight,
    },
];

const TABLES: [&[Part]; 12] = [
    &NORMS,
    &KDA,
    &MLA_Q_LORA,
    &MLA_Q_WHOLE,
    &MLA,
    &MLA_GATE,
    &DENSE,
    &ROUTER,
    &ROUTER_BIAS,
    &SHARED,
    &EXPERT,
    &MTP,
];

/// A sink for emitted `(name, tensor)` pairs.
pub trait Sink {
    /// Receives one stored tensor name and its role.
    ///
    /// # Errors
    /// The sink's duplicate refusal when checking an index.
    fn put(&mut self, name: &str, tensor: Tensor) -> Result<(), Error>;
}

/// The part's tensors under `prefix`, handed to `sink.put`.
///
/// Upstream: `names.zig:120  fn emit`.
fn emit<S: Sink>(
    c: &Config,
    sink: &mut S,
    prefix: &str,
    p: &Part,
    t: Tensor,
    e: Error,
) -> Result<(), Error> {
    let module = format!("{prefix}{}", p.path);
    let mut u = t;
    u.role = p.role;
    match p.form {
        Form::Bare => sink.put(&module, u)?,
        Form::Weight | Form::Linear => sink.put(&format!("{module}.weight"), u)?,
    }
    if p.form != Form::Linear {
        return Ok(());
    }
    u.scale = true;
    let format = c.format(&module);
    let _ = e;
    for tail in side(format) {
        sink.put(&format!("{module}.{tail}"), u)?;
    }
    Ok(())
}

/// The tensors a linear stores beside `.weight`: FP8's block scales,
/// ModelOpt NVFP4's group, global and input scales.
///
/// Upstream: `names.zig:140  pub fn side`.
#[must_use]
pub fn side(f: Quant) -> &'static [&'static str] {
    match f {
        Quant::Bf16 => &[],
        Quant::Fp8Block128 => &["weight_scale_inv"],
        Quant::Nvfp4 => &["weight_scale", "weight_scale_2", "input_scale"],
    }
}

/// What the loader reads for a role: a linear [n, k] (`.weight` and its side
/// tensors), `values` values, a conv.
///
/// Upstream: `names.zig:149  pub const Dims`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dims {
    Linear([usize; 2]),
    Values(usize),
    Conv([usize; 3]),
}

/// The loader's shape for each role (weights.zig reads every tensor through
/// it).
///
/// Upstream: `names.zig:152  pub fn dims`.
#[must_use]
pub fn dims(c: &Config, role: Role) -> Dims {
    let d = c.hidden as usize;
    let n = c.kda_heads as usize * c.kda_dim as usize;
    let h = c.mla_heads as usize;
    match role {
        Role::Embed | Role::LmHead => Dims::Linear([c.vocab as usize, d]),
        Role::FinalNorm
        | Role::AttnNorm
        | Role::MlpNorm
        | Role::MtpEnorm
        | Role::MtpHnorm
        | Role::MtpFinalNorm => Dims::Values(d),
        Role::KdaQ | Role::KdaK | Role::KdaV | Role::KdaF | Role::KdaG => {
            Dims::Linear([n, d])
        }
        Role::KdaB => Dims::Linear([c.kda_heads as usize, d]),
        Role::KdaO => Dims::Linear([d, n]),
        Role::KdaQConv | Role::KdaKConv | Role::KdaVConv => {
            Dims::Conv([n, 1, c.conv as usize])
        }
        Role::KdaALog => Dims::Values(c.kda_heads as usize),
        Role::KdaDtBias => Dims::Values(n),
        Role::KdaONorm => Dims::Values(c.kda_dim as usize),
        Role::MlaQ => Dims::Linear([h * c.qk_dim() as usize, d]),
        Role::MlaQA => Dims::Linear([c.q_lora as usize, d]),
        Role::MlaQANorm => Dims::Values(c.q_lora as usize),
        Role::MlaQB => Dims::Linear([h * c.qk_dim() as usize, c.q_lora as usize]),
        Role::MlaKvA => Dims::Linear([(c.kv_lora + c.rope_dim) as usize, d]),
        Role::MlaKvANorm => Dims::Values(c.kv_lora as usize),
        Role::MlaKvB => Dims::Linear([
            h * (c.nope + c.v_dim) as usize,
            c.kv_lora as usize,
        ]),
        Role::MlaGate => Dims::Linear([h, d]),
        Role::MlaO => Dims::Linear([d, h * c.v_dim as usize]),
        Role::DenseGate | Role::DenseUp => Dims::Linear([c.dense_inter as usize, d]),
        Role::DenseDown => Dims::Linear([d, c.dense_inter as usize]),
        Role::Router => Dims::Linear([c.experts as usize, d]),
        Role::RouterBias => Dims::Values(c.experts as usize),
        Role::ExpertGate | Role::ExpertUp => Dims::Linear([c.moe_inter as usize, d]),
        Role::ExpertDown => Dims::Linear([d, c.moe_inter as usize]),
        Role::SharedGate | Role::SharedUp => Dims::Linear([c.shared_inter as usize, d]),
        Role::SharedDown => Dims::Linear([d, c.shared_inter as usize]),
        Role::MtpEh => Dims::Linear([d, 2 * d]),
    }
}

/// A role's value count: a linear's n k, a small tensor's values, a conv's
/// n taps.
///
/// Upstream: `names.zig:187  pub fn numel`.
#[must_use]
pub fn numel(c: &Config, role: Role) -> usize {
    match dims(c, role) {
        Dims::Linear(x) => x[0] * x[1],
        Dims::Values(x) => x,
        Dims::Conv(x) => x[0] * x[1] * x[2],
    }
}

/// Role's module in layer i (`e` for routed experts) as the map names it:
/// the name before `.weight`.
///
/// Upstream: `names.zig:196  pub fn moduleName`.
///
/// # Errors
/// [`Error::NoExpert`] for an expert role without an expert index.
pub fn module_name(i: u32, role: Role, e: Option<u32>) -> Result<String, Error> {
    match role {
        Role::Embed => return Ok("model.word_embeddings".to_owned()),
        Role::FinalNorm => return Ok("model.norm".to_owned()),
        Role::LmHead => return Ok("lm_head".to_owned()),
        Role::ExpertGate | Role::ExpertUp | Role::ExpertDown => {
            let p = EXPERT
                .iter()
                .find(|x| x.role == role)
                .expect("expert role present in table");
            return Ok(format!(
                "model.layers.{i}.mlp.experts.{}.{}",
                e.ok_or(Error::NoExpert)?,
                p.path
            ));
        }
        _ => {}
    }
    for t in TABLES {
        for p in t {
            if p.role == role {
                return Ok(format!("model.layers.{i}.{}", p.path));
            }
        }
    }
    unreachable!("every role is in a table")
}

fn emit_all<S: Sink>(
    c: &Config,
    sink: &mut S,
    prefix: &str,
    parts: &[Part],
    t: Tensor,
) -> Result<(), Error> {
    for p in parts {
        emit(c, sink, prefix, p, t, Error::NoExpert)?;
    }
    Ok(())
}

/// Layer i's tensors (an MTP layer when i >= c.layers): norms, the mixer its
/// kind names, the MLP or MoE.
///
/// Upstream: `names.zig:213  pub fn layer`.
///
/// # Errors
/// The sink's refusal.
pub fn layer<S: Sink>(c: &Config, i: u32, sink: &mut S) -> Result<(), Error> {
    let prefix = format!("model.layers.{i}.");
    let t = Tensor::of(Role::AttnNorm, Some(i));
    emit_all(c, sink, &prefix, &NORMS, t)?;
    match c.kind(i) {
        Kind::Kda => emit_all(c, sink, &prefix, &KDA, t)?,
        Kind::Mla => {
            if c.q_lora > 0 {
                emit_all(c, sink, &prefix, &MLA_Q_LORA, t)?;
            } else {
                emit_all(c, sink, &prefix, &MLA_Q_WHOLE, t)?;
            }
            emit_all(c, sink, &prefix, &MLA, t)?;
            if c.head_gate {
                emit_all(c, sink, &prefix, &MLA_GATE, t)?;
            }
        }
    }
    if !c.is_moe(i) {
        return emit_all(c, sink, &prefix, &DENSE, t);
    }
    emit_all(c, sink, &prefix, &ROUTER, t)?;
    if c.expert_bias {
        emit_all(c, sink, &prefix, &ROUTER_BIAS, t)?;
    }
    if c.shared_inter > 0 {
        emit_all(c, sink, &prefix, &SHARED, t)?;
    }
    if i >= c.layers {
        emit_all(c, sink, &prefix, &MTP, t)?;
    }
    for e in 0..c.experts {
        let ep = format!("{prefix}mlp.experts.{e}.");
        emit_all(
            c,
            sink,
            &ep,
            &EXPERT,
            Tensor {
                role: Role::ExpertGate,
                layer: Some(i),
                expert: Some(e),
                scale: false,
            },
        )?;
    }
    Ok(())
}

/// The model's own tensors: the embeddings, the final norm and, unless tied,
/// the head.
///
/// Upstream: `names.zig:243  pub fn globals`.
///
/// # Errors
/// The sink's refusal.
pub fn globals<S: Sink>(c: &Config, sink: &mut S) -> Result<(), Error> {
    emit(
        c,
        sink,
        "model.",
        &Part {
            role: Role::Embed,
            path: "word_embeddings",
            form: Form::Weight,
        },
        Tensor::of(Role::Embed, None),
        Error::NoExpert,
    )?;
    emit(
        c,
        sink,
        "model.",
        &Part {
            role: Role::FinalNorm,
            path: "norm",
            form: Form::Weight,
        },
        Tensor::of(Role::FinalNorm, None),
        Error::NoExpert,
    )?;
    if !c.tie {
        emit(
            c,
            sink,
            "",
            &Part {
                role: Role::LmHead,
                path: "lm_head",
                form: Form::Linear,
            },
            Tensor::of(Role::LmHead, None),
            Error::NoExpert,
        )?;
    }
    Ok(())
}

/// Every tensor the config implies, backbone then MTP layers.
///
/// Upstream: `names.zig:253  pub fn all`.
///
/// # Errors
/// The sink's refusal.
pub fn all<S: Sink>(c: &Config, sink: &mut S) -> Result<(), Error> {
    globals(c, sink)?;
    for i in 0..c.layers + c.mtp {
        layer(c, i, sink)?;
    }
    Ok(())
}

/// The map against an index's names: expected tensors (MTP ones counted
/// apart), missing ones and unaccounted ones.
///
/// Upstream: `names.zig:261  pub const Report`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Report {
    pub expected: usize,
    pub mtp: usize,
    pub missing: Vec<String>,
    pub unknown: Vec<String>,
}

struct Checker<'a, 'b> {
    seen: &'a mut HashMap<&'b str, bool>,
    c: &'a Config,
    r: &'a mut Report,
}

impl Sink for Checker<'_, '_> {
    fn put(&mut self, name: &str, t: Tensor) -> Result<(), Error> {
        self.r.expected += 1;
        if t.layer.is_some_and(|l| l >= self.c.layers) {
            self.r.mtp += 1;
        }
        if let Some(hit) = self.seen.get_mut(name) {
            if *hit {
                return Err(Error::DuplicateName);
            }
            *hit = true;
        } else {
            self.r.missing.push(name.to_owned());
        }
        Ok(())
    }
}

/// Every name the map expects is in `index` and every index name is one the
/// map expects.
///
/// Upstream: `names.zig:277  pub fn check`.
///
/// # Errors
/// [`Error::DuplicateName`] for a repeated index name or emitted name.
pub fn check(c: &Config, index: &[&str]) -> Result<Report, Error> {
    let mut seen: HashMap<&str, bool> = HashMap::with_capacity(index.len());
    for n in index {
        if seen.insert(n, false).is_some() {
            return Err(Error::DuplicateName);
        }
    }
    let mut r = Report::default();
    let mut checker = Checker {
        seen: &mut seen,
        c,
        r: &mut r,
    };
    all(c, &mut checker)?;
    for n in index {
        if !seen.get(n).copied().unwrap_or(false) {
            r.unknown.push((*n).to_owned());
        }
    }
    Ok(r)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{self, Why};
    use sha2::{Digest, Sha256};

    const REAL: &str = include_str!("../fixtures/config.json");
    const FOLDED: &str = include_str!("../fixtures/names.txt");
    const TINY: &str = include_str!("../fixtures/tiny_config.json");
    const TINY_FOLDED: &str = include_str!("../fixtures/tiny_names.txt");

    fn load() -> Config {
        let mut why = Why::default();
        config::parse(REAL.as_bytes(), &mut why).unwrap()
    }

    fn load_tiny() -> Config {
        let mut why = Why::default();
        config::parse(TINY.as_bytes(), &mut why).unwrap()
    }

    /// Unfold a folded fixture: each `{L}` line over its layer ranges, each
    /// `{E}` line over its expert count; the header holds count and sha256.
    ///
    /// Upstream: `names_test.zig:24  pub fn unfoldOf`.
    pub fn unfold_of(text: &str, tag: &str) -> Result<Vec<String>, &'static str> {
        let mut lines = text.split('\n').filter(|l| !l.is_empty());
        let mut head = lines.next().ok_or("BadFixture")?.split(' ').filter(|s| !s.is_empty());
        if head.next() != Some(tag) {
            return Err("BadFixture");
        }
        let count: usize = head.next().ok_or("BadFixture")?.parse().map_err(|_| "BadFixture")?;
        let digest = head.next().ok_or("BadFixture")?;
        let mut out: Vec<String> = Vec::new();
        for line in lines {
            let mut f = line.split(' ').filter(|s| !s.is_empty());
            let pat = f.next().ok_or("BadFixture")?;
            let Some(layers) = f.next() else {
                out.push(pat.to_owned());
                continue;
            };
            let experts: u32 = match f.next() {
                Some(e) => e.parse().map_err(|_| "BadFixture")?,
                None => 1,
            };
            for span in layers.split(',').filter(|s| !s.is_empty()) {
                let (lo, hi) = match span.find('-') {
                    Some(d) => (
                        span[..d].parse::<u32>().map_err(|_| "BadFixture")?,
                        span[d + 1..].parse::<u32>().map_err(|_| "BadFixture")?,
                    ),
                    None => {
                        let v = span.parse::<u32>().map_err(|_| "BadFixture")?;
                        (v, v)
                    }
                };
                for l in lo..=hi {
                    for e in 0..experts {
                        let a = pat.replace("{L}", &l.to_string());
                        out.push(a.replace("{E}", &e.to_string()));
                    }
                }
            }
        }
        out.sort();
        let mut h = Sha256::new();
        for (i, n) in out.iter().enumerate() {
            if i > 0 {
                h.update(b"\n");
            }
            h.update(n.as_bytes());
        }
        let d = h.finalize();
        let hex: String = d.iter().map(|b| format!("{b:02x}")).collect();
        if out.len() != count || hex != digest {
            return Err("FixtureNotIndex");
        }
        Ok(out)
    }

    #[derive(Default)]
    struct Count {
        n: usize,
        scales: usize,
        roles: std::collections::HashSet<Role>,
    }

    impl Sink for Count {
        fn put(&mut self, _name: &str, x: Tensor) -> Result<(), Error> {
            self.n += 1;
            self.scales += usize::from(x.scale);
            self.roles.insert(x.role);
            Ok(())
        }
    }

    fn indices(names: &[String]) -> Vec<&str> {
        names.iter().map(String::as_str).collect()
    }

    /// Mirrors `names_test.zig:76  test "the folded fixture unfolds to the index's exact name list (count and sha256 of the sorted names)"`.
    #[test]
    fn the_folded_fixture_unfolds_to_the_indexs_exact_name_list() {
        let names = unfold_of(FOLDED, "ling31-names").unwrap();
        assert_eq!(214_025, names.len());
    }

    /// Mirrors `names_test.zig:84  test "the map accounts for every index name and finds each it expects: 210,925 backbone, 3,100 MTP layer 72"`.
    #[test]
    fn the_map_accounts_for_every_index_name_and_finds_each_it_expects() {
        let c = load();
        let names = unfold_of(FOLDED, "ling31-names").unwrap();
        let r = check(&c, &indices(&names)).unwrap();
        assert_eq!(0, r.missing.len(), "missing {:?}", r.missing);
        assert_eq!(0, r.unknown.len(), "unknown {:?}", r.unknown);
        assert_eq!(214_025, r.expected);
        assert_eq!(3_100, r.mtp);
    }

    /// Mirrors `names_test.zig:97  test "per layer: KDA dense 0, KDA MoE 4, MLA MoE 7, the MTP layer 72"`.
    #[test]
    fn per_layer_kda_dense_0_kda_moe_4_mla_moe_7_the_mtp_layer_72() {
        let c = load();
        let mut k0 = Count::default();
        layer(&c, 0, &mut k0).unwrap();
        assert_eq!(2 + 13 + 6 + 6, k0.n);
        assert!(
            k0.roles.contains(&Role::KdaALog)
                && k0.roles.contains(&Role::DenseDown)
                && !k0.roles.contains(&Role::Router)
        );
        let mut k4 = Count::default();
        layer(&c, 4, &mut k4).unwrap();
        assert_eq!(2 + 19 + 1 + 1 + 6 + 512 * 6, k4.n);
        let mut k7 = Count::default();
        layer(&c, 7, &mut k7).unwrap();
        assert_eq!(2 + 3 + 2 + 4 + 3 + 1 + 2 + 6 + 512 * 6, k7.n);
        assert!(k7.roles.contains(&Role::MlaGate) && !k7.roles.contains(&Role::KdaQ));
        let mut k72 = Count::default();
        layer(&c, 72, &mut k72).unwrap();
        assert_eq!(3_100, k72.n);
        assert!(k72.roles.contains(&Role::MtpEh) && k72.roles.contains(&Role::MtpFinalNorm));
    }

    /// Mirrors `names_test.zig:119  test "a config that disagrees with the index is caught: the router taken as FP8 misses 69 scales"`.
    #[test]
    fn a_config_that_disagrees_with_the_index_is_caught() {
        let json = REAL.replacen("\"mlp.gate\",", "\"mlp.gate_x\",", 1);
        let mut why = Why::default();
        let c = config::parse(json.as_bytes(), &mut why).unwrap();
        let names = unfold_of(FOLDED, "ling31-names").unwrap();
        let r = check(&c, &indices(&names)).unwrap();
        assert_eq!(69, r.missing.len());
        assert_eq!("model.layers.4.mlp.gate.weight_scale_inv", r.missing[0]);
        assert_eq!(0, r.unknown.len());
    }

    /// Mirrors `names_test.zig:130  test "tied embeddings drop lm_head, bf16 drops every scale, no head gate drops MLA's g_proj"`.
    #[test]
    fn tied_embeddings_bf16_and_no_head_gate() {
        let mut c = load();
        c.tie = true;
        c.quant = Quant::Bf16;
        c.head_gate = false;
        let mut g = Count::default();
        globals(&c, &mut g).unwrap();
        assert_eq!(2, g.n);
        let mut k7 = Count::default();
        layer(&c, 7, &mut k7).unwrap();
        assert_eq!(0, k7.scales);
        assert!(!k7.roles.contains(&Role::MlaGate));
    }

    /// Mirrors `names_test.zig:141  test "the real index (TF_LING_INDEX=...) against the map"`.
    #[test]
    fn the_real_index_against_the_map() {
        let Ok(path) = std::env::var("TF_LING_INDEX") else {
            return;
        };
        let bytes = std::fs::read(path).unwrap();
        let doc: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        let map = doc["weight_map"].as_object().unwrap();
        if map.len() != 214_025 {
            return;
        }
        let names: Vec<&str> = map.keys().map(String::as_str).collect();
        let c = load();
        let r = check(&c, &names).unwrap();
        assert_eq!(0, r.missing.len() + r.unknown.len());
        assert_eq!(map.len(), r.expected);
    }

    /// Mirrors `names_test.zig:153  test "NVFP4 linears store weight, weight_scale, weight_scale_2 and input_scale; the module names the loader reads"`.
    #[test]
    fn nvfp4_linears_store_side_tensors_and_module_names() {
        let mut c = load();
        c.quant = Quant::Nvfp4;
        let mut k0 = Count::default();
        layer(&c, 0, &mut k0).unwrap();
        assert_eq!(2 + 13 + 6 * 3 + 3 + 3 * 3, k0.n);
        assert_eq!(
            "model.layers.4.mlp.experts.511.down_proj",
            module_name(4, Role::ExpertDown, Some(511)).unwrap()
        );
        assert_eq!(
            "model.layers.7.attention.dense",
            module_name(7, Role::MlaO, None).unwrap()
        );
        assert_eq!(
            "model.layers.0.attention.A_log",
            module_name(0, Role::KdaALog, None).unwrap()
        );
        assert_eq!(
            "model.layers.72.eh_proj",
            module_name(72, Role::MtpEh, None).unwrap()
        );
        assert_eq!("lm_head", module_name(0, Role::LmHead, None).unwrap());
    }

    fn refused_tiny(from: &str, to: &str, want: config::Error, says: &str) {
        assert_eq!(1, TINY.matches(from).count(), "anchor {from}");
        let json = TINY.replacen(from, to, 1);
        let mut why = Why::default();
        assert_eq!(
            Err(want),
            config::parse(json.as_bytes(), &mut why).map(|_| ())
        );
        assert!(why.text().contains(says), "why {:?} lacks {says:?}", why.text());
    }

    /// Mirrors `tiny_test.zig:35  test "tiny's config.json parses: 24 layers in groups of 4, 16 heads, q_lora_rank 256, 128 experts, no MTP, no limits"`.
    #[test]
    fn tinys_config_json_parses() {
        let c = load_tiny();
        assert_eq!(1536, c.hidden);
        assert_eq!(24, c.layers);
        assert_eq!(4, c.group);
        assert_eq!(1, c.dense_layers);
        assert_eq!(4608, c.dense_inter);
        assert_eq!(16, c.kda_heads);
        assert_eq!(16, c.mla_heads);
        assert_eq!(256, c.q_lora);
        assert_eq!(512, c.kv_lora);
        assert_eq!(192, c.qk_dim());
        assert!(c.head_gate);
        assert_eq!(128, c.experts);
        assert_eq!(8, c.topk);
        assert_eq!(8, c.n_group);
        assert_eq!(4, c.topk_group);
        assert_eq!(512, c.moe_inter);
        assert_eq!(512, c.shared_inter);
        assert_eq!(0, c.mtp);
        assert_eq!(Quant::Bf16, c.quant);
        for i in 0..c.layers {
            let l = c.layer_limits(i);
            assert_eq!(0.0, l.routed + l.shared + l.dense);
        }
    }

    /// Mirrors `tiny_test.zig:60  test "tiny's schedule: MLA on layers 3, 7, 11, 15, 19 and 23, KDA on the other 18, layer 0 dense, the rest MoE"`.
    #[test]
    fn tinys_schedule() {
        let c = load_tiny();
        assert_eq!(6, c.count_kind(Kind::Mla));
        assert_eq!(18, c.count_kind(Kind::Kda));
        for i in 0..c.layers {
            let mla = i % 4 == 3;
            assert_eq!(if mla { Kind::Mla } else { Kind::Kda }, c.kind(i));
            assert_eq!(i != 0, c.is_moe(i));
        }
    }

    /// Mirrors `tiny_test.zig:71  test "tiny's routing as glue.select takes it: 8 groups of 16 experts (not whole lane columns) keeping 4"`.
    #[test]
    fn tinys_routing_as_glue_select_takes_it() {
        let c = load_tiny();
        let g = c.groups();
        assert_eq!(8, g.n);
        assert_eq!(4, g.keep);
        assert!(c.experts / g.n == 16 && (c.experts / g.n) % 32 != 0);
        assert!(c.topk <= g.keep * (c.experts / g.n));
    }

    /// Mirrors `tiny_test.zig:80  test "tiny's index accounts for all 9,283 names, none of the MTP layer's"`.
    #[test]
    fn tinys_index_accounts_for_all_names() {
        let c = load_tiny();
        let names = unfold_of(TINY_FOLDED, "ling30tiny-names").unwrap();
        assert_eq!(9283, names.len());
        let r = check(&c, &indices(&names)).unwrap();
        assert_eq!(0, r.missing.len() + r.unknown.len());
        assert_eq!(9283, r.expected);
        assert_eq!(0, r.mtp);
    }

    /// Mirrors `tiny_test.zig:94  test "the real tiny index (TF_LING_INDEX=...) against tiny_config.json"`.
    #[test]
    fn the_real_tiny_index_against_tiny_config() {
        let Ok(path) = std::env::var("TF_LING_INDEX") else {
            return;
        };
        let bytes = std::fs::read(path).unwrap();
        let doc: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        let map = doc["weight_map"].as_object().unwrap();
        if map.len() != 9283 {
            return;
        }
        let names: Vec<&str> = map.keys().map(String::as_str).collect();
        let c = load_tiny();
        let r = check(&c, &names).unwrap();
        assert_eq!(0, r.missing.len() + r.unknown.len());
        assert_eq!(map.len(), r.expected);
    }

    /// Mirrors `tiny_test.zig:112  test "what tiny shares with flash is still refused when it changes: other q_lora ranks, limit lists of the wrong length, MTP"`.
    #[test]
    fn what_tiny_shares_with_flash_is_still_refused_when_it_changes() {
        refused_tiny("\"q_lora_rank\": 256", "\"q_lora_rank\": 384", config::Error::MlaGeometry, "q_lora_rank 384");
        refused_tiny("\"q_lora_rank\": 256", "\"q_lora_rank\": 128", config::Error::MlaGeometry, "q_lora_rank 128");
        refused_tiny("\"expert_swiglu_limit_list\": null", "\"expert_swiglu_limit_list\": [0, 10]", config::Error::LimitList, "2 entries for 24 layers");
        refused_tiny("\"hidden_size\": 1536", "\"hidden_size\": 1024", config::Error::Width, "hidden_size 1024");
        refused_tiny("\"num_attention_heads\": 16", "\"num_attention_heads\": 8", config::Error::KdaGeometry, "key/value heads");
        refused_tiny("\"num_experts\": 128", "\"num_experts\": 130", config::Error::Routing, "past glue.select's bounds");
    }
}
