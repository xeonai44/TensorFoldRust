//! MiniMax-M3.1-Flash's checkpoint names for both trees; top and layer emit
//! each in its loader's read order.
//!
//! Port of `zig/src/families/minimax_m3/names.zig` (181 lines).

use crate::config::Config;

/// Which checkpoint tree.
///
/// Upstream: `names.zig:6  pub const Layout`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Layout {
    Mlx,
    Exl3,
}

/// What a name names: `Module` -- the format owns its parts; `Tensor` -- the
/// name itself, read whole.
///
/// Upstream: `names.zig:9  pub const Kind`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Module,
    Tensor,
}

/// What a name is: the loader's dtype and shape checks follow the role.
///
/// Upstream: `names.zig:12  pub const Role`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    Embed,
    Head,
    FinalNorm,
    InNorm,
    PostNorm,
    /// MLX: q|k|v|index q|index k stacked.
    QkvProj,
    OProj,
    QProj,
    KProj,
    VProj,
    IndexQProj,
    IndexKProj,
    QNorm,
    KNorm,
    IndexQNorm,
    IndexKNorm,
    /// MLX: gate|up stacked.
    DenseGateUp,
    DenseGate,
    DenseUp,
    DenseDown,
    Router,
    RouterBias,
    /// MLX: the shared expert's gate|up stacked.
    SharedGateUp,
    SharedGate,
    SharedUp,
    SharedDown,
    /// MLX: every expert's gate|up rows stacked under switch_mlp.
    SwitchGateUp,
    SwitchDown,
    /// The pack's routed experts, w1|w3|w2 each, grouped in one read.
    Experts,
}

/// Where a name goes: the loader's table.
pub trait Sink {
    /// The sink's refusal.
    type Error;
    /// Record one name with its role and kind.
    fn put(&mut self, name: &str, role: Role, kind: Kind) -> Result<(), Self::Error>;
}

/// The converted MLX checkpoint's root: every tensor sits under it.
pub const MLX_ROOT: &str = "model.";
/// The published pack's root: the language tower sits under
/// `language_model.model.`.
pub const EXL3_ROOT: &str = "language_model.";

/// Layer `i`'s stem in each tree (upstream's `{d}` takes the layer index).
pub const LAYER_MLX: &str = "model.layers.{}.";
pub const LAYER_EXL3: &str = "language_model.model.layers.{}.";

/// The token embedding, the head and the final norm; the pack's tensor names
/// append ".weight".
pub const EMBED_TOKENS: &str = "embed_tokens";
pub const LM_HEAD: &str = "lm_head";
pub const FINAL_NORM: &str = "norm.weight";
/// The same three as the pack's full paths.
pub const EMBED_EXL3: &str = "language_model.model.embed_tokens.weight";
pub const NORM_EXL3: &str = "language_model.model.norm.weight";
pub const HEAD_EXL3: &str = "language_model.lm_head";

/// The per-layer modules both trees name.
pub const SELF_ATTN: &str = "self_attn";
pub const MLP: &str = "mlp";
pub const BLOCK_SPARSE_MOE: &str = "block_sparse_moe";
/// MLX: the routed experts' stacked module.
pub const SWITCH_MLP: &str = "switch_mlp";
pub const SHARED_EXPERTS: &str = "shared_experts";
pub const EXPERTS_DIR: &str = "experts";

/// The layer norms either side of a block.
pub const IN_NORM: &str = "input_layernorm.weight";
pub const POST_NORM: &str = "post_attention_layernorm.weight";

/// Attention projections: MLX stacks q|k|v|index q|index k as qkv_proj; the
/// pack keeps each.
pub const QKV_PROJ: &str = "qkv_proj";
pub const Q_PROJ: &str = "q_proj";
pub const K_PROJ: &str = "k_proj";
pub const V_PROJ: &str = "v_proj";
pub const O_PROJ: &str = "o_proj";
pub const INDEX_Q_PROJ: &str = "index_q_proj";
pub const INDEX_K_PROJ: &str = "index_k_proj";
/// The four head norms (scaled by 1 + w).
pub const Q_NORM: &str = "q_norm.weight";
pub const K_NORM: &str = "k_norm.weight";
pub const INDEX_Q_NORM: &str = "index_q_norm.weight";
pub const INDEX_K_NORM: &str = "index_k_norm.weight";

/// MLP projections: MLX stacks gate|up as gate_up_proj; the pack keeps each.
pub const GATE_UP_PROJ: &str = "gate_up_proj";
pub const GATE_PROJ: &str = "gate_proj";
pub const UP_PROJ: &str = "up_proj";
pub const DOWN_PROJ: &str = "down_proj";

/// The router's fp32 tensors under the moe module.
pub const ROUTER: &str = "gate.weight";
pub const ROUTER_BIAS: &str = "e_score_correction_bias";

fn emit<S: Sink>(
    sink: &mut S,
    stem: &str,
    tail: &str,
    role: Role,
    kind: Kind,
) -> Result<(), S::Error> {
    sink.put(&format!("{stem}{tail}"), role, kind)
}

/// The model's own names in `layout`'s read order: MLX before its layers, the
/// pack after.
///
/// Upstream: `names.zig:103  pub fn top`.
///
/// # Errors
/// The sink's own.
pub fn top<S: Sink>(layout: Layout, sink: &mut S) -> Result<(), S::Error> {
    match layout {
        Layout::Mlx => {
            sink.put(
                &format!("{MLX_ROOT}{EMBED_TOKENS}"),
                Role::Embed,
                Kind::Module,
            )?;
            sink.put(LM_HEAD, Role::Head, Kind::Module)?;
            sink.put(
                &format!("{MLX_ROOT}{FINAL_NORM}"),
                Role::FinalNorm,
                Kind::Tensor,
            )?;
        }
        Layout::Exl3 => {
            sink.put(EMBED_EXL3, Role::Embed, Kind::Tensor)?;
            sink.put(NORM_EXL3, Role::FinalNorm, Kind::Tensor)?;
            sink.put(HEAD_EXL3, Role::Head, Kind::Module)?;
        }
    }
    Ok(())
}

/// Layer `i`'s names in `layout`'s read order; `c.layer[i].moe` picks the FFN.
///
/// Upstream: `names.zig:119  pub fn layer`.
///
/// # Errors
/// The sink's own.
pub fn layer<S: Sink>(layout: Layout, c: &Config, i: usize, sink: &mut S) -> Result<(), S::Error> {
    let p = match layout {
        Layout::Mlx => format!("{MLX_ROOT}layers.{i}."),
        Layout::Exl3 => format!("{}model.layers.{i}.", EXL3_ROOT),
    };
    emit(sink, &p, IN_NORM, Role::InNorm, Kind::Tensor)?;
    emit(sink, &p, POST_NORM, Role::PostNorm, Kind::Tensor)?;
    match layout {
        Layout::Mlx => {
            emit(
                sink,
                &p,
                &format!("{SELF_ATTN}.{QKV_PROJ}"),
                Role::QkvProj,
                Kind::Module,
            )?;
            emit(
                sink,
                &p,
                &format!("{SELF_ATTN}.{O_PROJ}"),
                Role::OProj,
                Kind::Module,
            )?;
        }
        Layout::Exl3 => {
            emit(
                sink,
                &p,
                &format!("{SELF_ATTN}.{INDEX_Q_PROJ}.weight"),
                Role::IndexQProj,
                Kind::Tensor,
            )?;
            emit(
                sink,
                &p,
                &format!("{SELF_ATTN}.{INDEX_K_PROJ}.weight"),
                Role::IndexKProj,
                Kind::Tensor,
            )?;
            emit(
                sink,
                &p,
                &format!("{SELF_ATTN}.{Q_PROJ}"),
                Role::QProj,
                Kind::Module,
            )?;
            emit(
                sink,
                &p,
                &format!("{SELF_ATTN}.{K_PROJ}"),
                Role::KProj,
                Kind::Module,
            )?;
            emit(
                sink,
                &p,
                &format!("{SELF_ATTN}.{V_PROJ}"),
                Role::VProj,
                Kind::Module,
            )?;
            emit(
                sink,
                &p,
                &format!("{SELF_ATTN}.{O_PROJ}"),
                Role::OProj,
                Kind::Module,
            )?;
        }
    }
    emit(
        sink,
        &p,
        &format!("{SELF_ATTN}.{Q_NORM}"),
        Role::QNorm,
        Kind::Tensor,
    )?;
    emit(
        sink,
        &p,
        &format!("{SELF_ATTN}.{K_NORM}"),
        Role::KNorm,
        Kind::Tensor,
    )?;
    emit(
        sink,
        &p,
        &format!("{SELF_ATTN}.{INDEX_Q_NORM}"),
        Role::IndexQNorm,
        Kind::Tensor,
    )?;
    emit(
        sink,
        &p,
        &format!("{SELF_ATTN}.{INDEX_K_NORM}"),
        Role::IndexKNorm,
        Kind::Tensor,
    )?;
    if !c.layer[i].moe {
        match layout {
            Layout::Mlx => {
                emit(
                    sink,
                    &p,
                    &format!("{MLP}.{GATE_UP_PROJ}"),
                    Role::DenseGateUp,
                    Kind::Module,
                )?;
                emit(
                    sink,
                    &p,
                    &format!("{MLP}.{DOWN_PROJ}"),
                    Role::DenseDown,
                    Kind::Module,
                )?;
            }
            Layout::Exl3 => {
                emit(
                    sink,
                    &p,
                    &format!("{MLP}.{GATE_PROJ}"),
                    Role::DenseGate,
                    Kind::Module,
                )?;
                emit(
                    sink,
                    &p,
                    &format!("{MLP}.{UP_PROJ}"),
                    Role::DenseUp,
                    Kind::Module,
                )?;
                emit(
                    sink,
                    &p,
                    &format!("{MLP}.{DOWN_PROJ}"),
                    Role::DenseDown,
                    Kind::Module,
                )?;
            }
        }
    } else {
        match layout {
            Layout::Mlx => {
                emit(
                    sink,
                    &p,
                    &format!("{MLP}.{ROUTER}"),
                    Role::Router,
                    Kind::Tensor,
                )?;
                emit(
                    sink,
                    &p,
                    &format!("{MLP}.{ROUTER_BIAS}"),
                    Role::RouterBias,
                    Kind::Tensor,
                )?;
                emit(
                    sink,
                    &p,
                    &format!("{MLP}.{SWITCH_MLP}.{GATE_UP_PROJ}"),
                    Role::SwitchGateUp,
                    Kind::Module,
                )?;
                emit(
                    sink,
                    &p,
                    &format!("{MLP}.{SWITCH_MLP}.{DOWN_PROJ}"),
                    Role::SwitchDown,
                    Kind::Module,
                )?;
                emit(
                    sink,
                    &p,
                    &format!("{MLP}.{SHARED_EXPERTS}.{GATE_UP_PROJ}"),
                    Role::SharedGateUp,
                    Kind::Module,
                )?;
                emit(
                    sink,
                    &p,
                    &format!("{MLP}.{SHARED_EXPERTS}.{DOWN_PROJ}"),
                    Role::SharedDown,
                    Kind::Module,
                )?;
            }
            Layout::Exl3 => {
                emit(
                    sink,
                    &p,
                    &format!("{BLOCK_SPARSE_MOE}.{ROUTER}"),
                    Role::Router,
                    Kind::Tensor,
                )?;
                emit(
                    sink,
                    &p,
                    &format!("{BLOCK_SPARSE_MOE}.{ROUTER_BIAS}"),
                    Role::RouterBias,
                    Kind::Tensor,
                )?;
                emit(
                    sink,
                    &p,
                    &format!("{BLOCK_SPARSE_MOE}.{SHARED_EXPERTS}.{GATE_PROJ}"),
                    Role::SharedGate,
                    Kind::Module,
                )?;
                emit(
                    sink,
                    &p,
                    &format!("{BLOCK_SPARSE_MOE}.{SHARED_EXPERTS}.{UP_PROJ}"),
                    Role::SharedUp,
                    Kind::Module,
                )?;
                emit(
                    sink,
                    &p,
                    &format!("{BLOCK_SPARSE_MOE}.{SHARED_EXPERTS}.{DOWN_PROJ}"),
                    Role::SharedDown,
                    Kind::Module,
                )?;
                emit(
                    sink,
                    &p,
                    &format!("{BLOCK_SPARSE_MOE}.{EXPERTS_DIR}"),
                    Role::Experts,
                    Kind::Module,
                )?;
            }
        }
    }
    Ok(())
}

/// A routed expert `e`'s tensor `p` ("w1" gate, "w3" up, "w2" down) in the pack.
///
/// Upstream: `names.zig:174  pub fn expertExl3`.
pub fn expert_exl3(i: usize, e: usize, p: &str) -> String {
    format!("language_model.model.layers.{i}.block_sparse_moe.experts.{e}.{p}")
}

#[cfg(test)]
mod tests {
    use super::*;
    use sha2::{Digest, Sha256};

    const REAL: &str = include_str!("../fixtures/config_fixture.json");
    const MLX_FOLD: &str = include_str!("../fixtures/names_mlx.txt");
    const EXL3_FOLD: &str = include_str!("../fixtures/names_exl3.txt");

    /// The map's emitted names across every layer, sorted, plus the pack's
    /// per-expert leaves.
    ///
    /// Upstream: `names_test.zig:16  fn emitted`.
    fn emitted(layout: Layout, c: &Config) -> Vec<String> {
        struct Rec {
            layout: Layout,
            out: Vec<String>,
            experts: bool,
        }
        impl Sink for Rec {
            type Error = std::convert::Infallible;
            fn put(
                &mut self,
                name: &str,
                role: Role,
                _kind: Kind,
            ) -> Result<(), std::convert::Infallible> {
                if role == Role::Experts {
                    assert_eq!(self.layout, Layout::Exl3);
                    self.experts = true;
                }
                self.out.push(name.to_string());
                Ok(())
            }
        }
        let mut r = Rec {
            layout,
            out: Vec::new(),
            experts: false,
        };
        top(layout, &mut r).expect("an infallible sink");
        for i in 0..c.layers as usize {
            layer(layout, c, i, &mut r).expect("an infallible sink");
        }
        assert_eq!(layout == Layout::Exl3, r.experts);
        if r.experts {
            for i in 0..c.layers as usize {
                assert_eq!(layout, Layout::Exl3);
                if !c.layer[i].moe {
                    continue;
                }
                for e in 0..c.experts as usize {
                    for p in ["w1", "w3", "w2"] {
                        r.out.push(expert_exl3(i, e, p));
                    }
                }
            }
        }
        r.out.sort();
        r.out
    }

    /// A folded fixture's names, sorted; the header pins their count and
    /// sha256 (ling's format).
    ///
    /// Upstream: `names_test.zig:47  fn unfold`.
    fn unfold(text: &str, tag: &str) -> Result<Vec<String>, &'static str> {
        let mut out: Vec<String> = Vec::new();
        let mut lines = text.lines();
        let mut head = lines.next().ok_or("BadFixture")?.split_whitespace();
        if head.next() != Some(tag) {
            return Err("BadFixture");
        }
        let count: usize = head
            .next()
            .ok_or("BadFixture")?
            .parse()
            .map_err(|_| "BadFixture")?;
        let digest = head.next().ok_or("BadFixture")?;
        for line in lines {
            let mut f = line.split_whitespace();
            let pat = f.next().ok_or("BadFixture")?;
            let Some(layers) = f.next() else {
                out.push(pat.to_string());
                continue;
            };
            let experts: u32 = match f.next() {
                Some(e) => e.parse().map_err(|_| "BadFixture")?,
                None => 1,
            };
            for span in layers.split(',') {
                let (lo, hi) = match span.find('-') {
                    Some(d) => (
                        span[..d].parse::<u32>().map_err(|_| "BadFixture")?,
                        span[d + 1..].parse::<u32>().map_err(|_| "BadFixture")?,
                    ),
                    None => {
                        let n = span.parse::<u32>().map_err(|_| "BadFixture")?;
                        (n, n)
                    }
                };
                for l in lo..hi + 1 {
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
        let hex: String = h.finalize().iter().map(|b| format!("{b:02x}")).collect();
        if out.len() != count || hex != digest {
            return Err("BadFixture");
        }
        Ok(out)
    }

    /// Mirrors names_test.zig:94: both trees emit exactly the fixtures' names.
    #[test]
    fn both_trees_emit_exactly_the_fixtures_names() {
        let c = crate::config::parse(REAL.as_bytes()).expect("the release");
        assert_eq!(
            emitted(Layout::Mlx, &c),
            unfold(MLX_FOLD, "minimax-m3-mlx").expect("mlx")
        );
        assert_eq!(
            emitted(Layout::Exl3, &c),
            unfold(EXL3_FOLD, "minimax-m3-exl3").expect("exl3")
        );
    }

    /// Mirrors `names.zig:178` "the stems give both trees' full paths".
    #[test]
    fn the_stems_give_both_trees_full_paths() {
        assert_eq!(
            "language_model.model.layers.4.block_sparse_moe.experts.9.w3",
            expert_exl3(4, 9, "w3")
        );
    }
}
