//! Metal sources recorded at the 125B geometry, retargeted to another Flash
//! Next shape by checked constant swaps.
//!
//! Port of `zig/src/families/flashnext/shape_sources.zig` (244 lines) and its
//! host tests (`shape_sources_test.zig`): 125B and independent texts pass
//! through untouched, other shapes swap exactly the recorded declarations, and
//! moved, doubled or already-adapted boundaries are refused.

use std::borrow::Cow;

use crate::geometry_source::HybridGeometrySourceChanged;
use crate::shape::{Shape, FLASHNEXT_125B, Id};
use crate::shape_edit;

/// The geometry every recorded text was captured at.
const REC: Shape = FLASHNEXT_125B;

/// Which constants of a recorded role file follow the shape.
///
/// Upstream: `shape_sources.zig:13  pub const Kind`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Embed,
    PleLookup,
    PleGate,
    PleConv,
    HcNormNone,
    HcNormPlain,
    HcNormGrouped,
    HcDownRow,
    HcDownMma,
    HcUpRow,
    HcUpMma,
    Gdn,
    AttnPrep,
    AttnParts,
    AttnMerge,
    Router,
    ExpertGateup,
    ExpertDown,
    RmsRows,
    Independent,
}

struct Named {
    prefix: &'static str,
    kind: Kind,
}

const NAMED: &[Named] = &[
    Named { prefix: "qa_embed_rows_", kind: Kind::Embed },
    Named { prefix: "qa_ple_lookup_", kind: Kind::PleLookup },
    Named { prefix: "q4_ple_gate_", kind: Kind::PleGate },
    Named { prefix: "q4_ple_conv_", kind: Kind::PleConv },
    Named { prefix: "q4_hc_norm_none_", kind: Kind::HcNormNone },
    Named { prefix: "q4_hc_norm_plain_", kind: Kind::HcNormPlain },
    Named { prefix: "q4_hc_norm_grouped_", kind: Kind::HcNormGrouped },
    Named { prefix: "qa_hc_down_row_", kind: Kind::HcDownRow },
    Named { prefix: "qa_hc_down_mma_", kind: Kind::HcDownMma },
    Named { prefix: "qa_hc_up_row_", kind: Kind::HcUpRow },
    Named { prefix: "qa_hc_up_mma_", kind: Kind::HcUpMma },
    Named { prefix: "q4_gdn_", kind: Kind::Gdn },
    Named { prefix: "q4_attn_prep_", kind: Kind::AttnPrep },
    Named { prefix: "q4_attn_parts_", kind: Kind::AttnParts },
    Named { prefix: "q4_attn_merge_gate_", kind: Kind::AttnMerge },
    Named { prefix: "q4_router_float_", kind: Kind::Router },
    Named { prefix: "qa_expert_gateup_", kind: Kind::ExpertGateup },
    Named { prefix: "qa_expert_down_y_", kind: Kind::ExpertDown },
    Named { prefix: "q4_rms_rows_", kind: Kind::RmsRows },
    Named { prefix: "lane_qmm_", kind: Kind::Independent },
    Named { prefix: "q4_idx_", kind: Kind::Independent },
];

/// The kind of a recorded role file, or None for a file no rule covers.
///
/// Upstream: `shape_sources.zig:74  pub fn roleKind`.
#[must_use]
pub fn role_kind(file: &str) -> Option<Kind> {
    NAMED
        .iter()
        .find(|n| file.starts_with(n.prefix))
        .map(|n| n.kind)
}

/// A recorded `constexpr int`, its recorded value and the value it takes.
struct Const<'a> {
    name: &'a str,
    from: usize,
    to: usize,
}

/// Input values one down tile reads, so the up kernel sums this many
/// split-K partials per output.
const TILE_VALUES: usize = 1024;

fn splits(sh: Shape) -> usize {
    sh.wide() / TILE_VALUES
}

/// `before` and `after` are one format printed at the recorded and the target
/// values; `before` must occur once.
fn swap(
    text: &str,
    fmt: &str,
    from: &[&str],
    to: &[&str],
) -> Result<String, HybridGeometrySourceChanged> {
    let before = format_fmt(fmt, from);
    let after = format_fmt(fmt, to);
    shape_edit::once(text, &before, &after)
}

/// The handful of Zig-like `{s}`/`{d}` formats used by the recorded swaps.
fn format_fmt(fmt: &str, args: &[&str]) -> String {
    let mut out = String::new();
    let mut rest = fmt;
    let mut i = 0;
    while let Some(at) = rest.find('{') {
        out.push_str(&rest[..at]);
        let after = &rest[at + 1..];
        let close = after.find('}').expect("format brace");
        if let Some(s) = args.get(i) {
            out.push_str(s);
        }
        i += 1;
        rest = &after[close + 1..];
    }
    out.push_str(rest);
    out
}

/// `swap` inside the one function `name`: the same text in another function is
/// left for that function's own swap.
fn swap_in(
    text: &str,
    name: &str,
    fmt: &str,
    from: &[&str],
    to: &[&str],
) -> Result<String, HybridGeometrySourceChanged> {
    let body = shape_edit::function(text, name)?;
    let at = body.as_ptr() as usize - text.as_ptr() as usize;
    let patched = swap(body, fmt, from, to)?;
    let mut out = String::with_capacity(text.len());
    out.push_str(&text[..at]);
    out.push_str(&patched);
    out.push_str(&text[at + body.len()..]);
    Ok(out)
}

fn constants(
    mut text: String,
    list: &[Const<'_>],
) -> Result<String, HybridGeometrySourceChanged> {
    for c in list {
        let from = c.from.to_string();
        let to = c.to.to_string();
        text = swap(
            &text,
            "constexpr int {s} = {d};",
            &[c.name, &from],
            &[c.name, &to],
        )?;
    }
    Ok(text)
}

/// The down projection's width: attention and MLP hyper-connections add a
/// weight a stream, the final mix has none.
fn down_width(text: &str, s: Shape) -> Result<Const<'static>, HybridGeometrySourceChanged> {
    let with_streams = format!("constexpr int ND = {};", REC.hc_down_width());
    if text.matches(&with_streams).count() == 1 {
        return Ok(Const { name: "ND", from: REC.hc_down_width(), to: s.hc_down_width() });
    }
    Ok(Const { name: "ND", from: REC.hc_lowrank, to: s.hc_lowrank })
}

/// The MTP head's norms are one stream wide or all of them: the recorded width
/// says which this file is.
fn rms_rows(text: &str, s: Shape) -> Result<String, HybridGeometrySourceChanged> {
    let fmt = "constexpr int W = {s};\n  constexpr int G = {s};\n  constexpr int SW = {s};";
    let one = format_fmt(
        fmt,
        &[&REC.hidden.to_string(), &REC.hidden.to_string(), &REC.hidden.to_string()],
    );
    let all = text.matches(&one).count() == 1;
    let from = if all { REC.hidden } else { REC.wide() };
    let to = if all { s.hidden } else { s.wide() };
    let f = from.to_string();
    let t = to.to_string();
    swap(text, fmt, &[&f, &f, &f], &[&t, &t, &t])
}

fn retarget(kind: Kind, s: Shape, text: &str) -> Result<String, HybridGeometrySourceChanged> {
    let hidden = Const { name: "D", from: REC.hidden, to: s.hidden };
    match kind {
        Kind::Embed => constants(
            text.to_owned(),
            &[Const { name: "DIMS", from: REC.hidden, to: s.hidden }],
        ),
        Kind::PleLookup => constants(
            text.to_owned(),
            &[Const { name: "DIMS", from: REC.ngram_row_dim(), to: s.ngram_row_dim() }],
        ),
        Kind::PleGate | Kind::PleConv | Kind::HcNormNone | Kind::HcNormPlain => {
            constants(text.to_owned(), &[hidden])
        }
        Kind::HcNormGrouped => constants(
            text.to_owned(),
            &[
                hidden,
                Const { name: "TOPK", from: REC.topk, to: s.topk },
                Const { name: "NL", from: REC.router_rows(), to: s.router_rows() },
            ],
        ),
        Kind::HcDownRow | Kind::HcDownMma => {
            let nd = down_width(text, s)?;
            constants(text.to_owned(), &[hidden, nd])
        }
        Kind::HcUpMma => {
            let nd = down_width(text, s)?;
            constants(
                text.to_owned(),
                &[
                    hidden,
                    Const { name: "LOW", from: REC.hc_lowrank, to: s.hc_lowrank },
                    nd,
                    Const { name: "KS", from: splits(REC), to: splits(s) },
                ],
            )
        }
        Kind::HcUpRow => {
            let nd = down_width(text, s)?;
            let out = constants(
                text.to_owned(),
                &[
                    hidden,
                    Const { name: "LOW", from: REC.hc_lowrank, to: s.hc_lowrank },
                    nd,
                    Const { name: "KS", from: splits(REC), to: splits(s) },
                ],
            )?;
            swap(
                &out,
                "[[max_total_threads_per_threadgroup({s})]]",
                &[&REC.hc_lowrank.to_string()],
                &[&s.hc_lowrank.to_string()],
            )
        }
        Kind::Gdn => constants(
            text.to_owned(),
            &[
                Const { name: "NK", from: REC.key_heads, to: s.key_heads },
                Const { name: "NV", from: REC.value_heads, to: s.value_heads },
            ],
        ),
        Kind::AttnPrep => constants(
            text.to_owned(),
            &[
                Const { name: "NQ", from: REC.heads, to: s.heads },
                Const {
                    name: "PW",
                    from: REC.attn_proj_width(),
                    to: s.attn_proj_width(),
                },
            ],
        ),
        Kind::AttnParts => constants(
            text.to_owned(),
            &[Const { name: "H", from: REC.heads, to: s.heads }],
        ),
        Kind::AttnMerge => constants(
            text.to_owned(),
            &[
                Const { name: "H", from: REC.heads, to: s.heads },
                Const {
                    name: "PW",
                    from: REC.attn_proj_width(),
                    to: s.attn_proj_width(),
                },
            ],
        ),
        Kind::Router => constants(
            text.to_owned(),
            &[
                hidden,
                Const { name: "NE", from: REC.router_rows(), to: s.router_rows() },
            ],
        ),
        Kind::ExpertGateup => constants(
            text.to_owned(),
            &[
                Const { name: "K", from: REC.hidden, to: s.hidden },
                Const { name: "N", from: REC.expert_width, to: s.expert_width },
                Const { name: "TOPK", from: REC.topk, to: s.topk },
                Const { name: "NE", from: REC.experts, to: s.experts },
                Const { name: "NL", from: REC.router_rows(), to: s.router_rows() },
            ],
        ),
        Kind::ExpertDown => constants(
            text.to_owned(),
            &[
                Const { name: "NI", from: REC.expert_width, to: s.expert_width },
                hidden,
                Const { name: "TOPK", from: REC.topk, to: s.topk },
            ],
        ),
        Kind::RmsRows => rms_rows(text, s),
        Kind::Independent => Ok(text.to_owned()),
    }
}

/// Why a recorded role file could not be retargeted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShapeSourceError {
    Changed(HybridGeometrySourceChanged),
    UnknownRoleSource,
}

impl std::fmt::Display for ShapeSourceError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ShapeSourceError::Changed(e) => e.fmt(f),
            ShapeSourceError::UnknownRoleSource => f.write_str("UnknownRoleSource"),
        }
    }
}

impl std::error::Error for ShapeSourceError {}

impl From<HybridGeometrySourceChanged> for ShapeSourceError {
    fn from(e: HybridGeometrySourceChanged) -> Self {
        ShapeSourceError::Changed(e)
    }
}

/// A recorded role file at shape `s`: the text itself for 125B or a shape-free
/// file, else its constants swapped.
///
/// Upstream: `shape_sources.zig:193  pub fn decodeRole`.
///
/// # Errors
/// [`ShapeSourceError::UnknownRoleSource`] for a file no rule covers, or
/// [`ShapeSourceError::Changed`] when a recorded boundary moved or doubled.
pub fn decode_role<'a>(
    s: Shape,
    file: &str,
    text: &'a str,
) -> Result<Cow<'a, str>, ShapeSourceError> {
    if s.id == Id::Flashnext125b {
        return Ok(Cow::Borrowed(text));
    }
    let kind = role_kind(file).ok_or(ShapeSourceError::UnknownRoleSource)?;
    if kind == Kind::Independent {
        return Ok(Cow::Borrowed(text));
    }
    Ok(Cow::Owned(retarget(kind, s, text)?))
}

/// Where a layer's value and index keys sit in an attention projection row:
/// after the q/gate pairs and the keys.
fn value_offset(sh: Shape) -> usize {
    2 * sh.attn_width() + sh.kv_width()
}

fn index_offset(sh: Shape) -> usize {
    2 * sh.attn_width() + 2 * sh.kv_width() + sh.index_heads * sh.index_dim
}

/// The replay glue kernels (KV write, stream broadcast add, MTP row take) at
/// shape `s`.
///
/// Upstream: `shape_sources.zig:223  pub fn glue`.
///
/// # Errors
/// [`HybridGeometrySourceChanged`] when a recorded boundary moved or doubled.
pub fn glue<'a>(
    s: Shape,
    text: &'a str,
) -> Result<Cow<'a, str>, HybridGeometrySourceChanged> {
    if s.id == Id::Flashnext125b {
        return Ok(Cow::Borrowed(text));
    }
    let h = REC.hidden.to_string();
    let big = format!(
        "// x [R, 4 * {h}] = e [R, {h}] broadcast over the streams + hs [4R, {h}] (MLX's bf16 add)"
    );
    let small_h = s.hidden.to_string();
    let small = format!(
        "// x [R, 4 * {small_h}] = e [R, {small_h}] broadcast over the streams + hs [4R, {small_h}] (MLX's bf16 add)"
    );
    let mut t = shape_edit::once(text, &big, &small)?;
    let from = format!(
        "  vals[at] = p[r * {} + {} + j];",
        REC.attn_proj_width(),
        value_offset(REC)
    );
    let to = format!(
        "  vals[at] = p[r * {} + {} + j];",
        s.attn_proj_width(),
        value_offset(s)
    );
    t = shape_edit::once(&t, &from, &to)?;
    let from = format!(
        "  if (j < 128) raw[(pos + r) * 128 + j] = p[r * {} + {} + j];",
        REC.attn_proj_width(),
        index_offset(REC)
    );
    let to = format!(
        "  if (j < 128) raw[(pos + r) * 128 + j] = p[r * {} + {} + j];",
        s.attn_proj_width(),
        index_offset(s)
    );
    t = shape_edit::once(&t, &from, &to)?;
    let wide = REC.wide().to_string();
    let h = REC.hidden.to_string();
    let from = format!("  x[i] = bfloat(float(e[(i / {wide}) * {h} + i % {h}]) + float(hs[i]));");
    let sw = s.wide().to_string();
    let sh = s.hidden.to_string();
    let to = format!("  x[i] = bfloat(float(e[(i / {sw}) * {sh} + i % {sh}]) + float(hs[i]));");
    t = shape_edit::once(&t, &from, &to)?;
    let aw = REC.attn_width().to_string();
    let saw = s.attn_width().to_string();
    let from = format!("  if (i < {aw}) aout[i] = aout[k * {aw} + i];");
    let to = format!("  if (i < {saw}) aout[i] = aout[k * {saw} + i];");
    t = shape_edit::once(&t, &from, &to)?;
    let from = format!("  h[i] = h[k * {wide} + i];");
    let to = format!("  h[i] = h[k * {sw} + i];");
    t = shape_edit::once(&t, &from, &to)?;
    Ok(Cow::Owned(t))
}

/// The decode DeltaNet window step (`fz_gdn`) at shape `s`.
///
/// Upstream: `shape_sources.zig:244  pub fn gdn`.
///
/// # Errors
/// [`HybridGeometrySourceChanged`] when the recorded declaration moved or doubled.
pub fn gdn<'a>(
    s: Shape,
    text: &'a str,
) -> Result<Cow<'a, str>, HybridGeometrySourceChanged> {
    if s.id == Id::Flashnext125b {
        return Ok(Cow::Borrowed(text));
    }
    let fmt =
        "constant constexpr int GDN_NK = {s}, GDN_NV = {s}, GDN_DK = {s}, GDN_DV = {s}, GDN_TAPS = {s}, GDN_MAXR = 16;";
    let from = [
        REC.key_heads.to_string(),
        REC.value_heads.to_string(),
        REC.key_dim.to_string(),
        REC.value_dim.to_string(),
        REC.conv.to_string(),
    ];
    let to = [
        s.key_heads.to_string(),
        s.value_heads.to_string(),
        s.key_dim.to_string(),
        s.value_dim.to_string(),
        s.conv.to_string(),
    ];
    let from_refs: Vec<&str> = from.iter().map(String::as_str).collect();
    let to_refs: Vec<&str> = to.iter().map(String::as_str).collect();
    let out = swap(text, fmt, &from_refs, &to_refs)?;
    Ok(Cow::Owned(out))
}

fn heads(sh: Shape) -> [String; 4] {
    [
        sh.key_heads.to_string(),
        sh.value_heads.to_string(),
        sh.key_dim.to_string(),
        sh.value_dim.to_string(),
    ]
}

/// The prompt-chunk kernels (hyper-connection pieces, router rows, expert
/// sort, DeltaNet scans) at shape `s`.
///
/// Upstream: `shape_sources.zig:254  pub fn prompt`.
///
/// # Errors
/// [`HybridGeometrySourceChanged`] when a recorded declaration moved or doubled.
pub fn prompt<'a>(
    s: Shape,
    text: &'a str,
) -> Result<Cow<'a, str>, HybridGeometrySourceChanged> {
    if s.id == Id::Flashnext125b {
        return Ok(Cow::Borrowed(text));
    }
    let h = REC.hidden.to_string();
    let sh = s.hidden.to_string();
    let hc = "constexpr int S = 4, D = {s}, W = S * D;";
    let mut t = swap_in(text, "pf_hc_normed(", hc, &[&h], &[&sh])?;
    t = swap_in(
        &t,
        "pf_hc_act(",
        "constexpr int S = 4, LOW = {s};",
        &[&REC.hc_lowrank.to_string()],
        &[&s.hc_lowrank.to_string()],
    )?;
    t = swap_in(&t, "pf_hc_mix(", hc, &[&h], &[&sh])?;
    t = swap_in(
        &t,
        "pf_router(",
        "constexpr int K = {s}, NL = {s};",
        &[&h, &REC.router_rows().to_string()],
        &[&sh, &s.router_rows().to_string()],
    )?;
    let from = [
        REC.topk.to_string(),
        REC.experts.to_string(),
        REC.router_rows().to_string(),
    ];
    let to = [
        s.topk.to_string(),
        s.experts.to_string(),
        s.router_rows().to_string(),
    ];
    let from_refs: Vec<&str> = from.iter().map(String::as_str).collect();
    let to_refs: Vec<&str> = to.iter().map(String::as_str).collect();
    t = swap_in(
        &t,
        "pf_route(",
        "constexpr int TOPK = {s}, NE = {s}, NL = {s};",
        &from_refs,
        &to_refs,
    )?;
    t = swap_in(
        &t,
        "pf_offsets(",
        "threadgroup int counts[{s}];",
        &[&REC.experts.to_string()],
        &[&s.experts.to_string()],
    )?;
    t = swap_in(
        &t,
        "pf_gather_rows(",
        "constexpr int K = {s}, TOPK = {s};",
        &[&h, &REC.topk.to_string()],
        &[&sh, &s.topk.to_string()],
    )?;
    t = swap_in(
        &t,
        "pf_scatter_y(",
        "constexpr int D = {s}, TOPK = {s}, SLOTS = TOPK + 1;",
        &[&h, &REC.topk.to_string()],
        &[&sh, &s.topk.to_string()],
    )?;
    let dims = "constexpr int NK = {s}, NV = {s}, DK = {s}, DV = {s}";
    let rec_heads = heads(REC);
    let small_heads = heads(s);
    let rec_refs: Vec<&str> = rec_heads.iter().map(String::as_str).collect();
    let small_refs: Vec<&str> = small_heads.iter().map(String::as_str).collect();
    let rec_conv = REC.conv.to_string();
    let small_conv = s.conv.to_string();
    let mut from_pre = rec_refs.clone();
    from_pre.push(&rec_conv);
    let mut to_pre = small_refs.clone();
    to_pre.push(&small_conv);
    t = swap_in(
        &t,
        "pf_gdn_pre(",
        &format!("{dims}, TAPS = {{s}};"),
        &from_pre,
        &to_pre,
    )?;
    t = swap_in(&t, "pf_gdn_scan(", &format!("{dims};"), &rec_refs, &small_refs)?;
    t = swap_in(
        &t,
        "pf_gdn_scan4(",
        &format!("{dims}, NR = 4;"),
        &rec_refs,
        &small_refs,
    )?;
    t = swap_in(
        &t,
        "pf_gdn_scan8(",
        &format!("{dims}, NR = 4;"),
        &rec_refs,
        &small_refs,
    )?;
    t = swap_in(&t, "pf_gdn_post(", &format!("{dims};"), &rec_refs, &small_refs)?;
    Ok(Cow::Owned(t))
}

/// Sparse prompt attention (`tf_sattn_nax`): query heads, their key-head
/// group and the projection row width.
///
/// Upstream: `shape_sources.zig:297  pub fn sattn`.
///
/// # Errors
/// [`HybridGeometrySourceChanged`] when the recorded declaration moved or doubled.
pub fn sattn<'a>(
    s: Shape,
    text: &'a str,
) -> Result<Cow<'a, str>, HybridGeometrySourceChanged> {
    if s.id == Id::Flashnext125b {
        return Ok(Cow::Borrowed(text));
    }
    let fmt = "constexpr int D = {s}, H = {s}, GQA = {s}, BK = 32, KW = 2051, PW = {s}, DS = 64;";
    let from = [
        REC.head_dim.to_string(),
        REC.heads.to_string(),
        (REC.heads / REC.kv_heads).to_string(),
        REC.attn_proj_width().to_string(),
    ];
    let to = [
        s.head_dim.to_string(),
        s.heads.to_string(),
        (s.heads / s.kv_heads).to_string(),
        s.attn_proj_width().to_string(),
    ];
    let from_refs: Vec<&str> = from.iter().map(String::as_str).collect();
    let to_refs: Vec<&str> = to.iter().map(String::as_str).collect();
    Ok(Cow::Owned(swap(text, fmt, &from_refs, &to_refs)?))
}

/// Causal prompt attention (`tf_attn256_nax`): query heads, their key-head
/// group and the projection row width.
///
/// Upstream: `shape_sources.zig:307  pub fn attn256`.
///
/// # Errors
/// [`HybridGeometrySourceChanged`] when the recorded declaration moved or doubled.
pub fn attn256<'a>(
    s: Shape,
    text: &'a str,
) -> Result<Cow<'a, str>, HybridGeometrySourceChanged> {
    if s.id == Id::Flashnext125b {
        return Ok(Cow::Borrowed(text));
    }
    let fmt = "constexpr int BQ = 64, BK = 32, D = {s}, H = {s}, GQA = {s}, PW = {s};";
    let from = [
        REC.head_dim.to_string(),
        REC.heads.to_string(),
        (REC.heads / REC.kv_heads).to_string(),
        REC.attn_proj_width().to_string(),
    ];
    let to = [
        s.head_dim.to_string(),
        s.heads.to_string(),
        (s.heads / s.kv_heads).to_string(),
        s.attn_proj_width().to_string(),
    ];
    let from_refs: Vec<&str> = from.iter().map(String::as_str).collect();
    let to_refs: Vec<&str> = to.iter().map(String::as_str).collect();
    Ok(Cow::Owned(swap(text, fmt, &from_refs, &to_refs)?))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::generated_sources;
    use crate::replay_glue_source::TEXT as GLUE_TEXT;
    use crate::roles_gen::{Entry, ENTRIES};
    use crate::shape::{FLASHNEXT_125B, QWEN4_35B};
    use crate::sources;
    use crate::shape_roles;

    const BIG: Shape = FLASHNEXT_125B;
    const SMALL: Shape = QWEN4_35B;

    fn starts(text: &str, prefix: &str) -> bool {
        text.starts_with(prefix)
    }

    fn raw_of(file: &str) -> &'static str {
        generated_sources::SOURCES
            .iter()
            .find(|s| s.name == file)
            .map_or_else(|| panic!("NoSource"), |s| s.text)
    }

    fn first_with(prefix: &str) -> generated_sources::Source {
        generated_sources::SOURCES
            .iter()
            .find(|s| starts(s.name, prefix))
            .copied()
            .expect("NoSource")
    }

    #[derive(Clone)]
    struct Swap {
        from: String,
        to: String,
        times: usize,
    }

    impl Swap {
        fn once(from: String, to: String) -> Swap {
            Swap { from, to, times: 1 }
        }
    }

    fn decl(name: &str, from: usize, to: usize) -> Swap {
        let fmt = "constexpr int {s} = {d};";
        Swap::once(
            format_fmt(fmt, &[name, &from.to_string()]),
            format_fmt(fmt, &[name, &to.to_string()]),
        )
    }

    fn widths(from: usize, to: usize) -> Swap {
        let fmt = "constexpr int W = {s};\n  constexpr int G = {s};\n  constexpr int SW = {s};";
        let f = from.to_string();
        let t = to.to_string();
        Swap::once(
            format_fmt(fmt, &[&f, &f, &f]),
            format_fmt(fmt, &[&t, &t, &t]),
        )
    }

    fn swapped(text: &str, list: &[Swap]) -> String {
        let mut out = text.to_owned();
        for w in list {
            assert_eq!(w.times, out.matches(&w.from).count(), "{}", w.from);
            out = out.replacen(&w.from, &w.to, w.times);
        }
        out
    }

    struct Rule {
        file: &'static str,
        when: &'static str,
        swaps: Vec<Swap>,
    }

    fn rules() -> Vec<Rule> {
        let d = || decl("D", 2560, 2048);
        let topk = || decl("TOPK", 10, 8);
        let nl = || decl("NL", 513, 257);
        let low = || decl("LOW", 320, 256);
        let splits_ = || decl("KS", 10, 8);
        let threads = || {
            Swap::once(
                "[[max_total_threads_per_threadgroup(320)]]".to_owned(),
                "[[max_total_threads_per_threadgroup(256)]]".to_owned(),
            )
        };
        vec![
            Rule { file: "qa_embed_rows_", when: "", swaps: vec![decl("DIMS", 2560, 2048)] },
            Rule { file: "qa_ple_lookup_", when: "", swaps: vec![decl("DIMS", 160, 128)] },
            Rule { file: "q4_ple_gate_", when: "", swaps: vec![d()] },
            Rule { file: "q4_ple_conv_", when: "", swaps: vec![d()] },
            Rule { file: "q4_hc_norm_none_", when: "", swaps: vec![d()] },
            Rule { file: "q4_hc_norm_plain_", when: "", swaps: vec![d()] },
            Rule { file: "q4_hc_norm_grouped_", when: "", swaps: vec![d(), topk(), nl()] },
            Rule { file: "qa_hc_down_row_", when: "ND = 324;", swaps: vec![d(), decl("ND", 324, 260)] },
            Rule { file: "qa_hc_down_row_", when: "ND = 320;", swaps: vec![d(), decl("ND", 320, 256)] },
            Rule { file: "qa_hc_down_mma_", when: "ND = 324;", swaps: vec![d(), decl("ND", 324, 260)] },
            Rule { file: "qa_hc_down_mma_", when: "ND = 320;", swaps: vec![d(), decl("ND", 320, 256)] },
            Rule { file: "qa_hc_up_row_", when: "ND = 324;", swaps: vec![d(), low(), splits_(), decl("ND", 324, 260), threads()] },
            Rule { file: "qa_hc_up_row_", when: "ND = 320;", swaps: vec![d(), low(), splits_(), decl("ND", 320, 256), threads()] },
            Rule { file: "qa_hc_up_mma_", when: "ND = 324;", swaps: vec![d(), low(), splits_(), decl("ND", 324, 260)] },
            Rule { file: "qa_hc_up_mma_", when: "ND = 320;", swaps: vec![d(), low(), splits_(), decl("ND", 320, 256)] },
            Rule { file: "q4_gdn_", when: "", swaps: vec![decl("NV", 48, 32)] },
            Rule { file: "q4_attn_prep_", when: "", swaps: vec![decl("NQ", 24, 16), decl("PW", 13952, 9856)] },
            Rule { file: "q4_attn_parts_", when: "", swaps: vec![decl("H", 24, 16)] },
            Rule { file: "q4_attn_merge_gate_", when: "", swaps: vec![decl("H", 24, 16), decl("PW", 13952, 9856)] },
            Rule { file: "q4_router_float_", when: "", swaps: vec![d(), decl("NE", 513, 257)] },
            Rule { file: "qa_expert_gateup_", when: "", swaps: vec![decl("K", 2560, 2048), decl("N", 640, 512), topk(), decl("NE", 512, 256), nl()] },
            Rule { file: "qa_expert_down_y_", when: "", swaps: vec![decl("NI", 640, 512), d(), topk()] },
            Rule { file: "q4_rms_rows_", when: "constexpr int W = 2560;", swaps: vec![widths(2560, 2048)] },
            Rule { file: "q4_rms_rows_", when: "constexpr int W = 10240;", swaps: vec![widths(10240, 8192)] },
        ]
    }

    fn independent(name: &str) -> bool {
        starts(name, "lane_qmm_") || starts(name, "q4_idx_")
    }

    /// Mirrors `shape_sources_test.zig:57`.
    #[test]
    fn shape_sources_125b_texts_come_back_as_the_same_bytes_and_nothing_is_allocation() {
        for src in generated_sources::SOURCES {
            let got = decode_role(BIG, src.name, src.text).unwrap();
            assert!(matches!(got, Cow::Borrowed(_)), "{} allocated", src.name);
            assert_eq!(src.text, got.as_ref());
        }
        assert!(matches!(glue(BIG, GLUE_TEXT).unwrap(), Cow::Borrowed(_)));
        assert!(matches!(gdn(BIG, sources::GDN).unwrap(), Cow::Borrowed(_)));
        assert!(matches!(prompt(BIG, sources::PROMPT).unwrap(), Cow::Borrowed(_)));
        assert!(matches!(sattn(BIG, sources::ATTN).unwrap(), Cow::Borrowed(_)));
        let qmm6 = sources::qmm6();
        assert!(matches!(attn256(BIG, &qmm6).unwrap(), Cow::Borrowed(_)));
    }

    /// Mirrors `shape_sources_test.zig:109`.
    #[test]
    fn shape_sources_each_35b_decode_file_is_its_recorded_text_with_exactly_the_listed_constants_swapped() {
        let rules = rules();
        let mut adapted = 0usize;
        let mut untouched = 0usize;
        for src in generated_sources::SOURCES {
            let out = decode_role(SMALL, src.name, src.text).unwrap();
            if independent(src.name) {
                assert_eq!(src.text, out.as_ref());
                untouched += 1;
                continue;
            }
            let mut hits = 0usize;
            for rule in &rules {
                if !starts(src.name, rule.file) || !src.text.contains(rule.when) {
                    continue;
                }
                hits += 1;
                assert_eq!(swapped(src.text, &rule.swaps), out.as_ref(), "{}", src.name);
            }
            assert_eq!(1, hits, "{}", src.name);
            adapted += 1;
        }
        assert_eq!(28, adapted);
        assert_eq!(21, untouched);
    }

    /// Mirrors `shape_sources_test.zig:140`.
    #[cfg(target_os = "macos")]
    #[test]
    fn shape_sources_variants_patch_8bit_group64_widths_onto_the_adapted_sources_and_change_nothing_else() {
        let hc_widths = [decl("BITS", 6, 8), decl("GS", 32, 64)];
        let expert_widths = [
            decl("WB", 6, 8),
            decl("WG", 32, 64),
            decl("SWB", 6, 8),
            decl("SWG", 32, 64),
        ];
        let hc_consts = [
            crate::variants::Const { name: "BITS", value: 8 },
            crate::variants::Const { name: "GS", value: 64 },
        ];
        let expert_consts = [
            crate::variants::Const { name: "WB", value: 8 },
            crate::variants::Const { name: "WG", value: 64 },
            crate::variants::Const { name: "SWB", value: 8 },
            crate::variants::Const { name: "SWG", value: 64 },
        ];
        let mut patched = 0usize;
        for src in generated_sources::SOURCES {
            let experts = starts(src.name, "qa_expert_");
            let dense = starts(src.name, "qa_embed_rows_")
                || starts(src.name, "qa_ple_lookup_")
                || starts(src.name, "qa_hc_");
            if !experts && !dense {
                continue;
            }
            let text = decode_role(SMALL, src.name, src.text).unwrap();
            let consts = if experts { &expert_consts[..] } else { &hc_consts[..] };
            let out = crate::variants::source(
                &text,
                consts,
                false,
                false,
                src.name.contains("gateup"),
                false,
            )
            .unwrap();
            assert_eq!(
                swapped(&text, if experts { &expert_widths } else { &hc_widths }),
                out,
                "{}",
                src.name
            );
            patched += 1;
        }
        assert_eq!(15, patched);
    }

    /// Mirrors `shape_sources_test.zig:195`.
    #[test]
    fn shape_sources_the_35b_glue_gdn_prompt_and_attention_texts_swap_exactly_the_shape_constants() {
        let glue_swaps = [
            Swap::once(
                "// x [R, 4 * 2560] = e [R, 2560] broadcast over the streams + hs [4R, 2560] (MLX's bf16 add)".to_owned(),
                "// x [R, 4 * 2048] = e [R, 2048] broadcast over the streams + hs [4R, 2048] (MLX's bf16 add)".to_owned(),
            ),
            Swap::once(
                "  vals[at] = p[r * 13952 + 12800 + j];".to_owned(),
                "  vals[at] = p[r * 9856 + 8704 + j];".to_owned(),
            ),
            Swap::once(
                "  if (j < 128) raw[(pos + r) * 128 + j] = p[r * 13952 + 13824 + j];".to_owned(),
                "  if (j < 128) raw[(pos + r) * 128 + j] = p[r * 9856 + 9728 + j];".to_owned(),
            ),
            Swap::once(
                "  x[i] = bfloat(float(e[(i / 10240) * 2560 + i % 2560]) + float(hs[i]));".to_owned(),
                "  x[i] = bfloat(float(e[(i / 8192) * 2048 + i % 2048]) + float(hs[i]));".to_owned(),
            ),
            Swap::once(
                "  if (i < 6144) aout[i] = aout[k * 6144 + i];".to_owned(),
                "  if (i < 4096) aout[i] = aout[k * 4096 + i];".to_owned(),
            ),
            Swap::once(
                "  h[i] = h[k * 10240 + i];".to_owned(),
                "  h[i] = h[k * 8192 + i];".to_owned(),
            ),
        ];
        let glue_text = glue(SMALL, GLUE_TEXT).unwrap();
        assert_eq!(swapped(GLUE_TEXT, &glue_swaps), glue_text.as_ref());
        for stale in ["13952", "12800", "13824", "10240", "6144", "2560"] {
            assert!(!glue_text.contains(stale), "{stale}");
        }
        let gdn_swaps = [Swap::once(
            "constant constexpr int GDN_NK = 16, GDN_NV = 48, GDN_DK = 128, GDN_DV = 128, GDN_TAPS = 4, GDN_MAXR = 16;".to_owned(),
            "constant constexpr int GDN_NK = 16, GDN_NV = 32, GDN_DK = 128, GDN_DV = 128, GDN_TAPS = 4, GDN_MAXR = 16;".to_owned(),
        )];
        assert_eq!(
            swapped(sources::GDN, &gdn_swaps),
            gdn(SMALL, sources::GDN).unwrap().as_ref()
        );
        let prompt_swaps = [
            Swap { from: "constexpr int S = 4, D = 2560, W = S * D;".to_owned(), to: "constexpr int S = 4, D = 2048, W = S * D;".to_owned(), times: 2 },
            Swap::once("constexpr int S = 4, LOW = 320;".to_owned(), "constexpr int S = 4, LOW = 256;".to_owned()),
            Swap::once("constexpr int K = 2560, NL = 513;".to_owned(), "constexpr int K = 2048, NL = 257;".to_owned()),
            Swap::once("constexpr int TOPK = 10, NE = 512, NL = 513;".to_owned(), "constexpr int TOPK = 8, NE = 256, NL = 257;".to_owned()),
            Swap::once("threadgroup int counts[512];".to_owned(), "threadgroup int counts[256];".to_owned()),
            Swap::once("constexpr int K = 2560, TOPK = 10;".to_owned(), "constexpr int K = 2048, TOPK = 8;".to_owned()),
            Swap::once("constexpr int D = 2560, TOPK = 10, SLOTS = TOPK + 1;".to_owned(), "constexpr int D = 2048, TOPK = 8, SLOTS = TOPK + 1;".to_owned()),
            Swap::once("constexpr int NK = 16, NV = 48, DK = 128, DV = 128, TAPS = 4;".to_owned(), "constexpr int NK = 16, NV = 32, DK = 128, DV = 128, TAPS = 4;".to_owned()),
            Swap { from: "constexpr int NK = 16, NV = 48, DK = 128, DV = 128;".to_owned(), to: "constexpr int NK = 16, NV = 32, DK = 128, DV = 128;".to_owned(), times: 2 },
            Swap { from: "constexpr int NK = 16, NV = 48, DK = 128, DV = 128, NR = 4;".to_owned(), to: "constexpr int NK = 16, NV = 32, DK = 128, DV = 128, NR = 4;".to_owned(), times: 2 },
        ];
        assert_eq!(
            swapped(sources::PROMPT, &prompt_swaps),
            prompt(SMALL, sources::PROMPT).unwrap().as_ref()
        );
        let sattn_swaps = [Swap::once(
            "constexpr int D = 256, H = 24, GQA = 12, BK = 32, KW = 2051, PW = 13952, DS = 64;".to_owned(),
            "constexpr int D = 256, H = 16, GQA = 8, BK = 32, KW = 2051, PW = 9856, DS = 64;".to_owned(),
        )];
        assert_eq!(
            swapped(sources::ATTN, &sattn_swaps),
            sattn(SMALL, sources::ATTN).unwrap().as_ref()
        );
        let qmm6 = sources::qmm6();
        let attn256_swaps = [Swap::once(
            "constexpr int BQ = 64, BK = 32, D = 256, H = 24, GQA = 12, PW = 13952;".to_owned(),
            "constexpr int BQ = 64, BK = 32, D = 256, H = 16, GQA = 8, PW = 9856;".to_owned(),
        )];
        assert_eq!(
            swapped(&qmm6, &attn256_swaps),
            attn256(SMALL, &qmm6).unwrap().as_ref()
        );
    }

    fn refused(
        adapter: fn(Shape, &str) -> Result<Cow<'_, str>, HybridGeometrySourceChanged>,
        text: &str,
        boundary: &str,
    ) {
        let moved = text.replacen(boundary, "constexpr int moved = 0;", 1);
        assert!(adapter(SMALL, &moved).is_err());
        let doubled = format!("{text}\n{boundary}\n");
        assert!(adapter(SMALL, &doubled).is_err());
    }

    /// Mirrors `shape_sources_test.zig:215`.
    #[test]
    fn shape_sources_a_moved_doubled_or_already_adapted_boundary_is_refused_never_compiled_around() {
        let row = first_with("qa_hc_up_row_");
        let moved = row.text.replacen("constexpr int LOW = 320;", "constexpr int LOW = 321;", 1);
        assert!(decode_role(SMALL, row.name, &moved).is_err());
        let doubled = format!("{}\nconstexpr int LOW = 320;\n", row.text);
        assert!(decode_role(SMALL, row.name, &doubled).is_err());
        let once = decode_role(SMALL, row.name, row.text).unwrap().into_owned();
        assert!(decode_role(SMALL, row.name, &once).is_err());
        assert_eq!(
            decode_role(SMALL, "mystery_0123456789abcdef.metal", row.text),
            Err(ShapeSourceError::UnknownRoleSource)
        );
        refused(glue, GLUE_TEXT, "  vals[at] = p[r * 13952 + 12800 + j];");
        refused(
            gdn,
            sources::GDN,
            "constant constexpr int GDN_NK = 16, GDN_NV = 48, GDN_DK = 128, GDN_DV = 128, GDN_TAPS = 4, GDN_MAXR = 16;",
        );
        refused(
            sattn,
            sources::ATTN,
            "constexpr int D = 256, H = 24, GQA = 12, BK = 32, KW = 2051, PW = 13952, DS = 64;",
        );
        let qmm6 = sources::qmm6();
        refused(
            attn256,
            &qmm6,
            "constexpr int BQ = 64, BK = 32, D = 256, H = 24, GQA = 12, PW = 13952;",
        );
        let counts = sources::PROMPT.replacen("threadgroup int counts[512];", "threadgroup int counts[511];", 1);
        assert!(prompt(SMALL, &counts).is_err());
        let twice = format!("{}\n// pf_offsets(\n", sources::PROMPT);
        assert!(prompt(SMALL, &twice).is_err());
    }

    fn rows_of(site: &str) -> usize {
        let bar = site.rfind('|').expect("NoRows");
        site[bar + 1..].parse().expect("NoRows")
    }

    fn want35(e: &Entry) -> Option<[[u32; 3]; 2]> {
        let f = e.file;
        let r = rows_of(e.site) as u32;
        let bar = e.site.rfind('|').expect("NoRows");
        let mix = e.site[..bar].ends_with("mix");
        let grid = if starts(f, "qa_embed_rows_") || starts(f, "q4_hc_norm_") {
            [[2048, r, 1], [256, 1, 1]]
        } else if starts(f, "qa_ple_lookup_") {
            [[128, 16, r], [128, 1, 1]]
        } else if starts(f, "q4_ple_gate_") {
            [[1024, r, 1], [256, 1, 1]]
        } else if starts(f, "q4_ple_conv_") {
            [[8192, r, 1], [256, 1, 1]]
        } else if starts(f, "qa_hc_down_row_") {
            [[if mix { 8 * 1024 } else { 9 * 1024 }, 8, r], [1024, 1, 1]]
        } else if starts(f, "qa_hc_down_mma_") {
            [[if mix { 32 * 256 } else { 33 * 256 }, 8, r.div_ceil(8)], [256, 1, 1]]
        } else if starts(f, "qa_hc_up_row_") {
            [[65536, 1, r], [256, 1, 1]]
        } else if starts(f, "qa_hc_up_mma_") {
            [[if r <= 4 { 256 * 128 } else { 128 * 128 }, r.div_ceil(8), 1], [128, 1, 1]]
        } else if starts(f, "q4_gdn_") {
            [[32768, 1, 1], [1024, 1, 1]]
        } else if starts(f, "q4_attn_prep_") {
            [[256, 22, r], [256, 1, 1]]
        } else if starts(f, "q4_attn_parts_") {
            [[4096, r, 16], [256, 1, 1]]
        } else if starts(f, "q4_attn_merge_gate_") {
            [[256, 16, r], [256, 1, 1]]
        } else if starts(f, "q4_router_float_") {
            [[8448, 1, 1], [256, 1, 1]]
        } else if starts(f, "qa_expert_gateup_") {
            [[64, 64, r * 9], [64, 1, 1]]
        } else if starts(f, "qa_expert_down_y_") {
            [[64, 256, (r * 9).div_ceil(2)], [64, 1, 1]]
        } else {
            return None;
        };
        Some(grid)
    }

    /// Mirrors `shape_sources_test.zig:265`.
    #[test]
    fn shape_roles_125b_entries_are_the_recorded_ones_and_the_formulas_reproduce_every_recorded_grid() {
        for e in ENTRIES {
            let got = shape_roles::entry_for(BIG, *e);
            assert_eq!(e.site, got.site);
            assert_eq!(e.grid, got.grid);
            assert_eq!(e.tg, got.tg);
            let rebuilt = shape_roles::derived(BIG, *e);
            assert_eq!(e.grid, rebuilt.grid);
            assert_eq!(e.tg, rebuilt.tg);
        }
    }

    /// Mirrors `shape_sources_test.zig:274`.
    #[test]
    fn shape_roles_every_35b_grid_and_threadgroup_is_the_exact_formula_and_no_other_field_moves() {
        let mut specialized = 0usize;
        for e in ENTRIES {
            let got = shape_roles::entry_for(SMALL, *e);
            assert_eq!(e.site, got.site);
            assert_eq!(e.function, got.function);
            assert_eq!(e.file, got.file);
            assert!(std::ptr::eq(e.inputs.as_ptr(), got.inputs.as_ptr()));
            assert!(std::ptr::eq(e.outputs.as_ptr(), got.outputs.as_ptr()));
            assert!(std::ptr::eq(e.meta.as_ptr(), got.meta.as_ptr()));
            if let Some(want) = want35(e) {
                assert_eq!(want[0], got.grid);
                assert_eq!(want[1], got.tg);
                specialized += 1;
            } else {
                assert!(
                    independent(e.file) || starts(e.file, "q4_rms_rows_"),
                    "unclassified {}",
                    e.file
                );
                assert_eq!(e.grid, got.grid);
                assert_eq!(e.tg, got.tg);
            }
        }
        assert_eq!(576, specialized);
    }

    fn declared(text: &str, name: &str) -> usize {
        let key = format!("constexpr int {name} = ");
        let at = text.find(&key).expect("NoConstant") + key.len();
        let end = at + text[at..].bytes().take_while(u8::is_ascii_digit).count();
        text[at..end].parse().expect("NoConstant")
    }

    /// Mirrors `shape_sources_test.zig:303`.
    #[test]
    fn shape_roles_grids_tile_exactly_what_the_adapted_kernels_declare_and_the_down_and_up_kernels_agree() {
        let mut cache: std::collections::HashMap<&'static str, String> = std::collections::HashMap::new();
        let up_row = first_with("qa_hc_up_row_");
        let up = decode_role(SMALL, up_row.name, up_row.text).unwrap().into_owned();
        assert_eq!(SMALL.hidden, declared(&up, "D"));
        assert_eq!(SMALL.hidden / 256, 8);
        for e in ENTRIES {
            let f = e.file;
            if independent(f) || starts(f, "q4_rms_rows_") {
                continue;
            }
            let text = cache.entry(f).or_insert_with(|| {
                decode_role(SMALL, f, raw_of(f)).unwrap().into_owned()
            });
            let got = shape_roles::entry_for(SMALL, *e);
            let g = got.grid;
            let t = got.tg;
            let r = rows_of(e.site);
            if starts(f, "qa_hc_down_") {
                let per: usize = if starts(f, "qa_hc_down_row_") { 32 } else { 8 };
                assert_eq!(declared(text, "ND").div_ceil(per), (g[0] / t[0]) as usize);
                assert_eq!(declared(&up, "KS"), g[1] as usize);
                assert_eq!(declared(text, "S") * declared(text, "D") / 1024, g[1] as usize);
                assert_eq!(declared(text, "D"), declared(&up, "D"));
            } else if starts(f, "qa_hc_up_row_") {
                assert_eq!(declared(text, "LOW"), t[0] as usize);
                assert_eq!(declared(text, "D") / 8, (g[0] / t[0]) as usize);
            } else if starts(f, "qa_hc_up_mma_") {
                assert_eq!(declared(text, "D") / declared(text, "DT"), (g[0] / t[0]) as usize);
                assert_eq!(32 * declared(text, "S"), t[0] as usize);
            } else if starts(f, "q4_gdn_") {
                assert_eq!(declared(text, "NV"), (g[0] / t[0]) as usize);
            } else if starts(f, "q4_attn_prep_") {
                assert_eq!(
                    declared(text, "NQ") + declared(text, "NKV") + declared(text, "NI"),
                    g[1] as usize
                );
            } else if starts(f, "q4_attn_parts_") {
                assert_eq!(declared(text, "H") * declared(text, "D"), g[0] as usize);
            } else if starts(f, "q4_attn_merge_gate_") {
                assert_eq!(declared(text, "H"), g[1] as usize);
            } else if starts(f, "q4_router_float_") {
                assert_eq!(declared(text, "NE").div_ceil(8), (g[0] / t[0]) as usize);
                assert_eq!(declared(text, "T"), t[0] as usize);
            } else if starts(f, "qa_expert_gateup_") {
                assert_eq!(declared(text, "N"), 8 * g[1] as usize);
                assert_eq!(
                    r * (declared(text, "TOPK") + declared(text, "SHARED")),
                    g[2] as usize
                );
            } else if starts(f, "qa_expert_down_y_") {
                assert_eq!(declared(text, "D"), 8 * g[1] as usize);
                assert_eq!(
                    (r * (declared(text, "TOPK") + 1) + 1) / declared(text, "SG"),
                    g[2] as usize
                );
            } else if starts(f, "qa_embed_rows_") {
                assert_eq!(declared(text, "DIMS"), g[0] as usize);
            } else if starts(f, "qa_ple_lookup_") {
                assert_eq!(declared(text, "DIMS"), g[0] as usize);
                assert_eq!(declared(text, "DIMS"), t[0] as usize);
                assert_eq!(declared(text, "H"), g[1] as usize);
            } else if starts(f, "q4_hc_norm_") {
                assert_eq!(declared(text, "D"), g[0] as usize);
            }
        }
    }
}
