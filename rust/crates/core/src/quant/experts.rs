//! A MoE layer's router rows and its affine experts stacked with the shared
//! expert last, any table with has/get/width.
//!
//! Port of `zig/src/core/quant/experts.zig`'s types, `sliceRank` and the
//! router rows (the host half). `experts` and `routed` wait on the helper
//! chain they walk.

use crate::quant::aggregate::{self, Registry};
use crate::quant::mlx_dequant;
use crate::quant::mlx_geometry;
use crate::quant::mlx_widths;
use crate::quant::slice;
use crate::quant::{convert, types};
use tensorfold_safetensors::{DType, Tensor};

/// The shared expert's own projections, at its own (bits, group): gate and up
/// joined along N, then its down (experts.zig:17 Separate).
#[derive(Clone, Debug)]
pub struct Separate<'a> {
    pub gate_up: mlx_dequant::Packed<'a>,
    pub down: mlx_dequant::Packed<'a>,
}

/// A layer's experts, shared last in `fused`/`down`, or beside them in
/// `separate` at another width (then E, not E+1) (experts.zig:20 Experts).
#[derive(Clone, Debug)]
pub struct Experts<'a> {
    pub fused: aggregate::Host<'a>,
    pub gated: bool,
    pub down: aggregate::Host<'a>,
    /// The expert MLP's inner width (rows of the gate, and of the up).
    pub width: usize,
    /// The model width (rows of the down).
    pub dims: usize,
    /// E + 1 when the shared expert is in the stack, E when it runs beside it.
    pub count: usize,
    /// The shared expert at its own width; none when it stacks.
    pub separate: Option<Separate<'a>>,
}

/// The router rows [E + 1, D] with the shared gate last, in bf16 and widened
/// to `rows32`; `remap` is a rank's own ids (experts.zig:35 Routed; upstream
/// stores the remap as a tensor, the port owns its words).
#[derive(Clone, Debug)]
pub struct Routed<'a> {
    pub router: Tensor<'a>,
    pub rows32: Tensor<'a>,
    pub experts: Experts<'a>,
    pub top_k: usize,
    pub remap: Option<Vec<i32>>,
}

/// What the router's rows are checked against: the routed experts, the model
/// width, the experts a token takes (experts.zig:38 Shape).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shape {
    pub experts: usize,
    pub hidden: usize,
    pub top_k: usize,
}

/// One router's rows [R, D] as fp32 (experts.zig:41 routerRows).
#[derive(Clone, Debug)]
pub struct RouterRows {
    pub data: Vec<f32>,
    pub rows: usize,
    pub cols: usize,
}

/// The routed stack's and the shared expert's tensor for one suffix; `same`
/// says they share (bits, group) (experts.zig:60 Pair).
#[derive(Clone, Debug)]
pub struct Pair<'a> {
    pub mine: Tensor<'a>,
    pub one: Tensor<'a>,
}

/// The two tensors of one suffix, the stack's and the shared expert's, the
/// shared one's leading unit row dropped and the ranks checked
/// (experts.zig:62 pair).
///
/// # Errors
/// The registry's refusal, or a shared expert that does not stack.
pub fn pair<'a, R: Registry>(
    t: &'a R,
    stack_key: &str,
    shared: &str,
    suffix: &str,
    same: bool,
) -> Result<Pair<'a>, types::Error> {
    let mut mine = t.get(&format!("{stack_key}{suffix}"))?;
    let mut one = t.get(&format!("{shared}{suffix}"))?;
    if mine.dtype == DType::U32 {
        mine.dtype = DType::I32;
    }
    if one.dtype == DType::U32 {
        one.dtype = DType::I32;
    }
    if one.shape.len() == mine.shape.len() && one.shape[0] == 1 {
        one.shape = &one.shape[1..];
    }
    let inner = one.shape.len().saturating_sub(1);
    if mine.shape.len() != one.shape.len() + 1 || mine.shape[1..1 + inner] != one.shape[..inner] {
        types::refuse(stack_key, "does not stack with the shared expert")?;
    }
    if same && mine.shape[mine.shape.len() - 1] != one.shape[inner] {
        types::refuse(stack_key, "does not stack with the shared expert")?;
    }
    Ok(Pair { mine, one })
}

/// `srcs` stacked per expert along N; `with_shared` appends the shared expert
/// as expert E, else routed experts only (experts.zig:88 stack). The port's
/// bytes are leaked into the caller's lifetime, as its slice cuts are.
///
/// # Errors
/// An overflowing expert, row or byte count.
pub fn stack(
    srcs: &[Pair<'_>],
    dtype: DType,
    with_shared: bool,
) -> Result<Tensor<'static>, types::Error> {
    let fail = || types::Error::UnexpectedTensor;
    let count = if with_shared {
        srcs[0].mine.shape[0].checked_add(1).ok_or_else(fail)?
    } else {
        srcs[0].mine.shape[0]
    };
    let rest = srcs[0].mine.shape[2];
    let mut rows: usize = 0;
    for s in srcs {
        rows = rows.checked_add(s.mine.shape[1]).ok_or_else(fail)?;
    }
    if u32::try_from(rows).is_err() {
        return Err(fail());
    }
    let size = dtype.size();
    let values = mlx_geometry::product(
        mlx_geometry::product(count, rows).map_err(|_| fail())?,
        rest,
    )
    .map_err(|_| fail())?;
    let mut out = vec![0u8; mlx_geometry::product(values, size).map_err(|_| fail())?];
    let mut at: usize = 0;
    for e in 0..count {
        for s in srcs {
            let n = s.mine.shape[1] * rest;
            let shared_row = with_shared && e + 1 == count;
            let tensor = if shared_row { &s.one } else { &s.mine };
            let bytes = tensor.dtype.size();
            let src = if shared_row {
                tensor.data
            } else {
                &tensor.data[e * n * bytes..][..n * bytes]
            };
            if tensor.dtype == dtype {
                out[at..][..src.len()].copy_from_slice(src);
            } else {
                convert::widen_into(
                    &mut out[at..][..n * size],
                    &Tensor {
                        dtype: tensor.dtype,
                        shape: &[n],
                        data: src,
                    },
                )
                .map_err(|_| fail())?;
            }
            at += n * size;
        }
    }
    let shape: &'static [usize] = Box::leak(vec![count, rows, rest].into_boxed_slice());
    let data: &'static [u8] = Box::leak(out.into_boxed_slice());
    Ok(Tensor { dtype, shape, data })
}

/// A projection's (rows, columns) as the fallback's preflight reads them
/// from the group tables (experts.zig:156 Side).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Side {
    pub rows: usize,
    pub columns: usize,
}

/// One affine side as the fallback checks it itself: (rows, columns) of a
/// device-readable packed projection (experts.zig:159 sideShape).
fn side_shape<R: Registry>(t: &R, key: &str) -> Option<Side> {
    let w = t.width(key).ok()?;
    let words = t.get(&format!("{key}.weight")).ok()?;
    let scales = t.get(&format!("{key}.scales")).ok()?;
    let biases = t.get(&format!("{key}.biases")).ok()?;
    mlx_geometry::shape(
        &words,
        &scales,
        &biases,
        usize::from(w.bits),
        usize::from(w.group),
        false,
    )
    .ok()?;
    Some(Side {
        rows: words.shape[0],
        columns: scales.shape[1] * usize::from(w.group),
    })
}

/// Two rank-2 tensors of the same row length concatenated along N
/// (experts.zig:200 stackHosts).
fn stack_hosts(top: &Tensor<'_>, under: &Tensor<'_>) -> Result<Tensor<'static>, types::Error> {
    if top.dtype != under.dtype
        || top.shape.len() != 2
        || under.shape.len() != 2
        || top.shape[1] != under.shape[1]
    {
        return Err(types::Error::UnexpectedTensor);
    }
    let mut bytes = Vec::with_capacity(top.data.len() + under.data.len());
    bytes.extend_from_slice(top.data);
    bytes.extend_from_slice(under.data);
    let shape: &'static [usize] =
        Box::leak(vec![top.shape[0] + under.shape[0], top.shape[1]].into_boxed_slice());
    Ok(Tensor {
        dtype: top.dtype,
        shape,
        data: Box::leak(bytes.into_boxed_slice()),
    })
}

/// Two rank-2 hosts of one width joined along N (gate rows first, then up),
/// as the experts' fused side is (experts.zig:189 joinHost).
fn join_host(
    gate: &mlx_dequant::Packed<'_>,
    up: &mlx_dequant::Packed<'_>,
) -> Result<mlx_dequant::Packed<'static>, types::Error> {
    let gate = gate.host();
    let up = up.host();
    Ok(mlx_dequant::Packed::from_host(mlx_dequant::Host {
        words: stack_hosts(&gate.words, &up.words)?,
        scales: stack_hosts(&gate.scales, &up.scales)?,
        biases: stack_hosts(&gate.biases, &up.biases)?,
        bits: gate.bits,
        group: gate.group,
    }))
}

/// The shared expert at its own widths; a side no format reads, or widths off
/// the model's, refuses unloaded (experts.zig:171 separate).
///
/// # Errors
/// `UnexpectedTensor` for a missing or misfit side, or a gate/up width
/// mismatch refused by name.
pub fn separate<'a, R: Registry>(
    t: &'a R,
    keys: &[&str],
    width: usize,
    dims: usize,
) -> Result<Separate<'a>, types::Error> {
    let sides: [Option<Side>; 3] =
        std::array::from_fn(|i| keys.get(i).copied().and_then(|key| side_shape(t, key)));
    if sides.iter().any(Option::is_none) {
        return Err(types::Error::UnexpectedTensor);
    }
    let (u, g, d) = (sides[0].unwrap(), sides[1].unwrap(), sides[2].unwrap());
    // gate and up one shape and the model's inputs; the down back from its
    // gate's rows to the model width
    if g.rows != u.rows || g.columns != u.columns || g.columns != width {
        return Err(types::Error::UnexpectedTensor);
    }
    if d.rows != dims || d.columns != g.rows {
        return Err(types::Error::UnexpectedTensor);
    }
    let gate = mlx_dequant::read(t, keys[1]).map_err(|_| types::Error::UnexpectedTensor)?;
    let up = mlx_dequant::read(t, keys[0]).map_err(|_| types::Error::UnexpectedTensor)?;
    let down = mlx_dequant::read(t, keys[2]).map_err(|_| types::Error::UnexpectedTensor)?;
    if gate.bits != up.bits || gate.group != up.group {
        types::refuse(keys[1], "shared expert's gate and up differ")?;
    }
    Ok(Separate {
        gate_up: join_host(&gate, &up)?,
        down,
    })
}

/// One projection's tensors, checked against (bits, group)
/// (experts.zig:132 Part).
#[derive(Clone, Debug)]
pub struct Part<'a> {
    pub words: Pair<'a>,
    pub scales: Pair<'a>,
    pub biases: Pair<'a>,
}

/// The routed stack's input columns: its gate/up tables' columns times the
/// stack's group (experts.zig:151 colsStack).
pub fn cols_stack(p: &Part<'_>, w: mlx_widths::Width) -> usize {
    p.scales.mine.shape[2] * usize::from(w.group)
}

/// One projection's tensors, checked as the affine side checks them
/// (experts.zig:134 part).
///
/// # Errors
/// The registry's refusal, a shared expert that does not stack, or a packed
/// stack whose geometry the width cannot describe.
pub fn part<'a, R: Registry>(
    t: &'a R,
    stack_key: &str,
    shared: &str,
    w: mlx_widths::Width,
    same: bool,
) -> Result<Part<'a>, types::Error> {
    let p = Part {
        words: pair(t, stack_key, shared, ".weight", same)?,
        scales: pair(t, stack_key, shared, ".scales", same)?,
        biases: pair(t, stack_key, shared, ".biases", same)?,
    };
    if mlx_geometry::shape(
        &p.words.mine,
        &p.scales.mine,
        &p.biases.mine,
        usize::from(w.bits),
        usize::from(w.group),
        true,
    )
    .is_err()
    {
        types::refuse(
            stack_key,
            "packed stack has incompatible or unrepresentable geometry",
        )?;
    }
    Ok(p)
}

/// The stacked host tensors of `parts`: the routed experts, and the shared one
/// last when `with_shared` is set (experts.zig:215 side).
///
/// # Errors
/// The stack's own refusal.
pub fn side(
    parts: &[Part<'_>],
    w: mlx_widths::Width,
    with_shared: bool,
) -> Result<aggregate::Host<'static>, types::Error> {
    let words: Vec<Pair<'_>> = parts.iter().map(|p| p.words.clone()).collect();
    let scales: Vec<Pair<'_>> = parts.iter().map(|p| p.scales.clone()).collect();
    let biases: Vec<Pair<'_>> = parts.iter().map(|p| p.biases.clone()).collect();
    let n = parts.len();
    let dtype = table_dtype(&scales[..n], &biases[..n]);
    Ok(aggregate::Host::Mlx(mlx_dequant::Packed::from_host(
        mlx_dequant::Host {
            words: stack(&words, DType::I32, with_shared)?,
            scales: stack(&scales, dtype, with_shared)?,
            biases: stack(&biases, dtype, with_shared)?,
            bits: w.bits,
            group: w.group,
        },
    )))
}

/// The dtype the group tables of `srcs` share, or fp32 when they differ or
/// the kernels do not read them as stored (experts.zig:123 tableDtype).
pub fn table_dtype(srcs: &[Pair<'_>], other: &[Pair<'_>]) -> DType {
    let first = srcs[0].mine.dtype;
    for list in [srcs, other] {
        for s in list {
            if s.mine.dtype != first || s.one.dtype != first {
                return DType::F32;
            }
        }
    }
    if convert::table_dtype(first) {
        first
    } else {
        DType::F32
    }
}

/// Whether the shared expert of `key` packs at the stack's width `w`, so its
/// tensors stack into it (experts.zig:82 sameWidth).
///
/// # Errors
/// The registry's width refusal.
pub fn same_width<R: Registry>(
    t: &R,
    key: &str,
    w: mlx_widths::Width,
) -> Result<bool, types::Error> {
    let one = t.width(key)?;
    Ok(one.bits == w.bits && one.group == w.group)
}

/// Input columns of an MLX host: its group tables' columns times the group
/// (experts.zig:146 cols).
pub fn cols(h: &mlx_dequant::Host<'_>) -> usize {
    h.scales.shape[1] * usize::from(h.group)
}

/// Why a router read refused (the source's, the convert's or the dequant's).
#[derive(Debug)]
pub enum RouterError {
    Tensor(types::Error),
    Convert(convert::Error),
    Mlx(mlx_dequant::Error),
}

impl std::fmt::Display for RouterError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            RouterError::Tensor(e) => e.fmt(f),
            RouterError::Convert(e) => e.fmt(f),
            RouterError::Mlx(e) => e.fmt(f),
        }
    }
}

impl std::error::Error for RouterError {}

impl From<types::Error> for RouterError {
    fn from(e: types::Error) -> Self {
        RouterError::Tensor(e)
    }
}

impl From<convert::Error> for RouterError {
    fn from(e: convert::Error) -> Self {
        RouterError::Convert(e)
    }
}

impl From<mlx_dequant::Error> for RouterError {
    fn from(e: mlx_dequant::Error) -> Self {
        RouterError::Mlx(e)
    }
}

/// One router's rows as fp32: a float tensor as stored, or an affine group
/// table unpacked (experts.zig:41 routerRows).
///
/// # Errors
/// The registry's refusal, the widening's, the dequant's, or a router
/// weight that is not two-dimensional.
pub fn router_rows<R: Registry>(t: &R, key: &str) -> Result<RouterRows, RouterError> {
    let weight = t.get(&format!("{key}.weight"))?;
    if convert::is_float(weight.dtype) {
        if weight.shape.len() != 2 {
            types::refuse(key, "router weight must be (rows, hidden)")?;
        }
        let wide = convert::float32(&weight)?;
        let data: Vec<f32> = (0..wide.len() / 4)
            .map(|i| convert::load(tensorfold_safetensors::DType::F32, &wide, i))
            .collect();
        return Ok(RouterRows {
            data,
            rows: weight.shape[0],
            cols: weight.shape[1],
        });
    }
    let group = t.width(key)?.group as usize;
    let scale = t.get(&format!("{key}.scales"))?;
    let bias = t.get(&format!("{key}.biases"))?;
    let data = mlx_dequant::dequant(&weight, &scale, &bias, group)?;
    Ok(RouterRows {
        data,
        rows: weight.shape[0],
        cols: scale.shape[1] * group,
    })
}

/// Why a routed read refused: the router's, the experts' or the source's.
#[derive(Debug)]
pub enum RoutedError {
    Router(RouterError),
    Experts(ExpertsError),
}

impl std::fmt::Display for RoutedError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            RoutedError::Router(e) => e.fmt(f),
            RoutedError::Experts(e) => e.fmt(f),
        }
    }
}

impl std::error::Error for RoutedError {}

impl From<RouterError> for RoutedError {
    fn from(e: RouterError) -> Self {
        RoutedError::Router(e)
    }
}

impl From<ExpertsError> for RoutedError {
    fn from(e: ExpertsError) -> Self {
        RoutedError::Experts(e)
    }
}

impl From<types::Error> for RoutedError {
    fn from(e: types::Error) -> Self {
        RoutedError::Experts(ExpertsError::Tensor(e))
    }
}

/// `_routed`: router rows [E + 1, D] in bf16 (the shared expert's gate row
/// last), widened once, and the experts (experts.zig:291 routed).
///
/// # Errors
/// The router's or the experts' refusal, or rows that do not fit E + 1 by
/// hidden (refused by name).
pub fn routed<'a, R: Registry>(t: &'a R, prefix: &str, spec: Shape) -> Result<Routed<'a>, RoutedError> {
    let gate = router_rows(t, &format!("{prefix}gate"))?;
    let shared_gate = router_rows(t, &format!("{prefix}shared_expert_gate"))?;
    let rows = gate.rows + shared_gate.rows;
    if gate.cols != shared_gate.cols || rows != spec.experts + 1 || gate.cols != spec.hidden {
        types::refuse(prefix, "router rows do not fit E + 1 by hidden")?;
    }
    let mut router = vec![0u8; rows * gate.cols * 2];
    let mut rows32 = vec![0u8; rows * gate.cols * 4];
    let mut at = 0;
    for part_rows in [&gate.data, &shared_gate.data] {
        for v in part_rows {
            let half = convert::bf16(*v);
            router[2 * at..][..2].copy_from_slice(&half.to_le_bytes());
            rows32[4 * at..][..4].copy_from_slice(&(u32::from(half) << 16).to_le_bytes());
            at += 1;
        }
    }
    let ex = experts(t, prefix)?;
    // a shared expert beside the stack has no router row of its own to count
    // against E + 1: the gate row is its own
    if ex.count != rows && !(ex.count + 1 == rows && ex.separate.is_some()) {
        types::refuse(prefix, "router and experts disagree on E + 1")?;
    }
    let shape: &'static [usize] = Box::leak(vec![rows, gate.cols].into_boxed_slice());
    Ok(Routed {
        router: Tensor {
            dtype: DType::BF16,
            shape,
            data: Box::leak(router.into_boxed_slice()),
        },
        rows32: Tensor {
            dtype: DType::F32,
            shape,
            data: Box::leak(rows32.into_boxed_slice()),
        },
        experts: ex,
        top_k: spec.top_k,
        remap: None,
    })
}

/// Why a layer's experts refused (the source's set and the dialect's).
#[derive(Debug)]
pub enum ExpertsError {
    Tensor(types::Error),
    UnsupportedQuantization,
}

impl std::fmt::Display for ExpertsError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ExpertsError::Tensor(e) => e.fmt(f),
            ExpertsError::UnsupportedQuantization => f.write_str("UnsupportedQuantization"),
        }
    }
}

impl std::error::Error for ExpertsError {}

impl From<types::Error> for ExpertsError {
    fn from(e: types::Error) -> Self {
        ExpertsError::Tensor(e)
    }
}

/// `_experts`: a layer's E + 1 affine experts, the shared one last, gate and
/// up fused per expert (experts.zig:236 experts).
///
/// # Errors
/// The registry's refusal, an unsupported quantization, or a gate/up
/// disagreement refused by name.
pub fn experts<'a, R: Registry>(t: &'a R, prefix: &str) -> Result<Experts<'a>, ExpertsError> {
    let mine = format!("{prefix}switch_mlp.");
    let shared = format!("{prefix}shared_expert.");
    if !t.has(&format!("{mine}up_proj.weight")) {
        if t.has(&format!("{mine}up_proj.qweight")) {
            return Err(ExpertsError::UnsupportedQuantization);
        }
        let _ = t.get(&format!("{mine}up_proj.weight"))?;
    }
    let gated = t.has(&format!("{mine}gate_proj.weight"));
    let keys = ["up_proj", "gate_proj", "down_proj"];
    let routed_keys: Vec<String> = keys.iter().map(|k| format!("{mine}{k}")).collect();
    let shared_keys: Vec<String> = keys.iter().map(|k| format!("{shared}{k}")).collect();
    let up_w = t.width(&routed_keys[0])?;
    let down_w = t.width(&routed_keys[2])?;
    if gated && t.width(&routed_keys[1])? != up_w {
        types::refuse(&mine, "gate and up differ in width")?;
    }
    // one width throughout stacks the shared expert in as expert E; another
    // leaves it beside the stack
    let mut joined = same_width(t, &shared_keys[0], up_w)?;
    if joined && gated {
        joined = same_width(t, &shared_keys[1], up_w)?;
    }
    if joined {
        joined = same_width(t, &shared_keys[2], down_w)?;
    }
    let up = part(t, &routed_keys[0], &shared_keys[0], up_w, joined)?;
    let down = part(t, &routed_keys[2], &shared_keys[2], down_w, joined)?;
    let mut fused_parts: Vec<Part<'_>> = vec![up.clone()];
    if gated {
        let gate = part(t, &routed_keys[1], &shared_keys[1], up_w, joined)?;
        if gate.words.mine.shape[..3] != up.words.mine.shape[..3] {
            types::refuse(&mine, "gate and up differ in shape")?;
        }
        fused_parts.insert(0, gate);
    }
    let n = fused_parts.len();
    if !joined {
        return Ok(Experts {
            fused: side(&fused_parts[..n], up_w, false)?,
            gated,
            down: side(std::slice::from_ref(&down), down_w, false)?,
            width: up.words.mine.shape[1],
            dims: down.words.mine.shape[1],
            count: up.words.mine.shape[0],
            separate: Some(separate(
                t,
                &shared_keys.iter().map(String::as_str).collect::<Vec<_>>(),
                cols_stack(&up, up_w),
                down.words.mine.shape[1],
            )?),
        });
    }
    Ok(Experts {
        fused: side(&fused_parts[..n], up_w, true)?,
        gated,
        down: side(std::slice::from_ref(&down), down_w, true)?,
        width: up.words.mine.shape[1],
        dims: down.words.mine.shape[1],
        count: up.words.mine.shape[0] + 1,
        separate: None,
    })
}

/// A rank's contiguous routed experts, the shared one on rank 0, and the
/// remap to its own ids (-1: another rank's) (experts.zig:321 sliceRank).
///
/// # Errors
/// [`aggregate::SliceError::UnevenSplit`] when the experts do not split
/// evenly, or [`aggregate::SliceError::Unsupported`] for a format whose stack
/// cut is not ported.
pub fn slice_rank(x: &mut Routed<'_>, r: slice::Rank) -> Result<(), aggregate::SliceError> {
    // a shared expert beside the stack is not part of the stack's count, so
    // the stack holds E routed experts there
    let total = x.experts.count - usize::from(x.experts.separate.is_none());
    let part_n = slice::even(total, r.world, "experts")?;
    x.experts.fused = aggregate::slice_stack(x.experts.fused.clone(), r, part_n)?;
    x.experts.down = aggregate::slice_stack(x.experts.down.clone(), r, part_n)?;
    x.experts.count = part_n + usize::from(r.rank == 0 && x.experts.separate.is_none());
    // the shared expert beside the stack belongs to rank 0 alone
    if x.experts.separate.is_some() {
        x.experts.separate = if r.rank == 0 {
            x.experts.separate.clone()
        } else {
            None
        };
    }
    let mut remap = vec![-1i32; total + 1];
    for i in 0..part_n {
        remap[r.rank * part_n + i] = i as i32;
    }
    // the shared expert is this rank's last stacked expert only when it
    // stacks; beside the stack it is -1 (no item)
    if r.rank == 0 && x.experts.separate.is_none() {
        remap[total] = part_n as i32;
    }
    x.remap = Some(remap);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    static WORDS: [u8; 3 * 2 * 4 * 4] = [0; 96];
    static TABLES: [u8; 3 * 2 * 2 * 2] = [0; 24];
    static W_SHAPE: [usize; 3] = [3, 2, 4];
    static T_SHAPE: [usize; 3] = [3, 2, 2];
    static ROUTER_SHAPE: [usize; 2] = [3, 4];
    static ROWS32_SHAPE: [usize; 2] = [3, 4];
    static ROUTER: [u8; 24] = [0; 24];
    static ROWS32: [u8; 48] = [0; 48];

    /// A three-expert MLX stack (two routed, the shared last) of 2-bit words.
    fn host() -> mlx_dequant::Host<'static> {
        mlx_dequant::Host {
            words: Tensor {
                dtype: DType::U32,
                shape: &W_SHAPE,
                data: &WORDS,
            },
            scales: Tensor {
                dtype: DType::BF16,
                shape: &T_SHAPE,
                data: &TABLES,
            },
            biases: Tensor {
                dtype: DType::BF16,
                shape: &T_SHAPE,
                data: &TABLES,
            },
            bits: 2,
            group: 32,
        }
    }

    fn routed() -> Routed<'static> {
        Routed {
            router: Tensor {
                dtype: DType::BF16,
                shape: &ROUTER_SHAPE,
                data: &ROUTER,
            },
            rows32: Tensor {
                dtype: DType::F32,
                shape: &ROWS32_SHAPE,
                data: &ROWS32,
            },
            experts: Experts {
                fused: aggregate::Host::Mlx(mlx_dequant::Packed::from_host(host())),
                gated: false,
                down: aggregate::Host::Mlx(mlx_dequant::Packed::from_host(host())),
                width: 4,
                dims: 4,
                count: 3,
                separate: None,
            },
            top_k: 2,
            remap: None,
        }
    }

    /// Two ranks share the routed stack; rank 0 keeps the shared expert and
    /// each rank's remap names its own ids (experts.zig:321).
    #[test]
    fn a_rank_slices_its_experts_and_keeps_the_shared_one_on_rank_zero() {
        let mut rank0 = routed();
        slice_rank(&mut rank0, slice::Rank { rank: 0, world: 2 }).unwrap();
        assert_eq!(rank0.experts.count, 2);
        assert_eq!(rank0.remap, Some(vec![0, -1, 1]));
        match &rank0.experts.fused {
            aggregate::Host::Mlx(p) => assert_eq!(p.words.shape[0], 2),
            other => panic!("unexpected {other:?}"),
        }

        let mut rank1 = routed();
        slice_rank(&mut rank1, slice::Rank { rank: 1, world: 2 }).unwrap();
        assert_eq!(rank1.experts.count, 1);
        assert_eq!(rank1.remap, Some(vec![-1, 0, -1]));
        match &rank1.experts.fused {
            aggregate::Host::Mlx(p) => assert_eq!(p.words.shape[0], 1),
            other => panic!("unexpected {other:?}"),
        }

        // an uneven stack refuses
        let mut odd = routed();
        odd.experts.count = 4;
        assert_eq!(
            slice_rank(&mut odd, slice::Rank { rank: 0, world: 2 }).err(),
            Some(aggregate::SliceError::UnevenSplit)
        );
    }

    struct Map {
        router: Vec<u8>,
    }

    static ROUTER_WORDS: [u8; 64] = [0; 64];
    static ROUTER_TABLE: [u8; 8] = [0; 8];

    impl Registry for Map {
        fn get(&self, key: &str) -> Result<Tensor<'_>, types::Error> {
            match key {
                "f.weight" => Ok(Tensor {
                    dtype: DType::F32,
                    shape: &[2, 3],
                    data: &self.router,
                }),
                "q.weight" => Ok(Tensor {
                    dtype: DType::U32,
                    shape: &[2, 8],
                    data: &ROUTER_WORDS,
                }),
                "q.scales" | "q.biases" => Ok(Tensor {
                    dtype: DType::BF16,
                    shape: &[2, 2],
                    data: &ROUTER_TABLE,
                }),
                _ => Err(types::Error::UnexpectedTensor),
            }
        }
        fn has(&self, key: &str) -> bool {
            key.starts_with("q.")
        }
        fn width(&self, key: &str) -> Result<crate::quant::mlx_widths::Width, types::Error> {
            if key == "q" {
                Ok(crate::quant::mlx_widths::Width { bits: 4, group: 32 })
            } else {
                Err(types::Error::UnexpectedTensor)
            }
        }
    }

    /// A float router is widened as stored; an affine one is unpacked with
    /// its group table (experts.zig:41).
    #[test]
    fn the_router_rows_are_read_float_or_unpacked() {
        let values = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
        let map = Map {
            router: values.iter().flat_map(|v| v.to_le_bytes()).collect(),
        };
        let rows = router_rows(&map, "f").unwrap();
        assert_eq!(rows.data, values);
        assert_eq!((rows.rows, rows.cols), (2, 3));
        let q = router_rows(&map, "q").unwrap();
        assert_eq!((q.rows, q.cols), (2, 64));
        assert_eq!(q.data.len(), 2 * 64);
        assert!(q.data.iter().all(|v| *v == 0.0));
    }

    /// The width helpers: a shared expert packs at the stack's width only when
    /// both halves agree, and a host's input columns are its table columns by
    /// its group (experts.zig:82, 146).
    #[test]
    fn the_width_helpers_compare_and_count() {
        let map = Map {
            router: vec![0; 24],
        };
        let at4 = mlx_widths::Width { bits: 4, group: 32 };
        assert!(same_width(&map, "q", at4).unwrap());
        assert!(!same_width(&map, "q", mlx_widths::Width { bits: 8, group: 32 }).unwrap());
        assert!(same_width(&map, "unknown", at4).is_err());
        let host = mlx_dequant::Host {
            words: Tensor {
                dtype: DType::U32,
                shape: &[2, 8],
                data: &WORDS,
            },
            scales: Tensor {
                dtype: DType::BF16,
                shape: &[2, 5],
                data: &ROUTER_TABLE,
            },
            biases: Tensor {
                dtype: DType::BF16,
                shape: &[2, 5],
                data: &ROUTER_TABLE,
            },
            bits: 4,
            group: 32,
        };
        assert_eq!(cols(&host), 160);
    }

    struct Stack;

    static STACK_WORDS: [u8; 64] = [0; 64];
    static STACK_TABLE: [u8; 8] = [0; 8];
    static SHARED_TABLE: [u8; 8] = [0; 8];
    static MINE_W: [usize; 3] = [2, 8, 2];
    static MINE_T: [usize; 3] = [2, 2, 2];
    static SHARED_W: [usize; 3] = [1, 8, 2];
    static SHARED_T: [usize; 3] = [1, 2, 2];

    impl Registry for Stack {
        fn get(&self, key: &str) -> Result<Tensor<'_>, types::Error> {
            match key {
                "s.weight" => Ok(Tensor {
                    dtype: DType::U32,
                    shape: &MINE_W,
                    data: &STACK_WORDS,
                }),
                "s.scales" => Ok(Tensor {
                    dtype: DType::BF16,
                    shape: &MINE_T,
                    data: &STACK_TABLE,
                }),
                "s.biases" => Ok(Tensor {
                    dtype: DType::BF16,
                    shape: &MINE_T,
                    data: &STACK_TABLE,
                }),
                "one.weight" => Ok(Tensor {
                    dtype: DType::U32,
                    shape: &SHARED_W,
                    data: &STACK_WORDS,
                }),
                "one.scales" => Ok(Tensor {
                    dtype: DType::BF16,
                    shape: &SHARED_T,
                    data: &SHARED_TABLE,
                }),
                "one.biases" => Ok(Tensor {
                    dtype: DType::BF16,
                    shape: &SHARED_T,
                    data: &SHARED_TABLE,
                }),
                "wide.weight" => Ok(Tensor {
                    dtype: DType::F16,
                    shape: &MINE_W,
                    data: &STACK_WORDS,
                }),
                "wide.scales" | "wide.biases" => Ok(Tensor {
                    dtype: DType::F16,
                    shape: &MINE_T,
                    data: &STACK_TABLE,
                }),
                "wideone.scales" | "wideone.biases" => Ok(Tensor {
                    dtype: DType::F16,
                    shape: &SHARED_T,
                    data: &SHARED_TABLE,
                }),
                _ => Err(types::Error::UnexpectedTensor),
            }
        }
        fn has(&self, key: &str) -> bool {
            key.starts_with("s.") || key.starts_with("one.") || key.starts_with("wide.")
        }
        fn width(&self, _key: &str) -> Result<mlx_widths::Width, types::Error> {
            Err(types::Error::UnexpectedTensor)
        }
    }

    /// The shared expert's leading unit row is dropped before the rank check,
    /// the words are seen as signed, and the tables' dtype is shared or fp32
    /// (experts.zig:62, 123).
    #[test]
    fn the_shared_tensor_drops_its_unit_row_and_the_table_dtype_is_chosen() {
        let t = Stack;
        let words = pair(&t, "s", "one", ".weight", true).unwrap();
        assert_eq!(words.mine.dtype, DType::I32);
        assert_eq!(words.one.shape, [8, 2]);
        let scales = pair(&t, "s", "one", ".scales", true).unwrap();
        assert_eq!(scales.one.shape, [2, 2]);
        assert_eq!(table_dtype(std::slice::from_ref(&scales), &[]), DType::BF16);
        let wide = pair(&t, "wide", "wideone", ".scales", true).unwrap();
        assert_eq!(
            table_dtype(std::slice::from_ref(&wide), std::slice::from_ref(&wide)),
            DType::F16
        );
        // a mixed table pair falls back to fp32
        assert_eq!(table_dtype(&[scales], &[wide]), DType::F32);
        // a stack that does not line up is refused by name
        assert!(pair(&t, "s", "one", ".missing", true).is_err());
    }

    /// The fused tensor: one expert's rows per source, the shared expert last,
    /// and the shape [count, rows, rest] (experts.zig:88).
    #[test]
    fn the_stack_lays_each_experts_rows_and_the_shared_one_last() {
        static MINE_SHAPE: [usize; 3] = [2, 2, 2];
        static ONE_SHAPE: [usize; 2] = [2, 2];
        let mine0: Vec<u8> = (0..32).collect();
        let mine1: Vec<u8> = (100..132).collect();
        let one0: Vec<u8> = (200..216).collect();
        let one1: Vec<u8> = (220..236).collect();
        fn pair<'a>(mine: &'a [u8], one: &'a [u8]) -> Pair<'a> {
            Pair {
                mine: Tensor {
                    dtype: DType::F32,
                    shape: &MINE_SHAPE,
                    data: mine,
                },
                one: Tensor {
                    dtype: DType::F32,
                    shape: &ONE_SHAPE,
                    data: one,
                },
            }
        }
        let fused = stack(
            &[pair(&mine0, &one0), pair(&mine1, &one1)],
            DType::F32,
            true,
        )
        .unwrap();
        assert_eq!(fused.shape, [3, 4, 2]);
        // expert 0: source 0's first row then source 1's
        assert_eq!(&fused.data[..16], &mine0[..16]);
        assert_eq!(&fused.data[16..32], &mine1[..16]);
        // the shared expert is the last row: each source's shared tensor
        let shared = 2 * 32;
        assert_eq!(&fused.data[shared..shared + 16], &one0[..]);
        assert_eq!(&fused.data[shared + 16..shared + 32], &one1[..]);
        // routed only: two experts, no shared row
        let routed = stack(&[pair(&mine0, &one0)], DType::F32, false).unwrap();
        assert_eq!(routed.shape, [2, 2, 2]);
    }

    struct Stacked;

    static E_W: [usize; 3] = [2, 2, 8];
    static E_T: [usize; 3] = [2, 2, 2];
    static EO_W: [usize; 3] = [1, 2, 8];
    static EO_T: [usize; 3] = [1, 2, 2];
    static E_BYTES: [u8; 2 * 2 * 8 * 4] = [0; 2 * 2 * 8 * 4];
    static EO_BYTES: [u8; 2 * 8 * 4] = [0; 2 * 8 * 4];
    static E_TABLE: [u8; 2 * 2 * 2 * 2] = [0; 2 * 2 * 2 * 2];
    static EO_TABLE: [u8; 2 * 2 * 2] = [0; 2 * 2 * 2];

    impl Registry for Stacked {
        fn get(&self, key: &str) -> Result<Tensor<'_>, types::Error> {
            match key {
                "e.weight" => Ok(Tensor {
                    dtype: DType::U32,
                    shape: &E_W,
                    data: &E_BYTES,
                }),
                "e.scales" | "e.biases" => Ok(Tensor {
                    dtype: DType::BF16,
                    shape: &E_T,
                    data: &E_TABLE,
                }),
                "eo.weight" => Ok(Tensor {
                    dtype: DType::U32,
                    shape: &EO_W,
                    data: &EO_BYTES,
                }),
                "eo.scales" | "eo.biases" => Ok(Tensor {
                    dtype: DType::BF16,
                    shape: &EO_T,
                    data: &EO_TABLE,
                }),
                _ => Err(types::Error::UnexpectedTensor),
            }
        }
        fn has(&self, key: &str) -> bool {
            key.starts_with("e.")
        }
        fn width(&self, _key: &str) -> Result<mlx_widths::Width, types::Error> {
            Err(types::Error::UnexpectedTensor)
        }
    }

    /// One projection's three pairs are checked against its width, its stack
    /// columns counted, and its fused side stacked with the shared expert last
    /// (experts.zig:134, 151, 215).
    #[test]
    fn a_part_is_checked_counted_and_stacked() {
        let t = Stacked;
        let w = mlx_widths::Width { bits: 4, group: 32 };
        let p = part(&t, "e", "eo", w, true).unwrap();
        assert_eq!(p.words.mine.shape, [2, 2, 8]);
        assert_eq!(p.scales.one.shape, [2, 2]);
        assert_eq!(cols_stack(&p, w), 64);
        let fused = side(
            &[
                p.clone(),
                Part {
                    words: p.words.clone(),
                    scales: p.scales.clone(),
                    biases: p.biases.clone(),
                },
            ],
            w,
            true,
        )
        .unwrap();
        assert_eq!(fused.rows(), 3);
        // a width the packed stack cannot describe refuses by name
        assert!(
            part(
                &t,
                "e",
                "eo",
                mlx_widths::Width { bits: 8, group: 32 },
                true
            )
            .is_err()
        );
    }

    struct Sep;

    static SIDE_W: [usize; 2] = [32, 4];
    static SIDE_T: [usize; 2] = [32, 1];
    static DOWN_W: [usize; 2] = [4, 4];
    static DOWN_T: [usize; 2] = [4, 1];
    static SIDE_WORDS: [u8; 32 * 4 * 4] = [0; 32 * 4 * 4];
    static SIDE_TABLE: [u8; 32 * 2] = [0; 32 * 2];
    static DOWN_WORDS: [u8; 4 * 4 * 4] = [0; 4 * 4 * 4];
    static DOWN_TABLE: [u8; 4 * 2] = [0; 4 * 2];

    impl Registry for Sep {
        fn get(&self, key: &str) -> Result<Tensor<'_>, types::Error> {
            match key {
                "gate.weight" | "up.weight" => Ok(Tensor {
                    dtype: DType::U32,
                    shape: &SIDE_W,
                    data: &SIDE_WORDS,
                }),
                "gate.scales" | "gate.biases" | "up.scales" | "up.biases" => Ok(Tensor {
                    dtype: DType::BF16,
                    shape: &SIDE_T,
                    data: &SIDE_TABLE,
                }),
                "down.weight" => Ok(Tensor {
                    dtype: DType::U32,
                    shape: &DOWN_W,
                    data: &DOWN_WORDS,
                }),
                "down.scales" | "down.biases" => Ok(Tensor {
                    dtype: DType::BF16,
                    shape: &DOWN_T,
                    data: &DOWN_TABLE,
                }),
                _ => Err(types::Error::UnexpectedTensor),
            }
        }
        fn has(&self, key: &str) -> bool {
            key.starts_with("gate.") || key.starts_with("up.") || key.starts_with("down.")
        }
        fn width(&self, _key: &str) -> Result<mlx_widths::Width, types::Error> {
            Ok(mlx_widths::Width { bits: 4, group: 32 })
        }
    }

    /// The shared expert's sides: gate and up joined along N after their shapes
    /// agree, the down checked against the model, and a missing or misfit side
    /// refused (experts.zig:171).
    #[test]
    fn the_separate_shared_expert_joins_gate_and_up() {
        let t = Sep;
        let sep = separate(&t, &["gate", "up", "down"], 32, 4).unwrap();
        assert_eq!(sep.gate_up.words.shape, [64, 4]);
        assert_eq!(sep.gate_up.scales.shape[0], 64);
        assert_eq!(sep.down.words.shape, [4, 4]);
        // the width off the model's refuses
        assert!(separate(&t, &["gate", "up", "down"], 64, 4).is_err());
        // a missing side refuses
        assert!(separate(&t, &["gate", "up"], 32, 4).is_err());
    }

    struct Moe;
    struct Unsupported;
    struct Mismatch;

    static ROUTED_W: [usize; 3] = [2, 2, 8];
    static ROUTED_T: [usize; 3] = [2, 2, 2];
    static MOE_SHARED_W: [usize; 3] = [1, 2, 8];
    static MOE_SHARED_T: [usize; 3] = [1, 2, 2];
    static ROUTED_WORDS: [u8; 2 * 2 * 8 * 4] = [0; 2 * 2 * 8 * 4];
    static ROUTED_TABLE: [u8; 2 * 2 * 2 * 2] = [0; 2 * 2 * 2 * 2];
    static MOE_MOE_SHARED_WORDS: [u8; 2 * 8 * 4] = [0; 2 * 8 * 4];
    static MOE_MOE_SHARED_TABLE: [u8; 2 * 2 * 2] = [0; 2 * 2 * 2];

    impl Registry for Moe {
        fn get(&self, key: &str) -> Result<Tensor<'_>, types::Error> {
            if key.starts_with("L0.switch_mlp.") {
                if key.ends_with(".weight") {
                    return Ok(Tensor {
                        dtype: DType::U32,
                        shape: &ROUTED_W,
                        data: &ROUTED_WORDS,
                    });
                }
                return Ok(Tensor {
                    dtype: DType::BF16,
                    shape: &ROUTED_T,
                    data: &ROUTED_TABLE,
                });
            }
            if key == "L0.gate.weight" {
                return Ok(Tensor {
                    dtype: DType::F32,
                    shape: &[2, 2],
                    data: &GATE_BYTES,
                });
            }
            if key == "L0.shared_expert_gate.weight" {
                return Ok(Tensor {
                    dtype: DType::F32,
                    shape: &[1, 2],
                    data: &SHARED_GATE_BYTES,
                });
            }
            if key.starts_with("L0.shared_expert.") {
                if key.ends_with(".weight") {
                    return Ok(Tensor {
                        dtype: DType::U32,
                        shape: &MOE_SHARED_W,
                        data: &MOE_MOE_SHARED_WORDS,
                    });
                }
                return Ok(Tensor {
                    dtype: DType::BF16,
                    shape: &MOE_SHARED_T,
                    data: &MOE_MOE_SHARED_TABLE,
                });
            }
            Err(types::Error::UnexpectedTensor)
        }
        fn has(&self, key: &str) -> bool {
            (key.starts_with("L0.switch_mlp.") || key.starts_with("L0.shared_expert."))
                && !key.ends_with(".qweight")
        }
        fn width(&self, _key: &str) -> Result<mlx_widths::Width, types::Error> {
            Ok(mlx_widths::Width { bits: 4, group: 32 })
        }
    }

    impl Registry for Unsupported {
        fn get(&self, key: &str) -> Result<Tensor<'_>, types::Error> {
            if key == "L0.switch_mlp.up_proj.qweight" {
                return Ok(Tensor {
                    dtype: DType::I32,
                    shape: &ROUTED_W,
                    data: &ROUTED_WORDS,
                });
            }
            Err(types::Error::UnexpectedTensor)
        }
        fn has(&self, key: &str) -> bool {
            key == "L0.switch_mlp.up_proj.qweight"
        }
        fn width(&self, _key: &str) -> Result<mlx_widths::Width, types::Error> {
            Err(types::Error::UnexpectedTensor)
        }
    }

    impl Registry for Mismatch {
        fn get(&self, key: &str) -> Result<Tensor<'_>, types::Error> {
            Moe.get(key)
        }
        fn has(&self, key: &str) -> bool {
            Moe.has(key)
        }
        fn width(&self, key: &str) -> Result<mlx_widths::Width, types::Error> {
            if key == "L0.switch_mlp.gate_proj" {
                return Ok(mlx_widths::Width { bits: 8, group: 32 });
            }
            Ok(mlx_widths::Width { bits: 4, group: 32 })
        }
    }

    /// A layer's experts read through the stack when every width agrees, the
    /// shared expert stacked as the last one; a legacy qweight is unsupported
    /// and a gate/up width disagreement is refused (experts.zig:236).
    #[test]
    fn a_layers_experts_stack_with_the_shared_one_last() {
        let ex = experts(&Moe, "L0.").unwrap();
        assert!(ex.gated);
        assert!(ex.separate.is_none());
        assert_eq!(ex.count, 3);
        assert_eq!(ex.width, 2);
        assert_eq!(ex.dims, 2);
        assert_eq!(ex.fused.rows(), 3);
        assert_eq!(ex.down.rows(), 3);
        assert!(matches!(
            experts(&Unsupported, "L0."),
            Err(ExpertsError::UnsupportedQuantization)
        ));
        assert!(experts(&Mismatch, "L0.").is_err());
    }

    static GATE: [f32; 4] = [1.0, 2.0, 3.0, 4.0];
    static SHARED_GATE: [f32; 2] = [5.0, 6.0];
    static GATE_BYTES: [u8; 16] = [0; 16];
    static SHARED_GATE_BYTES: [u8; 8] = [0; 8];

    /// The router rows: bf16 stored and the widened f32 (the half's bits high),
    /// the shared gate last, and a row count off E + 1 refused (experts.zig:291).
    #[test]
    fn the_routed_rows_are_widened_and_checked() {
        let _ = (GATE, SHARED_GATE);
        let r = super::routed(
            &Moe,
            "L0.",
            Shape {
                experts: 2,
                hidden: 2,
                top_k: 1,
            },
        )
        .unwrap();
        assert_eq!(r.router.shape, [3, 2]);
        assert_eq!(r.top_k, 1);
        let wide: Vec<u32> = r
            .rows32
            .data
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        // the first row's first value: 0.0 in the fixture, so its half is 0
        assert_eq!(wide.len(), 6);
        assert_eq!(wide[0], u32::from(convert::bf16(0.0)) << 16);
        // rows that do not fit E + 1 by hidden refuse
        assert!(
            super::routed(
                &Moe,
                "L0.",
                Shape {
                    experts: 3,
                    hidden: 2,
                    top_k: 1
                }
            )
            .is_err()
        );
    }
}
