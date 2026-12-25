//! Looped Qwen3.8-27B adapter tensors: the names, dtypes and shapes a
//! checkpoint must carry, checked on its header.
//!
//! Port of `zig/src/families/qwen3_5/looped_adapter.zig` (145 lines).

use crate::looped_config::{self, Adapter};
use tensorfold_safetensors::DType;

pub use crate::looped_dims::Dims;

/// The adapter header refusals (upstream's error set).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    MissingAdapterTensor,
    WrongAdapterTensor,
    UnexpectedAdapterTensor,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::MissingAdapterTensor => "MissingAdapterTensor",
            Error::WrongAdapterTensor => "WrongAdapterTensor",
            Error::UnexpectedAdapterTensor => "UnexpectedAdapterTensor",
        })
    }
}

impl std::error::Error for Error {}

/// One side of a LoRA pair: `lora_a` is `[rank, in]`, `lora_b` is
/// `[out, rank]`.
fn pair<F: FnMut(&str, &[usize])>(
    visit: &mut F,
    base: &str,
    rank: usize,
    input: usize,
    out: usize,
) {
    visit(&format!("{base}.lora_a"), &[rank, input]);
    visit(&format!("{base}.lora_b"), &[out, rank]);
}

/// One projection of a layer.
///
/// Upstream: `looped_adapter.zig:17  pub const Proj`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Proj {
    pub name: &'static str,
    pub input: usize,
    pub out: usize,
}

/// The projections one layer's LoRA touches under `routing_and_out`; `linear`
/// picks GatedDeltaNet over full attention.
///
/// Upstream: `looped_adapter.zig:20  pub fn projections`.
pub fn projections(d: Dims, linear: bool) -> Vec<Proj> {
    let mut out = Vec::with_capacity(6);
    if linear {
        out.push(Proj {
            name: "linear_attn.in_proj_qkv",
            input: d.hidden,
            out: d.qkv_out,
        });
        out.push(Proj {
            name: "linear_attn.in_proj_a",
            input: d.hidden,
            out: d.gate_out,
        });
        out.push(Proj {
            name: "linear_attn.in_proj_b",
            input: d.hidden,
            out: d.gate_out,
        });
        out.push(Proj {
            name: "linear_attn.out_proj",
            input: d.lin_in,
            out: d.hidden,
        });
    } else {
        out.push(Proj {
            name: "self_attn.q_proj",
            input: d.hidden,
            out: d.q_out,
        });
        out.push(Proj {
            name: "self_attn.k_proj",
            input: d.hidden,
            out: d.kv_out,
        });
        out.push(Proj {
            name: "self_attn.v_proj",
            input: d.hidden,
            out: d.kv_out,
        });
        out.push(Proj {
            name: "self_attn.o_proj",
            input: d.attn_in,
            out: d.hidden,
        });
    }
    out.push(Proj {
        name: "mlp.up_proj",
        input: d.hidden,
        out: d.intermediate,
    });
    out.push(Proj {
        name: "mlp.down_proj",
        input: d.intermediate,
        out: d.hidden,
    });
    out
}

/// Every tensor the adapter must carry, as `visit(name, shape)` calls; all of
/// them are F32 on disk.
///
/// Upstream: `looped_adapter.zig:44  pub fn expected`.
pub fn expected<F: FnMut(&str, &[usize])>(a: Adapter, d: Dims, mut visit: F) {
    let h = d.hidden;
    visit("workspace_entry.entry_a", &[a.entry_rank, 2 * h]);
    visit("workspace_entry.entry_b", &[h, a.entry_rank]);
    visit("workspace_entry.g_mix_base", &[h]);
    visit("workspace_entry.g_mix_pass", &[d.pass_rows, h]);
    visit("workspace_entry.g_mix_rem", &[d.pass_rows, h]);
    visit("workspace_entry.g_state_base", &[h]);
    visit("workspace_entry.g_state_pass", &[d.pass_rows, h]);
    visit("workspace_entry.g_state_rem", &[d.pass_rows, h]);
    visit("workspace_entry.norm_a.weight", &[h]);
    visit("workspace_entry.norm_s.weight", &[h]);
    for i in 0..a.core_len() {
        let linear = (a.core_start + i) % 4 != 3;
        visit(&format!("core_steps.{i}.mixer.gamma"), &[h]);
        visit(&format!("core_steps.{i}.mixer.gamma_pass"), &[d.pass_rows, h]);
        visit(&format!("core_steps.{i}.mixer.gamma_rem"), &[d.pass_rows, h]);
        visit(&format!("core_steps.{i}.mixer.delta_kappa"), &[h]);
        visit(&format!("core_steps.{i}.mixer.dkappa_pass"), &[d.pass_rows, h]);
        visit(&format!("core_steps.{i}.mixer.dkappa_rem"), &[d.pass_rows, h]);
        visit(
            &format!("core_steps.{i}.mixer.mix_a"),
            &[a.mixer_rank, h],
        );
        visit(
            &format!("core_steps.{i}.mixer.mix_b"),
            &[h, a.mixer_rank],
        );
        visit(&format!("core_steps.{i}.mixer.norm.weight"), &[h]);
        for p in projections(d, linear) {
            let stem = format!("core_steps.{i}.layer.{}", p.name);
            pair(&mut visit, &stem, a.lora_rank, p.input, p.out);
            visit(
                &format!("{stem}.pass_delta"),
                &[d.pass_rows, a.lora_rank],
            );
            visit(
                &format!("{stem}.rem_delta"),
                &[d.pass_rows, a.lora_rank],
            );
        }
    }
    for j in 0..a.coda_lora_layers {
        let linear = (a.core_end + j) % 4 != 3;
        for p in projections(d, linear) {
            pair(
                &mut visit,
                &format!("coda.{j}.{}", p.name),
                a.coda_lora_rank,
                p.input,
                p.out,
            );
        }
    }
}

/// Tensors the adapter must carry: `expected`'s count, to catch strays by
/// number.
///
/// Upstream: `looped_adapter.zig:91  pub fn count`.
pub fn count(a: Adapter, d: Dims) -> usize {
    let mut n = 0usize;
    expected(a, d, |_, _| n += 1);
    n
}

/// `[a, b]` for a shape, for a refusal message.
fn shape_text(shape: &[usize]) -> String {
    let body: Vec<String> = shape.iter().map(usize::to_string).collect();
    format!("[{}]", body.join(", "))
}

/// One tensor's header entry as the adapter check needs it.
#[derive(Clone, Copy, Debug)]
pub struct TensorView<'a> {
    pub dtype: &'a str,
    pub shape: &'a [usize],
}

/// A parsed safetensors header, as the adapter check reads it.
pub trait AdapterHeader {
    fn get(&self, name: &str) -> Option<TensorView<'_>>;
    fn count(&self) -> usize;
}

fn zig_dtype_name(dtype: DType) -> &'static str {
    match dtype {
        DType::Bool => "bool",
        DType::U8 => "u8",
        DType::I8 => "i8",
        DType::U16 => "u16",
        DType::I16 => "i16",
        DType::F16 => "f16",
        DType::BF16 => "bf16",
        DType::U32 => "u32",
        DType::I32 => "i32",
        DType::F32 => "f32",
        DType::U64 => "u64",
        DType::I64 => "i64",
        DType::F64 => "f64",
        DType::F8E4M3 => "f8_e4m3",
        DType::F8E5M2 => "f8_e5m2",
        DType::F8E8M0 => "f8_e8m0",
    }
}

impl AdapterHeader for tensorfold_safetensors::Header {
    fn get(&self, name: &str) -> Option<TensorView<'_>> {
        let entry = self.get(name)?;
        Some(TensorView {
            dtype: zig_dtype_name(entry.dtype),
            shape: &entry.shape,
        })
    }

    fn count(&self) -> usize {
        self.len()
    }
}

/// Check a parsed header against the base's widths; a refusal names the
/// tensor and both shapes.
///
/// Upstream: `looped_adapter.zig:111  pub fn check`.
///
/// # Errors
/// [`Error::MissingAdapterTensor`], [`Error::WrongAdapterTensor`] or
/// [`Error::UnexpectedAdapterTensor`].
pub fn check<H: AdapterHeader>(a: Adapter, d: Dims, header: &H) -> Result<(), Error> {
    let mut wanted: Vec<(String, Vec<usize>)> = Vec::new();
    expected(a, d, |name, shape| {
        wanted.push((name.to_string(), shape.to_vec()));
    });
    for (name, shape) in &wanted {
        let want = shape_text(shape);
        let Some(entry) = header.get(name) else {
            looped_config::say(&format!(
                "adapter tensor {name} is missing; the base checkpoint needs {want}"
            ));
            return Err(Error::MissingAdapterTensor);
        };
        let got = shape_text(entry.shape);
        if entry.dtype != "f32" {
            looped_config::say(&format!(
                "adapter tensor {name} is {}; it must be f32, shape {want}",
                entry.dtype
            ));
            return Err(Error::WrongAdapterTensor);
        }
        if entry.shape != shape.as_slice() {
            looped_config::say(&format!(
                "adapter tensor {name} has shape {got}; the base checkpoint needs {want}"
            ));
            return Err(Error::WrongAdapterTensor);
        }
    }
    let want = wanted.len();
    if header.count() != want {
        looped_config::say(&format!(
            "the adapter has {} tensors; it must carry {want}",
            header.count()
        ));
        return Err(Error::UnexpectedAdapterTensor);
    }
    Ok(())
}
