//! What a PEFT adapter asks of a checkpoint folder: each named projection
//! checked against its stored layout.
//!
//! Port of `zig/src/core/lora_plan.zig` (160 lines). Upstream's arenas and
//! allocators become owned vectors and strings; the arithmetic is unchanged.

use crate::lora_merge as lm;
use crate::lora_shards as sh;
use indexmap::IndexMap;
use serde_json::{Map, Value};
use std::collections::{HashMap, HashSet};
use std::io;
use std::path::Path;
use tensorfold_safetensors::DType;

pub use sh::{
    dense_of as denseOf, free, is_regular as isRegular, layout_of as layoutOf, quant_config as quantConfig,
    quant_of as quantOf, refuse, resolve, Job, Layout, Names, Shards,
};
pub use sh::Error as Refused;

/// The adapter checked against the shipped layout.
///
/// Upstream: `lora_plan.zig:23  pub const Plan`.
pub struct Plan {
    pub jobs: Vec<Job>,
    pub r: usize,
    pub scale: f64,
    pub adapter: sh::ShardFile,
}

fn number(v: Option<&Value>) -> Option<f64> {
    match v? {
        Value::Number(n) => match n.as_i64() {
            Some(i) => Some(i as f64),
            None => n.as_f64(),
        },
        _ => None,
    }
}

fn is_on(o: &Map<String, Value>, key: &str) -> bool {
    matches!(o.get(key), Some(Value::Bool(true)))
}

fn non_empty(o: &Map<String, Value>, key: &str) -> bool {
    match o.get(key) {
        None => false,
        Some(Value::Object(m)) => !m.is_empty(),
        Some(Value::Array(a)) => !a.is_empty(),
        Some(Value::Null) => false,
        Some(_) => true,
    }
}

/// The adapter's `r` and alpha / r, with every LoRA variant the merge does
/// not do refused.
///
/// Upstream: `lora_plan.zig:79  fn adapterConfig`.
fn adapter_config(
    w: &mut dyn io::Write,
    dir: &Path,
) -> Result<(usize, f64), sh::Error> {
    let path = dir.join("adapter_config.json");
    let Some(c) = sh::read_object(w, &path)? else {
        return Err(sh::refuse(
            w,
            "adapter_config.json",
            "missing or not an object",
        ));
    };
    if let Some(t) = c.get("peft_type")
        && t.as_str() != Some("LORA")
    {
        return Err(sh::refuse(w, "adapter_config.json", "peft_type is not LORA"));
    }
    for flag in ["use_dora", "use_rslora", "fan_in_fan_out"] {
        if is_on(&c, flag) {
            return Err(sh::refuse(w, "adapter_config.json", flag));
        }
    }
    for key in ["rank_pattern", "alpha_pattern", "modules_to_save"] {
        if non_empty(&c, key) {
            return Err(sh::refuse(w, "adapter_config.json", key));
        }
    }
    if let Some(b) = c.get("bias")
        && b.as_str() != Some("none")
    {
        return Err(sh::refuse(
            w,
            "adapter_config.json",
            "bias other than none",
        ));
    }
    let Some(r) = number(c.get("r")) else {
        return Err(sh::refuse(w, "adapter_config.json", "no r"));
    };
    let Some(alpha) = number(c.get("lora_alpha")) else {
        return Err(sh::refuse(w, "adapter_config.json", "no lora_alpha"));
    };
    const USIZE_END: f64 = 18_446_744_073_709_551_616.0;
    if !r.is_finite()
        || !alpha.is_finite()
        || r < 1.0
        || r != r.floor()
        || r >= USIZE_END
        || alpha < 0.0
    {
        return Err(sh::refuse(
            w,
            "adapter_config.json",
            "r or lora_alpha out of range",
        ));
    }
    if !(alpha / r).is_finite() {
        return Err(sh::refuse(
            w,
            "adapter_config.json",
            "alpha / r is not finite",
        ));
    }
    Ok((r as usize, alpha / r))
}

#[derive(Default)]
struct Pair {
    a: Option<String>,
    b: Option<String>,
}

/// Refuses a shard whose tensor payload ranges overlap: a write to one
/// tensor would change another.
///
/// Upstream: `lora_plan.zig:41  fn checkDisjoint`.
fn check_disjoint(
    w: &mut dyn io::Write,
    s: &mut Shards,
    shard: &str,
) -> Result<(), sh::Error> {
    let Some(f) = s.open(w, shard)? else {
        return Ok(());
    };
    let st = f.parse()?;
    let mut spans: Vec<(usize, usize)> = st
        .entries()
        .iter()
        .filter(|(_, e)| e.end != e.start)
        .map(|(_, e)| (e.start, e.end))
        .collect();
    spans.sort_by_key(|&(begin, _)| begin);
    for i in 1..spans.len() {
        if spans[i].0 < spans[i - 1].1 {
            return Err(sh::refuse(
                w,
                shard,
                "tensor payload ranges overlap: a write would change another tensor",
            ));
        }
    }
    Ok(())
}

/// The projections `adapter` names, each in the shipped checkpoint (and the
/// dense base, if any), checked before writes.
///
/// Upstream: `lora_plan.zig:97  pub fn plan`.
pub fn plan(
    w: &mut dyn io::Write,
    mut dense: Option<&mut Shards>,
    shipped: &mut Shards,
    adapter: &Path,
) -> Result<Plan, sh::Error> {
    let (r, scale) = adapter_config(w, adapter)?;
    let quant = sh::quant_config(w, &shipped.dir)?;
    let file_path = adapter.join("adapter_model.safetensors");
    if !sh::require_regular(w, &file_path)? {
        return Err(sh::refuse(w, "adapter_model.safetensors", "missing"));
    }
    let file = sh::ShardFile::open(&file_path)?;
    let names_in_file = file.names()?;
    let mut pairs: IndexMap<String, Pair> = IndexMap::new();
    for name in &names_in_file {
        let Some(k) = lm::parse_adapter_key(name) else {
            return Err(sh::refuse(
                w,
                name,
                "not a lora_A or lora_B weight of base_model.model.<module>",
            ));
        };
        let slot = pairs.entry(k.module.to_string()).or_default();
        let held = match k.side {
            lm::Side::A => &mut slot.a,
            lm::Side::B => &mut slot.b,
        };
        if let Some(other) = held {
            return Err(sh::refuse(w, name, &format!("duplicates {other}")));
        }
        *held = Some(name.clone());
    }
    if pairs.is_empty() {
        return Err(sh::refuse(
            w,
            "adapter_model.safetensors",
            "names no tensors",
        ));
    }
    let mut jobs: Vec<Job> = Vec::new();
    let mut checked: HashSet<String> = HashSet::new();
    let mut targets: HashMap<String, String> = HashMap::new();
    for (module, pair) in &pairs {
        let Some(a_name) = pair.a.clone() else {
            return Err(sh::refuse(w, module, "lora_A is missing"));
        };
        let Some(b_name) = pair.b.clone() else {
            return Err(sh::refuse(w, module, "lora_B is missing"));
        };
        let names = sh::resolve(w, dense.as_deref_mut(), shipped, module)?;
        if let Some(existing) = targets.get(&names.shipped) {
            return Err(sh::refuse(
                w,
                module,
                &format!(
                    "resolves to {}, which {existing} names too: one adapter module a projection",
                    names.shipped
                ),
            ));
        }
        targets.insert(names.shipped.clone(), module.clone());
        let lay = sh::layout_of(w, shipped, &quant, &names.shipped)?;
        let weight_name = format!("{}.weight", names.shipped);
        let shard = shipped
            .shard_of(&weight_name)
            .map(str::to_owned)
            .ok_or(sh::Error::MissingTensor)?;
        if checked.insert(shard.clone()) {
            check_disjoint(w, shipped, &shard)?;
        }
        if let Some(d) = dense.as_deref_mut() {
            let _ = sh::dense_tensor(w, d, &names.dense, lay.n, lay.k)?;
        }
        let a = file.get(&a_name)?.ok_or(sh::Error::MissingTensor)?;
        let b = file.get(&b_name)?.ok_or(sh::Error::MissingTensor)?;
        if r.checked_mul(lay.k).is_none() || lay.n.checked_mul(r).is_none() {
            return Err(sh::refuse(
                w,
                module,
                "adapter dimensions overflow",
            ));
        }
        if a.rank() != 2
            || b.rank() != 2
            || a.dim(0) != r
            || a.dim(1) != lay.k
            || b.dim(0) != lay.n
            || b.dim(1) != r
        {
            return Err(sh::refuse(
                w,
                module,
                "adapter shapes do not fit the projection or r",
            ));
        }
        for f in [&a, &b] {
            if !matches!(f.dtype, DType::F32 | DType::BF16 | DType::F16) {
                return Err(sh::refuse(
                    w,
                    module,
                    "adapter dtype is not f32, bf16 or f16",
                ));
            }
        }
        jobs.push(Job {
            module: names.dense,
            shipped: Some(names.shipped),
            a: a_name,
            b: b_name,
            n: lay.n,
            k: lay.k,
            group: lay.group,
            dtype: lay.dtype,
        });
    }
    Ok(Plan {
        jobs,
        r,
        scale,
        adapter: file,
    })
}

fn all_finite(v: &[f32]) -> bool {
    v.iter().all(|x| x.is_finite())
}

/// The adapter's factors for `j` as f32.
pub struct Factors {
    pub a: Vec<f32>,
    pub b: Vec<f32>,
}

/// The adapter's factors for `j` as f32; `free` returns them.
///
/// Upstream: `lora_plan.zig:149  pub fn factors`.
pub fn factors(
    w: &mut dyn io::Write,
    p: &Plan,
    j: &Job,
) -> Result<Factors, sh::Error> {
    let a_len = p.r.checked_mul(j.k).ok_or(sh::Error::UnexpectedTensor)?;
    let b_len = j.n.checked_mul(p.r).ok_or(sh::Error::UnexpectedTensor)?;
    let mut a = vec![0.0f32; a_len];
    let mut b = vec![0.0f32; b_len];
    let ta = p
        .adapter
        .get(&j.a)?
        .ok_or(sh::Error::MissingTensor)?;
    let tb = p
        .adapter
        .get(&j.b)?
        .ok_or(sh::Error::MissingTensor)?;
    lm::to_f32(ta.dtype, &ta.bytes, &mut a)?;
    lm::to_f32(tb.dtype, &tb.bytes, &mut b)?;
    if !all_finite(&a) || !all_finite(&b) {
        return Err(sh::refuse(
            w,
            &j.module,
            "the adapter holds a non-finite value",
        ));
    }
    Ok(Factors { a, b })
}
