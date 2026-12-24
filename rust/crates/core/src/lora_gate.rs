//! The gates of `tensorfold merge`: identity of every untouched byte, the
//! fold's grid, FP64 precision, the quantizer.
//!
//! Port of `zig/src/core/lora_gate.zig` (230 lines). Allocator arguments
//! become owning vectors; the printed lines and refusals are unchanged.

use crate::lora_merge as lm;
use crate::lora_plan as lp;
use crate::lora_shards as sh;
use crate::lora_shards::{Error, Shards};
use std::collections::HashSet;
use std::fs;
use std::io;
use std::path::Path;
use tensorfold_safetensors::DType;

/// Whether `t` is numerically all zero, so a negative zero counts; NaN does
/// not.
///
/// Upstream: `lora_gate.zig:10  fn tensorZero`.
fn tensor_zero(t: &sh::Tensor) -> bool {
    let step = if t.dtype == DType::F32 { 4 } else { 2 };
    let mut i = 0usize;
    while i + step <= t.bytes.len() {
        let mag: u32 = if step == 4 {
            u32::from_le_bytes([
                t.bytes[i],
                t.bytes[i + 1],
                t.bytes[i + 2],
                t.bytes[i + 3],
            ]) & 0x7fff_ffff
        } else {
            u32::from(u16::from_le_bytes([t.bytes[i], t.bytes[i + 1]]) & 0x7fff)
        };
        if mag != 0 {
            return false;
        }
        i += step;
    }
    true
}

/// Whether the adapter has no effect: alpha 0, or an all-zero factor in
/// every projection (negative zero included).
///
/// Upstream: `lora_gate.zig:24  pub fn zeroEffect`.
pub fn zero_effect(p: &lp::Plan) -> Result<bool, Error> {
    if p.scale == 0.0 {
        return Ok(true);
    }
    for j in &p.jobs {
        let a = p.adapter.get(&j.a)?.ok_or(Error::MissingTensor)?;
        let b = p.adapter.get(&j.b)?.ok_or(Error::MissingTensor)?;
        if !tensor_zero(&a) && !tensor_zero(&b) {
            return Ok(false);
        }
    }
    Ok(true)
}

/// Every gate on a merged folder (a fold onto the shipped scales unless
/// `dense_dir` is given); true when all pass.
///
/// Upstream: `lora_gate.zig:33  pub fn check`.
pub fn check(
    w: &mut dyn io::Write,
    dense_dir: Option<&Path>,
    adapter: &Path,
    dest: &Path,
    shipped_dir: &Path,
) -> Result<bool, Error> {
    let mut dense = match dense_dir {
        Some(d) => Some(Shards::init(w, d)?),
        None => None,
    };
    let mut old = Shards::init(w, shipped_dir)?;
    let mut new = Shards::init(w, dest)?;
    let p = lp::plan(w, dense.as_mut(), &mut old, adapter)?;
    let zero = zero_effect(&p)?;
    writeln!(
        w,
        "adapter: {} projections, r = {}, alpha / r = {}, zero effect: {}",
        p.jobs.len(),
        p.r,
        p.scale,
        zero
    )?;
    let mut ok = identity(w, shipped_dir, dest, &p, zero, dense.is_none())?;
    for j in &p.jobs {
        let bq = sh::quant_of(w, &mut old, j)?;
        let mq = sh::quant_of(w, &mut new, j)?;
        let f = lp::factors(w, &p, j)?;
        let Some(ds) = dense.as_mut() else {
            ok = fold_gates(w, j, &p, &f.a, &f.b, &bq, &mq, zero)? && ok;
            continue;
        };
        let x = sh::dense_of(w, ds, j)?;
        let lora = lm::Lora {
            a: &f.a,
            b: &f.b,
            r: p.r,
            scale: p.scale,
        };
        let r = lm::measure(
            j.group,
            j.n,
            j.k,
            &x,
            &lora,
            lm::view_of(&bq),
            lm::view_of(&mq),
        )
        .map_err(Error::Merge)?;
        let m = r.merged;
        let s = r.shipped;
        writeln!(
            w,
            "{} [{} x {}, group {}]:\n  merged : worst column {}: max {:.3e} (rms {:.3e}); aggregate rms {:.3e}, max {:.3e}\n  shipped: worst column {}: max {:.3e} (rms {:.3e}); aggregate rms {:.3e}, max {:.3e}\n  worst column merged / shipped: {:.4} (printed, not gated); aggregate rms merged / shipped: {:.4}; within sanity bound: {}",
            j.module,
            j.n,
            j.k,
            j.group,
            m.worst_col,
            m.worst_col_err,
            m.worst_col_rms,
            m.rms_err,
            m.max_err,
            s.worst_col,
            s.worst_col_err,
            s.worst_col_rms,
            s.rms_err,
            s.max_err,
            r.worst_ratio(),
            r.rms_ratio(),
            if r.within_sanity() { "yes" } else { "NO" }
        )?;
        let mut bad: usize = 0;
        let differ = match lm::recompute(
            j.group,
            j.n,
            j.k,
            &x,
            &lora,
            lm::view_of(&mq),
            &mut bad,
        ) {
            Ok(d) => d,
            Err(lm::Error::NonFinite) => {
                return Err(sh::refuse(
                    w,
                    &j.module,
                    &format!("group {bad}: a non-finite value, range or scale"),
                ));
            }
            Err(e) => return Err(Error::Merge(e)),
        };
        writeln!(
            w,
            "  recomputed from the dense weights and the adapter: {differ} of {} groups differ from OUT",
            mq.scales.len()
        )?;
        ok = ok && differ == 0;
        let exact = r.rms_ratio() == 1.0 && r.worst_ratio() == 1.0;
        if zero && !exact {
            writeln!(
                w,
                "  zero effect but the error differs from the shipped quantization's"
            )?;
        }
        ok = ok && r.within_sanity() && (!zero || exact);
    }
    writeln!(
        w,
        "{}",
        if ok {
            "merge check: all gates pass"
        } else {
            "merge check: FAILED"
        }
    )?;
    Ok(ok)
}

/// A folded projection's gates: tables as shipped, every group as folded
/// again, every code nearest its target.
///
/// Upstream: `lora_gate.zig:80  fn foldGates`.
#[allow(clippy::too_many_arguments)]
fn fold_gates(
    w: &mut dyn io::Write,
    j: &lp::Job,
    p: &lp::Plan,
    a: &[f32],
    b: &[f32],
    shipped: &lm::Quant,
    merged: &lm::Quant,
    zero: bool,
) -> Result<bool, Error> {
    let lora = lm::Lora {
        a,
        b,
        r: p.r,
        scale: p.scale,
    };
    let mut bad: usize = 0;
    let differ = match lm::refold(
        j.group,
        j.n,
        j.k,
        lm::view_of(shipped),
        &lora,
        lm::view_of(merged),
        &mut bad,
    ) {
        Ok(d) => d,
        Err(lm::Error::NonFinite) => {
            return Err(sh::refuse(
                w,
                &j.module,
                &format!("group {bad}: a non-finite value, range or scale"),
            ));
        }
        Err(e) => return Err(Error::Merge(e)),
    };
    let far = lm::off_grid(
        j.group,
        j.n,
        j.k,
        lm::view_of(shipped),
        &lora,
        lm::view_of(merged),
    )
    .map_err(Error::Merge)?;
    let moved = lm::differing_groups(j.group, lm::view_of(shipped), lm::view_of(merged));
    writeln!(
        w,
        "{} [{} x {}, group {}]: {moved} of {} groups moved; folded again from the shipped tensor and the adapter: {differ} differ from OUT; codes off the nearest step of their group's shipped grid: {far}",
        j.module,
        j.n,
        j.k,
        j.group,
        merged.scales.len()
    )?;
    if zero && moved != 0 {
        writeln!(w, "  zero effect but codes moved")?;
    }
    Ok(differ == 0 && far == 0 && (!zero || moved == 0))
}

/// The quantizer's output on each module's dense weight against the shipped
/// words, scales and biases.
///
/// Upstream: `lora_gate.zig:95  pub fn quantizerCheck`.
pub fn quantizer_check(
    w: &mut dyn io::Write,
    dense_dir: &Path,
    shipped_dir: &Path,
    modules: &[&str],
) -> Result<bool, Error> {
    let mut dense = Shards::init(w, dense_dir)?;
    let mut shipped = Shards::init(w, shipped_dir)?;
    let quant = sh::quant_config(w, &shipped.dir)?;
    let mut ok = true;
    for module in modules {
        let names = sh::resolve(w, Some(&mut dense), &mut shipped, module)?;
        let lay = sh::layout_of(w, &mut shipped, &quant, &names.shipped)?;
        let j = lp::Job {
            module: names.dense.clone(),
            shipped: Some(names.shipped.clone()),
            a: String::new(),
            b: String::new(),
            n: lay.n,
            k: lay.k,
            group: lay.group,
            dtype: lay.dtype,
        };
        let x = sh::dense_of(w, &mut dense, &j)?;
        let old = sh::quant_of(w, &mut shipped, &j)?;
        let mut new = lm::alloc_quant(j.n, j.k, j.group).map_err(Error::Quant)?;
        if let Some(bad) = lm::quantize(j.group, &x, &mut new).map_err(Error::Quant)? {
            return Err(sh::refuse(
                w,
                module,
                &format!("group {bad}: a non-finite value, range or scale"),
            ));
        }
        let a = lm::agreement(j.group, lm::view_of(&old), lm::view_of(&new));
        let label = if names.dense == names.shipped {
            names.dense.clone()
        } else {
            format!("{} (shipped as {})", names.dense, names.shipped)
        };
        writeln!(
            w,
            "{} [{} x {}, group {}]: scales {:.4}%, biases {:.4}%, codes {:.4}%, whole groups {:.4}%: {}",
            label,
            j.n,
            j.k,
            j.group,
            a.scales * 100.0,
            a.biases * 100.0,
            a.codes * 100.0,
            a.groups * 100.0,
            if a.identical() { "identical" } else { "DIFFERS" }
        )?;
        ok = ok && a.identical();
    }
    writeln!(
        w,
        "{}",
        if ok {
            "quantizer check: byte-identical on every tensor"
        } else {
            "quantizer check: FAILED"
        }
    )?;
    Ok(ok)
}

/// The names of the regular files in `dir`; anything else in it is reported
/// on `w` and fails the gate.
///
/// Upstream: `lora_gate.zig:123  fn listFiles`.
fn list_files(
    w: &mut dyn io::Write,
    dir: &Path,
    ok: &mut bool,
) -> Result<Vec<String>, Error> {
    let mut names = Vec::new();
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        if !sh::is_regular(dir, &entry) {
            writeln!(
                w,
                "{}: {} holds something that is not a regular file (or a dangling symlink)",
                entry.file_name().to_string_lossy(),
                dir.display()
            )?;
            *ok = false;
            continue;
        }
        names.push(entry.file_name().to_string_lossy().into_owned());
    }
    Ok(names)
}

/// Every file of SHIPPED against OUT's: the same set, lengths and bytes
/// outside the named payloads (a fold's weights).
///
/// Upstream: `lora_gate.zig:146  pub fn identity`.
pub fn identity(
    w: &mut dyn io::Write,
    shipped: &Path,
    dest: &Path,
    p: &lp::Plan,
    zero: bool,
    fold: bool,
) -> Result<bool, Error> {
    let mut named: HashSet<String> = HashSet::new();
    let leaves: &[&str] = if fold {
        &["weight"]
    } else {
        &["weight", "scales", "biases"]
    };
    for j in &p.jobs {
        for leaf in leaves {
            named.insert(format!("{}.{leaf}", j.shipped_name()));
        }
    }
    let mut ok = true;
    let src = list_files(w, shipped, &mut ok)?;
    let dst = list_files(w, dest, &mut ok)?;
    let src_set: HashSet<&String> = src.iter().collect();
    let dst_set: HashSet<&String> = dst.iter().collect();
    for name in &dst {
        if !src_set.contains(name) {
            writeln!(w, "{name}: in OUT but not in the shipped checkpoint")?;
            ok = false;
        }
    }
    let mut identical: usize = 0;
    let mut touched: usize = 0;
    for name in &src {
        if !dst_set.contains(name) {
            writeln!(w, "{name}: missing in OUT")?;
            ok = false;
            continue;
        }
        let a_path = shipped.join(name);
        let b_path = dest.join(name);
        if !name.ends_with(".safetensors") {
            let x = fs::read(&a_path)?;
            let y = fs::read(&b_path)?;
            if x == y {
                identical += 1;
            } else {
                writeln!(w, "{name}: differs")?;
                ok = false;
            }
            continue;
        }
        let a = sh::ShardFile::open(&a_path)?;
        let b = sh::ShardFile::open(&b_path)?;
        if a.bytes == b.bytes {
            identical += 1;
            continue;
        }
        touched += 1;
        let good = touched_shard(w, name, &a, &b, &named, zero)?;
        ok = ok && good;
    }
    writeln!(
        w,
        "identity: {identical} files byte-identical, {touched} touched: {}",
        if ok { "ok" } else { "FAIL" }
    )?;
    Ok(ok)
}

/// A shard that differs from the shipped one: true when only the named
/// payloads moved (and none for a zero adapter).
///
/// Upstream: `lora_gate.zig:193  fn touchedShard`.
fn touched_shard(
    w: &mut dyn io::Write,
    name: &str,
    a: &sh::ShardFile,
    b: &sh::ShardFile,
    named: &HashSet<String>,
    zero: bool,
) -> Result<bool, Error> {
    let x = &a.bytes;
    let y = &b.bytes;
    if x.len() != y.len() {
        writeln!(w, "{name}: length {} differs from the shipped {}", y.len(), x.len())?;
        return Ok(false);
    }
    if zero {
        writeln!(w, "{name}: zero effect but the shard differs")?;
        return Ok(false);
    }
    let sa = a.parse()?;
    let sb = b.parse()?;
    let mut ranges: Vec<(usize, usize)> = Vec::new();
    let mut moved: usize = 0;
    for (key, e) in sa.entries() {
        if !named.contains(key) {
            continue;
        }
        ranges.push((sa.data_start() + e.start, sa.data_start() + e.end));
        let Some(t) = sa.get(key) else {
            continue;
        };
        let Some(u) = sb.get(key) else {
            writeln!(w, "{name}: {key} is missing in OUT")?;
            return Ok(false);
        };
        if t.data != u.data {
            moved += 1;
        }
    }
    ranges.sort_by_key(|&(begin, _)| begin);
    let mut at: usize = 0;
    for (begin, end) in ranges {
        if x[at..begin] != y[at..begin] {
            return outside(w, name, at);
        }
        at = end;
    }
    if x[at..] != y[at..] {
        return outside(w, name, at);
    }
    writeln!(
        w,
        "{name}: touched shard, same length, every byte outside {moved} named payloads identical"
    )?;
    Ok(true)
}

fn outside(w: &mut dyn io::Write, name: &str, from: usize) -> Result<bool, Error> {
    writeln!(
        w,
        "{name}: bytes outside the named tensors differ (after offset {from})"
    )?;
    Ok(false)
}
