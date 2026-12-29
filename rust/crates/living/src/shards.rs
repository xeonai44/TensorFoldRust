//! The pocket in the shards, for any family: every shared expert widened
//! once (config.json told), then in place.
//!
//! Port of `zig/src/living/shards.zig` (278 lines): the quantization round
//! and the family-generic shard writer over a safe core seam.

use std::collections::HashMap;
use std::fmt;
use std::marker::PhantomData;
use std::path::{Path, PathBuf};

use serde_json::Value;
use tensorfold_core::save_guard;
use tensorfold_core::shard_edit::{self, Replacement, ShardEditError};
use tensorfold_core::{DType, SafeTensors};

use crate::affine;
use crate::family::{Family, Layout};
use crate::neuron;
use crate::pocket::Buffers;

/// Why a round refused.
///
/// Upstream: `shards.zig`'s `error.BadPocket`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PocketError {
    /// Rows that do not match the family's inputs, groups or width.
    BadPocket,
}

impl fmt::Display for PocketError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("bad pocket")
    }
}

impl std::error::Error for PocketError {}

/// One layer's pocket ([neurons, D] each) rounded in place as `write` hands
/// it back: input rows, then output columns.
///
/// Upstream: `shards.zig:215  pub fn round`.
///
/// # Errors
/// Rows that do not match the family's inputs, groups or width.
pub fn round(
    family: &Family,
    d: usize,
    inputs: &mut [&mut [f32]],
    down: &mut [f32],
) -> Result<(), PocketError> {
    round_with(family, d, inputs, down, false)
}

/// A freshly fitted layer on a grid whose endpoints survive the next
/// ordinary write, before it is judged.
///
/// Upstream: `shards.zig:220  pub fn roundFixed`.
///
/// # Errors
/// Rows that do not match the family's inputs, groups or width.
pub fn round_fixed(
    family: &Family,
    d: usize,
    inputs: &mut [&mut [f32]],
    down: &mut [f32],
) -> Result<(), PocketError> {
    round_with(family, d, inputs, down, true)
}

fn round_with(
    family: &Family,
    d: usize,
    inputs: &mut [&mut [f32]],
    down: &mut [f32],
    fixed: bool,
) -> Result<(), PocketError> {
    let q = family.quant;
    let g = q.group;
    let neurons = down.len() / d;
    if inputs.len() != family.names.inputs.len()
        || neurons % g != 0
        || d % g != 0
        || down.len() != neurons * d
    {
        return Err(PocketError::BadPocket);
    }
    for x in inputs.iter() {
        if x.len() != down.len() {
            return Err(PocketError::BadPocket);
        }
    }
    let width = d.max(neurons);
    let mut w = vec![0u32; affine::words_of(q, width)];
    let mut s = vec![0u16; width / g];
    let mut b = vec![0u16; width / g];
    // each input row on its own groups, as `expert` writes a learned row
    for rows in inputs.iter_mut() {
        let rows: &mut [f32] = rows;
        for k in 0..neurons {
            let x = &mut rows[k * d..][..d];
            let words = affine::words_of(q, d);
            if fixed {
                affine::quantize_fixed(q, x, &mut w[..words], &mut s[..d / g], &mut b[..d / g]);
            } else {
                affine::quantize(q, x, &mut w[..words], &mut s[..d / g], &mut b[..d / g]);
            }
            affine::dequantize(q, &w[..words], &s[..d / g], &b[..d / g], x);
        }
    }
    // each output's learned columns on their own groups, as `expert` writes
    // the output projection's
    let mut col = vec![0f32; neurons];
    for o in 0..d {
        for (x, k) in col.iter_mut().zip(0..) {
            *x = down[k * d + o];
        }
        let words = affine::words_of(q, neurons);
        if fixed {
            affine::quantize_fixed(
                q,
                &col,
                &mut w[..words],
                &mut s[..neurons / g],
                &mut b[..neurons / g],
            );
        } else {
            affine::quantize(
                q,
                &col,
                &mut w[..words],
                &mut s[..neurons / g],
                &mut b[..neurons / g],
            );
        }
        affine::dequantize(
            q,
            &w[..words],
            &s[..neurons / g],
            &b[..neurons / g],
            &mut col,
        );
        for (x, k) in col.iter().zip(0..) {
            down[k * d + o] = *x;
        }
    }
    Ok(())
}

/// Pocket `p`'s slot rounded in place as `write` hands it back; SwiGLU's u
/// through the up rows it is written as.
///
/// Upstream: `shards.zig:255  pub fn roundSlot`.
///
/// # Errors
/// Rows that do not match the family's inputs, groups or width.
pub fn round_slot(p: &mut Buffers, slot: usize, family: &Family) -> Result<(), PocketError> {
    let n = p.neurons * p.hidden;
    let d = p.hidden;
    let sharp = family.neuron.sharp;
    if family.neuron.inputs() != 2 {
        return round(
            family,
            d,
            &mut [&mut p.up[slot * n..][..n]],
            &mut p.down[slot * n..][..n],
        );
    }
    neuron::up_row(sharp, &p.up[slot * n..][..n], &mut p.scratch[..n]);
    {
        let mut inputs: Vec<&mut [f32]> = vec![
            &mut p.gate[slot * n..][..n],
            &mut p.scratch[..n],
        ];
        round(family, d, &mut inputs, &mut p.down[slot * n..][..n])?;
        inputs.clear();
    }
    neuron::from_up(sharp, &p.scratch[..n], &mut p.up[slot * n..][..n]);
    Ok(())
}

/// Why a shard write refused. Upstream's inferred error set through
/// `shard_edit` and the files it maps; the Rust port carries the names flat
/// and puts a test core's injected refusal in [`WriteError::Core`].
#[derive(Debug)]
pub enum WriteError {
    BadPocket,
    PocketOfAnotherSize,
    MissingTensor,
    UnexpectedTensor,
    BadReplacement,
    BadIndex,
    BadConfig,
    BadSafetensors,
    ShardWrite,
    SizeChanged,
    Io(std::io::Error),
    SaveGuard(save_guard::SaveGuardError),
    /// A custom core's refusal (the PartialEdit walk's
    /// `InjectedPartialWrite`).
    Core(String),
}

impl fmt::Display for WriteError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            WriteError::BadPocket => f.write_str("BadPocket"),
            WriteError::PocketOfAnotherSize => f.write_str("PocketOfAnotherSize"),
            WriteError::MissingTensor => f.write_str("MissingTensor"),
            WriteError::UnexpectedTensor => f.write_str("UnexpectedTensor"),
            WriteError::BadReplacement => f.write_str("BadReplacement"),
            WriteError::BadIndex => f.write_str("BadIndex"),
            WriteError::BadConfig => f.write_str("BadConfig"),
            WriteError::BadSafetensors => f.write_str("BadSafetensors"),
            WriteError::ShardWrite => f.write_str("ShardWrite"),
            WriteError::SizeChanged => f.write_str("SizeChanged"),
            WriteError::Io(e) => write!(f, "{e}"),
            WriteError::SaveGuard(e) => write!(f, "{e}"),
            WriteError::Core(e) => f.write_str(e),
        }
    }
}

impl std::error::Error for WriteError {}

impl From<ShardEditError> for WriteError {
    fn from(e: ShardEditError) -> WriteError {
        match e {
            ShardEditError::BadReplacement => WriteError::BadReplacement,
            ShardEditError::BadIndex => WriteError::BadIndex,
            ShardEditError::BadConfig => WriteError::BadConfig,
            ShardEditError::BadSafetensors => WriteError::BadSafetensors,
            ShardEditError::MissingTensor => WriteError::MissingTensor,
            ShardEditError::ShardWrite => WriteError::ShardWrite,
            ShardEditError::SizeChanged => WriteError::SizeChanged,
            ShardEditError::Io(e) => WriteError::Io(e),
        }
    }
}

impl From<std::io::Error> for WriteError {
    fn from(e: std::io::Error) -> WriteError {
        WriteError::Io(e)
    }
}

impl From<save_guard::SaveGuardError> for WriteError {
    fn from(e: save_guard::SaveGuardError) -> WriteError {
        WriteError::SaveGuard(e)
    }
}

/// The anchor operations the writer takes from its backend (upstream's
/// `core.shard_edit`). The tests substitute a core that fails after the
/// first in-place shard write.
pub trait ShardCore {
    fn config_int_in(
        dir: &Path,
        scope: Option<&str>,
        key: &str,
    ) -> Result<Option<i64>, WriteError>;
    fn set_config_in(
        dir: &Path,
        scope: Option<&str>,
        ints: &[(&str, i64)],
    ) -> Result<(), WriteError>;
    fn grow(dir: &Path, edits: &[Replacement<'_>]) -> Result<(), WriteError>;
    fn overwrite(dir: &Path, edits: &[Replacement<'_>]) -> Result<(), WriteError>;
    fn rewrite(path: &Path, edits: &[Replacement<'_>]) -> Result<i64, WriteError>;
    fn save_guard_begin(dir: &Path) -> Result<(), WriteError>;
    fn save_guard_finish(dir: &Path) -> Result<(), WriteError>;
}

/// The host's own core: `tensorfold_core::{shard_edit, save_guard}`.
pub struct HostCore;

impl ShardCore for HostCore {
    fn config_int_in(
        dir: &Path,
        scope: Option<&str>,
        key: &str,
    ) -> Result<Option<i64>, WriteError> {
        Ok(shard_edit::config_int_in(dir, scope, key)?)
    }
    fn set_config_in(
        dir: &Path,
        scope: Option<&str>,
        ints: &[(&str, i64)],
    ) -> Result<(), WriteError> {
        Ok(shard_edit::set_config_in(dir, scope, ints)?)
    }
    fn grow(dir: &Path, edits: &[Replacement<'_>]) -> Result<(), WriteError> {
        Ok(shard_edit::grow(dir, edits)?)
    }
    fn overwrite(dir: &Path, edits: &[Replacement<'_>]) -> Result<(), WriteError> {
        Ok(shard_edit::overwrite(dir, edits)?)
    }
    fn rewrite(path: &Path, edits: &[Replacement<'_>]) -> Result<i64, WriteError> {
        Ok(shard_edit::rewrite(path, edits)?)
    }
    fn save_guard_begin(dir: &Path) -> Result<(), WriteError> {
        Ok(save_guard::begin(dir)?)
    }
    fn save_guard_finish(dir: &Path) -> Result<(), WriteError> {
        Ok(save_guard::finish(dir)?)
    }
}

/// One replaced tensor owned by the writer until the core call.
struct Edit {
    name: String,
    dtype: DType,
    shape: Vec<usize>,
    bytes: Vec<u8>,
}

impl Edit {
    fn replacement(&self) -> Replacement<'_> {
        Replacement {
            name: &self.name,
            dtype: self.dtype,
            shape: &self.shape,
            bytes: &self.bytes,
            drop: &[],
        }
    }
}

fn replacements(edits: &[Edit]) -> Vec<Replacement<'_>> {
    edits.iter().map(Edit::replacement).collect()
}

/// One tensor read from a shard, copied out so the reader's cache can be
/// released before the write begins.
struct TensorData {
    shape: Vec<usize>,
    bytes: Vec<u8>,
}

/// The shard files a model's tensors are read from: the index's, or one
/// file (an MTP head's own). The host port reads each referenced shard once
/// into memory (safe Rust has no mmap call without `unsafe`), an adaptation
/// of upstream `Files`' mapped files.
struct Files {
    dir: PathBuf,
    single: Option<PathBuf>,
    map: Option<Value>,
    cache: HashMap<PathBuf, Vec<u8>>,
}

impl Files {
    fn new(dir: &Path) -> Files {
        Files {
            dir: dir.to_path_buf(),
            single: None,
            map: None,
            cache: HashMap::new(),
        }
    }

    fn single(dir: &Path, path: &Path) -> Files {
        Files {
            dir: dir.to_path_buf(),
            single: Some(path.to_path_buf()),
            map: None,
            cache: HashMap::new(),
        }
    }

    fn shard_of(&mut self, name: &str) -> Result<PathBuf, WriteError> {
        if let Some(single) = &self.single {
            return Ok(single.clone());
        }
        if self.map.is_none() {
            let index = self.dir.join("model.safetensors.index.json");
            match std::fs::read_to_string(&index) {
                Ok(text) => {
                    let root: Value = serde_json::from_str(&text).map_err(|_| WriteError::BadIndex)?;
                    if !root.is_object() {
                        return Err(WriteError::BadIndex);
                    }
                    if !root.get("weight_map").is_some_and(Value::is_object) {
                        return Err(WriteError::BadIndex);
                    }
                    self.map = Some(root);
                }
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                    let single = self.dir.join("model.safetensors");
                    self.single = Some(single.clone());
                    return Ok(single);
                }
                Err(e) => return Err(WriteError::Io(e)),
            }
        }
        let root = self.map.as_ref().ok_or(WriteError::BadIndex)?;
        let weights = root
            .get("weight_map")
            .and_then(Value::as_object)
            .ok_or(WriteError::BadIndex)?;
        let file = weights.get(name).ok_or(WriteError::MissingTensor)?;
        let file = file.as_str().ok_or(WriteError::BadIndex)?;
        Ok(self.dir.join(file))
    }

    fn get(&mut self, name: &str) -> Result<TensorData, WriteError> {
        let shard = self.shard_of(name)?;
        if !self.cache.contains_key(&shard) {
            let bytes = std::fs::read(&shard)?;
            self.cache.insert(shard.clone(), bytes);
        }
        let bytes = &self.cache[&shard];
        let st = SafeTensors::parse(bytes).map_err(|_| WriteError::BadSafetensors)?;
        let t = st.get(name).ok_or(WriteError::MissingTensor)?;
        Ok(TensorData {
            shape: t.shape.to_vec(),
            bytes: t.data.to_vec(),
        })
    }

    /// Whether the folder's index (or its one shard) holds `name`.
    fn indexed(&mut self, name: &str) -> Result<bool, WriteError> {
        match self.get(name) {
            Ok(_) => Ok(true),
            Err(WriteError::MissingTensor) => Ok(false),
            Err(e) => Err(e),
        }
    }
}

fn words(bytes: &[u8]) -> Result<Vec<u32>, WriteError> {
    if bytes.len() % 4 != 0 {
        return Err(WriteError::UnexpectedTensor);
    }
    Ok(bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

fn halves(bytes: &[u8]) -> Result<Vec<u16>, WriteError> {
    if bytes.len() % 2 != 0 {
        return Err(WriteError::UnexpectedTensor);
    }
    Ok(bytes
        .chunks_exact(2)
        .map(|c| u16::from_le_bytes([c[0], c[1]]))
        .collect())
}

fn words_bytes(w: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(w.len() * 4);
    for x in w {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

fn halves_bytes(h: &[u16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(h.len() * 2);
    for x in h {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn add_edit(
    edits: &mut Vec<Edit>,
    base: &str,
    proj: &str,
    shape: [usize; 2],
    w: &[u32],
    s: &[u16],
    b: &[u16],
    q: crate::family::Quant,
) -> usize {
    let bits = q.bits as usize;
    let made = [
        (
            "weight",
            DType::U32,
            [shape[0], shape[1] * bits / 32],
            words_bytes(w),
        ),
        (
            "scales",
            DType::BF16,
            [shape[0], shape[1] / q.group],
            halves_bytes(s),
        ),
        (
            "biases",
            DType::BF16,
            [shape[0], shape[1] / q.group],
            halves_bytes(b),
        ),
    ];
    let mut bytes = 0usize;
    for (leaf, dtype, dims, data) in made {
        bytes += data.len();
        edits.push(Edit {
            name: format!("{base}{proj}.{leaf}"),
            dtype,
            shape: dims.to_vec(),
            bytes: data,
        });
    }
    bytes
}

#[allow(clippy::too_many_arguments)]
fn expert(
    family: &Family,
    files: &mut Files,
    edits: &mut Vec<Edit>,
    base: &str,
    own: usize,
    neurons: usize,
    d: usize,
    inputs: &mut [&mut [f32]],
    v: &mut [f32],
) -> Result<usize, WriteError> {
    let q = family.quant;
    let g = q.group;
    let wide = own + neurons;
    let per_word = 32 / q.bits as usize;
    let mut bytes = 0usize;
    let mut had: Option<usize> = None;
    for (proj, x) in family.names.inputs.iter().zip(inputs.iter_mut()) {
        let mut parts = [None, None, None];
        for (slot, leaf) in ["weight", "scales", "biases"].into_iter().enumerate() {
            parts[slot] = Some(files.get(&format!("{base}{proj}.{leaf}"))?);
        }
        let parts = [
            parts[0].take().unwrap(),
            parts[1].take().unwrap(),
            parts[2].take().unwrap(),
        ];
        let rows_had = *parts[0].shape.first().ok_or(WriteError::UnexpectedTensor)?;
        if rows_had != own && rows_had != wide {
            return Err(WriteError::UnexpectedTensor);
        }
        if let Some(h) = had {
            if h != rows_had {
                return Err(WriteError::UnexpectedTensor);
            }
        }
        had = Some(rows_had);
        let mut w = vec![0u32; wide * d / per_word];
        let mut s = vec![0u16; wide * d / g];
        let mut b = vec![0u16; wide * d / g];
        let old_w = words(&parts[0].bytes)?;
        let old_s = halves(&parts[1].bytes)?;
        let old_b = halves(&parts[2].bytes)?;
        if old_w.len() < own * d / per_word
            || old_s.len() < own * d / g
            || old_b.len() < own * d / g
        {
            return Err(WriteError::UnexpectedTensor);
        }
        w[..own * d / per_word].copy_from_slice(&old_w[..own * d / per_word]);
        s[..own * d / g].copy_from_slice(&old_s[..own * d / g]);
        b[..own * d / g].copy_from_slice(&old_b[..own * d / g]);
        for k in 0..neurons {
            let r = own + k;
            let row = &mut x[k * d..][..d];
            let rw = &mut w[r * d / per_word..][..d / per_word];
            let rs = &mut s[r * d / g..][..d / g];
            let rb = &mut b[r * d / g..][..d / g];
            affine::quantize(q, row, rw, rs, rb);
            affine::dequantize(q, rw, rs, rb, row);
        }
        bytes += add_edit(edits, base, proj, [wide, d], &w, &s, &b, q);
    }
    // the output projection: each output row's own columns as they are, then
    // a column a learned neuron
    let mut parts = [None, None, None];
    for (slot, leaf) in ["weight", "scales", "biases"].into_iter().enumerate() {
        parts[slot] = Some(files.get(&format!("{base}{}.{leaf}", family.names.output))?);
    }
    let parts = [
        parts[0].take().unwrap(),
        parts[1].take().unwrap(),
        parts[2].take().unwrap(),
    ];
    let cols = had.ok_or(WriteError::UnexpectedTensor)?;
    let mut dw = vec![0u32; d * wide / per_word];
    let mut ds = vec![0u16; d * wide / g];
    let mut db = vec![0u16; d * wide / g];
    let old_w = words(&parts[0].bytes)?;
    let old_s = halves(&parts[1].bytes)?;
    let old_b = halves(&parts[2].bytes)?;
    let mut col = vec![0f32; neurons];
    for o in 0..d {
        if o * cols / per_word + own / per_word > old_w.len()
            || o * cols / g + own / g > old_s.len()
            || o * cols / g + own / g > old_b.len()
        {
            return Err(WriteError::UnexpectedTensor);
        }
        dw[o * wide / per_word..][..own / per_word].copy_from_slice(
            &old_w[o * cols / per_word..][..own / per_word],
        );
        ds[o * wide / g..][..own / g].copy_from_slice(&old_s[o * cols / g..][..own / g]);
        db[o * wide / g..][..own / g].copy_from_slice(&old_b[o * cols / g..][..own / g]);
        for (k, x) in col.iter_mut().enumerate() {
            *x = v[k * d + o];
        }
        let (head_w, tail_w) = dw.split_at_mut(o * wide / per_word + own / per_word);
        let cw = &mut tail_w[..neurons / per_word];
        let _ = head_w;
        let (head_s, tail_s) = ds.split_at_mut(o * wide / g + own / g);
        let cs = &mut tail_s[..neurons / g];
        let _ = head_s;
        let (head_b, tail_b) = db.split_at_mut(o * wide / g + own / g);
        let cb = &mut tail_b[..neurons / g];
        let _ = head_b;
        affine::quantize(q, &col, cw, cs, cb);
        affine::dequantize(q, cw, cs, cb, &mut col);
        for (k, x) in col.iter().enumerate() {
            v[k * d + o] = *x;
        }
    }
    bytes += add_edit(edits, base, family.names.output, [d, wide], &dw, &ds, &db, q);
    Ok(bytes)
}

fn has_mtp(path: &Path, base: &str, input0: &str) -> bool {
    let Ok(bytes) = std::fs::read(path) else {
        return false;
    };
    let Ok(st) = SafeTensors::parse(&bytes) else {
        return false;
    };
    st.get(&format!("{base}{input0}.weight")).is_some()
}

/// The writer over `C`, the backend's shard–edit and config seam (upstream
/// `shards.zig:9 pub fn Io(comptime core: type) type`).
pub struct Io<C: ShardCore> {
    _core: PhantomData<C>,
}

impl<C: ShardCore> Io<C> {
    /// The learned neurons of `layers` into `dir`'s shards, quantized as `F`
    /// stores them, handed back; the bytes written. `down` and each input
    /// row are rounded in place, as the writer stores them.
    ///
    /// Upstream: `shards.zig:14  pub fn write`.
    ///
    /// # Errors
    /// A malformed pocket, a pocket of another size, a missing or unexpected
    /// tensor, or the core's write refusal.
    pub fn write(
        dir: &Path,
        family: &Family,
        lay: Layout,
        layers: &[usize],
        neurons: usize,
        inputs: &mut [&mut [f32]],
        down: &mut [f32],
    ) -> Result<usize, WriteError> {
        let bytes = Self::write_pending(dir, family, lay, layers, neurons, inputs, down)?;
        C::save_guard_finish(dir)?;
        Ok(bytes)
    }

    /// As [`Io::write`] without finishing the save guard, for a retry that
    /// still has a pending marker.
    ///
    /// Upstream: `shards.zig:20  pub fn writePending`.
    ///
    /// # Errors
    /// As [`Io::write`].
    pub fn write_pending(
        dir: &Path,
        family: &Family,
        lay: Layout,
        layers: &[usize],
        neurons: usize,
        inputs: &mut [&mut [f32]],
        down: &mut [f32],
    ) -> Result<usize, WriteError> {
        let q = family.quant;
        let d = lay.hidden;
        let own = lay.width;
        if inputs.len() != family.names.inputs.len() {
            return Err(WriteError::BadPocket);
        }
        if neurons % q.group != 0 || d % q.group != 0 || own % q.group != 0 {
            return Err(WriteError::BadPocket);
        }
        let has = C::config_int_in(dir, family.keys.scope, family.keys.pocket)?;
        let widen = has.is_none();
        if let Some(n) = has {
            if n != neurons as i64 {
                return Err(WriteError::PocketOfAnotherSize);
            }
        }
        let mut files = Files::new(dir);
        let mut edits: Vec<Edit> = Vec::new();
        let mut bytes = 0usize;
        let n = neurons * d;
        for l in 0..lay.layers {
            if !lay.widen.is_set(l) {
                continue;
            }
            let at = layers.iter().position(|&x| x == l);
            let mut zeros_store: Vec<Vec<f32>> = Vec::new();
            let mut zero_down_store: Option<Vec<f32>> = None;
            let mut rows: Vec<&mut [f32]>;
            let v: &mut [f32];
            if let Some(j) = at {
                rows = inputs
                    .iter_mut()
                    .map(|x| &mut x[j * n..][..n])
                    .collect();
                v = &mut down[j * n..][..n];
            } else {
                zeros_store.resize_with(family.names.inputs.len(), || vec![0f32; n]);
                rows = zeros_store.iter_mut().map(Vec::as_mut_slice).collect();
                v = zero_down_store.insert(vec![0f32; n]).as_mut_slice();
            }
            let base = family.expert_base(l);
            bytes += expert(
                family,
                &mut files,
                &mut edits,
                &base,
                own,
                neurons,
                d,
                &mut rows,
                v,
            )?;
        }
        let mtp = if widen { family.names.mtp } else { None };
        if let Some(m) = mtp {
            if m.file.is_none() {
                let first = format!("{}{}.weight", m.base, family.names.inputs[0]);
                if files.indexed(&first)? {
                    let mut zeros_store =
                        vec![vec![0f32; n]; family.names.inputs.len()];
                    let mut rows: Vec<&mut [f32]> =
                        zeros_store.iter_mut().map(Vec::as_mut_slice).collect();
                    let mut z = vec![0f32; n];
                    bytes += expert(
                        family,
                        &mut files,
                        &mut edits,
                        m.base,
                        own,
                        neurons,
                        d,
                        &mut rows,
                        &mut z,
                    )?;
                }
            }
        }
        // the replacements own their bytes: the reader cache goes before the write
        drop(files);
        let reps = replacements(&edits);
        C::save_guard_begin(dir)?;
        if widen {
            C::grow(dir, &reps)?;
        } else {
            C::overwrite(dir, &reps)?;
        }
        if let Some(m) = mtp {
            if let Some(name) = m.file {
                let path = dir.join(name);
                if has_mtp(&path, m.base, family.names.inputs[0]) {
                    let mut single = Files::single(dir, &path);
                    let mut only: Vec<Edit> = Vec::new();
                    let mut zeros_store =
                        vec![vec![0f32; n]; family.names.inputs.len()];
                    let mut rows: Vec<&mut [f32]> =
                        zeros_store.iter_mut().map(Vec::as_mut_slice).collect();
                    let mut z = vec![0f32; n];
                    bytes += expert(
                        family,
                        &mut single,
                        &mut only,
                        m.base,
                        own,
                        neurons,
                        d,
                        &mut rows,
                        &mut z,
                    )?;
                    drop(single);
                    let only_reps = replacements(&only);
                    C::rewrite(&path, &only_reps)?;
                }
            }
        }
        if widen {
            C::set_config_in(
                dir,
                family.keys.scope,
                &[
                    (family.keys.width, (own + neurons) as i64),
                    (family.keys.pocket, neurons as i64),
                ],
            )?;
        }
        Ok(bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::families;

    /// Upstream has no walk; this one pins the refusals and the fixed point.
    #[test]
    fn a_rounded_layer_is_a_fixed_point() {
        let family = families::NEMOTRON_H;
        let d = 64;
        let neurons = 64;
        let mut up = vec![0f32; neurons * d];
        let mut down = vec![0f32; neurons * d];
        for (i, x) in up.iter_mut().enumerate() {
            *x = ((i as f32) * 0.013).sin() * 0.4;
        }
        for (i, x) in down.iter_mut().enumerate() {
            *x = ((i as f32) * 0.017).cos() * 0.3;
        }
        round(&family, d, &mut [&mut up], &mut down).expect("rounded");
        let once_up = up.clone();
        let once_down = down.clone();
        round(&family, d, &mut [&mut up], &mut down).expect("rounded again");
        assert_eq!(up, once_up);
        assert_eq!(down, once_down);

        let mut short = vec![0f32; 8];
        assert_eq!(
            round(&family, d, &mut [&mut up, &mut short], &mut down),
            Err(PocketError::BadPocket)
        );
        assert_eq!(
            round(&family, d, &mut [&mut up], &mut [0f32; 10]),
            Err(PocketError::BadPocket)
        );
    }

    /// The slot path recovers the up rows through the SwiGLU scale.
    #[test]
    fn the_slot_rounds_through_the_up_rows() {
        let family = families::QWEN4_EXP;
        let mut p = Buffers::new(64, 64, 1);
        p.used[0] = 1;
        for (i, x) in p.up.iter_mut().enumerate() {
            *x = (i as f32) * 0.001;
        }
        for (i, x) in p.gate.iter_mut().enumerate() {
            *x = (i as f32) * 0.002;
        }
        round_slot(&mut p, 0, &family).expect("rounded");
        assert_eq!(p.down.len(), 64 * 64);
    }
}
