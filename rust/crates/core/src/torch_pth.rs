//! torch.save checkpoints read without Python: stored zip members and a pickle
//! VM limited to weights_only's allow-list.
//!
//! Port of `zig/src/core/torch_pth.zig` (599 lines) and its walks
//! (`torch_pth_test.zig` 370 lines, the inline tests in `torch_pth.zig` and
//! `torch_reduce_budget_test.zig` 68 lines). The arena becomes owning
//! [`Vec`]/[`HashMap`] storage: [`Archive`] owns its file, members and tensors
//! and closes the descriptor on drop. The restricted pickle VM keeps
//! upstream's allow-list, recursion limit and resource caps unchanged.

use std::cell::RefCell;
use std::collections::HashMap;
use std::fmt;
use std::fs::File;
use std::io;
use std::path::Path;
use std::rc::Rc;

use crate::torch_zip::{self, Member};

/// The element kinds a state dict's legacy storages name.
///
/// Upstream: `torch_pth.zig:6  pub const DType`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DType {
    F64,
    F32,
    F16,
    Bf16,
    I64,
    I32,
    I16,
    I8,
    U8,
    Bool,
}

/// The width of one element in bytes.
///
/// Upstream: `torch_pth.zig:8  pub fn elementBytes`.
pub fn element_bytes(t: DType) -> usize {
    match t {
        DType::F64 | DType::I64 => 8,
        DType::F32 | DType::I32 => 4,
        DType::F16 | DType::Bf16 | DType::I16 => 2,
        DType::I8 | DType::U8 | DType::Bool => 1,
    }
}

impl DType {
    /// The width of one element in bytes.
    ///
    /// Upstream: `torch_pth.zig:8  pub fn elementBytes`.
    pub fn element_bytes(self) -> usize {
        element_bytes(self)
    }

    fn name(self) -> &'static str {
        match self {
            DType::F64 => "f64",
            DType::F32 => "f32",
            DType::F16 => "f16",
            DType::Bf16 => "bf16",
            DType::I64 => "i64",
            DType::I32 => "i32",
            DType::I16 => "i16",
            DType::I8 => "i8",
            DType::U8 => "u8",
            DType::Bool => "bool",
        }
    }
}

/// torch's legacy storage class names, as torch.save pickles them.
///
/// Upstream: `torch_pth.zig:18  fn storageType`.
fn storage_type(name: &[u8]) -> Option<DType> {
    match name {
        b"DoubleStorage" => Some(DType::F64),
        b"FloatStorage" => Some(DType::F32),
        b"HalfStorage" => Some(DType::F16),
        b"BFloat16Storage" => Some(DType::Bf16),
        b"LongStorage" => Some(DType::I64),
        b"IntStorage" => Some(DType::I32),
        b"ShortStorage" => Some(DType::I16),
        b"CharStorage" => Some(DType::I8),
        b"ByteStorage" => Some(DType::U8),
        b"BoolStorage" => Some(DType::Bool),
        _ => None,
    }
}

/// One state-dict entry: a view into the storage member `data/<storage>`.
///
/// Upstream: `torch_pth.zig:30  pub const Tensor`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Tensor {
    pub dtype: DType,
    pub storage: Vec<u8>,
    pub storage_numel: u64,
    /// Offset in elements.
    pub offset: u64,
    pub shape: Vec<u64>,
    pub stride: Vec<u64>,
}

/// Why an archive, a tensor or its bytes were refused.
///
/// Upstream: `torch_pth.zig`'s error set plus [`torch_zip`]'s refusals and I/O.
#[derive(Debug)]
pub enum Error {
    BadArchive,
    BigEndianArchive,
    BadPickle,
    ForbiddenGlobal,
    UnsupportedPickle,
    PickleBudgetExceeded,
    MissingTensor,
    UnexpectedDType,
    ShapeMismatch,
    NonContiguousTensor,
    MissingStorage,
    ShortRead,
    ChecksumMismatch,
    CompressedMember,
    Io(io::Error),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::BadArchive => f.write_str("BadArchive"),
            Error::BigEndianArchive => f.write_str("BigEndianArchive"),
            Error::BadPickle => f.write_str("BadPickle"),
            Error::ForbiddenGlobal => f.write_str("ForbiddenGlobal"),
            Error::UnsupportedPickle => f.write_str("UnsupportedPickle"),
            Error::PickleBudgetExceeded => f.write_str("PickleBudgetExceeded"),
            Error::MissingTensor => f.write_str("MissingTensor"),
            Error::UnexpectedDType => f.write_str("UnexpectedDType"),
            Error::ShapeMismatch => f.write_str("ShapeMismatch"),
            Error::NonContiguousTensor => f.write_str("NonContiguousTensor"),
            Error::MissingStorage => f.write_str("MissingStorage"),
            Error::ShortRead => f.write_str("ShortRead"),
            Error::ChecksumMismatch => f.write_str("ChecksumMismatch"),
            Error::CompressedMember => f.write_str("CompressedMember"),
            Error::Io(e) => e.fmt(f),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Error::Io(e) => Some(e),
            _ => None,
        }
    }
}

/// Zig errors compare by tag; the port compares I/O by kind and otherwise by
/// variant.
impl PartialEq for Error {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Error::Io(a), Error::Io(b)) => a.kind() == b.kind(),
            (a, b) => std::mem::discriminant(a) == std::mem::discriminant(b),
        }
    }
}

impl From<torch_zip::Error> for Error {
    fn from(e: torch_zip::Error) -> Self {
        match e {
            torch_zip::Error::BadArchive => Error::BadArchive,
            torch_zip::Error::ShortRead => Error::ShortRead,
            torch_zip::Error::ChecksumMismatch => Error::ChecksumMismatch,
            torch_zip::Error::CompressedMember => Error::CompressedMember,
            torch_zip::Error::Io(e) => Error::Io(e),
        }
    }
}

impl From<io::Error> for Error {
    fn from(e: io::Error) -> Self {
        Error::Io(e)
    }
}

/// One torch.save archive: its zip members, its state-dict tensors and its top
/// directory prefix.
///
/// Upstream: `torch_pth.zig:44  pub const Archive`.
pub struct Archive {
    file: File,
    members: HashMap<Vec<u8>, Member>,
    pub tensors: HashMap<Vec<u8>, Tensor>,
    /// The archive's top directory with its slash ("<name>/"), as torch.save names it.
    pub prefix: Vec<u8>,
}

impl Archive {
    /// Open a state dict whose root maps names directly to tensors.
    ///
    /// Upstream: `torch_pth.zig:53  pub fn open`.
    ///
    /// # Errors
    /// [`Error::BadArchive`], [`Error::BigEndianArchive`], the pickle VM's
    /// refusals and the zip reader's refusals.
    pub fn open(path: impl AsRef<Path>) -> Result<Archive, Error> {
        Self::open_as(path.as_ref(), false)
    }

    /// A root dict nesting state dicts beside plain values: tensors are named
    /// by their keys joined with '/'.
    ///
    /// Upstream: `torch_pth.zig:58  pub fn openNested`.
    ///
    /// # Errors
    /// [`Archive::open`]'s refusals plus [`Error::BadPickle`] for duplicate
    /// names and roots past eight levels.
    pub fn open_nested(path: impl AsRef<Path>) -> Result<Archive, Error> {
        Self::open_as(path.as_ref(), true)
    }

    /// Upstream: `torch_pth.zig:62  fn openAs`.
    fn open_as(path: &Path, nested: bool) -> Result<Archive, Error> {
        let mut file = File::open(path)?;
        let members = torch_zip::read_directory(&mut file)?;
        let mut pickle_name: Option<Vec<u8>> = None;
        for key in members.keys() {
            if !key.ends_with(b"/data.pkl") {
                continue;
            }
            if pickle_name.is_some() {
                return Err(Error::BadArchive);
            }
            pickle_name = Some(key.clone());
        }
        let name = pickle_name.ok_or(Error::BadArchive)?;
        let prefix = name[..name.len() - b"data.pkl".len()].to_vec();
        let mut order_name = prefix.clone();
        order_name.extend_from_slice(b"byteorder");
        if let Some(&m) = members.get(&order_name) {
            if m.size > 16 {
                return Err(Error::BadArchive);
            }
            let size = usize::try_from(m.size).map_err(|_| Error::BadArchive)?;
            let mut order = vec![0u8; size];
            torch_zip::read_member(&mut file, m, &mut order)?;
            if order != b"little" {
                return Err(Error::BigEndianArchive);
            }
        }
        let pm = *members.get(&name).ok_or(Error::BadArchive)?;
        if pm.size > 64 << 20 {
            return Err(Error::BadArchive);
        }
        let size = usize::try_from(pm.size).map_err(|_| Error::BadArchive)?;
        let mut pickle = vec![0u8; size];
        torch_zip::read_member(&mut file, pm, &mut pickle)?;
        let tensors = unpickle(&pickle, nested)?;
        Ok(Archive {
            file,
            members,
            tensors,
            prefix,
        })
    }

    /// Close the archive. Rust closes the file and frees the maps on drop;
    /// this consumes the handle for callers mirroring upstream's explicit close.
    ///
    /// Upstream: `torch_pth.zig:93  pub fn close`.
    pub fn close(self) {}

    /// The tensor `name` names, or [`Error::MissingTensor`].
    ///
    /// Upstream: `torch_pth.zig:99  pub fn tensor`.
    ///
    /// # Errors
    /// [`Error::MissingTensor`] when the state dict lacks the name.
    pub fn tensor(&self, name: impl AsRef<[u8]>) -> Result<&Tensor, Error> {
        let name = name.as_ref();
        match self.tensors.get(name) {
            Some(t) => Ok(t),
            None => {
                let shown = String::from_utf8_lossy(name);
                eprintln!("codec.pth has no tensor {shown}");
                Err(Error::MissingTensor)
            }
        }
    }

    /// name's elements as stored (row-major bytes): dtype and shape as given,
    /// the member CRC-checked.
    ///
    /// Upstream: `torch_pth.zig:107  pub fn readRaw`.
    ///
    /// # Errors
    /// [`Error::MissingTensor`], [`Error::UnexpectedDType`],
    /// [`Error::ShapeMismatch`], [`Error::NonContiguousTensor`],
    /// [`Error::BadArchive`], [`Error::MissingStorage`] and the zip member's
    /// checksum or I/O refusals.
    pub fn read_raw(
        &mut self,
        name: impl AsRef<[u8]>,
        dtype: DType,
        shape: &[u64],
    ) -> Result<Vec<u8>, Error> {
        let name = name.as_ref();
        let t = self.tensor(name)?.clone();
        if t.dtype != dtype {
            return Err(Error::UnexpectedDType);
        }
        if t.shape.as_slice() != shape {
            let shown = String::from_utf8_lossy(name);
            eprintln!("tensor {shown} has shape {:?}, expected {shape:?}", t.shape);
            return Err(Error::ShapeMismatch);
        }
        if t.shape.len() != t.stride.len() {
            return Err(Error::BadArchive);
        }
        let mut numel: u64 = 1;
        for i in (0..t.shape.len()).rev() {
            if t.shape[i] != 1 && t.stride[i] != numel {
                return Err(Error::NonContiguousTensor);
            }
            numel = numel.checked_mul(t.shape[i]).ok_or(Error::BadArchive)?;
        }
        if t.offset > t.storage_numel || numel > t.storage_numel - t.offset {
            return Err(Error::BadArchive);
        }
        let width = element_bytes(dtype) as u64;
        let mut key = self.prefix.clone();
        key.extend_from_slice(b"data/");
        key.extend_from_slice(&t.storage);
        let m = *self.members.get(&key).ok_or(Error::MissingStorage)?;
        let expected = t
            .storage_numel
            .checked_mul(width)
            .ok_or(Error::BadArchive)?;
        if m.size != expected {
            return Err(Error::BadArchive);
        }
        let size = usize::try_from(m.size).map_err(|_| Error::BadArchive)?;
        let mut all = vec![0u8; size];
        torch_zip::read_member(&mut self.file, m, &mut all)?;
        if t.offset == 0 && numel == t.storage_numel {
            return Ok(all);
        }
        let start_u64 = t.offset.checked_mul(width).ok_or(Error::BadArchive)?;
        let len_u64 = numel.checked_mul(width).ok_or(Error::BadArchive)?;
        let start = usize::try_from(start_u64).map_err(|_| Error::BadArchive)?;
        let len = usize::try_from(len_u64).map_err(|_| Error::BadArchive)?;
        let end = start.checked_add(len).ok_or(Error::BadArchive)?;
        if end > all.len() {
            return Err(Error::BadArchive);
        }
        Ok(all[start..end].to_vec())
    }

    /// name's float32 elements row-major, its shape and its storage member's
    /// CRC-32 checked.
    ///
    /// Upstream: `torch_pth.zig:137  pub fn readF32`.
    ///
    /// # Errors
    /// [`Error::MissingTensor`], [`Error::UnexpectedDType`],
    /// [`Error::ShapeMismatch`], [`Error::NonContiguousTensor`],
    /// [`Error::BadArchive`], [`Error::MissingStorage`] and the zip member's
    /// checksum or I/O refusals.
    pub fn read_f32(&mut self, name: impl AsRef<[u8]>, shape: &[u64]) -> Result<Vec<f32>, Error> {
        let name = name.as_ref();
        let t = self.tensor(name)?.clone();
        if t.dtype != DType::F32 {
            let shown = String::from_utf8_lossy(name);
            eprintln!(
                "codec.pth tensor {shown} is {}, not float32",
                t.dtype.name()
            );
            return Err(Error::UnexpectedDType);
        }
        if t.shape.as_slice() != shape {
            let shown = String::from_utf8_lossy(name);
            eprintln!(
                "codec.pth tensor {shown} has shape {:?}, expected {shape:?}",
                t.shape
            );
            return Err(Error::ShapeMismatch);
        }
        if t.shape.len() != t.stride.len() {
            return Err(Error::BadArchive);
        }
        let mut numel: u64 = 1;
        for i in (0..t.shape.len()).rev() {
            if t.shape[i] != 1 && t.stride[i] != numel {
                return Err(Error::NonContiguousTensor);
            }
            numel = numel.checked_mul(t.shape[i]).ok_or(Error::BadArchive)?;
        }
        if t.offset > t.storage_numel || numel > t.storage_numel - t.offset {
            return Err(Error::BadArchive);
        }
        let mut key = self.prefix.clone();
        key.extend_from_slice(b"data/");
        key.extend_from_slice(&t.storage);
        let m = *self.members.get(&key).ok_or(Error::MissingStorage)?;
        let expected = t.storage_numel.checked_mul(4).ok_or(Error::BadArchive)?;
        if m.size != expected {
            return Err(Error::BadArchive);
        }
        let size = usize::try_from(m.size).map_err(|_| Error::BadArchive)?;
        let mut all_bytes = vec![0u8; size];
        torch_zip::read_member(&mut self.file, m, &mut all_bytes)?;
        let count = usize::try_from(t.storage_numel).map_err(|_| Error::BadArchive)?;
        if all_bytes.len() != count * 4 {
            return Err(Error::BadArchive);
        }
        let all: Vec<f32> = all_bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        if t.offset == 0 && numel == all.len() as u64 {
            return Ok(all);
        }
        let start = usize::try_from(t.offset).map_err(|_| Error::BadArchive)?;
        let len = usize::try_from(numel).map_err(|_| Error::BadArchive)?;
        let end = start.checked_add(len).ok_or(Error::BadArchive)?;
        if end > all.len() {
            return Err(Error::BadArchive);
        }
        Ok(all[start..end].to_vec())
    }
}

/// Upstream: `torch_pth.zig:169  const GlobalRef`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GlobalRef {
    OrderedDict,
    RebuildTensorV2,
    StorageType(DType),
}

/// Upstream: `torch_pth.zig:171  const Storage`.
#[derive(Clone, Debug)]
struct Storage {
    dtype: DType,
    key: Rc<[u8]>,
    numel: u64,
}

/// Upstream: `torch_pth.zig:173  const Dict`.
#[derive(Default, Debug)]
struct Dict {
    keys: Vec<Value>,
    values: Vec<Value>,
}

impl Dict {
    /// Upstream: `torch_pth.zig:177  fn put`.
    fn put(&mut self, k: Value, v: Value) {
        self.keys.push(k);
        self.values.push(v);
    }
}

/// Upstream: `torch_pth.zig:183  const Value`.
///
/// Upstream's arena pointers become shared [`Rc`]s so BINGET's copy has the
/// same aliasing semantics; mutable containers carry [`RefCell`].
#[derive(Clone, Debug)]
#[allow(dead_code)] // scalar payloads mirror upstream's Value though the state-dict VM never reads them
enum Value {
    None,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(Rc<[u8]>),
    List(Rc<RefCell<Vec<Value>>>),
    Tuple(Rc<[Value]>),
    Dict(Rc<RefCell<Dict>>),
    Global(GlobalRef),
    Storage(Storage),
    Tensor(Rc<Tensor>),
}

/// Upstream: `torch_pth.zig:197  const Reader`.
struct Reader<'a> {
    data: &'a [u8],
    at: usize,
}

impl<'a> Reader<'a> {
    /// Upstream: `torch_pth.zig:201  fn bytes`.
    fn bytes(&mut self, n: usize) -> Result<&'a [u8], Error> {
        if self.at > self.data.len() || n > self.data.len() - self.at {
            return Err(Error::BadPickle);
        }
        let out = &self.data[self.at..self.at + n];
        self.at += n;
        Ok(out)
    }

    /// Upstream: `torch_pth.zig:207  fn byte`.
    fn byte(&mut self) -> Result<u8, Error> {
        Ok(self.bytes(1)?[0])
    }

    /// Upstream: `torch_pth.zig:211  fn int` (little-endian unsigned).
    fn u16(&mut self) -> Result<u16, Error> {
        let b = self.bytes(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    fn u32(&mut self) -> Result<u32, Error> {
        let b = self.bytes(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn i32(&mut self) -> Result<i32, Error> {
        let b = self.bytes(4)?;
        Ok(i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    /// Upstream: `torch_pth.zig:215  fn line`.
    fn line(&mut self) -> Result<&'a [u8], Error> {
        let rest = &self.data[self.at..];
        let end = rest
            .iter()
            .position(|&b| b == b'\n')
            .ok_or(Error::BadPickle)?;
        let out = &self.data[self.at..self.at + end];
        self.at += end + 1;
        Ok(out)
    }
}

/// Upstream: `torch_pth.zig:222  fn resolveGlobal`.
fn resolve_global(module: &[u8], name: &[u8]) -> Result<GlobalRef, Error> {
    if module == b"collections" && name == b"OrderedDict" {
        return Ok(GlobalRef::OrderedDict);
    }
    if module == b"torch._utils" && name == b"_rebuild_tensor_v2" {
        return Ok(GlobalRef::RebuildTensorV2);
    }
    if module == b"torch" {
        if let Some(t) = storage_type(name) {
            return Ok(GlobalRef::StorageType(t));
        }
    }
    let module = String::from_utf8_lossy(module);
    let name = String::from_utf8_lossy(name);
    eprintln!("codec.pth pickle names {module}.{name}, outside the tensor state-dict allow-list");
    Err(Error::ForbiddenGlobal)
}

/// Upstream: `torch_pth.zig:230  fn pop`.
fn pop(stack: &mut Vec<Value>) -> Result<Value, Error> {
    stack.pop().ok_or(Error::BadPickle)
}

/// Upstream: `torch_pth.zig:234  fn topDict`.
fn top_dict(stack: &[Value]) -> Result<Rc<RefCell<Dict>>, Error> {
    match stack.last() {
        Some(Value::Dict(d)) => Ok(Rc::clone(d)),
        _ => Err(Error::BadPickle),
    }
}

/// Upstream: `torch_pth.zig:242  fn newDict`.
fn new_dict() -> Rc<RefCell<Dict>> {
    Rc::new(RefCell::new(Dict::default()))
}

/// Upstream: `torch_pth.zig:248  fn nonNegative`.
fn non_negative(v: &Value) -> Result<u64, Error> {
    match v {
        Value::Int(i) if *i >= 0 => Ok(*i as u64),
        _ => Err(Error::BadPickle),
    }
}

/// Upstream: `torch_pth.zig:255  fn intTuple`.
fn int_tuple(v: &Value) -> Result<Vec<u64>, Error> {
    let Value::Tuple(items) = v else {
        return Err(Error::BadPickle);
    };
    let mut out = Vec::with_capacity(items.len());
    for item in items.iter() {
        out.push(non_negative(item)?);
    }
    Ok(out)
}

/// torch.save's persistent id for a storage: ("storage", <Type>Storage, key,
/// location, numel).
///
/// Upstream: `torch_pth.zig:266  fn persistent`.
fn persistent(pid: Value) -> Result<Storage, Error> {
    let Value::Tuple(t) = pid else {
        return Err(Error::BadPickle);
    };
    if t.len() != 5 {
        return Err(Error::BadPickle);
    }
    let Value::Str(kind) = &t[0] else {
        return Err(Error::BadPickle);
    };
    if kind.as_ref() != b"storage" {
        return Err(Error::BadPickle);
    }
    let dtype = match &t[1] {
        Value::Global(GlobalRef::StorageType(d)) => *d,
        _ => return Err(Error::BadPickle),
    };
    let Value::Str(key) = &t[2] else {
        return Err(Error::BadPickle);
    };
    if !matches!(&t[3], Value::Str(_)) {
        return Err(Error::BadPickle);
    }
    let numel = non_negative(&t[4])?;
    Ok(Storage {
        dtype,
        key: Rc::clone(key),
        numel,
    })
}

/// Upstream: `torch_pth.zig:284  fn reduce`.
fn reduce(f: Value, args: Value) -> Result<Value, Error> {
    let Value::Tuple(items) = args else {
        return Err(Error::BadPickle);
    };
    let Value::Global(g) = f else {
        return Err(Error::BadPickle);
    };
    match g {
        GlobalRef::OrderedDict => {
            if !items.is_empty() {
                return Err(Error::BadPickle);
            }
            Ok(Value::Dict(new_dict()))
        }
        GlobalRef::RebuildTensorV2 => {
            // (storage, storage_offset, size, stride, requires_grad, backward_hooks[, metadata])
            if items.len() < 6 || items.len() > 7 {
                return Err(Error::BadPickle);
            }
            let st = match &items[0] {
                Value::Storage(s) => s.clone(),
                _ => return Err(Error::BadPickle),
            };
            let shape = int_tuple(&items[2])?;
            let stride = int_tuple(&items[3])?;
            if shape.len() != stride.len() {
                return Err(Error::BadPickle);
            }
            if !matches!(&items[4], Value::Bool(_)) {
                return Err(Error::BadPickle);
            }
            match &items[5] {
                Value::Dict(d) => {
                    if !d.borrow().keys.is_empty() {
                        return Err(Error::BadPickle);
                    }
                }
                _ => return Err(Error::BadPickle),
            }
            let offset = non_negative(&items[1])?;
            Ok(Value::Tensor(Rc::new(Tensor {
                dtype: st.dtype,
                storage: st.key.to_vec(),
                storage_numel: st.numel,
                offset,
                shape,
                stride,
            })))
        }
        GlobalRef::StorageType(_) => Err(Error::BadPickle),
    }
}

/// A nested root's tensors into `out` under `prefix`; plain values (numbers,
/// strings, lists) are not weights.
///
/// Upstream: `torch_pth.zig:322  fn collect`.
fn collect(
    out: &mut HashMap<Vec<u8>, Tensor>,
    prefix: &[u8],
    d: &RefCell<Dict>,
    depth: usize,
) -> Result<(), Error> {
    if depth > 8 {
        return Err(Error::BadPickle);
    }
    let dict = d.borrow();
    for (k, v) in dict.keys.iter().zip(dict.values.iter()) {
        let Value::Str(k) = k else {
            continue;
        };
        let name = if prefix.is_empty() {
            k.to_vec()
        } else {
            let mut joined = Vec::with_capacity(prefix.len() + 1 + k.len());
            joined.extend_from_slice(prefix);
            joined.push(b'/');
            joined.extend_from_slice(k);
            joined
        };
        match v {
            Value::Tensor(t) => {
                if out.contains_key(&name) {
                    return Err(Error::BadPickle);
                }
                out.insert(name, (**t).clone());
            }
            Value::Dict(sub) => collect(out, &name, sub, depth + 1)?,
            _ => {}
        }
    }
    Ok(())
}

/// Resource caps for the restricted pickle VM so hostile inputs cannot exhaust
/// host memory.
///
/// Upstream: `torch_pth.zig:340  const max_vm_opcodes` .. `:343  const max_vm_memo`.
const MAX_VM_OPCODES: usize = 2_000_000;
const MAX_VM_CONTAINERS: usize = 65_536;
const MAX_VM_STACK: usize = 65_536;
const MAX_VM_MEMO: usize = 131_072;

/// The state dict's tensors by name. Unknown opcodes and globals are refused,
/// never run.
///
/// Upstream: `torch_pth.zig:346  fn unpickle`.
fn unpickle(data: &[u8], nested: bool) -> Result<HashMap<Vec<u8>, Tensor>, Error> {
    let mut stack: Vec<Value> = Vec::new();
    let mut marks: Vec<usize> = Vec::new();
    let mut memo: HashMap<u32, Value> = HashMap::new();
    let mut r = Reader { data, at: 0 };
    let mut ops: usize = 0;
    let mut containers: usize = 0;
    loop {
        ops += 1;
        if ops > MAX_VM_OPCODES || stack.len() > MAX_VM_STACK || marks.len() > MAX_VM_STACK {
            return Err(Error::PickleBudgetExceeded);
        }
        let op = r.byte()?;
        match op {
            0x80 => {
                // PROTO
                let v = r.byte()?;
                if !(2..=5).contains(&v) {
                    return Err(Error::UnsupportedPickle);
                }
            }
            b'}' => {
                // EMPTY_DICT
                containers += 1;
                if containers > MAX_VM_CONTAINERS {
                    return Err(Error::PickleBudgetExceeded);
                }
                stack.push(Value::Dict(new_dict()));
            }
            b')' => {
                // EMPTY_TUPLE
                let empty: Rc<[Value]> = Vec::new().into();
                stack.push(Value::Tuple(empty));
            }
            b'(' => marks.push(stack.len()), // MARK
            b't' => {
                // TUPLE
                let at = marks.pop().ok_or(Error::BadPickle)?;
                if at > stack.len() {
                    return Err(Error::BadPickle);
                }
                let items: Rc<[Value]> = stack[at..].to_vec().into();
                stack.truncate(at);
                stack.push(Value::Tuple(items));
            }
            0x85..=0x87 => {
                // TUPLE1, TUPLE2, TUPLE3
                let n = usize::from(op - 0x84);
                if stack.len() < n {
                    return Err(Error::BadPickle);
                }
                let at = stack.len() - n;
                let items: Rc<[Value]> = stack[at..].to_vec().into();
                stack.truncate(at);
                stack.push(Value::Tuple(items));
            }
            b'X' => {
                // BINUNICODE
                let len = r.u32()? as usize;
                let s: Rc<[u8]> = Rc::from(r.bytes(len)?);
                stack.push(Value::Str(s));
            }
            0x8c => {
                // SHORT_BINUNICODE
                let len = usize::from(r.byte()?);
                let s: Rc<[u8]> = Rc::from(r.bytes(len)?);
                stack.push(Value::Str(s));
            }
            b'c' => {
                // GLOBAL
                let module = r.line()?;
                let name = r.line()?;
                let g = resolve_global(module, name)?;
                stack.push(Value::Global(g));
            }
            b'K' => stack.push(Value::Int(i64::from(r.byte()?))), // BININT1
            b'M' => stack.push(Value::Int(i64::from(r.u16()?))),  // BININT2
            b'J' => stack.push(Value::Int(i64::from(r.i32()?))),  // BININT
            0x8a => {
                // LONG1
                let n = usize::from(r.byte()?);
                if n > 8 {
                    return Err(Error::UnsupportedPickle);
                }
                let b = r.bytes(n)?;
                let v: i64 = if n == 0 {
                    0
                } else {
                    let fill = if b[n - 1] & 0x80 != 0 { 0xff } else { 0x00 };
                    let mut buf = [fill; 8];
                    buf[..n].copy_from_slice(b);
                    i64::from_le_bytes(buf)
                };
                stack.push(Value::Int(v));
            }
            b'N' => stack.push(Value::None),
            b'G' => {
                // BINFLOAT
                let b = r.bytes(8)?;
                let bits = u64::from_be_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]);
                stack.push(Value::Float(f64::from_bits(bits)));
            }
            b']' => {
                // EMPTY_LIST
                containers += 1;
                if containers > MAX_VM_CONTAINERS {
                    return Err(Error::PickleBudgetExceeded);
                }
                stack.push(Value::List(Rc::new(RefCell::new(Vec::new()))));
            }
            b'a' => {
                // APPEND
                let v = pop(&mut stack)?;
                match stack.last() {
                    Some(Value::List(l)) => l.borrow_mut().push(v),
                    _ => return Err(Error::BadPickle),
                }
            }
            b'e' => {
                // APPENDS
                let at = marks.pop().ok_or(Error::BadPickle)?;
                if at == 0 || at > stack.len() {
                    return Err(Error::BadPickle);
                }
                let l = match &stack[at - 1] {
                    Value::List(l) => Rc::clone(l),
                    _ => return Err(Error::BadPickle),
                };
                let tail = stack[at..].to_vec();
                l.borrow_mut().extend(tail);
                stack.truncate(at);
            }
            0x88 => stack.push(Value::Bool(true)),  // NEWTRUE
            0x89 => stack.push(Value::Bool(false)), // NEWFALSE
            b'q' | b'r' => {
                // BINPUT, LONG_BINPUT
                let key = if op == b'q' {
                    u32::from(r.byte()?)
                } else {
                    r.u32()?
                };
                let Some(top) = stack.last() else {
                    return Err(Error::BadPickle);
                };
                if memo.len() >= MAX_VM_MEMO && !memo.contains_key(&key) {
                    return Err(Error::PickleBudgetExceeded);
                }
                memo.insert(key, top.clone());
            }
            b'h' | b'j' => {
                // BINGET, LONG_BINGET
                let key = if op == b'h' {
                    u32::from(r.byte()?)
                } else {
                    r.u32()?
                };
                let v = memo.get(&key).ok_or(Error::BadPickle)?.clone();
                stack.push(v);
            }
            b'Q' => {
                // BINPERSID
                let pid = pop(&mut stack)?;
                let st = persistent(pid)?;
                stack.push(Value::Storage(st));
            }
            b'R' => {
                // REDUCE
                let args = pop(&mut stack)?;
                let f = pop(&mut stack)?;
                if matches!(&f, Value::Global(GlobalRef::OrderedDict)) {
                    containers += 1;
                    if containers > MAX_VM_CONTAINERS {
                        return Err(Error::PickleBudgetExceeded);
                    }
                }
                let value = reduce(f, args)?;
                stack.push(value);
            }
            b's' => {
                // SETITEM
                let v = pop(&mut stack)?;
                let k = pop(&mut stack)?;
                let d = top_dict(&stack)?;
                d.borrow_mut().put(k, v);
            }
            b'u' => {
                // SETITEMS
                let at = marks.pop().ok_or(Error::BadPickle)?;
                if at == 0 || at > stack.len() {
                    return Err(Error::BadPickle);
                }
                let d = match &stack[at - 1] {
                    Value::Dict(d) => Rc::clone(d),
                    _ => return Err(Error::BadPickle),
                };
                if (stack.len() - at) % 2 != 0 {
                    return Err(Error::BadPickle);
                }
                let mut items = stack.split_off(at).into_iter();
                let mut d = d.borrow_mut();
                while let (Some(k), Some(v)) = (items.next(), items.next()) {
                    d.put(k, v);
                }
            }
            b'b' => {
                // BUILD: the state dict's _metadata attribute, not needed to read tensors
                match pop(&mut stack)? {
                    Value::Dict(_) | Value::None => {}
                    _ => return Err(Error::BadPickle),
                }
                let _ = top_dict(&stack)?;
            }
            b'.' => {
                // STOP
                let root = pop(&mut stack)?;
                let Value::Dict(root) = root else {
                    return Err(Error::BadPickle);
                };
                let mut out: HashMap<Vec<u8>, Tensor> = HashMap::new();
                if nested {
                    collect(&mut out, b"", &root, 0)?;
                    return Ok(out);
                }
                let dict = root.borrow();
                for (k, v) in dict.keys.iter().zip(dict.values.iter()) {
                    match (k, v) {
                        (Value::Str(k), Value::Tensor(t)) => {
                            if out.insert(k.to_vec(), (**t).clone()).is_some() {
                                return Err(Error::BadPickle);
                            }
                        }
                        _ => return Err(Error::BadPickle),
                    }
                }
                return Ok(out);
            }
            _ => {
                eprintln!("codec.pth pickle opcode 0x{op:02x} is outside the state-dict subset");
                return Err(Error::UnsupportedPickle);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    /// A torch.save pickle, written opcode by opcode (protocol 2, as torch.save writes it).
    ///
    /// Upstream: `torch_pth_test.zig:8  const Pickle`.
    struct Pickle {
        b: Vec<u8>,
    }

    impl Pickle {
        fn new() -> Self {
            Pickle { b: Vec::new() }
        }

        /// Upstream: `torch_pth_test.zig:11  fn op`.
        fn op(&mut self, bytes: &[u8]) {
            self.b.extend_from_slice(bytes);
        }

        /// Upstream: `torch_pth_test.zig:15  fn str`.
        fn string(&mut self, s: &str) {
            self.op(b"X");
            self.op(&(s.len() as u32).to_le_bytes());
            self.op(s.as_bytes());
        }

        /// Upstream: `torch_pth_test.zig:23  fn int`.
        fn int(&mut self, v: u16) {
            if v < 256 {
                self.op(&[b'K', v as u8]);
            } else {
                self.op(&[b'M', (v & 0xff) as u8, (v >> 8) as u8]);
            }
        }

        /// Upstream: `torch_pth_test.zig:27  fn ints`.
        fn ints(&mut self, vs: &[u16]) {
            self.op(b"(");
            for &v in vs {
                self.int(v);
            }
            self.op(b"t");
        }

        /// An OrderedDict, its items and the `_metadata` attribute torch's state dicts carry (BUILD).
        ///
        /// Upstream: `torch_pth_test.zig:34  fn stateDictOpen`.
        fn state_dict_open(&mut self) {
            self.op(b"ccollections\nOrderedDict\n)R(");
        }

        /// Upstream: `torch_pth_test.zig:38  fn stateDictClose`.
        fn state_dict_close(&mut self) {
            self.op(b"u}");
            self.string("_metadata");
            self.op(b"ccollections\nOrderedDict\n)R");
            self.string("");
            self.op(b"}");
            self.string("version");
            self.int(1);
            self.op(b"sssb");
        }

        /// _rebuild_tensor_v2((storage, Type, key, "cpu", numel), offset, shape, stride, False, OrderedDict()).
        ///
        /// Upstream: `torch_pth_test.zig:50  fn tensor`.
        fn tensor(
            &mut self,
            storage: &str,
            key: &str,
            numel: u16,
            offset: u16,
            shape: &[u16],
            stride: &[u16],
        ) {
            self.op(b"ctorch._utils\n_rebuild_tensor_v2\n((");
            self.string("storage");
            self.op(b"ctorch\n");
            self.op(storage.as_bytes());
            self.op(b"\n");
            self.string(key);
            self.string("cpu");
            self.int(numel);
            self.op(b"tQ");
            self.int(offset);
            self.ints(shape);
            self.ints(stride);
            self.op(b"\x89ccollections\nOrderedDict\n)RtR");
        }

        /// Upstream: `torch_pth_test.zig:66  fn done`.
        fn done(&mut self) -> Vec<u8> {
            self.op(b".");
            self.b.clone()
        }
    }

    /// Upstream: `torch_pth_test.zig:76  const Entry`.
    struct Entry<'a> {
        name: &'a [u8],
        data: &'a [u8],
        method: u16,
        crc: Option<u32>,
    }

    impl<'a> Entry<'a> {
        fn stored(name: &'a [u8], data: &'a [u8]) -> Self {
            Entry {
                name,
                data,
                method: 0,
                crc: None,
            }
        }
    }

    /// Upstream: `torch_pth_test.zig:78  fn put16`.
    fn put16(l: &mut Vec<u8>, v: u16) {
        l.extend_from_slice(&v.to_le_bytes());
    }

    /// Upstream: `torch_pth_test.zig:84  fn put32`.
    fn put32(l: &mut Vec<u8>, v: u32) {
        l.extend_from_slice(&v.to_le_bytes());
    }

    /// A zip of stored members (local headers, central directory, end record),
    /// as torch.save lays it out.
    ///
    /// Upstream: `torch_pth_test.zig:91  fn zipBytes`.
    fn zip_bytes(entries: &[Entry<'_>]) -> Vec<u8> {
        let mut out: Vec<u8> = Vec::new();
        let mut cd: Vec<u8> = Vec::new();
        for e in entries {
            let crc = e.crc.unwrap_or_else(|| crc32fast::hash(e.data));
            let local = out.len() as u32;
            for (central, l) in [false, true].into_iter().zip([&mut out, &mut cd]) {
                put32(l, if central { 0x0201_4b50 } else { 0x0403_4b50 });
                if central {
                    put16(l, 20);
                }
                for v in [20u16, 0, e.method, 0, 0] {
                    put16(l, v);
                }
                for v in [crc, e.data.len() as u32, e.data.len() as u32] {
                    put32(l, v);
                }
                put16(l, e.name.len() as u16);
                put16(l, 0);
                if central {
                    for v in [0u16, 0, 0] {
                        put16(l, v);
                    }
                    put32(l, 0);
                    put32(l, local);
                }
                l.extend_from_slice(e.name);
            }
            out.extend_from_slice(e.data);
        }
        let cd_off = out.len() as u32;
        out.extend_from_slice(&cd);
        put32(&mut out, 0x0605_4b50);
        for v in [0u16, 0, entries.len() as u16, entries.len() as u16] {
            put16(&mut out, v);
        }
        put32(&mut out, cd.len() as u32);
        put32(&mut out, cd_off);
        put16(&mut out, 0);
        out
    }

    static NEXT_FIXTURE: AtomicU64 = AtomicU64::new(0);

    /// Upstream: `torch_pth_test.zig:125  const Fixture`.
    struct Fixture {
        dir: std::path::PathBuf,
        path: std::path::PathBuf,
    }

    impl Fixture {
        fn init(bytes: &[u8]) -> Fixture {
            let n = NEXT_FIXTURE.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!("torch-pth-{}-{n}", std::process::id()));
            std::fs::create_dir_all(&dir).expect("temp dir");
            let path = dir.join("model.pth");
            std::fs::write(&path, bytes).expect("write");
            Fixture { dir, path }
        }
    }

    impl Drop for Fixture {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.dir);
        }
    }

    /// Ten float32 values 0..9 and six bf16 words, as the storages "0" and "1".
    ///
    /// Upstream: `torch_pth_test.zig:146  fn storages`.
    fn storages() -> ([u8; 40], [u8; 12]) {
        let mut f32s = [0u8; 40];
        for i in 0..10usize {
            f32s[i * 4..][..4].copy_from_slice(&(i as f32).to_bits().to_le_bytes());
        }
        let bf16s = [1u8, 0, 2, 0, 3, 0, 4, 0, 5, 0, 6, 0];
        (f32s, bf16s)
    }

    /// A state dict under "model", a tensor two dicts down under "ema", and
    /// plain values beside them.
    ///
    /// Upstream: `torch_pth_test.zig:159  fn nestedPickle`.
    fn nested_pickle(p: &mut Pickle) -> Vec<u8> {
        p.op(b"\x80\x02}(");
        p.string("model");
        p.state_dict_open();
        p.string("enc.w");
        p.tensor("FloatStorage", "0", 10, 4, &[2, 3], &[3, 1]);
        p.string("enc.b");
        p.tensor("FloatStorage", "0", 10, 0, &[2], &[1]);
        p.state_dict_close();
        p.string("ema");
        p.op(b"}(");
        p.string("inner");
        p.op(b"}(");
        p.string("b");
        p.tensor("BFloat16Storage", "1", 6, 2, &[2, 2], &[2, 1]);
        p.op(b"u");
        p.op(b"u");
        p.string("step");
        p.int(7);
        p.string("config");
        p.op(b"}(");
        p.string("name");
        p.string("x");
        p.string("layers");
        p.op(b"](K\x01K\x02e");
        p.op(b"u");
        p.string("lr");
        p.op(b"G\x3f\xe0\x00\x00\x00\x00\x00\x00");
        p.op(b"u");
        p.done()
    }

    /// Upstream: `torch_pth_test.zig:191  fn nestedArchive`.
    fn nested_archive(pickle: &[u8]) -> Vec<u8> {
        let (s0, s1) = storages();
        zip_bytes(&[
            Entry::stored(b"ckpt/data.pkl", pickle),
            Entry::stored(b"ckpt/byteorder", b"little"),
            Entry::stored(b"ckpt/data/0", &s0),
            Entry::stored(b"ckpt/data/1", &s1),
            Entry::stored(b"ckpt/version", b"3\n"),
        ])
    }

    fn find(haystack: &[u8], needle: &[u8]) -> Option<usize> {
        haystack.windows(needle.len()).position(|w| w == needle)
    }

    fn rfind(haystack: &[u8], needle: &[u8]) -> Option<usize> {
        haystack.windows(needle.len()).rposition(|w| w == needle)
    }

    /// Upstream: `torch_pth_test.zig:202  test "openNested names a nested root's
    /// tensors by their joined keys and skips plain values and metadata"`.
    #[test]
    fn open_nested_names_a_nested_root_s_tensors_by_their_joined_keys_and_skips_plain_values_and_metadata()
     {
        let mut p = Pickle::new();
        let pickle = nested_pickle(&mut p);
        let bytes = nested_archive(&pickle);
        let f = Fixture::init(&bytes);
        let arc = Archive::open_nested(&f.path).expect("openNested");
        assert_eq!(arc.tensors.len(), 3);
        assert_eq!(arc.prefix.as_slice(), b"ckpt/");
        let w = arc.tensor("model/enc.w").expect("model/enc.w");
        assert_eq!(w.dtype, DType::F32);
        assert_eq!(w.shape, vec![2, 3]);
        assert_eq!(w.offset, 4);
        assert_eq!(
            arc.tensor("ema/inner/b").expect("ema/inner/b").dtype,
            DType::Bf16
        );
        for name in [
            "step",
            "config/name",
            "config/layers",
            "lr",
            "model/_metadata",
            "model",
            "ema/inner",
        ] {
            assert!(!arc.tensors.contains_key(name.as_bytes()), "{name}");
        }
        arc.close();
    }

    /// Upstream: `torch_pth_test.zig:223  test "readRaw returns a view's own
    /// elements: offset slices of a shared storage, at each width"`.
    #[test]
    fn read_raw_returns_a_view_s_own_elements_offset_slices_of_a_shared_storage_at_each_width() {
        let mut p = Pickle::new();
        let pickle = nested_pickle(&mut p);
        let bytes = nested_archive(&pickle);
        let f = Fixture::init(&bytes);
        let mut arc = Archive::open_nested(&f.path).expect("openNested");
        let (s0, s1) = storages();
        let w = arc.read_raw("model/enc.w", DType::F32, &[2, 3]).expect("w");
        assert_eq!(w.as_slice(), &s0[16..40]);
        let b = arc.read_raw("model/enc.b", DType::F32, &[2]).expect("b");
        assert_eq!(b.as_slice(), &s0[..8]);
        let h = arc
            .read_raw("ema/inner/b", DType::Bf16, &[2, 2])
            .expect("h");
        assert_eq!(h.as_slice(), &s1[4..12]);
        assert_eq!(
            arc.read_raw("ema/inner/b", DType::F16, &[2, 2]),
            Err(Error::UnexpectedDType)
        );
        arc.close();
    }

    /// Upstream: `torch_pth_test.zig:246  test "readRaw refuses a view past its
    /// storage, a strided view and a storage of the wrong size"`.
    #[test]
    fn read_raw_refuses_a_view_past_its_storage_a_strided_view_and_a_storage_of_the_wrong_size() {
        let mut p = Pickle::new();
        p.op(b"\x80\x02}(");
        p.string("past");
        p.tensor("FloatStorage", "0", 10, 5, &[2, 3], &[3, 1]);
        p.string("strided");
        p.tensor("FloatStorage", "0", 10, 0, &[2, 3], &[1, 2]);
        p.string("short");
        p.tensor("FloatStorage", "0", 11, 0, &[2], &[1]);
        p.string("missing");
        p.tensor("FloatStorage", "9", 2, 0, &[2], &[1]);
        p.op(b"u");
        let pickle = p.done();
        let (s0, _) = storages();
        let bytes = zip_bytes(&[
            Entry::stored(b"ckpt/data.pkl", &pickle),
            Entry::stored(b"ckpt/data/0", &s0),
        ]);
        let f = Fixture::init(&bytes);
        let mut arc = Archive::open(&f.path).expect("open");
        assert_eq!(
            arc.read_raw("past", DType::F32, &[2, 3]),
            Err(Error::BadArchive)
        );
        assert_eq!(
            arc.read_raw("strided", DType::F32, &[2, 3]),
            Err(Error::NonContiguousTensor)
        );
        assert_eq!(
            arc.read_raw("short", DType::F32, &[2]),
            Err(Error::BadArchive)
        );
        assert_eq!(
            arc.read_raw("missing", DType::F32, &[2]),
            Err(Error::MissingStorage)
        );
        arc.close();
    }

    /// Upstream: `torch_pth_test.zig:273  test "open refuses a nested root in
    /// flat mode; openNested refuses a name reached twice and roots past eight
    /// levels"`.
    #[test]
    fn open_refuses_a_nested_root_in_flat_mode_and_open_nested_refuses_a_name_reached_twice_and_roots_past_eight_levels()
     {
        let mut p = Pickle::new();
        let pickle = nested_pickle(&mut p);
        let nested = nested_archive(&pickle);
        let f = Fixture::init(&nested);
        assert_eq!(Archive::open(&f.path).err(), Some(Error::BadPickle));

        let mut twice = Pickle::new();
        twice.op(b"\x80\x02}(");
        twice.string("a/b");
        twice.tensor("FloatStorage", "0", 10, 0, &[2], &[1]);
        twice.string("a");
        twice.op(b"}(");
        twice.string("b");
        twice.tensor("FloatStorage", "0", 10, 0, &[2], &[1]);
        twice.op(b"uu");
        let dup_pickle = twice.done();
        let dup = nested_archive(&dup_pickle);
        let g = Fixture::init(&dup);
        assert_eq!(Archive::open_nested(&g.path).err(), Some(Error::BadPickle));

        let mut deep = Pickle::new();
        deep.op(b"\x80\x02");
        for _ in 0..10 {
            deep.op(b"}(");
            deep.string("d");
        }
        deep.tensor("FloatStorage", "0", 10, 0, &[2], &[1]);
        for _ in 0..10 {
            deep.op(b"u");
        }
        let deep_pickle = deep.done();
        let deep_bytes = nested_archive(&deep_pickle);
        let h = Fixture::init(&deep_bytes);
        assert_eq!(Archive::open_nested(&h.path).err(), Some(Error::BadPickle));
    }

    /// Upstream: `torch_pth_test.zig:315  fn expectOpenError`.
    fn expect_open_error(expected: Error, bytes: &[u8]) {
        let f = Fixture::init(bytes);
        match Archive::open_nested(&f.path) {
            Ok(_) => panic!("expected {expected}"),
            Err(actual) => assert_eq!(actual, expected),
        }
    }

    /// Upstream: `torch_pth_test.zig:321  test "damaged archives are refused:
    /// CRC mismatches, truncation, missing or doubled pickles, big-endian, bad
    /// pickles"`.
    #[test]
    fn damaged_archives_are_refused_crc_mismatches_truncation_missing_or_doubled_pickles_big_endian_bad_pickles()
     {
        let mut p = Pickle::new();
        let pickle = nested_pickle(&mut p);
        let (s0, _) = storages();

        // a storage byte changed after its CRC was written: the open succeeds, the read refuses
        let good = nested_archive(&pickle);
        let mut flipped = good.clone();
        let at = find(&flipped, &s0[..]).expect("storage bytes");
        flipped[at + 20] ^= 0x01;
        let f = Fixture::init(&flipped);
        {
            let mut arc = Archive::open_nested(&f.path).expect("openNested");
            assert_eq!(
                arc.read_raw("model/enc.w", DType::F32, &[2, 3]),
                Err(Error::ChecksumMismatch)
            );
            arc.close();
        }
        drop(f);

        let bad_crc = zip_bytes(&[Entry {
            name: b"ckpt/data.pkl",
            data: &pickle,
            method: 0,
            crc: Some(0),
        }]);
        expect_open_error(Error::ChecksumMismatch, &bad_crc);

        expect_open_error(Error::BadArchive, &good[..good.len() - 22]); // no end record
        expect_open_error(Error::BadArchive, &good[..10]);

        let none = zip_bytes(&[Entry::stored(b"ckpt/data/0", &s0)]);
        expect_open_error(Error::BadArchive, &none);

        let two = zip_bytes(&[
            Entry::stored(b"a/data.pkl", &pickle),
            Entry::stored(b"b/data.pkl", &pickle),
        ]);
        expect_open_error(Error::BadArchive, &two);

        let big = zip_bytes(&[
            Entry::stored(b"ckpt/data.pkl", &pickle),
            Entry::stored(b"ckpt/byteorder", b"big"),
        ]);
        expect_open_error(Error::BigEndianArchive, &big);

        let cut = zip_bytes(&[Entry::stored(b"ckpt/data.pkl", &pickle[..pickle.len() - 1])]); // no STOP
        expect_open_error(Error::BadPickle, &cut);

        // a storage member whose local header is said to lie past the end of the file
        let mut far = good.clone();
        let name = rfind(&far, b"ckpt/data/0").expect("central directory name");
        far[name - 4..name].copy_from_slice(&(1u32 << 30).to_le_bytes());
        expect_open_error(Error::BadArchive, &far);
    }

    /// Upstream: `torch_pth.zig:499  test "the state-dict VM reads torch.save's
    /// tensor records and their views"`.
    #[test]
    fn the_state_dict_vm_reads_torch_save_s_tensor_records_and_their_views() {
        // A protocol-2 state-dict pickle as torch.save writes it, built by a Python pickler without torch.
        const FIXTURE: &[u8] = &[
            0x80, 0x02, 0x63, 0x63, 0x6f, 0x6c, 0x6c, 0x65, 0x63, 0x74, 0x69, 0x6f, 0x6e, 0x73,
            0x0a, 0x4f, 0x72, 0x64, 0x65, 0x72, 0x65, 0x64, 0x44, 0x69, 0x63, 0x74, 0x0a, 0x71,
            0x00, 0x29, 0x52, 0x71, 0x01, 0x28, 0x58, 0x08, 0x00, 0x00, 0x00, 0x61, 0x2e, 0x77,
            0x65, 0x69, 0x67, 0x68, 0x74, 0x71, 0x02, 0x63, 0x74, 0x6f, 0x72, 0x63, 0x68, 0x2e,
            0x5f, 0x75, 0x74, 0x69, 0x6c, 0x73, 0x0a, 0x5f, 0x72, 0x65, 0x62, 0x75, 0x69, 0x6c,
            0x64, 0x5f, 0x74, 0x65, 0x6e, 0x73, 0x6f, 0x72, 0x5f, 0x76, 0x32, 0x0a, 0x71, 0x03,
            0x28, 0x28, 0x58, 0x07, 0x00, 0x00, 0x00, 0x73, 0x74, 0x6f, 0x72, 0x61, 0x67, 0x65,
            0x71, 0x04, 0x63, 0x74, 0x6f, 0x72, 0x63, 0x68, 0x0a, 0x46, 0x6c, 0x6f, 0x61, 0x74,
            0x53, 0x74, 0x6f, 0x72, 0x61, 0x67, 0x65, 0x0a, 0x71, 0x05, 0x58, 0x01, 0x00, 0x00,
            0x00, 0x30, 0x71, 0x06, 0x58, 0x03, 0x00, 0x00, 0x00, 0x63, 0x70, 0x75, 0x71, 0x07,
            0x4b, 0x06, 0x74, 0x71, 0x08, 0x51, 0x4b, 0x00, 0x4b, 0x02, 0x4b, 0x03, 0x86, 0x71,
            0x09, 0x4b, 0x03, 0x4b, 0x01, 0x86, 0x71, 0x0a, 0x89, 0x68, 0x00, 0x29, 0x52, 0x71,
            0x0b, 0x74, 0x71, 0x0c, 0x52, 0x71, 0x0d, 0x58, 0x06, 0x00, 0x00, 0x00, 0x61, 0x2e,
            0x62, 0x69, 0x61, 0x73, 0x71, 0x0e, 0x68, 0x03, 0x28, 0x28, 0x68, 0x04, 0x68, 0x05,
            0x68, 0x06, 0x68, 0x07, 0x4b, 0x06, 0x74, 0x71, 0x0f, 0x51, 0x4b, 0x04, 0x4b, 0x02,
            0x85, 0x71, 0x10, 0x4b, 0x01, 0x85, 0x71, 0x11, 0x89, 0x68, 0x00, 0x29, 0x52, 0x71,
            0x12, 0x74, 0x71, 0x13, 0x52, 0x71, 0x14, 0x58, 0x01, 0x00, 0x00, 0x00, 0x62, 0x71,
            0x15, 0x68, 0x03, 0x28, 0x28, 0x68, 0x04, 0x63, 0x74, 0x6f, 0x72, 0x63, 0x68, 0x0a,
            0x42, 0x46, 0x6c, 0x6f, 0x61, 0x74, 0x31, 0x36, 0x53, 0x74, 0x6f, 0x72, 0x61, 0x67,
            0x65, 0x0a, 0x71, 0x16, 0x58, 0x01, 0x00, 0x00, 0x00, 0x31, 0x71, 0x17, 0x68, 0x07,
            0x4d, 0x2c, 0x01, 0x74, 0x71, 0x18, 0x51, 0x4b, 0x00, 0x4d, 0x2c, 0x01, 0x85, 0x71,
            0x19, 0x68, 0x11, 0x89, 0x68, 0x00, 0x29, 0x52, 0x71, 0x1a, 0x74, 0x71, 0x1b, 0x52,
            0x71, 0x1c, 0x75, 0x7d, 0x71, 0x1d, 0x58, 0x09, 0x00, 0x00, 0x00, 0x5f, 0x6d, 0x65,
            0x74, 0x61, 0x64, 0x61, 0x74, 0x61, 0x71, 0x1e, 0x68, 0x00, 0x29, 0x52, 0x71, 0x1f,
            0x28, 0x58, 0x00, 0x00, 0x00, 0x00, 0x71, 0x20, 0x7d, 0x71, 0x21, 0x58, 0x07, 0x00,
            0x00, 0x00, 0x76, 0x65, 0x72, 0x73, 0x69, 0x6f, 0x6e, 0x71, 0x22, 0x4b, 0x01, 0x73,
            0x58, 0x01, 0x00, 0x00, 0x00, 0x61, 0x71, 0x23, 0x7d, 0x71, 0x24, 0x68, 0x22, 0x4b,
            0x02, 0x73, 0x75, 0x73, 0x62, 0x2e,
        ];
        let tensors = unpickle(FIXTURE, false).expect("unpickle");
        assert_eq!(tensors.len(), 3);
        let w = tensors.get(b"a.weight".as_slice()).expect("a.weight");
        assert_eq!(w.dtype, DType::F32);
        assert_eq!(w.storage.as_slice(), b"0");
        assert_eq!(w.storage_numel, 6);
        assert_eq!(w.shape, vec![2, 3]);
        assert_eq!(w.stride, vec![3, 1]);
        let b = tensors.get(b"a.bias".as_slice()).expect("a.bias");
        assert_eq!(b.offset, 4);
        assert_eq!(b.shape, vec![2]);
        let c = tensors.get(b"b".as_slice()).expect("b");
        assert_eq!(c.dtype, DType::Bf16);
        assert_eq!(c.storage_numel, 300);
        assert_eq!(c.shape, vec![300]);
    }

    /// Upstream: `torch_pth.zig:546  test "the state-dict VM refuses globals
    /// outside the allow-list"`.
    #[test]
    fn the_state_dict_vm_refuses_globals_outside_the_allow_list() {
        // PROTO 2; GLOBAL os.system; STOP
        let evil = b"\x80\x02cos\nsystem\n.";
        assert_eq!(unpickle(evil, false).err(), Some(Error::ForbiddenGlobal));
    }

    /// A float32 storage of 2^62 + 1 elements (an 8-byte LONG1 count):
    /// `numel * 4` wraps to the 4 bytes its member holds.
    ///
    /// Upstream: `torch_pth.zig:558  fn readWrapped`.
    fn read_wrapped() {
        let f = Fixture::init(b"");
        let file = File::open(&f.path).expect("open");
        let mut members = HashMap::new();
        members.insert(
            b"codec/data/0".to_vec(),
            Member {
                local: 0,
                size: 4,
                crc: 0,
            },
        );
        let mut tensors = HashMap::new();
        tensors.insert(
            b"w".to_vec(),
            Tensor {
                dtype: DType::F32,
                storage: b"0".to_vec(),
                storage_numel: (1u64 << 62) + 1,
                offset: 0,
                shape: vec![1],
                stride: vec![1],
            },
        );
        let mut arc = Archive {
            file,
            members,
            tensors,
            prefix: b"codec/".to_vec(),
        };
        assert_eq!(arc.read_f32("w", &[1]), Err(Error::BadArchive));
    }

    /// Upstream: `torch_pth.zig:573  test "a storage whose byte count wraps past
    /// 2^64 is refused, not sized by the wrapped count"`.
    #[test]
    fn a_storage_whose_byte_count_wraps_past_2_64_is_refused_not_sized_by_the_wrapped_count() {
        // Upstream runs readWrapped in a child isolate so an unchecked multiply
        // cannot panic the suite; the port's checked_mul refuses directly.
        read_wrapped();
    }

    /// Upstream: `torch_pth.zig:577  fn readShapeWrapped`.
    fn read_shape_wrapped() {
        let f = Fixture::init(b"");
        let file = File::open(&f.path).expect("open");
        let mut members = HashMap::new();
        members.insert(
            b"codec/data/0".to_vec(),
            Member {
                local: 0,
                size: 0,
                crc: 0,
            },
        );
        let mut tensors = HashMap::new();
        let shape = vec![1u64 << 32, 1u64 << 32];
        let stride = vec![1u64 << 32, 1];
        tensors.insert(
            b"w".to_vec(),
            Tensor {
                dtype: DType::U8,
                storage: b"0".to_vec(),
                storage_numel: 0,
                offset: 0,
                shape: shape.clone(),
                stride: stride.clone(),
            },
        );
        tensors.insert(
            b"f".to_vec(),
            Tensor {
                dtype: DType::F32,
                storage: b"0".to_vec(),
                storage_numel: 0,
                offset: 0,
                shape: shape.clone(),
                stride,
            },
        );
        let mut arc = Archive {
            file,
            members,
            tensors,
            prefix: b"codec/".to_vec(),
        };
        assert_eq!(arc.read_raw("w", DType::U8, &shape), Err(Error::BadArchive));
        assert_eq!(arc.read_f32("f", &shape), Err(Error::BadArchive));
    }

    /// Upstream: `torch_pth.zig:593  test "a tensor shape whose element count
    /// wraps past 2^64 is refused, not evaluated with the wrapped count"`.
    #[test]
    fn a_tensor_shape_whose_element_count_wraps_past_2_64_is_refused_not_evaluated_with_the_wrapped_count()
     {
        read_shape_wrapped();
    }

    /// Upstream: `torch_reduce_budget_test.zig:48  test "pickle mutable-container
    /// cap includes OrderedDict REDUCE, even when a root key is replaced"`.
    #[test]
    fn pickle_mutable_container_cap_includes_ordered_dict_reduce_even_when_a_root_key_is_replaced()
    {
        let mut pickle = b"\x80\x02}X\x01\x00\x00\x00kccollections\nOrderedDict\nq\x00)Rs".to_vec();
        for _ in 0..69_999 {
            pickle.extend_from_slice(b"X\x01\x00\x00\x00kh\x00)Rs");
        }
        pickle.push(b'.');
        let bytes = zip_bytes(&[Entry::stored(b"archive/data.pkl", &pickle)]);
        let f = Fixture::init(&bytes);
        match Archive::open_nested(&f.path) {
            Ok(_) => panic!("ContainerBudgetNotEnforced"),
            Err(err) => assert_eq!(err, Error::PickleBudgetExceeded),
        }
    }
}
