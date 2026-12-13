//! The GGUF v3 subset a GLP file uses; implements the GLP format defined by
//! the `weightless` project (@msuiche).
//!
//! Port of `zig/src/core/glp_container.zig` (410 lines). The arena becomes
//! ownership: metadata strings borrow the file's bytes, arrays own their
//! items, and `Problem`'s fixed buffer is an owned string.

/// The alignment a container pads its tensor data to when its metadata names
/// none.
///
/// Upstream: `glp_container.zig:8  pub const default_alignment`.
pub const DEFAULT_ALIGNMENT: usize = 32;

/// The deepest an array inside an array may nest; a real file names none.
///
/// Upstream: `glp_container.zig:11  const max_array_depth`.
const MAX_ARRAY_DEPTH: u8 = 4;

/// The ggml type a tensor of floats carries.
///
/// Upstream: `glp_container.zig:14  pub const f32_type`.
pub const F32_TYPE: u32 = 0;

/// Why a container was refused.
///
/// Upstream: `glp_container.zig:5  pub const Error`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadGguf,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("bad GGUF container")
    }
}

impl std::error::Error for Error {}

/// The gguf value types the container may hold.
///
/// Upstream: `glp_container.zig:17  pub const Type`.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Type {
    U8 = 0,
    I8 = 1,
    U16 = 2,
    I16 = 3,
    U32 = 4,
    I32 = 5,
    F32 = 6,
    Bool = 7,
    String = 8,
    Array = 9,
    U64 = 10,
    I64 = 11,
    F64 = 12,
}

impl Type {
    /// The type a tag names, or None for an unknown one.
    fn from_u32(x: u32) -> Option<Type> {
        Some(match x {
            0 => Type::U8,
            1 => Type::I8,
            2 => Type::U16,
            3 => Type::I16,
            4 => Type::U32,
            5 => Type::I32,
            6 => Type::F32,
            7 => Type::Bool,
            8 => Type::String,
            9 => Type::Array,
            10 => Type::U64,
            11 => Type::I64,
            12 => Type::F64,
            _ => return None,
        })
    }
}

/// An array's element type and its items, so an empty array still names the
/// type it holds.
///
/// Upstream: `glp_container.zig:34  pub const Array`.
#[derive(Clone, Debug, PartialEq)]
pub struct Array<'b> {
    pub elem: Type,
    pub items: Vec<Value<'b>>,
}

/// A metadata value; strings borrow from the file's bytes.
///
/// Upstream: `glp_container.zig:40  pub const Value`.
#[derive(Clone, Debug, PartialEq)]
pub enum Value<'b> {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    String(&'b [u8]),
    Array(Array<'b>),
    U64(u64),
    I64(i64),
    F64(f64),
}

impl Value<'_> {
    /// The value's type tag.
    pub fn kind(&self) -> Type {
        match self {
            Value::U8(_) => Type::U8,
            Value::I8(_) => Type::I8,
            Value::U16(_) => Type::U16,
            Value::I16(_) => Type::I16,
            Value::U32(_) => Type::U32,
            Value::I32(_) => Type::I32,
            Value::F32(_) => Type::F32,
            Value::Bool(_) => Type::Bool,
            Value::String(_) => Type::String,
            Value::Array(_) => Type::Array,
            Value::U64(_) => Type::U64,
            Value::I64(_) => Type::I64,
            Value::F64(_) => Type::F64,
        }
    }
}

/// One metadata key and the value it holds.
///
/// Upstream: `glp_container.zig:57  pub const Entry`.
#[derive(Clone, Debug, PartialEq)]
pub struct Entry<'b> {
    pub key: &'b [u8],
    pub value: Value<'b>,
}

/// One tensor's header: its name, its shape, its ggml type and its offset in
/// the data section.
///
/// Upstream: `glp_container.zig:60  pub const Tensor`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Tensor<'b> {
    pub name: &'b [u8],
    pub dims: Vec<u64>,
    pub kind: u32,
    pub offset: u64,
}

/// A tensor the writer emits: its name, its shape, its ggml type and its raw
/// bytes.
///
/// Upstream: `glp_container.zig:68  pub const OutTensor`.
#[derive(Clone, Copy, Debug)]
pub struct OutTensor<'b> {
    pub name: &'b [u8],
    pub dims: &'b [u64],
    pub kind: u32,
    pub data: &'b [u8],
}

/// Why a container was refused, in one sentence.
///
/// Upstream: `glp_container.zig:76  pub const Problem`. The fixed 200-byte
/// buffer becomes an owned string.
#[derive(Clone, Debug, Default)]
pub struct Problem {
    message: String,
}

impl Problem {
    /// Records the sentence.
    pub fn set(&mut self, message: String) {
        self.message = message;
    }

    /// The recorded sentence.
    pub fn text(&self) -> &str {
        &self.message
    }
}

/// A parsed container: its metadata, its tensor headers and the file's bytes.
///
/// Upstream: `glp_container.zig:92  pub const File`.
#[derive(Clone, Debug, PartialEq)]
pub struct File<'b> {
    pub entries: Vec<Entry<'b>>,
    pub tensors: Vec<Tensor<'b>>,
    pub data_start: usize,
    pub alignment: usize,
    pub bytes: &'b [u8],
}

impl<'b> File<'b> {
    /// The value a key holds, or None when the key is absent.
    ///
    /// Upstream: `glp_container.zig:100  pub fn find`.
    pub fn find(&self, key: &[u8]) -> Option<&Value<'b>> {
        self.entries.iter().find(|e| e.key == key).map(|e| &e.value)
    }

    /// The string a key holds, or None when the key is absent or holds
    /// another type.
    ///
    /// Upstream: `glp_container.zig:106  pub fn str`.
    pub fn str(&self, key: &[u8]) -> Option<&'b [u8]> {
        match self.find(key)? {
            Value::String(s) => Some(s),
            _ => None,
        }
    }

    /// The integer a key holds, or None; a negative value reads as nothing
    /// rather than as its wrap.
    ///
    /// Upstream: `glp_container.zig:115  pub fn num`.
    pub fn num(&self, key: &[u8]) -> Option<u64> {
        match self.find(key)? {
            Value::U8(x) => Some(u64::from(*x)),
            Value::U16(x) => Some(u64::from(*x)),
            Value::U32(x) => Some(u64::from(*x)),
            Value::U64(x) => Some(*x),
            Value::I8(x) => u64::try_from(*x).ok(),
            Value::I16(x) => u64::try_from(*x).ok(),
            Value::I32(x) => u64::try_from(*x).ok(),
            Value::I64(x) => u64::try_from(*x).ok(),
            _ => None,
        }
    }

    /// The tensor header a name names, or None.
    ///
    /// Upstream: `glp_container.zig:131  pub fn tensor`.
    pub fn tensor(&self, name: &[u8]) -> Option<&Tensor<'b>> {
        self.tensors.iter().find(|t| t.name == name)
    }

    /// The tensor's bytes, by its offset in the data section; None when its
    /// type's size or its place is unknown.
    ///
    /// Upstream: `glp_container.zig:137  pub fn bytesOf`.
    pub fn bytes_of(&self, t: &Tensor<'_>) -> Option<&'b [u8]> {
        let count = elem_count(&t.dims)?;
        let width = elem_size(t.kind)?;
        let size = count.checked_mul(width)?;
        let offset = usize::try_from(t.offset).ok()?;
        let start = self.data_start.checked_add(offset)?;
        // Subtract rather than add: a start past the end must be refused,
        // not wrap into the file.
        if start < self.data_start || start > self.bytes.len() || size > self.bytes.len() - start {
            return None;
        }
        Some(&self.bytes[start..start + size])
    }
}

/// The bytes one element of a ggml type takes; the quantized types are not
/// sized here.
///
/// Upstream: `glp_container.zig:150  fn elemSize`.
fn elem_size(kind: u32) -> Option<usize> {
    match kind {
        0 => Some(4),  // F32
        1 => Some(2),  // F16
        24 => Some(1), // I8
        25 => Some(2), // I16
        26 => Some(4), // I32
        27 => Some(8), // I64
        28 => Some(8), // F64
        30 => Some(2), // BF16
        _ => None,
    }
}

/// The elements a shape holds, or None when the shape overflows.
///
/// Upstream: `glp_container.zig:165  fn elemCount`.
fn elem_count(dims: &[u64]) -> Option<usize> {
    let mut n: u64 = 1;
    for &d in dims {
        if d == 0 || n > (1 << 40) / d {
            return None;
        }
        n *= d;
    }
    usize::try_from(n).ok()
}

/// A cursor over the container's bytes that refuses to read past its end.
///
/// Upstream: `glp_container.zig:175  const Cursor`.
struct Cursor<'b> {
    b: &'b [u8],
    o: usize,
}

impl<'b> Cursor<'b> {
    fn new(b: &'b [u8]) -> Cursor<'b> {
        Cursor { b, o: 0 }
    }

    fn need(&self, n: usize) -> Result<(), Error> {
        if n > self.b.len() || self.o + n > self.b.len() {
            return Err(Error::BadGguf);
        }
        Ok(())
    }

    fn u8v(&mut self) -> Result<u8, Error> {
        self.need(1)?;
        let x = self.b[self.o];
        self.o += 1;
        Ok(x)
    }

    fn u16v(&mut self) -> Result<u16, Error> {
        self.need(2)?;
        let x = u16::from_le_bytes(self.b[self.o..self.o + 2].try_into().expect("two bytes"));
        self.o += 2;
        Ok(x)
    }

    fn u32v(&mut self) -> Result<u32, Error> {
        self.need(4)?;
        let x = u32::from_le_bytes(self.b[self.o..self.o + 4].try_into().expect("four bytes"));
        self.o += 4;
        Ok(x)
    }

    fn u64v(&mut self) -> Result<u64, Error> {
        self.need(8)?;
        let x = u64::from_le_bytes(self.b[self.o..self.o + 8].try_into().expect("eight bytes"));
        self.o += 8;
        Ok(x)
    }

    fn f32v(&mut self) -> Result<f32, Error> {
        self.need(4)?;
        let x = f32::from_le_bytes(self.b[self.o..self.o + 4].try_into().expect("four bytes"));
        self.o += 4;
        Ok(x)
    }

    fn string(&mut self) -> Result<&'b [u8], Error> {
        let n = self.u64v()?;
        if n > self.b.len() as u64 {
            return Err(Error::BadGguf);
        }
        let n = n as usize;
        self.need(n)?;
        let s = &self.b[self.o..self.o + n];
        self.o += n;
        Ok(s)
    }
}

/// Records the refusal sentence and returns the error.
///
/// Upstream: `glp_container.zig:222  fn refuse`.
fn refuse(problem: &mut Problem, message: String) -> Error {
    problem.set(message);
    Error::BadGguf
}

/// Parses the header, the metadata and the tensor headers.
///
/// Upstream: `glp_container.zig:228  pub fn parse`.
pub fn parse<'b>(bytes: &'b [u8], problem: &mut Problem) -> Result<File<'b>, Error> {
    if bytes.len() < 8 {
        return Err(refuse(
            problem,
            "the file is too short to be a container".to_string(),
        ));
    }
    let mut c = Cursor::new(bytes);
    if !bytes.starts_with(b"GGUF") {
        return Err(refuse(problem, "not a GGUF container".to_string()));
    }
    c.o = 4;
    let version = c.u32v()?;
    if version != 3 {
        return Err(refuse(
            problem,
            format!("GGUF version {version}; this container reader implements version 3"),
        ));
    }
    let tensor_count = c.u64v()?;
    let kv_count = c.u64v()?;
    if tensor_count > 1 << 20 || kv_count > 1 << 16 {
        return Err(refuse(
            problem,
            "the container's counts are out of range".to_string(),
        ));
    }

    let mut entries = Vec::new();
    for _ in 0..kv_count {
        let key = c.string()?;
        let kind = match Type::from_u32(c.u32v()?) {
            Some(kind) => kind,
            None => {
                return Err(refuse(
                    problem,
                    "the container holds an unknown metadata type".to_string(),
                ));
            }
        };
        let value = read_value(&mut c, kind, 0, problem)?;
        entries.push(Entry { key, value });
    }

    let mut tensors = Vec::new();
    for _ in 0..tensor_count {
        let name = c.string()?;
        let n_dims = c.u32v()?;
        if n_dims > 8 {
            return Err(refuse(problem, format!("a tensor has {n_dims} dimensions")));
        }
        let mut dims = Vec::with_capacity(n_dims as usize);
        for _ in 0..n_dims {
            dims.push(c.u64v()?);
        }
        let kind = c.u32v()?;
        let offset = c.u64v()?;
        tensors.push(Tensor {
            name,
            dims,
            kind,
            offset,
        });
    }

    let alignment = alignment_of(&entries).unwrap_or(DEFAULT_ALIGNMENT);
    if alignment == 0 || !alignment.is_power_of_two() {
        return Err(refuse(
            problem,
            format!("the container's alignment is {alignment}"),
        ));
    }
    let Some(data_start) = align_up(c.o, alignment) else {
        return Err(refuse(
            problem,
            format!("the container's alignment is {alignment}"),
        ));
    };

    Ok(File {
        entries,
        tensors,
        data_start,
        alignment,
        bytes,
    })
}

/// Reads one metadata value of `kind`.
///
/// Upstream: `glp_container.zig:274  fn readValue`.
fn read_value<'b>(
    c: &mut Cursor<'b>,
    kind: Type,
    depth: u8,
    problem: &mut Problem,
) -> Result<Value<'b>, Error> {
    Ok(match kind {
        Type::U8 => Value::U8(c.u8v()?),
        Type::I8 => Value::I8(c.u8v()? as i8),
        Type::U16 => Value::U16(c.u16v()?),
        Type::I16 => Value::I16(c.u16v()? as i16),
        Type::U32 => Value::U32(c.u32v()?),
        Type::I32 => Value::I32(c.u32v()? as i32),
        Type::F32 => Value::F32(c.f32v()?),
        Type::Bool => Value::Bool(c.u8v()? != 0),
        Type::String => Value::String(c.string()?),
        Type::U64 => Value::U64(c.u64v()?),
        Type::I64 => Value::I64(c.u64v()? as i64),
        Type::F64 => Value::F64(f64::from_bits(c.u64v()?)),
        Type::Array => {
            if depth >= MAX_ARRAY_DEPTH {
                return Err(refuse(
                    problem,
                    format!("the container's metadata nests arrays deeper than {MAX_ARRAY_DEPTH}"),
                ));
            }
            let elem = match Type::from_u32(c.u32v()?) {
                Some(elem) => elem,
                None => {
                    return Err(refuse(
                        problem,
                        "an array holds an unknown metadata type".to_string(),
                    ));
                }
            };
            let n = c.u64v()?;
            if n > 1 << 20 {
                return Err(refuse(problem, format!("an array holds {n} items")));
            }
            let mut items = Vec::with_capacity(n as usize);
            for _ in 0..n {
                items.push(read_value(c, elem, depth + 1, problem)?);
            }
            Value::Array(Array { elem, items })
        }
    })
}

/// Writes a container the way llama.cpp's convention lays it out.
///
/// Upstream: `glp_container.zig:301  pub fn write`.
pub fn write(entries: &[Entry<'_>], tensors: &[OutTensor<'_>]) -> Result<Vec<u8>, Error> {
    let alignment = alignment_of(entries).unwrap_or(DEFAULT_ALIGNMENT);
    if alignment == 0 || !alignment.is_power_of_two() {
        return Err(Error::BadGguf);
    }

    // The tensor offsets are relative to the data section, so their place
    // follows from the bytes alone.
    let mut offsets = Vec::with_capacity(tensors.len());
    let mut data_len: usize = 0;
    for t in tensors {
        data_len = align_up(data_len, alignment).ok_or(Error::BadGguf)?;
        offsets.push(data_len as u64);
        data_len = data_len.checked_add(t.data.len()).ok_or(Error::BadGguf)?;
    }

    let mut out = Vec::new();
    out.extend_from_slice(b"GGUF");
    put_u32(&mut out, 3);
    put_u64(&mut out, tensors.len() as u64);
    put_u64(&mut out, entries.len() as u64);
    for e in entries {
        write_entry(&mut out, e)?;
    }
    for (t, off) in tensors.iter().zip(&offsets) {
        put_string(&mut out, t.name);
        put_u32(&mut out, t.dims.len() as u32);
        for &d in t.dims {
            put_u64(&mut out, d);
        }
        put_u32(&mut out, t.kind);
        put_u64(&mut out, *off);
    }
    while out.len() % alignment != 0 {
        out.push(0);
    }
    for t in tensors {
        while out.len() % alignment != 0 {
            out.push(0);
        }
        out.extend_from_slice(t.data);
    }
    Ok(out)
}

/// The alignment a container's metadata names, or None when it names none
/// this module understands.
///
/// Upstream: `glp_container.zig:338  fn alignmentOf`.
fn alignment_of(entries: &[Entry<'_>]) -> Option<usize> {
    for e in entries {
        if e.key != b"general.alignment" {
            continue;
        }
        return match &e.value {
            Value::U32(x) => Some(*x as usize),
            Value::U64(x) => usize::try_from(*x).ok(),
            _ => Some(DEFAULT_ALIGNMENT),
        };
    }
    None
}

/// Upstream: `glp_container.zig:350  fn writeEntry`.
fn write_entry(out: &mut Vec<u8>, e: &Entry<'_>) -> Result<(), Error> {
    put_string(out, e.key);
    put_u32(out, e.value.kind() as u32);
    write_value(out, &e.value)
}

/// Writes a value without its type tag; an array's items carry the array's
/// element type instead.
///
/// Upstream: `glp_container.zig:357  fn writeValue`.
fn write_value(out: &mut Vec<u8>, v: &Value<'_>) -> Result<(), Error> {
    match v {
        Value::U8(x) => out.push(*x),
        Value::I8(x) => out.push(*x as u8),
        Value::U16(x) => put_u16(out, *x),
        Value::I16(x) => put_u16(out, *x as u16),
        Value::U32(x) => put_u32(out, *x),
        Value::I32(x) => put_u32(out, *x as u32),
        Value::F32(x) => put_u32(out, x.to_bits()),
        Value::Bool(x) => out.push(u8::from(*x)),
        Value::String(s) => put_string(out, s),
        Value::Array(arr) => {
            for it in &arr.items {
                if it.kind() != arr.elem {
                    return Err(Error::BadGguf);
                }
            }
            put_u32(out, arr.elem as u32);
            put_u64(out, arr.items.len() as u64);
            for it in &arr.items {
                write_value(out, it)?;
            }
        }
        Value::U64(x) => put_u64(out, *x),
        Value::I64(x) => put_u64(out, *x as u64),
        Value::F64(x) => put_u64(out, x.to_bits()),
    }
    Ok(())
}

/// The first place at or after `x` that `a` divides; None when that place
/// does not fit.
///
/// Upstream: `glp_container.zig:383  fn alignUp`.
fn align_up(x: usize, a: usize) -> Option<usize> {
    let last = x.checked_add(a - 1)?;
    Some(last / a * a)
}

fn put_u16(out: &mut Vec<u8>, x: u16) {
    out.extend_from_slice(&x.to_le_bytes());
}

fn put_u32(out: &mut Vec<u8>, x: u32) {
    out.extend_from_slice(&x.to_le_bytes());
}

fn put_u64(out: &mut Vec<u8>, x: u64) {
    out.extend_from_slice(&x.to_le_bytes());
}

fn put_string(out: &mut Vec<u8>, s: &[u8]) {
    put_u64(out, s.len() as u64);
    out.extend_from_slice(s);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream has no walk; this one pins the writer and reader together:
    /// every value type, the alignment, the tensor headers and their bytes.
    #[test]
    fn write_then_parse_round_trips() {
        let entries = vec![
            Entry {
                key: b"general.alignment",
                value: Value::U32(64),
            },
            Entry {
                key: b"s",
                value: Value::String(b"hi"),
            },
            Entry {
                key: b"u8",
                value: Value::U8(7),
            },
            Entry {
                key: b"i8",
                value: Value::I8(-3),
            },
            Entry {
                key: b"u16",
                value: Value::U16(700),
            },
            Entry {
                key: b"i16",
                value: Value::I16(-2),
            },
            Entry {
                key: b"i32",
                value: Value::I32(-1),
            },
            Entry {
                key: b"f32",
                value: Value::F32(1.5),
            },
            Entry {
                key: b"bool",
                value: Value::Bool(true),
            },
            Entry {
                key: b"u64",
                value: Value::U64(u64::MAX),
            },
            Entry {
                key: b"i64",
                value: Value::I64(-4),
            },
            Entry {
                key: b"f64",
                value: Value::F64(2.5),
            },
            Entry {
                key: b"empty",
                value: Value::Array(Array {
                    elem: Type::String,
                    items: Vec::new(),
                }),
            },
            Entry {
                key: b"array",
                value: Value::Array(Array {
                    elem: Type::U32,
                    items: vec![Value::U32(1), Value::U32(2)],
                }),
            },
        ];
        let words: Vec<u8> = (0..128).map(|i| i as u8).collect();
        let halves: Vec<u8> = (0..32).map(|i| (255 - i) as u8).collect();
        let tensors = vec![
            OutTensor {
                name: b"w",
                dims: &[4, 8],
                kind: 0,
                data: &words,
            },
            OutTensor {
                name: b"b",
                dims: &[16],
                kind: 1,
                data: &halves,
            },
        ];
        let bytes = write(&entries, &tensors).expect("a container");
        let mut problem = Problem::default();
        let file = parse(&bytes, &mut problem).expect("a parse");
        assert_eq!(problem.text(), "");
        assert_eq!(file.alignment, 64);
        assert_eq!(file.data_start % 64, 0);
        assert_eq!(file.entries.len(), entries.len());
        for (got, want) in file.entries.iter().zip(&entries) {
            assert_eq!(got.key, want.key);
            assert_eq!(got.value, want.value);
        }
        assert_eq!(file.tensors.len(), 2);
        assert_eq!(file.tensors[0].dims, [4, 8]);
        assert_eq!(file.tensors[0].offset, 0);
        assert_eq!(file.tensors[1].offset, 128);
        assert_eq!(file.bytes_of(&file.tensors[0]), Some(&words[..]));
        assert_eq!(file.bytes_of(&file.tensors[1]), Some(&halves[..]));
        assert_eq!(file.str(b"s"), Some(&b"hi"[..]));
        assert_eq!(file.num(b"u64"), Some(u64::MAX));
        assert_eq!(file.tensor(b"w").map(|t| t.kind), Some(0));
    }

    /// The default alignment when the metadata names none, and the first
    /// matching metadata key winning.
    #[test]
    fn the_default_alignment_is_32() {
        let bytes = write(&[], &[]).expect("a container");
        let file = parse(&bytes, &mut Problem::default()).expect("a parse");
        assert_eq!(file.alignment, DEFAULT_ALIGNMENT);
        assert_eq!(file.data_start, 32);
    }

    /// A helper for hand-built containers: the header of a GGUF v3 file.
    fn gguf(version: u32, tensor_count: u64, kv_count: u64) -> Vec<u8> {
        let mut b = b"GGUF".to_vec();
        b.extend(version.to_le_bytes());
        b.extend(tensor_count.to_le_bytes());
        b.extend(kv_count.to_le_bytes());
        b
    }

    fn put_str(b: &mut Vec<u8>, s: &[u8]) {
        b.extend((s.len() as u64).to_le_bytes());
        b.extend(s);
    }

    fn parse_text(bytes: &[u8]) -> Result<File<'_>, String> {
        let mut problem = Problem::default();
        match parse(bytes, &mut problem) {
            Ok(file) => Ok(file),
            Err(_) => Err(problem.text().to_string()),
        }
    }

    /// Upstream has no walk; this one pins every refusal's sentence.
    #[test]
    fn malformed_containers_name_the_problem() {
        assert_eq!(
            parse_text(b"GGUF").unwrap_err(),
            "the file is too short to be a container"
        );
        assert_eq!(
            parse_text(b"NOPE\0\0\0\0").unwrap_err(),
            "not a GGUF container"
        );
        assert_eq!(
            parse_text(&gguf(2, 0, 0)).unwrap_err(),
            "GGUF version 2; this container reader implements version 3"
        );
        assert_eq!(
            parse_text(&gguf(3, 1 << 21, 0)).unwrap_err(),
            "the container's counts are out of range"
        );

        let mut b = gguf(3, 0, 1);
        put_str(&mut b, b"k");
        b.extend(99u32.to_le_bytes());
        assert_eq!(
            parse_text(&b).unwrap_err(),
            "the container holds an unknown metadata type"
        );

        let mut b = gguf(3, 0, 1);
        put_str(&mut b, b"k");
        b.extend(9u32.to_le_bytes());
        b.extend(8u32.to_le_bytes());
        b.extend((1u64 << 21).to_le_bytes());
        assert_eq!(
            parse_text(&b).unwrap_err(),
            format!("an array holds {} items", 1u64 << 21)
        );

        let mut b = gguf(3, 1, 0);
        put_str(&mut b, b"t");
        b.extend(9u32.to_le_bytes());
        assert_eq!(parse_text(&b).unwrap_err(), "a tensor has 9 dimensions");

        for alignment in [0u32, 3] {
            let entries = [Entry {
                key: b"general.alignment",
                value: Value::U32(alignment),
            }];
            let mut b = gguf(3, 0, 1);
            put_str(&mut b, b"general.alignment");
            b.extend(4u32.to_le_bytes());
            b.extend(alignment.to_le_bytes());
            assert_eq!(write(&entries, &[]), Err(Error::BadGguf));
            assert_eq!(
                parse_text(&b).unwrap_err(),
                format!("the container's alignment is {alignment}")
            );
        }

        // Five nested arrays: the fifth is read at depth 4.
        let mut value = Value::Array(Array {
            elem: Type::String,
            items: Vec::new(),
        });
        for _ in 0..4 {
            value = Value::Array(Array {
                elem: Type::Array,
                items: vec![value],
            });
        }
        let bytes = write(
            &[Entry {
                key: b"deep",
                value,
            }],
            &[],
        )
        .expect("a container");
        assert_eq!(
            parse_text(&bytes).unwrap_err(),
            "the container's metadata nests arrays deeper than 4"
        );
    }

    /// A truncated file is refused by the cursor, not read past its end.
    #[test]
    fn a_truncated_container_is_refused() {
        let entries = [Entry {
            key: b"s",
            value: Value::String(b"hello"),
        }];
        let bytes = write(&entries, &[]).expect("a container");
        // A cut inside the header or metadata is refused; a cut of only the
        // trailing pad still parses, as upstream checks tensor bytes lazily.
        for cut in [8, 12, 20, 30, bytes.len() - 15] {
            assert!(parse_text(&bytes[..cut]).is_err(), "cut at {cut}");
        }
        assert!(parse_text(&bytes[..bytes.len() - 1]).is_ok());
    }

    /// The lookup helpers answer only for the type each wants.
    #[test]
    fn file_lookups_are_typed() {
        let entries = vec![
            Entry {
                key: b"s",
                value: Value::String(b"hi"),
            },
            Entry {
                key: b"i",
                value: Value::I32(-5),
            },
            Entry {
                key: b"u",
                value: Value::U64(7),
            },
            Entry {
                key: b"f",
                value: Value::F32(1.5),
            },
        ];
        let data = [1u8; 16];
        let tensors = [
            OutTensor {
                name: b"t",
                dims: &[2, 2],
                kind: 0,
                data: &data,
            },
            OutTensor {
                name: b"odd",
                dims: &[2],
                kind: 999,
                data: &data[..8],
            },
        ];
        let bytes = write(&entries, &tensors).expect("a container");
        let file = parse(&bytes, &mut Problem::default()).expect("a parse");
        assert_eq!(file.str(b"s"), Some(&b"hi"[..]));
        assert_eq!(file.str(b"i"), None);
        assert_eq!(file.str(b"none"), None);
        assert_eq!(file.num(b"u"), Some(7));
        assert_eq!(file.num(b"i"), None);
        assert_eq!(file.num(b"f"), None);
        assert!(file.find(b"missing").is_none());
        assert!(file.find(b"f").is_some());
        assert!(file.tensor(b"t").is_some());
        assert!(file.tensor(b"x").is_none());
        assert!(file.bytes_of(file.tensor(b"t").unwrap()).is_some());
        assert_eq!(file.bytes_of(file.tensor(b"odd").unwrap()), None);

        let flat = Tensor {
            name: b"flat",
            dims: vec![0],
            kind: 0,
            offset: 0,
        };
        assert_eq!(file.bytes_of(&flat), None);
        let past = Tensor {
            name: b"past",
            dims: vec![1],
            kind: 0,
            offset: u64::MAX,
        };
        assert_eq!(file.bytes_of(&past), None);
        let huge = Tensor {
            name: b"huge",
            dims: vec![1 << 20, 1 << 20, 1 << 20],
            kind: 0,
            offset: 0,
        };
        assert_eq!(file.bytes_of(&huge), None);
    }

    /// The writer refuses an array whose items do not carry its element type.
    #[test]
    fn the_writer_refuses_a_mistyped_array() {
        let entries = [Entry {
            key: b"bad",
            value: Value::Array(Array {
                elem: Type::String,
                items: vec![Value::U32(1)],
            }),
        }];
        assert_eq!(write(&entries, &[]), Err(Error::BadGguf));
    }
}
