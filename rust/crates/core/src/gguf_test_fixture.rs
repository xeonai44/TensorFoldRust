//! A fixed-capacity test writer keeps hostile serialized lengths independent
//! of fixture allocation.
//!
//! Port of `zig/src/core/gguf_test_fixture.zig` (73 lines). The generic
//! little-endian `int`/`set` of upstream become one [`Int`] trait over the
//! primitive integers, and `kv`'s inline switch is an explicit match over the
//! same value variants.

use crate::gguf::{MetadataKind, TensorKind, Value};

/// The capacity every fixture starts with, as upstream's `[16384]u8`.
const CAPACITY: usize = 16384;

/// A primitive integer the fixture writes little-endian.
pub trait Int: Copy {
    const BYTES: usize;
    fn write_le(self, out: &mut [u8]);
}

macro_rules! ints {
    ($($t:ty),* $(,)?) => {$(
        impl Int for $t {
            const BYTES: usize = std::mem::size_of::<$t>();
            fn write_le(self, out: &mut [u8]) {
                out[..Self::BYTES].copy_from_slice(&self.to_le_bytes());
            }
        }
    )*};
}

ints!(u8, i8, u16, i16, u32, i32, u64, i64);

/// The metadata type tag a value serializes under.
fn backing(v: Value<'_>) -> MetadataKind {
    match v {
        Value::Uint8(_) => MetadataKind::Uint8,
        Value::Int8(_) => MetadataKind::Int8,
        Value::Uint16(_) => MetadataKind::Uint16,
        Value::Int16(_) => MetadataKind::Int16,
        Value::Uint32(_) => MetadataKind::Uint32,
        Value::Int32(_) => MetadataKind::Int32,
        Value::Float32(_) => MetadataKind::Float32,
        Value::Boolean(_) => MetadataKind::Boolean,
        Value::String(_) => MetadataKind::String,
        Value::Array(_) => MetadataKind::Array,
        Value::Uint64(_) => MetadataKind::Uint64,
        Value::Int64(_) => MetadataKind::Int64,
        Value::Float64(_) => MetadataKind::Float64,
    }
}

/// A serialized container under construction.
///
/// Upstream: `gguf_test_fixture.zig:4  pub const Fixture`.
#[derive(Clone)]
pub struct Fixture {
    pub bytes: [u8; CAPACITY],
    pub len: usize,
}

impl Fixture {
    /// A header claiming `nt` tensors and `nk` metadata entries.
    ///
    /// Upstream: `gguf_test_fixture.zig:7  pub fn init`.
    pub fn init(nt: u64, nk: u64) -> Fixture {
        let mut f = Fixture {
            bytes: [0; CAPACITY],
            len: 0,
        };
        f.put(b"GGUF");
        f.int(3u32);
        f.int(nt);
        f.int(nk);
        f
    }

    /// The serialized bytes so far.
    ///
    /// Upstream: `gguf_test_fixture.zig:15  pub fn slice`.
    pub fn slice(&self) -> &[u8] {
        &self.bytes[..self.len]
    }

    /// Append raw bytes.
    ///
    /// Upstream: `gguf_test_fixture.zig:18  pub fn put`.
    pub fn put(&mut self, x: &[u8]) {
        self.bytes[self.len..][..x.len()].copy_from_slice(x);
        self.len += x.len();
    }

    /// Append one little-endian integer.
    ///
    /// Upstream: `gguf_test_fixture.zig:22  pub fn int`.
    pub fn int<T: Int>(&mut self, x: T) {
        let at = self.len;
        self.set(at, x);
        self.len += T::BYTES;
    }

    /// Overwrite one little-endian integer at `at`.
    ///
    /// Upstream: `gguf_test_fixture.zig:26  pub fn set`.
    pub fn set<T: Int>(&mut self, at: usize, x: T) {
        x.write_le(&mut self.bytes[at..]);
    }

    /// Append a length-prefixed string.
    ///
    /// Upstream: `gguf_test_fixture.zig:29  pub fn string`.
    pub fn string(&mut self, x: &[u8]) {
        self.int(x.len() as u64);
        self.put(x);
    }

    /// Append one metadata key/value pair.
    ///
    /// Upstream: `gguf_test_fixture.zig:33  pub fn kv`.
    pub fn kv(&mut self, key: &[u8], v: Value<'_>) {
        self.string(key);
        self.int(backing(v) as u32);
        match v {
            Value::String(x) => self.string(x),
            Value::Float32(x) => self.int(x.to_bits()),
            Value::Float64(x) => self.int(x.to_bits()),
            Value::Boolean(x) => self.int(u8::from(x)),
            Value::Array(_) => unreachable!(),
            Value::Uint8(x) => self.int(x),
            Value::Int8(x) => self.int(x),
            Value::Uint16(x) => self.int(x),
            Value::Int16(x) => self.int(x),
            Value::Uint32(x) => self.int(x),
            Value::Int32(x) => self.int(x),
            Value::Uint64(x) => self.int(x),
            Value::Int64(x) => self.int(x),
        }
    }

    /// Start an array entry: key, array tag, element kind and count.
    ///
    /// Upstream: `gguf_test_fixture.zig:45  pub fn array`.
    pub fn array(&mut self, key: &[u8], kind: MetadataKind, n: u64) {
        self.string(key);
        self.int(MetadataKind::Array as u32);
        self.int(kind as u32);
        self.int(n);
    }

    /// Append one tensor record: name, rank, dimensions, kind and offset.
    ///
    /// Upstream: `gguf_test_fixture.zig:51  pub fn tensor`.
    pub fn tensor(&mut self, name: &[u8], shape: &[u64], kind: TensorKind, offset: u64) {
        self.string(name);
        self.int(shape.len() as u32);
        for d in shape {
            self.int(*d);
        }
        self.int(kind as u32);
        self.int(offset);
    }

    /// Pad to `alignment` and append `data` bytes of deterministic tensor data.
    ///
    /// Upstream: `gguf_test_fixture.zig:58  pub fn finish`.
    pub fn finish(&mut self, alignment: usize, data: usize) {
        self.len = self.len.div_ceil(alignment) * alignment;
        for (i, v) in self.bytes[self.len..self.len + data].iter_mut().enumerate() {
            *v = i.wrapping_mul(37).wrapping_add(13) as u8;
        }
        self.len += data;
    }

    /// A container with metadata, tokenizer arrays and one tensor.
    ///
    /// Upstream: `gguf_test_fixture.zig:63  pub fn rich`.
    pub fn rich() -> Fixture {
        let mut f = Fixture::init(1, 2);
        f.kv(b"general.architecture", Value::String(b"test"));
        f.array(b"tokenizer.ggml.tokens", MetadataKind::String, 2);
        f.string(b"zero");
        f.string(b"one");
        f.tensor(b"w", &[32], TensorKind::Q8_0, 0);
        f.finish(32, 34);
        f
    }
}
