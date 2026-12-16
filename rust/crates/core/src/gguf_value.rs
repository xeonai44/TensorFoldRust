//! GGUF v3 metadata values borrow their serialized bytes; walking an array
//! never allocates.
//!
//! Port of `zig/src/core/gguf_value.zig` (156 lines).

/// The reader's bounds.
///
/// Upstream: `gguf_value.zig:4  pub const Limits`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Limits {
    pub metadata_bytes: usize,
    pub metadata_entries: usize,
    pub tensors: usize,
    pub array_elements: usize,
    pub depth: u8,
}

impl Default for Limits {
    fn default() -> Self {
        Limits {
            metadata_bytes: 64 << 20,
            metadata_entries: 1_000_000,
            tensors: 1_000_000,
            array_elements: 16 << 20,
            depth: 16,
        }
    }
}

/// A GGUF metadata type.
///
/// Upstream: `gguf_value.zig:11  pub const Kind`.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Uint8 = 0,
    Int8 = 1,
    Uint16 = 2,
    Int16 = 3,
    Uint32 = 4,
    Int32 = 5,
    Float32 = 6,
    Boolean = 7,
    String = 8,
    Array = 9,
    Uint64 = 10,
    Int64 = 11,
    Float64 = 12,
}

impl Kind {
    /// The smallest serialized size of one value.
    ///
    /// Upstream: `gguf_value.zig:29  pub fn minimum`.
    pub fn minimum(self) -> usize {
        match self {
            Kind::Uint8 | Kind::Int8 | Kind::Boolean => 1,
            Kind::Uint16 | Kind::Int16 => 2,
            Kind::Uint32 | Kind::Int32 | Kind::Float32 => 4,
            Kind::Uint64 | Kind::Int64 | Kind::Float64 | Kind::String => 8,
            Kind::Array => 12,
        }
    }

    fn from_u32(n: u32) -> Option<Kind> {
        Some(match n {
            0 => Kind::Uint8,
            1 => Kind::Int8,
            2 => Kind::Uint16,
            3 => Kind::Int16,
            4 => Kind::Uint32,
            5 => Kind::Int32,
            6 => Kind::Float32,
            7 => Kind::Boolean,
            8 => Kind::String,
            9 => Kind::Array,
            10 => Kind::Uint64,
            11 => Kind::Int64,
            12 => Kind::Float64,
            _ => return None,
        })
    }
}

/// A borrowed metadata value.
///
/// Upstream: `gguf_value.zig:39  pub const Value`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Value<'a> {
    Uint8(u8),
    Int8(i8),
    Uint16(u16),
    Int16(i16),
    Uint32(u32),
    Int32(i32),
    Float32(f32),
    Boolean(bool),
    String(&'a [u8]),
    Array(Array<'a>),
    Uint64(u64),
    Int64(i64),
    Float64(f64),
}

impl Value<'_> {
    /// The value as an unsigned integer, refusing a negative or non-integer one.
    ///
    /// Upstream: `gguf_value.zig:55  pub fn unsigned`.
    ///
    /// # Errors
    /// [`Error::MetadataTypeMismatch`] for a negative or non-integer value.
    pub fn unsigned(&self) -> Result<u64, Error> {
        match *self {
            Value::Uint8(x) => Ok(u64::from(x)),
            Value::Uint16(x) => Ok(u64::from(x)),
            Value::Uint32(x) => Ok(u64::from(x)),
            Value::Uint64(x) => Ok(x),
            Value::Int8(x) => u64::try_from(x).map_err(|_| Error::MetadataTypeMismatch),
            Value::Int16(x) => u64::try_from(x).map_err(|_| Error::MetadataTypeMismatch),
            Value::Int32(x) => u64::try_from(x).map_err(|_| Error::MetadataTypeMismatch),
            Value::Int64(x) => u64::try_from(x).map_err(|_| Error::MetadataTypeMismatch),
            _ => Err(Error::MetadataTypeMismatch),
        }
    }

    /// The value as a float.
    ///
    /// Upstream: `gguf_value.zig:69  pub fn float`.
    ///
    /// # Errors
    /// [`Error::MetadataTypeMismatch`] for a non-float value.
    pub fn float(&self) -> Result<f64, Error> {
        match *self {
            Value::Float32(x) => Ok(f64::from(x)),
            Value::Float64(x) => Ok(x),
            _ => Err(Error::MetadataTypeMismatch),
        }
    }
}

/// A borrowed array: its element kind and serialized payload.
///
/// Upstream: `gguf_value.zig:76  pub const Array`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Array<'a> {
    pub kind: Kind,
    pub len: usize,
    pub bytes: &'a [u8],
    pub limits: Limits,
}

impl<'a> Array<'a> {
    /// An iterator over the elements.
    ///
    /// Upstream: `gguf_value.zig:82  pub fn iterator`.
    pub fn iter(&self) -> Iterator<'a> {
        Iterator {
            cursor: Cursor {
                bytes: self.bytes,
                pos: 0,
                ceiling: self.bytes.len(),
                limits: self.limits,
                unsupported: None,
            },
            kind: self.kind,
            left: self.len,
        }
    }

    /// Element `index`, walking from the start.
    ///
    /// Upstream: `gguf_value.zig:85  pub fn at`.
    ///
    /// # Errors
    /// [`Error::ArrayIndexOutOfBounds`] past the end, or the walk's error.
    pub fn at(&self, index: usize) -> Result<Value<'a>, Error> {
        if index >= self.len {
            return Err(Error::ArrayIndexOutOfBounds);
        }
        let mut it = self.iter();
        for _ in 0..index {
            let _ = it.next()?;
        }
        it.next()?.ok_or(Error::TruncatedInput)
    }
}

/// A walk over an array's elements.
///
/// Upstream: `gguf_value.zig:92  pub const Iterator`.
#[derive(Clone, Debug)]
pub struct Iterator<'a> {
    cursor: Cursor<'a>,
    kind: Kind,
    left: usize,
}

impl<'a> Iterator<'a> {
    /// The next element, or None at the end.
    ///
    /// Upstream: `gguf_value.zig:97  pub fn next`.
    ///
    /// # Errors
    /// The cursor's error for a malformed element.
    #[expect(
        clippy::should_implement_trait,
        reason = "mirrors upstream Iterator.next returning a fallible Option; the std Iterator impl is beside it"
    )]
    pub fn next(&mut self) -> Result<Option<Value<'a>>, Error> {
        std::iter::Iterator::next(self).transpose()
    }
}

impl<'a> std::iter::Iterator for Iterator<'a> {
    type Item = Result<Value<'a>, Error>;

    /// The next element; a malformed one is yielded as its error.
    fn next(&mut self) -> Option<Self::Item> {
        if self.left == 0 {
            return None;
        }
        let v = self.cursor.value(self.kind, 0);
        self.left -= 1;
        Some(v)
    }
}

/// A tensor name and kind the caller does not support.
///
/// Upstream: `gguf_value.zig:104  pub const UnsupportedTensor`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct UnsupportedTensor<'a> {
    pub name: &'a [u8],
    pub kind: u32,
}

/// A little-endian integer the cursor can read.
pub trait Le: Sized {
    const BYTES: usize;
    fn from_le(bytes: &[u8]) -> Self;
}

macro_rules! le {
    ($t:ty) => {
        impl Le for $t {
            const BYTES: usize = std::mem::size_of::<$t>();
            fn from_le(bytes: &[u8]) -> Self {
                <$t>::from_le_bytes(bytes.try_into().expect("BYTES"))
            }
        }
    };
}

le!(u8);
le!(i8);
le!(u16);
le!(i16);
le!(u32);
le!(i32);
le!(u64);
le!(i64);

/// A bounded read over the document's bytes.
///
/// Upstream: `gguf_value.zig:105  pub const Cursor`.
#[derive(Clone, Copy, Debug)]
pub struct Cursor<'a> {
    pub bytes: &'a [u8],
    pub pos: usize,
    pub ceiling: usize,
    pub limits: Limits,
    /// Where a tensor of an unassigned kind is described for the caller, if
    /// it wants the name and id (upstream's `c.unsupported` slot).
    pub unsupported: Option<UnsupportedTensor<'a>>,
}

impl<'a> Cursor<'a> {
    /// `n` bytes, bounded by the document and the ceiling.
    ///
    /// Upstream: `gguf_value.zig:111  pub fn take`.
    ///
    /// # Errors
    /// [`Error::TruncatedInput`] past the bytes, [`Error::MetadataTooLarge`]
    /// past the ceiling.
    pub fn take(&mut self, n: u64) -> Result<&'a [u8], Error> {
        if self.pos > self.bytes.len() || n > (self.bytes.len() - self.pos) as u64 {
            return Err(Error::TruncatedInput);
        }
        if self.pos > self.ceiling || n > (self.ceiling - self.pos) as u64 {
            return Err(Error::MetadataTooLarge);
        }
        let len = n as usize;
        let out = &self.bytes[self.pos..][..len];
        self.pos += len;
        Ok(out)
    }

    /// One little-endian integer.
    ///
    /// Upstream: `gguf_value.zig:119  pub fn int`.
    ///
    /// # Errors
    /// The take's error.
    pub fn int<T: Le>(&mut self) -> Result<T, Error> {
        Ok(T::from_le(self.take(T::BYTES as u64)?))
    }

    /// One length-prefixed string.
    ///
    /// Upstream: `gguf_value.zig:122  pub fn string`.
    ///
    /// # Errors
    /// The take's error.
    pub fn string(&mut self) -> Result<&'a [u8], Error> {
        let n = self.int::<u64>()?;
        self.take(n)
    }

    /// One element kind.
    ///
    /// Upstream: `gguf_value.zig:126  pub fn kind`.
    ///
    /// # Errors
    /// [`Error::UnknownMetadataType`] for an unassigned type id.
    pub fn kind(&mut self) -> Result<Kind, Error> {
        Kind::from_u32(self.int::<u32>()?).ok_or(Error::UnknownMetadataType)
    }

    /// One value of kind `k`; `depth` bounds nested arrays.
    ///
    /// Upstream: `gguf_value.zig:129  pub fn value`.
    ///
    /// # Errors
    /// A truncated or over-limit document, an invalid boolean, or too deep a
    /// nesting.
    pub fn value(&mut self, k: Kind, depth: u8) -> Result<Value<'a>, Error> {
        Ok(match k {
            Kind::Uint8 => Value::Uint8(self.int()?),
            Kind::Int8 => Value::Int8(self.int()?),
            Kind::Uint16 => Value::Uint16(self.int()?),
            Kind::Int16 => Value::Int16(self.int()?),
            Kind::Uint32 => Value::Uint32(self.int()?),
            Kind::Int32 => Value::Int32(self.int()?),
            Kind::Float32 => Value::Float32(f32::from_bits(self.int()?)),
            Kind::Uint64 => Value::Uint64(self.int()?),
            Kind::Int64 => Value::Int64(self.int()?),
            Kind::Float64 => Value::Float64(f64::from_bits(self.int()?)),
            Kind::Boolean => {
                let b: u8 = self.int()?;
                if b > 1 {
                    return Err(Error::InvalidBoolean);
                }
                Value::Boolean(b == 1)
            }
            Kind::String => Value::String(self.string()?),
            Kind::Array => {
                if depth >= self.limits.depth {
                    return Err(Error::ArrayNestingTooDeep);
                }
                let element = self.kind()?;
                let count = self.int::<u64>()?;
                if count > ((self.bytes.len() - self.pos) as u64) / element.minimum() as u64 {
                    return Err(Error::ArrayCountExceedsFile);
                }
                if count > self.limits.array_elements as u64 {
                    return Err(Error::TooManyArrayElements);
                }
                let n = count as usize;
                let start = self.pos;
                for _ in 0..n {
                    let _ = self.value(element, depth + 1)?;
                }
                Value::Array(Array {
                    kind: element,
                    len: n,
                    bytes: &self.bytes[start..self.pos],
                    limits: self.limits,
                })
            }
        })
    }
}

/// The reader's refusals.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    MetadataTypeMismatch,
    ArrayIndexOutOfBounds,
    TruncatedInput,
    MetadataTooLarge,
    UnknownMetadataType,
    InvalidBoolean,
    ArrayNestingTooDeep,
    ArrayCountExceedsFile,
    TooManyArrayElements,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::MetadataTypeMismatch => "MetadataTypeMismatch",
            Error::ArrayIndexOutOfBounds => "ArrayIndexOutOfBounds",
            Error::TruncatedInput => "TruncatedInput",
            Error::MetadataTooLarge => "MetadataTooLarge",
            Error::UnknownMetadataType => "UnknownMetadataType",
            Error::InvalidBoolean => "InvalidBoolean",
            Error::ArrayNestingTooDeep => "ArrayNestingTooDeep",
            Error::ArrayCountExceedsFile => "ArrayCountExceedsFile",
            Error::TooManyArrayElements => "TooManyArrayElements",
        })
    }
}

impl std::error::Error for Error {}

#[cfg(test)]
mod tests {
    use super::*;

    fn cursor(bytes: &[u8]) -> Cursor<'_> {
        Cursor {
            bytes,
            pos: 0,
            ceiling: bytes.len(),
            limits: Limits::default(),
            unsupported: None,
        }
    }

    /// Upstream has no walk for this file; this one pins every scalar kind,
    /// the string and the array walk.
    #[test]
    fn every_kind_reads_and_arrays_walk() {
        let mut doc: Vec<u8> = Vec::new();
        doc.push(7); // uint8
        doc.push((-3i8) as u8); // int8
        doc.extend_from_slice(&0x1234u16.to_le_bytes());
        doc.extend_from_slice(&(-2i16).to_le_bytes());
        doc.extend_from_slice(&0xdead_beefu32.to_le_bytes());
        doc.extend_from_slice(&(-5i32).to_le_bytes());
        doc.extend_from_slice(&1.5f32.to_bits().to_le_bytes());
        doc.push(1); // boolean
        doc.extend_from_slice(&2u64.to_le_bytes()); // string length
        doc.extend_from_slice(b"hi");
        doc.extend_from_slice(&9u64.to_le_bytes());
        doc.extend_from_slice(&(-9i64).to_le_bytes());
        doc.extend_from_slice(&2.5f64.to_bits().to_le_bytes());
        // array of uint16 [1, 2, 3]
        doc.extend_from_slice(&2u32.to_le_bytes()); // element kind
        doc.extend_from_slice(&3u64.to_le_bytes()); // count
        for v in [1u16, 2, 3] {
            doc.extend_from_slice(&v.to_le_bytes());
        }
        let mut c = cursor(&doc);
        assert_eq!(c.value(Kind::Uint8, 0), Ok(Value::Uint8(7)));
        assert_eq!(c.value(Kind::Int8, 0), Ok(Value::Int8(-3)));
        assert_eq!(c.value(Kind::Uint16, 0), Ok(Value::Uint16(0x1234)));
        assert_eq!(c.value(Kind::Int16, 0), Ok(Value::Int16(-2)));
        assert_eq!(c.value(Kind::Uint32, 0), Ok(Value::Uint32(0xdead_beef)));
        assert_eq!(c.value(Kind::Int32, 0), Ok(Value::Int32(-5)));
        assert_eq!(c.value(Kind::Float32, 0), Ok(Value::Float32(1.5)));
        assert_eq!(c.value(Kind::Boolean, 0), Ok(Value::Boolean(true)));
        assert_eq!(c.value(Kind::String, 0), Ok(Value::String(b"hi")));
        assert_eq!(c.value(Kind::Uint64, 0), Ok(Value::Uint64(9)));
        assert_eq!(c.value(Kind::Int64, 0), Ok(Value::Int64(-9)));
        assert_eq!(c.value(Kind::Float64, 0), Ok(Value::Float64(2.5)));
        let a = match c.value(Kind::Array, 0).expect("an array") {
            Value::Array(a) => a,
            other => panic!("{other:?}"),
        };
        assert_eq!(a.len, 3);
        assert_eq!(a.kind, Kind::Uint16);
        let mut got: Vec<Value<'_>> = Vec::new();
        let mut it = a.iter();
        while let Some(v) = it.next().expect("element") {
            got.push(v);
        }
        assert_eq!(got, [Value::Uint16(1), Value::Uint16(2), Value::Uint16(3)]);
        assert_eq!(a.at(1), Ok(Value::Uint16(2)));
        assert_eq!(a.at(3), Err(Error::ArrayIndexOutOfBounds));
    }

    /// Upstream has no walk for the refusals; this one pins each bound.
    #[test]
    fn the_limits_and_malformed_values_are_refused() {
        let mut c = cursor(&[1, 2]);
        assert_eq!(c.int::<u32>(), Err(Error::TruncatedInput));
        let bytes = [0u8; 4];
        let mut c = Cursor {
            bytes: &bytes,
            pos: 0,
            ceiling: 2,
            limits: Limits::default(),
            unsupported: None,
        };
        assert_eq!(c.int::<u32>(), Err(Error::MetadataTooLarge));
        let mut c = cursor(&[2]);
        assert_eq!(c.value(Kind::Boolean, 0), Err(Error::InvalidBoolean));
        let unknown = 99u32.to_le_bytes();
        let mut c = cursor(&unknown);
        assert_eq!(c.kind(), Err(Error::UnknownMetadataType));
        // an array claiming more elements than the bytes hold
        let mut doc = Vec::new();
        doc.extend_from_slice(&4u32.to_le_bytes());
        doc.extend_from_slice(&100u64.to_le_bytes());
        let mut c = cursor(&doc);
        assert_eq!(c.value(Kind::Array, 0), Err(Error::ArrayCountExceedsFile));
        // the element bound
        let mut doc = Vec::new();
        doc.extend_from_slice(&4u32.to_le_bytes());
        doc.extend_from_slice(&2u64.to_le_bytes());
        doc.extend_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8]);
        let mut c = Cursor {
            bytes: &doc,
            pos: 0,
            ceiling: doc.len(),
            limits: Limits {
                array_elements: 1,
                ..Limits::default()
            },
            unsupported: None,
        };
        assert_eq!(c.value(Kind::Array, 0), Err(Error::TooManyArrayElements));
        // nesting depth: an array of arrays at depth 0 with a depth-1 limit
        let mut doc = Vec::new();
        doc.extend_from_slice(&9u32.to_le_bytes());
        doc.extend_from_slice(&1u64.to_le_bytes());
        doc.extend_from_slice(&4u32.to_le_bytes());
        doc.extend_from_slice(&0u64.to_le_bytes());
        let mut c = Cursor {
            bytes: &doc,
            pos: 0,
            ceiling: doc.len(),
            limits: Limits {
                depth: 1,
                ..Limits::default()
            },
            unsupported: None,
        };
        assert_eq!(c.value(Kind::Array, 0), Err(Error::ArrayNestingTooDeep));
    }

    /// Upstream has no walk for the accessors; this one pins their refusals.
    #[test]
    fn the_accessors_narrow() {
        assert_eq!(Value::Uint32(7).unsigned(), Ok(7));
        assert_eq!(
            Value::Int64(-1).unsigned(),
            Err(Error::MetadataTypeMismatch)
        );
        assert_eq!(
            Value::Boolean(true).unsigned(),
            Err(Error::MetadataTypeMismatch)
        );
        assert_eq!(Value::Float32(0.5).float(), Ok(0.5));
        assert_eq!(Value::Uint8(1).float(), Err(Error::MetadataTypeMismatch));
        assert_eq!(Kind::Array.minimum(), 12);
    }
}
