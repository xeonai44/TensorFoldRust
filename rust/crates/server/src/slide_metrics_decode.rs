//! Text kept in a fixed-panel receipt is decoded strictly: integers may
//! arrive as JSON integers or exact nonnegative integral floats, and
//! objects reject unknown fields.
//!
//! Port of `zig/src/server/slide_metrics_decode.zig` (47 lines). Zig's
//! comptime decoder over typed receipts becomes a small trait with
//! implementations for the receipt field shapes.

use serde_json::Value;

/// Upstream `slide_metrics_decode.zig:4 Error`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    InvalidMetricReceipt,
}

impl Error {
    pub fn name(self) -> &'static str {
        match self {
            Error::InvalidMetricReceipt => "InvalidMetricReceipt",
        }
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

impl std::error::Error for Error {}

/// A metric receipt field (upstream `decode`'s comptime T).
pub trait Decode: Sized {
    fn decode(v: &Value) -> Result<Self, Error>;
}

impl Decode for bool {
    fn decode(v: &Value) -> Result<Self, Error> {
        v.as_bool().ok_or(Error::InvalidMetricReceipt)
    }
}

impl Decode for String {
    fn decode(v: &Value) -> Result<Self, Error> {
        v.as_str()
            .map(str::to_string)
            .ok_or(Error::InvalidMetricReceipt)
    }
}

/// The integer rule (upstream `slide_metrics_decode.zig:7`): an int in
/// range, else a finite nonnegative integral float.
fn decode_int(v: &Value, max: u128) -> Result<u128, Error> {
    if let Some(n) = v.as_i64() {
        if n < 0 || (n as u128) > max {
            return Err(Error::InvalidMetricReceipt);
        }
        return Ok(n as u128);
    }
    if let Some(u) = v.as_u64() {
        if u128::from(u) > max {
            return Err(Error::InvalidMetricReceipt);
        }
        return Ok(u128::from(u));
    }
    let Some(f) = v.as_f64() else {
        return Err(Error::InvalidMetricReceipt);
    };
    if !f.is_finite() || f < 0.0 || f > max as f64 || f.floor() != f {
        return Err(Error::InvalidMetricReceipt);
    }
    Ok(f as u128)
}

impl Decode for u32 {
    fn decode(v: &Value) -> Result<Self, Error> {
        Ok(decode_int(v, u128::from(u32::MAX))? as u32)
    }
}

impl Decode for u64 {
    fn decode(v: &Value) -> Result<Self, Error> {
        Ok(decode_int(v, u128::from(u64::MAX))? as u64)
    }
}

impl<T: Decode> Decode for Option<T> {
    fn decode(v: &Value) -> Result<Self, Error> {
        if v.is_null() {
            return Ok(None);
        }
        Ok(Some(T::decode(v)?))
    }
}

impl<T: Decode> Decode for Vec<T> {
    fn decode(v: &Value) -> Result<Self, Error> {
        let Some(xs) = v.as_array() else {
            return Err(Error::InvalidMetricReceipt);
        };
        xs.iter().map(T::decode).collect()
    }
}

impl<T: Decode, const N: usize> Decode for [T; N] {
    fn decode(v: &Value) -> Result<Self, Error> {
        let Some(xs) = v.as_array() else {
            return Err(Error::InvalidMetricReceipt);
        };
        if xs.len() != N {
            return Err(Error::InvalidMetricReceipt);
        }
        let mut out = Vec::with_capacity(N);
        for x in xs {
            out.push(T::decode(x)?);
        }
        out.try_into()
            .map_err(|_| Error::InvalidMetricReceipt)
    }
}

/// Keep only known object keys, then decode each field (the shape helper
/// behind an object receipt — upstream's `.struct` arm).
pub fn object_fields<'a>(
    v: &'a Value,
    known: &[&str],
) -> Result<&'a serde_json::Map<String, Value>, Error> {
    let Some(o) = v.as_object() else {
        return Err(Error::InvalidMetricReceipt);
    };
    for key in o.keys() {
        if !known.contains(&key.as_str()) {
            return Err(Error::InvalidMetricReceipt);
        }
    }
    Ok(o)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// Port-added: integral floats decode, fractional/negative/huge values
    /// and unknown object keys refuse.
    #[test]
    fn receipts_decode_strictly_integers_arrays_and_known_fields() {
        assert_eq!(u32::decode(&json!(42)), Ok(42));
        assert_eq!(u32::decode(&json!(42.0)), Ok(42));
        assert_eq!(u32::decode(&json!(42.5)), Err(Error::InvalidMetricReceipt));
        assert_eq!(u32::decode(&json!(-1)), Err(Error::InvalidMetricReceipt));
        assert_eq!(
            u32::decode(&json!(4294967296u64)),
            Err(Error::InvalidMetricReceipt)
        );
        assert_eq!(bool::decode(&json!(true)), Ok(true));
        assert_eq!(bool::decode(&json!(1)), Err(Error::InvalidMetricReceipt));
        assert_eq!(
            <[u32; 3]>::decode(&json!([1, 2, 3])),
            Ok([1, 2, 3])
        );
        assert_eq!(
            <[u32; 3]>::decode(&json!([1, 2])),
            Err(Error::InvalidMetricReceipt)
        );
        assert_eq!(Option::<u32>::decode(&json!(null)), Ok(None));
        assert!(object_fields(&json!({"a": 1}), &["a", "b"]).is_ok());
        assert_eq!(
            object_fields(&json!({"c": 1}), &["a", "b"]).map(|_| ()),
            Err(Error::InvalidMetricReceipt)
        );
    }
}
