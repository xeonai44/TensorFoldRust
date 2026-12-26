//! Source view selection; expert stacks are sliced without copying
//! quantized payloads.
//!
//! Port of `zig/src/families/ling/cpu_gguf_views.zig` (74 lines), including
//! its two host tests.

use tensorfold_core::gguf as g;

use crate::cpu_gguf_rows::Error;
use crate::gguf_names as names;

/// A selected source view: the borrowed tensor and its plan entry.
///
/// Upstream: `cpu_gguf_views.zig:5  pub const View`.
#[derive(Clone, Debug)]
pub struct View<'a> {
    pub tensor: g::Tensor<'a>,
    pub name: names::Name,
}

/// Slice one expert out of a stacked `[..., 128]` tensor without copying.
///
/// Upstream: `cpu_gguf_views.zig:7  pub fn expert`.
///
/// # Errors
/// [`Error::BadLingGgufExpert`] for a malformed stack or an index past 127.
pub fn expert(t: g::Tensor<'_>, index: usize) -> Result<g::Tensor<'_>, Error> {
    if t.rank != 3
        || t.shape[2] != 128
        || index >= 128
        || t.bytes.len() != t.len
        || t.len % 128 != 0
    {
        return Err(Error::BadLingGgufExpert);
    }
    let bytes = t.len / 128;
    let mut out = t;
    out.rank = 2;
    out.shape[2] = 1;
    out.offset = out
        .offset
        .checked_add(index * bytes)
        .ok_or(Error::BadLingGgufExpert)?;
    out.len = bytes;
    out.bytes = &t.bytes[index * bytes..][..bytes];
    Ok(out)
}

/// Borrow one row of a matrix as a rank-two tensor (Ling's contract).
///
/// Upstream: `cpu_gguf_views.zig:21  pub fn row`.
///
/// # Errors
/// [`Error::BadLingGgufRow`] for a tensor that is not a whole-block matrix
/// or an index past its rows.
pub fn row(t: g::Tensor<'_>, index: usize) -> Result<g::Tensor<'_>, Error> {
    let mut out = t.row(index).map_err(|_| Error::BadLingGgufRow)?;
    out.rank = 2; // Ling's row views keep the rank-two contract they had before the shared reader
    Ok(out)
}

/// Resolve a native name through the plan, substituting a checked expert
/// index for `.mlp.experts.<id>.`.
///
/// Upstream: `cpu_gguf_views.zig:27  pub fn resolve`.
///
/// # Errors
/// [`Error::BadLingGgufExpert`], [`Error::MissingLingGgufTensor`] or the
/// expert slice refusal.
pub fn resolve<'a>(
    d: &'a g::Document<'_>,
    plan: &[names::Name],
    key: &str,
) -> Result<View<'a>, Error> {
    let mut template = key.to_owned();
    let mut index: Option<usize> = None;
    let marker = ".mlp.experts.";
    if let Some(at) = key.find(marker) {
        let first = at + marker.len();
        let rest = &key[first..];
        let end = rest.find('.').ok_or(Error::BadLingGgufExpert)?;
        let id = rest[..end]
            .parse::<usize>()
            .map_err(|_| Error::BadLingGgufExpert)?;
        index = Some(id);
        let end = first + end;
        template = format!("{}{{id}}{}", &key[..first], &key[end..]);
    }
    for n in plan {
        if n.native == template {
            let mut t = d
                .get_tensor(n.source.as_bytes())
                .ok_or(Error::MissingLingGgufTensor)?;
            if let Some(id) = index {
                if n.role != names::Role::Experts {
                    return Err(Error::BadLingGgufExpert);
                }
                t = expert(t, id)?;
            } else if n.role == names::Role::Experts {
                return Err(Error::BadLingGgufExpert);
            }
            return Ok(View {
                tensor: t,
                name: n.clone(),
            });
        }
    }
    Err(Error::MissingLingGgufTensor)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cpu_gguf_rows::Error;
    use tensorfold_core::gguf::TensorKind;

    /// Mirrors `cpu_gguf_views.zig:44  test "expert slices preserve source rows and reject invalid stacks and indices"`.
    #[test]
    fn expert_slices_preserve_source_rows_and_reject_invalid_stacks_and_indices() {
        let mut bytes = [0u8; 128 * 144];
        for (i, v) in bytes.iter_mut().enumerate() {
            *v = i as u8;
        }
        let t = g::Tensor {
            name: b"stack",
            kind: TensorKind::Q4K,
            rank: 3,
            shape: [256, 1, 128, 1],
            offset: 32,
            len: bytes.len(),
            bytes: &bytes,
        };
        let one = expert(t, 127).unwrap();
        assert_eq!(2, one.rank);
        assert_eq!(&bytes[127 * 144..], one.bytes);
        assert_eq!(32 + 127 * 144, one.offset);
        assert_eq!(Err(Error::BadLingGgufExpert), expert(t, 128).map(|_| ()));
        let malformed = g::Tensor {
            shape: [256, 1, 127, 1],
            ..t
        };
        assert_eq!(
            Err(Error::BadLingGgufExpert),
            expert(malformed, 0).map(|_| ())
        );
    }

    fn gguf_with_tensor(
        name: &str,
        kind: u32,
        shape: &[u64],
        offset: u64,
        len: u64,
        data_len: usize,
    ) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(b"GGUF");
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&1u64.to_le_bytes()); // tensors
        out.extend_from_slice(&0u64.to_le_bytes()); // metadata
        out.extend_from_slice(&(name.len() as u64).to_le_bytes());
        out.extend_from_slice(name.as_bytes());
        out.extend_from_slice(&(shape.len() as u32).to_le_bytes());
        for d in shape {
            out.extend_from_slice(&d.to_le_bytes());
        }
        out.extend_from_slice(&kind.to_le_bytes());
        out.extend_from_slice(&offset.to_le_bytes());
        // core stores len implicitly from shape? no: its record has no len;
        // compute the bytes from data_len padding below
        let _ = len;
        let pad = (32 - out.len() % 32) % 32;
        out.resize(out.len() + pad, 0);
        out.resize(out.len() + data_len, 0);
        out
    }

    /// Mirrors `cpu_gguf_views.zig:62  test "native expert lookup substitutes only a checked numeric expert index"`.
    #[test]
    fn native_expert_lookup_substitutes_only_a_checked_numeric_expert_index() {
        let data_len = 128 * 144;
        let bytes = gguf_with_tensor(
            "blk.1.ffn_gate_exps.weight",
            12,
            &[256, 1, 128],
            0,
            data_len as u64,
            data_len,
        );
        let doc = g::Document::parse(&bytes, g::Limits::default()).unwrap();
        let plan = [names::Name {
            source: "blk.1.ffn_gate_exps.weight".to_owned(),
            native: "model.layers.1.mlp.experts.{id}.gate_proj.weight".to_owned(),
            role: names::Role::Experts,
            rank: 3,
            dims: [256, 1, 128],
        }];
        let found = resolve(&doc, &plan, "model.layers.1.mlp.experts.127.gate_proj.weight")
            .unwrap();
        assert_eq!(144, found.tensor.bytes.len());
        assert_eq!(
            bytes.as_ptr() as usize + doc.data_offset + 127 * 144,
            found.tensor.bytes.as_ptr() as usize
        );
        assert_eq!(
            Err(Error::BadLingGgufExpert),
            resolve(&doc, &plan, "model.layers.1.mlp.experts.128.gate_proj.weight")
                .map(|_| ())
        );
        assert_eq!(
            Err(Error::BadLingGgufExpert),
            resolve(&doc, &plan, "model.layers.1.mlp.experts.-1.gate_proj.weight")
                .map(|_| ())
        );
    }
}
