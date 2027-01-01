//! Host packing metadata for the Metal-resident checkpoint's `addFileSplit`:
//! which tensors of a safetensors header are selected, their contiguous span
//! bytes and their 256-byte-aligned packed offsets.
//!
//! Port of the host-safe half of `zig/src/families/qwen3_5/model.zig:11`–`:14`
//! (`never`) and its inline walk `:58`–`:89`, together with the split
//! arithmetic in `zig/src/core/checkpoint_metal.zig:40` (`alignment`), `:67`–
//! `:70` (`addFileSplit`), `:124`–`:167` (`split` packed cursor/offsets and
//! `selected_bytes`), and the split fragment at `checkpoint_metal.zig:423`–
//! `:425`. This is the behaviour `Model.load` asks for (`model.zig:40`):
//! `language_model.` tensors pack into their own buffer without the vision
//! tower stored between them.
//!
//! Labelled adaptations: only the planning/offset metadata is host-side — the
//! Metal buffer allocation, parallel `pread`, deferred file handles/views and
//! `Checkpoint` storage stay in `tensorfold-metal`'s device-backed
//! checkpoint (whose `add_file_selected` still holds the selected span; the
//! split packing here is not wired into it). The mirrored walk builds the
//! same safetensors image in memory instead of a temp file and compares plain
//! byte slices instead of shared Metal buffers.

use std::collections::HashSet;
use std::fmt;

use tensorfold_safetensors::{DType, Error as StError, parse_header_prefix};

/// Kept tensors pack at this alignment (`checkpoint_metal.zig:41 alignment`).
pub const ALIGNMENT: usize = 256;

/// Refusals while planning a packed shard.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    /// The header/selection parser refused (bad header, dtype, shape, offsets).
    Safetensors(StError),
    /// The same prefixed tensor name arrived twice (`error.DuplicateTensor`).
    DuplicateTensor,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Safetensors(e) => e.fmt(f),
            Error::DuplicateTensor => f.write_str("DuplicateTensor"),
        }
    }
}

impl std::error::Error for Error {}

impl From<StError> for Error {
    fn from(e: StError) -> Self {
        Error::Safetensors(e)
    }
}

/// One selected tensor's header placement and, when kept, its packed offset.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Entry {
    /// The prefixed name (`prefix ++ key`).
    pub name: String,
    /// Data-region offsets in the source shard (`e.begin..e.end` upstream).
    pub start: usize,
    pub end: usize,
    pub dtype: DType,
    pub shape: Vec<usize>,
    /// `Some(offset)` when kept in the packed buffer, `None` when deferred.
    pub packed_offset: Option<usize>,
}

/// The host plan for one shard's selected tensors.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SplitPlan {
    pub entries: Vec<Entry>,
    /// The selected span's start in the data region.
    pub span_start: usize,
    /// The selected span's end in the data region.
    pub span_end: usize,
    /// `selected_bytes`: `span_end - span_start`, what `addFileSelected`
    /// would hold (`checkpoint_metal.zig:130`).
    pub selected_bytes: usize,
    /// Bytes of the packed buffer holding every kept tensor
    /// (`checkpoint_metal.zig:142`, `:149`).
    pub packed_bytes: usize,
    /// How many selected tensors are kept / left deferred.
    pub kept: usize,
    pub deferred: usize,
}

/// `std.mem.alignForward(usize, n, alignment)` for the nonzero alignment
/// constants here (`checkpoint_metal.zig:142`, `:163`).
fn align_forward(n: usize) -> usize {
    let rem = n % ALIGNMENT;
    if rem == 0 { n } else { n + (ALIGNMENT - rem) }
}

impl SplitPlan {
    /// Plan `addFileSplit(device, path, prefix, selected, later)`'s host
    /// metadata for one shard header.
    ///
    /// `header` is the safetensors JSON header, `data_len` its data-region
    /// length, `prefix` is prepended to every selected name, `selected`
    /// restricts entries to one namespace (as `addFileSelected`), and
    /// `later(name, rank)` marks tensors that stay in the file instead of
    /// packing.
    ///
    /// # Errors
    /// [`Error::Safetensors`] for header/selection refusals and
    /// [`Error::DuplicateTensor`] for a repeated prefixed name.
    pub fn of(
        header: &str,
        data_len: usize,
        prefix: &str,
        selected: Option<&str>,
        later: impl Fn(&str, usize) -> bool,
    ) -> Result<SplitPlan, Error> {
        let entries = parse_header_prefix(header, data_len, selected)?;
        if entries.is_empty() {
            // upstream: "if (entries.count() == 0) return"
            return Ok(SplitPlan::default());
        }
        let mut begin = if selected.is_some() { data_len } else { 0 };
        let mut limit = if selected.is_some() { 0 } else { data_len };
        for (_, e) in &entries {
            begin = begin.min(e.start);
            limit = limit.max(e.end);
        }
        let selected_bytes = limit.saturating_sub(begin);

        let mut seen = HashSet::with_capacity(entries.len());
        let mut names = Vec::with_capacity(entries.len());
        let mut is_deferred = Vec::with_capacity(entries.len());
        let mut packed_bytes = 0usize;
        let mut kept = 0usize;
        let mut deferred = 0usize;
        for (key, e) in &entries {
            let name = format!("{prefix}{key}");
            if !seen.insert(name.clone()) {
                return Err(Error::DuplicateTensor);
            }
            let d = later(&name, e.shape.len());
            is_deferred.push(d);
            if d {
                deferred += 1;
            } else {
                kept += 1;
                packed_bytes = align_forward(packed_bytes) + (e.end - e.start);
            }
            names.push(name);
        }

        // Second pass: each kept tensor's packed offset (`checkpoint_metal.zig:160`–`:167`).
        let mut out = Vec::with_capacity(entries.len());
        let mut at = 0usize;
        for (((_key, e), name), d) in entries.iter().zip(names).zip(is_deferred.iter().copied()) {
            let packed_offset = if d {
                None
            } else {
                at = align_forward(at);
                let offset = at;
                at += e.end - e.start;
                Some(offset)
            };
            out.push(Entry {
                name,
                start: e.start,
                end: e.end,
                dtype: e.dtype,
                shape: e.shape.clone(),
                packed_offset,
            });
        }
        debug_assert_eq!(at, packed_bytes);
        Ok(SplitPlan {
            entries: out,
            span_start: begin,
            span_end: limit,
            selected_bytes,
            packed_bytes,
            kept,
            deferred,
        })
    }

    /// The selected tensor with prefixed name `name`, if the header held it.
    #[must_use]
    pub fn entry(&self, name: &str) -> Option<&Entry> {
        self.entries.iter().find(|e| e.name == name)
    }
}

/// A view of one tensor in the contiguous selected span (`addFileSelected`).
#[must_use]
pub fn span_view<'a>(plan: &SplitPlan, data: &'a [u8], name: &str) -> Option<&'a [u8]> {
    let e = plan.entry(name)?;
    let span = data.get(plan.span_start..plan.span_end)?;
    span.get(e.start - plan.span_start..e.end - plan.span_start)
}

/// A view of one kept tensor in the packed buffer.
#[must_use]
pub fn packed_view<'a>(plan: &SplitPlan, packed: &'a [u8], name: &str) -> Option<&'a [u8]> {
    let e = plan.entry(name)?;
    let offset = e.packed_offset?;
    packed.get(offset..offset + (e.end - e.start))
}

/// Copy the kept tensors of `data` into the packed buffer the plan lays out
/// (the host stand-in for the `pread` loop of `checkpoint_metal.zig:161`–
/// `:166`).
#[must_use]
pub fn pack(plan: &SplitPlan, data: &[u8]) -> Vec<u8> {
    let mut packed = vec![0u8; plan.packed_bytes];
    for e in &plan.entries {
        if let Some(offset) = e.packed_offset {
            let len = e.end - e.start;
            if let Some(src) = data.get(e.start..e.end) {
                packed[offset..offset + len].copy_from_slice(src);
            }
        }
    }
    packed
}

#[cfg(test)]
mod tests {
    use super::*;

    fn never(_: &str, _: usize) -> bool {
        false
    }

    /// Mirrors `model.zig:58`–`:89`: the language model's tensors pack without
    /// the vision tower stored between them; span and packed bytes agree.
    #[test]
    fn language_model_tensors_pack_without_the_vision_tower_between_them() {
        // The order a Qwen3.5 checkpoint stores: a language-model tensor, the
        // vision tower, then the next one.
        let header = concat!(
            r#"{"language_model.a":{"dtype":"BF16","shape":[2],"data_offsets":[0,4]},"#,
            r#""vision_tower.x":{"dtype":"U8","shape":[4096],"data_offsets":[4,4100]},"#,
            r#""language_model.b":{"dtype":"BF16","shape":[3],"data_offsets":[4100,4106]}}"#
        );
        let mut image = Vec::with_capacity(8 + header.len() + 4106);
        image.extend_from_slice(&(header.len() as u64).to_le_bytes());
        image.extend_from_slice(header.as_bytes());
        for i in 0..4106usize {
            image.push((i & 0xff) as u8);
        }
        let file = &image;
        let header_len = u64::from_le_bytes(file[..8].try_into().unwrap()) as usize;
        let header_text = std::str::from_utf8(&file[8..8 + header_len]).unwrap();
        let data = &file[8 + header_len..];
        assert_eq!(data.len(), 4106);

        // addFileSelected: the span from the first selected tensor to the last.
        let span =
            SplitPlan::of(header_text, data.len(), "", Some("language_model."), never).unwrap();
        assert_eq!(span.selected_bytes, 4106);
        assert_eq!(span.span_start, 0);
        assert_eq!(span.span_end, 4106);
        assert!(span.entry("vision_tower.x").is_none());
        assert_eq!(span.deferred, 0);

        // addFileSplit with `never`: the selected tensors pack at alignment.
        let packed_plan =
            SplitPlan::of(header_text, data.len(), "", Some("language_model."), never).unwrap();
        assert_eq!(packed_plan.packed_bytes, ALIGNMENT + 6);
        assert_eq!(packed_plan.kept, 2);
        assert_eq!(packed_plan.deferred, 0);
        assert!(packed_plan.entry("vision_tower.x").is_none());
        let a = packed_plan.entry("language_model.a").unwrap();
        let b = packed_plan.entry("language_model.b").unwrap();
        assert_eq!(a.packed_offset, Some(0));
        assert_eq!(b.packed_offset, Some(ALIGNMENT));
        assert_eq!(a.dtype, DType::BF16);
        assert_eq!(a.shape, vec![2]);
        assert_eq!(b.shape, vec![3]);

        let packed = pack(&packed_plan, data);
        assert_eq!(packed.len(), ALIGNMENT + 6);
        for name in ["language_model.a", "language_model.b"] {
            assert_eq!(
                span_view(&span, data, name),
                packed_view(&packed_plan, &packed, name),
                "{name}"
            );
            // Decoding as u16 values matches the Metal host comparison
            // (`model.zig:87`–`:88`): the span's bytes equal the packed ones.
            let sv = span_view(&span, data, name).unwrap();
            let pv = packed_view(&packed_plan, &packed, name).unwrap();
            let sv16: Vec<u16> = sv
                .chunks_exact(2)
                .map(|c| u16::from_le_bytes([c[0], c[1]]))
                .collect();
            let pv16: Vec<u16> = pv
                .chunks_exact(2)
                .map(|c| u16::from_le_bytes([c[0], c[1]]))
                .collect();
            assert_eq!(sv16, pv16);
        }
    }

    /// Mirrors the split fragment of `checkpoint_metal.zig:423`–`:425`: a
    /// `later` tensor stays in the file (`resident` packed bytes are only the
    /// kept scale) while `selected_bytes` still counts the selected span.
    #[test]
    fn a_deferred_tensor_stays_out_of_the_packed_buffer_but_in_selected_bytes() {
        let header = concat!(
            r#"{"padding":{"dtype":"U8","shape":[4],"data_offsets":[0,4]},"#,
            r#""text.weight":{"dtype":"U32","shape":[2,3],"data_offsets":[4,28]},"#,
            r#""text.scales":{"dtype":"BF16","shape":[1],"data_offsets":[28,30]}}"#
        );
        let plan = SplitPlan::of(header, 30, "", Some("text."), |name, _| {
            name == "text.weight"
        })
        .unwrap();
        assert_eq!(plan.selected_bytes, 26);
        assert_eq!(plan.packed_bytes, 2);
        assert_eq!(plan.kept, 1);
        assert_eq!(plan.deferred, 1);
        assert_eq!(plan.entry("text.weight").unwrap().packed_offset, None);
        assert_eq!(plan.entry("text.scales").unwrap().packed_offset, Some(0));
        assert_eq!(
            span_view(&plan, &[0u8; 30], "text.weight").unwrap().len(),
            24
        );
        assert_eq!(packed_view(&plan, &[0u8; 2], "text.weight"), None);
    }

    /// Port-added: empty selections produce an empty plan; malformed headers
    /// and short data regions refuse through the shared safetensors parser.
    #[test]
    fn empty_selection_and_malformed_headers_refuse_cleanly() {
        let header = r#"{"a":{"dtype":"BF16","shape":[2],"data_offsets":[0,4]}}"#;
        let empty = SplitPlan::of(header, 4, "", Some("absent."), never).unwrap();
        assert_eq!(empty, SplitPlan::default());
        assert_eq!(
            SplitPlan::of("not json", 4, "", None, never),
            Err(Error::Safetensors(StError::BadSafetensors))
        );
        assert_eq!(
            SplitPlan::of(header, 3, "", None, never),
            Err(Error::Safetensors(StError::BadOffsets))
        );
        let bad_dtype = r#"{"a":{"dtype":"NOPE","shape":[1],"data_offsets":[0,4]}}"#;
        assert_eq!(
            SplitPlan::of(bad_dtype, 4, "", None, never),
            Err(Error::Safetensors(StError::UnsupportedDType))
        );
    }
}
