//! LightOnOCR's Qwen3 decoder on HIP: shared BF16 projections, independent
//! causal caches and Torch rounding.
//!
//! Host-planning subset of `zig/src/families/lighton_ocr/backend/hip/text.zig`
//! (the frame validation, scratch/stream accounting, cache addressing and
//! forward token guard). The HIP device buffers, kernels and launch path stay
//! device-bound gaps.

use crate::config::Config;

pub const MAX_ROWS: usize = 128;
pub const CACHE_SLACK: usize = 16;

/// Why the frame or geometry was refused (`text.zig`'s error set).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    TextShape,
    DuplicateTextSlot,
    ImageRows,
    TextToken,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::TextShape => "TextShape",
            Error::DuplicateTextSlot => "DuplicateTextSlot",
            Error::ImageRows => "ImageRows",
            Error::TextToken => "TextToken",
        })
    }
}

impl std::error::Error for Error {}

/// A slot's flattened chain, starting at its committed cache length.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Span {
    pub slot: u32,
    pub first: u32,
    pub rows: u32,
    pub committed: u32,
}

/// Projected image rows replacing a range of token embeddings within one span.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImageRows {
    pub first: u32,
    pub rows: u32,
    pub features: u64,
}

fn aligned(n: usize) -> Result<usize, Error> {
    let sum = n.checked_add(255).ok_or(Error::TextShape)?;
    Ok(sum & !255usize)
}

fn product(dims: &[usize]) -> Result<usize, Error> {
    let mut n: usize = 1;
    for &dim in dims {
        n = n.checked_mul(dim).ok_or(Error::TextShape)?;
    }
    Ok(n)
}

fn take(at: &mut usize, bytes: usize) -> Result<usize, Error> {
    let start = *at;
    let end = start.checked_add(bytes).ok_or(Error::TextShape)?;
    *at = aligned(end)?;
    Ok(start)
}

fn geometry(c: &Config, context: usize) -> Result<(), Error> {
    if context == 0
        || context > c.context as usize + CACHE_SLACK
        || c.layers == 0
        || c.layers > 28
        || c.hidden == 0
        || c.intermediate == 0
        || c.vocab == 0
        || c.heads == 0
        || c.kv_heads == 0
        || c.heads % c.kv_heads != 0
        || c.head_dim != 128
    {
        return Err(Error::TextShape);
    }
    Ok(())
}

/// One slot's K/V histories over every layer, including the caller's physical
/// verification slack.
///
/// Upstream: `text.zig:101  pub fn streamBytes`.
///
/// # Errors
/// [`Error::TextShape`] for a refused geometry or context.
pub fn stream_bytes(c: &Config, context: usize) -> Result<usize, Error> {
    geometry(c, context)?;
    product(&[
        c.layers as usize,
        2,
        context,
        c.kv_width() as usize,
        2,
    ])
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Scratch {
    pub meta: usize,
    pub inv: usize,
    pub h: usize,
    pub normed: usize,
    pub branch: usize,
    pub qraw: usize,
    pub kraw: usize,
    pub vraw: usize,
    pub q: usize,
    pub k: usize,
    pub v: usize,
    pub qwide: usize,
    pub awide: usize,
    pub attention: usize,
    pub gate: usize,
    pub up: usize,
    pub act: usize,
    pub logits: usize,
    pub bytes: usize,
}

impl Scratch {
    /// Upstream: `text.zig:45  pub fn init`.
    ///
    /// # Errors
    /// [`Error::TextShape`] for a refused geometry or an overflowing byte
    /// layout.
    pub fn init(c: &Config, context: usize) -> Result<Scratch, Error> {
        geometry(c, context)?;
        let mut at: usize = 0;
        let h = product(&[MAX_ROWS, c.hidden as usize, 2])?;
        let qw = product(&[MAX_ROWS, c.query_width() as usize, 2])?;
        let kw = product(&[MAX_ROWS, c.kv_width() as usize, 2])?;
        let mid = product(&[MAX_ROWS, c.intermediate as usize, 2])?;
        let meta = take(&mut at, 128 * 4 + 128 * 4)?; // Meta: ids [max_rows]u32, pos [max_rows]i32
        let inv = take(&mut at, c.head_dim as usize / 2 * 4)?;
        let h_off = take(&mut at, h)?;
        let normed = take(&mut at, h)?;
        let branch = take(&mut at, h)?;
        let qraw = take(&mut at, qw)?;
        let kraw = take(&mut at, kw)?;
        let vraw = take(&mut at, kw)?;
        let q = take(&mut at, qw)?;
        let k = take(&mut at, kw)?;
        let v = take(&mut at, kw)?;
        let qwide = take(&mut at, qw.checked_mul(2).ok_or(Error::TextShape)?)?;
        let awide = take(&mut at, qw.checked_mul(2).ok_or(Error::TextShape)?)?;
        let attention = take(&mut at, qw)?;
        let gate = take(&mut at, mid)?;
        let up = take(&mut at, mid)?;
        let act = take(&mut at, mid)?;
        let logits = take(
            &mut at,
            product(&[MAX_ROWS, c.vocab as usize, 2])?,
        )?;
        Ok(Scratch {
            meta,
            inv,
            h: h_off,
            normed,
            branch,
            qraw,
            kraw,
            vraw,
            q,
            k,
            v,
            qwide,
            awide,
            attention,
            gate,
            up,
            act,
            logits,
            bytes: at,
        })
    }
}

/// Upstream: `text.zig:106  pub fn scratchBytes`.
///
/// # Errors
/// As [`Scratch::init`].
pub fn scratch_bytes(c: &Config, context: usize) -> Result<usize, Error> {
    Ok(Scratch::init(c, context)?.bytes)
}

/// Upstream: `text.zig:110  pub fn hostBytes`.
#[must_use]
pub fn host_bytes() -> usize {
    128 * 4 + 128 * 4
}

/// Reject a complete frame before any metadata transfer, cache write or kernel
/// launch.
///
/// Upstream: `text.zig:330  pub fn validate`.
///
/// # Errors
/// [`Error::TextShape`], [`Error::DuplicateTextSlot`],
/// [`Error::ImageRows`] or [`Error::TextToken`].
pub fn validate(
    c: &Config,
    context: usize,
    slots: usize,
    ids: &[u32],
    spans: &[Span],
    images: &[ImageRows],
) -> Result<(), Error> {
    geometry(c, context)?;
    if slots == 0
        || slots > MAX_ROWS
        || ids.is_empty()
        || ids.len() > MAX_ROWS
        || spans.is_empty()
        || spans.len() > slots
    {
        return Err(Error::TextShape);
    }
    let mut at: usize = 0;
    for (i, span) in spans.iter().enumerate() {
        if span.slot as usize >= slots
            || span.first as usize != at
            || span.rows == 0
            || span.rows as usize > ids.len() - at
            || span.committed as usize > context
            || span.rows as usize > context - span.committed as usize
        {
            return Err(Error::TextShape);
        }
        for prior in &spans[..i] {
            if prior.slot == span.slot {
                return Err(Error::DuplicateTextSlot);
            }
        }
        at += span.rows as usize;
    }
    if at != ids.len() {
        return Err(Error::TextShape);
    }
    for &id in ids {
        if id >= c.vocab {
            return Err(Error::TextToken);
        }
    }
    for (i, image) in images.iter().enumerate() {
        let first = image.first as u64;
        let rows = u64::from(image.rows);
        if first > ids.len() as u64
            || image.rows == 0
            || rows > ids.len() as u64 - first
            || image.features == 0
            || image.features % 16 != 0
        {
            return Err(Error::ImageRows);
        }
        if image.features
            .checked_add(rows * u64::from(c.hidden) * 2)
            .is_none()
        {
            return Err(Error::ImageRows);
        }
        let mut contained = false;
        for span in spans {
            if first >= u64::from(span.first)
                && first + rows <= u64::from(span.first) + u64::from(span.rows)
            {
                contained = true;
                break;
            }
        }
        if !contained {
            return Err(Error::ImageRows);
        }
        for prior in &images[..i] {
            if first < u64::from(prior.first) + u64::from(prior.rows)
                && u64::from(prior.first) < first + rows
            {
                return Err(Error::ImageRows);
            }
        }
    }
    Ok(())
}

/// The host-visible addressing of one device stream's caches (upstream
/// `Text.key`, `Text.value`; the device buffers stay unported).
#[derive(Clone, Copy, Debug)]
pub struct TextPlan {
    pub c: Config,
    pub context: usize,
    pub slots: usize,
    pub kv_base: u64,
}

impl TextPlan {
    /// Upstream: `text.zig:174  pub fn key`.
    ///
    /// # Panics
    /// When the slot or layer is outside the plan.
    #[must_use]
    pub fn key(&self, slot: usize, layer: usize) -> u64 {
        assert!(slot < self.slots && layer < self.c.layers as usize);
        self.kv_base
            + (layer * 2 * self.slots + slot) as u64
                * self.context as u64
                * u64::from(self.c.kv_width())
                * 2
    }

    /// Upstream: `text.zig:179  pub fn value`.
    ///
    /// # Panics
    /// When the slot or layer is outside the plan.
    #[must_use]
    pub fn value(&self, slot: usize, layer: usize) -> u64 {
        self.key(slot, layer)
            + self.slots as u64
                * self.context as u64
                * u64::from(self.c.kv_width())
                * 2
    }

    /// The host-side frame guard the device `forward` runs first (upstream
    /// `text.zig:258  Text.forward`).
    ///
    /// # Errors
    /// As [`validate`].
    pub fn forward(
        &self,
        ids: &[u32],
        spans: &[Span],
        images: &[ImageRows],
    ) -> Result<(), Error> {
        validate(&self.c, self.context, self.slots, ids, spans, images)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::SAMPLE;

    fn cfg() -> Config {
        Config::parse(SAMPLE.as_bytes()).unwrap()
    }

    /// Mirrors backend/hip/text_test.zig:10.
    #[test]
    fn lighton_hip_text_asymmetric_widths_and_physical_verification_slack_are_counted() {
        let c = cfg();
        assert_eq!(
            28 * 2 * 16400 * 1024 * 2,
            stream_bytes(&c, 16400).unwrap()
        );
        assert_eq!(stream_bytes(&c, 16401).unwrap_err(), Error::TextShape);
        assert_eq!(stream_bytes(&c, 0).unwrap_err(), Error::TextShape);
        let s = Scratch::init(&c, 16400).unwrap();
        assert_eq!(s.bytes, scratch_bytes(&c, 16400).unwrap());
        assert!(s.qraw + MAX_ROWS * 2048 * 2 <= s.kraw);
        assert!(s.kraw + MAX_ROWS * 1024 * 2 <= s.vraw);
        assert!(s.qwide + MAX_ROWS * 2048 * 4 <= s.awide);
        assert!(s.logits + MAX_ROWS * c.vocab as usize * 2 <= s.bytes);
        for v in [
            s.meta, s.inv, s.h, s.normed, s.branch, s.qraw, s.kraw, s.vraw, s.q, s.k, s.v,
            s.qwide, s.awide, s.attention, s.gate, s.up, s.act, s.logits, s.bytes,
        ] {
            assert_eq!(0, v % 256);
        }
    }

    /// Mirrors backend/hip/text_test.zig:26.
    #[test]
    fn lighton_hip_text_several_slots_share_one_validated_projection_frame() {
        let c = cfg();
        let ids = [1u32, 2, 3, 4, 5, 6, 7, 8];
        let spans = [
            Span {
                slot: 1,
                first: 0,
                rows: 3,
                committed: 512,
            },
            Span {
                slot: 0,
                first: 3,
                rows: 5,
                committed: 1200,
            },
        ];
        let images = [ImageRows {
            first: 1,
            rows: 2,
            features: 4096,
        }];
        validate(&c, 16400, 2, &ids, &spans, &images).unwrap();
        let crossing = [ImageRows {
            first: 2,
            rows: 2,
            features: 4096,
        }];
        assert_eq!(
            validate(&c, 16400, 2, &ids, &spans, &crossing).unwrap_err(),
            Error::ImageRows
        );
    }

    /// Mirrors backend/hip/text_test.zig:43.
    #[test]
    fn lighton_hip_text_malformed_spans_and_image_aliases_fail_before_device_access() {
        let c = cfg();
        let ids = [1u32, 2];
        let valid = [Span {
            slot: 0,
            first: 0,
            rows: 2,
            committed: 0,
        }];
        for bad in [
            Span {
                slot: 1,
                first: 0,
                rows: 2,
                committed: 0,
            },
            Span {
                slot: 0,
                first: 1,
                rows: 2,
                committed: 0,
            },
            Span {
                slot: 0,
                first: 0,
                rows: 0,
                committed: 0,
            },
            Span {
                slot: 0,
                first: 0,
                rows: 3,
                committed: 0,
            },
            Span {
                slot: 0,
                first: 0,
                rows: 2,
                committed: 16399,
            },
            Span {
                slot: 0,
                first: 0,
                rows: 2,
                committed: u32::MAX,
            },
        ] {
            assert_eq!(
                validate(&c, 16400, 1, &ids, &[bad], &[]).unwrap_err(),
                Error::TextShape
            );
        }
        let duplicate = [
            Span {
                slot: 0,
                first: 0,
                rows: 1,
                committed: 0,
            },
            Span {
                slot: 0,
                first: 1,
                rows: 1,
                committed: 1,
            },
        ];
        assert_eq!(
            validate(&c, 16400, 2, &ids, &duplicate, &[]).unwrap_err(),
            Error::DuplicateTextSlot
        );
        for bad in [
            ImageRows {
                first: 2,
                rows: 1,
                features: 4096,
            },
            ImageRows {
                first: 0,
                rows: 0,
                features: 4096,
            },
            ImageRows {
                first: 0,
                rows: 1,
                features: 0,
            },
            ImageRows {
                first: 0,
                rows: 1,
                features: 4098,
            },
        ] {
            assert_eq!(
                validate(&c, 16400, 1, &ids, &valid, &[bad]).unwrap_err(),
                Error::ImageRows
            );
        }
        let overlap = [
            ImageRows {
                first: 0,
                rows: 2,
                features: 4096,
            },
            ImageRows {
                first: 1,
                rows: 1,
                features: 8192,
            },
        ];
        assert_eq!(
            validate(&c, 16400, 1, &ids, &valid, &overlap).unwrap_err(),
            Error::ImageRows
        );
        let t = TextPlan {
            c,
            context: 16400,
            slots: 1,
            kv_base: 0,
        };
        assert_eq!(
            t.forward(&[1, c.vocab], &valid, &[]).unwrap_err(),
            Error::TextToken
        );
    }

    /// Mirrors backend/hip/text_test.zig:84.
    #[test]
    fn lighton_hip_text_cache_accessors_preserve_independent_slot_and_layer_head_strides() {
        let c = cfg();
        let t = TextPlan {
            c,
            context: 16400,
            slots: 3,
            kv_base: 4096,
        };
        let one: u64 = 16400 * 1024 * 2;
        assert_eq!(4096, t.key(0, 0));
        assert_eq!(4096 + one, t.key(1, 0));
        assert_eq!(4096 + 3 * one, t.value(0, 0));
        assert_eq!(4096 + 6 * one, t.key(0, 1));
        assert_eq!(4096 + 167 * one, t.value(2, 27));
    }
}
