//! Checked per-stream device layout: shared KV prefixes and independent
//! recurrent, convolution and lexical frames.
//!
//! Port of `zig/src/families/qwen4/state_layout.zig` (76 lines): every
//! range reserved with checked arithmetic and 16-byte aligned.

use crate::config::{Config, Kind, MAX_LAYERS};

/// A reserved span (upstream state_layout.zig:4 Range).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Range {
    pub offset: usize,
    pub bytes: usize,
}

/// One layer's spans (upstream state_layout.zig:5 Layer).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Layer {
    pub conv: Range,
    pub recurrent: Range,
    pub ple: Range,
    pub key: Range,
    pub value: Range,
    pub index: Range,
    pub pooled: Range,
    pub history: Range,
}

/// The layout's refusals (upstream's error set).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayoutError {
    Qwen4StateCapacity,
    Qwen4Window,
    Overflow,
}

impl std::fmt::Display for LayoutError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            LayoutError::Qwen4StateCapacity => "Qwen4StateCapacity",
            LayoutError::Qwen4Window => "Qwen4Window",
            LayoutError::Overflow => "Overflow",
        })
    }
}

impl std::error::Error for LayoutError {}

/// Reserve `count` x `elem` bytes at the 16-aligned end of the span
/// (upstream state_layout.zig:15 reserve).
fn reserve(end: &mut usize, count: usize, elem: usize) -> Result<Range, LayoutError> {
    let bytes = count.checked_mul(elem).ok_or(LayoutError::Overflow)?;
    let start = end.checked_add(15).ok_or(LayoutError::Overflow)? & !15usize;
    *end = start.checked_add(bytes).ok_or(LayoutError::Overflow)?;
    Ok(Range {
        offset: start,
        bytes,
    })
}

fn product(values: &[usize]) -> Result<usize, LayoutError> {
    let mut out: usize = 1;
    for value in values {
        out = out.checked_mul(*value).ok_or(LayoutError::Overflow)?;
    }
    Ok(out)
}

/// The stream's whole layout (upstream state_layout.zig:28 Layout).
#[derive(Clone, Copy, Debug)]
pub struct Layout {
    pub layers: [Layer; MAX_LAYERS],
    pub count: usize,
    pub capacity: usize,
    pub state_bytes: usize,
    pub kv_bytes: usize,
    pub history_bytes: usize,
    pub ratio: usize,
}

impl Layout {
    /// Lay out a stream of `capacity` positions (at most the context)
    /// (upstream state_layout.zig:37 of).
    pub fn of(c: &Config, capacity: usize) -> Result<Layout, LayoutError> {
        if capacity == 0 || capacity > c.context {
            return Err(LayoutError::Qwen4StateCapacity);
        }
        let mut out = Layout {
            layers: [Layer::default(); MAX_LAYERS],
            count: c.layers,
            capacity,
            state_bytes: 0,
            kv_bytes: 0,
            history_bytes: 0,
            ratio: c.index_ratio,
        };
        for (i, layer) in out.layers[..c.layers].iter_mut().enumerate() {
            match c.kinds[i] {
                Kind::LinearAttention => {
                    // the config admits conv >= 2
                    layer.conv = reserve(
                        &mut out.state_bytes,
                        product(&[c.conv - 1, c.conv_width()])?,
                        2,
                    )?;
                    layer.recurrent = reserve(
                        &mut out.state_bytes,
                        product(&[c.value_heads, c.value_dim, c.key_dim])?,
                        4,
                    )?;
                }
                Kind::IndexedAttention => {
                    layer.key = reserve(
                        &mut out.kv_bytes,
                        product(&[capacity, c.kv_heads, c.head_dim])?,
                        2,
                    )?;
                    layer.value = reserve(
                        &mut out.kv_bytes,
                        product(&[capacity, c.kv_heads, c.head_dim])?,
                        2,
                    )?;
                    layer.index =
                        reserve(&mut out.kv_bytes, product(&[capacity, c.index_dim])?, 2)?;
                    layer.pooled = reserve(
                        &mut out.kv_bytes,
                        product(&[capacity.max(1) / c.index_ratio.max(1), c.index_dim])?,
                        2,
                    )?;
                }
            }
            if c.ple[i] {
                layer.ple = reserve(
                    &mut out.state_bytes,
                    product(&[c.ple_conv - 1, c.ngram, c.wide()])?,
                    2,
                )?;
                layer.history = reserve(&mut out.history_bytes, c.ngram - 1, 4)?;
            }
        }
        Ok(out)
    }

    /// KV beyond the prefix and an incomplete pooled block never become
    /// part of a kept prompt state (upstream state_layout.zig:58
    /// savedBytes).
    pub fn saved_bytes(&self, c: &Config, at: usize) -> Result<usize, LayoutError> {
        if at > self.capacity || c.layers != self.count {
            return Err(LayoutError::Qwen4StateCapacity);
        }
        let mut bytes = self
            .state_bytes
            .checked_add(self.history_bytes)
            .ok_or(LayoutError::Overflow)?;
        for layer in self.layers[..self.count].iter() {
            if layer.key.bytes == 0 {
                continue;
            }
            let keys = product(&[at, c.kv_heads, c.head_dim, 4])?;
            let raw = product(&[at, c.index_dim, 2])?;
            let pool = product(&[at / self.ratio, c.index_dim, 2])?;
            bytes = bytes
                .checked_add(
                    keys.checked_add(raw.checked_add(pool).ok_or(LayoutError::Overflow)?)
                        .ok_or(LayoutError::Overflow)?,
                )
                .ok_or(LayoutError::Overflow)?;
        }
        Ok(bytes)
    }

    /// The device bytes for a window of mutable frames plus its base and
    /// row snapshots (upstream state_layout.zig:71 deviceBytes).
    pub fn device_bytes(&self, window: usize) -> Result<usize, LayoutError> {
        if window == 0 || window > 128 {
            return Err(LayoutError::Qwen4Window);
        }
        // One mutable frame and base/row snapshots. KV storage is shared
        // only inside this stream.
        self.kv_bytes
            .checked_add(
                (window + 2)
                    .checked_mul(self.state_bytes)
                    .ok_or(LayoutError::Overflow)?,
            )
            .ok_or(LayoutError::Overflow)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fields::Problem;

    fn tiny() -> Config {
        crate::config::parse(
            include_bytes!("../tests/fixtures/tiny-dense.json"),
            &mut Problem::new(),
        )
        .expect("the fixture admits")
    }

    #[test]
    fn the_layout_reserves_aligned_spans_per_layer_kind() {
        // upstream state_layout_test.zig pins the spans and overlap; this walk pins the reserved fields
        let c = tiny();
        let l = Layout::of(&c, 8).unwrap();
        assert_eq!(l.count, 2);
        assert_eq!(l.ratio, c.index_ratio);
        // layer 0 is linear (conv + recurrent), layer 1 indexed (kv)
        let conv = l.layers[0].conv;
        assert_eq!(conv.offset, 0);
        assert_eq!(conv.bytes, (c.conv - 1) * c.conv_width() * 2);
        assert_eq!(l.layers[0].recurrent.offset, (conv.bytes + 15) & !15);
        assert_eq!(
            l.layers[0].recurrent.bytes,
            c.value_heads * c.value_dim * c.key_dim * 4
        );
        assert_eq!(l.layers[1].key.offset, 0);
        assert_eq!(l.layers[1].key.bytes, 8 * c.kv_heads * c.head_dim * 2);
        assert_eq!(l.layers[1].value.offset, l.layers[1].key.bytes);
        assert_eq!(
            l.layers[1].pooled.bytes,
            (8 / c.index_ratio).max(1) * c.index_dim * 2
        );
        // the PLE layer's frame and history
        assert!(l.layers[0].ple.bytes > 0 && l.layers[0].history.bytes > 0);
        assert_eq!(l.layers[1].ple.bytes, 0);
    }

    #[test]
    fn the_capacity_saved_and_device_gates() {
        let c = tiny();
        assert_eq!(
            Layout::of(&c, 0).err(),
            Some(LayoutError::Qwen4StateCapacity)
        );
        assert_eq!(
            Layout::of(&c, c.context + 1).err(),
            Some(LayoutError::Qwen4StateCapacity)
        );
        let l = Layout::of(&c, 8).unwrap();
        assert!(l.saved_bytes(&c, 8).unwrap() >= l.state_bytes + l.history_bytes);
        assert_eq!(
            l.saved_bytes(&c, 9).err(),
            Some(LayoutError::Qwen4StateCapacity)
        );
        assert_eq!(l.device_bytes(0).err(), Some(LayoutError::Qwen4Window));
        assert_eq!(l.device_bytes(129).err(), Some(LayoutError::Qwen4Window));
        assert_eq!(l.device_bytes(4).unwrap(), l.kv_bytes + 6 * l.state_bytes);
    }

    /// Mirrors `state_layout_test.zig:4  test "Qwen4 state layout: every persistent component and speculative row is counted without overlap"`.
    #[test]
    fn state_layout_counts_every_component_and_speculative_row_without_overlap() {
        let c = tiny();
        let l = Layout::of(&c, 32).unwrap();
        assert_eq!(l.layers[0].conv.bytes, 96);
        assert_eq!(l.layers[0].recurrent.bytes, 128);
        assert!(l.layers[0].ple.bytes > 0);
        assert_eq!(l.layers[0].key.bytes, 0);
        assert_eq!(l.layers[1].conv.bytes, 0);
        assert_eq!(l.layers[1].key.bytes, 512);
        assert_eq!(l.device_bytes(4).unwrap(), l.kv_bytes + 6 * l.state_bytes);
        for at in 0..32 {
            let before = l.saved_bytes(&c, at).unwrap();
            let after = l.saved_bytes(&c, at + 1).unwrap();
            let ordinary = (2 * c.kv_heads * c.head_dim + c.index_dim) * 2;
            let pooled = if (at + 1) % c.index_ratio == 0 {
                c.index_dim * 2
            } else {
                0
            };
            assert_eq!(after - before, ordinary + pooled);
        }
        assert_eq!(
            Layout::of(&c, 65).err(),
            Some(LayoutError::Qwen4StateCapacity)
        );
        assert_eq!(l.device_bytes(0).err(), Some(LayoutError::Qwen4Window));
        assert_eq!(
            l.saved_bytes(&c, 33).err(),
            Some(LayoutError::Qwen4StateCapacity)
        );
        for layer in &l.layers[..c.layers] {
            let state = [layer.conv, layer.recurrent, layer.ple];
            let kv = [layer.key, layer.value, layer.index, layer.pooled];
            for ranges in [&state[..], &kv[..]] {
                for (i, x) in ranges.iter().enumerate() {
                    for y in &ranges[i + 1..] {
                        if x.bytes == 0 || y.bytes == 0 {
                            continue;
                        }
                        assert!(
                            x.offset + x.bytes <= y.offset || y.offset + y.bytes <= x.offset,
                            "spans overlap: {x:?} {y:?}"
                        );
                    }
                }
            }
        }
    }
}
