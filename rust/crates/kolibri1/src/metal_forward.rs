//! Kolibri-1's Metal forward host helpers: the sliding ring size, the
//! window-held rewind predicate and the attention mask writer.
//!
//! Port of the host half of `zig/src/families/kolibri1/metal_forward.zig`
//! (`ringSize` `:15`, `windowHeld` `:330`, `Sliding` `:334`, `masks` `:338`
//! and its three inline walks `:336`, `:351`, `:367`). The Metal model,
//! encoders, pipelines, command buffers and forward arms need Metal and are
//! not part of this slice.

/// Keys a sliding layer's ring holds: a call's rows written before its first
/// row reads back its window, whole 64s.
///
/// Upstream: `metal_forward.zig:15  pub fn ringSize`.
#[must_use]
pub fn ring_size(rows: usize, window: usize) -> usize {
    rows.saturating_add(window).saturating_add(63) / 64 * 64
}

/// Whether a ring whose slots hold `held` (position + 1) still has every key
/// row `p`'s window reads before `p`.
///
/// Upstream: `metal_forward.zig:330  pub fn windowHeld`.
#[must_use]
pub fn window_held(held: &[u32], p: usize, window: usize) -> bool {
    let lo = (p + 1).saturating_sub(window);
    for x in lo..p {
        if held[x % held.len()] != (x as u32) + 1 {
            return false;
        }
    }
    true
}

/// A sliding layer's geometry: its window and ring.
///
/// Upstream: `metal_forward.zig:334  pub const Sliding`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Sliding {
    pub window: usize,
    pub ring: usize,
}

/// Row r at p sees slot s: full, position s <= p; sliding, the slot's latest
/// position q (mod ring) in `(p - window, p]`.
///
/// Upstream: `metal_forward.zig:338  pub fn masks`.
///
/// # Panics
/// When `out` is shorter than `n * keys`.
pub fn masks(out: &mut [u8], p0: usize, n: usize, keys: usize, sliding: Option<Sliding>) {
    let last = p0 + n - 1;
    for r in 0..n {
        let p = p0 + r;
        for s in 0..keys {
            let q: Option<usize> = if let Some(sl) = sliding {
                let age = (last + sl.ring - s) % sl.ring;
                if last >= age { Some(last - age) } else { None }
            } else {
                Some(s)
            };
            let seen = match q {
                Some(v) => {
                    v <= p
                        && match sliding {
                            Some(sl) => v + sl.window > p,
                            None => true,
                        }
                }
                None => false,
            };
            out[r * keys + s] = u8::from(seen);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `metal_forward.zig:336  test "Kolibri Metal masks: a sliding
    /// row sees exactly its window's slots across a ring wrap, a full row
    /// every key"`.
    #[test]
    fn kolibri_metal_masks_a_sliding_row_sees_exactly_its_windows_slots_across_a_ring_wrap_a_full_row_every_key()
     {
        let ring = 8;
        let mut out = [0u8; 3 * 8];
        masks(&mut out, 9, 3, ring, Some(Sliding { window: 4, ring })); // rows at 9, 10, 11 after writing slots 1, 2, 3
        assert_eq!(&out[0..8], &[1, 1, 0, 0, 0, 0, 1, 1]);
        assert_eq!(&out[16..24], &[1, 1, 1, 1, 0, 0, 0, 0]);
        let mut full = [0u8; 2 * 5];
        masks(&mut full, 3, 2, 5, None);
        assert_eq!(&full, &[1, 1, 1, 1, 0, 1, 1, 1, 1, 1]);
        let mut early = [0u8; 4];
        masks(&mut early, 0, 1, 4, Some(Sliding { window: 4, ring: 8 }));
        assert_eq!(&early, &[1, 0, 0, 0]);
    }

    /// Upstream: `metal_forward.zig:351  test "Kolibri Metal rewind:
    /// consecutive rewinds after a wrap are refused, the start of a context
    /// is not"`.
    #[test]
    fn kolibri_metal_rewind_consecutive_rewinds_after_a_wrap_are_refused_the_start_of_a_context_is_not()
     {
        let ring = 8;
        let window = 5;
        let mut held = [0u32; 8];
        for q in 0..10 {
            held[q % ring] = (q as u32) + 1;
        }
        assert!(window_held(&held, 10, window));
        assert!(window_held(&held, 8, window));
        assert!(window_held(&held, 6, window));
        assert!(!window_held(&held, 5, window));
        let mut fresh = [0u32; 8];
        for (q, slot) in fresh.iter_mut().take(3).enumerate() {
            *slot = (q as u32) + 1;
        }
        assert!(window_held(&fresh, 1, window));
        assert!(window_held(&fresh, 0, window));
        assert!(!window_held(&fresh, 4, window));
    }

    /// Upstream: `metal_forward.zig:367  test "Kolibri Metal ring: a call's
    /// rows and a window, whole 64s"`.
    #[test]
    fn kolibri_metal_ring_a_calls_rows_and_a_window_whole_64s() {
        assert_eq!(ring_size(16, 513), 576);
        assert!(ring_size(520, 513) >= 520 + 513);
    }
}
