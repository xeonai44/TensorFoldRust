//! Prompt firing receipts: existing forwards supply activations; cached
//! prefixes retain their union.
//!
//! Port of `zig/src/core/lanes/pocket_usage.zig` (141 lines).

/// The firing floor: a magnitude above it fires.
pub const ACTIVATION_FLOOR: f32 = 1e-4;
/// The layers a mask holds.
pub const MAX_LAYERS: usize = 256;

/// The usage refusals (upstream's set).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UsageError {
    UsageGeometry,
    UsageRows,
}

impl std::fmt::Display for UsageError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            UsageError::UsageGeometry => "UsageGeometry",
            UsageError::UsageRows => "UsageRows",
        })
    }
}

impl std::error::Error for UsageError {}

/// Whether observing runs: only when both learning and forgetting do.
pub fn enabled(learning: bool, forgetting: bool) -> bool {
    learning && forgetting
}

/// Observe only in the legacy-pocket branch that has a consuming usage
/// observer (upstream pocket_usage.zig:11 backendEnabled).
pub fn backend_enabled(learning: bool, forgetting: bool, legacy: bool) -> bool {
    enabled(learning, forgetting) && legacy
}

/// The fired neurons a layer (64 bits) with a completeness mark
/// (upstream pocket_usage.zig:14 Masks).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Masks {
    pub bits: [u64; MAX_LAYERS],
    pub complete: bool,
}

impl Default for Masks {
    fn default() -> Masks {
        Masks {
            bits: [0; MAX_LAYERS],
            complete: true,
        }
    }
}

impl Masks {
    /// Merge another mask in (both must be complete for the union to be).
    pub fn merge(&mut self, b: Masks) {
        self.complete = self.complete && b.complete;
        for (x, y) in self.bits.iter_mut().zip(b.bits) {
            *x |= y;
        }
    }

    /// Whether the neuron fired in the layer.
    pub fn has(&self, layer: usize, neuron: usize) -> bool {
        layer < MAX_LAYERS && neuron < 64 && self.bits[layer] & (1u64 << neuron) != 0
    }
}

/// Whether a value fires: finite and above the floor in magnitude
/// (upstream pocket_usage.zig:27 fires).
pub fn fires(x: f32) -> bool {
    x.is_finite() && x.abs() > ACTIVATION_FLOOR
}

/// Accumulate a Metal chunk without shifting outside the audited
/// 64-neuron mask (upstream pocket_usage.zig:32 products).
pub fn products(mask: &mut Masks, layer: usize, width: usize, acts: &[f32]) {
    if layer >= MAX_LAYERS
        || width > 64
        || (width == 0 && !acts.is_empty())
        || (width != 0 && acts.len() % width != 0)
    {
        mask.complete = false;
        return;
    }
    for (at, x) in acts.iter().enumerate() {
        if !x.is_finite() {
            mask.complete = false;
        }
        if fires(*x) && width > 0 {
            mask.bits[layer] |= 1u64 << (at % width);
        }
    }
}

/// The consumer of a completed request's mask (upstream pocket_usage.zig:46
/// Observer; the fn pointer + ctx become the trait).
pub trait Observer {
    fn done(&mut self, masks: Option<Masks>);
}

/// A chunk's row masks let an interior cache mark keep precisely its
/// prefix, never later rows (upstream pocket_usage.zig:52 Capture).
pub struct Capture {
    pub layers: usize,
    pub capacity: usize,
    pub rows: usize,
    pub at: usize,
    pub base: Masks,
    pub values: Vec<u64>,
}

impl Capture {
    /// The capture for `layers` (at most 256) over `capacity` rows
    /// (upstream pocket_usage.zig:61 init).
    pub fn init(layers: usize, capacity: usize) -> Result<Capture, UsageError> {
        if layers > MAX_LAYERS {
            return Err(UsageError::UsageGeometry);
        }
        let values = vec![
            0u64;
            layers.checked_mul(capacity).ok_or(UsageError::UsageGeometry)?
        ];
        Ok(Capture {
            layers,
            capacity,
            rows: 0,
            at: 0,
            base: Masks::default(),
            values,
        })
    }

    /// Open a chunk at `at` over `rows`, its base the union through `at`
    /// (upstream pocket_usage.zig:68 start).
    pub fn start(&mut self, at: usize, rows: usize) -> Result<(), UsageError> {
        if rows > self.capacity || at != self.at + self.rows {
            return Err(UsageError::UsageRows);
        }
        self.base = self.through(at)?;
        self.at = at;
        self.rows = rows;
        self.values.fill(0);
        Ok(())
    }

    /// Record one layer's activations (a row stride) into the chunk's
    /// masks (upstream pocket_usage.zig:75 layer).
    pub fn layer(
        &mut self,
        index: usize,
        acts: &[f32],
        width: usize,
        stride: usize,
    ) -> Result<(), UsageError> {
        if index >= self.layers
            || width > 64
            || stride < width
            || acts.len() < self.rows * stride
        {
            return Err(UsageError::UsageGeometry);
        }
        for r in 0..self.rows {
            for n in 0..width {
                let x = acts[r * stride + n];
                if !x.is_finite() {
                    self.base.complete = false;
                }
                if fires(x) {
                    self.values[index * self.capacity + r] |= 1u64 << n;
                }
            }
        }
        Ok(())
    }

    /// The mask through `at` (the base plus every row before it)
    /// (upstream pocket_usage.zig:83 through).
    pub fn through(&self, at: usize) -> Result<Masks, UsageError> {
        if at < self.at || at - self.at > self.rows {
            return Err(UsageError::UsageRows);
        }
        let mut out = self.base;
        for l in 0..self.layers {
            for r in 0..at - self.at {
                out.bits[l] |= self.values[l * self.capacity + r];
            }
        }
        Ok(out)
    }

    /// Restore a saved base (None: incomplete) at a position
    /// (upstream pocket_usage.zig:91 restore).
    pub fn restore(&mut self, at: usize, saved: Option<Masks>) {
        self.base = saved.unwrap_or(Masks {
            complete: false,
            ..Masks::default()
        });
        self.at = at;
        self.rows = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strict_audit_floor_negative_firing_interior_marks_and_restored_prefixes() {
        // upstream pocket_usage.zig:98's test
        assert!(!fires(ACTIVATION_FLOOR));
        assert!(fires(-2.0 * ACTIVATION_FLOOR));
        let mut c = Capture::init(3, 4).unwrap();
        c.start(0, 3).unwrap();
        c.layer(2, &[0.0, 0.0, 1.0, 0.0, 0.0, 2.0], 2, 2).unwrap();
        let first = c.through(1).unwrap();
        assert!(!first.has(2, 0));
        let mid = c.through(2).unwrap();
        assert!(mid.has(2, 0));
        assert!(!mid.has(2, 1));
        let all = c.through(3).unwrap();
        assert!(all.has(2, 1));
        c.restore(2, Some(mid));
        c.start(2, 1).unwrap();
        c.layer(1, &[-1.0, 0.0], 2, 2).unwrap();
        let next = c.through(3).unwrap();
        assert!(next.has(1, 0) && next.has(2, 0) && !next.has(2, 1));
        c.restore(2, None);
        assert!(!c.through(2).unwrap().complete);
    }

    #[test]
    fn metal_products_at_64_65_and_128_neurons_never_shift_outside_the_mask() {
        // upstream pocket_usage.zig:122's test
        let mut mask = Masks::default();
        let mut edge = [0f32; 128];
        edge[63] = 1.0;
        products(&mut mask, 2, 64, &edge);
        assert!(mask.complete && mask.has(2, 63));
        for width in [65usize, 128] {
            mask = Masks::default();
            let wide = [1f32; 256];
            products(&mut mask, 2, width, &wide[..2 * width]);
            assert!(!mask.complete);
            assert_eq!(mask.bits[2], 0);
        }
        mask = Masks::default();
        products(&mut mask, MAX_LAYERS, 1, &[1.0]);
        assert!(!mask.complete);
        mask = Masks::default();
        products(&mut mask, 0, 0, &[]);
        assert!(mask.complete);
        // a non-finite activation marks the mask incomplete but still audits the rest
        mask = Masks::default();
        products(&mut mask, 0, 2, &[f32::NAN, 1.0]);
        assert!(!mask.complete);
        assert!(mask.has(0, 1));
    }
}
