//! Milliseconds by an integer key (rows or drafts): the int -> float dicts the
//! depth rule reads in Python.
//!
//! Port of `zig/src/core/lanes/table.zig`.

/// A table of `f64` slots keyed by small non-negative integers (rows, drafts).
///
/// Upstream: `table.zig:5  pub const Table = struct { slots: []?f64 }`.
#[derive(Clone, Debug, Default)]
pub struct Table {
    slots: Vec<Option<f64>>,
}

impl Table {
    pub fn new() -> Table {
        Table::default()
    }

    /// An empty table with room for `n` keys before its first allocation.
    #[must_use]
    pub fn with_capacity(n: usize) -> Table {
        Table {
            slots: Vec::with_capacity(n),
        }
    }

    /// Upstream: `get`.
    pub fn get(&self, key: i64) -> Option<f64> {
        if key < 0 || key as usize >= self.slots.len() {
            return None;
        }
        self.slots[key as usize]
    }

    /// Set `key` (growing the table): keys are small non-negative ints.
    /// Upstream: `put`.
    pub fn put(&mut self, key: i64, value: f64) {
        debug_assert!(key >= 0);
        let at = key as usize;
        if at >= self.slots.len() {
            self.slots.resize(at + 1, None);
        }
        self.slots[at] = Some(value);
    }

    /// Python's `not costs`: no key set. Upstream: `empty`.
    pub fn is_empty(&self) -> bool {
        self.slots.iter().all(|slot| slot.is_none())
    }

    /// The slots in key order, for the trail's table listing.
    pub fn slots(&self) -> &[Option<f64>] {
        &self.slots
    }

    /// A table cloning `slots` (the kept calibration's duplicated slots).
    pub fn from_slots(slots: Vec<Option<f64>>) -> Table {
        Table { slots }
    }

    /// The slot count (the table's reported extent, nulls included).
    pub fn len(&self) -> usize {
        self.slots.len()
    }

    /// Clear an existing slot, false when the table does not reach it.
    pub fn clear_slot(&mut self, index: usize) -> bool {
        match self.slots.get_mut(index) {
            Some(slot) => {
                *slot = None;
                true
            }
            None => false,
        }
    }

    /// Overwrite an existing slot, false when the table does not reach it.
    pub fn set_slot(&mut self, index: usize, value: f64) -> bool {
        match self.slots.get_mut(index) {
            Some(slot) => {
                *slot = Some(value);
                true
            }
            None => false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors table.zig:37 "table get and put".
    #[test]
    fn table_get_and_put() {
        let mut t = Table::new();
        assert!(t.is_empty());
        t.put(3, 1.5);
        assert_eq!(t.get(3), Some(1.5));
        assert_eq!(t.get(2), None);
        assert_eq!(t.get(-1), None);
        assert!(!t.is_empty());
    }
}
