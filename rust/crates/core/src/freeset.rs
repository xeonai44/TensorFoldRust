//! A set of free page indices, lowest first in O(log64 n): a bit a page,
//! then a bit a non-empty word a level up.
//!
//! Port of `zig/src/sessions/freeset.zig` (114 lines), in the shared crate
//! under ADR-044's fold-into-the-owner principle.

/// 64^6 pages: more than any pool.
const MAX_LEVELS: usize = 6;

/// An index that is not free.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NotFree;

impl std::fmt::Display for NotFree {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("not free")
    }
}

impl std::error::Error for NotFree {}

/// An index given back while it is still free.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DoubleFree;

impl std::fmt::Display for DoubleFree {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("double free")
    }
}

impl std::error::Error for DoubleFree {}

/// The free set: `levels[0]` holds a bit a page, `levels[k]` a bit a
/// non-empty word of `levels[k - 1]`.
///
/// Upstream: `freeset.zig:7  pub const FreeSet`.
pub struct FreeSet {
    levels: [Vec<u64>; MAX_LEVELS],
    depth: u8,
    n: u32,
    free: u32,
}

impl Default for FreeSet {
    fn default() -> FreeSet {
        FreeSet {
            levels: std::array::from_fn(|_| Vec::new()),
            depth: 0,
            n: 0,
            free: 0,
        }
    }
}

impl FreeSet {
    /// All of `0 .. n - 1` free.
    ///
    /// Upstream: `freeset.zig:15  pub fn init`.
    pub fn new(n: u32) -> FreeSet {
        let mut s = FreeSet {
            n,
            ..FreeSet::default()
        };
        let mut bits: usize = n.max(1) as usize;
        loop {
            let words = bits.div_ceil(64);
            s.levels[s.depth as usize] = vec![0u64; words];
            s.depth += 1;
            if words == 1 {
                break;
            }
            bits = words;
        }
        for i in 0..n {
            s.set_bit(i);
        }
        s.free = n;
        s
    }

    /// The free count.
    ///
    /// Upstream: `freeset.zig:37  pub fn count`.
    pub fn count(&self) -> u32 {
        self.free
    }

    /// Whether index `i` is free.
    ///
    /// Upstream: `freeset.zig:41  pub fn contains`.
    pub fn contains(&self, i: u32) -> bool {
        self.levels[0][i as usize / 64] & (1u64 << (i % 64)) != 0
    }

    /// The lowest free index, taken; none when nothing is free.
    ///
    /// Upstream: `freeset.zig:46  pub fn takeLowest`.
    pub fn take_lowest(&mut self) -> Option<u32> {
        if self.free == 0 {
            return None;
        }
        let mut idx: usize = 0;
        let mut lv = self.depth as usize;
        while lv > 0 {
            lv -= 1;
            let w = self.levels[lv][idx];
            idx = idx * 64 + w.trailing_zeros() as usize;
        }
        let i = idx as u32;
        self.clear_bit(i);
        self.free -= 1;
        Some(i)
    }

    /// Takes a given free index.
    ///
    /// Upstream: `freeset.zig:62  pub fn take`.
    ///
    /// # Errors
    /// [`NotFree`] when `i` is past the set or not free.
    pub fn take(&mut self, i: u32) -> Result<(), NotFree> {
        if i >= self.n || !self.contains(i) {
            return Err(NotFree);
        }
        self.clear_bit(i);
        self.free -= 1;
        Ok(())
    }

    /// Gives an index back.
    ///
    /// Upstream: `freeset.zig:69  pub fn give`.
    ///
    /// # Errors
    /// [`DoubleFree`] when `i` is past the set or already free.
    pub fn give(&mut self, i: u32) -> Result<(), DoubleFree> {
        if i >= self.n || self.contains(i) {
            return Err(DoubleFree);
        }
        self.set_bit(i);
        self.free += 1;
        Ok(())
    }

    fn set_bit(&mut self, i: u32) {
        let mut idx: usize = i as usize;
        for l in &mut self.levels[..self.depth as usize] {
            let was = l[idx / 64];
            l[idx / 64] = was | (1u64 << (idx % 64));
            // The word was non-empty: the levels above already say so.
            if was != 0 {
                return;
            }
            idx /= 64;
        }
    }

    fn clear_bit(&mut self, i: u32) {
        let mut idx: usize = i as usize;
        for l in &mut self.levels[..self.depth as usize] {
            l[idx / 64] &= !(1u64 << (idx % 64));
            // The word still has a free bit: the levels above stay set.
            if l[idx / 64] != 0 {
                return;
            }
            idx /= 64;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors freeset.zig:95: lowest first, give back, double free refused,
    /// across levels.
    #[test]
    fn lowest_first_give_back_and_double_free_across_levels() {
        // Three levels.
        let mut s = FreeSet::new(70_000);
        assert_eq!(s.depth, 3);
        for i in 0..5000u32 {
            assert_eq!(s.take_lowest(), Some(i));
        }
        s.give(4097).expect("give");
        s.give(17).expect("give");
        assert_eq!(s.give(17), Err(DoubleFree));
        assert_eq!(s.take_lowest(), Some(17));
        assert_eq!(s.take_lowest(), Some(4097));
        assert_eq!(s.take_lowest(), Some(5000));
        s.take(69_999).expect("take");
        assert_eq!(s.take(69_999), Err(NotFree));
        assert_eq!(s.count(), 70_000 - 5001 - 1);
        while s.take_lowest().is_some() {}
        assert_eq!(s.count(), 0);
        s.give(69_999).expect("give");
        assert_eq!(s.take_lowest(), Some(69_999));
    }
}
