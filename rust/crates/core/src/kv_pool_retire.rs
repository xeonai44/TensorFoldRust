//! A lease's page leaving mid-stream (C5, #2444 P4): a logical free now, the
//! page reused only after its readers.
//!
//! Port of `zig/src/core/kv_pool_retire.zig:5-38` (the retired record; the
//! pool's retire and settle follow with the pool).

/// A lease entry that names no page: retired, or below a resume's window;
/// every loop over a table skips it (kv_pool_retire.zig:5).
pub const NONE: u32 = u32::MAX;

/// A retired page's promise owed to its lease, granted when the forwards up to
/// `token` are done (kv_pool_retire.zig:8). The lease is its index in the
/// pool's leases (upstream holds the pointer; an index keeps the record
/// self-contained).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Credit {
    pub token: u64,
    pub lease: usize,
}

/// A pool's retired pages: each one's last reader, the readers done, pages
/// waiting on them, promises owed (kv_pool_retire.zig:11).
#[derive(Clone, Debug, Default)]
pub struct Retired {
    /// Last-reader tokens parallel to `marked`: only pages with retirement
    /// bookkeeping.
    pub tokens: Vec<u64>,
    pub marked: Vec<u32>,
    pub slots: std::collections::HashMap<u32, usize>,
    /// Every reader up to this token is done.
    pub settled: u64,
    /// Pages nobody holds whose readers are not done.
    pub pending: Vec<u32>,
    /// The promises owed, by lease.
    pub credits: Vec<Credit>,
}

impl Retired {
    /// The last-reader token of page `id`, or 0 when it has no retirement
    /// bookkeeping (kv_pool_retire.zig:21 token).
    pub fn token(&self, id: usize) -> u64 {
        let Some(i) = self.slots.get(&(id as u32)) else {
            return 0;
        };
        self.tokens[*i]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A marked page reports its token, an unmarked one zero
    /// (kv_pool_retire.zig:21).
    #[test]
    fn a_marked_page_reports_its_token() {
        let mut r = Retired::default();
        assert_eq!(r.token(7), 0);
        r.tokens.push(42);
        r.marked.push(7);
        r.slots.insert(7, 0);
        assert_eq!(r.token(7), 42);
        assert_eq!(r.token(8), 0);
        assert_eq!(NONE, u32::MAX);
        // a credit names its lease by index
        let credit = Credit { token: 9, lease: 2 };
        assert_eq!(credit.token, 9);
        assert_eq!(credit.lease, 2);
    }
}
