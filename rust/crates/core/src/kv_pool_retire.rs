//! A lease's page leaving mid-stream (C5, #2444 P4): a logical free now, the
//! page reused only after its readers.
//!
//! Port of `zig/src/core/kv_pool_retire.zig` (158 lines).

use crate::kv_pool::{Lease, LaneMemory, Pool};

/// A lease entry that names no page: retired, or below a resume's window;
/// every loop over a table skips it (kv_pool_retire.zig:5).
pub const NONE: u32 = u32::MAX;

/// A retired page's promise owed to its lease, granted when the forwards up to
/// `token` are done (kv_pool_retire.zig:8). The lease is the pointer upstream
/// holds: its owner keeps it alive until [`forget`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Credit {
    pub token: u64,
    pub lease: *mut Lease,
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
    /// bookkeeping (kv_pool_retire.zig:21).
    pub fn token(&self, id: usize) -> u64 {
        let Some(i) = self.slots.get(&(id as u32)) else {
            return 0;
        };
        self.tokens[*i]
    }
}

/// Lease entry `i` leaves; its page stays unused until [`settle`] passes
/// `token` (the last forward that may read it) (kv_pool_retire.zig:40).
///
/// # Panics
/// When the entry was retired already.
pub fn retire(p: &mut Pool, l: &mut Lease, i: usize, token: u64) {
    let id = l.ids[i];
    assert_ne!(id, NONE, "kv pool: lease entry {i} retired twice");
    {
        let r = &mut p.retired;
        let index = match r.slots.get(&id).copied() {
            Some(index) => index,
            None => {
                let index = r.marked.len();
                r.marked.push(id);
                r.tokens.push(0);
                r.slots.insert(id, index);
                index
            }
        };
        let reader = &mut r.tokens[index];
        *reader = (*reader).max(token);
    }
    l.ids[i] = NONE;
    p.unlease(id);
    p.retired.credits.push(Credit {
        token,
        lease: l as *mut Lease,
    });
}

/// Whether page `id` carries a retired page's token: not free to take, even
/// when nobody holds it (kv_pool_retire.zig:65).
pub fn held(p: &Pool, id: usize) -> bool {
    p.retired.token(id) != 0
}

/// Whether any page of `[start, start + k)` carries a token
/// (kv_pool_retire.zig:70).
pub fn any_held(p: &Pool, start: usize, k: usize) -> bool {
    if p.retired.marked.is_empty() {
        return false;
    }
    (start..start + k).any(|i| p.retired.token(i) != 0)
}

/// No page waits on its readers and no promise is owed
/// (kv_pool_retire.zig:77).
pub fn idle(p: &Pool) -> bool {
    p.retired.pending.is_empty() && p.retired.credits.is_empty()
}

/// A page nobody holds: free when its readers are done, else pending until
/// [`settle`] passes its token (kv_pool_retire.zig:82).
pub fn free_or_pend(p: &mut Pool, id: u32) {
    if p.retired.token(id as usize) > p.retired.settled {
        p.retired.pending.push(id);
        return;
    }
    clear(p, id);
    p.page_freed(id);
    p.free[p.nfree] = id;
    p.nfree += 1;
}

/// The forwards up to `token` are done: pages they read become free, then
/// each retired page's promise goes back (kv_pool_retire.zig:92).
///
/// # Errors
/// The promise's refusal when the granted pages do not fit.
pub fn settle(p: &mut Pool, token: u64) -> Result<(), LaneMemory> {
    p.enter();
    let out = settle_inner(p, token);
    p.leave();
    out
}

fn settle_inner(p: &mut Pool, token: u64) -> Result<(), LaneMemory> {
    p.retired.settled = p.retired.settled.max(token);
    let pending = std::mem::take(&mut p.retired.pending);
    for id in pending {
        if p.retired.token(id as usize) > p.retired.settled {
            p.retired.pending.push(id);
        } else {
            clear(p, id);
            p.page_freed(id);
            p.free[p.nfree] = id;
            p.nfree += 1;
        }
    }
    // a granted promise may reclaim, which may free more pages: walk afresh
    while let Some(c) = first_due(p) {
        // SAFETY: the lease outlives its credit: its owner keeps it until
        // `forget` drops the credit (kv_pool_retire.zig's pointer contract).
        let lease = unsafe { &mut *p.retired.credits[c].lease };
        p.promise(lease, 1)?;
        p.retired.credits.remove(c);
    }
    Ok(())
}

fn clear(p: &mut Pool, id: u32) {
    if p.retired.token(id as usize) == 0 {
        return;
    }
    let i = p
        .retired
        .slots
        .remove(&id)
        .expect("a token means a slot");
    p.retired.tokens.swap_remove(i);
    p.retired.marked.swap_remove(i);
    if i < p.retired.marked.len() {
        let key = p.retired.marked[i];
        p.retired.slots.insert(key, i);
    }
}

/// Pages the store alone holds whose readers are not done: reclaiming them
/// frees nothing until `settle` (kv_pool_retire.zig:126).
pub fn waiting(p: &Pool) -> usize {
    let mut n = 0;
    for (id, reader) in p.retired.marked.iter().zip(&p.retired.tokens) {
        if *reader > p.retired.settled
            && p.refs[*id as usize] == 1
            && p.leased[*id as usize] == 0
        {
            n += 1;
        }
    }
    n
}

fn first_due(p: &Pool) -> Option<usize> {
    p.retired
        .credits
        .iter()
        .position(|c| c.token <= p.retired.settled)
}

/// `n` entries naming no page at the end of `l`'s table
/// (kv_pool_retire.zig:140).
pub fn skip(l: &mut Lease, n: usize) {
    l.ids.extend(std::iter::repeat_n(NONE, n));
}

/// `l` ended: the promises still owed to it are dropped
/// (kv_pool_retire.zig:145).
pub fn forget(p: &mut Pool, l: &Lease) {
    let me = std::ptr::from_ref(l).cast_mut();
    p.retired.credits.retain(|c| c.lease != me);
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
        // a credit names its lease
        let mut lease = Lease::default();
        let credit = Credit {
            token: 9,
            lease: &mut lease,
        };
        assert_eq!(credit.token, 9);
        assert_eq!(unsafe { (*credit.lease).promised }, 0);
    }
}
