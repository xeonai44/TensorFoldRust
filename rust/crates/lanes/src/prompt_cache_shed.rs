//! Memory pressure's shedding: kept states leave, least valuable first, until
//! the store holds no more than a watermark.
//!
//! Port of `zig/src/core/prompt_cache_shed.zig` (18 lines).

use crate::prompt_cache::{Snapshots, Store};

/// One unborrowed state leaves while the store holds past `mark`; spare past
/// it too.
///
/// Upstream: `prompt_cache_shed.zig:5  pub fn shed`.
pub fn shed<F: Snapshots>(s: &mut Store<F>, mark: u64) -> bool {
    s.collect_expired();
    let mut went = false;
    if s.held > mark {
        if let Some(i) = s.victim_but(None, &[], 0) {
            s.entries[i].removed_as = crate::prompt_cache_miss::Reason::Shed;
            s.entries[i].gone = crate::why::Reason::Shed;
            s.remove(i);
            s.counts.evicted += 1;
            went = true;
        }
    }
    let room = mark.saturating_sub(s.held);
    if s.spare() > room {
        s.family_mut().trim(room);
    }
    went
}
