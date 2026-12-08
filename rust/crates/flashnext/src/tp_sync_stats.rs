//! Optional host-wall timing of successful handoffs, separate from GPU
//! timestamps and served token rates.
//!
//! Port of `zig/src/families/flashnext/tp_sync_stats.zig` (56 lines).

/// The handoff stages.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Exchange,
    Reduce,
    Pick,
    Send,
    Wait,
}

/// The clock the timing reads (upstream's `Clock.now`).
pub trait Clock {
    fn now() -> Option<u64>;
}

/// One handoff's wall spans (upstream tp_sync_stats.zig:5 Span).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Span {
    pub last: Option<u64>,
    pub ns: [u64; 4],
}

impl Span {
    /// Start timing when enabled (upstream's `begin`).
    pub fn begin<C: Clock>(enabled: bool) -> Span {
        Span {
            last: if enabled { C::now() } else { None },
            ns: [0; 4],
        }
    }

    /// Mark a stage; a backwards clock abandons the span (upstream's
    /// `mark`).
    pub fn mark<C: Clock>(&mut self, stage: usize) {
        let Some(last) = self.last else {
            return;
        };
        let Some(next) = C::now() else {
            self.last = None;
            return;
        };
        if next < last {
            self.last = None;
            return;
        }
        self.ns[stage] = next - last;
        self.last = Some(next);
    }
}

/// One kind's totals (upstream tp_sync_stats.zig:31 Bucket).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Bucket {
    pub calls: u64,
    pub ns: [u64; 4],
    pub max_ns: u64,
}

/// Every kind's totals (upstream tp_sync_stats.zig:32 Stats).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stats {
    pub calls: u64,
    pub kinds: [Bucket; 5],
}

impl Stats {
    /// Count one finished span, saturating.
    pub fn record(&mut self, kind: Kind, span: Span) {
        if span.last.is_none() {
            return;
        }
        self.calls = self.calls.saturating_add(1);
        let at = match kind {
            Kind::Exchange => 0,
            Kind::Reduce => 1,
            Kind::Pick => 2,
            Kind::Send => 3,
            Kind::Wait => 4,
        };
        let b = &mut self.kinds[at];
        b.calls = b.calls.saturating_add(1);
        let mut total: u64 = 0;
        for (ns, slot) in span.ns.iter().zip(b.ns.iter_mut()) {
            *slot = slot.saturating_add(*ns);
            total = total.saturating_add(*ns);
        }
        b.max_ns = b.max_ns.max(total);
    }

    /// A periodic report (every 4096 calls) of the mean and worst
    /// microseconds (upstream tp_sync_stats.zig:46 report).
    pub fn report(&self, rank: u32) {
        if self.calls == 0 || self.calls % 4096 != 0 {
            return;
        }
        for (k, b) in self.kinds.iter().enumerate() {
            if b.calls == 0 {
                continue;
            }
            let us: Vec<f64> = b
                .ns
                .iter()
                .map(|ns| *ns as f64 / b.calls as f64 / 1000.0)
                .collect();
            let kind = ["exchange", "reduce", "pick", "send", "wait"][k];
            eprintln!(
                "TP host sync rank{rank} {kind} n={} mean_us producer={:.3} relay_flush={:.3} peer={:.3} resume={:.3} max_us={:.3}",
                b.calls, us[0], us[1], us[2], us[3], b.max_ns as f64 / 1000.0
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    #[test]
    fn a_span_records_its_stages_only_on_a_forward_clock() {
        thread_local! {
            static NOW: Cell<u64> = const { Cell::new(10) };
        }
        struct C;
        impl Clock for C {
            fn now() -> Option<u64> {
                NOW.with(|n| {
                    let v = n.get();
                    n.set(v + 5);
                    Some(v)
                })
            }
        }
        let mut s = Span::begin::<C>(true);
        assert_eq!(s.last, Some(10));
        s.mark::<C>(0);
        assert_eq!(s.ns[0], 5);
        assert_eq!(s.last, Some(15));
        // a disabled span never starts
        let mut off = Span::begin::<C>(false);
        off.mark::<C>(0);
        assert_eq!(off.ns[0], 0);
        // the stats count and saturate
        let mut stats = Stats::default();
        stats.record(Kind::Send, s);
        assert_eq!(stats.calls, 1);
        assert_eq!(stats.kinds[3].calls, 1);
        assert_eq!(stats.kinds[3].max_ns, 5);
        // an abandoned span is not counted
        let dead = Span { last: None, ..Span::default() };
        stats.record(Kind::Pick, dead);
        assert_eq!(stats.calls, 1);
    }
}
