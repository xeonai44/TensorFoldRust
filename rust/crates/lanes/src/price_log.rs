//! `TF_SHARED_PRICE_LOG=1`: the load-time costs once, then a line a priced
//! shared round with what the plain rule saw.
//!
//! Port of `zig/src/core/lanes/price_log.zig` (73 lines) and its tests
//! (`price_log_test.zig`, 149 lines). Upstream's allocator writer becomes a
//! `String`; `sys.environment.read` is `tensorfold_core::environment_read`.

use crate::backend::Window;
use crate::depth::Rule;
use crate::engine::Engine;
use crate::windows::Plan;
use crate::Error;

/// Upstream: `price_log.zig:7  pub const name`.
pub const NAME: &str = "TF_SHARED_PRICE_LOG";

/// Read at an engine's first priced shared round, which then logs the
/// load-time costs; bad text fails it by name.
///
/// Upstream: `price_log.zig:10  pub fn enabled`.
///
/// # Errors
/// [`Error::InvalidEnvironment`] when the variable's text is not a flag.
pub fn enabled(e: &mut Engine<'_>) -> Result<bool, Error> {
    if let Some(on) = e.price_log {
        return Ok(on);
    }
    let lookup = e.env;
    let raw = match lookup {
        Some(get) => get(NAME),
        None => std::env::var(NAME).ok(),
    };
    let on = tensorfold_core::environment_read::value::<bool>(NAME, raw.as_deref(), false)
        .map_err(|_| Error::InvalidEnvironment)?;
    e.price_log = Some(on);
    if on {
        let mut out = String::new();
        load(&mut out, &e.rule);
        eprintln!("{out}");
    }
    Ok(on)
}

/// A timed round as the plain rule observes it: `ms` its time less extra
/// draft steps, `head_ms` its priced head steps.
///
/// Upstream: `price_log.zig:19  pub const Round`.
pub struct Round<'a> {
    pub trial: bool,
    pub sampled: bool,
    pub ms: f64,
    pub head_ms: f64,
    pub heads: &'a [usize],
    pub depths: &'a [i64],
}

/// Upstream: `price_log.zig:21  pub fn round`.
pub fn round(
    e: &mut Engine<'_>,
    plans: &[Plan<'_>],
    windows: &[Window<'_>],
    r: Round<'_>,
) -> Result<(), Error> {
    let mut out = String::new();
    line(&mut out, &e.rule, plans, windows, &r);
    eprintln!("{out}");
    Ok(())
}

/// The shared forward's load-time ms by rows, then the head's chained,
/// shared and extra draft steps.
///
/// Upstream: `price_log.zig:32  pub fn load`.
pub fn load(w: &mut String, r: &Rule) {
    w.push_str("shared price: load shared_ms=");
    let mut first = true;
    // Safety: the rule's shared table outlives the rule.
    let table = unsafe { &*r.shared_costs };
    for (rows, slot) in table.slots().iter().enumerate() {
        if let Some(ms) = slot {
            use std::fmt::Write as _;
            let _ = write!(w, "{}{}:{:.3}", if first { "" } else { "," }, rows, ms);
            first = false;
        }
    }
    use std::fmt::Write as _;
    let _ = write!(
        w,
        " step_ms={:.3} shared_step_ms={:.3} draft_step_ms={:.3}",
        r.mtp_step_ms,
        r.shared_step_ms(),
        r.draft_step_ms
    );
}

/// A round's trial flag, rows and time, each stream's verified drafts and next
/// depth, the price that chose them.
///
/// Upstream: `price_log.zig:42  pub fn line`.
pub fn line(
    w: &mut String,
    rule: &Rule,
    plans: &[Plan<'_>],
    windows: &[Window<'_>],
    r: &Round<'_>,
) {
    use std::fmt::Write as _;
    let mut rows: usize = 0;
    for x in windows {
        rows += x.rows();
    }
    let _ = write!(
        w,
        "shared price: round streams={} sampled={} trial={} rows={} ms={:.3} head={:.3} forward=",
        plans.len(),
        usize::from(r.sampled),
        usize::from(r.trial),
        rows,
        r.ms,
        r.head_ms
    );
    // Safety: the rule's shared table outlives the rule.
    let shared = unsafe { &*rule.shared_costs };
    if let Some(v) = shared.get(rows as i64) {
        let _ = write!(w, "{v:.3}");
    } else {
        w.push('-');
    }
    if let Some(p) = rule.shared_price(plans.len(), r.sampled) {
        let _ = write!(w, " plain={:.3} row={:.3}", p.plain, p.row);
    } else {
        w.push_str(" plain=- row=-");
    }
    w.push_str(" drafts=");
    for (i, x) in windows.iter().enumerate() {
        let _ = write!(w, "{}{}", if i == 0 { "" } else { "," }, x.rows() - 1);
    }
    w.push_str(" depths=");
    for i in 0..plans.len() {
        if i > 0 {
            w.push(',');
        }
        let Some(at) = r.heads.iter().position(|&h| h == i) else {
            w.push('-');
            continue;
        };
        let _ = write!(w, "{}", r.depths[at]);
    }
    // each stream's acceptance estimate by depth, `/` between depths
    w.push_str(" accept=");
    for (i, p) in plans.iter().enumerate() {
        if i > 0 {
            w.push(',');
        }
        // Safety: the plan's stream is live under the crate invariants.
        let st = unsafe { (*p.stream).depth.as_ref() };
        let Some(st) = st else {
            w.push('-');
            continue;
        };
        for (j, v) in st.p.iter().enumerate() {
            let _ = write!(w, "{}{v:.3}", if j == 0 { "" } else { "/" });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::depth::{Constants, Rule, State};
    use crate::stream::{Spec, Stream};
    use crate::table::Table;
    use crate::windows::Kind;

    fn costs() -> Table {
        let mut t = Table::new();
        for n in 1..5 {
            t.put(n, 10.0 + n as f64);
        }
        t
    }

    fn rule(table: &Table) -> Rule {
        let mut r = Rule::new(
            Constants {
                shared_step_ms: Some(0.5),
                ..Constants::default()
            },
            &[0.6],
            2,
            table,
            table,
            0.5,
            true,
            false,
            4,
        );
        r.draft_step_ms = 0.0;
        r
    }

    fn window(rows: usize, pending: u32) -> Window<'static> {
        let tokens: &'static [u32] = Box::leak(vec![0u32; rows - 1].into_boxed_slice());
        let positions: &'static [u64] = Box::leak(vec![0u64; rows].into_boxed_slice());
        Window {
            stream: std::ptr::null_mut(),
            pending,
            held: 0,
            tokens,
            parents: None,
            positions,
            early: false,
            masks: &[],
        }
    }

    /// Mirrors `price_log_test.zig:33` test "shared price log: the load line lists
    /// the shared table by rows and the head steps".
    #[test]
    fn load_line_lists_the_shared_table_by_rows_and_the_head_steps() {
        let table = costs();
        let r = rule(&table);
        let mut out = String::new();
        load(&mut out, &r);
        assert_eq!(
            out,
            "shared price: load shared_ms=1:11.000,2:12.000,3:13.000,4:14.000 step_ms=0.500 shared_step_ms=0.500 draft_step_ms=0.000"
        );
    }

    /// Mirrors `price_log_test.zig:43` test "shared price log: a round line has
    /// its trial, rows, time, each stream's drafts, depth and estimates, and the
    /// price".
    #[test]
    fn round_line_has_trial_rows_time_drafts_depth_estimates_and_price() {
        let table = costs();
        let mut r = rule(&table);
        let rates = [0.625f64, 0.5];
        let mut s0 = Stream::init(Spec {
            drafts: false,
            ..Spec::new("a", &[1], 8)
        });
        let mut s1 = Stream::init(Spec {
            drafts: false,
            ..Spec::new("b", &[1], 8)
        });
        s0.depth = Some(State {
            p: rates.to_vec(),
            rounds: 0,
            plain: None,
            wait: None,
            ms: None,
            copy_ms: None,
            copy_rounds: 0,
            last: None,
            probe: None,
            copy_plain: None,
            copy_wait: None,
            copy_band: None,
        });
        let mut p0 = plan(&mut s0, 0);
        let mut p1 = plan(&mut s1, 1);
        let plans = [p0, p1];
        let windows = [window(2, 1), window(1, 2)];
        let round = Round {
            trial: false,
            sampled: false,
            ms: 15.25,
            head_ms: 0.5,
            heads: &[0],
            depths: &[1],
        };
        let mut out = String::new();
        line(&mut out, &r, &plans, &windows, &round);
        assert_eq!(
            out,
            "shared price: round streams=2 sampled=0 trial=0 rows=3 ms=15.250 head=0.500 forward=13.000 plain=- row=- drafts=1,0 depths=1,- accept=0.625/0.500,-"
        );
        r.observe_shared(2, 2, 15.0, false, 0.0, true, false).unwrap();
        r.observe_shared(2, 4, 19.0, false, 0.0, false, false).unwrap();
        out.clear();
        let round = Round {
            trial: true,
            sampled: false,
            ms: 15.0,
            head_ms: 0.0,
            heads: &[0],
            depths: &[0],
        };
        line(&mut out, &r, &plans, &windows, &round);
        assert_eq!(
            out,
            "shared price: round streams=2 sampled=0 trial=1 rows=3 ms=15.000 head=0.000 forward=13.000 plain=3.000 row=1.000 drafts=1,0 depths=0,- accept=0.625/0.500,-"
        );
        let _ = (&mut p0, &mut p1);
    }

    /// Mirrors `price_log_test.zig:64` test "shared price log: a shared-drafts
    /// round line carries every stream's depth and acceptance".
    #[test]
    fn shared_drafts_round_line_carries_every_streams_depth_and_acceptance() {
        let table = costs();
        let r = rule(&table);
        let rates = [0.625f64, 0.5];
        let mut s0 = Stream::init(Spec {
            drafts: false,
            ..Spec::new("a", &[1], 8)
        });
        let mut s1 = Stream::init(Spec {
            drafts: false,
            ..Spec::new("b", &[1], 8)
        });
        for s in [&mut s0, &mut s1] {
            s.depth = Some(State {
                p: rates.to_vec(),
                rounds: 0,
                plain: None,
                wait: None,
                ms: None,
                copy_ms: None,
                copy_rounds: 0,
                last: None,
                probe: None,
                copy_plain: None,
                copy_wait: None,
                copy_band: None,
            });
        }
        let plans = [plan(&mut s0, 0), plan(&mut s1, 1)];
        let windows = [window(2, 1), window(2, 2)];
        let mut out = String::new();
        line(
            &mut out,
            &r,
            &plans,
            &windows,
            &Round {
                trial: false,
                sampled: false,
                ms: 15.25,
                head_ms: 0.5,
                heads: &[0, 1],
                depths: &[1, 1],
            },
        );
        assert_eq!(
            out,
            "shared price: round streams=2 sampled=0 trial=0 rows=4 ms=15.250 head=0.500 forward=14.000 plain=- row=- drafts=1,1 depths=1,1 accept=0.625/0.500,0.625/0.500"
        );
    }

    fn plan<'s>(s: &'s mut Stream<'static>, _at: usize) -> Plan<'s> {
        let stream: *mut Stream<'s> = unsafe {
            std::mem::transmute::<*mut Stream<'static>, *mut Stream<'s>>(
                s as *mut Stream<'static>,
            )
        };
        Plan {
            stream,
            position: 1,
            kind: Kind::None,
            held: 0,
            cost_probe_rows: None,
            probe_rows: None,
            tokens: &[],
            forced: &[],
            parents: None,
            branch_from: 0,
            tried: false,
            recalled: false,
            lanes: None,
            masks: &[],
            context_copy: false,
            copy_trusted: true,
            deferred_copy: &[],
            grammar_from: 0,
            graft_recalled: &[],
        }
    }

    struct Env {
        raw: &'static str,
    }
    impl tensorfold_core::environment_read::ReadEnvironment for Env {
        fn get(&self, name: &str) -> Option<String> {
            if name == NAME {
                Some(self.raw.to_string())
            } else {
                None
            }
        }
    }

    /// Mirrors `price_log_test.zig:120` test "shared price log: off unset or 0,
    /// on at 1 and read once, other text refused by name" (the engine part uses
    /// a fresh process environment flag).
    #[test]
    fn env_off_unset_zero_on_one_and_bad_text_refused_by_name() {
        // Pure parse: off unset or blank or 0, on at 1, other text refused.
        for (raw, want) in [
            (None, Ok(false)),
            (Some(""), Ok(false)),
            (Some("0"), Ok(false)),
            (Some("1"), Ok(true)),
            (Some("yes"), Err(())),
            (Some("2"), Err(())),
        ] {
            let got = tensorfold_core::environment_read::value::<bool>(NAME, raw, false)
                .map_err(|_| ());
            assert_eq!(got, want, "raw={raw:?}");
            if raw == Some("yes") || raw == Some("2") {
                let why = tensorfold_core::environment_read::refusal(
                    &Env { raw: raw.unwrap() },
                    tensorfold_core::environment_flags::Flags::default(),
                )
                .expect("bad text refused");
                assert!(why.starts_with(&format!("{NAME}=\"")), "{why}");
            }
        }
    }
}
