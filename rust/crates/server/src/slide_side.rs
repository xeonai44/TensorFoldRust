//! Writer calls side by side, decoded together in the engine's lanes;
//! each call writes only its own result.
//!
//! Port of `zig/src/server/slide_side.zig` (79 lines). Rust's scoped
//! threads stand in for Zig's fixed-size thread array; the work-stealing
//! index and the first error rule are the same.

use crate::slide_talks::Turn;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

pub const LANES: usize = 8;

/// A question as `ask` puts it (at most `max` tokens), with thinking as
/// `askThinking` does, or after `before`'s turns (upstream
/// `slide_side.zig:42 Asking`).
#[derive(Clone, Debug)]
pub struct Asking {
    pub question: String,
    pub max: i64,
    pub thinking: bool,
    /// as shipped (no lesson acts)
    pub base: bool,
    pub before: Vec<Turn>,
}

impl Default for Asking {
    fn default() -> Self {
        Asking {
            question: String::new(),
            max: 48,
            thinking: false,
            base: false,
            before: Vec::new(),
        }
    }
}

/// `job.run(i)` for every i below n, on up to `lanes` threads (inline
/// when none starts); the first error, if any (upstream `slide_side.zig:13
/// each`).
pub fn each<E: Clone + Send>(n: usize, job: impl Fn(usize) -> Result<(), E> + Sync) -> Result<(), E> {
    if n == 0 {
        return Ok(());
    }
    let next = AtomicUsize::new(0);
    let first: Mutex<Option<E>> = Mutex::new(None);
    let worker = || loop {
        let i = next.fetch_add(1, Ordering::Relaxed);
        if i >= n {
            return;
        }
        if let Err(e) = job(i) {
            let mut slot = first.lock().unwrap();
            if slot.is_none() {
                *slot = Some(e);
            }
        }
    };
    let started = std::thread::available_parallelism()
        .map(|p| p.get().min(LANES))
        .unwrap_or(1)
        .min(n);
    std::thread::scope(|scope| {
        for _ in 1..started {
            let worker = &worker;
            let _ = std::thread::Builder::new()
                .stack_size(8 << 20)
                .spawn_scoped(scope, worker);
        }
        worker();
    });
    let got = first.into_inner().unwrap();
    match got {
        Some(e) => Err(e),
        None => Ok(()),
    }
}

/// Each question's reply, asked side by side (upstream `slide_side.zig:45
/// askAll`).
pub fn ask_all(
    state: &crate::state::AppState,
    qs: &[Asking],
) -> Result<Vec<crate::chat::Reply>, crate::errors::Refused> {
    let cell: Mutex<Vec<Option<crate::chat::Reply>>> =
        Mutex::new((0..qs.len()).map(|_| None).collect());
    let first = each(qs.len(), |i| -> Result<(), crate::errors::Refused> {
        let q = &qs[i];
        let reply = if q.thinking {
            if q.base {
                crate::slide_ask::ask_thinking_base(state, &q.question)?
            } else {
                crate::slide_ask::ask_thinking(state, &q.question)?
            }
        } else if !q.before.is_empty() {
            crate::slide_ask::ask_in(state, &q.before, &q.question, q.max, q.base)?
        } else if q.base {
            crate::slide_ask::ask_base(state, None, &q.question, q.max)?
        } else {
            crate::slide_ask::ask(state, None, &q.question, q.max)?
        };
        cell.lock().unwrap()[i] = Some(reply);
        Ok(())
    });
    first?;
    let got = cell.into_inner().unwrap();
    Ok(got
        .into_iter()
        .map(|r| r.expect("reply filled on success"))
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicU32;

    /// Mirrors `slide_side.zig` "every item runs once, side by side, and
    /// the first error comes back".
    #[test]
    fn every_item_runs_once_side_by_side_and_the_first_error_comes_back() {
        let hits: Vec<AtomicU32> = (0..37).map(|_| AtomicU32::new(0)).collect();
        each(hits.len(), |i| {
            hits[i].fetch_add(1, Ordering::Relaxed);
            if i == 99 {
                return Err("Broken");
            }
            Ok(())
        })
        .unwrap();
        for h in &hits {
            assert_eq!(h.load(Ordering::Relaxed), 1);
        }
        let hits: Vec<AtomicU32> = (0..37).map(|_| AtomicU32::new(0)).collect();
        assert_eq!(
            each(hits.len(), |i| {
                hits[i].fetch_add(1, Ordering::Relaxed);
                if i == 5 {
                    return Err("Broken");
                }
                Ok(())
            }),
            Err("Broken")
        );
    }
}
