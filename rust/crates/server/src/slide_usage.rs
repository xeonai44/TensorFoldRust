//! Fact usage and pinning live in the graph; one completed chat charges
//! each firing fact at most once.
//!
//! Port of `zig/src/server/slide_usage.zig` (94 lines). The upstream
//! pocket-usage mask comes from the engine's audit; the server's
//! `LearnEvent::Learned.neurons` (or the audit's owned neuron list) is
//! the same layer/neuron geometry the port validates here.

use crate::slide_graph::{Fact, Graph, State};
use tensorfold_engine::learn::Neuron;

/// The usage failures (upstream's error names).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadGraph,
    BadUsage,
    BadPin,
    NoSuchFact,
    FactNotLearned,
    UsageGeometry,
    UsageIncomplete,
}

impl Error {
    pub fn name(self) -> &'static str {
        match self {
            Error::BadGraph => "BadGraph",
            Error::BadUsage => "BadUsage",
            Error::BadPin => "BadPin",
            Error::NoSuchFact => "NoSuchFact",
            Error::FactNotLearned => "FactNotLearned",
            Error::UsageGeometry => "UsageGeometry",
            Error::UsageIncomplete => "UsageIncomplete",
        }
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

impl std::error::Error for Error {}

/// The most layers the upstream `pocket_usage.Masks` bitset carries.
/// Upstream: `learning_api.zig` Masks.bits.
const MASK_LAYERS: usize = 64;

/// The audit supplies only neurons that contributed on the request's
/// accepted path, once per external request (upstream `slide_usage.zig:9
/// used`).
pub fn used(g: &Graph, neurons: &[Neuron]) -> Result<(), Error> {
    if neurons.is_empty() {
        return Ok(());
    }
    for n in neurons {
        if usize::from(n.layer) >= MASK_LAYERS || n.neuron >= 64 {
            return Err(Error::UsageGeometry);
        }
    }
    let mut inner = g.mutex.lock().unwrap();
    let mut charged = false;
    for f in inner.facts.iter_mut() {
        if f.state != State::Learned {
            continue;
        }
        if f.neurons.iter().any(|owned| {
            neurons
                .iter()
                .any(|n| n.layer == owned.layer && n.neuron == owned.neuron)
        }) {
            f.uses = f.uses.saturating_add(1);
            charged = true;
        }
    }
    if charged {
        inner.usage_dirty = true;
    }
    if inner.usage_dirty {
        g.persist_locked(&mut inner)
            .map_err(|_| Error::BadGraph)?;
    }
    Ok(())
}

/// A pin changes metadata only; on a failed write the original pin stays
/// (upstream `slide_usage.zig:22 pin`).
pub fn pin(g: &Graph, id: u32, pinned: bool) -> Result<(), Error> {
    let mut inner = g.mutex.lock().unwrap();
    if inner.usage_invalid {
        return Err(Error::BadGraph);
    }
    let idx = inner
        .facts
        .iter()
        .position(|f| f.id == id)
        .ok_or(Error::NoSuchFact)?;
    if inner.facts[idx].state != State::Learned {
        return Err(Error::FactNotLearned);
    }
    let old = inner.facts[idx].pinned;
    inner.facts[idx].pinned = pinned;
    if g.persist_locked(&mut inner).is_err() {
        inner.facts[idx].pinned = old;
        return Err(Error::BadGraph);
    }
    Ok(())
}

/// The oldest id breaks usage ties. Missing ownership and unfinished
/// deletes cannot be eviction candidates (upstream `slide_usage.zig:35
/// least`).
pub fn least(facts: &[Fact], except: u32) -> Option<u32> {
    let mut chosen: Option<&Fact> = None;
    for f in facts {
        if f.id == except || f.pinned || f.state != State::Learned || f.neurons.is_empty() {
            continue;
        }
        let take = match chosen {
            None => true,
            Some(c) => f.uses < c.uses || (f.uses == c.uses && f.id < c.id),
        };
        if take {
            chosen = Some(f);
        }
    }
    chosen.map(|f| f.id)
}

/// Finish a pending usage write before any decision can discard a fact
/// based on its count (upstream `slide_usage.zig:45 flush`).
pub fn flush(g: &Graph) -> Result<(), Error> {
    let mut inner = g.mutex.lock().unwrap();
    if inner.usage_invalid {
        return Err(Error::BadGraph);
    }
    if inner.usage_missing {
        return Err(Error::UsageIncomplete);
    }
    if inner.usage_dirty {
        g.persist_locked(&mut inner)
            .map_err(|_| Error::BadGraph)?;
    }
    Ok(())
}

/// A graph file that exists but does not load cannot supply trusted
/// eviction counts (upstream `slide_usage.zig:54 loadFailed`).
pub fn load_failed(g: &Graph, not_found: bool) {
    g.mutex.lock().unwrap().usage_invalid = !not_found;
}

/// A clear leaves no unreadable or unwritten counts behind (upstream
/// `slide_usage.zig:59 clear`).
pub fn clear(g: &Graph) {
    let mut inner = g.mutex.lock().unwrap();
    inner.usage_invalid = false;
    inner.usage_dirty = false;
}

/// Every observed use is in the graph file now (upstream
/// `slide_usage.zig:65 written`).
pub fn written(g: &Graph) {
    g.mutex.lock().unwrap().usage_dirty = false;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::slide_graph::Fact;

    /// Mirrors the pin/least behavior: pinned, unfinished and neuron-less
    /// facts are skipped; the oldest id breaks a tie.
    #[test]
    fn least_skips_pinned_and_unfinished_and_breaks_ties_by_oldest_id() {
        let neuron = Neuron {
            layer: 1,
            neuron: 0,
            key: tensorfold_engine::learn::NeuronKey::Reply,
        };
        let learned = |id: u32, uses: u64| Fact {
            id,
            state: State::Learned,
            uses,
            neurons: vec![neuron],
            ..Fact::default()
        };
        let facts = vec![
            learned(1, 5),
            learned(2, 2),
            learned(3, 2),
            Fact {
                pinned: true,
                ..learned(4, 0)
            },
            Fact {
                state: State::Deleting,
                ..learned(5, 0)
            },
            Fact {
                neurons: Vec::new(),
                ..learned(6, 0)
            },
        ];
        assert_eq!(least(&facts, 0), Some(2));
        assert_eq!(least(&facts, 2), Some(3));
        assert_eq!(least(&facts[0..1], 1), None);
    }

    /// Port-added: a pin refuses an unlearned fact and roundtrips when
    /// the graph file can be written.
    #[test]
    fn pin_requires_a_learned_fact_and_persists() {
        let g = Graph::init(None);
        let id = g.add("I like blue.", "chat", 1);
        assert_eq!(pin(&g, id, true), Err(Error::FactNotLearned));
        g.mark(id, State::Learned);
        pin(&g, id, true).unwrap();
        assert!(g.find(id).unwrap().pinned);
        assert_eq!(least(&[g.find(id).unwrap()], 0), None);
    }
}
