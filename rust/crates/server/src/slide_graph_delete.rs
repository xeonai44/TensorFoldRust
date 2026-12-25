//! A delete's records in the fact graph, each written to its file at
//! once: when the file cannot be, nothing changes.
//!
//! Port of `zig/src/server/slide_graph_delete.zig` (150 lines).

use crate::slide_graph::{take_over, Error, Fact, Graph, State};
use tensorfold_engine::learn::Neuron;

/// Fact `id` in `state` (a delete's `deleting`, or `learned` again),
/// written; on failure the graph is as it was (upstream
/// `slide_graph_delete.zig:11 record`).
pub fn record(g: &Graph, id: u32, state: State) -> Result<(), Error> {
    let mut inner = g.mutex.lock().unwrap();
    let at = inner
        .facts
        .iter()
        .position(|f| f.id == id)
        .ok_or(Error::NoSuchFact)?;
    let was = inner.facts[at].state;
    inner.facts[at].state = state;
    if let Err(e) = g.persist_locked(&mut inner) {
        inner.facts[at].state = was;
        return Err(e);
    }
    Ok(())
}

/// A fact deleted on request at `at` (ms), and why: its neurons no
/// longer fire. Written, or nothing changes (upstream
/// `slide_graph_delete.zig:22 remove`).
pub fn remove(g: &Graph, id: u32, at: i64, why: &str) -> Result<(), Error> {
    let mut inner = g.mutex.lock().unwrap();
    let idx = inner
        .facts
        .iter()
        .position(|f| f.id == id)
        .ok_or(Error::NoSuchFact)?;
    let was = inner.facts[idx].clone();
    inner.facts[idx].state = State::Deleted;
    inner.facts[idx].neurons.clear();
    inner.facts[idx].deleted = at;
    inner.facts[idx].message = why.to_string();
    if let Err(e) = g.persist_locked(&mut inner) {
        inner.facts[idx] = was;
        return Err(e);
    }
    Ok(())
}

/// Selected states written once; a failed lookup or file write changes
/// none of them (upstream `slide_graph_delete.zig:38 recordStates`).
pub fn record_states(g: &Graph, ids: &[u32], states: &[State]) -> Result<(), Error> {
    if ids.len() != states.len() {
        return Err(Error::BadSelection);
    }
    update(g, ids, states, None, "")
}

/// (upstream `slide_graph_delete.zig:43 recordMany`)
pub fn record_many(g: &Graph, ids: &[u32], state: State) -> Result<(), Error> {
    let states = vec![state; ids.len()];
    record_states(g, ids, &states)
}

/// Every selected fact marked deleted in one graph write, or every
/// original record restored (upstream `slide_graph_delete.zig:51
/// removeMany`).
pub fn remove_many(g: &Graph, ids: &[u32], at: i64, why: &str) -> Result<(), Error> {
    let states = vec![State::Deleted; ids.len()];
    update(g, ids, &states, Some(at), why)
}

fn update(
    g: &Graph,
    ids: &[u32],
    states: &[State],
    at: Option<i64>,
    why: &str,
) -> Result<(), Error> {
    let mut inner = g.mutex.lock().unwrap();
    let mut old = Vec::with_capacity(ids.len());
    let mut positions = Vec::with_capacity(ids.len());
    for (i, id) in ids.iter().enumerate() {
        if ids[..i].contains(id) {
            return Err(Error::DuplicateFact);
        }
        let idx = inner
            .facts
            .iter()
            .position(|f| f.id == *id)
            .ok_or(Error::NoSuchFact)?;
        old.push(inner.facts[idx].clone());
        positions.push(idx);
    }
    for (idx, state) in positions.iter().zip(states) {
        let f = &mut inner.facts[*idx];
        f.state = *state;
        if let Some(when) = at {
            f.neurons.clear();
            f.deleted = when;
            f.message = why.to_string();
        }
    }
    if let Err(e) = g.persist_locked(&mut inner) {
        for (idx, was) in positions.iter().zip(old) {
            inner.facts[*idx] = was;
        }
        return Err(e);
    }
    Ok(())
}

/// Every fact as it stands, copied, for reading outside the lock
/// (upstream `slide_graph_delete.zig:84 snapshot`).
pub fn snapshot(g: &Graph) -> Vec<Fact> {
    g.mutex.lock().unwrap().facts.clone()
}

/// A copied fact listing while the caller holds the graph lock
/// (upstream `slide_graph_delete.zig:91 copyLocked`).
pub fn copy_locked(g: &Graph) -> Vec<Fact> {
    snapshot(g)
}

/// A lesson placed on a neuron a fact left `deleting` lists owns it:
/// that listing drops it (upstream `slide_graph_delete.zig:109
/// takeOver`).
pub fn take_over_fact(g: &Graph, id: u32, taken: &[Neuron]) {
    let mut inner = g.mutex.lock().unwrap();
    take_over(&mut inner, id, taken);
}

#[cfg(test)]
mod tests {
    use super::*;
    use tensorfold_engine::learn::{Neuron, NeuronKey};

    /// Mirrors `slide_graph_delete.zig` "a neuron a lesson takes from a
    /// deleting fact leaves its listing".
    #[test]
    fn a_neuron_a_lesson_takes_from_a_deleting_fact_leaves_its_listing() {
        let g = Graph::init(None);
        let id = g.add("My sister is called Ana.", "chat", 100);
        g.mark(id, State::Learned);
        let many: Vec<Neuron> = (0..4096u32)
            .map(|i| Neuron {
                layer: (i / 64) as u16,
                neuron: (i % 64) as u16,
                key: NeuronKey::Reply,
            })
            .collect();
        g.placed(id, &many);
        record(&g, id, State::Deleting).unwrap();
        let other = g.add("My dog is called Ginger.", "chat", 101);
        let taken = [Neuron {
            layer: 0,
            neuron: 0,
            key: NeuronKey::Reply,
        }];
        take_over_fact(&g, other, &taken);
        let f = g.find(id).unwrap();
        assert_eq!(f.neurons.len(), many.len() - 1);
        assert!(!f
            .neurons
            .iter()
            .any(|x| x.layer == 0 && x.neuron == 0));
    }

    /// Port-added: remove_many is all or nothing on duplicate ids, and
    /// settles every selected fact with its reason.
    #[test]
    fn remove_many_records_every_fact_or_refuses_duplicates() {
        let g = Graph::init(None);
        let a = g.add("I like blue.", "chat", 1);
        let b = g.add("I like red.", "chat", 2);
        g.mark(a, State::Learned);
        g.mark(b, State::Learned);
        assert!(matches!(
            remove_many(&g, &[a, a], 5, "dup"),
            Err(Error::DuplicateFact)
        ));
        remove_many(&g, &[a, b], 5, "dup").unwrap();
        for id in [a, b] {
            let f = g.find(id).unwrap();
            assert_eq!(f.state, State::Deleted);
            assert_eq!(f.deleted, 5);
            assert_eq!(f.message, "dup");
            assert!(f.neurons.is_empty());
        }
    }
}
