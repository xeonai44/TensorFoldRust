//! One external HTTP request may generate several replies; each owned
//! fact is charged only once.
//!
//! Port of `zig/src/server/slide_usage_stream.zig` (56 lines). Upstream's
//! `api.pocket_usage.Observer` callback lives in the lanes crate, which
//! the engine contract does not expose as a server-visible value yet; the
//! port keeps the request-scoped bookkeeping (`Scope`) and `record` over
//! the request's activated neurons, and `slide_usage::used` builds the
//! same mask plus scope around it.
//!
//! Skipped live hook: `Scope.observer` (attaching to the engine's request
//! `usage` field) is not wired because the server's `Request` carries the
//! observer only as an opaque feature owned by the lanes crate.

use crate::slide_graph::{Graph, State};
use crate::slide_usage::Error;
use tensorfold_engine::learn::Neuron;

/// One request's charging scope (upstream `slide_usage_stream.zig:6
/// Scope`).
pub struct Scope<'a> {
    pub graph: &'a Graph,
    pub charged: Vec<u32>,
    pub enabled: bool,
}

impl<'a> Scope<'a> {
    /// The scope for `graph`, on when Folded Memory usage counting is
    /// enabled (upstream `Scope.init`).
    pub fn init(graph: &'a Graph, enabled: bool) -> Scope<'a> {
        Scope {
            graph,
            charged: Vec::new(),
            enabled,
        }
    }

    /// Charge each learned fact with an owned neuron among `result` once
    /// per request; `None` or empty means the engine did not report a
    /// complete mask (upstream `Scope.record`). The caller's `result`
    /// carries the request's activated neurons; `Some(&[])` is an
    /// incomplete audit for compatibility with a mask that reported no
    /// firing neurons.
    pub fn record(&mut self, result: Option<&[Neuron]>) -> Result<(), Error> {
        if !self.enabled {
            return Ok(());
        }
        let g = self.graph;
        let mut inner = g.mutex.lock().unwrap_or_else(|e| e.into_inner());
        if inner.usage_invalid {
            return Err(Error::BadGraph);
        }
        let result = match result {
            Some(ns) if !ns.is_empty() => ns,
            _ => {
                inner.usage_missing = true;
                inner.usage_dirty = true;
                let _ = g.persist_locked(&mut inner);
                return Ok(());
            }
        };
        let charged_now = &self.charged;
        let mut newly: Vec<u32> = Vec::new();
        let mut dirty = false;
        for f in inner.facts.iter_mut() {
            if f.state != State::Learned || charged_now.contains(&f.id) {
                continue;
            }
            if f.neurons
                .iter()
                .any(|n| result.iter().any(|r| r.layer == n.layer && r.neuron == n.neuron))
            {
                newly.push(f.id);
                f.uses = f.uses.saturating_add(1);
                dirty = true;
            }
        }
        self.charged.extend(newly);
        if dirty {
            inner.usage_dirty = true;
        }
        if inner.usage_dirty {
            g.persist_locked(&mut inner)
                .map_err(|_| Error::BadGraph)?;
        }
        Ok(())
    }

    /// `record` for the request completion observer: logs a failed write
    /// instead of returning it (upstream `Scope.done`).
    pub fn done(&mut self, result: Option<&[Neuron]>) {
        if let Err(e) = self.record(result) {
            crate::log::line(&format!(
                "slide: usage counts await a graph write ({})",
                e.name()
            ));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::slide_graph::Fact;
    use tensorfold_engine::learn::NeuronKey;

    fn neuron(layer: u16) -> Neuron {
        Neuron {
            layer,
            neuron: 0,
            key: NeuronKey::Reply,
        }
    }

    /// Port-added: a fact firing in two replies of one request is charged
    /// once, and an incomplete audit marks usage missing.
    #[test]
    fn a_request_charges_each_owned_fact_at_once_and_marks_missing_usage() {
        let g = Graph::init(None);
        let id = g.add("My dog is called Ginger.", "chat", 1);
        g.mark(id, State::Learned);
        g.placed(id, &[neuron(2)]);
        let mut s = Scope::init(&g, true);
        s.record(Some(&[neuron(2)])).unwrap();
        s.record(Some(&[neuron(2), neuron(9)])).unwrap();
        assert_eq!(g.find(id).unwrap().uses, 1);
        assert!(!g.find(id).unwrap().pinned);
        let other = g.add("I like blue.", "chat", 2);
        g.mark(other, State::Learned);
        g.placed(other, &[neuron(3)]);
        let mut s2 = Scope::init(&g, true);
        s2.record(None).unwrap();
        assert_eq!(g.find(other).unwrap().uses, 0);
        let rendered = g.render();
        assert!(rendered.contains("\"usage_complete\":false"), "{rendered}");
        // disabled scope changes nothing
        let mut off = Scope::init(&g, false);
        off.record(Some(&[neuron(3)])).unwrap();
        assert_eq!(g.find(other).unwrap().uses, 0);
        let _ = Fact::default();
    }

    /// Port-added: an unreadable graph file refuses counting rather than
    /// lending trust to unknown usage numbers.
    #[test]
    fn invalid_usage_refuses_with_bad_graph() {
        let g = Graph::init(None);
        g.mutex.lock().unwrap().usage_invalid = true;
        let mut s = Scope::init(&g, true);
        assert_eq!(s.record(Some(&[neuron(1)])), Err(Error::BadGraph));
    }
}
