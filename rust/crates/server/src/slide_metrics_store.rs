//! Owned, persistent fixed-panel baselines, supplied recall sets and
//! lesson receipts.
//!
//! Port of `zig/src/server/slide_metrics_store.zig` (61 lines). The
//! upstream generic `anytype` receipt values are JSON here (the port's
//! json.zig decision).

use crate::slide_answers::{self, Answer};
use crate::slide_graph::{Error as GraphError, Graph};
use serde_json::Value;

/// The store's failures (upstream's graph errors plus invalid receipts).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    NoSuchFact,
    BadGraph,
    InvalidMetricReceipt,
}

impl Error {
    pub fn name(self) -> &'static str {
        match self {
            Error::NoSuchFact => "NoSuchFact",
            Error::BadGraph => "BadGraph",
            Error::InvalidMetricReceipt => "InvalidMetricReceipt",
        }
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

impl std::error::Error for Error {}

fn map_graph(e: GraphError) -> Error {
    match e {
        GraphError::BadGraph => Error::BadGraph,
        _ => Error::BadGraph,
    }
}

/// A receipt value as JSON (upstream `slide_metrics_store.zig:8 value`
/// — the caller's typed data stringifies, here its JSON value).
pub fn value(data: &Value) -> Result<Value, Error> {
    Ok(data.clone())
}

/// A deep copy of a JSON receipt (upstream `slide_metrics_store.zig:13
/// copy`).
pub fn copy(v: &Value) -> Result<Value, Error> {
    Ok(v.clone())
}

/// Supplied recall wordings stored on the fact (upstream
/// `slide_metrics_store.zig:21 supplied`).
pub fn supplied(g: &Graph, id: u32, xs: &[Answer]) -> Result<(), Error> {
    let mut inner = g.mutex.lock().unwrap();
    let idx = inner
        .facts
        .iter()
        .position(|f| f.id == id)
        .ok_or(Error::NoSuchFact)?;
    let old = inner.facts[idx].recall.clone();
    inner.facts[idx].recall = slide_answers::dupe(xs);
    if let Err(e) = g.persist_locked(&mut inner) {
        inner.facts[idx].recall = old;
        return Err(map_graph(e));
    }
    Ok(())
}

/// A measured lesson receipt stored on the fact (upstream
/// `slide_metrics_store.zig:31 record`).
pub fn record(g: &Graph, id: u32, data: &Value) -> Result<(), Error> {
    let mut inner = g.mutex.lock().unwrap();
    let idx = inner
        .facts
        .iter()
        .position(|f| f.id == id)
        .ok_or(Error::NoSuchFact)?;
    let old = inner.facts[idx].evaluation.clone();
    inner.facts[idx].evaluation = Some(value(data)?);
    if let Err(e) = g.persist_locked(&mut inner) {
        inner.facts[idx].evaluation = old;
        return Err(map_graph(e));
    }
    Ok(())
}

/// The recorded untaught baseline, written once (upstream
/// `slide_metrics_store.zig:41 baseline`).
pub fn baseline(g: &Graph, data: Option<&Value>) -> Result<Option<Value>, Error> {
    let mut inner = g.mutex.lock().unwrap();
    if inner.drift_base.is_none() {
        if let Some(v) = data {
            inner.drift_base = Some(copy(v)?);
            if let Err(e) = g.persist_locked(&mut inner) {
                inner.drift_base = None;
                return Err(map_graph(e));
            }
        }
    }
    Ok(inner.drift_base.clone())
}

/// Earlier failures have no measured candidate; do not overwrite a
/// measured rejection with its rolled-back state (upstream
/// `slide_metrics_store.zig:53 unmeasured`).
pub fn unmeasured(g: &Graph, id: u32, reason: &str) -> Result<(), Error> {
    let mut inner = g.mutex.lock().unwrap();
    let idx = inner
        .facts
        .iter()
        .position(|f| f.id == id)
        .ok_or(Error::NoSuchFact)?;
    if inner.facts[idx].evaluation.is_some() {
        return Ok(());
    }
    inner.facts[idx].evaluation = Some(serde_json::json!({
        "status": "not_measured",
        "reason": reason,
    }));
    if let Err(e) = g.persist_locked(&mut inner) {
        inner.facts[idx].evaluation = None;
        return Err(map_graph(e));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::slide_graph::{Graph, State};

    /// Port-added: supplied recall and a measurement receipt persist on
    /// the fact, and the baseline is written once only.
    #[test]
    fn supplied_recall_receipt_and_baseline_are_written_once() {
        let g = Graph::init(None);
        let id = g.add("I like blue.", "chat", 1);
        g.mark(id, State::Learned);
        supplied(
            &g,
            id,
            &[Answer {
                question: "External colour recall?".into(),
                answer: "blue".into(),
                short: "blue".into(),
                probe: true,
                ..Answer::default()
            }],
        )
        .unwrap();
        assert_eq!(g.find(id).unwrap().recall.len(), 1);
        let receipt = serde_json::json!({"status": "measured", "lessons": 1});
        record(&g, id, &receipt).unwrap();
        assert_eq!(g.find(id).unwrap().evaluation, Some(receipt));
        let first = serde_json::json!({"panel_sha256": "a"});
        assert_eq!(
            baseline(&g, Some(&first)).unwrap(),
            Some(first.clone())
        );
        let second = serde_json::json!({"panel_sha256": "b"});
        assert_eq!(baseline(&g, Some(&second)).unwrap(), Some(first));
    }
}
