//! An explicit, read-only forward probe; outputs belong to the caller until
//! the queue sends done.
//!
//! Port of `zig/src/core/pocket_audit.zig` (28 lines), the audit payload
//! referenced by `learning_api.zig`'s `LearnRequest.audit`. Zig's
//! `completed: ?*bool` out-pointer becomes a shared atomic flag so the
//! borrowed request keeps its `Copy` shape and the learner can report
//! completion across threads.

use crate::learn::Neuron;
use std::sync::atomic::AtomicBool;

/// One probe prompt's token ids.
///
/// Upstream: `pocket_audit.zig:5  pub const Probe`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Probe<'a> {
    pub ids: &'a [u32],
}

/// One neuron's peak activation and the row it fired on.
///
/// Upstream: `pocket_audit.zig:6  pub const Peak`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Peak {
    pub activation: f32,
    pub row: u32,
}

/// A read-only audit request: probe prompts (and probe-only mode), with the
/// neurons and peak outputs the caller supplied.
///
/// Upstream: `pocket_audit.zig:7  pub const Request`.
#[derive(Clone, Copy, Debug)]
pub struct Request<'a> {
    pub probe_only: bool,
    /// Upstream's `completed: ?*bool` out-pointer; the port uses an atomic
    /// flag so the request can stay `Copy` across the learner queue.
    pub completed: Option<&'a AtomicBool>,
    pub neurons: &'a [Neuron],
    pub probes: &'a [Probe<'a>],
    pub peaks: &'a [Peak],
}

impl Default for Request<'_> {
    /// Mirrors the Zig defaults (`probe_only = false`, no outputs, empty
    /// slices).
    fn default() -> Self {
        Request {
            probe_only: false,
            completed: None,
            neurons: &[],
            probes: &[],
            peaks: &[],
        }
    }
}

/// The audit request's structural refusals.
///
/// Upstream: the error set of `pocket_audit.zig:15  pub fn validate`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadAudit,
    AuditTooLarge,
    BadAuditPrompt,
}

impl Error {
    /// The Zig error tag's name.
    pub fn name(self) -> &'static str {
        match self {
            Error::BadAudit => "BadAudit",
            Error::AuditTooLarge => "AuditTooLarge",
            Error::BadAuditPrompt => "BadAuditPrompt",
        }
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

impl std::error::Error for Error {}

/// The most neurons an audit may carry (`pocket_audit.zig`'s `1024`).
pub const MAX_NEURONS: usize = 1024;
/// The most probes an audit may carry (`pocket_audit.zig`'s `2048`).
pub const MAX_PROBES: usize = 2048;
/// The longest probe prompt (`pocket_audit.zig`'s `4096`).
pub const MAX_PROMPT_IDS: usize = 4096;

impl Request<'_> {
    /// Validate the audit request before it reaches a learner.
    ///
    /// Upstream: `pocket_audit.zig:16  pub fn validate`.
    ///
    /// # Errors
    /// `BadAudit`, `AuditTooLarge` or `BadAuditPrompt` for a malformed
    /// request.
    pub fn validate(&self) -> Result<(), Error> {
        validate(self)
    }
}

/// Validate an audit request (upstream's `Request.validate` free function
/// shape).
///
/// # Errors
/// `BadAudit`, `AuditTooLarge` or `BadAuditPrompt` for a malformed request.
pub fn validate(r: &Request<'_>) -> Result<(), Error> {
    if r.probe_only {
        if !r.neurons.is_empty() || !r.probes.is_empty() || !r.peaks.is_empty() {
            return Err(Error::BadAudit);
        }
        return Ok(());
    }
    if r.neurons.is_empty()
        || r.neurons.len() > MAX_NEURONS
        || r.probes.is_empty()
        || r.probes.len() > MAX_PROBES
    {
        return Err(Error::AuditTooLarge);
    }
    if r.peaks.len() != r.neurons.len() * r.probes.len() {
        return Err(Error::BadAudit);
    }
    for probe in r.probes {
        if probe.ids.is_empty() || probe.ids.len() > MAX_PROMPT_IDS {
            return Err(Error::BadAuditPrompt);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::learn::NeuronKey;

    fn neuron() -> Neuron {
        Neuron {
            layer: 1,
            neuron: 2,
            key: NeuronKey::Reply,
        }
    }

    /// Upstream carries no test in the file; this pins every validation
    /// branch in declaration order.
    #[test]
    fn validate_accepts_probe_only_and_checks_bounds_and_peak_shape() {
        assert_eq!(Request::default().validate(), Err(Error::AuditTooLarge));

        let probe_only = Request {
            probe_only: true,
            ..Request::default()
        };
        assert_eq!(probe_only.validate(), Ok(()));
        let bad_probe_only = Request {
            probe_only: true,
            neurons: &[neuron()],
            ..Request::default()
        };
        assert_eq!(bad_probe_only.validate(), Err(Error::BadAudit));

        let neurons = [neuron()];
        let ids = [1u32, 2, 3];
        let probes = [Probe { ids: &ids }];
        let peaks = [Peak {
            activation: 0.25,
            row: 3,
        }];
        let good = Request {
            neurons: &neurons,
            probes: &probes,
            peaks: &peaks,
            ..Request::default()
        };
        assert_eq!(good.validate(), Ok(()));

        let wrong_peaks = Request {
            peaks: &[],
            ..good
        };
        assert_eq!(wrong_peaks.validate(), Err(Error::BadAudit));

        let empty_probe = [Probe { ids: &[] }];
        let bad_prompt = Request {
            probes: &empty_probe,
            peaks: &peaks,
            ..good
        };
        assert_eq!(bad_prompt.validate(), Err(Error::BadAuditPrompt));

        let too_many_neurons = vec![neuron(); MAX_NEURONS + 1];
        let too_large = Request {
            neurons: &too_many_neurons,
            probes: &probes,
            peaks: &[],
            ..Request::default()
        };
        assert_eq!(too_large.validate(), Err(Error::AuditTooLarge));
        assert_eq!(Error::BadAuditPrompt.name(), "BadAuditPrompt");
        assert_eq!(Error::BadAudit.to_string(), "BadAudit");
    }
}
