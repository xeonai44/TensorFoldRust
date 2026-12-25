//! An explicit, read-only forward probe; outputs belong to the caller until
//! the queue sends done.
//!
//! Port of `zig/src/core/pocket_audit.zig` (28 lines), the audit payload
//! referenced by `learning_api.zig`'s `LearnRequest.audit`. Zig's
//! `completed: ?*bool` out-pointer becomes a shared atomic flag so the
//! borrowed request keeps its `Copy` shape and the learner can report
//! completion across threads. Zig's `peaks: []Peak` out-slice becomes a
//! shared [`Peaks`] buffer for the same reason: the lane host copies the
//! request into an owned queued lesson while the caller still waits for the
//! done event and then reads the peaks it passed in.

use crate::learn::Neuron;
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex, OnceLock};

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

/// A request's peak output rows, shared between the caller's borrowed
/// request and the lane host's owned copy. Upstream's `peaks: []Peak`
/// out-slice is mutated by the learner and read by the caller after the
/// queue sends `done`; the shared mutex keeps that contract safe across the
/// engine thread.
#[derive(Clone, Debug, Default)]
pub struct Peaks(Arc<Mutex<Vec<Peak>>>);

impl Peaks {
    /// A shared buffer holding a copy of `peaks` (the caller's out-slice).
    pub fn new(peaks: Vec<Peak>) -> Peaks {
        Peaks(Arc::new(Mutex::new(peaks)))
    }

    /// `len` zeroed peaks.
    pub fn zeros(len: usize) -> Peaks {
        Peaks::new(vec![Peak::default(); len])
    }

    /// The number of peaks the buffer holds.
    pub fn len(&self) -> usize {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).len()
    }

    /// Whether the buffer holds no peaks.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// A copy of the buffer's current contents.
    pub fn snapshot(&self) -> Vec<Peak> {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    /// Write one peak at `index` (out of range is ignored).
    pub fn set(&self, index: usize, peak: Peak) {
        let mut guard = self.0.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(slot) = guard.get_mut(index) {
            *slot = peak;
        }
    }

    /// Replace the buffer's contents with `peaks`.
    pub fn write(&self, peaks: &[Peak]) {
        let mut guard = self.0.lock().unwrap_or_else(|e| e.into_inner());
        let n = guard.len().min(peaks.len());
        guard[..n].copy_from_slice(&peaks[..n]);
    }

    /// Copy the buffer into `out` (returning whether lengths matched).
    pub fn copy_to(&self, out: &mut [Peak]) -> bool {
        let guard = self.0.lock().unwrap_or_else(|e| e.into_inner());
        if guard.len() != out.len() {
            return false;
        }
        out.copy_from_slice(&guard);
        true
    }
}

fn empty_peaks() -> &'static Peaks {
    static EMPTY: OnceLock<Peaks> = OnceLock::new();
    EMPTY.get_or_init(Peaks::default)
}

/// A read-only audit request: probe prompts (and probe-only mode), with the
/// neurons and peak outputs the caller supplied.
///
/// Upstream: `pocket_audit.zig:7  pub const Request`.
#[derive(Clone, Copy, Debug)]
pub struct Request<'a> {
    pub probe_only: bool,
    /// Upstream's `completed: ?*bool` out-pointer; the port uses a shared
    /// atomic flag so the request can stay `Copy` across the learner queue.
    pub completed: Option<&'a Arc<AtomicBool>>,
    pub neurons: &'a [Neuron],
    pub probes: &'a [Probe<'a>],
    /// Upstream's `peaks: []Peak` out-slice: a shared buffer so the lane
    /// host's owned copy writes back to the caller's rows.
    pub peaks: &'a Peaks,
}

impl<'a> Default for Request<'a> {
    /// Mirrors the Zig defaults (`probe_only = false`, no outputs, empty
    /// slices).
    fn default() -> Request<'a> {
        Request {
            probe_only: false,
            completed: None,
            neurons: &[],
            probes: &[],
            peaks: empty_peaks(),
        }
    }
}

/// The owned form of a [`Request`] carried through the lane host's lesson
/// queue and handed to the learner (`OwnedLesson.audit`). Its shared
/// handles clone the caller's flags and peak buffer, so a learner writing
/// through the owned audit updates what the waiting caller holds.
#[derive(Clone, Debug, Default)]
pub struct OwnedAudit {
    pub probe_only: bool,
    pub completed: Option<Arc<AtomicBool>>,
    pub neurons: Vec<Neuron>,
    pub probes: Vec<Vec<u32>>,
    pub peaks: Peaks,
}

impl OwnedAudit {
    /// Copy a borrowed audit request off the caller's frame, keeping its
    /// shared completion flag and peak buffer.
    pub fn from_borrowed(request: &Request<'_>) -> OwnedAudit {
        OwnedAudit {
            probe_only: request.probe_only,
            completed: request.completed.cloned(),
            neurons: request.neurons.to_vec(),
            probes: request
                .probes
                .iter()
                .map(|p| p.ids.to_vec())
                .collect(),
            peaks: request.peaks.clone(),
        }
    }

    /// The audit request's structural validation (see [`validate`]).
    ///
    /// # Errors
    /// `BadAudit`, `AuditTooLarge` or `BadAuditPrompt` for a malformed
    /// request.
    pub fn validate(&self) -> Result<(), Error> {
        let probes: Vec<Probe<'_>> = self
            .probes
            .iter()
            .map(|ids| Probe { ids })
            .collect();
        validate_parts(
            self.probe_only,
            &self.neurons,
            &probes,
            self.peaks.len(),
        )
    }

    /// Write one peak for probe `probe_index` and neuron `neuron_index` in
    /// the row-major order upstream's `peaks[probe * neurons + neuron]`
    /// uses.
    pub fn set_peak(&self, probe_index: usize, neuron_index: usize, peak: Peak) {
        self.peaks
            .set(probe_index * self.neurons.len() + neuron_index, peak);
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

fn validate_parts(
    probe_only: bool,
    neurons: &[Neuron],
    probes: &[Probe<'_>],
    peaks_len: usize,
) -> Result<(), Error> {
    if probe_only {
        if !neurons.is_empty() || !probes.is_empty() || peaks_len != 0 {
            return Err(Error::BadAudit);
        }
        return Ok(());
    }
    if neurons.is_empty()
        || neurons.len() > MAX_NEURONS
        || probes.is_empty()
        || probes.len() > MAX_PROBES
    {
        return Err(Error::AuditTooLarge);
    }
    if peaks_len != neurons.len() * probes.len() {
        return Err(Error::BadAudit);
    }
    for probe in probes {
        if probe.ids.is_empty() || probe.ids.len() > MAX_PROMPT_IDS {
            return Err(Error::BadAuditPrompt);
        }
    }
    Ok(())
}

/// Validate an audit request (upstream's `Request.validate` free function
/// shape).
///
/// # Errors
/// `BadAudit`, `AuditTooLarge` or `BadAuditPrompt` for a malformed request.
pub fn validate(r: &Request<'_>) -> Result<(), Error> {
    validate_parts(r.probe_only, r.neurons, r.probes, r.peaks.len())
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
        let peaks = Peaks::new(vec![Peak {
            activation: 0.25,
            row: 3,
        }]);
        let good = Request {
            neurons: &neurons,
            probes: &probes,
            peaks: &peaks,
            ..Request::default()
        };
        assert_eq!(good.validate(), Ok(()));

        let empty_peaks = Peaks::default();
        let wrong_peaks = Request {
            peaks: &empty_peaks,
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
            peaks: &empty_peaks,
            ..Request::default()
        };
        assert_eq!(too_large.validate(), Err(Error::AuditTooLarge));
        assert_eq!(Error::BadAuditPrompt.name(), "BadAuditPrompt");
        assert_eq!(Error::BadAudit.to_string(), "BadAudit");
    }

    /// Port-added: the owned audit shares the completion flag and peak
    /// buffer with the borrowed request, so a learner writing through the
    /// owned copy reaches the caller's waiting handles.
    #[test]
    fn owned_audit_shares_completed_and_peaks_with_the_borrowed_request() {
        let neurons = [neuron()];
        let ids = [4u32, 5, 6];
        let probes = [Probe { ids: &ids }];
        let completed = Arc::new(AtomicBool::new(false));
        let peaks = Peaks::new(vec![Peak::default()]);
        let borrowed = Request {
            completed: Some(&completed),
            neurons: &neurons,
            probes: &probes,
            peaks: &peaks,
            ..Request::default()
        };
        let owned = OwnedAudit::from_borrowed(&borrowed);
        assert_eq!(owned.neurons, neurons.to_vec());
        assert_eq!(owned.probes, vec![vec![4, 5, 6]]);
        assert_eq!(owned.validate(), Ok(()));
        owned.set_peak(0, 0, Peak {
            activation: 0.75,
            row: 9,
        });
        if let Some(done) = &owned.completed {
            done.store(true, std::sync::atomic::Ordering::Release);
        }
        assert_eq!(
            peaks.snapshot(),
            vec![Peak {
                activation: 0.75,
                row: 9,
            }]
        );
        assert!(completed.load(std::sync::atomic::Ordering::Acquire));
        assert_eq!(peaks.len(), 1);
        assert!(!peaks.is_empty());
        assert!(!Peaks::zeros(2).is_empty());
        let mut out = [Peak::default()];
        assert!(peaks.copy_to(&mut out));
        assert_eq!(out[0].activation, 0.75);
        let replacement = Peaks::zeros(2);
        replacement.write(&[
            Peak {
                activation: 1.0,
                row: 1,
            },
            Peak {
                activation: 2.0,
                row: 2,
            },
        ]);
        assert_eq!(replacement.snapshot()[1].row, 2);
    }
}
