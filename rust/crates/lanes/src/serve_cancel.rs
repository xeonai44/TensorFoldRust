//! A request's cancellation hook at a tower's checkpoints, on the lanes' own
//! `CancelCheck`.
//!
//! Port of `zig/src/hip_serve/cancel.zig` (155 lines) and its five host tests.
//! The raw pointer/function hook becomes `&mut dyn CancelCheck`; the generic
//! `Stream`/`Event` channel become the safe `SyncStream`/`EdgeEvent` traits.

use crate::stream::CancelCheck;

/// Why a cancellation checkpoint refused (`cancel.zig:5-8` errors).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CancelError {
    Cancelled,
    /// A stream synchronize failed (upstream's anyerror, here with its name).
    Stream(String),
}

impl std::fmt::Display for CancelError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            CancelError::Cancelled => f.write_str("Cancelled"),
            CancelError::Stream(e) => f.write_str(e),
        }
    }
}

impl std::error::Error for CancelError {}

/// The stream operation the checkpoints call (`cancel.zig:11` `anytype`'s
/// synchronize).
pub trait SyncStream {
    /// # Errors
    /// The stream's synchronize refusal.
    fn synchronize(&mut self) -> Result<(), CancelError>;
}

/// `error.Cancelled` when the hook says the request left; a null hook never
/// cancels (`cancel.zig:5  pub fn poll`).
///
/// # Errors
/// [`CancelError::Cancelled`].
pub fn poll(hook: Option<&mut dyn CancelCheck>) -> Result<(), CancelError> {
    if let Some(h) = hook
        && h.is_cancelled()
    {
        return Err(CancelError::Cancelled);
    }
    Ok(())
}

/// With a hook: finish the stream's queued work, then poll, so a cancelled
/// request frees idle buffers; null: neither (`cancel.zig:10  pub fn drain`).
///
/// # Errors
/// The stream's synchronize refusal or [`CancelError::Cancelled`].
pub fn drain(
    stream: &mut dyn SyncStream,
    hook: Option<&mut dyn CancelCheck>,
) -> Result<(), CancelError> {
    if hook.is_none() {
        return Ok(());
    }
    stream.synchronize()?;
    poll(hook)
}

/// One layer edge's event (`cancel.zig:16` comptime Event).
pub trait EdgeEvent<S> {
    /// # Errors
    /// The event's record refusal.
    fn record(&mut self, stream: &mut S) -> Result<(), CancelError>;
    /// # Errors
    /// The event's synchronize refusal.
    fn synchronize(&mut self, stream: &mut S) -> Result<(), CancelError>;
}

/// A long prompt chunk's layer edges: polled with the next layer queued
/// behind the running one, not a drain an edge
/// (`cancel.zig:15  pub fn Layers`).
pub struct Layers<S: SyncStream, E: EdgeEvent<S>> {
    pub stream: S,
    /// None: each edge drains the stream, then polls.
    pub events: Option<[E; 2]>,
    pub edges: usize,
}

impl<S: SyncStream, E: EdgeEvent<S>> Layers<S, E> {
    pub fn new(stream: S) -> Layers<S, E> {
        Layers {
            stream,
            events: None,
            edges: 0,
        }
    }

    pub fn with_events(stream: S, events: [E; 2]) -> Layers<S, E> {
        Layers {
            stream,
            events: Some(events),
            edges: 0,
        }
    }

    /// After a layer's launches: wait for the layer before it, then poll; a
    /// cancel drains the stream, then returns
    /// (`cancel.zig:22  pub fn edge`).
    ///
    /// # Errors
    /// [`CancelError::Cancelled`] or the stream/event refusal.
    pub fn edge(&mut self, left: &mut dyn FnMut() -> bool) -> Result<(), CancelError> {
        let Some(events) = self.events.as_mut() else {
            self.stream.synchronize()?;
            if left() {
                return Err(CancelError::Cancelled);
            }
            return Ok(());
        };
        let cur = self.edges % 2;
        events[cur].record(&mut self.stream)?;
        if self.edges > 0 {
            let prev = (self.edges - 1) % 2;
            events[prev].synchronize(&mut self.stream)?;
        }
        self.edges += 1;
        if !left() {
            return Ok(());
        }
        self.stream.synchronize()?; // the queued layer finishes, so the pass unwinds over idle buffers
        Err(CancelError::Cancelled)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::{Cell, RefCell};
    use std::rc::Rc;

    /// `cancel.zig:43  const Mock`, shared between the stream and the hook
    /// handles (upstream's pointer + fn hook).
    struct MockState {
        queued: bool,
        synchronizations: usize,
        polls: usize,
        polled_before_drain: bool,
        fail_sync: bool,
        left: bool,
    }

    impl Default for MockState {
        fn default() -> MockState {
            MockState {
                queued: true,
                synchronizations: 0,
                polls: 0,
                polled_before_drain: false,
                fail_sync: false,
                left: true,
            }
        }
    }

    #[derive(Clone)]
    struct Mock(Rc<RefCell<MockState>>);

    impl Mock {
        fn new() -> (Mock, Mock) {
            let rc = Rc::new(RefCell::new(MockState::default()));
            (Mock(rc.clone()), Mock(rc))
        }
        fn with(state: MockState) -> (Mock, Mock) {
            let rc = Rc::new(RefCell::new(state));
            (Mock(rc.clone()), Mock(rc))
        }
    }

    impl SyncStream for Mock {
        fn synchronize(&mut self) -> Result<(), CancelError> {
            let mut m = self.0.borrow_mut();
            if m.fail_sync {
                return Err(CancelError::Stream("HipFailed".into()));
            }
            m.synchronizations += 1;
            m.queued = false;
            Ok(())
        }
    }

    impl CancelCheck for Mock {
        fn is_cancelled(&mut self) -> bool {
            let mut m = self.0.borrow_mut();
            m.polls += 1;
            m.polled_before_drain = m.polled_before_drain || m.queued;
            m.left
        }
    }

    /// Mirrors `cancel.zig:62` test "a null hook neither synchronizes nor
    /// polls, so a tower without one stays asynchronous".
    #[test]
    fn null_hook_neither_syncs_nor_polls() {
        let (mut stream, _hook) = Mock::new();
        drain(&mut stream, None).unwrap();
        poll(None).unwrap();
        let m = stream.0.borrow();
        assert_eq!(0, m.synchronizations);
        assert!(m.queued);
    }

    /// Mirrors `cancel.zig:72` test "a hook drains the stream before it polls,
    /// and a left request cancels".
    #[test]
    fn hook_drains_before_poll_and_left_cancels() {
        let (mut stream, mut hook) = Mock::new();
        assert_eq!(Err(CancelError::Cancelled), drain(&mut stream, Some(&mut hook)));
        let m = stream.0.borrow();
        assert_eq!(1, m.synchronizations);
        assert_eq!(1, m.polls);
        assert!(!m.queued && !m.polled_before_drain);
        drop(m);
        let (mut stream, mut hook) = Mock::with(MockState {
            left: false,
            ..MockState::default()
        });
        drain(&mut stream, Some(&mut hook)).unwrap();
        poll(Some(&mut hook)).unwrap();
        assert_eq!(2, stream.0.borrow().polls);
    }

    /// Mirrors `cancel.zig:85` test "a failed synchronize is the error, and the
    /// hook is not polled".
    #[test]
    fn failed_sync_is_error_without_poll() {
        let (mut stream, mut hook) = Mock::with(MockState {
            fail_sync: true,
            ..MockState::default()
        });
        assert_eq!(
            Err(CancelError::Stream("HipFailed".into())),
            drain(&mut stream, Some(&mut hook))
        );
        assert_eq!(0, stream.0.borrow().polls);
    }

    /// Layer-edge stream and its two events, counted
    /// (`cancel.zig:95  const Edges`).
    struct Edges {
        drains: usize,
        records: usize,
        waits: usize,
        recorded: usize,
        waited: usize,
    }

    impl Default for Edges {
        fn default() -> Edges {
            Edges {
                drains: 0,
                records: 0,
                waits: 0,
                recorded: 9,
                waited: 9,
            }
        }
    }

    impl SyncStream for Edges {
        fn synchronize(&mut self) -> Result<(), CancelError> {
            self.drains += 1;
            Ok(())
        }
    }

    struct Event {
        id: usize,
    }

    impl EdgeEvent<Edges> for Event {
        fn record(&mut self, e: &mut Edges) -> Result<(), CancelError> {
            e.records += 1;
            e.recorded = self.id;
            Ok(())
        }
        fn synchronize(&mut self, e: &mut Edges) -> Result<(), CancelError> {
            e.waits += 1;
            e.waited = self.id;
            Ok(())
        }
    }

    /// Mirrors `cancel.zig:120` test "layer edges keep one layer queued: each
    /// waits for the layer before it, and only a cancel drains".
    #[test]
    fn layer_edges_wait_one_behind_and_only_cancel_drains() {
        let mut l = Layers::<Edges, Event>::with_events(
            Edges::default(),
            [Event { id: 0 }, Event { id: 1 }],
        );
        let polls = Rc::new(Cell::new(0usize));
        let left_at = Rc::new(Cell::new(usize::MAX));
        let mut left = || {
            polls.set(polls.get() + 1);
            polls.get() >= left_at.get()
        };
        l.edge(&mut left).unwrap();
        assert_eq!(0, l.stream.waits); // the first layer has none before it
        for i in 1..5 {
            l.edge(&mut left).unwrap();
            assert_eq!(i % 2, l.stream.recorded);
            assert_eq!((i - 1) % 2, l.stream.waited);
        }
        assert_eq!(5, l.stream.records);
        assert_eq!(4, l.stream.waits);
        assert_eq!(0, l.stream.drains);
        left_at.set(polls.get() + 1);
        assert_eq!(Err(CancelError::Cancelled), l.edge(&mut left));
        assert_eq!(1, l.stream.drains);
        assert_eq!(6, l.stream.records);
    }

    /// Mirrors `cancel.zig:140` test "layer edges without events drain the
    /// stream at each edge, then poll".
    #[test]
    fn layer_edges_without_events_drain_then_poll() {
        let mut l = Layers::<Edges, Event>::new(Edges::default());
        let polls = Rc::new(Cell::new(0usize));
        let mut left = || {
            polls.set(polls.get() + 1);
            polls.get() >= 3
        };
        l.edge(&mut left).unwrap();
        l.edge(&mut left).unwrap();
        assert_eq!(Err(CancelError::Cancelled), l.edge(&mut left));
        assert_eq!(3, l.stream.drains);
        assert_eq!(3, polls.get());
        assert_eq!(0, l.stream.records);
    }
}
