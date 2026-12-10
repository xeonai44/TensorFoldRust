//! Complete actual-route observations. A missing close or a partial window is
//! rejected by the locality tool.
//!
//! Port of `zig/src/core/fsr/trace.zig` (111 lines): the trace writes one JSON
//! document line by line through a [`Sink`], and its own refusals join the
//! sink's error.

/// The trace's own refusals (upstream's inferred set).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TraceError {
    InvalidTraceHeader,
    InvalidTraceRoute,
    InvalidTraceOrder,
    InvalidExpert,
    IncompleteTrace,
}

impl std::fmt::Display for TraceError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            TraceError::InvalidTraceHeader => "InvalidTraceHeader",
            TraceError::InvalidTraceRoute => "InvalidTraceRoute",
            TraceError::InvalidTraceOrder => "InvalidTraceOrder",
            TraceError::InvalidExpert => "InvalidExpert",
            TraceError::IncompleteTrace => "IncompleteTrace",
        })
    }
}

impl std::error::Error for TraceError {}

/// The trace's output (upstream's `Sink`): its failure joins the trace's.
pub trait Sink {
    type Error: From<TraceError>;
    fn write(&mut self, text: &str) -> Result<(), Self::Error>;
}

/// The observed mode of a window (trace.zig:16).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Mode {
    #[default]
    Decode,
    Prompt,
    Batch,
    Mtp,
}

impl Mode {
    fn as_str(self) -> &'static str {
        match self {
            Mode::Decode => "decode",
            Mode::Prompt => "prompt",
            Mode::Batch => "batch",
            Mode::Mtp => "mtp",
        }
    }
}

/// The one-MTP-stage trace (trace.zig:3 Trace).
pub type Trace<S> = TraceOf<S, 1, 0>;

/// The trace writer (trace.zig:7 TraceOf): a window is a begin, its layers'
/// routes in order, and an end.
pub struct TraceOf<S: Sink, const MTP_LAYERS: usize, const MTP_EXPERTS: usize> {
    sink: S,
    layers: usize,
    experts: usize,
    windows: usize,
    next: Option<usize>,
    mode: Mode,
    failed: bool,
}

impl<S: Sink, const MTP_LAYERS: usize, const MTP_EXPERTS: usize>
    TraceOf<S, MTP_LAYERS, MTP_EXPERTS>
{
    /// Write the header and prepare the first window (trace.zig:19 init).
    ///
    /// # Errors
    /// [`TraceError::InvalidTraceHeader`] for a zero layer, expert or stride
    /// count, or a layer count that does not fit; the sink's own error.
    pub fn init(
        sink: S,
        layers: usize,
        experts: usize,
        stride: usize,
        checkpoint: u64,
    ) -> Result<Self, S::Error> {
        const {
            assert!(MTP_LAYERS > 0, "MTP trace stages must be positive");
        }
        if layers == 0 || experts == 0 || stride == 0 {
            return Err(TraceError::InvalidTraceHeader.into());
        }
        let total = layers
            .checked_add(MTP_LAYERS)
            .ok_or(TraceError::InvalidTraceHeader)?;
        let mut s = TraceOf {
            sink,
            layers,
            experts,
            windows: 0,
            next: None,
            mode: Mode::Decode,
            failed: false,
        };
        s.print(format!(
            "{{\"format\":\"tensorfold-fsr-v1\",\"layers\":{total},\"experts\":{experts},\"slot_bytes\":{stride},\"checkpoint\":\"{checkpoint:x}\",\"workload\":\"native-serving\",\"modes\":{{\"decode\":["
        ))?;
        s.indices(layers)?;
        s.sink.write("],\"prompt\":[")?;
        s.indices(layers)?;
        s.sink.write("],\"batch\":[")?;
        s.indices(layers)?;
        if MTP_LAYERS == 1 && MTP_EXPERTS == 0 {
            s.print(format!("],\"mtp\":[{layers}]}}}}\n"))?;
        } else {
            s.sink.write("],\"mtp\":[")?;
            for (n, i) in (layers..total).enumerate() {
                s.print(format!("{}{i}", if n == 0 { "" } else { "," }))?;
            }
            s.sink.write("]}")?;
            if MTP_EXPERTS != 0 {
                s.print(format!(",\"mtp_experts\":{MTP_EXPERTS}"))?;
            }
            s.sink.write("}\n")?;
        }
        Ok(s)
    }

    fn print(&mut self, text: String) -> Result<(), S::Error> {
        self.sink.write(&text)
    }

    fn indices(&mut self, n: usize) -> Result<(), S::Error> {
        for i in 0..n {
            self.print(format!("{}{i}", if i == 0 { "" } else { "," }))?;
        }
        Ok(())
    }

    /// A route with one row and one stream (trace.zig:50 route).
    ///
    /// # Errors
    /// As [`TraceOf::route_meta`].
    pub fn route(&mut self, mode: Mode, layer: usize, ids: &[u32]) -> Result<(), S::Error> {
        self.route_meta(mode, layer, ids, 1, 1)
    }

    /// One layer's complete router rows; a failed call poisons the trace
    /// (trace.zig:54 routeMeta).
    ///
    /// # Errors
    /// [`TraceError::InvalidTraceRoute`] for an empty row set, zero rows or
    /// streams, or after an earlier failure; [`TraceError::InvalidTraceOrder`]
    /// for a layer out of order or a mode change mid-window;
    /// [`TraceError::InvalidExpert`] for an id outside the mode's expert count;
    /// the sink's own error.
    pub fn route_meta(
        &mut self,
        mode: Mode,
        layer: usize,
        ids: &[u32],
        rows: usize,
        streams: usize,
    ) -> Result<(), S::Error> {
        let result = self.route_inner(mode, layer, ids, rows, streams);
        if result.is_err() {
            self.failed = true;
        }
        result
    }

    fn route_inner(
        &mut self,
        mode: Mode,
        layer: usize,
        ids: &[u32],
        rows: usize,
        streams: usize,
    ) -> Result<(), S::Error> {
        if self.failed || ids.is_empty() || rows == 0 || streams == 0 {
            return Err(TraceError::InvalidTraceRoute.into());
        }
        if self.next.is_none() {
            let expected = if mode == Mode::Mtp { self.layers } else { 0 };
            if layer != expected {
                return Err(TraceError::InvalidTraceOrder.into());
            }
            self.mode = mode;
            self.next = Some(layer);
            self.print(format!(
                "{{\"event\":\"begin\",\"window\":{},\"mode\":\"{}\",\"rows\":{rows},\"streams\":{streams}}}\n",
                self.windows,
                mode.as_str()
            ))?;
        }
        if self.mode != mode || self.next != Some(layer) {
            return Err(TraceError::InvalidTraceOrder.into());
        }
        let limit = if mode == Mode::Mtp && MTP_EXPERTS != 0 {
            MTP_EXPERTS
        } else {
            self.experts
        };
        for id in ids {
            if *id as usize >= limit {
                return Err(TraceError::InvalidExpert.into());
            }
        }
        self.print(format!(
            "{{\"event\":\"route\",\"window\":{},\"layer\":{layer},\"ids\":[",
            self.windows
        ))?;
        for (i, id) in ids.iter().enumerate() {
            self.print(format!("{}{id}", if i == 0 { "" } else { "," }))?;
        }
        self.sink.write("]}\n")?;
        let end = self.layers + if mode == Mode::Mtp { MTP_LAYERS } else { 0 };
        if layer + 1 == end {
            self.print(format!(
                "{{\"event\":\"end\",\"window\":{}}}\n",
                self.windows
            ))?;
            self.windows += 1;
            self.next = None;
        } else {
            self.next = Some(layer + 1);
        }
        Ok(())
    }

    /// Close the document, refusing an incomplete window or a failed trace
    /// (trace.zig:77 close).
    ///
    /// # Errors
    /// [`TraceError::IncompleteTrace`] with a window open or after a failure;
    /// the sink's own error.
    pub fn close(&mut self) -> Result<(), S::Error> {
        if self.failed || self.next.is_some() {
            return Err(TraceError::IncompleteTrace.into());
        }
        self.print(format!(
            "{{\"event\":\"closed\",\"windows\":{}}}\n",
            self.windows
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;

    impl Sink for &RefCell<Vec<u8>> {
        type Error = TraceError;
        fn write(&mut self, text: &str) -> Result<(), TraceError> {
            self.borrow_mut().extend_from_slice(text.as_bytes());
            Ok(())
        }
    }

    /// Upstream's walk (trace.zig:84).
    #[test]
    fn the_trace_includes_hits_and_refuses_an_incomplete_or_reordered_window() {
        let bytes = RefCell::new(Vec::new());
        let mut trace = Trace::init(&bytes, 2, 4, 96, 42).unwrap();
        trace.route(Mode::Decode, 0, &[1, 1, 3]).unwrap();
        assert_eq!(trace.close(), Err(TraceError::IncompleteTrace));
        trace.route(Mode::Decode, 1, &[1, 2]).unwrap();
        trace.route(Mode::Mtp, 2, &[3]).unwrap();
        trace.close().unwrap();
        let text = String::from_utf8(bytes.borrow().clone()).unwrap();
        for line in text.lines() {
            serde_json::from_str::<serde_json::Value>(line).unwrap();
        }
        assert!(text.contains("\"ids\":[1,1,3]"));
        assert!(text.ends_with("{\"event\":\"closed\",\"windows\":2}\n"));
        trace.route(Mode::Prompt, 0, &[0]).unwrap();
        assert_eq!(
            trace.route(Mode::Prompt, 0, &[1]),
            Err(TraceError::InvalidTraceOrder)
        );
        assert_eq!(trace.close(), Err(TraceError::IncompleteTrace));
    }

    /// Upstream's plan golden (trace_stages_test.zig:13): the layout-independent
    /// fields equal the fixture. `metadata` counts the port's own struct
    /// layouts, so it is not compared (the fixture pins Zig's).
    #[cfg(target_os = "macos")] // the FSR arena and plan are the Metal backend's
    #[test]
    fn the_flashnext_plan_matches_the_golden_layout_independent_fields() {
        let p = crate::fsr_plan::pool(
            8 << 30,
            [
                819200, 102400, 102400, 819200, 102400, 102400, 819200, 102400, 102400,
            ],
            49 * 512,
            512,
        )
        .unwrap();
        let golden: serde_json::Value =
            serde_json::from_str(include_str!("../fixtures/flashnext-plan.json")).unwrap();
        assert_eq!(golden["requested"].as_u64().unwrap(), p.requested);
        assert_eq!(golden["slots"].as_u64().unwrap(), p.slots as u64);
        assert_eq!(golden["stride"].as_u64().unwrap(), p.stride);
        assert_eq!(golden["slabs"].as_u64().unwrap(), p.slabs);
        assert_eq!(golden["unused"].as_u64().unwrap(), p.unused);
    }

    /// Upstream's FlashNext trace golden (trace_stages_test.zig:13): every mode's
    /// window over 48 layers plus one MTP route equals the supplied bytes.
    #[test]
    fn the_flashnext_trace_equals_the_supplied_golden_bytes() {
        let bytes = RefCell::new(Vec::new());
        let mut trace = Trace::init(&bytes, 48, 512, 3072000, 0xabc).unwrap();
        for mode in [Mode::Decode, Mode::Prompt, Mode::Batch] {
            for layer in 0..48 {
                trace.route_meta(mode, layer, &[0, 9, 511], 2, 2).unwrap();
            }
        }
        trace.route(Mode::Mtp, 48, &[5, 511]).unwrap();
        trace.close().unwrap();
        assert_eq!(
            String::from_utf8(bytes.borrow().clone()).unwrap(),
            include_str!("../fixtures/flashnext-trace.jsonl")
        );
    }

    /// Upstream's MTP stages golden (trace_stages_test.zig:29): three MTP stages
    /// with their own expert range, window by window.
    #[test]
    fn the_trace_includes_all_three_mtp_stages_with_their_own_expert_range() {
        let bytes = RefCell::new(Vec::new());
        let mut trace = TraceOf::<_, 3, 128>::init(&bytes, 40, 384, 18800640, 0xdef).unwrap();
        for layer in 0..40 {
            trace.route(Mode::Decode, layer, &[0, 383]).unwrap();
        }
        trace.route(Mode::Mtp, 40, &[127]).unwrap();
        assert_eq!(trace.close(), Err(TraceError::IncompleteTrace));
        trace.route(Mode::Mtp, 41, &[0, 127]).unwrap();
        assert_eq!(trace.close(), Err(TraceError::IncompleteTrace));
        trace.route(Mode::Mtp, 42, &[1]).unwrap();
        trace.close().unwrap();
        assert_eq!(
            String::from_utf8(bytes.borrow().clone()).unwrap(),
            include_str!("../fixtures/mtp-stages.jsonl")
        );
        assert_eq!(trace.windows, 2);
    }

    /// Upstream's multi-stage refusals (trace_stages_test.zig:44).
    #[test]
    fn the_multi_stage_trace_refuses_a_missing_reordered_or_out_of_range_stage() {
        for case in 0..5 {
            let bytes = RefCell::new(Vec::new());
            let mut trace = TraceOf::<_, 3, 128>::init(&bytes, 40, 384, 18800640, 0xdef).unwrap();
            match case {
                0 => assert_eq!(
                    trace.route(Mode::Mtp, 41, &[0]),
                    Err(TraceError::InvalidTraceOrder)
                ),
                1 => {
                    trace.route(Mode::Mtp, 40, &[0]).unwrap();
                    assert_eq!(
                        trace.route(Mode::Mtp, 42, &[0]),
                        Err(TraceError::InvalidTraceOrder)
                    );
                }
                2 => {
                    trace.route(Mode::Mtp, 40, &[0]).unwrap();
                    assert_eq!(
                        trace.route(Mode::Decode, 0, &[0]),
                        Err(TraceError::InvalidTraceOrder)
                    );
                }
                3 => assert_eq!(
                    trace.route(Mode::Mtp, 40, &[128]),
                    Err(TraceError::InvalidExpert)
                ),
                4 => assert_eq!(
                    trace.route(Mode::Decode, 0, &[384]),
                    Err(TraceError::InvalidExpert)
                ),
                _ => unreachable!(),
            }
            assert_eq!(trace.close(), Err(TraceError::IncompleteTrace));
        }
        let bytes = RefCell::new(Vec::new());
        assert_eq!(
            TraceOf::<_, 3, 128>::init(&bytes, 0, 384, 18800640, 0).err(),
            Some(TraceError::InvalidTraceHeader)
        );
        assert_eq!(
            TraceOf::<_, 3, 128>::init(&bytes, usize::MAX, 384, 18800640, 0).err(),
            Some(TraceError::InvalidTraceHeader)
        );
        assert_eq!(bytes.borrow().len(), 0);
    }
}
