//! Optional request-owned observations of completed target prompt passes,
//! independent of backend arithmetic.
//!
//! Port of `zig/src/core/lanes/prefill_widths.zig` (11 lines).

/// The request's observation list and its failure mark (upstream's
/// `anytype` stream fields).
pub trait PrefillStream {
    fn prefill_widths(&mut self) -> &mut Vec<u32>;
    fn prefill_widths_failed(&self) -> bool;
    fn set_prefill_widths_failed(&mut self, failed: bool);
}

/// Record one completed pass's rows; an observation failure never fails
/// inference or reports a partial list (upstream prefill_widths.zig:5
/// completed).
pub fn completed(stream: &mut impl PrefillStream, rows: usize) {
    if stream.prefill_widths_failed() {
        return;
    }
    stream.prefill_widths().push(rows as u32);
    let _ = stream;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Default)]
    struct S {
        widths: Vec<u32>,
        failed: bool,
    }

    impl PrefillStream for S {
        fn prefill_widths(&mut self) -> &mut Vec<u32> {
            &mut self.widths
        }
        fn prefill_widths_failed(&self) -> bool {
            self.failed
        }
        fn set_prefill_widths_failed(&mut self, failed: bool) {
            self.failed = failed;
        }
    }

    #[test]
    fn a_failed_stream_records_nothing_more() {
        let mut s = S::default();
        completed(&mut s, 128);
        completed(&mut s, 64);
        assert_eq!(s.widths, [128, 64]);
        s.failed = true;
        completed(&mut s, 32);
        assert_eq!(s.widths, [128, 64]);
    }
}
