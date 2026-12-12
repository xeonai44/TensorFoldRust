//! One output head per span, with a full-vocabulary stride only when heads
//! differ in the batch.
//!
//! Port of `zig/src/families/nemotron/cuda_mtp_projection.zig` (17 lines).

/// Which vocabulary a span's head covers.
///
/// Upstream: `cuda_mtp_projection.zig:2  pub const Vocab`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Vocab {
    Subset,
    Full,
}

impl Vocab {
    fn index(self) -> usize {
        match self {
            Vocab::Subset => 0,
            Vocab::Full => 1,
        }
    }
}

/// One head span: which vocabulary its head covers.
pub struct Span {
    pub vocab: Vocab,
}

/// The dense projection the spans run through; upstream takes it as
/// `anytype` and calls `dense` with addresses and a row count.
pub trait Dense {
    /// The dense call's own error.
    type Error;

    /// Projects `count` rows from `xs` through `head` into `logits`.
    ///
    /// # Errors
    /// Whatever the backend's dense launch fails with.
    fn dense(
        &mut self,
        row: u64,
        xs: u64,
        head: u64,
        logits: u64,
        count: usize,
    ) -> Result<(), Self::Error>;
}

/// A projection failure: no spans, or the dense call's own error.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProjectError<E> {
    EmptyHeadSpans,
    Dense(E),
}

/// Projects every span's head, returning the stride used: a shared vocabulary
/// takes one dense call with the whole span count and its own width, a batch
/// whose heads differ takes one call a span with the full-vocabulary width.
///
/// Upstream: `cuda_mtp_projection.zig:3  pub fn project`.
///
/// # Errors
/// [`ProjectError::EmptyHeadSpans`] for no spans; [`ProjectError::Dense`] for
/// the first dense error.
#[expect(
    clippy::too_many_arguments,
    reason = "upstream's address-arithmetic signature has eight parameters"
)]
pub fn project<O: Dense>(
    o: &mut O,
    spans: &[Span],
    heads: [u64; 2],
    widths: [usize; 2],
    row: u64,
    xs: u64,
    logits: u64,
    d: u64,
) -> Result<usize, ProjectError<O::Error>> {
    let Some(first) = spans.first() else {
        return Err(ProjectError::EmptyHeadSpans);
    };
    if spans.iter().all(|s| s.vocab == first.vocab) {
        let index = first.vocab.index();
        o.dense(row, xs, heads[index], logits, spans.len())
            .map_err(ProjectError::Dense)?;
        return Ok(widths[index]);
    }
    for (k, s) in spans.iter().enumerate() {
        let k = k as u64;
        o.dense(
            row + k * d * 2,
            xs + k * d / 64 * 4,
            heads[s.vocab.index()],
            logits + k * widths[1] as u64 * 2,
            1,
        )
        .map_err(ProjectError::Dense)?;
    }
    Ok(widths[1])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Default)]
    struct Rec {
        calls: Vec<(u64, u64, u64, u64, usize)>,
        fail: bool,
    }

    impl Dense for Rec {
        type Error = &'static str;

        fn dense(
            &mut self,
            row: u64,
            xs: u64,
            head: u64,
            logits: u64,
            count: usize,
        ) -> Result<(), Self::Error> {
            self.calls.push((row, xs, head, logits, count));
            if self.fail { Err("dense") } else { Ok(()) }
        }
    }

    const HEADS: [u64; 2] = [0x1000, 0x2000];
    const WIDTHS: [usize; 2] = [32, 64];

    fn span(vocab: Vocab) -> Span {
        Span { vocab }
    }

    /// Upstream has no walk; the port pins the empty refusal, the shared
    /// vocabulary's single call, the mixed batch's per-span strides, and the
    /// dense error.
    #[test]
    fn one_call_for_a_shared_vocab_and_one_a_span_when_heads_differ() {
        let mut o = Rec::default();
        assert_eq!(
            project(&mut o, &[], HEADS, WIDTHS, 0, 0, 0, 128),
            Err(ProjectError::EmptyHeadSpans)
        );
        assert!(o.calls.is_empty());

        assert_eq!(
            project(
                &mut o,
                &[span(Vocab::Subset), span(Vocab::Subset)],
                HEADS,
                WIDTHS,
                5,
                6,
                7,
                128
            ),
            Ok(32)
        );
        assert_eq!(o.calls, [(5, 6, 0x1000, 7, 2)]);

        o.calls.clear();
        assert_eq!(
            project(&mut o, &[span(Vocab::Full)], HEADS, WIDTHS, 5, 6, 7, 128),
            Ok(64)
        );
        assert_eq!(o.calls, [(5, 6, 0x2000, 7, 1)]);

        o.calls.clear();
        assert_eq!(
            project(
                &mut o,
                &[span(Vocab::Subset), span(Vocab::Full)],
                HEADS,
                WIDTHS,
                5,
                6,
                7,
                128
            ),
            Ok(64)
        );
        assert_eq!(
            o.calls,
            [(5, 6, 0x1000, 7, 1), (5 + 256, 6 + 8, 0x2000, 7 + 128, 1)]
        );

        o.calls.clear();
        o.fail = true;
        assert_eq!(
            project(
                &mut o,
                &[span(Vocab::Subset), span(Vocab::Full)],
                HEADS,
                WIDTHS,
                5,
                6,
                7,
                128
            ),
            Err(ProjectError::Dense("dense"))
        );
        assert_eq!(o.calls.len(), 1);
    }
}
