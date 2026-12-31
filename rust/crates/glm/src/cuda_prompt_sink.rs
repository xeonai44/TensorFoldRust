//! Prompt logprob rows owned by the requesting stream.
//!
//! Port of `zig/src/families/glm/cuda_prompt_sink.zig` (24 lines): `Sink`'s
//! `prepare`/`want`/`read` over the stream's prompt-logprob setting, prompt
//! length and row list. Labelled adaptation: Rust's lanes `Stream` does not
//! yet carry `prompt_logprobs`/`prompt_rows`, so `Sink` borrows a safe
//! [`PromptStream`] trait seam (and the allocator argument is dropped for the
//! trait-owned row vector). Upstream carries no inline test; a port-added walk
//! pins the prepare/want/read flow.

use tensorfold_lanes::LogprobRow;

use crate::cuda_prompt_logprobs::{ROW_WORDS, Reader, Want};

/// The stream fields `Sink` reads and appends to (upstream's
/// `lanes.Stream.prompt_logprobs`, `prompt_len`, `prompt_rows`).
pub trait PromptStream {
    /// The requested prompt-logprob count, if any.
    fn prompt_logprobs(&self) -> Option<u8>;
    /// The prompt's token count.
    fn prompt_len(&self) -> usize;
    /// The stream's prompt logprob rows.
    fn prompt_rows(&mut self) -> &mut Vec<LogprobRow>;
}

/// A stream's prompt rows as rank 0 reads them back, in prompt order.
///
/// Upstream: `cuda_prompt_sink.zig:6  pub const Sink`.
pub struct Sink<'a, S: PromptStream> {
    pub s: &'a mut S,
}

impl<'a, S: PromptStream> Sink<'a, S> {
    #[must_use]
    pub fn new(s: &'a mut S) -> Sink<'a, S> {
        Sink { s }
    }

    /// Reserve the prompt's rows before the pass (`prompt_len -| 1`).
    ///
    /// Upstream: `cuda_prompt_sink.zig:10  pub fn prepare`.
    pub fn prepare(&mut self) {
        if self.s.prompt_logprobs().is_some() {
            let need = self.s.prompt_len().saturating_sub(1);
            let rows = self.s.prompt_rows();
            if rows.capacity() < need {
                rows.reserve(need.saturating_sub(rows.len()));
            }
        }
    }

    /// Rank 0's `Want` for this stream, if it asked for prompt logprobs.
    ///
    /// Upstream: `cuda_prompt_sink.zig:14  pub fn want`.
    pub fn want(&mut self) -> Option<Want<'_>> {
        let k = self.s.prompt_logprobs()?;
        Some(Want {
            k,
            reader: Some(self),
        })
    }

    /// Append one head pass's rows from their words and picks.
    ///
    /// Upstream: `cuda_prompt_sink.zig:19  pub fn read`.
    ///
    /// # Errors
    /// Infallible in the host seam; kept fallible to match the reader trait.
    pub fn read(
        &mut self,
        words: &[u32],
        picks: &[u32],
    ) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
        let k = self
            .s
            .prompt_logprobs()
            .expect("prompt_logprobs set when reading");
        let w = ROW_WORDS;
        let rows = self.s.prompt_rows();
        for (i, &pick) in picks.iter().enumerate() {
            rows.push(LogprobRow::from_words(&words[i * w..][..w], pick, k));
        }
        Ok(())
    }
}

impl<S: PromptStream> Reader for Sink<'_, S> {
    fn read(
        &mut self,
        words: &[u32],
        picks: &[u32],
    ) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
        Sink::read(self, words, picks)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Fake {
        k: Option<u8>,
        len: usize,
        rows: Vec<LogprobRow>,
        reserved_to: usize,
    }

    impl Fake {
        fn new(k: Option<u8>, len: usize) -> Fake {
            Fake {
                k,
                len,
                rows: Vec::new(),
                reserved_to: 0,
            }
        }
    }

    impl PromptStream for Fake {
        fn prompt_logprobs(&self) -> Option<u8> {
            self.k
        }
        fn prompt_len(&self) -> usize {
            self.len
        }
        fn prompt_rows(&mut self) -> &mut Vec<LogprobRow> {
            self.reserved_to = self.reserved_to.max(self.rows.capacity());
            &mut self.rows
        }
    }

    /// Port-added: upstream `cuda_prompt_sink.zig` has no inline test; pins
    /// prepare's reservation, `want`'s gate and `read`'s row decode.
    #[test]
    fn prepare_want_and_read_follow_the_stream_prompt_rows() {
        let mut s = Fake::new(Some(2), 3);
        let mut sink = Sink::new(&mut s);
        sink.prepare();
        assert!(sink.s.rows.capacity() >= 2);
        let mut want = sink.want().expect("prompt logprobs requested");
        assert_eq!(2, want.k);
        assert_eq!(ROW_WORDS, 43);
        let mut words = vec![0u32; 2 * ROW_WORDS];
        for row in 0..2 {
            let base = row * ROW_WORDS;
            words[base] = 2.5f32.to_bits(); // lse
            words[base + 1] = 2.0f32.to_bits(); // pick logit
            words[base + 2] = 7;
            words[base + 2 + tensorfold_lanes::LogprobRow::default().ids.len()] = 1.0f32.to_bits();
        }
        let picks = [7u32, 9];
        want.reader
            .as_mut()
            .expect("reader")
            .read(&words, &picks)
            .unwrap();
        let rows = &sink.s.rows;
        assert_eq!(2, rows.len());
        assert_eq!(7, rows[0].token);
        assert_eq!(-0.5, rows[0].logprob);
        assert_eq!(9, rows[1].token);
        assert_eq!(2, rows[1].count);

        let mut none = Fake::new(None, 3);
        let mut off = Sink::new(&mut none);
        off.prepare();
        assert_eq!(0, off.s.reserved_to);
        assert!(off.want().is_none());
    }
}
