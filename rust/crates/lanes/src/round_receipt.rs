//! TF_INK2_ROUND_TRACE=1: one stack-buffered receipt per committed lane
//! round; inference is unchanged.
//!
//! Port of `zig/src/core/lanes/round_receipt.zig` (61 lines).

use std::sync::atomic::{AtomicU8, Ordering};

/// 0: unread, 1: off, 2: on.
static STATE: AtomicU8 = AtomicU8::new(0);

/// Whether the trace is on, read once from the environment.
fn enabled() -> bool {
    let cached = STATE.load(Ordering::Relaxed);
    if cached != 0 {
        return cached == 2;
    }
    let on = tensorfold_core::environment_read::read::<bool>("TF_INK2_ROUND_TRACE", false)
        .unwrap_or(false);
    STATE.store(if on { 2 } else { 1 }, Ordering::Relaxed);
    on
}

fn ids(w: &mut impl std::fmt::Write, values: &[u32]) -> std::fmt::Result {
    w.write_str("{")?;
    for (i, value) in values.iter().enumerate() {
        if i != 0 {
            w.write_str(",")?;
        }
        write!(w, "{value}")?;
    }
    w.write_str("}")
}

/// One receipt line, without its newline.
///
/// Upstream: `round_receipt.zig:23  pub fn write`.
pub fn write(
    w: &mut impl std::fmt::Write,
    stream: &str,
    kind: &str,
    window: &[u32],
    sampled: &[u32],
    path: &[u32],
    got: &[u32],
) -> std::fmt::Result {
    write!(w, "INK2_ROUND stream={stream} kind={kind} window=")?;
    ids(w, window)?;
    w.write_str(" sampled=")?;
    ids(w, sampled)?;
    w.write_str(" path=")?;
    ids(w, path)?;
    w.write_str(" got=")?;
    ids(w, got)
}

/// A fixed stack buffer as a writer that refuses past its end.
struct Fixed<'a> {
    buf: &'a mut [u8],
    len: usize,
}

impl std::fmt::Write for Fixed<'_> {
    fn write_str(&mut self, s: &str) -> std::fmt::Result {
        if self.len + s.len() > self.buf.len() {
            return Err(std::fmt::Error);
        }
        self.buf[self.len..][..s.len()].copy_from_slice(s.as_bytes());
        self.len += s.len();
        Ok(())
    }
}

/// The receipt to stderr when the trace is on; an over-long one is dropped
/// with a warning.
///
/// Upstream: `round_receipt.zig:42  pub fn emit`.
pub fn emit(stream: &str, kind: &str, window: &[u32], sampled: &[u32], path: &[u32], got: &[u32]) {
    if !enabled() {
        return;
    }
    let mut buf = [0u8; 4096];
    let mut w = Fixed {
        buf: &mut buf,
        len: 0,
    };
    if write(&mut w, stream, kind, window, sampled, path, got).is_err() {
        eprintln!("TF_INK2_ROUND_TRACE: receipt dropped");
        return;
    }
    let len = w.len;
    let text = std::str::from_utf8(&buf[..len]).expect("the receipt is ASCII");
    eprintln!("{text}");
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors round_receipt.zig:53: the receipt reports the actual accepted
    /// path and committed tokens.
    #[test]
    fn the_receipt_reports_the_path_and_tokens() {
        let mut buf = String::new();
        write(
            &mut buf,
            "request-7",
            "head",
            &[10, 11, 12, 13],
            &[20, 21, 22, 23],
            &[0, 1],
            &[20],
        )
        .expect("a receipt");
        assert_eq!(
            buf,
            "INK2_ROUND stream=request-7 kind=head window={10,11,12,13} sampled={20,21,22,23} path={0,1} got={20}"
        );
    }
}
