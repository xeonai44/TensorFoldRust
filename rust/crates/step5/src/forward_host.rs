//! Step-5's forward host admission checks: `forward.zig:121 run` and
//! `forward.zig:128 mtp` validate their rows, context and token ids before any
//! Metal encoding.
//!
//! Port of the host checks of `zig/src/families/step5/forward.zig` (`run`
//! `:91`–`:101`, `mtp` `:128`–`:133`); the Metal command buffer, kernels,
//! `embed`/`layer`/`mtp` encoding and `Out`/`Span` buffers need a device and
//! stay unported. Upstream `forward.zig` has no inline tests, so the walks here
//! are port-added.

use crate::config::Config;
use crate::snapshot::WINDOW_ROWS;

/// The forward host checks' refusals.
///
/// Upstream: `forward.zig:96`/`:98`/`:99` and `:131`/`:132`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ForwardError {
    Step5RowsExceeded,
    Step5ContextFull,
    InvalidStep5Token,
}

impl std::fmt::Display for ForwardError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            ForwardError::Step5RowsExceeded => "Step5RowsExceeded",
            ForwardError::Step5ContextFull => "Step5ContextFull",
            ForwardError::InvalidStep5Token => "InvalidStep5Token",
        })
    }
}

impl std::error::Error for ForwardError {}

/// `run`'s host admission: `ids` fill one forward at the cache's end `start`,
/// with `rows` scratch rows and `capacity` cache positions; `out_all` asks for
/// every row's logits (limited to a decode window).
///
/// Upstream: `forward.zig:91`–`:99` (after the copies and before the command
/// buffer): empty or too many rows, or `out.all` past `window_rows`, refuse
/// `Step5RowsExceeded`; `start + n` past `capacity` refuses `Step5ContextFull`;
/// any id past `c.vocab` refuses `InvalidStep5Token`.
///
/// # Errors
/// As above; the checks run in upstream's order. `start + n` uses checked
/// addition so an overflowing start refuses `Step5ContextFull` instead of
/// wrapping (labelled adaptation).
pub fn check_run(
    c: &Config,
    ids: &[u32],
    start: usize,
    rows: usize,
    capacity: usize,
    out_all: bool,
) -> Result<(), ForwardError> {
    let n = ids.len();
    if n == 0 || n > rows || (out_all && n > WINDOW_ROWS) {
        return Err(ForwardError::Step5RowsExceeded);
    }
    if start.checked_add(n).is_none_or(|end| end > capacity) {
        return Err(ForwardError::Step5ContextFull);
    }
    for id in ids {
        if *id >= c.vocab {
            return Err(ForwardError::InvalidStep5Token);
        }
    }
    Ok(())
}

/// `mtp`'s host admission: MTP layer `k` runs `tokens.len()` rows at `start`
/// against `rows` scratch rows and `mtp` MTP layers.
///
/// Upstream: `forward.zig:128`–`:133`: empty/too many rows or `k >= c.mtp`
/// refuse `Step5RowsExceeded`; `start + n` past `capacity` refuses
/// `Step5ContextFull`. `mtp` does not scan token ids (upstream copies them
/// without the vocabulary check `run` makes).
///
/// # Errors
/// As above; `start + n` is checked like [`check_run`].
pub fn check_mtp(
    tokens_len: usize,
    rows: usize,
    mtp: u32,
    k: usize,
    start: usize,
    capacity: usize,
) -> Result<(), ForwardError> {
    let n = tokens_len;
    if n == 0 || n > rows || k >= mtp as usize {
        return Err(ForwardError::Step5RowsExceeded);
    }
    if start.checked_add(n).is_none_or(|end| end > capacity) {
        return Err(ForwardError::Step5ContextFull);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::snapshot::PROMPT_ROWS;

    #[test]
    fn port_added_run_admits_prompt_and_decode_rows_and_refuses_in_upstream_order() {
        let c = Config::default();
        let rows = PROMPT_ROWS;
        let capacity = 4096;
        let ok: Vec<u32> = vec![1, 2, 3, c.vocab - 1];
        assert_eq!(Ok(()), check_run(&c, &ok, 0, rows, capacity, false));
        // Decode window rows are the same for full logits.
        let window: Vec<u32> = (0..WINDOW_ROWS as u32).collect();
        assert_eq!(Ok(()), check_run(&c, &window, 10, rows, capacity, true));
        assert_eq!(Ok(()), check_run(&c, &ok, 0, rows, capacity, true));

        // Empty, more than scratch rows, and a full-logit pass wider than the
        // decode window are all Step5RowsExceeded (checked before context).
        assert_eq!(
            Err(ForwardError::Step5RowsExceeded),
            check_run(&c, &[], capacity, rows, capacity, false)
        );
        assert_eq!(
            Err(ForwardError::Step5RowsExceeded),
            check_run(
                &c,
                &vec![0u32; rows + 1],
                capacity + 1,
                rows,
                capacity,
                false
            )
        );
        assert_eq!(
            Err(ForwardError::Step5RowsExceeded),
            check_run(&c, &[0u32; WINDOW_ROWS + 1], 0, rows, capacity, true)
        );
        // Context overflow (including a checked start+n overflow) follows.
        assert_eq!(
            Err(ForwardError::Step5ContextFull),
            check_run(&c, &ok, capacity - ok.len() + 1, rows, capacity, false)
        );
        assert_eq!(
            Err(ForwardError::Step5ContextFull),
            check_run(&c, &ok, usize::MAX, rows, capacity, false)
        );
        // A token past the vocabulary refuses last, after the range checks.
        let bad_id = vec![0, c.vocab];
        assert_eq!(
            Err(ForwardError::InvalidStep5Token),
            check_run(&c, &bad_id, 0, rows, capacity, false)
        );
        assert_eq!(
            Err(ForwardError::Step5ContextFull),
            check_run(&c, &bad_id, capacity, rows, capacity, false)
        );
        // Maximum end fits exactly.
        assert_eq!(
            Ok(()),
            check_run(&c, &ok, capacity - ok.len(), rows, capacity, false)
        );
    }

    #[test]
    fn port_added_mtp_checks_rows_layer_and_context_but_not_vocabulary() {
        let rows = PROMPT_ROWS;
        let capacity = 4096;
        assert_eq!(Ok(()), check_mtp(4, rows, 1, 0, 0, capacity));
        assert_eq!(Ok(()), check_mtp(1, rows, 3, 2, capacity - 1, capacity));
        assert_eq!(
            Err(ForwardError::Step5RowsExceeded),
            check_mtp(0, rows, 1, 0, 0, capacity)
        );
        assert_eq!(
            Err(ForwardError::Step5RowsExceeded),
            check_mtp(rows + 1, rows, 1, 0, 0, capacity)
        );
        // k >= mtp refuses before the context check.
        assert_eq!(
            Err(ForwardError::Step5RowsExceeded),
            check_mtp(4, rows, 1, 1, capacity, capacity)
        );
        assert_eq!(
            Err(ForwardError::Step5ContextFull),
            check_mtp(4, rows, 1, 0, capacity - 3, capacity)
        );
        assert_eq!(
            Err(ForwardError::Step5ContextFull),
            check_mtp(4, rows, 1, 0, usize::MAX, capacity)
        );
        // `mtp` has no token check: the caller passes token ids only for the
        // copy into scratch, so an arbitrary u32 length is not inspected.
        assert_eq!(Ok(()), check_mtp(2, rows, 1, 0, 0, capacity));
    }
}
