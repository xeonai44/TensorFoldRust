//! Grow-as-used K/V (opt-in): a slot holds the rows its stream reached, not
//! the whole context.
//!
//! Port of `zig/src/families/qwen27/kv_grow.zig` (46 lines).

/// One blit of a K/V buffer's head into a wider buffer, in bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Move {
    pub from: usize,
    pub to: usize,
    pub len: usize,
}

/// Why a grow step is refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BadKvGrowStep;

impl std::fmt::Display for BadKvGrowStep {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("BadKvGrowStep")
    }
}

impl std::error::Error for BadKvGrowStep {}

/// TF_Q27_KV_GROW: the rows a slot starts with and grows by (a multiple of
/// 16); unset or 0 keeps every slot full (kv_grow.zig:7).
///
/// # Errors
/// A non-number or a step not in sixteens.
pub fn step(text: Option<&str>) -> Result<Option<u32>, BadKvGrowStep> {
    let Some(value) = text else {
        return Ok(None);
    };
    let n: u32 = value.parse().map_err(|_| BadKvGrowStep)?;
    if n == 0 {
        return Ok(None);
    }
    if n % 16 != 0 {
        return Err(BadKvGrowStep);
    }
    Ok(Some(n))
}

/// A slot's first rows: one step, at most the context (kv_grow.zig:15).
pub fn first(s: u32, context: u32) -> u32 {
    s.min(context)
}

/// Rows for `need`: the need rounded up to the step, or a quarter more than
/// `held`, at most the context (kv_grow.zig:20).
pub fn rows(held: u32, need: u32, s: u32, context: u32) -> u32 {
    if need <= held {
        return held;
    }
    let s64 = u64::from(s);
    let rounded = u64::from(need).div_ceil(s64) * s64;
    let quarter = u64::from(held) + u64::from(held) / 4;
    rounded.max(quarter).min(u64::from(context)) as u32
}

/// An empty slot's rows for a prompt of `need`: rounded up to the step, at
/// least one step, at most the context (kv_grow.zig:27).
pub fn admitted(need: u32, s: u32, context: u32) -> u32 {
    let s64 = u64::from(s);
    let rounded = u64::from(need).div_ceil(s64) * s64;
    rounded.max(s64).min(u64::from(context)) as u32
}

/// Head h of a `[heads][old][dim]` bf16 buffer to its place in a
/// `[heads][new][dim]` one (kv_grow.zig:33).
///
/// # Panics
/// When `out` is shorter than the heads or the buffer would shrink.
pub fn moves(out: &mut [Move], heads: usize, dim: usize, old: u32, new: u32) -> &[Move] {
    assert!(out.len() >= heads && new >= old);
    let row = dim * std::mem::size_of::<u16>();
    for (h, m) in out[..heads].iter_mut().enumerate() {
        *m = Move {
            from: h * old as usize * row,
            to: h * new as usize * row,
            len: old as usize * row,
        };
    }
    &out[..heads]
}

/// A slot's K and V bytes across `layers` attention layers at `r` rows of
/// `kv` bf16 values (kv_grow.zig:41).
pub fn slot_bytes(layers: usize, kv: usize, r: u32) -> usize {
    layers * 2 * r as usize * kv * std::mem::size_of::<u16>()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The step is a multiple of 16, unset or zero keeps slots full, and a
    /// bad value refuses (kv_grow.zig:7).
    #[test]
    fn the_step_parses_only_sixteens() {
        assert_eq!(step(None), Ok(None));
        assert_eq!(step(Some("0")), Ok(None));
        assert_eq!(step(Some("32")), Ok(Some(32)));
        assert_eq!(step(Some("15")), Err(BadKvGrowStep));
        assert_eq!(step(Some("x")), Err(BadKvGrowStep));
    }

    /// The first rows, the grown rows and the admitted rows all stay inside
    /// the context (kv_grow.zig:15-31).
    #[test]
    fn the_rows_stay_inside_the_context() {
        assert_eq!(first(32, 100), 32);
        assert_eq!(first(200, 100), 100);
        // no growth needed keeps what is held
        assert_eq!(rows(64, 10, 16, 1000), 64);
        // a need rounds up by the step
        assert_eq!(rows(0, 1, 16, 1000), 16);
        // a quarter more than held can exceed the rounded need
        assert_eq!(rows(64, 65, 16, 1000), 80);
        // but never the context
        assert_eq!(rows(96, 97, 16, 100), 100);
        assert_eq!(admitted(1, 16, 100), 16);
        assert_eq!(admitted(200, 16, 100), 100);
    }

    /// Each head moves to its widened place, and a slot's bytes are both
    /// halves.
    #[test]
    fn the_moves_widen_each_head_and_the_bytes_are_both_halves() {
        let mut out = [Move {
            from: 0,
            to: 0,
            len: 0,
        }; 2];
        let got = moves(&mut out, 2, 4, 2, 4);
        assert_eq!(got.len(), 2);
        // a row is dim * 2 bytes; head 0 is 2 rows, head 1 starts past it
        assert_eq!(
            got[0],
            Move {
                from: 0,
                to: 0,
                len: 16
            }
        );
        assert_eq!(
            got[1],
            Move {
                from: 16,
                to: 32,
                len: 16
            }
        );
        // 2 layers, k and v, 3 rows of 4 bf16 values
        assert_eq!(slot_bytes(2, 4, 3), 96);
    }
}
