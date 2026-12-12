//! Solo prompt passes (#1554 C), backend-free: wider chunks while no other
//! stream decodes, the busy chunk else.
//!
//! Port of `zig/src/core/lanes/solo_chunk.zig` (60 lines).

/// A family's limits: its busy chunk, its widest solo pass, the grid a solo
/// pass keeps (1: any row count).
///
/// Upstream: `solo_chunk.zig:5  pub const Limits`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Limits {
    pub busy: usize,
    pub most: usize,
    pub grid: usize,
}

impl Default for Limits {
    fn default() -> Self {
        Limits {
            busy: 0,
            most: 0,
            grid: 1,
        }
    }
}

/// The solo value's refusal (upstream's `error.BadChunkSolo`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BadChunkSolo;

impl std::fmt::Display for BadChunkSolo {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("BadChunkSolo")
    }
}

impl std::error::Error for BadChunkSolo {}

/// A solo value's rows: unset is `l.busy` (off); `l.busy` to `l.most` on
/// `l.grid`, the rest refused.
///
/// Upstream: `solo_chunk.zig:8  pub fn parse`.
///
/// # Errors
/// [`BadChunkSolo`] for text that is not a number or a number outside the
/// limits.
pub fn parse(v: Option<&str>, l: Limits) -> Result<usize, BadChunkSolo> {
    let Some(s) = v else {
        return Ok(l.busy);
    };
    let n: usize = s.parse().map_err(|_| BadChunkSolo)?;
    if n < l.busy || n > l.most || n % l.grid != 0 {
        return Err(BadChunkSolo);
    }
    Ok(n)
}

/// The named variable's solo rows, read through its environment row.
///
/// Upstream: `solo_chunk.zig:16  pub fn rows`.
///
/// # Errors
/// [`BadChunkSolo`] for a refused value.
pub fn rows(name: &str, l: Limits) -> Result<usize, BadChunkSolo> {
    let raw = std::env::var(name).ok();
    read(name, raw.as_deref(), l)
}

/// `raw` as `name`'s environment row reads it, blank as unset, then [`parse`];
/// text the row refuses is [`BadChunkSolo`].
///
/// Upstream: `solo_chunk.zig:21  pub fn read`.
///
/// # Errors
/// [`BadChunkSolo`] for a refused value.
pub fn read(name: &str, raw: Option<&str>, l: Limits) -> Result<usize, BadChunkSolo> {
    let set = tensorfold_core::environment_read::parse(name, raw).map_err(|_| BadChunkSolo)?;
    parse(if set.is_none() { None } else { raw }, l)
}

/// Whether a stream besides `own` is past its prompt pass: its lane's `fill`
/// field (where its pass stands) is None.
///
/// Upstream: `solo_chunk.zig:27  pub fn othersDecode`.
pub fn others_decode<K, V>(
    lanes: &std::collections::HashMap<K, V>,
    own: &K,
    fill: impl Fn(&V) -> Option<usize>,
) -> bool
where
    K: Eq + std::hash::Hash,
{
    lanes.iter().any(|(k, v)| k != own && fill(v).is_none())
}

/// The rows the pass of stream `own` takes as it starts: `solo` unless another
/// stream decodes, then `busy`.
///
/// Upstream: `solo_chunk.zig:34  pub fn passRows`.
pub fn pass_rows<K, V>(
    lanes: &std::collections::HashMap<K, V>,
    own: &K,
    fill: impl Fn(&V) -> Option<usize>,
    solo: usize,
    busy: usize,
) -> usize
where
    K: Eq + std::hash::Hash,
{
    if solo == busy {
        return busy;
    }
    if others_decode(lanes, own, fill) {
        busy
    } else {
        solo
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    /// Mirrors solo_chunk.zig:39: a solo value is off unset, takes busy to most
    /// on the grid and refuses the rest.
    #[test]
    fn a_solo_value_is_off_unset_and_takes_busy_to_most_on_the_grid() {
        let l = Limits {
            busy: 512,
            most: 4096,
            grid: 512,
        };
        assert_eq!(parse(None, l), Ok(512));
        assert_eq!(parse(Some("2048"), l), Ok(2048));
        assert_eq!(parse(Some("4096"), l), Ok(4096));
        for v in ["0", "256", "1000", "4608", "-1", "2k", ""] {
            assert_eq!(parse(Some(v), l), Err(BadChunkSolo), "{v:?}");
        }
        assert_eq!(
            parse(
                Some("1537"),
                Limits {
                    busy: 1536,
                    most: 16384,
                    grid: 1
                }
            ),
            Ok(1537)
        );
    }

    /// Mirrors solo_chunk.zig:49: a pass takes the solo rows unless another
    /// stream decodes; prompts still filling do not count.
    #[test]
    fn a_pass_takes_the_solo_rows_unless_another_stream_decodes() {
        #[derive(Clone, Copy)]
        struct L {
            fill: Option<usize>,
        }
        let mut m: HashMap<u32, L> = HashMap::new();
        m.insert(0, L { fill: Some(0) });
        assert_eq!(pass_rows(&m, &0, |l| l.fill, 2048, 512), 2048);
        m.insert(1, L { fill: Some(1024) });
        assert_eq!(pass_rows(&m, &0, |l| l.fill, 2048, 512), 2048);
        m.get_mut(&1).expect("lane 1").fill = None;
        assert_eq!(pass_rows(&m, &0, |l| l.fill, 2048, 512), 512);
        // its own lane never counts
        assert_eq!(pass_rows(&m, &1, |l| l.fill, 2048, 512), 2048);
        assert_eq!(pass_rows(&m, &0, |l| l.fill, 512, 512), 512);
    }
}
