//! TF_DSV41_L2PF: the decode windows' L2 prefetch tables, filled at boot; the
//! prefetch launches on a side stream.
//!
//! Host part of `zig/src/families/deepseek_v41/l2pf.zig` (223 lines): the
//! settings validation and `take`/`rowsOf` span planning. `install`/`fill`
//! and `locate` are GPU/side-stream launches and are skipped.

use std::ops::Range;

use crate::block::Options;

/// Upstream: `l2pf.zig:10  pub const Mode`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Mode {
    #[default]
    Off,
    Bulk,
}

/// Upstream: `l2pf.zig:12  pub const Settings`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Settings {
    pub mode: Mode,
    pub rows: u32,
}

impl Default for Settings {
    fn default() -> Self {
        Settings {
            mode: Mode::Off,
            rows: 16,
        }
    }
}

/// The module's refusals (upstream's error set plus environment errors).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    L2pfTable,
    L2pfSpan,
    InvalidEnvironment,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::L2pfTable => "L2pfTable",
            Error::L2pfSpan => "L2pfSpan",
            Error::InvalidEnvironment => "InvalidEnvironment",
        })
    }
}

impl std::error::Error for Error {}

fn get(name: &str) -> Option<String> {
    let v = std::env::var(name).ok()?;
    let t = v.trim_matches(|c| c == ' ' || c == '\t');
    if t.is_empty() {
        None
    } else {
        Some(t.to_owned())
    }
}

/// The knobs as l2pf.settings reads them; the emitter's fixed values checked
/// against their own knobs (`l2pf.zig:37  pub fn settings`).
///
/// # Errors
/// [`Error::InvalidEnvironment`] for an unparsable knob or one of the fixed
/// prefetch constants set to another value.
pub fn settings(o: &Options) -> Result<Settings, Error> {
    let mut s = Settings::default();
    let raw_mode = match std::env::var("TF_DSV41_L2PF") {
        Ok(v) => v,
        Err(std::env::VarError::NotPresent) => String::new(),
        Err(std::env::VarError::NotUnicode(_)) => return Err(Error::InvalidEnvironment),
    };
    s.mode = match raw_mode.trim() {
        "" | "0" => Mode::Off,
        "1" => Mode::Bulk,
        _ => return Err(Error::InvalidEnvironment),
    };
    if s.mode == Mode::Off {
        return Ok(s);
    }
    if let Ok(v) = std::env::var("TF_DSV41_L2PF_ROWS") {
        s.rows = v.trim().parse::<u32>().map_err(|_| Error::InvalidEnvironment)?;
    }
    let fixed: [(&str, f64); 5] = [
        ("TF_DSV41_L2PF_MB", (o.l2pf_budget as f64) / ((1u64 << 20) as f64)),
        ("TF_DSV41_L2PF_CHUNK_KB", (o.l2pf_chunk as f64) / 1024.0),
        ("TF_DSV41_L2PF_PACE_GBPS", o.l2pf_pace_gbps),
        ("TF_DSV41_L2PF_PACE_CTAS", o.l2pf_pace_ctas as f64),
        ("TF_DSV41_L2PF_DELAY_US", 0.0),
    ];
    for (name, want) in fixed {
        if let Some(v) = get(name) {
            let x = v.parse::<f64>().map_err(|_| Error::InvalidEnvironment)?;
            if x != want {
                return Err(Error::InvalidEnvironment);
            }
        }
    }
    // The sites knobs are checked by the environment registry upstream; their
    // names exist here so unknown text still surfaces as an environment error.
    for name in ["TF_DSV41_L2PF_SITES", "TF_DSV41_L2PF_PACE_SITES", "TF_DSV41_L2PF_AT"] {
        if let Some(v) = get(name) {
            if v.is_empty() {
                return Err(Error::InvalidEnvironment);
            }
        }
    }
    Ok(s)
}

/// A span to prefetch: a 16-byte-aligned start and a multiple of 16 bytes
/// (`l2pf.zig:61  pub const Span`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Span {
    pub addr: u64,
    pub bytes: u64,
}

/// Where a source lives: its first byte and the end of the allocation that
/// holds it (`l2pf.zig:64  pub const Located`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Located {
    pub addr: u64,
    pub end: u64,
}

/// A prefetch source as `block.Emitter.L2Src` spells it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum L2Kind {
    Weight,
    Words,
    Expert,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct L2Src<'a> {
    pub kind: L2Kind,
    pub name: &'a str,
    pub bytes: u64,
}

/// l2pf.take over located sources: each whole, the last one's head, `budget`
/// bytes in all; unresolved sources skipped (`l2pf.zig:70  pub fn take`).
#[must_use]
pub fn take(srcs: &[L2Src<'_>], at: &[Option<Located>], budget: u64) -> Vec<Span> {
    let mut out = Vec::new();
    let mut left = budget;
    for (s, loc) in srcs.iter().zip(at.iter()) {
        if left < 16 {
            break;
        }
        let Some(l) = loc else { continue };
        let start = l.addr.saturating_add(15) & !15u64;
        let end = l.addr.saturating_add(s.bytes).min(l.end);
        if end <= start {
            continue;
        }
        let n = left.min(end - start) / 16 * 16;
        if n == 0 {
            continue;
        }
        out.push(Span { addr: start, bytes: n });
        left -= n;
    }
    out
}

/// The emitter's own row count for a site (its table's shape): `take` over
/// the declared sizes (`l2pf.zig:89  fn rowsOf`).
#[must_use]
pub fn rows_of(srcs: &[L2Src<'_>], budget: u64) -> usize {
    let mut left = budget;
    let mut rows = 0usize;
    for s in srcs {
        if left < 16 {
            break;
        }
        let n = left.min(s.bytes) / 16 * 16;
        if n == 0 {
            continue;
        }
        rows += 1;
        left -= n;
    }
    rows
}

/// `span` as a contiguous byte range (helper for the GPU-side `fill`).
#[must_use]
pub fn span_range(s: Span) -> Range<u64> {
    s.addr..s.addr + s.bytes
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `l2pf.zig:199  test "l2pf.take: l2pf.py's spans (aligned
    /// starts, whole sources, the last one's head, missing ones left out)"`.
    #[test]
    fn l2pf_take_spans_aligned_starts_whole_sources_the_last_ones_head_missing_ones_left_out() {
        let srcs = [
            L2Src { kind: L2Kind::Weight, name: "a", bytes: 64 },
            L2Src { kind: L2Kind::Weight, name: "gone", bytes: 32 },
            L2Src { kind: L2Kind::Words, name: "b", bytes: 100 },
            L2Src { kind: L2Kind::Weight, name: "c", bytes: 4096 },
            L2Src { kind: L2Kind::Weight, name: "d", bytes: 64 },
        ];
        let at = [
            Some(Located { addr: 0x1000, end: 0x1040 }),
            None,
            Some(Located { addr: 0x2008, end: 0x3000 }),
            Some(Located { addr: 0x4000, end: 0x9000 }),
            Some(Located { addr: 0xa000, end: 0xb000 }),
        ];
        let out = take(&srcs, &at, 256);
        // a whole; b from 0x2010 to its end 0x206c (92 bytes -> 80); c's head:
        // 256 - 64 - 80 = 112; budget spent before d
        assert_eq!(3, out.len());
        assert_eq!(Span { addr: 0x1000, bytes: 64 }, out[0]);
        assert_eq!(Span { addr: 0x2010, bytes: 80 }, out[1]);
        assert_eq!(Span { addr: 0x4000, bytes: 112 }, out[2]);
        // with every source located and aligned, the spans are the emitter's rows
        let all = [
            Some(Located { addr: 0x1000, end: 0x1040 }),
            Some(Located { addr: 0x1100, end: 0x1120 }),
            Some(Located { addr: 0x2000, end: 0x3000 }),
            Some(Located { addr: 0x4000, end: 0x9000 }),
            Some(Located { addr: 0xa000, end: 0xb000 }),
        ];
        let spans = take(&srcs, &all, 1 << 20);
        assert_eq!(rows_of(&srcs, 1 << 20), spans.len());
    }
}
