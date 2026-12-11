//! Inkling 2 Mini's loop host layout: private visit caches, whole-state
//! snapshots and one-rank admission.
//!
//! Port of `zig/src/families/inkling2/loop.zig` (189 lines).

use crate::config::{self, Config, Text};
use crate::plan::{Kind, Plan};

/// The loop's refusals (upstream's error set).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Inkling2LoopOneRankOnly,
    Inkling2LoopTextOnly,
    UnsupportedQuant,
    Inkling2LoopRequired,
    UnsupportedLoopGateRank,
    BadLoopCache,
    BadLoopSnapshot,
    Overflow,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::Inkling2LoopOneRankOnly => "Inkling2LoopOneRankOnly",
            Error::Inkling2LoopTextOnly => "Inkling2LoopTextOnly",
            Error::UnsupportedQuant => "UnsupportedQuant",
            Error::Inkling2LoopRequired => "Inkling2LoopRequired",
            Error::UnsupportedLoopGateRank => "UnsupportedLoopGateRank",
            Error::BadLoopCache => "BadLoopCache",
            Error::BadLoopSnapshot => "BadLoopSnapshot",
            Error::Overflow => "Overflow",
        })
    }
}

impl std::error::Error for Error {}

/// The loop build's admission (loop.zig:6 validateLoad).
///
/// # Errors
/// The first condition that fails.
pub fn validate_load(c: &Config, rank: usize, images: bool) -> Result<(), Error> {
    if rank != 1 {
        return Err(Error::Inkling2LoopOneRankOnly);
    }
    if images {
        return Err(Error::Inkling2LoopTextOnly);
    }
    if c.quant != config::Quant::ModeloptNvfp4 {
        return Err(Error::UnsupportedQuant);
    }
    let lp = c.text.loop_.ok_or(Error::Inkling2LoopRequired)?;
    if lp.gate_rank != 64 {
        return Err(Error::UnsupportedLoopGateRank);
    }
    Ok(())
}

/// One visit's slice of the cache (loop.zig:14 SnapshotSlot).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SnapshotSlot {
    pub kv_offset: u64,
    pub kv_bytes: u64,
    pub conv_offset: u64,
    pub conv_bytes: u64,
}

/// The complete layout a stream or saved prompt owns
/// (loop.zig:22 CacheLayout).
#[derive(Clone)]
pub struct CacheLayout {
    pub slots: [SnapshotSlot; config::MAX_VISITS],
    pub n: u32,
    pub bytes: u64,
}

impl Default for CacheLayout {
    fn default() -> Self {
        CacheLayout {
            slots: [SnapshotSlot::default(); config::MAX_VISITS],
            n: 0,
            bytes: 0,
        }
    }
}

impl CacheLayout {
    /// The layout for `context` rows (loop.zig:27 init).
    ///
    /// # Errors
    /// [`Error::BadLoopCache`] for a bad context or visit count, or
    /// [`Error::Overflow`].
    pub fn init(c: &Text, p: &Plan, context: u32) -> Result<CacheLayout, Error> {
        if context == 0 || context > c.max_context || p.n_visits != c.visit_count() {
            return Err(Error::BadLoopCache);
        }
        let mut out = CacheLayout {
            n: p.n_visits,
            ..CacheLayout::default()
        };
        let conv_values =
            3 * (2 * u64::from(c.local.kv) * u64::from(c.local.dim) + 2 * u64::from(c.hidden));
        for (i, visit) in p.visits[..p.n_visits as usize].iter().enumerate() {
            let layer = p.layers[visit.layer as usize];
            let rows = context.min(2048);
            let tokens = if layer.kind == Kind::Global {
                context.next_multiple_of(64)
            } else {
                (c.window + rows - 1).next_multiple_of(64)
            };
            let kv = u64::from(tokens)
                .checked_mul(2 * u64::from(layer.heads.kv) * u64::from(layer.heads.dim) * 2)
                .ok_or(Error::Overflow)?;
            // The recurrence rounds each site then widens its complete state
            // to FP32 before the FMAs.
            let conv = conv_values.checked_mul(4).ok_or(Error::Overflow)?;
            out.slots[i] = SnapshotSlot {
                kv_offset: out.bytes,
                kv_bytes: kv,
                conv_offset: 0,
                conv_bytes: conv,
            };
            out.bytes = out.bytes.checked_add(kv).ok_or(Error::Overflow)?;
        }
        let mut conv_offset = out.bytes;
        for slot in &mut out.slots[..out.n as usize] {
            slot.conv_offset = conv_offset;
            conv_offset = conv_offset
                .checked_add(slot.conv_bytes)
                .ok_or(Error::Overflow)?;
        }
        out.bytes = conv_offset;
        Ok(out)
    }

    /// Visit `visit`'s slot (loop.zig:55 at).
    pub fn at(&self, visit: u32) -> SnapshotSlot {
        self.slots[visit as usize]
    }
}

/// The serial lane adapter's admission rule (loop.zig:61 Admission).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Admission {
    pub context: u32,
}

impl Admission {
    pub fn fits(self, prompt: u32, max_tokens: u32) -> bool {
        prompt <= self.context && max_tokens <= self.context - prompt
    }
}

/// Every byte of the layout, all four convolution recurrences included
/// (loop.zig:70 snapshotBytes).
pub fn snapshot_bytes(l: &CacheLayout) -> u64 {
    l.bytes
}

/// A saved prompt state, owning its copy (loop.zig:74 Snapshot). Its
/// release is its drop.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Snapshot {
    pub bytes: Vec<u8>,
}

impl Snapshot {
    /// A copy of `state` of exactly the layout's bytes (loop.zig:77 save).
    ///
    /// # Errors
    /// [`Error::BadLoopSnapshot`] for a state of another size.
    pub fn save(state: &[u8], l: &CacheLayout) -> Result<Snapshot, Error> {
        if state.len() as u64 != l.bytes {
            return Err(Error::BadLoopSnapshot);
        }
        Ok(Snapshot {
            bytes: state.to_vec(),
        })
    }

    /// Copy back into `state` (loop.zig:82 restore).
    ///
    /// # Errors
    /// [`Error::BadLoopSnapshot`] for a saved or live state of another size.
    pub fn restore(&self, state: &mut [u8], l: &CacheLayout) -> Result<(), Error> {
        if self.bytes.len() as u64 != l.bytes || state.len() as u64 != l.bytes {
            return Err(Error::BadLoopSnapshot);
        }
        state.copy_from_slice(&self.bytes);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plan::{self, Precision};

    const MINI: &[u8] = include_bytes!("../tests/fixtures/mini_config.json");

    fn mini() -> Config {
        let mut why = config::Why::default();
        config::parse(MINI, &mut why).unwrap()
    }

    fn mini_plan(c: &Config) -> Plan {
        plan::build(&c.text, &vec![Precision::Nvfp4; c.text.layers as usize]).unwrap()
    }

    /// Upstream's first walk (loop.zig:93): a saved prompt restores every byte
    /// and owns its copy.
    #[test]
    fn a_saved_prompt_restores_every_byte() {
        let c = mini();
        let p = mini_plan(&c);
        let layout = CacheLayout::init(&c.text, &p, 1).unwrap();
        let mut state = vec![0u8; layout.bytes as usize];
        for (i, v) in state.iter_mut().enumerate() {
            *v = (i * 29 + 7) as u8;
        }
        let saved = Snapshot::save(&state, &layout).unwrap();
        state.fill(0xa5);
        saved.restore(&mut state, &layout).unwrap();
        assert_eq!(saved.bytes, state);
        assert_eq!(
            Snapshot::save(&state[..state.len() - 1], &layout).err(),
            Some(Error::BadLoopSnapshot)
        );
    }

    /// Upstream's second walk (loop.zig:112): Mini has 48 independent KV and
    /// convolution slots and a whole-state snapshot.
    #[test]
    fn mini_has_forty_eight_independent_slots() {
        let c = mini();
        let p = mini_plan(&c);
        let layout = CacheLayout::init(&c.text, &p, 1_048_576).unwrap();
        assert_eq!(layout.n, 48);
        assert_eq!(layout.at(0).kv_bytes, 3072 * 2 * 8 * 128 * 2);
        assert_eq!(layout.at(5).kv_bytes, 1_048_576 * 2 * 8 * 128 * 2);
        assert_eq!(layout.bytes, 34_866_888_704);
        assert_eq!(snapshot_bytes(&layout), layout.bytes);
        assert!(Admission { context: 8192 }.fits(8000, 192));
        assert_eq!(layout.at(0).conv_bytes, 79_872);
    }

    /// Upstream's third walk (loop.zig:131): the loop load is one-rank,
    /// text-only, rank-64 gated.
    #[test]
    fn the_loop_load_is_one_rank_text_only() {
        let c = mini();
        validate_load(&c, 1, false).unwrap();
        assert_eq!(
            validate_load(&c, 2, false).err(),
            Some(Error::Inkling2LoopOneRankOnly)
        );
        assert_eq!(
            validate_load(&c, 1, true).err(),
            Some(Error::Inkling2LoopTextOnly)
        );
    }

    /// Upstream's fourth walk (loop.zig:141): pass two resets, and only the
    /// completed passes capture messages.
    #[test]
    fn pass_two_resets_and_only_completed_passes_message() {
        let c = mini();
        let p = mini_plan(&c);
        let lp = c.text.loop_.unwrap();
        let mut banks = 0u32;
        for visit in &p.visits[..p.n_visits as usize] {
            if visit.pass == 2 && visit.layer == lp.core_start {
                assert!(visit.has_messages());
            }
            if visit.pass > 0 && visit.pass < lp.passes && visit.layer + 1 == lp.core_end {
                banks += 1;
            }
        }
        assert_eq!(banks, lp.passes - 1);
    }

    /// Upstream's fifth walk (loop.zig:157): the snapshot and rollback layout
    /// covers every visit.
    #[test]
    fn the_snapshot_layout_covers_every_visit() {
        let c = mini();
        let p = mini_plan(&c);
        let layout = CacheLayout::init(&c.text, &p, 4096).unwrap();
        assert_eq!(layout.n, 48);
        assert_ne!(layout.at(17).kv_offset, layout.at(29).kv_offset);
        assert_eq!(
            layout.at(46).conv_offset + layout.at(46).conv_bytes,
            layout.at(47).conv_offset
        );
    }

    /// Upstream's sixth walk (loop.zig:171): the loop load refuses EXL3 Mini
    /// v1 and v2 checkpoints.
    #[test]
    fn the_loop_load_refuses_exl3_mini() {
        let from = "  \"quantization_config\": {\n    \"quant_method\": \"modelopt\",\n    \"quant_algo\": \"NVFP4\"\n  }";
        for fmt in ["inkling2-mini-exl3-v1", "inkling2-mini-exl3-v2"] {
            let to = format!(
                "  \"quantization_config\": {{\n    \"quant_method\": \"exl3\",\n    \"format\": \"{fmt}\"\n  }}"
            );
            let text = std::str::from_utf8(MINI).unwrap().replace(from, &to);
            let mut why = config::Why::default();
            let c = config::parse(text.as_bytes(), &mut why).unwrap();
            assert_eq!(c.quant, config::Quant::Exl3MiniV1);
            assert_eq!(
                validate_load(&c, 1, false).err(),
                Some(Error::UnsupportedQuant)
            );
        }
    }
}
