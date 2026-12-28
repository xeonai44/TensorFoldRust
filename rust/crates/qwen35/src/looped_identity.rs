//! What a saved looped state depends on beyond the base model: depth, core
//! range, adapter, arithmetic.
//!
//! Port of `zig/src/families/qwen3_5/looped_identity.zig` (48 lines) and its
//! two walks in `looped_identity_test.zig` (55 lines).

use tensorfold_core::file_identity::Update;
use tensorfold_core::wyhash::Wyhash;

use crate::looped_config::Adapter;

/// The descriptor's layout; a change to its fields or their order bumps it, so
/// an older state is not restored.
///
/// Upstream: `looped_identity.zig:6  pub const version`.
pub const VERSION: u32 = 1;

/// The arithmetic the states were computed with (BF16 dt_bias, FP32 entry and
/// mixer, BF16 LoRA); bump with any change.
///
/// Upstream: `looped_identity.zig:8  pub const arithmetic`.
pub const ARITHMETIC: u32 = 1;

/// Upstream: `looped_identity.zig:10  pub const Descriptor`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Descriptor {
    pub version: u32,
    pub arithmetic: u32,
    /// Loops the core runs (the state slots a request holds follow it).
    pub depth: u32,
    pub core_start: u32,
    pub core_end: u32,
    /// The adapter's ranks, alpha and coda span, folded: one shape with other
    /// settings differs here.
    pub config: u32,
    /// SHA-256 of the adapter file's bytes.
    pub digest: [u8; 32],
}

impl Default for Descriptor {
    fn default() -> Self {
        Descriptor {
            version: VERSION,
            arithmetic: ARITHMETIC,
            depth: 0,
            core_start: 0,
            core_end: 0,
            config: 0,
            digest: [0; 32],
        }
    }
}

fn word(value: usize) -> u64 {
    u64::try_from(value).expect("adapter field fits u64")
}

/// The settings an adapter's tensors are shaped and scaled by, as one word.
///
/// Upstream: `looped_identity.zig:24  pub fn configTag`.
#[must_use]
pub fn config_tag(a: Adapter) -> u32 {
    let mut h = Wyhash::init(0x6c6f_6f70);
    for v in [
        word(a.mixer_rank),
        word(a.entry_rank),
        word(a.lora_rank),
        word(a.coda_lora_rank),
        word(a.coda_lora_layers),
        word(a.t_max),
        u64::from(a.lora_alpha.to_bits()),
    ] {
        h.update(&v.to_le_bytes());
    }
    #[allow(clippy::cast_possible_truncation)]
    let tag = h.final_() as u32; // upstream @truncate(h.final())
    tag
}

/// Describe a saved looped state.
///
/// Upstream: `looped_identity.zig:31  pub fn describe`.
///
/// # Panics
/// When `depth`, `core_start` or `core_end` does not fit in `u32` (upstream's
/// `@intCast` safety check).
#[must_use]
pub fn describe(a: Adapter, depth: usize, digest: [u8; 32]) -> Descriptor {
    Descriptor {
        version: VERSION,
        arithmetic: ARITHMETIC,
        depth: u32::try_from(depth).expect("depth fits u32"),
        core_start: u32::try_from(a.core_start).expect("core_start fits u32"),
        core_end: u32::try_from(a.core_end).expect("core_end fits u32"),
        config: config_tag(a),
        digest,
    }
}

/// The descriptor's bytes in a fixed order and endianness: what a state key
/// hashes.
///
/// Upstream: `looped_identity.zig:36  pub fn bytes`.
#[must_use]
pub fn bytes(d: Descriptor) -> [u8; 56] {
    let mut out = [0u8; 56];
    for (i, v) in [
        d.version,
        d.arithmetic,
        d.depth,
        d.core_start,
        d.core_end,
        d.config,
    ]
    .into_iter()
    .enumerate()
    {
        out[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
    }
    out[24..56].copy_from_slice(&d.digest);
    out
}

/// Bind `d` into a state key's hasher; a plain Qwen's key never calls this, so
/// it is unchanged.
///
/// Upstream: `looped_identity.zig:45  pub fn bind`.
pub fn bind(h: &mut impl Update, d: Descriptor) {
    h.update(b"looped-qwen-v1");
    h.update(&bytes(d));
}

#[cfg(test)]
mod tests {
    use super::*;

    const ADAPTER: Adapter = Adapter {
        core_start: 24,
        core_end: 40,
        mixer_rank: 128,
        entry_rank: 128,
        lora_rank: 16,
        lora_alpha: 32.0,
        coda_lora_rank: 16,
        coda_lora_layers: 12,
        t_max: 4,
    };

    fn key(d: Descriptor) -> u64 {
        let mut h = Wyhash::init(7);
        bind(&mut h, d);
        h.final_()
    }

    /// Mirrors `looped_identity_test.zig:14`: every field of the descriptor
    /// changes the key.
    #[test]
    fn every_field_of_the_descriptor_changes_the_key() {
        let digest = [0xabu8; 32];
        let base = describe(ADAPTER, 2, digest);
        assert_eq!(key(base), key(describe(ADAPTER, 2, digest)));
        assert_ne!(key(base), key(describe(ADAPTER, 3, digest)));
        let mut other = digest;
        other[31] ^= 1;
        assert_ne!(key(base), key(describe(ADAPTER, 2, other)));
        let mut moved = ADAPTER;
        moved.core_start = 20;
        assert_ne!(key(base), key(describe(moved, 2, digest)));
        moved = ADAPTER;
        moved.core_end = 36;
        assert_ne!(key(base), key(describe(moved, 2, digest)));
        for field in [
            "mixer_rank",
            "entry_rank",
            "lora_rank",
            "coda_lora_rank",
            "coda_lora_layers",
            "t_max",
        ] {
            let mut a = ADAPTER;
            match field {
                "mixer_rank" => a.mixer_rank += 1,
                "entry_rank" => a.entry_rank += 1,
                "lora_rank" => a.lora_rank += 1,
                "coda_lora_rank" => a.coda_lora_rank += 1,
                "coda_lora_layers" => a.coda_lora_layers += 1,
                "t_max" => a.t_max += 1,
                _ => unreachable!(),
            }
            assert_ne!(key(base), key(describe(a, 2, digest)), "{field}");
        }
        let mut scaled = ADAPTER;
        scaled.lora_alpha = 16.0;
        assert_ne!(key(base), key(describe(scaled, 2, digest)));
        let mut newer = base;
        newer.version += 1;
        assert_ne!(key(base), key(newer));
        newer = base;
        newer.arithmetic += 1;
        assert_ne!(key(base), key(newer));
    }

    /// Mirrors `looped_identity_test.zig:44`: the bytes are fixed: version,
    /// arithmetic, depth, core range, config, then the digest.
    #[test]
    fn the_bytes_are_fixed_version_arithmetic_depth_core_range_config_then_the_digest() {
        let digest = [0x11u8; 32];
        let d = describe(ADAPTER, 3, digest);
        let b = bytes(d);
        assert_eq!(u32::from_le_bytes(b[0..4].try_into().unwrap()), VERSION);
        assert_eq!(
            u32::from_le_bytes(b[4..8].try_into().unwrap()),
            ARITHMETIC
        );
        assert_eq!(u32::from_le_bytes(b[8..12].try_into().unwrap()), 3);
        assert_eq!(u32::from_le_bytes(b[12..16].try_into().unwrap()), 24);
        assert_eq!(u32::from_le_bytes(b[16..20].try_into().unwrap()), 40);
        assert_eq!(
            u32::from_le_bytes(b[20..24].try_into().unwrap()),
            config_tag(ADAPTER)
        );
        assert_eq!(&b[24..56], &digest);
    }
}
