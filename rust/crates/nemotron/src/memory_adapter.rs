//! Folded Memory Weights v3 adapter host planning for Nemotron-H: the
//! architecture spec and buffer sizing the Metal adapter hands the memory
//! backend.
//!
//! Port of `zig/src/families/nemotron/memory_adapter.zig` (347+ lines) — the
//! host part. The Metal cache copies and command encoding stay device-bound
//! gaps.

use crate::config::{Config, Kind};

/// The family's architecture spec as `living.memory.ArchSpec` reads it
/// (memory_adapter.zig:45 `archSpec`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ArchSpec {
    pub hidden: usize,
    pub num_layers: usize,
    pub layer_lex: usize,
    pub layer_sem: usize,
    pub num_attn: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub rotary_dim: usize,
    pub rope_theta: f64,
    pub num_rec: usize,
    pub rec_heads: usize,
    pub rec_rows: usize,
    pub rec_cols: usize,
    pub conv_elems: usize,
}

/// The adapter's architecture spec for `c`, adding one attention layer when
/// the MTP head is loaded (memory_adapter.zig:45).
#[must_use]
pub fn arch_spec(c: &Config, has_head: bool) -> ArchSpec {
    ArchSpec {
        hidden: c.hidden,
        num_layers: c.layers,
        layer_lex: 1,
        layer_sem: (2 * c.layers) / 3, // layer 34 of 52
        num_attn: c.count(Kind::Attention) + usize::from(has_head), // 6 (+1 if MTP head)
        kv_heads: c.kv_heads,       // 2
        head_dim: c.head_dim,       // 128
        rotary_dim: 0,              // Nemotron-H is pure NoPE!
        rope_theta: 10_000.0,
        num_rec: c.count(Kind::Mamba), // 23
        rec_heads: c.mamba_heads,      // 64
        rec_rows: c.mamba_head_dim,    // 64
        rec_cols: c.state,             // 128
        conv_elems: (c.conv_kernel - 1) * c.conv_dim(), // 3 * 6144
    }
}

/// Bytes one pool layer's conv state takes (memory_adapter.zig:156
/// `conv_bytes`).
#[must_use]
pub fn conv_bytes(c: &Config) -> usize {
    (c.conv_kernel - 1) * c.conv_dim() * 2
}

/// Bytes one pool layer's SSM state takes (memory_adapter.zig:157
/// `ssm_bytes`).
#[must_use]
pub fn ssm_bytes(c: &Config) -> usize {
    c.mamba_heads * c.mamba_head_dim * c.state * 4
}

/// The new id-buffer capacity when `need` exceeds `cap`: the next power of
/// two (memory_adapter.zig:82 `ensureIdsBuf`).
#[must_use]
pub fn next_ids_cap(need: usize) -> usize {
    need.checked_next_power_of_two().unwrap_or(need)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Port-added: the architecture spec counts the mixers and sizes the
    /// state buffers as memory_adapter.zig plans them.
    #[test]
    fn port_added_arch_spec_and_state_buffer_sizes_follow_the_mixers() {
        let mut c = Config::new_for_tests();
        c.hidden = 2688;
        c.layers = 52;
        c.kinds = vec![Kind::Mamba; 52];
        for (i, kind) in c.kinds.iter_mut().enumerate() {
            if i % 8 == 1 {
                *kind = Kind::Moe;
            }
            if i % 8 == 5 {
                *kind = Kind::Attention;
            }
        }
        c.kv_heads = 2;
        c.head_dim = 128;
        c.mamba_heads = 64;
        c.mamba_head_dim = 64;
        c.state = 128;
        c.groups = 8;
        c.conv_kernel = 4;
        let s = arch_spec(&c, false);
        assert_eq!(2688, s.hidden);
        assert_eq!(52, s.num_layers);
        assert_eq!(1, s.layer_lex);
        assert_eq!(34, s.layer_sem);
        assert_eq!(6, s.num_attn);
        assert_eq!(0, s.rotary_dim);
        assert_eq!(39, s.num_rec);
        assert_eq!(128, s.rec_cols);
        let with_head = arch_spec(&c, true);
        assert_eq!(7, with_head.num_attn);
        assert_eq!((3 * 6144) * 2, conv_bytes(&c));
        assert_eq!(64 * 64 * 128 * 4, ssm_bytes(&c));
        assert_eq!(8192, next_ids_cap(4097));
        assert_eq!(4096, next_ids_cap(4096));
    }
}
