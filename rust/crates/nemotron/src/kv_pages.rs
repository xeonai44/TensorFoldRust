//! The paged twins' host planning: when the paged KV path is on and the
//! prompt twin names in `promptFor`'s order.
//!
//! Port of `zig/src/families/nemotron/kv_pages.zig` (152 lines) — the host
//! surface. The Metal pipelines, buffers and bindings stay device-bound gaps.

/// Whether the streams' keys and values live in pages of the core pool
/// (kv_pages.zig:19 `on`).
#[must_use]
pub fn on() -> bool {
    std::env::var("TF_NEMOTRON_METAL_KV_PAGES").is_ok_and(|v| v == "1")
}

/// The prompt attention twins' names, in `promptFor`'s order
/// (kernels/metal/nemotron/paged.zig `prefill_names`).
pub const PROMPT_NAMES: [&str; 4] = [
    "nemotron_attention_paged_n_n",
    "nemotron_attention_paged_n_t",
    "nemotron_attention_paged_t_n",
    "nemotron_attention_paged_t_t",
];

/// The prompt attention twin for (whole query blocks, whole key blocks), as
/// prefill_launch picks main's (kv_pages.zig:134 `promptFor`).
#[must_use]
pub fn prompt_for(whole_q: bool, whole_k: bool) -> &'static str {
    PROMPT_NAMES[usize::from(whole_q) * 2 + usize::from(whole_k)]
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors kv_pages.zig:147: the prompt twins are named in promptFor's
    /// order.
    #[test]
    fn the_prompt_twins_are_named_in_promptfors_order() {
        assert_eq!("nemotron_attention_paged_n_n", PROMPT_NAMES[0]);
        assert_eq!("nemotron_attention_paged_n_t", PROMPT_NAMES[1]);
        assert_eq!("nemotron_attention_paged_t_n", PROMPT_NAMES[2]);
        assert_eq!("nemotron_attention_paged_t_t", PROMPT_NAMES[3]);
        assert_eq!(PROMPT_NAMES[0], prompt_for(false, false));
        assert_eq!(PROMPT_NAMES[1], prompt_for(false, true));
        assert_eq!(PROMPT_NAMES[2], prompt_for(true, false));
        assert_eq!(PROMPT_NAMES[3], prompt_for(true, true));
    }
}
