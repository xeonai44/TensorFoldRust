//! AutoGPTQ v1 weights: the dialect's constants and the rule matcher.
//!
//! Port of `zig/src/core/quant/gptq.zig:14-24, 182-216` (the constants,
//! `Kind`/`Rule` and the Python-`re.match`-shaped matcher). The config
//! admission, the stored tensors and the fp64 reference wait on the
//! checkpoint and modelopt halves.

/// The width and group a config declares (gptq.zig:15-16).
pub const BITS: u8 = 4;
pub const GROUP: usize = 128;
/// The zero point of symmetric weights as qzeros stores it: 8 - 1, so a
/// code reads as (nibble - 8) (gptq.zig:18).
pub const ZERO_NIBBLE: u8 = 7;

/// What a `dynamic` rule does to the module its pattern matches
/// (gptq.zig:21).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Quantize,
    Skip,
}

/// One `dynamic` rule: the pattern after its `+:` or `-:`, which Python's
/// re.match anchors at the start (gptq.zig:24).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rule<'a> {
    pub pattern: &'a str,
    pub kind: Kind,
}

/// Whether `pattern` matches the start of `module`, the subset of Python's
/// re the rules use: literals, `.`, escapes, `*`, `+` and a trailing `$`
/// (gptq.zig:182 regexMatch).
pub fn regex_match(pattern: &str, module: &str) -> bool {
    re_at(pattern.as_bytes(), 0, module.as_bytes(), 0)
}

struct Atom {
    len: usize,
    lit: Option<u8>,
}

fn re_atom(pattern: &[u8], p: usize) -> Atom {
    if pattern[p] == b'\\' && p + 1 < pattern.len() {
        return Atom {
            len: 2,
            lit: Some(pattern[p + 1]),
        };
    }
    if pattern[p] == b'.' {
        return Atom { len: 1, lit: None };
    }
    Atom {
        len: 1,
        lit: Some(pattern[p]),
    }
}

fn re_one(lit: Option<u8>, c: u8) -> bool {
    match lit {
        Some(l) => l == c,
        None => true,
    }
}

fn re_at(pattern: &[u8], p: usize, module: &[u8], t: usize) -> bool {
    if p == pattern.len() {
        return true;
    }
    if pattern[p] == b'$' && p + 1 == pattern.len() {
        return t == module.len();
    }
    let atom = re_atom(pattern, p);
    let next = p + atom.len;
    if next < pattern.len() && (pattern[next] == b'*' || pattern[next] == b'+') {
        let least = usize::from(pattern[next] == b'+');
        let mut n = 0;
        while t + n < module.len() && re_one(atom.lit, module[t + n]) {
            n += 1;
        }
        let mut k = n + 1;
        while k > least {
            k -= 1;
            if re_at(pattern, next + 1, module, t + k) {
                return true;
            }
        }
        return false;
    }
    if t < module.len() && re_one(atom.lit, module[t]) {
        return re_at(pattern, next, module, t + 1);
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream's walk (gptq_test.zig:249): the matcher reads the rule subset
    /// and anchors as Python's re.match does.
    #[test]
    fn the_matcher_reads_the_rule_subset_and_anchors_at_the_start() {
        let cases = [
            (
                ".*lm_head$",
                "language_model.lm_head",
                "language_model.lm_head.weight",
            ),
            (
                ".*\\.gate$",
                "model.language_model.layers.0.mlp.gate",
                "model.language_model.layers.0.mlp.gate_proj",
            ),
            (
                ".*linear_attn.*",
                "model.language_model.layers.0.linear_attn.in_proj_qkv",
                "model.language_model.layers.0.self_attn.q_proj",
            ),
            (
                ".*self_attn.*",
                "model.language_model.layers.3.self_attn.q_proj",
                "model.language_model.layers.3.mlp.experts.0.gate_proj",
            ),
            (
                ".*hyper_connection.*",
                "model.language_model.layers.0.attn_hyper_connection.input_mix_weight_up",
                "model.language_model.layers.0.mlp.experts.0.gate_proj",
            ),
            (
                ".*visual.*",
                "model.visual.blocks.0.attn.qkv",
                "model.language_model.embed_tokens",
            ),
            (
                ".*shared_expert.*",
                "model.language_model.layers.0.mlp.shared_expert.gate_proj",
                "model.language_model.layers.0.mlp.experts.0.gate_proj",
            ),
            (
                ".*\\.ple\\..*",
                "model.language_model.layers.0.ple.embedding",
                "model.language_model.layers.0.pleb",
            ),
            (
                ".*embed.*",
                "model.language_model.embed_tokens",
                "model.language_model.layers.0.mlp.down_proj",
            ),
            (
                ".*fc_hidden.*",
                "model.language_model.layers.0.mlp.fc_hidden.weight",
                "model.language_model.layers.0.mlp.experts.0.gate_proj",
            ),
            (
                ".*layers\\.48\\..*",
                "model.language_model.layers.48.mlp.down_proj",
                "model.language_model.layers.4.mlp.down_proj",
            ),
        ];
        for (pattern, hit, miss) in cases {
            assert!(regex_match(pattern, hit), "{pattern} on {hit}");
            assert!(!regex_match(pattern, miss), "{pattern} on {miss}");
        }
        // re.match anchors at the start, not the end
        assert!(regex_match("abc", "abcdef"));
        assert!(!regex_match("abc", "xabc"));
        assert!(regex_match("a.c", "abc"));
        assert!(!regex_match("a.c", "ac"));
        assert!(regex_match("a\\.c", "a.c"));
        assert!(!regex_match("a\\.c", "abc"));
        // '*' and '+' backtrack
        assert!(regex_match("a*b", "aaab"));
        assert!(regex_match("a*b", "b"));
        assert!(!regex_match("a*b", "aaac"));
        assert!(regex_match("a+b", "aaab"));
        assert!(!regex_match("a+b", "b"));
        assert!(regex_match("$", ""));
        assert!(!regex_match("$", "x"));
    }
}
