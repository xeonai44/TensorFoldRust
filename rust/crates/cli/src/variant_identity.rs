//! Loaded shader variants and arithmetic policy extend a persisted serving
//! namespace.
//!
//! Port of `zig/src/native/variant_identity.zig` (84 lines). The hash is the
//! ported Zig Wyhash in `tensorfold_core`.

use std::collections::HashMap;
use tensorfold_core::wyhash::Wyhash;

/// One loaded shader variant: its source text and binding names.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Variant<'a> {
    pub text: &'a str,
    pub inputs: &'a [&'a str],
    pub outputs: &'a [&'a str],
    pub meta: &'a [&'a str],
}

fn text(h: &mut Wyhash, bytes: &[u8]) {
    h.update(&(bytes.len() as u64).to_le_bytes());
    h.update(bytes);
}

/// Hash every variant by name, in name order: text, then each binding list
/// with its length and words.
///
/// Upstream: `variant_identity.zig:4  pub fn hash`.
pub fn hash(h: &mut Wyhash, variants: &HashMap<&str, Variant<'_>>) {
    let mut names: Vec<&str> = variants.keys().copied().collect();
    names.sort_unstable_by(|a, b| a.as_bytes().cmp(b.as_bytes()));
    text(h, b"loaded-variants-v1");
    for name in names {
        let v = &variants[name];
        text(h, name.as_bytes());
        text(h, v.text.as_bytes());
        for (field, words) in [
            ("inputs", v.inputs),
            ("outputs", v.outputs),
            ("meta", v.meta),
        ] {
            text(h, field.as_bytes());
            h.update(&(words.len() as u64).to_le_bytes());
            for word in words {
                text(h, word.as_bytes());
            }
        }
    }
}

/// The rotary precision policy's words, native-endian as the Zig bytes.
///
/// Upstream: `variant_identity.zig:30  pub fn policy`.
pub fn policy(h: &mut Wyhash, capacity: usize, factor: f64, fp32: bool) {
    text(h, b"rotary-precision-v1");
    let words = [capacity as u64, factor.to_bits(), u64::from(fp32)];
    for w in words {
        h.update(&w.to_ne_bytes());
    }
}

/// The identity of a variant map (the test's helper).
pub fn of(variants: &HashMap<&str, Variant<'_>>) -> u64 {
    let mut h = Wyhash::init(17);
    hash(&mut h, variants);
    h.final_()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors variant_identity.zig:49: loaded shader bytes and bindings move
    /// the key independently of a probe.
    #[test]
    fn loaded_shader_bytes_and_bindings_move_the_key() {
        let mut v = Variant {
            text: "kernel one",
            inputs: &["x"],
            outputs: &["y"],
            meta: &["rows"],
        };
        let mut map: HashMap<&str, Variant<'_>> = HashMap::new();
        map.insert("k", v.clone());
        let first = of(&map);
        assert_eq!(first, of(&map));
        v.text = "kernel two";
        map.insert("k", v.clone());
        assert_ne!(first, of(&map));
        v.text = "kernel one";
        for field in ["inputs", "outputs", "meta"] {
            let old = match field {
                "inputs" => v.inputs,
                "outputs" => v.outputs,
                _ => v.meta,
            };
            match field {
                "inputs" => v.inputs = &["other"],
                "outputs" => v.outputs = &["other"],
                _ => v.meta = &["other"],
            }
            map.insert("k", v.clone());
            assert_ne!(first, of(&map), "{field}");
            match field {
                "inputs" => v.inputs = old,
                "outputs" => v.outputs = old,
                _ => v.meta = old,
            }
        }
        map.insert("k", v.clone());
        let mut other = v.clone();
        other.text = "kernel other";
        map.insert("another", other.clone());
        let mut reversed: HashMap<&str, Variant<'_>> = HashMap::new();
        reversed.insert("another", other);
        reversed.insert("k", v);
        assert_eq!(of(&map), of(&reversed));
    }

    /// Mirrors variant_identity.zig:74: rotary policy and attention precision
    /// move the serving namespace.
    #[test]
    fn rotary_policy_and_precision_move_the_namespace() {
        let mut base = Wyhash::init(17);
        policy(&mut base, 131072, 0.0, false);
        let mut extended = Wyhash::init(17);
        policy(&mut extended, 524288, 4.0, false);
        let mut precise = Wyhash::init(17);
        policy(&mut precise, 131072, 0.0, true);
        assert_ne!(base.final_(), extended.final_());
        assert_ne!(base.final_(), precise.final_());
    }
}
