//! Recorded any-width kernels at another width: the same text with its
//! constants swapped.
//!
//! Port of `zig/src/families/flashnext/variants.zig:12-22, 56-62, 86-99` (the
//! host text half). The run-bound patching, dispatch and expert binding wait
//! on the replay/Metal runtime.

/// A recorded `constexpr int` and the value it takes (variants.zig:13).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Const<'a> {
    pub name: &'a str,
    pub value: usize,
}

/// Why a kernel text was refused (variants.zig:18).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PatchError {
    KernelPatch,
}

impl std::fmt::Display for PatchError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("KernelPatch")
    }
}

impl std::error::Error for PatchError {}

/// `text` with `constexpr int name = ...;` set to `value`; the declaration
/// must appear exactly once (variants.zig:16 constant).
///
/// # Errors
/// [`PatchError::KernelPatch`] when the declaration is missing, repeated, or
/// unterminated.
pub fn constant(text: &str, name: &str, value: usize) -> Result<String, PatchError> {
    let key = format!("constexpr int {name} = ");
    if text.matches(&key).count() != 1 {
        return Err(PatchError::KernelPatch);
    }
    let at = text.find(&key).expect("counted once") + key.len();
    let end = at + text[at..].find(';').ok_or(PatchError::KernelPatch)?;
    Ok(format!("{}{}{}", &text[..at], value, &text[end..]))
}

/// `name`, then `|fsr`, `|ix` and `|NAME=VALUE` per constant: the key a
/// patched variant is kept under (variants.zig:57 variantKey). Upstream
/// writes it into a 512-byte stack buffer with an arena fallback; the port's
/// key is an owned string with the same bytes.
pub fn variant_key(name: &str, slotted: bool, ix: bool, consts: &[Const<'_>]) -> String {
    let mut key = String::from(name);
    if slotted {
        key.push_str("|fsr");
    }
    if ix {
        key.push_str("|ix");
    }
    for c in consts {
        key.push_str(&format!("|{}={}", c.name, c.value));
    }
    key
}

/// A width's two constants under the names a kernel declares them; empty for
/// the recorded 6/32 (none) (variants.zig:87 width).
pub fn width<'a, 'b>(
    buf: &'a mut [Const<'b>; 2],
    bits: &'b str,
    group: &'b str,
    w: Option<[usize; 2]>,
) -> &'a [Const<'b>] {
    let Some(v) = w else {
        return &[];
    };
    *buf = [
        Const {
            name: bits,
            value: v[0],
        },
        Const {
            name: group,
            value: v[1],
        },
    ];
    buf
}

/// Expert widths as the expert kernels name them: routed (WB, WG) and
/// shared (SWB, SWG), gate/up and down apart (variants.zig:94 Experts and
/// :96 four).
pub fn four<'a>(buf: &'a mut [Const<'static>; 4], w: [usize; 4]) -> &'a [Const<'static>] {
    *buf = [
        Const {
            name: "WB",
            value: w[0],
        },
        Const {
            name: "WG",
            value: w[1],
        },
        Const {
            name: "SWB",
            value: w[2],
        },
        Const {
            name: "SWG",
            value: w[3],
        },
    ];
    buf
}

#[cfg(test)]
mod tests {
    use super::*;

    /// variants.zig carries no test in the file; this pins the patch rule.
    #[test]
    fn a_constant_is_replaced_once_and_its_declaration_kept() {
        let text = "int a; constexpr int BITS = 6; int b;";
        assert_eq!(
            constant(text, "BITS", 4).unwrap(),
            "int a; constexpr int BITS = 4; int b;"
        );
        // the value's own digits are replaced, not appended
        assert_eq!(
            constant("constexpr int GS = 32;", "GS", 64).unwrap(),
            "constexpr int GS = 64;"
        );
        assert_eq!(constant(text, "MISSING", 4), Err(PatchError::KernelPatch));
        assert_eq!(
            constant("constexpr int B = 1; constexpr int B = 2;", "B", 3),
            Err(PatchError::KernelPatch)
        );
        assert_eq!(
            constant("constexpr int B = 1", "B", 3),
            Err(PatchError::KernelPatch)
        );
    }

    #[test]
    fn a_variant_key_names_the_flags_and_every_constant() {
        let consts = [
            Const {
                name: "BITS",
                value: 4,
            },
            Const {
                name: "GS",
                value: 64,
            },
        ];
        assert_eq!(variant_key("qa_x", false, false, &[]), "qa_x");
        assert_eq!(
            variant_key("qa_x", true, true, &consts),
            "qa_x|fsr|ix|BITS=4|GS=64"
        );
    }

    #[test]
    fn widths_fill_the_buffers_and_none_is_empty() {
        let mut buf = [Const { name: "", value: 0 }, Const { name: "", value: 0 }];
        let none = width(&mut buf, "BITS", "GS", None);
        assert!(none.is_empty());
        let some = width(&mut buf, "BITS", "GS", Some([4, 64]));
        assert_eq!(
            some,
            &[
                Const {
                    name: "BITS",
                    value: 4
                },
                Const {
                    name: "GS",
                    value: 64
                }
            ]
        );
        let mut fours = [Const { name: "", value: 0 }; 4];
        let names: Vec<&str> = four(&mut fours, [1, 2, 3, 4])
            .iter()
            .map(|c| c.name)
            .collect();
        assert_eq!(names, ["WB", "WG", "SWB", "SWG"]);
        assert_eq!(fours[3].value, 4);
    }
}
