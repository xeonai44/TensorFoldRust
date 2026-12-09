//! Recorded any-width kernels at another width: the same text with its
//! constants swapped.
//!
//! Port of `zig/src/families/flashnext/variants.zig:12-22, 56-62, 86-99,
//! 133-143` (the host text half). The run-bound patching, dispatch and expert
//! binding wait on the replay/Metal runtime.

/// A recorded `constexpr int` and the value it takes (variants.zig:13).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Const<'a> {
    pub name: &'a str,
    pub value: usize,
}

use crate::experts4;
use crate::fsr_source;
use crate::replay::{variant_text, Run, Variant};
use std::rc::Rc;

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

/// Why a source assembly was refused: a text patch or the slot patch.
#[derive(Debug)]
pub enum SourceError {
    Patch(PatchError),
    Slot(fsr_source::FsrError),
}

impl std::fmt::Display for SourceError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            SourceError::Patch(e) => e.fmt(f),
            SourceError::Slot(e) => e.fmt(f),
        }
    }
}

impl std::error::Error for SourceError {}

impl From<PatchError> for SourceError {
    fn from(e: PatchError) -> Self {
        SourceError::Patch(e)
    }
}

impl From<fsr_source::FsrError> for SourceError {
    fn from(e: fsr_source::FsrError) -> Self {
        SourceError::Slot(e)
    }
}

/// Why a variant patch refused: the source assembly, or the Metal compile.
#[derive(Debug)]
pub enum PatchedError {
    Source(SourceError),
    Compile(String),
}

impl std::fmt::Display for PatchedError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            PatchedError::Source(e) => e.fmt(f),
            PatchedError::Compile(e) => f.write_str(e),
        }
    }
}

impl std::error::Error for PatchedError {}

/// The recorded variant `v` at `consts`, compiled once and kept beside the
/// recorded variants under its own key (variants.zig:34 patched).
///
/// Upstream reads `slotted` from the FSR stream's pool; the stream runtime is
/// not ported (ADR-036), so the caller states it.
///
/// # Errors
/// The source assembly's refusal, or the Metal library or pipeline compile's.
pub fn patched(
    r: &mut Run,
    v: &Rc<Variant>,
    consts: &[Const<'_>],
    slotted: bool,
) -> Result<Rc<Variant>, PatchedError> {
    let ix = r.sb_index && v.name.contains("qa_expert_") && experts4::q4(consts);
    let key = variant_key(&v.name, slotted, ix, consts);
    if let Some(hit) = r.variants.get(&key) {
        return Ok(hit.clone());
    }
    let text = source(
        &variant_text(v).map_err(|e| PatchedError::Compile(e.to_string()))?,
        consts,
        crate::rows_w::nib(r.device().generation(), 2) == 1,
        slotted,
        v.name.contains("gateup"),
        ix,
    )
    .map_err(PatchedError::Source)?;
    let lib = tensorfold_metal::Library::from_source(
        r.device(),
        &text,
        tensorfold_metal::library::CompileOptions::mlx(),
    )
    .map_err(PatchedError::Compile)?;
    let pipe = lib
        .pipeline(r.device(), &v.name, false)
        .map_err(PatchedError::Compile)?;
    let mut patched = v.as_ref().clone();
    patched.pipe = pipe;
    patched.text = text;
    let patched = Rc::new(patched);
    r.variants.insert(key, patched.clone());
    Ok(patched)
}

/// The loader's width and expert-layout transformations before compilation
/// (variants.zig:134 source): every constant, then half nibbles, the
/// balanced down, the gated gate/up, the index reads, and finally the slot
/// patch when slotted.
///
/// # Errors
/// A constant or fragment that is not exactly once, an index patch on a
/// non-4/32 text, or the slot patch's refusal.
pub fn source(
    original: &str,
    consts: &[Const<'_>],
    half_lanes: bool,
    slotted: bool,
    gate_up: bool,
    ix: bool,
) -> Result<String, SourceError> {
    let mut text = original.to_owned();
    for c in consts {
        text = constant(&text, c.name, c.value)?;
    }
    if experts4::half_applies(&text, consts) && half_lanes {
        text = experts4::half(&text);
    }
    if experts4::applies(&text, consts) {
        text = experts4::balanced(&text);
    }
    if experts4::gate_applies(&text, consts) {
        text = experts4::gated(&text);
    }
    if ix {
        text = experts4::indexed(&text, consts)?;
    }
    if slotted {
        text = fsr_source::patch(
            &text,
            if gate_up {
                fsr_source::Kind::Gate
            } else {
                fsr_source::Kind::Down
            },
        )?;
    }
    Ok(text)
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

    /// The port's walk for the assembled source (upstream's own text walk is
    /// in experts4): both recorded expert texts take every transformation at
    /// 4/32, in order, and a text without the constants refuses.
    #[test]
    fn both_recorded_expert_texts_take_every_transformation_at_4_32() {
        use crate::generated_sources;
        let at4 = [
            Const {
                name: "WB",
                value: 4,
            },
            Const {
                name: "WG",
                value: 32,
            },
            Const {
                name: "SWB",
                value: 4,
            },
            Const {
                name: "SWG",
                value: 32,
            },
        ];
        let mut seen = 0;
        for recorded in generated_sources::SOURCES {
            if !recorded.name.contains("qa_expert_") {
                continue;
            }
            seen += 1;
            let gate_up = recorded.name.contains("qa_expert_gateup");
            let out = source(recorded.text, &at4, true, true, gate_up, true).unwrap();
            assert_eq!(out.matches("half nibbles: the same 16 values").count(), 1);
            assert_eq!(out.matches("float(S[at])").count(), 0);
            if gate_up {
                assert!(out.contains("GROWS"));
            } else {
                assert!(out.contains("down_rows_bal("));
            }
        }
        assert_eq!(seen, 2);
        assert!(matches!(
            source("no kernel here", &at4, true, false, true, true),
            Err(SourceError::Patch(PatchError::KernelPatch))
        ));
    }

    /// The run-bound walk: a recorded expert variant is patched, compiled, and
    /// kept under its key, so the second call is the cache hit.
    #[test]
    fn a_recorded_expert_variant_patches_once_and_is_cached() {
        use crate::generated_sources;
        use crate::lane_w::function_name;
        use tensorfold_metal::Library;
        let Some(gpu) = tensorfold_metal::Gpu::open() else {
            return;
        };
        let mut r = Run::init(gpu);
        let recorded = generated_sources::SOURCES
            .iter()
            .find(|s| s.name.contains("qa_expert_down_y"))
            .unwrap();
        // the loader's sizing (scale_index_fixture.zig:22): TOPK and D
        let sized = constant(recorded.text, "TOPK", 2).unwrap();
        let sized = constant(&sized, "D", 64).unwrap();
        let name = function_name(&sized).unwrap().to_owned();
        // a stand-in recorded pipeline; the patched variant replaces it
        let lib = Library::from_source(
            r.device(),
            "[[kernel]] void nothing() {}",
            tensorfold_metal::library::CompileOptions::mlx(),
        )
        .unwrap();
        let pipe = lib.pipeline(r.device(), "nothing", false).unwrap();
        let v = Rc::new(Variant {
            inputs: vec![],
            outputs: vec![],
            meta: vec![],
            pipe,
            file: String::new(),
            name,
            text: sized,
        });
        r.sb_index = true;
        let at4 = [
            Const { name: "WB", value: 4 },
            Const { name: "WG", value: 32 },
            Const { name: "SWB", value: 4 },
            Const { name: "SWG", value: 32 },
        ];
        let first = patched(&mut r, &v, &at4, false).unwrap();
        assert!(first.text.contains("half nibbles: the same 16 values"));
        assert_eq!(r.variants.len(), 1);
        let second = patched(&mut r, &v, &at4, false).unwrap();
        assert!(Rc::ptr_eq(&first, &second));
    }

}