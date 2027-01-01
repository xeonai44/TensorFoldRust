//! Host Triton AOT descriptor tables: a captured set's variant specs, the
//! specialization match `specMatches`/`Set.find` apply, and the host
//! `calls_check.Variants` gate over them.
//!
//! Host subset of `zig/src/cuda/aot.zig` (599 lines): [`parse_specs`]
//! (`:54`), [`spec_matches`] (`:62`), [`AotArg`]/[`ArgValue`]/[`AotConst`]
//! and their constructors (`:67`-`:93`), [`find_variant`] (the host selection
//! half of `Set.find`, `:143`-`:181`), `foldsOnes` (`:305`),
//! `takesRuntimeOne` (`:325`) and `matches` (`:341`). It also ports
//! `calls_check.zig:279`-`:309` [`Variants`] ("Triton variant choice on the
//! host: exactly one compiled variant may match, the one the capture
//! launched").
//!
//! Labelled adaptations:
//! - `AotArg`/`AotConst` borrow their names (`&'a str`) so they can be built
//!   from a `block_calls::Call`'s names; upstream's `aot.Arg`/`aot.Const`
//!   also borrow. They are local host descriptors rather than
//!   `tensorfold_cuda::aot::{Arg, Const}`, whose names are `&'static str` and
//!   whose `matches_spec` is the older exact-only rule. No CUDA driver,
//!   cubin, module or launch is touched.
//! - `parse_specs` parses the same `{"kernels": [...]}` shape through
//!   `serde_json` and validates PDL constexprs with the already-ported
//!   `tensorfold_cuda::aot_pdl::validate`; error sets are named
//!   [`SpecError`] rather than inferred.
//! - `find_variant` returns the matching spec index and omits the trace note,
//!   stderr diagnostics and cubin launch; the selection passes (exact, then
//!   folded-ones general, then general) are identical.
//! - `Variants` owns a borrowed spec slice and returns owned refusal text
//!   with the split's [`crate::triton_call::Error`].

use std::collections::HashMap;

use serde_json::Value;
use tensorfold_cuda::aot::{KernelJson, ParamJson};
use tensorfold_cuda::aot_pdl;

use crate::block_calls::{Call, Tensor};
use crate::triton_call::{self, Address, Error as SplitError};

/// One runtime argument of a launch, by the kernel's parameter name
/// (`aot.zig:67  pub const Arg`, borrowed).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AotArg<'a> {
    pub name: &'a str,
    pub value: ArgValue,
}

/// The runtime argument value (`aot.zig:71  Arg.Value`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ArgValue {
    Ptr { addr: u64, ty: &'static str },
    I32(i32),
    F32(f32),
    U64(u64),
}

/// A constexpr the call site compiled the kernel with: an int or an fp32
/// (`aot.zig:75  pub const Const`, borrowed).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AotConst<'a> {
    pub name: &'a str,
    pub int: Option<i64>,
    pub f32: Option<f32>,
}

/// `aot.zig:77  pub fn ptr`.
#[must_use]
pub fn ptr<'a>(name: &'a str, ty: &'static str, addr: u64) -> AotArg<'a> {
    AotArg {
        name,
        value: ArgValue::Ptr { addr, ty },
    }
}

/// `aot.zig:80  pub fn int`.
#[must_use]
pub fn int<'a>(name: &'a str, v: i32) -> AotArg<'a> {
    AotArg {
        name,
        value: ArgValue::I32(v),
    }
}

/// `aot.zig:83  pub fn float`.
#[must_use]
pub fn float<'a>(name: &'a str, v: f32) -> AotArg<'a> {
    AotArg {
        name,
        value: ArgValue::F32(v),
    }
}

/// `aot.zig:86  pub fn word`.
#[must_use]
pub fn word<'a>(name: &'a str, v: u64) -> AotArg<'a> {
    AotArg {
        name,
        value: ArgValue::U64(v),
    }
}

/// `aot.zig:89  pub fn ci`.
#[must_use]
pub fn ci<'a>(name: &'a str, v: i64) -> AotConst<'a> {
    AotConst {
        name,
        int: Some(v),
        f32: None,
    }
}

/// `aot.zig:92  pub fn cf`.
#[must_use]
pub fn cf<'a>(name: &'a str, v: f32) -> AotConst<'a> {
    AotConst {
        name,
        int: None,
        f32: Some(v),
    }
}

/// Why parsing an `aot.json` descriptor set failed (`parseSpecs`'s error
/// set).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpecError {
    BadJson,
    PdlMismatch,
}

impl std::fmt::Display for SpecError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            SpecError::BadJson => "BadJson",
            SpecError::PdlMismatch => "PdlMismatch",
        })
    }
}

impl std::error::Error for SpecError {}

/// `aot.json` parsed without loading any cubin, host-side checks of variant
/// selection (`aot.zig:54  pub fn parseSpecs`).
///
/// # Errors
/// [`SpecError::BadJson`] when the text is not a `{"kernels": [...]}` set of
/// valid kernel descriptors; [`SpecError::PdlMismatch`] when a kernel's PDL
/// launch flag disagrees with its `PDL` constexpr.
pub fn parse_specs(text: &str) -> Result<Vec<KernelJson>, SpecError> {
    let root: Value = serde_json::from_str(text).map_err(|_| SpecError::BadJson)?;
    let kernels = root
        .get("kernels")
        .and_then(Value::as_array)
        .ok_or(SpecError::BadJson)?;
    let mut out = Vec::with_capacity(kernels.len());
    for item in kernels {
        let k: KernelJson = serde_json::from_value(item.clone()).map_err(|_| SpecError::BadJson)?;
        let consts: HashMap<String, aot_pdl::Const> = k
            .consts
            .iter()
            .map(|(name, c)| {
                (
                    name.clone(),
                    aot_pdl::Const {
                        int: c.int,
                        f32: c.f32,
                    },
                )
            })
            .collect();
        aot_pdl::validate(&k.name, k.pdl, &consts).map_err(|_| SpecError::PdlMismatch)?;
        out.push(k);
    }
    Ok(out)
}

/// Whether each specializable 1 was folded; nospec parameters retain the
/// original general-pass policy (`aot.zig:305  fn foldsOnes`).
fn folds_ones(k: &KernelJson, args: &[AotArg<'_>]) -> bool {
    for a in args {
        if let ArgValue::I32(x) = a.value {
            if x != 1 {
                continue;
            }
            let param = k.params.iter().find(|p| p.name == a.name);
            if let Some(p) = param {
                if p.nospec {
                    continue;
                }
                return false;
            }
            let Some(got) = k.consts.get(a.name) else {
                return false;
            };
            if got.int != Some(1) {
                return false;
            }
        }
    }
    true
}

/// Whether the variant reads one of the launch's 1s at runtime, so `find`
/// served it by the fallback (`aot.zig:325  fn takesRuntimeOne`).
#[must_use]
pub fn takes_runtime_one(k: &KernelJson, args: &[AotArg<'_>]) -> bool {
    for a in args {
        if let ArgValue::I32(x) = a.value {
            if x != 1 {
                continue;
            }
            if let Some(p) = k.params.iter().find(|p| p.name == a.name) {
                if !p.nospec && p.ty == "i32" {
                    return true;
                }
            }
        }
    }
    false
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Fit {
    Exact,
    General,
}

/// Whether `k` covers `args`/`consts` under the exact or general pass
/// (`aot.zig:341  fn matches`).
fn matches(k: &KernelJson, args: &[AotArg<'_>], consts: &[AotConst<'_>], fit: Fit) -> bool {
    for c in consts {
        let Some(got) = k.consts.get(c.name) else {
            return false;
        };
        if let Some(x) = c.int {
            if got.int != Some(x) {
                return false;
            }
        }
        if let Some(x) = c.f32 {
            if got.f32 != Some(x.to_bits()) {
                return false;
            }
        }
    }
    let mut runtime: usize = 0;
    for a in args {
        let param: Option<&ParamJson> = k.params.iter().find(|p| p.name == a.name);
        match a.value {
            ArgValue::I32(x) => {
                let Some(p) = param else {
                    // An int Triton folded: only the value 1 is ever
                    // specialized to a constexpr.
                    let Some(got) = k.consts.get(a.name) else {
                        return false;
                    };
                    if x != 1 || got.int != Some(1) {
                        return false;
                    }
                    continue;
                };
                if p.ty != "i32" {
                    return false;
                }
                // Triton folds a 1 into a constexpr: an exact match needs the
                // folded variant, the general pass may not.
                if !p.nospec && x == 1 && fit == Fit::Exact {
                    return false;
                }
                let div = !p.nospec && x % 16 == 0;
                match fit {
                    Fit::Exact => {
                        if p.div16 != div {
                            return false;
                        }
                    }
                    Fit::General => {
                        if p.div16 && !div {
                            return false;
                        }
                    }
                }
            }
            ArgValue::Ptr { addr, ty } => {
                let Some(p) = param else {
                    return false;
                };
                if p.ty != ty {
                    return false;
                }
                let div = addr % 16 == 0;
                match fit {
                    Fit::Exact => {
                        if p.div16 != div {
                            return false;
                        }
                    }
                    Fit::General => {
                        if p.div16 && !div {
                            return false;
                        }
                    }
                }
            }
            ArgValue::F32(_) => {
                let Some(p) = param else {
                    return false;
                };
                if p.ty != "fp32" {
                    return false;
                }
            }
            ArgValue::U64(x) => {
                let Some(p) = param else {
                    return false;
                };
                if p.ty != "u64" {
                    return false;
                }
                let div = x % 16 == 0;
                match fit {
                    Fit::Exact => {
                        if p.div16 != div {
                            return false;
                        }
                    }
                    Fit::General => {
                        if p.div16 && !div {
                            return false;
                        }
                    }
                }
            }
        }
        runtime += 1;
    }
    runtime == k.params.len()
}

/// Preferred general-pass match for selection and capture checks, excluding
/// the runtime-one fallback (`aot.zig:62  pub fn specMatches`).
#[must_use]
pub fn spec_matches(k: &KernelJson, args: &[AotArg<'_>], consts: &[AotConst<'_>]) -> bool {
    folds_ones(k, args) && matches(k, args, consts, Fit::General)
}

/// The host selection half of `aot.Set.find` (`aot.zig:143`): the index of
/// the first variant of `function` matched exactly, else the first folded-ones
/// general match, else the first general match. No trace/log/launch.
#[must_use]
pub fn find_variant(
    specs: &[KernelJson],
    function: &str,
    args: &[AotArg<'_>],
    consts: &[AotConst<'_>],
) -> Option<usize> {
    for (i, k) in specs.iter().enumerate() {
        if k.function == function && matches(k, args, consts, Fit::Exact) {
            return Some(i);
        }
    }
    for (i, k) in specs.iter().enumerate() {
        if k.function == function && folds_ones(k, args) && matches(k, args, consts, Fit::General) {
            return Some(i);
        }
    }
    for (i, k) in specs.iter().enumerate() {
        if k.function == function && matches(k, args, consts, Fit::General) {
            return Some(i);
        }
    }
    None
}

/// The placeholder buffer address `Variants.base` gives a call's tensors:
/// `0` for an empty tensor, else a 256-aligned base + its offset
/// (`calls_check.zig:285`-`:289`).
#[must_use]
pub fn variants_base_address(t: &Tensor<'_>) -> u64 {
    let mut numel: i64 = 1;
    for &n in t.shape {
        numel = numel.wrapping_mul(n);
    }
    if numel == 0 {
        0
    } else {
        0x7f00_0000_0000u64.wrapping_add(t.offset as u64)
    }
}

struct VariantsAddress;

impl Address for VariantsAddress {
    fn of(&self, t: Tensor<'_>) -> Result<u64, SplitError> {
        Ok(variants_base_address(&t))
    }
}

/// Triton variant choice on the host: exactly one compiled variant may match,
/// the one the capture launched (`calls_check.zig:279  pub const Variants`).
#[derive(Clone)]
pub struct Variants<'a> {
    pub specs: &'a [KernelJson],
    pub checked: usize,
    pub wrong: usize,
}

impl<'a> Variants<'a> {
    #[must_use]
    pub fn new(specs: &'a [KernelJson]) -> Variants<'a> {
        Variants {
            specs,
            checked: 0,
            wrong: 0,
        }
    }

    /// Upstream: `calls_check.zig:291  pub fn check`. `None` when the call
    /// is not Triton or exactly one variant matches the captured hash;
    /// `Some` names the mismatch otherwise.
    ///
    /// # Errors
    /// The [`crate::triton_call::Error`] of splitting the call's arguments.
    ///
    /// # Panics
    /// When `op` carries no string `hash`.
    pub fn check(
        &mut self,
        c: &Call<'_>,
        op: &serde_json::Map<String, Value>,
    ) -> Result<Option<String>, SplitError> {
        if !c.triton {
            return Ok(None);
        }
        let mine: Vec<&KernelJson> = self.specs.iter().filter(|s| s.function == c.name).collect();
        let sp = triton_call::split(c, &mine, &VariantsAddress)?;
        self.checked += 1;
        let mut hit: Option<&str> = None;
        let mut n: usize = 0;
        for s in &mine {
            if spec_matches(s, &sp.args, &sp.consts) {
                n += 1;
                hit = Some(&s.hash);
            }
        }
        let want = op
            .get("hash")
            .and_then(Value::as_str)
            .expect("a captured hash");
        if n == 1 && hit == Some(want) {
            return Ok(None);
        }
        self.wrong += 1;
        let short = want.get(..12).unwrap_or(want);
        Ok(Some(format!(
            "{n} of {} variants match (want {short})",
            mine.len()
        )))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The upstream fixture (`aot.zig:400`-`:414`).
    const FIXTURE: &str = r#"{"kernels": [
  {"fn": "add", "hash": "a16", "name": "add_k", "num_warps": 4, "extra": "ignored",
   "params": [{"name": "x", "type": "fp16", "div16": true, "nospec": false},
              {"name": "n", "type": "i32", "div16": true, "nospec": false}],
   "consts": {"BLOCK": {"int": 128}}},
  {"fn": "add", "hash": "a1", "name": "add_k", "num_warps": 4,
   "params": [{"name": "x", "type": "fp16", "div16": false, "nospec": false},
              {"name": "n", "type": "i32", "div16": false, "nospec": false}],
   "consts": {"BLOCK": {"int": 128}}},
  {"fn": "add", "hash": "one", "name": "add_k", "num_warps": 4,
   "params": [{"name": "x", "type": "fp16", "div16": true, "nospec": false}],
   "consts": {"BLOCK": {"int": 128}, "n": {"int": 1}}}
]}"#;

    fn picked<'a>(
        specs: &'a [KernelJson],
        args: &[AotArg<'_>],
        consts: &[AotConst<'_>],
    ) -> Option<&'a str> {
        specs
            .iter()
            .find(|k| spec_matches(k, args, consts))
            .map(|k| k.hash.as_str())
    }

    fn find_hash<'a>(
        specs: &'a [KernelJson],
        function: &str,
        args: &[AotArg<'_>],
        consts: &[AotConst<'_>],
    ) -> Option<&'a str> {
        find_variant(specs, function, args, consts).map(|i| specs[i].hash.as_str())
    }

    /// Mirrors `aot.zig:421` "aot specs: Triton's specialization picks the
    /// variant; a launch no variant covers picks none".
    #[test]
    fn aot_specs_triton_specialization_picks_the_variant_and_none_when_uncovered() {
        let specs = parse_specs(FIXTURE).unwrap();
        assert_eq!(specs.len(), 3);
        assert_eq!(specs[0].num_ctas, 1); // a field aot.json leaves out takes its default
        let block = [ci("BLOCK", 128)];
        assert_eq!(
            picked(&specs, &[ptr("x", "fp16", 0x1000), int("n", 64)], &block),
            Some("a16")
        );
        assert_eq!(
            picked(&specs, &[ptr("x", "fp16", 0x1004), int("n", 63)], &block),
            Some("a1")
        );
        // n == 1 was folded into a constexpr when Triton compiled it: only
        // the variant without an n parameter takes it.
        assert_eq!(
            picked(&specs, &[ptr("x", "fp16", 0x1000), int("n", 1)], &block),
            Some("one")
        );
        // An unaligned pointer with a 16-divisible count: the variant that
        // assumes neither serves it.
        assert_eq!(
            picked(&specs, &[ptr("x", "fp16", 0x1004), int("n", 64)], &block),
            Some("a1")
        );
        // Another dtype, another constexpr: no variant was captured.
        assert_eq!(
            picked(&specs, &[ptr("x", "bf16", 0x1000), int("n", 64)], &block),
            None
        );
        assert_eq!(
            picked(
                &specs,
                &[ptr("x", "fp16", 0x1000), int("n", 64)],
                &[ci("BLOCK", 256)]
            ),
            None
        );
    }

    /// Mirrors `aot.zig:480` "a variant captured without div16 serves a
    /// 16-aligned pointer".
    #[test]
    fn a_variant_captured_without_div16_serves_a_16_aligned_pointer() {
        let specs = parse_specs(
            r#"{"kernels":[{"fn":"k","hash":"a","name":"k","num_warps":4,
             "params":[{"name":"P","type":"*i8","div16":false,"nospec":false}],"consts":{}}]}"#,
        )
        .unwrap();
        assert_eq!(
            find_hash(&specs, "k", &[ptr("P", "*i8", 0x1000)], &[]),
            Some("a")
        );
    }

    fn kernel(json: &str) -> KernelJson {
        serde_json::from_str(json).unwrap()
    }

    /// Mirrors `aot.zig:491` "a variant captured with div16 refuses an
    /// unaligned pointer".
    #[test]
    fn a_variant_captured_with_div16_refuses_an_unaligned_pointer() {
        let k = kernel(
            r#"{"fn":"k","hash":"a","name":"k","num_warps":4,
                "params":[{"name":"P","type":"*i8","div16":true,"nospec":false}],"consts":{}}"#,
        );
        let unaligned = [ptr("P", "*i8", 0x1008)];
        assert!(!matches(&k, &unaligned, &[], Fit::Exact));
        assert!(!matches(&k, &unaligned, &[], Fit::General));
    }

    /// Mirrors `aot.zig:506` "an aligned pointer takes the div16 variant when
    /// the set holds both".
    #[test]
    fn an_aligned_pointer_takes_the_div16_variant_when_the_set_holds_both() {
        let specs = parse_specs(
            r#"{"kernels":[{"fn":"k","hash":"a","name":"k","num_warps":4,
             "params":[{"name":"P","type":"*i8","div16":false,"nospec":false}],"consts":{}},
             {"fn":"k","hash":"b","name":"k","num_warps":4,
             "params":[{"name":"P","type":"*i8","div16":true,"nospec":false}],"consts":{}}]}"#,
        )
        .unwrap();
        assert_eq!(
            find_hash(&specs, "k", &[ptr("P", "*i8", 0x1000)], &[]),
            Some("b")
        );
    }

    /// Mirrors `aot.zig:519` "a launch of 1 takes the variant Triton folded
    /// it into when the set holds it, in either pass".
    #[test]
    fn a_launch_of_1_takes_the_variant_triton_folded_it_into() {
        let specs = parse_specs(
            r#"{"kernels":[{"fn":"k","hash":"a","name":"k","num_warps":4,
             "params":[{"name":"R","type":"i32","div16":false,"nospec":false}],"consts":{}},
             {"fn":"k","hash":"b","name":"k","num_warps":4,"params":[],"consts":{"R":{"int":1}}}]}"#,
        )
        .unwrap();
        let runtime = &specs[0];
        assert!(!matches(runtime, &[int("R", 1)], &[], Fit::Exact));
        assert_eq!(find_hash(&specs, "k", &[int("R", 1)], &[]), Some("b"));
        assert!(matches(runtime, &[int("R", 5)], &[], Fit::Exact));
        assert!(!matches(runtime, &[int("R", 32)], &[], Fit::Exact));
        assert_eq!(find_hash(&specs, "k", &[int("R", 32)], &[]), Some("a"));
    }

    /// Mirrors `aot.zig:535` "a launch of 1 with no folded variant in the set
    /// takes the runtime-parameter variant".
    #[test]
    fn a_launch_of_1_with_no_folded_variant_takes_the_runtime_parameter() {
        let specs = parse_specs(
            r#"{"kernels":[{"fn":"k","hash":"a","name":"k","num_warps":4,
             "params":[{"name":"R","type":"i32","div16":false,"nospec":false}],"consts":{}}]}"#,
        )
        .unwrap();
        assert!(!matches(&specs[0], &[int("R", 1)], &[], Fit::Exact));
        assert_eq!(find_hash(&specs, "k", &[int("R", 1)], &[]), Some("a"));
    }

    /// Mirrors `aot.zig:546` "a folded variant of a launch's 1 wins over a
    /// runtime variant that also matches".
    #[test]
    fn a_folded_variant_of_a_launchs_1_wins_over_a_runtime_variant() {
        let specs = parse_specs(
            r#"{"kernels":[{"fn":"k","hash":"a","name":"k","num_warps":4,
             "params":[{"name":"P","type":"*i8","div16":false,"nospec":false},{"name":"R","type":"i32","div16":false,"nospec":false}],"consts":{}},
             {"fn":"k","hash":"b","name":"k","num_warps":4,
             "params":[{"name":"P","type":"*i8","div16":false,"nospec":false}],"consts":{"R":{"int":1}}}]}"#,
        )
        .unwrap();
        assert_eq!(
            find_hash(&specs, "k", &[ptr("P", "*i8", 0x1000), int("R", 1)], &[]),
            Some("b")
        );
    }

    /// Mirrors `aot.zig:560` "a folded variant that cannot serve leaves the
    /// launch to the runtime variant".
    #[test]
    fn a_folded_variant_that_cannot_serve_leaves_the_runtime_variant() {
        let specs = parse_specs(
            r#"{"kernels":[{"fn":"k","hash":"a","name":"k","num_warps":4,
             "params":[{"name":"P","type":"*i8","div16":false,"nospec":false},{"name":"R","type":"i32","div16":false,"nospec":false}],"consts":{}},
             {"fn":"k","hash":"b","name":"k","num_warps":4,
             "params":[{"name":"P","type":"*i8","div16":true,"nospec":false}],"consts":{"R":{"int":1}}}]}"#,
        )
        .unwrap();
        assert_eq!(
            find_hash(&specs, "k", &[ptr("P", "*i8", 0x1008), int("R", 1)], &[]),
            Some("a")
        );
    }

    /// Mirrors `aot.zig:574` "aot fallback: nospec ones preserve the original
    /// general pass in either candidate order".
    #[test]
    fn aot_fallback_nospec_ones_preserve_the_general_pass_in_either_order() {
        let mut specs = parse_specs(
            r#"{"kernels":[{"fn":"k","hash":"runtime","name":"k","num_warps":4,
             "params":[{"name":"P","type":"*i8","div16":false,"nospec":false},{"name":"R","type":"i32","div16":false,"nospec":true},{"name":"S","type":"i32","div16":false,"nospec":false}],"consts":{}},
             {"fn":"k","hash":"folded","name":"k","num_warps":4,
             "params":[{"name":"P","type":"*i8","div16":false,"nospec":false},{"name":"R","type":"i32","div16":false,"nospec":true}],"consts":{"S":{"int":1}}}]}"#,
        )
        .unwrap();
        for order in 0..2 {
            if order == 1 {
                specs.swap(0, 1);
            }
            let args = [ptr("P", "*i8", 0x1000), int("R", 1), int("S", 1)];
            assert_eq!(find_hash(&specs, "k", &args, &[]), Some("folded"));
            assert_eq!(
                find_hash(
                    &specs,
                    "k",
                    &[ptr("P", "*i8", 0x1000), int("R", 1), int("S", 2)],
                    &[],
                ),
                Some("runtime")
            );
        }
        let mut runtime = kernel(
            r#"{"fn":"k","hash":"runtime","name":"k","num_warps":4,
                "params":[{"name":"P","type":"*i8","div16":false,"nospec":false},{"name":"R","type":"i32","div16":false,"nospec":true},{"name":"S","type":"i32","div16":false,"nospec":false}],"consts":{}}"#,
        );
        let args = [ptr("P", "*i8", 0x1000), int("R", 1), int("S", 1)];
        assert!(matches(&runtime, &args, &[], Fit::General));
        assert!(!matches(&runtime, &args, &[ci("BLOCK", 256)], Fit::General));
        assert!(!matches(
            &runtime,
            &[ptr("P", "*f32", 0x1000), int("R", 1), int("S", 1)],
            &[],
            Fit::General
        ));
        assert!(!matches(
            &runtime,
            &[ptr("P", "*i8", 0x1000), float("R", 1.0), int("S", 1)],
            &[],
            Fit::General
        ));
        assert!(!matches(&runtime, &args[..2], &[], Fit::General));
        runtime.params[0].div16 = true;
        assert!(!matches(
            &runtime,
            &[ptr("P", "*i8", 0x1008), int("R", 1), int("S", 1)],
            &[],
            Fit::General
        ));
    }

    /// Port-added: `parseSpecs` default fields, unknown fields, malformed
    /// sets, and PDL validation through `cuda::aot_pdl`.
    #[test]
    fn parse_specs_defaults_refuses_bad_json_and_pdl_mismatch() {
        assert_eq!(parse_specs("[]").err(), Some(SpecError::BadJson));
        assert_eq!(parse_specs("{}").err(), Some(SpecError::BadJson));
        assert_eq!(
            parse_specs(r#"{"kernels":[{"fn":"k"}]}"#).err(),
            Some(SpecError::BadJson)
        );
        let specs = parse_specs(
            r#"{"kernels":[{"fn":"k","hash":"h","name":"k","num_warps":4,"pdl":true,
                "params":[],"consts":{"PDL":{"int":1}}}]}"#,
        )
        .unwrap();
        assert_eq!(specs[0].global_align, 1);
        assert!(specs[0].pdl);
        assert_eq!(
            parse_specs(
                r#"{"kernels":[{"fn":"k","hash":"h","name":"k","num_warps":4,"pdl":true,
                    "params":[]}]}"#
            )
            .err(),
            Some(SpecError::PdlMismatch)
        );
    }

    fn tensor<'a>(role: &'a str, shape: &'a [i64], offset: i64) -> Tensor<'a> {
        Tensor {
            role: crate::block_calls::Role::Buf(role),
            dt: crate::block_calls::Dt::Bf16,
            shape,
            stride: shape,
            offset,
        }
    }

    /// Port-added: `Variants` mirrors `calls_check.zig:291`: non-Triton calls
    /// are ignored, one matching variant with the captured hash passes, and
    /// zero/two matches, a wrong hash and a different name report the count
    /// with the 12-character wanted hash.
    #[test]
    fn variants_checks_exactly_one_matching_variant_and_the_captured_hash() {
        let specs = parse_specs(
            r#"{"kernels":[
             {"fn":"k","hash":"aaaa1111bbbb2222","name":"k","num_warps":4,
              "params":[{"name":"X","type":"*bf16","div16":false,"nospec":false},
                        {"name":"N","type":"i32","div16":false,"nospec":false}],
              "consts":{"TILE":{"int":16}}},
             {"fn":"k","hash":"cccc3333dddd4444","name":"k","num_warps":4,
              "params":[{"name":"X","type":"*bf16","div16":false,"nospec":false},
                        {"name":"N","type":"i32","div16":false,"nospec":false}],
              "consts":{"TILE":{"int":16}}},
             {"fn":"g","hash":"eeee5555ffff6666","name":"g","num_warps":4,
              "params":[{"name":"X","type":"*bf16","div16":false,"nospec":false},
                        {"name":"N","type":"i32","div16":false,"nospec":false}],
              "consts":{"TILE":{"int":16}}}
            ]}"#,
        )
        .unwrap();
        let shape = [3i64, 4];
        let t = tensor("L.x", &shape, 0);
        let n = crate::block_calls::Named {
            name: "N",
            arg: crate::block_calls::Arg::I(7),
        };
        let x = crate::block_calls::Named {
            name: "X",
            arg: crate::block_calls::Arg::T(t),
        };
        let args = [x, n];
        let make = |triton: bool, name: &'static str| Call {
            triton,
            name,
            args: &args,
            ..Call::default()
        };
        let mut v = Variants::new(&specs);
        let op = |hash: &str| {
            let mut m = serde_json::Map::new();
            m.insert("hash".to_owned(), Value::String(hash.to_owned()));
            m
        };
        // Non-Triton calls are ignored and do not count as checked.
        assert_eq!(v.check(&make(false, "k"), &op("x")), Ok(None));
        assert_eq!((v.checked, v.wrong), (0, 0));
        // Two variants match: wrong even with one of their hashes.
        assert_eq!(
            v.check(&make(true, "k"), &op("aaaa1111bbbb2222")),
            Ok(Some("2 of 2 variants match (want aaaa1111bbbb)".to_owned()))
        );
        assert_eq!((v.checked, v.wrong), (1, 1));
        // A single variant of another function passes only with its hash.
        assert_eq!(v.check(&make(true, "g"), &op("eeee5555ffff6666")), Ok(None));
        assert_eq!((v.checked, v.wrong), (2, 1));
        assert_eq!(
            v.check(&make(true, "g"), &op("0000aaaa1111")),
            Ok(Some("1 of 1 variants match (want 0000aaaa1111)".to_owned()))
        );
        assert_eq!((v.checked, v.wrong), (3, 2));
        // No spec of this function: zero of zero.
        assert_eq!(
            v.check(&make(true, "missing"), &op("1234567890abcdef")),
            Ok(Some("0 of 0 variants match (want 1234567890ab)".to_owned()))
        );
        assert_eq!((v.checked, v.wrong), (4, 3));
        // Empty tensor base address is 0; non-empty is base + offset.
        let empty = Tensor {
            shape: &[0],
            stride: &[1],
            ..t
        };
        assert_eq!(variants_base_address(&empty), 0);
        assert_eq!(variants_base_address(&t), 0x7f00_0000_0000);
        let shifted = Tensor { offset: 12, ..t };
        assert_eq!(variants_base_address(&shifted), 0x7f00_0000_0000 + 12);
        // takesRuntimeOne reads a non-nospec i32 1 at runtime.
        let k_runtime = kernel(
            r#"{"fn":"k","hash":"r","name":"k","num_warps":4,
                "params":[{"name":"N","type":"i32","div16":false,"nospec":false}],"consts":{}}"#,
        );
        assert!(takes_runtime_one(&k_runtime, &[int("N", 1)]));
        assert!(!takes_runtime_one(&k_runtime, &[int("N", 2)]));
    }
}
