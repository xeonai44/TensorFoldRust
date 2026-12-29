//! The lane host's reply-grammar compilation: a structured request's
//! `Structure` becomes a stream `Constraint`, from the server's compiler and
//! optional compiled handle, or the host's `xgrammar` refusal.
//!
//! Port of `zig/src/core/lane_host.zig:452  pub fn constraint` and the
//! grammar half of `lane_stream.zig:91-94`: compile or reuse the compiled
//! grammar, arm `grammar_budget` when asked, and map every refusal to the
//! same finished message.
//!
//! The engine crate carries the server's compiler and compiled handles as
//! opaque `Feature` payloads. `Feature::new` requires `Send + Sync`, while
//! `grammar::Compiler`/`Compiled` deliberately keep raw FFI handles and do not
//! claim those auto traits (see `grammar.rs`'s compiler test), and `Constraint`
//! carries a non-`Send` `Rules` matcher. Until the host handoff is bridged
//! without that claim, the lane host's optional `ReplyGrammar` hook calls this
//! module on the engine thread with the host's own handles; requests without
//! a hook stay on the unconstrained path (documented in ADR-404).

use tensorfold_engine::{Structure, StructureKind};

use crate::grammar::{self, Compiled, Compiler, Constraint};

/// The finished message a structured request fails with when its grammar
/// cannot start (`lane_stream.zig:94`).
pub const FAILED: &str = "the reply's grammar could not start (xgrammar)";

/// Why a structured request's reply grammar was refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReplyError {
    /// No compiler was supplied (`lane_host.zig:454  NoGrammarCompiler`).
    NoCompiler,
    /// The library or a matcher refused (`grammar.Error`).
    Grammar(grammar::Error),
}

impl std::fmt::Display for ReplyError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ReplyError::NoCompiler => f.write_str("NoGrammarCompiler"),
            ReplyError::Grammar(e) => e.fmt(f),
        }
    }
}

impl std::error::Error for ReplyError {}

impl ReplyError {
    /// The user-visible finished message, as upstream maps every non-OOM
    /// refusal to one line.
    #[must_use]
    pub fn message(&self) -> &'static str {
        FAILED
    }
}

/// A request's parsed reply-grammar fields: structure kind, text, think-end
/// start and whether `grammar_budget` arms the constraint.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Request<'a> {
    pub kind: grammar::Kind,
    pub text: &'a [u8],
    pub after: Option<u32>,
    pub budget: bool,
}

impl<'a> Request<'a> {
    /// Parse the engine's `Structure` into the grammar compiler's fields.
    /// An absent structure is `None` (a plain reply); the kind mapping is
    /// exhaustive, so no malformed kind reaches the compiler.
    #[must_use]
    pub fn of_structure(structure: Option<&'a Structure<'a>>) -> Option<Request<'a>> {
        let st = structure?;
        Some(Request {
            kind: grammar::Kind::from_structure(st.kind),
            text: st.text.as_bytes(),
            after: st.after,
            budget: st.budget,
        })
    }

    /// The kind a `StructureKind` names (without a structure record).
    #[must_use]
    pub fn of_kind(kind: StructureKind, text: &'a str) -> Request<'a> {
        Request {
            kind: grammar::Kind::from_structure(kind),
            text: text.as_bytes(),
            after: None,
            budget: false,
        }
    }
}

/// A reply grammar from the compiler: the handed compiled grammar when one is
/// present (no compile), else a fresh compile of the request's text; armed
/// when `budget` is set.
///
/// Upstream: `lane_host.zig:452  pub fn constraint`.
///
/// # Errors
/// [`ReplyError::NoCompiler`] without a compiler, and
/// [`ReplyError::Grammar`] for the library's or the budget arm's refusal.
pub fn compile(
    req: &Request<'_>,
    compiler: Option<&Compiler>,
    compiled: Option<&Compiled>,
) -> Result<Constraint, ReplyError> {
    let c = compiler.ok_or(ReplyError::NoCompiler)?;
    // the server's compile, without the lock
    let mut k = if let Some(g) = compiled {
        c.constrained(g, req.after)
            .map_err(ReplyError::Grammar)?
    } else {
        c.constraint(req.kind, req.text, req.after)
            .map_err(ReplyError::Grammar)?
    };
    if req.budget {
        k.arm().map_err(ReplyError::Grammar)?;
    }
    Ok(k)
}

/// A structured request's `Structure` compiled into a constraint, or `None`
/// when the request carries no structure.
///
/// # Errors
/// As [`compile`].
pub fn compile_structure(
    structure: Option<&Structure<'_>>,
    compiler: Option<&Compiler>,
    compiled: Option<&Compiled>,
) -> Result<Option<Constraint>, ReplyError> {
    let Some(st) = structure else {
        return Ok(None);
    };
    let req = Request::of_structure(Some(st)).expect("the structure is present");
    compile(&req, compiler, compiled).map(Some)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::grammar::ffi_tests;

    fn structure<'a>(kind: StructureKind, text: &'a str, budget: bool) -> Structure<'a> {
        Structure {
            kind,
            text,
            budget,
            ..Structure::default()
        }
    }

    /// Port-added walk of `lane_host.zig:452 constraint` with the stand-in
    /// compiler: a compiled grammar handed in compiles nothing, a fresh
    /// request compiles, and both walk the same masks.
    #[test]
    fn a_compiled_grammar_handed_in_compiles_nothing_and_walks_the_same_masks() {
        ffi_tests::reset();
        let c = ffi_tests::compiler();
        let text = "{\"type\":\"object\"}";
        let g = ffi_tests::compile(&c, grammar::Kind::JsonSchema, text.as_bytes())
            .expect("the server's compile");
        let before = ffi_tests::compiles();
        let handed = compile_structure(
            Some(&structure(StructureKind::JsonSchema, text, false)),
            Some(&c),
            Some(&g),
        )
        .expect("compiled constraint")
        .expect("a structure");
        assert_eq!(before, ffi_tests::compiles(), "handed compile runs no compile");
        let fresh = compile_structure(
            Some(&structure(StructureKind::JsonSchema, text, false)),
            Some(&c),
            None,
        )
        .expect("fresh constraint")
        .expect("a structure");
        assert_eq!(before + 1, ffi_tests::compiles());
        let mut handed = handed;
        let mut fresh = fresh;
        // The first allowed token agrees step for step (the fake's masks).
        for _ in 0..4 {
            let w1 = handed.next().unwrap().expect("handed bits");
            let w2 = fresh.next().unwrap().expect("fresh bits");
            assert_eq!(w1, w2);
            let t1 = (0..64u32)
                .find(|&t| w1[t as usize / 32] >> (t % 32) & 1 == 1)
                .expect("an allowed token");
            assert!(handed.follow(t1).unwrap());
            assert!(fresh.follow(t1).unwrap());
        }
        // A budgeted structure arms the constraint; a plain one leaves it off.
        let mut plain = compile_structure(
            Some(&structure(StructureKind::JsonSchema, text, false)),
            Some(&c),
            Some(&g),
        )
        .unwrap()
        .unwrap();
        assert!(plain.budget_mut().is_none());
        let mut budgeted = compile_structure(
            Some(&structure(StructureKind::JsonSchema, text, true)),
            Some(&c),
            Some(&g),
        )
        .unwrap()
        .unwrap();
        assert!(budgeted.budget_mut().is_some());
        // The handed compiled grammar stays the caller's; reset frees counters.
        ffi_tests::reset();
    }

    /// Port-added: the host's grammar refusals — no compiler, absent
    /// structure (None), a malformed text and an unsupported budget arm —
    /// map to the one xgrammar message.
    #[test]
    fn grammar_refusals_map_to_the_xgrammar_message_and_missing_structures_are_none() {
        ffi_tests::reset();
        let c = ffi_tests::compiler();
        assert!(matches!(
            compile_structure(None, Some(&c), None),
            Ok(None)
        ));
        let no = compile_structure(
            Some(&structure(StructureKind::Regex, "a+", false)),
            None,
            None,
        )
        .err()
        .expect("no compiler");
        assert_eq!(no, ReplyError::NoCompiler);
        assert_eq!(no.message(), FAILED);
        assert_eq!(no.to_string(), "NoGrammarCompiler");
        let bad = compile_structure(
            Some(&structure(StructureKind::JsonSchema, "bad", false)),
            Some(&c),
            None,
        )
        .err()
        .expect("bad grammar");
        assert_eq!(bad.message(), FAILED);
        assert!(matches!(bad, ReplyError::Grammar(grammar::Error::Grammar)));
        // A matcher without budget support refuses arming.
        struct NoBudget;
        impl crate::grammar::Rules for NoBudget {
            fn accept(&mut self, _: u32) -> Result<bool, grammar::Error> {
                Ok(true)
            }
            fn rollback(&mut self, _: usize) -> Result<(), grammar::Error> {
                Ok(())
            }
            fn terminated(&self) -> bool {
                false
            }
            fn fill(&mut self, _: &mut [u32]) -> Result<(), grammar::Error> {
                Ok(())
            }
            fn drafts(&mut self, _: &mut [u32]) -> Result<usize, grammar::Error> {
                Ok(0)
            }
        }
        let mut k = Constraint::init(Box::new(NoBudget), 2, None);
        assert_eq!(
            k.arm().err(),
            Some(grammar::Error::GrammarBudgetUnsupported)
        );
        // Every structure kind maps in order to the library's kind.
        let kinds = [
            (StructureKind::Json, grammar::Kind::Json),
            (StructureKind::JsonSchema, grammar::Kind::JsonSchema),
            (StructureKind::Regex, grammar::Kind::Regex),
            (StructureKind::Choice, grammar::Kind::Choice),
            (StructureKind::Grammar, grammar::Kind::Grammar),
            (StructureKind::StructuralTag, grammar::Kind::StructuralTag),
        ];
        for (st, g) in kinds {
            let req = Request::of_kind(st, "x");
            assert_eq!(req.kind, g);
            assert_eq!(req.text, b"x");
        }
    }
}
