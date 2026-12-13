//! TensorFold's chat-template engine: Jinja2 rendered as Hugging Face's
//! `apply_chat_template` renders it.
//!
//! Port of `zig/src/core/template/template.zig` (267 lines). The arena is
//! Rust's own ownership: `Compiled` owns the AST, and the render's scratch is
//! ordinary values. Upstream's capped allocator has no Rust counterpart (a
//! scoped allocator cannot be installed), so `Limits.bytes` is carried but
//! not enforced; the step and stack limits remain the sandbox.

use super::{
    access, ast, eval, filters, lexer, marks, parser, pyjson, scope, value,
};
use super::ast::Ast;
use super::value::{Map, Rt, Value};
use serde_json::Value as Json;
use std::borrow::Cow;

pub use super::eval::Limits;
pub use super::provenance::{Span, Str};
pub use super::unicode;

/// The engine's failure; the port has no `OutOfMemory` (allocation failure
/// aborts).
///
/// Upstream: `template.zig:15  pub const Error`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    TemplateFailed,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("template failed")
    }
}

impl std::error::Error for Error {}

/// Why rendering failed; `raised` marks the template's own
/// `raise_exception` message.
///
/// Upstream: `template.zig:21  pub const Diag`.
#[derive(Clone, Debug, Default)]
pub struct Diag {
    pub msg: String,
    pub raised: bool,
}

/// A parsed template; it owns the syntax tree.
///
/// Upstream: `template.zig:24  pub const Compiled`.
#[derive(Clone, Debug)]
pub struct Compiled {
    pub ast: Ast,
    pub tree: ast::Template,
    pub limits: Limits,
}

/// What a walk of the tree found: a filter or test the engine lacks, and an
/// expression taller than the parser's depth.
///
/// Upstream: `template.zig:36  const Check`.
#[derive(Clone, Debug)]
struct Check {
    bad: Option<String>,
    tall: bool,
    room: u32,
}

impl Default for Check {
    fn default() -> Check {
        Check {
            bad: None,
            tall: false,
            room: parser::MAX_DEPTH,
        }
    }
}

/// Upstream: `template.zig:38  fn checkNames`.
fn check_names(ast: &Ast, stmts: &[ast::Stmt], found: &mut Check) {
    fn expr(arena: &Ast, e: ast::ExprId, out: &mut Check) {
        // A loop builds `a + a + a ...` without recursing: its height is
        // checked here, before any whole walk.
        if out.room == 0 {
            out.tall = true;
            return;
        }
        out.room -= 1;
        match arena.expr(e) {
            ast::Expr::Filter { name, .. } if !access::among(name, filters::IMPLEMENTED) => {
                out.bad = Some(name.clone());
            }
            ast::Expr::Is { name, .. } if !access::among(name, filters::TESTS) => {
                out.bad = Some(name.clone());
            }
            _ => {}
        }
        let _ = arena.each_child(e, out, &mut |out, child| {
            expr(arena, child, out);
            Ok::<(), std::convert::Infallible>(())
        });
        out.room += 1;
    }
    fn body(arena: &Ast, b: &[ast::Stmt], out: &mut Check) {
        for st in b {
            match st {
                ast::Stmt::Output(pieces) => {
                    for pc in pieces {
                        if let ast::Piece::Expr(e) = pc {
                            expr(arena, *e, out);
                        }
                    }
                }
                ast::Stmt::For(id) => {
                    let f = &arena.fors[id.index()];
                    expr(arena, f.iter, out);
                    if let Some(t) = f.filter {
                        expr(arena, t, out);
                    }
                    body(arena, &f.body, out);
                    body(arena, &f.else_body, out);
                }
                ast::Stmt::If(id) => ifs(arena, *id, out),
                ast::Stmt::Assign { value, .. } => expr(arena, *value, out),
                ast::Stmt::BlockSet(id) => {
                    let b2 = &arena.block_sets[id.index()];
                    if let Some(f) = b2.filter {
                        expr(arena, f, out);
                    }
                    body(arena, &b2.body, out);
                }
                ast::Stmt::Macro(id) => {
                    let m = &arena.macros[id.index()];
                    for d in &m.defaults {
                        expr(arena, *d, out);
                    }
                    body(arena, &m.body, out);
                }
                ast::Stmt::Scoped(id) => body(arena, &arena.scopeds[id.index()].body, out),
                ast::Stmt::Break | ast::Stmt::Continue => {}
            }
        }
    }
    fn ifs(arena: &Ast, id: ast::IfId, out: &mut Check) {
        let n = &arena.ifs[id.index()];
        expr(arena, n.test_expr, out);
        body(arena, &n.body, out);
        for e in &n.elifs {
            ifs(arena, *e, out);
        }
        body(arena, &n.else_body, out);
    }
    body(ast, stmts, found);
}

/// Records why a compile or render failed and returns the error.
///
/// Upstream: `template.zig:156  fn report`.
fn report(diag: Option<&mut Diag>, msg: String) -> Error {
    if let Some(d) = diag {
        d.msg = msg;
    }
    Error::TemplateFailed
}

/// Lexes, parses and scopes `source`; unknown filters and tests fail here, as
/// Jinja2's compiler does.
///
/// Upstream: `template.zig:162  pub fn compile`.
pub fn compile(source: &[u8], diag: Option<&mut Diag>) -> Result<Compiled, Error> {
    let normalized = lexer::normalize(source);
    let toks = {
        let mut lx = lexer::Lexer::new(&normalized);
        match lexer::tokenize(&mut lx) {
            Ok(toks) => toks,
            Err(_) => {
                return Err(report(
                    diag,
                    format!("template syntax error: {}", lx.msg),
                ));
            }
        }
    };
    let mut arena = Ast::default();
    let body = {
        let mut p = parser::Parser::new(&toks, &mut arena);
        match p.parse() {
            Ok(body) => body,
            Err(_) => {
                return Err(report(
                    diag,
                    format!("template syntax error: {}", p.msg),
                ));
            }
        }
    };
    let mut found = Check::default();
    check_names(&arena, &body, &mut found);
    if found.tall {
        return Err(report(
            diag,
            format!(
                "template syntax error: an expression is nested more than {} levels deep",
                parser::MAX_DEPTH
            ),
        ));
    }
    let frame = {
        let mut z = scope::Analyzer::new(&mut arena);
        match z.run(&body) {
            Ok(frame) => frame,
            Err(_) => {
                return Err(report(
                    diag,
                    format!("template syntax error: {}", z.msg),
                ));
            }
        }
    };
    if let Some(name) = found.bad {
        return Err(report(
            diag,
            format!("template uses unsupported filter or test '{name}'"),
        ));
    }
    Ok(Compiled {
        ast: arena,
        tree: ast::Template {
            body,
            frame: Some(frame),
        },
        limits: Limits::default(),
    })
}

/// Renders with HF's variables: messages, tools (none when absent),
/// documents, add_generation_prompt, then `context`.
///
/// Upstream: `template.zig:180  pub fn render`.
pub fn render(
    t: &Compiled,
    messages: &Json,
    tools: &Json,
    context: &Json,
    add_generation_prompt: bool,
    diag: Option<&mut Diag>,
) -> Result<Vec<u8>, Error> {
    let result = render_provenance(t, messages, tools, context, add_generation_prompt, diag)?;
    Ok(result.s.into_owned())
}

/// Renders the actual request text and its byte provenance.
///
/// Upstream: `template.zig:187  pub fn renderProvenance`.
pub fn render_provenance(
    t: &Compiled,
    messages: &Json,
    tools: &Json,
    context: &Json,
    add_generation_prompt: bool,
    diag: Option<&mut Diag>,
) -> Result<Str<'static>, Error> {
    render_provenance_globals(
        t,
        messages,
        tools,
        context,
        &Json::Null,
        add_generation_prompt,
        diag,
    )
}

/// Checkpoint-owned globals are template data; request context overrides
/// them and retains its provenance.
///
/// Upstream: `template.zig:192  pub fn renderProvenanceGlobals`.
pub fn render_provenance_globals(
    t: &Compiled,
    messages: &Json,
    tools: &Json,
    context: &Json,
    template_globals: &Json,
    add_generation_prompt: bool,
    diag: Option<&mut Diag>,
) -> Result<Str<'static>, Error> {
    render_with(
        t,
        messages,
        tools,
        context,
        template_globals,
        add_generation_prompt,
        diag,
        None,
    )
}

/// `render_provenance_globals`, and with `starts` the byte where each
/// message's own output starts (sorted).
///
/// Upstream: `template.zig:197  pub fn renderMarked`.
#[allow(clippy::too_many_arguments)]
pub fn render_marked(
    t: &Compiled,
    messages: &Json,
    tools: &Json,
    context: &Json,
    template_globals: &Json,
    add_generation_prompt: bool,
    diag: Option<&mut Diag>,
    starts: Option<&mut Vec<usize>>,
) -> Result<Str<'static>, Error> {
    render_with(
        t,
        messages,
        tools,
        context,
        template_globals,
        add_generation_prompt,
        diag,
        starts,
    )
}

/// Fills the render's variables in upstream's order.
///
/// Upstream: `template.zig:224  fn run` (its variable half).
fn populate(
    rt: &mut Rt,
    vars: &mut Map<'static>,
    messages: &Json,
    tools: &Json,
    context: &Json,
    template_globals: &Json,
    add_generation_prompt: bool,
) -> Result<(), value::Error> {
    if let Json::Object(obj) = template_globals {
        for (k, v) in obj {
            vars.insert(k.clone(), pyjson::from_json_derived(rt, v, false)?);
        }
    }
    vars.insert("messages".into(), pyjson::from_json(rt, messages)?);
    vars.insert("tools".into(), pyjson::from_json(rt, tools)?);
    vars.insert("documents".into(), Value::None);
    vars.insert(
        "add_generation_prompt".into(),
        Value::Boolean(add_generation_prompt),
    );
    if let Json::Object(obj) = context {
        for (k, v) in obj {
            if matches!(k.as_str(), "messages" | "tools" | "add_generation_prompt") {
                continue;
            }
            vars.insert(k.clone(), pyjson::from_json(rt, v)?);
        }
    }
    Ok(())
}

/// Upstream: `template.zig:201  fn renderWith`.
#[allow(clippy::too_many_arguments)]
fn render_with(
    t: &Compiled,
    messages: &Json,
    tools: &Json,
    context: &Json,
    template_globals: &Json,
    add_generation_prompt: bool,
    diag: Option<&mut Diag>,
    starts: Option<&mut Vec<usize>>,
) -> Result<Str<'static>, Error> {
    let mut diag = diag;
    let mut rt = Rt::default();
    let mut vars: Map<'static> = Map::new();
    if populate(
        &mut rt,
        &mut vars,
        messages,
        tools,
        context,
        template_globals,
        add_generation_prompt,
    )
    .is_err()
    {
        if let Some(d) = diag.as_deref_mut() {
            d.raised = rt.raised;
            d.msg = rt.msg.clone();
        }
        return Err(Error::TemplateFailed);
    }
    let mut out = value::Buffer::default();
    let mut c = eval::Ctx::new(rt, &vars, &t.ast);
    c.limits = t.limits;
    if starts.is_some() {
        let messages = vars.get("messages").expect("messages is set");
        let items = match access::iterate(&mut c.rt, messages) {
            Ok(items) => items,
            Err(_) => {
                if let Some(d) = diag.as_deref_mut() {
                    d.raised = c.rt.raised;
                    d.msg = c.rt.msg.clone();
                }
                return Err(Error::TemplateFailed);
            }
        };
        c.marks = Some(marks::Marks::init(&items, &out));
    }
    if eval::root(&mut c, &t.tree, &mut out).is_err() {
        if let Some(d) = diag {
            d.raised = c.rt.raised;
            d.msg = c.rt.msg.clone();
        }
        return Err(Error::TemplateFailed);
    }
    if let Some(starts) = starts {
        let mut found: Vec<usize> = c
            .marks
            .as_ref()
            .map(|m| m.starts().iter().flatten().copied().collect())
            .unwrap_or_default();
        found.sort_unstable();
        *starts = found;
    }
    Ok(Str {
        s: Cow::Owned(out.text),
        safe: false,
        spans: out.spans,
    })
}

/// One-shot compile and render, the call the engine's chat prompts make.
///
/// Upstream: `template.zig:254  pub fn renderChat`.
pub fn render_chat(
    source: &[u8],
    messages: &Json,
    tools: &Json,
    context: &Json,
    add_generation_prompt: bool,
    diag: Option<&mut Diag>,
) -> Result<Vec<u8>, Error> {
    let mut diag = diag;
    let t = compile(source, diag.as_deref_mut())?;
    render(
        &t,
        messages,
        tools,
        context,
        add_generation_prompt,
        diag,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn render_source(source: &str, messages: Json) -> Result<String, String> {
        let mut diag = Diag::default();
        match render_chat(
            source.as_bytes(),
            &messages,
            &Json::Null,
            &Json::Null,
            true,
            Some(&mut diag),
        ) {
            Ok(text) => Ok(String::from_utf8(text).expect("UTF-8")),
            Err(_) => Err(diag.msg),
        }
    }

    /// Upstream has no walk for the engine's top level; this one pins the
    /// compile/render path, the unsupported filter check and a raised
    /// exception.
    #[test]
    fn the_engine_compiles_and_renders() {
        let messages = json!([{"role": "user", "content": "Hi"}]);
        assert_eq!(
            render_source("{{ messages[0].content | upper }}!", messages.clone()).unwrap(),
            "HI!"
        );
        assert_eq!(
            render_source("{% for m in messages %}{{ m.role }}:{{ m.content }}{% endfor %}", messages.clone()).unwrap(),
            "user:Hi"
        );
        assert_eq!(
            render_source("{{ 'x' | nope }}", messages.clone()).unwrap_err(),
            "template uses unsupported filter or test 'nope'"
        );
        assert_eq!(
            render_source("{{ 'x' is nope }}", messages.clone()).unwrap_err(),
            "template uses unsupported filter or test 'nope'"
        );
        assert_eq!(
            render_source("{% if %}", messages.clone()).unwrap_err(),
            "template syntax error: line 1: expected an expression"
        );
        let mut diag = Diag::default();
        assert!(render_chat(
            b"{{ raise_exception('boom') }}",
            &messages,
            &Json::Null,
            &Json::Null,
            true,
            Some(&mut diag)
        )
        .is_err());
        assert!(diag.raised);
        assert_eq!(diag.msg, "boom");
    }

    /// Upstream's `renderMarked` records each message's start; this walk
    /// pins the sorted starts and a message that wrote nothing.
    #[test]
    fn marked_starts_are_sorted_and_skip_empty_messages() {
        let messages = json!([
            {"role": "user", "content": "a"},
            {"role": "assistant", "content": "b"},
            {"role": "user", "content": "c"},
        ]);
        let source = b"{% for m in messages %}{{ m.content }}{% endfor %}";
        let t = compile(source, None).unwrap();
        let mut starts = Vec::new();
        let text = render_marked(
            &t,
            &messages,
            &Json::Null,
            &Json::Null,
            &Json::Null,
            true,
            None,
            Some(&mut starts),
        )
        .unwrap();
        assert_eq!(text.s.as_ref(), b"abc");
        assert_eq!(starts, [0, 1, 2]);

        let quiet = b"{% for m in messages %}{% if m.role == 'user' %}{{ m.content }}{% endif %}{% endfor %}";
        let t = compile(quiet, None).unwrap();
        let mut starts = Vec::new();
        let text = render_marked(
            &t,
            &messages,
            &Json::Null,
            &Json::Null,
            &Json::Null,
            true,
            None,
            Some(&mut starts),
        )
        .unwrap();
        assert_eq!(text.s.as_ref(), b"ac");
        assert_eq!(starts, [0, 1]);
    }

    /// The compiled limits reach the render.
    #[test]
    fn the_limits_are_honored() {
        let t = compile(b"{% for i in range(100) %}{{ i }}{% endfor %}", None).unwrap();
        let mut t = t;
        t.limits = Limits {
            steps: 5,
            ..Limits::default()
        };
        let mut diag = Diag::default();
        assert!(render(
            &t,
            &Json::Null,
            &Json::Null,
            &Json::Null,
            false,
            Some(&mut diag)
        )
        .is_err());
        assert!(diag.msg.contains("more than 5 steps"), "{}", diag.msg);
    }
}
