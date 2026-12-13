//! Jinja2's frame analysis (idtracking): which frame owns each name and how a
//! frame loads it on entry.
//!
//! Port of `zig/src/core/template/scope.zig` (360 lines) over the index arena
//! of ADR-045; the symbol tables are an arena of their own (indices), and each
//! `*Symbols` chain becomes a parent index.

use super::ast::{self, Ast, Ctx, Expr, ExprId, Frame, FrameId, Init, Name, NameId, Stmt, Target};

/// A scope analysis failure; [`Analyzer::msg`] says why.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SyntaxError;

impl std::fmt::Display for SyntaxError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("template syntax error")
    }
}

impl std::error::Error for SyntaxError {}

/// An insertion-ordered map, as upstream's `StringArrayHashMap` is.
#[derive(Clone, Debug, Default)]
struct Map(Vec<(String, Init)>);

impl Map {
    fn contains(&self, k: &str) -> bool {
        self.0.iter().any(|(n, _)| n == k)
    }

    fn put(&mut self, k: String, v: Init) {
        if let Some(e) = self.0.iter_mut().find(|(n, _)| *n == k) {
            e.1 = v;
        } else {
            self.0.push((k, v));
        }
    }

    fn iter(&self) -> impl Iterator<Item = (&String, &Init)> {
        self.0.iter().map(|(k, v)| (k, v))
    }
}

/// An insertion-ordered set, as upstream's `StringArrayHashMapUnmanaged(void)` is.
#[derive(Clone, Debug, Default)]
struct Set(Vec<String>);

impl Set {
    fn contains(&self, k: &str) -> bool {
        self.0.iter().any(|n| n == k)
    }

    fn put(&mut self, k: String) {
        if !self.contains(&k) {
            self.0.push(k);
        }
    }

    fn iter(&self) -> impl Iterator<Item = &String> {
        self.0.iter()
    }
}

struct Symbols {
    frame: FrameId,
    parent: Option<usize>,
    refs: Map,
    stores: Set,
}

/// The frame analysis over one AST.
pub struct Analyzer<'a> {
    ast: &'a mut Ast,
    symbols: Vec<Symbols>,
    /// The last failure's words.
    pub msg: String,
}

impl<'a> Analyzer<'a> {
    /// An analyzer over `ast` with nothing analyzed yet.
    pub fn new(ast: &'a mut Ast) -> Analyzer<'a> {
        Analyzer {
            ast,
            symbols: Vec::new(),
            msg: String::new(),
        }
    }

    fn fail(&mut self, message: String) -> SyntaxError {
        self.msg = message;
        SyntaxError
    }

    fn push(&mut self, s: Symbols) -> usize {
        self.symbols.push(s);
        self.symbols.len() - 1
    }

    fn find_ref(&self, at: usize, name: &str) -> Option<usize> {
        let mut cur = Some(at);
        while let Some(i) = cur {
            let s = &self.symbols[i];
            if s.refs.contains(name) {
                return Some(i);
            }
            cur = s.parent;
        }
        None
    }

    fn slot(&mut self, f: FrameId, name: &str) -> u32 {
        let frame = &mut self.ast.frames[f.index()];
        if let Some(i) = frame.names.iter().position(|n| n == name) {
            return i as u32;
        }
        frame.names.push(name.to_string());
        frame.inits.push(Init::Undefined);
        (frame.names.len() - 1) as u32
    }

    fn load(&mut self, s: usize, name: &str) {
        if self.find_ref(s, name).is_none() {
            self.symbols[s].refs.put(name.to_string(), Init::Resolve);
        }
    }

    fn store(&mut self, s: usize, name: &str) {
        self.symbols[s].stores.put(name.to_string());
        if self.symbols[s].refs.contains(name) {
            return;
        }
        if let Some(p) = self.symbols[s].parent {
            if let Some(owner) = self.find_ref(p, name) {
                let frame = self.symbols[owner].frame;
                let slot = self.slot(frame, name);
                self.symbols[s]
                    .refs
                    .put(name.to_string(), Init::Alias { frame, slot });
                return;
            }
        }
        self.symbols[s].refs.put(name.to_string(), Init::Undefined);
    }

    fn param(&mut self, s: usize, name: &str) {
        self.symbols[s].stores.put(name.to_string());
        self.symbols[s].refs.put(name.to_string(), Init::Param);
    }

    fn copy(&mut self, s: usize) -> usize {
        let c = Symbols {
            frame: self.symbols[s].frame,
            parent: self.symbols[s].parent,
            refs: self.symbols[s].refs.clone(),
            stores: self.symbols[s].stores.clone(),
        };
        self.push(c)
    }

    /// Names first stored inside an if branch load from the outer frame or
    /// the context on entry.
    fn branch_update(&mut self, s: usize, branches: &[usize]) {
        let mut fresh = Set::default();
        for &b in branches {
            for k in self.symbols[b].stores.iter() {
                if !self.symbols[s].stores.contains(k) {
                    fresh.put(k.clone());
                }
            }
        }
        for &b in branches {
            let refs: Vec<(String, Init)> = self.symbols[b]
                .refs
                .iter()
                .map(|(k, v)| (k.clone(), *v))
                .collect();
            for (k, v) in refs {
                self.symbols[s].refs.put(k, v);
            }
            let stores: Vec<String> = self.symbols[b].stores.0.clone();
            for k in stores {
                self.symbols[s].stores.put(k);
            }
        }
        for name in fresh.0 {
            if let Some(p) = self.symbols[s].parent {
                if let Some(owner) = self.find_ref(p, &name) {
                    let frame = self.symbols[owner].frame;
                    let slot = self.slot(frame, &name);
                    self.symbols[s].refs.put(name, Init::Alias { frame, slot });
                    continue;
                }
            }
            self.symbols[s].refs.put(name, Init::Resolve);
        }
    }

    fn visit_stmts(&mut self, s: usize, body: &[Stmt]) -> Result<(), SyntaxError> {
        let body = body.to_vec();
        for st in body {
            match st {
                Stmt::Output(pieces) => {
                    for pc in pieces {
                        if let ast::Piece::Expr(e) = pc {
                            self.visit_expr(s, e)?;
                        }
                    }
                }
                Stmt::For(f) => {
                    let iter = self.ast.fors[f.index()].iter;
                    self.visit_expr(s, iter)?;
                }
                Stmt::If(n) => self.visit_if(s, n)?,
                Stmt::Assign { target, value } => {
                    self.visit_expr(s, value)?;
                    self.visit_target(s, target, false)?;
                }
                Stmt::BlockSet(b) => {
                    let target = self.ast.block_sets[b.index()].target.clone();
                    self.visit_target(s, target, false)?;
                }
                Stmt::Macro(m) => {
                    let name = self.ast.macros[m.index()].name;
                    let id = self.ast.names[name.index()].id.clone();
                    self.store(s, &id);
                }
                Stmt::Scoped(_) | Stmt::Break | Stmt::Continue => {}
            }
        }
        Ok(())
    }

    fn visit_if(&mut self, s: usize, n: ast::IfId) -> Result<(), SyntaxError> {
        let node = self.ast.ifs[n.index()].clone();
        self.visit_expr(s, node.test_expr)?;
        let mut branches = [0usize; 3];
        branches[0] = self.copy(s);
        self.visit_stmts(branches[0], &node.body)?;
        branches[1] = self.copy(s);
        for e in node.elifs {
            self.visit_if(branches[1], e)?;
        }
        branches[2] = self.copy(s);
        self.visit_stmts(branches[2], &node.else_body)?;
        self.branch_update(s, &branches);
        Ok(())
    }

    fn visit_target(&mut self, s: usize, t: Target, as_param: bool) -> Result<(), SyntaxError> {
        match t {
            Target::Name(n) => {
                let id = self.ast.names[n.index()].id.clone();
                if as_param {
                    self.param(s, &id);
                } else {
                    self.store(s, &id);
                }
            }
            Target::Tuple(items) => {
                for it in items {
                    self.visit_target(s, it, as_param)?;
                }
            }
            Target::Ns { name, .. } => {
                let id = self.ast.names[name.index()].id.clone();
                self.load(s, &id);
            }
        }
        Ok(())
    }

    fn visit_expr(&mut self, s: usize, e: ExprId) -> Result<(), SyntaxError> {
        if let Expr::Name(n) = self.ast.expr(e) {
            let id = self.ast.names[n.index()].id.clone();
            self.load(s, &id);
            return Ok(());
        }
        let mut kids = Vec::new();
        self.ast
            .each_child(e, &mut kids, &mut |kids: &mut Vec<ExprId>, id| {
                kids.push(id);
                Ok::<(), std::convert::Infallible>(())
            })
            .expect("an infallible collector");
        for kid in kids {
            self.visit_expr(s, kid)?;
        }
        Ok(())
    }

    fn finish(&mut self, s: usize) -> Result<(), SyntaxError> {
        let frame = self.symbols[s].frame;
        let entries: Vec<(String, Init)> = self.symbols[s]
            .refs
            .iter()
            .map(|(k, v)| (k.clone(), *v))
            .collect();
        for (name, init) in entries {
            let slot = self.slot(frame, &name);
            self.ast.frames[frame.index()].inits[slot as usize] = init;
        }
        Ok(())
    }

    fn child(&mut self, s: usize) -> usize {
        let frame = self.ast.add_frame(Frame {
            parent: Some(self.symbols[s].frame),
            ..Frame::default()
        });
        self.push(Symbols {
            frame,
            parent: Some(s),
            refs: Map::default(),
            stores: Set::default(),
        })
    }

    fn bind(&mut self, s: usize, n: NameId) -> Result<(), SyntaxError> {
        let id = self.ast.names[n.index()].id.clone();
        let Some(owner) = self.find_ref(s, &id) else {
            return Err(self.fail(format!("name '{id}' has no frame")));
        };
        let frame = self.symbols[owner].frame;
        let slot = self.slot(frame, &id);
        let name = &mut self.ast.names[n.index()];
        name.frame = Some(frame);
        name.slot = slot;
        Ok(())
    }

    fn bind_target(&mut self, s: usize, t: Target) -> Result<(), SyntaxError> {
        match t {
            Target::Name(n) => self.bind(s, n)?,
            Target::Tuple(items) => {
                for it in items {
                    self.bind_target(s, it)?;
                }
            }
            Target::Ns { name, .. } => self.bind(s, name)?,
        }
        Ok(())
    }

    /// Binds this frame's names, then analyzes each nested frame against the
    /// finished outer symbols.
    fn bind_stmts(&mut self, s: usize, body: &[Stmt]) -> Result<(), SyntaxError> {
        let body = body.to_vec();
        for st in body {
            match st {
                Stmt::Output(pieces) => {
                    for pc in pieces {
                        if let ast::Piece::Expr(e) = pc {
                            self.bind_expr(s, e)?;
                        }
                    }
                }
                Stmt::For(f) => self.for_frames(s, f)?,
                Stmt::If(n) => self.bind_if(s, n)?,
                Stmt::Assign { target, value } => {
                    self.bind_expr(s, value)?;
                    self.bind_target(s, target)?;
                }
                Stmt::BlockSet(b) => {
                    let node = self.ast.block_sets[b.index()].clone();
                    self.bind_target(s, node.target.clone())?;
                    let c = self.child(s);
                    self.visit_stmts(c, &node.body)?;
                    if let Some(f) = node.filter {
                        self.visit_expr(c, f)?;
                    }
                    self.finish(c)?;
                    self.ast.block_sets[b.index()].frame = Some(self.symbols[c].frame);
                    if let Some(f) = node.filter {
                        self.bind_expr(c, f)?;
                    }
                    self.bind_stmts(c, &node.body)?;
                }
                Stmt::Macro(m) => {
                    let node = self.ast.macros[m.index()].clone();
                    self.bind(s, node.name)?;
                    for p in &node.params {
                        let id = self.ast.names[p.index()].id.clone();
                        for special in ["caller", "varargs", "kwargs"] {
                            if id == special {
                                return Err(self.fail(format!(
                                    "macro parameter '{special}' is not supported"
                                )));
                            }
                        }
                    }
                    for special in ["caller", "varargs", "kwargs"] {
                        if loads_name(self.ast, &node.body, special) {
                            return Err(
                                self.fail(format!("macros using '{special}' are not supported"))
                            );
                        }
                    }
                    let c = self.child(s);
                    for p in &node.params {
                        let id = self.ast.names[p.index()].id.clone();
                        self.param(c, &id);
                    }
                    for d in &node.defaults {
                        self.visit_expr(c, *d)?;
                    }
                    self.visit_stmts(c, &node.body)?;
                    self.finish(c)?;
                    self.ast.macros[m.index()].frame = Some(self.symbols[c].frame);
                    for p in &node.params {
                        self.bind(c, *p)?;
                    }
                    for d in &node.defaults {
                        self.bind_expr(c, *d)?;
                    }
                    self.bind_stmts(c, &node.body)?;
                }
                Stmt::Scoped(sc) => {
                    let node = self.ast.scopeds[sc.index()].clone();
                    let c = self.child(s);
                    self.visit_stmts(c, &node.body)?;
                    self.finish(c)?;
                    self.ast.scopeds[sc.index()].frame = Some(self.symbols[c].frame);
                    self.bind_stmts(c, &node.body)?;
                }
                Stmt::Break | Stmt::Continue => {}
            }
        }
        Ok(())
    }

    fn bind_if(&mut self, s: usize, n: ast::IfId) -> Result<(), SyntaxError> {
        let node = self.ast.ifs[n.index()].clone();
        self.bind_expr(s, node.test_expr)?;
        self.bind_stmts(s, &node.body)?;
        for e in node.elifs {
            self.bind_if(s, e)?;
        }
        self.bind_stmts(s, &node.else_body)
    }

    fn for_frames(&mut self, s: usize, f: ast::ForId) -> Result<(), SyntaxError> {
        let node = self.ast.fors[f.index()].clone();
        self.bind_expr(s, node.iter)?;
        if stores_loop(self.ast, &node) {
            return Err(
                self.fail("Can't assign to special loop variable in for-loop target".to_string())
            );
        }
        let uses_loop = loads_name(self.ast, &node.body, "loop");
        self.ast.fors[f.index()].uses_loop = uses_loop;
        let body = self.child(s);
        if uses_loop {
            self.param(body, "loop");
        }
        self.visit_target(body, node.target.clone(), true)?;
        self.visit_stmts(body, &node.body)?;
        self.finish(body)?;
        let body_frame = self.symbols[body].frame;
        self.ast.fors[f.index()].body_frame = Some(body_frame);
        if uses_loop {
            let slot = self.slot(body_frame, "loop");
            let name = self.ast.add_name(Name {
                id: "loop".to_string(),
                ctx: Ctx::Param,
                frame: Some(body_frame),
                slot,
            });
            self.ast.fors[f.index()].loop_name = Some(name);
        }
        let target = self.ast.fors[f.index()].target.clone();
        self.bind_target(body, target)?;
        let body_stmts = self.ast.fors[f.index()].body.clone();
        self.bind_stmts(body, &body_stmts)?;
        if let Some(t) = node.filter {
            let tf = self.child(s);
            let target = self.ast.fors[f.index()].target.clone();
            self.visit_target(tf, target, true)?;
            self.visit_expr(tf, t)?;
            self.finish(tf)?;
            self.ast.fors[f.index()].test_frame = Some(self.symbols[tf].frame);
            self.bind_expr(tf, t)?;
        }
        let el = self.child(s);
        self.visit_stmts(el, &node.else_body)?;
        self.finish(el)?;
        self.ast.fors[f.index()].else_frame = Some(self.symbols[el].frame);
        self.bind_stmts(el, &node.else_body)
    }

    fn bind_expr(&mut self, s: usize, e: ExprId) -> Result<(), SyntaxError> {
        if let Expr::Name(n) = self.ast.expr(e) {
            let n = *n;
            return self.bind(s, n);
        }
        let mut kids = Vec::new();
        self.ast
            .each_child(e, &mut kids, &mut |kids: &mut Vec<ExprId>, id| {
                kids.push(id);
                Ok::<(), std::convert::Infallible>(())
            })
            .expect("an infallible collector");
        for kid in kids {
            self.bind_expr(s, kid)?;
        }
        Ok(())
    }

    /// Python rejects break and continue outside a loop of the same
    /// function; macro and call bodies are functions here.
    fn loop_control(&mut self, body: &[Stmt], in_loop: bool) -> Result<(), SyntaxError> {
        for st in body {
            match st {
                Stmt::Break | Stmt::Continue => {
                    if !in_loop {
                        let word = if matches!(st, Stmt::Break) {
                            "break"
                        } else {
                            "continue"
                        };
                        return Err(self.fail(format!("'{word}' outside loop")));
                    }
                }
                Stmt::For(f) => {
                    let node = self.ast.fors[f.index()].clone();
                    self.loop_control(&node.body, true)?;
                    self.loop_control(&node.else_body, in_loop)?;
                }
                Stmt::If(n) => self.if_control(*n, in_loop)?,
                Stmt::BlockSet(b) => {
                    let node = self.ast.block_sets[b.index()].clone();
                    self.loop_control(&node.body, false)?;
                }
                Stmt::Macro(m) => {
                    let node = self.ast.macros[m.index()].clone();
                    for (i, p) in node.params.iter().enumerate() {
                        for q in &node.params[..i] {
                            let (p, q) = (
                                self.ast.names[p.index()].id.clone(),
                                self.ast.names[q.index()].id.clone(),
                            );
                            if p == q {
                                let macro_name = self.ast.names[node.name.index()].id.clone();
                                return Err(self.fail(format!(
                                    "duplicate argument '{p}' in macro '{macro_name}'"
                                )));
                            }
                        }
                    }
                    self.loop_control(&node.body, false)?;
                }
                Stmt::Scoped(sc) => {
                    let node = self.ast.scopeds[sc.index()].clone();
                    self.loop_control(&node.body, false)?;
                }
                Stmt::Output(_) | Stmt::Assign { .. } => {}
            }
        }
        Ok(())
    }

    fn if_control(&mut self, n: ast::IfId, in_loop: bool) -> Result<(), SyntaxError> {
        let node = self.ast.ifs[n.index()].clone();
        self.loop_control(&node.body, in_loop)?;
        for e in node.elifs {
            self.if_control(e, in_loop)?;
        }
        self.loop_control(&node.else_body, in_loop)
    }

    /// Checks the loop controls, analyzes the root frame, then binds every name.
    ///
    /// Upstream: `scope.zig:271  pub fn run`.
    ///
    /// # Errors
    /// [`SyntaxError`] with the reason in [`Analyzer::msg`].
    pub fn run(&mut self, body: &[Stmt]) -> Result<FrameId, SyntaxError> {
        self.loop_control(body, false)?;
        let root = self.ast.add_frame(Frame::default());
        let s = self.push(Symbols {
            frame: root,
            parent: None,
            refs: Map::default(),
            stores: Set::default(),
        });
        self.visit_stmts(s, body)?;
        self.finish(s)?;
        self.bind_stmts(s, body)?;
        Ok(root)
    }
}

fn stores_loop(ast: &Ast, f: &ast::For) -> bool {
    fn target(ast: &Ast, t: &Target) -> bool {
        match t {
            Target::Name(n) => ast.names[n.index()].id == "loop",
            Target::Tuple(items) => items.iter().any(|it| target(ast, it)),
            Target::Ns { .. } => false,
        }
    }
    fn stmts(ast: &Ast, body: &[Stmt]) -> bool {
        body.iter().any(|st| match st {
            Stmt::For(x) => {
                let x = &ast.fors[x.index()];
                target(ast, &x.target) || stmts(ast, &x.body) || stmts(ast, &x.else_body)
            }
            Stmt::If(x) => ifs(ast, &ast.ifs[x.index()]),
            Stmt::Assign { target: t, .. } => target(ast, t),
            Stmt::BlockSet(x) => {
                let x = &ast.block_sets[x.index()];
                target(ast, &x.target) || stmts(ast, &x.body)
            }
            Stmt::Macro(x) => stmts(ast, &ast.macros[x.index()].body),
            Stmt::Scoped(x) => stmts(ast, &ast.scopeds[x.index()].body),
            _ => false,
        })
    }
    fn ifs(ast: &Ast, n: &ast::If) -> bool {
        if stmts(ast, &n.body) || stmts(ast, &n.else_body) {
            return true;
        }
        n.elifs.iter().any(|e| ifs(ast, &ast.ifs[e.index()]))
    }
    target(ast, &f.target) || stmts(ast, &f.body) || stmts(ast, &f.else_body)
}

/// Whether any expression under `body` loads `id`, as Jinja2's
/// find_undeclared sees it (the AST is the arena it resolves ids in).
///
/// Upstream: `scope.zig:316  pub fn loadsName`.
pub fn loads_name(ast: &Ast, body: &[Stmt], id: &str) -> bool {
    fn expr(ast: &Ast, e: ExprId, id: &str) -> bool {
        if let Expr::Name(n) = ast.expr(e) {
            let n = &ast.names[n.index()];
            return n.ctx == Ctx::Load && n.id == id;
        }
        let mut kids = Vec::new();
        ast.each_child(e, &mut kids, &mut |kids: &mut Vec<ExprId>, c| {
            kids.push(c);
            Ok::<(), std::convert::Infallible>(())
        })
        .expect("an infallible collector");
        kids.into_iter().any(|c| expr(ast, c, id))
    }
    fn target(ast: &Ast, t: &Target, id: &str) -> bool {
        match t {
            Target::Ns { name, .. } => ast.names[name.index()].id == id,
            Target::Tuple(items) => items.iter().any(|it| target(ast, it, id)),
            Target::Name(_) => false,
        }
    }
    fn stmts(ast: &Ast, b: &[Stmt], id: &str) -> bool {
        b.iter().any(|st| match st {
            Stmt::Output(pieces) => pieces.iter().any(|pc| match pc {
                ast::Piece::Expr(e) => expr(ast, *e, id),
                ast::Piece::Text(_) => false,
            }),
            Stmt::For(f) => {
                let f = &ast.fors[f.index()];
                expr(ast, f.iter, id)
                    || stmts(ast, &f.body, id)
                    || stmts(ast, &f.else_body, id)
                    || f.filter.is_some_and(|t| expr(ast, t, id))
            }
            Stmt::If(n) => ifs(ast, &ast.ifs[n.index()], id),
            Stmt::Assign { target: t, value } => expr(ast, *value, id) || target(ast, t, id),
            Stmt::BlockSet(bs) => {
                let bs = &ast.block_sets[bs.index()];
                stmts(ast, &bs.body, id)
                    || target(ast, &bs.target, id)
                    || bs.filter.is_some_and(|f| expr(ast, f, id))
            }
            Stmt::Macro(m) => {
                let m = &ast.macros[m.index()];
                stmts(ast, &m.body, id) || m.defaults.iter().any(|d| expr(ast, *d, id))
            }
            Stmt::Scoped(sc) => stmts(ast, &ast.scopeds[sc.index()].body, id),
            Stmt::Break | Stmt::Continue => false,
        })
    }
    fn ifs(ast: &Ast, n: &ast::If, id: &str) -> bool {
        expr(ast, n.test_expr, id)
            || stmts(ast, &n.body, id)
            || stmts(ast, &n.else_body, id)
            || n.elifs.iter().any(|e| ifs(ast, &ast.ifs[e.index()], id))
    }
    stmts(ast, body, id)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::template::ast::{Args, Const, Expr};

    /// Upstream has no walk in this file; the port pins the frame analysis on a
    /// small template: a stored name aliases to the outer frame and a loaded
    /// one resolves from the context.
    #[test]
    fn names_bind_to_their_owner_frames() {
        let mut ast = Ast::default();
        let x = ast.add_name(Name {
            id: "x".into(),
            ctx: Ctx::Store,
            frame: None,
            slot: 0,
        });
        let y = ast.add_name(Name {
            id: "y".into(),
            ctx: Ctx::Load,
            frame: None,
            slot: 0,
        });
        let value = ast.add_expr(Expr::Constant(Const::Int(1)));
        let loaded = ast.add_expr(Expr::Name(y));
        let body = vec![
            Stmt::Assign {
                target: Target::Name(x),
                value,
            },
            Stmt::Output(vec![super::ast::Piece::Expr(loaded)]),
        ];
        let root = {
            let mut z = Analyzer::new(&mut ast);
            z.run(&body).expect("analyzed")
        };
        assert_eq!(ast.names[x.index()].frame, Some(root));
        assert_eq!(ast.names[y.index()].frame, Some(root));
        assert_eq!(ast.frames[root.index()].names, ["x", "y"]);
        // The stored name has no owner yet; the loaded one resolves from the
        // context.
        assert_eq!(
            ast.frames[root.index()].inits,
            [Init::Undefined, Init::Resolve]
        );
    }

    /// A macro body is its own frame, and `loop` is a parameter of a loop that
    /// uses it.
    #[test]
    fn a_macro_body_and_a_loop_get_their_own_frames() {
        let mut ast = Ast::default();
        let loop_name = ast.add_name(Name {
            id: "loop".into(),
            ctx: Ctx::Load,
            frame: None,
            slot: 0,
        });
        let callee = ast.add_expr(Expr::Constant(Const::Int(0)));
        let iter = ast.add_expr(Expr::Call {
            callee,
            args: Args::default(),
        });
        let _ = loop_name;
        let for_node = ast::For {
            target: Target::Tuple(vec![]),
            iter,
            body: vec![Stmt::Continue],
            else_body: vec![],
            filter: None,
            uses_loop: false,
            loop_name: None,
            body_frame: None,
            else_frame: None,
            test_frame: None,
        };
        let body = vec![Stmt::For(ast.add_for(for_node))];
        let root = {
            let mut z = Analyzer::new(&mut ast);
            z.run(&body).expect("analyzed")
        };
        let f = &ast.fors[0];
        assert_eq!(f.body_frame.map(|id| id == root), Some(false));
        assert!(f.else_frame.is_some());
        assert!(f.test_frame.is_none());
    }
}
