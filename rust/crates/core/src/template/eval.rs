//! Runs a parsed template the way Jinja2's compiled Python does: frames,
//! statements, expressions, macro calls.
//!
//! Port of `zig/src/core/template/eval.zig` (568 lines). The port's arena
//! indices replace Zig's pointers (ADR-045): activations live in a `Vec` and
//! parent by index, and the output buffer is threaded explicitly so a capture
//! can be a local `Buffer`. The render-arena accumulator trick in `joinText`
//! has no Rust counterpart (ADR-047), so a join allocates the joined text.

use super::access;
use super::ast::{
    self, Args, Ast, BinOp, CmpOp, Const, Expr, ExprId, ForId, Frame, FrameId, IfId, Init, Name,
    Stmt, Target, Template,
};
use super::filters;
use super::marks::Marks;
use super::methods::{self, Kw};
use super::provenance::{Buffer, Str};
use super::sequence::List;
use super::value::{self as v, Dict, Error, Func, Loop, Macro, Map, Rt, Seq, Value};
use std::borrow::Cow;
use std::cell::{Cell, RefCell};
use std::cmp::Ordering;
use std::rc::Rc;

/// One entry into a frame; macros keep their defining activation as a
/// closure.
///
/// Upstream: `eval.zig:13  pub const Activation`.
#[derive(Clone, Debug)]
pub struct Activation<'a> {
    pub frame: FrameId,
    pub parent: Option<usize>,
    pub slots: Vec<Value<'a>>,
}

/// Macro nesting limit; Python's own frame budget runs out earlier, so this
/// only guards the stack.
///
/// Upstream: `eval.zig:20  const maxDepth`.
const MAX_DEPTH: usize = 400;

/// A render's steps, stack and scratch bytes; only a template written to
/// exhaust the server reaches one of them.
///
/// Upstream: `eval.zig:22  pub const Limits`.
#[derive(Clone, Copy, Debug)]
pub struct Limits {
    pub steps: u64,
    pub stack: usize,
    pub bytes: usize,
}

impl Default for Limits {
    fn default() -> Limits {
        Limits {
            steps: 50_000_000,
            stack: 4 << 20,
            bytes: 1 << 30,
        }
    }
}

/// The render's shared state.
///
/// Upstream: `eval.zig:24  pub const Ctx`.
pub struct Ctx<'c, 'a> {
    pub rt: Rt,
    pub vars: &'c Map<'a>,
    pub ast: &'c Ast,
    pub depth: usize,
    pub limits: Limits,
    pub steps: u64,
    /// The stack where the render began; frames differ too much in size for a
    /// count of levels to bound it.
    pub base: usize,
    /// Where each request message's own output began (template.zig
    /// `renderMarked`); None: not recorded.
    pub marks: Option<Marks>,
    /// Every activation ever entered, by arena index; a macro's closure stays
    /// valid after its defining block ends.
    pub acts: Vec<Activation<'a>>,
}

impl<'c, 'a> Ctx<'c, 'a> {
    /// A render context over the template's variables and arena.
    pub fn new(rt: Rt, vars: &'c Map<'a>, ast: &'c Ast) -> Ctx<'c, 'a> {
        Ctx {
            rt,
            vars,
            ast,
            depth: 0,
            limits: Limits::default(),
            steps: 0,
            base: 0,
            marks: None,
            acts: Vec::new(),
        }
    }

    /// One more statement list or loop-filter test: a step of the render,
    /// taken only while the stack has room.
    ///
    /// Upstream: `eval.zig:37  fn enter`.
    fn enter(&mut self) -> Result<(), Error> {
        self.steps += 1;
        if self.steps > self.limits.steps {
            return Err(self.rt.fail(format!(
                "the chat template ran more than {} steps",
                self.limits.steps
            )));
        }
        let here = stack_address();
        if self.base == 0 {
            self.base = here;
        }
        if self.base.saturating_sub(here) > self.limits.stack {
            return Err(self.rt.fail(format!(
                "the chat template recursed more than {} KiB of stack deep",
                self.limits.stack >> 10
            )));
        }
        Ok(())
    }

    /// A name's value: the render's variables, then the template globals.
    ///
    /// Upstream: `eval.zig:44  fn resolve`.
    fn resolve(&mut self, name: &str) -> Result<Value<'a>, Error> {
        if let Some(x) = self.vars.get(name) {
            return Ok(x.clone());
        }
        if let Some(f) = func_named(name) {
            return Ok(Value::Func(f));
        }
        self.rt.undef(format!("'{name}' is undefined"))
    }

    /// The slot of the nearest activation of `frame`; scope.zig binds names
    /// only to frames on the lexical chain.
    ///
    /// Upstream: `eval.zig:93  fn slotOf`.
    fn slot_of(&self, act: usize, frame: FrameId, _slot: u32) -> Option<usize> {
        let mut cur = Some(act);
        while let Some(x) = cur {
            if self.acts[x].frame == frame {
                return Some(x);
            }
            cur = self.acts[x].parent;
        }
        None
    }

    /// The activation index for a name's frame, or the internal error.
    fn slot(&mut self, act: usize, frame: Option<FrameId>) -> Result<usize, Error> {
        let frame = frame.expect("scope filled the name's frame");
        match self.slot_of(act, frame, 0) {
            Some(i) => Ok(i),
            None => Err(self
                .rt
                .fail("internal error: a name's frame is not active".to_string())),
        }
    }

    /// Enters a frame: parameters stay missing for the caller, other names
    /// load as scope.zig decided.
    ///
    /// Upstream: `eval.zig:100  fn enter`.
    fn enter_frame(&mut self, parent: Option<usize>, frame: FrameId) -> Result<usize, Error> {
        let ast = self.ast;
        let f: &Frame = &ast.frames[frame.index()];
        let mut slots = Vec::with_capacity(f.names.len());
        for (init, name) in f.inits.iter().zip(&f.names) {
            let value = match init {
                Init::Param | Init::Undefined => Value::Missing,
                Init::Resolve => self.resolve(name)?,
                Init::Alias { frame, slot } => {
                    let source = self.slot(parent.expect("an alias has a parent"), Some(*frame))?;
                    self.acts[source].slots[*slot as usize].clone()
                }
            };
            slots.push(value);
        }
        self.acts.push(Activation {
            frame,
            parent,
            slots,
        });
        Ok(self.acts.len() - 1)
    }

    /// Upstream: `eval.zig:111  fn load`.
    fn load(&mut self, act: usize, n: &Name) -> Result<Value<'a>, Error> {
        let idx = self.slot(act, n.frame)?;
        let x = self.acts[idx].slots[n.slot as usize].clone();
        if matches!(x, Value::Missing) {
            self.rt.undef(format!("'{}' is undefined", n.id))
        } else {
            Ok(x)
        }
    }

    /// Upstream: `eval.zig:116  fn assign`.
    fn assign(&mut self, act: usize, t: &Target, x: Value<'a>) -> Result<(), Error> {
        match t {
            Target::Name(id) => {
                let n = &self.ast.names[id.index()];
                let idx = self.slot(act, n.frame)?;
                self.acts[idx].slots[n.slot as usize] = x;
            }
            Target::Tuple(items) => {
                let parts = access::unpack(&mut self.rt, &x, items.len())?;
                for (it, part) in items.iter().zip(parts) {
                    self.assign(act, it, part)?;
                }
            }
            Target::Ns { name, attr } => {
                let n = &self.ast.names[name.index()];
                let idx = self.slot(act, n.frame)?;
                let target = self.acts[idx].slots[n.slot as usize].clone();
                let Value::Ns(ns) = target else {
                    return Err(self
                        .rt
                        .fail("cannot assign attribute on non-namespace object".to_string()));
                };
                ns.map.borrow_mut().insert(attr.clone(), x);
            }
        }
        Ok(())
    }

    /// Loop filters run in their own frame, whose slots are found by name.
    ///
    /// Upstream: `eval.zig:129  fn assignByName`.
    fn assign_by_name(&mut self, act: usize, t: &Target, x: Value<'a>) -> Result<(), Error> {
        match t {
            Target::Name(id) => {
                let ast = self.ast;
                let id = &ast.names[id.index()].id;
                let names = &ast.frames[self.acts[act].frame.index()].names;
                for (i, name) in names.iter().enumerate() {
                    if name == id {
                        self.acts[act].slots[i] = x.clone();
                    }
                }
            }
            Target::Tuple(items) => {
                let parts = access::unpack(&mut self.rt, &x, items.len())?;
                for (it, part) in items.iter().zip(parts) {
                    self.assign_by_name(act, it, part)?;
                }
            }
            Target::Ns { .. } => {
                return Err(self
                    .rt
                    .fail("a loop target cannot be a namespace attribute".to_string()));
            }
        }
        Ok(())
    }

    /// Upstream: `eval.zig:139  fn exec`.
    fn exec(&mut self, act: usize, out: &mut Buffer, body: &[Stmt]) -> Result<Flow, Error> {
        self.enter()?;
        for st in body {
            match st {
                Stmt::Output(pieces) => {
                    for pc in pieces {
                        match pc {
                            ast::Piece::Text(t) => out.literal(t.as_bytes()),
                            ast::Piece::Expr(e) => {
                                let value = self.eval(act, out, *e)?;
                                let text = v::as_str(&mut self.rt, &value)?;
                                self.emit(out, &text)?;
                            }
                        }
                    }
                }
                Stmt::For(f) => self.exec_for(act, out, *f)?,
                Stmt::If(id) => {
                    let flow = self.exec_if(act, out, *id)?;
                    if flow != Flow::Normal {
                        return Ok(flow);
                    }
                }
                Stmt::Assign { target, value } => {
                    let x = self.eval(act, out, *value)?;
                    if let Some(m) = &mut self.marks {
                        m.bind(out, &x);
                    }
                    self.assign(act, target, x)?;
                }
                Stmt::BlockSet(id) => {
                    let ast = self.ast;
                    let b = &ast.block_sets[id.index()];
                    let inner = self.enter_frame(Some(act), b.frame.expect("a block set frame"))?;
                    let mut text = Value::Str(self.capture(inner, &b.body)?);
                    if let Some(f) = b.filter {
                        text = self.apply_filters(inner, out, f, text)?;
                    }
                    self.assign(act, &b.target, text)?;
                }
                Stmt::Macro(id) => {
                    let ast = self.ast;
                    let m = &ast.macros[id.index()];
                    let value = Value::Macro(Rc::new(Macro {
                        node: *id,
                        closure: act,
                        name: ast.names[m.name.index()].id.clone(),
                    }));
                    let idx = self.slot(act, ast.names[m.name.index()].frame)?;
                    let slot = ast.names[m.name.index()].slot as usize;
                    self.acts[idx].slots[slot] = value;
                }
                Stmt::Scoped(id) => {
                    let ast = self.ast;
                    let sc = &ast.scopeds[id.index()];
                    let frame = self.enter_frame(Some(act), sc.frame.expect("a scoped frame"))?;
                    let text = self.capture(frame, &sc.body)?;
                    self.emit(out, &text)?;
                }
                Stmt::Break => return Ok(Flow::Break),
                Stmt::Continue => return Ok(Flow::Continue),
            }
        }
        Ok(Flow::Normal)
    }

    /// Upstream: `eval.zig:174  fn emit`.
    fn emit(&mut self, out: &mut Buffer, s: &Str<'a>) -> Result<(), Error> {
        let base = out.text.len();
        out.append(s);
        if let Some(m) = &mut self.marks {
            m.carry(out, s, base);
        }
        Ok(())
    }

    /// Upstream: `eval.zig:180  fn capture`.
    fn capture(&mut self, act: usize, body: &[Stmt]) -> Result<Str<'a>, Error> {
        let mut buf = Buffer::default();
        let _ = self.exec(act, &mut buf, body)?;
        if let Some(m) = &mut self.marks {
            m.close(&buf, &buf.str());
        }
        Ok(Str {
            s: Cow::Owned(buf.text),
            safe: false,
            spans: buf.spans,
        })
    }

    /// Upstream: `eval.zig:190  fn execIf`.
    fn exec_if(&mut self, act: usize, out: &mut Buffer, id: IfId) -> Result<Flow, Error> {
        let ast = self.ast;
        let n = &ast.ifs[id.index()];
        let test = self.eval(act, out, n.test_expr)?;
        if v::truthy(&test) {
            return self.exec(act, out, &n.body);
        }
        for e in &n.elifs {
            let n = &ast.ifs[e.index()];
            let test = self.eval(act, out, n.test_expr)?;
            if v::truthy(&test) {
                return self.exec(act, out, &n.body);
            }
        }
        self.exec(act, out, &n.else_body)
    }

    /// Upstream: `eval.zig:196  fn execFor`.
    fn exec_for(&mut self, act: usize, out: &mut Buffer, id: ForId) -> Result<(), Error> {
        let ast = self.ast;
        let f = &ast.fors[id.index()];
        let iterable = self.eval(act, out, f.iter)?;
        let mut items = access::iterate(&mut self.rt, &iterable)?;
        if let Some(t) = f.filter {
            let test_frame = self.enter_frame(Some(act), f.test_frame.expect("a filter frame"))?;
            let mut kept = Vec::new();
            for item in &items {
                self.enter()?;
                self.assign_by_name(test_frame, &f.target, item.clone())?;
                let test = self.eval(test_frame, out, t)?;
                if v::truthy(&test) {
                    kept.push(item.clone());
                }
            }
            items = kept;
        }
        let loop_value = Rc::new(Loop {
            items: items.clone(),
            index0: Cell::new(0),
            changed: RefCell::new(None),
        });
        let mut completed = false;
        for (i, item) in items.iter().enumerate() {
            loop_value.index0.set(i);
            let body = self.enter_frame(Some(act), f.body_frame.expect("a body frame"))?;
            if f.uses_loop {
                let name = f.loop_name.expect("a loop name");
                let slot = ast.names[name.index()].slot as usize;
                self.acts[body].slots[slot] = Value::Loop(Rc::clone(&loop_value));
            }
            self.assign(body, &f.target, item.clone())?;
            let at = out.text.len();
            let saved = self.marks.as_mut().map(|m| m.begin(out));
            let flow = self.exec(body, out, &f.body)?;
            if let (Some(m), Some(saved)) = (&mut self.marks, saved) {
                m.end(saved, out, at, item);
            }
            match flow {
                Flow::Break => break,
                Flow::Continue => continue,
                Flow::Normal => completed = true,
            }
        }
        if !completed && !f.else_body.is_empty() {
            let frame = self.enter_frame(Some(act), f.else_frame.expect("an else frame"))?;
            let _ = self.exec(frame, out, &f.else_body)?;
        }
        Ok(())
    }

    /// A call's positional and keyword arguments, with `**` expanded.
    ///
    /// Upstream: `eval.zig:230  fn args`.
    fn args(
        &mut self,
        act: usize,
        out: &mut Buffer,
        a: &Args,
    ) -> Result<(Vec<Value<'a>>, Vec<Kw<'a>>), Error> {
        let mut pos = Vec::with_capacity(a.pos.len());
        for e in &a.pos {
            pos.push(self.eval(act, out, *e)?);
        }
        let mut kw = Vec::with_capacity(a.kw.len());
        for k in &a.kw {
            kw.push(Kw {
                name: k.name.clone(),
                value: self.eval(act, out, k.value)?,
                name_spans: Vec::new(),
            });
        }
        if let Some(expr) = a.dyn_kw {
            let expanded = self.eval(act, out, expr)?;
            let Value::Dict(d) = &expanded else {
                return Err(self
                    .rt
                    .fail("argument after ** must be a mapping".to_string()));
            };
            let given = kw.len();
            for (name, value) in &d.map {
                for existing in &kw[..given] {
                    if existing.name == *name {
                        return Err(self
                            .rt
                            .fail(format!("got multiple values for keyword argument '{name}'")));
                    }
                }
                let spans = match v::key(d, name.as_bytes()) {
                    Value::Str(s) => s.spans,
                    _ => unreachable!("key always returns a string"),
                };
                kw.push(Kw {
                    name: name.clone(),
                    value: value.clone(),
                    name_spans: spans,
                });
            }
        }
        Ok((pos, kw))
    }

    /// Upstream: `eval.zig:249  fn applyFilters`.
    fn apply_filters(
        &mut self,
        act: usize,
        out: &mut Buffer,
        e: ExprId,
        hole: Value<'a>,
    ) -> Result<Value<'a>, Error> {
        let ast = self.ast;
        let Expr::Filter { value, name, args } = ast.expr(e) else {
            unreachable!("applyFilters over a filter")
        };
        let value = match value {
            Some(inner) => {
                if matches!(ast.expr(*inner), Expr::Filter { .. }) {
                    self.apply_filters(act, out, *inner, hole)?
                } else {
                    self.eval(act, out, *inner)?
                }
            }
            None => hole,
        };
        let (pos, kw) = self.args(act, out, args)?;
        filters::filter(self, name, value, &pos, &kw)
    }

    /// Upstream: `eval.zig:256  pub fn call`.
    pub fn call(
        &mut self,
        out: &mut Buffer,
        callee: &Value<'a>,
        pos: &[Value<'a>],
        kw: &[Kw<'a>],
    ) -> Result<Value<'a>, Error> {
        match callee {
            Value::Macro(m) => self.call_macro(out, m, pos, kw),
            Value::Method(m) => methods::call_method(&mut self.rt, m, pos, kw),
            Value::Func(f) => methods::call_func(&mut self.rt, *f, pos, kw),
            Value::Missing | Value::Undef(_) => Err(self.rt.fail(v::undef_msg(callee).to_string())),
            Value::Loop(_) => Err(self.rt.fail(
                "Tried to call non recursive loop.  Maybe you forgot the 'recursive' modifier."
                    .to_string(),
            )),
            other => Err(self
                .rt
                .fail(format!("'{}' object is not callable", v::type_name(other)))),
        }
    }

    /// Jinja2's Macro.__call__: positions first, keywords only for the rest,
    /// then defaults in the macro's frame.
    ///
    /// Upstream: `eval.zig:268  fn callMacro`.
    fn call_macro(
        &mut self,
        out: &mut Buffer,
        m: &Rc<Macro>,
        pos: &[Value<'a>],
        kw: &[Kw<'a>],
    ) -> Result<Value<'a>, Error> {
        if let Some(mk) = &mut self.marks {
            for x in pos {
                mk.bind(out, x);
            }
            for k in kw {
                mk.bind(out, &k.value);
            }
        }
        let ast = self.ast;
        let node = &ast.macros[m.node.index()];
        let params = &node.params;
        if pos.len() > params.len() {
            return Err(self.rt.fail(format!(
                "macro '{}' takes not more than {} argument(s)",
                m.name,
                params.len()
            )));
        }
        let act = self.enter_frame(Some(m.closure), node.frame.expect("a macro frame"))?;
        let mut used = vec![false; kw.len()];
        for (i, p) in params.iter().enumerate() {
            let name = &ast.names[p.index()];
            let slot = name.slot as usize;
            if i < pos.len() {
                self.acts[act].slots[slot] = pos[i].clone();
                continue;
            }
            for (j, k) in kw.iter().enumerate() {
                if !used[j] && k.name == name.id {
                    self.acts[act].slots[slot] = k.value.clone();
                    used[j] = true;
                }
            }
        }
        for (k, u) in kw.iter().zip(&used) {
            if !u {
                return Err(self.rt.fail(format!(
                    "macro '{}' takes no keyword argument '{}'",
                    m.name, k.name
                )));
            }
        }
        let first_default = params.len() - node.defaults.len();
        for (i, p) in params.iter().enumerate() {
            let name = &ast.names[p.index()];
            let slot = name.slot as usize;
            if matches!(self.acts[act].slots[slot], Value::Missing) {
                let value = if i >= first_default {
                    self.eval(act, out, node.defaults[i - first_default])?
                } else {
                    self.rt
                        .undef(format!("parameter '{}' was not provided", name.id))?
                };
                self.acts[act].slots[slot] = value;
            }
        }
        if self.depth >= MAX_DEPTH {
            return Err(self.rt.fail("maximum recursion depth exceeded".to_string()));
        }
        self.depth += 1;
        let body = self.capture(act, &node.body);
        self.depth -= 1;
        Ok(Value::Str(body?))
    }

    /// A unary operand as a number.
    ///
    /// Upstream: `eval.zig:301  fn number`.
    fn number(&mut self, x: &Value<'a>, op: &str) -> Result<Value<'a>, Error> {
        match x {
            Value::Int(_) | Value::Float(_) => Ok(x.clone()),
            Value::Boolean(b) => Ok(Value::Int(i64::from(*b))),
            Value::Missing | Value::Undef(_) => Err(self.rt.fail(v::undef_msg(x).to_string())),
            _ => Err(self.rt.fail(format!(
                "bad operand type for unary {op}: '{}'",
                v::type_name(x)
            ))),
        }
    }

    /// Upstream: `eval.zig:340  pub fn escape`.
    pub fn escape(&mut self, x: &Value<'a>) -> Result<Value<'a>, Error> {
        if let Value::Str(s) = x {
            if s.safe {
                return Ok(x.clone());
            }
        }
        let original = v::as_str(&mut self.rt, x)?;
        let text = html_escape(&original.s);
        let mut out = if text.as_slice() == original.s.as_ref() {
            original.clone()
        } else {
            Str::derived(Cow::Owned(text), !original.spans.is_empty())
        };
        out.safe = true;
        Ok(Value::Str(out))
    }

    /// Upstream: `eval.zig:367  fn arith`.
    fn arith(&mut self, op: BinOp, l: &Value<'a>, r: &Value<'a>) -> Result<Value<'a>, Error> {
        if op == BinOp::Div {
            if to_float(r) == 0.0 {
                return Err(self.rt.fail("division by zero".to_string()));
            }
            return Ok(Value::Float(to_float(l) / to_float(r)));
        }
        if !matches!(l, Value::Float(_)) && !matches!(r, Value::Float(_)) {
            let a = int_of(l);
            let b = int_of(r);
            if matches!(op, BinOp::Floordiv | BinOp::Mod) && b == 0 {
                return Err(self
                    .rt
                    .fail("integer division or modulo by zero".to_string()));
            }
            if op == BinOp::Pow && b < 0 {
                if a == 0 {
                    return Err(self.rt.fail("zero to a negative power".to_string()));
                }
                return Ok(Value::Float((a as f64).powf(b as f64)));
            }
            let res = match op {
                BinOp::Add => a.checked_add(b),
                BinOp::Sub => a.checked_sub(b),
                BinOp::Mul => a.checked_mul(b),
                BinOp::Floordiv => floor_div(a, b),
                BinOp::Mod => floor_mod(a, b),
                BinOp::Pow => int_pow(a, b),
                BinOp::Div => unreachable!(),
            };
            return match res {
                Some(x) => Ok(Value::Int(x)),
                None => Err(self.rt.fail("integer overflow".to_string())),
            };
        }
        let a = to_float(l);
        let b = to_float(r);
        if matches!(op, BinOp::Floordiv | BinOp::Mod) && b == 0.0 {
            return Err(self.rt.fail("float divmod()".to_string()));
        }
        if op == BinOp::Pow && a == 0.0 && b < 0.0 {
            return Err(self.rt.fail("zero to a negative power".to_string()));
        }
        Ok(Value::Float(match op {
            BinOp::Add => a + b,
            BinOp::Sub => a - b,
            BinOp::Mul => a * b,
            BinOp::Floordiv => float_divmod(a, b)[0],
            BinOp::Mod => float_divmod(a, b)[1],
            BinOp::Pow => a.powf(b),
            BinOp::Div => unreachable!(),
        }))
    }

    /// Upstream: `eval.zig:407  fn binop`.
    fn binop(&mut self, op: BinOp, l: &Value<'a>, r: &Value<'a>) -> Result<Value<'a>, Error> {
        if v::is_undef(l) || v::is_undef(r) {
            let x = if v::is_undef(l) { l } else { r };
            return Err(self.rt.fail(v::undef_msg(x).to_string()));
        }
        let sym = match op {
            BinOp::Add => "+",
            BinOp::Sub => "-",
            BinOp::Mul => "*",
            BinOp::Div => "/",
            BinOp::Floordiv => "//",
            BinOp::Mod => "%",
            BinOp::Pow => "**",
        };
        if is_num(l) && is_num(r) {
            return self.arith(op, l, r);
        }
        if op == BinOp::Add {
            if let (Value::Str(ls), Value::Str(rs)) = (l, r) {
                let safe = ls.safe || rs.safe;
                let ls = if safe && !ls.safe {
                    self.escaped_text(l)?
                } else {
                    ls.clone()
                };
                let rs = if safe && !rs.safe {
                    self.escaped_text(r)?
                } else {
                    rs.clone()
                };
                let mut out = self.join(&ls, &rs)?;
                out.safe = safe;
                return Ok(Value::Str(out));
            }
            if let (Value::List(ll), Value::List(rl)) = (l, r) {
                if ll.seq == rl.seq && matches!(ll.seq, Seq::List | Seq::Tuple) {
                    return Ok(Value::List(List::concat(ll, rl)));
                }
            }
        }
        if op == BinOp::Mul
            && (matches!(l, Value::Str(_) | Value::List(_))
                || matches!(r, Value::Str(_) | Value::List(_)))
            && (is_num(l) || is_num(r))
            && !matches!(l, Value::Float(_))
            && !matches!(r, Value::Float(_))
        {
            let seq = if is_num(l) { r } else { l };
            // An empty sequence stays empty at any count, and the loops below
            // would still count it out.
            let empty = match seq {
                Value::Str(s) => s.s.is_empty(),
                Value::List(l) => l.items.is_empty(),
                _ => unreachable!(),
            };
            let n = if empty {
                0
            } else {
                int_of(if is_num(l) { l } else { r }).max(0)
            };
            match seq {
                Value::Str(s) => {
                    let mut out = Buffer::default();
                    for _ in 0..n {
                        out.append(s);
                    }
                    return Ok(Value::Str(Str {
                        s: Cow::Owned(out.text),
                        safe: s.safe,
                        spans: out.spans,
                    }));
                }
                Value::List(l) => {
                    if matches!(l.seq, Seq::List | Seq::Tuple) {
                        let values = l.values();
                        let mut out = Vec::new();
                        for _ in 0..n {
                            out.extend_from_slice(&values);
                        }
                        return self.rt.list(out, l.seq);
                    }
                }
                _ => {}
            }
        }
        if op == BinOp::Add && matches!(l, Value::Str(_)) {
            return Err(self.rt.fail(format!(
                "can only concatenate str (not \"{}\") to str",
                v::type_name(r)
            )));
        }
        if op == BinOp::Mod && matches!(l, Value::Str(_)) {
            return Err(self
                .rt
                .fail("printf-style string formatting is not supported".to_string()));
        }
        Err(self.rt.fail(format!(
            "unsupported operand type(s) for {sym}: '{}' and '{}'",
            v::type_name(l),
            v::type_name(r)
        )))
    }

    /// The escaped form of a non-safe string.
    fn escaped_text(&mut self, x: &Value<'a>) -> Result<Str<'a>, Error> {
        match self.escape(x)? {
            Value::Str(s) => Ok(s),
            _ => unreachable!("escape returns a string"),
        }
    }

    /// Joins two strings, carrying marks.
    ///
    /// Upstream: `eval.zig:63  fn join`.
    fn join(&mut self, l: &Str<'a>, r: &Str<'a>) -> Result<Str<'a>, Error> {
        let s = join_text(l, r);
        if let Some(m) = &mut self.marks {
            m.joined(l, r, &s);
        }
        Ok(s)
    }

    /// Upstream: `eval.zig:479  pub fn eval`.
    pub fn eval(&mut self, act: usize, out: &mut Buffer, e: ExprId) -> Result<Value<'a>, Error> {
        let ast = self.ast;
        match ast.expr(e) {
            Expr::Constant(k) => Ok(match k {
                Const::None => Value::None,
                Const::Boolean(b) => Value::Boolean(*b),
                Const::Int(i) => Value::Int(*i),
                Const::Big(b) => Value::Big(b.as_bytes().to_vec().into()),
                Const::Float(f) => Value::Float(*f),
                Const::Str(s) => Value::Str(Str {
                    s: Cow::Owned(s.as_bytes().to_vec()),
                    safe: false,
                    spans: Vec::new(),
                }),
            }),
            Expr::Name(n) => self.load(act, &ast.names[n.index()]),
            Expr::Getattr { obj, attr } => {
                let obj = self.eval(act, out, *obj)?;
                access::getattr(&mut self.rt, &obj, attr)
            }
            Expr::Getitem { obj, arg } => {
                let obj = self.eval(act, out, *obj)?;
                if let Expr::Slice { start, stop, step } = ast.expr(*arg) {
                    let mut vals = [Value::None, Value::None, Value::None];
                    for (part, val) in [*start, *stop, *step].into_iter().zip(&mut vals) {
                        if let Some(pe) = part {
                            *val = self.eval(act, out, pe)?;
                        }
                    }
                    return access::slice(&mut self.rt, &obj, &vals[0], &vals[1], &vals[2]);
                }
                let key = self.eval(act, out, *arg)?;
                access::getitem(&mut self.rt, &obj, &key)
            }
            Expr::Slice { .. } => Err(self.rt.fail("slice outside a subscript".to_string())),
            Expr::Call { callee, args } => {
                let callee = self.eval(act, out, *callee)?;
                let (pos, kw) = self.args(act, out, args)?;
                self.call(out, &callee, &pos, &kw)
            }
            Expr::Filter { .. } => self.apply_filters(act, out, e, Value::None),
            Expr::Is { value, name, args } => {
                let value = self.eval(act, out, *value)?;
                let (pos, kw) = self.args(act, out, args)?;
                Ok(Value::Boolean(filters::test_value(
                    self, name, value, &pos, &kw,
                )?))
            }
            Expr::Cond { test_expr, yes, no } => {
                let test = self.eval(act, out, *test_expr)?;
                if v::truthy(&test) {
                    self.eval(act, out, *yes)
                } else if let Some(no) = no {
                    self.eval(act, out, *no)
                } else {
                    self.rt.undef(
                        "the inline if-expression evaluated to false and no else section was defined."
                            .to_string(),
                    )
                }
            }
            Expr::And(pair) => {
                let l = self.eval(act, out, pair[0])?;
                if !v::truthy(&l) {
                    Ok(l)
                } else {
                    self.eval(act, out, pair[1])
                }
            }
            Expr::Or(pair) => {
                let l = self.eval(act, out, pair[0])?;
                if v::truthy(&l) {
                    Ok(l)
                } else {
                    self.eval(act, out, pair[1])
                }
            }
            Expr::Not(x) => {
                let x = self.eval(act, out, *x)?;
                Ok(Value::Boolean(!v::truthy(&x)))
            }
            Expr::Neg(x) => {
                let n = self.eval(act, out, *x)?;
                let n = self.number(&n, "-")?;
                match n {
                    Value::Float(f) => Ok(Value::Float(-f)),
                    Value::Int(i) => {
                        if i == i64::MIN {
                            Err(self.rt.fail("integer overflow".to_string()))
                        } else {
                            Ok(Value::Int(-i))
                        }
                    }
                    _ => unreachable!("number returns int or float"),
                }
            }
            Expr::Pos(x) => {
                let x = self.eval(act, out, *x)?;
                self.number(&x, "+")
            }
            Expr::Compare { first, ops } => {
                let mut left = self.eval(act, out, *first)?;
                for o in ops {
                    let right = self.eval(act, out, o.expr)?;
                    if !compare(self, o.op, &left, &right)? {
                        return Ok(Value::Boolean(false));
                    }
                    left = right;
                }
                Ok(Value::Boolean(true))
            }
            Expr::Binop { op, l, r } => {
                let l = self.eval(act, out, *l)?;
                let r = self.eval(act, out, *r)?;
                self.binop(*op, &l, &r)
            }
            Expr::Concat(items) => {
                let first = self.eval(act, out, items[0])?;
                let mut out_str = v::as_str(&mut self.rt, &first)?;
                for x in &items[1..] {
                    let x = self.eval(act, out, *x)?;
                    let x = v::as_str(&mut self.rt, &x)?;
                    out_str = self.join(&out_str, &x)?;
                }
                Ok(Value::Str(out_str))
            }
            Expr::List(items) => {
                let mut vals = Vec::with_capacity(items.len());
                for x in items {
                    vals.push(self.eval(act, out, *x)?);
                }
                self.rt.list(vals, Seq::List)
            }
            Expr::Tuple(items) => {
                let mut vals = Vec::with_capacity(items.len());
                for x in items {
                    vals.push(self.eval(act, out, *x)?);
                }
                self.rt.list(vals, Seq::Tuple)
            }
            Expr::Dict(pairs) => {
                let mut d: Dict<'a> = Dict::default();
                for p in pairs {
                    let key = self.eval(act, out, p.key)?;
                    let Value::Str(k) = key else {
                        return Err(self.rt.fail(
                            "dict literals with non-string keys are not supported".to_string(),
                        ));
                    };
                    if !k.spans.is_empty() {
                        d.key_provenance.insert(k.s.to_vec(), k.clone());
                    } else {
                        d.key_provenance.remove(k.s.as_ref());
                    }
                    let name = match String::from_utf8(k.s.to_vec()) {
                        Ok(name) => name,
                        Err(_) => {
                            return Err(self.rt.fail("dict keys must be UTF-8".to_string()));
                        }
                    };
                    let value = self.eval(act, out, p.value)?;
                    d.map.insert(name, value);
                }
                Ok(Value::Dict(Rc::new(d)))
            }
        }
    }
}

/// Port of `Flow`.
///
/// Upstream: `eval.zig:90  const Flow`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Flow {
    Normal,
    Break,
    Continue,
}

/// The address of a local, standing in for Zig's `@frameAddress` (the stack
/// guard only compares addresses).
fn stack_address() -> usize {
    let probe = 0u8;
    &probe as *const u8 as usize
}

/// A template global by its Python name.
///
/// Upstream: `eval.zig:46  std.meta.stringToEnum(v.Func, name)`.
fn func_named(name: &str) -> Option<Func> {
    Some(match name {
        "range" => Func::Range,
        "namespace" => Func::Namespace,
        "raise_exception" => Func::RaiseException,
        "strftime_now" => Func::StrftimeNow,
        "dict" => Func::Dict,
        "cycler" => Func::Cycler,
        "joiner" => Func::Joiner,
        "lipsum" => Func::Lipsum,
        _ => return None,
    })
}

/// Upstream: `eval.zig:310  fn toFloat`.
fn to_float(x: &Value<'_>) -> f64 {
    match x {
        Value::Int(i) => *i as f64,
        Value::Float(f) => *f,
        Value::Boolean(b) => f64::from(u8::from(*b)),
        _ => unreachable!("toFloat over a number"),
    }
}

/// Upstream: `eval.zig:319  fn isNum`.
fn is_num(x: &Value<'_>) -> bool {
    matches!(x, Value::Int(_) | Value::Float(_) | Value::Boolean(_))
}

/// Upstream: `eval.zig:323  fn intOf`.
fn int_of(x: &Value<'_>) -> i64 {
    match x {
        Value::Boolean(b) => i64::from(*b),
        Value::Int(i) => *i,
        _ => unreachable!("intOf over an int"),
    }
}

/// Upstream: `eval.zig:327  fn htmlEscape`.
fn html_escape(s: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    for &ch in s {
        match ch {
            b'&' => out.extend_from_slice(b"&amp;"),
            b'<' => out.extend_from_slice(b"&lt;"),
            b'>' => out.extend_from_slice(b"&gt;"),
            b'"' => out.extend_from_slice(b"&#34;"),
            b'\'' => out.extend_from_slice(b"&#39;"),
            _ => out.push(ch),
        }
    }
    out
}

/// CPython's float floor division and modulo, signed like the divisor.
///
/// Upstream: `eval.zig:350  fn floatDivmod`.
fn float_divmod(a: f64, b: f64) -> [f64; 2] {
    let mut m = a % b;
    let mut div = (a - m) / b;
    if m != 0.0 {
        if (b < 0.0) != (m < 0.0) {
            m += b;
            div -= 1.0;
        }
    } else {
        m = 0.0f64.copysign(b);
    }
    let floor_div = if div != 0.0 {
        let mut f = div.floor();
        if div - f > 0.5 {
            f += 1.0;
        }
        f
    } else {
        0.0f64.copysign(a / b)
    };
    [floor_div, m]
}

/// Python's floor division, or None on the `i64::MIN / -1` overflow.
fn floor_div(a: i64, b: i64) -> Option<i64> {
    let q = a.checked_div(b)?;
    let r = a.checked_rem(b)?;
    Some(if r != 0 && (r < 0) != (b < 0) {
        q - 1
    } else {
        q
    })
}

/// Python's modulo: the result has the divisor's sign.
fn floor_mod(a: i64, b: i64) -> Option<i64> {
    let r = a.checked_rem(b)?;
    Some(if r != 0 && (r < 0) != (b < 0) {
        r + b
    } else {
        r
    })
}

/// `a ** b` for a non-negative `b`, or None on overflow.
fn int_pow(a: i64, b: i64) -> Option<i64> {
    let mut result: i64 = 1;
    let mut base = a;
    let mut exp = b as u64;
    while exp > 0 {
        if exp & 1 == 1 {
            result = result.checked_mul(base)?;
        }
        exp >>= 1;
        if exp > 0 {
            base = base.checked_mul(base)?;
        }
    }
    Some(result)
}

/// Joins without the render-arena accumulator (ADR-047: the port owns text).
///
/// Upstream: `eval.zig:69  fn joinText`.
fn join_text<'a>(l: &Str<'a>, r: &Str<'a>) -> Str<'a> {
    let mut out = Buffer::default();
    out.append(l);
    out.append(r);
    Str {
        s: Cow::Owned(out.text),
        safe: false,
        spans: out.spans,
    }
}

/// Python comparison, including `in` and ordering.
///
/// Upstream: `eval.zig:453  pub fn compare`.
pub fn compare<'a>(
    c: &mut Ctx<'_, 'a>,
    op: CmpOp,
    l: &Value<'a>,
    r: &Value<'a>,
) -> Result<bool, Error> {
    let sym = match op {
        CmpOp::Lt => "<",
        CmpOp::Lteq => "<=",
        CmpOp::Gt => ">",
        CmpOp::Gteq => ">=",
        _ => "",
    };
    match op {
        CmpOp::Eq => Ok(v::eql(l, r)),
        CmpOp::Ne => Ok(!v::eql(l, r)),
        CmpOp::In => access::contains(&mut c.rt, r, l),
        CmpOp::Notin => Ok(!access::contains(&mut c.rt, r, l)?),
        _ => {
            let Some(ord) = v::order(&mut c.rt, sym, l, r)? else {
                return Ok(false);
            };
            Ok(match op {
                CmpOp::Lt => ord == Ordering::Less,
                CmpOp::Lteq => ord != Ordering::Greater,
                CmpOp::Gt => ord == Ordering::Greater,
                CmpOp::Gteq => ord != Ordering::Less,
                _ => unreachable!(),
            })
        }
    }
}

/// Runs a parsed template into `out`.
///
/// Upstream: `eval.zig:566  pub fn root`.
pub fn root(c: &mut Ctx<'_, '_>, t: &Template, out: &mut Buffer) -> Result<(), Error> {
    let frame = c.enter_frame(None, t.frame.expect("the template has a frame"))?;
    let _ = c.exec(frame, out, &t.body)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::template::{ast, lexer, parser, scope};

    fn render_with(source: &str, vars: &Map<'static>, limits: Limits) -> Result<String, String> {
        let normalized = lexer::normalize(source.as_bytes());
        let toks = {
            let mut lx = lexer::Lexer::new(&normalized);
            lexer::tokenize(&mut lx).expect("tokens")
        };
        let mut arena = ast::Ast::default();
        let body = {
            let mut p = parser::Parser::new(&toks, &mut arena);
            p.parse().expect("a parse")
        };
        let frame = {
            let mut a = scope::Analyzer::new(&mut arena);
            a.run(&body).expect("scoped")
        };
        let t = ast::Template {
            body,
            frame: Some(frame),
        };
        let rt = Rt::default();
        let mut c = Ctx::new(rt, vars, &arena);
        c.limits = limits;
        let mut out = Buffer::default();
        match root(&mut c, &t, &mut out) {
            Ok(()) => Ok(String::from_utf8(out.text).expect("UTF-8")),
            Err(_) => Err(c.rt.msg.clone()),
        }
    }

    fn render(source: &str, vars: &Map<'static>) -> Result<String, String> {
        render_with(source, vars, Limits::default())
    }

    /// The upstream engine has no evaluator walk of its own; the feature
    /// probes in `tests.zig` are rendered by the whole engine, so these walks
    /// pin the expressions here.
    #[test]
    fn expressions_follow_python() {
        let vars = Map::new();
        assert_eq!(
            render("{{ 1 + 2 }}|{{ 7 // 2 }}|{{ -7 // 2 }}|{{ 7 % 3 }}|{{ -7 % 3 }}|{{ 7 / 2 }}|{{ 2 ** 10 }}|{{ 2 ** -1 }}|{{ 1.5 * 2 }}|{{ true + 1 }}", &vars).unwrap(),
            "3|3|-4|1|2|3.5|1024|0.5|3.0|2"
        );
        assert_eq!(
            render("{{ 1 == 1.0 }}|{{ 'a' < 'b' }}|{{ [1, 2] < [1, 3] }}|{{ 1 < 2 < 3 }}|{{ 3 > 2 > 2 }}|{{ 'a' in 'cat' }}|{{ 'x' not in ['x'] }}|{{ none == none }}|{{ undefined_name == undefined_other }}|{{ (1, 2) == [1, 2] }}", &vars).unwrap(),
            "True|True|True|True|False|True|False|True|True|False"
        );
        assert_eq!(
            render("{{ 'ab' * 2 }}|{{ [1] * 2 }}|{{ ('<b>' | safe) + '<i>' }}|{{ '<i>' + ('<b>' | safe) }}", &vars).unwrap(),
            "abab|[1, 1]|<b>&lt;i&gt;|&lt;i&gt;<b>"
        );
        assert_eq!(
            render("{{ undefined_name }}|{{ undefined_name is defined }}|{{ undefined_name | default('dflt') }}", &vars).unwrap(),
            "|False|dflt"
        );
        assert!(render("{{ 1 < 'a' }}", &vars).is_err());
        assert!(render("{{ 1 / 0 }}", &vars).is_err());
    }

    /// The probes' statement shapes: scoped sets, loop flow, macros with
    /// defaults and late binding, captures, and the loop context.
    #[test]
    fn statements_loop_and_macro() {
        let vars = Map::new();
        assert_eq!(
            render("{% set x = 1 %}{% for i in [1, 2] %}{{ x }}{% set x = x + i %}{{ x }}{% endfor %}{{ x }}", &vars).unwrap(),
            "12131"
        );
        assert_eq!(
            render("{% for i in [3, 1, 2] %}{% if i == 1 %}{% continue %}{% endif %}{{ i }}{% if i == 2 %}{% break %}{% endif %}{% else %}empty{% endfor %}", &vars).unwrap(),
            "32"
        );
        assert_eq!(
            render("{% for i in [] %}x{% else %}empty{% endfor %}", &vars).unwrap(),
            "empty"
        );
        assert_eq!(
            render("{% macro m(a, b=2, c='x') %}[{{ a }}|{{ b }}|{{ c }}|{{ d }}]{% endmacro %}{{ m(1) }}{{ m(1, 3) }}{{ m(1, c='z') }}{{ m() }}{% set d = 'late' %}{{ m(4) }}", &vars).unwrap(),
            "[1|2|x|][1|3|x|][1|2|z|][|2|x|][4|2|x|late]"
        );
        assert_eq!(
            render(
                "{% set captured %}  inner {{ 1 + 1 }}  {% endset %}[{{ captured }}]",
                &vars
            )
            .unwrap(),
            "[  inner 2  ]"
        );
        let mut messages = Map::new();
        messages.insert(
            "messages".into(),
            Value::List(Rc::new(List::new(
                vec![
                    Value::Dict(Rc::new(Dict::default())),
                    Value::Dict(Rc::new(Dict::default())),
                ],
                Seq::List,
            ))),
        );
        assert_eq!(
            render("{% for m in messages %}{{ loop.index }}/{{ loop.length }} {{ loop.revindex0 }} {{ loop.first }} {{ loop.last }}\n{% endfor %}", &messages).unwrap(),
            "1/2 1 True False\n2/2 0 False True\n"
        );
    }

    /// The filters and tests the probes exercise, and the namespace
    /// assignment the evaluator has to make visible through clones.
    #[test]
    fn filters_tests_and_namespace() {
        let vars = Map::new();
        assert_eq!(
            render("{{ [3, 1, 2] | sort }}|{{ ['b', 'A', 'a'] | sort }}|{{ 'abc' | reverse }}|{{ [1, 2] | reverse | list }}|{{ {'b': 1, 'a': 2} | dictsort }}", &vars).unwrap(),
            "[1, 2, 3]|['A', 'a', 'b']|cba|[2, 1]|[('a', 2), ('b', 1)]"
        );
        assert_eq!(
            render("{{ [1, 2, 3] | first }}|{{ [1, 2, 3] | last }}|{{ [] | first is defined }}|{{ 'ab' | join('-') }}", &vars).unwrap(),
            "1|3|False|a-b"
        );
        assert_eq!(
            render(
                "{{ [0, 1, 2] | select | list }}|{{ [0, 1, 2] | reject('odd') | list }}",
                &vars
            )
            .unwrap(),
            "[1, 2]|[0, 2]"
        );
        assert_eq!(
            render(
                "{{ {'b': 1, 'a': 'é'} | tojson(sort_keys=true, ensure_ascii=true) }}",
                &vars
            )
            .unwrap(),
            "{\"a\": \"\\u00e9\", \"b\": 1}"
        );
        assert_eq!(
            render("{{ '[1, 2]' | fromjson }}", &vars).unwrap(),
            "[1, 2]"
        );
        assert_eq!(
            render("{{ 3 is odd }}|{{ 4 is even }}|{{ 9 is divisibleby 3 }}|{{ 'a' is in 'abc' }}|{{ 1 is eq 1 }}|{{ 2 is gt 1 }}|{{ false is sameas false }}|{{ 'x' is string }}", &vars).unwrap(),
            "True|True|True|True|True|True|True|True"
        );
        assert_eq!(
            render("{% set ns = namespace(n=0) %}{% for i in range(5) if i is odd %}{% set ns.n = ns.n + i %}{% endfor %}{{ ns.n }}", &vars).unwrap(),
            "4"
        );
        assert_eq!(
            render("{% set ns = namespace(s='') %}{% for i in [1, 2] %}{% set ns.s = ns.s ~ i %}{% endfor %}{{ ns.s }}", &vars).unwrap(),
            "12"
        );
    }

    /// A template written to exhaust the server stops at the step limit.
    #[test]
    fn the_step_limit_stops_a_render() {
        let err = render_with(
            "{% for i in range(100) %}{{ i }}{% endfor %}",
            &Map::new(),
            Limits {
                steps: 5,
                ..Limits::default()
            },
        )
        .unwrap_err();
        assert!(err.contains("more than 5 steps"), "{err}");
    }
}
