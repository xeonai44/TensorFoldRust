//! Jinja2's grammar and operator precedence for the statements chat templates
//! use.
//!
//! Port of `zig/src/core/template/parser.zig` (593 lines) over the ADR-045
//! arena and the ported lexer.

use super::ast::{
    self, Args, Ast, BinOp, CmpOp, Const, Ctx, Expr, ExprId, ForId, IfId, Kwarg, MacroId, Name,
    NameId, Operand, Pair, Piece, Stmt, Target,
};
use super::lexer::{Op, Tag, Token};

/// How deep the parser recurses and how tall an expression stands: the scope
/// pass and the renderer recurse as deep.
///
/// Upstream: `parser.zig:10  pub const max_depth`.
pub const MAX_DEPTH: u32 = 256;

/// A parse failure; [`Parser::msg`] says where and why.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SyntaxError;

impl std::fmt::Display for SyntaxError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("template syntax error")
    }
}

impl std::error::Error for SyntaxError {}

/// The options of a tuple production.
#[derive(Clone, Copy)]
struct TupleOpts {
    condexpr: bool,
    end: &'static [&'static str],
    parens: bool,
}

impl Default for TupleOpts {
    fn default() -> TupleOpts {
        TupleOpts {
            condexpr: true,
            end: &[],
            parens: false,
        }
    }
}

/// The recursive-descent parser over a token stream and the AST arena.
///
/// Upstream: `parser.zig:12  pub const Parser`.
pub struct Parser<'t, 'a> {
    toks: &'t [Token<'t>],
    ast: &'a mut Ast,
    i: usize,
    /// The last failure's words.
    pub msg: String,
    depth: u32,
}

impl<'t, 'a> Parser<'t, 'a> {
    /// A parser at the stream's start, filling `ast`.
    pub fn new(toks: &'t [Token<'t>], ast: &'a mut Ast) -> Parser<'t, 'a> {
        Parser {
            toks,
            ast,
            i: 0,
            msg: String::new(),
            depth: 0,
        }
    }

    /// One more production open; the caller closes it by decrementing
    /// `depth` after the inner call.
    fn deeper(&mut self) -> Result<(), SyntaxError> {
        if self.depth >= MAX_DEPTH {
            return Err(self.fail(format!("nested more than {MAX_DEPTH} levels deep")));
        }
        self.depth += 1;
        Ok(())
    }

    fn fail(&mut self, message: String) -> SyntaxError {
        self.msg = format!("line {}: {message}", self.cur().line);
        SyntaxError
    }

    fn cur(&self) -> &Token<'t> {
        &self.toks[self.i]
    }

    fn look(&self) -> &Token<'t> {
        &self.toks[(self.i + 1).min(self.toks.len() - 1)]
    }

    fn advance(&mut self) -> Token<'t> {
        let t = self.toks[self.i].clone();
        if self.i + 1 < self.toks.len() {
            self.i += 1;
        }
        t
    }

    fn is_name(&self, name: &[u8]) -> bool {
        let t = self.cur();
        t.tag == Tag::Name && &*t.text == name
    }

    fn is_op(&self, op: Op) -> bool {
        let t = self.cur();
        t.tag == Tag::Op && t.op == op
    }

    fn skip_name(&mut self, name: &[u8]) -> bool {
        if !self.is_name(name) {
            return false;
        }
        self.advance();
        true
    }

    fn skip_op(&mut self, op: Op) -> bool {
        if !self.is_op(op) {
            return false;
        }
        self.advance();
        true
    }

    fn expect_op(&mut self, op: Op) -> Result<(), SyntaxError> {
        if !self.skip_op(op) {
            return Err(self.fail(format!("expected '{op:?}'")));
        }
        Ok(())
    }

    fn expect_name(&mut self) -> Result<String, SyntaxError> {
        if self.cur().tag != Tag::Name {
            return Err(self.fail("expected a name".to_string()));
        }
        let t = self.advance();
        Ok(String::from_utf8_lossy(&t.text).into_owned())
    }

    fn expect_tag(&mut self, tag: Tag) -> Result<(), SyntaxError> {
        if self.cur().tag != tag {
            let got = self.cur().tag;
            return Err(self.fail(format!("expected {tag:?}, got {got:?}")));
        }
        self.advance();
        Ok(())
    }

    fn expr(&mut self, e: Expr) -> ExprId {
        self.ast.add_expr(e)
    }

    fn new_name(&mut self, id: String, ctx: Ctx) -> NameId {
        self.ast.add_name(Name {
            id,
            ctx,
            frame: None,
            slot: 0,
        })
    }

    /// Parses the whole token stream.
    ///
    /// Upstream: `parser.zig:94  pub fn parse`.
    ///
    /// # Errors
    /// [`SyntaxError`] with the reason in [`Parser::msg`].
    pub fn parse(&mut self) -> Result<Vec<Stmt>, SyntaxError> {
        let body = self.subparse(&[])?;
        if self.cur().tag != Tag::Eof {
            let text = String::from_utf8_lossy(&self.cur().text).into_owned();
            return Err(self.fail(format!("unexpected '{text}'")));
        }
        Ok(body)
    }

    fn subparse(&mut self, end: &[&str]) -> Result<Vec<Stmt>, SyntaxError> {
        self.deeper()?;
        let r = self.subparse_inner(end);
        self.depth -= 1;
        r
    }

    fn subparse_inner(&mut self, end: &[&str]) -> Result<Vec<Stmt>, SyntaxError> {
        let mut body: Vec<Stmt> = Vec::new();
        let mut pieces: Vec<Piece> = Vec::new();
        loop {
            match self.cur().tag {
                Tag::Data => {
                    let text = self.advance().text;
                    pieces.push(Piece::Text(String::from_utf8_lossy(&text).into_owned()));
                }
                Tag::VarBegin => {
                    self.advance();
                    let e = self.tuple(TupleOpts::default())?;
                    pieces.push(Piece::Expr(e));
                    self.expect_tag(Tag::VarEnd)?;
                }
                Tag::BlockBegin => {
                    if !pieces.is_empty() {
                        body.push(Stmt::Output(std::mem::take(&mut pieces)));
                    }
                    self.advance();
                    for e in end {
                        if self.is_name(e.as_bytes()) {
                            return Ok(body);
                        }
                    }
                    body.push(self.statement()?);
                    self.expect_tag(Tag::BlockEnd)?;
                }
                Tag::Eof => {
                    if !pieces.is_empty() {
                        body.push(Stmt::Output(std::mem::take(&mut pieces)));
                    }
                    return Ok(body);
                }
                other => return Err(self.fail(format!("unexpected {other:?}"))),
            }
        }
    }

    /// Body up to one of `end`, leaving the end tag's name as the current
    /// token.
    fn statements(&mut self, end: &[&str]) -> Result<Vec<Stmt>, SyntaxError> {
        self.skip_op(Op::Colon);
        self.expect_tag(Tag::BlockEnd)?;
        let body = self.subparse(end)?;
        if self.cur().tag == Tag::Eof {
            let first = end.first().copied().unwrap_or("");
            return Err(self.fail(format!("unexpected end of template, expected '{first}'")));
        }
        Ok(body)
    }

    fn statement(&mut self) -> Result<Stmt, SyntaxError> {
        if self.cur().tag != Tag::Name {
            return Err(self.fail("tag name expected".to_string()));
        }
        let tag = String::from_utf8_lossy(&self.cur().text).into_owned();
        match tag.as_str() {
            "for" => Ok(Stmt::For(self.for_stmt()?)),
            "if" => Ok(Stmt::If(self.if_stmt()?)),
            "set" => self.set_stmt(),
            "macro" => Ok(Stmt::Macro(self.macro_stmt()?)),
            "print" => {
                self.advance();
                let mut pieces: Vec<Piece> = Vec::new();
                while self.cur().tag != Tag::BlockEnd {
                    if !pieces.is_empty() {
                        self.expect_op(Op::Comma)?;
                    }
                    let e = self.expression(true)?;
                    pieces.push(Piece::Expr(e));
                }
                Ok(Stmt::Output(pieces))
            }
            "break" | "continue" => {
                self.advance();
                if tag.as_bytes()[0] == b'b' {
                    Ok(Stmt::Break)
                } else {
                    Ok(Stmt::Continue)
                }
            }
            "generation" => {
                self.advance();
                let body = self.statements(&["endgeneration"])?;
                self.advance();
                Ok(Stmt::Scoped(
                    self.ast.add_scoped(ast::Scoped { body, frame: None }),
                ))
            }
            _ => Err(self.fail(format!("unsupported tag '{tag}'"))),
        }
    }

    fn for_stmt(&mut self) -> Result<ForId, SyntaxError> {
        self.advance();
        let target = self.assign_target(&["in"], false)?;
        if !self.skip_name(b"in") {
            return Err(self.fail("expected 'in'".to_string()));
        }
        let iter = self.tuple(TupleOpts {
            condexpr: false,
            end: &["recursive"],
            parens: false,
        })?;
        let filter = if self.skip_name(b"if") {
            Some(self.expression(true)?)
        } else {
            None
        };
        if self.is_name(b"recursive") {
            return Err(self.fail("recursive loops are not supported".to_string()));
        }
        let body = self.statements(&["endfor", "else"])?;
        let mut else_body: Vec<Stmt> = Vec::new();
        if &*self.advance().text == b"else" {
            else_body = self.statements(&["endfor"])?;
            self.advance();
        }
        Ok(self.ast.add_for(ast::For {
            target,
            iter,
            body,
            else_body,
            filter,
            uses_loop: false,
            loop_name: None,
            body_frame: None,
            else_frame: None,
            test_frame: None,
        }))
    }

    fn if_stmt(&mut self) -> Result<IfId, SyntaxError> {
        self.advance();
        let result = self.ast.add_if(ast::If {
            test_expr: ExprId(0),
            body: Vec::new(),
            elifs: Vec::new(),
            else_body: Vec::new(),
        });
        let mut node = result;
        let mut elifs: Vec<IfId> = Vec::new();
        loop {
            let test = self.tuple(TupleOpts {
                condexpr: false,
                ..TupleOpts::default()
            })?;
            self.ast.ifs[node.index()].test_expr = test;
            let body = self.statements(&["elif", "else", "endif"])?;
            self.ast.ifs[node.index()].body = body;
            let t = self.advance().text.clone();
            if &*t == b"elif" {
                node = self.ast.add_if(ast::If {
                    test_expr: ExprId(0),
                    body: Vec::new(),
                    elifs: Vec::new(),
                    else_body: Vec::new(),
                });
                elifs.push(node);
                continue;
            }
            if &*t == b"else" {
                let else_body = self.statements(&["endif"])?;
                self.ast.ifs[result.index()].else_body = else_body;
                self.advance();
            }
            break;
        }
        self.ast.ifs[result.index()].elifs = elifs;
        Ok(result)
    }

    fn set_stmt(&mut self) -> Result<Stmt, SyntaxError> {
        self.advance();
        let target = self.assign_target(&[], true)?;
        if self.skip_op(Op::Assign) {
            let value = self.tuple(TupleOpts::default())?;
            return Ok(Stmt::Assign { target, value });
        }
        let filter = self.filters(None)?;
        let body = self.statements(&["endset"])?;
        self.advance();
        Ok(Stmt::BlockSet(self.ast.add_block_set(ast::BlockSet {
            target,
            filter,
            body,
            frame: None,
        })))
    }

    fn macro_stmt(&mut self) -> Result<MacroId, SyntaxError> {
        self.advance();
        let id = self.expect_name()?;
        let name = self.new_name(id, Ctx::Store);
        let mut params: Vec<NameId> = Vec::new();
        let mut defaults: Vec<ExprId> = Vec::new();
        self.expect_op(Op::Lparen)?;
        while !self.is_op(Op::Rparen) {
            if !params.is_empty() {
                self.expect_op(Op::Comma)?;
            }
            let id = self.expect_name()?;
            params.push(self.new_name(id, Ctx::Param));
            if self.skip_op(Op::Assign) {
                defaults.push(self.expression(true)?);
            } else if !defaults.is_empty() {
                return Err(self.fail("non-default argument follows default argument".to_string()));
            }
        }
        self.expect_op(Op::Rparen)?;
        let body = self.statements(&["endmacro"])?;
        self.advance();
        Ok(self.ast.add_macro(ast::Macro {
            name,
            params,
            defaults,
            body,
            frame: None,
        }))
    }

    fn tuple_end(&self, end: &[&str]) -> bool {
        match self.cur().tag {
            Tag::VarEnd | Tag::BlockEnd => return true,
            Tag::Op if self.cur().op == Op::Rparen => return true,
            _ => {}
        }
        end.iter().any(|e| self.is_name(e.as_bytes()))
    }

    /// `parse_assign_target` with tuples: names, nested parenthesized tuples
    /// and `ns.attr`.
    fn assign_target(&mut self, end: &[&str], namespace: bool) -> Result<Target, SyntaxError> {
        let mut items: Vec<Target> = Vec::new();
        let mut is_tuple = false;
        loop {
            if !items.is_empty() {
                self.expect_op(Op::Comma)?;
            }
            if self.tuple_end(end) {
                break;
            }
            items.push(self.target_item(namespace)?);
            if self.is_op(Op::Comma) {
                is_tuple = true;
            } else {
                break;
            }
        }
        if !is_tuple {
            if items.is_empty() {
                return Err(self.fail("expected an assignment target".to_string()));
            }
            return Ok(items.remove(0));
        }
        Ok(Target::Tuple(items))
    }

    fn target_item(&mut self, namespace: bool) -> Result<Target, SyntaxError> {
        self.deeper()?;
        let r = self.target_item_inner(namespace);
        self.depth -= 1;
        r
    }

    fn target_item_inner(&mut self, namespace: bool) -> Result<Target, SyntaxError> {
        if self.skip_op(Op::Lparen) {
            let inner = self.assign_target(&[], false)?;
            self.expect_op(Op::Rparen)?;
            return Ok(inner);
        }
        let id = self.expect_name()?;
        for c in ["true", "false", "True", "False", "none", "None"] {
            if id == c {
                return Err(self.fail("can't assign to const".to_string()));
            }
        }
        if namespace && self.skip_op(Op::Dot) {
            let name = self.new_name(id, Ctx::Load);
            let attr = self.expect_name()?;
            return Ok(Target::Ns { name, attr });
        }
        Ok(Target::Name(self.new_name(id, Ctx::Store)))
    }

    fn tuple(&mut self, o: TupleOpts) -> Result<ExprId, SyntaxError> {
        let mut items: Vec<ExprId> = Vec::new();
        let mut is_tuple = false;
        loop {
            if !items.is_empty() {
                self.expect_op(Op::Comma)?;
            }
            if self.tuple_end(o.end) {
                break;
            }
            items.push(self.expression(o.condexpr)?);
            if self.is_op(Op::Comma) {
                is_tuple = true;
            } else {
                break;
            }
        }
        if !is_tuple {
            if !items.is_empty() {
                return Ok(items[0]);
            }
            if !o.parens {
                return Err(self.fail("expected an expression".to_string()));
            }
        }
        Ok(self.expr(Expr::Tuple(items)))
    }

    fn expression(&mut self, condexpr: bool) -> Result<ExprId, SyntaxError> {
        if condexpr {
            self.cond_expr()
        } else {
            self.or_expr()
        }
    }

    fn cond_expr(&mut self) -> Result<ExprId, SyntaxError> {
        self.deeper()?;
        let r = self.cond_expr_inner();
        self.depth -= 1;
        r
    }

    fn cond_expr_inner(&mut self) -> Result<ExprId, SyntaxError> {
        let mut yes = self.or_expr()?;
        while self.skip_name(b"if") {
            let t = self.or_expr()?;
            let no = if self.skip_name(b"else") {
                Some(self.cond_expr()?)
            } else {
                None
            };
            yes = self.expr(Expr::Cond {
                test_expr: t,
                yes,
                no,
            });
        }
        Ok(yes)
    }

    fn or_expr(&mut self) -> Result<ExprId, SyntaxError> {
        let mut left = self.and_expr()?;
        while self.skip_name(b"or") {
            let r = self.and_expr()?;
            left = self.expr(Expr::Or([left, r]));
        }
        Ok(left)
    }

    fn and_expr(&mut self) -> Result<ExprId, SyntaxError> {
        let mut left = self.not_expr()?;
        while self.skip_name(b"and") {
            let r = self.not_expr()?;
            left = self.expr(Expr::And([left, r]));
        }
        Ok(left)
    }

    fn not_expr(&mut self) -> Result<ExprId, SyntaxError> {
        if !self.skip_name(b"not") {
            return self.compare();
        }
        self.deeper()?;
        let r = self.not_expr();
        self.depth -= 1;
        let inner = r?;
        Ok(self.expr(Expr::Not(inner)))
    }

    fn compare(&mut self) -> Result<ExprId, SyntaxError> {
        let first = self.math1()?;
        let mut ops: Vec<Operand> = Vec::new();
        loop {
            let t = self.cur().clone();
            let op: CmpOp = if t.tag == Tag::Op {
                match t.op {
                    Op::Eq => CmpOp::Eq,
                    Op::Ne => CmpOp::Ne,
                    Op::Lt => CmpOp::Lt,
                    Op::Lteq => CmpOp::Lteq,
                    Op::Gt => CmpOp::Gt,
                    Op::Gteq => CmpOp::Gteq,
                    _ => break,
                }
            } else if self.is_name(b"in") {
                CmpOp::In
            } else if self.is_name(b"not")
                && self.look().tag == Tag::Name
                && &*self.look().text == b"in"
            {
                CmpOp::Notin
            } else {
                break;
            };
            self.advance();
            if op == CmpOp::Notin {
                self.advance();
            }
            let e = self.math1()?;
            ops.push(Operand { op, expr: e });
        }
        if ops.is_empty() {
            return Ok(first);
        }
        Ok(self.expr(Expr::Compare { first, ops }))
    }

    fn math1(&mut self) -> Result<ExprId, SyntaxError> {
        let mut left = self.concat()?;
        while self.is_op(Op::Add) || self.is_op(Op::Sub) {
            let op = if self.advance().op == Op::Add {
                BinOp::Add
            } else {
                BinOp::Sub
            };
            let r = self.concat()?;
            left = self.expr(Expr::Binop { op, l: left, r });
        }
        Ok(left)
    }

    fn concat(&mut self) -> Result<ExprId, SyntaxError> {
        let first = self.math2()?;
        if !self.is_op(Op::Tilde) {
            return Ok(first);
        }
        let mut items: Vec<ExprId> = vec![first];
        while self.skip_op(Op::Tilde) {
            items.push(self.math2()?);
        }
        Ok(self.expr(Expr::Concat(items)))
    }

    fn math2(&mut self) -> Result<ExprId, SyntaxError> {
        let mut left = self.pow()?;
        loop {
            let t = self.cur().clone();
            let op = if t.tag == Tag::Op {
                match t.op {
                    Op::Mul => BinOp::Mul,
                    Op::Div => BinOp::Div,
                    Op::Floordiv => BinOp::Floordiv,
                    Op::Mod => BinOp::Mod,
                    _ => break,
                }
            } else {
                break;
            };
            self.advance();
            let r = self.pow()?;
            left = self.expr(Expr::Binop { op, l: left, r });
        }
        Ok(left)
    }

    fn pow(&mut self) -> Result<ExprId, SyntaxError> {
        let mut left = self.unary(true)?;
        while self.skip_op(Op::Pow) {
            let r = self.unary(true)?;
            left = self.expr(Expr::Binop {
                op: BinOp::Pow,
                l: left,
                r,
            });
        }
        Ok(left)
    }

    fn unary(&mut self, with_filter: bool) -> Result<ExprId, SyntaxError> {
        self.deeper()?;
        let r = self.unary_inner(with_filter);
        self.depth -= 1;
        r
    }

    fn unary_inner(&mut self, with_filter: bool) -> Result<ExprId, SyntaxError> {
        let mut node = if self.skip_op(Op::Sub) {
            let inner = self.unary(false)?;
            self.expr(Expr::Neg(inner))
        } else if self.skip_op(Op::Add) {
            let inner = self.unary(false)?;
            self.expr(Expr::Pos(inner))
        } else {
            self.primary()?
        };
        node = self.postfix(node)?;
        if with_filter {
            node = self.filter_expr(node)?;
        }
        Ok(node)
    }

    fn primary(&mut self) -> Result<ExprId, SyntaxError> {
        let t = self.cur().clone();
        match t.tag {
            Tag::Name => {
                self.advance();
                if &*t.text == b"true" || &*t.text == b"True" {
                    return Ok(self.expr(Expr::Constant(Const::Boolean(true))));
                }
                if &*t.text == b"false" || &*t.text == b"False" {
                    return Ok(self.expr(Expr::Constant(Const::Boolean(false))));
                }
                if &*t.text == b"none" || &*t.text == b"None" {
                    return Ok(self.expr(Expr::Constant(Const::None)));
                }
                let id = String::from_utf8_lossy(&t.text).into_owned();
                let n = self.new_name(id, Ctx::Load);
                return Ok(self.expr(Expr::Name(n)));
            }
            Tag::String => {
                let mut buf: Vec<u8> = Vec::new();
                while self.cur().tag == Tag::String {
                    buf.extend_from_slice(&self.advance().text);
                }
                let text = String::from_utf8_lossy(&buf).into_owned();
                return Ok(self.expr(Expr::Constant(Const::Str(text))));
            }
            Tag::Integer => {
                let n = self.advance();
                let c = if !n.text.is_empty() {
                    Const::Big(String::from_utf8_lossy(&n.text).into_owned())
                } else {
                    Const::Int(n.int)
                };
                return Ok(self.expr(Expr::Constant(c)));
            }
            Tag::Float => {
                let f = self.advance().float;
                return Ok(self.expr(Expr::Constant(Const::Float(f))));
            }
            Tag::Op => match t.op {
                Op::Lparen => {
                    self.advance();
                    let inner = self.tuple(TupleOpts {
                        parens: true,
                        ..TupleOpts::default()
                    })?;
                    self.expect_op(Op::Rparen)?;
                    return Ok(inner);
                }
                Op::Lbracket => {
                    self.advance();
                    let mut items: Vec<ExprId> = Vec::new();
                    while !self.is_op(Op::Rbracket) {
                        if !items.is_empty() {
                            self.expect_op(Op::Comma)?;
                        }
                        if self.is_op(Op::Rbracket) {
                            break;
                        }
                        items.push(self.expression(true)?);
                    }
                    self.expect_op(Op::Rbracket)?;
                    return Ok(self.expr(Expr::List(items)));
                }
                Op::Lbrace => {
                    self.advance();
                    let mut pairs: Vec<Pair> = Vec::new();
                    while !self.is_op(Op::Rbrace) {
                        if !pairs.is_empty() {
                            self.expect_op(Op::Comma)?;
                        }
                        if self.is_op(Op::Rbrace) {
                            break;
                        }
                        let key = self.expression(true)?;
                        self.expect_op(Op::Colon)?;
                        let value = self.expression(true)?;
                        pairs.push(Pair { key, value });
                    }
                    self.expect_op(Op::Rbrace)?;
                    return Ok(self.expr(Expr::Dict(pairs)));
                }
                _ => {}
            },
            _ => {}
        }
        let what = if t.tag == Tag::Op {
            format!("{:?}", t.op)
        } else {
            format!("{:?}", t.tag)
        };
        Err(self.fail(format!("unexpected {what}")))
    }

    fn postfix(&mut self, node_in: ExprId) -> Result<ExprId, SyntaxError> {
        let mut node = node_in;
        loop {
            if self.is_op(Op::Dot) || self.is_op(Op::Lbracket) {
                node = self.subscript(node)?;
            } else if self.is_op(Op::Lparen) {
                let args = self.call_args()?;
                node = self.expr(Expr::Call { callee: node, args });
            } else {
                return Ok(node);
            }
        }
    }

    fn filter_expr(&mut self, node_in: ExprId) -> Result<ExprId, SyntaxError> {
        let mut node = node_in;
        loop {
            if self.is_op(Op::Pipe) {
                node = self
                    .filters(Some(node))?
                    .expect("a filter chain keeps its node");
            } else if self.is_name(b"is") {
                node = self.test_expr(node)?;
            } else if self.is_op(Op::Lparen) {
                let args = self.call_args()?;
                node = self.expr(Expr::Call { callee: node, args });
            } else {
                return Ok(node);
            }
        }
    }

    fn subscript(&mut self, node: ExprId) -> Result<ExprId, SyntaxError> {
        if self.skip_op(Op::Dot) {
            let t = self.advance();
            if t.tag == Tag::Name {
                let attr = String::from_utf8_lossy(&t.text).into_owned();
                return Ok(self.expr(Expr::Getattr { obj: node, attr }));
            }
            if t.tag != Tag::Integer {
                return Err(self.fail("expected name or number".to_string()));
            }
            let c = if !t.text.is_empty() {
                Const::Big(String::from_utf8_lossy(&t.text).into_owned())
            } else {
                Const::Int(t.int)
            };
            let arg = self.expr(Expr::Constant(c));
            return Ok(self.expr(Expr::Getitem { obj: node, arg }));
        }
        self.expect_op(Op::Lbracket)?;
        let mut args: Vec<ExprId> = Vec::new();
        while !self.is_op(Op::Rbracket) {
            if !args.is_empty() {
                self.expect_op(Op::Comma)?;
            }
            args.push(self.subscribed()?);
        }
        self.expect_op(Op::Rbracket)?;
        let arg = if args.len() == 1 {
            args[0]
        } else {
            self.expr(Expr::Tuple(args))
        };
        Ok(self.expr(Expr::Getitem { obj: node, arg }))
    }

    fn subscribed(&mut self) -> Result<ExprId, SyntaxError> {
        let mut start: Option<ExprId> = None;
        if !self.skip_op(Op::Colon) {
            let node = self.expression(true)?;
            if !self.skip_op(Op::Colon) {
                return Ok(node);
            }
            start = Some(node);
        }
        let mut stop: Option<ExprId> = None;
        if !self.is_op(Op::Colon) && !self.is_op(Op::Rbracket) && !self.is_op(Op::Comma) {
            stop = Some(self.expression(true)?);
        }
        let mut step: Option<ExprId> = None;
        if self.skip_op(Op::Colon) && !self.is_op(Op::Rbracket) && !self.is_op(Op::Comma) {
            step = Some(self.expression(true)?);
        }
        Ok(self.expr(Expr::Slice { start, stop, step }))
    }

    fn call_args(&mut self) -> Result<Args, SyntaxError> {
        self.expect_op(Op::Lparen)?;
        let mut pos: Vec<ExprId> = Vec::new();
        let mut kw: Vec<Kwarg> = Vec::new();
        let mut dyn_kw: Option<ExprId> = None;
        let mut need_comma = false;
        while !self.is_op(Op::Rparen) {
            if need_comma {
                self.expect_op(Op::Comma)?;
                if self.is_op(Op::Rparen) {
                    break;
                }
            }
            if dyn_kw.is_some() {
                return Err(self.fail("invalid syntax for function call expression".to_string()));
            }
            if self.skip_op(Op::Pow) {
                dyn_kw = Some(self.expression(true)?);
            } else if self.is_op(Op::Mul) {
                return Err(self.fail("*args calls are not supported".to_string()));
            } else if self.cur().tag == Tag::Name
                && self.look().tag == Tag::Op
                && self.look().op == Op::Assign
            {
                let key = String::from_utf8_lossy(&self.advance().text).into_owned();
                self.advance();
                for existing in &kw {
                    if existing.name == key {
                        return Err(self.fail(format!("keyword argument repeated: {key}")));
                    }
                }
                let value = self.expression(true)?;
                kw.push(Kwarg { name: key, value });
            } else {
                if !kw.is_empty() {
                    return Err(
                        self.fail("invalid syntax for function call expression".to_string())
                    );
                }
                pos.push(self.expression(true)?);
            }
            need_comma = true;
        }
        self.expect_op(Op::Rparen)?;
        Ok(Args { pos, kw, dyn_kw })
    }

    fn dotted_name(&mut self) -> Result<String, SyntaxError> {
        let first = self.expect_name()?;
        if !self.is_op(Op::Dot) {
            return Ok(first);
        }
        Err(self.fail("dotted filter and test names are not supported".to_string()))
    }

    /// A filter chain; with no value it is a `{% set x | f %}` block filter.
    fn filters(&mut self, node_in: Option<ExprId>) -> Result<Option<ExprId>, SyntaxError> {
        let mut node = node_in;
        let mut inline_start =
            node_in.is_none() && self.cur().tag == Tag::Op && self.cur().op == Op::Pipe;
        while self.is_op(Op::Pipe) || inline_start {
            self.advance();
            inline_start = false;
            let name = self.dotted_name()?;
            let args = if self.is_op(Op::Lparen) {
                self.call_args()?
            } else {
                Args::default()
            };
            node = Some(self.expr(Expr::Filter {
                value: node,
                name,
                args,
            }));
        }
        Ok(node)
    }

    fn test_expr(&mut self, node: ExprId) -> Result<ExprId, SyntaxError> {
        self.advance();
        let negated = self.skip_name(b"not");
        let test_name = self.dotted_name()?;
        let mut args = Args::default();
        if self.is_op(Op::Lparen) {
            args = self.call_args()?;
        } else {
            let t = self.cur().clone();
            let starts = match t.tag {
                Tag::Name | Tag::String | Tag::Integer | Tag::Float => true,
                Tag::Op => t.op == Op::Lparen || t.op == Op::Lbracket || t.op == Op::Lbrace,
                _ => false,
            };
            if starts && !self.is_name(b"else") && !self.is_name(b"or") && !self.is_name(b"and") {
                if self.is_name(b"is") {
                    return Err(self.fail("You cannot chain multiple tests with is".to_string()));
                }
                let primary = self.primary()?;
                let arg = self.postfix(primary)?;
                args.pos = vec![arg];
            }
        }
        let t = self.expr(Expr::Is {
            value: node,
            name: test_name,
            args,
        });
        if negated {
            return Ok(self.expr(Expr::Not(t)));
        }
        Ok(t)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::template::ast::Ast;
    use crate::template::lexer::{Lexer, tokenize};

    fn parse_template(src: &[u8]) -> (Vec<Stmt>, Ast) {
        let mut lexer = Lexer::new(src);
        let toks = tokenize(&mut lexer).expect("lex");
        let mut ast = Ast::default();
        let body = {
            let mut p = Parser::new(&toks, &mut ast);
            p.parse().expect("parse")
        };
        (body, ast)
    }

    /// Upstream has no walk; the port pins precedence in a variable output.
    #[test]
    fn precedence_binds_multiplication_before_addition() {
        let (body, ast) = parse_template(b"a{{ 1 + 2 * 3 }}b");
        assert_eq!(body.len(), 1);
        let Stmt::Output(pieces) = &body[0] else {
            panic!("an output: {body:?}")
        };
        assert_eq!(pieces.len(), 3);
        assert_eq!(pieces[0], Piece::Text("a".into()));
        let Piece::Expr(e) = pieces[1] else {
            panic!("an expr")
        };
        let Expr::Binop {
            op: BinOp::Add, r, ..
        } = ast.expr(e)
        else {
            panic!("an add: {:?}", ast.expr(e))
        };
        let Expr::Binop { op: BinOp::Mul, .. } = ast.expr(*r) else {
            panic!("a mul")
        };
    }

    /// Upstream has no walk; the port pins the statements with their nested
    /// bodies.
    #[test]
    fn statements_nest_in_the_arena() {
        let (body, ast) = parse_template(
            b"{% for x in y %}{{ x }}{% else %}none{% endfor %}{% if a %}1{% elif b %}2{% else %}3{% endif %}{% set z = 1 %}",
        );
        assert_eq!(body.len(), 3);
        let Stmt::For(f) = &body[0] else {
            panic!("a for")
        };
        let node = &ast.fors[f.index()];
        assert_eq!(node.body.len(), 1);
        assert_eq!(node.else_body.len(), 1);
        let Stmt::If(i) = &body[1] else {
            panic!("an if")
        };
        let node = &ast.ifs[i.index()];
        assert_eq!(node.elifs.len(), 1);
        assert_eq!(node.else_body.len(), 1);
        let Stmt::Assign {
            target: Target::Name(n),
            ..
        } = &body[2]
        else {
            panic!("an assign")
        };
        assert_eq!(ast.names[n.index()].id, "z");
        assert_eq!(ast.names[n.index()].ctx, Ctx::Store);
    }

    /// Upstream has no walk; the port pins filters, tests, conditionals,
    /// slices and calls.
    #[test]
    fn expressions_cover_filters_tests_and_calls() {
        let (body, ast) = parse_template(
            b"{{ x | upper }}{{ y is odd }}{{ a if b else c }}{{ l[1:2] }}{{ f(k=1) }}",
        );
        let mut kinds: Vec<&str> = Vec::new();
        for st in &body {
            if let Stmt::Output(pieces) = st {
                for p in pieces {
                    if let Piece::Expr(e) = p {
                        kinds.push(match ast.expr(*e) {
                            Expr::Filter { .. } => "filter",
                            Expr::Is { .. } => "is",
                            Expr::Cond { .. } => "cond",
                            Expr::Getitem { .. } => "getitem",
                            Expr::Call { .. } => "call",
                            _ => "other",
                        });
                    }
                }
            }
        }
        assert_eq!(kinds, ["filter", "is", "cond", "getitem", "call"]);
    }

    /// Upstream has no walk; the port pins the refusals and their messages.
    #[test]
    fn bad_templates_are_refused_with_a_line() {
        for (src, want) in [
            (&b"{% for %}"[..], "expected an assignment target"),
            (&b"{% if %}"[..], "expected an expression"),
            (&b"{% nope %}"[..], "unsupported tag 'nope'"),
            (
                &b"{{ x is odd is even }}"[..],
                "You cannot chain multiple tests with is",
            ),
        ] {
            let mut lexer = Lexer::new(src);
            let toks = tokenize(&mut lexer).expect("lex");
            let mut ast = Ast::default();
            let mut p = Parser::new(&toks, &mut ast);
            let err = p.parse().expect_err("refused");
            assert_eq!(err, SyntaxError);
            assert!(p.msg.starts_with("line "), "{}", p.msg);
            assert!(p.msg.contains(want), "{}", p.msg);
        }
    }
}
