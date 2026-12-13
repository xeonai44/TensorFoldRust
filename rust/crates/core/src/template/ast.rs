//! Template syntax tree; `scope.zig` fills in each name's frame slot and
//! each frame's entry loads.
//!
//! Port of `zig/src/core/template/ast.zig` (158 lines), as the index arena of
//! ADR-045.

/// A constant in an expression.
///
/// Upstream: `ast.zig:4  pub const Const`.
#[derive(Clone, Debug, Default, PartialEq)]
pub enum Const {
    #[default]
    None,
    Boolean(bool),
    Int(i64),
    Big(String),
    Float(f64),
    Str(String),
}

/// How a name is used.
///
/// Upstream: `ast.zig:6  pub const Ctx`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ctx {
    Load,
    Store,
    Param,
}

/// A comparison operator.
///
/// Upstream: `ast.zig:20  pub const CmpOp`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CmpOp {
    Eq,
    Ne,
    Lt,
    Lteq,
    Gt,
    Gteq,
    In,
    Notin,
}

/// A binary operator.
///
/// Upstream: `ast.zig:22  pub const BinOp`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
    Floordiv,
    Mod,
    Pow,
}

/// One more comparison after the first.
///
/// Upstream: `ast.zig:24  pub const Operand`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Operand {
    pub op: CmpOp,
    pub expr: ExprId,
}

/// A dict entry.
///
/// Upstream: `ast.zig:26  pub const Pair`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Pair {
    pub key: ExprId,
    pub value: ExprId,
}

/// A keyword argument.
///
/// Upstream: `ast.zig:10  pub const Kwarg`.
#[derive(Clone, Debug, PartialEq)]
pub struct Kwarg {
    pub name: String,
    pub value: ExprId,
}

/// A call's arguments.
///
/// Upstream: `ast.zig:12  pub const Args`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Args {
    pub pos: Vec<ExprId>,
    pub kw: Vec<Kwarg>,
    pub dyn_kw: Option<ExprId>,
}

macro_rules! id {
    ($name:ident) => {
        /// An arena index.
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
        pub struct $name(pub u32);

        impl $name {
            /// The arena index.
            pub fn index(self) -> usize {
                self.0 as usize
            }
        }
    };
}

id!(ExprId);
id!(NameId);
id!(FrameId);
id!(ForId);
id!(IfId);
id!(BlockSetId);
id!(MacroId);
id!(ScopedId);

/// A variable reference.
///
/// Upstream: `ast.zig:8  pub const Name`.
#[derive(Clone, Debug, PartialEq)]
pub struct Name {
    pub id: String,
    pub ctx: Ctx,
    /// Set by the scope pass.
    pub frame: Option<FrameId>,
    pub slot: u32,
}

/// An expression node.
///
/// Upstream: `ast.zig:28  pub const Expr`.
#[derive(Clone, Debug, PartialEq)]
pub enum Expr {
    Constant(Const),
    Name(NameId),
    Getattr {
        obj: ExprId,
        attr: String,
    },
    Getitem {
        obj: ExprId,
        arg: ExprId,
    },
    Slice {
        start: Option<ExprId>,
        stop: Option<ExprId>,
        step: Option<ExprId>,
    },
    Call {
        callee: ExprId,
        args: Args,
    },
    Filter {
        value: Option<ExprId>,
        name: String,
        args: Args,
    },
    Is {
        value: ExprId,
        name: String,
        args: Args,
    },
    Cond {
        test_expr: ExprId,
        yes: ExprId,
        no: Option<ExprId>,
    },
    And([ExprId; 2]),
    Or([ExprId; 2]),
    Not(ExprId),
    Neg(ExprId),
    Pos(ExprId),
    Compare {
        first: ExprId,
        ops: Vec<Operand>,
    },
    Binop {
        op: BinOp,
        l: ExprId,
        r: ExprId,
    },
    Concat(Vec<ExprId>),
    List(Vec<ExprId>),
    Tuple(Vec<ExprId>),
    Dict(Vec<Pair>),
}

/// An assignment target.
///
/// Upstream: `ast.zig:50  pub const Target`.
#[derive(Clone, Debug, PartialEq)]
pub enum Target {
    Name(NameId),
    Tuple(Vec<Target>),
    Ns { name: NameId, attr: String },
}

/// A piece of an output statement.
///
/// Upstream: `ast.zig:56  pub const Piece`.
#[derive(Clone, Debug, PartialEq)]
pub enum Piece {
    Text(String),
    Expr(ExprId),
}

/// A statement.
///
/// Upstream: `ast.zig:58  pub const Stmt`.
#[derive(Clone, Debug, PartialEq)]
pub enum Stmt {
    Output(Vec<Piece>),
    For(ForId),
    If(IfId),
    Assign { target: Target, value: ExprId },
    BlockSet(BlockSetId),
    Macro(MacroId),
    Scoped(ScopedId),
    Break,
    Continue,
}

/// A for loop.
///
/// Upstream: `ast.zig:70  pub const For`.
#[derive(Clone, Debug, PartialEq)]
pub struct For {
    pub target: Target,
    pub iter: ExprId,
    pub body: Vec<Stmt>,
    pub else_body: Vec<Stmt>,
    pub filter: Option<ExprId>,
    pub uses_loop: bool,
    pub loop_name: Option<NameId>,
    pub body_frame: Option<FrameId>,
    pub else_frame: Option<FrameId>,
    pub test_frame: Option<FrameId>,
}

/// An if with its elif chain.
///
/// Upstream: `ast.zig:83  pub const If`.
#[derive(Clone, Debug, PartialEq)]
pub struct If {
    pub test_expr: ExprId,
    pub body: Vec<Stmt>,
    pub elifs: Vec<IfId>,
    pub else_body: Vec<Stmt>,
}

/// A block set.
///
/// Upstream: `ast.zig:85  pub const BlockSet`.
#[derive(Clone, Debug, PartialEq)]
pub struct BlockSet {
    pub target: Target,
    pub filter: Option<ExprId>,
    pub body: Vec<Stmt>,
    pub frame: Option<FrameId>,
}

/// A macro definition.
///
/// Upstream: `ast.zig:87  pub const Macro`.
#[derive(Clone, Debug, PartialEq)]
pub struct Macro {
    pub name: NameId,
    pub params: Vec<NameId>,
    pub defaults: Vec<ExprId>,
    pub body: Vec<Stmt>,
    pub frame: Option<FrameId>,
}

/// A body rendered in its own frame, like Hugging Face's `{% generation %}`
/// block.
///
/// Upstream: `ast.zig:96  pub const Scoped`.
#[derive(Clone, Debug, PartialEq)]
pub struct Scoped {
    pub body: Vec<Stmt>,
    pub frame: Option<FrameId>,
}

/// How a frame slot is set on entry.
///
/// Upstream: `ast.zig:98  pub const Init`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Init {
    Param,
    Resolve,
    Alias { frame: FrameId, slot: u32 },
    Undefined,
}

/// A Jinja2 frame: its variable slots and how each is set on entry.
///
/// Upstream: `ast.zig:101  pub const Frame`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Frame {
    pub parent: Option<FrameId>,
    pub names: Vec<String>,
    pub inits: Vec<Init>,
}

/// A parsed template.
///
/// Upstream: `ast.zig:107  pub const Template`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Template {
    pub body: Vec<Stmt>,
    pub frame: Option<FrameId>,
}

/// The arena the template tree lives in (ADR-045).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Ast {
    pub exprs: Vec<Expr>,
    pub names: Vec<Name>,
    pub frames: Vec<Frame>,
    pub fors: Vec<For>,
    pub ifs: Vec<If>,
    pub block_sets: Vec<BlockSet>,
    pub macros: Vec<Macro>,
    pub scopeds: Vec<Scoped>,
}

impl Ast {
    /// An expression by id.
    pub fn expr(&self, id: ExprId) -> &Expr {
        &self.exprs[id.index()]
    }

    /// Adds an expression.
    pub fn add_expr(&mut self, e: Expr) -> ExprId {
        self.exprs.push(e);
        ExprId((self.exprs.len() - 1) as u32)
    }

    /// Adds a name.
    pub fn add_name(&mut self, n: Name) -> NameId {
        self.names.push(n);
        NameId((self.names.len() - 1) as u32)
    }

    /// Adds a frame.
    pub fn add_frame(&mut self, f: Frame) -> FrameId {
        self.frames.push(f);
        FrameId((self.frames.len() - 1) as u32)
    }

    /// Adds a for node.
    pub fn add_for(&mut self, f: For) -> ForId {
        self.fors.push(f);
        ForId((self.fors.len() - 1) as u32)
    }

    /// Adds an if node.
    pub fn add_if(&mut self, i: If) -> IfId {
        self.ifs.push(i);
        IfId((self.ifs.len() - 1) as u32)
    }

    /// Adds a block set.
    pub fn add_block_set(&mut self, b: BlockSet) -> BlockSetId {
        self.block_sets.push(b);
        BlockSetId((self.block_sets.len() - 1) as u32)
    }

    /// Adds a macro.
    pub fn add_macro(&mut self, m: Macro) -> MacroId {
        self.macros.push(m);
        MacroId((self.macros.len() - 1) as u32)
    }

    /// Adds a scoped body.
    pub fn add_scoped(&mut self, s: Scoped) -> ScopedId {
        self.scopeds.push(s);
        ScopedId((self.scopeds.len() - 1) as u32)
    }

    /// Calls `visit(ctx, child)` on each direct subexpression of `e` in
    /// source order, the order every pass walks.
    ///
    /// Upstream: `ast.zig:110  pub fn eachChild`.
    ///
    /// # Errors
    /// The visitor's first error.
    pub fn each_child<E, C>(
        &self,
        e: ExprId,
        ctx: &mut C,
        visit: &mut impl FnMut(&mut C, ExprId) -> Result<(), E>,
    ) -> Result<(), E> {
        match self.expr(e) {
            Expr::Constant(_) | Expr::Name(_) => {}
            Expr::Getattr { obj, .. } => visit(ctx, *obj)?,
            Expr::Getitem { obj, arg } => {
                visit(ctx, *obj)?;
                visit(ctx, *arg)?;
            }
            Expr::Slice { start, stop, step } => {
                for x in [*start, *stop, *step].into_iter().flatten() {
                    visit(ctx, x)?;
                }
            }
            Expr::Call { callee, args } => {
                visit(ctx, *callee)?;
                each_arg(args, ctx, visit)?;
            }
            Expr::Filter { value, args, .. } => {
                if let Some(x) = value {
                    visit(ctx, *x)?;
                }
                each_arg(args, ctx, visit)?;
            }
            Expr::Is { value, args, .. } => {
                visit(ctx, *value)?;
                each_arg(args, ctx, visit)?;
            }
            Expr::Cond { test_expr, yes, no } => {
                visit(ctx, *test_expr)?;
                visit(ctx, *yes)?;
                if let Some(n) = no {
                    visit(ctx, *n)?;
                }
            }
            Expr::And(pair) | Expr::Or(pair) => {
                for x in pair {
                    visit(ctx, *x)?;
                }
            }
            Expr::Not(x) | Expr::Neg(x) | Expr::Pos(x) => visit(ctx, *x)?,
            Expr::Compare { first, ops } => {
                visit(ctx, *first)?;
                for o in ops {
                    visit(ctx, o.expr)?;
                }
            }
            Expr::Binop { l, r, .. } => {
                visit(ctx, *l)?;
                visit(ctx, *r)?;
            }
            Expr::Concat(items) | Expr::List(items) | Expr::Tuple(items) => {
                for x in items {
                    visit(ctx, *x)?;
                }
            }
            Expr::Dict(pairs) => {
                for p in pairs {
                    visit(ctx, p.key)?;
                    visit(ctx, p.value)?;
                }
            }
        }
        Ok(())
    }
}

fn each_arg<E, C>(
    args: &Args,
    ctx: &mut C,
    visit: &mut impl FnMut(&mut C, ExprId) -> Result<(), E>,
) -> Result<(), E> {
    for x in &args.pos {
        visit(ctx, *x)?;
    }
    for k in &args.kw {
        visit(ctx, k.value)?;
    }
    if let Some(x) = args.dyn_kw {
        visit(ctx, x)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream has no walk; the port pins the visitor's source order over
    /// the recursive shapes.
    #[test]
    fn the_visitor_walks_direct_children_in_source_order() {
        let mut ast = Ast::default();
        let a = ast.add_expr(Expr::Constant(Const::Int(1)));
        let b = ast.add_expr(Expr::Constant(Const::Int(2)));
        let c = ast.add_expr(Expr::Constant(Const::Int(3)));

        let mut seen = Vec::new();
        let mut visit = |seen: &mut Vec<ExprId>, id: ExprId| {
            seen.push(id);
            Ok::<(), std::convert::Infallible>(())
        };

        let bin = ast.add_expr(Expr::Binop {
            op: BinOp::Add,
            l: a,
            r: b,
        });
        ast.each_child(bin, &mut seen, &mut visit).unwrap();
        assert_eq!(seen, [a, b]);

        seen.clear();
        let call = ast.add_expr(Expr::Call {
            callee: a,
            args: Args {
                pos: vec![b],
                kw: vec![Kwarg {
                    name: "k".into(),
                    value: c,
                }],
                dyn_kw: Some(a),
            },
        });
        ast.each_child(call, &mut seen, &mut visit).unwrap();
        assert_eq!(seen, [a, b, c, a]);

        seen.clear();
        let slice = ast.add_expr(Expr::Slice {
            start: Some(a),
            stop: None,
            step: Some(b),
        });
        ast.each_child(slice, &mut seen, &mut visit).unwrap();
        assert_eq!(seen, [a, b]);

        seen.clear();
        let dict = ast.add_expr(Expr::Dict(vec![Pair { key: a, value: b }]));
        ast.each_child(dict, &mut seen, &mut visit).unwrap();
        assert_eq!(seen, [a, b]);

        seen.clear();
        ast.each_child(a, &mut seen, &mut visit).unwrap();
        assert!(seen.is_empty());
    }
}
