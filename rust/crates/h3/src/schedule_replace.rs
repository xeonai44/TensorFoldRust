//! Replacement projects into temporary owners and publishes only after steps
//! and command completion succeed.
//!
//! Port of `zig/src/families/h3/schedule_replace.zig` (28 lines): the
//! `anytype` operation becomes the [`Replace`] trait, and Zig's `errdefer`
//! cleanup becomes one explicit error arm.

/// The operation a replacement runs: it makes the steps to return, one table
/// a block, the final table, and can release each.
///
/// Upstream: `schedule_replace.zig:2  pub fn run`'s `op` parameter.
pub trait Replace {
    type Error;
    type Steps;
    type Table;
    type Adaln;
    type Times;
    type Lines;

    /// The steps to hand back once the replacement lands.
    fn make_steps(&mut self) -> Result<Self::Steps, Self::Error>;

    /// Drops steps that will not be handed back.
    fn free_steps(&mut self, steps: Self::Steps);

    /// Block `i`'s replacement table.
    fn block(&mut self, i: usize) -> Result<Self::Table, Self::Error>;

    /// The final table.
    fn final_table(&mut self) -> Result<Self::Table, Self::Error>;

    /// Completes the commands the tables were built for.
    fn finish(&mut self) -> Result<(), Self::Error>;

    /// Releases a table the model no longer uses.
    fn release(&mut self, table: Self::Table);

    /// The replacement normalization weights.
    fn adaln(&mut self) -> Self::Adaln;

    /// The replacement time embedding.
    fn times(&mut self) -> Self::Times;

    /// The replacement line embedding.
    fn lines(&mut self) -> Self::Lines;
}

/// One block's live table.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Block<T> {
    pub tables: T,
}

/// The model a replacement republishes: each block's table, the final one,
/// and the three side tables.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Model<T, A, Ti, L> {
    pub blocks: Vec<Block<T>>,
    pub final_table: T,
    pub adaln: A,
    pub times: Ti,
    pub lines: L,
}

/// Projects every table into temporary owners, then publishes them all once
/// the steps and the commands succeed; nothing is published on any failure.
///
/// Upstream: `schedule_replace.zig:2  pub fn run`.
///
/// # Errors
/// The operation's refusal, with every temporary it made released and the
/// steps freed, as upstream's `errdefer`s do.
pub fn run<O: Replace>(
    model: &mut Model<O::Table, O::Adaln, O::Times, O::Lines>,
    op: &mut O,
) -> Result<O::Steps, O::Error> {
    let steps = op.make_steps()?;
    let mut made: Vec<O::Table> = Vec::with_capacity(model.blocks.len());
    let mut final_table: Option<O::Table> = None;
    let result = (|| {
        for i in 0..model.blocks.len() {
            made.push(op.block(i)?);
        }
        final_table = Some(op.final_table()?);
        op.finish()
    })();
    if let Err(e) = result {
        for table in made {
            op.release(table);
        }
        if let Some(table) = final_table {
            op.release(table);
        }
        op.free_steps(steps);
        return Err(e);
    }
    for (i, table) in made.into_iter().enumerate() {
        let old = std::mem::replace(&mut model.blocks[i].tables, table);
        op.release(old);
    }
    let old = std::mem::replace(
        &mut model.final_table,
        final_table.expect("the final table was made"),
    );
    op.release(old);
    model.adaln = op.adaln();
    model.times = op.times();
    model.lines = op.lines();
    Ok(steps)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A table is just its number; the steps their own.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    struct Table(u32);

    #[derive(Debug, PartialEq, Eq)]
    struct Steps(Vec<u32>);

    #[derive(Default)]
    struct Op {
        /// The block or final table, counted from one, that fails (0: none).
        fail_at: u32,
        made: u32,
        released: Vec<Table>,
        steps_freed: bool,
        finished: bool,
        adaln: u32,
        times: u32,
        lines: u32,
    }

    impl Replace for Op {
        type Error = u32;
        type Steps = Steps;
        type Table = Table;
        type Adaln = u32;
        type Times = u32;
        type Lines = u32;

        fn make_steps(&mut self) -> Result<Steps, u32> {
            Ok(Steps(vec![1, 2]))
        }

        fn free_steps(&mut self, _steps: Steps) {
            self.steps_freed = true;
        }

        fn block(&mut self, i: usize) -> Result<Table, u32> {
            self.made += 1;
            if self.fail_at == self.made {
                return Err(self.made);
            }
            Ok(Table(i as u32 + 10))
        }

        fn final_table(&mut self) -> Result<Table, u32> {
            self.made += 1;
            if self.fail_at == self.made {
                return Err(self.made);
            }
            Ok(Table(99))
        }

        fn finish(&mut self) -> Result<(), u32> {
            self.made += 1;
            if self.fail_at == self.made {
                return Err(self.made);
            }
            self.finished = true;
            Ok(())
        }

        fn release(&mut self, table: Table) {
            self.released.push(table);
        }

        fn adaln(&mut self) -> u32 {
            self.adaln
        }

        fn times(&mut self) -> u32 {
            self.times
        }

        fn lines(&mut self) -> u32 {
            self.lines
        }
    }

    fn model() -> Model<Table, u32, u32, u32> {
        Model {
            blocks: vec![Block { tables: Table(1) }, Block { tables: Table(2) }],
            final_table: Table(3),
            adaln: 0,
            times: 0,
            lines: 0,
        }
    }

    /// Upstream has no walk; this one pins that a failure publishes nothing
    /// and releases every temporary, and that success publishes all of them.
    #[test]
    fn a_failure_publishes_nothing_and_success_publishes_all() {
        for fail_at in 1..=4u32 {
            let mut m = model();
            let before = m.clone();
            let mut op = Op {
                fail_at,
                adaln: 7,
                times: 8,
                lines: 9,
                ..Op::default()
            };
            assert_eq!(run(&mut m, &mut op), Err(fail_at));
            assert_eq!(m, before, "fail at {fail_at}");
            assert!(op.steps_freed, "fail at {fail_at}");
            assert!(!op.finished);
            // every table made before the failure is released
            assert_eq!(op.released.len() as u32, fail_at - 1, "fail at {fail_at}");
        }

        let mut m = model();
        let mut op = Op {
            adaln: 7,
            times: 8,
            lines: 9,
            ..Op::default()
        };
        assert_eq!(run(&mut m, &mut op), Ok(Steps(vec![1, 2])));
        assert!(!op.steps_freed);
        assert!(op.finished);
        assert_eq!(
            m.blocks,
            [Block { tables: Table(10) }, Block { tables: Table(11) }]
        );
        assert_eq!(m.final_table, Table(99));
        assert_eq!([m.adaln, m.times, m.lines], [7, 8, 9]);
        // the old tables are released, the new ones are not
        assert_eq!(op.released, [Table(1), Table(2), Table(3)]);
    }
}
