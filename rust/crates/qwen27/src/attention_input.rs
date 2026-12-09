//! The attention projection stage writes K/V interleaved; the consumers read
//! that layout directly.
//!
//! Port of `zig/src/families/qwen27/attention_input.zig` (50 lines). The
//! kernel and the encoder are one object here (the port's `&mut` cannot be
//! shared twice as upstream's pointers are), and the fields source is the
//! `Fields` trait.

/// One bound field (upstream attention_input.zig:34 Ref).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Ref {
    pub buffer: Field,
    pub offset: usize,
}

/// The buffer field a bound view names (upstream attention_input.zig:33
/// Field).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Field {
    #[default]
    Input,
    Dims,
    QGate,
    Mixed,
    Key,
    Value,
    Sums,
}

/// The sums' binding and stride (upstream attention_input.zig:35 Sums).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Sums {
    pub ref_: Ref,
    pub stride: u32,
}

/// A projection's shape (upstream attention_input.zig:36 Weight).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Weight {
    pub n: u32,
    pub k: u32,
}

impl Default for Weight {
    fn default() -> Weight {
        Weight { n: 1, k: 1 }
    }
}

/// The two projections of the stage (q and the interleaved kv).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Weights {
    pub q: Weight,
    pub kv: Weight,
}

/// The stage's failure (upstream's `anyerror`).
pub type StageError = Box<dyn std::error::Error>;

/// The encoder's fields source (upstream's `f.get`).
pub trait Fields {
    fn get(&self, field: Field) -> Ref;
}

/// The projection kernel and the encoder it records into (upstream's `k`
/// and `e`).
pub trait AttentionStage {
    /// One projection of `rows` rows into `out`.
    fn quant(
        &mut self,
        weight: Weight,
        input: Ref,
        sums: Sums,
        dims: Ref,
        out: Ref,
        rows: u32,
    ) -> Result<(), StageError>;
    /// The stage's barrier.
    fn barrier(&mut self);
}

/// Project q (from `t0`) and the interleaved kv over `rows`, offsets shifted
/// by `t0` (upstream attention_input.zig:3 project).
pub fn project<S: AttentionStage, F: Fields>(
    stage: &mut S,
    weights: &Weights,
    f: &F,
    mut sums: Sums,
    rows: u32,
    t0: u32,
) -> Result<(), StageError> {
    sums.ref_.offset += t0 as usize * 4;
    let input = f.get(Field::Input);
    let q_in = Ref {
        buffer: input.buffer,
        offset: input.offset + t0 as usize * weights.q.k as usize * 2,
    };
    let q_gate = f.get(Field::QGate);
    let q_out = Ref {
        buffer: q_gate.buffer,
        offset: q_gate.offset + t0 as usize * weights.q.n as usize * 2,
    };
    stage.quant(weights.q, q_in, sums, f.get(Field::Dims), q_out, rows - t0)?;
    stage.quant(
        weights.kv,
        f.get(Field::Input),
        sums,
        f.get(Field::Dims),
        f.get(Field::Mixed),
        rows,
    )?;
    stage.barrier();
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Default)]
    struct Recording {
        calls: Vec<&'static str>,
    }

    impl AttentionStage for Recording {
        fn quant(
            &mut self,
            _weight: Weight,
            _input: Ref,
            _sums: Sums,
            _dims: Ref,
            out: Ref,
            _rows: u32,
        ) -> Result<(), StageError> {
            self.calls.push(if out.buffer == Field::QGate { "q" } else { "kv" });
            Ok(())
        }
        fn barrier(&mut self) {
            self.calls.push("barrier");
        }
    }

    struct Source;

    impl Fields for Source {
        fn get(&self, field: Field) -> Ref {
            Ref {
                buffer: field,
                offset: 0,
            }
        }
    }

    #[test]
    fn the_attention_forward_projection_stage_has_no_q27_slice() {
        // upstream attention_input.zig:44's test
        for rows in [1u32, 16, 2048] {
            let mut record = Recording::default();
            project(
                &mut record,
                &Weights::default(),
                &Source,
                Sums {
                    ref_: Ref {
                        buffer: Field::Sums,
                        offset: 0,
                    },
                    stride: 0,
                },
                rows,
                0,
            )
            .unwrap();
            assert_eq!(record.calls.len(), 3);
            assert_eq!(record.calls, ["q", "kv", "barrier"]);
        }
    }
}
