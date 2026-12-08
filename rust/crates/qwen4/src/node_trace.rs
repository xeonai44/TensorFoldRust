//! Optional diagnostic taps copy queued tensors before scratch reuse;
//! normal inference leaves the sink absent.
//!
//! Port of `zig/src/families/qwen4/node_trace.zig` (22 lines).

use crate::arena::{Kind as ArenaKind, Tensor};

/// The tapped tensor's element kind (upstream node_trace.zig:3 Kind).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Bf16,
    F32,
    I32,
}

impl From<ArenaKind> for Kind {
    fn from(k: ArenaKind) -> Kind {
        match k {
            ArenaKind::Bf16 => Kind::Bf16,
            ArenaKind::F32 => Kind::F32,
            ArenaKind::I32 => Kind::I32,
        }
    }
}

/// The tap's failure: the emitter's own (upstream's `anyerror`).
pub type Fail = Box<dyn std::error::Error>;

/// What a sink's emit does (upstream's `emit` fn pointer + ctx): the
/// backend supplies the device-side copy.
pub trait Emit<B> {
    /// Copy `name`'s tensor bytes, from `offset` through `rows` x `width`,
    /// of `kind`, starting at element `first`.
    #[allow(clippy::too_many_arguments)] // upstream's emit signature
    fn emit(
        &mut self,
        name: &str,
        buffer: B,
        offset: usize,
        rows: usize,
        width: usize,
        kind: Kind,
        first: usize,
    ) -> Result<(), Fail>;
}

/// The diagnostic tap (upstream node_trace.zig:4 Sink): a whole tensor or a
/// view of one.
pub struct Sink<'a, B, E: Emit<B>> {
    pub emit: &'a mut E,
    pub marker: std::marker::PhantomData<B>,
}

impl<'a, B: Copy, E: Emit<B>> Sink<'a, B, E> {
    pub fn new(emit: &'a mut E) -> Sink<'a, B, E> {
        Sink {
            emit,
            marker: std::marker::PhantomData,
        }
    }

    /// Tap the whole tensor.
    pub fn tensor(&mut self, name: &str, x: &Tensor<B>) -> Result<(), Fail> {
        self.emit
            .emit(name, x.buffer, x.offset, x.rows, x.width, x.kind.into(), 0)
    }

    /// Tap a row window of the tensor.
    #[allow(clippy::too_many_arguments)] // upstream's view signature
    pub fn view(
        &mut self,
        name: &str,
        v: &Tensor<B>,
        rows: usize,
        width: usize,
        kind: Kind,
        first: usize,
    ) -> Result<(), Fail> {
        self.emit
            .emit(name, v.buffer, v.offset, rows, width, kind, first)
    }
}

/// The tap's name: the layer's scope and node, the scope's node, or the
/// bare node (upstream node_trace.zig:18 label).
pub fn label(layer: Option<usize>, scope: &str, node: &str) -> String {
    match layer {
        Some(l) => format!("model.layers.{l}.{scope}.{node}"),
        None if scope.is_empty() => node.to_string(),
        None => format!("{scope}.{node}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arena::Kind as ArenaKind;

    #[derive(Default)]
    struct Tap {
        calls: Vec<(String, usize, usize, usize, Kind, usize)>,
    }

    impl Emit<usize> for Tap {
        fn emit(
            &mut self,
            name: &str,
            _buffer: usize,
            _offset: usize,
            rows: usize,
            width: usize,
            kind: Kind,
            first: usize,
        ) -> Result<(), Fail> {
            self.calls.push((name.to_string(), rows, width, first, kind, 1));
            Ok(())
        }
    }

    #[test]
    fn the_sink_taps_whole_tensors_and_views_with_the_labels() {
        // upstream carries no test in the file; the walk pins the taps
        let x: Tensor<usize> = Tensor {
            buffer: 7,
            offset: 4,
            rows: 2,
            width: 8,
            kind: ArenaKind::Bf16,
            allocation_bytes: 32,
        };
        let mut tap = Tap::default();
        {
            let mut sink = Sink::new(&mut tap);
            sink.tensor("whole", &x).unwrap();
            sink.view("window", &x, 1, 4, Kind::F32, 2).unwrap();
        }
        assert_eq!(tap.calls[0], ("whole".into(), 2, 8, 0, Kind::Bf16, 1));
        assert_eq!(tap.calls[1], ("window".into(), 1, 4, 2, Kind::F32, 1));
        assert_eq!(label(Some(3), "attn", "q"), "model.layers.3.attn.q");
        assert_eq!(label(None, "attn", "q"), "attn.q");
        assert_eq!(label(None, "", "q"), "q");
    }
}
