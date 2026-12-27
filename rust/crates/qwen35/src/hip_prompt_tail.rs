//! Qwen 3.5's HIP facts for core's prompt tail: every reader of the last
//! layer's rows, and when that layer fits.
//!
//! Host subset of `zig/src/families/qwen3_5/backend/hip/forward/prompt_tail.zig`
//! (144 lines) and its three host tests. `of` and `densePastKeys` are ported
//! over a host summary of the model (`HostModel`), since the device weight
//! view stays a gap; the device launch tails stay device-bound.

pub use tensorfold_core::prompt_tail::{Reads, ROWS};

use crate::hip_model_view::Taps;

/// Every other reader of the last layer's rows, and what that layer must be
/// to stop past its keys and values (`prompt_tail.zig:13  pub const Facts`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Facts {
    /// A drafter's tap on the last layer: its ring takes every row.
    pub last_tapped: bool,
    /// A trace that reads each layer's rows (the cancel poll reads none).
    pub traced: bool,
    /// An image prompt: its rows take the images' M-RoPE positions, not
    /// checked on a device under the tail.
    pub images: bool,
    /// rocBLAS runs the products, whose bits vary with the row count: a tail
    /// would not keep the read row's.
    pub plain: bool,
    /// A product past the last layer's keys is `.dense` (a widened chat
    /// checkpoint, an unquantized tensor): unchecked.
    pub dense: bool,
    /// Full attention: the layer's only state is its keys and values.
    pub last_full: bool,
}

impl Default for Facts {
    fn default() -> Facts {
        Facts {
            last_tapped: false,
            traced: false,
            images: false,
            plain: false,
            dense: false,
            last_full: true,
        }
    }
}

impl Facts {
    /// The first row the last layer runs past its keys and values for `len`
    /// rows read as `reads` (len: none) (`prompt_tail.zig:28  pub fn first`).
    #[must_use]
    pub fn first(&self, reads: Reads, len: usize) -> usize {
        if !self.last_full {
            return 0;
        }
        let r = Reads {
            logits: reads.logits,
            readers: reads.readers
                || self.last_tapped
                || self.traced
                || self.images,
        };
        if tensorfold_core::prompt_tail::unread(r) {
            return len;
        }
        tensorfold_core::prompt_tail::start(tensorfold_core::prompt_tail::Facts {
            total: len,
            nseg: 1,
            readers: r.readers,
            fits: !self.plain && !self.dense,
        })
        .unwrap_or(0)
    }
}

/// A projection's format, as far as the tail decision reads it
/// (`prompt_tail.zig:62  isDense`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
    Mlx,
    Dense,
}

/// A projection in the model summary (`view.zig  Projection`'s format).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Projection {
    pub format: Format,
}

impl Projection {
    /// Upstream: `view.zig  Projection.format`.
    #[must_use]
    pub fn format(&self) -> Format {
        self.format
    }
}

/// A dense MLP's three projections (`view.zig  Mlp.dense`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DenseMlp {
    pub gate: Projection,
    pub up: Projection,
    pub down: Projection,
}

/// A routed MLP's stacks and shared expert (`view.zig  Routed`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RoutedMlp {
    pub fused: Projection,
    pub down: Projection,
    pub shared: Option<SharedMlp>,
}

/// The shared expert's two projections (`view.zig  Routed.experts.shared`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SharedMlp {
    pub gate_up: Projection,
    pub down: Projection,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mlp {
    Dense(DenseMlp),
    Moe(RoutedMlp),
}

/// A full-attention layer's projections and MLP (`view.zig  Full`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Full {
    pub q: Projection,
    pub k: Projection,
    pub v: Projection,
    pub o: Projection,
    pub mlp: Mlp,
}

/// The last layer's kind (`view.zig  Layer`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Layer {
    Linear,
    Full(Full),
}

/// The host facts `Facts::of` reads from the device model (`view.zig  Model`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HostModel {
    pub layers: Vec<Layer>,
    pub taps: Taps,
    /// Images whose runs ride the prompt (`frame.runs.len()`).
    pub image_runs: usize,
}

/// The facts of host model `m`, with rocBLAS in use (`blas`) and a trace
/// that reads the rows (`traced`) or not (`prompt_tail.zig:37  of`).
#[must_use]
pub fn of(m: &HostModel, blas: bool, traced: bool) -> Facts {
    let last = m.layers.len() - 1;
    let dense = match m.layers[last] {
        Layer::Full(f) => dense_past_keys(&f),
        Layer::Linear => false,
    };
    Facts {
        last_tapped: m.taps.of(last).is_some(),
        traced,
        images: m.image_runs != 0,
        plain: blas,
        dense,
        last_full: matches!(m.layers[last], Layer::Full(_)),
    }
}

/// Whether q, o or the MLP of `f` takes the dense kernels; k and v run
/// every row either way (`prompt_tail.zig:53  densePastKeys`).
#[must_use]
pub fn dense_past_keys(f: &Full) -> bool {
    let mlp = match f.mlp {
        Mlp::Dense(d) => is_dense(d.gate) || is_dense(d.up) || is_dense(d.down),
        Mlp::Moe(r) => {
            is_dense(r.fused)
                || is_dense(r.down)
                || r.shared
                    .map(|sh| is_dense(sh.gate_up) || is_dense(sh.down))
                    .unwrap_or(false)
        }
    };
    is_dense(f.q) || is_dense(f.o) || mlp
}

fn is_dense(p: Projection) -> bool {
    p.format() == Format::Dense
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `prompt_tail.zig:66` test "qwen3_5 hip prompt tail: an open chunk keeps its last tile, or only its keys when nothing reads it".
    #[test]
    fn hip_prompt_tail_open_chunk_keeps_last_tile_or_keys_only() {
        let open = Facts::default();
        assert_eq!(
            4096 - ROWS,
            open.first(
                Reads {
                    logits: true,
                    readers: false
                },
                4096
            )
        );
        assert_eq!(
            4096,
            open.first(
                Reads {
                    logits: false,
                    readers: false
                },
                4096
            )
        );
        assert_eq!(
            0,
            open.first(
                Reads {
                    logits: true,
                    readers: false
                },
                ROWS
            )
        );
        assert_eq!(
            0,
            open.first(
                Reads {
                    logits: true,
                    readers: true
                },
                4096
            )
        );
        assert_eq!(
            0,
            open.first(
                Reads {
                    logits: false,
                    readers: true
                },
                4096
            )
        );
    }

    /// Mirrors `prompt_tail.zig:75` test "qwen3_5 hip prompt tail: each planted reader of the other rows refuses the tail and the keys-only pass".
    #[test]
    fn hip_prompt_tail_planted_readers_refuse_tail() {
        let open = Facts::default();
        let mut refused = 0usize;
        for make in [
            (|f: &mut Facts| f.last_tapped = true) as fn(&mut Facts),
            |f: &mut Facts| f.traced = true,
            |f: &mut Facts| f.images = true,
        ] {
            let mut f = open;
            make(&mut f);
            let keys = f.first(
                Reads {
                    logits: false,
                    readers: false,
                },
                4096,
            ) == 0;
            let last = f.first(
                Reads {
                    logits: true,
                    readers: false,
                },
                4096,
            ) == 0;
            if keys && last {
                refused += 1;
            }
        }
        let mut f = open;
        f.last_full = false;
        if f.first(
            Reads {
                logits: false,
                readers: false,
            },
            4096,
        ) == 0
            && f.first(
                Reads {
                    logits: true,
                    readers: false,
                },
                4096,
            ) == 0
        {
            refused += 1;
        }
        assert_eq!(4, refused);
        // rocBLAS and the dense kernels: k and v run every row as before, so only the tail is refused
        for make in [
            (|f: &mut Facts| f.plain = true) as fn(&mut Facts),
            |f: &mut Facts| f.dense = true,
        ] {
            f = open;
            make(&mut f);
            assert_eq!(
                0,
                f.first(
                    Reads {
                        logits: true,
                        readers: false
                    },
                    4096
                )
            );
            assert_eq!(
                4096,
                f.first(
                    Reads {
                        logits: false,
                        readers: false
                    },
                    4096
                )
            );
        }
    }

    /// Mirrors `prompt_tail.zig:98` test "qwen3_5 hip prompt tail: the model's taps, images, rocBLAS, dense products and last layer are read as facts".
    /// Port-adapted: a host model summary replaces the device `view.Model`.
    #[test]
    fn hip_prompt_tail_model_facts() {
        let mlx = Projection {
            format: Format::Mlx,
        };
        let dense = Projection {
            format: Format::Dense,
        };
        let mut full = Full {
            q: mlx,
            k: mlx,
            v: mlx,
            o: mlx,
            mlp: Mlp::Dense(DenseMlp {
                gate: mlx,
                up: mlx,
                down: mlx,
            }),
        };
        let mut m = HostModel {
            layers: vec![Layer::Linear, Layer::Full(full)],
            taps: Taps::default(),
            image_runs: 0,
        };
        assert_eq!(Facts::default(), of(&m, false, false));
        assert!(of(&m, false, true).traced);
        m.taps.layers[0] = 1;
        m.taps.n = 1;
        assert!(of(&m, false, false).last_tapped);
        m.taps.layers[0] = 0;
        assert!(!of(&m, false, false).last_tapped);
        m.image_runs = 1;
        assert!(of(&m, false, false).images);
        m.image_runs = 0;
        assert!(!of(&m, false, false).images);
        assert!(of(&m, true, false).plain);
        // dense k and v run every row as on main; a dense q, o or MLP product is a fact
        if let Layer::Full(f) = &mut m.layers[1] {
            full = *f;
        }
        full.k = dense;
        full.v = dense;
        m.layers[1] = Layer::Full(full);
        assert!(!of(&m, false, false).dense);
        full.o = dense;
        m.layers[1] = Layer::Full(full);
        assert!(of(&m, false, false).dense);
        full.o = mlx;
        if let Mlp::Dense(d) = &mut full.mlp {
            d.down = dense;
        }
        m.layers[1] = Layer::Full(full);
        assert!(of(&m, false, false).dense);
        full.mlp = Mlp::Moe(RoutedMlp {
            fused: mlx,
            down: mlx,
            shared: None,
        });
        m.layers[1] = Layer::Full(full);
        assert!(!of(&m, false, false).dense);
        full.mlp = Mlp::Moe(RoutedMlp {
            fused: mlx,
            down: mlx,
            shared: Some(SharedMlp {
                gate_up: dense,
                down: mlx,
            }),
        });
        m.layers[1] = Layer::Full(full);
        assert!(of(&m, false, false).dense);
        m.layers[1] = Layer::Linear;
        assert!(!of(&m, false, false).last_full);
    }
}
