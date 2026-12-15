//! The pocket's neurons as the shards hold them, read once, at the layers the
//! family's layout learns at.
//!
//! Port of `zig/src/living/pocket_load.zig` (39 lines).

use std::fmt;

use crate::family::Family;
use crate::family::Layout;
use crate::neuron;
use crate::pocket::Buffers;

/// A step's nudges mark their layers in a u64.
///
/// Upstream: `pocket_load.zig:10  if (lay.layers > 64) return error.TooManyLayers`.
pub const MAX_LAYERS: usize = 64;

/// Why a pocket load failed.
///
/// Upstream: `pocket_load.zig`'s error set.
#[derive(Debug)]
pub enum LoadError<E> {
    /// More layers than a nudge's mask holds.
    TooManyLayers,
    /// The host's refusal.
    Host(E),
}

impl<E: fmt::Display> fmt::Display for LoadError<E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            LoadError::TooManyLayers => f.write_str("too many layers for a nudge mask"),
            LoadError::Host(e) => write!(f, "{e}"),
        }
    }
}

impl<E: std::error::Error + 'static> std::error::Error for LoadError<E> {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            LoadError::Host(e) => Some(e),
            LoadError::TooManyLayers => None,
        }
    }
}

/// The host a pocket loads its neurons from.
pub trait PocketLoadHost {
    /// The host's refusal.
    type Error;

    /// The served checkpoint's layout.
    fn layout(&self) -> Layout;

    /// Slot `layer`'s neurons into the forward, reading `up` and `down`;
    /// returns the neurons in use.
    ///
    /// # Errors
    /// The host's refusal.
    fn pocket_read(
        &mut self,
        layer: usize,
        up: &mut [f32],
        down: &mut [f32],
    ) -> Result<usize, Self::Error>;

    /// SwiGLU: `gate` and `down` read, `scratch` the up rows as handed over.
    ///
    /// # Errors
    /// The host's refusal.
    fn pocket_read_swiglu(
        &mut self,
        layer: usize,
        gate: &mut [f32],
        scratch: &mut [f32],
        down: &mut [f32],
    ) -> Result<usize, Self::Error>;
}

/// Reads the layout's learned layers' neurons into `p`, once (a second call
/// with slots already loaded does nothing); a failure clears what it wrote.
///
/// Upstream: `pocket_load.zig:5  pub fn load`.
///
/// # Errors
/// More than [`MAX_LAYERS`] layers, or the host's refusal.
pub fn load<H: PocketLoadHost>(
    p: &mut Buffers,
    host: &mut H,
    family: &Family,
) -> Result<(), LoadError<H::Error>> {
    // the family fixes a pocket's width, as Zig's `Pocket(T, F)` type does
    p.neurons = family.neurons;
    if !p.moe.is_empty() {
        return Ok(());
    }
    let lay = host.layout();
    if lay.layers > MAX_LAYERS {
        return Err(LoadError::TooManyLayers);
    }
    let result = load_inner(p, host, family, lay);
    if result.is_err() {
        p.moe.clear();
        p.up.clear();
        p.down.clear();
        p.gate.clear();
        p.scratch.clear();
        p.used.clear();
        p.hidden = 0;
        p.layers = 0;
    }
    result
}

fn load_inner<H: PocketLoadHost>(
    p: &mut Buffers,
    host: &mut H,
    family: &Family,
    lay: Layout,
) -> Result<(), LoadError<H::Error>> {
    p.hidden = lay.hidden;
    p.layers = lay.layers;
    for l in 0..lay.layers {
        if lay.learn.is_set(l) {
            p.moe.push(l);
        }
    }
    let n = p.neurons * lay.hidden;
    let slots = p.moe.len();
    p.up.resize(slots * n, 0.0);
    p.down.resize(slots * n, 0.0);
    p.used.resize(slots, 0);
    if family.neuron.inputs() == 2 {
        p.gate.resize(slots * n, 0.0);
        p.scratch.resize(n, 0.0);
    }
    for j in 0..slots {
        let l = p.moe[j];
        if family.neuron.inputs() == 2 {
            let used = host
                .pocket_read_swiglu(
                    l,
                    &mut p.gate[j * n..][..n],
                    &mut p.scratch[..n],
                    &mut p.down[j * n..][..n],
                )
                .map_err(LoadError::Host)?;
            p.used[j] = used;
            neuron::from_up(family.neuron.sharp, &p.scratch[..n], &mut p.up[j * n..][..n]);
        } else {
            p.used[j] = host
                .pocket_read(l, &mut p.up[j * n..][..n], &mut p.down[j * n..][..n])
                .map_err(LoadError::Host)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::families;
    use crate::family::Layers;

    #[derive(Default)]
    struct Host {
        reads: Vec<usize>,
    }

    impl PocketLoadHost for Host {
        type Error = ();

        fn layout(&self) -> Layout {
            let mut learn = Layers::empty();
            learn.set(1);
            learn.set(3);
            Layout {
                hidden: 2,
                width: 3,
                layers: 4,
                widen: learn,
                learn,
            }
        }

        fn pocket_read(
            &mut self,
            layer: usize,
            up: &mut [f32],
            down: &mut [f32],
        ) -> Result<usize, ()> {
            self.reads.push(layer);
            up.fill(4.0);
            down.fill(5.0);
            Ok(2)
        }

        fn pocket_read_swiglu(
            &mut self,
            layer: usize,
            gate: &mut [f32],
            scratch: &mut [f32],
            down: &mut [f32],
        ) -> Result<usize, ()> {
            self.reads.push(layer);
            gate.fill(6.0);
            scratch.fill(3.0);
            down.fill(7.0);
            Ok(1)
        }
    }

    /// Upstream has no walk; this one pins the layout walk, the SwiGLU up
    /// recovery, idempotence and the layer refusal.
    #[test]
    fn the_learned_layers_are_read_once() {
        let mut p = Buffers::new(2, 3, 0);
        let mut host = Host::default();
        load(&mut p, &mut host, &families::QWEN4_EXP).expect("loaded");
        assert_eq!(host.reads, [1, 3]);
        assert_eq!(p.moe, [1, 3]);
        assert_eq!(p.hidden, 2);
        assert_eq!(p.layers, 4);
        assert_eq!(p.used, [1, 1]);
        // the up row is sharp times the handed-over scratch
        assert_eq!(&p.up[..6], &[48.0f32; 6][..]);
        assert_eq!(&p.down[..6], &[7.0f32; 6][..]);
        assert_eq!(&p.gate[..6], &[6.0f32; 6][..]);
        // a second load leaves the slots alone
        load(&mut p, &mut host, &families::QWEN4_EXP).expect("already loaded");
        assert_eq!(host.reads, [1, 3]);

        struct Wide;
        impl PocketLoadHost for Wide {
            type Error = ();
            fn layout(&self) -> Layout {
                Layout {
                    layers: 65,
                    ..Layout::default()
                }
            }
            fn pocket_read(&mut self, _: usize, _: &mut [f32], _: &mut [f32]) -> Result<usize, ()> {
                Ok(0)
            }
            fn pocket_read_swiglu(
                &mut self,
                _: usize,
                _: &mut [f32],
                _: &mut [f32],
                _: &mut [f32],
            ) -> Result<usize, ()> {
                Ok(0)
            }
        }
        let mut p = Buffers::new(2, 3, 0);
        assert!(matches!(
            load(&mut p, &mut Wide, &families::QWEN4_EXP),
            Err(LoadError::TooManyLayers)
        ));
        assert!(p.moe.is_empty());
    }
}
