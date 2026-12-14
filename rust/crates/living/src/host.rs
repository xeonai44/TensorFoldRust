//! The host a living lesson drives: the model's pocket, its weights and its
//! shards -- one error type, with a view for each seam the ported modules use.
//!
//! Port of the host surface `zig/src/living/whole.zig`'s `Hooks` calls.

use crate::editor::{Codes, EditorHost};
use crate::family::Layout;
use crate::pocket::PocketHost;
use crate::pocket_load::PocketLoadHost;
use crate::pocket_save::PocketSaveHost;

/// The host a whole lesson reaches.
pub trait Host {
    /// The host's one refusal.
    type Error;

    /// The served checkpoint's layout: where pockets sit and learn, its
    /// width.
    fn layout(&self) -> Layout;

    /// Slot `layer`'s neurons into the forward, reading them.
    ///
    /// # Errors
    /// The host's refusal.
    fn pocket_read(
        &mut self,
        layer: usize,
        up: &mut [f32],
        down: &mut [f32],
    ) -> Result<usize, Self::Error>;

    /// SwiGLU: the gate and up rows read, the outputs read.
    ///
    /// # Errors
    /// The host's refusal.
    fn pocket_read_swiglu(
        &mut self,
        layer: usize,
        gate: &mut [f32],
        up: &mut [f32],
        down: &mut [f32],
    ) -> Result<usize, Self::Error>;

    /// Slot `layer`'s neurons into the forward as u.
    ///
    /// # Errors
    /// The host's refusal.
    fn pocket(
        &mut self,
        layer: u32,
        up: &[f32],
        down: &[f32],
        used: usize,
    ) -> Result<(), Self::Error>;

    /// SwiGLU as gate rows and up rows u / sharp.
    ///
    /// # Errors
    /// The host's refusal.
    fn pocket_swiglu(
        &mut self,
        layer: u32,
        gate: &[f32],
        up: &[f32],
        down: &[f32],
        used: usize,
    ) -> Result<(), Self::Error>;

    /// A save is about to write.
    fn save_begin(&mut self) {}

    /// The save wrote everything.
    fn save_finish(&mut self) {}

    /// Writes the slots' rows; returns the bytes.
    ///
    /// # Errors
    /// The host's refusal.
    fn pocket_save(
        &mut self,
        layers: &[usize],
        neurons: usize,
        up: &[f32],
        down: &[f32],
    ) -> Result<usize, Self::Error>;

    /// Writes the slots' gate and up rows; returns the bytes.
    ///
    /// # Errors
    /// The host's refusal.
    fn pocket_save_swiglu(
        &mut self,
        layers: &[usize],
        neurons: usize,
        gate: &[f32],
        up: &[f32],
        down: &[f32],
    ) -> Result<usize, Self::Error>;

    /// Layer `layer`'s codes.
    ///
    /// # Errors
    /// The host's refusal.
    fn codes(&mut self, layer: usize) -> Result<Codes<'_>, Self::Error>;

    /// Rounds the change into `fresh`; returns how many codes changed.
    ///
    /// # Errors
    /// The host's refusal.
    #[allow(clippy::too_many_arguments)]
    fn add_rounded(
        &mut self,
        fresh: &mut [u32],
        scales: &[u16],
        biases: &[u16],
        d: usize,
        w: usize,
        delta: &[f32],
        h: &[f32],
        add: f32,
    ) -> Result<usize, Self::Error>;

    /// Publishes layer `layer`.
    ///
    /// # Errors
    /// The host's refusal.
    fn commit(&mut self, layer: usize) -> Result<(), Self::Error>;
}

/// A host seen through the pocket-load seam.
pub struct LoadView<'h, H: Host>(pub &'h mut H);

impl<H: Host> PocketLoadHost for LoadView<'_, H> {
    type Error = H::Error;

    fn layout(&self) -> Layout {
        self.0.layout()
    }

    fn pocket_read(
        &mut self,
        layer: usize,
        up: &mut [f32],
        down: &mut [f32],
    ) -> Result<usize, H::Error> {
        self.0.pocket_read(layer, up, down)
    }

    fn pocket_read_swiglu(
        &mut self,
        layer: usize,
        gate: &mut [f32],
        up: &mut [f32],
        down: &mut [f32],
    ) -> Result<usize, H::Error> {
        self.0.pocket_read_swiglu(layer, gate, up, down)
    }
}

/// A host seen through the pocket-upload seam.
pub struct PocketView<'h, H: Host>(pub &'h mut H);

impl<H: Host> PocketHost for PocketView<'_, H> {
    type Error = H::Error;

    fn pocket(
        &mut self,
        layer: u32,
        up: &[f32],
        down: &[f32],
        used: usize,
    ) -> Result<(), H::Error> {
        self.0.pocket(layer, up, down, used)
    }

    fn pocket_swiglu(
        &mut self,
        layer: u32,
        gate: &[f32],
        up: &[f32],
        down: &[f32],
        used: usize,
    ) -> Result<(), H::Error> {
        self.0.pocket_swiglu(layer, gate, up, down, used)
    }
}

/// A host seen through the pocket-save seam.
pub struct SaveView<'h, H: Host>(pub &'h mut H);

impl<H: Host> PocketSaveHost for SaveView<'_, H> {
    type Error = H::Error;

    fn save_begin(&mut self) {
        self.0.save_begin();
    }

    fn save_finish(&mut self) {
        self.0.save_finish();
    }

    fn pocket_save(
        &mut self,
        layers: &[usize],
        neurons: usize,
        up: &[f32],
        down: &[f32],
    ) -> Result<usize, H::Error> {
        self.0.pocket_save(layers, neurons, up, down)
    }

    fn pocket_save_swiglu(
        &mut self,
        layers: &[usize],
        neurons: usize,
        gate: &[f32],
        up: &[f32],
        down: &[f32],
    ) -> Result<usize, H::Error> {
        self.0.pocket_save_swiglu(layers, neurons, gate, up, down)
    }
}

/// A host seen through the editor's shard seam.
pub struct EditView<'h, H: Host>(pub &'h mut H);

impl<H: Host> EditorHost for EditView<'_, H> {
    type Error = H::Error;

    fn codes(&mut self, layer: usize) -> Result<Codes<'_>, H::Error> {
        self.0.codes(layer)
    }

    #[allow(clippy::too_many_arguments)]
    fn add_rounded(
        &mut self,
        fresh: &mut [u32],
        scales: &[u16],
        biases: &[u16],
        d: usize,
        w: usize,
        delta: &[f32],
        h: &[f32],
        add: f32,
    ) -> Result<usize, H::Error> {
        self.0
            .add_rounded(fresh, scales, biases, d, w, delta, h, add)
    }

    fn commit(&mut self, layer: usize) -> Result<(), H::Error> {
        self.0.commit(layer)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Default)]
    struct Fake {
        words: Vec<u32>,
        scales: Vec<u16>,
        biases: Vec<u16>,
        committed: usize,
    }

    impl Host for Fake {
        type Error = ();

        fn layout(&self) -> Layout {
            Layout {
                hidden: 4,
                width: 2,
                layers: 3,
                ..Layout::default()
            }
        }

        fn pocket_read(
            &mut self,
            _layer: usize,
            up: &mut [f32],
            _down: &mut [f32],
        ) -> Result<usize, ()> {
            up.fill(1.0);
            Ok(2)
        }

        fn pocket_read_swiglu(
            &mut self,
            _layer: usize,
            _gate: &mut [f32],
            _up: &mut [f32],
            _down: &mut [f32],
        ) -> Result<usize, ()> {
            Ok(1)
        }

        fn pocket(
            &mut self,
            _layer: u32,
            _up: &[f32],
            _down: &[f32],
            _used: usize,
        ) -> Result<(), ()> {
            Ok(())
        }

        fn pocket_swiglu(
            &mut self,
            _layer: u32,
            _gate: &[f32],
            _up: &[f32],
            _down: &[f32],
            _used: usize,
        ) -> Result<(), ()> {
            Ok(())
        }

        fn pocket_save(
            &mut self,
            _layers: &[usize],
            _neurons: usize,
            _up: &[f32],
            _down: &[f32],
        ) -> Result<usize, ()> {
            Ok(7)
        }

        fn pocket_save_swiglu(
            &mut self,
            _layers: &[usize],
            _neurons: usize,
            _gate: &[f32],
            _up: &[f32],
            _down: &[f32],
        ) -> Result<usize, ()> {
            Ok(9)
        }

        fn codes(&mut self, _layer: usize) -> Result<Codes<'_>, ()> {
            Ok(Codes {
                words: &mut self.words,
                scales: &self.scales,
                biases: &self.biases,
            })
        }

        fn add_rounded(
            &mut self,
            fresh: &mut [u32],
            _scales: &[u16],
            _biases: &[u16],
            _d: usize,
            _w: usize,
            _delta: &[f32],
            _h: &[f32],
            _add: f32,
        ) -> Result<usize, ()> {
            fresh.fill(1);
            Ok(fresh.len())
        }

        fn commit(&mut self, _layer: usize) -> Result<(), ()> {
            self.committed += 1;
            Ok(())
        }
    }

    /// One host reached through each seam.
    #[test]
    fn the_views_forward_to_the_host() {
        let mut h = Fake {
            words: vec![0; 2],
            scales: vec![1; 2],
            biases: vec![0; 2],
            committed: 0,
        };
        let mut up = [0f32; 8];
        let mut down = [0f32; 8];
        let used = LoadView(&mut h)
            .pocket_read(0, &mut up, &mut down)
            .expect("read");
        assert_eq!(used, 2);
        assert_eq!(up, [1.0; 8]);
        PocketView(&mut h)
            .pocket(0, &up, &down, 2)
            .expect("uploaded");
        assert_eq!(
            SaveView(&mut h)
                .pocket_save(&[0], 2, &up, &down)
                .expect("saved"),
            7
        );
        EditView(&mut h).commit(0).expect("committed");
        assert_eq!(h.committed, 1);
        {
            let mut v = EditView(&mut h);
            let codes = v.codes(0).expect("codes");
            assert_eq!(codes.scales.len(), 2);
        }
        assert_eq!(PocketLoadHost::layout(&LoadView(&mut h)).layers, 3);
    }
}
