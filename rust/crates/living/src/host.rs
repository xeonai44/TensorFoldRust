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

    /// The backend trainer.
    type Trainer: crate::trainer::Trainer<Error = Self::Error>;

    /// The trainer, made once.
    ///
    /// # Errors
    /// The host's refusal.
    fn trainer(&mut self) -> Result<Self::Trainer, Self::Error>;

    /// The served model's layer count.
    fn layers(&self) -> usize;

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
    use crate::editor::Site;

    #[derive(Default)]
    struct FakeTrainer {
        probe: crate::pocket_locate::Probe,
    }

    impl crate::pocket_pack::PackedTrainer for FakeTrainer {
        type Error = ();

        fn packs(&self) -> bool {
            false
        }

        fn span_count(&self) -> usize {
            0
        }

        fn pack(&self) -> usize {
            0
        }

        fn pass(
            &mut self,
            _seqs: &[crate::train_mode::Seq<'_>],
            _mode: crate::train_mode::Mode,
            _turn: crate::lesson_route::Turn,
            _out: &mut [crate::train_mode::Result],
        ) -> Result<(), ()> {
            Ok(())
        }
    }

    impl crate::trainer::Trainer for FakeTrainer {
        fn normed(&self, _layer: usize, _row: usize) -> &[u16] {
            &[]
        }

        fn pass_spans(&self) -> &[crate::train_mode::Span] {
            &[]
        }

        fn prefixes_most(&self) -> usize {
            0
        }

        fn prefix_slots(&mut self, _n: u32) -> Result<(), ()> {
            Ok(())
        }

        fn probe(&mut self) -> &mut crate::pocket_locate::Probe {
            &mut self.probe
        }

        fn causal_logit(
            &mut self,
            _ex: &crate::lesson_examples::Example<'_>,
            _layer: Option<usize>,
            _row: usize,
        ) -> Result<f32, ()> {
            Ok(0.0)
        }

        fn config(&self) -> crate::trainer::Config {
            crate::trainer::Config::default()
        }

        fn set_nudge(&mut self, _nudge: crate::train_mode::Nudge) {}

        fn delta(&mut self) -> &mut [f32] {
            &mut []
        }

        fn push(&self) -> &[f32] {
            &[]
        }

        fn step(
            &mut self,
            _ids: &[u32],
            _start: u32,
            _mode: crate::train_mode::Mode,
            _turn: crate::lesson_route::Turn,
        ) -> Result<crate::train_mode::Result, ()> {
            Ok(crate::train_mode::Result::default())
        }

        fn residual(&self, _layer: usize, _row: usize) -> &[u16] {
            &[]
        }

        fn key(&self, _layer: usize, _row: usize) -> &[u16] {
            &[]
        }

        fn sites_first(&self) -> usize {
            0
        }

        fn sites_cap(&self) -> usize {
            1
        }

        fn site(&mut self, _layer: usize) -> Site<'_> {
            Site {
                a: &mut [],
                b: &mut [],
                in_dim: 0,
                out_dim: 0,
            }
        }

        fn attach(&mut self) {}

        fn sites_needs(&mut self) -> &mut [u32] {
            &mut []
        }

        fn sites_close(&mut self) {}

        fn tap_rows(
            &mut self,
            _ids: &[u32],
            _context: usize,
            _want: &[u32],
            _moe: &[usize],
            _out: &mut [u16],
        ) -> Result<(), ()> {
            Ok(())
        }
    }

    #[derive(Default)]
    struct Fake {
        words: Vec<u32>,
        scales: Vec<u16>,
        biases: Vec<u16>,
        committed: usize,
    }

    impl Host for Fake {
        type Error = ();

        type Trainer = FakeTrainer;

        fn trainer(&mut self) -> Result<FakeTrainer, ()> {
            Ok(FakeTrainer::default())
        }

        fn layers(&self) -> usize {
            3
        }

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

        // a learner makes its trainer once
        let mut l: crate::learner::Learner<FakeTrainer> = crate::learner::Learner::new();
        l.ready(&mut h).expect("ready");
        assert!(l.trainer.is_some());
        assert!(l.choice.is_some());
        assert_eq!(l.asks.len(), 5);
        assert_eq!(l.asks[0].len(), 3);
        l.ready(&mut h).expect("already ready");
    }
}
