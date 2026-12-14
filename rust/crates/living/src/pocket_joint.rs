//! Earlier facts on the open fact's subject fitted with it: MEMIT-Merge's one
//! value a subject, a fact at a time.
//!
//! Port of `zig/src/living/pocket_joint.zig` (46 lines) as a staging record
//! over the ported Pocket pieces; `putBack` follows with the host seam.

use crate::lesson_examples::Owned;
use crate::pocket::{Buffers, Key, Learned, PocketHost, Taken, key_row};

/// What the open fact shares with earlier ones.
///
/// Upstream: `pocket_joint.zig`'s `p` fields and its staging lists.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Joint {
    pub joining: bool,
    pub split: [usize; 3],
    pub subjects: Vec<u32>,
    pub learned_before: usize,
    pub retired_lessons: Vec<u32>,
    pub steady: Vec<Vec<Owned>>,
    pub replay_lessons: Vec<u32>,
    pub joint: Vec<Taken>,
    pub joint_down: Vec<f32>,
    pub joint_answers: Vec<Owned>,
}

impl Joint {
    /// The earlier subject neurons the open fact shares its subject with,
    /// their replayed answers, their outputs as now.
    ///
    /// Upstream: `pocket_joint.zig:5  pub fn find`.
    pub fn find(&mut self, learned: &[Learned], down: &[f32], neurons: usize, d: usize) {
        self.joint.clear();
        self.joint_down.clear();
        self.joint_answers.clear();
        if !self.joining || self.split[1] == 0 || self.subjects.is_empty() {
            return;
        }
        let mut group: Vec<u32> = Vec::new();
        for e in &learned[..self.learned_before] {
            if e.key != Key::Subject || !self.subjects.contains(&e.subject) {
                continue;
            }
            if self.retired_lessons.contains(&e.lesson) {
                continue;
            }
            if !group.contains(&e.lesson) {
                group.push(e.lesson);
            }
        }
        let replay: &[Owned] = if self.steady.len() > 2 {
            &self.steady[2]
        } else {
            &[]
        };
        for (i, ex) in replay.iter().enumerate() {
            if i >= self.replay_lessons.len() || !group.contains(&self.replay_lessons[i]) {
                continue;
            }
            let ex = ex.as_example();
            if key_row(&ex, Key::Subject).is_some() {
                self.joint_answers.push(Owned::from(&ex));
            }
        }
        // Without their answers to hold them, earlier outputs would only bend
        // to the new fact.
        if self.joint_answers.is_empty() {
            return;
        }
        for e in &learned[..self.learned_before] {
            if e.key == Key::Subject && group.contains(&e.lesson) {
                self.joint.push(Taken {
                    slot: e.slot,
                    neuron: e.neuron,
                    key: Key::Subject,
                });
                let at = (e.slot * neurons + e.neuron) * d;
                let row: Vec<f32> = down[at..at + d].to_vec();
                self.joint_down.extend_from_slice(&row);
            }
        }
        eprintln!(
            "slide pocket: {} neurons of {} earlier facts on its subject fitted with it, on {} of their answers",
            self.joint.len(),
            group.len(),
            self.joint_answers.len()
        );
    }

    /// The earlier neurons as they were before the open fact fitted them
    /// (its lesson undone).
    ///
    /// Upstream: `pocket_joint.zig:38  pub fn putBack`.
    ///
    /// # Errors
    /// The host's refusal.
    #[allow(clippy::too_many_arguments)]
    pub fn put_back<H: PocketHost>(
        &mut self,
        down: &mut [f32],
        neurons: usize,
        d: usize,
        buffers: &mut Buffers,
        host: &mut H,
        layers: &[u32],
        swiglu: bool,
        sharp: f32,
    ) -> Result<(), H::Error> {
        for (j, x) in self.joint.iter().enumerate() {
            let at = (x.slot * neurons + x.neuron) * d;
            down[at..at + d].copy_from_slice(&self.joint_down[j * d..][..d]);
            buffers.upload(host, layers[x.slot], x.slot, swiglu, sharp)?;
        }
        self.joint.clear();
        self.joint_down.clear();
        self.joint_answers.clear();
        Ok(())
    }

    /// Their outputs as the fit starts, after the open fact's (which start at
    /// zero).
    ///
    /// Upstream: `pocket_joint.zig:32  pub fn seed`.
    pub fn seed(&self, taken: usize, v_adam: &mut [f32], d: usize) {
        let k = taken;
        v_adam[k * d..][..self.joint.len() * d].copy_from_slice(&self.joint_down);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lesson_examples::Example;

    /// Upstream has no walk; this one pins the shared-subject staging, the
    /// early returns and the seed copy.
    #[test]
    fn the_joint_stages_shared_subjects() {
        let ids = [0u32; 20];
        let ex = Example {
            ids: &ids,
            start: 10,
            decide: 8,
            subject: 4,
            ..Example::default()
        };
        let learned = [
            Learned {
                slot: 0,
                neuron: 1,
                key: Key::Subject,
                start: 0,
                count: 0,
                subject: 5,
                lesson: 1,
            },
            Learned {
                slot: 0,
                neuron: 2,
                key: Key::Subject,
                start: 0,
                count: 0,
                subject: 5,
                lesson: 2,
            },
        ];
        let neurons = 3;
        let d = 2;
        let down: Vec<f32> = (0..neurons * 2 * d).map(|i| i as f32).collect();
        let base = Joint {
            joining: true,
            split: [0, 1, 0],
            subjects: vec![5],
            learned_before: 2,
            steady: vec![vec![], vec![], vec![Owned::from(&ex)]],
            replay_lessons: vec![1],
            ..Joint::default()
        };

        let mut j = base.clone();
        j.find(&learned, &down, neurons, d);
        assert_eq!(j.joint.len(), 2);
        assert_eq!(j.joint_down.len(), 2 * d);
        assert_eq!(j.joint_down[..2], down[2..4]);
        assert_eq!(j.joint_answers.len(), 1);
        let mut adam = [0f32; 8];
        j.seed(2, &mut adam, d);
        assert_eq!(adam[4..8], j.joint_down);

        let mut off = base.clone();
        off.joining = false;
        off.find(&learned, &down, neurons, d);
        assert!(off.joint.is_empty());

        let mut no_answer = base;
        no_answer.replay_lessons.clear();
        no_answer.find(&learned, &down, neurons, d);
        assert!(no_answer.joint.is_empty());
        assert!(no_answer.joint_answers.is_empty());

        #[derive(Default)]
        struct Recorder {
            calls: Vec<u32>,
        }
        impl PocketHost for Recorder {
            type Error = ();
            fn pocket(&mut self, layer: u32, _: &[f32], _: &[f32], _: usize) -> Result<(), ()> {
                self.calls.push(layer);
                Ok(())
            }
            fn pocket_swiglu(
                &mut self,
                layer: u32,
                _: &[f32],
                _: &[f32],
                _: &[f32],
                _: usize,
            ) -> Result<(), ()> {
                self.calls.push(layer);
                Ok(())
            }
        }
        let mut host = Recorder::default();
        let mut buffers = Buffers::new(2, 3, 2);
        let mut down_now = vec![0f32; neurons * 2 * d];
        let mut restore = j;
        restore
            .put_back(
                &mut down_now,
                neurons,
                d,
                &mut buffers,
                &mut host,
                &[7, 9],
                false,
                1.0,
            )
            .expect("put back");
        assert_eq!(host.calls, [7, 7]);
        assert_eq!(down_now[2..4], down[2..4]);
        assert!(restore.joint.is_empty());
        assert!(restore.joint_down.is_empty());
        assert!(restore.joint_answers.is_empty());
    }
}
