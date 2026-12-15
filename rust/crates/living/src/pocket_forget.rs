//! A fact deleted on request: its neurons' inputs zeroed, their layers
//! rounded as a save writes them, kept to put back.
//!
//! Partial port of `zig/src/living/pocket_forget.zig` (164 lines): the kept
//! snapshot and its three readers. `forget`, `cut`, `settled` and `unforget`
//! follow with the host seam.

use std::fmt;

use crate::family::Family;
use crate::pocket::{Buffers, Learned, PocketHost};
use crate::pocket_load::{self, LoadError, PocketLoadHost};

/// Why a delete failed.
///
/// Upstream: `pocket_forget.zig`'s error set.
#[derive(Debug)]
pub enum ForgetError<E> {
    /// More layers than a nudge mask holds.
    TooManyLayers,
    /// A put-back the device has not taken yet.
    PutBackNotOnDevice,
    /// A layer would round differently from what a save writes.
    LayerRoundsAgain,
    /// A row that does not match the family.
    BadPocket,
    /// The host's refusal.
    Host(E),
}

impl<E: fmt::Display> fmt::Display for ForgetError<E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ForgetError::TooManyLayers => f.write_str("too many layers"),
            ForgetError::PutBackNotOnDevice => f.write_str("put-back not on device"),
            ForgetError::LayerRoundsAgain => f.write_str("layer rounds again"),
            ForgetError::BadPocket => f.write_str("bad pocket"),
            ForgetError::Host(e) => write!(f, "{e}"),
        }
    }
}

impl<E: std::error::Error + 'static> std::error::Error for ForgetError<E> {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            ForgetError::Host(e) => Some(e),
            _ => None,
        }
    }
}

/// A host that can both load a pocket and upload it.
pub trait ForgetHost:
    PocketLoadHost<Error = <Self as PocketHost>::Error> + PocketHost
{
}

/// Anything that can load and upload a pocket is a forget host.
impl<H: PocketLoadHost<Error = <H as PocketHost>::Error> + PocketHost> ForgetHost for H {}

fn load_error<E>(e: LoadError<E>) -> ForgetError<E> {
    match e {
        LoadError::TooManyLayers => ForgetError::TooManyLayers,
        LoadError::Host(e) => ForgetError::Host(e),
    }
}

/// What the last delete changed, bit for bit as it was: whole layers'
/// neurons and counts, every neuron's record.
///
/// Upstream: `pocket_forget.zig:6  pub const Kept`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Kept {
    /// A delete not yet written by a save nor put back.
    pub held: bool,
    /// Put back in memory, but a layer's upload failed: kept until the
    /// device takes them all.
    pub stale: bool,
    /// The pocket slots it changed.
    pub slots: Vec<usize>,
    /// [slots, neurons, D]: their input weights before.
    pub up: Vec<f32>,
    /// [slots, neurons, D]: their outputs before.
    pub down: Vec<f32>,
    /// SwiGLU: [slots, neurons, D], their gate rows before.
    pub gate: Vec<f32>,
    /// [slots]: their counts before.
    pub used: Vec<usize>,
    /// The session's neuron records before.
    pub learned: Vec<Learned>,
    pub learned_before: usize,
    /// Retired lessons before.
    pub marks: usize,
}

impl Kept {
    /// Forgets the snapshot (Rust's drop frees its buffers).
    pub fn clear(&mut self) {
        self.slots.clear();
        self.up.clear();
        self.down.clear();
        self.gate.clear();
        self.used.clear();
        self.learned.clear();
        self.held = false;
        self.stale = false;
    }
}

/// Whether a delete waits to be written: a save then writes the pocket even
/// when nothing is left in it.
///
/// Upstream: `pocket_forget.zig:31  pub fn pending`.
pub fn pending(p: &crate::pocket::Buffers) -> bool {
    p.forgot.held
}

/// Whether a put-back is in memory but not yet on the device: replies are
/// refused until it lands.
///
/// Upstream: `pocket_forget.zig:37  pub fn stale`.
pub fn stale(p: &crate::pocket::Buffers) -> bool {
    p.forgot.stale
}

/// The last delete written into the shards: nothing is left to put back.
///
/// Upstream: `pocket_forget.zig:43  pub fn settle`.
pub fn settle(p: &mut crate::pocket::Buffers) {
    p.forgot.clear();
}

/// Neurons `gone` names that hold anything silenced, their layers rounded,
/// freed at the top; how many held anything.
///
/// Upstream: `pocket_forget.zig:49  pub fn forget`.
///
/// # Errors
/// A stale put-back, a layer that would round again, or the host's refusal.
pub fn forget<H: ForgetHost>(
    p: &mut Buffers,
    host: &mut H,
    family: &Family,
    gone: &[[u16; 2]],
) -> Result<usize, ForgetError<<H as PocketHost>::Error>>
where
    <H as PocketHost>::Error: fmt::Display,
{
    pocket_load::load(p, host, family).map_err(load_error)?;
    let d = p.hidden;
    // a put-back the device has not taken yet is never dropped for a new
    // delete
    if p.forgot.stale {
        return Err(ForgetError::PutBackNotOnDevice);
    }
    p.forgot.clear();
    let mut held: usize = 0;
    for g in gone {
        let Some(slot) = p.moe.iter().position(|x| *x == g[0] as usize) else {
            continue;
        };
        if g[1] as usize >= p.used[slot] || p.up_at(slot, g[1] as usize).iter().all(|v| *v == 0.0) {
            continue;
        }
        held += 1;
        if !p.forgot.slots.contains(&slot) {
            p.forgot.slots.push(slot);
        }
    }
    // a replaced fact's neurons are zero already: nothing changes, nothing
    // is kept
    if held == 0 {
        return Ok(0);
    }
    let n = p.neurons * d;
    for slot in p.forgot.slots.clone() {
        p.forgot.up.extend_from_slice(&p.up[slot * n..][..n]);
        p.forgot.down.extend_from_slice(&p.down[slot * n..][..n]);
        if family.neuron.inputs() == 2 {
            p.forgot.gate.extend_from_slice(&p.gate[slot * n..][..n]);
        }
        p.forgot.used.push(p.used[slot]);
    }
    p.forgot.learned.extend_from_slice(&p.learned);
    // a lesson at most for each record
    p.retired_lessons.reserve(p.learned.len());
    p.forgot.learned_before = p.learned_before;
    p.forgot.marks = p.retired_lessons.len();
    p.forgot.held = true;
    // a lesson begun before this delete puts back the pocket without it,
    // never what it cut
    p.snap.valid = false;
    if let Err(e) = cut(p, host, family, gone) {
        // put back whole; if the device cannot take it, that is the failure
        // to report, the snapshot kept
        if let Err(back) = unforget(p, host, family) {
            eprintln!(
                "slide pocket: a delete failed ({e}), and its put-back did not reach the device ({back})"
            );
            return Err(back);
        }
        return Err(e);
    }
    eprintln!(
        "slide pocket: {held} neurons of a deleted fact zeroed in {} layers",
        p.forgot.slots.len()
    );
    Ok(held)
}

/// The cut itself, after the snapshot: input weights zeroed, records out,
/// layers rounded, freed and uploaded.
fn cut<H: ForgetHost>(
    p: &mut Buffers,
    host: &mut H,
    family: &Family,
    gone: &[[u16; 2]],
) -> Result<(), ForgetError<<H as PocketHost>::Error>> {
    let d = p.hidden;
    let n = p.neurons * d;
    for g in gone {
        let Some(slot) = p.moe.iter().position(|x| *x == g[0] as usize) else {
            continue;
        };
        let k = g[1] as usize;
        if k >= p.used[slot] {
            continue;
        }
        // its input weights zeroed, so it never fires; its output stays, so
        // the 4-bit groups it shares keep every bit
        p.up_at_mut(slot, k).fill(0.0);
        if family.neuron.inputs() == 2 {
            p.gate_at_mut(slot, k).fill(0.0);
        }
        // its record goes, so no later fact on the neuron is refitted as
        // this one; its lesson's answers retire
        let mut i = 0;
        while i < p.learned.len() {
            let e = p.learned[i];
            if e.slot != slot || e.neuron != k {
                i += 1;
                continue;
            }
            if !p.retired_lessons.contains(&e.lesson) {
                p.retired_lessons.push(e.lesson);
            }
            p.learned.remove(i);
            if i < p.learned_before {
                p.learned_before -= 1;
            }
        }
    }
    let swiglu = family.neuron.inputs() == 2;
    for slot in p.forgot.slots.clone() {
        // the layer as its next save writes it, so the checks after this read
        // what the shards will hold
        crate::shards::round_slot(p, slot, family).map_err(|_| ForgetError::BadPocket)?;
        // a rounded layer a save would round to the same bits
        let was_up = p.up[slot * n..][..n].to_vec();
        let was_down = p.down[slot * n..][..n].to_vec();
        let was_gate = if swiglu {
            p.gate[slot * n..][..n].to_vec()
        } else {
            Vec::new()
        };
        crate::shards::round_slot(p, slot, family).map_err(|_| ForgetError::BadPocket)?;
        let again = |was: &[f32], now: &[f32]| {
            was.len() == now.len() && was.iter().zip(now).all(|(x, y)| x.to_bits() == y.to_bits())
        };
        if !again(&was_up, &p.up[slot * n..][..n])
            || !again(&was_down, &p.down[slot * n..][..n])
            || (swiglu && !again(&was_gate, &p.gate[slot * n..][..n]))
        {
            return Err(ForgetError::LayerRoundsAgain);
        }
        // neurons at the top whose input weights are zero are free; one
        // below a kept neuron stays taken
        while p.used[slot] > 0 && p.up_at(slot, p.used[slot] - 1).iter().all(|v| *v == 0.0) {
            p.used[slot] -= 1;
        }
        let layer = p.moe[slot] as u32;
        p.upload(
            host,
            layer,
            slot,
            family.neuron.inputs() == 2,
            family.neuron.sharp,
        )
        .map_err(ForgetError::Host)?;
    }
    Ok(())
}

/// The last delete undone bit for bit; a layer the device does not take
/// keeps the snapshot, and a call again retries.
///
/// Upstream: `pocket_forget.zig:132  pub fn unforget`.
///
/// # Errors
/// A put-back the device does not take, or the host's refusal while loading.
pub fn unforget<H: ForgetHost>(
    p: &mut Buffers,
    host: &mut H,
    family: &Family,
) -> Result<usize, ForgetError<<H as PocketHost>::Error>> {
    if !p.forgot.held {
        return Ok(0);
    }
    pocket_load::load(p, host, family).map_err(load_error)?;
    let n = p.neurons * p.hidden;
    // the pocket whole as it was before any layer goes to the forward, so a
    // failed upload leaves no layer half put back
    let slots = p.forgot.slots.clone();
    for (j, slot) in slots.iter().copied().enumerate() {
        p.up[slot * n..][..n].copy_from_slice(&p.forgot.up[j * n..][..n]);
        p.down[slot * n..][..n].copy_from_slice(&p.forgot.down[j * n..][..n]);
        if family.neuron.inputs() == 2 {
            p.gate[slot * n..][..n].copy_from_slice(&p.forgot.gate[j * n..][..n]);
        }
        p.used[slot] = p.forgot.used[j];
    }
    p.learned.clear();
    p.learned.extend_from_slice(&p.forgot.learned);
    p.learned_before = p.forgot.learned_before;
    p.retired_lessons.truncate(p.forgot.marks);
    let back = slots.len();
    let mut failed = false;
    for slot in &slots {
        let layer = p.moe[*slot] as u32;
        if p.upload(
            host,
            layer,
            *slot,
            family.neuron.inputs() == 2,
            family.neuron.sharp,
        )
        .is_err()
        {
            failed = true;
        }
    }
    if failed {
        p.forgot.stale = true;
        eprintln!(
            "slide pocket: a deleted fact's {back} layers are put back in memory, but not all on the device: replies are refused until they are"
        );
        return Err(ForgetError::PutBackNotOnDevice);
    }
    p.forgot.clear();
    eprintln!("slide pocket: a deleted fact's {back} layers put back as they were");
    Ok(back)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pocket::{Buffers, Key, Learned, Taken};

    /// Upstream's delete walk needs the host; this one pins the snapshot's
    /// three readers.
    #[test]
    fn the_snapshot_reads_pending_stale_and_settles() {
        let mut p = Buffers::new(2, 3, 1);
        assert!(!pending(&p));
        assert!(!stale(&p));
        p.forgot.held = true;
        p.forgot.stale = true;
        p.forgot.slots.push(0);
        p.forgot.up.push(1.0);
        p.forgot.learned.push(Learned {
            slot: 0,
            neuron: 0,
            key: Key::Reply,
            start: 0,
            count: 0,
            subject: 0,
            lesson: 0,
        });
        assert!(pending(&p));
        assert!(stale(&p));
        settle(&mut p);
        assert!(!pending(&p));
        assert!(!stale(&p));
        assert!(p.forgot.slots.is_empty());
        assert!(p.forgot.up.is_empty());
        assert!(p.forgot.learned.is_empty());
    }

    use crate::families;
    use crate::family::{Layers, Layout};
    use crate::lesson_examples::Example;
    use crate::pocket_load::PocketLoadHost;

    #[derive(Debug)]
    struct Nope;

    impl std::fmt::Display for Nope {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("nope")
        }
    }

    struct Host;

    impl PocketHost for Host {
        type Error = Nope;

        fn pocket(&mut self, _: u32, _: &[f32], _: &[f32], _: usize) -> Result<(), Nope> {
            Ok(())
        }

        fn pocket_swiglu(
            &mut self,
            _: u32,
            _: &[f32],
            _: &[f32],
            _: &[f32],
            _: usize,
        ) -> Result<(), Nope> {
            Ok(())
        }
    }

    impl PocketLoadHost for Host {
        type Error = Nope;

        fn layout(&self) -> Layout {
            let mut learn = Layers::empty();
            learn.set(0);
            Layout {
                hidden: 64,
                width: 64,
                layers: 1,
                widen: learn,
                learn,
            }
        }

        fn pocket_read(&mut self, _: usize, _: &mut [f32], _: &mut [f32]) -> Result<usize, Nope> {
            Ok(0)
        }

        fn pocket_read_swiglu(
            &mut self,
            _: usize,
            _: &mut [f32],
            _: &mut [f32],
            _: &mut [f32],
        ) -> Result<usize, Nope> {
            Ok(0)
        }
    }

    impl crate::pocket_save::PocketSaveHost for Host {
        type Error = Nope;

        fn pocket_save(
            &mut self,
            _layers: &[usize],
            _neurons: usize,
            _up: &mut [f32],
            _down: &mut [f32],
        ) -> Result<usize, Nope> {
            Ok(4096)
        }

        fn pocket_save_swiglu(
            &mut self,
            _layers: &[usize],
            _neurons: usize,
            _gate: &mut [f32],
            _up: &mut [f32],
            _down: &mut [f32],
        ) -> Result<usize, Nope> {
            Ok(8192)
        }
    }

    /// Upstream: `pocket_forget_test.zig` needs the full engine; this one
    /// pins the cut and put-back over a fake host.
    #[test]
    fn a_delete_cuts_and_puts_back() {
        let family = families::QWEN4_EXP;
        let mut p = Buffers::new(64, 64, 0);
        let mut host = Host;
        crate::pocket_load::load(&mut p, &mut host, &family).expect("loaded");
        p.up.fill(1.0);
        p.gate.fill(1.0);
        p.down.fill(1.0);
        p.used[0] = 3;
        p.learned.push(Learned {
            slot: 0,
            neuron: 0,
            key: Key::Reply,
            start: 0,
            count: 0,
            subject: 0,
            lesson: 7,
        });
        let held = forget(&mut p, &mut host, &family, &[[0, 0]]).expect("forgotten");
        assert_eq!(held, 1);
        assert!(pending(&p));
        assert!(p.up_at(0, 0).iter().all(|v| *v == 0.0));
        assert!(p.learned.is_empty());
        assert_eq!(p.retired_lessons, [7]);

        let back = unforget(&mut p, &mut host, &family).expect("put back");
        assert_eq!(back, 1);
        assert!(!pending(&p));
        assert!(p.up_at(0, 0).iter().all(|v| *v == 1.0));
        assert_eq!(p.learned.len(), 1);
        assert!(p.retired_lessons.is_empty());
        assert_eq!(p.used[0], 3);
    }

    /// An undo restores a checkpoint when there is one, else unwinds the
    /// taken neurons.
    #[test]
    fn an_undo_restores_or_unwinds() {
        let family = families::QWEN4_EXP;
        let mut p = Buffers::new(64, 64, 0);
        let mut host = Host;
        crate::pocket_load::load(&mut p, &mut host, &family).expect("loaded");
        p.up.fill(1.0);
        p.down.fill(2.0);
        p.used[0] = 2;
        p.taken.push(Taken {
            slot: 0,
            neuron: 1,
            key: Key::Reply,
        });
        p.undo(&mut host, &family).expect("undone");
        assert!(p.up_at(0, 1).iter().all(|v| *v == 0.0));
        assert_eq!(p.used[0], 1);
        assert!(p.taken.is_empty());

        // with a checkpoint the state is restored instead
        p.up.fill(1.0);
        p.used[0] = 1;
        crate::pocket_mark::mark(&mut p);
        p.up[0] = 9.0;
        p.undo(&mut host, &family).expect("restored");
        assert_eq!(p.up[0], 1.0);
        assert!(!p.restore_pending);
    }

    /// The owner's round/save wrappers run over the fake host.
    #[test]
    fn the_owner_wrappers_run() {
        let family = families::QWEN4_EXP;
        let mut p = Buffers::new(64, 64, 0);
        let mut host = Host;
        crate::pocket_load::load(&mut p, &mut host, &family).expect("loaded");
        p.used[0] = 1;
        p.round_slot(&family, 0).expect("rounded");
        p.as_written(&mut host, &family).expect("written");
        assert_eq!(p.save(&mut host, &family).expect("saved"), 8192);
    }

    /// A retire zeroes its neurons and a put-back restores them.
    #[test]
    fn a_retire_zeroes_and_puts_back() {
        let family = families::QWEN4_EXP;
        let mut p = Buffers::new(64, 64, 0);
        let mut host = Host;
        crate::pocket_load::load(&mut p, &mut host, &family).expect("loaded");
        p.up.fill(1.0);
        p.down.fill(2.0);
        p.used[0] = 3;
        p.learned.push(Learned {
            slot: 0,
            neuron: 1,
            key: Key::Reply,
            start: 0,
            count: 0,
            subject: 0,
            lesson: 7,
        });
        p.retire(&mut host, &family, &[[0, 1]]).expect("retired");
        assert_eq!(p.retired, [[0, 1]]);
        assert_eq!(p.retired_w.len(), 2 * 64);
        assert!(p.up_at(0, 1).iter().all(|v| *v == 0.0));
        assert_eq!(p.retired_lessons, [7]);
        assert!(!p.retire_pending);
        p.unretire(&mut host, &family).expect("put back");
        assert!(p.up_at(0, 1).iter().all(|v| *v == 1.0));
        assert!(p.down_at(0, 1).iter().all(|v| *v == 2.0));
        assert!(p.retired.is_empty());
        assert!(p.retired_lessons.is_empty());
    }

    /// A lesson begun: the pocket loaded, checkpointed and its split planned.
    #[test]
    fn the_lesson_begins_over_its_examples() {
        let family = families::QWEN4_EXP;
        let ids = [1u32, 2, 3, 4];
        let ex = Example {
            ids: &ids,
            start: 3,
            decide: 2,
            subject: 1,
            ..Example::default()
        };
        let mut p = Buffers::new(64, 64, 0);
        let mut host = Host;
        p.begin(
            &mut host,
            &family,
            crate::pocket::Lesson {
                answered: &[ex],
                prompts: &[],
                held: &[],
                steady: &[],
                causal: false,
            },
        )
        .expect("begun");
        assert_eq!(p.phase, crate::pocket::Phase::Read);
        assert_eq!(p.hidden, 64);
        assert_eq!(p.split, [0, 10, 0]);
        assert!(!p.locate.enabled);
        assert_eq!(p.answered.len(), 1);
        assert!(p.snap.valid);
    }

}
