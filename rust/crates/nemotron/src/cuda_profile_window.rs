//! A calibration times the window a drafted round verifies: the pending
//! token, then drafts that all land.
//!
//! Port of `zig/src/families/nemotron/cuda_profile_window.zig` (103 lines);
//! both inline tests (`:22`, `:61`) are mirrored. Labelled adaptations: the
//! upstream `anytype` writer's methods become the safe [`Writer`] and
//! [`Session`] traits, and the second test's `rule.smoothSerial` is carried by
//! `tensorfold_lanes::cost_rule::smooth`, which retains the serial dip-repair
//! semantics; `cost_rule::measure_widths` is the port's spelling of
//! `measureWidths`. `Costs::measured(&ms, level)` matches upstream's
//! `measured(&ms, level, 16)` for this 16-row table.

use tensorfold_lanes::Error;

/// The head drafts as a round does, then rows `1..` take real text: a looping
/// head chain shares experts, times too cheap.
///
/// Upstream: `cuda_profile_window.zig:6  pub fn prepare`.
///
/// # Errors
/// The injected writer's failure.
pub fn prepare<W: Writer + ?Sized>(w: &mut W, rows: usize) -> Result<(), Error> {
    w.restore_head()?;
    if rows < 2 {
        return Ok(());
    }
    w.draft(rows - 1)?;
    w.follow(rows - 1)?;
    Ok(())
}

/// Upstream: `cuda_profile_window.zig:13  pub fn time`.
///
/// # Errors
/// The injected writer's failure.
pub fn time<W: Session + ?Sized>(w: &mut W, rows: usize) -> Result<f64, Error> {
    w.restore()?;
    prepare(w, rows)?;
    w.sync()?;
    w.start()?;
    w.verify(rows)?;
    w.elapsed()
}

/// The writer half `prepare` drives (upstream's `restoreHead`/`draft`/
/// `follow` methods on the `anytype` writer).
pub trait Writer {
    /// Restore the head's state for a fresh calibration round.
    fn restore_head(&mut self) -> Result<(), Error>;
    /// Draft `rows` tokens from the head.
    fn draft(&mut self, rows: usize) -> Result<(), Error>;
    /// Feed `rows` real text rows after the drafts.
    fn follow(&mut self, rows: usize) -> Result<(), Error>;
}

/// The full timing host (`restore`, `prepare`, `sync`, `start`, `verify`,
/// `elapsed` on upstream's `anytype` writer).
pub trait Session: Writer {
    /// Restore the decoder at the pending token.
    fn restore(&mut self) -> Result<(), Error>;
    /// Wait for queued device work.
    fn sync(&mut self) -> Result<(), Error>;
    /// Start the timer.
    fn start(&mut self) -> Result<(), Error>;
    /// Verify a `rows`-row window.
    fn verify(&mut self, rows: usize) -> Result<(), Error>;
    /// The elapsed window time in ms.
    fn elapsed(&mut self) -> Result<f64, Error>;
}

#[cfg(test)]
mod tests {
    use super::*;
    use tensorfold_core::draft_depth::Costs;
    use tensorfold_lanes::cost_rule::{AfterWidth, Timer};

    // GB10 ms by width: windows over the head's looping chain, and the median windows decoding verified
    const CHAIN: [f64; 16] = [
        9.5155, 11.7257, 13.5219, 15.3061, 17.0903, 18.2354, 19.3805, 20.5256, 21.6707, 22.8158,
        23.9609, 25.106, 26.2511, 27.0797, 27.7831, 28.13,
    ];
    const DECODING: [f64; 16] = [
        9.6113, 12.495, 14.389, 16.212, 17.975, 19.813, 21.597, 23.289, 24.878, 26.896, 27.774,
        28.584, 29.828, 31.072, 32.317, 33.561,
    ];

    /// Mirrors `cuda_profile_window.zig:22  test "cost timing starts at the
    /// pending token, without a serial advance, and its drafts are text that
    /// follows"`.
    #[test]
    fn cost_timing_starts_at_the_pending_token_without_a_serial_advance_and_its_drafts_are_text_that_follows()
     {
        struct Fake {
            pos: usize,
            prepared: bool,
            inputs: [u32; 16],
        }
        impl Default for Fake {
            fn default() -> Fake {
                Fake {
                    pos: 16,
                    prepared: false,
                    // upstream leaves `inputs` undefined; every checked slot is written by time
                    inputs: [0; 16],
                }
            }
        }
        impl Fake {
            // upstream's Fake defines `advance`; the window's timing never calls it
            #[allow(dead_code)]
            fn advance(&mut self) -> Result<(), Error> {
                self.pos += 1;
                Ok(())
            }
        }
        impl Writer for Fake {
            fn restore_head(&mut self) -> Result<(), Error> {
                self.prepared = true;
                Ok(())
            }
            fn draft(&mut self, n: usize) -> Result<(), Error> {
                for (i, slot) in self.inputs.iter_mut().enumerate().skip(1).take(n) {
                    *slot = (400 + i) as u32;
                }
                Ok(())
            }
            fn follow(&mut self, n: usize) -> Result<(), Error> {
                for (i, slot) in self.inputs.iter_mut().enumerate().skip(1).take(n) {
                    *slot = (500 + i) as u32;
                }
                Ok(())
            }
        }
        impl Session for Fake {
            fn restore(&mut self) -> Result<(), Error> {
                self.pos = 16;
                self.prepared = false;
                Ok(())
            }
            fn sync(&mut self) -> Result<(), Error> {
                Ok(())
            }
            fn start(&mut self) -> Result<(), Error> {
                Ok(())
            }
            fn verify(&mut self, _: usize) -> Result<(), Error> {
                self.inputs[0] = if self.prepared { 101 } else { 303 };
                Ok(())
            }
            fn elapsed(&mut self) -> Result<f64, Error> {
                Ok(1.0)
            }
        }
        for rows in [1usize, 4] {
            let mut fake = Fake::default();
            let _ = time(&mut fake, rows).expect("fake time succeeds");
            assert_eq!(16, fake.pos); // the decoder has not consumed its pending token yet
            assert_eq!(101, fake.inputs[0]);
            for (i, &got) in fake.inputs.iter().enumerate().take(rows).skip(1) {
                assert_eq!((500 + i) as u32, got);
            }
        }
    }

    /// Mirrors `cuda_profile_window.zig:61  test "a prose round's seventh
    /// level is priced on decoding's windows, not on the head's looping
    /// chain"`.
    #[test]
    fn a_prose_rounds_seventh_level_is_priced_on_decodings_windows_not_on_the_heads_looping_chain()
    {
        #[derive(Clone, Copy, Default)]
        struct Gpu {
            rows: usize,
            text: bool,
        }
        impl Gpu {
            fn time(&self, i: usize) -> Result<f64, Error> {
                let mut x = *self;
                crate::cuda_profile_window::time(&mut x, i + 1)
            }
        }
        impl Writer for Gpu {
            fn restore_head(&mut self) -> Result<(), Error> {
                Ok(())
            }
            fn draft(&mut self, _: usize) -> Result<(), Error> {
                Ok(())
            }
            fn follow(&mut self, _: usize) -> Result<(), Error> {
                self.text = true;
                Ok(())
            }
        }
        impl Session for Gpu {
            fn restore(&mut self) -> Result<(), Error> {
                self.text = false;
                Ok(())
            }
            fn sync(&mut self) -> Result<(), Error> {
                Ok(())
            }
            fn start(&mut self) -> Result<(), Error> {
                Ok(())
            }
            fn verify(&mut self, rows: usize) -> Result<(), Error> {
                self.rows = rows;
                Ok(())
            }
            fn elapsed(&mut self) -> Result<f64, Error> {
                Ok(if self.text { DECODING } else { CHAIN }[self.rows - 1])
            }
        }
        impl Timer for Gpu {
            fn time(&mut self, i: usize) -> Result<f64, Error> {
                Gpu::time(self, i)
            }
        }
        struct Levels;
        impl AfterWidth for Levels {
            fn after_width(&mut self, _: usize) -> Result<(), Error> {
                Ok(())
            }
        }
        let mut ms = [0f64; 17];
        let mut levels = Levels;
        let mut gpu = Gpu::default();
        tensorfold_lanes::cost_rule::measure_widths(&mut gpu, &mut levels, &mut ms[1..], false)
            .expect("measure widths");
        tensorfold_lanes::cost_rule::smooth(&mut gpu, &mut ms[1..]).expect("smooth serial");
        let mut r = crate::cuda_drafts::depth_rule(Costs::measured(&ms, 0.7108));
        for x in [[2usize, 3, 3], [4, 11, 10], [2, 2, 2], [4, 4, 3]] {
            r.done(x[0], x[1], x[2]); // rounds 0-3
        }
        let mut run: f64 = 1.0;
        for c in [0.99943f64, 0.99219, 0.76497, 0.78981, 0.99808, 0.9435] {
            run *= c; // round 4's six drafts
        }
        // priced on the looping chain's windows, level 7 looks cheap enough to draft
        assert!(!r.more(6, run));
    }
}
