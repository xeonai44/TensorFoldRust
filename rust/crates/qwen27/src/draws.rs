//! A sampled window's rows drawn on host threads: each row's own keyed draw,
//! and the walk's first failing row.
//!
//! Port of `zig/src/native/qwen27_draws.zig` (137 lines), walked by
//! `zig/src/qwen27_draws_test.zig` (69 lines). Labelled adaptations: upstream
//! imports `families/qwen3_5/draw.zig`; this crate cannot depend on
//! `tensorfold-qwen35` (which depends on qwen27), so [`draw_row`] wraps
//! `tensorfold_lanes::sampling_row::draw` under the same Qwen error names.
//! `Rows.out` is a `Mutex<&mut [u32]>` (row writes one slot while other worker
//! threads write other slots; safe interior mutability replaces upstream's
//! shared slice copy). `each` returns [`EachError::Row`] for the lowest
//! failing row, mirroring upstream's `anyerror`.

use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use tensorfold_engine::Sampling;

/// Threads that draw one window's rows, the caller's included
/// (`qwen27_draws.zig:5 threads`).
pub const THREADS: usize = 4;
/// Rows one call takes at most: a window's (`qwen27_draws.zig:7 max_rows`).
pub const MAX_ROWS: usize = 64;

/// Qwen's draw refusals (`draw.zig:11` via `sampling_row`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DrawError {
    NonfiniteQwenLogits,
    NoAllowedQwenToken,
    BadSampling,
}

impl std::fmt::Display for DrawError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            DrawError::NonfiniteQwenLogits => "NonfiniteQwenLogits",
            DrawError::NoAllowedQwenToken => "NoAllowedQwenToken",
            DrawError::BadSampling => "BadSampling",
        })
    }
}

impl std::error::Error for DrawError {}

/// One row's host draw over bf16 logits (`draw.zig:11 draw`).
///
/// # Errors
/// [`DrawError::NonfiniteQwenLogits`], [`DrawError::NoAllowedQwenToken`] or
/// [`DrawError::BadSampling`].
pub fn draw_row(
    logits: &[u16],
    settings: Option<Sampling>,
    position: u64,
    mask: &[u32],
) -> Result<u32, DrawError> {
    let sampled = settings.map(|s| tensorfold_lanes::sampling::Sampling {
        seed: s.seed,
        temperature: s.temperature,
        top_k: s.top_k,
        top_p: s.top_p,
        min_p: s.min_p,
    });
    tensorfold_lanes::sampling_row::draw(logits, sampled, position, mask).map_err(|e| match e {
        tensorfold_lanes::sampling_row::Error::NonfiniteLogits => DrawError::NonfiniteQwenLogits,
        tensorfold_lanes::sampling_row::Error::NoAllowedToken => DrawError::NoAllowedQwenToken,
        tensorfold_lanes::sampling_row::Error::Sampling(_) => DrawError::BadSampling,
    })
}

/// Why [`each`] refused (upstream's `TooManyDrawRows` and the lowest row's
/// error).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EachError<E> {
    TooManyDrawRows,
    Row(E),
}

/// `job.row(i)` for every row in `[0, rows)` on up to [`THREADS`] threads;
/// the lowest failing row's error, as a walk (`qwen27_draws.zig:11 each`).
///
/// # Errors
/// [`EachError::TooManyDrawRows`] past [`MAX_ROWS`], else the lowest failing
/// row's error.
pub fn each<E: Send>(
    rows: usize,
    job: impl Fn(usize) -> Result<(), E> + Sync,
) -> Result<(), EachError<E>> {
    if rows > MAX_ROWS {
        return Err(EachError::TooManyDrawRows);
    }
    let next = AtomicUsize::new(0);
    let errors = Mutex::new((0..rows).map(|_| None).collect::<Vec<Option<E>>>());
    let run = |job: &(dyn Fn(usize) -> Result<(), E> + Sync)| {
        loop {
            let i = next.fetch_add(1, Ordering::Relaxed);
            if i >= rows {
                return;
            }
            if let Err(err) = job(i) {
                errors.lock().unwrap()[i] = Some(err);
            }
        }
    };
    let wanted = THREADS.min(rows).saturating_sub(1);
    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(wanted);
        for _ in 0..wanted {
            // a helper that cannot start leaves its rows to the others
            if let Ok(handle) = std::thread::Builder::new()
                .stack_size(1 << 20)
                .spawn_scoped(scope, || run(&job))
            {
                handles.push(handle);
            }
        }
        run(&job);
        for handle in handles {
            let _ = handle.join();
        }
    });
    if let Some(err) = errors.into_inner().unwrap().into_iter().flatten().next() {
        return Err(EachError::Row(err));
    }
    Ok(())
}

/// What a penalized row takes from a copy of its logits first
/// (`qwen27_draws.zig:32 Lower`).
pub struct Lower<'a> {
    pub apply: &'a (dyn Fn(u32, &mut [u16]) + Sync),
}

/// A window's logits rows, each drawn by [`draw_row`] at its own position
/// with its own mask, into its own `out` slot (`qwen27_draws.zig:35 Rows`).
pub struct Rows<'a> {
    pub words: &'a [u16],
    pub vocab: usize,
    pub width: usize,
    pub sampling: Option<Sampling>,
    pub positions: &'a [u64],
    out: Mutex<&'a mut [u32]>,
    pub masks: &'a [u32],
    pub pens: Option<Lower<'a>>,
    pub row0: usize,
}

impl<'a> Rows<'a> {
    /// Build the row job over `out` and the window's inputs.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        words: &'a [u16],
        vocab: usize,
        width: usize,
        sampling: Option<Sampling>,
        positions: &'a [u64],
        out: &'a mut [u32],
        masks: &'a [u32],
        pens: Option<Lower<'a>>,
        row0: usize,
    ) -> Rows<'a> {
        Rows {
            words,
            vocab,
            width,
            sampling,
            positions,
            out: Mutex::new(out),
            masks,
            pens,
            row0,
        }
    }

    /// Draw row `i` into its output slot.
    ///
    /// # Errors
    /// [`DrawError`] from the row's draw.
    pub fn row(&self, i: usize) -> Result<(), DrawError> {
        let mask = if self.masks.is_empty() {
            &[][..]
        } else {
            &self.masks[i * self.width..][..self.width]
        };
        let words = &self.words[i * self.vocab..][..self.vocab];
        let token = if let Some(p) = self.pens.as_ref() {
            let mut lowered = words.to_vec(); // the shared frame's row stays the forward's
            (p.apply)((self.row0 + i) as u32, &mut lowered);
            draw_row(&lowered, self.sampling, self.positions[i], mask)?
        } else {
            draw_row(words, self.sampling, self.positions[i], mask)?
        };
        self.out.lock().unwrap()[i] = token;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Squares {
        out: Mutex<Vec<u64>>,
        fail: Vec<bool>,
    }

    impl Squares {
        fn row(&self, i: usize) -> Result<(), &'static str> {
            if self.fail[i] {
                return Err(if i % 2 == 0 { "EvenRow" } else { "OddRow" });
            }
            self.out.lock().unwrap()[i] = (i * i) as u64;
            Ok(())
        }
    }

    /// Mirrors `qwen27_draws.zig:99`: every row is drawn once, at any count
    /// up to a window.
    #[test]
    fn every_row_is_drawn_once_at_any_count_up_to_a_window() {
        for rows in [0usize, 1, 2, 3, 5, 16, 17, MAX_ROWS] {
            let squares = Squares {
                out: Mutex::new(vec![u64::MAX; MAX_ROWS]),
                fail: vec![false; MAX_ROWS],
            };
            each(rows, |i| squares.row(i)).unwrap();
            let out = squares.out.lock().unwrap();
            for (i, &v) in out[..rows].iter().enumerate() {
                assert_eq!(v, (i * i) as u64);
            }
            for &v in &out[rows..] {
                assert_eq!(v, u64::MAX);
            }
        }
    }

    /// Mirrors `qwen27_draws.zig:114`: the lowest failing row's error, as the
    /// sequential walk returns (adapted to [`EachError`]).
    #[test]
    fn the_lowest_failing_rows_error_is_returned_as_the_sequential_walk() {
        let mut squares = Squares {
            out: Mutex::new(vec![0; 16]),
            fail: vec![false; 16],
        };
        squares.fail[11] = true;
        squares.fail[6] = true;
        squares.fail[3] = true;
        assert_eq!(each(16, |i| squares.row(i)), Err(EachError::Row("OddRow")));
        squares.fail[3] = false;
        assert_eq!(each(16, |i| squares.row(i)), Err(EachError::Row("EvenRow")));
        assert_eq!(
            each(MAX_ROWS + 1, |i| squares.row(i)),
            Err(EachError::TooManyDrawRows)
        );
    }

    const VOCAB: usize = 248_320;
    const ROWS: usize = 16;

    /// Logits that differ by row, with ties and repeated values, so each
    /// row's candidates and token are its own (`qwen27_draws_test.zig:15`).
    fn fill(words: &mut [u16]) {
        for (i, w) in words.iter_mut().enumerate() {
            let r = i / VOCAB;
            let x: f32 = (((i * (37 + 2 * r) + r * 11) % 509) as f32) / 16.0 - 12.0;
            *w = (x.to_bits() >> 16) as u16;
        }
    }

    fn width() -> usize {
        VOCAB.div_ceil(32)
    }

    fn expect_same(words: &[u16], sampling: Option<Sampling>, masks: &[u32]) {
        let positions: Vec<u64> = (0..ROWS).map(|i| 4096 + 7 * i as u64).collect();
        let mut walked = vec![0u32; ROWS];
        let mut threaded = vec![0u32; ROWS];
        {
            let walk = Rows::new(
                words,
                VOCAB,
                width(),
                sampling,
                &positions,
                &mut walked,
                masks,
                None,
                0,
            );
            for i in 0..ROWS {
                walk.row(i).unwrap();
            }
            for i in 0..ROWS {
                let mask = if masks.is_empty() {
                    &[][..]
                } else {
                    &masks[i * width()..][..width()]
                };
                assert_eq!(
                    draw_row(&words[i * VOCAB..][..VOCAB], sampling, positions[i], mask).unwrap(),
                    walked[i]
                );
            }
        }
        for _ in 0..8 {
            threaded.fill(u32::MAX);
            let job = Rows::new(
                words,
                VOCAB,
                width(),
                sampling,
                &positions,
                &mut threaded,
                masks,
                None,
                0,
            );
            each(ROWS, |i| {
                job.row(i).map_err(|e| match e {
                    DrawError::NonfiniteQwenLogits => 0u8,
                    DrawError::NoAllowedQwenToken => 1,
                    DrawError::BadSampling => 2,
                })
            })
            .unwrap();
            assert_eq!(walked, threaded);
        }
    }

    /// Mirrors `qwen27_draws_test.zig:36`: a window's real keyed draws on
    /// threads equal the same rows drawn in order (served bounded top-k,
    /// general top_k 0 path, greedy rows, and each row's own grammar mask).
    #[test]
    fn a_windows_real_keyed_draws_on_threads_equal_the_same_rows_drawn_in_order() {
        let mut words = vec![0u16; ROWS * VOCAB];
        fill(&mut words);
        expect_same(
            &words,
            Some(Sampling {
                seed: 1234,
                top_k: 20,
                temperature: 0.6,
                top_p: 0.95,
                min_p: 0.0,
            }),
            &[],
        );
        expect_same(
            &words,
            Some(Sampling {
                seed: 99,
                top_k: 0,
                temperature: 1.0,
                top_p: 0.9,
                min_p: 0.05,
            }),
            &[],
        );
        expect_same(&words, None, &[]);
        let w = width();
        let mut masks = vec![0u32; ROWS * w];
        for (i, m) in masks.iter_mut().enumerate() {
            let mix = 0x9E37_79B9_7F4A_7C15u64.wrapping_mul((i + 1) as u64);
            *m = mix as u32;
        }
        expect_same(
            &words,
            Some(Sampling {
                seed: 5,
                top_k: 20,
                temperature: 0.8,
                top_p: 0.95,
                min_p: 0.0,
            }),
            &masks,
        );
    }

    /// Mirrors `qwen27_draws_test.zig:56`: a nonfinite row fails the threaded
    /// window as it fails the walk.
    #[test]
    fn a_nonfinite_row_fails_the_threaded_window_as_it_fails_the_walk() {
        let mut words = vec![0u16; ROWS * VOCAB];
        fill(&mut words);
        words[5 * VOCAB + 1000] = 0x7fc0;
        let positions = vec![0u64; ROWS];
        let mut out = vec![0u32; ROWS];
        let job = Rows::new(
            &words,
            VOCAB,
            width(),
            Some(Sampling {
                seed: 3,
                top_k: 20,
                temperature: 0.6,
                top_p: 0.95,
                min_p: 0.0,
            }),
            &positions,
            &mut out,
            &[],
            None,
            0,
        );
        assert_eq!(job.row(5), Err(DrawError::NonfiniteQwenLogits));
        assert_eq!(
            each(ROWS, |i| job.row(i)),
            Err(EachError::Row(DrawError::NonfiniteQwenLogits))
        );
    }

    /// Mirrors `qwen27_draws_test.zig:66` / `qwen27_draws.zig:124`: a
    /// penalized row draws from its lowered copy, and the frame's rows stay
    /// the forward's.
    #[test]
    fn a_penalized_row_draws_from_its_lowered_copy_and_the_frames_rows_stay_the_forwards() {
        let row: [u16; 4] = [0x3f80, 0x4040, 0x4000, 0]; // 1, 3, 2, 0
        let words = [
            row[0], row[1], row[2], row[3], row[0], row[1], row[2], row[3],
        ];
        let mut out = [0u32; 2];
        // Frame row 5 loses 1.5 on token 1: 0x3fc0 = 1.5 (3 - 1.5).
        let lower = |frame_row: u32, logits: &mut [u16]| {
            if frame_row == 5 {
                logits[1] = 0x3fc0;
            }
        };
        let positions = [0u64, 0];
        let job = Rows::new(
            &words,
            4,
            1,
            None,
            &positions,
            &mut out,
            &[],
            Some(Lower { apply: &lower }),
            4,
        );
        each(2, |i| job.row(i).map_err(|_| 0u8)).unwrap();
        assert_eq!(out, [1, 2]); // row 5's 1.5 falls under 2
        assert_eq!(
            words,
            [
                row[0], row[1], row[2], row[3], row[0], row[1], row[2], row[3]
            ]
        );
    }
}
