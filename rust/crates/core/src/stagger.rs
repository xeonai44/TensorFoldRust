//! Staggered prompt segments, backend-neutral: calls, segment rows, and the hook order core/ and cuda/segments.zig run.
//!
//! Port of `zig/src/core/stagger.zig` — the pure schedule, the same tests.

/// Segments one chunk can take.
pub const MAX: usize = 4;

/// Where layer i waits for the segment before: ahead of pre (it reads what
/// that one wrote, a conv tail) or of the mixer.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Wait {
    Pre,
    Mixer,
}

/// Rows of segment k when `n` rows split `parts` ways (near-equal, the
/// first ones longer).
pub fn rows(n: usize, parts: usize, k: usize) -> usize {
    n / parts + usize::from(k < n % parts)
}

/// The first row of segment k.
pub fn start(n: usize, parts: usize, k: usize) -> usize {
    k * (n / parts) + k.min(n % parts)
}

/// A call's rows and parts.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Call {
    pub rows: usize,
    pub parts: usize,
}

/// A prompt's next call: `left` rows evenly over the fewest calls of two
/// segments of up to `step`, each `min_rows` or more.
pub fn next(left: usize, step: usize, min_rows: usize) -> Call {
    let calls = 1.max(left.div_ceil(2 * step));
    let rows_ = left.div_ceil(calls);
    if rows_ < 2 * min_rows {
        return Call { rows: step.min(left), parts: 1 };
    }
    Call { rows: rows_, parts: 2 }
}

/// A prompt's next call of up to `parts` whole serial chunks of `step`
/// rows: each segment is the chunk at its place.
pub fn chunked(left: usize, step: usize, parts: usize) -> Call {
    let rows_ = left.min(parts * step);
    Call { rows: rows_, parts: 1.max(rows_.div_ceil(step)) }
}

/// Rows of segment k of a chunked call of `n` rows.
pub fn chunk_rows(n: usize, step: usize, k: usize) -> usize {
    step.min(n - k * step)
}

/// The hook order: begins; per layer, per segment in row order: pre,
/// mixer, post, k waiting on k-1's post-mixer signal.
pub fn drive(x: &mut dyn DriveHooks, n: usize, layers: usize) -> Result<(), String> {
    // k-1's hooks queue before k's (host counters move in row order; a
    // reused event's wait follows its signal)
    for k in 0..n {
        x.begin(k)?;
    }
    for i in 0..layers {
        let w = x.wait(i);
        for k in 0..n {
            if k > 0 && w == Wait::Pre {
                x.wait_for(k, i)?;
            }
            x.pre(k, i)?;
            if k > 0 && w == Wait::Mixer {
                x.wait_for(k, i)?;
            }
            x.mixer(k, i)?;
            if k + 1 < n {
                x.signal(k, i)?;
            }
            x.post(k, i)?;
        }
    }
    for k in 0..n {
        x.finish(k)?;
    }
    Ok(())
}

/// The hooks drive calls (upstream's anytype hook surface).
pub trait DriveHooks {
    fn begin(&mut self, k: usize) -> Result<(), String>;
    fn wait(&self, i: usize) -> Wait;
    fn wait_for(&mut self, k: usize, i: usize) -> Result<(), String>;
    fn signal(&mut self, k: usize, i: usize) -> Result<(), String>;
    fn pre(&mut self, k: usize, i: usize) -> Result<(), String>;
    fn mixer(&mut self, k: usize, i: usize) -> Result<(), String>;
    fn post(&mut self, k: usize, i: usize) -> Result<(), String>;
    fn finish(&mut self, k: usize) -> Result<(), String>;
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Rows, starts and calls (upstream's test).
    #[test]
    fn rows_starts_and_calls() {
        let mut at = 0;
        for k in 0..3 {
            assert_eq!(at, start(10, 3, k));
            at += rows(10, 3, k);
        }
        assert_eq!(10, at);
        assert_eq!(
            Call { rows: 13334, parts: 2 },
            next(40000, 8192, 4096) // three even calls
        );
        assert_eq!(Call { rows: 10000, parts: 2 }, next(20000, 8192, 4096));
        assert_eq!(Call { rows: 8625, parts: 2 }, next(8625, 8192, 4096));
        assert_eq!(Call { rows: 4096, parts: 1 }, next(4096, 8192, 4096));
        assert_eq!(Call { rows: 8192, parts: 1 }, next(9000, 8192, 8192));
        assert_eq!(Call { rows: 0, parts: 1 }, next(0, 8192, 4096));
        // every call of a long prompt keeps both segments at min_rows or more
        let mut left = 70001;
        while left > 0 {
            let c = next(left, 8192, 4096);
            assert!(c.rows <= 2 * 8192 && (c.parts == 1 || c.rows >= 2 * 4096));
            left -= c.rows;
        }
    }

    /// Chunked calls cut a prompt exactly where serial chunks do
    /// (upstream's test).
    #[test]
    fn chunked_calls_cut_exactly() {
        assert_eq!(Call { rows: 4096, parts: 2 }, chunked(8203, 2048, 2));
        assert_eq!(Call { rows: 11, parts: 1 }, chunked(11, 2048, 4));
        assert_eq!(Call { rows: 2059, parts: 2 }, chunked(2059, 2048, 3));
        assert_eq!(Call { rows: 2048, parts: 1 }, chunked(2048, 2048, 2));
        assert_eq!(11, chunk_rows(2059, 2048, 1));
        for len in [1usize, 2047, 2048, 2049, 8203, 32789, 70001] {
            for parts in 1..MAX + 1 {
                let mut pos = 0; // every segment is the serial chunk at its place: start on the grid, full but the last
                while pos < len {
                    let c = chunked(len - pos, 2048, parts);
                    assert!(c.parts >= 1 && c.parts <= parts && c.rows > 0);
                    let mut sum = 0;
                    for k in 0..c.parts {
                        let r = chunk_rows(c.rows, 2048, k);
                        assert!((pos + sum) % 2048 == 0 && r > 0 && r <= 2048);
                        assert!(r == 2048 || pos + sum + r == len);
                        sum += r;
                    }
                    assert_eq!(c.rows, sum);
                    pos += c.rows;
                }
                assert_eq!(len, pos);
            }
        }
    }

    /// Records each segment's steps, for the schedule test (upstream's
    /// Recorder).
    struct Recorder {
        steps: [Vec<(u8, usize)>; MAX],
        early: usize, // the layer that waits ahead of pre
    }

    impl Recorder {
        fn new(early: usize) -> Recorder {
            Recorder { steps: Default::default(), early }
        }
        fn add(&mut self, k: usize, kind: u8, i: usize) {
            self.steps[k].push((kind, i));
        }
    }

    impl DriveHooks for Recorder {
        fn begin(&mut self, k: usize) -> Result<(), String> {
            self.add(k, 0, 0);
            Ok(())
        }
        fn wait(&self, i: usize) -> Wait {
            if i == self.early { Wait::Pre } else { Wait::Mixer }
        }
        fn wait_for(&mut self, k: usize, i: usize) -> Result<(), String> {
            self.add(k, 1, i);
            Ok(())
        }
        fn signal(&mut self, k: usize, i: usize) -> Result<(), String> {
            self.add(k, 2, i);
            Ok(())
        }
        fn pre(&mut self, k: usize, i: usize) -> Result<(), String> {
            self.add(k, 3, i);
            Ok(())
        }
        fn mixer(&mut self, k: usize, i: usize) -> Result<(), String> {
            self.add(k, 4, i);
            Ok(())
        }
        fn post(&mut self, k: usize, i: usize) -> Result<(), String> {
            self.add(k, 5, i);
            Ok(())
        }
        fn finish(&mut self, k: usize) -> Result<(), String> {
            self.add(k, 6, 0);
            Ok(())
        }
    }

    /// The schedule runs to the end on queues and keeps each layer's
    /// dependencies (upstream's test).
    #[test]
    fn the_schedule_keeps_dependencies() {
        for n in 1..MAX + 1 {
            let mut rec = Recorder::new(1);
            drive(&mut rec, n, 4).unwrap();
            // the queues: a wait for layer i passes once segment k-1
            // signalled layer i; nothing else blocks
            let mut pc = [0usize; MAX];
            let mut signalled: [Option<usize>; MAX] = Default::default();
            let mut mixed = [0usize; MAX]; // layers whose mixer has run
            let mut moved = true;
            while moved {
                moved = false;
                #[allow(clippy::needless_range_loop)] // the loop's counter IS the index it mutates
                for k in 0..n {
                    while pc[k] < rec.steps[k].len() {
                        let (kind, i) = rec.steps[k][pc[k]];
                        if kind == 1 && (signalled[k - 1].is_none() || signalled[k - 1].unwrap() < i)
                        {
                            break;
                        }
                        match kind {
                            2 => signalled[k] = Some(i),
                            4 => {
                                if k > 0 {
                                    assert!(mixed[k - 1] > i); // the segment before's mixer is done
                                }
                                mixed[k] = i + 1;
                            }
                            3 if k > 0 && i == rec.early => {
                                assert!(mixed[k - 1] > i);
                            }
                            _ => {}
                        }
                        pc[k] += 1;
                        moved = true;
                    }
                }
            }
            for (k, steps) in rec.steps.iter().enumerate().take(n) {
                assert_eq!(steps.len(), pc[k]); // no queue left waiting
            }
            for (k, steps) in rec.steps.iter().enumerate().take(n) {
                // begin, finish, three parts a layer, a wait a layer past
                // the first, a signal before the last
                let want = 2 + 3 * 4 + usize::from(k > 0) * 4 + usize::from(k + 1 < n) * 4;
                assert_eq!(want, steps.len());
            }
        }
    }
}
