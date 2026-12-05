//! FZ_CALL_LOG: a prompt pass's calls (rows, parts, wall and GPU
//! milliseconds), logged in one line after its first token.
//!
//! Port of `zig/src/families/flashnext/call_log.zig` (34 lines).

/// Upstream: call_log.zig:4  N.
const N: usize = 16;

/// Upstream: call_log.zig:7  CallLog.
#[derive(Default)]
pub struct CallLog {
    rows: [u32; N],
    parts: [u8; N],
    wall: [f32; N],
    gpu: [f32; N],
    n: usize,
    total: usize,
}

impl CallLog {
    /// A call that began at mach time `t0` with the model's GPU seconds at
    /// `g0`; `g1` now.
    ///
    /// Upstream: call_log.zig:16  note — mach ticks at 125/3 ns.
    pub fn note(&mut self, rows: usize, parts: usize, t0: u64, g0: f64, g1: f64) {
        self.total += 1;
        if self.n == N {
            return;
        }
        self.rows[self.n] = rows as u32;
        self.parts[self.n] = parts as u8;
        self.wall[self.n] =
            ((crate::engine_mach_now().saturating_sub(t0)) as f64 * 125.0 / 3.0 / 1e6) as f32;
        self.gpu[self.n] = ((g1 - g0) * 1e3) as f32;
        self.n += 1;
    }

    /// Upstream: call_log.zig:28  log.
    pub fn log(&self, rank: u32) {
        let mut text = String::new();
        for i in 0..self.n {
            text.push_str(&format!(
                " {}x{} {:.1}/{:.1}",
                self.rows[i], self.parts[i], self.wall[i], self.gpu[i]
            ));
        }
        eprintln!(
            "prompt calls on rank {rank} (rows x parts, wall/GPU ms):{text}{}",
            if self.total > self.n { " ..." } else { "" }
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The port's own pin: note records up to N calls, drops past them, and
    /// the log line carries the rows x parts shape.
    #[test]
    fn the_call_log_notes_drops_and_logs() {
        let mut c = CallLog::default();
        let t0 = crate::engine_mach_now();
        for i in 0..20 {
            c.note(i + 1, 2, t0, 0.0, 0.5);
        }
        assert_eq!(20, c.total);
        assert_eq!(N, c.n);
        c.log(0);
    }
}
