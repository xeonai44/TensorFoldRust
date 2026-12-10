//! Byte-only pull progress; no repository, cache path or credential reaches
//! this writer.
//!
//! Port of `zig/src/cli/pull_progress.zig` (71 lines).

use std::io::Write;

/// A transfer's progress line.
pub struct Status<'w> {
    pub writer: &'w mut dyn Write,
    pub tty: bool,
    pub shown: bool,
}

impl Status<'_> {
    /// Writes one progress line: a 20-cell bar, the percent, the GiB done and
    /// total, the rate and the ETA (or `--`); on a terminal it stays on one
    /// line, else it ends with a newline (pull_progress.zig:7 update).
    pub fn update(&mut self, done: u64, total: u64, elapsed_ns: i128) {
        let valid_done = done.min(total);
        let filled: usize = if total == 0 {
            20
        } else {
            (u128::from(valid_done) * 20 / u128::from(total)) as usize
        };
        let mut bar = [b'-'; 20];
        bar[..filled].fill(b'#');
        let seconds = elapsed_ns.max(0) as f64 / 1e9;
        let rate = if seconds > 0.0 {
            valid_done as f64 / seconds
        } else {
            0.0
        };
        let percent: u8 = if total == 0 {
            100
        } else {
            (u128::from(valid_done) * 100 / u128::from(total)) as u8
        };
        let done_gib = valid_done as f64 / (1u64 << 30) as f64;
        let total_gib = total as f64 / (1u64 << 30) as f64;
        let prefix = if self.tty { "\r\x1b[K" } else { "" };
        let bar = std::str::from_utf8(&bar).expect("the bar is ASCII");
        if write!(
            self.writer,
            "{prefix}  [{bar}] {percent:>3}% {done_gib:.2}/{total_gib:.2} GiB, {:.1} MiB/s, ETA ",
            rate / (1u64 << 20) as f64
        )
        .is_err()
        {
            return;
        }
        if rate > 0.0 {
            let remaining = total - valid_done;
            if write!(self.writer, "{:.0}s", remaining as f64 / rate).is_err() {
                return;
            }
        } else if self.writer.write_all(b"--").is_err() {
            return;
        }
        if !self.tty && self.writer.write_all(b"\n").is_err() {
            return;
        }
        let _ = self.writer.flush();
        self.shown = true;
    }

    /// On a terminal, the line's final newline.
    pub fn finish(&mut self) {
        if self.tty && self.shown {
            let _ = self.writer.write_all(b"\n");
            let _ = self.writer.flush();
            self.shown = false;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn text(v: &[u8]) -> String {
        String::from_utf8(v.to_vec()).unwrap()
    }

    /// Upstream's first walk: a numeric status has an ETA, and terminal
    /// updates stay on one line (pull_progress.zig:35).
    #[test]
    fn the_numeric_status_has_an_eta_and_terminal_updates_stay_on_one_line() {
        let mut lines: Vec<u8> = Vec::new();
        {
            let mut status = Status {
                writer: &mut lines,
                tty: false,
                shown: false,
            };
            status.update(2 << 30, 4 << 30, 10_000_000_000);
        }
        let s = text(&lines);
        assert!(s.contains("[##########----------]  50%"), "{s}");
        assert!(s.contains("ETA 10s\n"), "{s}");
        lines.clear();
        {
            let mut status = Status {
                writer: &mut lines,
                tty: false,
                shown: false,
            };
            status.update(5 << 30, 4 << 30, 10_000_000_000);
        }
        assert!(text(&lines).contains("100% 4.00/4.00 GiB"));
        lines.clear();
        {
            let mut status = Status {
                writer: &mut lines,
                tty: true,
                shown: false,
            };
            status.update(2 << 30, 4 << 30, 10_000_000_000);
            status.update(4 << 30, 4 << 30, 20_000_000_000);
            status.finish();
        }
        let s = text(&lines);
        assert!(s.starts_with("\r\x1b[K"), "{s}");
        assert_eq!(s.matches('\n').count(), 1, "{s}");
        assert!(s.contains("ETA 0s"), "{s}");
    }

    /// Upstream's second walk: a nearly complete maximum-size transfer stays
    /// below 100 percent, and an empty total is 100 (pull_progress.zig:57).
    #[test]
    fn a_nearly_complete_transfer_stays_below_100() {
        let mut lines: Vec<u8> = Vec::new();
        let total = u64::MAX;
        {
            let mut status = Status {
                writer: &mut lines,
                tty: false,
                shown: false,
            };
            status.update(total - 1, total, 1_000_000_000);
        }
        let s = text(&lines);
        assert!(s.contains("[###################-]  99%"), "{s}");
        lines.clear();
        {
            let mut status = Status {
                writer: &mut lines,
                tty: false,
                shown: false,
            };
            status.update(0, 0, 0);
        }
        assert!(text(&lines).contains("[####################] 100%"));
    }
}
