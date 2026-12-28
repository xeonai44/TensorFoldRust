//! `TF_DSV41_ACCEPT_LOG=<path>`: one JSON line per draft-policy event (rank 0)
//! for draft-depth studies; off when unset.
//!
//! Port of `zig/src/families/deepseek_v41/draft/acclog.zig` (59 lines):
//! append-only JSONL event log with a lazily opened global file (behind a
//! safe `Mutex`; the host exposes an explicit `Log` handle for tests and
//! callers), `choose` and `commit` records, and exact float formatting
//! (`{:.5}`). Timestamps use host wall-clock nanoseconds in place of
//! `clock_gettime(CLOCK_MONOTONIC)`; the field is diagnostic only.

use std::fs::{File, OpenOptions};
use std::io::Write;
use std::sync::{Mutex, OnceLock};

/// One drafted slot's record in a `choose` event (`acclog.zig:38  pub const Ask`).
#[derive(Clone, Copy, Debug)]
pub struct Ask<'a> {
    pub slot: u32,
    pub start: u64,
    pub most: usize,
    pub k: usize,
    pub conf: &'a [f64],
    pub q: &'a [f64],
}

/// The host event log (upstream globals `fd`/`round`).
#[derive(Debug, Default)]
pub struct Log {
    file: Option<File>,
    round: u64,
}

impl Log {
    /// Opens `path` append/create (or stays off if it cannot be opened),
    /// mirroring `acclog.zig:13  fn on`.
    #[must_use]
    pub fn open(path: &str) -> Log {
        let file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
            .ok();
        Log { file, round: 0 }
    }

    #[must_use]
    pub fn is_on(&self) -> bool {
        self.file.is_some()
    }

    /// `acclog.zig:40  pub fn choose` (increments the round, writes one line).
    pub fn choose(
        &mut self,
        windows: usize,
        rows: u64,
        others: u64,
        asks: &[Ask<'_>],
        now_ns: u64,
    ) {
        if self.file.is_none() {
            return;
        }
        self.round += 1;
        let line = render_choose(self.round, now_ns, windows, rows, others, asks);
        if let Some(f) = self.file.as_mut() {
            let _ = f.write_all(line.as_bytes());
        }
    }

    /// `acclog.zig:53  pub fn commit` (writes one line at the current round).
    #[allow(clippy::too_many_arguments, reason = "mirrors upstream commit signature")]
    pub fn commit(
        &mut self,
        slot: u32,
        rows: u32,
        keep: usize,
        drafted: bool,
        finished: bool,
        generated: usize,
        max_new: u32,
        now_ns: u64,
    ) {
        if self.file.is_none() {
            return;
        }
        let line = render_commit(
            self.round, now_ns, slot, rows, keep, drafted, finished, generated, max_new,
        );
        if let Some(f) = self.file.as_mut() {
            let _ = f.write_all(line.as_bytes());
        }
    }
}

fn now_ns() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0)
}

/// Renders one `choose` JSONL line (`acclog.zig:40-51`).
#[must_use]
pub fn render_choose(
    round: u64,
    t: u64,
    windows: usize,
    rows: u64,
    others: u64,
    asks: &[Ask<'_>],
) -> String {
    let mut o = format!(
        "{{\"ev\":\"choose\",\"r\":{round},\"t\":{t},\"windows\":{windows},\"rows\":{rows},\"others\":{others},\"asks\":["
    );
    for (i, a) in asks.iter().enumerate() {
        if i > 0 {
            o.push(',');
        }
        o.push_str(&format!(
            "{{\"slot\":{},\"start\":{},\"most\":{},\"k\":{},\"conf\":[",
            a.slot, a.start, a.most, a.k
        ));
        for (j, v) in a.conf.iter().enumerate() {
            if j > 0 {
                o.push(',');
            }
            o.push_str(&format!("{v:.5}"));
        }
        o.push_str("],\"q\":[");
        for (j, v) in a.q.iter().enumerate() {
            if j > 0 {
                o.push(',');
            }
            o.push_str(&format!("{v:.5}"));
        }
        o.push_str("]}");
    }
    o.push_str("]}\n");
    o
}

/// Renders one `commit` JSONL line (`acclog.zig:53-57`).
#[allow(clippy::too_many_arguments, reason = "mirrors upstream commit signature")]
#[must_use]
pub fn render_commit(
    round: u64,
    t: u64,
    slot: u32,
    rows: u32,
    keep: usize,
    drafted: bool,
    finished: bool,
    generated: usize,
    max_new: u32,
) -> String {
    format!(
        "{{\"ev\":\"commit\",\"r\":{round},\"t\":{t},\"slot\":{slot},\"rows\":{rows},\"keep\":{keep},\"drafted\":{drafted},\"finished\":{finished},\"generated\":{generated},\"max_new\":{max_new}}}\n"
    )
}

fn global() -> &'static Mutex<Option<Log>> {
    static GLOBAL: OnceLock<Mutex<Option<Log>>> = OnceLock::new();
    GLOBAL.get_or_init(|| Mutex::new(None))
}

fn with_global(f: impl FnOnce(&mut Log)) {
    let mut guard = global().lock().expect("acclog lock");
    if guard.is_none() {
        let log = match std::env::var("TF_DSV41_ACCEPT_LOG") {
            Ok(path) if !path.is_empty() => Log::open(&path),
            _ => Log::default(),
        };
        *guard = Some(log);
    }
    if let Some(log) = guard.as_mut() {
        f(log);
    }
}

/// `acclog.zig:40  pub fn choose` over the lazy global log.
pub fn choose(windows: usize, rows: u64, others: u64, asks: &[Ask<'_>]) {
    let t = now_ns();
    with_global(|log| log.choose(windows, rows, others, asks, t));
}

/// `acclog.zig:53  pub fn commit` over the lazy global log.
#[allow(clippy::too_many_arguments, reason = "mirrors upstream commit signature")]
pub fn commit(
    slot: u32,
    rows: u32,
    keep: usize,
    drafted: bool,
    finished: bool,
    generated: usize,
    max_new: u32,
) {
    let t = now_ns();
    with_global(|log| {
        log.commit(slot, rows, keep, drafted, finished, generated, max_new, t);
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;

    /// Port-added: append-only choose/commit JSONL records, round increment,
    /// exact formatting, disabled log and global no-panic smoke.
    #[test]
    fn accept_log_writes_choose_and_commit_jsonl() {
        let root = std::env::temp_dir().join(format!("tf-acclog-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let path = root.join("accept.jsonl");
        let path_text = path.to_string_lossy().into_owned();

        let off = Log::open("/nonexistent-dir-xyz/accept.jsonl");
        assert!(!off.is_on());
        let mut off = off;
        off.choose(1, 2, 3, &[], 9);
        off.commit(1, 2, 3, true, false, 4, 5, 9);

        let mut log = Log::open(&path_text);
        assert!(log.is_on());
        let conf = [0.25, 1.0 / 3.0];
        let q = [0.5, 0.125];
        log.choose(
            2,
            40,
            7,
            &[
                Ask {
                    slot: 3,
                    start: 12,
                    most: 2,
                    k: 1,
                    conf: &conf,
                    q: &q,
                },
                Ask {
                    slot: 4,
                    start: 30,
                    most: 1,
                    k: 1,
                    conf: &[0.75],
                    q: &[0.875],
                },
            ],
            1234,
        );
        log.commit(3, 16, 2, true, false, 5, 64, 1235);
        log.choose(1, 1, 0, &[], 1236);
        drop(log);
        let text = std::fs::read_to_string(&path).unwrap();
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(3, lines.len());
        let l0: Value = serde_json::from_str(lines[0]).unwrap();
        assert_eq!("choose", l0["ev"]);
        assert_eq!(1, l0["r"]);
        assert_eq!(1234, l0["t"]);
        assert_eq!(2, l0["windows"]);
        assert_eq!(40, l0["rows"]);
        assert_eq!(7, l0["others"]);
        let asks = l0["asks"].as_array().unwrap();
        assert_eq!(2, asks.len());
        assert_eq!(3, asks[0]["slot"]);
        assert_eq!(12, asks[0]["start"]);
        assert_eq!(2, asks[0]["most"]);
        assert_eq!(1, asks[0]["k"]);
        // floats formatted with 5 decimals
        assert!(lines[0].contains("\"conf\":[0.25000,0.33333]"));
        assert!(lines[0].contains("\"q\":[0.50000,0.12500]"));
        assert!(lines[0].contains("\"q\":[0.87500]"));
        let l1: Value = serde_json::from_str(lines[1]).unwrap();
        assert_eq!("commit", l1["ev"]);
        assert_eq!(1, l1["r"]);
        assert_eq!(1235, l1["t"]);
        assert_eq!(3, l1["slot"]);
        assert_eq!(16, l1["rows"]);
        assert_eq!(2, l1["keep"]);
        assert_eq!(true, l1["drafted"]);
        assert_eq!(false, l1["finished"]);
        assert_eq!(5, l1["generated"]);
        assert_eq!(64, l1["max_new"]);
        let l2: Value = serde_json::from_str(lines[2]).unwrap();
        assert_eq!(2, l2["r"]);
        assert_eq!(0, l2["asks"].as_array().unwrap().len());

        // exact renderer anchors
        assert_eq!(
            "{\"ev\":\"commit\",\"r\":0,\"t\":7,\"slot\":1,\"rows\":2,\"keep\":3,\"drafted\":false,\"finished\":true,\"generated\":4,\"max_new\":5}\n",
            render_commit(0, 7, 1, 2, 3, false, true, 4, 5)
        );
        assert!(render_choose(0, 7, 0, 0, 0, &[]).ends_with("]}\n"));

        // global entry points are safe no-ops when unset (or append when env set)
        choose(0, 0, 0, &[]);
        commit(0, 0, 0, false, false, 0, 0);
        let _ = std::fs::remove_dir_all(&root);
    }
}
