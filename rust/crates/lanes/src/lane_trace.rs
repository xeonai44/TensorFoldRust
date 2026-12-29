//! TF_LANE_TRACE=`<file>`: one JSON line per lane-host action (submit, fill
//! call, decode round, completion, cancel).
//!
//! Port of `zig/src/core/lanes/lane_trace.zig` (120 lines).

use std::io::Write;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::OnceLock;

/// A line's action kind (upstream lane_trace.zig:5 Kind).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Submit,
    Fill,
    Round,
    Complete,
    Cancel,
}

impl Kind {
    fn tag(self) -> &'static str {
        match self {
            Kind::Submit => "submit",
            Kind::Fill => "fill",
            Kind::Round => "round",
            Kind::Complete => "complete",
            Kind::Cancel => "cancel",
        }
    }
}

/// One action on the awake clock: the request (round: 0), its admission
/// number (round: live streams), its prompt rows (upstream lane_trace.zig:8
/// Event).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Event {
    pub t0_ns: i128,
    pub t1_ns: i128,
    pub kind: Kind,
    pub id: u64,
    pub stream: u64,
    pub rows_from: usize,
    pub rows_to: usize,
    /// false: the call, round or completion failed (its rows: what was filled
    /// before the failure)
    pub ok: bool,
}

impl Event {
    /// A prompt call of request `id` (admission `stream`) begun now at row
    /// `from` (upstream lane_trace.zig:19 fill).
    pub fn fill(t: &Trace, id: u64, stream: u64, from: usize) -> Event {
        Event {
            t0_ns: t.now(),
            t1_ns: 0,
            kind: Kind::Fill,
            id,
            stream,
            rows_from: from,
            rows_to: 0,
            ok: true,
        }
    }

    /// A round begun now over `live` streams (upstream lane_trace.zig:24
    /// round).
    pub fn round(t: &Trace, live: usize) -> Event {
        Event {
            t0_ns: t.now(),
            t1_ns: 0,
            kind: Kind::Round,
            id: 0,
            stream: live as u64,
            rows_from: 0,
            rows_to: live,
            ok: true,
        }
    }

    /// The call failed with `filled` rows in (upstream lane_trace.zig:29
    /// failed).
    pub fn failed(&mut self, filled: usize) {
        self.ok = false;
        self.rows_to = filled;
    }

    /// A prompt-only completion begun at `t0_ns`: one line with its prompt
    /// length in both row fields and its failure mark (upstream
    /// `lane_readouts.zig:33  pub fn complete`). The port's typed readout and
    /// embedding payloads remain opaque `Feature` handles, so no host path
    /// calls this yet; the event shape is host-portable.
    pub fn complete(
        t: &Trace,
        t0_ns: i128,
        id: u64,
        stream: u64,
        prompt_len: usize,
        ok: bool,
    ) -> Event {
        Event {
            t0_ns,
            t1_ns: t.now(),
            kind: Kind::Complete,
            id,
            stream,
            rows_from: prompt_len,
            rows_to: prompt_len,
            ok,
        }
    }
}

/// The process's awake-clock origin.
fn origin() -> &'static std::time::Instant {
    static ORIGIN: OnceLock<std::time::Instant> = OnceLock::new();
    ORIGIN.get_or_init(std::time::Instant::now)
}

/// `slot`'s trace from TF_LANE_TRACE, unless one is set already (a
/// test's) (upstream lane_trace.zig:36 openInto).
pub fn open_into(slot: &mut Option<Trace>) {
    if slot.is_none() {
        *slot = Trace::from_env();
    }
}

/// `slot`'s trace dropped, if it has one (upstream lane_trace.zig:41
/// drop).
pub fn drop_trace(slot: &mut Option<Trace>) {
    if let Some(t) = slot.take() {
        t.close();
    }
}

/// The open trace; the lane host owns it from `from_env` to `close`
/// (upstream lane_trace.zig:47 Trace).
pub struct Trace {
    file: std::fs::File,
    /// a write failed: no more lines, so no line is ever partial
    broken: AtomicBool,
}

impl Trace {
    /// The file TF_LANE_TRACE names, opened once (truncated), or None when
    /// unset, empty or unopenable (upstream lane_trace.zig:54 fromEnv).
    pub fn from_env() -> Option<Trace> {
        let path = std::env::var("TF_LANE_TRACE").ok()?;
        if path.is_empty() {
            return None;
        }
        match Trace::open(&path) {
            Ok(t) => Some(t),
            Err(e) => {
                eprintln!("TF_LANE_TRACE={path}: cannot open it ({e}); no trace");
                None
            }
        }
    }

    /// The trace file created (truncated) (upstream lane_trace.zig:63
    /// open).
    pub fn open(path: &str) -> std::io::Result<Trace> {
        let file = std::fs::File::create(path)?;
        Ok(Trace {
            file,
            broken: AtomicBool::new(false),
        })
    }

    /// Close the trace (upstream lane_trace.zig:71 close; the port drops the
    /// owned file).
    pub fn close(self) {}

    /// The awake clock every line uses (upstream lane_trace.zig:77 now).
    pub fn now(&self) -> i128 {
        origin().elapsed().as_nanos() as i128
    }

    /// `e` ended now: its line written (upstream lane_trace.zig:82 end).
    pub fn end(&self, e: &mut Event) {
        e.t1_ns = self.now();
        self.line(*e);
    }

    /// `e` ended now, marked failed (upstream lane_trace.zig:87 endFailed).
    pub fn end_failed(&self, e: &mut Event) {
        e.ok = false;
        self.end(e);
    }

    /// One line in one streaming write (no lock: the OS keeps a shared offset
    /// whole); a short write stops the trace (upstream lane_trace.zig:93
    /// line).
    pub fn line(&self, e: Event) {
        if self.broken.load(Ordering::Relaxed) {
            return;
        }
        let text = format!(
            "{{\"t0_ns\":{},\"t1_ns\":{},\"kind\":\"{}\",\"id\":{},\"stream\":{},\"rows_from\":{},\"rows_to\":{},\"ok\":{}}}\n",
            e.t0_ns,
            e.t1_ns,
            e.kind.tag(),
            e.id,
            e.stream,
            e.rows_from,
            e.rows_to,
            e.ok
        );
        let mut file = &self.file;
        let n = file.write(text.as_bytes()).unwrap_or(0);
        if n == text.len() {
            return;
        }
        if !self.broken.swap(true, Ordering::Relaxed) {
            eprintln!(
                "TF_LANE_TRACE: a write gave {n} of {} bytes; the trace stops here",
                text.len()
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Mutex};

    #[test]
    fn each_event_is_one_json_line_on_the_file_in_the_order_written() {
        // upstream lane_trace.zig:103's test
        let dir = std::env::temp_dir().join(format!("tf-trace-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("trace.jsonl");
        let t = Trace::open(path.to_str().unwrap()).unwrap();
        t.line(Event {
            t0_ns: 1,
            t1_ns: 2,
            kind: Kind::Fill,
            id: 7,
            stream: 3,
            rows_from: 0,
            rows_to: 1024,
            ok: true,
        });
        t.line(Event {
            t0_ns: 3,
            t1_ns: 3,
            kind: Kind::Submit,
            id: 8,
            stream: 0,
            rows_from: 0,
            rows_to: 9,
            ok: true,
        });
        t.close();
        let text = std::fs::read_to_string(&path).unwrap();
        assert_eq!(
            text,
            "{\"t0_ns\":1,\"t1_ns\":2,\"kind\":\"fill\",\"id\":7,\"stream\":3,\"rows_from\":0,\"rows_to\":1024,\"ok\":true}\n{\"t0_ns\":3,\"t1_ns\":3,\"kind\":\"submit\",\"id\":8,\"stream\":0,\"rows_from\":0,\"rows_to\":9,\"ok\":true}\n"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Port-added: the readout completion line shape (upstream
    /// lane_readouts.zig:33): both row fields hold the prompt length and a
    /// failed completion marks `ok: false`.
    #[test]
    fn a_complete_event_carries_the_prompt_length_in_both_row_fields_and_its_outcome() {
        let dir = std::env::temp_dir().join(format!("tf-trace3-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("t.jsonl");
        let t = Trace::open(path.to_str().unwrap()).unwrap();
        let t0 = t.now();
        let ok = Event::complete(&t, t0, 9, 3, 128, true);
        assert_eq!(ok.kind, Kind::Complete);
        assert_eq!((ok.rows_from, ok.rows_to), (128, 128));
        assert!(ok.ok && ok.t1_ns >= ok.t0_ns);
        let failed = Event::complete(&t, t0, 10, 4, 64, false);
        assert!(!failed.ok);
        t.line(ok);
        t.line(failed);
        t.close();
        let text = std::fs::read_to_string(&path).unwrap();
        assert!(text.contains("\"kind\":\"complete\""), "{text}");
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(2, lines.len());
        assert!(lines[0].contains("\"id\":9") && lines[0].contains("\"stream\":3") && lines[0].contains("\"rows_from\":128") && lines[0].contains("\"rows_to\":128") && lines[0].contains("\"ok\":true"), "{text}");
        assert!(lines[1].contains("\"id\":10") && lines[1].contains("\"ok\":false"), "{text}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn an_event_ends_on_the_clock_and_can_be_marked_failed() {
        let dir = std::env::temp_dir().join(format!("tf-trace2-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let t = Trace::open(dir.join("t.jsonl").to_str().unwrap()).unwrap();
        let mut e = Event::fill(&t, 1, 2, 3);
        e.failed(64);
        assert!(!e.ok);
        assert_eq!(e.rows_to, 64);
        t.end(&mut e);
        assert!(e.t1_ns >= e.t0_ns);
        let mut r = Event::round(&t, 5);
        t.end_failed(&mut r);
        assert!(!r.ok);
        t.close();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[derive(Clone, Default)]
    struct Boxed(Arc<Mutex<BoxInner>>);

    #[derive(Default)]
    struct BoxInner {
        tokens: Vec<u32>,
        done: Option<tensorfold_engine::Reason>,
    }

    impl Boxed {
        fn wait(&self) -> tensorfold_engine::Reason {
            let until = std::time::Instant::now() + std::time::Duration::from_secs(30);
            loop {
                if let Some(r) = self.0.lock().unwrap().done {
                    return r;
                }
                assert!(std::time::Instant::now() < until, "ReplyNeverFinished");
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
        }
    }

    impl tensorfold_engine::EventSink for Boxed {
        fn event(
            &mut self,
            _id: tensorfold_engine::Id,
            e: tensorfold_engine::Event<'_>,
        ) {
            let mut g = self.0.lock().unwrap();
            match e {
                tensorfold_engine::Event::Tokens(t) => g.tokens.extend_from_slice(t),
                tensorfold_engine::Event::Finished(f) => g.done = Some(f.reason),
                _ => {}
            }
        }
    }

    /// Port-added: the host's trace logs a request's submit, prompt fill and
    /// decode round lines (upstream lane_host.zig:215, lane_host_fill.zig:210,
    /// lane_host_run.zig:87) and closes with stop.
    #[test]
    fn the_host_logs_submit_fill_and_round_events_to_its_trace() {
        use crate::backend::FixedClock;
        use crate::config::{Config, Model};
        use crate::fake::Fake;
        use crate::lane_host::LaneHost;
        use tensorfold_engine::{Engine as _, Info, Reason, Request};

        let dir = std::env::temp_dir().join(format!(
            "tf-trace-host-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("trace.jsonl");
        let trace = Trace::open(path.to_str().unwrap()).unwrap();
        let cfg: &'static Config = Box::leak(Box::new(
            Config::new(
                &Model {
                    exact_width: 8,
                    gpu_tokens: true,
                    hidden_rows: true,
                    ..Model::default()
                },
                8,
                7,
            )
            .expect("the test config"),
        ));
        let fake: &'static mut Fake = Box::leak(Box::new(Fake::new()));
        fake.stepped();
        let clock: &'static mut FixedClock = Box::leak(Box::new(FixedClock::default()));
        let core = crate::engine::Engine::init(cfg, fake, clock);
        let host = LaneHost::new(core, Info { lanes: 1, ..Info::default() })
            .with_trace(trace)
            .start();
        let prompt = &[3u32, 1, 4, 1, 5, 9][..];
        let b = Boxed::default();
        host.submit(
            7,
            Box::new(Request {
                prompt,
                max_tokens: 3,
                ..Request::default()
            }),
            Box::new(b.clone()),
        )
        .expect("the queue");
        assert_eq!(Reason::Length, b.wait());
        host.stop();
        let text = std::fs::read_to_string(&path).unwrap();
        let lines: Vec<&str> = text.lines().collect();
        assert!(lines.iter().any(|l| l.contains("\"kind\":\"submit\"")
            && l.contains("\"id\":7")
            && l.contains("\"rows_to\":6")
            && l.contains("\"ok\":true")), "{text}");
        assert!(lines.iter().any(|l| l.contains("\"kind\":\"fill\"")
            && l.contains("\"id\":7")
            && l.contains("\"ok\":true")), "{text}");
        assert!(lines.iter().any(|l| l.contains("\"kind\":\"round\"")
            && l.contains("\"ok\":true")), "{text}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Port-added: a cancel after a prompt call began writes the cancel trace
    /// line with the rows filled (upstream lane_host_end.zig:42).
    #[test]
    fn a_cancel_after_the_prompt_began_logs_a_cancel_event() {
        use crate::lane_host::LaneHost;
        use tensorfold_engine::{Engine as _, EventSink, Id, Request};

        struct Sink;
        impl EventSink for Sink {
            fn event(&mut self, _id: Id, _e: tensorfold_engine::Event<'_>) {}
        }
        let dir = std::env::temp_dir().join(format!(
            "tf-trace-cancel-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("trace.jsonl");
        let trace = Trace::open(path.to_str().unwrap()).unwrap();
        let host = Arc::new(LaneHost::test_host(1).with_trace(trace));
        let prompt = &[1u32, 2, 3, 4][..];
        host.submit(
            5,
            Box::new(Request {
                prompt,
                max_tokens: 4,
                ..Request::default()
            }),
            Box::new(Sink),
        )
        .expect("the queue");
        let job = {
            let mut shared = host.lock();
            let job = shared.queued.remove(0);
            shared.admitted.push(Arc::clone(&job));
            job
        };
        {
            let mut j = job.lock().unwrap();
            j.fill_began = true;
            j.seq = 3;
            j.stream = Some(Box::new(crate::stream::Stream::init(
                crate::stream::Spec::new("request", prompt, 4),
            )));
            j.stream
                .as_ref()
                .unwrap()
                .fill_at
                .store(2, std::sync::atomic::Ordering::Relaxed);
        }
        host.cancel(5);
        crate::lane_host_end::take_cancels(&host);
        let text = std::fs::read_to_string(&path).unwrap();
        assert!(text.contains("\"kind\":\"cancel\""), "{text}");
        assert!(text.contains("\"id\":5"), "{text}");
        assert!(text.contains("\"stream\":3"), "{text}");
        assert!(text.contains("\"rows_to\":2"), "{text}");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
