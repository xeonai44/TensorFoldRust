//! A managed child's output reaches its log file only through the parent: read
//! from a pipe, a line at a time.
//!
//! Port of `zig/src/server/benchmark_log.zig` (431 lines).

use crate::benchmark_sse;
use std::fs::File;
use std::io::{Read, Write};
use std::os::unix::fs::FileExt;
use std::os::unix::net::UnixStream;
use std::os::unix::io::OwnedFd;
use std::sync::atomic::{AtomicBool, AtomicU16, AtomicU8, Ordering};
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::Duration;

/// A line past this length is withheld through its newline instead of waiting for more.
const HOLD_LIMIT: usize = 1 << 20;

struct State {
    /// 1: the parent asks for the held last line now; 2: it is written (an exited child's tail is then whole).
    cut: AtomicU8,
    /// Serve's port from its serving line, read before redaction and never from the file (0: not yet).
    port: AtomicU16,
    stop: AtomicBool,
    done: AtomicBool,
}

/// Upstream: `benchmark_log.zig:36  pub const Sink`.
pub struct Sink {
    child: Option<UnixStream>,
    read: Option<UnixStream>,
    log: Option<File>,
    secrets: Vec<String>,
    served: String,
    fault: (u32, usize),
    state: Arc<State>,
    thread: Option<JoinHandle<()>>,
}

impl Sink {
    /// A pipe in front of `log`; `secrets` (raw keys) are replaced wherever they or their encodings occur.
    ///
    /// Upstream: `benchmark_log.zig:54  pub fn open`.
    pub fn open(log: File, secrets: &[&str], served: &str) -> std::io::Result<Sink> {
        let (read, child) = UnixStream::pair()?;
        Ok(Sink {
            child: Some(child),
            read: Some(read),
            log: Some(log),
            secrets: secrets.iter().map(|s| (*s).to_string()).collect(),
            served: served.to_string(),
            fault: (0, 0),
            state: Arc::new(State {
                cut: AtomicU8::new(0),
                port: AtomicU16::new(0),
                stop: AtomicBool::new(false),
                done: AtomicBool::new(false),
            }),
            thread: None,
        })
    }

    /// A duplicated descriptor for the child's stdout/stderr.
    pub fn child_fd(&self) -> std::io::Result<OwnedFd> {
        let stream = self
            .child
            .as_ref()
            .ok_or_else(|| std::io::Error::other("no child pipe"))?;
        let cloned = stream.try_clone()?;
        Ok(cloned.into())
    }

    /// The child holds its end now: the parent's copy closes, so the child's exit ends the stream.
    ///
    /// Upstream: `benchmark_log.zig:71  pub fn started`.
    pub fn started(&mut self) -> std::io::Result<()> {
        self.child.take();
        let Some(read) = self.read.take() else {
            return Ok(());
        };
        let Some(log) = self.log.take() else {
            return Ok(());
        };
        let secrets = std::mem::take(&mut self.secrets);
        let served = std::mem::take(&mut self.served);
        let fault = self.fault;
        let state = self.state.clone();
        let _ = read.set_read_timeout(Some(Duration::from_millis(100)));
        let handle = std::thread::spawn(move || {
            run_sink(read, log, secrets, served, fault, state);
        });
        self.thread = Some(handle);
        Ok(())
    }

    /// Waits up to `ms` for the stream to end (the child exited and its output is written).
    ///
    /// Upstream: `benchmark_log.zig:77  pub fn settle`.
    pub fn settle(&self, ms: u32) {
        let mut waited = 0u32;
        while !self.state.done.load(Ordering::Acquire) && waited < ms {
            waited += 10;
            std::thread::sleep(Duration::from_millis(10));
        }
    }

    /// Stops reading once nothing more is ready, then closes the pipe; the log stays open for its owner.
    ///
    /// Upstream: `benchmark_log.zig:84  pub fn close`.
    pub fn close(&mut self) {
        self.state.stop.store(true, Ordering::Release);
        if let Some(handle) = self.thread.take() {
            let _ = handle.join();
        }
        self.child.take();
        self.read.take();
    }

    /// The held last line written now, checked and with a newline after it, for an exited child whose pipe stays open.
    ///
    /// Upstream: `benchmark_log.zig:101  pub fn cutHeld`.
    pub fn cut_held(&self, ms: u32) {
        if self.thread.is_none() || self.state.done.load(Ordering::Acquire) {
            return;
        }
        self.state.cut.store(1, Ordering::Release);
        let mut waited = 0u32;
        while self.state.cut.load(Ordering::Acquire) != 2
            && !self.state.done.load(Ordering::Acquire)
            && waited < ms
        {
            waited += 10;
            std::thread::sleep(Duration::from_millis(10));
        }
    }

    /// Serve's port once its serving line has gone through the pipe.
    ///
    /// Upstream: `benchmark_log.zig:114  pub fn servingPort`.
    pub fn serving_port(&self) -> Option<u16> {
        let p = self.state.port.load(Ordering::Acquire);
        if p == 0 {
            None
        } else {
            Some(p)
        }
    }
}

fn marker(secrets: &[String]) -> String {
    let refs: Vec<&str> = secrets.iter().map(String::as_str).collect();
    if tensorfold_core::credential::contains(
        tensorfold_core::credential::WITHHELD.as_bytes(),
        &refs.iter().map(|s| s.as_bytes()).collect::<Vec<_>>(),
    ) {
        String::new()
    } else {
        tensorfold_core::credential::WITHHELD.to_string()
    }
}

fn written(raw: &[u8], secrets: &[String]) -> String {
    let refs: Vec<&str> = secrets.iter().map(String::as_str).collect();
    let text = String::from_utf8_lossy(raw);
    let candidate = benchmark_sse::redact(&text, &refs);
    if tensorfold_core::credential::contains(
        candidate.as_bytes(),
        &refs.iter().map(|s| s.as_bytes()).collect::<Vec<_>>(),
    ) {
        marker(secrets)
    } else {
        candidate
    }
}

struct Writer {
    log: File,
    offset: u64,
    secrets: Vec<String>,
    broken: bool,
    writes: u32,
    fault: (u32, usize),
}

impl Writer {
    fn append(&mut self, bytes: &[u8]) {
        if bytes.is_empty() || self.broken {
            return;
        }
        self.writes += 1;
        if self.fault.0 != 0 && self.writes == self.fault.0 {
            let keep = self.fault.1.min(bytes.len());
            let _ = self.log.write_all_at(&bytes[..keep], self.offset);
            self.broken = !self.secrets.is_empty();
            return;
        }
        if self.log.write_all_at(bytes, self.offset).is_err() {
            self.broken = !self.secrets.is_empty(); // a later line written here could join this one's text into a key
            return;
        }
        self.offset += bytes.len() as u64;
    }

    fn line(&mut self, raw: &[u8], newline: bool, served: &str, state: &State) {
        if !served.is_empty() && state.port.load(Ordering::Acquire) == 0 {
            let text = String::from_utf8_lossy(raw);
            if let Some(p) = crate::benchmark_server::serving_port(&text, served) {
                state.port.store(p, Ordering::Release);
            }
        }
        if self.secrets.is_empty() {
            return; // written as it came
        }
        let text = written(raw, &self.secrets);
        self.append(text.as_bytes());
        if newline {
            self.append(b"\n");
        }
    }
}

fn run_sink(
    read: UnixStream,
    log: File,
    secrets: Vec<String>,
    served: String,
    fault: (u32, usize),
    state: Arc<State>,
) {
    let mut writer = Writer {
        log,
        offset: 0,
        secrets,
        broken: false,
        writes: 0,
        fault,
    };
    let mut held: Vec<u8> = Vec::new();
    let mut over = false;
    let mut buf = [0u8; 64 << 10];
    let mut read = read;
    loop {
        if state.cut.load(Ordering::Acquire) == 1 {
            if over {
                if !writer.secrets.is_empty() {
                    writer.append(b"\n");
                }
            } else if !held.is_empty() {
                writer.line(&held, true, &served, &state);
            }
            over = false;
            held.clear();
            state.cut.store(2, Ordering::Release);
        }
        let stopping = state.stop.load(Ordering::Acquire);
        match read.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => {
                let bytes = &buf[..n];
                if writer.secrets.is_empty() {
                    writer.append(bytes);
                }
                let mut rest = bytes;
                while !rest.is_empty() {
                    let end = rest.iter().position(|b| *b == b'\n');
                    let part = match end {
                        Some(e) => &rest[..e],
                        None => rest,
                    };
                    rest = match end {
                        Some(e) => &rest[e + 1..],
                        None => &rest[rest.len()..],
                    };
                    if !over {
                        held.extend_from_slice(part);
                        if held.len() > HOLD_LIMIT {
                            over = true;
                        }
                    }
                    if over && !held.is_empty() {
                        if !writer.secrets.is_empty() {
                            let m = marker(&writer.secrets);
                            writer.append(m.as_bytes());
                        }
                        held.clear();
                    }
                    if end.is_none() {
                        continue;
                    }
                    if over {
                        if !writer.secrets.is_empty() {
                            writer.append(b"\n");
                        }
                        over = false;
                    } else {
                        writer.line(&held, true, &served, &state);
                    }
                    held.clear();
                }
            }
            Err(e)
                if matches!(
                    e.kind(),
                    std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
                ) =>
            {
                if stopping {
                    break;
                }
            }
            Err(_) => break,
        }
    }
    // a last line without its newline is whole now: nothing can follow it
    if !over && !held.is_empty() {
        writer.line(&held, false, &served, &state);
    }
    let _ = writer.log.flush();
    state.done.store(true, Ordering::Release);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmp(tag: &str) -> std::path::PathBuf {
        crate::benchmark_receipt::test_support::tmp_dir(tag)
    }

    fn read_log(path: &std::path::Path) -> String {
        let mut file = std::fs::File::open(path).unwrap();
        let mut out = String::new();
        use std::io::Read as _;
        file.read_to_string(&mut out).unwrap();
        out
    }

    fn through(secrets: &[&str], text: &str, split: usize, served: &str) -> String {
        let root = tmp("log");
        let path = root.join("child.log");
        let log = std::fs::File::create(&path).unwrap();
        let mut s = Sink::open(log, secrets, served).unwrap();
        let writer = s.child_fd().unwrap();
        s.started().unwrap();
        {
            let mut file = std::fs::File::from(writer);
            file.write_all(&text.as_bytes()[..split]).unwrap();
            file.write_all(&text.as_bytes()[split..]).unwrap();
        }
        s.settle(5000);
        s.close();
        let out = read_log(&path);
        let _ = std::fs::remove_dir_all(&root);
        out
    }

    /// Upstream: `benchmark_log.zig:220  test "benchmark log: a key
    /// written to the child's stream reaches the file only as a replacement,
    /// at any split"`.
    #[test]
    fn benchmark_log_a_key_written_to_the_childs_stream_reaches_the_file_only_as_a_replacement_at_any_split() {
        let secret = "fixture-log-key";
        let text = "start\nkey=fixture-log-key encoded=fixture%2Dlog%2Dkey\nready\n";
        for split in 0..=text.len() {
            let got = through(&[secret], text, split, "");
            assert!(!got.contains(secret), "{split}: {got}");
            assert!(!got.contains("fixture%2Dlog"), "{split}: {got}");
            assert!(got.starts_with("start\nkey=[redacted]"), "{split}: {got}");
            assert!(got.ends_with("ready\n"), "{split}: {got}");
        }
    }

    /// Upstream: `benchmark_log.zig:246  test "benchmark log: without keys
    /// the child's bytes reach the file unchanged"`.
    #[test]
    fn benchmark_log_without_keys_the_childs_bytes_reach_the_file_unchanged() {
        assert_eq!(through(&[], "plain output\n", 5, ""), "plain output\n");
    }

    /// Upstream: `benchmark_log.zig:393  test "benchmark log: a quiet
    /// inherited writer releases cut and stop with the held tail intact"`.
    #[test]
    fn benchmark_log_a_quiet_inherited_writer_releases_cut_and_stop_with_the_held_tail_intact() {
        let root = tmp("log-quiet");
        let path = root.join("child.log");
        let log = std::fs::File::create(&path).unwrap();
        let served = "test";
        let first = "[tensorfold] serving test at http://127.0.0.1:1234/v1\n";
        let raw = format!("{first}error: tail-secret");
        let mut s = Sink::open(log, &["tail-secret"], served).unwrap();
        let writer = s.child_fd().unwrap();
        let keep_writer = std::fs::File::from(writer.try_clone().unwrap());
        s.started().unwrap();
        {
            let mut file = std::fs::File::from(writer);
            file.write_all(raw.as_bytes()).unwrap();
        }
        let mut waited = 0u32;
        while s.serving_port().is_none() && waited < 5000 {
            waited += 10;
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(s.serving_port().is_some());
        let started = std::time::Instant::now();
        s.cut_held(1000);
        let cut = s.state.cut.load(Ordering::Acquire);
        // keep_writer held open while cut happens; release before close
        s.close();
        drop(keep_writer);
        assert_eq!(cut, 2);
        assert!(started.elapsed().as_millis() < 4000);
        let got = read_log(&path);
        assert_eq!(got, format!("{first}error: [redacted]\n"));
        let _ = std::fs::remove_dir_all(&root);
    }
}
