//! The PDF render worker: the server's own executable, spawned fresh per
//! document, renders under limits over pipes.
//!
//! Port of `zig/src/server/pdf_worker.zig` (345 lines): the pure child-frame
//! parser, request encoder, signal/timeout reply shaping and the worker spawn
//! over a safe [`Process`] trait seam. The in-process PDFium/JPEG worker and
//! the hidden `--pdf-render-worker` entry point remain unported (they need
//! the platform FFI libraries and the server binary).

use crate::errors::{Kind, Refused};
use crate::pdf::{self, Budget, Caps, Job, Page, Selection};
use std::io::{Read, Write};

/// The hidden argument that makes tensorfold-native run only the PDF render
/// worker (`main.zig`).
pub const ARG: &str = "--pdf-render-worker";
/// The renderer failure shared by chat and OCR.
pub const FAILED: &str = "PDF rendering exceeded resource limits or failed";
/// Reply: 0, count, total, per page index, width, height, dpi, length (u32s)
/// and JPEG; 1, kind, length, message; 2.
const PAGE_HEAD: usize = 5 * 4;
/// The most page indices a selection list may send the worker.
pub const MAX_LIST: u32 = 1 << 16;

/// The parent's request on the worker's stdin, ahead of a list selection's
/// indices and the PDF bytes; same build.
///
/// Upstream: `pdf_worker.zig:24  const Request` (an extern struct: seven
/// `u64`s, seven `u32`s and four padding bytes, little-endian).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Request {
    pub remaining_ns: u64,
    pub encoded_bytes: u64,
    pub pixels_used: u64,
    pub pdf_len: u64,
    pub request_pixels: u64,
    pub request_bytes: u64,
    pub page_bytes: u64,
    pub max_images: u32,
    pub images_used: u32,
    pub pdf_pages_used: u32,
    pub sel_kind: u32,
    pub sel_n: u32,
    pub infra: u32,
    pub measure: u32,
}

impl Request {
    /// `@sizeOf(Request)`: alignment 8 pads the 84 used bytes to 88.
    pub const SIZE: usize = 88;

    /// Little-endian bytes as the Zig `extern struct` lays them out.
    pub fn to_bytes(&self) -> [u8; Self::SIZE] {
        let mut out = [0u8; Self::SIZE];
        let mut at = 0;
        for v in [
            self.remaining_ns,
            self.encoded_bytes,
            self.pixels_used,
            self.pdf_len,
            self.request_pixels,
            self.request_bytes,
            self.page_bytes,
        ] {
            out[at..at + 8].copy_from_slice(&v.to_le_bytes());
            at += 8;
        }
        for v in [
            self.max_images,
            self.images_used,
            self.pdf_pages_used,
            self.sel_kind,
            self.sel_n,
            self.infra,
            self.measure,
        ] {
            out[at..at + 4].copy_from_slice(&v.to_le_bytes());
            at += 4;
        }
        out
    }

    /// Decode the 88-byte request; None when shorter.
    pub fn from_bytes(bytes: &[u8]) -> Option<Request> {
        if bytes.len() < Self::SIZE {
            return None;
        }
        let mut at = 0;
        let mut u64s = [0u64; 7];
        for slot in &mut u64s {
            *slot = u64::from_le_bytes(bytes[at..at + 8].try_into().ok()?);
            at += 8;
        }
        let mut u32s = [0u32; 7];
        for slot in &mut u32s {
            *slot = u32::from_le_bytes(bytes[at..at + 4].try_into().ok()?);
            at += 4;
        }
        Some(Request {
            remaining_ns: u64s[0],
            encoded_bytes: u64s[1],
            pixels_used: u64s[2],
            pdf_len: u64s[3],
            request_pixels: u64s[4],
            request_bytes: u64s[5],
            page_bytes: u64s[6],
            max_images: u32s[0],
            images_used: u32s[1],
            pdf_pages_used: u32s[2],
            sel_kind: u32s[3],
            sel_n: u32s[4],
            infra: u32s[5],
            measure: u32s[6],
        })
    }
}

/// This executable and the hidden argument.
///
/// Upstream: `pdf_worker.zig:40  pub fn argv`.
pub fn argv() -> Vec<String> {
    let exe = std::env::current_exe()
        .map(|p| p.to_string_lossy().into_owned())
        .unwrap_or_else(|_| "/proc/self/exe".to_string());
    vec![exe, ARG.to_string()]
}

/// Why a render call did not produce pages: a refusal (with its `Kind`) or
/// the frame's out-of-memory marker.
///
/// Upstream: `errors.Refused = error{ Refused, OutOfMemory }`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    Refused(Refused),
    OutOfMemory,
}

fn refused(kind: Kind, message: impl Into<String>) -> Error {
    Error::Refused(Refused {
        kind,
        message: message.into(),
        code: None,
        handover_status: None,
    })
}

/// The child process's read outcome.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReadError {
    Timeout,
    Overflow,
}

/// How the child ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Term {
    Exit(i32),
    Signal(i32),
}

/// A spawned worker's pipe handle: the safe seam over raw fds, nonblocking
/// write and poll loops.
///
/// Upstream: `std.process.Child` in `pdf_worker.zig:47` / `sendAll` /
/// `readChildPipe`.
pub trait Child {
    /// Write one pipe chunk before `deadline_ns`; false on error or timeout.
    fn send(&mut self, bytes: &[u8], deadline_ns: i128) -> bool;
    /// Close stdin so the worker sees EOF.
    fn close_stdin(&mut self);
    /// Read the child's reply frame until EOF, its deadline or `max_bytes`.
    fn read_frame(
        &mut self,
        deadline_ns: i128,
        max_bytes: usize,
    ) -> Result<Vec<u8>, ReadError>;
    /// Reap the child and report how it ended.
    fn wait(&mut self) -> Result<Term, String>;
    /// Kill the child (the render guard does this on every early return).
    fn kill(&mut self);
}

/// How the worker process is spawned: the test seam for scripts and fakes.
pub trait Process: Send + Sync {
    fn spawn(&self, argv: &[String]) -> Result<Box<dyn Child>, String>;
}

/// The real process backend over `std::process::Command`.
pub struct SystemProcess;

impl Process for SystemProcess {
    fn spawn(&self, argv: &[String]) -> Result<Box<dyn Child>, String> {
        let Some((program, args)) = argv.split_first() else {
            return Err("empty argv".into());
        };
        let mut command = std::process::Command::new(program);
        command
            .args(args)
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::null());
        let mut child = command.spawn().map_err(|e| e.to_string())?;
        let stdin = child.stdin.take();
        let stdout = child.stdout.take();
        Ok(Box::new(StdChild {
            child: Some(child),
            stdin,
            stdout,
            rx: None,
            reader: None,
        }))
    }
}

struct StdChild {
    child: Option<std::process::Child>,
    stdin: Option<std::process::ChildStdin>,
    stdout: Option<std::process::ChildStdout>,
    rx: Option<std::sync::mpsc::Receiver<Result<Vec<u8>, ReadError>>>,
    reader: Option<std::thread::JoinHandle<()>>,
}

impl Child for StdChild {
    fn send(&mut self, bytes: &[u8], deadline_ns: i128) -> bool {
        if crate::clock::now_ns() >= deadline_ns {
            return false;
        }
        let Some(stdin) = self.stdin.as_mut() else {
            return false;
        };
        stdin.write_all(bytes).is_ok()
    }

    fn close_stdin(&mut self) {
        self.stdin.take();
    }

    fn read_frame(
        &mut self,
        deadline_ns: i128,
        max_bytes: usize,
    ) -> Result<Vec<u8>, ReadError> {
        if self.rx.is_none() {
            let Some(mut stdout) = self.stdout.take() else {
                return Err(ReadError::Timeout);
            };
            let (tx, rx) = std::sync::mpsc::channel();
            let handle = std::thread::spawn(move || {
                let mut out = Vec::new();
                let mut buf = [0u8; 65536];
                loop {
                    match stdout.read(&mut buf) {
                        Ok(0) => {
                            let _ = tx.send(Ok(out));
                            return;
                        }
                        Ok(n) => {
                            if out.len().saturating_add(n) > max_bytes {
                                let _ = tx.send(Err(ReadError::Overflow));
                                return;
                            }
                            out.extend_from_slice(&buf[..n]);
                        }
                        Err(_) => {
                            let _ = tx.send(Err(ReadError::Timeout));
                            return;
                        }
                    }
                }
            });
            self.reader = Some(handle);
            self.rx = Some(rx);
        }
        let left = deadline_ns - crate::clock::now_ns();
        if left <= 0 {
            return Err(ReadError::Timeout);
        }
        let timeout = std::time::Duration::from_nanos(u64::try_from(left).unwrap_or(u64::MAX));
        let rx = self.rx.as_ref().expect("started above");
        match rx.recv_timeout(timeout) {
            Ok(result) => result,
            Err(_) => Err(ReadError::Timeout),
        }
    }

    fn wait(&mut self) -> Result<Term, String> {
        let Some(mut child) = self.child.take() else {
            return Err("worker already reaped".into());
        };
        let status = child.wait().map_err(|e| e.to_string())?;
        #[cfg(unix)]
        {
            use std::os::unix::process::ExitStatusExt;
            if let Some(signal) = status.signal() {
                return Ok(Term::Signal(signal));
            }
        }
        Ok(Term::Exit(status.code().unwrap_or(0)))
    }

    fn kill(&mut self) {
        if let Some(child) = self.child.as_mut() {
            let _ = child.kill();
        }
    }
}

impl Drop for StdChild {
    fn drop(&mut self) {
        if let Some(handle) = self.reader.take() {
            let _ = handle.join();
        }
    }
}

struct ChildGuard {
    child: Option<Box<dyn Child>>,
}

impl Drop for ChildGuard {
    fn drop(&mut self) {
        if let Some(mut child) = self.child.take() {
            child.kill();
            let _ = child.wait();
        }
    }
}

/// Renders `job` in a fresh worker started from `argv`, killed at its
/// deadline; returns the document's page count.
///
/// Upstream: `pdf_worker.zig:47  pub fn render`.
pub fn render(
    process: &dyn Process,
    argv: &[String],
    job: &Job<'_>,
    budget: &mut Budget,
    out: &mut Vec<Page>,
) -> Result<u32, Error> {
    let infra = job.caps.infra;
    let list: &[u32] = match &job.sel {
        Selection::List(l) => l,
        _ => &[],
    };
    if list.len() > MAX_LIST as usize {
        return Err(refused(
            infra,
            format!("a PDF page selection may name at most {MAX_LIST} pages"),
        ));
    }
    let child = process
        .spawn(argv)
        .map_err(|_| refused(infra, "PDF rendering worker process could not be started"))?;
    let mut guard = ChildGuard { child: Some(child) };
    let left = job.deadline_ns - crate::clock::now_ns();
    let n: u32 = match &job.sel {
        Selection::AllWithin(k) | Selection::First(k) => *k,
        Selection::List(l) => l.len() as u32,
    };
    let req = Request {
        remaining_ns: u64::try_from(left.max(0)).unwrap_or(u64::MAX),
        encoded_bytes: budget.encoded_bytes as u64,
        pixels_used: budget.pixels_used,
        pdf_len: job.pdf_bytes.len() as u64,
        request_pixels: job.caps.request_pixels,
        request_bytes: job.caps.request_bytes as u64,
        page_bytes: job.caps.page_bytes as u64,
        max_images: job.caps.max_images,
        images_used: budget.images_used,
        pdf_pages_used: budget.pdf_pages_used,
        sel_kind: match job.sel {
            Selection::AllWithin(_) => 0,
            Selection::First(_) => 1,
            Selection::List(_) => 2,
        },
        sel_n: n,
        infra: kind_backing(infra),
        measure: u32::from(job.measure),
    };
    let mut list_bytes = Vec::with_capacity(list.len() * 4);
    for v in list {
        list_bytes.extend_from_slice(&v.to_le_bytes());
    }
    let frame = {
        let child = guard.child.as_mut().expect("spawned");
        let _ = child.send(&req.to_bytes(), job.deadline_ns)
            && child.send(&list_bytes, job.deadline_ns)
            && child.send(job.pdf_bytes, job.deadline_ns);
        child.close_stdin();
        match child.read_frame(
            job.deadline_ns,
            job.caps.request_bytes.saturating_add(1 << 20),
        ) {
            Ok(frame) => frame,
            Err(ReadError::Timeout) => {
                return Err(refused(infra, "PDF rendering timed out"));
            }
            Err(ReadError::Overflow) => {
                if infra == Kind::Request {
                    return Err(refused(
                        infra,
                        format!(
                            "the request's images exceed {} MB encoded",
                            job.caps.request_bytes >> 20
                        ),
                    ));
                }
                return Err(refused(infra, FAILED));
            }
        }
    };
    let term_result = guard.child.as_mut().expect("spawned").wait();
    guard.child = None;
    let term = term_result.map_err(|_| refused(infra, FAILED))?;
    reply(
        term,
        &frame,
        &job.sel,
        job.measure,
        job.caps,
        budget,
        out,
    )
}

/// A worker the kernel stopped at a limit keeps the limit message; any other
/// signal is named as a crash.
///
/// Upstream: `pdf_worker.zig:87  fn reply`.
pub fn reply(
    term: Term,
    frame: &[u8],
    sel: &Selection,
    measure: bool,
    caps: Caps,
    budget: &mut Budget,
    out: &mut Vec<Page>,
) -> Result<u32, Error> {
    if let Term::Signal(sig) = term {
        match sig {
            9 | 24 | 25 => return Err(refused(caps.infra, FAILED)), // KILL, XCPU, XFSZ
            other => {
                if let Some(name) = signal_name(other) {
                    return Err(refused(
                        caps.infra,
                        format!("the PDF render worker crashed (SIG{name})"),
                    ));
                }
                return Err(refused(
                    caps.infra,
                    format!("the PDF render worker crashed (signal {other})"),
                ));
            }
        }
    }
    parse_child_reply(frame, sel, measure, caps, budget, out)
}

fn signal_name(sig: i32) -> Option<&'static str> {
    Some(match sig {
        1 => "HUP",
        2 => "INT",
        3 => "QUIT",
        4 => "ILL",
        5 => "TRAP",
        6 => "ABRT",
        7 => "BUS",
        8 => "FPE",
        9 => "KILL",
        10 => "USR1",
        11 => "SEGV",
        12 => "USR2",
        13 => "PIPE",
        14 => "ALRM",
        15 => "TERM",
        17 => "CHLD",
        18 => "CONT",
        19 => "STOP",
        20 => "TSTP",
        21 => "TTIN",
        22 => "TTOU",
        24 => "XCPU",
        25 => "XFSZ",
        26 => "VTALRM",
        27 => "PROF",
        28 => "WINCH",
        29 => "IO",
        _ => return None,
    })
}

fn read_u32(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]])
}

/// Checks the frame against `sel`, `caps` and the running `budget`, appends
/// its pages; a measure's pages carry no JPEG.
///
/// Upstream: `pdf_worker.zig:163  pub fn parseChildReply`.
pub fn parse_child_reply(
    frame: &[u8],
    sel: &Selection,
    measure: bool,
    caps: Caps,
    budget: &mut Budget,
    out: &mut Vec<Page>,
) -> Result<u32, Error> {
    if frame.is_empty() {
        return Err(refused(caps.infra, FAILED));
    }
    match frame[0] {
        0 => {
            if frame.len() < 9 {
                return Err(refused(caps.infra, FAILED));
            }
            let count = read_u32(frame, 1);
            let total = read_u32(frame, 5);
            if count > total {
                return Err(refused(caps.infra, FAILED));
            }
            let admitted = pdf::admit_count(sel, caps, budget, total)
                .map_err(Error::Refused)?;
            if count != admitted {
                return Err(refused(caps.infra, FAILED));
            }
            let mut pos: usize = 9;
            for k in 0..count {
                if frame.len() - pos < PAGE_HEAD {
                    return Err(refused(caps.infra, FAILED));
                }
                let index = read_u32(frame, pos);
                let width = read_u32(frame, pos + 4);
                let height = read_u32(frame, pos + 8);
                let dpi = read_u32(frame, pos + 12);
                let len = read_u32(frame, pos + 16) as usize;
                pos += PAGE_HEAD;
                if index != pdf::page_at(sel, k)
                    || dpi == 0
                    || dpi > pdf::MAX_DPI
                    || (len == 0) != measure
                    || frame.len() - pos < len
                {
                    return Err(refused(caps.infra, FAILED));
                }
                let jb = &frame[pos..pos + len];
                if !measure {
                    let Some(size) = pdf::jpeg_size(jb) else {
                        return Err(refused(
                            caps.infra,
                            "rendered PDF page could not be encoded as JPEG",
                        ));
                    };
                    if size[0] != width || size[1] != height {
                        return Err(refused(caps.infra, FAILED));
                    }
                }
                if width.min(height) < pdf::MIN_SIDE || width.max(height) > pdf::MAX_SIDE {
                    return Err(refused(caps.infra, FAILED));
                }
                let px = u64::from(width) * u64::from(height);
                pdf::check_page(caps, budget, px, len).map_err(Error::Refused)?;
                budget.add(px, len);
                out.push(Page {
                    index,
                    jpeg: jb.to_vec(),
                    width,
                    height,
                    dpi,
                });
                pos += len;
            }
            if pos != frame.len() {
                return Err(refused(caps.infra, FAILED));
            }
            Ok(total)
        }
        1 => {
            if frame.len() < 6 {
                return Err(refused(caps.infra, "PDF rendering failed"));
            }
            let Some(kind) = kind_from_backing(frame[1]) else {
                return Err(refused(caps.infra, "PDF rendering failed"));
            };
            let len = read_u32(frame, 2) as usize;
            if 6 + len != frame.len() {
                return Err(refused(caps.infra, "PDF rendering failed"));
            }
            Err(Error::Refused(Refused {
                kind,
                message: String::from_utf8_lossy(&frame[6..6 + len]).into_owned(),
                code: None,
                handover_status: None,
            }))
        }
        2 => Err(Error::OutOfMemory),
        _ => Err(refused(caps.infra, FAILED)),
    }
}

/// The Zig `errors.Kind` enum backing value.
fn kind_backing(kind: Kind) -> u32 {
    match kind {
        Kind::Request => 0,
        Kind::ContextLength => 1,
        Kind::Unimplemented => 2,
        Kind::Capacity => 3,
        Kind::Other => 4,
        Kind::Server => 5,
    }
}

fn kind_from_backing(value: u8) -> Option<Kind> {
    Some(match value {
        0 => Kind::Request,
        1 => Kind::ContextLength,
        2 => Kind::Unimplemented,
        3 => Kind::Capacity,
        4 => Kind::Other,
        5 => Kind::Server,
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pdf::{chat_caps, ocr_caps, MINIMAL_TWO_PAGE_PDF};
    use std::sync::{Arc, Mutex};

    /// A scripted child the fake process returns: it records the request,
    /// list and PDF bytes, then reports a queued frame or termination.
    struct FakeChild {
        input: Arc<Mutex<Vec<u8>>>,
        frame: Vec<u8>,
        term: Term,
    }

    impl Child for FakeChild {
        fn send(&mut self, bytes: &[u8], _deadline_ns: i128) -> bool {
            self.input.lock().unwrap().extend_from_slice(bytes);
            true
        }
        fn close_stdin(&mut self) {}
        fn read_frame(&mut self, _deadline_ns: i128, _max_bytes: usize) -> Result<Vec<u8>, ReadError> {
            Ok(self.frame.clone())
        }
        fn wait(&mut self) -> Result<Term, String> {
            Ok(self.term)
        }
        fn kill(&mut self) {}
    }

    struct FakeProcess {
        input: Arc<Mutex<Vec<u8>>>,
        frame: Vec<u8>,
        term: Term,
    }

    impl Process for FakeProcess {
        fn spawn(&self, _argv: &[String]) -> Result<Box<dyn Child>, String> {
            Ok(Box::new(FakeChild {
                input: Arc::clone(&self.input),
                frame: self.frame.clone(),
                term: self.term,
            }))
        }
    }

    /// Port-added: the process-trait seam carries the encoded request, list
    /// and PDF bytes and parses a valid measure frame through it.
    #[test]
    fn the_process_seam_sends_the_request_and_parses_a_valid_measure_frame() {
        let input = Arc::new(Mutex::new(Vec::new()));
        // 0, count 2, total 2, page 0 and page 1 (400x400 at 144 dpi, no JPEG bytes)
        let mut frame = Vec::new();
        frame.extend_from_slice(&[0, 2, 0, 0, 0, 2, 0, 0, 0]);
        for index in [0u32, 1] {
            for v in [index, 400, 400, 144, 0] {
                frame.extend_from_slice(&v.to_le_bytes());
            }
        }
        let process = FakeProcess {
            input: Arc::clone(&input),
            frame,
            term: Term::Exit(0),
        };
        let mut budget = Budget::default();
        let job = Job {
            pdf_bytes: MINIMAL_TWO_PAGE_PDF.as_bytes(),
            sel: Selection::AllWithin(4),
            caps: chat_caps(4),
            deadline_ns: crate::clock::now_ns() + pdf::RENDER_TIMEOUT_NS,
            measure: true,
        };
        let mut out = Vec::new();
        let total = render(
            &process,
            &["worker".to_string()],
            &job,
            &mut budget,
            &mut out,
        )
        .expect("rendered");
        assert_eq!(total, 2);
        assert_eq!(out.len(), 2);
        for (i, page) in out.iter().enumerate() {
            assert_eq!(page.index, i as u32);
            assert_eq!((page.width, page.height, page.dpi), (400, 400, 144));
            assert!(page.jpeg.is_empty());
        }
        assert_eq!(budget.images_used, 2);
        assert_eq!(budget.pdf_pages_used, 2);
        assert_eq!(budget.pixels_used, 2 * 400 * 400);
        let bytes = input.lock().unwrap().clone();
        let request = Request::from_bytes(&bytes[..Request::SIZE]).expect("request");
        assert_eq!(request.pdf_len, MINIMAL_TWO_PAGE_PDF.len() as u64);
        assert_eq!(request.sel_kind, 0);
        assert_eq!(request.sel_n, 4);
        assert_eq!(request.measure, 1);
        assert_eq!(request.infra, 0);
        assert_eq!(&bytes[Request::SIZE..], MINIMAL_TWO_PAGE_PDF.as_bytes());
    }

    /// Port-added: Request round-trips its 88 Zig-layout bytes.
    #[test]
    fn request_round_trips_the_zig_extern_layout() {
        let r = Request {
            remaining_ns: 7,
            encoded_bytes: 8,
            pixels_used: 9,
            pdf_len: 10,
            request_pixels: 11,
            request_bytes: 12,
            page_bytes: 13,
            max_images: 14,
            images_used: 15,
            pdf_pages_used: 16,
            sel_kind: 2,
            sel_n: 17,
            infra: 5,
            measure: 1,
        };
        assert_eq!(Request::from_bytes(&r.to_bytes()), Some(r));
        assert_eq!(Request::from_bytes(&r.to_bytes()[..84]), None);
    }

    #[cfg(unix)]
    fn fake_worker_cx(
        script: &str,
        ms: i128,
        caps: Caps,
    ) -> Error {
        let mut budget = Budget::default();
        let mut pages = Vec::new();
        let deadline_ns = crate::clock::now_ns() + ms * 1_000_000;
        let job = Job {
            pdf_bytes: MINIMAL_TWO_PAGE_PDF.as_bytes(),
            sel: Selection::AllWithin(4),
            caps,
            deadline_ns,
            measure: false,
        };
        let argv = vec![
            "/bin/sh".to_string(),
            "-c".to_string(),
            script.to_string(),
        ];
        let err = render(
            &SystemProcess,
            &argv,
            &job,
            &mut budget,
            &mut pages,
        )
        .expect_err("refused");
        assert_eq!(budget, Budget::default());
        assert!(pages.is_empty());
        err
    }

    #[cfg(unix)]
    fn fake_worker_message(script: &str, ms: i128) -> String {
        match fake_worker_cx(script, ms, chat_caps(4)) {
            Error::Refused(r) => r.message,
            Error::OutOfMemory => panic!("unexpected out of memory"),
        }
    }

    /// Mirrors `pdf_worker.zig:279  test "PDF render worker: a worker killed by a signal is named as a crash; a limit or a missing reply keeps today's message"`.
    #[cfg(unix)]
    #[test]
    fn pdf_render_worker_a_worker_killed_by_a_signal_is_named_as_a_crash_a_limit_or_a_missing_reply_keeps_todays_message() {
        assert_eq!(
            fake_worker_message("cat >/dev/null; kill -SEGV $$", 10_000),
            "the PDF render worker crashed (SIGSEGV)"
        );
        assert_eq!(
            fake_worker_message(
                "cat >/dev/null; ulimit -t 1; exec /bin/sh -c 'while :; do :; done'",
                10_000
            ),
            FAILED
        );
        assert_eq!(
            fake_worker_message("cat >/dev/null; exit 0", 10_000),
            FAILED
        );
        assert_eq!(
            fake_worker_message("cat >/dev/null; exit 3", 10_000),
            FAILED
        );
        for sig in [9, 24, 25, 6] {
            let mut budget = Budget::default();
            let mut pages = Vec::new();
            let caps = chat_caps(4);
            let err = reply(
                Term::Signal(sig),
                &[0, 0, 0, 0, 0],
                &Selection::AllWithin(4),
                false,
                caps,
                &mut budget,
                &mut pages,
            )
            .expect_err("refused");
            match err {
                Error::Refused(r) => assert_eq!(
                    r.message,
                    if sig == 6 {
                        "the PDF render worker crashed (SIGABRT)"
                    } else {
                        FAILED
                    }
                ),
                Error::OutOfMemory => panic!("unexpected out of memory"),
            }
        }
    }

    /// Mirrors `pdf_worker.zig:293  test "PDF render worker: a worker past its deadline is killed and reported as timed out"`.
    #[cfg(unix)]
    #[test]
    fn pdf_render_worker_a_worker_past_its_deadline_is_killed_and_reported_as_timed_out() {
        let started = std::time::Instant::now();
        assert_eq!(
            fake_worker_message("exec sleep 30", 300),
            "PDF rendering timed out"
        );
        assert!(started.elapsed() < std::time::Duration::from_secs(10));
    }

    /// Mirrors `pdf_worker.zig:305  test "pdf pages: a malformed worker frame, a crash or an oversized reply is a renderer failure of the caller's kind"`.
    #[cfg(unix)]
    #[test]
    fn pdf_pages_a_malformed_worker_frame_a_crash_or_an_oversized_reply_is_a_renderer_failure_of_the_callers_kind() {
        let budget = Budget::default();
        let pages: Vec<Page> = Vec::new();
        let ocr = ocr_caps(4);
        let index_wrong: &[u8] = &[
            0, 2, 0, 0, 0, 2, 0, 0, 0, 1, 0, 0, 0, 28, 0, 0, 0, 28, 0, 0, 0, 144, 0, 0, 0, 1,
            0, 0, 0, 0xFF,
        ];
        let sof: &[u8] = &[
            0xFF, 0xD8, 0xFF, 0xC0, 0, 11, 8, 0x10, 0, 0x10, 0, 1, 1, 0x11, 0,
        ];
        let mut too_big: Vec<u8> = vec![
            0, 1, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0x10, 0, 0, 0, 0x10, 0, 0, 144, 0, 0, 0,
            0, 0, 0, 0,
        ];
        // the 30-byte page header's length is 15 (`sof.len()`)
        too_big[25] = sof.len() as u8;
        too_big.extend_from_slice(sof);
        let bad_kind: &[u8] = &[1, 0xFF, 3, 0, 0, 0, b'b', b'a', b'd'];
        let frames: [&[u8]; 7] = [
            &[],
            &[0, 1],
            &[1, 0],
            &[0, 1, 0, 0, 0, 2, 0, 0, 0],
            index_wrong,
            &[9],
            bad_kind,
        ];
        for caps in [ocr, chat_caps(4)] {
            for frame in frames {
                let mut budget = Budget::default();
                let mut pages = Vec::new();
                let err = parse_child_reply(
                    frame,
                    &Selection::First(2),
                    false,
                    caps,
                    &mut budget,
                    &mut pages,
                )
                .expect_err("refused");
                match err {
                    Error::Refused(r) => assert_eq!(r.kind, caps.infra),
                    Error::OutOfMemory => panic!("unexpected out of memory"),
                }
            }
            let mut budget = Budget::default();
            let mut pages = Vec::new();
            let err = parse_child_reply(
                &too_big,
                &Selection::First(1),
                false,
                caps,
                &mut budget,
                &mut pages,
            )
            .expect_err("refused");
            match err {
                Error::Refused(r) => assert_eq!(r.kind, caps.infra),
                Error::OutOfMemory => panic!("unexpected out of memory"),
            }
            // a crash, and a reply past the caps' encoded bytes, are the caller's kind too
            let crash = fake_worker_cx("cat >/dev/null; kill -SEGV $$", 10_000, caps);
            match crash {
                Error::Refused(r) => assert_eq!(r.kind, caps.infra),
                Error::OutOfMemory => panic!("unexpected out of memory"),
            }
        }
        let over = match fake_worker_cx(
            "cat >/dev/null; head -c 2000000 /dev/zero",
            10_000,
            ocr_caps(0),
        ) {
            Error::Refused(r) => r,
            Error::OutOfMemory => panic!("unexpected out of memory"),
        };
        assert_eq!(over.message, FAILED);
        assert_eq!(over.kind, Kind::Server);
        assert_eq!(budget, Budget::default());
        assert_eq!(pages.len(), 0);
        let mut budget = Budget::default();
        let mut pages = Vec::new();
        assert_eq!(
            parse_child_reply(
                &[2],
                &Selection::First(2),
                false,
                ocr,
                &mut budget,
                &mut pages
            ),
            Err(Error::OutOfMemory)
        );
    }
}
