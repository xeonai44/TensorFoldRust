//! Authenticated piecewise ranged fetch: every piece's bytes are scanned
//! through the credential body guard before they are written at their
//! position, and a completed credential discards the staged file and piece
//! markers.
//!
//! Port of the authenticated half of `zig/src/cli/pull_parts.zig:42-181`
//! (`fetch`, `get`, `range`, `finish` with `Auth.Body`). The plain path stays
//! in `pull_parts::fetch`; this module is the host-safe seam the future
//! reserved `pull.rs` wiring can call, with the loopback fake-hub walk from
//! `pull_security_test.zig:165`.

use crate::pull_auth::Auth;
use crate::pull_meta;
use crate::pull_parts::{File, count, discard};
use crate::pull_route;
use std::io::Write;
use std::os::unix::fs::FileExt;

const ATTEMPTS: usize = 5;

/// Why an authenticated piecewise fetch failed.
///
/// Upstream: the error set of `pull_parts.zig:42` (`RangeUnsupported`,
/// `HubDenied`, `HubCredentialBody`, `ShortRange`, `ReadFailed`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FetchError {
    /// A range got the whole file (`RangeUnsupported`).
    RangeUnsupported,
    /// The hub refused the token on its own origin (`HubDenied`).
    HubDenied,
    /// A piece completed a credential (`HubCredentialBody`).
    HubCredentialBody,
    /// A retryable range or read failure (`Failed`).
    Failed(String),
}

impl std::fmt::Display for FetchError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            FetchError::RangeUnsupported => f.write_str("RangeUnsupported"),
            FetchError::HubDenied => f.write_str("HubDenied"),
            FetchError::HubCredentialBody => f.write_str("HubCredentialBody"),
            FetchError::Failed(message) => f.write_str(message),
        }
    }
}

impl std::error::Error for FetchError {}

struct Piece {
    file: usize,
    first: u64,
    end: u64,
    marker: String,
}

fn marker(path: &str, index: u64) -> String {
    format!("{path}.part{index}")
}

fn start_of(response: &ureq::Response) -> Option<u64> {
    let value = response.header("Content-Range")?;
    let value = value.trim();
    let spec = value.strip_prefix("bytes ")?;
    let dash = spec.find('-')?;
    spec[..dash].parse::<u64>().ok()
}

fn request_error(error: pull_meta::Error) -> FetchError {
    match error {
        pull_meta::Error::HubDenied => FetchError::HubDenied,
        pull_meta::Error::HubCredentialBody => FetchError::HubCredentialBody,
        other => FetchError::Failed(other.to_string()),
    }
}

struct RangePiece<'a> {
    file: &'a File,
    first: u64,
    end: u64,
}

/// One piece's remaining bytes as a range, written at their position after
/// the body guard proves the safe prefix.
///
/// Upstream: `pull_parts.zig:142  fn range`.
fn range(
    shared: &RangePiece<'_>,
    auth: &Auth,
    body: &mut crate::pull_auth::Body,
    handle: &std::fs::File,
    done: &mut u64,
    settings: &pull_route::Settings,
) -> Result<(), FetchError> {
    let from = shared.first + *done;
    if from >= shared.end {
        return Ok(());
    }
    let range_header = format!("bytes={from}-{}", shared.end - 1);
    let response = pull_meta::send_with_settings(
        auth,
        "GET",
        &shared.file.url,
        &[("Range", &range_header)],
        Some("identity"),
        settings,
    )
    .map_err(request_error)?;
    if response.status() != 206 || start_of(&response) != Some(from) {
        return Err(FetchError::RangeUnsupported);
    }
    let mut reader = response.into_reader();
    let mut chunk = [0u8; 256 << 10];
    while shared.first + *done < shared.end {
        let want = (chunk.len() as u64).min(shared.end - shared.first - *done) as usize;
        let n = std::io::Read::read(&mut reader, &mut chunk[..want])
            .map_err(|_| FetchError::Failed("read failed".into()))?;
        if n == 0 {
            return Err(FetchError::Failed("short range".into()));
        }
        if auth.bearer.is_none() {
            handle
                .write_all_at(&chunk[..n], shared.first + *done)
                .map_err(|e| FetchError::Failed(e.to_string()))?;
        } else {
            let held = body.buffered();
            let safe_len = {
                let safe = body
                    .feed(&chunk[..n])
                    .map_err(|_| FetchError::HubCredentialBody)?;
                if !safe.is_empty() {
                    handle
                        .write_all_at(safe, shared.first + *done - held as u64)
                        .map_err(|e| FetchError::Failed(e.to_string()))?;
                }
                safe.len()
            };
            body.commit(safe_len);
        }
        *done += n as u64;
    }
    Ok(())
}

/// One piece, resuming within it after a reset or short body; the marker goes
/// down once every byte is written.
///
/// Upstream: `pull_parts.zig:127  fn get`.
fn get(
    shared: &RangePiece<'_>,
    auth: &Auth,
    body: &mut crate::pull_auth::Body,
    handle: &std::fs::File,
    piece: &Piece,
    settings: &pull_route::Settings,
) -> Result<(), FetchError> {
    let mut done: u64 = 0;
    let mut last = FetchError::Failed("the piece never ran".into());
    for _ in 0..ATTEMPTS {
        match range(shared, auth, body, handle, &mut done, settings) {
            Ok(()) => {
                std::fs::write(&piece.marker, b"")
                    .map_err(|e| FetchError::Failed(e.to_string()))?;
                return Ok(());
            }
            Err(e @ (FetchError::RangeUnsupported | FetchError::HubDenied)) => return Err(e),
            Err(e @ FetchError::HubCredentialBody) => return Err(e),
            Err(e) => last = e,
        }
    }
    Err(last)
}

#[allow(clippy::too_many_arguments)] // worker context mirrors upstream's Shared fields
fn run(
    files: &[File],
    _bytes: u64,
    auth: &Auth,
    handles: &mut [std::fs::File],
    bodies: &mut [crate::pull_auth::Body],
    todo: &[Piece],
    _progress: Option<&mut dyn Write>,
    settings: &pull_route::Settings,
) -> Result<(), FetchError> {
    for piece in todo {
        let shared = RangePiece {
            file: &files[piece.file],
            first: piece.first,
            end: piece.end,
        };
        get(
            &shared,
            auth,
            &mut bodies[piece.file],
            &handles[piece.file],
            piece,
            settings,
        )?;
    }
    if auth.bearer.is_some() {
        for (index, file) in files.iter().enumerate() {
            let tail = bodies[index]
                .finish()
                .map_err(|_| FetchError::HubCredentialBody)?;
            if !tail.is_empty() {
                handles[index]
                    .write_all_at(tail, file.size - tail.len() as u64)
                    .map_err(|e| FetchError::Failed(e.to_string()))?;
            }
        }
    }
    Ok(())
}

/// `files` as `bytes`-sized pieces, with every byte scanned through
/// `Auth::Body` before it is written and the file discarded on a credential
/// body; one connection at a time when a token is set, as upstream.
///
/// Upstream: `pull_parts.zig:42  pub fn fetch`.
///
/// Labelled adaptation: the periodic progress writer is accepted but not
/// emitted by this host helper; the plain (`bearer == None`) path delegates
/// to [`crate::pull_parts::fetch`].
///
/// # Errors
/// [`FetchError::HubCredentialBody`] when any piece or tail completes a
/// credential (all files and markers are discarded first), plus the plain
/// `RangeUnsupported`/`HubDenied`/`Failed` refusals.
pub fn fetch(
    files: Vec<File>,
    bytes: u64,
    auth: &Auth,
    progress: Option<&mut dyn Write>,
) -> Result<(), FetchError> {
    let settings = pull_route::settings();
    fetch_with_settings(files, bytes, auth, progress, &settings)
}

/// [`fetch`] against explicit route settings (port-added).
///
/// # Errors
/// The same refusals as [`fetch`].
pub fn fetch_with_settings(
    files: Vec<File>,
    bytes: u64,
    auth: &Auth,
    progress: Option<&mut dyn Write>,
    settings: &pull_route::Settings,
) -> Result<(), FetchError> {
    if auth.bearer.is_none() {
        return crate::pull_parts::fetch(files, bytes, progress).map_err(|error| match error {
            crate::pull_parts::FetchError::RangeUnsupported => FetchError::RangeUnsupported,
            crate::pull_parts::FetchError::Failed(message) => FetchError::Failed(message),
        });
    }
    let mut handles = Vec::with_capacity(files.len());
    let mut todo: Vec<Piece> = Vec::new();
    for (index, file) in files.iter().enumerate() {
        let handle = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&file.path)
            .map_err(|e| FetchError::Failed(e.to_string()))?;
        handle
            .set_len(file.size)
            .map_err(|e| FetchError::Failed(e.to_string()))?;
        handles.push(handle);
        // Upstream skips a marked piece only without a token
        // (`pull_parts.zig:58`): authenticated pieces are scanned from 0.
        for i in 0..count(file.size, bytes) {
            let first = i * bytes;
            todo.push(Piece {
                file: index,
                first,
                end: file.size.min(first + bytes),
                marker: marker(&file.path, i),
            });
        }
    }
    let mut bodies = files.iter().map(|_| auth.body()).collect::<Vec<_>>();
    let result = run(
        &files,
        bytes,
        auth,
        &mut handles,
        &mut bodies,
        &todo,
        progress,
        settings,
    );
    drop(handles);
    drop(bodies);
    match result {
        Ok(()) => {
            for file in &files {
                for i in 0..count(file.size, bytes) {
                    let _ = std::fs::remove_file(marker(&file.path, i));
                }
            }
            Ok(())
        }
        Err(FetchError::HubCredentialBody) => {
            for file in &files {
                discard(file, bytes);
            }
            Err(FetchError::HubCredentialBody)
        }
        Err(other) => Err(other),
    }
}
