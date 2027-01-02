//! Host-safe authenticated metadata fetch for pull: bounded JSON bodies with
//! decompressed byte caps, manual redirect handling that re-decides the token
//! on every hop, and a guarded body scanner for reflected config bytes.
//!
//! Port of `zig/src/cli/pull.zig:449-478` (`fetchOne`, `getJson`,
//! `readCapped`), `zig/src/cli/pull_auth.zig:167-196` (`Auth::send`) and the
//! host-safe body/write guard from `zig/src/cli/pull_file.zig:96-166`
//! (`download`'s `Auth.Body`, `writeGuarded` and `finish` scanning). The live `pull.rs` driver is a
//! concurrently reserved file and does not read `Auth` or cap metadata yet;
//! this module carries the bounded seams and the loopback fake-hub walks.

use crate::pull_auth::{Auth, HubCredentialBody};
use crate::pull_route;
use crate::pull_security_host::{CapError, read_capped};
use std::io::Read;

/// Redirects followed by [`send`] before `TooManyHttpRedirects`.
///
/// Port-added: upstream leaves this to `std.http.Client.RequestOptions`.
pub const MAX_REDIRECTS: usize = 3;
/// Largest `Location` header copied while following a redirect.
///
/// Upstream: `pull.zig:457` (`8 << 10` redirect buffer).
pub const MAX_REDIRECT_BYTES: usize = 8 << 10;

/// What a bounded metadata fetch or guarded read refused.
///
/// Upstream: the `error{...}` set of `pull.zig:454`, `pull_auth.zig:167`
/// and `pull_security_host::CapError`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    /// The decompressed body passed its cap (`error.HubTooLarge`).
    HubTooLarge,
    /// The request or a body read failed (`error.HubUnreachable`).
    HubUnreachable,
    /// The hub answered a status other than 200 (`error.HubStatus`).
    HubStatus,
    /// A 401/403 on the endpoint's own origin (`error.HubDenied`).
    HubDenied,
    /// A body completed a credential (`error.HubCredentialBody`).
    HubCredentialBody,
    /// A URL, redirect target or location reflected the token
    /// (`error.HubCredentialRedirect`).
    HubCredentialRedirect,
    /// More redirects than the limit (`error.TooManyHttpRedirects`).
    TooManyHttpRedirects,
    /// A redirect carried no `Location` (`error.HttpRedirectLocationMissing`).
    HttpRedirectLocationMissing,
    /// A `Location` passed the redirect buffer
    /// (`error.HttpRedirectLocationOversize`).
    HttpRedirectLocationOversize,
    /// A `Location` could not be resolved against the current URL
    /// (`error.HttpRedirectLocationInvalid`).
    HttpRedirectLocationInvalid,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::HubTooLarge => "HubTooLarge",
            Error::HubUnreachable => "HubUnreachable",
            Error::HubStatus => "HubStatus",
            Error::HubDenied => "HubDenied",
            Error::HubCredentialBody => "HubCredentialBody",
            Error::HubCredentialRedirect => "HubCredentialRedirect",
            Error::TooManyHttpRedirects => "TooManyHttpRedirects",
            Error::HttpRedirectLocationMissing => "HttpRedirectLocationMissing",
            Error::HttpRedirectLocationOversize => "HttpRedirectLocationOversize",
            Error::HttpRedirectLocationInvalid => "HttpRedirectLocationInvalid",
        })
    }
}

impl std::error::Error for Error {}

impl From<HubCredentialBody> for Error {
    fn from(_: HubCredentialBody) -> Error {
        Error::HubCredentialBody
    }
}

fn origin_prefix(url: &str) -> Option<&str> {
    let (scheme, rest) = url.split_once("://")?;
    let authority_end = rest.find(['/', '?', '#']).unwrap_or(rest.len());
    let prefix_len = scheme.len() + 3 + authority_end;
    Some(&url[..prefix_len])
}

fn normalize_reference(url: &str) -> Option<String> {
    let (scheme, rest) = url.split_once("://")?;
    let slash = rest.find('/');
    let (authority, tail) = match slash {
        Some(i) => (&rest[..i], &rest[i..]),
        None => (rest, ""),
    };
    if authority.is_empty() {
        return None;
    }
    let split = tail.find(['?', '#']).unwrap_or(tail.len());
    let (path, suffix) = tail.split_at(split);
    let trailing = path.ends_with('/');
    let mut segments: Vec<&str> = Vec::new();
    for segment in path.split('/') {
        match segment {
            "" | "." => {}
            ".." => {
                segments.pop();
            }
            other => segments.push(other),
        }
    }
    let mut out = format!("{scheme}://{authority}/{}", segments.join("/"));
    if trailing && !segments.is_empty() {
        out.push('/');
    }
    out.push_str(suffix);
    Some(out)
}

/// Resolves a `Location` against the URL that answered the redirect.
///
/// Upstream: `pull_auth.zig:192` (`at.resolveInPlace(location)`), with safe
/// path normalization and invalid locations mapped to
/// [`Error::HttpRedirectLocationInvalid`].
///
/// # Errors
/// [`Error::HttpRedirectLocationInvalid`] for an empty, non-HTTP or
/// unresolvable location.
pub fn resolve_location(base: &str, location: &str) -> Result<String, Error> {
    if location.is_empty() {
        return Err(Error::HttpRedirectLocationInvalid);
    }
    let candidate = if let Some((scheme, _)) = location.split_once("://") {
        if scheme.eq_ignore_ascii_case("http") || scheme.eq_ignore_ascii_case("https") {
            location.to_string()
        } else {
            return Err(Error::HttpRedirectLocationInvalid);
        }
    } else if let Some(rest) = location.strip_prefix("//") {
        let scheme = base
            .split_once("://")
            .map(|(scheme, _)| scheme)
            .ok_or(Error::HttpRedirectLocationInvalid)?;
        format!("{scheme}://{rest}")
    } else {
        let origin = origin_prefix(base).ok_or(Error::HttpRedirectLocationInvalid)?;
        if location.starts_with('/') {
            format!("{origin}{location}")
        } else {
            let no_fragment = base.split('#').next().unwrap_or(base);
            let no_query = no_fragment.split('?').next().unwrap_or(no_fragment);
            let dir_end = no_query
                .rfind('/')
                .filter(|&i| i >= origin.len())
                .ok_or(Error::HttpRedirectLocationInvalid)?;
            format!("{}{location}", &no_query[..=dir_end])
        }
    };
    let normalized = normalize_reference(&candidate).ok_or(Error::HttpRedirectLocationInvalid)?;
    if pull_route::origin_of(&normalized).is_none() {
        return Err(Error::HttpRedirectLocationInvalid);
    }
    Ok(normalized)
}

/// One request with redirects followed here so each hop decides the token
/// anew, refuses a reflected URL or location, and maps a 401/403 on the
/// endpoint's own origin to `HubDenied`.
///
/// Upstream: `pull_auth.zig:167  pub fn send`.
///
/// # Errors
/// The redirect, denial or transport refusal named by [`Error`].
pub fn send(
    auth: &Auth,
    method: &str,
    url: &str,
    headers: &[(&str, &str)],
    accept_encoding: Option<&str>,
) -> Result<ureq::Response, Error> {
    let settings = pull_route::settings();
    send_with_settings(auth, method, url, headers, accept_encoding, &settings)
}

/// [`send`] against explicit route settings, so a live pull keeps the proxy
/// and timeout settings it configured even while other code reads the globals.
///
/// Port-added.
///
/// # Errors
/// The redirect, denial or transport refusal named by [`Error`].
pub fn send_with_settings(
    auth: &Auth,
    method: &str,
    url: &str,
    headers: &[(&str, &str)],
    accept_encoding: Option<&str>,
    settings: &pull_route::Settings,
) -> Result<ureq::Response, Error> {
    let mut at = url.to_string();
    let mut left = MAX_REDIRECTS;
    loop {
        if auth.reflects(&at) {
            return Err(Error::HubCredentialRedirect);
        }
        let origin = pull_route::origin_of(&at).ok_or(Error::HttpRedirectLocationInvalid)?;
        if pull_route::note(origin.tls, &origin.host, origin.port).is_err() {
            return Err(Error::HubUnreachable);
        }
        let agent = pull_route::ureq_agent(settings, &at).ok_or(Error::HubUnreachable)?;
        let mut request = agent.request(method, &at);
        if let Some(header) = auth.header(&at) {
            request = request.set("Authorization", header);
        }
        if let Some(encoding) = accept_encoding {
            request = request.set("Accept-Encoding", encoding);
        }
        for (name, value) in headers {
            request = request.set(name, value);
        }
        let response = match request.call() {
            Ok(response) => response,
            Err(ureq::Error::Status(_, response)) => response,
            Err(e) => {
                pull_route::record_transport_failure_with(&at, &e, settings);
                return Err(Error::HubUnreachable);
            }
        };
        let status = response.status();
        if (status == 401 || status == 403) && auth.owns(&at) {
            return Err(Error::HubDenied);
        }
        if (300..400).contains(&status) {
            if left == 0 {
                return Err(Error::TooManyHttpRedirects);
            }
            let location = response
                .header("location")
                .ok_or(Error::HttpRedirectLocationMissing)?;
            if location.len() > MAX_REDIRECT_BYTES {
                return Err(Error::HttpRedirectLocationOversize);
            }
            if auth.reflects(location) {
                return Err(Error::HubCredentialRedirect);
            }
            at = resolve_location(&at, location)?;
            left -= 1;
            continue;
        }
        return Ok(response);
    }
}

/// One bounded hub answer, with its decompressed bytes capped independently
/// of the transfer encoding.
///
/// Upstream: `pull.zig:454  fn getJson` and `pull.zig:468  fn readCapped`.
/// ureq decodes `Content-Encoding: gzip` before `read_capped` counts bytes;
/// send errors other than `HubDenied` collapse to `HubUnreachable` as
/// upstream does.
///
/// # Errors
/// [`Error::HubTooLarge`], [`Error::HubStatus`], [`Error::HubDenied`] or
/// [`Error::HubUnreachable`].
pub fn get_json(auth: &Auth, url: &str, limit: usize) -> Result<Vec<u8>, Error> {
    let settings = pull_route::settings();
    get_json_with_settings(auth, url, limit, &settings)
}

/// [`get_json`] against explicit route settings (port-added).
///
/// # Errors
/// [`Error::HubTooLarge`], [`Error::HubStatus`], [`Error::HubDenied`] or
/// [`Error::HubUnreachable`].
pub fn get_json_with_settings(
    auth: &Auth,
    url: &str,
    limit: usize,
    settings: &pull_route::Settings,
) -> Result<Vec<u8>, Error> {
    let response = match send_with_settings(auth, "GET", url, &[], None, settings) {
        Ok(response) => response,
        Err(Error::HubDenied) => return Err(Error::HubDenied),
        Err(_) => return Err(Error::HubUnreachable),
    };
    if response.status() != 200 {
        return Err(Error::HubStatus);
    }
    let mut reader = response.into_reader();
    read_capped(&mut reader, limit).map_err(|e| match e {
        CapError::HubTooLarge => Error::HubTooLarge,
        CapError::HubUnreachable => Error::HubUnreachable,
    })
}

/// Like [`get_json`], but feeds the decompressed body through the credential
/// scanner before returning any bytes, so server-controlled metadata that
/// reflects a key is refused instead of becoming a blob.
///
/// Labelled adaptation: upstream `getJson` returns raw bytes and the guarded
/// `writeGuarded`/`finish` scan lives in `pull_file.zig:98-99,155-166`; because the
/// reserved `pull.rs`/`pull_file` write path is not wired to `Auth` yet, this
/// helper applies the same `Auth.Body` guard to the config fetch itself.
///
/// # Errors
/// [`Error::HubCredentialBody`] when the body completes a credential, plus
/// the same caps and status refusals as [`get_json`].
pub fn get_guarded(auth: &Auth, url: &str, limit: usize) -> Result<Vec<u8>, Error> {
    let response = match send(auth, "GET", url, &[], None) {
        Ok(response) => response,
        Err(Error::HubDenied) => return Err(Error::HubDenied),
        Err(_) => return Err(Error::HubUnreachable),
    };
    if response.status() != 200 {
        return Err(Error::HubStatus);
    }
    let mut scanner = auth.body();
    let mut safe_out = Vec::new();
    let mut reader = response.into_reader();
    let mut chunk = [0u8; 16 << 10];
    let mut total = 0usize;
    loop {
        let n = reader.read(&mut chunk).map_err(|_| Error::HubUnreachable)?;
        if n == 0 {
            break;
        }
        if n > limit.saturating_sub(total) {
            return Err(Error::HubTooLarge);
        }
        total += n;
        let safe_len = {
            let safe = scanner
                .feed(&chunk[..n])
                .map_err(|_| Error::HubCredentialBody)?;
            safe_out.extend_from_slice(safe);
            safe.len()
        };
        scanner.commit(safe_len);
    }
    let tail = scanner.finish().map_err(|_| Error::HubCredentialBody)?;
    safe_out.extend_from_slice(tail);
    Ok(safe_out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Port-added: absolute, root-relative and path-relative redirect targets
    /// resolve against the base with dot segments folded.
    #[test]
    fn redirect_locations_resolve_against_the_request_url() {
        assert_eq!(
            resolve_location(
                "http://127.0.0.1:9/Org/Flash/resolve/sha/config.json",
                "https://cdn.test/x/y"
            )
            .unwrap(),
            "https://cdn.test/x/y"
        );
        assert_eq!(
            resolve_location("http://hub.test:9/a/b?q=1", "/c/d").unwrap(),
            "http://hub.test:9/c/d"
        );
        assert_eq!(
            resolve_location("http://hub.test:9/a/b?q=1", "c/../d").unwrap(),
            "http://hub.test:9/a/d"
        );
        assert_eq!(
            resolve_location("http://hub.test:9/a/b", "//cdn.test/x").unwrap(),
            "http://cdn.test/x"
        );
        assert_eq!(
            resolve_location("http://hub.test:9/a", ""),
            Err(Error::HttpRedirectLocationInvalid)
        );
        assert_eq!(
            resolve_location("http://hub.test:9/a", "ftp://cdn.test/x"),
            Err(Error::HttpRedirectLocationInvalid)
        );
    }
}
