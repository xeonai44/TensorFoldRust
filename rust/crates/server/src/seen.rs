//! Which URLs cortheon_fetch may read: ones the conversation already
//! showed, and one named package's registry JSON.
//!
//! Port of `zig/src/server/cortheon/seen.zig` (162 lines).

use std::collections::HashSet;

/// URLs a request may read, in their compared form; at most `CAP` of them
/// (upstream seen.zig:6 Seen).
#[derive(Default)]
pub struct Seen {
    set: HashSet<String>,
}

impl Seen {
    /// The set's bound.
    pub const CAP: usize = 4096;

    /// Add one URL in its compared form (a non-http(s) one is ignored)
    /// (upstream seen.zig:11 add).
    pub fn add(&mut self, url: &str) {
        if self.set.len() >= Self::CAP {
            return;
        }
        if let Some(key) = normal(url) {
            self.set.insert(key);
        }
    }

    /// Add every http(s) URL written in `text` (upstream seen.zig:18
    /// addFrom).
    pub fn add_from(&mut self, text: &str) {
        let mut i: usize = 0;
        while let Some(at) = find_ignore_case(text, i, "http") {
            i = at + 4;
            let rest = &text[at..];
            if !(starts_ignore_case(rest, "http://") || starts_ignore_case(rest, "https://")) {
                continue;
            }
            let mut end = at;
            while end < text.len() && !stops(text.as_bytes()[end]) {
                end += 1;
            }
            let url = text[at..end].trim_end_matches(['.', ',', ';', ':', '!', '?']);
            self.add(url);
            i = end;
        }
    }

    /// Whether `url` may be read: the conversation showed it, or it names
    /// one package's registry JSON (upstream seen.zig:32 allows).
    pub fn allows(&self, url: &str) -> bool {
        if registry(url) {
            return true;
        }
        match normal(url) {
            Some(key) => self.set.contains(&key),
            None => false,
        }
    }
}

fn stops(ch: u8) -> bool {
    ch <= 0x20 || ch == 0x7f || b"\"'<>()[]{}|\\^`".contains(&ch)
}

/// ASCII case-insensitive find from `from`.
fn find_ignore_case(text: &str, from: usize, needle: &str) -> Option<usize> {
    let hay = text.as_bytes();
    let low_hay = hay[from..].to_ascii_lowercase();
    low_hay
        .windows(needle.len())
        .position(|w| w == needle.as_bytes())
        .map(|p| from + p)
}

fn starts_ignore_case(text: &str, prefix: &str) -> bool {
    text.len() >= prefix.len() && text[..prefix.len()].eq_ignore_ascii_case(prefix)
}

/// `url` as compared: scheme and host lowercased, no default port, fragment
/// or trailing slash; None if not http(s) (upstream seen.zig:44 normal).
pub fn normal(url: &str) -> Option<String> {
    let sep = url.find("://")?;
    let scheme = &url[..sep];
    let https = scheme.eq_ignore_ascii_case("https");
    if !https && !scheme.eq_ignore_ascii_case("http") {
        return None;
    }
    let rest = &url[sep + 3..];
    let host_end = rest.find(['/', '?', '#']).unwrap_or(rest.len());
    let mut host = &rest[..host_end];
    if host.is_empty() {
        return None;
    }
    let default_port = if https { ":443" } else { ":80" };
    if let Some(stripped) = host.strip_suffix(default_port) {
        host = stripped;
    }
    let mut tail = &rest[host_end..];
    if let Some(f) = tail.find('#') {
        tail = &tail[..f];
    }
    if tail.len() > 1 && tail.ends_with('/') && !tail.contains('?') {
        tail = &tail[..tail.len() - 1];
    }
    let tail = if tail.is_empty() { "/" } else { tail };
    let prefix = format!("{}://{}", if https { "https" } else { "http" }, host);
    Some(format!("{}{}", prefix.to_ascii_lowercase(), tail))
}

fn name_ok(s: &str, max: usize, extra: &str) -> bool {
    if s.is_empty() || s.len() > max {
        return false;
    }
    s.chars().all(|ch| {
        ch.is_ascii_alphanumeric() || ch == '.' || ch == '_' || ch == '-' || extra.contains(ch)
    })
}

fn package_name(s: &str) -> bool {
    name_ok(s, 64, "")
}

fn version_name(s: &str) -> bool {
    name_ok(s, 32, "+")
}

/// Bytes after `https://` and `host`, both matched without case; the path
/// is not part of this (upstream seen.zig:78 afterHttpsHost).
fn after_https_host<'a>(url: &'a str, host: &str) -> Option<&'a str> {
    let mark = "https://";
    if url.len() < mark.len() + host.len() {
        return None;
    }
    if !url[..mark.len()].eq_ignore_ascii_case(mark) {
        return None;
    }
    if !url[mark.len()..mark.len() + host.len()].eq_ignore_ascii_case(host) {
        return None;
    }
    Some(&url[mark.len() + host.len()..])
}

/// Whether `url` is one named package's JSON on PyPI, npm or crates.io,
/// with no query; a name is 64 bytes at most (upstream seen.zig:87
/// registry).
pub fn registry(url: &str) -> bool {
    if url.contains(['?', '#']) {
        return false;
    }
    if let Some(rest) = after_https_host(url, "pypi.org") {
        if let Some(path) = rest.strip_prefix("/pypi/") {
            let mut parts = path.split('/');
            let Some(name) = parts.next() else {
                return false;
            };
            let Some(second) = parts.next() else {
                return false;
            };
            if second == "json" {
                // path exact
                return package_name(name) && parts.next().is_none();
            }
            let Some(third) = parts.next() else {
                return false;
            };
            return package_name(name)
                && version_name(second)
                && third == "json"
                && parts.next().is_none();
        }
    }
    if let Some(at) = after_https_host(url, "registry.npmjs.org") {
        if let Some(mut rest) = at.strip_prefix('/') {
            if let Some(scoped) = rest.strip_prefix('@') {
                let _ = scoped;
                let slash = match rest.find('/') {
                    Some(i) => i,
                    None => match find_ignore_case(rest, 0, "%2f") {
                        Some(i) => i,
                        None => return false,
                    },
                };
                if !package_name(&rest[1..slash]) {
                    return false;
                }
                let skip = if rest.as_bytes()[slash] == b'/' { 1 } else { 3 };
                rest = &rest[slash + skip..];
            }
            let mut parts = rest.split('/');
            let Some(name) = parts.next() else {
                return false;
            };
            if let Some(v) = parts.next() {
                if !(v == "latest" || version_name(v)) {
                    return false;
                }
            }
            return package_name(name) && parts.next().is_none();
        }
    }
    if let Some(rest) = after_https_host(url, "crates.io") {
        if let Some(path) = rest.strip_prefix("/api/v1/crates/") {
            let mut parts = path.split('/');
            let Some(name) = parts.next() else {
                return false;
            };
            if let Some(v) = parts.next() {
                if !version_name(v) {
                    return false;
                }
            }
            return package_name(name) && parts.next().is_none();
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn urls_compare_by_scheme_and_host_case_default_port_fragment_and_trailing_slash() {
        // upstream seen.zig:119's test
        assert_eq!(
            normal("HTTPS://ZigLang.org:443/download/0.17.0/#notes").unwrap(),
            "https://ziglang.org/download/0.17.0"
        );
        assert_eq!(normal("http://a.org").unwrap(), "http://a.org/");
        assert_eq!(normal("https://A.org/Path?Q=1").unwrap(), "https://a.org/Path?Q=1");
        assert_eq!(normal("ftp://a.org/x"), None);
    }

    #[test]
    fn a_request_reads_only_what_it_was_shown_and_registry_json_for_one_package() {
        // upstream seen.zig:129's test
        let mut s = Seen::default();
        s.add_from("See (https://docs.example/guide), and https://ziglang.org/news/. Not ftp://x.org or httpx.");
        s.add_from("Also HTTPS://Docs.Example/API.");
        assert!(s.allows("https://docs.example/guide"));
        assert!(s.allows("https://docs.example/API"));
        assert!(s.allows("https://ziglang.org/news"));
        assert!(!s.allows("https://docs.example/guide?leak=secret"));
        assert!(!s.allows("https://docs.example/guide/secret"));
        assert!(!s.allows("https://evil.example/"));
        for u in [
            "https://pypi.org/pypi/httpx/json",
            "https://pypi.org/pypi/httpx/0.28.1/json",
            "https://registry.npmjs.org/react",
            "https://registry.npmjs.org/react/latest",
            "https://registry.npmjs.org/@types/node/22.0.0",
            "https://registry.npmjs.org/@scope%2Fpkg",
            "https://crates.io/api/v1/crates/serde",
            "https://crates.io/api/v1/crates/serde/1.0.210",
        ] {
            assert!(registry(u), "{u}");
        }
        for u in [
            "https://pypi.org/pypi/httpx/json?x=1",
            "https://pypi.org/pypi/httpx",
            "https://pypi.org/simple/httpx/",
            "https://registry.npmjs.org/react/latest/extra",
            "https://registry.npmjs.org/a%2Fb",
            "https://crates.io/api/v1/crates/serde/1.0/download",
            "https://pypi.org/pypi/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa/json",
            "http://pypi.org/pypi/httpx/json",
        ] {
            assert!(!registry(u), "{u}");
        }
    }

    #[test]
    fn the_registries_allow_a_host_whose_letters_differ() {
        // upstream seen.zig:146/:154/:159's tests
        assert!(registry("https://PyPI.org/pypi/httpx/json"));
        assert!(registry("https://PyPI.org/pypi/httpx/0.28.1/json"));
        assert!(!registry("https://pypi.org/pypi/httpx/JSON"));
        assert!(!registry("https://pypi.org/pypi/httpx/0.28.1/JSON"));
        assert!(!registry("https://pypi.org/PYPI/httpx/json"));
        assert!(registry("https://Registry.npmjs.org/react"));
        assert!(registry("https://Registry.npmjs.org/react/latest"));
        assert!(registry("https://Crates.io/api/v1/crates/serde"));
        assert!(registry("https://Crates.io/api/v1/crates/serde/1.0.210"));
    }
}
