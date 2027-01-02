//! The Hugging Face token for gated and private repos: where pull reads it,
//! the one origin it goes to, the refusals.
//!
//! Port of `zig/src/cli/pull_auth.zig` (277 lines).

use std::collections::HashMap;
use std::io::Write;
use tensorfold_core::credential;

/// The hub pull talks to when HF_ENDPOINT names none.
///
/// Upstream: `pull_auth.zig:8  pub const default_endpoint`.
pub const DEFAULT_ENDPOINT: &str = "https://huggingface.co";
/// The most bytes a token may have.
const MAX_TOKEN: usize = 4096;

pub type EnvMap = HashMap<String, String>;

/// A token and where it came from: an environment variable's name or a
/// file's path, never the token itself.
///
/// Upstream: `pull_auth.zig:12  pub const Token`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Token {
    pub value: String,
    pub source: String,
}

/// Why a token cannot be sent; the message names the source, never the token.
///
/// Upstream: `pull_auth.zig:22  error{BadToken}`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BadToken(pub String);

impl std::fmt::Display for BadToken {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for BadToken {}

/// A body read found a complete credential; nothing it held may be written.
///
/// Upstream: `pull_auth.zig:110  error{HubCredentialBody}`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HubCredentialBody;

impl std::fmt::Display for HubCredentialBody {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("HubCredentialBody")
    }
}

impl std::error::Error for HubCredentialBody {}

/// The hub endpoint pull talks to, and the token that only requests to that
/// endpoint's own origin carry.
///
/// Upstream: `pull_auth.zig:16  pub const Auth`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Auth {
    /// What request URLs are built on: HF_ENDPOINT, else the public hub.
    pub endpoint: String,
    /// "Bearer TOKEN", or None when no token is set.
    pub bearer: Option<String>,
    /// The token's source, which a refusal names in the token's place.
    pub source: String,
}

impl Default for Auth {
    fn default() -> Self {
        Auth {
            endpoint: DEFAULT_ENDPOINT.to_string(),
            bearer: None,
            source: String::new(),
        }
    }
}

impl Auth {
    /// The hub from HF_ENDPOINT and the first token set; None once `err_out`
    /// names a token pull cannot send.
    ///
    /// Upstream: `pull_auth.zig:25  pub fn init`.
    ///
    /// # Errors
    /// Writing the refusal to `err_out`.
    pub fn init(
        env: Option<&EnvMap>,
        err_out: &mut dyn Write,
    ) -> std::io::Result<Option<Auth>> {
        let mut auth = Auth {
            endpoint: env_value(env, "HF_ENDPOINT")
                .unwrap_or(DEFAULT_ENDPOINT)
                .to_string(),
            bearer: None,
            source: String::new(),
        };
        match token(env) {
            Ok(Some(t)) => {
                auth.bearer = Some(format!("Bearer {}", t.value));
                auth.source = t.source;
                Ok(Some(auth))
            }
            Ok(None) => Ok(Some(auth)),
            Err(BadToken(problem)) => {
                writeln!(err_out, "{problem}")?;
                Ok(None)
            }
        }
    }

    /// Whether `uri` is on the endpoint's own origin: the same scheme, host
    /// and port.
    ///
    /// Upstream: `pull_auth.zig:44  pub fn owns`.
    #[must_use]
    pub fn owns(&self, uri: &str) -> bool {
        let Some(own) = origin(&self.endpoint) else {
            return false;
        };
        let Some(other) = origin(uri) else {
            return false;
        };
        own.scheme.eq_ignore_ascii_case(&other.scheme)
            && own.host.eq_ignore_ascii_case(&other.host)
            && own.port == other.port
    }

    /// The Authorization a request to `uri` sends: the token on the endpoint's
    /// origin, the client's default elsewhere.
    ///
    /// Upstream: `pull_auth.zig:55  pub fn header`.
    #[must_use]
    pub fn header<'a>(&'a self, uri: &str) -> Option<&'a str> {
        let bearer = self.bearer.as_deref()?;
        if self.owns(uri) {
            Some(bearer)
        } else {
            None
        }
    }

    /// Complete credentials and decoded prefixes at `credential::MIN_PREFIX`
    /// match at any encoding depth.
    ///
    /// Upstream: `pull_auth.zig:61  pub fn reflects`.
    #[must_use]
    pub fn reflects(&self, text: &str) -> bool {
        let Some(bearer) = self.bearer.as_deref() else {
            return false;
        };
        let secret = bearer.strip_prefix("Bearer ").unwrap_or(bearer);
        credential::contains(text.as_bytes(), &[secret.as_bytes()])
    }

    /// Refuse complete raw or encoded credentials; ambiguous suffixes stay
    /// buffered until later bytes decide.
    ///
    /// Upstream: `pull_auth.zig:69  pub const Body`.
    #[must_use]
    pub fn body(&self) -> Body {
        Body::new(self.clone())
    }

    /// A cached file with a complete raw or nested-encoded key, checked
    /// without whole-file allocation.
    ///
    /// Upstream: `pull_auth.zig:139  pub fn fileContains`.
    ///
    /// # Errors
    /// The file's I/O, or a credential body (returned as `Ok(true)` like the
    /// Zig `catch ... if HubCredentialBody return true`).
    pub fn file_contains(&self, path: &std::path::Path) -> std::io::Result<bool> {
        if self.bearer.is_none() {
            return Ok(false);
        }
        let mut file = std::fs::File::open(path)?;
        let mut body = self.body();
        let mut buf = [0u8; 64 << 10];
        loop {
            use std::io::Read;
            let n = file.read(&mut buf)?;
            if n == 0 {
                break;
            }
            match body.feed(&buf[..n]) {
                Ok(safe) => {
                    let len = safe.len();
                    body.commit(len);
                }
                Err(_) => return Ok(true),
            }
        }
        match body.finish() {
            Ok(_) => Ok(false),
            Err(_) => Ok(true),
        }
    }

    /// Server-controlled text with each plain or repeatedly percent-encoded
    /// credential occurrence replaced.
    ///
    /// Upstream: `pull_auth.zig:172  pub fn redact`.
    #[must_use]
    pub fn redact(&self, text: &str) -> String {
        let Some(bearer) = self.bearer.as_deref() else {
            return text.to_string();
        };
        let secret = bearer.strip_prefix("Bearer ").unwrap_or(bearer);
        if secret.is_empty() {
            return text.to_string();
        }
        let mut matcher = credential::Matcher::new(text.as_bytes());
        let mut out = String::new();
        let mut at = 0usize;
        let mut replaced = false;
        while let Some(span) = matcher.span_from(at, secret.as_bytes()) {
            out.push_str(&text[at..span.start]);
            out.push_str("[redacted]");
            at = span.end;
            replaced = true;
        }
        if !replaced {
            return text.to_string();
        }
        out.push_str(&text[at..]);
        out
    }

    /// The refusal of a repo the hub answered 401 or 403; it names the token's
    /// source, never the token. Returns 1.
    ///
    /// Upstream: `pull_auth.zig:221  pub fn refuse`.
    ///
    /// # Errors
    /// The writer's error.
    pub fn refuse(&self, err_out: &mut dyn Write, repo: &str) -> std::io::Result<u8> {
        let host = origin(&self.endpoint)
            .map(|o| o.host)
            .unwrap_or_else(|| self.endpoint.clone());
        if self.bearer.is_none() {
            writeln!(
                err_out,
                "{repo} was refused: it is gated or private, or no repo has that name. Check the name; for a gated or private repo, accept its terms on {host}, then set HF_TOKEN or log in with `hf auth login`"
            )?;
        } else {
            writeln!(
                err_out,
                "{repo} is gated or private, and the token from {} lacks access: accept its terms on {host} with that account, or use a token that can read it",
                self.source
            )?;
        }
        Ok(1)
    }
}

struct Origin {
    scheme: String,
    host: String,
    port: u16,
}

/// `uri`'s scheme, host and port, the scheme's default port when it names none.
fn origin(uri: &str) -> Option<Origin> {
    let (scheme, rest) = uri.split_once("://")?;
    let scheme_lower = scheme.to_ascii_lowercase();
    let default_port = match scheme_lower.as_str() {
        "https" => 443,
        "http" => 80,
        _ => return None,
    };
    let authority = rest
        .split(['/', '?', '#'])
        .next()
        .unwrap_or("");
    let hostport = match authority.rsplit_once('@') {
        Some((_, h)) => h,
        None => authority,
    };
    let (host, port) = if let Some(inner) = hostport.strip_prefix('[') {
        let (h, after) = inner.split_once(']')?;
        let port = if after.is_empty() {
            default_port
        } else {
            let p = after.strip_prefix(':')?;
            p.parse::<u16>().ok()?
        };
        (h.to_string(), port)
    } else if let Some((h, p)) = hostport.rsplit_once(':') {
        if h.contains(':') {
            (hostport.to_string(), default_port)
        } else {
            (h.to_string(), p.parse::<u16>().ok()?)
        }
    } else {
        (hostport.to_string(), default_port)
    };
    if host.is_empty() {
        return None;
    }
    Some(Origin {
        scheme: scheme_lower,
        host,
        port,
    })
}

/// A body's proven-safe prefix and the ambiguous bytes it holds back.
///
/// Upstream: `pull_auth.zig:74  Body`.
#[derive(Clone, Debug)]
pub struct Body {
    pub auth: Auth,
    pending: Vec<u8>,
}

impl Body {
    /// Upstream: `pull_auth.zig:78  pub fn init`.
    #[must_use]
    pub fn new(auth: Auth) -> Body {
        Body {
            auth,
            pending: Vec::new(),
        }
    }

    /// Upstream: `pull_auth.zig:87  pub fn buffered`.
    #[must_use]
    pub fn buffered(&self) -> usize {
        self.pending.len()
    }

    /// The prefix now proven safe; the caller writes it once, then commits
    /// that exact length.
    ///
    /// Upstream: `pull_auth.zig:92  pub fn feed`.
    ///
    /// # Errors
    /// A complete credential was found.
    pub fn feed(&mut self, bytes: &[u8]) -> Result<&[u8], HubCredentialBody> {
        self.pending.extend_from_slice(bytes);
        let Some(bearer) = self.auth.bearer.as_deref() else {
            return Ok(&self.pending);
        };
        let secret = bearer.strip_prefix("Bearer ").unwrap_or(bearer);
        if secret.is_empty() {
            return Ok(&self.pending);
        }
        let secrets: [&[u8]; 1] = [secret.as_bytes()];
        let mut matcher = credential::Matcher::new(&self.pending);
        let len = self.pending.len();
        for i in 0..len {
            let found = matcher.secret_at(i, &secrets);
            if found.consumed > 0 {
                return Err(HubCredentialBody);
            }
            if found.hold && found.prefix_len > 0 {
                return Ok(&self.pending[..i]);
            }
        }
        Ok(&self.pending)
    }

    /// Upstream: `pull_auth.zig:112  pub fn commit`.
    pub fn commit(&mut self, sent: usize) {
        let left = self.pending.len().saturating_sub(sent);
        let start = self.pending.len() - left;
        self.pending.copy_within(start.., 0);
        self.pending.truncate(left);
    }

    /// The real end of a contiguous body: an incomplete encoding is data, a
    /// full key is not.
    ///
    /// Upstream: `pull_auth.zig:120  pub fn finish`.
    ///
    /// # Errors
    /// A complete credential is present.
    pub fn finish(&mut self) -> Result<&[u8], HubCredentialBody> {
        let Some(bearer) = self.auth.bearer.as_deref() else {
            return Ok(&self.pending);
        };
        let secret = bearer.strip_prefix("Bearer ").unwrap_or(bearer);
        if secret.is_empty() {
            return Ok(&self.pending);
        }
        let mut matcher = credential::Matcher::new(&self.pending);
        if matcher.span_from(0, secret.as_bytes()).is_some() {
            return Err(HubCredentialBody);
        }
        Ok(&self.pending)
    }
}

const UNSENDABLE: &str =
    "the Hugging Face token in {s} has a space or control character in it, or passes 4096 bytes; refusing to send it";

fn bad(message: String) -> BadToken {
    BadToken(message)
}

fn unsendable(source: &str) -> BadToken {
    bad(UNSENDABLE.replace("{s}", source))
}

fn env_value<'a>(env: Option<&'a EnvMap>, name: &str) -> Option<&'a str> {
    env?.get(name).map(String::as_str)
}

fn non_empty(value: Option<&str>) -> Option<&str> {
    value.filter(|v| !v.is_empty())
}

/// Validates a `.path` environment value (no control characters) and returns
/// its trimmed text, None when blank.
fn env_path<'a>(trim: &str, raw: Option<&'a str>) -> Result<Option<&'a str>, ()> {
    let Some(raw) = raw else { return Ok(None) };
    if raw.trim_matches(|c| matches!(c, ' ' | '\t' | '\r' | '\n')).is_empty() {
        return Ok(None);
    }
    let text = raw.trim_matches(|c| trim.contains(c));
    if text.bytes().any(|ch| ch < 0x20 || ch == 0x7f) {
        return Err(());
    }
    Ok(Some(text))
}

/// The first non-empty of HF_TOKEN and HUGGING_FACE_HUB_TOKEN, else the one
/// token file the `hf` tools read.
///
/// Upstream: `pull_auth.zig:244  pub fn token`.
///
/// # Errors
/// A token that cannot be sent, named by its source.
pub fn token(env: Option<&EnvMap>) -> Result<Option<Token>, BadToken> {
    for name in ["HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"] {
        let text = match env_path(" \t\n\r\x0b\x0c", env_value(env, name)) {
            Ok(v) => v.unwrap_or(""),
            Err(()) => return Err(unsendable(name)),
        };
        if !text.is_empty() {
            return usable(Token {
                value: text.to_string(),
                source: name.to_string(),
            });
        }
    }
    let Some(path) = token_path(env)? else {
        return Ok(None);
    };
    let bytes = match std::fs::read(&path) {
        Ok(b) => b,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => {
            if e.raw_os_error() == Some(20) {
                // ENOTDIR: a prefix is a file, not a folder.
                let blocked = blocked_by(&path).unwrap_or_else(|| path.clone());
                return Err(bad(format!(
                    "the Hugging Face token file {path} cannot be read: {blocked} is a file, not a folder (the path comes from {}); fix it, or set HF_TOKEN",
                    token_source(env)
                )));
            }
            return Err(bad(format!(
                "the Hugging Face token file {path} cannot be read ({e}); fix it, or set HF_TOKEN"
            )));
        }
    };
    if bytes.len() > MAX_TOKEN {
        return Err(bad(format!(
            "the Hugging Face token file {path} is larger than a token; refusing to send it"
        )));
    }
    let text = std::str::from_utf8(&bytes)
        .map_err(|_| bad(format!(
            "the Hugging Face token file {path} cannot be read (invalid UTF-8); fix it, or set HF_TOKEN"
        )))?
        .trim_matches(|c: char| matches!(c, ' ' | '\t' | '\n' | '\r' | '\x0b' | '\x0c'));
    if text.is_empty() {
        return Ok(None);
    }
    usable(Token {
        value: text.to_string(),
        source: path,
    })
}

fn blocked_by(path: &str) -> Option<String> {
    let p = std::path::Path::new(path);
    let mut cur = std::path::PathBuf::new();
    for component in p.components() {
        cur.push(component);
        if let Ok(meta) = std::fs::metadata(&cur) {
            if !meta.is_dir() {
                return Some(cur.to_string_lossy().into_owned());
            }
        } else {
            return None;
        }
    }
    None
}

/// The setting tokenPath took its path from, in tokenPath's order.
fn token_source(env: Option<&EnvMap>) -> &'static str {
    if non_empty(env_value(env, "HF_TOKEN_PATH")).is_some() {
        return "HF_TOKEN_PATH";
    }
    if non_empty(env_value(env, "HF_HOME")).is_some() {
        return "HF_HOME";
    }
    "HOME (the default ~/.cache/huggingface/token)"
}

/// HF_TOKEN_PATH, else $HF_HOME/token, else the home cache's; an empty value
/// is unset, so no `token` where pull runs.
fn token_path(env: Option<&EnvMap>) -> Result<Option<String>, BadToken> {
    let named = match env_path("", env_value(env, "HF_TOKEN_PATH")) {
        Ok(v) => v,
        Err(()) => {
            return Err(bad(
                "HF_TOKEN_PATH has a control character in it; fix it, or set HF_TOKEN".into(),
            ));
        }
    };
    if let Some(p) = named {
        return Ok(Some(p.to_string()));
    }
    if let Some(h) = non_empty(env_value(env, "HF_HOME")) {
        return Ok(Some(format!("{h}/token")));
    }
    if let Some(h) = non_empty(env_value(env, "HOME"))
        .or_else(|| non_empty(env_value(env, "USERPROFILE")))
    {
        return Ok(Some(format!("{h}/.cache/huggingface/token")));
    }
    Ok(None)
}

/// `t` when a header can carry it, visible ASCII of at most 4096 bytes; else
/// error.BadToken naming its source.
fn usable(t: Token) -> Result<Option<Token>, BadToken> {
    let ok = t.value.len() <= MAX_TOKEN
        && t.value.bytes().all(|ch| ch > b' ' && ch < 0x7f);
    if ok {
        Ok(Some(t))
    } else {
        Err(unsendable(&t.source))
    }
}

/// The process environment's Hugging Face variables, for pull's production
/// callers.
#[must_use]
pub fn process_env() -> EnvMap {
    let mut m = EnvMap::new();
    for name in [
        "HF_ENDPOINT",
        "HF_TOKEN",
        "HUGGING_FACE_HUB_TOKEN",
        "HF_TOKEN_PATH",
        "HF_HOME",
        "HOME",
        "USERPROFILE",
    ] {
        if let Ok(v) = std::env::var(name) {
            m.insert(name.to_string(), v);
        }
    }
    m
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn env(pairs: &[(&str, &str)]) -> EnvMap {
        pairs
            .iter()
            .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
            .collect()
    }

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(tag: &str) -> TempDir {
            let path = std::env::temp_dir().join(format!("tf-auth-{tag}-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&path);
            std::fs::create_dir_all(&path).unwrap();
            TempDir(path)
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    /// Upstream: `pull_auth_test.zig:288  test "the token is HF_TOKEN, HUGGING_FACE_HUB_TOKEN, or the one file the hf tools read: HF_TOKEN_PATH, HF_HOME's, home's"`.
    #[test]
    fn the_token_is_hf_token_hugging_face_hub_token_or_the_one_file_the_hf_tools_read() {
        let tmp = TempDir::new("sources");
        let dir = tmp.0.to_string_lossy().into_owned();
        for d in [
            "hf-home",
            "home/.cache/huggingface",
            "profile/.cache/huggingface",
        ] {
            std::fs::create_dir_all(tmp.0.join(d)).unwrap();
        }
        std::fs::write(tmp.0.join("path-token"), "  hf_FromTokenPath\n").unwrap();
        std::fs::write(tmp.0.join("hf-home/token"), "hf_FromHfHome\r\n").unwrap();
        std::fs::write(
            tmp.0.join("home/.cache/huggingface/token"),
            "\thf_FromHomeCache \n",
        )
        .unwrap();
        std::fs::write(
            tmp.0.join("profile/.cache/huggingface/token"),
            "hf_FromProfileCache",
        )
        .unwrap();
        let path_token = format!("{dir}/path-token");
        let mut m = EnvMap::new();
        m.insert("HF_TOKEN".into(), " hf_FromEnv\n".into());
        m.insert("HUGGING_FACE_HUB_TOKEN".into(), "hf_FromOldEnv".into());
        m.insert("HF_TOKEN_PATH".into(), path_token.clone());
        m.insert("HF_HOME".into(), format!("{dir}/hf-home"));
        m.insert("HOME".into(), format!("{dir}/home"));
        let t = token(Some(&m)).unwrap().unwrap();
        assert_eq!(t.value, "hf_FromEnv");
        assert_eq!(t.source, "HF_TOKEN");
        m.insert("HF_TOKEN".into(), " \t\n".into()); // blank is unset
        let t = token(Some(&m)).unwrap().unwrap();
        assert_eq!(t.value, "hf_FromOldEnv");
        assert_eq!(t.source, "HUGGING_FACE_HUB_TOKEN");
        m.remove("HUGGING_FACE_HUB_TOKEN");
        let t = token(Some(&m)).unwrap().unwrap();
        assert_eq!(t.value, "hf_FromTokenPath");
        assert_eq!(t.source, path_token);
        // only the one file is read: a missing or blank one means no token,
        // not the next folder's
        m.insert("HF_TOKEN_PATH".into(), format!("{dir}/missing"));
        assert!(token(Some(&m)).unwrap().is_none());
        m.remove("HF_TOKEN_PATH");
        let t = token(Some(&m)).unwrap().unwrap();
        assert_eq!(t.value, "hf_FromHfHome");
        assert_eq!(t.source, format!("{dir}/hf-home/token"));
        std::fs::write(tmp.0.join("hf-home/token"), "\n").unwrap();
        assert!(token(Some(&m)).unwrap().is_none());
        m.remove("HF_HOME");
        let t = token(Some(&m)).unwrap().unwrap();
        assert_eq!(t.value, "hf_FromHomeCache");
        assert_eq!(t.source, format!("{dir}/home/.cache/huggingface/token"));
        // Windows sets USERPROFILE, not HOME, as the cache folder reads it
        m.remove("HOME");
        m.insert("USERPROFILE".into(), format!("{dir}/profile"));
        let t = token(Some(&m)).unwrap().unwrap();
        assert_eq!(t.value, "hf_FromProfileCache");
        assert_eq!(t.source, format!("{dir}/profile/.cache/huggingface/token"));
        // an empty value is unset, so no file named token is read where pull runs
        for name in ["HF_TOKEN_PATH", "HF_HOME", "USERPROFILE"] {
            m.insert(name.into(), "".into());
        }
        assert!(token(Some(&m)).unwrap().is_none());
        let none = EnvMap::new();
        assert!(token(Some(&none)).unwrap().is_none());
    }

    /// Upstream: `pull_auth_test.zig:383  test "security: a token pull cannot send is refused by its source, and never shown"`.
    ///
    /// The final live-loopback `pull.run` refusal is mirrored in
    /// `tests/pull_live_auth_walks.rs` (the auth init refusal in front of it
    /// is the same message).
    #[test]
    fn security_a_token_pull_cannot_send_is_refused_by_its_source_and_never_shown() {
        let tmp = TempDir::new("unsendable");
        let dir = tmp.0.to_string_lossy().into_owned();
        std::fs::write(
            tmp.0.join("two-lines"),
            "hf_ExampleLineOne\nhf_ExampleLineTwo\n",
        )
        .unwrap();
        let big = "h".repeat(5000);
        std::fs::write(tmp.0.join("big"), &big).unwrap();
        let cases: [(&str, String, &str); 6] = [
            ("HF_TOKEN", "hf_Example Spaced".into(), "the Hugging Face token in HF_TOKEN has a space or control character"),
            ("HUGGING_FACE_HUB_TOKEN", "hf_Example\x01Control".into(), "in HUGGING_FACE_HUB_TOKEN has a space or control character"),
            ("HF_TOKEN_PATH", format!("{dir}/two-lines"), "two-lines has a space or control character"),
            ("HF_TOKEN_PATH", format!("{dir}/big"), "big is larger than a token"),
            ("HF_TOKEN_PATH", dir.clone(), "cannot be read ("),
            ("HF_TOKEN_PATH", "hf_Example\x1btoken".into(), "HF_TOKEN_PATH has a control character"),
        ];
        for (name, value, says) in cases {
            let m = env(&[(name, &value)]);
            let mut err = Vec::new();
            assert!(Auth::init(Some(&m), &mut err).unwrap().is_none(), "{name}");
            let text = String::from_utf8(err).unwrap();
            assert!(text.contains(says), "{name}: {text}");
            assert!(!text.contains("hf_Example") && !text.contains("hhhh"), "{name}: {text}");
        }
    }

    /// Upstream: `pull_auth_test.zig:428  test "security: the token goes only to the endpoint's own scheme, host and port"`.
    #[test]
    fn security_the_token_goes_only_to_the_endpoints_own_scheme_host_and_port() {
        let bearer = "Bearer hf_ExampleToken";
        let public = Auth {
            bearer: Some(bearer.into()),
            source: "HF_TOKEN".into(),
            ..Auth::default()
        };
        for url in [
            "https://huggingface.co/api/models/Org/Name",
            "https://HuggingFace.co/Org/Name/resolve/main/config.json",
            "https://huggingface.co:443/x",
        ] {
            assert_eq!(public.header(url), Some(bearer), "{url}");
        }
        for url in [
            "https://cdn-lfs.huggingface.co/x",
            "https://huggingface.co.example.com/x",
            "http://huggingface.co/x",
            "https://huggingface.co:8443/x",
            "https://example.com/huggingface.co",
        ] {
            assert_eq!(public.header(url), None, "{url}");
        }
        let mirror = Auth {
            endpoint: "https://mirror.example.com/hf".into(),
            bearer: Some(bearer.into()),
            source: "HF_TOKEN".into(),
        };
        assert_eq!(
            mirror.header("https://mirror.example.com/hf/api/models/Org/Name"),
            Some(bearer)
        );
        assert_eq!(
            mirror.header("https://huggingface.co/api/models/Org/Name"),
            None
        );
        let anonymous = Auth::default();
        assert_eq!(
            anonymous.header("https://huggingface.co/api/models/Org/Name"),
            None
        );
    }

    /// Port-added from `pull_auth.zig`'s `Body` contract and
    /// `pull_security_test.zig:225`: artifact containment spans every byte
    /// split without refusing benign prefixes.
    #[test]
    fn body_holds_ambiguous_prefixes_refuses_a_complete_key_and_redacts_encoded_forms() {
        let secret = "fixture-reflected-token";
        let auth = Auth {
            bearer: Some(format!("Bearer {secret}")),
            source: "HF_TOKEN".into(),
            ..Auth::default()
        };
        // A benign prefix never holds the first bytes of the token.
        let mut body = auth.body();
        assert_eq!(body.feed(b"benign bytes ").unwrap(), b"benign bytes ");
        let len = body.feed(b"more").unwrap().len();
        body.commit(len);
        assert_eq!(body.buffered(), 0);
        assert!(body.finish().is_ok());

        // A split token is held at the prefix and refused once complete.
        let mut body = auth.body();
        let bytes = format!("safe-prefix-{secret}-safe-suffix");
        let at = bytes.find(secret).unwrap();
        let n = {
            let safe = body.feed(&bytes.as_bytes()[..at + 4]).unwrap();
            assert_eq!(safe, b"safe-prefix-");
            safe.len()
        };
        assert_eq!(body.buffered(), at + 4);
        body.commit(n);
        assert_eq!(body.buffered(), 4);
        assert_eq!(body.feed(&bytes.as_bytes()[at + 4..]).unwrap_err(), HubCredentialBody);
        assert!(auth.body().feed(bytes.as_bytes()).is_err());
        // Encoded forms reflect and are redacted.
        for text in [
            format!("note {secret} end"),
            "note %66ixture-reflected-token end".to_string(),
            "note %2566ixture-reflected-token end".to_string(),
        ] {
            assert!(auth.reflects(&text), "{text}");
            assert_eq!(auth.redact(&text), "note [redacted] end");
        }
        assert_eq!(auth.redact("nothing here"), "nothing here");
        assert!(!auth.reflects("nothing here"));
    }

    /// Upstream: `pull_security_test.zig:225  test "security: artifact containment spans every byte split without refusing benign prefixes"`.
    #[test]
    fn security_artifact_containment_spans_every_byte_split_without_refusing_benign_prefixes() {
        let secret = "fixture-unit-token";
        for body in [
            "safe-fixture-unit-token-end",
            "safe-%66ixture-unit-token-end",
            "safe-%252566ixture-unit-token-end",
        ] {
            for cut in 0..body.len() {
                let auth = Auth {
                    bearer: Some("Bearer fixture-unit-token".into()),
                    ..Auth::default()
                };
                let mut guard = auth.body();
                let mut written = Vec::new();
                let mut refused = false;
                match guard.feed(body.as_bytes()[..cut].as_ref()) {
                    Ok(safe) => {
                        written.extend_from_slice(safe);
                        let len = safe.len();
                        guard.commit(len);
                    }
                    Err(HubCredentialBody) => refused = true,
                }
                if !refused {
                    match guard.feed(body.as_bytes()[cut..].as_ref()) {
                        Ok(safe) => {
                            written.extend_from_slice(safe);
                            let len = safe.len();
                            guard.commit(len);
                        }
                        Err(HubCredentialBody) => refused = true,
                    }
                }
                assert!(refused, "{body} cut {cut}");
                let mut matcher = tensorfold_core::credential::Matcher::new(&written);
                assert!(matcher.span_from(0, secret.as_bytes()).is_none());
            }
        }
        for benign in [
            "fixture-unit-prefix",
            "100% raw %66ixture-other",
            "%66ixture-unit-%",
        ] {
            let auth = Auth {
                bearer: Some("Bearer fixture-unit-token".into()),
                ..Auth::default()
            };
            let mut guard = auth.body();
            let mut written = Vec::new();
            for byte in benign.as_bytes() {
                let safe = guard.feed(std::slice::from_ref(byte)).unwrap();
                written.extend_from_slice(safe);
                let len = safe.len();
                guard.commit(len);
            }
            let tail = guard.finish().unwrap();
            written.extend_from_slice(tail);
            let len = tail.len();
            guard.commit(len);
            assert_eq!(written, benign.as_bytes(), "{benign}");
        }
    }

    /// Port-added: cached-file containment checks raw and encoded forms
    /// without reading the whole file into one string.
    #[test]
    fn file_contains_finds_a_key_and_clears_a_clean_file() {
        let tmp = TempDir::new("contains");
        let auth = Auth {
            bearer: Some("Bearer fixture-file-token".into()),
            source: "HF_TOKEN".into(),
            ..Auth::default()
        };
        let dirty = tmp.0.join("dirty");
        std::fs::write(&dirty, b"header fixture-file-token trailer").unwrap();
        assert!(auth.file_contains(&dirty).unwrap());
        let encoded = tmp.0.join("encoded");
        std::fs::write(&encoded, b"header %66ixture-file-token trailer").unwrap();
        assert!(auth.file_contains(&encoded).unwrap());
        let clean = tmp.0.join("clean");
        std::fs::write(&clean, b"safe bytes only").unwrap();
        assert!(!auth.file_contains(&clean).unwrap());
        assert!(!Auth::default().file_contains(&dirty).unwrap());
    }
}
