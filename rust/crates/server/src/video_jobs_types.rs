//! Video store types, limits, status and the wire helpers shared by the store
//! and its routes.
//!
//! Port of `zig/src/server/video_jobs_types.zig` (105 lines) and
//! `video_route.zig` (55 lines). The Zig allocator-owned `Artifact` becomes an
//! `Arc<Mutex<...>>`-free owned buffer in the manager slice; this module
//! carries the id/content-type/route-shape rules.

/// What one server keeps: artifact bytes, finished-job TTL, retained jobs and
/// queued work.
///
/// Upstream: `Limits` (video_jobs_types.zig:7).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Limits {
    pub bytes: usize,
    pub ttl_ns: i128,
    pub max_retained: usize,
    pub queue_depth: usize,
}

impl Default for Limits {
    fn default() -> Limits {
        Limits {
            bytes: 512 << 20,
            ttl_ns: 60 * 60 * 1_000_000_000,
            max_retained: 32,
            queue_depth: 4,
        }
    }
}

/// Upstream: `Status` (video_jobs_types.zig:22).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Status {
    Queued,
    InProgress,
    Completed,
    Failed,
    Cancelled,
}

impl Status {
    /// The wire tag, as Zig's `@tagName` prints it.
    pub fn name(self) -> &'static str {
        match self {
            Status::Queued => "queued",
            Status::InProgress => "in_progress",
            Status::Completed => "completed",
            Status::Failed => "failed",
            Status::Cancelled => "cancelled",
        }
    }
}

/// One checked request, copied into the job before the HTTP thread returns.
///
/// Upstream: `Spec` (video_jobs_types.zig:25).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Spec {
    pub prompt: Vec<u32>,
    pub negative: Vec<u32>,
    pub width: u16,
    pub height: u16,
    pub frames: u32,
    pub fps: f32,
    pub seed: u64,
    pub model: String,
    pub first_frame: Option<Vec<u8>>,
    pub loras: Vec<crate::video_jobs_types::LoraPick>,
}

/// A runtime LoRA pick, mirroring `engine::image::LoraPick` with an owned name.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct LoraPick {
    pub name: String,
    pub scale: f32,
}

/// A delete's verdict: the job existed and is gone from every later read.
///
/// Upstream: `Deleted` (video_jobs_types.zig:34).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Deleted {
    Deleted,
    NotFound,
}

/// What the store holds now: allocated artifact bytes (retained or pinned),
/// finished jobs and queued work.
///
/// Upstream: `Stats` (video_jobs_types.zig:36).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stats {
    pub bytes: usize,
    pub retained: usize,
    pub active: usize,
    pub running: usize,
}

/// The generated id shape: `video_` and 32 lowercase hex digits.
///
/// Upstream: `id_prefix`/`id_len` (video_jobs_types.zig:53).
pub const ID_PREFIX: &str = "video_";
pub const ID_LEN: usize = ID_PREFIX.len() + 32;

/// Upstream: `validId` (video_jobs_types.zig:57).
pub fn valid_id(id: &str) -> bool {
    if id.len() != ID_LEN || !id.starts_with(ID_PREFIX) {
        return false;
    }
    id[ID_PREFIX.len()..]
        .bytes()
        .all(|ch| ch.is_ascii_digit() || (b'a'..=b'f').contains(&ch))
}

/// The content type of an encoded clip, read from its container signature,
/// never from a choice.
///
/// Upstream: `contentType` (video_jobs_types.zig:66).
pub fn content_type(bytes: &[u8]) -> &'static str {
    if bytes.starts_with(b"YUV4MPEG2") {
        return "video/x-yuv4mpeg";
    }
    if bytes.starts_with(b"OggS") {
        return "video/ogg";
    }
    if bytes.len() >= 4 && bytes[0..4] == [0x1a, 0x45, 0xdf, 0xa3] {
        return "video/webm";
    }
    if bytes.len() >= 12 && &bytes[4..8] == b"ftyp" {
        return "video/mp4";
    }
    if bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"AVI " {
        return "video/x-msvideo";
    }
    "application/octet-stream"
}

/// The exact five `/v1/videos` method/path shapes, matched whole and never by
/// suffix.
///
/// Port of `video_route.zig` (55 lines).
pub mod route {
    use super::valid_id;

    const PREFIX: &str = "/v1/videos/";

    /// Upstream: `Kind` (video_route.zig:6).
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum Kind {
        Status,
        Content,
        Cancel,
    }

    /// Upstream: `Node` (video_route.zig:7).
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct Node<'a> {
        pub id: &'a str,
        pub kind: Kind,
    }

    /// The path with its query stripped, but trailing slashes kept: aliases
    /// are not video routes.
    ///
    /// Upstream: `rawPath` (video_route.zig:11).
    pub fn raw_path(path: &str) -> &str {
        match path.find('?') {
            Some(q) => &path[..q],
            None => path,
        }
    }

    /// Every path that starts at the video namespace, including malformed ones
    /// the routes reject.
    ///
    /// Upstream: `looksLike` (video_route.zig:18).
    pub fn looks_like(path: &str) -> bool {
        let route = raw_path(path);
        route == "/v1/videos" || route.starts_with(PREFIX)
    }

    /// `POST /v1/videos` only: the namespace root.
    ///
    /// Upstream: `creates` (video_route.zig:25).
    pub fn creates(path: &str) -> bool {
        raw_path(path) == "/v1/videos"
    }

    /// The id and verb behind `/v1/videos/{id}[/content|/cancel]`, or None for
    /// an invalid shape.
    ///
    /// Upstream: `node` (video_route.zig:31).
    pub fn node(path: &str) -> Option<Node<'_>> {
        let route = raw_path(path);
        let rest = route.strip_prefix(PREFIX)?;
        if rest.is_empty() {
            return None;
        }
        let (id, tail) = match rest.find('/') {
            Some(at) => (&rest[..at], Some(&rest[at + 1..])),
            None => (rest, None),
        };
        if !valid_id(id) {
            return None;
        }
        match tail {
            None => Some(Node {
                id,
                kind: Kind::Status,
            }),
            Some("") => None,
            Some("content") => Some(Node {
                id,
                kind: Kind::Content,
            }),
            Some("cancel") => Some(Node {
                id,
                kind: Kind::Cancel,
            }),
            Some(_) => None,
        }
    }

    /// `POST /v1/videos/{id}/cancel` names one job.
    ///
    /// Upstream: `cancelPath` (video_route.zig:47).
    pub fn cancel_path(path: &str) -> Option<&str> {
        let n = node(path)?;
        if n.kind == Kind::Cancel {
            Some(n.id)
        } else {
            None
        }
    }

    /// The scope's exact grant: only these five method/path shapes reach a
    /// video handler.
    ///
    /// Upstream: `allowed` (video_route.zig:53).
    pub fn allowed(method: &str, path: &str) -> bool {
        let n = node(path);
        match method {
            "POST" => creates(path) || n.is_some_and(|x| x.kind == Kind::Cancel),
            "GET" => n.is_some_and(|x| x.kind == Kind::Status || x.kind == Kind::Content),
            "DELETE" => n.is_some_and(|x| x.kind == Kind::Status),
            _ => false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `video_jobs_test.zig:236  test "the artifact's container
    /// chooses its content type"`.
    #[test]
    fn the_artifacts_container_chooses_its_content_type() {
        assert_eq!(content_type(b"YUV4MPEG2 W64 H64 F24:1"), "video/x-yuv4mpeg");
        assert_eq!(content_type(b"\x1a\x45\xdf\xa3rest"), "video/webm");
        assert_eq!(content_type(b"....ftypisom"), "video/mp4");
        assert_eq!(content_type(b"OggS...."), "video/ogg");
        assert_eq!(content_type(b"RIFF....AVI "), "video/x-msvideo");
        assert_eq!(content_type(b"plain"), "application/octet-stream");
    }

    /// Upstream: `videos_generations_test.zig:155  test "the inference scope
    /// reaches only the five exact video shapes"`.
    #[test]
    fn the_inference_scope_reaches_only_the_five_exact_video_shapes() {
        let id = "video_0123456789abcdef0123456789abcdef";
        assert!(route::allowed("POST", "/v1/videos"));
        assert!(route::allowed("GET", &format!("/v1/videos/{id}")));
        assert!(route::allowed("GET", &format!("/v1/videos/{id}/content")));
        assert!(route::allowed("POST", &format!("/v1/videos/{id}/cancel")));
        assert!(route::allowed("DELETE", &format!("/v1/videos/{id}")));
        assert!(!route::allowed("PUT", &format!("/v1/videos/{id}")));
        assert!(!route::allowed("DELETE", "/v1/chat/completions"));
        for path in [
            "/v1/videos/x/models",
            "/v1/videos/a/b/c",
            "/v1/videos/../models",
            "/v1/videos/video_zz",
        ] {
            assert!(!route::allowed("GET", path), "{path}");
        }
        for path in [
            "/v1/videos/".to_string(),
            format!("/v1/videos/{id}/"),
            format!("/v1/videos/{id}/content/"),
            format!("/v1/videos/{id}/cancel/"),
        ] {
            assert!(!route::allowed("GET", &path), "{path}");
            assert!(!route::allowed("POST", &path), "{path}");
            assert!(!route::allowed("DELETE", &path), "{path}");
        }
        assert_eq!(route::cancel_path(&format!("/v1/videos/{id}/cancel")), Some(id));
        assert_eq!(route::cancel_path(&format!("/v1/videos/{id}/content")), None);
        assert!(route::looks_like("/v1/videos/anything?x=1"));
        assert!(!route::looks_like("/v1/videos2"));
    }

    /// Port-added: id validation, limits and status names.
    #[test]
    fn ids_limits_and_status_names() {
        assert!(valid_id("video_0123456789abcdef0123456789abcdef"));
        assert!(!valid_id("video_0123456789ABCDEF0123456789abcdef"));
        assert!(!valid_id("video_0123"));
        assert_eq!(Limits::default().bytes, 512 << 20);
        assert_eq!(Limits::default().ttl_ns, 3600 * 1_000_000_000);
        assert_eq!(Limits::default().max_retained, 32);
        assert_eq!(Limits::default().queue_depth, 4);
        assert_eq!(Status::InProgress.name(), "in_progress");
        assert_eq!(Deleted::Deleted, Deleted::Deleted);
    }
}
