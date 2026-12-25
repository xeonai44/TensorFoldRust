//! The listening socket helpers: peer address text, the descriptor-exhaustion
//! log once per burst, and the owner-only Unix socket listener.
//!
//! Port of the pure and Unix-socket pieces of `zig/src/server/listener.zig`
//! (391 lines). The Rust server's TCP listener is tokio's (ADR-004); the
//! Nagle/accepted-stream tests ride that stack and are a documented gap.

#![cfg(unix)]

use std::io;
use std::net::{IpAddr, Ipv6Addr};
use std::os::unix::fs::{FileTypeExt, MetadataExt, PermissionsExt};
use std::os::unix::io::AsRawFd;
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

/// The run has said once that accepts ran out of descriptors; a successful
/// accept arms it again.
///
/// Upstream: `listener.zig:12  var nofile_logged`.
static NOFILE_LOGGED: AtomicBool = AtomicBool::new(false);

/// Whether this failure is the burst's first descriptor exhaustion (EMFILE,
/// ENFILE): one log line per burst.
///
/// Upstream: `listener.zig:233  fn firstNofile`.
#[must_use]
pub fn first_nofile(errno: i32) -> bool {
    (errno == libc::EMFILE || errno == libc::ENFILE) && !NOFILE_LOGGED.swap(true, Ordering::AcqRel)
}

/// A successful accept arms the descriptor-exhaustion log again.
///
/// Upstream: `listener.zig:14` (`nofile_logged.store(false, .release)`).
pub fn note_accepted() {
    NOFILE_LOGGED.store(false, Ordering::Release);
}

/// The peer's address as Python's ``client_address[0]`` prints it: IPv4
/// dotted, IPv6 compressed lowercase groups (first longest zero run).
///
/// Upstream: `listener.zig:247  pub fn peerText`.
#[must_use]
pub fn peer_text(peer: IpAddr) -> String {
    match peer {
        IpAddr::V4(a) => a.to_string(),
        IpAddr::V6(a) => ipv6_text(a),
    }
}

fn ipv6_text(a: Ipv6Addr) -> String {
    let bytes = a.octets();
    let mut groups = [0u16; 8];
    for (i, g) in groups.iter_mut().enumerate() {
        *g = u16::from_be_bytes([bytes[2 * i], bytes[2 * i + 1]]);
    }
    let mut best_start: usize = 8;
    let mut best_len: usize = 0;
    let mut i = 0usize;
    while i < 8 {
        if groups[i] != 0 {
            i += 1;
            continue;
        }
        let start = i;
        while i < 8 && groups[i] == 0 {
            i += 1;
        }
        if i - start > best_len && i - start > 1 {
            best_start = start;
            best_len = i - start;
        }
    }
    let mut out = String::new();
    let mut i = 0usize;
    while i < 8 {
        if i == best_start {
            out.push_str(if i == 0 { "::" } else { ":" });
            i += best_len;
            continue;
        }
        out.push_str(&format!("{:x}", groups[i]));
        if i < 7 {
            out.push(':');
        }
        i += 1;
    }
    out
}

/// Why a Unix socket could not be opened.
///
/// Upstream: `Listener.UnixError`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UnixError {
    Unsupported,
    NameTooLong,
    NoSpaceLeft,
    NoParentDirectory,
    ParentWritableByOthers,
    SocketFailed,
    PathExists,
    AccessDenied,
    BindFailed,
    ListenFailed,
}

impl std::fmt::Display for UnixError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for UnixError {}

/// An owner-only Unix socket listener; close removes the path only while it
/// is still the file this listener bound.
///
/// Upstream: `listener.zig:17  pub const Listener` (the Unix half).
pub struct Listener {
    listener: UnixListener,
    unix_path: Option<PathBuf>,
    unix_file: Option<(u64, u64)>,
}

fn file_id(path: &Path) -> Option<(u64, u64)> {
    let meta = std::fs::symlink_metadata(path).ok()?;
    Some((meta.dev(), meta.ino()))
}

impl Listener {
    /// An owner-only Unix socket; refuses an existing path and a parent
    /// others can write to unless sticky.
    ///
    /// Upstream: `listener.zig:44  pub fn openUnix`.
    ///
    /// # Errors
    /// [`UnixError`] for a bad path, a writable parent, an existing path or a
    /// socket failure.
    pub fn open_unix(path: &str) -> Result<Listener, UnixError> {
        if path.is_empty() || path.len() >= 108 {
            return Err(UnixError::NameTooLong);
        }
        let parent = Path::new(path)
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        let parent_meta = std::fs::metadata(parent).map_err(|_| UnixError::NoParentDirectory)?;
        let mode = parent_meta.mode();
        if mode & 0o022 != 0 && mode & 0o1000 == 0 {
            return Err(UnixError::ParentWritableByOthers);
        }
        // refuse an existing path, including a dangling symlink a bind would
        // otherwise replace
        if std::fs::symlink_metadata(path).is_ok() {
            return Err(UnixError::PathExists);
        }
        let listener = match UnixListener::bind(path) {
            Ok(l) => l,
            Err(e) => {
                return Err(match e.kind() {
                    io::ErrorKind::AddrInUse => UnixError::PathExists,
                    io::ErrorKind::PermissionDenied => UnixError::AccessDenied,
                    _ => match e.raw_os_error() {
                        Some(libc::EADDRINUSE) => UnixError::PathExists,
                        Some(libc::EACCES) => UnixError::AccessDenied,
                        Some(libc::ENAMETOOLONG) => UnixError::NameTooLong,
                        Some(libc::ENOSPC) => UnixError::NoSpaceLeft,
                        Some(libc::ENOENT) => UnixError::NoParentDirectory,
                        _ => UnixError::BindFailed,
                    },
                });
            }
        };
        if let Err(e) = std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600)) {
            let _ = std::fs::remove_file(path);
            return Err(match e.kind() {
                io::ErrorKind::PermissionDenied => UnixError::AccessDenied,
                _ => UnixError::BindFailed,
            });
        }
        Ok(Listener {
            listener,
            unix_path: Some(PathBuf::from(path)),
            unix_file: file_id(Path::new(path)),
        })
    }

    /// The next accepted stream.
    ///
    /// # Errors
    /// The listener's I/O error.
    pub fn accept(&self) -> io::Result<UnixStream> {
        self.listener.accept().map(|(stream, _)| stream)
    }

    /// The socket's bound filesystem path, when it is a Unix socket.
    #[must_use]
    pub fn unix_path(&self) -> Option<&Path> {
        self.unix_path.as_deref()
    }

    /// Removes the socket path only while it is still the file bound here.
    fn remove_own_path(&mut self) {
        let Some(path) = self.unix_path.take() else {
            return;
        };
        if let (Some(own), Some(now)) = (self.unix_file, file_id(&path)) {
            if own == now {
                let _ = std::fs::remove_file(&path);
            }
        }
    }
}

impl Drop for Listener {
    fn drop(&mut self) {
        self.remove_own_path();
    }
}

/// The effective user id of a Unix socket's peer (`SO_PEERCRED` on Linux,
/// `getpeereid` on macOS); None when unknown.
///
/// Upstream: `listener.zig:191  fn peerUid`.
#[must_use]
pub fn peer_uid(stream: &UnixStream) -> Option<u32> {
    let fd = stream.as_raw_fd();
    #[cfg(target_os = "linux")]
    {
        #[repr(C)]
        struct Cred {
            pid: i32,
            uid: u32,
            gid: u32,
        }
        let mut cred = Cred {
            pid: 0,
            uid: 0,
            gid: 0,
        };
        let mut len = std::mem::size_of::<Cred>() as libc::socklen_t;
        // SAFETY: `fd` is an open socket and `cred`/`len` are valid out-pointers.
        let rc = unsafe {
            libc::getsockopt(
                fd,
                libc::SOL_SOCKET,
                libc::SO_PEERCRED,
                (&mut cred as *mut Cred).cast(),
                &mut len,
            )
        };
        if rc != 0 {
            return None;
        }
        Some(cred.uid)
    }
    #[cfg(not(target_os = "linux"))]
    {
        let mut uid: libc::uid_t = 0;
        let mut gid: libc::gid_t = 0;
        // SAFETY: `fd` is an open Unix socket and both out-pointers are valid.
        let rc = unsafe { libc::getpeereid(fd, &mut uid, &mut gid) };
        if rc != 0 {
            return None;
        }
        Some(uid)
    }
}

/// Whether `path` exists as a socket file.
pub fn is_socket(path: &Path) -> bool {
    std::fs::symlink_metadata(path).is_ok_and(|m| m.file_type().is_socket())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::{Ipv4Addr, Ipv6Addr};

    fn tmp_dir(name: &str) -> PathBuf {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "tf-listener-{name}-{}-{nanos}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o700)).unwrap();
        dir
    }

    /// Upstream: `listener.zig:237  test "the descriptor log fires once per burst"`.
    #[test]
    fn the_descriptor_log_fires_once_per_burst() {
        note_accepted();
        assert!(first_nofile(libc::EMFILE));
        assert!(!first_nofile(libc::ENFILE));
        assert!(!first_nofile(libc::EAGAIN));
        note_accepted();
        assert!(first_nofile(libc::ENFILE));
        note_accepted();
    }

    /// Upstream: `listener.zig:285  test "peer text"`.
    #[test]
    fn peer_text_matches_python_client_address_spelling() {
        assert_eq!(
            peer_text(IpAddr::V4(Ipv4Addr::new(127, 0, 0, 1))),
            "127.0.0.1"
        );
        assert_eq!(peer_text(IpAddr::V6(Ipv6Addr::LOCALHOST)), "::1");
        assert_eq!(
            peer_text("2001:db8::1".parse().unwrap()),
            "2001:db8::1"
        );
        assert_eq!(
            peer_text("::ffff:102:304".parse().unwrap()),
            "::ffff:102:304"
        );
    }

    /// Upstream: `listener.zig:342  test "a Unix socket listener is owner-only, accepts its owner, refuses an existing path and removes only its own path"`.
    #[test]
    fn unix_socket_listener_is_owner_only_accepts_its_owner_refuses_existing_and_removes_only_its_own_path() {
        let dir = tmp_dir("unix");
        let path = dir.join("s.sock");
        let path_text = path.to_string_lossy().into_owned();
        let listener = Listener::open_unix(&path_text).unwrap();
        assert_eq!(Listener::open_unix(&path_text).err(), Some(UnixError::PathExists));
        let mode = std::fs::symlink_metadata(&path).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o600);
        let client = UnixStream::connect(&path).unwrap();
        let accepted = listener.accept().unwrap();
        // SAFETY: `geteuid` takes no arguments and has no preconditions.
        let euid = unsafe { libc::geteuid() };
        assert_eq!(peer_uid(&accepted), Some(euid));
        drop(client);
        assert_eq!(listener.unix_path(), Some(path.as_path()));
        drop(listener);
        assert!(std::fs::symlink_metadata(&path).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Upstream: `listener.zig:368  test "a Unix socket is refused in a directory others can write to, and close leaves a path that replaced it"`.
    #[test]
    fn unix_socket_is_refused_in_a_writable_directory_and_close_leaves_a_replaced_path() {
        let dir = tmp_dir("dir");
        let path = dir.join("s.sock");
        let path_text = path.to_string_lossy().into_owned();
        std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o777)).unwrap();
        assert_eq!(
            Listener::open_unix(&path_text).err(),
            Some(UnixError::ParentWritableByOthers)
        );
        std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o1777)).unwrap();
        let sticky = Listener::open_unix(&path_text).unwrap();
        drop(sticky);
        std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o700)).unwrap();
        let listener = Listener::open_unix(&path_text).unwrap();
        std::fs::remove_file(&path).unwrap();
        std::fs::write(&path, b"replacement").unwrap();
        drop(listener);
        assert!(path.exists());
        assert_eq!(std::fs::read(&path).unwrap(), b"replacement");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Port-added: a dangling symlink at the socket path is refused rather
    /// than replaced, and the directory left untouched.
    #[test]
    fn unix_socket_refuses_a_planted_symlink_without_touching_its_target() {
        let dir = tmp_dir("symlink");
        let victim = dir.join("victim");
        let path = dir.join("s.sock");
        std::os::unix::fs::symlink(&victim, &path).unwrap();
        assert_eq!(
            Listener::open_unix(path.to_string_lossy().as_ref()).err(),
            Some(UnixError::PathExists)
        );
        assert!(!victim.exists());
        assert!(std::fs::symlink_metadata(&path).unwrap().file_type().is_symlink());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
