//! Windows' long-path form: a full path past MAX_PATH opens only as
//! `\\?\C:\...` or `\\?\UNC\server\share\...`.
//!
//! Port of `zig/src/platform/win_path.zig` (111 lines), in the native
//! binary's crate under ADR-044's fold-into-the-owner principle.

/// CreateFileW's limit without the long form: 260 units, its terminating
/// zero included.
///
/// Upstream: `win_path.zig:5  pub const max_path`.
pub const MAX_PATH: usize = 260;

/// CreateDirectoryW's limit without the long form: a new folder also keeps
/// room for its short name.
///
/// Upstream: `win_path.zig:8  pub const max_dir`.
pub const MAX_DIR: usize = 248;

/// Whether a converted path of `len` units needs the long form (it is past
/// what CreateFileW takes as written).
///
/// Upstream: `win_path.zig:11  pub fn needsLong`.
pub fn needs_long(len: usize) -> bool {
    len >= MAX_PATH
}

/// Whether a folder path of `len` units needs the long form to be created.
///
/// Upstream: `win_path.zig:16  pub fn needsLongDir`.
pub fn needs_long_dir(len: usize) -> bool {
    len >= MAX_DIR
}

/// Whether the full form of `wide`, after `head` mapped absolute units, can
/// be longer than held: only a relative one.
///
/// Upstream: `win_path.zig:21  pub fn canLengthen`.
pub fn can_lengthen(head: usize, wide: &[u16]) -> bool {
    if head > 0 {
        return false;
    }
    let Some(&first) = wide.first() else {
        return false;
    };
    if first == u16::from(b'\\') || first == u16::from(b'/') {
        // A lone separator is the current drive's root and gains the drive;
        // a UNC or device stem never grows.
        return first == u16::from(b'/') || !(wide.len() > 1 && wide[1] == u16::from(b'\\'));
    }
    // X:\ is absolute, X:rel is not.
    if wide.len() > 2 && wide[1] == u16::from(b':') && drive(wide[0]) {
        return wide[2] != u16::from(b'\\');
    }
    true
}

fn drive(c: u16) -> bool {
    (u16::from(b'A')..=u16::from(b'Z')).contains(&c)
        || (u16::from(b'a')..=u16::from(b'z')).contains(&c)
}

/// `full` (normalized, absolute, backslashes) in the long form into `out`,
/// and its length; none if it does not fit.
///
/// Upstream: `win_path.zig:37  pub fn extend`.
pub fn extend(out: &mut [u16], full: &[u16]) -> Option<usize> {
    if full.starts_with(&LONG) || full.starts_with(&DEVICE) {
        return copy(out, &[full]);
    }
    if full.starts_with(&UNC) {
        return copy(out, &[&UNC_LONG, &full[2..]]);
    }
    copy(out, &[&LONG, full])
}

/// The UTF-16 of an ASCII literal, as upstream's
/// `utf8ToUtf16LeStringLiteral` gives it.
const fn wide<const N: usize>(s: &str) -> [u16; N] {
    let bytes = s.as_bytes();
    let mut out = [0u16; N];
    let mut i = 0;
    while i < N {
        out[i] = bytes[i] as u16;
        i += 1;
    }
    out
}

/// `\\?\`.
const LONG: [u16; 4] = wide("\\\\?\\");
/// `\\.\`.
const DEVICE: [u16; 4] = wide("\\\\.\\");
/// `\\`.
const UNC: [u16; 2] = wide("\\\\");
/// `\\?\UNC\`.
const UNC_LONG: [u16; 8] = wide("\\\\?\\UNC\\");

fn copy(out: &mut [u16], parts: &[&[u16]]) -> Option<usize> {
    let mut n: usize = 0;
    for p in parts {
        if n + p.len() > out.len() {
            return None;
        }
        out[n..][..p.len()].copy_from_slice(p);
        n += p.len();
    }
    Some(n)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn utf16(s: &str) -> Vec<u16> {
        s.encode_utf16().collect()
    }

    /// Mirrors win_path.zig:60: a long drive path gets `\\?\`, a UNC path
    /// `\\?\UNC\`, and a long form already written stays as it is.
    #[test]
    fn the_long_form_is_prefixed_by_kind() {
        let mut out = [0u16; 600];
        let cases = [
            ("C:\\models\\a\\b", "\\\\?\\C:\\models\\a\\b"),
            (
                "\\\\nas\\share\\models\\a",
                "\\\\?\\UNC\\nas\\share\\models\\a",
            ),
            ("\\\\?\\C:\\models", "\\\\?\\C:\\models"),
            ("\\\\?\\UNC\\nas\\share", "\\\\?\\UNC\\nas\\share"),
            ("\\\\.\\pipe\\x", "\\\\.\\pipe\\x"),
        ];
        for (input, want) in cases {
            let full = utf16(input);
            let want = utf16(want);
            let n = extend(&mut out, &full).expect("room");
            assert_eq!(&out[..n], want.as_slice(), "{input:?}");
        }
        // 4 + 4 units do not fit in 6.
        assert_eq!(extend(&mut out[..6], &utf16("C:\\x")), None);
    }

    /// Mirrors win_path.zig:83: only paths at or past 260 units take the long
    /// form.
    #[test]
    fn only_paths_at_or_past_260_units_take_the_long_form() {
        assert!(!needs_long(259));
        assert!(needs_long(260));
        assert!(needs_long(32766));
    }

    /// Mirrors win_path.zig:89: a folder created at 248 to 259 units needs
    /// the long form 12 units before a file does.
    #[test]
    fn a_folder_needs_the_long_form_earlier_than_a_file() {
        assert!(!needs_long(248));
        assert!(!needs_long_dir(247));
        assert!(needs_long_dir(248));
        assert!(needs_long_dir(259));
        assert!(!needs_long(259));
    }

    /// Mirrors win_path.zig:97: only a relative path's full form can be
    /// longer than the units held.
    #[test]
    fn only_a_relative_path_can_lengthen() {
        assert!(can_lengthen(0, &utf16("models\\q")));
        assert!(can_lengthen(0, &utf16("m")));
        assert!(can_lengthen(0, &utf16("\\root")));
        assert!(can_lengthen(0, &utf16("/root")));
        assert!(can_lengthen(0, &utf16("C:rel")));
        assert!(can_lengthen(0, &utf16("C:")));
        assert!(!can_lengthen(0, &utf16("C:\\")));
        assert!(!can_lengthen(0, &utf16("\\\\nas\\share\\m")));
        assert!(!can_lengthen(0, &utf16("\\\\?\\C:\\m")));
        assert!(!can_lengthen(0, &utf16("\\\\.\\pipe\\x")));
        assert!(!can_lengthen(64, &utf16("models\\q")));
        assert!(!can_lengthen(0, &utf16("")));
    }
}
