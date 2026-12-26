//! drama3-voice: an attested catalog file from reference WAVs and transcripts,
//! coded by `drama3-generate --encode`.
//!
//! Port of `zig/src/server/drama_voice_tool.zig` (452 lines). The Zig
//! allocator and `std.Io` file handles become owned paths and std::fs/std::process;
//! the catalog serializer stays in [`crate::drama_voice::document`].

use crate::drama_prompt::Reference;
use crate::drama_voice::{self, VoiceError};
use std::io::Write;
use std::path::Path;
use std::process::Command;

/// Written after an explicit `drama3-voice` refusal; the exit status is 2.
///
/// Upstream: `drama_voice_tool.zig:11  const usage`.
pub const USAGE: &str = "usage: drama3-voice --codec CODEC --ref-audio REF.wav --ref-text \"...\" [--ref-audio REF.wav --ref-text \"...\"]...\n                    --source-kind synthetic|self|consented --source-note \"...\" --out DIR/NAME.json\n                    [--generate drama3-generate]\n\nThe model licence forbids imitating an identifiable person's voice without their prior consent or another legal right.\n";
/// Upstream: `drama_voice_tool.zig:15  const unattested`.
pub const UNATTESTED: &str = "drama3-voice: refused, a voice file needs --source-kind synthetic, self or consented and a --source-note\n";

/// The tool's failure set: the catalog errors, its code/io errors and the
/// symlink-loop refusal the tests name.
#[derive(Debug)]
pub enum ToolError {
    Voice(VoiceError),
    Io(std::io::Error),
    BadCodes,
    /// Upstream's `error.SymLinkLoop`, from opening a link as the encoder's
    /// codes file (`O_NOFOLLOW`).
    SymLinkLoop,
}

impl From<std::io::Error> for ToolError {
    fn from(e: std::io::Error) -> ToolError {
        #[cfg(unix)]
        if e.raw_os_error() == Some(libc::ELOOP) {
            return ToolError::SymLinkLoop;
        }
        ToolError::Io(e)
    }
}

impl From<VoiceError> for ToolError {
    fn from(e: VoiceError) -> ToolError {
        ToolError::Voice(e)
    }
}

impl std::fmt::Display for ToolError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ToolError::Voice(e) => e.fmt(f),
            ToolError::Io(e) => e.fmt(f),
            ToolError::BadCodes => f.write_str("BadCodes"),
            ToolError::SymLinkLoop => f.write_str("SymLinkLoop"),
        }
    }
}

impl std::error::Error for ToolError {}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Flag {
    Codec,
    RefAudio,
    RefText,
    SourceKind,
    SourceNote,
    Out,
    Generate,
}

fn flag(s: &str) -> Option<Flag> {
    Some(match s {
        "--codec" => Flag::Codec,
        "--ref-audio" => Flag::RefAudio,
        "--ref-text" => Flag::RefText,
        "--source-kind" => Flag::SourceKind,
        "--source-note" => Flag::SourceNote,
        "--out" => Flag::Out,
        "--generate" => Flag::Generate,
        _ => return None,
    })
}

/// The validated voice document, checked by the catalog's own parser.
///
/// Upstream: `drama_voice_tool.zig:232  pub fn document`.
pub fn document(
    kind: &str,
    note: &str,
    description: &str,
    refs: &[Reference],
) -> Result<String, VoiceError> {
    let out = drama_voice::document(kind, note, description, refs);
    let _ = drama_voice::parse(out.as_bytes())?;
    if !description.is_empty() {
        let doc: serde_json::Value =
            serde_json::from_str(&out).map_err(|_| VoiceError::BadVoice)?;
        let _ = drama_voice::describe_doc(&doc)?;
    }
    Ok(out)
}

fn refuse(err: &mut dyn Write, message: &str) -> Result<u8, ToolError> {
    err.write_all(message.as_bytes())?;
    Ok(2)
}

fn parent_dir(out: &str) -> String {
    match Path::new(out).parent().and_then(|p| p.to_str()) {
        Some(p) if !p.is_empty() => p.to_string(),
        _ => ".".to_string(),
    }
}

fn base_name(out: &str) -> Result<String, ToolError> {
    Path::new(out)
        .file_name()
        .and_then(|s| s.to_str())
        .map(str::to_string)
        .ok_or(ToolError::BadCodes)
}

/// The tool's one run: parses `argv`, validates the attestation, encodes the
/// references into a private work directory and publishes the catalog file.
///
/// Upstream: `drama_voice_tool.zig:35  pub fn run`.
pub fn run(argv: &[&str], err: &mut dyn Write) -> Result<u8, ToolError> {
    if argv.len() % 2 != 0 {
        return refuse(err, USAGE);
    }
    let mut codec: Option<&str> = None;
    let mut audio: Vec<&str> = Vec::new();
    let mut texts: Vec<&str> = Vec::new();
    let mut kind: Option<&str> = None;
    let mut note: Option<&str> = None;
    let mut out: Option<&str> = None;
    let mut generate = "drama3-generate";
    let mut i = 0usize;
    while i < argv.len() {
        let v = argv[i + 1];
        let Some(f) = flag(argv[i]) else {
            return refuse(err, USAGE);
        };
        match f {
            Flag::Codec => codec = Some(v),
            Flag::RefAudio => audio.push(v),
            Flag::RefText => texts.push(v),
            Flag::SourceKind => kind = Some(v),
            Flag::SourceNote => note = Some(v),
            Flag::Out => out = Some(v),
            Flag::Generate => generate = v,
        }
        i += 2;
    }
    let (Some(codec), Some(out)) = (codec, out) else {
        return refuse(err, USAGE);
    };
    if audio.len() != texts.len() {
        return refuse(err, USAGE);
    }
    let base = base_name(out)?;
    if !base.ends_with(".json")
        || !drama_voice::valid_name(&base[..base.len() - 5])
    {
        return refuse(
            err,
            "drama3-voice: refused, --out must be NAME.json with a catalog name other than default\n",
        );
    }
    let (Some(kind), Some(note)) = (kind, note) else {
        return refuse(err, UNATTESTED);
    };
    let placeholder = [0i32; 10];
    let refs: Vec<Reference> = texts
        .iter()
        .map(|text| Reference {
            transcript: (*text).to_string(),
            codes: vec![placeholder],
        })
        .collect();
    if let Err(e) = document(kind, note, "", &refs) {
        return match e {
            VoiceError::MissingAttestation => refuse(err, UNATTESTED),
            VoiceError::BadVoice => refuse(
                err,
                "drama3-voice: refused, give 1 to 4 references, each a transcript a speech request accepts\n",
            ),
            other => Err(ToolError::Voice(other)),
        };
    }

    let parent_path = parent_dir(out);
    let parent = Path::new(&parent_path);
    // Trust the encoder and same-UID processes; isolate stale paths, other
    // users and concurrent runs.
    let mut work_name = String::new();
    for _ in 0..64 {
        let mut nonce = [0u8; 8];
        getrandom::fill(&mut nonce).map_err(|_| {
            ToolError::Io(std::io::Error::other("the OS random source"))
        })?;
        let name = format!(".{base}.{:016x}", u64::from_ne_bytes(nonce));
        let mut builder = std::fs::DirBuilder::new();
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt;
            builder.mode(0o700);
        }
        match builder.create(parent.join(&name)) {
            Ok(()) => {
                work_name = name;
                break;
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e.into()),
        }
    }
    if work_name.is_empty() {
        return Err(ToolError::Io(std::io::Error::new(
            std::io::ErrorKind::AlreadyExists,
            "no private work directory",
        )));
    }
    let work_path = parent.join(&work_name);
    let work_str = work_path.to_string_lossy().into_owned();

    let result = encode(
        err,
        generate,
        codec,
        &audio,
        &mut refs.clone(),
        kind,
        note,
        parent,
        &work_path,
        &base,
    );
    match result {
        Ok(status) => {
            let cleanup = cleanup(parent, &work_path);
            if let Err(e) = cleanup {
                let published = status == 0;
                let _ = writeln!(
                    err,
                    "drama3-voice: {} for {work_str}: {e}",
                    if published {
                        "WARNING: cleanup failed"
                    } else {
                        "cleanup failed"
                    }
                );
            }
            Ok(status)
        }
        Err(e) => {
            if let Err(ce) = cleanup(parent, &work_path) {
                let _ = writeln!(err, "drama3-voice: cleanup failed for {work_str}: {ce}");
            }
            Err(e)
        }
    }
}

fn cleanup(parent: &Path, work: &Path) -> std::io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(work, std::fs::Permissions::from_mode(0o700))?;
    }
    std::fs::remove_dir_all(work)?;
    let _ = parent;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn encode(
    err: &mut dyn Write,
    generate: &str,
    codec: &str,
    audio: &[&str],
    refs: &mut [Reference],
    kind: &str,
    note: &str,
    parent: &Path,
    work_path: &Path,
    base: &str,
) -> Result<u8, ToolError> {
    for (r, (reference, wav)) in refs.iter_mut().zip(audio.iter()).enumerate() {
        let name = format!("{r}.codes");
        let codes_path = work_path.join(&name);
        let status = match Command::new(generate)
            .arg("--codec")
            .arg(codec)
            .arg("--ref-audio")
            .arg(wav)
            .arg("--encode")
            .arg(&codes_path)
            .status()
        {
            Ok(s) => s,
            Err(e) => {
                let _ = writeln!(err, "drama3-voice: cannot run {generate}: {e}");
                return Ok(1);
            }
        };
        if !status.success() {
            let why = match status.code() {
                Some(code) => format!("exited with code {code}"),
                None => "was terminated by a signal".to_string(),
            };
            let _ = writeln!(
                err,
                "drama3-voice: {generate} {why} encoding {wav}"
            );
            return Ok(1);
        }
        let mut options = std::fs::OpenOptions::new();
        options.read(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.custom_flags(libc::O_NOFOLLOW);
        }
        let file = match options.open(&codes_path) {
            Ok(f) => f,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                let _ = writeln!(
                    err,
                    "drama3-voice: {generate} wrote no codes for {wav}"
                );
                return Ok(1);
            }
            Err(e) => return Err(e.into()),
        };
        let limit = 40usize.saturating_mul(drama_voice::MAX_FRAMES) + 1;
        let mut bytes = Vec::new();
        use std::io::Read as _;
        file.take(limit as u64).read_to_end(&mut bytes)?;
        if bytes.len() > 40 * drama_voice::MAX_FRAMES || bytes.len() % 40 != 0 {
            return Err(ToolError::BadCodes);
        }
        let mut codes: Vec<[i32; 10]> = Vec::with_capacity(bytes.len() / 40);
        for chunk in bytes.chunks_exact(40) {
            let mut frame = [0i32; 10];
            for (i, code) in frame.iter_mut().enumerate() {
                *code = i32::from_ne_bytes([
                    chunk[i * 4],
                    chunk[i * 4 + 1],
                    chunk[i * 4 + 2],
                    chunk[i * 4 + 3],
                ]);
            }
            codes.push(frame);
        }
        reference.codes = codes;
    }
    let bytes = document(kind, note, "", refs)?;
    let staged = work_path.join(base);
    {
        let mut options = std::fs::OpenOptions::new();
        options.write(true).create_new(true);
        let mut file = options.open(&staged)?;
        file.write_all(bytes.as_bytes())?;
    }
    std::fs::rename(&staged, parent.join(base))?;
    Ok(0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::os::unix::fs::PermissionsExt;
    use std::os::unix::fs::symlink;
    use std::path::PathBuf;

    struct Case {
        dir: PathBuf,
        err: Vec<u8>,
    }

    impl Case {
        fn new(tag: &str) -> Case {
            let dir = std::env::temp_dir().join(format!(
                "tf-voice-tool-{tag}-{}-{}",
                std::process::id(),
                crate::clock::now_ns()
            ));
            let _ = fs::remove_dir_all(&dir);
            fs::create_dir_all(&dir).unwrap();
            Case {
                dir,
                err: Vec::new(),
            }
        }
        fn path(&self, name: &str) -> String {
            self.dir.join(name).to_string_lossy().into_owned()
        }
        fn script(&self, name: &str, text: &str) -> String {
            let path = self.dir.join(name);
            fs::write(&path, text).unwrap();
            fs::set_permissions(&path, fs::Permissions::from_mode(0o755)).unwrap();
            path.to_string_lossy().into_owned()
        }
        fn call(&mut self, parts: &[&str]) -> Result<u8, ToolError> {
            self.err.clear();
            run(parts, &mut self.err)
        }
        fn read(&self, name: &str) -> Vec<u8> {
            fs::read(self.dir.join(name)).unwrap()
        }
        fn leftovers(&self) -> usize {
            fs::read_dir(&self.dir)
                .unwrap()
                .filter_map(Result::ok)
                .filter(|e| {
                    e.file_name()
                        .to_string_lossy()
                        .starts_with(".tone.json.")
                })
                .count()
        }
    }

    impl Drop for Case {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.dir);
        }
    }

    fn le(v: u32) -> [u8; 4] {
        v.to_le_bytes()
    }

    /// A 0.1 s 440 Hz tone as 16-bit mono 44.1 kHz PCM.
    fn tone() -> Vec<u8> {
        let n = 4410usize;
        let mut wav = vec![0u8; 44 + 2 * n];
        wav[0..4].copy_from_slice(b"RIFF");
        wav[4..8].copy_from_slice(&le(36 + 2 * n as u32));
        wav[8..16].copy_from_slice(b"WAVEfmt ");
        wav[16..20].copy_from_slice(&le(16));
        wav[20..24].copy_from_slice(&le(1 | 1 << 16));
        wav[24..28].copy_from_slice(&le(44100));
        wav[28..32].copy_from_slice(&le(2 * 44100));
        wav[32..36].copy_from_slice(&le(2 | 16 << 16));
        wav[36..40].copy_from_slice(b"data");
        wav[40..44].copy_from_slice(&le(2 * n as u32));
        for i in 0..n {
            let s = 8192.0
                * (2.0 * std::f32::consts::PI * 440.0 * i as f32 / 44100.0).sin();
            let v = s.round() as i16;
            wav[44 + 2 * i..46 + 2 * i].copy_from_slice(&v.to_le_bytes());
        }
        wav
    }

    /// Upstream: `drama_voice_tool.zig:306  test "voice tool: a synthetic tone's encoder codes become an attested file the catalog loads"`.
    #[test]
    fn voice_tool_a_synthetic_tones_encoder_codes_become_an_attested_file_the_catalog_loads() {
        let mut c = Case::new("ok");
        let mut codes_bytes = Vec::new();
        for f in 0..3usize {
            for i in 0..10usize {
                let cap = if i == 0 { 4096usize } else { 1024usize };
                let code = ((f * 10 + i) * 389 % cap) as i32;
                codes_bytes.extend_from_slice(&code.to_ne_bytes());
            }
        }
        fs::write(c.dir.join("grid.codes"), &codes_bytes).unwrap();
        fs::write(c.dir.join("tone.wav"), tone()).unwrap();
        let wav = c.path("tone.wav");
        let grid = c.path("grid.codes");
        let script = format!(
            "#!/bin/sh\n[ \"$1 $2 $3 $5\" = '--codec synthetic.pth --ref-audio --encode' ] && [ ! -e \"$6\" ] && cmp -s \"$4\" '{wav}' && exec cp '{grid}' \"$6\"\nexit 3\n"
        );
        let encoder = c.script("encoder", &script);
        let out = c.path("tone.json");
        fs::write(c.dir.join("unrelated.txt"), b"unrelated").unwrap();
        symlink("unrelated.txt", c.dir.join("tone.json")).unwrap();
        let text0 = "<|speaker:0|> A small cloud passes.";
        let text1 = "\u{3000}<|speaker:15|> Rain taps on a tin roof.";
        let status = c
            .call(&[
                "--codec",
                "synthetic.pth",
                "--generate",
                &encoder,
                "--ref-audio",
                &wav,
                "--ref-text",
                text0,
                "--ref-audio",
                &wav,
                "--ref-text",
                text1,
                "--source-kind",
                "synthetic",
                "--source-note",
                "A generated 440 Hz tone.",
                "--out",
                &out,
            ])
            .unwrap();
        assert_eq!(status, 0, "{}", String::from_utf8_lossy(&c.err));
        assert!(c.err.is_empty(), "{}", String::from_utf8_lossy(&c.err));
        assert_eq!(c.leftovers(), 0);
        assert_eq!(c.read("unrelated.txt"), b"unrelated");
        let meta = fs::symlink_metadata(c.dir.join("tone.json")).unwrap();
        assert!(meta.file_type().is_file());
        let loaded = drama_voice::load(&c.dir).unwrap();
        assert_eq!(loaded[0].name, "tone");
        let mut frames: Vec<[i32; 10]> = Vec::new();
        for chunk in codes_bytes.chunks_exact(40) {
            let mut frame = [0i32; 10];
            for (i, code) in frame.iter_mut().enumerate() {
                *code = i32::from_ne_bytes(chunk[i * 4..i * 4 + 4].try_into().unwrap());
            }
            frames.push(frame);
        }
        for (got, text) in loaded[0].references.iter().zip([text0, text1]) {
            assert_eq!(got.transcript, text);
            assert_eq!(got.codes, frames);
        }
        let doc: serde_json::Value = serde_json::from_slice(&c.read("tone.json")).unwrap();
        assert_eq!(doc["source"]["kind"], "synthetic");
        assert_eq!(doc["source"]["note"], "A generated 440 Hz tone.");
    }

    /// Upstream: `drama_voice_tool.zig:351  test "voice tool: refusals happen before encoding and encoder failures leave existing files alone"`.
    #[test]
    fn voice_tool_refusals_happen_before_encoding_and_encoder_failures_leave_existing_files_alone() {
        let mut c = Case::new("refuse");
        fs::write(c.dir.join("tone.json"), b"previous voice").unwrap();
        let zero_frame = [0u8; 40];
        fs::write(c.dir.join("tone.json.codes"), zero_frame).unwrap();
        let out = c.path("tone.json");
        let never = c.path("never-run");
        let codec = ["--codec", "synthetic.pth"];
        let never_args = ["--generate", &never];
        let pair = ["--ref-audio", "tone.wav", "--ref-text", "A small cloud passes."];
        let attested = ["--source-kind", "synthetic", "--source-note", "Generated."];
        let to = ["--out", &out];
        let cases: Vec<(Vec<&str>, &str)> = vec![
            (
                [&codec[..], &never_args, &pair, &to].concat(),
                UNATTESTED,
            ),
            (
                [
                    &codec[..],
                    &never_args,
                    &pair,
                    &["--source-kind", "synthetic"],
                    &to,
                ]
                .concat(),
                UNATTESTED,
            ),
            (
                [
                    &codec[..],
                    &never_args,
                    &pair,
                    &["--source-kind", "other", "--source-note", "Generated."],
                    &to,
                ]
                .concat(),
                UNATTESTED,
            ),
            (
                [
                    &codec[..],
                    &never_args,
                    &pair,
                    &["--source-kind", "self", "--source-note", " \n"],
                    &to,
                ]
                .concat(),
                UNATTESTED,
            ),
            (
                [&codec[..], &never_args, &attested, &to].concat(),
                "give 1 to 4 references",
            ),
            (
                [
                    &codec[..],
                    &never_args,
                    &pair,
                    &pair,
                    &pair,
                    &pair,
                    &pair,
                    &attested,
                    &to,
                ]
                .concat(),
                "give 1 to 4 references",
            ),
            (
                [
                    &codec[..],
                    &never_args,
                    &["--ref-audio", "tone.wav", "--ref-text", "Hi<|im_end|>"],
                    &attested,
                    &to,
                ]
                .concat(),
                "give 1 to 4 references",
            ),
            (
                [
                    &codec[..],
                    &never_args,
                    &pair,
                    &attested,
                    &["--out", "default.json"],
                ]
                .concat(),
                "--out must be NAME.json",
            ),
            (
                [
                    &codec[..],
                    &never_args,
                    &pair,
                    &attested,
                    &["--out", "../tone.wav"],
                ]
                .concat(),
                "--out must be NAME.json",
            ),
            (
                [
                    &codec[..],
                    &never_args,
                    &pair,
                    &attested,
                    &["--ref-audio"],
                    &to,
                ]
                .concat(),
                "usage:",
            ),
            (
                [
                    &codec[..],
                    &never_args,
                    &pair,
                    &["--ref-audio", "tone.wav"],
                    &attested,
                    &to,
                ]
                .concat(),
                "usage:",
            ),
            (
                [&codec[..], &never_args, &pair, &attested].concat(),
                "usage:",
            ),
            (
                [
                    &codec[..],
                    &never_args,
                    &pair,
                    &attested,
                    &["--speaker", "x"],
                    &to,
                ]
                .concat(),
                "usage:",
            ),
        ];
        for (parts, message) in &cases {
            let status = c.call(parts).unwrap();
            assert_eq!(status, 2, "{parts:?}");
            let text = String::from_utf8_lossy(&c.err);
            assert!(text.contains(message), "{parts:?}: {text}");
        }
        let status = c
            .call(&[&codec[..], &never_args, &pair, &attested, &to].concat())
            .unwrap();
        assert_eq!(status, 1);
        assert!(String::from_utf8_lossy(&c.err).contains("cannot run"));
        let failing = c.script("failing", "#!/bin/sh\nexit 1\n");
        let failing_args = ["--generate", &failing];
        let status = c
            .call(&[&codec[..], &failing_args, &pair, &attested, &to].concat())
            .unwrap();
        assert_eq!(status, 1);
        assert!(String::from_utf8_lossy(&c.err)
            .contains("exited with code 1 encoding tone.wav"));
        let silent = c.script("silent", "#!/bin/sh\nexit 0\n");
        let silent_args = ["--generate", &silent];
        let status = c
            .call(&[&codec[..], &silent_args, &pair, &attested, &to].concat())
            .unwrap();
        assert_eq!(status, 1);
        assert!(String::from_utf8_lossy(&c.err).contains("wrote no codes for tone.wav"));
        let short = c.script("short", "#!/bin/sh\nprintf abc > \"$6\"\n");
        let short_args = ["--generate", &short];
        let result = c.call(&[&codec[..], &short_args, &pair, &attested, &to].concat());
        assert!(matches!(result, Err(ToolError::BadCodes)));
        let wide = c.script(
            "wide",
            "#!/bin/sh\nhead -c 40 /dev/zero | tr '\\0' '\\377' > \"$6\"\n",
        );
        let wide_args = ["--generate", &wide];
        let result = c.call(&[&codec[..], &wide_args, &pair, &attested, &to].concat());
        assert!(matches!(
            result,
            Err(ToolError::Voice(VoiceError::BadVoice))
        ));
        let link_target = c.path("tone.json.codes");
        let linked_script = format!("#!/bin/sh\nln -s \"{link_target}\" \"$6\"\n");
        let linked = c.script("linked", &linked_script);
        let linked_args = ["--generate", &linked];
        let result = c.call(&[&codec[..], &linked_args, &pair, &attested, &to].concat());
        assert!(matches!(result, Err(ToolError::SymLinkLoop)), "{result:?}");
        assert_eq!(c.read("tone.json"), b"previous voice");
        assert_eq!(c.read("tone.json.codes"), zero_frame);
        assert_eq!(c.leftovers(), 0);
    }

    /// Upstream: `drama_voice_tool.zig:403  test "voice tool: cleanup restores private directory permissions after encoder exit"` (Linux).
    #[cfg(target_os = "linux")]
    #[test]
    fn voice_tool_cleanup_restores_private_directory_permissions_after_encoder_exit() {
        if unsafe { libc::geteuid() } == 0 {
            return;
        }
        for exit_code in [0, 1] {
            let mut c = Case::new("deny");
            let text = format!(
                "#!/bin/sh\nprintf x > \"$6\"\nchmod 000 \"$(dirname \"$6\")\"\nexit {exit_code}\n"
            );
            let encoder = c.script("deny", &text);
            let out = c.path("tone.json");
            let result = c.call(&[
                "--codec",
                "synthetic.pth",
                "--generate",
                &encoder,
                "--ref-audio",
                "tone.wav",
                "--ref-text",
                "A small cloud passes.",
                "--source-kind",
                "synthetic",
                "--source-note",
                "Generated.",
                "--out",
                &out,
            ]);
            match result {
                Ok(status) => assert_eq!(status, 1),
                Err(ToolError::Io(e)) => assert_eq!(e.kind(), std::io::ErrorKind::PermissionDenied),
                Err(e) => panic!("unexpected {e:?}"),
            }
            assert_eq!(c.leftovers(), 0);
        }
    }

    /// Upstream: `drama_voice_tool.zig:424  test "voice tool: cleanup failure warns after publication and accompanies encoder failure"` (Linux).
    #[cfg(target_os = "linux")]
    #[test]
    fn voice_tool_cleanup_failure_warns_after_publication_and_accompanies_encoder_failure() {
        if unsafe { libc::geteuid() } == 0 {
            return;
        }
        for exit_code in [0, 1] {
            let mut c = Case::new("leftovers");
            fs::write(c.dir.join("tone.json"), b"previous").unwrap();
            let work_path_file = c.path("work-path");
            let text = format!(
                "#!/bin/sh\nset -eu\ndir=$(dirname \"$6\")\nmkdir \"$dir/nested\"\nprintf x > \"$dir/nested/file\"\nchmod 500 \"$dir/nested\"\nprintf '%s' \"$dir\" > '{work_path_file}'\nhead -c 40 /dev/zero > \"$6\"\nexit {exit_code}\n"
            );
            let encoder = c.script("leftovers", &text);
            let out = c.path("tone.json");
            let result = c.call(&[
                "--codec",
                "synthetic.pth",
                "--generate",
                &encoder,
                "--ref-audio",
                "tone.wav",
                "--ref-text",
                "A small cloud passes.",
                "--source-kind",
                "synthetic",
                "--source-note",
                "Generated.",
                "--out",
                &out,
            ]);
            let work_path = String::from_utf8_lossy(&c.read("work-path")).into_owned();
            let nested = Path::new(&work_path).join("nested");
            let _ = fs::set_permissions(&nested, fs::Permissions::from_mode(0o700));
            match result {
                Ok(status) => assert_eq!(status, exit_code),
                Err(e) => panic!("unexpected {e:?}"),
            }
            assert_eq!(c.leftovers(), 1);
            let err = String::from_utf8_lossy(&c.err);
            assert!(err.contains(&work_path));
            assert!(err.contains("cleanup failed"));
            if exit_code == 0 {
                assert!(err.contains("WARNING"));
                let _ = drama_voice::parse(&c.read("tone.json")).unwrap();
            } else {
                assert!(err.contains("exited with code 1"));
                assert_eq!(c.read("tone.json"), b"previous");
            }
            let _ = fs::remove_dir_all(&work_path);
        }
    }
}
