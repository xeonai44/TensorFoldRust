//! `pull REPO --tfq5 PROFILE [--node R/N] --dir DIR`: native multi-profile
//! TFQ5 range puller with XXH64 checks.
//!
//! Port of `zig/src/cli/pull_tfq5.zig` (422 lines), `pull_tfq5_plan.zig` and
//! `pull_tfq5_manifest.zig`. Network transport uses ureq where the Zig stack
//! uses its own socket vtable; the planner, manifest, shard writer and local
//! transport are exact ports.

pub mod manifest;
pub mod plan;

use crate::pull_auth::Auth;
use crate::pull_route;
use manifest::{FileEntry, Manifest, ShardTensorInput, write_tfp5_shard};
use plan::{
    NodeSpec, TensorRangePlan, plan_tensor_ranges, resolve_allocation, verify_hash,
    verify_tensor_words,
};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

/// The TFQ5 puller's refusals, named as upstream's errors.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadFlags,
    BadTfq5Node,
    BadTfq5Profile,
    InvalidTfq5Geometry,
    InvalidTfq5Manifest,
    UnsupportedTfq5Schema,
    RateNotAvailable,
    UnknownTfq5Profile,
    ChecksumMismatch,
    SnapshotPath,
    SizeMismatch,
    ShortRange,
    RangeUnsupported,
    HubStatus,
    ReadFailed,
    HubDenied,
    HttpRedirectLocationMissing,
    RelativeRedirect,
    HubCredentialRedirect,
    ProxyUnsupported,
    Io,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::BadFlags => "BadFlags",
            Error::BadTfq5Node => "BadTfq5Node",
            Error::BadTfq5Profile => "BadTfq5Profile",
            Error::InvalidTfq5Geometry => "InvalidTfq5Geometry",
            Error::InvalidTfq5Manifest => "InvalidTfq5Manifest",
            Error::UnsupportedTfq5Schema => "UnsupportedTfq5Schema",
            Error::RateNotAvailable => "RateNotAvailable",
            Error::UnknownTfq5Profile => "UnknownTfq5Profile",
            Error::ChecksumMismatch => "ChecksumMismatch",
            Error::SnapshotPath => "SnapshotPath",
            Error::SizeMismatch => "SizeMismatch",
            Error::ShortRange => "ShortRange",
            Error::RangeUnsupported => "RangeUnsupported",
            Error::HubStatus => "HubStatus",
            Error::ReadFailed => "ReadFailed",
            Error::HubDenied => "HubDenied",
            Error::HttpRedirectLocationMissing => "HttpRedirectLocationMissing",
            Error::RelativeRedirect => "RelativeRedirect",
            Error::HubCredentialRedirect => "HubCredentialRedirect",
            Error::ProxyUnsupported => "ProxyUnsupported",
            Error::Io => "Io",
        })
    }
}

impl std::error::Error for Error {}

impl From<Error> for std::io::Error {
    fn from(e: Error) -> std::io::Error {
        std::io::Error::other(e.to_string())
    }
}

/// Upstream: `pull_tfq5.zig:13  pub const Options`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Options {
    pub profile: String,
    pub node: NodeSpec,
    pub dir: String,
}

/// Upstream: `pull_tfq5.zig:19  pub const PullStats`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PullStats {
    pub bytes_fetched: u64,
    pub resumed_bytes: u64,
    pub range_requests: u32,
    pub full_requests: u32,
    pub shard_bytes: u64,
    pub avg_bpw: f64,
    pub tensor_count: usize,
}

/// Parses `--tfq TIER|GIB [--node R/N] --dir DIR` (with `--tfq5` alias); returns null when absent.
///
/// Upstream: `pull_tfq5.zig:32  pub fn parseFlags`.
///
/// # Errors
/// [`Error::BadFlags`] for a malformed pair, unknown flag or absent profile/dir.
pub fn parse_flags(args: &[&str]) -> Result<Option<Options>, Error> {
    let has_tfq = args.iter().any(|arg| is_tfq_flag(arg));
    if !has_tfq {
        return Ok(None);
    }
    let mut o = Options {
        profile: String::new(),
        node: NodeSpec::default(),
        dir: String::new(),
    };
    let mut i = 0usize;
    while i < args.len() {
        if i + 1 >= args.len() {
            return Err(Error::BadFlags);
        }
        let k = args[i];
        let v = args[i + 1];
        if is_tfq_flag(k) {
            o.profile = v.to_string();
        } else if k == "--node" {
            o.node = NodeSpec::parse(v.as_bytes()).map_err(|_| Error::BadFlags)?;
        } else if k == "--dir" {
            o.dir = v.to_string();
        } else {
            return Err(Error::BadFlags);
        }
        i += 2;
    }
    if o.profile.is_empty()
        || o.dir.is_empty()
        || plan::parse_profile_spec(&o.profile).is_err()
    {
        return Err(Error::BadFlags);
    }
    Ok(Some(o))
}

fn is_tfq_flag(arg: &str) -> bool {
    arg == "--tfq" || arg == "--tfq5"
}

pub enum Source {
    Local(PathBuf),
    Http { base_url: String, auth: Auth },
}

struct Transport {
    src: Source,
    stats: PullStats,
}

/// A ureq agent routed by `pull_route` (proxy per scheme, NO_PROXY, timeouts).
///
/// Port-added: the Zig stack applied `pull_route` in its socket vtable; ureq
/// gets one agent per origin so a redirect hop picks its own route.
fn http_agent_for(url: &str) -> Result<ureq::Agent, Error> {
    if let Some(o) = pull_route::origin_of(url) {
        if pull_route::note(o.tls, &o.host, o.port).is_err() {
            return Err(Error::HubStatus);
        }
    }
    pull_route::ureq_agent(&pull_route::settings(), url).ok_or(Error::ProxyUnsupported)
}

fn http_request(
    method: &str,
    url: &str,
    auth: &Auth,
    headers: &[(&str, &str)],
) -> Result<ureq::Response, Error> {
    let agent = http_agent_for(url)?;
    let mut req = agent.request(method, url);
    if let Some(h) = auth.header(url) {
        req = req.set("Authorization", h);
    }
    req = req.set("Accept-Encoding", "identity");
    for (k, v) in headers {
        req = req.set(k, v);
    }
    match req.call() {
        Ok(r) => Ok(r),
        Err(ureq::Error::Status(_, r)) => Ok(r),
        Err(e) => {
            pull_route::record_transport_failure(url, &e);
            Err(Error::HubStatus)
        }
    }
}

fn resolve_link(url: &str, auth: &Auth) -> Result<String, Error> {
    let response = http_request("HEAD", url, auth, &[])?;
    let status = response.status();
    if (300..400).contains(&status) {
        let to = response
            .header("location")
            .ok_or(Error::HttpRedirectLocationMissing)?;
        if auth.reflects(to) {
            return Err(Error::HubCredentialRedirect);
        }
        if !to.starts_with("https://") && !to.starts_with("http://") {
            return Err(Error::RelativeRedirect);
        }
        return Ok(to.to_string());
    }
    if status != 200 {
        return Err(Error::HubStatus);
    }
    Ok(url.to_string())
}

fn http_get_full(url: &str, auth: &Auth) -> Result<Vec<u8>, Error> {
    let link = resolve_link(url, auth)?;
    let response = http_request("GET", &link, auth, &[])?;
    if response.status() != 200 {
        return Err(Error::HubStatus);
    }
    let mut out = Vec::new();
    let mut reader = response.into_reader().take((256 << 20) + 1);
    reader.read_to_end(&mut out).map_err(|_| Error::ReadFailed)?;
    if out.len() > 256 << 20 {
        return Err(Error::ReadFailed);
    }
    Ok(out)
}

fn http_get_range(
    url: &str,
    auth: &Auth,
    first: u64,
    len: usize,
) -> Result<Vec<u8>, Error> {
    let link = resolve_link(url, auth)?;
    let range = format!("bytes={first}-{}", first + len as u64 - 1);
    let response = http_request("GET", &link, auth, &[("Range", &range)])?;
    if response.status() != 206 {
        return Err(Error::RangeUnsupported);
    }
    let mut out = vec![0u8; len];
    let mut reader = response.into_reader();
    let mut done = 0usize;
    while done < len {
        match reader.read(&mut out[done..]) {
            Ok(0) => return Err(Error::ShortRange),
            Ok(n) => done += n,
            Err(_) => return Err(Error::ReadFailed),
        }
    }
    Ok(out)
}

impl Transport {
    fn fetch_full(&mut self, rel_path: &str) -> Result<Vec<u8>, Error> {
        if !snapshot_path_ok(rel_path) {
            return Err(Error::SnapshotPath);
        }
        match &self.src {
            Source::Local(root) => {
                let p = root.join(rel_path);
                let mut data = Vec::new();
                std::fs::File::open(p)
                    .map_err(|_| Error::Io)?
                    .take((256 << 20) + 1)
                    .read_to_end(&mut data)
                    .map_err(|_| Error::Io)?;
                if data.len() > 256 << 20 {
                    return Err(Error::Io);
                }
                self.stats.bytes_fetched += data.len() as u64;
                self.stats.full_requests += 1;
                Ok(data)
            }
            Source::Http { base_url, auth } => {
                let url = format!("{base_url}/{rel_path}");
                let data = http_get_full(&url, auth)?;
                self.stats.bytes_fetched += data.len() as u64;
                self.stats.full_requests += 1;
                Ok(data)
            }
        }
    }

    /// Streams `rel_path` directly into `part_path` in 4 MiB chunks and returns `(bytes, xxh64)`.
    ///
    /// Upstream: `pull_tfq5.zig:102  fn streamToFile`.
    fn stream_to_file(&mut self, rel_path: &str, part_path: &Path) -> Result<(u64, u64), Error> {
        if !snapshot_path_ok(rel_path) {
            return Err(Error::SnapshotPath);
        }
        let mut out_f = std::fs::File::create(part_path).map_err(|_| Error::Io)?;
        let mut hasher = tensorfold_core::xxhash64::Hasher::init(0);
        let mut written: u64 = 0;
        let mut buf = vec![0u8; 4 << 20];
        let result: Result<(), Error> = (|| {
            match &self.src {
                Source::Local(root) => {
                    let p = root.join(rel_path);
                    let mut in_f = std::fs::File::open(p).map_err(|_| Error::Io)?;
                    let total = in_f.metadata().map_err(|_| Error::Io)?.len();
                    while written < total {
                        let take = ((total - written) as usize).min(buf.len());
                        let got = in_f.read(&mut buf[..take]).map_err(|_| Error::Io)?;
                        if got == 0 {
                            break;
                        }
                        hasher.update(&buf[..got]);
                        out_f.write_all(&buf[..got]).map_err(|_| Error::Io)?;
                        written += got as u64;
                    }
                }
                Source::Http { base_url, auth } => {
                    let url = format!("{base_url}/{rel_path}");
                    let link = resolve_link(&url, auth)?;
                    let response = http_request("GET", &link, auth, &[])?;
                    if response.status() != 200 {
                        return Err(Error::HubStatus);
                    }
                    let mut reader = response.into_reader();
                    loop {
                        let got = reader.read(&mut buf).map_err(|_| Error::ReadFailed)?;
                        if got == 0 {
                            break;
                        }
                        hasher.update(&buf[..got]);
                        out_f.write_all(&buf[..got]).map_err(|_| Error::Io)?;
                        written += got as u64;
                    }
                }
            }
            Ok(())
        })();
        if let Err(e) = result {
            out_f.sync_all().ok();
            let _ = std::fs::remove_file(part_path);
            return Err(e);
        }
        drop(out_f);
        self.stats.bytes_fetched += written;
        self.stats.full_requests += 1;
        Ok((written, hasher.final_()))
    }

    /// Upstream: `pull_tfq5.zig:139  fn fetchRange`.
    fn fetch_range(&mut self, rel_path: &str, off: u64, len: u64) -> Result<Vec<u8>, Error> {
        if !snapshot_path_ok(rel_path) {
            return Err(Error::SnapshotPath);
        }
        if len == 0 {
            return Ok(Vec::new());
        }
        let out = match &self.src {
            Source::Local(root) => {
                let p = root.join(rel_path);
                let mut f = std::fs::File::open(p).map_err(|_| Error::Io)?;
                f.seek(SeekFrom::Start(off)).map_err(|_| Error::Io)?;
                let mut out = vec![0u8; usize::try_from(len).map_err(|_| Error::Io)?];
                f.read_exact(&mut out).map_err(|_| Error::ShortRange)?;
                out
            }
            Source::Http { base_url, auth } => {
                let url = format!("{base_url}/{rel_path}");
                http_get_range(&url, auth, off, len as usize)?
            }
        };
        self.stats.bytes_fetched += out.len() as u64;
        self.stats.range_requests += 1;
        Ok(out)
    }

    fn fetch_ranges(
        &mut self,
        rel_path: &str,
        ranges: &[plan::ByteRange],
        total: u64,
    ) -> Result<Vec<u8>, Error> {
        if total == 0 {
            return Ok(Vec::new());
        }
        let total = usize::try_from(total).map_err(|_| Error::Io)?;
        let mut out = vec![0u8; total];
        let mut pos: usize = 0;
        for r in ranges {
            let chunk = self.fetch_range(rel_path, r.off, r.len)?;
            if pos + chunk.len() > out.len() {
                return Err(Error::ShortRange);
            }
            out[pos..pos + chunk.len()].copy_from_slice(&chunk);
            pos += chunk.len();
        }
        if pos != out.len() {
            return Err(Error::ShortRange);
        }
        Ok(out)
    }
}

/// `pull REPO --tfq5 PROFILE [--node R/N] --dir DIR`: local dir, `file://`,
/// `http(s)://`, or HF repo.
///
/// Upstream: `pull_tfq5.zig:183  pub fn run`.
///
/// # Errors
/// The pull's refusal or the writers' I/O error.
pub fn run(
    out: &mut dyn Write,
    err_out: &mut dyn Write,
    env: Option<&crate::pull_auth::EnvMap>,
    spec: &str,
    o: Options,
) -> Result<u8, std::io::Error> {
    if let Some(local_dir) = local_repo_path(spec) {
        let stats = match execute_pull(Some(out), Source::Local(local_dir), &o) {
            Ok(s) => s,
            Err(e) => {
                report_failure(err_out, spec, e)?;
                return Ok(1);
            }
        };
        print_done(out, spec, &o, &stats)?;
        return Ok(0);
    }

    let Some(auth) = Auth::init(env, err_out)? else {
        return Ok(1);
    };
    if let Err(e) = pull_route::configure(env) {
        pull_route::refusal(err_out, e)?;
        return Ok(2);
    }
    let base_url = if spec.starts_with("http://") || spec.starts_with("https://") {
        spec.trim_end_matches('/').to_string()
    } else {
        let (repo, rev) = match spec.find('@') {
            Some(i) => (&spec[..i], &spec[i + 1..]),
            None => (spec, "main"),
        };
        let sha = match resolve_revision(&auth, repo, rev) {
            Ok(s) => s,
            Err(Error::HubDenied) => return auth.refuse(err_out, repo),
            Err(e) => {
                writeln!(err_out, "{repo}@{rev}: revision lookup failed ({e})")?;
                if e == Error::HubStatus {
                    explain_route(err_out)?;
                }
                return Ok(1);
            }
        };
        format!("{}/{repo}/resolve/{sha}", auth.endpoint)
    };

    let stats = match execute_pull(
        Some(out),
        Source::Http {
            base_url,
            auth: auth.clone(),
        },
        &o,
    ) {
        Ok(s) => s,
        Err(Error::HubDenied) => return auth.refuse(err_out, spec),
        Err(e) => {
            report_failure(err_out, spec, e)?;
            return Ok(1);
        }
    };
    print_done(out, spec, &o, &stats)?;
    Ok(0)
}

/// Reports a pull refusal; a transport failure carries the redacted route
/// explanation (proxy host and why, never credentials).
fn report_failure(err_out: &mut dyn Write, spec: &str, e: Error) -> std::io::Result<()> {
    write!(err_out, "tensorfold pull --tfq5: {spec}: failed ({e})")?;
    if e == Error::HubStatus
        && !matches!(pull_route::last_failure(), pull_route::Failure::None)
    {
        write!(err_out, ": ")?;
        pull_route::explain(err_out, &e)?;
    }
    writeln!(err_out)
}

fn explain_route(err_out: &mut dyn Write) -> std::io::Result<()> {
    if !matches!(pull_route::last_failure(), pull_route::Failure::None) {
        write!(err_out, "  ")?;
        pull_route::explain(err_out, &Error::HubStatus)?;
        writeln!(err_out)?;
    }
    Ok(())
}

fn resolve_revision(auth: &Auth, repo: &str, revision: &str) -> Result<String, Error> {
    let url = format!(
        "{}/api/models/{}/revision/{}",
        auth.endpoint.trim_end_matches('/'),
        repo,
        revision
    );
    let response = match http_request("GET", &url, auth, &[]) {
        Ok(r) => r,
        Err(_) => return Err(Error::HubStatus),
    };
    if response.status() == 401 || response.status() == 403 {
        return Err(Error::HubDenied);
    }
    if response.status() != 200 {
        return Err(Error::HubStatus);
    }
    let mut body = String::new();
    response
        .into_reader()
        .take(4 << 20)
        .read_to_string(&mut body)
        .map_err(|_| Error::ReadFailed)?;
    let value: serde_json::Value =
        serde_json::from_str(&body).map_err(|_| Error::HubStatus)?;
    let sha = value.get("sha").and_then(serde_json::Value::as_str).unwrap_or("");
    if !crate::hub::hex_sha(sha) {
        return Err(Error::HubStatus);
    }
    Ok(sha.to_string())
}

/// Core pull executor (shared by CLI `run` and host tests); returns pull statistics.
///
/// Upstream: `pull_tfq5.zig:242  pub fn executePull`.
///
/// # Errors
/// The manifest, planning, checksum or I/O refusal.
pub fn execute_pull(
    out: Option<&mut dyn Write>,
    src: Source,
    o: &Options,
) -> Result<PullStats, Error> {
    let mut tr = Transport {
        src,
        stats: PullStats::default(),
    };
    std::fs::create_dir_all(&o.dir).map_err(|_| Error::Io)?;
    let parts_dir = Path::new(&o.dir).join(".tfq_pull_parts");
    std::fs::create_dir_all(&parts_dir).map_err(|_| Error::Io)?;

    let manifest_raw = tr.fetch_full("tfq_profiles.json")?;
    let m = Manifest::parse(&manifest_raw)?;
    let alloc = resolve_allocation(&m, &o.profile, o.node)?;
    if let Some(w) = out {
        writeln!(
            w,
            "[tensorfold] TFQ5 profile={} node={}/{} tensors={} avg_bpw={:.2} est={:.2} GiB",
            o.profile,
            o.node.rank,
            o.node.world,
            m.tensors.len(),
            alloc.avg_bpw,
            gib(alloc.estimated_bytes)
        )
        .map_err(|_| Error::Io)?;
        w.flush().map_err(|_| Error::Io)?;
    }

    if let Some(tb) = &m.tables {
        fetch_verified_file(&mut tr, Path::new(&o.dir), &parts_dir, tb)?;
    }
    for rs in &m.residuals {
        fetch_verified_file(&mut tr, Path::new(&o.dir), &parts_dir, rs)?;
    }

    // The bytes must outlive the borrowed shard inputs.
    struct Owned {
        words: Vec<u8>,
        scales: Vec<u8>,
        su: Vec<u8>,
        sv: Vec<u8>,
        local_rb: Option<Vec<u8>>,
    }
    struct Shape {
        name: String,
        r: u32,
        c: u32,
        orig_r: u32,
        orig_c: u32,
        rate_x2: u8,
        snr_db: f32,
    }
    let mut owned: Vec<Owned> = Vec::with_capacity(m.tensors.len());
    let mut shapes: Vec<Shape> = Vec::with_capacity(m.tensors.len());
    for (t, r2) in m.tensors.iter().zip(alloc.rates.iter().copied()) {
        let re = t.find_rate(r2).ok_or(Error::RateNotAvailable)?;
        let rp = plan_tensor_ranges(t, re, o.node)?;
        let w_bytes = fetch_or_resume_weights(&mut tr, &parts_dir, &t.name, re, &rp, o.node)?;
        let sc_bytes = tr.fetch_ranges(&re.shard, &rp.scales, rp.scales_total)?;
        if rp.slice.is_full() {
            verify_hash(&sc_bytes, re.scales_xxh64)?;
        }
        let su_bytes: Vec<u8> = if let Some(sr) = rp.su {
            let b = tr.fetch_range(&re.shard, sr.off, sr.len)?;
            if rp.slice.bc0 == 0 && rp.slice.bc1 == rp.slice.nbc_total {
                verify_hash(&b, re.su_xxh64)?;
            }
            b
        } else {
            Vec::new()
        };
        let sv_bytes: Vec<u8> = if let Some(sr) = rp.sv {
            let b = tr.fetch_range(&re.shard, sr.off, sr.len)?;
            if rp.slice.br0 == 0 && rp.slice.br1 == rp.slice.nbr_total {
                verify_hash(&b, re.sv_xxh64)?;
            }
            b
        } else {
            Vec::new()
        };
        let local_rb: Option<Vec<u8>> = if re.per_rowblk_rate {
            Some(
                re.rowblk_rates[rp.slice.br0 as usize..rp.slice.br1 as usize].to_vec(),
            )
        } else {
            None
        };
        owned.push(Owned {
            words: w_bytes,
            scales: sc_bytes,
            su: su_bytes,
            sv: sv_bytes,
            local_rb,
        });
        shapes.push(Shape {
            name: t.name.clone(),
            r: rp.slice.r_local,
            c: rp.slice.c_local,
            orig_r: rp.slice.orig_r_local,
            orig_c: rp.slice.orig_c_local,
            rate_x2: re.rate_x2,
            snr_db: re.snr_db as f32,
        });
    }
    let shard_items: Vec<ShardTensorInput<'_>> = shapes
        .iter()
        .zip(owned.iter())
        .map(|(sh, ow)| ShardTensorInput {
            name: &sh.name,
            r: sh.r,
            c: sh.c,
            orig_r: sh.orig_r,
            orig_c: sh.orig_c,
            rate_x2: sh.rate_x2,
            snr_db: sh.snr_db,
            scales_bytes: &ow.scales,
            words_bytes: &ow.words,
            su_bytes: &ow.su,
            sv_bytes: &ow.sv,
            rowblk_rates: ow.local_rb.as_deref(),
        })
        .collect();

    let shard_path = Path::new(&o.dir).join("weights.tffp5");
    let shard_bytes = write_tfp5_shard(&shard_path, &shard_items)?;
    let _ = std::fs::remove_dir_all(&parts_dir);

    let receipt_path = Path::new(&o.dir).join("pull_receipt.json");
    let receipt = format!(
        "{{\"schema\":\"{}\",\"profile\":\"{}\",\"node\":\"{}/{}\",\"avg_bpw\":{:.4},\"tensors\":{},\"shard_bytes\":{},\"bytes_fetched\":{},\"range_requests\":{}}}\n",
        manifest::SCHEMA_VERSION,
        o.profile,
        o.node.rank,
        o.node.world,
        alloc.avg_bpw,
        shard_items.len(),
        shard_bytes,
        tr.stats.bytes_fetched,
        tr.stats.range_requests
    );
    std::fs::write(&receipt_path, receipt).map_err(|_| Error::Io)?;

    tr.stats.shard_bytes = shard_bytes;
    tr.stats.avg_bpw = alloc.avg_bpw;
    tr.stats.tensor_count = shard_items.len();
    Ok(tr.stats)
}

fn hash_file_on_disk(path: &Path, expected_len: u64) -> Option<u64> {
    let mut f = std::fs::File::open(path).ok()?;
    if f.metadata().ok()?.len() != expected_len {
        return None;
    }
    let mut hasher = tensorfold_core::xxhash64::Hasher::init(0);
    let mut buf = vec![0u8; 4 << 20];
    let mut off: u64 = 0;
    while off < expected_len {
        let take = ((expected_len - off) as usize).min(buf.len());
        let got = f.read(&mut buf[..take]).ok()?;
        if got == 0 {
            return None;
        }
        hasher.update(&buf[..got]);
        off += got as u64;
    }
    Some(hasher.final_())
}

/// Upstream: `pull_tfq5.zig:298  fn fetchVerifiedFile`.
fn fetch_verified_file(
    tr: &mut Transport,
    out_dir: &Path,
    parts_dir: &Path,
    fe: &FileEntry,
) -> Result<(), Error> {
    if !snapshot_path_ok(&fe.filename) {
        return Err(Error::SnapshotPath);
    }
    let dst = out_dir.join(&fe.filename);
    if let Some(existing_hash) = hash_file_on_disk(&dst, fe.bytes) {
        if fe.xxh64.is_none() || Some(existing_hash) == fe.xxh64 {
            tr.stats.resumed_bytes += fe.bytes;
            return Ok(());
        }
    }
    let part = parts_dir.join(sanitize_name(&fe.filename));
    if let Some(parent) = dst.parent() {
        std::fs::create_dir_all(parent).map_err(|_| Error::Io)?;
    }
    let (len, hash) = tr.stream_to_file(&fe.filename, &part)?;
    if len != fe.bytes {
        let _ = std::fs::remove_file(&part);
        return Err(Error::SizeMismatch);
    }
    if let Some(exp) = fe.xxh64 {
        if hash != exp {
            let _ = std::fs::remove_file(&part);
            return Err(Error::ChecksumMismatch);
        }
    }
    std::fs::rename(&part, &dst).map_err(|_| Error::Io)?;
    Ok(())
}

fn fetch_or_resume_weights(
    tr: &mut Transport,
    parts_dir: &Path,
    name: &str,
    re: &manifest::RateEntry,
    rp: &TensorRangePlan,
    node: NodeSpec,
) -> Result<Vec<u8>, Error> {
    let key = format!(
        "{}_r{}_n{}of{}.part",
        sanitize_name(name),
        re.rate_x2,
        node.rank,
        node.world
    );
    let part = parts_dir.join(key);
    if let Ok(meta) = std::fs::metadata(&part) {
        if meta.len() <= rp.words_total {
            if let Ok(cached) = std::fs::read(&part) {
                if verify_tensor_words(&cached, re, &rp.slice).is_ok() {
                    tr.stats.resumed_bytes += cached.len() as u64;
                    return Ok(cached);
                }
            }
        }
        let _ = std::fs::remove_file(&part);
    }
    let w_bytes = tr.fetch_ranges(&re.shard, &rp.words, rp.words_total)?;
    verify_tensor_words(&w_bytes, re, &rp.slice)?;
    std::fs::write(&part, &w_bytes).map_err(|_| Error::Io)?;
    Ok(w_bytes)
}

fn sanitize_name(name: &str) -> String {
    name.bytes()
        .map(|ch| {
            if ch.is_ascii_alphanumeric() || matches!(ch, b'.' | b'-' | b'_') {
                ch as char
            } else {
                '_'
            }
        })
        .collect()
}

fn local_repo_path(spec: &str) -> Option<PathBuf> {
    let p = spec.strip_prefix("file://").unwrap_or(spec);
    if spec.starts_with("http://") || spec.starts_with("https://") {
        return None;
    }
    let path = PathBuf::from(p);
    if path.is_dir() {
        Some(path)
    } else {
        None
    }
}

/// Upstream: `pull_file.zig  snapshotPathOk` — a portable relative path with
/// no traversal, absolute prefix, reserved Windows device or hidden segment.
fn snapshot_path_ok(path: &str) -> bool {
    if path.is_empty() || path.starts_with('/') || path.contains('\\') || path.contains(':') {
        return false;
    }
    path.split('/').all(|part| {
        if part.is_empty() || part == "." || part == ".." || part.starts_with('.') {
            return false;
        }
        if part.ends_with(['.', ' ']) {
            return false;
        }
        !part.chars().any(|c| c < '\u{20}' || c == '\u{7f}')
    })
}

fn print_done(out: &mut dyn Write, spec: &str, o: &Options, s: &PullStats) -> std::io::Result<()> {
    writeln!(
        out,
        "stored TFQ5 node {}/{} of {} (profile {}, {:.2} bpw, {} tensors, {:.2} MiB fetched via {} ranges)",
        o.node.rank,
        o.node.world,
        spec,
        o.profile,
        s.avg_bpw,
        s.tensor_count,
        s.bytes_fetched as f64 / (1 << 20) as f64,
        s.range_requests
    )
}

fn gib(n: u64) -> f64 {
    n as f64 / (1u64 << 30) as f64
}

#[cfg(test)]
mod tests;
