//! Reads the kernels list of a zebin's .ze_info YAML: each kernel's
//! work-group, SLM, sub-group and GRF mode.
//!
//! Port of `zig/src/core/contract/zeinfo.zig` (143 lines). The allocator
//! argument is gone (the returned list owns its storage), so upstream's
//! `OutOfMemory` leaves the error set with it; kernel names borrow the YAML
//! text, and the slice helpers write out upstream's `std.mem.trim`/`split`.

use crate::contract::xpu_limits::XpuUsage;

/// Why the .ze_info text was refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadZeInfo,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("BadZeInfo")
    }
}

impl std::error::Error for Error {}

/// One kernel's name and declared usage.
///
/// Upstream: `zeinfo.zig:6  pub const Kernel`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Kernel<'a> {
    pub name: &'a [u8],
    pub usage: XpuUsage,
}

/// Every kernel of the `kernels:` list; `kernels_misc_info` and other
/// top-level keys are skipped.
///
/// Upstream: `zeinfo.zig:8  pub fn kernels`.
///
/// # Errors
/// [`Error::BadZeInfo`] for a kernel line without a name or a field that
/// does not parse as its number or triple.
pub fn kernels(text: &[u8]) -> Result<Vec<Kernel<'_>>, Error> {
    let mut list = Vec::new();
    let mut in_kernels = false;
    let mut cur: Option<usize> = None;
    for raw in text.split(|b| *b == b'\n') {
        let line = raw.strip_suffix(b"\r").unwrap_or(raw);
        if line.is_empty() {
            continue;
        }
        if line[0] != b' ' {
            in_kernels = line.starts_with(b"kernels:");
            cur = None;
            continue;
        }
        if !in_kernels {
            continue;
        }
        if let Some(rest) = line.strip_prefix(b"  - ") {
            let rest = trim_set(rest, b" ");
            let name = field(rest, b"name").ok_or(Error::BadZeInfo)?;
            list.push(Kernel {
                name: trim_set(name, b"'\""),
                usage: XpuUsage::default(),
            });
            cur = Some(list.len() - 1);
            continue;
        }
        let Some(at) = cur else { continue };
        let u = &mut list[at].usage;
        if let Some(v) = field(line, b"intel_reqd_sub_group_size") {
            u.sub_group = number(v)?;
        }
        if let Some(v) = field(line, b"grf_count") {
            u.grf = number(v)?;
        }
        if let Some(v) = field(line, b"slm_size") {
            u.slm = number(v)?;
        }
        if let Some(v) = field(line, b"spill_mem_size") {
            u.spill = number(v)?;
        }
        if let Some(v) = field(line, b"private_mem_size") {
            u.private = number(v)?;
        }
        if let Some(v) = field(line, b"required_work_group_size") {
            u.threads = triple(v)?;
        }
        if let Some(v) = field(line, b"workgroup_size") {
            u.threads = triple(v)?;
        }
    }
    Ok(list)
}

/// The usage of the kernel named `name`, or `None` when the image does not
/// hold it.
///
/// Upstream: `zeinfo.zig:47  pub fn find`.
pub fn find(list: &[Kernel<'_>], name: &[u8]) -> Option<XpuUsage> {
    list.iter().find(|k| k.name == name).map(|k| k.usage)
}

/// `s` without any of `set` at either end.
fn trim_set<'a>(s: &'a [u8], set: &[u8]) -> &'a [u8] {
    let start = s.iter().position(|b| !set.contains(b)).unwrap_or(s.len());
    let end = s
        .iter()
        .rposition(|b| !set.contains(b))
        .map_or(start, |e| e + 1);
    &s[start..end]
}

/// The text after `key:` on a line that holds it, else `None`.
///
/// Upstream: `zeinfo.zig:53  fn field`.
fn field<'a>(line: &'a [u8], key: &[u8]) -> Option<&'a [u8]> {
    let t = trim_set(line, b" ");
    let rest = t.strip_prefix(key)?;
    if rest.is_empty() || rest[0] != b':' {
        return None;
    }
    Some(trim_set(&rest[1..], b" "))
}

/// A decimal `u32`.
///
/// Upstream: `zeinfo.zig:60  fn number`.
fn number(text: &[u8]) -> Result<u32, Error> {
    std::str::from_utf8(trim_set(text, b" "))
        .ok()
        .and_then(|s| s.parse().ok())
        .ok_or(Error::BadZeInfo)
}

/// Three comma-separated decimal numbers, brackets optional.
///
/// Upstream: `zeinfo.zig:64  fn triple`.
fn triple(text: &[u8]) -> Result<[u32; 3], Error> {
    let inner = trim_set(trim_set(text, b" "), b"[]");
    let mut it = inner.split(|b| *b == b',');
    let mut out = [0u32; 3];
    for v in &mut out {
        let part = it.next().ok_or(Error::BadZeInfo)?;
        *v = number(part)?;
    }
    Ok(out)
}

/// Upstream: `zeinfo.zig:75  const sample`.
#[cfg(test)]
const SAMPLE: &str = r"---
version:         '1.73'
kernels:
  - name:            add_rmsnorm_dec
    user_attributes:
      intel_reqd_sub_group_size: 16
      reqd_work_group_size: [ 512, 1, 1 ]
    execution_env:
      grf_count:       256
      required_work_group_size: [ 512, 1, 1 ]
      simd_size:       16
      slm_size:        10368
      eu_thread_count: 4
  - name:            embed
    user_attributes:
      intel_reqd_sub_group_size: 16
      reqd_work_group_size: [ 256, 1, 1 ]
    execution_env:
      grf_count:       256
      required_work_group_size: [ 256, 1, 1 ]
      spill_mem_size:  64
kernels_misc_info:
  - name:            add_rmsnorm_dec
    payload_arguments: []
";

/// Upstream: `zeinfo.zig:103  test "the kernels list is read and the misc
/// list is not"`.
#[test]
fn the_kernels_list_is_read_and_the_misc_list_is_not() {
    let list = kernels(SAMPLE.as_bytes()).unwrap();
    assert_eq!(list.len(), 2);
    let dec = find(&list, b"add_rmsnorm_dec").unwrap();
    assert_eq!(dec.threads, [512, 1, 1]);
    assert_eq!(dec.slm, 10368);
    assert_eq!(dec.sub_group, 16);
    assert_eq!(dec.grf, 256);
    let embed = find(&list, b"embed").unwrap();
    assert_eq!(embed.threads, [256, 1, 1]);
    assert_eq!(embed.slm, 0);
    assert_eq!(embed.spill, 64);
    assert_eq!(find(&list, b"absent"), None);
}

/// Upstream: `zeinfo.zig:120  test "a kernel line without a name is
/// refused"`.
#[test]
fn a_kernel_line_without_a_name_is_refused() {
    assert_eq!(kernels(b"kernels:\n  - symbol: x\n"), Err(Error::BadZeInfo));
}

/// Upstream: `zeinfo.zig:124  test "a record cannot claim 128 GRF for a
/// zebin built at 256"`.
#[test]
fn a_record_cannot_claim_128_grf_for_a_zebin_built_at_256() {
    use crate::contract::xpu_limits;
    use crate::contract::zebin;
    let bytes = zebin::build(SAMPLE.as_bytes());
    let info = zebin::ze_info(&bytes).unwrap();
    let list = kernels(&info).unwrap();
    let mut out = String::new();
    let built = find(&list, b"add_rmsnorm_dec").unwrap().grf;
    let mut l = xpu_limits::XpuLaunch {
        name: "add_rmsnorm_dec",
        symbol: "add_rmsnorm_dec",
        image: "glue",
        format: xpu_limits::Format::Native,
        threads: [512, 1, 1],
        slm: 0,
        sub_group: 16,
        grf: 256,
    };
    assert_eq!(
        xpu_limits::grf_built(&l, built, &xpu_limits::XE[0], &mut out),
        0
    );
    l.grf = 128;
    assert_eq!(
        xpu_limits::grf_built(&l, built, &xpu_limits::XE[0], &mut out),
        1
    );
    assert!(
        out.contains("the record says 128 GRF, the zebin was built at 256"),
        "{out}"
    );
    let bare =
        kernels(b"kernels:\n  - name: k\n    execution_env:\n      simd_size: 16\n").unwrap();
    assert_eq!(
        xpu_limits::grf_built(
            &l,
            find(&bare, b"k").unwrap().grf,
            &xpu_limits::XE[0],
            &mut out
        ),
        1
    );
}
