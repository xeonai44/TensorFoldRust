//! TFQ3 on-disk records, wire constants, and shared checked arithmetic.
//!
//! Port of `zig/src/core/tfq3_format.zig:11-123` and `tfq_ranges.zig`.
//! All wire reads are explicit little-endian accesses; no native-layout casts.

pub const MAGIC_LAYER: u32 = 0x5750_4654;
pub const MAGIC_NONMOE: u32 = 0x4E50_4654;
pub const MAGIC_TABLES: u32 = 0x3356_5750;
pub const FORMAT_VERSION: u32 = 3;
pub const SECTION_ALIGN: usize = 16_384;
pub const TABLES_BYTES: usize = 10_816;
pub const TABLES_FILE_BYTES: usize = 16_384;
pub const LAYER_HEADER_BYTES: usize = 144;
pub const EXPERT_META_BYTES: usize = 64;
pub const NON_MOE_HEADER_BYTES: usize = 64;

fn u32_at(bytes: &[u8], off: usize) -> Option<u32> {
    Some(u32::from_le_bytes(
        bytes.get(off..off + 4)?.try_into().ok()?,
    ))
}
fn u64_at(bytes: &[u8], off: usize) -> Option<u64> {
    Some(u64::from_le_bytes(
        bytes.get(off..off + 8)?.try_into().ok()?,
    ))
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct LayerHeader {
    pub magic: u32,
    pub version: u32,
    pub layer_idx: u32,
    pub num_experts: u32,
    pub num_tensors: u32,
    pub hidden_size: u32,
    pub moe_inter: u32,
    pub reserved0: u32,
    pub raw_fp8_bytes: u64,
    pub stream_words: u64,
    pub scale_halfs: u64,
    pub off_meta: u64,
    pub off_scales: u64,
    pub off_weights: u64,
    pub reserved1: [u64; 4],
    pub meta_tag: [u8; 32],
}

impl LayerHeader {
    pub fn read(bytes: &[u8]) -> Option<Self> {
        if bytes.len() < LAYER_HEADER_BYTES {
            return None;
        }
        let mut reserved1 = [0u64; 4];
        for (i, value) in reserved1.iter_mut().enumerate() {
            *value = u64_at(bytes, 80 + i * 8)?;
        }
        let mut meta_tag = [0u8; 32];
        meta_tag.copy_from_slice(bytes.get(112..144)?);
        Some(Self {
            magic: u32_at(bytes, 0)?,
            version: u32_at(bytes, 4)?,
            layer_idx: u32_at(bytes, 8)?,
            num_experts: u32_at(bytes, 12)?,
            num_tensors: u32_at(bytes, 16)?,
            hidden_size: u32_at(bytes, 20)?,
            moe_inter: u32_at(bytes, 24)?,
            reserved0: u32_at(bytes, 28)?,
            raw_fp8_bytes: u64_at(bytes, 32)?,
            stream_words: u64_at(bytes, 40)?,
            scale_halfs: u64_at(bytes, 48)?,
            off_meta: u64_at(bytes, 56)?,
            off_scales: u64_at(bytes, 64)?,
            off_weights: u64_at(bytes, 72)?,
            reserved1,
            meta_tag,
        })
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ExpertMeta {
    pub b_bits: u32,
    pub heat_rank: u32,
    pub gate_word_off: u64,
    pub up_word_off: u64,
    pub down_word_off: u64,
    pub gate_sc_off: u32,
    pub up_sc_off: u32,
    pub down_sc_off: u32,
    pub gate_snr_db: f32,
    pub up_snr_db: f32,
    pub down_snr_db: f32,
    pub reserved: [u32; 2],
}

impl ExpertMeta {
    pub fn read(bytes: &[u8]) -> Option<Self> {
        if bytes.len() < EXPERT_META_BYTES {
            return None;
        }
        Some(Self {
            b_bits: u32_at(bytes, 0)?,
            heat_rank: u32_at(bytes, 4)?,
            gate_word_off: u64_at(bytes, 8)?,
            up_word_off: u64_at(bytes, 16)?,
            down_word_off: u64_at(bytes, 24)?,
            gate_sc_off: u32_at(bytes, 32)?,
            up_sc_off: u32_at(bytes, 36)?,
            down_sc_off: u32_at(bytes, 40)?,
            gate_snr_db: f32::from_bits(u32_at(bytes, 44)?),
            up_snr_db: f32::from_bits(u32_at(bytes, 48)?),
            down_snr_db: f32::from_bits(u32_at(bytes, 52)?),
            reserved: [u32_at(bytes, 56)?, u32_at(bytes, 60)?],
        })
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct NonMoeHeader {
    pub magic: u32,
    pub version: u32,
    pub num_tensors: u32,
    pub pad0: u32,
    pub off_meta: u64,
    pub off_scales: u64,
    pub off_weights: u64,
    pub total_scale_halfs: u64,
    pub total_weight_words: u64,
    pub pad1: u64,
}

impl NonMoeHeader {
    pub fn read(bytes: &[u8]) -> Option<Self> {
        if bytes.len() < NON_MOE_HEADER_BYTES {
            return None;
        }
        Some(Self {
            magic: u32_at(bytes, 0)?,
            version: u32_at(bytes, 4)?,
            num_tensors: u32_at(bytes, 8)?,
            pad0: u32_at(bytes, 12)?,
            off_meta: u64_at(bytes, 16)?,
            off_scales: u64_at(bytes, 24)?,
            off_weights: u64_at(bytes, 32)?,
            total_scale_halfs: u64_at(bytes, 40)?,
            total_weight_words: u64_at(bytes, 48)?,
            pad1: u64_at(bytes, 56)?,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Span {
    pub off: usize,
    pub len: usize,
}

/// floor(R * C * bits / 32), with both products checked.
pub fn checked_mat_words(r: usize, c: usize, bits: usize) -> Option<usize> {
    r.checked_mul(c)?.checked_mul(bits).map(|all| all / 32)
}

pub fn valid_bits(bits: u32) -> bool {
    (3..=5).contains(&bits)
}

pub fn uint4_misaligned(bits: u32, word_off: u64) -> bool {
    bits == 4 && word_off % 4 != 0
}

/// Whether two non-empty spans share a byte or one starts in the header.
pub fn overlaps(head: usize, spans: &[Span]) -> bool {
    for (i, a) in spans.iter().enumerate() {
        if a.len == 0 {
            continue;
        }
        if a.off < head {
            return true;
        }
        for b in &spans[i + 1..] {
            if b.len > 0
                && a.off < b.off.saturating_add(b.len)
                && b.off < a.off.saturating_add(a.len)
            {
                return true;
            }
        }
    }
    false
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Range {
    pub section: u8,
    pub off: u64,
    pub len: u64,
}

/// Partial sharing is refused; an exact copy may be deduplicated.
pub fn partly_shared(a: Range, b: Range) -> bool {
    if a.section != b.section || a.len == 0 || b.len == 0 {
        return false;
    }
    if a.off == b.off && a.len == b.len {
        return false;
    }
    a.off < b.off.saturating_add(b.len) && b.off < a.off.saturating_add(a.len)
}

fn expert_ranges(meta: &[u8], hidden: usize, inter: usize, index: usize) -> Option<[Range; 6]> {
    let at = index.checked_mul(EXPERT_META_BYTES)?;
    let m = ExpertMeta::read(meta.get(at..at + EXPERT_META_BYTES)?)?;
    let bits = m.b_bits as usize;
    let gu = checked_mat_words(inter, hidden, bits).unwrap_or(0) as u64;
    let dn = checked_mat_words(hidden, inter, bits).unwrap_or(0) as u64;
    let scales = ((inter / 128) * (hidden / 128)) as u64;
    Some([
        Range {
            section: 0,
            off: m.gate_word_off,
            len: gu,
        },
        Range {
            section: 0,
            off: m.up_word_off,
            len: gu,
        },
        Range {
            section: 0,
            off: m.down_word_off,
            len: dn,
        },
        Range {
            section: 1,
            off: u64::from(m.gate_sc_off),
            len: scales,
        },
        Range {
            section: 1,
            off: u64::from(m.up_sc_off),
            len: scales,
        },
        Range {
            section: 1,
            off: u64::from(m.down_sc_off),
            len: scales,
        },
    ])
}

/// First record whose own or an earlier record's ranges partly overlap.
///
/// Upstream: `tfq_ranges.zig:15  pub fn firstShared` (the port's range reader
/// can refuse, so `ranges_of` returns an Option and a record it cannot read
/// counts as shared).
pub fn first_shared<C, const K: usize>(
    n: usize,
    ctx: &C,
    ranges_of: impl Fn(&C, usize) -> Option<[Range; K]>,
) -> Option<usize> {
    for i in 0..n {
        let Some(a) = ranges_of(ctx, i) else {
            return Some(i);
        };
        for x in 0..K {
            for y in x + 1..K {
                if partly_shared(a[x], a[y]) {
                    return Some(i);
                }
            }
        }
        for j in 0..i {
            let Some(b) = ranges_of(ctx, j) else {
                return Some(i);
            };
            for ra in a {
                for rb in b {
                    if partly_shared(ra, rb) {
                        return Some(i);
                    }
                }
            }
        }
    }
    None
}

/// First record whose own or an earlier record's ranges partly overlap.
pub fn shared_expert(meta: &[u8], experts: usize, hidden: usize, inter: usize) -> Option<usize> {
    struct Ctx<'a> {
        meta: &'a [u8],
        hidden: usize,
        inter: usize,
    }
    let ctx = Ctx { meta, hidden, inter };
    first_shared(experts, &ctx, |c, i| expert_ranges(c.meta, c.hidden, c.inter, i))
}

/// Whether `dir/<rel>` exists (cuda/tfq3_format.zig:244  hasFile).
#[must_use]
pub fn has_file(dir: &std::path::Path, rel: &str) -> bool {
    dir.join(rel).exists()
}

/// Whether `dir/pw_v4_e8p_tables.bin` exists
/// (cuda/tfq3_format.zig:231  hasTfq4Tables).
#[must_use]
pub fn has_tfq4_tables(dir: &std::path::Path) -> bool {
    has_file(dir, "pw_v4_e8p_tables.bin")
}

/// Whether `dir/pw_v3_tables.bin` exists (cuda/tfq3_format.zig:236
/// hasTables).
#[must_use]
pub fn has_tables(dir: &std::path::Path) -> bool {
    has_file(dir, "pw_v3_tables.bin")
}

/// A format header must advertise records; a tables sidecar alone never
/// selects TFQ3 (cuda/tfq3_format.zig:252  hasRecords).
#[must_use]
pub fn has_records(dir: &std::path::Path, file: &str, magic: u32) -> bool {
    use std::io::Read;
    let Ok(mut f) = std::fs::File::open(dir.join(file)) else {
        return false;
    };
    let mut h = [0u8; 16];
    if f.read(&mut h).unwrap_or(0) != h.len() {
        return false;
    }
    let word = |at: usize| u32::from_le_bytes(h[at..at + 4].try_into().expect("four bytes"));
    let count_at = if magic == MAGIC_LAYER { 12 } else { 8 };
    word(0) == magic && word(4) == FORMAT_VERSION && word(count_at) != 0
}

/// Sorted files in `dir` matching optional `prefix` and `suffix`
/// (cuda/tfq3_format.zig:291  listShardsExt).
fn list_shards_ext(
    dir: &std::path::Path,
    prefix: &str,
    suffix: &str,
) -> std::io::Result<Vec<std::path::PathBuf>> {
    let mut out = Vec::new();
    for entry in std::fs::read_dir(dir)? {
        let entry = entry?;
        let kind = entry.file_type()?;
        if !kind.is_file() && !kind.is_symlink() {
            continue;
        }
        let name = entry.file_name();
        let Some(name) = name.to_str() else {
            continue;
        };
        if !name.ends_with(suffix) {
            continue;
        }
        if !prefix.is_empty() && !name.starts_with(prefix) {
            continue;
        }
        out.push(dir.join(name));
    }
    out.sort();
    Ok(out)
}

/// Lists sorted `.tffpw` files in `dir` matching optional `prefix`
/// (cuda/tfq3_format.zig:317  listShards).
///
/// # Errors
/// The directory read's I/O errors.
pub fn list_shards(
    dir: &std::path::Path,
    prefix: &str,
) -> std::io::Result<Vec<std::path::PathBuf>> {
    list_shards_ext(dir, prefix, ".tffpw")
}

/// Lists sorted `.tffp4` files in `dir` matching optional `prefix`
/// (cuda/tfq3_format.zig:322  listTfp4Shards).
///
/// # Errors
/// The directory read's I/O errors.
pub fn list_tfp4_shards(
    dir: &std::path::Path,
    prefix: &str,
) -> std::io::Result<Vec<std::path::PathBuf>> {
    list_shards_ext(dir, prefix, ".tffp4")
}

/// Whether `dir` has the PWV3 tables file and at least one dense `.tffpw`
/// shard advertising records (cuda/tfq3_format.zig:265  hasDense).
#[must_use]
pub fn has_dense(dir: &std::path::Path) -> bool {
    if !has_tables(dir) {
        return false;
    }
    let Ok(paths) = list_shards(dir, "") else {
        return false;
    };
    for path in paths {
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if has_records(dir, name, MAGIC_NONMOE) {
            return true;
        }
    }
    false
}

/// Whether `dir` contains a valid `layer_*.tffpw` shard with experts
/// (cuda/tfq3_format.zig:274  hasAnyTfpw).
#[must_use]
pub fn has_any_tfpw(dir: &std::path::Path) -> bool {
    let Ok(paths) = list_shards(dir, "layer_") else {
        return false;
    };
    for path in paths {
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if has_records(dir, name, MAGIC_LAYER) {
            return true;
        }
    }
    false
}

/// Whether `dir/layer_{layer:02}.tffpw` is a valid TFPW v3 shard
/// (cuda/tfq3_format.zig:284  hasLayerTfpw).
#[must_use]
pub fn has_layer_tfpw(dir: &std::path::Path, layer: u32) -> bool {
    has_records(dir, &format!("layer_{layer:02}.tffpw"), MAGIC_LAYER)
}

/// Lists sorted sidecar paths in `dir`: files and symlinks ending `.tffpw`
/// or `.tffp5` (upstream `cuda_checkpoint_identity.zig:35  listSidecars`,
/// the listing `tfq3_format.freePaths` accepts).
///
/// # Errors
/// The directory read's I/O errors.
pub fn list_sidecars(dir: &std::path::Path) -> std::io::Result<Vec<std::path::PathBuf>> {
    let mut paths = Vec::new();
    for entry in std::fs::read_dir(dir)? {
        let entry = entry?;
        let kind = entry.file_type()?;
        if !kind.is_file() && !kind.is_symlink() {
            continue;
        }
        let name = entry.file_name();
        let Some(name) = name.to_str() else { continue };
        if !name.ends_with(".tffpw") && !name.ends_with(".tffp5") {
            continue;
        }
        paths.push(dir.join(name));
    }
    paths.sort();
    Ok(paths)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wire_constants_and_record_offsets_pin() {
        assert_eq!(b"TFPW", &MAGIC_LAYER.to_le_bytes());
        assert_eq!(b"TFPN", &MAGIC_NONMOE.to_le_bytes());
        assert_eq!(b"PWV3", &MAGIC_TABLES.to_le_bytes());
        assert_eq!(3, FORMAT_VERSION);
        assert_eq!(16_384, SECTION_ALIGN);
        assert_eq!(10_816, TABLES_BYTES);

        let mut bytes = vec![0u8; LAYER_HEADER_BYTES];
        for (i, off) in [0, 4, 8, 12, 16, 20, 24, 28].into_iter().enumerate() {
            bytes[off..off + 4].copy_from_slice(&((i + 1) as u32).to_le_bytes());
        }
        for (i, off) in [32, 40, 48, 56, 64, 72].into_iter().enumerate() {
            bytes[off..off + 8].copy_from_slice(&((i + 9) as u64).to_le_bytes());
        }
        for off in [80, 88, 96, 104] {
            bytes[off..off + 8].copy_from_slice(&15u64.to_le_bytes());
        }
        bytes[112..144].fill(16);
        let header = LayerHeader::read(&bytes).unwrap();
        assert_eq!(1, header.magic);
        assert_eq!(8, header.reserved0);
        assert_eq!(9, header.raw_fp8_bytes);
        assert_eq!(14, header.off_weights);
        assert_eq!([15; 4], header.reserved1);
        assert_eq!([16; 32], header.meta_tag);
        assert!(LayerHeader::read(&bytes[..143]).is_none());

        let mut meta = vec![0u8; EXPERT_META_BYTES];
        for (i, off) in [0, 4].into_iter().enumerate() {
            meta[off..off + 4].copy_from_slice(&((i + 1) as u32).to_le_bytes());
        }
        for (i, off) in [8, 16, 24].into_iter().enumerate() {
            meta[off..off + 8].copy_from_slice(&((i + 3) as u64).to_le_bytes());
        }
        for (i, off) in [32, 36, 40].into_iter().enumerate() {
            meta[off..off + 4].copy_from_slice(&((i + 6) as u32).to_le_bytes());
        }
        meta[44..48].copy_from_slice(&9.0f32.to_bits().to_le_bytes());
        meta[48..52].copy_from_slice(&10.0f32.to_bits().to_le_bytes());
        meta[52..56].copy_from_slice(&11.0f32.to_bits().to_le_bytes());
        meta[56..60].copy_from_slice(&12u32.to_le_bytes());
        meta[60..64].copy_from_slice(&12u32.to_le_bytes());
        let record = ExpertMeta::read(&meta).unwrap();
        assert_eq!(1, record.b_bits);
        assert_eq!(5, record.down_word_off);
        assert_eq!(9.0, record.gate_snr_db);
        assert_eq!([12, 12], record.reserved);
    }

    #[test]
    fn checked_arithmetic_matches_upstream_edges() {
        assert_eq!(Some(204_800), checked_mat_words(640, 2560, 4));
        assert_eq!(Some(256_000), checked_mat_words(2560, 640, 5));
        assert_eq!(Some(786_432), checked_mat_words(2048, 4096, 3));
        assert_eq!(Some(0), checked_mat_words(1, 7, 4));
        assert_eq!(Some(1), checked_mat_words(1, 8, 4));
        assert_eq!(Some(274), checked_mat_words(17, 129, 4));
        let half = 1usize << (usize::BITS / 2 + 1);
        assert_eq!(None, checked_mat_words(half, half, 0));
        let quarter = 1usize << (usize::BITS - 2);
        assert_eq!(None, checked_mat_words(quarter, 1, 4));
        assert_eq!(Some(usize::MAX / 32), checked_mat_words(usize::MAX, 1, 1));
        for bits in 0..70u32 {
            assert_eq!((3..=5).contains(&bits), valid_bits(bits));
        }
        for bits in [1 << 31, u32::MAX - 1, u32::MAX] {
            assert!(!valid_bits(bits));
        }
        for bits in 0..9u32 {
            for off in [
                0,
                1,
                2,
                3,
                4,
                5,
                7,
                8,
                12,
                15,
                16,
                17,
                204_800,
                204_801,
                u64::MAX,
            ] {
                assert_eq!(bits == 4 && off % 4 != 0, uint4_misaligned(bits, off));
            }
        }
    }

    #[test]
    fn overlap_and_shared_range_rules_pin() {
        let s = |off, len| Span { off, len };
        assert!(!overlaps(
            144,
            &[s(16_384, 32_768), s(49_152, 16), s(65_536, 1)]
        ));
        assert!(!overlaps(144, &[s(144, 10), s(154, 10), s(164, 10)]));
        assert!(!overlaps(144, &[s(0, 0), s(200, 0), s(200, 0)]));
        assert!(overlaps(144, &[s(143, 1), s(200, 10), s(300, 10)]));
        assert!(overlaps(144, &[s(200, 10), s(300, 10), s(209, 1)]));
        assert!(overlaps(144, &[s(200, 100), s(250, 1), s(400, 1)]));
        assert!(!overlaps(0, &[]));

        let w = 0;
        assert!(partly_shared(
            Range {
                section: w,
                off: 0,
                len: 8
            },
            Range {
                section: w,
                off: 4,
                len: 8
            }
        ));
        assert!(partly_shared(
            Range {
                section: w,
                off: 0,
                len: 8
            },
            Range {
                section: w,
                off: 0,
                len: 4
            }
        ));
        assert!(!partly_shared(
            Range {
                section: w,
                off: 0,
                len: 8
            },
            Range {
                section: w,
                off: 0,
                len: 8
            }
        ));
        assert!(!partly_shared(
            Range {
                section: w,
                off: 0,
                len: 8
            },
            Range {
                section: w,
                off: 8,
                len: 8
            }
        ));
        assert!(!partly_shared(
            Range {
                section: w,
                off: 0,
                len: 8
            },
            Range {
                section: 1,
                off: 4,
                len: 8
            }
        ));
    }

    /// The port adds this walk (upstream has none): the first record sharing
    /// with itself or an earlier one, and a refused read counted as shared.
    #[test]
    fn first_shared_names_the_first_overlapping_record() {
        let r = |section, off, len| Range { section, off, len };
        let records: [[Range; 2]; 4] = [
            [r(0, 0, 8), r(1, 0, 8)],
            // a neighbour of record 0's second range: fine
            [r(0, 16, 8), r(0, 8, 8)],
            // overlaps record 1
            [r(0, 12, 8), r(0, 40, 8)],
            [r(0, 48, 8), r(0, 56, 8)],
        ];
        assert_eq!(first_shared(4, &records, |x, i| Some(x[i])), Some(2));
        // a record overlapping itself
        let own: [[Range; 2]; 1] = [[r(0, 4, 8), r(0, 0, 8)]];
        assert_eq!(first_shared(1, &own, |x, i| Some(x[i])), Some(0));
        // a refused read counts as shared
        assert_eq!(
            first_shared(4, &records, |x, i| if i == 1 { None } else { Some(x[i]) }),
            Some(1)
        );
        // an exact copy is a dedup, not sharing
        let copy: [[Range; 2]; 2] = [[r(0, 0, 8), r(1, 0, 8)], [r(0, 0, 8), r(1, 0, 8)]];
        assert_eq!(first_shared(2, &copy, |x, i| Some(x[i])), None);
    }

    /// Port-added: the sidecar listing keeps sorted files and symlinks ending
    /// `.tffpw`/`.tffp5` and ignores directories and other names
    /// (`cuda_checkpoint_identity.zig:35`).
    #[test]
    fn sidecar_listing_is_sorted_and_filters_extensions_and_kinds() {
        let dir = std::env::temp_dir().join(format!(
            "tf-tfq3-sidecars-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        for name in ["z.tffpw", "a.tffp5", "notes.txt", "b.tfw"] {
            std::fs::write(dir.join(name), b"x").unwrap();
        }
        std::fs::create_dir(dir.join("ignored.tffp5")).unwrap();
        #[cfg(unix)]
        std::os::unix::fs::symlink(dir.join("z.tffpw"), dir.join("link.tffp5")).unwrap();
        let names: Vec<String> = list_sidecars(&dir)
            .unwrap()
            .into_iter()
            .map(|p| p.file_name().unwrap().to_string_lossy().into_owned())
            .collect();
        #[cfg(unix)]
        assert_eq!(names, ["a.tffp5", "link.tffp5", "z.tffpw"]);
        #[cfg(not(unix))]
        assert_eq!(names, ["a.tffp5", "z.tffpw"]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Port-added: the CUDA discovery helpers (`cuda/tfq3_format.zig:231-284`):
    /// tables existence, record headers, dense shard detection and sorted
    /// shard listings.
    #[test]
    fn cuda_dense_discovery_checks_tables_and_record_headers() {
        let dir = std::env::temp_dir().join(format!(
            "tf-tfq3-discovery-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let header = |magic: u32, count_at: usize, count: u32| {
            let mut h = [0u8; 16];
            h[0..4].copy_from_slice(&magic.to_le_bytes());
            h[4..8].copy_from_slice(&FORMAT_VERSION.to_le_bytes());
            h[count_at..count_at + 4].copy_from_slice(&count.to_le_bytes());
            h
        };
        assert!(!has_tables(&dir));
        assert!(!has_dense(&dir));
        std::fs::write(dir.join("pw_v3_tables.bin"), b"x").unwrap();
        assert!(has_tables(&dir));
        // tables alone do not select TFQ3
        assert!(!has_dense(&dir));
        // a wrong magic or zero count is not a record
        std::fs::write(dir.join("bad.tffpw"), header(MAGIC_NONMOE, 8, 0)).unwrap();
        std::fs::write(dir.join("wrong.tffpw"), header(0x1234, 8, 1)).unwrap();
        assert!(!has_dense(&dir));
        std::fs::write(dir.join("dense.tffpw"), header(MAGIC_NONMOE, 8, 1)).unwrap();
        assert!(has_dense(&dir));
        assert!(!has_any_tfpw(&dir));
        std::fs::write(dir.join("layer_00.tffpw"), header(MAGIC_LAYER, 12, 1)).unwrap();
        std::fs::write(dir.join("x.tffp4"), header(MAGIC_LAYER, 12, 1)).unwrap();
        assert!(has_any_tfpw(&dir));
        assert!(has_layer_tfpw(&dir, 0));
        assert!(!has_layer_tfpw(&dir, 1));
        assert!(!has_tfq4_tables(&dir));
        std::fs::write(dir.join("pw_v4_e8p_tables.bin"), b"x").unwrap();
        assert!(has_tfq4_tables(&dir));
        let names: Vec<String> = list_shards(&dir, "")
            .unwrap()
            .into_iter()
            .map(|p| p.file_name().unwrap().to_string_lossy().into_owned())
            .collect();
        assert_eq!(names, ["bad.tffpw", "dense.tffpw", "layer_00.tffpw", "wrong.tffpw"]);
        let layers: Vec<String> = list_shards(&dir, "layer_")
            .unwrap()
            .into_iter()
            .map(|p| p.file_name().unwrap().to_string_lossy().into_owned())
            .collect();
        assert_eq!(layers, ["layer_00.tffpw"]);
        let four: Vec<String> = list_tfp4_shards(&dir, "")
            .unwrap()
            .into_iter()
            .map(|p| p.file_name().unwrap().to_string_lossy().into_owned())
            .collect();
        assert_eq!(four, ["x.tffp4"]);
        assert!(has_file(&dir, "dense.tffpw"));
        assert!(!has_file(&dir, "absent.tffpw"));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
