//! Engram table rows from packed per-rank shards: the host-side format,
//! conversion and row table.
//!
//! Port of `zig/src/families/deepseek_v41/engram_rows.zig` (114 lines): the
//! shard header, torch's e4m3/e4m3->bf16 conversions, the UE8M0 scale, the
//! 65536-entry LUT and the backend-neutral [`Table`]. The platform readers
//! (io_uring/AIO/threads and the LRU cache) wait for the NVMe reader tranche.

/// "DSV41EN1"; file `<dir>/engram-l<layer>-r<rank>of<world>.bin`
pub const MAGIC: u64 = 0x3134_4E45_3156_5344;
/// 6 little-endian u64: magic, layer, lo, hi, total rows, row bytes
pub const HEADER_BYTES: u64 = 4096;
pub const SECTOR: u64 = 512;
/// 256 e4m3 values and 8 UE8M0 scales (one a 32)
pub const ROW_BYTES: u64 = 264;
pub const VALUES: usize = 256;
/// holes up to this merged into one extent
pub const MERGE_GAP: u64 = 4096;
pub const PAGE: u64 = 4096;

/// The shard format's refusals (upstream's error names).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    NotEngramShard,
    BadEngramShard,
    InvalidEngramTable,
    EngramRowOutsideShard,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::NotEngramShard => "NotEngramShard",
            Error::BadEngramShard => "BadEngramShard",
            Error::InvalidEngramTable => "InvalidEngramTable",
            Error::EngramRowOutsideShard => "EngramRowOutsideShard",
        })
    }
}

impl std::error::Error for Error {}

/// The header's six words (upstream `engram_rows.zig:14  pub const Header`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Header {
    pub layer: u64,
    pub lo: u64,
    pub hi: u64,
    pub total: u64,
    pub row_bytes: u64,
}

impl Header {
    /// The header's six words, checked against the file's size.
    pub fn parse(b: &[u8; 48], size: u64) -> Result<Header, Error> {
        let mut w = [0u64; 6];
        for (i, x) in w.iter_mut().enumerate() {
            *x = u64::from_le_bytes(b[8 * i..][..8].try_into().expect("8 bytes"));
        }
        if w[0] != MAGIC {
            return Err(Error::NotEngramShard);
        }
        let h = Header {
            layer: w[1],
            lo: w[2],
            hi: w[3],
            total: w[4],
            row_bytes: w[5],
        };
        if h.row_bytes != ROW_BYTES || h.hi < h.lo || h.hi > h.total {
            return Err(Error::BadEngramShard);
        }
        let payload = (h.hi - h.lo)
            .checked_mul(h.row_bytes)
            .ok_or(Error::BadEngramShard)?;
        let expected = HEADER_BYTES
            .checked_add(payload)
            .ok_or(Error::BadEngramShard)?;
        if size != expected {
            return Err(Error::BadEngramShard);
        }
        Ok(h)
    }
}

/// torch's float8_e4m3fn -> float32 (c10 fp8e4m3fn_to_fp32_value, bit for bit).
pub fn e4m3(b: u8) -> f32 {
    let w: u32 = (b as u32) << 24;
    let sign = w & 0x8000_0000;
    let nonsign = w & 0x7FFF_FFFF;
    let shift: u32 = nonsign.leading_zeros().saturating_sub(4);
    let inf_nan: u32 = (((nonsign.wrapping_add(0x0100_0000) as i32) >> 8) as u32) & 0x7F80_0000;
    let zero: u32 = ((nonsign.wrapping_sub(1) as i32) >> 31) as u32;
    let r = sign
        | ((((nonsign << shift) >> 4).wrapping_add((0x78u32.wrapping_sub(shift)) << 23)) | inf_nan)
            & !zero;
    f32::from_bits(r)
}

/// float32 -> bfloat16 as torch's CPU vector path: round to nearest even,
/// NaN -> 0xFFFF (no packed table holds a NaN).
pub fn bf16(x: f32) -> u16 {
    if x.is_nan() {
        return 0xFFFF;
    }
    let u: u32 = x.to_bits();
    (u.wrapping_add(0x7FFF)
        .wrapping_add((u >> 16) & 1)
        >> 16) as u16
}

/// UE8M0, including its minimum exponent and reserved NaN, as the #826
/// reference equations.
pub fn scale(code: u8) -> f32 {
    if code == 255 {
        return f32::NAN;
    }
    if code == 0 {
        return f32::from_bits(0x0040_0000); // 0x1p-127
    }
    f32::from_bits((code as u32) << 23)
}

/// The table [scale << 8 | byte] -> bf16 bits of e4m3(byte) x 2^(scale - 127) (scale 0: 2^-127, 255: NaN).
pub fn fill_table(t: &mut [u16; 65536]) {
    for s in 0..256usize {
        let mul = scale(s as u8);
        for b in 0..256usize {
            t[s << 8 | b] = bf16(e4m3(b as u8) * mul);
        }
    }
}

/// One backend-neutral separate table view. Resident Metal and packed CUDA
/// shards share this geometry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Table<'a> {
    pub weights: &'a [u8],
    pub scales: &'a [u8],
    pub rows: usize,
    pub weight_stride: usize,
    pub scale_stride: usize,
    pub scale_block: usize,
}

impl Default for Table<'_> {
    fn default() -> Self {
        Table {
            weights: &[],
            scales: &[],
            rows: 0,
            weight_stride: 256,
            scale_stride: 8,
            scale_block: 32,
        }
    }
}

impl<'a> Table<'a> {
    pub fn new(weights: &'a [u8], scales: &'a [u8], rows: usize) -> Table<'a> {
        Table {
            weights,
            scales,
            rows,
            ..Table::default()
        }
    }

    pub fn validate(&self) -> Result<(), Error> {
        if self.rows == 0
            || self.weight_stride < 256
            || self.scale_stride < 8
            || self.scale_block != 32
        {
            return Err(Error::InvalidEngramTable);
        }
        let w = (self.rows - 1)
            .checked_mul(self.weight_stride)
            .ok_or(Error::InvalidEngramTable)?;
        let s = (self.rows - 1)
            .checked_mul(self.scale_stride)
            .ok_or(Error::InvalidEngramTable)?;
        if w > self.weights.len()
            || 256 > self.weights.len() - w
            || s > self.scales.len()
            || 8 > self.scales.len() - s
        {
            return Err(Error::InvalidEngramTable);
        }
        Ok(())
    }

    pub fn row(&self, id: usize, out: &mut [u16; 256]) -> Result<(), Error> {
        self.validate()?;
        if id >= self.rows {
            return Err(Error::EngramRowOutsideShard);
        }
        for (j, v) in out.iter_mut().enumerate() {
            *v = bf16(
                e4m3(self.weights[id * self.weight_stride + j])
                    * scale(self.scales[id * self.scale_stride + j / 32]),
            );
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sha2::{Digest, Sha256};

    // Upstream: engram_rows_test.zig / engram_fixture.zig

    #[test]
    fn engram_rows_shard_headers() {
        // upstream engram_rows_test.zig:309
        let mut b = [0u8; 48];
        for (i, v) in [MAGIC, 14, 10, 20, 100, ROW_BYTES].into_iter().enumerate() {
            b[8 * i..][..8].copy_from_slice(&v.to_le_bytes());
        }
        let h = Header::parse(&b, HEADER_BYTES + 10 * ROW_BYTES).unwrap();
        assert_eq!(h.layer, 14);
        assert_eq!(
            Header::parse(&b, HEADER_BYTES + 9 * ROW_BYTES),
            Err(Error::BadEngramShard)
        );
        b[0] ^= 1;
        assert_eq!(
            Header::parse(&b, HEADER_BYTES + 10 * ROW_BYTES),
            Err(Error::NotEngramShard)
        );
    }

    const REF: &str = include_str!("../../../../zig/src/families/deepseek_v41/fixtures/engram-rows-ref.txt");

    /// engram_fixture.record: byte j of global row r.
    fn record_byte(r: u64, j: u64) -> u8 {
        let h = r.wrapping_mul(2654435761).wrapping_add(j.wrapping_mul(40503)) % (1u64 << 32);
        if j < 256 {
            (h >> 7) as u8
        } else {
            (100 + (h >> 9) % 40) as u8
        }
    }

    #[test]
    fn engram_rows_reference_shard_hashes_match_the_row_table() {
        // upstream engram_rows_test.zig:98 (the shard's row bytes through Table, sync mode)
        let mut lines = REF.lines();
        let lut = lines.next().unwrap();
        assert!(lut.starts_with("lut "));
        let shard = lines.next().unwrap();
        let mut parts = shard.split_whitespace();
        assert_eq!(parts.next(), Some("shard"));
        let lo: u64 = parts.next().unwrap().parse().unwrap();
        let rows: u64 = parts.next().unwrap().parse().unwrap();
        let total: u64 = parts.next().unwrap().parse().unwrap();
        assert_eq!(total, 9000);
        let rows_usize = rows as usize;
        let mut weights = vec![0u8; rows_usize * 256];
        let mut scales = vec![0u8; rows_usize * 8];
        for k in 0..rows_usize {
            let r = lo + k as u64;
            for j in 0..256 {
                weights[k * 256 + j] = record_byte(r, j as u64);
            }
            for j in 0..8 {
                scales[k * 8 + j] = record_byte(r, 256 + j as u64);
            }
        }
        let table = Table::new(&weights, &scales, rows_usize);
        table.validate().unwrap();
        for line in lines {
            let mut w = line.split_whitespace();
            assert_eq!(w.next(), Some("rows"));
            let ids: Vec<i64> = w
                .next()
                .unwrap()
                .split(',')
                .map(|x| x.parse().unwrap())
                .collect();
            let want = w.next().unwrap();
            let mut hasher = Sha256::new();
            for id in ids {
                let local = (id as u64 - lo) as usize;
                let mut out = [0u16; 256];
                table.row(local, &mut out).unwrap();
                for v in out {
                    hasher.update(v.to_le_bytes());
                }
            }
            let digest = hasher.finalize();
            let hex: String = digest.iter().map(|b| format!("{b:02x}")).collect();
            assert_eq!(hex, want);
        }
    }

    // Port-added: the conversions' canonical values and the table's refusals.

    #[test]
    fn port_added_e4m3_bf16_scale_and_lut_match_the_reference_values() {
        assert_eq!(e4m3(0x38), 1.0);
        assert_eq!(e4m3(0xC0), -2.0);
        assert_eq!(e4m3(0x01), 2f32.powi(-9));
        assert_eq!(e4m3(0x7E), 448.0);
        assert!(e4m3(0x7F).is_nan() && e4m3(0xFF).is_nan());
        assert_eq!(e4m3(0x00), 0.0);
        assert_eq!(e4m3(0x08), 2f32.powi(-6));
        assert_eq!(bf16(1.0), 0x3F80);
        assert_eq!(bf16(-2.0), 0xC000);
        assert_eq!(bf16(f32::NAN), 0xFFFF);
        assert_eq!(bf16(f32::from_bits(0x3F80_8000)), 0x3F80); // tie to even
        assert_eq!(bf16(f32::from_bits(0x3F81_8000)), 0x3F82);
        assert!(scale(255).is_nan());
        assert_eq!(scale(0), f32::from_bits(0x0040_0000));
        assert_eq!(scale(127), 1.0);
        assert_eq!(scale(128), 2.0);
        let mut lut = Box::new([0u16; 65536]);
        fill_table(&mut lut);
        for &(s, b) in &[(127u8, 0x38u8), (128, 0x40), (0, 0x38), (255, 0x38), (127, 0x7F)] {
            assert_eq!(
                lut[(s as usize) << 8 | b as usize],
                bf16(e4m3(b) * scale(s))
            );
        }
    }

    #[test]
    fn port_added_table_validation_and_row_refusals() {
        let weights = [0x38u8; 256 * 2];
        let scales = [127u8; 8 * 2];
        let table = Table::new(&weights, &scales, 2);
        table.validate().unwrap();
        let mut out = [0u16; 256];
        table.row(1, &mut out).unwrap();
        assert!(out.iter().all(|&v| v == 0x3F80));
        assert_eq!(table.row(2, &mut out), Err(Error::EngramRowOutsideShard));
        let mut bad = Table::new(&weights, &scales, 0);
        assert_eq!(bad.validate(), Err(Error::InvalidEngramTable));
        bad = Table::new(&weights[..255], &scales, 1);
        assert_eq!(bad.validate(), Err(Error::InvalidEngramTable));
        bad = Table::new(&weights, &scales[..7], 1);
        assert_eq!(bad.validate(), Err(Error::InvalidEngramTable));
        bad = Table::new(&weights, &scales, 2);
        bad.weight_stride = 255;
        assert_eq!(bad.validate(), Err(Error::InvalidEngramTable));
    }

    /// Mirrors `engram_boundary_test.zig:14` "Engram shard cannot claim rows
    /// past the declared full table".
    #[test]
    fn engram_shard_cannot_claim_rows_past_the_declared_full_table() {
        let mut b = [0u8; 48];
        for (i, v) in [MAGIC, 1, 10, 12, 11, 264].into_iter().enumerate() {
            b[8 * i..][..8].copy_from_slice(&v.to_le_bytes());
        }
        assert_eq!(
            Header::parse(&b, 4096 + 2 * 264),
            Err(Error::BadEngramShard)
        );
    }

    /// Mirrors `engram_boundary_test.zig:19` "UE8M0 scale zero is the
    /// reference minimum positive exponent".
    #[test]
    fn ue8m0_scale_zero_is_the_reference_minimum_positive_exponent() {
        let mut lut = Box::new([0u16; 65536]);
        fill_table(&mut lut);
        // E4M3FN 448 * 2^-127 remains representable in BF16.
        assert_eq!(lut[0x7e], 0x0460);
    }
}
