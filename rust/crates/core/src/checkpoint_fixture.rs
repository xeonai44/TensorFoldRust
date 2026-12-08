//! Synthetic safetensors images for host loader checks and matched I/O
//! benchmarks.
//!
//! Port of `zig/src/core/checkpoint_fixture.zig` (53 lines).

use tensorfold_safetensors::dtype::DType;
use tensorfold_safetensors::SafeTensors;

/// One tensor the image holds (upstream checkpoint_fixture.zig:4 Entry).
#[derive(Clone, Copy, Debug)]
pub struct Entry<'a> {
    pub name: &'a str,
    /// The header's dtype spelling (default "U8").
    pub dtype: &'a str,
    pub shape: &'a [usize],
    pub bytes: &'a [u8],
}

impl<'a> Entry<'a> {
    pub fn new(name: &'a str, shape: &'a [usize], bytes: &'a [u8]) -> Entry<'a> {
        Entry {
            name,
            dtype: "U8",
            shape,
            bytes,
        }
    }
}

/// The dtype a header spelling names.
fn dtype_of(spelling: &str) -> DType {
    match spelling {
        "BF16" => DType::BF16,
        "F32" => DType::F32,
        "F16" => DType::F16,
        "I64" => DType::I64,
        _ => DType::U8,
    }
}

/// A safetensors image; the header offsets follow the supplied payloads,
/// independently of the production header parser (upstream
/// checkpoint_fixture.zig:13 image).
pub fn image(entries: &[Entry<'_>]) -> Vec<u8> {
    let mut header = String::from("{");
    let mut offset: usize = 0;
    for (i, entry) in entries.iter().enumerate() {
        if i > 0 {
            header.push(',');
        }
        header.push_str(&format!(
            "\"{}\":{{\"dtype\":\"{}\",\"shape\":[",
            entry.name, entry.dtype
        ));
        for (j, dim) in entry.shape.iter().enumerate() {
            header.push_str(&format!("{}{}", if j > 0 { "," } else { "" }, dim));
        }
        header.push_str(&format!(
            "],\"data_offsets\":[{},{}]}}",
            offset,
            offset + entry.bytes.len()
        ));
        offset += entry.bytes.len();
    }
    header.push('}');
    let mut out = Vec::with_capacity(8 + header.len() + offset);
    out.extend_from_slice(&(header.len() as u64).to_le_bytes());
    out.extend_from_slice(header.as_bytes());
    for entry in entries {
        out.extend_from_slice(entry.bytes);
    }
    out
}

/// An image whose data starts on 16 bytes: the header padded with spaces,
/// every tensor aligned (upstream checkpoint_fixture.zig:33 aligned).
pub fn aligned(entries: &[Entry<'_>]) -> Vec<u8> {
    let plain = image(entries);
    let header = u64::from_le_bytes(plain[0..8].try_into().expect("8 bytes")) as usize;
    let pad = (16 - (8 + header) % 16) % 16;
    let mut out = Vec::with_capacity(plain.len() + pad);
    out.extend_from_slice(&((header + pad) as u64).to_le_bytes());
    out.extend_from_slice(&plain[8..][..header]);
    out.extend(std::iter::repeat_n(b' ', pad));
    out.extend_from_slice(&plain[8 + header..]);
    out
}

/// Write the image to `path` (upstream checkpoint_fixture.zig:48 write).
pub fn write(path: &std::path::Path, entries: &[Entry<'_>]) -> std::io::Result<()> {
    std::fs::write(path, image(entries))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_synthetic_images_parse_back_with_the_production_reader() {
        // upstream carries no test in the file; the walk feeds the image
        // to the port's own safetensors parser
        let payload = [1u8, 2, 3, 4, 5, 6];
        let entries = [
            Entry { name: "a", dtype: "U8", shape: &[2], bytes: &payload[..2] },
            Entry { name: "b", dtype: "BF16", shape: &[2], bytes: &payload[2..] },
        ];
        let bytes = image(&entries);
        let st = SafeTensors::parse(&bytes).unwrap();
        assert_eq!(st.names().collect::<Vec<_>>(), ["a", "b"]);
        let a = st.get("a").unwrap();
        assert_eq!(a.dtype, DType::U8);
        assert_eq!(a.shape, [2]);
        assert_eq!(a.data, &payload[..2]);
        let b = st.get("b").unwrap();
        assert_eq!(b.dtype, DType::BF16);
        assert_eq!(b.data, &payload[2..]);
        // the aligned form keeps the payload and moves the data to 16 bytes
        let bytes = aligned(&entries);
        let header = u64::from_le_bytes(bytes[0..8].try_into().unwrap()) as usize;
        assert_eq!((8 + header) % 16, 0);
        let st = SafeTensors::parse(&bytes).unwrap();
        assert_eq!(st.get("b").unwrap().data, &payload[2..]);
        // the write path lands the image
        let dir = std::env::temp_dir().join(format!("tf-fixture-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("model.safetensors");
        write(&path, &entries).unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), image(&entries));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
