//! DFloat11-coded bf16 weights for the CUDA loader: config.json's coding on its checkpoints, the shapes the files omit.
//!
//! Port of `zig/src/families/glm/cuda_dfloat11.zig` (126 lines): `shapeOf`
//! (:11), the `Shapes` callback (:28), `attach` (:35), the two inline walks
//! (:51, :78) and `cuda_dfloat11_test.zig` (:82). The coded groups and
//! config parser are the ported core `checkpoint_coded` / `dfloat11_config`
//! modules.

use std::collections::HashMap;
use std::path::Path;

use tensorfold_core::checkpoint::Checkpoint;
use tensorfold_core::checkpoint_coded::{self, Shapes};
use tensorfold_core::dfloat11_config;

use crate::config::{Config, Kind};

const PREFIX: &str = "model.language_model.";
const LAYERS: &str = "model.language_model.layers.";

/// The stored shape of a language-model bf16 matrix the loader takes coded, by its full name; null for any other.
///
/// Upstream: `cuda_dfloat11.zig:11  pub fn shapeOf`.
#[must_use]
pub fn shape_of(c: &Config, name: &str) -> Option<[usize; 2]> {
    if name == "lm_head.weight" || name == concat!("model.language_model.", "embed_tokens.weight") {
        return Some([c.vocab as usize, c.hidden as usize]);
    }
    let rest = name.strip_prefix(LAYERS)?;
    let dot = rest.find('.')?;
    let i = rest[..dot].parse::<u32>().ok()?;
    if i > c.layers {
        return None;
    }
    let tail = &rest[dot + 1..];
    if c.kind(i) == Kind::Mla {
        if tail == "self_attn.kv_b_proj.weight" {
            return Some([
                (c.mla_heads * (c.nope + c.v_dim)) as usize,
                c.kv_lora as usize,
            ]);
        }
        return None;
    }
    if ["q", "k", "v"]
        .iter()
        .any(|x| tail == format!("self_attn.{x}_proj.weight"))
    {
        return Some([c.kda_width() as usize, c.hidden as usize]);
    }
    if tail == "self_attn.o_proj.weight" {
        return Some([c.hidden as usize, c.kda_width() as usize]);
    }
    None
}

/// The family's shapes for `checkpoint_coded::Coded`: a precomputed name
/// table because `Shapes::shape_of` returns a borrowed slice (upstream's
/// `shape` callback fills a caller buffer; `cuda_dfloat11.zig:28`).
pub struct ConfigShapes {
    shapes: HashMap<String, Vec<usize>>,
}

impl ConfigShapes {
    /// The shapes `shape_of` gives every name this config can code.
    #[must_use]
    pub fn of(c: &Config) -> ConfigShapes {
        let mut shapes = HashMap::new();
        let mut put = |name: String| {
            if let Some(s) = shape_of(c, &name) {
                shapes.insert(name, vec![s[0], s[1]]);
            }
        };
        put("lm_head.weight".to_string());
        put(format!("{PREFIX}embed_tokens.weight"));
        for layer in 0..=c.layers {
            for tail in [
                "self_attn.q_proj.weight",
                "self_attn.k_proj.weight",
                "self_attn.v_proj.weight",
                "self_attn.o_proj.weight",
                "self_attn.kv_b_proj.weight",
            ] {
                put(format!("{LAYERS}{layer}.{tail}"));
            }
        }
        ConfigShapes { shapes }
    }
}

impl Shapes for ConfigShapes {
    fn shape_of(&self, name: &str) -> Option<&[usize]> {
        self.shapes.get(name).map(Vec::as_slice)
    }
}

/// Why `attach` refused.
#[derive(Debug)]
pub enum Error {
    Io(std::io::Error),
    Config(dfloat11_config::Error),
    Coded(checkpoint_coded::Error),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Io(e) => e.fmt(f),
            Error::Config(e) => e.fmt(f),
            Error::Coded(e) => e.fmt(f),
        }
    }
}

impl std::error::Error for Error {}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Error {
        Error::Io(e)
    }
}

impl From<dfloat11_config::Error> for Error {
    fn from(e: dfloat11_config::Error) -> Error {
        Error::Config(e)
    }
}

impl From<checkpoint_coded::Error> for Error {
    fn from(e: checkpoint_coded::Error) -> Error {
        Error::Coded(e)
    }
}

/// config.json's dfloat11_config, when it has one, attached to `cks`; `c` must outlive them.
///
/// Upstream: `cuda_dfloat11.zig:35  pub fn attach`.
///
/// # Errors
/// The config read/parse refusal or a coded-group attachment refusal.
pub fn attach(dir: &str, c: &Config, cks: &mut [&mut Checkpoint]) -> Result<(), Error> {
    let path = Path::new(dir).join("config.json");
    let text = std::fs::read_to_string(&path)?;
    if text.len() > (1 << 24) {
        return Err(Error::Io(std::io::Error::other("StreamTooLong")));
    }
    let Some(coding) = dfloat11_config::parse(&text)? else {
        return Ok(());
    };
    for ck in cks.iter_mut() {
        checkpoint_coded::attach(ck, &coding, Some(Box::new(ConfigShapes::of(c))))?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use tensorfold_core::checkpoint_fixture::{self, Entry as FixtureEntry};
    use tensorfold_core::dfloat11_fixtures::GROUPS;
    use tensorfold_safetensors::DType;

    use crate::cuda_formats::{self, Declared, Format, Stored};

    static NEXT: AtomicUsize = AtomicUsize::new(0);

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(tag: &str) -> TempDir {
            let n = NEXT.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir()
                .join(format!("tf-glm-dfloat11-{tag}-{}-{n}", std::process::id()));
            let _ = fs::remove_dir_all(&path);
            fs::create_dir_all(&path).unwrap();
            TempDir(path)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    /// Upstream: `cuda_dfloat11.zig:51`'s walk.
    #[test]
    fn the_coded_names_shapes_are_the_published_bf16_checkpoints_header_shapes_rows_first() {
        let c = Config::default();
        // the published bf16 headers' shapes at the default sizes: layer 5 is KDA, 3 and the MTP layer (45) are MLA
        assert!(c.kind(5) == Kind::Kda && c.kind(3) == Kind::Mla && c.kind(45) == Kind::Mla);
        let stored: [(&str, [usize; 2]); 8] = [
            ("lm_head.weight", [154880, 4096]),
            ("model.language_model.embed_tokens.weight", [154880, 4096]),
            (
                "model.language_model.layers.5.self_attn.q_proj.weight",
                [8192, 4096],
            ),
            (
                "model.language_model.layers.5.self_attn.k_proj.weight",
                [8192, 4096],
            ),
            (
                "model.language_model.layers.5.self_attn.v_proj.weight",
                [8192, 4096],
            ),
            (
                "model.language_model.layers.5.self_attn.o_proj.weight",
                [4096, 8192],
            ),
            (
                "model.language_model.layers.3.self_attn.kv_b_proj.weight",
                [32768, 512],
            ),
            (
                "model.language_model.layers.45.self_attn.kv_b_proj.weight",
                [32768, 512],
            ),
        ];
        for (name, shape) in stored {
            assert_eq!(shape_of(&c, name), Some(shape), "{name}");
        }
        // names the loader is not given coded: no shape, so a coded one is refused by name
        for name in [
            "model.language_model.layers.3.self_attn.o_proj.weight",
            "model.language_model.layers.5.self_attn.kv_b_proj.weight",
            "model.language_model.layers.5.self_attn.q_proj",
            "model.language_model.layers.46.self_attn.q_proj.weight",
            "model.language_model.layers.x.self_attn.q_proj.weight",
            "model.language_model.norm.weight",
            "model.visual.blocks.0.attn.qkv.weight",
        ] {
            assert_eq!(shape_of(&c, name), None, "{name}");
        }
    }

    fn group_entries(
        prefix: &str,
        group: &tensorfold_core::dfloat11_fixtures::Group,
    ) -> Vec<OwnedEntry> {
        let parts: [(&str, &str, &[u8], Vec<usize>); 6] = [
            ("luts", "U8", group.luts, vec![group.luts.len() / 256, 256]),
            (
                "encoded_exponent",
                "U8",
                group.encoded_exponent,
                vec![group.encoded_exponent.len()],
            ),
            (
                "sign_mantissa",
                "U8",
                group.sign_mantissa,
                vec![group.sign_mantissa.len()],
            ),
            (
                "output_positions",
                "U8",
                group.output_positions,
                vec![group.output_positions.len()],
            ),
            ("gaps", "U8", group.gaps, vec![group.gaps.len()]),
            ("split_positions", "I64", &[], vec![0]),
        ];
        parts
            .into_iter()
            .map(|(suffix, dtype, bytes, shape)| OwnedEntry {
                name: format!("{prefix}.{suffix}"),
                dtype,
                shape,
                bytes,
            })
            .collect()
    }

    struct OwnedEntry {
        name: String,
        dtype: &'static str,
        shape: Vec<usize>,
        bytes: &'static [u8],
    }

    impl OwnedEntry {
        fn as_entry(&self) -> FixtureEntry<'_> {
            FixtureEntry {
                name: &self.name,
                dtype: self.dtype,
                shape: &self.shape,
                bytes: self.bytes,
            }
        }
    }

    fn write_entries(dir: &Path, entries: &[OwnedEntry]) {
        let refs: Vec<FixtureEntry<'_>> = entries.iter().map(OwnedEntry::as_entry).collect();
        checkpoint_fixture::write(&dir.join("model.safetensors"), &refs).unwrap();
    }

    /// Upstream: `cuda_dfloat11.zig:78`'s walk.
    #[test]
    fn a_config_with_the_coding_attaches_it_to_every_checkpoint_given_one_without_leaves_them_as_they_were()
     {
        let tmp = TempDir::new("attach");
        let dir = tmp.path();
        let group = &GROUPS[2]; // 1,500 elements, blocks of 4 threads
        let entries = group_entries("model.language_model.layers.5.self_attn.q_proj", group);
        write_entries(dir, &entries);
        // a model whose q_proj has the fixture's 1,500 elements: 12 heads of 5 dims, 25 wide
        let c = Config {
            kda_heads: 12,
            kda_dim: 5,
            hidden: 25,
            ..Config::default()
        };
        let dir_text = dir.to_str().unwrap();
        fs::write(dir.join("config.json"), r#"{"model_type":"glm"}"#).unwrap();
        {
            let mut ck = Checkpoint::open_prefix(dir, PREFIX).unwrap();
            attach(dir_text, &c, &mut [&mut ck]).unwrap();
            assert!(ck.coded.is_none());
            ck.close();
        }
        fs::write(
            dir.join("config.json"),
            concat!(
                r#"{"dfloat11_config":{"version":"0.2.0","bytes_per_thread":8,"threads_per_block":[4],"pattern_dict":"#,
                r#"{"model\\.language_model\\.layers\\.\\d+\\.self_attn\\.q_proj":[]}}}"#
            ),
        )
        .unwrap();
        let mut ck = Checkpoint::open_prefix(dir, PREFIX).unwrap();
        attach(dir_text, &c, &mut [&mut ck]).unwrap();
        let q = ck
            .get(concat!(
                "model.language_model.",
                "layers.5.self_attn.q_proj.weight"
            ))
            .unwrap();
        assert!(q.is(DType::BF16, &[60, 25]));
        assert_eq!(q.data, group.want);
        ck.close();
    }

    /// The host bf16 cut of `cuda_formats.cut` / `cutProj` (`cuda_dfloat11_test.zig:24-80`):
    /// `cuda_formats.zig`'s cut/pack half builds a device `projection.Proj` and
    /// is unported, so the test keeps only the same-format Bf16 copy branch
    /// with `formatOne` over the ported `cuda_formats::of`.
    fn format_one(ck: &Checkpoint, module: &str, wants: &[Format]) -> Result<Format, ()> {
        let w = ck.get(&format!("{module}.weight")).map_err(|_| ())?;
        let f = cuda_formats::of(
            Declared::Mixed(None),
            Stored {
                weight: cuda_formats::meta_of(&w),
                scale: None,
                csf: false,
                csf0: None,
            },
        )
        .map_err(|_| ())?;
        if wants.contains(&f) { Ok(f) } else { Err(()) }
    }

    struct Part<'a> {
        rel: &'a str,
        rows: Option<(usize, usize)>,
        cols: Option<(usize, usize)>,
    }

    fn cut(
        ck: &Checkpoint,
        mods: &[&str],
        parts: &[Part<'_>],
        wants: &[Format],
        out: &mut Vec<u8>,
    ) -> Result<(), ()> {
        let mut got: Option<Format> = None;
        for m in mods {
            let f = format_one(ck, m, wants)?;
            if let Some(prev) = got {
                if prev != f {
                    return Err(());
                }
            }
            got = Some(f);
        }
        if got != Some(Format::Bf16) {
            return Err(());
        }
        for (q, m) in parts.iter().zip(mods) {
            let t = ck.get(&format!("{m}.weight")).map_err(|_| ())?;
            if let Some((lo, hi)) = q.cols {
                if t.rank() != 2 {
                    return Err(());
                }
                for r in 0..t.dim(0) {
                    let at = 2 * (r * t.dim(1) + lo);
                    let end = 2 * (r * t.dim(1) + hi);
                    out.extend_from_slice(&t.data[at..end]);
                }
            } else if let Some((lo, hi)) = q.rows {
                let total = t.dim(0);
                let numel: usize = t.shape.iter().product();
                if numel % total != 0 {
                    return Err(());
                }
                let per = 2 * numel / total;
                out.extend_from_slice(&t.data[lo * per..hi * per]);
            } else {
                out.extend_from_slice(t.data);
            }
        }
        Ok(())
    }

    fn cut_proj(
        ck: &Checkpoint,
        prefix: &str,
        i: u32,
        parts: &[Part<'_>],
        wants: &[Format],
        out: &mut Vec<u8>,
    ) -> Result<(), ()> {
        if parts.is_empty() || parts.len() > 3 {
            return Err(());
        }
        let mods: Vec<String> = parts
            .iter()
            .map(|q| format!("{prefix}layers.{i}.{}", q.rel))
            .collect();
        let mod_refs: Vec<&str> = mods.iter().map(String::as_str).collect();
        cut(ck, &mod_refs, parts, wants, out)
    }

    /// The head's rows 10 to 40, o_proj's columns 5 to 35 and q_proj whole, cut as the loader cuts them from `dir`.
    fn cuts(dir: &Path, c: &Config) -> Vec<u8> {
        let dir_text = dir.to_str().unwrap();
        let mut ck = Checkpoint::open_prefix(dir, PREFIX).unwrap();
        let mut head = Checkpoint::open_prefix(dir, "lm_head.").unwrap();
        attach(dir_text, c, &mut [&mut ck, &mut head]).unwrap();
        let mut out = Vec::new();
        cut(
            &head,
            &["lm_head"],
            &[Part {
                rel: "lm_head",
                rows: Some((10, 40)),
                cols: None,
            }],
            &[Format::Bf16, Format::Mxfp8],
            &mut out,
        )
        .unwrap();
        cut_proj(
            &ck,
            PREFIX,
            5,
            &[Part {
                rel: "self_attn.o_proj",
                rows: None,
                cols: Some((5, 35)),
            }],
            &[Format::Bf16, Format::Mxfp8],
            &mut out,
        )
        .unwrap();
        ck.release(); // the loader's, between layers: what was decoded goes, and the next cut decodes again
        cut_proj(
            &ck,
            PREFIX,
            5,
            &[Part {
                rel: "self_attn.q_proj",
                rows: None,
                cols: None,
            }],
            &[Format::Bf16],
            &mut out,
        )
        .unwrap();
        ck.close();
        head.close();
        out
    }

    /// Upstream: `cuda_dfloat11_test.zig:82`'s walk.
    #[test]
    fn the_loaders_cuts_of_coded_weights_head_rows_o_proj_columns_a_whole_q_proj_are_the_plain_checkpoints_bytes()
     {
        let group = &GROUPS[2]; // 1,500 elements, blocks of 4 threads
        let names: [(&str, [usize; 2]); 3] = [
            ("lm_head", [60, 25]),
            ("model.language_model.layers.5.self_attn.o_proj", [25, 60]),
            ("model.language_model.layers.5.self_attn.q_proj", [60, 25]),
        ];
        let coding = concat!(
            r#"{"dfloat11_config":{"version":"0.2.0","bytes_per_thread":8,"threads_per_block":[4],"pattern_dict":{"lm_head":[],"#,
            r#""model\\.language_model\\.layers\\.5\\.self_attn\\.o_proj":[],"model\\.language_model\\.layers\\.5\\.self_attn\\.q_proj":[]}}}"#
        );
        // a model whose three matrices have the fixture's 1,500 elements: 12 heads of 5 dims, 25 wide, 60 tokens
        let c = Config {
            kda_heads: 12,
            kda_dim: 5,
            hidden: 25,
            vocab: 60,
            ..Config::default()
        };
        let mut got = [Vec::new(), Vec::new()];
        for (out, as_groups) in got.iter_mut().zip(0..) {
            let tmp = TempDir::new(&format!("cuts-{as_groups}"));
            let dir = tmp.path();
            let mut entries = Vec::new();
            for (name, shape) in names {
                if as_groups == 0 {
                    entries.push(OwnedEntry {
                        name: format!("{name}.weight"),
                        dtype: "BF16",
                        shape: shape.to_vec(),
                        bytes: group.want,
                    });
                } else {
                    let parts: [(&str, &str, &[u8], Vec<usize>); 6] = [
                        ("luts", "U8", group.luts, vec![group.luts.len() / 256, 256]),
                        (
                            "encoded_exponent",
                            "U8",
                            group.encoded_exponent,
                            vec![group.encoded_exponent.len()],
                        ),
                        (
                            "sign_mantissa",
                            "U8",
                            group.sign_mantissa,
                            vec![group.sign_mantissa.len()],
                        ),
                        (
                            "output_positions",
                            "U8",
                            group.output_positions,
                            vec![group.output_positions.len()],
                        ),
                        ("gaps", "U8", group.gaps, vec![group.gaps.len()]),
                        ("split_positions", "I64", &[], vec![0]),
                    ];
                    for (suffix, dtype, bytes, shape) in parts {
                        entries.push(OwnedEntry {
                            name: format!("{name}.{suffix}"),
                            dtype,
                            shape,
                            bytes,
                        });
                    }
                }
            }
            write_entries(dir, &entries);
            fs::write(
                dir.join("config.json"),
                if as_groups == 0 {
                    r#"{"model_type":"glm"}"#
                } else {
                    coding
                },
            )
            .unwrap();
            *out = cuts(dir, &c);
        }
        assert_eq!(got[0].len(), 2 * (30 * 25 + 25 * 30 + 1500));
        assert_eq!(
            &got[0][0..2 * 30 * 25],
            &group.want[2 * 10 * 25..2 * 40 * 25]
        );
        assert_eq!(
            &got[0][2 * 30 * 25..][0..2 * 30],
            &group.want[2 * 5..2 * 35]
        ); // o_proj's first row
        assert_eq!(got[0], got[1]);
    }
}
