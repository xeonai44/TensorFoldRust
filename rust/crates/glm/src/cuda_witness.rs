//! The execution witness's GLM-5.3-Flash path on CUDA: EXL3 4-bit experts,
//! every rank on rank 0's host, no drafting.
//!
//! Port of the host-testable half of `zig/src/families/glm/cuda_witness.zig`
//! (127 lines): admission (`wanted`), path selection (`pathOf`), the
//! config.json width (`uniformBits`), loaded-expert width checks
//! (`fourBitExperts`), rank agreement (`Peer`, `agree`) and the family facts.
//! `mine` (reading `/proc` boot id, real paths and CUDA device attributes) and
//! `gather` (the NCCL all-gather) are device/runtime-bound and stay gaps.

use serde_json::Value;
use tensorfold_core::runtime_sha256::{Backend, Hash};

use crate::config::Config;
use crate::cuda_exl3;

/// One rank's facts beside the files rank 0 reads: its host's boot, its
/// folder, its kernels and its GPU.
///
/// Upstream: `cuda_witness.zig:10  pub const Peer`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Peer {
    pub boot: [u8; 32],
    pub dir: [u8; 32],
    pub kernels: [u8; 32],
    pub device: [u8; 32],
    pub capability: u64,
    pub driver: u64,
    pub sms: u64,
}

impl Peer {
    /// The struct's bytes in native order (upstream's `std.mem.sliceAsBytes(peers)`):
    /// no unsafe cast — the fields are concatenated explicitly.
    fn to_bytes(self) -> Vec<u8> {
        let mut out = Vec::with_capacity(4 * 32 + 3 * 8);
        out.extend_from_slice(&self.boot);
        out.extend_from_slice(&self.dir);
        out.extend_from_slice(&self.kernels);
        out.extend_from_slice(&self.device);
        out.extend_from_slice(&self.capability.to_ne_bytes());
        out.extend_from_slice(&self.driver.to_ne_bytes());
        out.extend_from_slice(&self.sms.to_ne_bytes());
        out
    }
}

/// The paths, one a world size the EXL3 checkpoint's 128-column cuts divide.
///
/// Upstream: `cuda_witness.zig:23  const paths`.
pub const PATHS: [(usize, &str); 3] = [
    (2, "glm5_3-flash/cuda/tp2/exl3-4bpw/text"),
    (4, "glm5_3-flash/cuda/tp4/exl3-4bpw/text"),
    (8, "glm5_3-flash/cuda/tp8/exl3-4bpw/text"),
];

/// The engine's open options that witness admission reads (upstream's
/// `anytype o` with the same field names).
///
/// Upstream: `cuda_witness.zig:31  pub fn wanted`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Options {
    pub execution_witness: bool,
    pub rank: u32,
    pub tp: u32,
    pub drafts: bool,
    pub vision: Option<u32>,
    pub drafter: Option<String>,
    pub glp: Option<String>,
    pub slide: bool,
    pub record: Option<String>,
    pub learn: Option<String>,
    pub recall: bool,
    pub mtp_drafts: Option<u32>,
}

/// Before the load: the flag on rank 0 of 2 or more; the engine's drafting is
/// checked after it (feature_excluded).
///
/// Upstream: `cuda_witness.zig:32  pub fn wanted`.
#[must_use]
pub fn wanted(o: &Options) -> bool {
    o.execution_witness
        && o.rank == 0
        && o.tp > 1
        && o.vision.is_none()
        && o.drafter.is_none()
        && o.glp.is_none()
        && !o.slide
        && o.record.is_none()
        && o.learn.is_none()
        && !o.recall
        && o.mtp_drafts.unwrap_or(0) == 0
}

/// After the load: the path GLM-5.3-Flash's whole backbone takes at `world`
/// ranks with no MTP head or drafter loaded.
///
/// Upstream: `cuda_witness.zig:37  pub fn pathOf`.
#[must_use]
pub fn path_of(
    c: &Config,
    bits: Option<u32>,
    world: usize,
    drafting: bool,
) -> Option<&'static str> {
    if drafting
        || c.dsa
        || c.run != c.layers
        || c.layers != 45
        || c.hidden != 4096
        || c.experts != 288
        || c.vocab != 154880
    {
        return None;
    }
    if !c.exl3 || bits != Some(4) {
        return None;
    }
    PATHS
        .iter()
        .find(|(w, _)| *w == world)
        .map(|(_, path)| *path)
}

/// config.json's EXL3 width when every routed expert takes it (whole `bits`,
/// no `avg_bits`, codebook mcg); else null.
///
/// Upstream: `cuda_witness.zig:43  pub fn uniformBits`.
#[must_use]
pub fn uniform_bits(config_json: &str) -> Option<u32> {
    let parsed: Value = serde_json::from_str(config_json).ok()?;
    let q = cuda_exl3::block(&parsed)?;
    if q.get("avg_bits").is_some() {
        return None;
    }
    let book = q.get("codebook")?;
    if book.as_str() != Some("mcg") {
        return None;
    }
    let bits = q.get("bits")?;
    match bits {
        Value::Number(n) => {
            if n.is_i64() || n.is_u64() {
                let b = n.as_u64()?;
                if (1..=8).contains(&b) {
                    return Some(b as u32);
                }
            }
            None
        }
        _ => None,
    }
}

/// A loaded layer's feed-forward kind, as `four_bit_experts` reads it
/// (upstream's `.ffn.moe.exl3` union view).
#[derive(Clone, Copy, Debug)]
pub enum WitnessFfn<'a> {
    Dense,
    Moe { exl3: Option<&'a cuda_exl3::Experts> },
}

/// The layer view `four_bit_experts` walks (upstream's `layers: anytype`).
pub trait WitnessLayer {
    fn ffn(&self) -> WitnessFfn<'_>;
}

impl WitnessLayer for WitnessFfn<'_> {
    fn ffn(&self) -> WitnessFfn<'_> {
        *self
    }
}

/// After the load: every routed expert's gate, up and down at 4 bits (8
/// half-bits), as the loader read their trellises.
///
/// Upstream: `cuda_witness.zig:55  pub fn fourBitExperts`.
#[must_use]
pub fn four_bit_experts<L: WitnessLayer>(layers: &[L]) -> bool {
    for l in layers {
        if let WitnessFfn::Moe { exl3 } = l.ffn() {
            let Some(x) = exl3 else {
                return false;
            };
            if x.uniform_gu != 8 || x.uniform_d != 8 {
                return false;
            }
        }
    }
    true
}

/// The ranks' facts as one digest, in rank order, when each names rank 0's
/// boot, folder and kernels; null otherwise.
///
/// Upstream: `cuda_witness.zig:82  pub fn agree`.
#[must_use]
pub fn agree(peers: &[Peer]) -> Option<[u8; 32]> {
    let first = peers.first()?;
    let zero = [0u8; 32];
    if first.boot == zero || first.dir == zero {
        return None;
    }
    for p in peers {
        if p.boot != first.boot || p.dir != first.dir {
            return None;
        }
        if p.kernels != first.kernels {
            return None;
        }
    }
    let mut h = Hash::init(Backend::Software);
    for p in peers {
        h.update(&p.to_bytes());
    }
    Some(h.final_result())
}

/// The facts `components` binds as the family's: the ranks' digest's words,
/// the world and the expert width.
///
/// Upstream: `cuda_witness.zig:98  pub fn facts`.
#[must_use]
pub fn facts(peers: [u8; 32], world: usize, bits: u32) -> [u64; 6] {
    let mut out = [0u64; 6];
    for (i, chunk) in peers.chunks_exact(8).enumerate() {
        let mut b = [0u8; 8];
        b.copy_from_slice(chunk);
        out[i] = u64::from_le_bytes(b);
    }
    out[4] = world as u64;
    out[5] = u64::from(bits);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cuda_exl3::Experts as X3Experts;
    use crate::config::Config;

    fn flash() -> Config {
        Config {
            exl3: true,
            ..Config::default()
        }
    }

    #[test]
    fn execution_witness_glm_53_flash_exl3_4_bit_at_2_4_and_8_ranks_without_drafting_takes_its_path() {
        // upstream cuda_witness_test.zig:11
        let f = flash();
        assert_eq!(
            Some("glm5_3-flash/cuda/tp2/exl3-4bpw/text"),
            path_of(&f, Some(4), 2, false)
        );
        assert_eq!(
            Some("glm5_3-flash/cuda/tp4/exl3-4bpw/text"),
            path_of(&f, Some(4), 4, false)
        );
        assert_eq!(
            Some("glm5_3-flash/cuda/tp8/exl3-4bpw/text"),
            path_of(&f, Some(4), 8, false)
        );
    }

    #[test]
    fn execution_witness_glm_drafting_another_width_world_format_thin_backbone_or_full_glm_53_takes_no_path() {
        // upstream cuda_witness_test.zig:20
        let f = flash();
        assert_eq!(None, path_of(&f, Some(4), 2, true));
        assert_eq!(None, path_of(&f, Some(3), 2, false));
        assert_eq!(None, path_of(&f, None, 2, false));
        for world in [1usize, 3, 16] {
            assert_eq!(None, path_of(&f, Some(4), world, false));
        }
        let nvfp4 = Config {
            exl3: false,
            ..f.clone()
        };
        assert_eq!(None, path_of(&nvfp4, Some(4), 2, false));
        let thin = Config {
            run: 4,
            ..f.clone()
        };
        assert_eq!(None, path_of(&thin, Some(4), 2, false));
        let dsa = Config {
            dsa: true,
            ..f.clone()
        };
        assert_eq!(None, path_of(&dsa, Some(4), 2, false));
        let wide = Config {
            hidden: 6144,
            ..f
        };
        assert_eq!(None, path_of(&wide, Some(4), 2, false));
    }

    #[test]
    fn execution_witness_glms_expert_width_is_config_jsons_whole_mcg_bits_never_an_average() {
        // upstream cuda_witness_test.zig:35
        let tr3 = "{\"model_type\":\"glm5_next\",\"quantization_config\":{\"bits\":4,\"codebook\":\"mcg\",\"head_bits\":16,\"quant_method\":\"exl3\"}}";
        assert_eq!(Some(4), uniform_bits(tr3));
        let nested = "{\"text_config\":{\"quantization_config\":{\"bits\":4,\"codebook\":\"mcg\",\"quant_method\":\"exl3\"}}}";
        assert_eq!(Some(4), uniform_bits(nested));
        for text in [
            "{\"quantization_config\":{\"bits\":4,\"avg_bits\":4.05,\"codebook\":\"mcg\",\"quant_method\":\"exl3\"}}",
            "{\"quantization_config\":{\"bits\":4,\"codebook\":\"mul1\",\"quant_method\":\"exl3\"}}",
            "{\"quantization_config\":{\"bits\":3.5,\"codebook\":\"mcg\",\"quant_method\":\"exl3\"}}",
            "{\"quantization_config\":{\"codebook\":\"mcg\",\"quant_method\":\"exl3\"}}",
            "{}",
            "not json",
        ] {
            assert_eq!(None, uniform_bits(text));
        }
    }

    struct Layer {
        ffn: Ffn,
    }

    enum Ffn {
        Dense,
        Moe { exl3: Option<X3Experts> },
    }

    impl WitnessLayer for Layer {
        fn ffn(&self) -> WitnessFfn<'_> {
            match &self.ffn {
                Ffn::Dense => WitnessFfn::Dense,
                Ffn::Moe { exl3 } => WitnessFfn::Moe { exl3: exl3.as_ref() },
            }
        }
    }

    #[test]
    fn execution_witness_glms_path_needs_every_loaded_routed_expert_at_4_bits_whatever_config_json_says() {
        // upstream cuda_witness_test.zig:52
        let four = X3Experts::default();
        let mut layers = [
            Layer { ffn: Ffn::Dense },
            Layer {
                ffn: Ffn::Moe { exl3: Some(four) },
            },
            Layer {
                ffn: Ffn::Moe { exl3: Some(four) },
            },
        ];
        assert!(four_bit_experts(&layers));
        if let Ffn::Moe { exl3: Some(x) } = &mut layers[2].ffn {
            x.uniform_d = 6;
        }
        assert!(!four_bit_experts(&layers));
        if let Ffn::Moe { exl3: Some(x) } = &mut layers[2].ffn {
            x.uniform_d = 8;
            x.uniform_gu = 0;
        }
        assert!(!four_bit_experts(&layers));
        layers[2].ffn = Ffn::Moe { exl3: None };
        assert!(!four_bit_experts(&layers));
    }

    fn peer(boot: u8, dir: u8, kernels: u8, device: u8) -> Peer {
        Peer {
            boot: [boot; 32],
            dir: [dir; 32],
            kernels: [kernels; 32],
            device: [device; 32],
            capability: 120,
            driver: 13000,
            sms: 188,
        }
    }

    #[test]
    fn execution_witness_glm_ranks_agree_only_on_rank_0s_host_folder_and_kernels_the_digest_binds_every_ranks_gpu() {
        // upstream cuda_witness_test.zig:73
        let same = [peer(1, 2, 0, 3), peer(1, 2, 0, 3)];
        let d = agree(&same).unwrap();
        assert_eq!(None, agree(&[peer(1, 2, 0, 3), peer(9, 2, 0, 3)]));
        assert_eq!(None, agree(&[peer(1, 2, 0, 3), peer(1, 9, 0, 3)]));
        assert_eq!(None, agree(&[peer(1, 2, 0, 3), peer(1, 2, 7, 3)]));
        assert_eq!(None, agree(&[peer(0, 2, 0, 3), peer(0, 2, 0, 3)]));
        assert_eq!(None, agree(&[peer(1, 0, 0, 3), peer(1, 0, 0, 3)]));
        assert_eq!(None, agree(&[]));
        let mut other = same;
        other[1].device = [4; 32];
        assert_ne!(d, agree(&other).unwrap());
        other = same;
        other[1].driver = 13010;
        assert_ne!(d, agree(&other).unwrap());
        let f = facts(d, 2, 4);
        assert_eq!(2, f[4]);
        assert_eq!(4, f[5]);
    }

    #[test]
    fn execution_witness_glm_opens_a_witness_on_rank_0_of_two_or_more_ranks_only_its_drafting_judged_after_the_load() {
        // upstream cuda_witness_test.zig:104
        let base = Options {
            execution_witness: true,
            rank: 0,
            tp: 2,
            ..Options::default()
        };
        assert!(wanted(&base));
        assert!(!wanted(&Options {
            execution_witness: false,
            ..base.clone()
        }));
        assert!(!wanted(&Options {
            rank: 1,
            ..base.clone()
        }));
        assert!(!wanted(&Options {
            tp: 1,
            ..base.clone()
        }));
        assert!(wanted(&Options {
            drafts: true,
            ..base.clone()
        }));
        assert!(!wanted(&Options {
            drafter: Some("d".into()),
            ..base.clone()
        }));
        assert!(!wanted(&Options {
            vision: Some(1),
            ..base.clone()
        }));
        assert!(!wanted(&Options {
            glp: Some("g".into()),
            ..base.clone()
        }));
        assert!(!wanted(&Options {
            slide: true,
            ..base.clone()
        }));
        assert!(!wanted(&Options {
            record: Some("r".into()),
            ..base.clone()
        }));
        assert!(!wanted(&Options {
            learn: Some("l".into()),
            ..base.clone()
        }));
        assert!(!wanted(&Options {
            recall: true,
            ..base.clone()
        }));
        assert!(!wanted(&Options {
            mtp_drafts: Some(2),
            ..base
        }));
    }
}
