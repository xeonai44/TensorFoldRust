//! The chat checkpoints the supported-models guide serves, with Hub sizes and
//! the one-stream speeds our docs measured.
//!
//! Port of `zig/src/cli/catalog.zig` (195 lines).

/// The backend a measurement ran on.
///
/// Upstream: `catalog.zig:2  sys.machine.Backend`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Backend {
    Metal,
    Cuda,
}

/// One stream's decode tok/s with drafts as shipped (or `plain`), on the chip
/// it ran on, and the doc that records it.
///
/// Upstream: `catalog.zig:5  pub const Speed`.
#[derive(Clone, Copy, Debug)]
pub struct Speed {
    pub backend: Backend,
    pub chip: &'static str,
    pub tok_s: f32,
    pub plain: bool,
    pub src: &'static str,
}

/// TensorFold Web's quality suite on this checkpoint (`tools/quality_suite.py`):
/// items passed of those graded.
///
/// Upstream: `catalog.zig:8  pub const Quality`.
#[derive(Clone, Copy, Debug)]
pub struct Quality {
    pub passed: u16,
    pub items: u16,
    pub receipt: &'static str,
}

/// The suite every quality figure here was measured with; a run under another
/// digest is not comparable.
///
/// Upstream: `catalog.zig:11  pub const quality_digest`.
pub const QUALITY_DIGEST: &str = "d21a62442423";
/// Upstream: `catalog.zig:12  pub const current_quality_digest`.
pub const CURRENT_QUALITY_DIGEST: &str = "cb6d38c977a7";

/// Upstream: `catalog.zig:14  pub fn qualityIsLegacy`.
#[must_use]
pub fn quality_is_legacy(digest: &str) -> bool {
    digest != CURRENT_QUALITY_DIGEST
}

/// Upstream: `catalog.zig:18  pub fn qualityNotice`.
pub fn quality_notice(out: &mut dyn std::io::Write, digest: &str) -> std::io::Result<()> {
    if !quality_is_legacy(digest) {
        return Ok(());
    }
    write!(out, "Quality scores use legacy suite {digest}")?;
    if digest == "d21a62442423" {
        out.write_all(b" (MMLU: 32 tokens; long context: 48 tokens)")?;
    }
    writeln!(
        out,
        ". Current suite {CURRENT_QUALITY_DIGEST} uses MMLU 512 and long-context 1024 tokens; scores under different digests are not comparable."
    )
}

/// How the drafter interacts with M5 tensor units.
///
/// Upstream: `catalog.zig:35  m5: enum { any, drafts, only }`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum M5 {
    Any,
    Drafts,
    Only,
}

/// One supported checkpoint.
///
/// Upstream: `catalog.zig:24  pub const Entry`.
#[derive(Clone, Copy, Debug)]
pub struct Entry {
    pub title: &'static str,
    pub format: &'static str,
    pub repo: &'static str,
    pub revision: Option<&'static str>,
    pub drafter: Option<&'static str>,
    pub drafter_revision: Option<&'static str>,
    /// Installed with `hf download` into ~/models/DIR as its recipe does, not
    /// with `tensorfold pull`.
    pub hf_dir: Option<&'static str>,
    /// Safetensors bytes on the Hub, drafter included.
    pub download: u64,
    /// Main-model bytes for a pre-M5 recipe that omits the drafter, when
    /// different from the combined total.
    pub download_main: Option<u64>,
    /// What the engine keeps resident, where the model guide documents a
    /// figure other than the download.
    pub resident: Option<u64>,
    pub metal: bool,
    pub cuda: bool,
    /// Machines its recipe needs; GLM-5.3-Flash is served by a pair.
    pub machines: u8,
    /// `drafts`: M1-M4 serve it without its drafter (M5 tensor units); `only`:
    /// M1-M4 untested.
    pub m5: M5,
    pub speeds: &'static [Speed],
    pub quality: Option<Quality>,
    pub recipe: &'static str,
}

impl Entry {
    /// Upstream: `catalog.zig:42  pub fn residentBytes`.
    #[must_use]
    pub fn resident_bytes(&self) -> u64 {
        self.resident.unwrap_or(self.download)
    }
}

const fn tenths_gib(t: u64) -> u64 {
    t * (1 << 30) / 10
}

const fn entry(
    title: &'static str,
    format: &'static str,
    repo: &'static str,
    download: u64,
    recipe: &'static str,
) -> Entry {
    Entry {
        title,
        format,
        repo,
        revision: None,
        drafter: None,
        drafter_revision: None,
        hf_dir: None,
        download,
        download_main: None,
        resident: None,
        metal: false,
        cuda: false,
        machines: 1,
        m5: M5::Any,
        speeds: &[],
        quality: None,
        recipe,
    }
}

const M: Backend = Backend::Metal;
const C: Backend = Backend::Cuda;

/// Upstream: `catalog.zig:54  pub const entries`.
pub const ENTRIES: &[Entry] = &[
    Entry {
        revision: Some("93760be4f1f69842a46bc13dbdc0f19e291392a3"),
        metal: true,
        cuda: true,
        quality: Some(Quality {
            passed: 142,
            items: 228,
            receipt: "docs/receipts/quality-suite/mlx-community--Qwen3.5-2B-MLX-4bit.m5-ultra.json",
        }),
        ..entry(
            "Qwen3.5-2B",
            "MLX 4-bit",
            "mlx-community/Qwen3.5-2B-MLX-4bit",
            1_722_271_785,
            "docs/recipes/qwen3.5-2b-native.md",
        )
    },
    Entry {
        drafter: Some("z-lab/Qwen3.8-27B-DFlash2"),
        download: 16_054_541_349 + 3_848_817_896,
        metal: true,
        cuda: true,
        speeds: &[
            Speed { backend: M, chip: "M5 Ultra", tok_s: 126.0, plain: false, src: "CHANGELOG 1.1.0" },
            Speed { backend: M, chip: "M3 Ultra", tok_s: 77.0, plain: false, src: "CHANGELOG 1.2.6" },
            Speed { backend: M, chip: "M5 Max", tok_s: 64.0, plain: false, src: "CHANGELOG 1.0.3" },
            Speed { backend: M, chip: "M5 Pro", tok_s: 47.2, plain: false, src: "docs/recipes/qwen3.8-27b.md (1.2.1)" },
            Speed { backend: C, chip: "GB10", tok_s: 32.9, plain: false, src: "docs/receipts/qwen-cuda-first-token" },
        ],
        quality: Some(Quality {
            passed: 201,
            items: 228,
            receipt: "docs/receipts/quality-suite/TensorFold--Qwen3.8-27B-MLX-4bit.m5-ultra.json",
        }),
        ..entry(
            "Qwen3.8-27B",
            "MLX 4-bit + DFlash2",
            "TensorFold/Qwen3.8-27B-MLX-4bit",
            16_054_541_349 + 3_848_817_896,
            "docs/recipes/qwen3.8-27b.md",
        )
    },
    Entry {
        metal: true,
        cuda: true,
        speeds: &[
            Speed { backend: M, chip: "M5 Ultra", tok_s: 348.0, plain: false, src: "docs/recipes/nemotron-3.5.md" },
            Speed { backend: M, chip: "M5 Max", tok_s: 262.8, plain: false, src: "RELEASE-NOTES-1.0.0.md" },
            Speed { backend: M, chip: "M3 Ultra", tok_s: 188.0, plain: false, src: "docs/recipes/nemotron-3.5.md" },
            Speed { backend: C, chip: "GB10", tok_s: 133.0, plain: false, src: "CHANGELOG 1.0.6" },
            Speed { backend: C, chip: "RTX PRO 6000", tok_s: 607.0, plain: false, src: "CHANGELOG 1.0.6" },
            Speed { backend: C, chip: "RTX 3090", tok_s: 252.0, plain: false, src: "CHANGELOG 1.0.3" },
        ],
        quality: Some(Quality {
            passed: 192,
            items: 228,
            receipt: "docs/receipts/quality-suite/TensorFold--NVIDIA-Nemotron-3.5-Lightning-30B-A3B-MLX-4bit.m5-max.json",
        }),
        ..entry(
            "Nemotron 3.5 Lightning 30B-A3B",
            "MLX 4-bit + MTP",
            "TensorFold/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-MLX-4bit",
            18_527_064_363,
            "docs/recipes/nemotron-3.5.md",
        )
    },
    Entry {
        metal: true,
        quality: Some(Quality {
            passed: 192,
            items: 228,
            receipt: "docs/receipts/quality-suite/TensorFold--NVIDIA-Nemotron-3.5-Lightning-30B-A3B-oQ4.m5-ultra.json",
        }),
        ..entry(
            "Nemotron 3.5 Lightning 30B-A3B",
            "oQ4",
            "TensorFold/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-oQ4",
            18_563_590_359,
            "docs/recipes/nemotron-3.5.md",
        )
    },
    Entry {
        metal: true,
        ..entry(
            "Nemotron 3.5 Lightning 30B-A3B",
            "oQ6",
            "TensorFold/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-oQ6",
            25_964_450_050,
            "docs/recipes/nemotron-3.5.md",
        )
    },
    Entry {
        metal: true,
        ..entry(
            "Nemotron 3.5 Lightning 30B-A3B",
            "oQ8",
            "TensorFold/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-oQ8",
            33_559_963_986,
            "docs/recipes/nemotron-3.5.md",
        )
    },
    Entry {
        cuda: true,
        speeds: &[Speed { backend: C, chip: "GB10", tok_s: 105.0, plain: false, src: "CHANGELOG 1.0.6" }],
        quality: Some(Quality {
            passed: 196,
            items: 228,
            receipt: "docs/receipts/quality-suite/nvidia--NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4.gb10.json",
        }),
        ..entry(
            "Nemotron 3.5 Lightning 30B-A3B",
            "NVFP4 + MTP",
            "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4",
            21_561_882_284,
            "docs/recipes/nemotron-3.5.md",
        )
    },
    Entry {
        revision: Some("82d93699acd3be9e4617c53360fe5b3f5dbeb1b3"),
        cuda: true,
        speeds: &[Speed { backend: C, chip: "GB10", tok_s: 38.2, plain: false, src: "docs/recipes/nemotron-3.5-super-vl.md" }],
        quality: Some(Quality {
            passed: 207,
            items: 228,
            receipt: "docs/receipts/quality-suite/nvidia--NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4.gb10.json",
        }),
        ..entry(
            "Nemotron 3.5 Super VL 120B-A12B",
            "NVFP4",
            "nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4",
            75_010_188_240,
            "docs/recipes/nemotron-3.5-super-vl.md",
        )
    },
    Entry {
        cuda: true,
        ..entry(
            "Nemotron 3.5 Bolt 74B-A9B",
            "NVIDIA 24 GB",
            "nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB",
            24_083_745_496,
            "docs/recipes/nemotron-omni-video.md",
        )
    },
    Entry {
        metal: true,
        speeds: &[
            Speed { backend: M, chip: "M5 Ultra", tok_s: 150.0, plain: false, src: "docs/recipes/speed-up-mode.md" },
            Speed { backend: M, chip: "M3 Ultra", tok_s: 96.0, plain: false, src: "CHANGELOG 1.0.12" },
        ],
        ..entry(
            "Qwen3.8 Flash Next",
            "MLX 6-bit + MTP",
            "TensorFold/Qwen3.8-Flash-Next-MLX-6bit-MTP",
            158_080_738_442,
            "docs/recipes/qwen3.8-flash-next.md",
        )
    },
    Entry {
        resident: Some(tenths_gib(733)),
        metal: true,
        cuda: true,
        speeds: &[
            Speed { backend: M, chip: "M3 Ultra", tok_s: 137.3, plain: false, src: "CHANGELOG 1.2.7" },
            Speed { backend: C, chip: "GB10", tok_s: 65.8, plain: false, src: "docs/receipts/flashnext-lanes" },
        ],
        quality: Some(Quality {
            passed: 209,
            items: 228,
            receipt: "docs/receipts/quality-suite/TensorFold--Qwen3.8-Flash-Next-MLX-4bit-MTP.m5-ultra.json",
        }),
        ..entry(
            "Qwen3.8 Flash Next",
            "MLX 4-bit + MTP",
            "TensorFold/Qwen3.8-Flash-Next-MLX-4bit-MTP",
            113_209_682_735,
            "docs/recipes/qwen3.8-flash-next.md",
        )
    },
    Entry {
        metal: true,
        machines: 2,
        ..entry(
            "GLM-5.3-Flash",
            "MLX 4-bit + MTP",
            "TensorFold/GLM-5.3-Flash-MLX-4bit-MTP",
            181_709_451_790,
            "docs/recipes/glm-5.3-flash.md",
        )
    },
    Entry {
        revision: Some("423acf37583782c51c142d145aef733d72943d93"),
        cuda: true,
        machines: 2,
        ..entry(
            "GLM-5.3-Flash",
            "NVFP4",
            "nvidia/GLM-5.3-Flash-NVFP4",
            204_439_103_396,
            "docs/recipes/glm-5.3-flash-cuda.md",
        )
    },
    Entry {
        revision: Some("76348ddb2be2e35e39ecfc00e75dc07703f4f3d5"),
        cuda: true,
        machines: 2,
        ..entry(
            "GLM-5.3-Flash",
            "FP4-Local",
            "nvidia/GLM-5.3-Flash-FP4-Local",
            177_463_841_024,
            "docs/recipes/glm-5.3-flash-cuda.md",
        )
    },
    Entry {
        revision: Some("667408d494bde191c2cb9dd4f4549827816b9275"),
        metal: true,
        cuda: true,
        speeds: &[
            Speed { backend: M, chip: "M5 Ultra", tok_s: 266.5, plain: false, src: "docs/recipes/lfm2.5-24b-a2b.md" },
            Speed { backend: M, chip: "M3 Ultra", tok_s: 194.0, plain: false, src: "CHANGELOG 1.0.12" },
            Speed { backend: C, chip: "GB10", tok_s: 87.0, plain: false, src: "docs/recipes/lfm2.5-24b-a2b.md" },
        ],
        quality: Some(Quality {
            passed: 173,
            items: 228,
            receipt: "docs/receipts/quality-suite/LiquidAI--LFM2.5-24B-A2B-MLX-4bit.m5-ultra.json",
        }),
        ..entry(
            "LFM2.5-24B-A2B",
            "MLX 4-bit",
            "LiquidAI/LFM2.5-24B-A2B-MLX-4bit",
            13_567_294_335,
            "docs/recipes/lfm2.5-24b-a2b.md",
        )
    },
    Entry {
        revision: Some("1deec53eb49571e21cdcbf82fd5839248f07ed88"),
        metal: true,
        speeds: &[Speed { backend: M, chip: "M3 Ultra", tok_s: 168.0, plain: false, src: "CHANGELOG 1.0.12" }],
        ..entry(
            "LFM2.5-24B-A2B",
            "MLX 6-bit",
            "LiquidAI/LFM2.5-24B-A2B-MLX-6bit",
            19_493_321_709,
            "docs/recipes/lfm2.5-24b-a2b.md",
        )
    },
    Entry {
        revision: Some("67ab417dd02d0c9545802a726df668620eae049d"),
        metal: true,
        speeds: &[Speed { backend: M, chip: "M3 Ultra", tok_s: 160.0, plain: false, src: "CHANGELOG 1.0.12" }],
        ..entry(
            "LFM2.5-24B-A2B",
            "MLX 8-bit",
            "LiquidAI/LFM2.5-24B-A2B-MLX-8bit",
            25_484_884_997,
            "docs/recipes/lfm2.5-24b-a2b.md",
        )
    },
    Entry {
        revision: Some("81169a9bc511a27c1b4eedb77a2cd98ced431847"),
        cuda: true,
        speeds: &[Speed { backend: C, chip: "GB10", tok_s: 115.7, plain: false, src: "docs/recipes/qwen3.6-moe.md" }],
        quality: Some(Quality {
            passed: 204,
            items: 228,
            receipt: "docs/receipts/quality-suite/TensorFold--Qwen3.6-35B-A3B-MLX-4bit-MTP.gb10.json",
        }),
        ..entry(
            "Qwen3.6-35B-A3B",
            "MLX 4-bit + MTP",
            "TensorFold/Qwen3.6-35B-A3B-MLX-4bit-MTP",
            20_877_599_118,
            "docs/recipes/qwen3.6-moe.md",
        )
    },
    Entry {
        revision: Some("1355db6a052410cfd62085d94b58866fd0f2c3c5"),
        resident: Some(tenths_gib(209)),
        cuda: true,
        speeds: &[Speed { backend: C, chip: "GB10", tok_s: 111.8, plain: false, src: "docs/recipes/qwen3.6-moe.md" }],
        ..entry(
            "Qwen3.6-35B-A3B",
            "NVFP4 + MTP",
            "nvidia/Qwen3.6-35B-A3B-NVFP4",
            23_424_338_320,
            "docs/recipes/qwen3.6-moe.md",
        )
    },
    Entry {
        revision: Some("696d436c404745a59f30e4939a658162b0a9e57f"),
        drafter: Some("z-lab/gemma-4-31B-it-DFlash"),
        drafter_revision: Some("eabd648301ce28583cc14757912e5e0f84e152e1"),
        download: 18_412_016_676 + 3_071_941_240,
        download_main: Some(18_412_016_676),
        metal: true,
        cuda: true,
        m5: M5::Drafts,
        speeds: &[
            Speed { backend: M, chip: "M5 Ultra", tok_s: 150.0, plain: false, src: "docs/recipes/gemma-4-native.md" },
            Speed { backend: M, chip: "M5 Ultra", tok_s: 51.0, plain: true, src: "docs/recipes/gemma-4-native.md" },
            Speed { backend: C, chip: "GB10", tok_s: 29.9, plain: false, src: "CHANGELOG 1.1.4" },
        ],
        ..entry(
            "Gemma 4 31B",
            "MLX 4-bit + DFlash",
            "mlx-community/gemma-4-31B-it-4bit",
            18_412_016_676 + 3_071_941_240,
            "docs/recipes/gemma-4-native.md",
        )
    },
    Entry {
        revision: Some("9524999057e0d277d26438606e033e2191fb465c"),
        hf_dir: Some("MiniMax-M3.1-Flash-MLX-mix34"),
        metal: true,
        speeds: &[Speed { backend: M, chip: "M5 Ultra", tok_s: 41.2, plain: false, src: "docs/recipes/minimax-m3.1-flash.md" }],
        ..entry(
            "MiniMax-M3.1-Flash",
            "3/4-bit, 32K window",
            "BobClawblaw/MiniMax-M3.1-Flash-MLX-mix34",
            218_737_136_413,
            "docs/recipes/minimax-m3.1-flash.md",
        )
    },
    Entry {
        revision: Some("916e7ca1044f1c3e7566163096243c940327224d"),
        hf_dir: Some("MiniMax-M3.1-Flash-MLX-mix256k"),
        metal: true,
        speeds: &[Speed { backend: M, chip: "M5 Ultra", tok_s: 44.0, plain: false, src: "docs/recipes/minimax-m3.1-flash.md" }],
        ..entry(
            "MiniMax-M3.1-Flash",
            "3/4-bit, 147K window",
            "BobClawblaw/MiniMax-M3.1-Flash-MLX-mix256k",
            203_109_159_689,
            "docs/recipes/minimax-m3.1-flash.md",
        )
    },
    Entry {
        revision: Some("3b93f9053b530488405ae9fca51d4900d6ce21f0"),
        hf_dir: Some("flint-int4"),
        resident: Some(tenths_gib(214)),
        metal: true,
        m5: M5::Only,
        ..entry(
            "Recursive Flint 40B-A2.5B",
            "MLX INT4",
            "RecursiveSI/flint-int4",
            22_568_912_600,
            "docs/recipes/flint.md",
        )
    },
    Entry {
        revision: Some("e52eb4627d11516b0c01de49210ab5a4e4061444"),
        cuda: true,
        speeds: &[Speed { backend: C, chip: "GB10", tok_s: 49.8, plain: false, src: "docs/recipes/kolibri-1.md" }],
        quality: Some(Quality {
            passed: 199,
            items: 228,
            receipt: "docs/receipts/quality-suite/Aleph-Alpha--Kolibri-1.gb10.json",
        }),
        ..entry(
            "Kolibri-1",
            "block FP8",
            "Aleph-Alpha/Kolibri-1",
            78_841_467_208,
            "docs/recipes/kolibri-1.md",
        )
    },
];

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn repo(path: &str) -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../..")
            .join(path)
    }

    /// Upstream: `catalog.zig:157  test "every entry is in the supported-models guide, its docs exist, and its speeds are on its backends"`.
    #[test]
    fn every_entry_is_in_the_supported_models_guide_its_docs_exist_and_its_speeds_are_on_its_backends() {
        let guide = std::fs::read_to_string(repo("docs/supported-models.md")).unwrap();
        for e in ENTRIES {
            assert!(guide.contains(e.repo), "{} is not in docs/supported-models.md", e.repo);
            assert!(repo(e.recipe).exists(), "{} is missing", e.recipe);
            for s in e.speeds {
                if s.src.starts_with("docs/") {
                    let end = s.src.find(' ').unwrap_or(s.src.len());
                    assert!(repo(&s.src[..end]).exists(), "{} is missing", &s.src[..end]);
                }
            }
        }
    }

    /// Upstream: `catalog.zig:169  test "every quality figure matches its receipt: the suite digest, the checkpoint, and the passed and graded items"`.
    #[test]
    fn every_quality_figure_matches_its_receipt() {
        for e in ENTRIES {
            let Some(q) = e.quality else { continue };
            let text = std::fs::read_to_string(repo(q.receipt)).unwrap();
            let root: serde_json::Value = serde_json::from_str(&text).unwrap();
            assert_eq!(root["suite"]["digest"].as_str(), Some(QUALITY_DIGEST));
            let checkpoint = root["checkpoint"].as_str().unwrap();
            let repo_id = checkpoint.split('@').next().unwrap();
            assert_eq!(repo_id, e.repo);
            let overall = root["quality"]["overall"].as_object().unwrap();
            assert_eq!(overall["passed"].as_i64(), Some(i64::from(q.passed)));
            assert_eq!(overall["items"].as_i64(), Some(i64::from(q.items)));
            assert_eq!(overall["unscored"].as_i64(), Some(0));
        }
    }

    /// Upstream: `catalog.zig:184  test "every entry has a size and a backend, and speeds on that backend"`.
    #[test]
    fn every_entry_has_a_size_and_a_backend_and_speeds_on_that_backend() {
        for e in ENTRIES {
            assert!(e.download > 0 && (e.metal || e.cuda), "{}", e.repo);
            assert!(e.recipe.starts_with("docs/recipes/"), "{}", e.recipe);
            assert!(e.repo.contains('/'), "{}", e.repo);
            if let Some(r) = e.revision {
                assert_eq!(r.len(), 40);
            }
            for s in e.speeds {
                assert!(s.tok_s > 0.0);
                assert!(match s.backend {
                    Backend::Metal => e.metal,
                    Backend::Cuda => e.cuda,
                });
            }
        }
    }

    /// Upstream: `catalog.zig:197? test "quality suite equality clears the notice and unknown digests do not inherit legacy caps"`.
    #[test]
    fn quality_suite_equality_clears_the_notice_and_unknown_digests_do_not_inherit_legacy_caps() {
        assert!(quality_is_legacy("d21a62442423"));
        assert!(!quality_is_legacy(CURRENT_QUALITY_DIGEST));
        assert!(quality_is_legacy("unknown"));
        let mut out = Vec::new();
        quality_notice(&mut out, CURRENT_QUALITY_DIGEST).unwrap();
        assert_eq!(String::from_utf8(out.clone()).unwrap(), "");
        quality_notice(&mut out, "unknown").unwrap();
        let text = String::from_utf8(out).unwrap();
        assert!(text.contains("legacy suite unknown"), "{text}");
        assert!(!text.contains("32 tokens"), "{text}");
        assert!(!text.contains("48 tokens"), "{text}");
    }
}
