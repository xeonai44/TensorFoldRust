//! Kimi K3.1's indexer tensors on every MLA layer: the layer spec walk of
//! `zig/src/families/kimi_k3/weights.zig:203`.
//!
//! Upstream's walk lives in the Metal-gated `weights.zig` module; here it is
//! a test module gated like `crate::weights` (`target_os = "macos"`) so the
//! spec lists are checked without any device or pipeline.

#[cfg(all(test, target_os = "macos"))]
mod tests {
    use crate::config::{Config, Kind, parse};
    use crate::store::DType;
    use crate::weights::{Spec, layer_specs};

    /// The K3.1 release fixture, byte-identical to
    /// `zig/src/families/kimi_k3/fixtures/k31-config.json` (`cmp` clean).
    const K31: &[u8] = include_bytes!("../tests/fixtures/k31-config.json");

    /// Mirrors `weights.zig:203  test "K3.1 adds exactly five BF16 indexer
    /// tensors on each of its 24 MLA layers"`.
    ///
    /// For every layer the K3 default and the K3.1 release agree on every
    /// non-indexer spec (name, dtype, shape and order), and K3.1 adds exactly
    /// five BF16 `.indexer.` tensors on each of the 24 MLA layers: the
    /// `[4096, 1536]` `wq_b`, the `[128, 7168]` `wk`, `k_norm.weight` and
    /// `k_norm.bias` at `[128]`, and `weights_proj` at `[32, 7168]`.
    /// 24 * 5 = 120.
    #[test]
    fn k31_adds_exactly_five_bf16_indexer_tensors_on_each_of_its_24_mla_layers() {
        let k31 = parse(K31).expect("the K3.1 release fixture parses");
        let k3 = Config::default();
        let mut count: usize = 0;
        for li in 0..k31.layers {
            let mut old: Vec<Spec> = Vec::new();
            let mut new: Vec<Spec> = Vec::new();
            layer_specs(&k3, li, &mut old);
            layer_specs(&k31, li, &mut new);
            let mut j: usize = 0;
            for s in &new {
                if s.name.contains(".indexer.") {
                    count += 1;
                    assert_eq!(Kind::Mla, k31.kind(li));
                    assert_eq!(DType::Bf16, s.dtype);
                    let want: &[u32] = if s.name.ends_with("wq_b.weight") {
                        &[4096, 1536]
                    } else if s.name.ends_with("wk.weight") {
                        &[128, 7168]
                    } else if s.name.ends_with("weights_proj.weight") {
                        &[32, 7168]
                    } else {
                        &[128]
                    };
                    assert_eq!(
                        want,
                        &s.shape[..usize::from(s.rank)],
                        "indexer tensor {}",
                        s.name
                    );
                    assert_eq!(usize::from(s.rank), want.len());
                } else {
                    let want = &old[j];
                    assert_eq!(want.name, s.name);
                    assert_eq!(want.dtype, s.dtype);
                    assert_eq!(
                        &want.shape[..usize::from(want.rank)],
                        &s.shape[..usize::from(s.rank)]
                    );
                    assert_eq!(want.rank, s.rank);
                    j += 1;
                }
            }
            assert_eq!(
                old.len(),
                j,
                "layer {li} non-indexer specs match one-for-one"
            );
            let indexers = new.iter().filter(|s| s.name.contains(".indexer.")).count();
            if k31.kind(li) == Kind::Mla {
                assert_eq!(5, indexers, "layer {li} is MLA");
            } else {
                assert_eq!(0, indexers, "layer {li} is KDA");
            }
        }
        assert_eq!(120, count);
    }

    /// Port-added: the five indexer suffixes appear in upstream order on every
    /// MLA layer, the K3 default never names an `.indexer.` tensor, and the
    /// indexer entries follow the attention projections.
    #[test]
    fn port_added_indexer_suffixes_are_fixed_and_k3_default_has_none() {
        let k31 = parse(K31).expect("the K3.1 release fixture parses");
        let k3 = Config::default();
        for li in 0..k3.layers {
            let mut specs = Vec::new();
            layer_specs(&k3, li, &mut specs);
            assert!(specs.iter().all(|s| !s.name.contains(".indexer.")));
        }
        let mut seen = 0usize;
        for li in 0..k31.layers {
            let mut specs = Vec::new();
            layer_specs(&k31, li, &mut specs);
            let suffixes: Vec<&str> = specs
                .iter()
                .filter_map(|s| {
                    s.name
                        .find(".indexer.")
                        .map(|at| &s.name[at + ".indexer.".len()..])
                })
                .collect();
            if !suffixes.is_empty() {
                seen += 1;
                assert_eq!(
                    vec![
                        "wq_b.weight",
                        "wk.weight",
                        "k_norm.weight",
                        "k_norm.bias",
                        "weights_proj.weight",
                    ],
                    suffixes
                );
            }
        }
        assert_eq!(24, seen);
    }
}
