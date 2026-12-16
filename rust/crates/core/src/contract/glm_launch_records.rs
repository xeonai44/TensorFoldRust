//! GLM-5.3-Flash's served Metal launches (tests/contract/metal_glm_launch.zig) at the threads forward.zig launches.
//!
//! Port of `zig/src/core/contract/glm_launch_records.zig` (47 lines).

use crate::contract::limits::MetalLaunch;

pub const RECORDS: &[MetalLaunch] = &[
    MetalLaunch {
        name: "glm launch select glm_select_mark",
        threads: 256,
        tg_memory: 8240,
        m1: 832,
        m2: 832,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "glm launch select glm_select_merge",
        threads: 512,
        tg_memory: 26768,
        m1: 1024,
        m2: 1024,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "glm launch kda glm_kda_window",
        threads: 1024,
        tg_memory: 14464,
        reserved: 1024,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "glm launch kda glm_kda_window_tp",
        threads: 1024,
        tg_memory: 14464,
        reserved: 1024,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "glm launch kda glm_kda_parts",
        threads: 512,
        tg_memory: 9312,
        reserved: 512,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "glm launch kda glm_kda_norm",
        threads: 256,
        tg_memory: 0,
        m1: 1024,
        m2: 1024,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "glm launch attn glm_latent_scores_rows",
        threads: 32,
        tg_memory: 0,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "glm launch attn glm_latent_values_rows",
        threads: 32,
        tg_memory: 0,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "glm launch softmax glm_softmax_rows",
        threads: 512,
        tg_memory: 256,
        m1: 1024,
        m2: 1024,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "glm launch hc tf_hc_expand_mix",
        threads: 256,
        tg_memory: 800,
        m1: 1024,
        m2: 1024,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "glm launch hc tf_hc_first_mix",
        threads: 256,
        tg_memory: 800,
        m1: 1024,
        m2: 1024,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "glm launch hc tf_hc_expand_mix_parts",
        threads: 256,
        tg_memory: 160,
        m1: 928,
        m2: 928,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "glm launch hc tf_hc_first_mix_parts",
        threads: 256,
        tg_memory: 160,
        m1: 928,
        m2: 928,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "glm launch hc tf_hc_expand_inplace",
        threads: 1024,
        tg_memory: 0,
        m1: 1024,
        m2: 1024,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "glm launch hc tf_hc_expand_mix_moe",
        threads: 256,
        tg_memory: 800,
        m1: 832,
        m2: 832,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "glm launch hc tf_hc_expand_mix_parts_moe",
        threads: 256,
        tg_memory: 160,
        m1: 1024,
        m2: 1024,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "glm launch hc tf_hc_split",
        threads: 1024,
        tg_memory: 128,
        m1: 1024,
        m2: 1024,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "glm launch experts two glm_moe_gateup_0",
        threads: 128,
        tg_memory: 0,
        m1: 704,
        m2: 704,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "glm launch experts two glm_moe_down_0",
        threads: 32,
        tg_memory: 0,
        m1: 896,
        m2: 896,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "glm launch experts four glm_moe_gateup_0",
        threads: 512,
        tg_memory: 0,
        m1: 704,
        m2: 704,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "glm launch experts four glm_moe_down_0",
        threads: 512,
        tg_memory: 0,
        m1: 832,
        m2: 832,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "glm launch experts pick glm_moe_gateup_0",
        threads: 32,
        tg_memory: 0,
        m1: 704,
        m2: 704,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "glm launch experts pick glm_moe_down_0",
        threads: 32,
        tg_memory: 0,
        m1: 896,
        m2: 896,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "glm launch route router glm_route_logits_one",
        threads: 256,
        tg_memory: 128,
        m1: 1024,
        m2: 1024,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "glm launch route igate glm_route_logits_one",
        threads: 256,
        tg_memory: 128,
        m1: 1024,
        m2: 1024,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "glm launch picks glm tf_route_select",
        threads: 512,
        tg_memory: 5312,
        m1: 896,
        m2: 896,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "glm launch picks step5 tf_route_select",
        threads: 512,
        tg_memory: 6336,
        m1: 832,
        m2: 832,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "glm launch mla norms glm_mla_norms",
        threads: 384,
        tg_memory: 144,
        m1: 928,
        m2: 928,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "glm launch prompt experts glm_gather_glu_32",
        threads: 128,
        tg_memory: 9728,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "glm launch prompt experts glm_gather_glu_64",
        threads: 128,
        tg_memory: 9728,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "glm launch prompt experts glm_gather_scatter_32",
        threads: 128,
        tg_memory: 9728,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "glm launch prompt experts glm_gather_scatter_64",
        threads: 128,
        tg_memory: 9728,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "glm launch prompt dense glm_mm_grouped",
        threads: 128,
        tg_memory: 9728,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "glm launch index glm_index_scores_nax",
        threads: 256,
        tg_memory: 18432,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
];

#[test]
fn the_glm_launches_fit_every_apple_family() {
    use crate::contract::registry;
    assert_eq!(registry::check_metal(RECORDS, true), 0);
}
