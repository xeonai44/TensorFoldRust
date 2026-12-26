//! DSpine on the CUDA drafter: core/dspine.zig's admitted shape bound to the
//! target and to these kernels' limits.
//!
//! Port of `zig/src/families/qwen3_5/cuda_dspine_config.zig` (40 lines).

use serde_json::Value;
use tensorfold_core::dspine;
use tensorfold_core::environment_read;

use crate::cuda_draft_config::{Config, Error as DraftError, Kind};
use crate::cuda_sm110::Geometry;

/// The CUDA binding's refusals.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadDraftConfig,
    UnsupportedDraftConfig,
    DSpineWindowOutOfRange,
    InvalidEnvironment,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::BadDraftConfig => "BadDraftConfig",
            Error::UnsupportedDraftConfig => "UnsupportedDraftConfig",
            Error::DSpineWindowOutOfRange => "DSpineWindowOutOfRange",
            Error::InvalidEnvironment => "InvalidEnvironment",
        })
    }
}

impl std::error::Error for Error {}

impl From<dspine::Error> for Error {
    fn from(e: dspine::Error) -> Self {
        match e {
            dspine::Error::BadDraftConfig => Error::BadDraftConfig,
            dspine::Error::UnsupportedDraftConfig => Error::UnsupportedDraftConfig,
            dspine::Error::DSpineWindowOutOfRange => Error::DSpineWindowOutOfRange,
        }
    }
}

impl From<DraftError> for Error {
    fn from(e: DraftError) -> Self {
        match e {
            DraftError::BadDraftConfig => Error::BadDraftConfig,
            _ => Error::UnsupportedDraftConfig,
        }
    }
}

/// `root`: a DSpine config.json (core.dspine.declared): its CUDA config over
/// `target`, at TF_DSPINE_WINDOW.
///
/// Upstream: `cuda_dspine_config.zig:18  pub fn parse`.
///
/// # Errors
/// The DSpine contract's, the environment's, or the target's refusal.
pub fn parse(root: &Value, target: &Geometry) -> Result<Config, Error> {
    let window = environment_read::read::<usize>("TF_DSPINE_WINDOW", 0)
        .map_err(|_| Error::InvalidEnvironment)?;
    parse_window(root, target, window)
}

/// Parse with TF_DSPINE_WINDOW's text `raw`: unset or blank keeps the
/// checkpoint's sliding_window.
///
/// Upstream: `cuda_dspine_config.zig:23  pub fn parseRaw`.
///
/// # Errors
/// The environment's parse refusal, or [`parse_window`]'s.
pub fn parse_raw(root: &Value, target: &Geometry, raw: Option<&str>) -> Result<Config, Error> {
    let window = environment_read::value::<usize>("TF_DSPINE_WINDOW", raw, 0)
        .map_err(|_| Error::InvalidEnvironment)?;
    parse_window(root, target, window)
}

/// Parse with a served `window` in place of the checkpoint's sliding_window
/// (0 keeps it, core.dspine.narrowed).
///
/// Upstream: `cuda_dspine_config.zig:28  pub fn parseWindow`.
///
/// # Errors
/// [`Error::DSpineWindowOutOfRange`] or the target's refusal.
pub fn parse_window(root: &Value, target: &Geometry, window: usize) -> Result<Config, Error> {
    let own = dspine::parse(root)?;
    let s = dspine::narrowed(own, window).map_err(|e| {
        if !cfg!(test) {
            eprintln!(
                "TF_DSPINE_WINDOW={window}: expected {} to {}, the block up to the checkpoint's sliding_window",
                own.block, own.window
            );
        }
        Error::from(e)
    })?;
    if s.head_dim != 128 || s.layers > 8 || s.code > 4096 || s.rank > 1024 {
        return Err(Error::UnsupportedDraftConfig);
    }
    if s.hidden != target.hidden
        || s.vocab != target.vocab
        || s.target_layers != target.layers
        || s.hidden % 256 != 0
    {
        return Err(Error::UnsupportedDraftConfig);
    }
    for tap in s.tap_ids() {
        if *tap as usize >= target.layers {
            return Err(Error::BadDraftConfig);
        }
    }
    Ok(Config {
        hidden: s.hidden,
        intermediate: s.intermediate,
        layers: s.layers,
        vocab: s.vocab,
        heads: s.heads,
        kv_heads: s.kv_heads,
        head_dim: s.head_dim,
        block: s.block,
        mask: s.mask,
        window: s.window,
        group: 16,
        rank: s.rank,
        topk: s.topk,
        eps: s.eps,
        theta: s.theta as f32,
        taps: s.taps,
        n_taps: s.n_taps,
        kind: Kind::Dspine,
        code: s.code,
        bridge_eps: s.bridge_eps,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cuda_sm110::{Arith, Kinds, Rope, Widths};

    // tencent/Qwen3.8-27B-DSpine-b16's config.json (rev ea909c0f5f) without
    // its training-only keys.
    const FIXTURE: &str = concat!(
        r#"{"architectures":["DFlashDraftModel"],"attention_bias":false,"attention_dropout":0.0,"block_size":16,"#,
        r#""code_bridge_second_pass":{"first_exact":4,"head_topk":16,"mode":"serial_table"},"dflash_config":{"#,
        r#""draft_block_causal":true,"mask_token_id":248070,"selected_prefix_code_bridge":{"code_size":1024,"eps":1e-06,"#,
        r#""kappa":10.0,"rank":512},"selected_prefix_decode_mode":"serial","selected_prefix_feature_layers":[1,2,3,4,5],"#,
        r#""selected_prefix_feature_write_mode":"independent","selected_prefix_feature_writes":true,"#,
        r#""selected_prefix_last_write_refine":{"head_topk":16,"kind":"exact_sender","version":1,"weight":1.0},"#,
        r#""selected_prefix_terminal":false,"target_layer_ids":[1,16,31,46,61]},"dtype":"bfloat16","head_dim":128,"#,
        r#""hidden_act":"silu","hidden_size":5120,"intermediate_size":17408,"is_causal":true,"layer_types":["#,
        r#""sliding_attention","sliding_attention","sliding_attention","sliding_attention","sliding_attention"],"#,
        r#""model_type":"qwen3","num_attention_heads":32,"num_hidden_layers":5,"num_key_value_heads":8,"#,
        r#""num_target_layers":64,"rms_norm_eps":1e-06,"rope_parameters":{"rope_theta":10000000,"rope_type":"default"},"#,
        r#""rope_scaling":null,"sliding_window":8192,"tie_word_embeddings":false,"use_sliding_window":true,"#,
        r#""vocab_size":248320}"#
    );

    fn target() -> Geometry {
        Geometry {
            hidden: 5120,
            intermediate: 17408,
            layers: 64,
            vocab: 248320,
            k_heads: 16,
            v_heads: 48,
            q_heads: 24,
            kv_heads: 4,
            eps: 1e-6,
            tied: false,
            context: 262144,
            rope_plain: true,
            rope: Rope::Plain,
            linear: [false; 128],
            arith: Arith::Qwen,
            bits: Widths::default(),
            kinds: Kinds::default(),
            ..Geometry::default()
        }
    }

    /// Mirrors `cuda_dspine_config_test.zig:40  test "DSpine CUDA config: Tencent's 27B drafter is the bridge kind with its taps, 8,192 window and 33 chunks"`.
    #[test]
    fn tencent_27b_drafter_is_the_bridge_kind_with_its_taps_8192_window_and_33_chunks() {
        let c = Config::parse(FIXTURE.as_bytes(), &target()).expect("config");
        assert_eq!(Kind::Dspine, c.kind);
        assert_eq!(&[1, 16, 31, 46, 61], &c.taps[..c.n_taps]);
        assert_eq!(1024, c.code);
        assert_eq!(512, c.rank);
        assert_eq!(16, c.topk);
        assert_eq!(16, c.block);
        assert_eq!(8192, c.window);
        assert_eq!(33, c.chunks());
        assert_eq!(1e-6, c.bridge_eps);
    }

    /// Mirrors `cuda_dspine_config_test.zig:56  test "DSpine CUDA config: a target of another width or depth refuses it before any weights load"`.
    #[test]
    fn a_target_of_another_width_or_depth_refuses_it_before_any_weights_load() {
        let mut g = target();
        g.layers = 32;
        assert_eq!(
            Err(DraftError::UnsupportedDraftConfig),
            Config::parse(FIXTURE.as_bytes(), &g).map(|_| ())
        );
    }

    /// Mirrors `cuda_dspine_config_test.zig:62  test "DSpine CUDA config: a served window narrows the checkpoint's 8,192 rows, and one outside a block..its own is refused"`.
    #[test]
    fn a_served_window_narrows_the_checkpoints_8192_rows_and_one_outside_is_refused() {
        let doc: Value = serde_json::from_str(FIXTURE).expect("json");
        let own = parse_window(&doc, &target(), 0).expect("own");
        assert_eq!(8192, own.window);
        let narrow = parse_window(&doc, &target(), 4096).expect("narrow");
        assert_eq!(4096, narrow.window);
        assert_eq!(4096 + 16, narrow.ring_rows());
        assert_eq!(17, narrow.chunks());
        assert_eq!(16, parse_window(&doc, &target(), 16).expect("16").window);
        assert_eq!(
            Err(Error::DSpineWindowOutOfRange),
            parse_window(&doc, &target(), 15).map(|_| ())
        );
        assert_eq!(
            Err(Error::DSpineWindowOutOfRange),
            parse_window(&doc, &target(), 8193).map(|_| ())
        );
    }

    /// Mirrors `cuda_dspine_config_test.zig:78  test "DSpine CUDA config: TF_DSPINE_WINDOW is read, unset or blank keeps the checkpoint's, a wider one is refused"`.
    #[test]
    fn tf_dspine_window_is_read_unset_or_blank_keeps_the_checkpoints_and_a_wider_one_is_refused() {
        let doc: Value = serde_json::from_str(FIXTURE).expect("json");
        assert_eq!(4096, parse_raw(&doc, &target(), Some("4096")).expect("4096").window);
        assert_eq!(16, parse_raw(&doc, &target(), Some("16")).expect("16").window);
        assert_eq!(8192, parse_raw(&doc, &target(), None).expect("none").window);
        assert_eq!(8192, parse_raw(&doc, &target(), Some(" ")).expect("blank").window);
        assert_eq!(
            Err(Error::InvalidEnvironment),
            parse_raw(&doc, &target(), Some("15")).map(|_| ())
        );
        assert_eq!(
            Err(Error::InvalidEnvironment),
            parse_raw(&doc, &target(), Some("8193")).map(|_| ())
        );
        let own_2048 = FIXTURE.replace("\"sliding_window\":8192", "\"sliding_window\":2048");
        assert_ne!(own_2048, FIXTURE);
        let narrow: Value = serde_json::from_str(&own_2048).expect("json");
        assert_eq!(2048, parse_raw(&narrow, &target(), None).expect("none").window);
        assert_eq!(
            Err(Error::DSpineWindowOutOfRange),
            parse_raw(&narrow, &target(), Some("4096")).map(|_| ())
        );
    }
}
