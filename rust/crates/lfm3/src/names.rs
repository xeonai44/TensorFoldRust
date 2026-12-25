//! LFM3 text decoder tensor names: the two namespaces and every module's path, without
//! the safetensors parser.
//!
//! Port of `zig/src/families/lfm3/names.zig` (78 lines).

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Namespace {
    Bare,
    Wrapped,
}

impl Namespace {
    #[must_use]
    pub fn prefix(self) -> &'static str {
        match self {
            Namespace::Bare => "model.",
            Namespace::Wrapped => "language_model.model.",
        }
    }
}

/// One module of the text decoder; its path follows the namespace prefix (and
/// `layers.{i}.` inside a layer).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Module {
    EmbedTokens,
    EmbeddingNorm,
    OperatorNorm,
    FfnNorm,
    PostOperatorNorm,
    PostFfnNorm,
    W1,
    W3,
    W2,
    ConvIn,
    ConvOut,
    Conv,
    QProj,
    KProj,
    VProj,
    OProj,
    GateProj,
    QNorm,
    KNorm,
}

impl Module {
    /// The module path; an affine module's tensors add `.weight`, `.scales` and `.biases`.
    #[must_use]
    pub fn path(self) -> &'static str {
        match self {
            Module::EmbedTokens => "embed_tokens",
            Module::EmbeddingNorm => "embedding_norm.weight",
            Module::OperatorNorm => "operator_norm.weight",
            Module::FfnNorm => "ffn_norm.weight",
            Module::PostOperatorNorm => "post_operator_norm.weight",
            Module::PostFfnNorm => "post_ffn_norm.weight",
            Module::W1 => "feed_forward.w1",
            Module::W3 => "feed_forward.w3",
            Module::W2 => "feed_forward.w2",
            Module::ConvIn => "conv.in_proj",
            Module::ConvOut => "conv.out_proj",
            Module::Conv => "conv.conv.weight",
            Module::QProj => "self_attn.q_proj",
            Module::KProj => "self_attn.k_proj",
            Module::VProj => "self_attn.v_proj",
            Module::OProj => "self_attn.o_proj",
            Module::GateProj => "self_attn.gate_proj",
            Module::QNorm => "self_attn.q_norm.weight",
            Module::KNorm => "self_attn.k_norm.weight",
        }
    }
}

/// A module's full name: the namespace prefix, `layers.{layer}.` for a layer module,
/// then its path.
///
/// Upstream: `names.zig:53  pub fn moduleName`.
#[must_use]
pub fn module_name(namespace: Namespace, layer: Option<usize>, m: Module) -> String {
    match layer {
        Some(i) => format!("{}layers.{i}.{}", namespace.prefix(), m.path()),
        None => format!("{}{}", namespace.prefix(), m.path()),
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    MixedNamespaces,
    MissingTensor,
}

/// The namespace of a header from whether it holds the bare and the wrapped embedding.
/// Upstream: `names.zig:60  pub fn detect`.
pub fn detect(bare: bool, wrapped: bool) -> Result<Namespace, Error> {
    if bare && wrapped {
        return Err(Error::MixedNamespaces);
    }
    if !bare && !wrapped {
        return Err(Error::MissingTensor);
    }
    Ok(if bare {
        Namespace::Bare
    } else {
        Namespace::Wrapped
    })
}

/// The embedding's packed weight under `namespace`, the tensor `detect` looks for.
/// Upstream: `names.zig:67  pub fn embedName`.
#[must_use]
pub fn embed_name(namespace: Namespace) -> String {
    format!("{}.weight", module_name(namespace, None, Module::EmbedTokens))
}

pub const ALL_MODULES: [Module; 19] = [
    Module::EmbedTokens,
    Module::EmbeddingNorm,
    Module::OperatorNorm,
    Module::FfnNorm,
    Module::PostOperatorNorm,
    Module::PostFfnNorm,
    Module::W1,
    Module::W3,
    Module::W2,
    Module::ConvIn,
    Module::ConvOut,
    Module::Conv,
    Module::QProj,
    Module::KProj,
    Module::VProj,
    Module::OProj,
    Module::GateProj,
    Module::QNorm,
    Module::KNorm,
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_follow_each_namespace_and_detection_refuses_mixed_or_missing() {
        assert_eq!(
            module_name(Namespace::Bare, None, Module::EmbedTokens),
            "model.embed_tokens"
        );
        assert_eq!(
            module_name(Namespace::Wrapped, Some(2), Module::QProj),
            "language_model.model.layers.2.self_attn.q_proj"
        );
        assert_eq!(
            embed_name(Namespace::Wrapped),
            "language_model.model.embed_tokens.weight"
        );
        assert_eq!(detect(true, false), Ok(Namespace::Bare));
        assert_eq!(detect(false, true), Ok(Namespace::Wrapped));
        assert_eq!(detect(true, true), Err(Error::MixedNamespaces));
        assert_eq!(detect(false, false), Err(Error::MissingTensor));
    }
}
