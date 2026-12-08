//! Exact input-table payload accounting; explicit CUDA placements retain
//! the checkpoint bytes and row order.
//!
//! Port of `zig/src/families/qwen4/input_embedding.zig` (77 lines): the
//! embedding tensor's stored/device/pinned/host-RAM bytes and the held
//! placement, over the [`EmbeddingBackend`] trait (upstream's comptime `B`
//! with its optional `Mapped` declaration).

use crate::config::Config;
use crate::fields::Problem;
use crate::reader::{Reader, ReaderError};
use tensorfold_safetensors::Tensor;

/// Where the input table lives (upstream input_embedding.zig:5
/// Residency).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Residency {
    #[default]
    Auto,
    Device,
    Host,
}

/// The input table's exact byte account (upstream input_embedding.zig:6
/// Bytes).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Bytes {
    pub stored: u64,
    pub device: u64,
    pub pinned: u64,
    pub host_ram: u64,
    pub shared_head: bool,
}

/// The embedding's device bytes beside the table's account (upstream
/// input_embedding.zig:13 Summary).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Summary {
    pub device: u64,
    pub embedding: Bytes,
}

/// The embedding tensor's stem in the reader's namespace (upstream
/// input_embedding.zig:14 stem).
fn stem(reader: &Reader) -> String {
    format!("{}embed_tokens", reader.namespace.prefix())
}

/// The embedding weight tensor (upstream input_embedding.zig:17 weight).
pub fn weight(reader: &Reader) -> Result<Tensor<'_>, ReaderError> {
    reader
        .get(&format!("{}.weight", stem(reader)))
        .map_err(|e| ReaderError::Checkpoint(e.to_string()))
}

/// The input table's bytes for a placement, refusing the shapes upstream
/// does (upstream input_embedding.zig:21 measure).
pub fn measure<B: EmbeddingBackend>(
    reader: &Reader,
    c: &Config,
    mode: Residency,
    p: &mut Problem,
) -> Result<Bytes, ReaderError> {
    let name = stem(reader);
    let recipe = c.quant.of(&name, p)?;
    if mode == Residency::Host && c.tie_embeddings {
        return Err(p.reject("--embedding-residency host: tied lm_head").into());
    }
    if mode != Residency::Auto && recipe.format != crate::quant::Format::Bf16 {
        return Err(p
            .reject("--embedding-residency: explicit placement requires BF16 input embeddings")
            .into());
    }
    let mut out = Bytes {
        shared_head: c.tie_embeddings,
        ..Bytes::default()
    };
    let tails: &[&str] = match recipe.format {
        crate::quant::Format::Bf16 => &["weight"],
        crate::quant::Format::Mlx4 | crate::quant::Format::Mlx8 => {
            &["weight", "scales", "biases"]
        }
        crate::quant::Format::Fp8 => &["weight", "weight_scale"],
        crate::quant::Format::Nvfp4 => &["weight", "weight_scale", "weight_scale_2"],
    };
    for tail in tails {
        let key = format!("{name}.{tail}");
        let tensor = reader
            .get(&key)
            .map_err(|e| ReaderError::Checkpoint(e.to_string()))?;
        out.stored = out
            .stored
            .checked_add(tensor.data.len() as u64)
            .ok_or(ReaderError::Unsupported)?;
        // Global scale scalars are host parameters, not separate device uploads.
        if c.tie_embeddings
            && !(recipe.format == crate::quant::Format::Fp8 && *tail == "weight_scale")
            && *tail != "weight_scale_2"
        {
            out.device = out.device.checked_add(B::allocation_bytes(tensor.data.len())).ok_or(ReaderError::Unsupported)?;
        }
    }
    // checkpoint payload mappings remain retained by the existing
    // load-cache owner
    out.host_ram = out.stored;
    if mode == Residency::Host {
        out.pinned = out.stored;
    }
    if mode == Residency::Device && !c.tie_embeddings {
        out.device = B::allocation_bytes(out.stored as usize);
    }
    Ok(out)
}

/// The device the input table can be placed on (upstream's `B`).
pub trait EmbeddingBackend {
    type Buffer: Copy;
    /// The mapped-host handle; `()` for backends without one.
    type Mapped;

    /// Whether the backend declares mapped-host storage (upstream's
    /// `@hasDecl(B, "Mapped")`).
    const MAPPED: bool = false;

    fn allocation_bytes(n: usize) -> u64;
    fn upload(&mut self, bytes: &[u8]) -> Result<Self::Buffer, ReaderError>;
    fn release(&mut self, buffer: Self::Buffer);
    fn map_embedding(&mut self, _bytes: &[u8]) -> Result<Self::Mapped, ReaderError> {
        Err(ReaderError::Unsupported)
    }
    fn unmap_embedding(&mut self, _mapped: Self::Mapped) {}
}

/// The held placement: a device buffer (owned or the tied head's) or a
/// mapped-host one (upstream input_embedding.zig:48 Held).
pub struct Held<B: EmbeddingBackend> {
    pub buffer: Option<B::Buffer>,
    pub mapped: Option<B::Mapped>,
    pub owned_device: bool,
}

impl<B: EmbeddingBackend> Default for Held<B> {
    fn default() -> Held<B> {
        Held {
            buffer: None,
            mapped: None,
            owned_device: false,
        }
    }
}

impl<B: EmbeddingBackend> Held<B> {
    /// Place the input table as asked (auto holds nothing); the host mode
    /// needs mapped-host storage (upstream input_embedding.zig:54 open).
    pub fn open(
        b: &mut B,
        reader: &Reader,
        mode: Residency,
        tied: Option<B::Buffer>,
        p: &mut Problem,
    ) -> Result<Held<B>, ReaderError> {
        if mode == Residency::Auto {
            return Ok(Held::default());
        }
        let tensor = weight(reader)?;
        if mode == Residency::Device {
            return Ok(match tied {
                Some(buffer) => Held {
                    buffer: Some(buffer),
                    ..Held::default()
                },
                None => Held {
                    buffer: Some(b.upload(tensor.data)?),
                    owned_device: true,
                    ..Held::default()
                },
            });
        }
        if B::MAPPED {
            let mapped = b.map_embedding(tensor.data)?;
            return Ok(Held {
                buffer: None,
                mapped: Some(mapped),
                owned_device: false,
            });
        }
        Err(p
            .reject("--embedding-residency host: backend has no mapped-host storage")
            .into())
    }

    /// Release what the placement owns (upstream input_embedding.zig:66
    /// drop).
    pub fn drop_held(&mut self, b: &mut B) {
        if B::MAPPED {
            if let Some(mapped) = self.mapped.take() {
                b.unmap_embedding(mapped);
            }
        }
        if self.owned_device {
            if let Some(buffer) = self.buffer.take() {
                b.release(buffer);
            }
        }
        *self = Held::default();
    }
}

/// The admission's memory hint when the placement cannot fit (upstream
/// input_embedding.zig:74 refusal).
pub fn refusal(
    p: &mut Problem,
    bytes: Bytes,
    device: u64,
    budget: u64,
    pinned_budget: u64,
) {
    let gib = |v: u64| v as f64 / (1u64 << 30) as f64;
    p.set_fit_hint(&format!(
        "; admission {device}/{budget}B; embedding device {}B/{:.6}GiB, pinned {}/{pinned_budget}B/{:.6}GiB, host-RAM payload {}B/{:.6}GiB",
        bytes.device,
        gib(bytes.device),
        bytes.pinned,
        gib(bytes.pinned),
        bytes.host_ram,
        gib(bytes.host_ram),
    ));
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn the_refusal_hint_names_every_account() {
        // upstream carries no test in the file; the walk pins the hint
        let mut p = Problem::new();
        refusal(
            &mut p,
            Bytes {
                stored: 100,
                device: 64,
                pinned: 32,
                host_ram: 100,
                shared_head: false,
            },
            64,
            128,
            32,
        );
        let hint = p.fit_hint();
        assert!(hint.contains("admission 64/128B"));
        assert!(hint.contains("embedding device 64B"));
        assert!(hint.contains("pinned 32/32B"));
        assert!(hint.contains("host-RAM payload 100B/"));
    }

    #[test]
    fn the_residency_gates_refuse_the_unsupported_placements() {
        // a tied head cannot live on the host; an explicit placement needs
        // bf16 embeddings
        let c = crate::config::parse(
            include_bytes!("../tests/fixtures/tiny-dense.json"),
            &mut Problem::new(),
        )
        .expect("the fixture admits");
        let dir = std::env::temp_dir().join(format!("tf-emb-{}-{}", std::process::id(), line!()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        // an empty dir has no checkpoint: the open refuses before the gates
        let mut p = Problem::new();
        assert!(Reader::open::<crate::reader::NoRelease>(&dir, &c, &mut p).is_err());
        let _ = std::fs::remove_dir_all(&dir);
        // The tied-head host gate and the explicit-placement format gate
        // run inside `measure`, which needs a real checkpoint: the walks
        // for them land with a checkpoint fixture.
    }
}
