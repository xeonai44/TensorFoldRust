//! Immutable source identities and a runtime-overlay cache namespace
//! distinct from base projections.
//!
//! Port of `zig/src/core/runtime_lora_identity.zig` (89 lines).

use crate::runtime_lora_target::Storage;
use sha2::{Digest, Sha256};
use tensorfold_safetensors::DType;

/// Upstream: `runtime_lora_identity.zig:6  pub const BaseIdentity`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BaseIdentity {
    pub digest: [u8; 32],
}

impl BaseIdentity {
    /// Upstream: `runtime_lora_identity.zig:9  pub fn fromDigest`.
    pub fn from_digest(digest: [u8; 32]) -> BaseIdentity {
        BaseIdentity { digest }
    }
}

/// Upstream: `runtime_lora_identity.zig:14  pub const AdapterIdentity`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AdapterIdentity {
    pub digest: [u8; 32],
}

impl AdapterIdentity {
    /// The hash binds the adapter's config bytes and its safetensors image.
    ///
    /// Upstream: `runtime_lora_identity.zig:17  pub fn fromBytes`.
    pub fn from_bytes(config: &[u8], safetensors: &[u8]) -> AdapterIdentity {
        let mut h = Sha256::new();
        h.update(b"tensorfold.runtime_lora.adapter.v1\0");
        update_bytes(&mut h, config);
        update_bytes(&mut h, safetensors);
        AdapterIdentity {
            digest: finalize(h),
        }
    }
}

/// Upstream: `runtime_lora_identity.zig:26  pub const CacheKey`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CacheKey {
    pub base: BaseIdentity,
    pub adapter: AdapterIdentity,
    pub digest: [u8; 32],
}

/// Upstream: `runtime_lora_identity.zig:32  pub const cache_namespace`.
pub const CACHE_NAMESPACE: &str = "tensorfold.runtime_lora.overlay.v1\0";
/// Upstream: `runtime_lora_identity.zig:33  pub const base_projection_namespace`.
pub const BASE_PROJECTION_NAMESPACE: &str = "tensorfold.projection.base.v1\0";

/// Upstream: `runtime_lora_identity.zig:35  pub fn baseProjectionKey`.
pub fn base_projection_key(base: BaseIdentity) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(BASE_PROJECTION_NAMESPACE.as_bytes());
    h.update(base.digest);
    finalize(h)
}

/// Upstream: `runtime_lora_identity.zig:42  pub const KeyBuilder`.
pub struct KeyBuilder {
    hash: Sha256,
}

impl KeyBuilder {
    /// Upstream: `runtime_lora_identity.zig:45  pub fn init`.
    pub fn init(base: BaseIdentity, adapter: AdapterIdentity) -> KeyBuilder {
        let mut h = Sha256::new();
        h.update(CACHE_NAMESPACE.as_bytes());
        h.update(base.digest);
        h.update(adapter.digest);
        KeyBuilder { hash: h }
    }

    /// Upstream: `runtime_lora_identity.zig:53  pub fn add`.
    pub fn add(
        &mut self,
        module: &[u8],
        n: usize,
        k: usize,
        rank: usize,
        scale: f64,
        storage: Storage,
    ) {
        update_bytes(&mut self.hash, module);
        update_int(&mut self.hash, n as u64);
        update_int(&mut self.hash, k as u64);
        update_int(&mut self.hash, rank as u64);
        self.hash.update(scale.to_bits().to_le_bytes());
        match storage {
            Storage::Dense(dtype) => {
                self.hash.update([1u8]);
                update_int(&mut self.hash, u64::from(dtype_backing(dtype)));
            }
            Storage::Affine(q) => {
                self.hash.update([2u8]);
                update_int(&mut self.hash, u64::from(q.bits));
                update_int(&mut self.hash, q.group as u64);
            }
            Storage::Unsupported => self.hash.update([255u8]),
        }
    }

    /// Upstream: `runtime_lora_identity.zig:75  pub fn finish`.
    pub fn finish(self, base: BaseIdentity, adapter: AdapterIdentity) -> CacheKey {
        CacheKey {
            base,
            adapter,
            digest: finalize(self.hash),
        }
    }
}

/// The enum's backing integer (upstream `@backingInt(dtype)`): declaration
/// order is part of the cache identity.
fn dtype_backing(dtype: DType) -> u8 {
    match dtype {
        DType::Bool => 0,
        DType::U8 => 1,
        DType::I8 => 2,
        DType::U16 => 3,
        DType::I16 => 4,
        DType::F16 => 5,
        DType::BF16 => 6,
        DType::U32 => 7,
        DType::I32 => 8,
        DType::F32 => 9,
        DType::U64 => 10,
        DType::I64 => 11,
        DType::F64 => 12,
        DType::F8E4M3 => 13,
        DType::F8E5M2 => 14,
        DType::F8E8M0 => 15,
    }
}

fn finalize(h: Sha256) -> [u8; 32] {
    let digest = h.finalize();
    let mut out = [0u8; 32];
    out.copy_from_slice(&digest);
    out
}

fn update_int(h: &mut Sha256, value: u64) {
    h.update(value.to_le_bytes());
}

fn update_bytes(h: &mut Sha256, bytes: &[u8]) {
    update_int(h, bytes.len() as u64);
    h.update(bytes);
}
