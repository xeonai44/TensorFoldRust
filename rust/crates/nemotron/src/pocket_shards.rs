//! The pocket in Nemotron's shards: `living/shards.zig` over its family and
//! config (up_proj rows, down_proj columns).
//!
//! Port of `zig/src/families/nemotron/pocket_shards.zig` (24 lines) and its
//! `pocket_shards_test.zig` (5 walks).

use std::marker::PhantomData;
use std::path::Path;

use tensorfold_living::shards::{self, ShardCore, WriteError};

use crate::config::Config;
use crate::pocket_layout;

/// The writer over `C`, the backend's own (`shard_edit` and `safetensors`).
///
/// Upstream: `pocket_shards.zig:8  pub fn Io(comptime core: type) type`.
pub struct Io<C: ShardCore> {
    _core: PhantomData<C>,
}

impl<C: ShardCore> Io<C> {
    /// The learned neurons of MoE layers `layers` into `dir`'s shards
    /// (widened first if new), as 4-bit; the bytes written. `up` and `down`
    /// are rounded in place.
    ///
    /// Upstream: `pocket_shards.zig:11  pub fn write`.
    ///
    /// # Errors
    /// A malformed pocket, a pocket of another size, a missing or unexpected
    /// tensor, or the core's write refusal.
    pub fn write(
        dir: &Path,
        c: &Config,
        layers: &[usize],
        neurons: usize,
        up: &mut [f32],
        down: &mut [f32],
    ) -> Result<usize, WriteError> {
        shards::Io::<C>::write(
            dir,
            &pocket_layout::FAMILY,
            pocket_layout::layout(c),
            layers,
            neurons,
            &mut [up],
            down,
        )
    }

    /// As [`Io::write`] without finishing the save guard.
    ///
    /// Upstream: `pocket_shards.zig:15  pub fn writePending`.
    ///
    /// # Errors
    /// As [`Io::write`].
    pub fn write_pending(
        dir: &Path,
        c: &Config,
        layers: &[usize],
        neurons: usize,
        up: &mut [f32],
        down: &mut [f32],
    ) -> Result<usize, WriteError> {
        shards::Io::<C>::write_pending(
            dir,
            &pocket_layout::FAMILY,
            pocket_layout::layout(c),
            layers,
            neurons,
            &mut [up],
            down,
        )
    }

    /// One layer's pocket, `up` and `down` [neurons, D], rounded in place to
    /// the 4-bit values `write` hands back.
    ///
    /// Upstream: `pocket_shards.zig:19  pub fn round`.
    ///
    /// # Errors
    /// Rows that do not match the family's inputs, groups or width.
    pub fn round(
        d: usize,
        up: &mut [f32],
        down: &mut [f32],
    ) -> Result<(), shards::PocketError> {
        shards::round(&pocket_layout::FAMILY, d, &mut [up], down)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{Config, Kind};
    use std::fs;
    use std::path::PathBuf;
    use tensorfold_core::safetensors::{DType, SafeTensors};
    use tensorfold_core::shard_edit::{self, New};
    use tensorfold_living::affine;
    use tensorfold_living::shards::HostCore;

    const D: usize = 64;
    const OWN: usize = 64;
    const LEARNED: usize = 64;

    fn temp_dir() -> PathBuf {
        let base = std::env::temp_dir();
        let unique = format!(
            "tf-nemotron-pocket-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        );
        let dir = base.join(unique);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn config(shared_width: usize, layers: usize) -> Config {
        let mut c = Config::new_for_tests();
        c.hidden = D;
        c.vocab = 16;
        c.layers = layers;
        c.mamba_heads = 1;
        c.mamba_head_dim = 1;
        c.groups = 1;
        c.state = 1;
        c.conv_kernel = 4;
        c.heads = 1;
        c.kv_heads = 1;
        c.head_dim = 1;
        c.experts = 1;
        c.top_k = 1;
        c.expert_width = 64;
        c.shared_width = shared_width;
        c.routed_scaling = 1.0;
        c.eps = 1e-5;
        c.kinds = vec![Kind::Mamba; layers];
        c
    }

    /// A deterministic stand-in for Zig's seeded PRNG: uniform, bits and a
    /// Box-Muller normal (the walks use it only for weights and spread).
    struct Rng(u64);

    impl Rng {
        fn next_u64(&mut self) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            self.0
        }
        fn int(&mut self) -> u32 {
            (self.next_u64() >> 32) as u32
        }
        fn float(&mut self) -> f32 {
            ((self.next_u64() >> 40) as f32) / (1u64 << 24) as f32
        }
        fn boolean(&mut self) -> bool {
            self.float() < 0.5
        }
        fn normal(&mut self) -> f32 {
            let u1 = self.float().max(f32::MIN_POSITIVE);
            let u2 = self.float();
            (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
        }
    }


    fn u32_bytes(xs: &[u32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(xs.len() * 4);
        for x in xs {
            out.extend_from_slice(&x.to_le_bytes());
        }
        out
    }

    fn u16_bytes(xs: &[u16]) -> Vec<u8> {
        let mut out = Vec::with_capacity(xs.len() * 2);
        for x in xs {
            out.extend_from_slice(&x.to_le_bytes());
        }
        out
    }

    fn read_wsb(file: &SafeTensors<'_>, name: &str, out: &mut [f32]) {
        let w = file.get(&format!("{name}.weight")).unwrap();
        let s = file.get(&format!("{name}.scales")).unwrap();
        let b = file.get(&format!("{name}.biases")).unwrap();
        let nw = out.len() * 4 / 32;
        let ng = out.len() / 64;
        let wa: Vec<u32> = w.data[..nw * 4]
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let sa: Vec<u16> = s.data[..ng * 2]
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect();
        let ba: Vec<u16> = b.data[..ng * 2]
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect();
        affine::dequantize(
            tensorfold_living::family::Quant { bits: 4, group: 64 },
            &wa,
            &sa,
            &ba,
            out,
        );
    }

    /// Upstream: `pocket_shards_test.zig:17  test "the first write widens the
    /// shared expert and tells config.json; a later one lands in place; own
    /// neurons keep every byte"`.
    #[test]
    fn the_first_write_widens_the_shared_expert_and_tells_config_json() {
        let dir = temp_dir();
        let mut prng = Rng(7);
        let r = &mut prng;
        let mut up_w = vec![0u32; OWN * D / 8];
        let mut down_w = vec![0u32; D * OWN / 8];
        for x in &mut up_w {
            *x = r.int();
        }
        for x in &mut down_w {
            *x = r.int();
        }
        let mut up_s = vec![0u16; OWN * D / 64];
        let mut up_b = vec![0u16; OWN * D / 64];
        let mut down_s = vec![0u16; D * OWN / 64];
        let mut down_b = vec![0u16; D * OWN / 64];
        for i in 0..up_s.len() {
            up_s[i] = affine::bf16of(0.01 + r.float() * 0.01);
            up_b[i] = affine::bf16of(-0.05);
            down_s[i] = affine::bf16of(0.02);
            down_b[i] = affine::bf16of(-0.1);
        }
        let base = "backbone.layers.0.mixer.shared_experts.";
        let shard = dir.join("model-00001-of-00001.safetensors");
        let up_w_bytes = u32_bytes(&up_w);
        let up_s_bytes = u16_bytes(&up_s);
        let up_b_bytes = u16_bytes(&up_b);
        let down_w_bytes = u32_bytes(&down_w);
        let down_s_bytes = u16_bytes(&down_s);
        let down_b_bytes = u16_bytes(&down_b);
        let parts = [
            New {
                name: &format!("{base}up_proj.weight"),
                dtype: DType::U32,
                shape: &[OWN, D / 8],
                bytes: &up_w_bytes,
            },
            New {
                name: &format!("{base}up_proj.scales"),
                dtype: DType::BF16,
                shape: &[OWN, D / 64],
                bytes: &up_s_bytes,
            },
            New {
                name: &format!("{base}up_proj.biases"),
                dtype: DType::BF16,
                shape: &[OWN, D / 64],
                bytes: &up_b_bytes,
            },
            New {
                name: &format!("{base}down_proj.weight"),
                dtype: DType::U32,
                shape: &[D, OWN / 8],
                bytes: &down_w_bytes,
            },
            New {
                name: &format!("{base}down_proj.scales"),
                dtype: DType::BF16,
                shape: &[D, OWN / 64],
                bytes: &down_s_bytes,
            },
            New {
                name: &format!("{base}down_proj.biases"),
                dtype: DType::BF16,
                shape: &[D, OWN / 64],
                bytes: &down_b_bytes,
            },
        ];
        shard_edit::create(&shard, &[("format", "mlx")], &parts).unwrap();
        fs::write(
            dir.join("model.safetensors.index.json"),
            concat!(
                r#"{"metadata":{"total_size":1},"weight_map":{"#,
                r#""backbone.layers.0.mixer.shared_experts.up_proj.weight":"model-00001-of-00001.safetensors","#,
                r#""backbone.layers.0.mixer.shared_experts.up_proj.scales":"model-00001-of-00001.safetensors","#,
                r#""backbone.layers.0.mixer.shared_experts.up_proj.biases":"model-00001-of-00001.safetensors","#,
                r#""backbone.layers.0.mixer.shared_experts.down_proj.weight":"model-00001-of-00001.safetensors","#,
                r#""backbone.layers.0.mixer.shared_experts.down_proj.scales":"model-00001-of-00001.safetensors","#,
                r#""backbone.layers.0.mixer.shared_experts.down_proj.biases":"model-00001-of-00001.safetensors"}}"#,
            ),
        )
        .unwrap();
        fs::write(
            dir.join("config.json"),
            r#"{"model_type":"nemotron_h","moe_shared_expert_intermediate_size":64}"#,
        )
        .unwrap();
        let mut c = config(OWN, 1);
        c.kinds[0] = Kind::Moe;
        let mut up = vec![0f32; LEARNED * D];
        let mut down = vec![0f32; LEARNED * D];
        for i in 0..D {
            up[i] = r.normal() * 0.05;
            down[i] = r.normal() * 0.2;
        }
        let asked_up = up.clone();
        let mut rounded_up = up.clone();
        let mut rounded_down = down.clone();
        let _ = Io::<HostCore>::write(&dir, &c, &[0], LEARNED, &mut up, &mut down).unwrap();
        Io::<HostCore>::round(D, &mut rounded_up, &mut rounded_down).unwrap();
        assert_eq!(up, rounded_up);
        assert_eq!(down, rounded_down);
        Io::<HostCore>::round(D, &mut rounded_up, &mut rounded_down).unwrap();
        assert_eq!(down, rounded_down);
        assert_eq!(
            shard_edit::config_int(&dir, "tensorfold_learned_neurons").unwrap(),
            Some(LEARNED as i64)
        );
        assert_eq!(
            shard_edit::config_int(&dir, "moe_shared_expert_intermediate_size").unwrap(),
            Some((OWN + LEARNED) as i64)
        );
        for (got, want) in up[..D].iter().zip(asked_up[..D].iter()) {
            assert!((got - want).abs() <= 0.01);
        }
        let size_after_widen = fs::metadata(&shard).unwrap().len();
        {
            let bytes = fs::read(&shard).unwrap();
            let f = SafeTensors::parse(&bytes).unwrap();
            let uw = f.get(&format!("{base}up_proj.weight")).unwrap();
            assert!(uw.is(DType::U32, &[OWN + LEARNED, D / 8]));
            assert_eq!(&up_w_bytes[..OWN * D / 2], &uw.data[..OWN * D / 2]);
            let dw = f.get(&format!("{base}down_proj.weight")).unwrap();
            assert!(dw.is(DType::U32, &[D, (OWN + LEARNED) / 8]));
            let ds = f.get(&format!("{base}down_proj.scales")).unwrap();
            let db = f.get(&format!("{base}down_proj.biases")).unwrap();
            for o in 0..D {
                assert_eq!(
                    &down_w_bytes[o * OWN / 2..][..OWN / 2],
                    &dw.data[o * (OWN + LEARNED) / 2..][..OWN / 2]
                );
                let w8: Vec<u32> = dw.data[o * (OWN + LEARNED) / 2..][OWN / 2..][..LEARNED / 2]
                    .chunks_exact(4)
                    .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect();
                let s8: Vec<u16> =
                    ds.data[o * (OWN + LEARNED) / 64 * 2..][OWN / 64 * 2..][..LEARNED / 64 * 2]
                        .chunks_exact(2)
                        .map(|c| u16::from_le_bytes([c[0], c[1]]))
                        .collect();
                let b8: Vec<u16> =
                    db.data[o * (OWN + LEARNED) / 64 * 2..][OWN / 64 * 2..][..LEARNED / 64 * 2]
                        .chunks_exact(2)
                        .map(|c| u16::from_le_bytes([c[0], c[1]]))
                        .collect();
                let mut col = vec![0f32; LEARNED];
                affine::dequantize(
                    tensorfold_living::family::Quant { bits: 4, group: 64 },
                    &w8,
                    &s8,
                    &b8,
                    &mut col,
                );
                for (k, x) in col.iter().enumerate() {
                    assert_eq!(down[k * D + o], *x);
                }
            }
        }
        // a second neuron: written in place, nothing grows, the first stays
        for i in 0..D {
            up[D + i] = r.normal() * 0.05;
            down[D + i] = r.normal() * 0.2;
        }
        let first: [f32; D] = up[..D].try_into().unwrap();
        c.pocket = LEARNED;
        let _ = Io::<HostCore>::write(&dir, &c, &[0], LEARNED, &mut up, &mut down).unwrap();
        assert_eq!(size_after_widen, fs::metadata(&shard).unwrap().len());
        assert_eq!(first, up[..D]);
        {
            let bytes = fs::read(&shard).unwrap();
            let f = SafeTensors::parse(&bytes).unwrap();
            let uw = f.get(&format!("{base}up_proj.weight")).unwrap();
            assert_eq!(&up_w_bytes[..OWN * D / 2], &uw.data[..OWN * D / 2]);
            let mut back = vec![0f32; D];
            read_wsb(
                &f,
                &format!("{base}up_proj"),
                &mut back,
            );
            // read_wsb read row 0; read the learned row directly
            let us = f.get(&format!("{base}up_proj.scales")).unwrap();
            let ub = f.get(&format!("{base}up_proj.biases")).unwrap();
            let wa: Vec<u32> = uw.data[(OWN + 1) * D / 2..][..D / 2]
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            let s1: Vec<u16> = us.data[(OWN + 1) * 2..][..2]
                .chunks_exact(2)
                .map(|c| u16::from_le_bytes([c[0], c[1]]))
                .collect();
            let b1: Vec<u16> = ub.data[(OWN + 1) * 2..][..2]
                .chunks_exact(2)
                .map(|c| u16::from_le_bytes([c[0], c[1]]))
                .collect();
            affine::dequantize(
                tensorfold_living::family::Quant { bits: 4, group: 64 },
                &wa,
                &s1,
                &b1,
                &mut back,
            );
            assert_eq!(&up[D..2 * D], &back[..]);
        }
        let _ = fs::remove_dir_all(&dir);
    }

    /// Upstream: `pocket_shards_test.zig:134  test "a pocket rounded in place
    /// is what a write hands back, and writing it again changes no value"`.
    #[test]
    fn a_pocket_rounded_in_place_is_what_a_write_hands_back() {
        let dir = temp_dir();
        let mut prng = Rng(3);
        let r = &mut prng;
        let base = "backbone.layers.0.mixer.shared_experts.";
        let mut w = vec![0u32; OWN * D / 8];
        for x in &mut w {
            *x = r.int();
        }
        let mut sb = vec![0u16; OWN * D / 64];
        for x in &mut sb {
            *x = affine::bf16of(0.01);
        }
        let sw = u32_bytes(&w);
        let ss = u16_bytes(&sb);
        let shard = dir.join("model.safetensors");
        let names = [
            format!("{base}up_proj.weight"),
            format!("{base}up_proj.scales"),
            format!("{base}up_proj.biases"),
            format!("{base}down_proj.weight"),
            format!("{base}down_proj.scales"),
            format!("{base}down_proj.biases"),
        ];
        let parts = [
            New { name: &names[0], dtype: DType::U32, shape: &[OWN, D / 8], bytes: &sw },
            New { name: &names[1], dtype: DType::BF16, shape: &[OWN, D / 64], bytes: &ss },
            New { name: &names[2], dtype: DType::BF16, shape: &[OWN, D / 64], bytes: &ss },
            New { name: &names[3], dtype: DType::U32, shape: &[D, OWN / 8], bytes: &sw },
            New { name: &names[4], dtype: DType::BF16, shape: &[D, OWN / 64], bytes: &ss },
            New { name: &names[5], dtype: DType::BF16, shape: &[D, OWN / 64], bytes: &ss },
        ];
        shard_edit::create(&shard, &[("format", "mlx")], &parts).unwrap();
        fs::write(
            dir.join("config.json"),
            r#"{"model_type":"nemotron_h","moe_shared_expert_intermediate_size":64}"#,
        )
        .unwrap();
        let mut c = config(OWN, 1);
        c.kinds[0] = Kind::Moe;
        let mut up = vec![0f32; LEARNED * D];
        let mut down = vec![0f32; LEARNED * D];
        for i in 0..3 * D {
            up[i] = r.normal() * 0.05;
            down[i] = r.normal() * 0.2;
        }
        up[D..2 * D].fill(0.0);
        down[D..2 * D].fill(0.0);
        let mut rounded_up = up.clone();
        let mut rounded_down = down.clone();
        Io::<HostCore>::round(D, &mut rounded_up, &mut rounded_down).unwrap();
        let _ = Io::<HostCore>::write(&dir, &c, &[0], LEARNED, &mut up, &mut down).unwrap();
        assert_eq!(up, rounded_up);
        assert_eq!(down, rounded_down);
        assert!(up[D..2 * D].iter().all(|&x| x == 0.0));
        c.pocket = LEARNED;
        let _ = Io::<HostCore>::write(&dir, &c, &[0], LEARNED, &mut up, &mut down).unwrap();
        assert_eq!(rounded_up, up);
        assert_eq!(rounded_down, down);
        let _ = fs::remove_dir_all(&dir);
    }

    /// Upstream: `pocket_shards_test.zig:187  test "a write that fails at the
    /// second shard leaves the first written; writing the old pocket again
    /// restores it"`.
    #[test]
    fn a_write_that_fails_at_the_second_shard_leaves_the_first_written() {
        #[cfg(not(unix))]
        return; // the failing shard is a POSIX file mode
        #[cfg(unix)]
        if effective_uid() == 0 {
            return; // a read-only file stops no one running as root
        }
        let dir = temp_dir();
        let mut prng = Rng(5);
        let r = &mut prng;
        let mut w = vec![0u32; OWN * D / 8];
        for x in &mut w {
            *x = r.int();
        }
        let mut sb = vec![0u16; OWN * D / 64];
        for x in &mut sb {
            *x = affine::bf16of(0.01);
        }
        let sw = u32_bytes(&w);
        let ss = u16_bytes(&sb);
        let files = [
            "model-00001-of-00002.safetensors",
            "model-00002-of-00002.safetensors",
        ];
        let bases = [
            "backbone.layers.0.mixer.shared_experts.",
            "backbone.layers.1.mixer.shared_experts.",
        ];
        let mut index = String::from(r#"{"metadata":{"total_size":1},"weight_map":{"#);
        for f in 0..files.len() {
            let base = bases[f];
            let leaves = [
                "up_proj.weight",
                "up_proj.scales",
                "up_proj.biases",
                "down_proj.weight",
                "down_proj.scales",
                "down_proj.biases",
            ];
            let names: Vec<String> = leaves
                .iter()
                .map(|l| format!("{}{}", base, l))
                .collect();
            let ns: Vec<&str> = names.iter().map(String::as_str).collect();
            let parts = [
                New { name: ns[0], dtype: DType::U32, shape: &[OWN, D / 8], bytes: &sw },
                New { name: ns[1], dtype: DType::BF16, shape: &[OWN, D / 64], bytes: &ss },
                New { name: ns[2], dtype: DType::BF16, shape: &[OWN, D / 64], bytes: &ss },
                New { name: ns[3], dtype: DType::U32, shape: &[D, OWN / 8], bytes: &sw },
                New { name: ns[4], dtype: DType::BF16, shape: &[D, OWN / 64], bytes: &ss },
                New { name: ns[5], dtype: DType::BF16, shape: &[D, OWN / 64], bytes: &ss },
            ];
            shard_edit::create(&dir.join(files[f]), &[("format", "mlx")], &parts).unwrap();
            for (i, n) in names.iter().enumerate() {
                if f + i > 0 {
                    index.push(',');
                }
                index.push_str(&format!(r#""{}":"{}""#, n, files[f]));
            }
        }
        index.push_str("}}");
        fs::write(dir.join("model.safetensors.index.json"), index).unwrap();
        fs::write(
            dir.join("config.json"),
            r#"{"model_type":"nemotron_h","moe_shared_expert_intermediate_size":64}"#,
        )
        .unwrap();
        let mut c = config(OWN, 2);
        c.kinds[0] = Kind::Moe;
        c.kinds[1] = Kind::Moe;
        let mut up = vec![0f32; 2 * LEARNED * D];
        let mut down = vec![0f32; 2 * LEARNED * D];
        for at in [0usize, LEARNED * D] {
            for i in 0..D {
                up[at + i] = r.normal() * 0.05;
                down[at + i] = r.normal() * 0.2;
            }
        }
        let _ = Io::<HostCore>::write(&dir, &c, &[0, 1], LEARNED, &mut up, &mut down).unwrap();
        c.pocket = LEARNED;
        let saved_up = up.clone();
        let saved_down = down.clone();
        let mut before: Vec<Vec<u8>> = Vec::new();
        for file in files {
            before.push(fs::read(dir.join(file)).unwrap());
        }
        let mut cut_up = saved_up.clone();
        let mut cut_down = saved_down.clone();
        cut_up[..D].fill(0.0);
        cut_up[LEARNED * D..][..D].fill(0.0);
        let second = dir.join(files[1]);
        let original = fs::metadata(&second).unwrap().permissions();
        {
            use std::os::unix::fs::PermissionsExt;
            let mut perms = original.clone();
            perms.set_mode(0o444);
            fs::set_permissions(&second, perms).unwrap();
        }
        let result = Io::<HostCore>::write(&dir, &c, &[0, 1], LEARNED, &mut cut_up, &mut cut_down);
        let _ = fs::set_permissions(&second, original.clone());
        assert!(matches!(result, Err(WriteError::ShardWrite)), "{result:?}");
        let torn = fs::read(dir.join(files[0])).unwrap();
        assert_ne!(before[0], torn);
        let kept = fs::read(dir.join(files[1])).unwrap();
        assert_eq!(before[1], kept);
        // restore the old pocket: fails at the same shard, first shard restored
        let mut old_up = saved_up.clone();
        let mut old_down = saved_down.clone();
        {
            use std::os::unix::fs::PermissionsExt;
            let mut perms = original.clone();
            perms.set_mode(0o444);
            fs::set_permissions(&second, perms).unwrap();
        }
        let result2 = Io::<HostCore>::write(&dir, &c, &[0, 1], LEARNED, &mut old_up, &mut old_down);
        let _ = fs::set_permissions(&second, original);
        assert!(matches!(result2, Err(WriteError::ShardWrite)), "{result2:?}");
        for (b, file) in before.iter().zip(files.iter()) {
            let now = fs::read(dir.join(file)).unwrap();
            assert_eq!(b, &now);
        }
        let _ = fs::remove_dir_all(&dir);
    }

    // Test-only stand-in for Zig's `std.c.geteuid` (no unsafe in the port).
    fn effective_uid() -> u32 {
        std::process::Command::new("id")
            .arg("-u")
            .output()
            .ok()
            .and_then(|o| String::from_utf8(o.stdout).ok())
            .and_then(|s| s.trim().parse().ok())
            .unwrap_or(1)
    }

    /// Upstream: `pocket_shards_test.zig:275  test "a pocket as learning leaves
    /// it rounds once and stays: a second rounding changes no bit"`.
    #[test]
    fn a_pocket_as_learning_leaves_it_rounds_once_and_stays() {
        let mut prng = Rng(872);
        let r = &mut prng;
        let width = 128;
        let mut up = vec![0f32; LEARNED * width];
        let mut down = vec![0f32; LEARNED * width];
        for trial in 0..200 {
            let sd = 10f32.powf(-3.0 + 2.0 * r.float());
            let used = 1 + (r.int() as usize % LEARNED);
            let lean = if trial % 2 == 0 {
                0.0
            } else {
                sd * 4.0 * r.float()
            };
            for k in 0..LEARNED {
                for o in 0..width {
                    up[k * width + o] = lean + sd * r.normal();
                    down[k * width + o] = if k < used { sd * r.normal() } else { 0.0 };
                }
            }
            Io::<HostCore>::round(width, &mut up, &mut down).unwrap();
            let once_up = up.clone();
            let once_down = down.clone();
            Io::<HostCore>::round(width, &mut up, &mut down).unwrap();
            assert_eq!(once_up, up);
            assert_eq!(once_down, down);
        }
    }

    /// A pocket whose groups sit up to 256 of their spreads from zero,
    /// seeded: most move when rounded again.
    fn far_from_zero(r: &mut Rng, up: &mut [f32], down: &mut [f32]) {
        let spread = 10f32.powf(-4.0 + 6.0 * r.float());
        let offset = spread * 256.0 * r.float() * if r.boolean() { 1.0 } else { -1.0 };
        for (u, v) in up.iter_mut().zip(down.iter_mut()) {
            *u = offset + spread * r.normal();
            *v = -offset + spread * r.normal();
        }
    }

    /// Upstream: `pocket_shards_test.zig:310  test "a group far from zero next
    /// to its spread can move when rounded again, which a delete refuses"`.
    #[test]
    fn a_group_far_from_zero_next_to_its_spread_can_move_when_rounded_again() {
        let mut prng = Rng(1);
        let r = &mut prng;
        let width = 64;
        let mut up = vec![0f32; LEARNED * width];
        let mut down = vec![0f32; LEARNED * width];
        let mut moved = false;
        for _ in 0..20 {
            far_from_zero(r, &mut up, &mut down);
            Io::<HostCore>::round(width, &mut up, &mut down).unwrap();
            let once_up = up.clone();
            let once_down = down.clone();
            Io::<HostCore>::round(width, &mut up, &mut down).unwrap();
            moved = moved || once_up != up || once_down != down;
        }
        assert!(moved);
    }
}
