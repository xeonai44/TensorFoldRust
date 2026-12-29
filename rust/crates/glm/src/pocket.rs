//! Living Weights SwiGLU shared-expert pocket for GLM-5.3-Flash:
//! the host half of `zig/src/families/glm/pocket.zig` (family
//! descriptor, layout math, FP32 reference forward, exact sidecar
//! safetensors save/load and TP rank slicing). The Metal
//! `LayerDevice`/`Pockets` tail stays device-bound and is excluded.

use std::fs;
use std::path::Path;
use std::sync::atomic::{AtomicU32, Ordering};

use tensorfold_core::bf16_round;
use tensorfold_living::family::{
    Activation, Experts, Family, Keys, Layers, Layout, Names, Neuron, Quant, MAX_LAYERS,
};
use tensorfold_safetensors::{DType, SafeTensors};

use crate::config::Config;

/// Living Weights family descriptor for GLM-5.3-Flash MLX 4-bit shared
/// experts (MoE layers 3..N-1).
///
/// Upstream: `pocket.zig:12  pub const family`.
pub const FAMILY: Family = Family {
    model_type: "glm5_next",
    names: Names {
        layers: "model.language_model.layers.",
        expert: "mlp.shared_experts.",
        inputs: &["gate_proj", "up_proj"],
        output: "down_proj",
        mtp: None,
    },
    neuron: Neuron {
        act: Activation::Swiglu,
        gated: false,
        margin: 0.5,
        sharp: 16.0,
    },
    quant: Quant { bits: 4, group: 64 },
    keys: Keys {
        scope: Some("text_config"),
        width: "moe_intermediate_size",
        pocket: "tensorfold_learned_neurons",
        layers: "num_hidden_layers",
        hidden: "hidden_size",
    },
    experts: Experts::Pattern,
    widths: None,
    neurons: 64,
};

/// Upstream: `pocket.zig:28  pub const max_pocket`.
pub const MAX_POCKET: usize = 128;

/// Upstream: `pocket.zig:29  pub const shard_filename`.
pub const SHARD_FILENAME: &str = "pocket.safetensors";

/// Why a pocket operation refused.
///
/// Upstream: `pocket.zig`'s error returns (`BadConfig`, `BadRank`,
/// `BadPocket`, and the file/parse errors).
#[derive(Debug)]
pub enum PocketError {
    BadConfig,
    BadRank,
    BadPocket,
    Io(std::io::Error),
    Safetensors(tensorfold_safetensors::Error),
}

impl std::fmt::Display for PocketError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            PocketError::BadConfig => f.write_str("bad pocket config"),
            PocketError::BadRank => f.write_str("bad pocket rank"),
            PocketError::BadPocket => f.write_str("bad pocket"),
            PocketError::Io(e) => write!(f, "{e}"),
            PocketError::Safetensors(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for PocketError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            PocketError::Io(e) => Some(e),
            PocketError::Safetensors(e) => Some(e),
            PocketError::BadConfig | PocketError::BadRank | PocketError::BadPocket => None,
        }
    }
}

impl From<std::io::Error> for PocketError {
    fn from(e: std::io::Error) -> PocketError {
        PocketError::Io(e)
    }
}

/// Builds the GLM-5.3-Flash pocket layout: skips dense layers
/// 0..dense_layers-1, widens MoE layers only.
///
/// Upstream: `pocket.zig:32  pub fn layoutOf`.
///
/// # Errors
/// [`PocketError::BadConfig`] when the layer count is out of range, there
/// are no MoE layers, or the pocket leaves no shared-expert width.
pub fn layout_of(c: &Config, pocket_written: usize) -> Result<Layout, PocketError> {
    if c.layers as usize > MAX_LAYERS || c.dense_layers >= c.layers {
        return Err(PocketError::BadConfig);
    }
    if pocket_written >= c.shared_inter as usize {
        return Err(PocketError::BadConfig);
    }
    let mut moe_layers = Layers::empty();
    for l in c.dense_layers as usize..c.layers as usize {
        moe_layers.set(l);
    }
    Ok(Layout::from_experts(
        c.hidden as usize,
        c.shared_inter as usize - pocket_written,
        c.layers as usize,
        moe_layers,
    ))
}

/// Host FP32 representation of one layer's SwiGLU pocket (gate, up, down
/// [cap, hidden] f32).
///
/// Upstream: `pocket.zig:41  pub const LayerHost`. Rust owns the rows
/// directly, so upstream's allocator `deinit` is the Vec drop.
#[derive(Clone, Debug, PartialEq)]
pub struct LayerHost {
    pub gate: Vec<f32>,
    pub up: Vec<f32>,
    pub down: Vec<f32>,
    pub cap: usize,
    pub used: usize,
}

impl LayerHost {
    /// An untouched layer (upstream's `.used = 0` default).
    #[must_use]
    pub fn empty(cap: usize) -> LayerHost {
        LayerHost {
            gate: vec![0.0; cap],
            up: vec![0.0; cap],
            down: vec![0.0; cap],
            cap,
            used: 0,
        }
    }
}

/// Slices a layer's active pocket neurons across tensor-parallel ranks
/// without changing saved bytes.
///
/// Upstream: `pocket.zig:56  pub fn rankRange`.
///
/// # Errors
/// [`PocketError::BadRank`] when `world` is zero or `rank >= world`.
pub fn rank_range(used: usize, rank: usize, world: usize) -> Result<[usize; 2], PocketError> {
    if world == 0 || rank >= world {
        return Err(PocketError::BadRank);
    }
    let base = used / world;
    let rem = used % world;
    let lo = rank * base + rank.min(rem);
    let hi = lo + base + usize::from(rank < rem);
    Ok([lo, hi])
}

/// Exact FP32 reference forward for a single SwiGLU pocket layer (matches
/// the Metal GPU and trainer forward).
///
/// Upstream: `pocket.zig:66  pub fn forwardRef`.
#[allow(clippy::too_many_arguments)] // upstream's shape
pub fn forward_ref(
    x_bf16: &[u16],
    gate: &[f32],
    up: &[f32],
    down: &[f32],
    row_scales: &[f32],
    y_bf16: &mut [u16],
    rows: usize,
    hidden: usize,
    used: usize,
) {
    assert!(used <= MAX_POCKET); // z_buf holds MAX_POCKET neurons
    if used == 0 {
        return;
    }
    assert!(x_bf16.len() >= rows * hidden);
    assert!(y_bf16.len() >= rows * hidden);
    assert!(row_scales.len() >= rows);
    assert!(gate.len() >= used * hidden);
    assert!(up.len() >= used * hidden);
    assert!(down.len() >= used * hidden);
    for r in 0..rows {
        let rs = row_scales[r];
        if rs == 0.0 {
            continue;
        }
        let xr = &x_bf16[r * hidden..][..hidden];
        let yr = &mut y_bf16[r * hidden..][..hidden];
        let mut z_buf = [0.0f32; MAX_POCKET];
        for q in 0..used {
            let mut sg: f32 = 0.0;
            let mut su: f32 = 0.0;
            let gr = &gate[q * hidden..][..hidden];
            let ur = &up[q * hidden..][..hidden];
            for i in 0..hidden {
                let xv = f32::from_bits(u32::from(xr[i]) << 16);
                sg += xv * gr[i];
                su += xv * ur[i];
            }
            let silu_g = sg / (1.0 + (-sg).exp());
            z_buf[q] = rs * silu_g * su;
        }
        for j in 0..hidden {
            let mut acc: f32 = 0.0;
            for q in 0..used {
                acc += z_buf[q] * down[q * hidden + j];
            }
            let prev = f32::from_bits(u32::from(yr[j]) << 16);
            yr[j] = bf16_round::bits(prev + acc);
        }
    }
}

/// Appends `values` as the platform's f32 bytes (upstream's
/// `std.mem.sliceAsBytes`, native endian).
fn push_f32_bytes(out: &mut Vec<u8>, values: &[f32]) {
    for v in values {
        out.extend_from_slice(&v.to_ne_bytes());
    }
}

/// Writes exact FP32 pocket tensors to an atomic sidecar safetensors shard
/// (identical bytes for any TP rank count), returning its byte length.
///
/// Upstream: `pocket.zig:108  pub fn saveShard`.
///
/// # Errors
/// [`PocketError::BadPocket`] for a used count over cap/MAX_POCKET or
/// rows disagreeing with cap*hidden; [`PocketError::Io`] for the write or
/// rename.
pub fn save_shard(
    dir: &Path,
    layers: &[Option<LayerHost>],
    hidden: usize,
) -> Result<usize, PocketError> {
    struct Item<'a> {
        name: String,
        shape: [usize; 2],
        bytes: &'a [f32],
    }
    let mut items: Vec<Item<'_>> = Vec::new();
    for (l, slot) in layers.iter().enumerate() {
        let Some(p) = slot else { continue };
        if p.used == 0 {
            continue;
        }
        if p.used > p.cap
            || p.used > MAX_POCKET
            || p.gate.len() != p.cap * hidden
            || p.up.len() != p.cap * hidden
            || p.down.len() != p.cap * hidden
        {
            return Err(PocketError::BadPocket);
        }
        let n = p.used * hidden;
        let shape = [p.used, hidden];
        items.push(Item {
            name: format!("layers.{l}.pocket.gate"),
            shape,
            bytes: &p.gate[..n],
        });
        items.push(Item {
            name: format!("layers.{l}.pocket.up"),
            shape,
            bytes: &p.up[..n],
        });
        items.push(Item {
            name: format!("layers.{l}.pocket.down"),
            shape,
            bytes: &p.down[..n],
        });
    }

    let mut hdr = String::from(
        "{\"__metadata__\":{\"format\":\"tensorfold-pocket-f32\",\"version\":\"1\"}",
    );
    let mut data_off: usize = 0;
    for it in &items {
        let bytes_len = it.bytes.len() * 4;
        hdr.push_str(&format!(
            ",\"{}\":{{\"dtype\":\"F32\",\"shape\":[{},{}],\"data_offsets\":[{},{}]}}",
            it.name,
            it.shape[0],
            it.shape[1],
            data_off,
            data_off + bytes_len
        ));
        data_off += bytes_len;
    }
    hdr.push('}');
    let total = 8 + hdr.len() + data_off;
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(&(hdr.len() as u64).to_le_bytes());
    out.extend_from_slice(hdr.as_bytes());
    for it in &items {
        push_f32_bytes(&mut out, it.bytes);
    }
    debug_assert_eq!(out.len(), total);

    let tmp_path = dir.join(tmp_name());
    let final_path = dir.join(SHARD_FILENAME);
    fs::write(&tmp_path, &out)?;
    fs::rename(&tmp_path, &final_path)?;
    Ok(total)
}

static TMP_SERIAL: AtomicU32 = AtomicU32::new(0);

/// A save's own temporary name (process id and a serial), so two saves
/// into one folder never share a file.
///
/// Upstream: `pocket.zig:179  pub fn tmpName`.
#[must_use]
pub fn tmp_name() -> String {
    let serial = TMP_SERIAL.fetch_add(1, Ordering::Relaxed);
    format!("{SHARD_FILENAME}.tmp-{}-{serial}", std::process::id())
}

fn f32_from_bytes(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_ne_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

/// Loads exact FP32 pocket tensors back from `pocket.safetensors`
/// bit-for-bit across restarts.
///
/// Upstream: `pocket.zig:186  pub fn loadShard`. A missing shard is the
/// all-untaught layout.
///
/// # Errors
/// [`PocketError::Io`] for a read failure other than not-found;
/// [`PocketError::Safetensors`] for a malformed header;
/// [`PocketError::BadPocket`] for a wrong dtype/shape/byte length or a
/// missing up/down companion.
pub fn load_shard(
    dir: &Path,
    num_layers: usize,
    hidden: usize,
) -> Result<Vec<Option<LayerHost>>, PocketError> {
    let mut out: Vec<Option<LayerHost>> = vec![None; num_layers];
    let path = dir.join(SHARD_FILENAME);
    let bytes = match fs::read(&path) {
        Ok(bytes) => bytes,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(out),
        Err(e) => return Err(PocketError::Io(e)),
    };
    let file = SafeTensors::parse(&bytes).map_err(PocketError::Safetensors)?;

    for (l, slot) in out.iter_mut().enumerate() {
        let gn = format!("layers.{l}.pocket.gate");
        let Some(gt) = file.get(&gn) else { continue };
        if gt.dtype != DType::F32
            || gt.rank() != 2
            || gt.shape[1] != hidden
            || gt.shape[0] == 0
            || gt.shape[0] > MAX_POCKET
        {
            return Err(PocketError::BadPocket);
        }
        let used = gt.shape[0];
        let n = used * hidden;
        if gt.data.len() != n * 4 {
            return Err(PocketError::BadPocket);
        }
        let gate = f32_from_bytes(gt.data);
        let un = format!("layers.{l}.pocket.up");
        let ut = file.get(&un).ok_or(PocketError::BadPocket)?;
        if ut.dtype != DType::F32
            || ut.rank() != 2
            || ut.shape[0] != used
            || ut.shape[1] != hidden
            || ut.data.len() != n * 4
        {
            return Err(PocketError::BadPocket);
        }
        let up = f32_from_bytes(ut.data);
        let dn = format!("layers.{l}.pocket.down");
        let dt = file.get(&dn).ok_or(PocketError::BadPocket)?;
        if dt.dtype != DType::F32
            || dt.rank() != 2
            || dt.shape[0] != used
            || dt.shape[1] != hidden
            || dt.data.len() != n * 4
        {
            return Err(PocketError::BadPocket);
        }
        let down = f32_from_bytes(dt.data);
        *slot = Some(LayerHost {
            gate,
            up,
            down,
            cap: used,
            used,
        });
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch_dir(tag: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("glm-pocket-{tag}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// Mirrors `zig/tests/glm_pocket_metal.zig:45  test "glm pocket family &
    /// layout: skips 3 dense layers, targets MoE shared experts only"`.
    #[test]
    fn glm_pocket_family_and_layout_skips_3_dense_layers_and_targets_moe_shared_experts_only() {
        FAMILY.check().unwrap();
        assert_eq!(
            Some(3),
            FAMILY.expert_layer(
                "model.language_model.layers.3.mlp.shared_experts.gate_proj.weight"
            )
        );
        assert_eq!(
            None,
            FAMILY.expert_layer("model.language_model.layers.3.mlp.experts.0.gate_proj.weight")
        );

        let c = Config::default();
        let lay = layout_of(&c, 0).unwrap();
        assert_eq!(4096, lay.hidden);
        assert_eq!(2048, lay.width);
        assert!(!lay.widen.is_set(0) && !lay.widen.is_set(1) && !lay.widen.is_set(2));
        assert!(lay.widen.is_set(3) && lay.widen.is_set(44));
        assert!(lay.learn.is_set(3) && lay.learn.is_set(43) && !lay.learn.is_set(44));
    }

    /// Mirrors `zig/tests/glm_pocket_metal.zig:59  test "glm pocket shard: a
    /// save refuses more neurons than a load accepts, and names its own
    /// temporary file"`.
    #[test]
    fn glm_pocket_shard_refuses_more_neurons_than_a_load_accepts_and_names_its_own_temporary_file()
    {
        let dir = scratch_dir("shard-bounds");
        let hidden = 2;
        let over = MAX_POCKET + 1;
        let w = vec![0.5f32; over * hidden];
        let big = LayerHost {
            gate: w.clone(),
            up: w.clone(),
            down: w.clone(),
            cap: over,
            used: over,
        };
        assert!(matches!(
            save_shard(&dir, &[Some(big)], hidden),
            Err(PocketError::BadPocket)
        ));
        let fits = LayerHost {
            gate: w.clone(),
            up: w.clone(),
            down: w.clone(),
            cap: over,
            used: MAX_POCKET,
        };
        assert!(save_shard(&dir, &[Some(fits)], hidden).unwrap() > 0);
        let first = tmp_name();
        let second = tmp_name();
        assert_ne!(first, second);
        assert!(first.starts_with(&format!("{SHARD_FILENAME}.tmp-")));
        let _ = fs::remove_dir_all(&dir);
    }

    /// Port-added: faithful to the host portion of the GPU walk at
    /// `glm_pocket_metal.zig:82` (the device launch and GPU comparison stay
    /// device-bound): exact FP32 reference, zero-scale row skip, row
    /// invariance.
    #[test]
    fn host_forward_ref_matches_the_swiglu_formula_skips_zero_scales_and_is_row_invariant() {
        let hidden = 3;
        let used = 2;
        let rows = 3;
        let (x_vals, y_vals): ([f32; 9], [f32; 9]) = (
            [0.5, -1.25, 2.0, -0.75, 0.25, 1.5, 1.0, -0.5, 0.125],
            [0.25, -0.5, 1.0, 0.75, -0.125, 0.5, -1.0, 1.25, -0.25],
        );
        let x_bf16: Vec<u16> = x_vals.iter().map(|&v| bf16_round::bits(v)).collect();
        let y_base: Vec<u16> = y_vals.iter().map(|&v| bf16_round::bits(v)).collect();
        let gate: Vec<f32> = (0..used * hidden)
            .map(|i| (i as f32 - 2.5) * 0.17)
            .collect();
        let up: Vec<f32> = (0..used * hidden)
            .map(|i| (i as f32 - 1.5) * 0.23 + 0.1)
            .collect();
        let down: Vec<f32> = (0..used * hidden)
            .map(|i| (i as f32 - 2.0) * 0.13 - 0.05)
            .collect();
        let scales = [1.0f32, 0.0, -0.5];

        let mut y_batch = y_base.clone();
        forward_ref(
            &x_bf16,
            &gate,
            &up,
            &down,
            &scales,
            &mut y_batch,
            rows,
            hidden,
            used,
        );

        // row 1 has a zero scale: left 0-ULP identical
        assert_eq!(
            &y_base[hidden..2 * hidden],
            &y_batch[hidden..2 * hidden]
        );
        // rows 0 and 2 match an independent scalar transcript of the formula
        let mut want = y_base.clone();
        for r in [0usize, 2] {
            let rs = scales[r];
            let mut z = [0.0f32; 2];
            for q in 0..used {
                let mut sg = 0.0f32;
                let mut su = 0.0f32;
                for i in 0..hidden {
                    let xv = bf16_round::value(x_bf16[r * hidden + i]);
                    sg += xv * gate[q * hidden + i];
                    su += xv * up[q * hidden + i];
                }
                z[q] = rs * (sg / (1.0 + (-sg).exp())) * su;
            }
            for j in 0..hidden {
                let mut acc = 0.0f32;
                for q in 0..used {
                    acc += z[q] * down[q * hidden + j];
                }
                let prev = bf16_round::value(y_base[r * hidden + j]);
                want[r * hidden + j] = bf16_round::bits(prev + acc);
            }
        }
        assert_eq!(want, y_batch);
        assert_ne!(y_base[0], y_batch[0]);

        // row-by-row invocation equals the batch bit-for-bit
        for r in 0..rows {
            let mut one = y_base[r * hidden..(r + 1) * hidden].to_vec();
            forward_ref(
                &x_bf16[r * hidden..(r + 1) * hidden],
                &gate,
                &up,
                &down,
                &scales[r..r + 1],
                &mut one,
                1,
                hidden,
                used,
            );
            assert_eq!(&y_batch[r * hidden..(r + 1) * hidden], &one[..]);
        }

        // used == 0 is a no-op
        let mut untouched = y_base.clone();
        forward_ref(
            &x_bf16,
            &gate,
            &up,
            &down,
            &scales,
            &mut untouched,
            rows,
            hidden,
            0,
        );
        assert_eq!(y_base, untouched);
    }

    /// Port-added: exact sidecar bytes (compact header, metadata first,
    /// per-layer gate/up/down order), save/load bit equality with
    /// non-finite words preserved, missing-file layout, and identical bytes
    /// after reload (TP parity's saved-bytes half).
    #[test]
    fn host_save_load_round_trips_exactly_and_reproduces_identical_sidecar_bytes() {
        let dir = scratch_dir("save-load");
        let hidden = 4;
        let gate = vec![1.0f32, -0.0, f32::from_bits(0x7fc0_1234), 0.25, -3.5, 2.0, 0.1, 0.2];
        let up = vec![0.5f32, 1.0, -1.0, 3.0, 0.125, -0.5, 0.3, 0.4];
        let down = vec![-0.25f32, 2.0, 0.5, -1.5, 0.75, 0.25, 0.5, 0.6];
        let mut layers: Vec<Option<LayerHost>> = vec![None; 6];
        layers[3] = Some(LayerHost {
            gate: gate.clone(),
            up: up.clone(),
            down: down.clone(),
            cap: 2,
            used: 2,
        });

        let saved_bytes = save_shard(&dir, &layers, hidden).unwrap();
        let file = fs::read(dir.join(SHARD_FILENAME)).unwrap();
        assert_eq!(saved_bytes, file.len());
        let hdr_len = u64::from_le_bytes(file[0..8].try_into().unwrap()) as usize;
        let hdr = std::str::from_utf8(&file[8..8 + hdr_len]).unwrap();
        let n = 2usize * hidden;
        let expected_hdr = format!(
            "{{\"__metadata__\":{{\"format\":\"tensorfold-pocket-f32\",\"version\":\"1\"}},\"layers.3.pocket.gate\":{{\"dtype\":\"F32\",\"shape\":[2,4],\"data_offsets\":[0,{}]}},\"layers.3.pocket.up\":{{\"dtype\":\"F32\",\"shape\":[2,4],\"data_offsets\":[{},{}]}},\"layers.3.pocket.down\":{{\"dtype\":\"F32\",\"shape\":[2,4],\"data_offsets\":[{},{}]}}}}",
            n * 4,
            n * 4,
            2 * n * 4,
            2 * n * 4,
            3 * n * 4
        );
        assert_eq!(expected_hdr, hdr);
        assert_eq!(8 + hdr_len + 3 * n * 4, file.len());

        let reloaded = load_shard(&dir, 6, hidden).unwrap();
        assert!(reloaded[0].is_none() && reloaded[2].is_none() && reloaded[3].is_some());
        let rl = reloaded[3].as_ref().unwrap();
        assert_eq!(2, rl.cap);
        assert_eq!(2, rl.used);
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&gate), bits(&rl.gate));
        assert_eq!(bits(&up), bits(&rl.up));
        assert_eq!(bits(&down), bits(&rl.down));

        // save the reloaded layout back: exact same bytes (TP-independent)
        let file_before = file.clone();
        let saved_again = save_shard(&dir, &reloaded, hidden).unwrap();
        assert_eq!(saved_bytes, saved_again);
        assert_eq!(file_before, fs::read(dir.join(SHARD_FILENAME)).unwrap());

        // missing shard loads as every layer untaught
        let empty = scratch_dir("save-load-missing");
        let absent = load_shard(&empty, 4, hidden).unwrap();
        assert!(absent.iter().all(Option::is_none));

        let _ = fs::remove_dir_all(&dir);
        let _ = fs::remove_dir_all(&empty);
    }

    /// Port-added: TP rank slicing partitions active neurons disjointly
    /// (mirrors the `rankRange` assertions in `glm_pocket_metal.zig:188`).
    #[test]
    fn host_rank_range_slices_asymmetric_and_refuses_bad_rank() {
        assert_eq!([0, 4], rank_range(8, 0, 2).unwrap());
        assert_eq!([4, 8], rank_range(8, 1, 2).unwrap());
        assert_eq!([0, 4], rank_range(10, 0, 3).unwrap());
        assert_eq!([4, 7], rank_range(10, 1, 3).unwrap());
        assert_eq!([7, 10], rank_range(10, 2, 3).unwrap());
        assert_eq!([0, 0], rank_range(0, 1, 2).unwrap());
        for (rank, world) in [(0usize, 0usize), (2, 2), (3, 2)] {
            assert!(matches!(
                rank_range(8, rank, world),
                Err(PocketError::BadRank)
            ));
        }
        // every active neuron appears exactly once across world=3
        let ranges: Vec<[usize; 2]> = (0..3).map(|r| rank_range(10, r, 3).unwrap()).collect();
        assert_eq!(4 + 3 + 3, ranges.iter().map(|r| r[1] - r[0]).sum::<usize>());
        assert_eq!(0, ranges[0][0]);
        assert_eq!(10, ranges[2][1]);
        assert_eq!(ranges[0][1], ranges[1][0]);
        assert_eq!(ranges[1][1], ranges[2][0]);
    }

    /// Port-added: layout refusals and the written-pocket width shrink.
    #[test]
    fn layout_refuses_bad_counts_and_subtracts_the_written_pocket() {
        let c = Config::default();
        let full = layout_of(&c, 0).unwrap();
        assert_eq!(2048, full.width);
        let reduced = layout_of(&c, 64).unwrap();
        assert_eq!(2048 - 64, reduced.width);
        assert_eq!(4096, reduced.hidden);
        assert!(matches!(
            layout_of(&c, 2048),
            Err(PocketError::BadConfig)
        ));
        let c = Config {
            dense_layers: c.layers,
            ..Config::default()
        };
        assert!(matches!(layout_of(&c, 0), Err(PocketError::BadConfig)));
        let c = Config {
            layers: MAX_LAYERS as u32 + 1,
            ..Config::default()
        };
        assert!(matches!(layout_of(&c, 0), Err(PocketError::BadConfig)));
        let c = Config {
            layers: MAX_LAYERS as u32,
            ..Config::default()
        };
        assert!(layout_of(&c, 0).unwrap().widen.is_set(MAX_LAYERS - 1));
    }

    /// Port-added: malformed sidecars refuse with `BadPocket` (wrong dtype,
    /// wrong hidden, missing companion).
    #[test]
    fn load_refuses_bad_sidecar_shapes() {
        let dir = scratch_dir("bad-sidecar");
        let write = |body: &[u8]| {
            fs::write(dir.join(SHARD_FILENAME), body).unwrap();
        };
        let image = |json: &str, data: &[u8]| {
            let mut out = (json.len() as u64).to_le_bytes().to_vec();
            out.extend_from_slice(json.as_bytes());
            out.extend_from_slice(data);
            out
        };
        // BF16 gate instead of F32
        write(&image(
            "{\"layers.0.pocket.gate\":{\"dtype\":\"BF16\",\"shape\":[1,1],\"data_offsets\":[0,2]}}",
            &[0u8; 2],
        ));
        assert!(matches!(
            load_shard(&dir, 1, 1),
            Err(PocketError::BadPocket)
        ));
        // F32 gate with hidden 2, loaded expecting hidden 3
        write(&image(
            "{\"layers.0.pocket.gate\":{\"dtype\":\"F32\",\"shape\":[1,2],\"data_offsets\":[0,8]}}",
            &[0u8; 8],
        ));
        assert!(matches!(
            load_shard(&dir, 1, 3),
            Err(PocketError::BadPocket)
        ));
        // gate present without up/down
        write(&image(
            "{\"layers.0.pocket.gate\":{\"dtype\":\"F32\",\"shape\":[1,1],\"data_offsets\":[0,4]}}",
            &[0u8; 4],
        ));
        assert!(matches!(
            load_shard(&dir, 1, 1),
            Err(PocketError::BadPocket)
        ));
        // used above MAX_POCKET
        let json = format!(
            "{{\"layers.0.pocket.gate\":{{\"dtype\":\"F32\",\"shape\":[{},1],\"data_offsets\":[0,{}]}}}}",
            MAX_POCKET + 1,
            (MAX_POCKET + 1) * 4
        );
        write(&image(&json, &vec![0u8; (MAX_POCKET + 1) * 4]));
        assert!(matches!(
            load_shard(&dir, 1, 1),
            Err(PocketError::BadPocket)
        ));
        let _ = fs::remove_dir_all(&dir);
    }
}
