//! Per-stream CPU recurrent state and MLA cache; weights and temporary rows
//! stay outside this state.
//!
//! Port of `zig/src/families/ling/cpu_state.zig` (143 lines).

use crate::config::{Config, Kind};
use crate::cpu_mla;

/// Why a state operation was refused (upstream's error set).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    CpuContextCapacity,
    CpuStateShape,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::CpuContextCapacity => "CpuContextCapacity",
            Error::CpuStateShape => "CpuStateShape",
        })
    }
}

impl std::error::Error for Error {}

#[derive(Clone, Debug)]
pub struct Kda {
    pub matrix: Vec<f32>,
    pub history: Vec<[f32; 3]>,
}

#[derive(Clone, Debug)]
pub enum Layer {
    Kda(Kda),
    Mla(cpu_mla::Cache),
}

/// Per-stream state (`cpu_state.zig  State`).
#[derive(Clone, Debug)]
pub struct State {
    pub layers: Vec<Layer>,
    pub capacity: u32,
    pub position: u32,
    pub poisoned: bool,
}

impl State {
    /// Allocates the per-layer KDA matrices and histories and MLA caches.
    ///
    /// Upstream: `cpu_state.zig:10  pub fn init`.
    ///
    /// # Errors
    /// [`Error::CpuContextCapacity`] outside 1..=4096.
    pub fn init(c: &Config, capacity: u32) -> Result<State, Error> {
        if capacity == 0 || capacity > 4096 {
            return Err(Error::CpuContextCapacity);
        }
        let mut layers = Vec::with_capacity(c.layers as usize);
        for i in 0..c.layers {
            layers.push(if c.kind(i) == Kind::Kda {
                Layer::Kda(Kda {
                    matrix: vec![0.0; c.kda_heads as usize * 128 * 128],
                    history: vec![[0.0; 3]; 3 * c.kda_heads as usize * 128],
                })
            } else {
                Layer::Mla(cpu_mla::Cache::new(c.mla_heads, capacity))
            });
        }
        let mut s = State {
            layers,
            capacity,
            position: 0,
            poisoned: false,
        };
        s.reset();
        Ok(s)
    }

    pub fn reset(&mut self) {
        for layer in &mut self.layers {
            match layer {
                Layer::Kda(k) => {
                    k.matrix.fill(0.0);
                    k.history.fill([0.0; 3]);
                }
                Layer::Mla(m) => m.position = 0,
            }
        }
        self.position = 0;
        self.poisoned = false;
    }

    /// Copy only live cache rows; dead MLA storage is never read or published.
    ///
    /// Upstream: `cpu_state.zig:42  pub fn copyFrom`.
    ///
    /// # Errors
    /// [`Error::CpuStateShape`] for mismatched layer shapes or capacities.
    pub fn copy_from(&mut self, source: &State) -> Result<(), Error> {
        if source.position > self.capacity
            || source.position > source.capacity
            || self.layers.len() != source.layers.len()
        {
            return Err(Error::CpuStateShape);
        }
        for (dst, src) in self.layers.iter().zip(source.layers.iter()) {
            match (dst, src) {
                (Layer::Kda(_), Layer::Kda(k)) => {
                    let Layer::Kda(d) = dst else {
                        unreachable!()
                    };
                    if d.matrix.len() != k.matrix.len()
                        || d.history.len() != k.history.len()
                    {
                        return Err(Error::CpuStateShape);
                    }
                }
                (Layer::Mla(_), Layer::Mla(m)) => {
                    let Layer::Mla(d) = dst else {
                        unreachable!()
                    };
                    if m.capacity != source.capacity
                        || d.capacity != self.capacity
                        || d.k_nope.len() / d.capacity as usize
                            != m.k_nope.len() / m.capacity as usize
                        || d.value.len() / d.capacity as usize
                            != m.value.len() / m.capacity as usize
                        || d.rope.len() / d.capacity as usize
                            != m.rope.len() / m.capacity as usize
                        || m.position > self.capacity
                    {
                        return Err(Error::CpuStateShape);
                    }
                }
                _ => return Err(Error::CpuStateShape),
            }
        }
        for (dst, src) in self.layers.iter_mut().zip(source.layers.iter()) {
            match (dst, src) {
                (Layer::Kda(d), Layer::Kda(k)) => {
                    d.matrix.copy_from_slice(&k.matrix);
                    d.history.copy_from_slice(&k.history);
                }
                (Layer::Mla(d), Layer::Mla(m)) => {
                    let n = m.position as usize;
                    let keys = m.k_nope.len() / m.capacity as usize * n;
                    let values = m.value.len() / m.capacity as usize * n;
                    let rope = m.rope.len() / m.capacity as usize * n;
                    d.k_nope[..keys].copy_from_slice(&m.k_nope[..keys]);
                    d.value[..values].copy_from_slice(&m.value[..values]);
                    d.rope[..rope].copy_from_slice(&m.rope[..rope]);
                    d.position = n as u32;
                }
                _ => unreachable!(),
            }
        }
        self.position = source.position;
        self.poisoned = source.poisoned;
        Ok(())
    }

    pub fn deinit(&mut self) {
        self.layers.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `cpu_state.zig:93  test "CPU committed state restores recurrent values and only live attention rows"`.
    #[test]
    fn cpu_committed_state_restores_recurrent_values_and_only_live_attention_rows() {
        let make_layers = |capacity: u32| -> Vec<Layer> {
            vec![
                Layer::Kda(Kda {
                    matrix: vec![0.0; 4],
                    history: vec![[0.0; 3]; 2],
                }),
                Layer::Mla(cpu_mla::Cache::new(1, capacity)),
            ]
        };
        let mut src = State {
            layers: make_layers(3),
            capacity: 3,
            position: 1,
            poisoned: false,
        };
        let mut dst = State {
            layers: make_layers(3),
            capacity: 3,
            position: 0,
            poisoned: false,
        };
        if let Layer::Kda(k) = &mut src.layers[0] {
            k.matrix.fill(7.0);
            k.history.fill([1.0, 2.0, 3.0]);
        }
        if let Layer::Mla(m) = &mut src.layers[1] {
            m.k_nope.fill(11.0);
            m.value.fill(12.0);
            m.rope.fill(13.0);
            m.position = 1;
        }
        if let Layer::Mla(m) = &mut dst.layers[1] {
            m.k_nope.fill(-1.0);
            m.value.fill(-1.0);
            m.rope.fill(-1.0);
        }
        dst.copy_from(&src).unwrap();
        assert_eq!(1, dst.position);
        let Layer::Kda(sk) = &src.layers[0] else {
            panic!()
        };
        let Layer::Kda(dk) = &dst.layers[0] else {
            panic!()
        };
        assert_eq!(sk.matrix, dk.matrix);
        assert_eq!(sk.history, dk.history);
        let Layer::Mla(sm) = &src.layers[1] else {
            panic!()
        };
        let Layer::Mla(dm) = &dst.layers[1] else {
            panic!()
        };
        assert_eq!(&sm.k_nope[..128], &dm.k_nope[..128]);
        assert_eq!(-1.0, dm.k_nope[128]);
        assert_eq!(12.0, dm.value[127]);
        assert_eq!(-1.0, dm.value[128]);
        assert_eq!(13.0, dm.rope[63]);
        assert_eq!(-1.0, dm.rope[64]);
        dst.reset();
        assert_eq!(0, dst.position);
        let Layer::Kda(dk) = &dst.layers[0] else {
            panic!()
        };
        assert_eq!(0.0, dk.matrix[0]);
        let mut compact = State {
            layers: make_layers(1),
            capacity: 1,
            position: 0,
            poisoned: false,
        };
        compact.copy_from(&src).unwrap();
        dst.copy_from(&compact).unwrap();
        assert_eq!(1, dst.position);
        assert_eq!(compact.layers.len(), dst.layers.len());
        let Layer::Kda(ck) = &compact.layers[0] else {
            panic!()
        };
        let Layer::Kda(dk) = &dst.layers[0] else {
            panic!()
        };
        assert_eq!(ck.matrix, dk.matrix);
        src.poisoned = true;
        dst.copy_from(&src).unwrap();
        assert!(dst.poisoned);
        dst.capacity = 2;
        assert_eq!(Err(Error::CpuStateShape), dst.copy_from(&src));
    }
}
