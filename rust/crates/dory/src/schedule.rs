//! Dory's sublayer order: input, the recurrent block `loops` times,
//! output; per-loop KV caches, one per attention step.
//!
//! Port of `zig/src/families/dory/schedule.zig` (154 lines).

use crate::config::{Config, Kind, MAX_LOOPS, MAX_SUBLAYERS};

pub const MAX_STEPS: usize = MAX_SUBLAYERS * MAX_LOOPS;

/// One virtual sublayer: its weights (`sub`), loop, cache (attention only)
/// and the loop's entry and exit norms.
///
/// Upstream: `schedule.zig:11  pub const Step`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Step {
    pub sub: u16,
    pub kind: Kind,
    /// 0 outside the recurrent block.
    pub loop_: u8,
    pub cache: Option<u16>,
    /// h = l2(state + input_h) before the sublayer; at loop 0 input_h =
    /// state = h first.
    pub enter: bool,
    /// state = l2(h) after the sublayer: the loop's last.
    pub leave: bool,
}

/// Upstream: `schedule.zig:24  pub const Schedule`.
#[derive(Clone, Debug)]
pub struct Schedule {
    pub steps: Vec<Step>,
    pub caches: usize,
    /// sliding or full, by cache.
    pub cache_kind: Vec<Kind>,
}

impl Schedule {
    pub fn len(&self) -> usize {
        self.steps.len()
    }

    pub fn is_empty(&self) -> bool {
        self.steps.is_empty()
    }

    pub fn slice(&self) -> &[Step] {
        &self.steps
    }

    /// Caches of `kind` (sliding or full).
    ///
    /// Upstream: `schedule.zig:34  pub fn cacheCount`.
    pub fn cache_count(&self, kind: Kind) -> usize {
        self.cache_kind[..self.caches]
            .iter()
            .filter(|&&k| k == kind)
            .count()
    }

    /// vLLM #60149's attention layer index of a step: loop * sublayers + sub
    /// (its per_loop virtual layers).
    ///
    /// Upstream: `schedule.zig:41  pub fn vllmLayer`.
    pub fn vllm_layer(c: &Config, st: &Step) -> usize {
        usize::from(st.loop_) * c.sublayers + usize::from(st.sub)
    }
}

/// The steps of `c` at `c.loops` loops: I + R * loops + O, caches numbered
/// in the order the steps run.
///
/// Upstream: `schedule.zig:47  pub fn build`.
pub fn build(c: &Config) -> Schedule {
    let mut steps = Vec::with_capacity(MAX_STEPS);
    let mut cache_kind = Vec::with_capacity(MAX_STEPS);
    fn add(steps: &mut Vec<Step>, cache_kind: &mut Vec<Kind>, c: &Config, sub: usize, loop_: usize) {
        let kind = c.kinds[sub];
        let mut st = Step {
            sub: sub as u16,
            kind,
            loop_: loop_ as u8,
            cache: None,
            enter: false,
            leave: false,
        };
        if kind != Kind::Mlp {
            st.cache = Some(cache_kind.len() as u16);
            cache_kind.push(kind);
        }
        steps.push(st);
    }
    for i in 0..c.input {
        add(&mut steps, &mut cache_kind, c, i, 0);
    }
    for l in 0..c.loops {
        for i in c.input..c.input + c.recurrent {
            add(&mut steps, &mut cache_kind, c, i, l);
        }
        let len = steps.len();
        steps[len - c.recurrent].enter = true;
        steps[len - 1].leave = true;
    }
    for i in c.input + c.recurrent..c.sublayers {
        add(&mut steps, &mut cache_kind, c, i, 0);
    }
    let caches = cache_kind.len();
    Schedule {
        steps,
        caches,
        cache_kind,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{self, Why};

    fn pinned_config() -> Config {
        let text = config::pinned_text();
        let mut why = Why::default();
        config::parse(&text, &mut why).unwrap()
    }

    /// llama.cpp #30306's `physical` and per_loop `cache_layer`
    /// (llama_model_dory::load_arch_hparams at 3834b4ae).
    fn llama_cpp(c: &Config, physical: &mut [u32], cache_layer: &mut [u32]) -> usize {
        let mut n = 0usize;
        for i in 0..c.input {
            physical[n] = i as u32;
            n += 1;
        }
        for _ in 0..c.loops {
            for i in 0..c.recurrent {
                physical[n] = (c.input + i) as u32;
                n += 1;
            }
        }
        for i in 0..c.output {
            physical[n] = (c.input + c.recurrent + i) as u32;
            n += 1;
        }
        for (il, layer) in cache_layer.iter_mut().enumerate().take(n) {
            *layer = il as u32;
        }
        n
    }

    /// Mirrors schedule.zig:87: the schedule at 1 to 4 loops: llama.cpp's
    /// physical sublayers, a cache an attention step, 8 + 20 L + 8 caches.
    #[test]
    fn the_schedule_at_1_to_4_loops_llamacpps_physical_sublayers_a_cache_an_attention_step_8_plus_20_l_plus_8_caches()
    {
        let base = pinned_config();
        for loops in 1..5 {
            let c = base.with_loops(loops).unwrap();
            let s = build(&c);
            assert_eq!(16 + 40 * loops + 16, s.len());
            assert_eq!(8 + 20 * loops + 8, s.caches);
            assert_eq!(4 + 5 * loops, s.cache_count(Kind::Full));
            assert_eq!(12 + 15 * loops, s.cache_count(Kind::Sliding));
            let mut physical = [0u32; MAX_STEPS];
            let mut layer = [0u32; MAX_STEPS];
            assert_eq!(s.len(), llama_cpp(&c, &mut physical, &mut layer));
            // llama.cpp numbers its caches by virtual sublayer and skips the
            // MLP ones: the same order as ours
            let mut seen = 0usize;
            for (il, st) in s.slice().iter().enumerate() {
                assert_eq!(physical[il], u32::from(st.sub));
                if st.kind == Kind::Mlp {
                    assert_eq!(None, st.cache);
                    continue;
                }
                assert_eq!(Some(seen as u16), st.cache);
                assert!(seen == 0 || layer[il] > layer[il - 1]);
                seen += 1;
            }
            let mut enters = 0usize;
            let mut leaves = 0usize;
            for (i, st) in s.slice().iter().enumerate() {
                if st.enter {
                    enters += 1;
                    assert_eq!(16, st.sub);
                    assert_eq!(16 + 40 * (enters - 1), i);
                }
                if st.leave {
                    leaves += 1;
                    assert_eq!(55, st.sub);
                    assert_eq!(st.loop_, (leaves - 1) as u8);
                }
            }
            assert_eq!(loops, enters);
            assert_eq!(loops, leaves);
        }
    }

    /// Mirrors schedule.zig:126: vLLM's per_loop virtual layers are unique per
    /// (loop, sublayer) and keep the physical index at loop 0.
    #[test]
    fn vllms_per_loop_virtual_layers_are_unique_per_loop_sublayer_and_keep_the_physical_index_at_loop_0()
    {
        let c = pinned_config().with_loops(4).unwrap();
        let s = build(&c);
        let mut used = [false; MAX_SUBLAYERS * MAX_LOOPS];
        for st in s.slice() {
            if st.kind == Kind::Mlp {
                continue;
            }
            let v = Schedule::vllm_layer(&c, st);
            assert!(!used[v]);
            used[v] = true;
            if st.loop_ == 0 {
                assert_eq!(usize::from(st.sub), v);
            }
            if st.loop_ > 0 {
                assert!(st.sub >= 16 && st.sub < 56);
            }
        }
        let st = Step {
            sub: 22,
            kind: Kind::Full,
            loop_: 1,
            cache: None,
            enter: false,
            leave: false,
        };
        assert_eq!(22 + 72, Schedule::vllm_layer(&c, &st));
    }
}
