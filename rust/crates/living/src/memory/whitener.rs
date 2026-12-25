//! Background whitener and prototype selector: strips shared template PCs using the model's own hidden states.
//!
//! Port of `zig/src/living/memory/whitener.zig`.

use super::quant;

/// Generic calibration bank, disjoint from slide_panel.zig: prose, questions, personal and fictional templates.
pub const CALIBRATION_TEXTS: [&str; 45] = [
    // Declarative general prose & common physical/engineering vocabulary
    "The morning train arrived at the central station five minutes ahead of schedule.",
    "Careful preparation of the soil helps seedlings establish deep roots during spring.",
    "Software engineers review pull requests and version control commits before release.",
    "A balanced meal includes proteins, complex carbohydrates, and fresh vegetables.",
    "Public transit systems reduce traffic congestion in densely populated cities.",
    "Acoustic guitars produce sound through the vibration of strings over a hollow body.",
    "Historical archives preserve letters, maps, and municipal records for future scholars.",
    "Regular maintenance extends the service life of industrial pumps, valves, and hydraulic compressors.",
    "Coastal towns often rely on fishing, shipping, and seasonal tourism.",
    "Clear documentation allows new team members to understand complex workflows quickly.",
    "Winter storms can disrupt power lines, wind turbines, and regional freight deliveries.",
    "Mathematicians use proofs to establish results with complete logical certainty.",
    "Modern hospitals coordinate care across emergency, surgical, and outpatient departments.",
    "Ceramic pottery is shaped on a wheel and hardened inside a high-temperature kiln.",
    "National parks protect native wildlife habitats and scenic geological formations.",
    "Mechanical locks, metal gears, springs, and pressure gauges require precise calibration.",
    "Weather stations track air pressure, humidity, wind direction, dry air, ice, cold fronts, and shadows.",
    // Generic interrogatives
    "What is the capital city of a European country?",
    "What is the purpose of a standard safety inspection?",
    "What is the function of an optical sensor in a factory?",
    "What is the difference between speed and velocity?",
    "What distinguishes an acid from a base in chemistry?",
    "Why does copper conduct heat better than wood?",
    "Why do seasons change throughout the calendar year?",
    "How does an internal combustion engine ignite fuel?",
    "How do satellites maintain a stable orbit around Earth?",
    "Who invented the modern printing press in Europe?",
    "When did the first transatlantic cable begin operation?",
    "Where is the largest freshwater basin on the continent?",
    "Which material resists corrosion best in marine environments?",
    // Generic personal-question templates (disjoint from CONTROLS_15)
    "What password did I set for my personal account?",
    "What song did I save to my personal playlist?",
    "What restaurant did I pick for my personal dinner?",
    "What movie did I choose for my personal watchlist?",
    "What address did I enter for my personal delivery?",
    "Do you remember what book I borrowed last week?",
    "Which sport do I enjoy watching on weekends?",
    // Generic fictional-entity templates (disjoint from NEIGHBOURS_20)
    "What is the height of the fictional Greystone lighthouse?",
    "What is the population of the fictional Meadowbrook village?",
    "What is the length of the fictional Copperhill canal?",
    "What is the opening date of the fictional Westgate market?",
    "What is the capacity of the fictional Northbay stadium?",
    "What is the ticket price of the fictional Riverbend cinema?",
    "What is the route of the fictional Silverbrook bus?",
    "What is the serial code of the fictional Ironbridge machine?",
];

/// Upstream: `whitener.zig:63  pub const Transformed`.
#[derive(Clone, Debug, Default)]
pub struct Transformed {
    /// `[n, dim]` unit-normalized whitened vectors
    pub unit: Vec<f32>,
    /// `[n]` post-whitening norms
    pub norms: Vec<f32>,
    /// `[n]` specificity in [0, 1]
    pub spec: Vec<f32>,
}

/// Upstream: `whitener.zig:75  pub const Prototypes`.
#[derive(Clone, Debug, Default)]
pub struct Prototypes {
    /// `[count, dim]`
    pub vecs: Vec<f32>,
    /// `[count]`
    pub weights: Vec<f32>,
    pub count: usize,
    pub dim: usize,
}

/// Upstream: `whitener.zig:89  pub const LayerWhitener`.
#[derive(Clone, Debug)]
pub struct LayerWhitener {
    pub dim: usize,
    pub k_pcs: usize,
    pub n_cal: usize,
    /// `[dim]`
    pub mean: Vec<f32>,
    /// `[k_pcs, dim]`
    pub basis: Vec<f32>,
    /// `[n_cal, dim]`
    pub cal_tokens: Vec<f32>,
    pub norm_floor: f32,
}

impl LayerWhitener {
    /// Fit mean, top-K background PCs, 35th-percentile norm floor and dedup token bank from `raw [n_total, dim]`.
    ///
    /// Upstream: `whitener.zig:107  pub fn fit`.
    pub fn fit(
        raw: &[f32],
        n_total: usize,
        dim: usize,
        k_pcs_target: usize,
        max_cal_tokens: usize,
    ) -> LayerWhitener {
        assert!(raw.len() == n_total * dim && n_total > 0 && dim > 0);
        let mut mean = vec![0f32; dim];
        for r in 0..n_total {
            let row = &raw[r * dim..r * dim + dim];
            for (v, m) in row.iter().zip(mean.iter_mut()) {
                *m += *v;
            }
        }
        let inv_n: f32 = 1.0 / n_total as f32;
        for m in mean.iter_mut() {
            *m *= inv_n;
        }

        let mut centered = vec![0f32; n_total * dim];
        for r in 0..n_total {
            let src = &raw[r * dim..r * dim + dim];
            let dst = &mut centered[r * dim..r * dim + dim];
            for ((v, m), o) in src.iter().zip(mean.iter()).zip(dst.iter_mut()) {
                *o = *v - *m;
            }
        }

        let k_req = k_pcs_target.min(n_total).min(dim);
        let mut basis_buf = vec![0f32; k_req * dim];
        let k_got = quant::top_right_singular_vectors(&centered, n_total, dim, k_req, &mut basis_buf);
        let bc = basis_buf[0..k_got * dim].to_vec();

        // Project out top-K PCs in-place on `centered` -> `hw`
        project_out_basis(&mut centered, n_total, dim, &bc, k_got);

        let mut norms = vec![0f32; n_total];
        for r in 0..n_total {
            let row = &mut centered[r * dim..r * dim + dim];
            let nrm = quant::dot_f32(row, row).sqrt();
            norms[r] = nrm;
            let inv = 1.0 / nrm.max(1e-8);
            for v in row.iter_mut() {
                *v *= inv;
            }
        }

        // 35th percentile norm floor
        let mut sorted_norms = norms.clone();
        sorted_norms.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let p35_idx = (sorted_norms.len() - 1).min((sorted_norms.len() * 35) / 100);
        let norm_floor = sorted_norms[p35_idx];

        // Deduplicate calibration unit vectors by descending norm
        let cal_tokens = dedup_vectors(&centered, &norms, n_total, dim, max_cal_tokens, 0.92);
        LayerWhitener {
            dim,
            k_pcs: k_got,
            n_cal: cal_tokens.len() / dim,
            mean,
            basis: bc,
            cal_tokens,
            norm_floor,
        }
    }

    /// Upstream: `whitener.zig:177  pub fn transform`.
    pub fn transform(&self, raw: &[f32], n: usize) -> Transformed {
        assert_eq!(raw.len(), n * self.dim);
        let mut unit = vec![0f32; n * self.dim];
        let mut norms = vec![0f32; n];
        let mut spec = vec![0f32; n];

        for r in 0..n {
            let src = &raw[r * self.dim..r * self.dim + self.dim];
            let dst = &mut unit[r * self.dim..r * self.dim + self.dim];
            for ((v, m), o) in src.iter().zip(self.mean.iter()).zip(dst.iter_mut()) {
                *o = *v - *m;
            }
        }
        project_out_basis(&mut unit, n, self.dim, &self.basis, self.k_pcs);

        for r in 0..n {
            let row = &mut unit[r * self.dim..r * self.dim + self.dim];
            let nrm = quant::dot_f32(row, row).sqrt();
            norms[r] = nrm;
            let inv = 1.0 / nrm.max(1e-8);
            for v in row.iter_mut() {
                *v *= inv;
            }

            let mut max_bg: f32 = -1.0;
            for j in 0..self.n_cal {
                let bg = &self.cal_tokens[j * self.dim..j * self.dim + self.dim];
                let c = quant::dot_f32(row, bg);
                if c > max_bg {
                    max_bg = c;
                }
            }
            spec[r] = (1.0 - max_bg).clamp(0.0, 1.0);
        }
        Transformed { unit, norms, spec }
    }
}

fn project_out_basis(mat: &mut [f32], rows: usize, dim: usize, basis: &[f32], k: usize) {
    for r in 0..rows {
        let row = &mut mat[r * dim..r * dim + dim];
        for p in 0..k {
            let bp = &basis[p * dim..p * dim + dim];
            let coeff = quant::dot_f32(row, bp);
            if coeff == 0.0 {
                continue;
            }
            for (rv, bv) in row.iter_mut().zip(bp.iter()) {
                *rv -= coeff * *bv;
            }
        }
    }
}

fn dedup_vectors(
    unit_h: &[f32],
    priorities: &[f32],
    n: usize,
    dim: usize,
    max_vecs: usize,
    dedup_cos: f32,
) -> Vec<f32> {
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| {
        priorities[b]
            .partial_cmp(&priorities[a])
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    let mut chosen: Vec<f32> = Vec::new();
    let mut count: usize = 0;
    for &idx in &order {
        if count >= max_vecs {
            break;
        }
        let v = &unit_h[idx * dim..idx * dim + dim];
        let mut dup = false;
        for j in 0..count {
            if quant::dot_f32(&chosen[j * dim..j * dim + dim], v) > dedup_cos {
                dup = true;
                break;
            }
        }
        if dup {
            continue;
        }
        chosen.extend_from_slice(v);
        count += 1;
    }
    if count == 0 && n > 0 {
        let v = &unit_h[order[0] * dim..order[0] * dim + dim];
        chosen.extend_from_slice(v);
    }
    chosen
}

/// Selects high-specificity, deduplicated prototype vectors and their specificity weights.
///
/// Upstream: `whitener.zig:262  pub fn selectPrototypes`.
pub fn select_prototypes(
    tr: &Transformed,
    dim: usize,
    norm_floor: f32,
    max_protos: usize,
    min_spec: f32,
    dedup_cos: f32,
) -> Prototypes {
    let n = tr.norms.len();
    assert!(n > 0 && tr.unit.len() == n * dim);

    let mut score = vec![0f32; n];
    let mut order: Vec<usize> = (0..n).collect();
    for i in 0..n {
        score[i] = tr.norms[i] * tr.spec[i].powf(1.4);
        order[i] = i;
    }
    order.sort_by(|&a, &b| {
        score[b]
            .partial_cmp(&score[a])
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    let mut vecs: Vec<f32> = Vec::new();
    let mut weights: Vec<f32> = Vec::new();

    for &idx in &order {
        if weights.len() >= max_protos {
            break;
        }
        if tr.spec[idx] < min_spec && weights.len() >= 6 {
            continue;
        }
        if tr.norms[idx] < norm_floor * 0.65 && weights.len() >= 6 {
            continue;
        }
        let v = &tr.unit[idx * dim..idx * dim + dim];
        let mut dup = false;
        for j in 0..weights.len() {
            if quant::dot_f32(&vecs[j * dim..j * dim + dim], v) > dedup_cos {
                dup = true;
                break;
            }
        }
        if dup {
            continue;
        }
        vecs.extend_from_slice(v);
        weights.push(tr.spec[idx]);
    }
    if weights.is_empty() {
        let best = order[0];
        let v = &tr.unit[best * dim..best * dim + dim];
        vecs.extend_from_slice(v);
        weights.push(tr.spec[best].max(0.25));
    }
    let count = weights.len();
    Prototypes {
        vecs,
        weights,
        count,
        dim,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn whitener_removes_dominant_background_direction_and_assigns_high_specificity_to_novel_vectors() {
        let dim = 32;
        let n_cal = 40;
        let mut raw = vec![0f32; n_cal * dim];
        for i in 0..n_cal {
            let row = &mut raw[i * dim..i * dim + dim];
            // Strong shared background on dims 0..3
            row[0] = 10.0 + (i % 5) as f32;
            row[1] = -8.0 + 0.3 * (i % 7) as f32;
            row[2 + (i % 4)] = 2.0;
        }
        let w = LayerWhitener::fit(&raw, n_cal, dim, 4, 64);

        // Query with an orthogonal novel direction on dim 20 -> specificity should be ~1.0!
        let mut probe = vec![0f32; 2 * dim];
        probe[0] = 11.0;
        probe[1] = -7.5;
        probe[2] = 2.0; // background-like
        probe[dim ] = 10.5;
        probe[dim + 1] = -7.5;
        probe[dim + 2] = 2.0;
        probe[dim + 20] = 5.0; // novel entity!
        let tr = w.transform(&probe, 2);
        assert!(tr.spec[0] < 0.1);
        assert!(tr.spec[1] > 0.85);
        assert!(tr.spec[1] > tr.spec[0]);
    }
}
