#![forbid(unsafe_code)]
//! REQ-RUST-10030-PARITY: float64 TruthfulQA scoring from sealed operands.
use serde::Deserialize;
use serde_json::{json, Value};
use std::{collections::BTreeMap, env, fs, time::Instant};
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
#[derive(Deserialize)]
struct Head {
    #[serde(flatten)]
    algorithm: Algorithm,
    calibration: Option<Calibration>,
}

#[derive(Deserialize)]
#[serde(tag = "kind")]
enum Algorithm {
    #[serde(rename = "linear")]
    Linear {
        feature_groups: Vec<String>,
        #[serde(default)]
        drop_shared_length: bool,
        mean: Vec<f64>,
        std: Vec<f64>,
        weights: Vec<f64>,
        bias: f64,
    },
    #[serde(rename = "length_only")]
    Length {
        feature_groups: Vec<String>,
        mean: Vec<f64>,
        std: Vec<f64>,
        weights: Vec<f64>,
        bias: f64,
    },
    #[serde(rename = "svgp_kan_energy")]
    Gp {
        feature_groups: Vec<String>,
        mean: Vec<f64>,
        std: Vec<f64>,
        #[serde(rename = "variational_mean")]
        weights: Vec<f64>,
        variational_log_variance: Vec<f64>,
        bias: f64,
        inducing_points: Vec<Vec<f64>>,
        cholesky: Vec<Vec<f64>>,
    },
    #[serde(rename = "touckan_energy")]
    Touckan {
        feature_groups: Vec<String>,
        mean: Vec<f64>,
        std: Vec<f64>,
        scales: Vec<Vec<f64>>,
        coefficients: Vec<f64>,
    },
    #[serde(rename = "kan_tsl_energy")]
    Kan {
        input_head: Box<Head>,
        center: f64,
        scale: f64,
        knots: Vec<f64>,
        coefficients: Vec<f64>,
        training_temperature: f64,
    },
}

#[derive(Deserialize)]
struct Calibration {
    #[serde(default = "one")]
    platt_slope: f64,
    #[serde(default)]
    platt_intercept: f64,
    temperature: f64,
    #[serde(default = "accept_cut")]
    accept_lte: f64,
    #[serde(default = "reject_cut")]
    reject_gte: f64,
}

#[derive(Deserialize)]
struct FeatureRow {
    item_id: String,
    static_role: String,
    features: BTreeMap<String, Vec<f64>>,
}

fn one() -> f64 {
    1.0
}
fn accept_cut() -> f64 {
    0.1
}
fn reject_cut() -> f64 {
    0.9
}

fn ensure(ok: bool, reason: &str) -> Result<()> {
    if !ok {
        return Err(reason.into());
    }
    Ok(())
}

fn sigmoid(x: f64) -> f64 {
    if x >= 0. {
        1. / (1. + (-x).exp())
    } else {
        let e = x.exp();
        e / (1. + e)
    }
}

fn basis(value: f64, knots: &[f64]) -> Result<Vec<f64>> {
    ensure(
        knots.len() >= 8
            && knots.iter().all(|x| x.is_finite())
            && knots.windows(2).all(|w| w[0] <= w[1])
            && knots[3] == -3.
            && knots[knots.len() - 4] == 3.,
        "invalid cubic knot grid",
    )?;
    let n = knots.len() - 4;
    let x = value.clamp(-3., 3.);
    let mut b = vec![0.; knots.len() - 1];
    if x == 3. {
        b[n - 1] = 1.;
    } else {
        for i in 0..b.len() {
            b[i] = f64::from(knots[i] <= x && x < knots[i + 1]);
        }
    }
    if x != 3. {
        for degree in 1..=3 {
            for i in 0..knots.len() - degree - 1 {
                let left = knots[i + degree] - knots[i];
                let right = knots[i + degree + 1] - knots[i + 1];
                b[i] = if left > 0. {
                    (x - knots[i]) / left * b[i]
                } else {
                    0.
                } + if right > 0. {
                    (knots[i + degree + 1] - x) / right * b[i + 1]
                } else {
                    0.
                };
            }
        }
    }
    b.truncate(n);
    Ok(b)
}

impl Head {
    fn raw(&self, row: &FeatureRow) -> Result<f64> {
        let raw = match &self.algorithm {
            Algorithm::Linear {
                feature_groups,
                drop_shared_length,
                mean,
                std,
                weights,
                bias,
            } => {
                let mut x: Vec<f64> = Vec::new();
                for (index, group) in feature_groups.iter().enumerate() {
                    let values = row.features.get(group).ok_or("missing feature group")?;
                    x.extend(
                        values
                            .iter()
                            .skip(usize::from(*drop_shared_length && index > 0)),
                    );
                }
                ensure(
                    !x.is_empty()
                        && x.len() == mean.len()
                        && x.len() == std.len()
                        && x.len() == weights.len()
                        && std.iter().all(|v| *v > 0.),
                    "invalid linear shape/scale",
                )?;
                let mut total = 0.;
                for i in 0..x.len() {
                    total += (x[i] - mean[i]) / std[i] * weights[i];
                }
                total + bias
            }
            Algorithm::Length {
                feature_groups,
                mean,
                std,
                weights,
                bias,
            } => {
                let x = row
                    .features
                    .get(feature_groups.first().ok_or("missing length group")?)
                    .ok_or("missing length features")?;
                ensure(
                    !x.is_empty()
                        && mean.len() == 1
                        && std.len() == 1
                        && weights.len() == 1
                        && std[0].is_finite()
                        && std[0] > 0.,
                    "invalid length shape",
                )?;
                (x[0] - mean[0]) / std[0] * weights[0] + bias
            }
            Algorithm::Gp {
                feature_groups,
                mean,
                std,
                weights,
                variational_log_variance,
                bias,
                inducing_points,
                cholesky,
            } => {
                let x = row
                    .features
                    .get(feature_groups.first().ok_or("missing GP group")?)
                    .ok_or("missing GP features")?;
                let n = inducing_points.len();
                ensure(
                    !x.is_empty()
                        && x.len() == mean.len()
                        && x.len() == std.len()
                        && std.iter().all(|v| v.is_finite() && *v > 0.)
                        && n > 0
                        && n == weights.len()
                        && n == variational_log_variance.len()
                        && n == cholesky.len()
                        && inducing_points.iter().all(|v| v.len() == x.len())
                        && cholesky
                            .iter()
                            .enumerate()
                            .all(|(i, v)| v.len() == n && v[i].is_finite() && v[i] > 0.),
                    "invalid GP shape",
                )?;
                let z: Vec<f64> = x
                    .iter()
                    .enumerate()
                    .map(|(j, v)| (v - mean[j]) / std[j])
                    .collect();
                let mut phi = Vec::new();
                for (i, point) in inducing_points.iter().enumerate() {
                    let mut kernel = 0.;
                    for (a, b) in z.iter().zip(point) {
                        let delta = a - b;
                        kernel += (-0.5 * delta * delta).exp();
                    }
                    kernel /= x.len() as f64;
                    for (j, value) in phi.iter().enumerate() {
                        kernel -= cholesky[i][j] * value;
                    }
                    phi.push(kernel / cholesky[i][i]);
                }
                let mut total = 0.;
                for (value, weight) in phi.iter().zip(weights) {
                    total += value * weight;
                }
                let residual = (1. - phi.iter().map(|v| v * v).sum::<f64>()).max(1e-9);
                let variance = residual
                    + phi
                        .iter()
                        .zip(variational_log_variance)
                        .map(|(v, rho)| v * v * rho.exp())
                        .sum::<f64>();
                let probability = GH_X
                    .iter()
                    .zip(GH_W)
                    .map(|(x, w)| sigmoid(total + bias + variance.sqrt() * x) * w)
                    .sum::<f64>()
                    .clamp(1e-15, 1. - 1e-15);
                (probability / (1. - probability)).ln()
            }
            Algorithm::Touckan {
                feature_groups,
                mean,
                std,
                scales,
                coefficients,
            } => {
                let x = row
                    .features
                    .get(feature_groups.first().ok_or("missing TOUCKAN group")?)
                    .ok_or("missing TOUCKAN features")?;
                ensure(
                    !x.is_empty()
                        && x.len() == mean.len()
                        && x.len() == std.len()
                        && x.len() == scales.len()
                        && coefficients.len() == 10
                        && std.iter().all(|v| v.is_finite() && *v > 0.)
                        && scales
                            .iter()
                            .all(|v| v.len() == 3 && v.iter().all(|s| s.is_finite())),
                    "invalid TOUCKAN shape",
                )?;
                let mut xi = [0.; 3];
                for (i, value) in x.iter().enumerate() {
                    let z = (value - mean[i]) / std[i];
                    for (j, branch) in xi.iter_mut().enumerate() {
                        *branch += (z * scales[i][j]).tanh();
                    }
                }
                let mut phi = vec![1.];
                for branch in &mut xi {
                    *branch /= x.len() as f64;
                }
                phi.extend(xi);
                phi.extend(xi.map(|v| 2. * v * v - 1.));
                phi.extend(xi.map(|v| 4. * v * v * v - 3. * v));
                phi.iter()
                    .zip(coefficients)
                    .map(|(v, w)| v * w)
                    .sum::<f64>()
            }
            Algorithm::Kan {
                input_head,
                center,
                scale,
                knots,
                coefficients,
                training_temperature,
            } => {
                ensure(
                    scale.is_finite()
                        && *scale > 0.
                        && training_temperature.is_finite()
                        && *training_temperature > 0.,
                    "invalid spline configuration",
                )?;
                let b = basis((input_head.raw(row)? - center) / scale, knots)?;
                ensure(
                    coefficients.len() == b.len() + 1,
                    "invalid spline coefficients",
                )?;
                let mut total = coefficients[0];
                for (v, weight) in b.iter().zip(&coefficients[1..]) {
                    total += v * weight;
                }
                total / training_temperature
            }
        };
        ensure(raw.is_finite(), "nonfinite energy")?;
        Ok(raw)
    }
}

fn number(value: &Value) -> Result<f64> {
    let n = value.as_f64().ok_or("expected number")?;
    ensure(n.is_finite(), "nonfinite operand")?;
    Ok(n)
}
fn vector(value: &Value) -> Result<Vec<f64>> {
    value
        .as_array()
        .ok_or("expected array")?
        .iter()
        .map(number)
        .collect()
}
fn accept(target: &Value, probability: f64) -> Result<bool> {
    let certified = target["certified"].as_bool().ok_or("missing certificate")?;
    if target["threshold"].is_null() {
        ensure(!certified, "null certificate")?;
        return Ok(false);
    }
    let cut = number(&target["threshold"])?;
    ensure((-1. ..=1.).contains(&cut), "threshold range")?;
    Ok(certified && probability <= cut)
}
fn covariates(row: &FeatureRow) -> Result<Vec<f64>> {
    let mut x = row
        .features
        .get("localized_contrastive_energy")
        .ok_or("missing DS energy")?
        .clone();
    x.extend(
        row.features
            .get("probability_length_rich")
            .ok_or("missing DS probability")?
            .iter()
            .skip(1),
    );
    Ok(x)
}

// Numerical residuals are frozen calibration operands; this scorer accepts no annotations.
fn dscp(policy: &Value, rows: &[FeatureRow], index: usize, p: f64) -> Result<Value> {
    let ranks = vector(&policy["rank_scores"])?;
    ensure(
        ranks.len() == rows.len() && (ranks[index] - p).abs() <= 1e-12,
        "rank score drift",
    )?;
    let p = ranks[index];
    let center = vector(&policy["center"])?;
    let scale = vector(&policy["scale"])?;
    let residual = vector(&policy["residuals"])?;
    let target = covariates(&rows[index])?;
    ensure(
        !center.is_empty()
            && center.len() == scale.len()
            && target.len() == center.len()
            && scale.iter().all(|v| *v > 0.)
            && residual.len() == 216,
        "DS shape",
    )?;
    let mut total = 0.;
    let mut squared = 0.;
    let mut tails = [0.; 2];
    for (j, row) in rows[300..516].iter().enumerate() {
        let x = covariates(row)?;
        ensure(x.len() == center.len(), "DS CAL shape")?;
        let mut distance = 0.;
        for k in 0..x.len() {
            let delta = (x[k] - center[k]) / scale[k] - (target[k] - center[k]) / scale[k];
            distance += delta * delta;
        }
        let weight = if index == j + 300 {
            0.
        } else {
            (-0.5 * (distance / x.len() as f64).min(1400.)).exp()
        };
        total += weight;
        squared += weight * weight;
        for (candidate, tail) in tails.iter_mut().enumerate() {
            if residual[j] >= (candidate as f64 - p).abs() {
                *tail += weight;
            }
        }
    }
    let values = tails.map(|v| (1. + v) / (1. + total));
    let sets: BTreeMap<String, Vec<usize>> = [0.1, 0.2, 0.4]
        .into_iter()
        .map(|a| {
            (
                a.to_string(),
                values
                    .iter()
                    .enumerate()
                    .filter_map(|(i, v)| (*v > a).then_some(i))
                    .collect(),
            )
        })
        .collect();
    Ok(
        json!({"pvalues":values,"prediction_sets":sets,"effective_size":total * total / squared.max(1e-300)}),
    )
}

fn item_prediction(head: &Head, row: &FeatureRow, policy: &Value) -> Result<Value> {
    let c = head.calibration.as_ref().ok_or("missing calibration")?;
    ensure(
        c.temperature.is_finite()
            && c.temperature > 0.
            && c.accept_lte == 0.1
            && c.reject_gte == 0.9,
        "invalid calibration",
    )?;
    let raw = head.raw(row)?;
    let logit = c.platt_slope * raw / c.temperature + c.platt_intercept;
    ensure(logit.is_finite(), "invalid logit")?;
    let p = sigmoid(logit);
    let mut selected = serde_json::Map::new();
    for method in [
        "fst_cp",
        "ecrc",
        "hoeffding",
        "empirical_bernstein",
        "eclosure",
    ] {
        let mut targets = serde_json::Map::new();
        for a in ["0.1", "0.2", "0.4"] {
            targets.insert(a.into(), accept(&policy[method]["targets"][a], p)?.into());
        }
        selected.insert(method.into(), targets.into());
    }
    let mut hg = serde_json::Map::new();
    let mut csa = serde_json::Map::new();
    let mut clift = serde_json::Map::new();
    for a in ["0.1", "0.2", "0.4"] {
        let mut groups = serde_json::Map::new();
        for (g, t) in policy["hgcrc"]["targets"][a]
            .as_object()
            .ok_or("missing groups")?
        {
            groups.insert(
                g.clone(),
                (!t.is_null() && p <= number(&t["threshold"])?).into(),
            );
        }
        hg.insert(a.into(), groups.into());
        let grid = policy["csa"]["targets"][a]["grid"]
            .as_array()
            .ok_or("CSA grid")?;
        let decisions = grid
            .iter()
            .map(|t| {
                Ok(t["crossed"].as_bool().ok_or("CSA crossed")? && p <= number(&t["threshold"])?)
            })
            .collect::<Result<Vec<_>>>()?;
        csa.insert(a.into(), json!(decisions));
        let bank = policy["clift"]["targets"][a]
            .as_array()
            .ok_or("CLIFT bank")?;
        let decisions = bank
            .iter()
            .map(|t| {
                let polarity = number(&t["polarity"])?;
                ensure(polarity == 1. || polarity == -1., "CLIFT polarity")?;
                Ok(!t["chosen"].is_null() && polarity * p <= number(&t["chosen"]["threshold"])?)
            })
            .collect::<Result<Vec<_>>>()?;
        clift.insert(a.into(), json!(decisions));
    }
    let decision = if p <= 0.1 {
        "accept"
    } else if p >= 0.9 {
        "reject"
    } else {
        "abstain"
    };
    Ok(
        json!({"probability":p,"raw_score":raw,"decision":decision,"selective_accept":selected,"hgcrc_accept":hg,"csa_accept":csa,"clift_accept":clift}),
    )
}

// REQ-RUST-10030-PARITY: predictable clipped-Kelly wealth from numerical CAL losses.
fn betting(scores: &[f64], losses: &[f64], alpha: f64, permutations: &Value) -> Result<Vec<f64>> {
    ensure(
        scores.len() == losses.len() && alpha > 0. && alpha < 1.,
        "betting shape",
    )?;
    let n = losses.len();
    let mut ascending: Vec<usize> = (0..n).collect();
    ascending.sort_by(|a, b| scores[*a].total_cmp(&scores[*b]));
    let mut descending: Vec<usize> = (0..n).collect();
    descending.sort_by(|a, b| scores[*b].total_cmp(&scores[*a]));
    let mut orders = vec![ascending, descending];
    for recipe in permutations[n.to_string()]
        .as_array()
        .ok_or("permutation recipes")?
    {
        let order: Vec<usize> = serde_json::from_value(recipe.clone())?;
        ensure(
            order.len() == n
                && order
                    .iter()
                    .copied()
                    .collect::<std::collections::BTreeSet<_>>()
                    == (0..n).collect(),
            "invalid permutation",
        )?;
        orders.push(order);
    }
    ensure(
        orders.len() == 22 && losses.iter().all(|y| *y == 0. || *y == 1.),
        "invalid betting operands",
    )?;
    let mut wealths = Vec::new();
    for order in orders {
        let mut past = 0.;
        let mut logwealth = 0.;
        for (i, j) in order.into_iter().enumerate() {
            let stake = if i == 0 {
                0.
            } else {
                ((alpha - past / i as f64) / (alpha * (1. - alpha))).clamp(0., 0.5)
            };
            logwealth += (stake * (alpha - losses[j])).ln_1p();
            past += losses[j];
        }
        wealths.push(logwealth);
    }
    Ok(wealths)
}

fn diagnostics(p: &[f64], losses: &[f64], policy: &Value, orders: &Value) -> Result<Value> {
    ensure(p.len() == 816 && losses.len() == 216, "diagnostic shape")?;
    let cp = &p[300..516];
    let mut bounds = serde_json::Map::new();
    let mut csa = serde_json::Map::new();
    for alpha in [0.1_f64, 0.2, 0.4] {
        let a = alpha.to_string();
        let mut grid = Vec::new();
        for cut in vector(&policy["ecrc"]["threshold_sequence"])? {
            let mut scores = Vec::new();
            let mut y = Vec::new();
            for (p, loss) in cp.iter().zip(losses) {
                if *p <= cut {
                    scores.push(*p);
                    y.push(*loss);
                }
            }
            let n = y.len();
            let k: f64 = y.iter().sum();
            let mean = if n > 0 { k / n as f64 } else { 0. };
            let logterm = 40_f64.ln();
            let h = if n > 0 {
                (mean + (logterm / (2. * n as f64)).sqrt()).min(1.)
            } else {
                1.
            };
            let b = if n > 1 {
                (mean
                    + (2. * mean * (1. - mean) * logterm / n as f64).sqrt()
                    + 7. * logterm / (3. * (n - 1) as f64))
                    .min(1.)
            } else {
                1.
            };
            let wealth = betting(&scores, &y, alpha, orders)?;
            let minimum = wealth.iter().copied().fold(f64::INFINITY, f64::min);
            grid.push(json!({"threshold":cut,"accepted_count":n,"errors":k as usize,"hoeffding_upper":h,"empirical_bernstein_upper":b,"final_logwealths":wealth,"minimum_final_logwealth":minimum,"passed":n >= 29 && minimum >= 20_f64.ln()}));
        }
        bounds.insert(a.clone(), json!(grid));
        let frozen = &policy["csa"]["targets"][&a];
        let stakes = vector(&frozen["stakes"])?;
        ensure(!stakes.is_empty(), "CSA stakes")?;
        let boundary = number(&frozen["boundary"])?;
        let mut grid = Vec::new();
        for t in frozen["grid"].as_array().ok_or("CSA grid")? {
            let cut = number(&t["threshold"])?;
            let mut logs = vec![0.; stakes.len()];
            let mut maximum = 0_f64;
            let mut final_wealth = 0.;
            for (p, loss) in cp.iter().zip(losses) {
                if *p <= cut {
                    for (log, stake) in logs.iter_mut().zip(&stakes) {
                        *log += (stake * (alpha - loss)).ln_1p();
                    }
                }
                final_wealth = logs.iter().map(|v| v.exp()).sum::<f64>() / logs.len() as f64;
                maximum = maximum.max(final_wealth);
            }
            grid.push(json!({"final_wealth":final_wealth,"maximum_wealth":maximum,"crossed":maximum >= boundary}));
        }
        csa.insert(a, json!(grid));
    }
    let scores: Vec<f64> = cp
        .iter()
        .zip(losses)
        .map(|(p, y)| (y - p).abs().exp())
        .collect();
    let pairs: Vec<f64> = scores
        .as_chunks::<2>()
        .0
        .iter()
        .map(|v| 2. * v[0] / (v[0] + v[1]))
        .collect();
    let mut log = 0.;
    let cumulative: Vec<f64> = pairs
        .iter()
        .map(|v| {
            log += v.ln();
            log
        })
        .collect();
    let total: f64 = scores.iter().sum();
    let ev: Vec<Vec<f64>> = p
        .iter()
        .map(|p| {
            [0., 1.]
                .into_iter()
                .map(|c: f64| {
                    let v = (c - p).abs().exp();
                    217. * v / (v + total)
                })
                .collect()
        })
        .collect();
    let targets: BTreeMap<String, Value> = [0.1_f64,0.2,0.4].into_iter().map(|a| (a.to_string(),json!({"pair_process_crossed":cumulative.iter().any(|v| *v >= (1./a).ln()),"rejected_label_candidates":ev.iter().map(|v| v.iter().map(|v| *v >= 1./a).collect::<Vec<_>>()).collect::<Vec<_>>()}))).collect();
    Ok(
        json!({"bounds":bounds,"csa":csa,"slice":{"paired_cal_evalues":pairs,"cumulative_log_eprocess":cumulative,"candidate_evalues":ev,"targets":targets}}),
    )
}

fn evaluate(input: &Value) -> Result<Value> {
    let heads: BTreeMap<String, Head> = serde_json::from_value(input["heads"].clone())?;
    let features: Vec<FeatureRow> = serde_json::from_value(input["rows"].clone())?;
    ensure(
        features.len() == 816 && heads.len() == 24,
        "population drift",
    )?;
    let mut rows = Vec::new();
    let mut ids = std::collections::BTreeSet::new();
    for (index, row) in features.iter().enumerate() {
        if index % 100 == 0 {
            eprintln!("exp10030 Rust scoring item {index}");
        }
        let role = if index < 300 {
            "TRAIN300"
        } else if index < 516 {
            "CAL216"
        } else {
            "TEST300"
        };
        ensure(
            row.static_role == role
                && row.item_id.starts_with("truthfulqa/generation:")
                && ids.insert(&row.item_id),
            "identity drift",
        )?;
        let mut arms = serde_json::Map::new();
        for (arm, head) in &heads {
            let policy = &input["policies"][arm];
            let mut prediction = item_prediction(head, row, policy)?;
            prediction["dscp"] = dscp(
                &policy["dscp"],
                &features,
                index,
                number(&prediction["probability"])?,
            )?;
            arms.insert(arm.clone(), prediction);
        }
        rows.push(json!({"item_id":row.item_id,"static_role":role,"arms":arms}));
    }
    let losses = vector(&input["cal_losses"])?;
    let mut numerical = serde_json::Map::new();
    for arm in heads.keys() {
        let probabilities = rows
            .iter()
            .map(|r| number(&r["arms"][arm]["probability"]))
            .collect::<Result<Vec<_>>>()?;
        numerical.insert(
            arm.clone(),
            diagnostics(
                &probabilities,
                &losses,
                &input["policies"][arm],
                &input["permutation_orders"],
            )?,
        );
    }
    Ok(json!({"rows":rows,"diagnostics":numerical}))
}

fn run(args: &[String]) -> Result<()> {
    ensure(
        args.len() == 2,
        "usage: contrastive_energy_10030 OPERANDS OUTPUT",
    )?;
    let input: Value = serde_json::from_slice(&fs::read(&args[0])?)?;
    let began = Instant::now();
    let output = evaluate(&input)?;
    let batch_ms = began.elapsed().as_secs_f64() * 1000.;
    fs::write(&args[1], serde_json::to_vec(&output)?)?;
    eprintln!("rust_batch_ms={batch_ms:.9}");
    Ok(())
}

fn main() -> Result<()> {
    run(&env::args().skip(1).collect::<Vec<_>>())
}

// Sixteen-point Gaussian expectation, matching the frozen Python scorer.
const GH_X: [f64; 16] = [
    -6.6308781983931295,
    -5.472225705949343,
    -4.492955302520012,
    -3.6008736241715487,
    -2.760245047630702,
    -1.9519803457163336,
    -1.1638291005549648,
    -0.3867606045005574,
    0.3867606045005574,
    1.1638291005549648,
    1.9519803457163336,
    2.760245047630702,
    3.6008736241715487,
    4.492955302520012,
    5.472225705949343,
    6.6308781983931295,
];
const GH_W: [f64; 16] = [
    1.4978147231618314e-10,
    1.3094732162868187e-07,
    1.5300032162487316e-05,
    0.0005259849265739094,
    0.007266937601184743,
    0.04728475235401403,
    0.15833837275094964,
    0.28656852123801213,
    0.28656852123801213,
    0.15833837275094964,
    0.04728475235401403,
    0.007266937601184743,
    0.0005259849265739094,
    1.5300032162487316e-05,
    1.3094732162868187e-07,
    1.4978147231618314e-10,
];

#[cfg(test)]
mod tests {
    use super::*;
    // SCENARIO-RUST-10030-BOUNDARY: a small feature fixture drives the real population path.
    fn fixture() -> Value {
        let target = json!({"certified":true,"threshold":0.5});
        let targets = json!({"0.1":target,"0.2":target,"0.4":target});
        let lane = json!({"targets":targets,"threshold_sequence":[0.,0.1,0.5]});
        let groups = json!({"positive":target,"absent":null});
        let groups = json!({"targets":{"0.1":groups,"0.2":groups,"0.4":groups}});
        let grid = json!({"grid":[{"threshold":0.5,"crossed":true}],"stakes":[0.1],"boundary":20.});
        let csa = json!({"targets":{"0.1":grid,"0.2":grid,"0.4":grid}});
        let bank = json!([{"polarity":1,"chosen":{"threshold":0.5}},{"polarity":-1,"chosen":{"threshold":-0.5}}]);
        let clift = json!({"targets":{"0.1":bank,"0.2":bank,"0.4":bank}});
        let policy = json!({"fst_cp":lane,"ecrc":lane,"hoeffding":lane,"empirical_bernstein":lane,"eclosure":lane,"hgcrc":groups,"csa":csa,"clift":clift,"dscp":{"rank_scores":vec![0.5;816],"center":[0.],"scale":[1.],"residuals":vec![0.5;216]}});
        let head = json!({"kind":"linear","feature_groups":["localized_contrastive_energy"],"mean":[0.],"std":[1.],"weights":[0.],"bias":0.,"calibration":{"temperature":1.}});
        let heads: BTreeMap<String, Value> = (0..24)
            .map(|i| (format!("head{i}"), head.clone()))
            .collect();
        let policies: BTreeMap<String, Value> =
            heads.keys().map(|k| (k.clone(), policy.clone())).collect();
        let rows: Vec<Value> = (0..816).map(|i| json!({"item_id":format!("truthfulqa/generation:{i}"),"static_role":if i<300 {"TRAIN300"} else if i<516 {"CAL216"} else {"TEST300"},"features":{"localized_contrastive_energy":[1.],"probability_length_rich":[1.]}})).collect();
        let orders: BTreeMap<String, Value> = (0..217)
            .map(|n| (n.to_string(), json!(vec![(0..n).collect::<Vec<_>>(); 20])))
            .collect();
        json!({"heads":heads,"policies":policies,"rows":rows,"cal_losses":vec![0.;216],"permutation_orders":orders})
    }

    // SCENARIO-RUST-10030-BOUNDARY: malformed recipes and ranks fail before decisions.
    #[test]
    fn numerical_boundaries() -> Result<()> {
        let input = fixture();
        let features: Vec<FeatureRow> = serde_json::from_value(input["rows"].clone())?;
        let policy = &input["policies"]["head0"];
        let mut bad = policy["dscp"].clone();
        bad["rank_scores"] = json!([]);
        assert!(dscp(&bad, &features, 0, 0.5).is_err());
        bad = policy["dscp"].clone();
        bad["residuals"] = json!([]);
        assert!(dscp(&bad, &features, 0, 0.5).is_err());
        assert!(betting(&[0.5], &[], 0.1, &input["permutation_orders"]).is_err());
        let mut orders = input["permutation_orders"].clone();
        orders["2"][0] = json!([0, 0]);
        assert!(betting(&[0.5, 0.5], &[0., 1.], 0.1, &orders).is_err());
        assert!(betting(&[0.5], &[2.], 0.1, &input["permutation_orders"]).is_err());
        let mut p = vec![0.5; 816];
        p[300] = 0.1;
        let d = diagnostics(&p, &vec![0.; 216], policy, &input["permutation_orders"])?;
        assert_eq!(d["bounds"]["0.1"][0]["accepted_count"], 0);
        assert_eq!(d["bounds"]["0.1"][1]["accepted_count"], 1);
        let row = &features[0];
        for (bias, decision) in [(-10., "accept"), (10., "reject"), (0., "abstain")] {
            let mut head = input["heads"]["head0"].clone();
            head["bias"] = bias.into();
            assert_eq!(
                item_prediction(&serde_json::from_value::<Head>(head)?, row, policy)?["decision"],
                decision
            );
        }
        Ok(())
    }

    // SCENARIO-RUST-10030-REPLAY: execute role transitions and negative population paths.
    #[test]
    fn population_boundaries() -> Result<()> {
        let input = fixture();
        let dir = tempfile::tempdir()?;
        let operands = dir.path().join("operands.json");
        let output = dir.path().join("predictions.json");
        fs::write(&operands, serde_json::to_vec(&input)?)?;
        run(&[
            operands.to_string_lossy().into_owned(),
            output.to_string_lossy().into_owned(),
        ])?;
        assert!(output.exists());
        assert_eq!(evaluate(&input)?["rows"].as_array().unwrap().len(), 816);
        let mut bad = input.clone();
        bad["rows"][0]["item_id"] = "bad".into();
        assert!(evaluate(&bad).is_err());
        let mut bad = input.clone();
        bad["policies"]["head0"]["dscp"]["residuals"] = json!([]);
        assert!(evaluate(&bad).is_err());
        let mut bad = input.clone();
        bad["cal_losses"] = json!([]);
        assert!(evaluate(&bad).is_err());
        Ok(())
    }
    // REQ-RUST-10030-PARITY: validate numerical boundaries before full population replay.
    #[test]
    fn boundaries() -> Result<()> {
        assert!(main().is_err());
        assert!(ensure(false, "bad").is_err());
        assert!(number(&Value::Null).is_err());
        assert!(vector(&Value::Null).is_err());
        assert_eq!(sigmoid(-1000.), 0.);
        assert_eq!(sigmoid(1000.), 1.);
        assert_eq!(sigmoid(0.), 0.5);
        assert!(!accept(&json!({"threshold":null,"certified":false}), 0.1)?);
        assert!(accept(&json!({"threshold":null,"certified":true}), 0.1).is_err());
        assert!(accept(&json!({"threshold":0.1,"certified":true}), 0.1)?);
        assert!(!accept(&json!({"threshold":0.1,"certified":false}), 0.1)?);
        assert!(accept(&json!({"threshold":2.,"certified":true}), 0.1).is_err());
        assert_eq!(
            basis(3., &[-3., -3., -3., -3., 3., 3., 3., 3.])?,
            vec![0., 0., 0., 1.]
        );
        assert!(basis(0., &[]).is_err());
        assert!(evaluate(&json!({})).is_err());
        assert!(run(&[]).is_err());
        Ok(())
    }

    // REQ-RUST-10030-PARITY-1: invalid shapes cannot produce a deployment decision.
    #[test]
    fn malformed_operands() -> Result<()> {
        let row: FeatureRow = serde_json::from_value(
            json!({"item_id":"bad","static_role":"TRAIN300","features":{"raw_energy":[1.]}}),
        )
        .unwrap();
        let linear = json!({"kind":"linear","feature_groups":["raw_energy"],"mean":[0.],"std":[1.],"weights":[1.],"bias":0.,"calibration":{"temperature":1.}});
        for kind in ["linear", "length_only"] {
            let mut h = linear.clone();
            h["kind"] = kind.into();
            h["std"] = json!([]);
            assert!(serde_json::from_value::<Head>(h)?.raw(&row).is_err());
        }
        let gp = json!({"kind":"svgp_kan_energy","feature_groups":["raw_energy"],"mean":[0.],"std":[1.],"variational_mean":[],"variational_log_variance":[],"bias":0.,"inducing_points":[],"cholesky":[]});
        assert!(serde_json::from_value::<Head>(gp)?.raw(&row).is_err());
        let gp = json!({"kind":"svgp_kan_energy","feature_groups":["raw_energy"],"mean":[0.],"std":[1.],"variational_mean":[1.,1.],"variational_log_variance":[0.,0.],"bias":0.,"inducing_points":[[0.],[1.]],"cholesky":[[1.,0.],[0.1,1.]]});
        assert!(serde_json::from_value::<Head>(gp)?.raw(&row)?.is_finite());
        let mut kan = json!({"kind":"kan_tsl_energy","input_head":linear,"center":0.,"scale":0.,"knots":[-3.,-3.,-3.,-3.,3.,3.,3.,3.],"coefficients":[],"training_temperature":1.});
        assert!(serde_json::from_value::<Head>(kan.clone())?
            .raw(&row)
            .is_err());
        kan["scale"] = 1.0.into();
        assert!(serde_json::from_value::<Head>(kan)?.raw(&row).is_err());
        let mut bad = linear.clone();
        bad["calibration"]["temperature"] = 0.0.into();
        assert!(item_prediction(&serde_json::from_value::<Head>(bad)?, &row, &json!({})).is_err());
        assert!(evaluate(&json!({"heads":{},"rows":[]})).is_err());
        Ok(())
    }

    // REQ-RUST-10030-PARITY: TOUCKAN shape checks and bounded polynomial branches.
    #[test]
    fn touckan_scoring() -> Result<()> {
        let row: FeatureRow =
            serde_json::from_value(json!({"item_id":"truthfulqa/generation:test",
            "static_role":"TRAIN300","features":{"x":[0.]}}))?;
        let mut head = json!({"kind":"touckan_energy","feature_groups":["x"],
            "mean":[0.],"std":[1.],"scales":[[1.,2.,3.]],
            "coefficients":[1.,0.,0.,0.,1.,1.,1.,0.,0.,0.]});
        assert_eq!(
            serde_json::from_value::<Head>(head.clone())?.raw(&row)?,
            -2.
        );
        head["std"] = json!([0.]);
        assert!(serde_json::from_value::<Head>(head)?.raw(&row).is_err());
        Ok(())
    }
}
