#![forbid(unsafe_code)]
//! REQ-REPORT-9924-PARITY: float64 item and answer-token scoring from sealed operands.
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
    #[serde(default)]
    answer_length_tertile: String,
    #[serde(deserialize_with = "feature_vectors")]
    features: BTreeMap<String, Vec<f64>>,
}

fn feature_vectors<'de, D>(
    deserializer: D,
) -> std::result::Result<BTreeMap<String, Vec<f64>>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let mut values = BTreeMap::<String, serde_json::Value>::deserialize(deserializer)?;
    values.retain(|key, _| {
        [
            "localized_contrastive_energy",
            "probability_length_rich",
            "raw_energy",
        ]
        .contains(&key.as_str())
    });
    serde_json::from_value(serde_json::to_value(values).map_err(serde::de::Error::custom)?)
        .map_err(serde::de::Error::custom)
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
fn tail(null: &[f64], values: &[f64]) -> Result<Vec<f64>> {
    ensure(
        !null.is_empty() && null.iter().chain(values).all(|v| v.is_finite()),
        "invalid ranks",
    )?;
    Ok(values
        .iter()
        .map(|v| (1 + null.iter().filter(|n| **n >= *v).count()) as f64 / (1 + null.len()) as f64)
        .collect())
}

fn window_tail(null: &[f64], score: f64) -> Result<f64> {
    let closest = null
        .iter()
        .min_by(|a, b| (**a - score).abs().total_cmp(&(**b - score).abs()))
        .ok_or("empty window null")?;
    let score = if (*closest - score).abs() <= 1e-12 {
        *closest
    } else {
        score
    };
    Ok(tail(null, &[score])?[0])
}
fn bh(values: &[f64], q: f64) -> Result<Vec<bool>> {
    ensure(
        !values.is_empty()
            && q > 0.
            && q < 1.
            && values
                .iter()
                .all(|p| p.is_finite() && (0. ..=1.).contains(p)),
        "invalid BH family",
    )?;
    let mut ordered = values.to_vec();
    ordered.sort_by(f64::total_cmp);
    let mut cut = None;
    for (i, p) in ordered.iter().enumerate() {
        if *p <= q * (i + 1) as f64 / ordered.len() as f64 {
            cut = Some(*p);
        }
    }
    Ok(values
        .iter()
        .map(|p| cut.is_some_and(|c| *p <= c))
        .collect())
}
fn corrections(values: &[f64]) -> Result<Value> {
    let harmonic: f64 = (1..=values.len()).map(|i| 1. / i as f64).sum();
    Ok(json!({"bh":bh(values, 0.05)?, "by":bh(values, 0.05 / harmonic)?}))
}

// REQ-REPORT-9924-PARITY: fixed e-values keep each declared family separate.
fn ebh(values: &[f64]) -> Result<Vec<bool>> {
    ensure(
        !values.is_empty() && values.iter().all(|v| v.is_finite() && *v >= 0.),
        "invalid e-family",
    )?;
    let mut ordered = values.to_vec();
    ordered.sort_by(|a, b| b.total_cmp(a));
    let mut cut = None;
    for (i, value) in ordered.iter().enumerate() {
        if *value >= values.len() as f64 / (0.05 * (i + 1) as f64) {
            cut = Some(*value);
        }
    }
    Ok(values
        .iter()
        .map(|v| cut.is_some_and(|c| *v >= c))
        .collect())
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
    let grid = vector(&policy["score_grid"])?;
    let closest = grid
        .iter()
        .min_by(|a, b| (**a - p).abs().total_cmp(&(**b - p).abs()))
        .ok_or("DS grid")?;
    let p = if (*closest - p).abs() <= 1e-12 {
        *closest
    } else {
        p
    };
    let center = vector(&policy["center"])?;
    let scale = vector(&policy["scale"])?;
    let residual = vector(&policy["residuals"])?;
    let target = covariates(&rows[index])?;
    ensure(
        !center.is_empty()
            && center.len() == scale.len()
            && target.len() == center.len()
            && scale.iter().all(|v| *v > 0.)
            && residual.len() == 240,
        "DS shape",
    )?;
    let mut total = 0.;
    let mut squared = 0.;
    let mut tails = [0.; 2];
    for (j, row) in rows[360..600].iter().enumerate() {
        let x = covariates(row)?;
        ensure(x.len() == center.len(), "DS CAL shape")?;
        let mut distance = 0.;
        for k in 0..x.len() {
            let delta = (x[k] - center[k]) / scale[k] - (target[k] - center[k]) / scale[k];
            distance += delta * delta;
        }
        let weight = if index == j + 360 {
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
    let set: Vec<usize> = values
        .iter()
        .enumerate()
        .filter_map(|(i, v)| (*v > 0.1).then_some(i))
        .collect();
    Ok(
        json!({"pvalues":values,"prediction_set":set,"effective_size":total * total / squared.max(1e-300)}),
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
    let logit = c.platt_slope * head.raw(row)? / c.temperature + c.platt_intercept;
    ensure(logit.is_finite(), "invalid logit")?;
    let p = sigmoid(logit);
    let mut selected = serde_json::Map::new();
    for method in [
        "SCRC_hoeffding",
        "SAFER_clopper_pearson",
        "SCoRE_betting_evalues",
        "fst_cp",
        "eclosure",
    ] {
        let mut targets = serde_json::Map::new();
        for alpha in ["0.1", "0.2", "0.4"] {
            targets.insert(alpha.into(), accept(&policy[method][alpha], p)?.into());
        }
        selected.insert(method.into(), targets.into());
    }
    let decision = if p <= c.accept_lte {
        "accept"
    } else if p >= c.reject_gte {
        "reject"
    } else {
        "abstain"
    };
    Ok(
        json!({"probability":p, "decision":decision, "selective_accept":selected,
        "cfc_pac_accept":accept(&policy["cfc_pac"][&row.answer_length_tertile], p)?,
        "citeguard_pvalue":tail(&vector(&policy["null_scores"])?, &[p])?[0]}),
    )
}
fn token_prediction(head: &Value, trace: &Value, policy: &Value) -> Result<Value> {
    let fields = head["features"].as_array().ok_or("missing token fields")?;
    let mean = vector(&head["mean"])?;
    let std = vector(&head["std"])?;
    let weights = vector(&head["weights"])?;
    ensure(
        !fields.is_empty()
            && fields.len() == mean.len()
            && mean.len() == std.len()
            && std.len() == weights.len()
            && std.iter().all(|v| *v > 0.),
        "token shape",
    )?;
    let columns: Vec<Vec<f64>> = fields
        .iter()
        .map(|f| vector(&trace[f.as_str().ok_or("invalid field")?]))
        .collect::<Result<_>>()?;
    let n = trace["answer_byte_offsets"]
        .as_array()
        .ok_or("missing offsets")?
        .len();
    ensure(
        n > 0 && columns.iter().all(|c| c.len() == n),
        "token alignment",
    )?;
    let mut probability = Vec::new();
    for (i, _) in columns[0].iter().enumerate() {
        let mut sum = 0.;
        for j in 0..fields.len() {
            sum += (columns[j][i] - mean[j]) / std[j] * weights[j];
        }
        probability.push(sigmoid(sum + number(&head["bias"])?));
    }
    let null = vector(&policy["null_context_maxima"])?;
    let pooled = vector(&policy["pooled_null"])?;
    let window_null = vector(&policy["window_null"])?;
    let mut windows = Vec::new();
    for start in (0..n).step_by(8) {
        let end = (start + 8).min(n);
        let score = probability[start..end].iter().sum::<f64>() / (end - start) as f64;
        let wp = window_tail(&window_null, score)?;
        windows.push(
            json!({"start":start,"end":end,"score":score,"pvalue":tail(&null, &[score])?[0],
            "start_byte":trace["answer_byte_offsets"][start][0],
            "end_byte":trace["answer_byte_offsets"][end-1][1],
            "pooled_pvalue":wp,"evalue":0.5 / wp.sqrt()}),
        );
    }
    Ok(
        json!({"probability":probability,"pvalues":tail(&null, &probability)?,
        "pooled_token_pvalues_diagnostic":tail(&pooled, &probability)?,"windows":windows}),
    )
}

fn evaluate(input: &Value) -> Result<Value> {
    let heads: BTreeMap<String, Head> = serde_json::from_value(input["heads"].clone())?;
    let features: Vec<FeatureRow> = serde_json::from_value(input["rows"].clone())?;
    let traces = input["traces"].as_array().ok_or("missing traces")?;
    ensure(
        features.len() == 900 && traces.len() == 900 && heads.len() == 17,
        "population drift",
    )?;
    let mut rows = Vec::new();
    let mut token_rows = Vec::new();
    let mut ids = std::collections::BTreeSet::new();
    for (index, (row, trace)) in features.iter().zip(traces).enumerate() {
        if index % 100 == 0 {
            eprintln!("exp9924 Rust scoring item {index}");
        }
        let role = if index < 360 {
            "TRAIN360"
        } else if index < 600 {
            "CAL240"
        } else {
            "TEST300"
        };
        ensure(
            row.static_role == role
                && row.item_id.starts_with("lettucedetect-tool-output:")
                && ids.insert(&row.item_id)
                && trace["item_id"] == row.item_id,
            "identity drift",
        )?;
        let mut arms = serde_json::Map::new();
        for (arm, head) in &heads {
            let mut prediction = item_prediction(head, row, &input["policies"][arm])?;
            prediction["dscp"] = dscp(
                &input["policies"][arm]["dscp"],
                &features,
                index,
                number(&prediction["probability"])?,
            )?;
            arms.insert(arm.clone(), prediction);
        }
        rows.push(json!({"item_id":row.item_id,"static_role":role,"arms":arms}));
        let mut token_arms = serde_json::Map::new();
        for (arm, head) in input["token_heads"]
            .as_object()
            .ok_or("missing token heads")?
        {
            token_arms.insert(
                arm.clone(),
                token_prediction(head, trace, &input["token_policies"][arm])?,
            );
        }
        ensure(token_arms.len() == 4, "token head drift")?;
        token_rows.push(json!({"item_id":row.item_id,"static_role":role,"answer_byte_offsets":trace["answer_byte_offsets"],"arms":token_arms}));
    }
    let mut correction = serde_json::Map::new();
    for arm in heads.keys() {
        let p: Vec<f64> = rows[600..]
            .iter()
            .map(|r| number(&r["arms"][arm]["citeguard_pvalue"]))
            .collect::<Result<_>>()?;
        let c = corrections(&p)?;
        correction.insert(
            arm.clone(),
            json!({"citeguard_bh":c["bh"],"citeguard_by":c["by"]}),
        );
    }
    for arm in input["token_heads"]
        .as_object()
        .ok_or("token heads")?
        .keys()
    {
        let mut p = Vec::new();
        let mut w = Vec::new();
        for row in &token_rows[600..] {
            p.extend(vector(&row["arms"][arm]["pvalues"])?);
            for window in row["arms"][arm]["windows"].as_array().ok_or("windows")? {
                w.push(number(&window["pvalue"])?);
            }
        }
        let tc = corrections(&p)?;
        let wc = corrections(&w)?;
        let mut pooled = Vec::new();
        let mut evalues = Vec::new();
        let mut documents = Vec::new();
        for row in &token_rows {
            let windows = row["arms"][arm]["windows"]
                .as_array()
                .ok_or("window family")?;
            let wp: Vec<f64> = windows
                .iter()
                .map(|w| number(&w["pooled_pvalue"]))
                .collect::<Result<_>>()?;
            let ev: Vec<f64> = windows
                .iter()
                .map(|w| number(&w["evalue"]))
                .collect::<Result<_>>()?;
            documents.push(json!({"bh":bh(&wp,0.05)?,"ebh":ebh(&ev)?}));
            if row["static_role"] == "TEST300" {
                pooled.extend(wp);
                evalues.extend(ev);
            }
        }
        correction.insert(arm.clone(),json!({"token_bh":tc["bh"],"token_by":tc["by"],"window_bh":wc["bh"],"window_by":wc["by"],
            "pooled_window_bh":bh(&pooled,0.05)?,"pooled_window_ebh":ebh(&evalues)?,"within_document":documents}));
    }
    Ok(json!({"rows":rows,"token_rows":token_rows,"corrections":correction}))
}
fn run(args: &[String]) -> Result<()> {
    ensure(
        args.len() == 2,
        "usage: contrastive_energy_9924 OPERANDS OUTPUT",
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

#[cfg(test)]
mod tests {
    use super::*;
    // SCENARIO-REPORT-9924-BOUNDARIES: exercise native validation and inclusive cuts.
    #[test]
    fn boundaries() -> Result<()> {
        assert_eq!(ebh(&[0., 1.])?, vec![false, false]);
        assert_eq!(ebh(&[100., 50.])?, vec![true, true]);
        assert!(ebh(&[]).is_err());
        assert_eq!(window_tail(&[0.5, 0.75], 0.5 + 5e-13)?, 1.0);
        assert!(ensure(false, "bad").is_err());
        assert!(number(&Value::Null).is_err());
        assert!(vector(&json!(null)).is_err());
        assert_eq!(sigmoid(-1000.), 0.);
        assert_eq!(sigmoid(1000.), 1.);
        assert_eq!(sigmoid(0.), 0.5);
        assert_eq!(bh(&[0.025, 0.05], 0.05)?, vec![true, true]);
        assert_eq!(bh(&[0.8, 0.9], 0.05)?, vec![false, false]);
        assert!(bh(&[], 0.05).is_err());
        assert_eq!(
            tail(&[0.1, 0.3], &[0., 0.1, 0.2, 0.3, 1.])?,
            vec![1., 1., 2. / 3., 2. / 3., 1. / 3.]
        );
        assert!(tail(&[], &[0.1]).is_err());
        assert!(!accept(&json!({"threshold":null,"certified":false}), 0.1)?);
        assert!(accept(&json!({"threshold":null,"certified":true}), 0.1).is_err());
        assert!(!accept(&json!({"threshold":0.1,"certified":false}), 0.1)?);
        assert!(accept(&json!({"threshold":0.1,"certified":true}), 0.1)?);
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
mod validation_tests {
    use super::*;
    // REQ-REPORT-9924-CUSTODY: malformed arrays and population seals fail closed.
    #[test]
    fn malformed_operands() -> Result<()> {
        let row: FeatureRow = serde_json::from_value(
            json!({"item_id":"bad","static_role":"TRAIN360","features":{"raw_energy":[1.]}}),
        )
        .unwrap();
        let linear = json!({"kind":"linear","feature_groups":["raw_energy"],"mean":[0.],"std":[1.],"weights":[1.],"bias":0.,"calibration":{"temperature":1.}});
        for kind in ["linear", "length_only"] {
            let mut value = linear.clone();
            value["kind"] = kind.into();
            value["std"] = json!([]);
            assert!(serde_json::from_value::<Head>(value)?.raw(&row).is_err());
        }
        let gp = json!({"kind":"svgp_kan_energy","feature_groups":["raw_energy"],"mean":[0.],"std":[1.],"variational_mean":[],"variational_log_variance":[],"bias":0.,"inducing_points":[],"cholesky":[]});
        assert!(serde_json::from_value::<Head>(gp)?.raw(&row).is_err());
        let mut spline = json!({"kind":"kan_tsl_energy","input_head":linear,"center":0.,"scale":0.,"knots":[-3.,-3.,-3.,-3.,3.,3.,3.,3.],"coefficients":[],"training_temperature":1.});
        assert!(serde_json::from_value::<Head>(spline.clone())?
            .raw(&row)
            .is_err());
        spline["scale"] = 1.0.into();
        assert!(serde_json::from_value::<Head>(spline)?.raw(&row).is_err());
        let mut bad = linear.clone();
        bad["calibration"]["temperature"] = 0.0.into();
        assert!(item_prediction(&serde_json::from_value::<Head>(bad)?, &row, &json!({})).is_err());
        let mut token = json!({"features":[],"mean":[],"std":[],"weights":[],"bias":0.});
        assert!(token_prediction(&token, &json!({}), &json!({})).is_err());
        token = json!({"features":["f"],"mean":[0.],"std":[1.],"weights":[1.],"bias":0.});
        assert!(token_prediction(
            &token,
            &json!({"f":[],"answer_byte_offsets":[]}),
            &json!({})
        )
        .is_err());
        assert!(evaluate(&json!({"heads":{},"rows":[],"traces":[]})).is_err());
        let heads: BTreeMap<String, Value> = (0..17)
            .map(|i| (format!("head{i}"), linear.clone()))
            .collect();
        let rows = vec![
            json!({"item_id":"bad","static_role":"TRAIN360","features":{"raw_energy":[1.]}});
            900
        ];
        assert!(evaluate(
            &json!({"heads":heads,"rows":rows,"traces":vec![json!({"item_id":"bad"});900]})
        )
        .is_err());
        Ok(())
    }
}

#[cfg(test)]
mod scoring_tests {
    use super::*;
    // REQ-REPORT-9924-PARITY: exercise complete deployment paths in the unit binary.
    #[test]
    fn complete_scoring() {
        let linear = json!({"kind":"linear","feature_groups":["raw_energy"],"mean":[0.],"std":[1.],"weights":[1.],"bias":0.,"calibration":{"temperature":1.}});
        let row: FeatureRow = serde_json::from_value(json!({"item_id":"lettucedetect-tool-output:unit","static_role":"TRAIN360","features":{"raw_energy":[1.]}})).unwrap();
        let length = json!({"kind":"length_only","feature_groups":["raw_energy"],"mean":[0.],"std":[1.],"weights":[1.],"bias":0.});
        assert_eq!(
            serde_json::from_value::<Head>(length)
                .unwrap()
                .raw(&row)
                .unwrap(),
            1.
        );
        let gp = json!({"kind":"svgp_kan_energy","feature_groups":["raw_energy"],"mean":[0.],"std":[1.],"variational_mean":[1.,1.],"variational_log_variance":[0.,0.],"bias":0.,"inducing_points":[[0.],[1.]],"cholesky":[[1.,0.],[0.1,1.]]});
        assert!(serde_json::from_value::<Head>(gp)
            .unwrap()
            .raw(&row)
            .unwrap()
            .is_finite());
        let spline = json!({"kind":"kan_tsl_energy","input_head":linear,"center":0.,"scale":1.,"knots":[-3.,-3.,-3.,-3.,3.,3.,3.,3.],"coefficients":[0.,1.,1.,1.,1.],"training_temperature":0.5});
        assert_eq!(
            serde_json::from_value::<Head>(spline)
                .unwrap()
                .raw(&row)
                .unwrap(),
            2.
        );
        let target = json!({"certified":true,"threshold":0.5});
        let targets = json!({"0.1":target,"0.2":target,"0.4":target});
        let policy = json!({"SCRC_hoeffding":targets,"SAFER_clopper_pearson":targets,"SCoRE_betting_evalues":targets,"fst_cp":targets,"eclosure":targets,"cfc_pac":{"short":target},"dscp":{"center":[0.],"scale":[1.],"residuals":vec![0.5;240],"score_grid":[0.5]},"null_scores":[0.25,0.5,0.75]});
        let row: FeatureRow = serde_json::from_value(json!({"item_id":"lettucedetect-tool-output:unit","static_role":"TRAIN360","answer_length_tertile":"short","features":{"raw_energy":[1.]}})).unwrap();
        for (bias, expected) in [(-10., "accept"), (10., "reject")] {
            let mut head = linear.clone();
            head["bias"] = bias.into();
            assert_eq!(
                item_prediction(
                    &serde_json::from_value::<Head>(head).unwrap(),
                    &row,
                    &policy
                )
                .unwrap()["decision"],
                expected
            );
        }
        let token = json!({"features":["f"],"mean":[0.],"std":[1.],"weights":[1.],"bias":0.});
        let token_policy = json!({"null_context_maxima":[0.25,0.5,0.75],"pooled_null":[0.25,0.5,0.75],"window_null":[0.25,0.5,0.75]});
        let heads: BTreeMap<String, Value> = (0..17)
            .map(|i| (format!("head{i}"), linear.clone()))
            .collect();
        let policies: BTreeMap<String, Value> =
            heads.keys().map(|k| (k.clone(), policy.clone())).collect();
        let token_heads: BTreeMap<String, Value> = (0..4)
            .map(|i| (format!("token{i}"), token.clone()))
            .collect();
        let token_policies: BTreeMap<String, Value> = token_heads
            .keys()
            .map(|k| (k.clone(), token_policy.clone()))
            .collect();
        let mut rows = Vec::new();
        let mut traces = Vec::new();
        for i in 0..900 {
            let role = if i < 360 {
                "TRAIN360"
            } else if i < 600 {
                "CAL240"
            } else {
                "TEST300"
            };
            let id = format!("lettucedetect-tool-output:unit:{i}");
            rows.push(json!({"item_id":id,"static_role":role,"answer_length_tertile":"short","features":{"raw_energy":[1.],"localized_contrastive_energy":[1.],"probability_length_rich":[1.]}}));
            traces.push(json!({"item_id":id,"f":[1.],"answer_byte_offsets":[[0,1]]}));
        }
        let input = json!({"heads":heads,"policies":policies,"rows":rows,"traces":traces,"token_heads":token_heads,"token_policies":token_policies});
        let mut malformed = input.clone();
        malformed["policies"]["head0"]["dscp"]["residuals"] = json!([]);
        assert!(evaluate(&malformed).is_err());
        let features: Vec<FeatureRow> = serde_json::from_value(input["rows"].clone()).unwrap();
        let mut tied = policy["dscp"].clone();
        tied["score_grid"] = json!([0.5, 0.75]);
        assert_eq!(
            dscp(&tied, &features, 0, 0.5 + 5e-13).unwrap()["pvalues"],
            json!([1., 1.])
        );
        let output = evaluate(&input).unwrap();
        assert_eq!(output["rows"].as_array().unwrap().len(), 900);
    }
}
