#![forbid(unsafe_code)]
//! REQ-REPORT-9898-PARITY: evaluate frozen heads without loading models or labels.
//! Qualification enables serde_json/float_roundtrip to retain input f64 bits.

use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, BTreeSet},
    env, fs,
    time::Instant,
};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const ARMS: [&str; 15] = [
    "localized_contrastive_energy",
    "probability_length_rich",
    "combined_rich",
    "kan_tsl_energy",
    "legacy_raw_energy",
    "length_only",
    "svgp_kan_energy",
    "energy_donor",
    "frozen_qa_localized_transfer",
    "frozen_dialogue_localized_transfer",
    "frozen_general_localized_transfer",
    "frozen_fever_localized_transfer",
    "frozen_prmbench_localized_transfer",
    "frozen_gsmplus_localized_transfer",
    "frozen_qa_combined_transfer",
];
const METHODS: [&str; 3] = [
    "scrc_hoeffding_cal150",
    "safer_clopper_pearson_cal150",
    "score_evalue_cal150",
];
const B_METHODS: [&str; 3] = ["fst_cp_cal150", "fst_cp_family_cal150", "eclosure_cal150"];
const ALPHAS: [&str; 3] = ["0.1", "0.2", "0.4"];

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
    #[serde(rename = "sparse_gp_ridge")]
    Gp {
        feature_groups: Vec<String>,
        mean: Vec<f64>,
        std: Vec<f64>,
        weights: Vec<f64>,
        bias: f64,
        inducing_points: Vec<Vec<f64>>,
        cholesky: Vec<Vec<f64>>,
    },
    #[serde(rename = "spline_ridge")]
    Kan {
        input_head: Box<Head>,
        center: f64,
        scale: f64,
        knots: Vec<f64>,
        coefficients: Vec<f64>,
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
    summary_length_tertile: String,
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

#[derive(Deserialize)]
struct Heads {
    heads: BTreeMap<String, serde_json::Value>,
    pure_heads: BTreeMap<String, serde_json::Value>,
    lane_a_policies: BTreeMap<String, serde_json::Value>,
    lane_b_policies: BTreeMap<String, serde_json::Value>,
}
#[derive(Deserialize)]
struct Features {
    splits: BTreeMap<String, Vec<FeatureRow>>,
}
#[derive(Serialize)]
struct Prediction {
    probability: f64,
    decision: String,
    selective_accept: BTreeMap<String, BTreeMap<String, bool>>,
    #[serde(flatten)]
    extra: BTreeMap<String, serde_json::Value>,
}
#[derive(Serialize)]
struct Row {
    item_id: String,
    static_role: String,
    arms: BTreeMap<String, Prediction>,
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

#[derive(Deserialize)]
struct Scrc {
    targets: BTreeMap<String, Target>,
}
#[derive(Deserialize)]
struct Target {
    #[serde(default)]
    certified: bool,
    threshold: Option<f64>,
    deploy: Option<Vec<bool>>,
}
impl Target {
    fn deploy_accept(&self, probability: f64) -> Result<bool> {
        let table = self
            .deploy
            .as_ref()
            .ok_or("missing SCoRE deployment table")?;
        ensure(table.len() == 101, "invalid SCoRE deployment table")?;
        Ok(table[((probability * 100.).ceil() as usize).min(100)])
    }

    fn accept(&self, probability: f64) -> Result<bool> {
        ensure(
            self.certified == self.threshold.is_some(),
            "invalid SCRC certificate",
        )?;
        if let Some(threshold) = self.threshold {
            ensure(
                threshold.is_finite() && (-1. ..=1.).contains(&threshold),
                "invalid SCRC threshold",
            )?;
            Ok(probability <= threshold)
        } else {
            Ok(false)
        }
    }
}
impl Calibration {
    fn decision(&self, p: f64) -> String {
        if p <= self.accept_lte {
            "accept"
        } else if p >= self.reject_gte {
            "reject"
        } else {
            "abstain"
        }
        .into()
    }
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
                total + bias
            }
            Algorithm::Kan {
                input_head,
                center,
                scale,
                knots,
                coefficients,
            } => {
                ensure(
                    scale.is_finite() && *scale > 0.,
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
                total
            }
        };
        ensure(raw.is_finite(), "nonfinite energy")?;
        Ok(raw)
    }

    fn score(&self, row: &FeatureRow, policies: &BTreeMap<String, Scrc>) -> Result<Prediction> {
        let c = self.calibration.as_ref().ok_or("missing calibration")?;
        ensure(
            c.temperature.is_finite()
                && c.temperature > 0.
                && c.accept_lte == 0.1
                && c.reject_gte == 0.9,
            "invalid calibration",
        )?;
        let logit = c.platt_slope * self.raw(row)? / c.temperature + c.platt_intercept;
        ensure(logit.is_finite(), "nonfinite calibrated energy")?;
        let probability = sigmoid(logit);
        ensure(
            (policies.len() == 3 && METHODS.iter().all(|m| policies.contains_key(*m)))
                || (policies.len() >= 2
                    && policies.len() <= 3
                    && policies.keys().all(|m| B_METHODS.contains(&m.as_str()))
                    && [B_METHODS[0], B_METHODS[2]]
                        .iter()
                        .all(|m| policies.contains_key(*m))),
            "selective policy drift",
        )?;
        let mut selective_accept = BTreeMap::new();
        for method in policies.keys() {
            let targets = &policies[method].targets;
            ensure(
                targets.len() == 3 && ALPHAS.iter().all(|a| targets.contains_key(*a)),
                "selective alpha drift",
            )?;
            let mut accepted = BTreeMap::new();
            for alpha in ALPHAS {
                accepted.insert(
                    alpha.into(),
                    if method == "score_evalue_cal150" {
                        targets[alpha].deploy_accept(probability)?
                    } else {
                        targets[alpha].accept(probability)?
                    },
                );
            }
            selective_accept.insert(method.clone(), accepted);
        }
        Ok(Prediction {
            probability,
            decision: c.decision(probability),
            selective_accept,
            extra: BTreeMap::new(),
        })
    }
}

// REQ-REPORT-9898-LANES: consume only frozen decision settings, never outcomes.
#[derive(Deserialize)]
struct Conditional {
    groups: BTreeMap<String, Target>,
}
#[derive(Deserialize)]
struct NullCalibration {
    null_scores: Vec<f64>,
    q: f64,
}
#[derive(Deserialize)]
struct ExtendedPolicy {
    cfc_pac_cal150: Conditional,
    citeguard_null_calibration: NullCalibration,
}
impl ExtendedPolicy {
    fn apply(&self, prediction: &mut Prediction, row: &FeatureRow) -> Result<()> {
        ensure(
            self.cfc_pac_cal150.groups.len() == 3
                && ["short", "medium", "long"]
                    .iter()
                    .all(|g| self.cfc_pac_cal150.groups.contains_key(*g)),
            "invalid CFC groups",
        )?;
        let group = self
            .cfc_pac_cal150
            .groups
            .get(&row.summary_length_tertile)
            .ok_or("missing CFC tertile")?;
        let null = &self.citeguard_null_calibration.null_scores;
        ensure(
            !null.is_empty() && null.iter().all(|p| p.is_finite() && (0. ..=1.).contains(p)),
            "invalid null scores",
        )?;
        prediction.extra.insert(
            "cfc_pac_accept".into(),
            group.accept(prediction.probability)?.into(),
        );
        let rank = null
            .iter()
            .filter(|p| **p <= prediction.probability)
            .count();
        prediction.extra.insert(
            "citeguard_pvalue".into(),
            ((1 + rank) as f64 / (1 + null.len()) as f64).into(),
        );
        let bounds: Vec<f64> = [-1e-12, 1e-12]
            .iter()
            .map(|offset| {
                (1 + null
                    .iter()
                    .filter(|p| **p <= prediction.probability + offset)
                    .count()) as f64
                    / (1 + null.len()) as f64
            })
            .collect();
        prediction
            .extra
            .insert("citeguard_rank_bounds".into(), serde_json::json!(bounds));
        prediction
            .extra
            .insert("citeguard_bh_accept".into(), serde_json::Value::Null);
        Ok(())
    }
}
fn bh(pvalues: &[f64], q: f64) -> Result<Vec<bool>> {
    ensure(
        !pvalues.is_empty()
            && q.is_finite()
            && q > 0.
            && q < 1.
            && pvalues
                .iter()
                .all(|p| p.is_finite() && (0. ..=1.).contains(p)),
        "invalid BH family",
    )?;
    let mut ordered = pvalues.to_vec();
    ordered.sort_by(f64::total_cmp);
    let mut threshold = None;
    for (index, p) in ordered.iter().enumerate() {
        if *p <= q * (index + 1) as f64 / ordered.len() as f64 {
            threshold = Some(*p);
        }
    }
    Ok(pvalues
        .iter()
        .map(|p| threshold.is_some_and(|t| *p <= t))
        .collect())
}

fn run(args: &[String]) -> Result<()> {
    ensure(
        args.len() == 3,
        "usage: contrastive_energy_9898 FITTED_HEADS STATIC_FEATURES OUTPUT",
    )?;
    let heads: Heads = serde_json::from_slice(&fs::read(&args[0])?)?;
    let feature_value: serde_json::Value = serde_json::from_slice(&fs::read(&args[1])?)?;
    let features: Features = serde_json::from_value(
        feature_value
            .get("static")
            .unwrap_or(&feature_value)
            .clone(),
    )?;
    let mut selected = BTreeMap::new();
    for (names, exported, policies, prefix, methods_to_select) in [
        (
            ARMS.as_slice(),
            &heads.heads,
            &heads.lane_a_policies,
            "",
            METHODS,
        ),
        (
            ARMS.as_slice(),
            &heads.pure_heads,
            &heads.lane_b_policies,
            "pure_cal150::",
            B_METHODS,
        ),
    ] {
        for arm in names {
            let policy = policies.get(*arm).ok_or("missing policies")?;
            let mut methods = BTreeMap::new();
            for method in methods_to_select {
                if !prefix.is_empty()
                    && *arm == "localized_contrastive_energy"
                    && method == B_METHODS[1]
                {
                    ensure(
                        policy.get(method).is_none(),
                        "primary family correction forbidden",
                    )?;
                    continue;
                }
                methods.insert(
                    method.into(),
                    serde_json::from_value::<Scrc>(
                        policy.get(method).ok_or("missing method")?.clone(),
                    )?,
                );
            }
            selected.insert(
                format!("{prefix}{arm}"),
                (
                    serde_json::from_value::<Head>(
                        exported.get(*arm).ok_or("missing head")?.clone(),
                    )?,
                    methods,
                    if prefix.is_empty() {
                        None
                    } else {
                        Some(serde_json::from_value::<ExtendedPolicy>(policy.clone())?)
                    },
                ),
            );
        }
    }
    let began = Instant::now();
    let mut rows = Vec::new();
    let mut ids = BTreeSet::new();
    for (role, count) in [("TRAIN450", 450), ("CAL150", 150), ("TEST300", 300)] {
        ensure(
            features.splits.get(role).ok_or("missing split")?.len() == count,
            "split count drift",
        )?;
        for item in features.splits.get(role).ok_or("missing split")? {
            ensure(
                item.static_role == role
                    && item.item_id.starts_with("halueval/summarization:")
                    && ids.insert(item.item_id.clone()),
                "identity mismatch",
            )?;
            let mut arms = BTreeMap::new();
            for (arm, (head, policies, extra)) in &selected {
                let mut prediction = head.score(item, policies)?;
                if let Some(policy) = extra {
                    policy.apply(&mut prediction, item)?;
                }
                arms.insert(arm.to_string(), prediction);
            }
            rows.push(Row {
                item_id: item.item_id.clone(),
                static_role: role.into(),
                arms,
            });
        }
    }
    for (arm, (_, _, extra)) in &selected {
        if let Some(policy) = extra {
            let pvalues: Vec<f64> = rows[600..]
                .iter()
                .map(|r| r.arms[arm].extra["citeguard_pvalue"].as_f64().unwrap())
                .collect();
            let accepted = bh(&pvalues, policy.citeguard_null_calibration.q)?;
            for (row, accept) in rows[600..].iter_mut().zip(accepted) {
                row.arms
                    .get_mut(arm)
                    .unwrap()
                    .extra
                    .insert("citeguard_bh_accept".into(), accept.into());
            }
        }
    }
    let batch_ms = began.elapsed().as_secs_f64() * 1000.;
    fs::write(&args[2], serde_json::to_vec(&rows)?)?;
    eprintln!("rust_batch_ms={batch_ms:.9}");
    Ok(())
}

fn main() -> Result<()> {
    run(&env::args().skip(1).collect::<Vec<_>>())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn policies() -> BTreeMap<String, Scrc> {
        METHODS
            .iter()
            .map(|m| {
                (
                    m.to_string(),
                    serde_json::from_value(json!({"targets":{
            "0.1":{"certified":false,"threshold":null,"deploy":vec![false;101]},
            "0.2":{"certified":true,"threshold":0.5,"deploy":vec![true;101]},
            "0.4":{"certified":true,"threshold":1.0,"deploy":vec![true;101]}}}))
                    .unwrap(),
                )
            })
            .collect()
    }

    fn linear() -> Head {
        linear_params(2.0)
    }

    fn linear_params(std: f64) -> Head {
        serde_json::from_value(json!({
            "kind":"linear", "feature_groups":["localized_contrastive_energy"],
            "mean":[1.0], "std":[std], "weights":[3.0], "bias":-0.5,
            "scrc":{"targets":{"0.1":{"certified":false,"threshold":null},
              "0.2":{"certified":false,"threshold":null},"0.4":{"certified":false,"threshold":null}}},
            "calibration":{"platt_slope":1.2,"platt_intercept":-0.2,"temperature":2.0,
                "conformal_radius":0.1,"accept_lte":0.1,"reject_gte":0.9,
                "interval_accept_upper_lt":0.5,"interval_reject_lower_gt":0.5}
        }))
        .unwrap()
    }

    #[test]
    fn spline_partition_endpoints_and_clipping() {
        // SCENARIO-REPORT-9898-PARITY: repeated knots preserve partition of unity.
        let knots = vec![
            -3., -3., -3., -3., -2.25, -1.5, -0.75, 0., 0.75, 1.5, 2.25, 3., 3., 3., 3.,
        ];
        for x in [-100., -3., -2.25, -0.7, 0., 2.25, 3., 100.] {
            let b = basis(x, &knots).unwrap();
            assert!((b.iter().sum::<f64>() - 1.0).abs() < 1e-15);
            assert!(b.iter().all(|v| *v >= 0.));
        }
        assert_eq!(basis(-100., &knots).unwrap()[0], 1.);
        assert_eq!(basis(100., &knots).unwrap()[10], 1.);
        assert!(basis(0., &[0.]).is_err());
        let mut bad = knots;
        bad[5] = -4.;
        assert!(basis(0., &bad).is_err());
    }

    #[test]
    fn standardization_calibration_and_decision_boundaries() {
        let h = linear();
        let mut r: FeatureRow = serde_json::from_value(json!({"item_id":"x",
            "static_role":"TEST300","answer_tokens":1,
            "features":{"localized_contrastive_energy":[5.]}}))
        .unwrap();
        assert_eq!(h.raw(&r).unwrap(), 5.5);
        assert!((h.score(&r, &policies()).unwrap().probability - sigmoid(3.1)).abs() < 1e-15);
        assert_eq!(sigmoid(1000.), 1.);
        assert_eq!(sigmoid(-1000.), 0.);
        for (p, expected) in [(0.1, "accept"), (0.9, "reject"), (0.5, "abstain")] {
            assert_eq!(h.calibration.as_ref().unwrap().decision(p), expected);
        }
        for threshold in [None, Some(0.1), Some(0.9)] {
            let target = Target {
                certified: threshold.is_some(),
                deploy: None,
                threshold,
            };
            assert_eq!(target.accept(0.1).unwrap(), threshold.is_some());
        }
        assert!(Target {
            certified: false,
            deploy: None,
            threshold: Some(0.5)
        }
        .accept(0.1)
        .is_err());
        assert!(Target {
            certified: true,
            deploy: None,
            threshold: Some(2.0)
        }
        .accept(0.1)
        .is_err());
        r.features.clear();
        assert!(h.raw(&r).is_err());
    }

    #[test]
    fn reject_invalid_parameters_and_schema() {
        let row: FeatureRow = serde_json::from_value(json!({"item_id":"x",
            "static_role":"TEST300","answer_tokens":1,
            "features":{"localized_contrastive_energy":[5.]}}))
        .unwrap();
        let mut h = linear_params(0.);
        assert!(h.score(&row, &policies()).is_err());
        h.calibration.as_mut().unwrap().temperature = 0.;
        assert!(h.score(&row, &policies()).is_err());
        let mut h = linear();
        h.calibration.as_mut().unwrap().platt_slope = f64::INFINITY;
        assert!(h.score(&row, &policies()).is_err());
        let h = linear();
        let mut bad = policies();
        bad.remove(METHODS[0]);
        assert!(h.score(&row, &bad).is_err());
        let mut bad = policies();
        bad.get_mut(METHODS[0]).unwrap().targets.remove("0.1");
        assert!(h.score(&row, &bad).is_err());
        assert!(serde_json::from_str::<Head>("{}").is_err());
        assert!(run(&[]).is_err());
        assert!(main().is_err());
    }

    #[test]
    fn reject_spline_shapes_and_nonfinite_energy() {
        // REQ-REPORT-9898-PARITY: bad exports must not silently produce probabilities.
        let row: FeatureRow = serde_json::from_value(json!({"item_id":"x",
            "static_role":"TEST300","answer_tokens":1,
            "features":{"localized_contrastive_energy":[5.]}}))
        .unwrap();
        let h = linear_params(1e-308);
        assert!(h.raw(&row).is_err());
        for (scale, coefficients, succeeds) in [
            (0., vec![], false),
            (1., vec![], false),
            (1., vec![0., 1., 1., 1., 1.], true),
        ] {
            let kan = Head {
                calibration: linear().calibration,
                algorithm: Algorithm::Kan {
                    input_head: Box::new(linear()),
                    center: 0.,
                    scale,
                    knots: vec![-3., -3., -3., -3., 3., 3., 3., 3.],
                    coefficients,
                },
            };
            assert_eq!(kan.raw(&row).is_ok(), succeeds);
        }
    }

    #[test]
    fn length_and_gp_whitening_shapes() {
        // REQ-REPORT-9898-PARITY: verify whitening and reject malformed new head kinds.
        let row: FeatureRow = serde_json::from_value(json!({"item_id":"x",
            "static_role":"TEST300", "features":{
                "probability_length_rich":[5.,999.],
                "localized_contrastive_energy":[5.,999.]}}))
        .unwrap();
        let mut length = json!({"kind":"length_only",
            "feature_groups":["probability_length_rich"],
            "mean":[1.],"std":[2.],"weights":[3.],"bias":-0.5});
        let head: Head = serde_json::from_value(length.clone()).unwrap();
        assert_eq!(head.raw(&row).unwrap(), 5.5);
        length["std"] = json!([0.]);
        let head: Head = serde_json::from_value(length).unwrap();
        assert!(head.raw(&row).is_err());
        let mut gp = json!({"kind":"sparse_gp_ridge",
            "feature_groups":["localized_contrastive_energy"],
            "mean":[0.,0.],"std":[1.,1.],"weights":[2.,3.],"bias":-0.5,
            "inducing_points":[[5.,999.],[5.,999.]], "cholesky":[[1.,0.],[0.5,2.]]});
        let head: Head = serde_json::from_value(gp.clone()).unwrap();
        assert_eq!(head.raw(&row).unwrap(), 2.25);
        gp["cholesky"] = json!([]);
        let head: Head = serde_json::from_value(gp).unwrap();
        assert!(head.raw(&row).is_err());
    }

    #[test]
    fn real_sealed_json_round_trip() {
        // SCENARIO-REPORT-9898-PARITY: the CLI and unit build execute identical exports.
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let load = |name: &str| -> serde_json::Value {
            serde_json::from_slice(&fs::read(root.join("results").join(name)).unwrap()).unwrap()
        };
        let producer = load("experiment_9894_v835_summ_prospective_energy.json");
        let admission = load("experiment_9893_v835_summ_admission.json");
        let directory = tempfile::tempdir().unwrap();
        let output = directory.path().join("predictions.json");
        let args = vec![
            producer["fitted_heads_reference"]["path"]
                .as_str()
                .unwrap()
                .into(),
            admission["admitted_views_reference"]["path"]
                .as_str()
                .unwrap()
                .into(),
            output.to_str().unwrap().into(),
        ];
        run(&args).unwrap();
        let first = fs::read(&output).unwrap();
        let rows: Vec<serde_json::Value> = serde_json::from_slice(&first).unwrap();
        assert_eq!(rows.len(), 900);
        run(&args).unwrap();
        assert_eq!(first, fs::read(output).unwrap());
        let original = fs::read(&args[1]).unwrap();
        // SCENARIO-REPORT-9898-PARITY: policy omissions must fail before publication.
        let mut missing: serde_json::Value =
            serde_json::from_slice(&fs::read(&args[0]).unwrap()).unwrap();
        missing["lane_a_policies"]
            .as_object_mut()
            .unwrap()
            .remove(ARMS[0]);
        let private_heads = directory.path().join("heads.json");
        fs::write(&private_heads, serde_json::to_vec(&missing).unwrap()).unwrap();
        let mut missing_args = args.clone();
        missing_args[0] = private_heads.to_str().unwrap().into();
        assert!(run(&missing_args).is_err());
        let mut malformed: serde_json::Value =
            serde_json::from_slice(&fs::read(&args[0]).unwrap()).unwrap();
        malformed["heads"][ARMS[0]]["calibration"]["temperature"] = json!(0.0);
        fs::write(&private_heads, serde_json::to_vec(&malformed).unwrap()).unwrap();
        assert!(run(&missing_args).is_err());
        let mut features: serde_json::Value = serde_json::from_slice(&original).unwrap();
        let private_features = directory.path().join("features.json");
        let mut invalid_args = args.clone();
        invalid_args[1] = private_features.to_str().unwrap().into();
        features["static"]["splits"]["TRAIN450"][0]["static_role"] = json!("TEST300");
        fs::write(&private_features, serde_json::to_vec(&features).unwrap()).unwrap();
        assert!(run(&invalid_args).is_err());
        features["static"]["splits"]["TRAIN450"] = json!([]);
        fs::write(&private_features, serde_json::to_vec(&features).unwrap()).unwrap();
        assert!(run(&invalid_args).is_err());
    }
}

#[cfg(test)]
mod malformed_export_tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn malformed_head_and_policy_decode_fail_closed() {
        // SCENARIO-REPORT-9898-PARITY: JSON type drift must fail, not emit a score.
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let producer: serde_json::Value = serde_json::from_slice(
            &fs::read(root.join("results/experiment_9894_v835_summ_prospective_energy.json"))
                .unwrap(),
        )
        .unwrap();
        let admission: serde_json::Value = serde_json::from_slice(
            &fs::read(root.join("results/experiment_9893_v835_summ_admission.json")).unwrap(),
        )
        .unwrap();
        let source =
            fs::read(producer["fitted_heads_reference"]["path"].as_str().unwrap()).unwrap();
        let directory = tempfile::tempdir().unwrap();
        let private = directory.path().join("heads.json");
        let args = vec![
            private.to_str().unwrap().into(),
            admission["admitted_views_reference"]["path"]
                .as_str()
                .unwrap()
                .into(),
            directory
                .path()
                .join("predictions.json")
                .to_str()
                .unwrap()
                .into(),
        ];
        let mut bad: serde_json::Value = serde_json::from_slice(&source).unwrap();
        bad["lane_a_policies"][ARMS[0]][METHODS[0]]["targets"]["0.1"]["certified"] = json!("bad");
        fs::write(&private, serde_json::to_vec(&bad).unwrap()).unwrap();
        assert!(run(&args).is_err());
        let mut bad: serde_json::Value = serde_json::from_slice(&source).unwrap();
        bad["heads"][ARMS[0]]["kind"] = json!("unknown");
        fs::write(&private, serde_json::to_vec(&bad).unwrap()).unwrap();
        assert!(run(&args).is_err());
        let mut bad: serde_json::Value = serde_json::from_slice(&source).unwrap();
        bad["lane_b_policies"][ARMS[0]][B_METHODS[1]] =
            bad["lane_b_policies"][ARMS[0]][B_METHODS[0]].clone();
        fs::write(&private, serde_json::to_vec(&bad).unwrap()).unwrap();
        assert!(run(&args).is_err());
        fs::write(&private, &source).unwrap();
        let feature_path = directory.path().join("malformed_features.json");
        fs::write(&feature_path, br#"{"static":{"splits":false}}"#).unwrap();
        let mut malformed_args = args.clone();
        malformed_args[1] = feature_path.to_str().unwrap().into();
        assert!(run(&malformed_args).is_err());
        let target = Target {
            certified: false,
            threshold: None,
            deploy: None,
        };
        assert!(target.deploy_accept(0.5).is_err());
        let target = Target {
            deploy: Some(vec![]),
            ..target
        };
        assert!(target.deploy_accept(0.5).is_err());
        let target = Target {
            deploy: Some((0..=100).map(|i| i == 50).collect()),
            ..target
        };
        assert!(target.deploy_accept(0.5).unwrap());
        assert!(!target.deploy_accept(0.50001).unwrap());
        assert!(!target.deploy_accept(1.0).unwrap());
    }
}

#[cfg(test)]
mod extended_policy_tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn conditional_null_ties_and_bh_boundaries() {
        // SCENARIO-REPORT-9898-BOUNDARIES: exercise active cuts absent in this cohort.
        let mut value = json!({
            "cfc_pac_cal150":{"groups":{
                "short":{"certified":true,"threshold":0.5},
                "medium":{"certified":false,"threshold":null},
                "long":{"certified":true,"threshold":1.0}}},
            "citeguard_null_calibration":{"null_scores":[0.25,0.5,0.75],"q":0.05}
        });
        let mut row: FeatureRow = serde_json::from_value(json!({
            "item_id":"x","static_role":"TEST300","summary_length_tertile":"short",
            "features":{}}))
        .unwrap();
        let mut prediction = Prediction {
            probability: 0.5,
            decision: "abstain".into(),
            selective_accept: BTreeMap::new(),
            extra: BTreeMap::new(),
        };
        let policy: ExtendedPolicy = serde_json::from_value(value.clone()).unwrap();
        policy.apply(&mut prediction, &row).unwrap();
        assert_eq!(prediction.extra["cfc_pac_accept"], json!(true));
        assert_eq!(prediction.extra["citeguard_pvalue"], json!(0.75));
        assert_eq!(
            prediction.extra["citeguard_rank_bounds"],
            json!([0.5, 0.75])
        );
        row.summary_length_tertile = "other".into();
        assert!(policy.apply(&mut prediction, &row).is_err());
        row.summary_length_tertile = "medium".into();
        policy.apply(&mut prediction, &row).unwrap();
        assert_eq!(prediction.extra["cfc_pac_accept"], json!(false));
        value["citeguard_null_calibration"]["null_scores"] = json!([]);
        let bad: ExtendedPolicy = serde_json::from_value(value.clone()).unwrap();
        assert!(bad.apply(&mut prediction, &row).is_err());
        value["cfc_pac_cal150"]["groups"] = json!({});
        let bad: ExtendedPolicy = serde_json::from_value(value).unwrap();
        assert!(bad.apply(&mut prediction, &row).is_err());
        assert_eq!(
            bh(&[0.001, 0.01, 0.9], 0.05).unwrap(),
            vec![true, true, false]
        );
        assert_eq!(bh(&[0.8, 0.9], 0.05).unwrap(), vec![false, false]);
        assert_eq!(bh(&[0.025, 0.05], 0.05).unwrap(), vec![true, true]);
        assert!(bh(&[], 0.05).is_err());
        assert!(bh(&[f64::NAN], 0.05).is_err());
        assert!(bh(&[0.5], 1.).is_err());
    }
}
