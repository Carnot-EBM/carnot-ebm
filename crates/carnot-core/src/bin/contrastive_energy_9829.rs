#![forbid(unsafe_code)]
//! REQ-REPORT-9829-PARITY: evaluate frozen heads without loading models or labels.
//! Qualification enables serde_json/float_roundtrip to retain input f64 bits.

use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, BTreeSet},
    env, fs,
    time::Instant,
};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const ARMS: [&str; 4] = [
    "localized_contrastive_energy",
    "kan_tsl_energy",
    "frozen_dialogue_localized_transfer",
    "frozen_general_localized_transfer",
];
const METHODS: [&str; 3] = [
    "scrc_hoeffding_cal150",
    "safer_clopper_pearson_cal150",
    "score_evalue_cal150",
];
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
        mean: Vec<f64>,
        std: Vec<f64>,
        weights: Vec<f64>,
        bias: f64,
    },
    #[serde(rename = "kan_tsl_energy")]
    Kan {
        input_head: Box<Head>,
        center: f64,
        scale: f64,
        knots: Vec<f64>,
        coefficients: Vec<f64>,
        training_temperature: f64,
        degree: usize,
        extrapolation: String,
    },
}

#[derive(Deserialize)]
struct Calibration {
    platt_slope: f64,
    platt_intercept: f64,
    temperature: f64,
    accept_lte: f64,
    reject_gte: f64,
}

#[derive(Deserialize)]
struct FeatureRow {
    item_id: String,
    static_role: String,
    features: BTreeMap<String, Vec<f64>>,
}

#[derive(Deserialize)]
struct Heads {
    heads: BTreeMap<String, serde_json::Value>,
    selective_policies: BTreeMap<String, BTreeMap<String, Scrc>>,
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
}
#[derive(Serialize)]
struct Row {
    item_id: String,
    static_role: String,
    arms: BTreeMap<String, Prediction>,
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
    certified: bool,
    threshold: Option<f64>,
}
impl Target {
    fn accept(&self, probability: f64) -> Result<bool> {
        ensure(
            self.certified == self.threshold.is_some(),
            "invalid SCRC certificate",
        )?;
        if let Some(threshold) = self.threshold {
            ensure(
                threshold.is_finite() && (0. ..=1.).contains(&threshold),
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
                mean,
                std,
                weights,
                bias,
            } => {
                let mut x: Vec<f64> = Vec::new();
                for group in feature_groups {
                    x.extend(row.features.get(group).ok_or("missing feature group")?);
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
            Algorithm::Kan {
                input_head,
                center,
                scale,
                knots,
                coefficients,
                training_temperature,
                degree,
                extrapolation,
            } => {
                ensure(
                    *scale > 0.
                        && *training_temperature > 0.
                        && *degree == 3
                        && extrapolation == "clip",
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

    fn score(&self, row: &FeatureRow, policies: &BTreeMap<String, Scrc>) -> Result<Prediction> {
        let c = self.calibration.as_ref().ok_or("missing calibration")?;
        ensure(
            c.temperature > 0. && c.accept_lte == 0.1 && c.reject_gte == 0.9,
            "invalid calibration",
        )?;
        let logit = c.platt_slope * self.raw(row)? / c.temperature + c.platt_intercept;
        ensure(logit.is_finite(), "nonfinite calibrated energy")?;
        let probability = sigmoid(logit);
        ensure(
            policies.len() == METHODS.len() && METHODS.iter().all(|m| policies.contains_key(*m)),
            "selective policy drift",
        )?;
        let mut selective_accept = BTreeMap::new();
        for method in METHODS {
            let targets = &policies[method].targets;
            ensure(
                targets.len() == 3 && ALPHAS.iter().all(|a| targets.contains_key(*a)),
                "selective alpha drift",
            )?;
            let mut accepted = BTreeMap::new();
            for alpha in ALPHAS {
                accepted.insert(alpha.into(), targets[alpha].accept(probability)?);
            }
            selective_accept.insert(method.into(), accepted);
        }
        Ok(Prediction {
            probability,
            decision: c.decision(probability),
            selective_accept,
        })
    }
}

fn run(args: &[String]) -> Result<()> {
    ensure(
        args.len() == 3,
        "usage: contrastive_energy_9829 FITTED_HEADS STATIC_FEATURES OUTPUT",
    )?;
    let heads: Heads = serde_json::from_slice(&fs::read(&args[0])?)?;
    let features: Features = serde_json::from_slice(&fs::read(&args[1])?)?;
    let mut selected = BTreeMap::new();
    for arm in ARMS {
        selected.insert(
            arm,
            serde_json::from_value::<Head>(heads.heads.get(arm).ok_or("missing head")?.clone())?,
        );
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
                    && item.item_id.starts_with("halueval/qa:")
                    && ids.insert(item.item_id.clone()),
                "identity mismatch",
            )?;
            let mut arms = BTreeMap::new();
            for (arm, head) in &selected {
                arms.insert(
                    arm.to_string(),
                    head.score(
                        item,
                        heads
                            .selective_policies
                            .get(*arm)
                            .ok_or("missing policies")?,
                    )?,
                );
            }
            rows.push(Row {
                item_id: item.item_id.clone(),
                static_role: role.into(),
                arms,
            });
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
            "0.1":{"certified":false,"threshold":null},
            "0.2":{"certified":true,"threshold":0.5},
            "0.4":{"certified":true,"threshold":1.0}}}))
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
        // SCENARIO-REPORT-9829-PARITY: repeated knots preserve partition of unity.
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
                threshold,
            };
            assert_eq!(target.accept(0.1).unwrap(), threshold.is_some());
        }
        assert!(Target {
            certified: false,
            threshold: Some(0.5)
        }
        .accept(0.1)
        .is_err());
        assert!(Target {
            certified: true,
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
        // REQ-REPORT-9829-PARITY: bad exports must not silently produce probabilities.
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
                    training_temperature: 1.,
                    degree: 3,
                    extrapolation: "clip".into(),
                },
            };
            assert_eq!(kan.raw(&row).is_ok(), succeeds);
        }
    }

    #[test]
    fn real_sealed_json_round_trip() {
        // SCENARIO-REPORT-9829-PARITY: the CLI and unit build execute identical exports.
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let load = |name: &str| -> serde_json::Value {
            serde_json::from_slice(&fs::read(root.join("results").join(name)).unwrap()).unwrap()
        };
        let producer = load("experiment_9825_v830_qa_prospective_energy.json");
        let admission = load("experiment_9823_v830_qa_admission.json");
        let directory = tempfile::tempdir().unwrap();
        let output = directory.path().join("predictions.json");
        let args = vec![
            producer["fitted_heads_reference"]["path"]
                .as_str()
                .unwrap()
                .into(),
            admission["static_feature_view_reference"]["path"]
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
        // SCENARIO-REPORT-9829-PARITY: policy omissions must fail before publication.
        let mut missing: serde_json::Value =
            serde_json::from_slice(&fs::read(&args[0]).unwrap()).unwrap();
        missing["selective_policies"]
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
        features["splits"]["TRAIN450"][0]["static_role"] = json!("TEST300");
        fs::write(&private_features, serde_json::to_vec(&features).unwrap()).unwrap();
        assert!(run(&invalid_args).is_err());
        features["splits"]["TRAIN450"] = json!([]);
        fs::write(&private_features, serde_json::to_vec(&features).unwrap()).unwrap();
        assert!(run(&invalid_args).is_err());
    }
}
