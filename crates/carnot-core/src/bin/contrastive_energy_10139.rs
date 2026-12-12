#![forbid(unsafe_code)]
#![deny(
    clippy::indexing_slicing,
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic
)]
//! REQ-V853-MMLU-RUST-2: use checked float64 operations for frozen parity.

#[cfg(test)]
mod tests {
    use super::*;

    // SCENARIO-V853-MMLU-RUST-2: malformed operands return checked errors.
    #[test]
    fn checked_inputs() -> Result<()> {
        assert!(at::<f64>(&[], 0).is_err());
        assert!(finite(f64::NAN).is_err());
        assert!(number(&json!("bad")).is_err());
        assert!(field(&json!({}), "missing").is_err());
        assert!(array(&json!({})).is_err());
        assert!(add(usize::MAX, 1).is_err());
        assert!(raw(&json!({"kind":"bad"}), &json!({}), 0).is_err());
        assert!(permutation(&[0, 0], 2).is_err());
        assert!(evaluate(&json!({})).is_err());
        assert!(quantile(&[]).is_err());
        assert!(proxy(&[], &[0.], &json!({})).is_err());
        Ok(())
    }

    // SCENARIO-V853-MMLU-RUST-3: equal ULP values keep stable order.
    #[test]
    fn boundaries() -> Result<()> {
        assert_eq!(cp_upper(0, 0)?, Value::Null);
        assert_eq!(cp_upper(3, 3)?, json!(1.));
        assert!(cp_upper(4, 3).is_err());
        assert_eq!(sigmoid(0.)?, 0.5);
        assert!(sigmoid(-1000.)? < 1e-100);
        assert!(sigmoid(f64::INFINITY).is_err());
        assert_eq!(pairwise_sum(&[1.; 240])?, 240.);
        assert_eq!(pairwise_sum(&[])?, 0.);
        assert!(pairwise_sum(&[f64::NAN]).is_err());
        assert_eq!(quantile(&[0.5; 240])?, 0.5);
        assert!(selected(0.5, Some(0.5)));
        assert!(!selected(f64::from_bits(0.5_f64.to_bits() + 1), Some(0.5)));
        Ok(())
    }
}
use serde_json::{json, Map, Value};
use std::{collections::BTreeSet, env, fs, time::Instant};
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn ensure(ok: bool, reason: &str) -> Result<()> {
    if !ok {
        return Err(reason.into());
    }
    Ok(())
}
fn at<T>(values: &[T], index: usize) -> Result<&T> {
    values.get(index).ok_or_else(|| "index out of range".into())
}
fn add(a: usize, b: usize) -> Result<usize> {
    a.checked_add(b).ok_or_else(|| "index overflow".into())
}
fn field<'a>(value: &'a Value, key: &str) -> Result<&'a Value> {
    value
        .get(key)
        .ok_or_else(|| format!("missing field {key}").into())
}
fn array(value: &Value) -> Result<&Vec<Value>> {
    value.as_array().ok_or_else(|| "expected array".into())
}
fn finite(value: f64) -> Result<f64> {
    ensure(value.is_finite(), "nonfinite value")?;
    Ok(value)
}
fn number(value: &Value) -> Result<f64> {
    finite(value.as_f64().ok_or("expected number")?)
}
fn num(value: &Value, key: &str) -> Result<f64> {
    number(field(value, key)?)
}
fn integer(value: &Value) -> Result<usize> {
    Ok(usize::try_from(
        value.as_u64().ok_or("expected nonnegative integer")?,
    )?)
}
fn numbers(value: &Value) -> Result<Vec<f64>> {
    array(value)?.iter().map(number).collect()
}
fn integers(value: &Value) -> Result<Vec<usize>> {
    array(value)?.iter().map(integer).collect()
}
fn sigmoid(x: f64) -> Result<f64> {
    finite(x)?;
    finite(if x >= 0. {
        1. / (1. + (-x).exp())
    } else {
        let e = x.exp();
        e / (1. + e)
    })
}
fn permutation(order: &[usize], n: usize) -> Result<()> {
    ensure(
        order.len() == n
            && order.iter().all(|i| *i < n)
            && order.iter().copied().collect::<BTreeSet<_>>().len() == n,
        "invalid permutation",
    )
}

fn features(head: &Value, row: &Value, length: bool) -> Result<Vec<f64>> {
    let mut x = Vec::new();
    let groups = array(field(head, "feature_groups")?)?;
    ensure(!groups.is_empty(), "empty groups")?;
    for (i, group) in groups.iter().enumerate() {
        let key = group.as_str().ok_or("invalid feature group")?;
        let values = numbers(field(field(row, "features")?, key)?)?;
        let skip = usize::from(
            i > 0 && head.get("drop_shared_length").and_then(Value::as_bool) == Some(true),
        );
        x.extend(values.into_iter().skip(skip));
    }
    if length {
        x.truncate(1);
    }
    let mean = numbers(field(head, "mean")?)?;
    let std = numbers(field(head, "std")?)?;
    ensure(
        !x.is_empty()
            && x.len() == mean.len()
            && x.len() == std.len()
            && std.iter().all(|v| *v > 0.),
        "feature shape or scale",
    )?;
    x.iter()
        .zip(mean)
        .zip(std)
        .map(|((v, m), s)| finite((v - m) / s))
        .collect()
}

fn raw(head: &Value, row: &Value, depth: usize) -> Result<f64> {
    ensure(depth < 32, "head depth")?;
    let kind = field(head, "kind")?.as_str().ok_or("invalid head kind")?;
    let score = match kind {
        "linear" | "length_only" => {
            let z = features(head, row, kind == "length_only")?;
            let weights = numbers(field(head, "weights")?)?;
            ensure(z.len() == weights.len(), "linear shape")?;
            let mut sum = 0.;
            for (v, w) in z.iter().zip(weights) {
                sum = finite(sum + finite(v * w)?)?;
            }
            sum + num(head, "bias")?
        }
        "touckan_energy" => {
            let z = features(head, row, false)?;
            let scales = array(field(head, "scales")?)?;
            ensure(scales.len() == z.len(), "TOUCKAN shape")?;
            let mut xi = [0.; 3];
            for (v, scale) in z.iter().zip(scales) {
                let s = numbers(scale)?;
                ensure(s.len() == 3, "TOUCKAN branches")?;
                for (branch, weight) in xi.iter_mut().zip(s) {
                    *branch += finite(v * weight)?.tanh();
                }
            }
            for v in &mut xi {
                *v /= z.len() as f64;
            }
            let mut phi = vec![1.];
            phi.extend(xi);
            phi.extend(xi.map(|v| 2. * v * v - 1.));
            phi.extend(xi.map(|v| 4. * v * v * v - 3. * v));
            let coefficients = numbers(field(head, "coefficients")?)?;
            ensure(coefficients.len() == phi.len(), "TOUCKAN coefficients")?;
            phi.iter()
                .zip(coefficients)
                .map(|(v, w)| v * w)
                .sum::<f64>()
        }
        _ => return Err("unknown head kind".into()),
    };
    finite(score)
}

fn cp_upper(k: usize, n: usize) -> Result<Value> {
    cp_upper_delta(k, n, 0.05)
}
fn cp_upper_delta(k: usize, n: usize, delta: f64) -> Result<Value> {
    ensure(k <= n && n <= 240, "binomial counts")?;
    if n == 0 {
        return Ok(Value::Null);
    }
    if k == n {
        return Ok(json!(1.));
    }
    let (mut lo, mut hi) = (0_f64, 1_f64);
    for _ in 0..80 {
        let p = (lo + hi) / 2.;
        let mut logterm = n as f64 * (-p).ln_1p();
        let mut cdf = logterm.exp();
        for i in 1..=k {
            logterm += (add(n.checked_sub(i).ok_or("binomial underflow")?, 1)? as f64).ln()
                - (i as f64).ln()
                + p.ln()
                - (-p).ln_1p();
            cdf += logterm.exp();
        }
        if cdf > delta {
            lo = p;
        } else {
            hi = p;
        }
    }
    Ok(json!(finite((lo + hi) / 2.)?))
}

fn prefix(grid: &[Value], alpha: f64, key: &str, minimum: usize) -> Result<Value> {
    let mut threshold = Value::Null;
    for row in grid {
        let bound = field(row, key)?;
        if integer(field(row, "accepted_count")?)? < minimum
            || bound.is_null()
            || number(bound)? > alpha
        {
            break;
        }
        threshold = field(row, "threshold")?.clone();
    }
    Ok(json!({"threshold":threshold,"grid":grid,"fixed_sequence":true}))
}

fn betting(p: &[f64], y: &[f64], alpha: f64, recipes: &Value) -> Result<Value> {
    ensure(p.len() == y.len(), "betting shape")?;
    let mut increasing: Vec<(usize, f64)> = p.iter().copied().enumerate().collect();
    let mut decreasing = increasing.clone();
    increasing.sort_by(|(_, a), (_, b)| a.total_cmp(b));
    decreasing.sort_by(|(_, a), (_, b)| b.total_cmp(a));
    let mut orders: Vec<Vec<usize>> = vec![
        increasing.into_iter().map(|(i, _)| i).collect(),
        decreasing.into_iter().map(|(i, _)| i).collect(),
    ];
    let frozen = array(field(field(recipes, "orders")?, &p.len().to_string())?)?;
    ensure(frozen.len() == 20, "betting order count")?;
    for order in frozen {
        orders.push(integers(order)?);
    }
    let mut wealths = Vec::new();
    for order in orders {
        permutation(&order, p.len())?;
        let (mut prior, mut wealth) = (0., 0.);
        for (i, index) in order.iter().enumerate() {
            let loss = *at(y, *index)?;
            let stake = if i == 0 {
                0.
            } else {
                ((alpha - prior / i as f64) / (alpha * (1. - alpha))).clamp(0., 0.5)
            };
            wealth += (stake * (alpha - loss)).ln_1p();
            prior += loss;
        }
        wealths.push(finite(wealth)?);
    }
    let minimum = wealths.iter().copied().fold(f64::INFINITY, f64::min);
    Ok(
        json!({"final_logwealths":wealths,"minimum_final_logwealth":minimum,
        "passed":minimum >= 20_f64.ln(),"maximum_bet":0.5,"initial_bet":0.0,"orderings":22}),
    )
}

fn threshold(target: &Value) -> Result<Option<f64>> {
    let value = field(target, "threshold")?;
    if value.is_null() {
        Ok(None)
    } else {
        Ok(Some(number(value)?))
    }
}
fn selected(value: f64, cut: Option<f64>) -> bool {
    cut.is_some_and(|c| value <= c)
}

fn calibrate(
    p: &[f64],
    y: &[f64],
    cuts: &[f64],
    all_p: &[f64],
    recipe: &Value,
    severity: &[f64],
) -> Result<Value> {
    ensure(
        p.len() == 240
            && y.len() == 240
            && severity.len() == 240
            && p.iter().all(|v| v.is_finite() && *v >= 0. && *v <= 1.)
            && severity
                .iter()
                .zip(y)
                .all(|(s, y)| (*s == 0. || *s == 1. || *s == 2.) && (*s > 0.) == (*y > 0.))
            && !cuts.is_empty()
            && cuts.iter().all(|v| v.is_finite() && *v >= 0. && *v <= 1.)
            && cuts.windows(2).all(|w| w.first() < w.last()),
        "invalid calibration",
    )?;
    let mut sorted = p.to_vec();
    sorted.sort_by(f64::total_cmp);
    let stage_cut = *at(&sorted, 192)?;
    let rate = p.iter().filter(|v| **v <= stage_cut).count() as f64 / 240.;
    let epsilon = (40_f64.ln() / 480.).sqrt();
    let lower = (rate - epsilon).max(0.);
    let batches = array(field(recipe, "batches")?)?;
    let bootstrap = array(field(recipe, "bootstrap")?)?;
    let weights = array(field(recipe, "weights")?)?;
    let mut targets: Map<String, Value> = Map::new();
    for lane in ["fst_cp", "scrc_i", "ctrc", "bb_crc", "rbwa_crc", "ecrc"] {
        targets.insert(lane.into(), json!({}));
    }
    for alpha in [0.1_f64, 0.2, 0.4] {
        let mut grids: std::collections::BTreeMap<&str, Vec<Value>> =
            ["fst_cp", "scrc_i", "ctrc", "bb_crc", "rbwa_crc", "ecrc"]
                .into_iter()
                .map(|k| (k, Vec::new()))
                .collect();
        for cut in cuts {
            let mut accepted_p = Vec::new();
            let mut accepted_y = Vec::new();
            let mut losses = Vec::new();
            let mut stage_errors = 0.;
            for (score, loss) in p.iter().zip(y) {
                let selected = score <= cut;
                if selected {
                    accepted_p.push(*score);
                    accepted_y.push(*loss);
                }
                let v = if selected { *loss } else { 0. };
                losses.push(v);
                if *score <= stage_cut {
                    stage_errors += v;
                }
            }
            let count = accepted_p.len();
            let errors = accepted_y.iter().filter(|v| **v == 1.).count();
            let base = json!({"threshold":cut,"accepted_count":count,"errors":errors});
            let mut fst = base.clone();
            fst.as_object_mut()
                .ok_or("grid object")?
                .insert("cp_upper".into(), cp_upper(errors, count)?);
            grids.get_mut("fst_cp").ok_or("grid lane")?.push(fst);
            if *cut <= stage_cut {
                let upper = if lower > 0. {
                    (stage_errors + 1.) / (241. * lower)
                } else {
                    1.
                };
                grids
                    .get_mut("scrc_i")
                    .ok_or("grid lane")?
                    .push(merge(&base, json!({"upper":upper}))?);
            }
            let mut ordered: Vec<f64> = p
                .iter()
                .zip(severity)
                .map(|(p, s)| if p <= cut { *s } else { 0. })
                .collect();
            ordered.sort_by(f64::total_cmp);
            let mut tail = 0.;
            for (i, loss) in ordered.iter().enumerate() {
                let a = (i as f64 / 240. - 0.8).max(0.) / (1. - 0.8);
                let b = (add(i, 1)? as f64 / 240. - 0.8).max(0.) / (1. - 0.8);
                tail += loss * (b - a);
            }
            grids.get_mut("ctrc").ok_or("grid lane")?.push(merge(
                &base,
                json!({"l_statistic":tail,"upper":(tail + epsilon / (1. - 0.8)).min(1.)}),
            )?);
            let (mut boot_sum, mut weight_sum) = (0., 0.);
            for (b, batch) in batches.iter().enumerate() {
                let batch = integers(batch)?;
                let values: Vec<f64> = batch
                    .iter()
                    .map(|i| at(&losses, *i).copied())
                    .collect::<Result<_>>()?;
                let draws = array(at(bootstrap, b)?)?;
                let mut sum = 0.;
                for draw in draws {
                    for index in integers(draw)? {
                        sum += at(&values, index)?;
                    }
                }
                boot_sum += sum / 320.;
                for (loss, weight) in values.iter().zip(numbers(at(weights, b)?)?) {
                    weight_sum += loss * weight;
                }
            }
            for (lane, upper) in [
                ("bb_crc", (boot_sum + 1.) / 25.),
                ("rbwa_crc", (weight_sum + 1.) / 25.),
            ] {
                grids
                    .get_mut(lane)
                    .ok_or("grid lane")?
                    .push(merge(&base, json!({"upper":finite(upper)?}))?);
            }
            let bet = betting(&accepted_p, &accepted_y, alpha, recipe)?;
            let passed = field(&bet, "passed")?.as_bool().ok_or("betting decision")?;
            grids.get_mut("ecrc").ok_or("grid lane")?.push(merge(
                &base,
                json!({"betting":bet,"upper":if passed {0.} else {1.}}),
            )?);
        }
        for (lane, grid) in grids {
            let (key, minimum) = if lane == "fst_cp" {
                ("cp_upper", 29)
            } else if lane == "ecrc" {
                ("upper", 29)
            } else {
                ("upper", 0)
            };
            targets
                .get_mut(lane)
                .and_then(Value::as_object_mut)
                .ok_or("target lane")?
                .insert(alpha.to_string(), prefix(&grid, alpha, key, minimum)?);
        }
    }
    let residuals: Vec<f64> = p.iter().zip(y).map(|(p, y)| (y - p).abs()).collect();
    let mut ordered = residuals.clone();
    ordered.sort_by(f64::total_cmp);
    let q = *at(&ordered, 216)?;
    let positives: Vec<f64> = residuals.iter().map(|r| (4. * r).exp()).collect();
    let mut factors = Vec::new();
    for pair in array(field(recipe, "pairs")?)? {
        let pair = integers(pair)?;
        let left = at(&positives, *at(&pair, 0)?)?;
        let right = at(&positives, *at(&pair, 1)?)?;
        factors.push(finite(2. * left / (left + right))?);
    }
    let logwealth: f64 = factors.iter().map(|v| v.ln()).sum();
    let total: f64 = positives.iter().sum();
    let evalues: Vec<f64> = all_p
        .iter()
        .map(|p| {
            let score = (4. * p).exp();
            241. * score / (total + score)
        })
        .collect();
    Ok(json!({
        "fst_cp":field(&Value::Object(targets.clone()), "fst_cp")?,
        "scrc_i":{"selection_threshold":stage_cut,"selection_rate":rate,"coverage_lcb":lower,
            "dkw_half_width":epsilon,"targets":targets.get("scrc_i").ok_or("SCRC targets")?},
        "ctrc":{"tail_level":0.8,"dkw_half_width":epsilon,"targets":targets.get("ctrc").ok_or("CTRC targets")?},
        "bbcrc":{"bb_crc":targets.get("bb_crc").ok_or("BB targets")?,"rbwa_crc":targets.get("rbwa_crc").ok_or("RBWA targets")?},
        "bcea":{"residual_quantile":q},"ecrc":targets.get("ecrc").ok_or("eCRC targets")?,
        "slice":{"paired_factors":factors,"paired_final_logwealth":finite(logwealth)?,"marginal_evalues":evalues}
    }))
}

fn merge(base: &Value, extra: Value) -> Result<Value> {
    let mut object = base.as_object().ok_or("merge object")?.clone();
    object.extend(extra.as_object().ok_or("merge fields")?.clone());
    Ok(Value::Object(object))
}

fn validate_recipe(recipe: &Value) -> Result<()> {
    let batches = array(field(recipe, "batches")?)?;
    let bootstrap = array(field(recipe, "bootstrap")?)?;
    let weights = array(field(recipe, "weights")?)?;
    ensure(
        batches.len() == 24 && bootstrap.len() == 24 && weights.len() == 24,
        "batch count",
    )?;
    let mut indices = Vec::new();
    for (i, batch) in batches.iter().enumerate() {
        let batch = integers(batch)?;
        ensure(batch.len() == 10, "batch size")?;
        indices.extend(batch);
        let draws = array(at(bootstrap, i)?)?;
        ensure(draws.len() == 32, "bootstrap count")?;
        for draw in draws {
            let draw = integers(draw)?;
            ensure(
                draw.len() == 10 && draw.iter().all(|v| *v < 10),
                "bootstrap index",
            )?;
        }
        let row = numbers(at(weights, i)?)?;
        ensure(
            row.len() == 10
                && row.iter().all(|v| *v > 0.)
                && (row.iter().sum::<f64>() - 1.).abs() < 1e-12,
            "batch weights",
        )?;
    }
    permutation(&indices, 240)?;
    let pairs = array(field(recipe, "pairs")?)?;
    ensure(pairs.len() == 120, "pair count")?;
    indices.clear();
    for pair in pairs {
        let pair = integers(pair)?;
        ensure(pair.len() == 2, "pair size")?;
        indices.extend(pair);
    }
    permutation(&indices, 240)
}

fn probability(head: &Value, row: &Value) -> Result<f64> {
    let cal = field(head, "calibration")?;
    let t = num(cal, "temperature")?;
    ensure(t > 0., "temperature")?;
    let slope = cal
        .get("platt_slope")
        .map(number)
        .transpose()?
        .unwrap_or(1.);
    let intercept = cal
        .get("platt_intercept")
        .map(number)
        .transpose()?
        .unwrap_or(0.);
    sigmoid(finite(slope * raw(head, row, 0)? / t + intercept)?)
}
fn conditional(rows: &[Value], p: &[f64], y: &[f64], choice: &Value) -> Result<Value> {
    ensure(
        rows.len() == p.len() && p.len() == y.len(),
        "conditional shape",
    )?;
    let mut groups = Map::new();
    for name in ["short", "medium", "long"] {
        let mut mask = Vec::new();
        for row in rows {
            mask.push(field(row, "answer_length_tertile")?.as_str() == Some(name));
        }
        let n = mask.iter().filter(|v| **v).count();
        let penalty = (120_f64.ln() / (2. * n.max(1) as f64)).sqrt();
        let cuts = numbers(field(field(choice, "cfc_thresholds")?, name)?)?;
        let mut grid = Vec::new();
        for cut in cuts {
            let mut count = 0;
            let mut errors = 0;
            for ((selected, score), loss) in mask.iter().zip(p).zip(y) {
                if *selected && *score <= cut {
                    count += 1;
                    errors += usize::from(*loss == 1.);
                }
            }
            let cp = cp_upper_delta(errors, count, 0.05 / 3.)?;
            let upper = if cp.is_null() {
                1.
            } else {
                (number(&cp)? + penalty).min(1.)
            };
            grid.push(
                json!({"threshold":cut,"accepted_count":count,"errors":errors,
                "cp_upper":cp,"upper":upper}),
            );
        }
        groups.insert(
            name.into(),
            merge(
                &prefix(&grid, 0.1, "upper", 29)?,
                json!({"support":n,"stability_penalty":penalty}),
            )?,
        );
    }
    Ok(json!({"groups":groups}))
}

fn fdr(values: &[f64], q: f64, e: bool) -> Result<Value> {
    ensure(
        !values.is_empty()
            && q.is_finite()
            && q > 0.
            && q < 1.
            && values
                .iter()
                .all(|v| v.is_finite() && *v >= 0. && (e || *v <= 1.)),
        "FDR input",
    )?;
    let m = values.len();
    let mut ordered = values.to_vec();
    ordered.sort_by(f64::total_cmp);
    if e {
        ordered.reverse();
    }
    let mut threshold = None;
    for (i, v) in ordered.iter().enumerate() {
        let rank = add(i, 1)? as f64;
        if e {
            let cut = m as f64 / (q * rank);
            if *v >= cut {
                threshold = Some(cut);
            }
        } else if *v <= q * rank / m as f64 {
            threshold = Some(*v);
        }
    }
    let indices: Vec<_> = values
        .iter()
        .enumerate()
        .filter(|(_, v)| threshold.is_some_and(|t| if e { **v >= t } else { **v <= t }))
        .map(|(i, _)| i)
        .collect();
    if e {
        Ok(
            json!({"q":q,"threshold":threshold,"rejected_indices":indices,
            "rejection_count":indices.len(),"hypothesis_count":m,
            "rule":"largest k with e_(k) >= m/(q*k)","target_certificate_claimed":false}),
        )
    } else {
        Ok(
            json!({"q":q,"threshold":threshold,"rejected_indices":indices,
            "rejection_count":indices.len(),"family_size":m,"guarantee_established":false,
            "dependence_assumptions":"Independent or PRDS null p-values; shared CAL and selected corpus do not establish this"}),
        )
    }
}

fn entropy(p: f64) -> Result<f64> {
    finite(p)?;
    let p = p.clamp(1e-15, 1. - 1e-15);
    finite(-(p * p.ln() + (1. - p) * (-p).ln_1p()))
}

fn extra(
    p: &[f64],
    y: &[f64],
    severity: &[f64],
    all_p: &[f64],
    spans: &[f64],
    choice: &Value,
) -> Result<Value> {
    ensure(
        p.len() == 240
            && y.len() == 240
            && severity.len() == 240
            && all_p.len() == 900
            && spans.len() == 900,
        "MMLU policy shape",
    )?;
    let denominator: f64 = p
        .iter()
        .zip(severity)
        .map(|(p, s)| s * (-4. * p).exp())
        .sum();
    let evalues: Vec<f64> = all_p
        .iter()
        .map(|p| {
            let weight = (-4. * p).exp();
            finite(241. * weight / (denominator + weight))
        })
        .collect::<Result<_>>()?;
    let uncertainty: Vec<f64> = p.iter().map(|p| entropy(*p)).collect::<Result<_>>()?;
    let mut score_targets = Map::new();
    let mut scope_targets = Map::new();
    let mut comp_targets = Map::new();
    let candidates = array(field(choice, "compcrc_candidates")?)?;
    ensure(!candidates.is_empty(), "empty CompCRC candidates")?;
    let cal_spans = spans.get(360..600).ok_or("CompCRC spans")?;
    for alpha in [0.1_f64, 0.2, 0.4] {
        score_targets.insert(
            alpha.to_string(),
            json!({"test_ebh":fdr(evalues.get(600..).ok_or("SCoRE TEST")?,alpha,true)?}),
        );
        let mut grid = Vec::new();
        let mut cut = None;
        for threshold in numbers(field(choice, "scope_thresholds")?)? {
            let mut count = 0;
            let mut operands = Vec::new();
            for ((u, p), y) in uncertainty.iter().zip(p).zip(y) {
                if *u <= threshold {
                    count += 1;
                }
                operands.push(
                    f64::from(*u <= threshold) * (f64::from((*p >= 0.5) != (*y == 1.)) - alpha),
                );
            }
            let linear = pairwise_sum(&operands)?;
            grid.push(json!({"threshold":threshold,"accepted_count":count,"linearized_sum":finite(linear)?}));
            if linear <= -1. {
                cut = Some(threshold);
            }
        }
        scope_targets.insert(
            alpha.to_string(),
            json!({"threshold":cut,"grid":grid,"fixed_sequence":false}),
        );
        comp_targets.insert(
            alpha.to_string(),
            comp_target(p, y, all_p, cal_spans, spans, candidates, alpha)?,
        );
    }
    Ok(
        json!({"score":{"generalized_evalues":evalues,"calibration_weighted_loss_sum":finite(denominator)?,"targets":score_targets},"scope":{"targets":scope_targets},"compcrc":{"targets":comp_targets}}),
    )
}

fn comp_target(
    p: &[f64],
    y: &[f64],
    all_p: &[f64],
    spans: &[f64],
    all_spans: &[f64],
    candidates: &[Value],
    alpha: f64,
) -> Result<Value> {
    let mut grid = Vec::new();
    let mut best = f64::INFINITY;
    let mut chosen_index = 0;
    for candidate in candidates {
        let item_cut = num(candidate, "item_cut")?;
        let entropy_cut = num(candidate, "entropy_cut")?;
        ensure(
            (0. ..=1.).contains(&item_cut) && (0. ..=1.).contains(&entropy_cut),
            "CompCRC cuts",
        )?;
        let mut correct = 0;
        let mut unresolved = 0;
        for i in 0..80 {
            let first = *at(p, i)? <= item_cut;
            let second = !first && *at(spans, i)? <= entropy_cut;
            correct += usize::from((first || second) && *at(y, i)? == 0.);
            unresolved += usize::from(!first);
        }
        let correct_rate = correct as f64 / 80.;
        let cost = 1. + 0.25 * (unresolved as f64 / 80.);
        let efficiency = cost / correct_rate.max(1e-12);
        for share in [0.25, 0.5, 0.75] {
            if efficiency < best {
                best = efficiency;
                chosen_index = grid.len();
            }
            grid.push(json!({"item_cut":item_cut,"entropy_cut":entropy_cut,"budgets":[alpha*share,alpha*(1.-share)],"selection_correct_accept_rate":correct_rate,"selection_cost_proxy":cost,"cost_efficiency_index":efficiency}));
        }
    }
    let chosen = at(&grid, chosen_index)?;
    let item_cut = num(chosen, "item_cut")?;
    let entropy_cut = num(chosen, "entropy_cut")?;
    let budgets = numbers(field(chosen, "budgets")?)?;
    let mut stages = Vec::new();
    let mut certified = true;
    let mut summed = 0.;
    let mut selection_errors = 0;
    for (index, (lo, hi)) in [(80, 160), (160, 240)].into_iter().enumerate() {
        let mut errors = 0;
        for i in lo..hi {
            let first = *at(p, i)? <= item_cut;
            let mask = if index == 0 {
                first
            } else {
                !first && *at(spans, i)? <= entropy_cut
            };
            errors += usize::from(mask && *at(y, i)? == 1.);
        }
        let corrected = (errors as f64 + 1.) / 81.;
        let budget = *at(&budgets, index)?;
        let passed = corrected <= budget;
        summed += corrected;
        certified &= passed;
        stages.push(json!({"stage":add(index,1)?,"support":80,"errors":errors,"empirical_risk":errors as f64/80.,"corrected_risk":corrected,"local_budget":budget,"passed":passed}));
    }
    for i in 0..80 {
        let first = *at(p, i)? <= item_cut;
        selection_errors +=
            usize::from((first || *at(spans, i)? <= entropy_cut) && *at(y, i)? == 1.);
    }
    let item_accepts: Vec<bool> = all_p.iter().map(|p| *p <= item_cut && certified).collect();
    let entropy_accepts: Vec<bool> = all_p
        .iter()
        .zip(all_spans)
        .map(|(p, s)| *p > item_cut && *s <= entropy_cut && certified)
        .collect();
    let accepts: Vec<bool> = item_accepts
        .iter()
        .zip(&entropy_accepts)
        .map(|(a, b)| *a || *b)
        .collect();
    Ok(
        json!({"alpha":alpha,"selected_candidate":chosen,"candidate_grid":grid,"selected_index":chosen_index,"stages":stages,"certified":certified,"summed_corrected_risk":summed,"selection_stage_error_sum":selection_errors,"selection_additive_stage_error_sum":selection_errors,"item_accepts":item_accepts,"entropy_accepts":entropy_accepts,"accepts":accepts}),
    )
}

fn pairwise_sum(values: &[f64]) -> Result<f64> {
    let n = values.len();
    if n < 8 {
        return finite(values.iter().fold(-0., |sum, v| sum + v));
    }
    if n <= 128 {
        let mut accum = [0.; 8];
        for (i, slot) in accum.iter_mut().enumerate() {
            *slot = *at(values, i)?;
        }
        let end = n - n % 8;
        for chunk in values.get(8..end).ok_or("sum chunks")?.as_chunks::<8>().0 {
            for (slot, value) in accum.iter_mut().zip(chunk) {
                *slot += value;
            }
        }
        let mut sum = ((at(&accum, 0)? + at(&accum, 1)?) + (at(&accum, 2)? + at(&accum, 3)?))
            + ((at(&accum, 4)? + at(&accum, 5)?) + (at(&accum, 6)? + at(&accum, 7)?));
        for value in values.get(end..).ok_or("sum tail")? {
            sum += value;
        }
        return finite(sum);
    }
    let half = n / 2;
    let split = half - half % 8;
    finite(
        pairwise_sum(values.get(..split).ok_or("sum left")?)?
            + pairwise_sum(values.get(split..).ok_or("sum right")?)?,
    )
}

fn quantile(values: &[f64]) -> Result<f64> {
    ensure(!values.is_empty(), "empty quantile")?;
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let rank = ((add(values.len(), 1)? as f64) * 0.9).ceil() as usize;
    at(&sorted, rank.checked_sub(1).ok_or("quantile rank")?).copied()
}

fn proxy(rows: &[Value], p: &[f64], choice: &Value) -> Result<Value> {
    ensure(rows.len() == p.len(), "proxy shape")?;
    let center = numbers(field(choice, "geometry_mean")?)?;
    let scale = numbers(field(choice, "geometry_std")?)?;
    ensure(
        !center.is_empty() && center.len() == scale.len() && scale.iter().all(|v| *v > 0.),
        "geometry scale",
    )?;
    let mut geoca = Vec::new();
    let mut tecp = Vec::new();
    let mut caelum = Vec::new();
    for (row, p) in rows.iter().zip(p) {
        let f = field(row, "features")?;
        let mut x = numbers(field(f, "fes_free_energy_proxy")?)?;
        x.extend(numbers(field(f, "rank_gap_energy")?)?);
        ensure(x.len() == center.len(), "geometry shape")?;
        let squares: Vec<f64> = x
            .iter()
            .zip(&center)
            .zip(&scale)
            .map(|((x, m), s)| ((x - m) / s).powi(2))
            .collect();
        let distance = (pairwise_sum(&squares)? / squares.len() as f64).sqrt();
        let clipped = p.clamp(1e-15, 1. - 1e-15);
        geoca.push(sigmoid((clipped / (1. - clipped)).ln() + 0.25 * distance)?);
        let ale = number(at(array(field(f, "conditional_tecp_entropy")?)?, 0)?)?;
        let uncond = number(at(array(field(f, "unconditional_tecp_entropy")?)?, 0)?)?;
        let std = num(choice, "entropy_std")?;
        ensure(std > 0., "entropy scale")?;
        tecp.push(sigmoid((ale - num(choice, "entropy_mean")?) / std)?);
        let gap = (ale - uncond).abs();
        let odds =
            finite(p * (1. + ale + num(choice, "caelum_weight")? * gap) / (-gap.min(30.)).exp())?;
        caelum.push(finite(odds / (1. + odds))?);
    }
    Ok(json!({"geoca":geoca,"tecp":tecp,"caelum":caelum}))
}

fn evaluate(input: &Value) -> Result<Value> {
    let heads = field(input, "heads")?.as_object().ok_or("heads")?;
    let rows = array(field(input, "rows")?)?;
    let y = numbers(field(input, "cal_losses")?)?;
    let recipe = field(input, "recipes")?;
    ensure(
        heads.len() == 30
            && heads.contains_key("hallufield_thermo_energy")
            && rows.len() == 900
            && y.len() == 240
            && y.iter().all(|v| *v == 0. || *v == 1.),
        "population drift",
    )?;
    validate_recipe(recipe)?;
    let mut ids = BTreeSet::new();
    for (i, row) in rows.iter().enumerate() {
        let role = if i < 360 {
            "TRAIN360"
        } else if i < 600 {
            "CAL240"
        } else {
            "TEST300"
        };
        ensure(
            field(row, "static_role")?.as_str() == Some(role)
                && integer(field(row, "selection_order")?)? == i
                && row.get("label").is_none()
                && ids.insert(field(row, "item_id")?.as_str().ok_or("item id")?),
            "row identity",
        )?;
    }
    let mut bank = Map::new();
    let mut diagnostics = Map::new();
    for (name, head) in heads {
        eprintln!(
            "[exp10139] phase=rust_head_{name} timestamp={:?}",
            std::time::SystemTime::now()
        );
        let p = rows
            .iter()
            .map(|r| probability(head, r))
            .collect::<Result<Vec<_>>>()?;
        let choice = field(field(input, "choices")?, name)?;
        let cp = p.get(360..600).ok_or("CAL")?;
        let cr = rows.get(360..600).ok_or("CAL rows")?;
        let mut policy = calibrate(
            cp,
            &y,
            &numbers(field(choice, "threshold_sequence")?)?,
            &p,
            recipe,
            &y,
        )?;
        let proxies = proxy(rows, &p, choice)?;
        let tecp = numbers(field(&proxies, "tecp")?)?;
        policy = merge(&policy, extra(cp, &y, &y, &p, &tecp, choice)?)?;
        policy = merge(&policy, json!({"cfc_pac":conditional(cr,cp,&y,choice)?}))?;
        for lane in ["geoca", "caelum"] {
            let values = numbers(field(&proxies, lane)?)?;
            let frozen = calibrate(
                values.get(360..600).ok_or("proxy CAL")?,
                &y,
                &numbers(field(field(choice, "proxy_thresholds")?, lane)?)?,
                &values,
                recipe,
                &y,
            )?;
            let targets = field(&frozen, "fst_cp")?;
            let cut = threshold(field(targets, "0.1")?)?;
            let accepts: Vec<bool> = values.iter().map(|v| selected(*v, cut)).collect();
            policy = merge(&policy, json!({lane:{"targets":targets,"accepts":accepts}}))?;
        }
        let q = quantile(tecp.get(360..600).ok_or("TECP CAL")?)?;
        let accepts: Vec<bool> = tecp.iter().map(|v| *v <= q).collect();
        policy = merge(
            &policy,
            json!({"tecp":{"entropy_cutoff":q,"quantile_rank":217,"accepts":accepts}}),
        )?;
        let groups: BTreeSet<&str> = rows
            .iter()
            .map(|r| {
                field(r, "macro_discipline")?
                    .as_str()
                    .ok_or_else(|| "discipline".into())
            })
            .collect::<Result<_>>()?;
        let mut group_bounds = Map::new();
        let mut cpr_accepts = vec![false; 900];
        for group in groups {
            let mut values = Vec::new();
            for ((r, p), y) in cr.iter().zip(cp).zip(&y) {
                if field(r, "macro_discipline")?.as_str() == Some(group) {
                    values.push(if *y == 1. { 1. - p } else { *p });
                }
            }
            let rank = (add(values.len(), 1)? as f64 * 0.9).ceil() as usize;
            let q = if rank <= values.len() {
                Some(quantile(&values)?)
            } else {
                None
            };
            group_bounds.insert(group.into(),json!({"support":values.len(),"quantile_rank":rank,"cutoff":q,"empty_support_fallback":"both labels"}));
            for ((r, p), slot) in rows.iter().zip(&p).zip(&mut cpr_accepts) {
                if field(r, "macro_discipline")?.as_str() == Some(group) {
                    *slot = q.is_some_and(|q| *p <= q && 1. - p > q);
                }
            }
        }
        policy = merge(
            &policy,
            json!({"cpr":{"groups":group_bounds,"accepts":cpr_accepts}}),
        )?;
        let cut = threshold(field(field(&policy, "fst_cp")?, "0.1")?)?;
        let q = num(field(&policy, "bcea")?, "residual_quantile")?;
        let mut requests = BTreeSet::new();
        for (lo, hi) in [(0, 360), (360, 600), (600, 900)] {
            let span = p.get(lo..hi).ok_or("BCEA span")?;
            let mut unresolved: Vec<_> = span
                .iter()
                .enumerate()
                .filter(|(_, v)| !selected(**v, cut))
                .map(|(i, v)| (i, (v - 0.5).abs()))
                .collect();
            unresolved.sort_by(|(_, a), (_, b)| a.total_cmp(b));
            for (i, _) in unresolved.into_iter().take(span.len() / 5) {
                requests.insert(add(lo, i)?);
            }
        }
        let selected_ids = integers(field(
            field(
                field(field(field(&policy, "score")?, "targets")?, "0.1")?,
                "test_ebh",
            )?,
            "rejected_indices",
        )?)?;
        let mut predictions = Vec::new();
        for (i, score) in p.iter().enumerate() {
            let mut accepts = Map::new();
            for lane in ["fst_cp", "scrc_i", "ctrc", "bb_crc", "rbwa_crc", "ecrc"] {
                let control = match lane {
                    "scrc_i" | "ctrc" => field(field(&policy, lane)?, "targets")?,
                    "bb_crc" | "rbwa_crc" => field(field(&policy, "bbcrc")?, lane)?,
                    _ => field(&policy, lane)?,
                };
                accepts.insert(
                    lane.into(),
                    json!(selected(*score, threshold(field(control, "0.1")?)?)),
                );
            }
            for lane in ["geoca", "tecp", "cpr", "caelum"] {
                accepts.insert(
                    lane.into(),
                    at(array(field(field(&policy, lane)?, "accepts")?)?, i)?.clone(),
                );
            }
            let group = field(at(rows, i)?, "answer_length_tertile")?
                .as_str()
                .ok_or("stratum")?;
            accepts.insert(
                "cfc_pac".into(),
                json!(selected(
                    *score,
                    threshold(field(field(field(&policy, "cfc_pac")?, "groups")?, group)?)?
                )),
            );
            accepts.insert(
                "scope".into(),
                json!(selected(
                    entropy(*score)?,
                    threshold(field(field(field(&policy, "scope")?, "targets")?, "0.1")?)?
                )),
            );
            accepts.insert(
                "compcrc".into(),
                at(
                    array(field(
                        field(field(field(&policy, "compcrc")?, "targets")?, "0.1")?,
                        "accepts",
                    )?)?,
                    i,
                )?
                .clone(),
            );
            accepts.insert(
                "score".into(),
                json!(i
                    .checked_sub(600)
                    .is_some_and(|j| selected_ids.contains(&j))),
            );
            let action = if selected(*score, cut) {
                "accept"
            } else if requests.contains(&i) {
                "escalate_evidence"
            } else {
                "abstain"
            };
            predictions.push(json!({"probability":score,"accepts":accepts,"score_generalized_evalue":at(array(field(field(&policy,"score")?,"generalized_evalues")?)?,i)?,"slice_evalue":at(array(field(field(&policy,"slice")?,"marginal_evalues")?)?,i)?,"bcea":{"action":action,"confidence":1.-score,"lower":(score-q).max(0.),"upper":(score+q).min(1.),"evidence_acquired":false}}));
        }
        bank.insert(name.clone(), json!(predictions));
        diagnostics.insert(name.clone(), policy);
    }
    let mut predictions = Vec::new();
    for (i, row) in rows.iter().enumerate() {
        let mut arms = Map::new();
        for (name, values) in &bank {
            arms.insert(name.clone(), at(array(values)?, i)?.clone());
        }
        predictions.push(json!({"item_id":field(row,"item_id")?,"static_role":field(row,"static_role")?,"arms":arms}));
    }
    Ok(json!({"rows":predictions,"diagnostics":diagnostics}))
}

fn main() -> Result<()> {
    let args: Vec<std::path::PathBuf> = env::args_os().skip(1).map(Into::into).collect();
    ensure(
        args.len() == 2,
        "usage: contrastive_energy_10139 INPUT OUTPUT",
    )?;
    let input_path = at(&args, 0)?;
    ensure(
        fs::metadata(input_path)?.len() <= 128 * 1024 * 1024,
        "input size limit",
    )?;
    let input: Value = serde_json::from_slice(&fs::read(input_path)?)?;
    let began = Instant::now();
    let output = evaluate(&input)?;
    fs::write(at(&args, 1)?, serde_json::to_vec(&output)?)?;
    eprintln!(
        "[exp10139] phase=rust_complete elapsed_s={}",
        began.elapsed().as_secs_f64()
    );
    Ok(())
}
