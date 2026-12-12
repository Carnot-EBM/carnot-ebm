#![forbid(unsafe_code)]
#![deny(
    clippy::indexing_slicing,
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic
)]
//! REQ-V852-QA-RUST-2: checked float64 scoring without panic operations.

#[cfg(test)]
mod tests {
    use super::*;

    // SCENARIO-V852-QA-RUST-2: malformed operands return errors.
    #[test]
    fn checked_inputs() -> Result<()> {
        assert!(at::<f64>(&[], 0).is_err());
        assert!(finite(f64::NAN).is_err());
        assert!(number(&json!("bad")).is_err());
        assert!(field(&json!({}), "missing").is_err());
        assert!(array(&json!({})).is_err());
        assert!(raw(&json!({"kind":"bad"}), &json!({}), 0).is_err());
        assert!(basis(f64::INFINITY, &[]).is_err());
        assert!(basis(0., &[0., 1.]).is_err());
        assert!(permutation(&[0, 0], 2).is_err());
        assert!(permutation(&[0, 2], 2).is_err());
        assert!(evaluate(&json!({})).is_err());
        Ok(())
    }

    // REQ-V852-QA-RUST-3: test exact and empty risk boundaries.
    #[test]
    fn risk_math() -> Result<()> {
        assert_eq!(cp_upper(0, 0)?, Value::Null);
        assert_eq!(cp_upper(3, 3)?, json!(1.));
        assert!((number(&cp_upper(0, 48)?)? - (1. - 0.05_f64.powf(1. / 48.))).abs() < 1e-13);
        assert!((number(&cp_upper(8, 44)?)? - 0.30421788115588383).abs() < 1e-13);
        assert!(cp_upper(4, 3).is_err());
        assert_eq!(sigmoid(0.)?, 0.5);
        assert!(sigmoid(-1000.)? < 1e-100);
        assert!(sigmoid(f64::INFINITY).is_err());
        let grid = vec![json!({"threshold":0.1,"accepted_count":0,"upper":null})];
        assert_eq!(
            field(&prefix(&grid, 0.1, "upper", 0)?, "threshold")?,
            &Value::Null
        );
        let knots = [-3., -3., -3., -3., 0., 3., 3., 3., 3.];
        for x in [-4., 0., 4.] {
            assert!((basis(x, &knots)?.iter().sum::<f64>() - 1.).abs() < 1e-14);
        }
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

fn basis(value: f64, knots: &[f64]) -> Result<Vec<f64>> {
    finite(value)?;
    ensure(
        knots.len() >= 8 && knots.len() <= 4096,
        "invalid knot count",
    )?;
    let n = knots.len().checked_sub(4).ok_or("knot underflow")?;
    ensure(
        knots.iter().all(|v| v.is_finite())
            && knots.windows(2).all(|w| w.first() <= w.last())
            && *at(knots, 3)? == -3.
            && *at(knots, n)? == 3.,
        "invalid knots",
    )?;
    let x = value.clamp(-3., 3.);
    let mut b: Vec<f64> = knots
        .windows(2)
        .map(|w| f64::from(w.first().is_some_and(|v| *v <= x) && w.last().is_some_and(|v| x < *v)))
        .collect();
    if x == 3. {
        let index = n.checked_sub(1).ok_or("empty basis")?;
        *b.get_mut(index).ok_or("basis index")? = 1.;
    } else {
        for degree in 1..=3 {
            let limit = knots
                .len()
                .checked_sub(add(degree, 1)?)
                .ok_or("knot degree")?;
            for i in 0..limit {
                let next = add(i, 1)?;
                let upper = add(i, degree)?;
                let end = add(upper, 1)?;
                let left = at(knots, upper)? - at(knots, i)?;
                let right = at(knots, end)? - at(knots, next)?;
                let v = if left > 0. {
                    (x - at(knots, i)?) / left * at(&b, i)?
                } else {
                    0.
                } + if right > 0. {
                    (at(knots, end)? - x) / right * at(&b, next)?
                } else {
                    0.
                };
                *b.get_mut(i).ok_or("basis update")? = finite(v)?;
            }
        }
    }
    b.truncate(n);
    Ok(b)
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
        "kan_tsl_energy" => {
            let scale = num(head, "scale")?;
            let temperature = num(head, "training_temperature")?;
            ensure(scale > 0. && temperature > 0., "spline scale")?;
            let x = raw(field(head, "input_head")?, row, add(depth, 1)?)?;
            let phi = basis(
                (x - num(head, "center")?) / scale,
                &numbers(field(head, "knots")?)?,
            )?;
            let coefficients = numbers(field(head, "coefficients")?)?;
            ensure(
                coefficients.len() == add(phi.len(), 1)?,
                "spline coefficients",
            )?;
            let mut total = *at(&coefficients, 0)?;
            for (v, w) in phi.iter().zip(coefficients.iter().skip(1)) {
                total += v * w;
            }
            total / temperature
        }
        "svgp_kan_energy" => gp(head, row)?,
        _ => return Err("unknown head kind".into()),
    };
    finite(score)
}

fn gp(head: &Value, row: &Value) -> Result<f64> {
    let z = features(head, row, false)?;
    let points = array(field(head, "inducing_points")?)?;
    let lower = array(field(head, "cholesky")?)?;
    let weights = numbers(field(head, "variational_mean")?)?;
    let rho = numbers(field(head, "variational_log_variance")?)?;
    let n = points.len();
    ensure(
        n > 0 && n <= 4096 && lower.len() == n && weights.len() == n && rho.len() == n,
        "GP shape",
    )?;
    let mut phi: Vec<f64> = Vec::new();
    for (i, point) in points.iter().enumerate() {
        let point = numbers(point)?;
        let coefficients = numbers(at(lower, i)?)?;
        ensure(
            point.len() == z.len() && coefficients.len() == n && *at(&coefficients, i)? > 0.,
            "GP dimensions",
        )?;
        let mut kernel = 0.;
        for (a, b) in z.iter().zip(point) {
            let delta = finite(a - b)?;
            kernel += finite(-0.5 * delta * delta)?.exp();
        }
        kernel /= z.len() as f64;
        for (v, l) in phi.iter().zip(&coefficients) {
            kernel -= v * l;
        }
        phi.push(finite(kernel / at(&coefficients, i)?)?);
    }
    let total: f64 = phi.iter().zip(weights).map(|(v, w)| v * w).sum();
    let residual = (1. - phi.iter().map(|v| v * v).sum::<f64>()).max(1e-9);
    let mut variance = residual;
    for (v, r) in phi.iter().zip(rho) {
        variance = finite(variance + finite(v * v * r.exp())?)?;
    }
    let mut p = 0.;
    for (x, w) in GH_X.iter().zip(GH_W) {
        p += sigmoid(total + num(head, "bias")? + variance.sqrt() * x)? * w;
    }
    p = p.clamp(1e-15, 1. - 1e-15);
    finite((p / (1. - p)).ln())
}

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
        p.len() == 180
            && y.len() == 180
            && severity.len() == 180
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
    let stage_cut = *at(&sorted, 144)?;
    let rate = p.iter().filter(|v| **v <= stage_cut).count() as f64 / 180.;
    let epsilon = (40_f64.ln() / 360.).sqrt();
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
                    (stage_errors + 1.) / (181. * lower)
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
                let a = (i as f64 / 180. - 0.8).max(0.) / (1. - 0.8);
                let b = (add(i, 1)? as f64 / 180. - 0.8).max(0.) / (1. - 0.8);
                tail += loss * (b - a);
            }
            grids.get_mut("ctrc").ok_or("grid lane")?.push(merge(
                &base,
                json!({"l_statistic":tail,"upper":(tail + 2. * epsilon / (1. - 0.8)).min(2.)}),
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
                ("bb_crc", (boot_sum + 1.) / 19.),
                ("rbwa_crc", (weight_sum + 1.) / 19.),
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
    let q = *at(&ordered, 162)?;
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
            181. * score / (total + score)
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
        batches.len() == 18 && bootstrap.len() == 18 && weights.len() == 18,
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
    permutation(&indices, 180)?;
    let pairs = array(field(recipe, "pairs")?)?;
    ensure(pairs.len() == 90, "pair count")?;
    indices.clear();
    for pair in pairs {
        let pair = integers(pair)?;
        ensure(pair.len() == 2, "pair size")?;
        indices.extend(pair);
    }
    permutation(&indices, 180)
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
fn caelum(rows: &[Value], p: &[f64], weight: f64) -> Result<Vec<f64>> {
    ensure(rows.len() == p.len() && weight >= 0., "CAELUM shape")?;
    rows.iter()
        .zip(p)
        .map(|(row, p)| {
            let f = field(row, "features")?;
            let first = |key| -> Result<f64> { number(at(array(field(f, key)?)?, 0)?) };
            let ale = first("caelum_aleatoric_proxy")?;
            let epi = first("caelum_epistemic_proxy")?;
            let matching = first("caelum_matchability_proxy")?;
            let odds = finite(p * (1. + ale + weight * epi) / matching.max(1e-12))?;
            finite(odds / (1. + odds))
        })
        .collect()
}
fn evaluate(input: &Value) -> Result<Value> {
    let heads = field(input, "heads")?.as_object().ok_or("head map")?;
    let features = array(field(input, "rows")?)?;
    let y = numbers(field(input, "cal_losses")?)?;
    let severity = numbers(field(input, "cal_severity")?)?;
    let recipe = field(input, "recipes")?;
    ensure(
        heads.len() == 29
            && features.len() == 600
            && y.len() == 180
            && y.iter().all(|v| *v == 0. || *v == 1.),
        "population drift",
    )?;
    validate_recipe(recipe)?;
    let mut ids = BTreeSet::new();
    for (i, row) in features.iter().enumerate() {
        let role = if i < 240 {
            "TRAIN240"
        } else if i < 420 {
            "CAL180"
        } else {
            "TEST180"
        };
        ensure(
            field(row, "static_role")?.as_str() == Some(role)
                && integer(field(row, "selection_order")?)? == i
                && row.get("label").is_none()
                && ids.insert(field(row, "item_id")?.as_str().ok_or("item id")?),
            "row identity",
        )?;
    }
    let rank_head = field(field(input, "token_heads")?, "token_rank_gap_attribution")?;
    let spans: Vec<f64> = array(field(input, "traces")?)?
        .iter()
        .map(|trace| {
            Ok(token_probability(rank_head, trace)?
                .into_iter()
                .fold(f64::NEG_INFINITY, f64::max))
        })
        .collect::<Result<_>>()?;
    let mut diagnostics = Map::new();
    let mut bank: std::collections::BTreeMap<String, Vec<Value>> =
        std::collections::BTreeMap::new();
    for (name, head) in heads {
        eprintln!(
            "[exp10121] phase=rust_head_{name} timestamp={:?}",
            std::time::SystemTime::now()
        );
        let p: Vec<f64> = features
            .iter()
            .map(|r| probability(head, r))
            .collect::<Result<_>>()?;
        let choice = field(field(input, "choices")?, name)?;
        let cp = p.get(240..420).ok_or("CAL range")?;
        let cal_rows = features.get(240..420).ok_or("CAL rows")?;
        let mut policy = calibrate(
            cp,
            &y,
            &numbers(field(choice, "threshold_sequence")?)?,
            &p,
            recipe,
            &severity,
        )?;
        let cfc = conditional(cal_rows, cp, &y, choice)?;
        let cc = field(choice, "caelum")?;
        let scores = caelum(features, &p, num(cc, "weight")?)?;
        let ca_policy = calibrate(
            scores.get(240..420).ok_or("CAELUM CAL")?,
            &y,
            &numbers(field(cc, "threshold_sequence")?)?,
            &scores,
            recipe,
            &y,
        )?;
        let ca_targets = field(&ca_policy, "fst_cp")?;
        policy = merge(
            &policy,
            json!({"cfc_pac":cfc,"caelum":{"targets":ca_targets}}),
        )?;
        let extra = qa_policies(cp, &y, &severity, &p, &spans, choice)?;
        policy = merge(&policy, extra)?;
        let cut = threshold(field(field(&policy, "fst_cp")?, "0.1")?)?;
        let q = num(field(&policy, "bcea")?, "residual_quantile")?;
        let mut requests = BTreeSet::new();
        for (lo, hi) in [(0, 240), (240, 420), (420, 600)] {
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
        let slice = numbers(field(field(&policy, "slice")?, "marginal_evalues")?)?;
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
            let group = field(at(features, i)?, "answer_length_tertile")?
                .as_str()
                .ok_or("stratum")?;
            accepts.insert(
                "cfc_pac".into(),
                json!(selected(
                    *score,
                    threshold(field(field(&cfc, "groups")?, group)?)?
                )),
            );
            accepts.insert(
                "caelum".into(),
                json!(selected(
                    *at(&scores, i)?,
                    threshold(field(ca_targets, "0.1")?)?
                )),
            );
            let scope_cut = threshold(field(field(field(&policy, "scope")?, "targets")?, "0.1")?)?;
            accepts.insert("scope".into(), json!(selected(entropy(*score)?, scope_cut)));
            let comp = field(field(field(&policy, "compcrc")?, "targets")?, "0.1")?;
            accepts.insert(
                "compcrc".into(),
                at(array(field(comp, "accepts")?)?, i)?.clone(),
            );
            let selected_ids = integers(field(
                field(
                    field(field(field(&policy, "score")?, "targets")?, "0.1")?,
                    "test_ebh",
                )?,
                "rejected_indices",
            )?)?;
            let score_selected = i.checked_sub(420).map(|j| selected_ids.contains(&j));
            let generalized = at(
                array(field(field(&policy, "score")?, "generalized_evalues")?)?,
                i,
            )?;
            let action = if selected(*score, cut) {
                "accept"
            } else if requests.contains(&i) {
                "escalate_evidence"
            } else {
                "abstain"
            };
            predictions.push(json!({"probability":score,"accepts":accepts,
                "score_generalized_evalue":generalized,"score_test_selected":score_selected,
                "scope_judge_label":usize::from(*score>=0.5),
                "bcea":{"action":action,"confidence":1.-score,"lower":(score-q).max(0.),
                    "upper":(score+q).min(1.),"evidence_acquired":false},
                "slice_evalue":at(&slice,i)?,"caelum_abstention_score":at(&scores,i)?}));
        }
        bank.insert(name.clone(), predictions);
        diagnostics.insert(name.clone(), policy);
    }
    let mut rows = Vec::new();
    for (i, row) in features.iter().enumerate() {
        let mut arms = Map::new();
        for (name, predictions) in &bank {
            arms.insert(name.clone(), at(predictions, i)?.clone());
        }
        rows.push(json!({"item_id":field(row,"item_id")?,"static_role":field(row,"static_role")?,"arms":arms}));
    }
    let (token_rows, token_diagnostics) = tokens(input, &y)?;
    Ok(
        json!({"rows":rows,"diagnostics":diagnostics,"token_rows":token_rows,"token_diagnostics":token_diagnostics}),
    )
}
fn ranks(sorted: &[f64], score: f64) -> Result<(usize, usize)> {
    finite(score)?;
    Ok((
        sorted.partition_point(|v| *v < score),
        sorted.partition_point(|v| *v <= score),
    ))
}
fn tail(sorted: &[f64], score: f64) -> Result<f64> {
    let (left, _) = ranks(sorted, score)?;
    Ok(
        add(1, sorted.len().checked_sub(left).ok_or("rank")?)? as f64
            / add(1, sorted.len())? as f64,
    )
}
fn smooth(sorted: &[f64], score: f64, id: &str) -> Result<f64> {
    use sha2::{Digest, Sha256};
    let digest = Sha256::digest(format!("10112:{id}").as_bytes());
    let mut first = 0_u64;
    for b in digest.iter().take(7) {
        first = first.checked_shl(8).ok_or("hash shift")? | u64::from(*b);
    }
    let u = ((first >> 4) as f64 + 0.5) / 4503599627370496.;
    let (left, right) = ranks(sorted, score)?;
    let greater = sorted.len().checked_sub(right).ok_or("rank right")?;
    let equal = right.checked_sub(left).ok_or("rank left")?;
    finite((greater as f64 + add(equal, 1)? as f64 * u) / add(sorted.len(), 1)? as f64)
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
fn token_probability(head: &Value, trace: &Value) -> Result<Vec<f64>> {
    let fields = array(field(head, "features")?)?;
    let mean = numbers(field(head, "mean")?)?;
    let std = numbers(field(head, "std")?)?;
    let weights = numbers(field(head, "weights")?)?;
    ensure(
        !fields.is_empty()
            && fields.len() == mean.len()
            && mean.len() == std.len()
            && std.len() == weights.len()
            && std.iter().all(|v| *v > 0.),
        "token dimensions",
    )?;
    let n = integer(field(trace, "answer_token_count")?)?;
    ensure(n > 0 && n <= 65536, "token count")?;
    let columns: Vec<Vec<f64>> = fields
        .iter()
        .map(|key| {
            let v = numbers(field(trace, key.as_str().ok_or("token field")?)?)?;
            ensure(v.len() == n, "token column")?;
            Ok(v)
        })
        .collect::<Result<_>>()?;
    let mut output = Vec::new();
    for i in 0..n {
        let mut score = 0.;
        for (((column, mean), std), w) in columns.iter().zip(&mean).zip(&std).zip(&weights) {
            score = finite(score + finite((at(column, i)? - mean) / std * w)?)?;
        }
        output.push(sigmoid(finite(score + num(head, "bias")?)?)?);
    }
    Ok(output)
}
fn tokens(input: &Value, y: &[f64]) -> Result<(Vec<Value>, Value)> {
    let heads = field(input, "token_heads")?
        .as_object()
        .ok_or("token heads")?;
    let traces = array(field(input, "traces")?)?;
    let features = array(field(input, "rows")?)?;
    ensure(heads.len() == 5 && traces.len() == 600, "token population")?;
    let mut bank: std::collections::BTreeMap<String, Vec<Value>> =
        std::collections::BTreeMap::new();
    let mut diagnostics = Map::new();
    for (arm, head) in heads {
        eprintln!(
            "[exp10121] phase=rust_token_{arm} timestamp={:?}",
            std::time::SystemTime::now()
        );
        let mut probabilities = Vec::new();
        for (trace, row) in traces.iter().zip(features) {
            ensure(
                field(trace, "item_id")? == field(row, "item_id")?,
                "token alignment",
            )?;
            probabilities.push(token_probability(head, trace)?);
        }
        let mut pooled = Vec::new();
        let mut maxima = Vec::new();
        for (p, loss) in probabilities
            .get(240..420)
            .ok_or("token CAL")?
            .iter()
            .zip(y)
        {
            if *loss == 0. {
                pooled.extend(p.iter().copied());
                maxima.push(p.iter().copied().fold(f64::NEG_INFINITY, f64::max));
            }
        }
        ensure(maxima.len() == 90, "faithful contexts")?;
        let null_sum: f64 = maxima.iter().map(|v| (8. * v).exp()).sum();
        let mut sorted = maxima.clone();
        sorted.sort_by(f64::total_cmp);
        pooled.sort_by(f64::total_cmp);
        let mut rows = Vec::new();
        let (mut pt, mut pw, mut st, mut sw, mut et, mut ew) = (
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
        );
        for (i, (values, trace)) in probabilities.iter().zip(traces).enumerate() {
            let id = field(trace, "item_id")?.as_str().ok_or("token id")?;
            let offsets = array(field(trace, "answer_byte_offsets")?)?;
            ensure(offsets.len() == values.len(), "offset shape")?;
            let mut pvalues = Vec::new();
            let mut smoothed = Vec::new();
            let mut evalues = Vec::new();
            let mut diagnostic = Vec::new();
            for (j, v) in values.iter().enumerate() {
                pvalues.push(tail(&sorted, *v)?);
                smoothed.push(smooth(&sorted, *v, &format!("{arm}:{id}:token:{j}"))?);
                let g = (8. * v).exp();
                evalues.push(finite(91. * g / (g + null_sum))?);
                diagnostic.push(tail(&pooled, *v)?);
            }
            let mut windows = Vec::new();
            for (j, chunk) in values.chunks(8).enumerate() {
                let start = j.checked_mul(8).ok_or("window start")?;
                let end = add(start, chunk.len())?;
                let score = chunk.iter().sum::<f64>() / chunk.len() as f64;
                let pv = tail(&sorted, score)?;
                let sv = smooth(&sorted, score, &format!("{arm}:{id}:window:{start}"))?;
                let g = (8. * score).exp();
                let ev = finite(91. * g / (g + null_sum))?;
                let start_byte = at(array(at(offsets, start)?)?, 0)?;
                let end_byte = at(
                    array(at(offsets, end.checked_sub(1).ok_or("window end")?)?)?,
                    1,
                )?;
                windows.push(
                    json!({"start":start,"end":end,"start_byte":start_byte,"end_byte":end_byte,
                    "score":score,"pvalue":pv,"smoothed_pvalue":sv,"evalue":ev}),
                );
                if i >= 420 {
                    pw.push(pv);
                    sw.push(sv);
                    ew.push(ev);
                }
            }
            if i >= 420 {
                pt.extend(&pvalues);
                st.extend(&smoothed);
                et.extend(&evalues);
            }
            rows.push(
                json!({"probability":values,"pvalues":pvalues,"smoothed_pvalues":smoothed,
                "evalues":evalues,"pooled_token_pvalues_diagnostic":diagnostic,"windows":windows}),
            );
        }
        let mut comparisons = Map::new();
        for (name, t, w) in [("discrete", &pt, &pw), ("smoothed", &st, &sw)] {
            let ht: f64 = (1..=t.len()).map(|i| 1. / i as f64).sum();
            let hw: f64 = (1..=w.len()).map(|i| 1. / i as f64).sum();
            let mut targets = Map::new();
            for q in [0.1, 0.2] {
                targets.insert(q.to_string(),json!({"token_bh":fdr(t,q,false)?,
                    "token_by":fdr(t,q/ht,false)?,"window_bh":fdr(w,q,false)?,"window_by":fdr(w,q/hw,false)?}));
            }
            comparisons.insert(name.into(), Value::Object(targets));
        }
        let mut bets = Map::new();
        for q in [0.1, 0.2] {
            bets.insert(
                q.to_string(),
                json!({"token_ebh":fdr(&et,q,true)?,"window_ebh":fdr(&ew,q,true)?}),
            );
        }
        diagnostics.insert(
            arm.clone(),
            merge(
                &Value::Object(comparisons),
                json!({
            "null_context_count":90,"faithful_cal_token_count":pooled.len(),
            "minimum_context_pvalue":1./91.,"null_context_maxima":maxima,
            "betting_ebh":bets,"test_token_count":pt.len(),"test_window_count":pw.len()}),
            )?,
        );
        bank.insert(arm.clone(), rows);
    }
    let mut rows = Vec::new();
    for (i, trace) in traces.iter().enumerate() {
        let mut arms = Map::new();
        for (arm, predictions) in &bank {
            arms.insert(arm.clone(), at(predictions, i)?.clone());
        }
        rows.push(
            json!({"item_id":field(trace,"item_id")?,"static_role":field(trace,"static_role")?,
            "answer_byte_offsets":field(trace,"answer_byte_offsets")?,"arms":arms}),
        );
    }
    Ok((rows, Value::Object(diagnostics)))
}

#[cfg(test)]
mod span_tests {
    use super::*;

    // REQ-V852-QA-RUST-2: reject invalid token inputs and bounds.
    #[test]
    fn checked_tokens() -> Result<()> {
        assert!(token_probability(&json!({}), &json!({})).is_err());
        assert!(tokens(&json!({}), &[]).is_err());
        assert!(fdr(&[], 0.1, false).is_err());
        assert!(fdr(&[f64::NAN], 0.1, true).is_err());
        assert!(ranks(&[0.], f64::NAN).is_err());
        assert!(conditional(&[], &[0.], &[], &json!({})).is_err());
        assert!(caelum(&[], &[0.], 0.).is_err());
        assert_eq!(tail(&[0.5, 0.5], 0.5)?, 1.);
        let s = smooth(&[0.5, 0.5], 0.5, "tie")?;
        assert!(s > 0. && s < 1.);
        assert_eq!(
            integer(field(&fdr(&[0.001, 0.99], 0.1, false)?, "rejection_count")?)?,
            1
        );
        assert_eq!(
            integer(field(&fdr(&[100., 0.], 0.1, true)?, "rejection_count")?)?,
            1
        );
        Ok(())
    }
}
fn main() -> Result<()> {
    let args: Vec<std::path::PathBuf> = env::args_os().skip(1).map(Into::into).collect();
    ensure(
        args.len() == 2,
        "usage: contrastive_energy_10121 INPUT OUTPUT",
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
        "[exp10121] phase=rust_complete elapsed_s={}",
        began.elapsed().as_secs_f64()
    );
    Ok(())
}

#[cfg(test)]
mod boundary_tests {
    use super::*;

    fn recipe() -> Value {
        let indices: Vec<usize> = (0..180).collect();
        let batches: Vec<_> = indices.chunks(10).collect();
        let pairs: Vec<_> = indices.chunks(2).collect();
        let orders: std::collections::BTreeMap<String, Value> = (0..=180)
            .map(|n| (n.to_string(), json!(vec![(0..n).collect::<Vec<_>>(); 20])))
            .collect();
        json!({"batches":batches,"pairs":pairs,"orders":orders,
            "bootstrap":vec![vec![(0..10).collect::<Vec<_>>();32];18],
            "weights":vec![vec![0.1;10];18]})
    }

    // SCENARIO-V852-QA-RUST-3: cover safe, failed, and empty certificates.
    #[test]
    fn calibration_boundaries() -> Result<()> {
        let recipe = recipe();
        validate_recipe(&recipe)?;
        for (score, loss, certified) in [(0., 0., true), (0., 1., false), (1., 0., false)] {
            let policy = calibrate(
                &vec![score; 180],
                &vec![loss; 180],
                &[0., 0.5],
                &vec![score; 600],
                &recipe,
                &vec![loss; 180],
            )?;
            let target = field(field(&policy, "ecrc")?, "0.1")?;
            assert_eq!(threshold(target)?.is_some(), certified);
            let target = field(field(&policy, "fst_cp")?, "0.1")?;
            assert_eq!(threshold(target)?.is_some(), certified);
        }
        assert!(calibrate(&[], &[], &[], &[], &recipe, &[]).is_err());
        assert!(validate_recipe(&json!({"batches":[],"bootstrap":[],"weights":[]})).is_err());
        assert!(betting(&[0.5], &[], 0.1, &recipe).is_err());
        assert!(add(usize::MAX, 1).is_err());
        assert!(integer(&json!(-1)).is_err());
        Ok(())
    }

    // SCENARIO-V852-QA-RUST-2: malformed heads cannot reach unchecked access.
    #[test]
    fn head_shapes() -> Result<()> {
        let row = json!({"features":{"x":[0.5]}});
        let head = json!({"kind":"linear","feature_groups":["x"],"mean":[0.],
            "std":[1.],"weights":[2.],"bias":1.});
        assert_eq!(raw(&head, &row, 0)?, 2.);
        assert!(raw(&head, &row, 32).is_err());
        for (key, value) in [
            ("feature_groups", json!([])),
            ("mean", json!([])),
            ("std", json!([0.])),
            ("weights", json!([])),
            ("bias", json!("bad")),
        ] {
            let mut bad = head.clone();
            bad.as_object_mut()
                .ok_or("head object")?
                .insert(key.into(), value);
            assert!(raw(&bad, &row, 0).is_err());
        }
        for kind in [
            "length_only",
            "touckan_energy",
            "svgp_kan_energy",
            "kan_tsl_energy",
        ] {
            let mut bad = head.clone();
            bad.as_object_mut()
                .ok_or("head object")?
                .insert("kind".into(), json!(kind));
            if kind == "length_only" {
                assert_eq!(raw(&bad, &row, 0)?, 2.);
            } else {
                assert!(raw(&bad, &row, 0).is_err());
            }
        }
        assert!(raw(&head, &json!({"features":{}}), 0).is_err());
        assert!(basis(0., &[3., 3., 3., 3., -3., -3., -3., -3.]).is_err());
        Ok(())
    }
}

// REQ-V852-QA-RUST-3: use the same bounded entropy function for every scope decision.
fn entropy(p: f64) -> Result<f64> {
    finite(p)?;
    let p = p.clamp(1e-15, 1. - 1e-15);
    finite(-(p * p.ln() + (1. - p) * (-p).ln_1p()))
}

fn qa_policies(
    p: &[f64],
    y: &[f64],
    severity: &[f64],
    all_p: &[f64],
    spans: &[f64],
    choice: &Value,
) -> Result<Value> {
    ensure(
        p.len() == 180
            && y.len() == 180
            && severity.len() == 180
            && all_p.len() == 600
            && spans.len() == 600,
        "QA policy shape",
    )?;
    let denominator: f64 = p
        .iter()
        .zip(severity)
        .map(|(p, s)| s / 2. * (-4. * p).exp())
        .sum();
    let evalues: Vec<f64> = all_p
        .iter()
        .map(|p| {
            let weight = (-4. * p).exp();
            finite(181. * weight / (denominator + weight))
        })
        .collect::<Result<_>>()?;
    let uncertainty: Vec<f64> = p.iter().map(|p| entropy(*p)).collect::<Result<_>>()?;
    let mut score_targets = Map::new();
    let mut scope_targets = Map::new();
    let mut comp_targets = Map::new();
    let candidates = array(field(choice, "compcrc_candidates")?)?;
    ensure(!candidates.is_empty(), "empty CompCRC candidates")?;
    let cal_spans = spans.get(240..420).ok_or("CompCRC spans")?;
    for alpha in [0.1_f64, 0.2, 0.4] {
        score_targets.insert(
            alpha.to_string(),
            json!({"test_ebh":fdr(evalues.get(420..).ok_or("SCoRE TEST")?,alpha,true)?}),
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
        let span_cut = num(candidate, "span_cut")?;
        ensure(
            (0. ..=1.).contains(&item_cut) && (0. ..=1.).contains(&span_cut),
            "CompCRC cuts",
        )?;
        let mut correct = 0;
        let mut unresolved = 0;
        for i in 0..60 {
            let first = *at(p, i)? <= item_cut;
            let second = !first && *at(spans, i)? <= span_cut;
            correct += usize::from((first || second) && *at(y, i)? == 0.);
            unresolved += usize::from(!first);
        }
        let correct_rate = correct as f64 / 60.;
        let cost = 1. + 0.25 * (unresolved as f64 / 60.);
        let efficiency = cost / correct_rate.max(1e-12);
        for share in [0.25, 0.5, 0.75] {
            if efficiency < best {
                best = efficiency;
                chosen_index = grid.len();
            }
            grid.push(json!({"item_cut":item_cut,"span_cut":span_cut,"budgets":[alpha*share,alpha*(1.-share)],"selection_correct_accept_rate":correct_rate,"selection_cost_proxy":cost,"cost_efficiency_index":efficiency}));
        }
    }
    let chosen = at(&grid, chosen_index)?;
    let item_cut = num(chosen, "item_cut")?;
    let span_cut = num(chosen, "span_cut")?;
    let budgets = numbers(field(chosen, "budgets")?)?;
    let mut stages = Vec::new();
    let mut certified = true;
    let mut summed = 0.;
    let mut selection_errors = 0;
    for (index, (lo, hi)) in [(60, 120), (120, 180)].into_iter().enumerate() {
        let mut errors = 0;
        for i in lo..hi {
            let first = *at(p, i)? <= item_cut;
            let mask = if index == 0 {
                first
            } else {
                !first && *at(spans, i)? <= span_cut
            };
            errors += usize::from(mask && *at(y, i)? == 1.);
        }
        let corrected = (errors as f64 + 1.) / 61.;
        let budget = *at(&budgets, index)?;
        let passed = corrected <= budget;
        summed += corrected;
        certified &= passed;
        stages.push(json!({"stage":add(index,1)?,"support":60,"errors":errors,"empirical_risk":errors as f64/60.,"corrected_risk":corrected,"local_budget":budget,"passed":passed}));
    }
    for i in 0..60 {
        let first = *at(p, i)? <= item_cut;
        selection_errors += usize::from((first || *at(spans, i)? <= span_cut) && *at(y, i)? == 1.);
    }
    let item_accepts: Vec<bool> = all_p.iter().map(|p| *p <= item_cut && certified).collect();
    let span_accepts: Vec<bool> = all_p
        .iter()
        .zip(all_spans)
        .map(|(p, s)| *p > item_cut && *s <= span_cut && certified)
        .collect();
    let accepts: Vec<bool> = item_accepts
        .iter()
        .zip(&span_accepts)
        .map(|(a, b)| *a || *b)
        .collect();
    Ok(
        json!({"alpha":alpha,"selected_candidate":chosen,"candidate_grid":grid,"selected_index":chosen_index,"stages":stages,"certified":certified,"summed_corrected_risk":summed,"selection_stage_error_sum":selection_errors,"selection_additive_stage_error_sum":selection_errors,"item_accepts":item_accepts,"span_accepts":span_accepts,"accepts":accepts}),
    )
}

#[cfg(test)]
mod qa_tests {
    use super::*;
    // SCENARIO-V852-QA-RUST-2: invalid shapes and cuts return checked errors.
    #[test]
    fn qa_boundaries() -> Result<()> {
        assert!(entropy(f64::NAN).is_err());
        assert!((entropy(0.5)? - 2_f64.ln()).abs() < 1e-15);
        assert!(qa_policies(&[], &[], &[], &[], &[], &json!({})).is_err());
        assert!(comp_target(
            &[],
            &[],
            &[],
            &[],
            &[],
            &[json!({"item_cut":2.,"span_cut":0.})],
            0.1
        )
        .is_err());
        assert!(comp_target(&[], &[], &[], &[], &[], &[], 0.1).is_err());
        for loss in [0., 1.] {
            let output = qa_policies(
                &vec![0.2; 180],
                &vec![loss; 180],
                &vec![loss; 180],
                &vec![0.2; 600],
                &vec![0.3; 600],
                &json!({"scope_thresholds":[0.,1.],"compcrc_candidates":[{"item_cut":0.5,"span_cut":0.5}]}),
            )?;
            assert_eq!(
                field(field(field(&output, "compcrc")?, "targets")?, "0.1")?.get("certified"),
                Some(&json!(loss == 0.))
            );
        }
        Ok(())
    }
}

#[cfg(test)]
mod sum_tests {
    use super::*;
    // SCENARIO-V852-QA-RUST-3: keep a SCOPE boundary on the sealed side.
    #[test]
    fn scope_rounding_boundary() -> Result<()> {
        let values = [
            -0.0, 0.8, 0.0, -0.0, 0.0, -0.2, -0.0, 0.0, -0.2, 0.0, -0.0, 0.0, 0.8, -0.2, -0.2,
            -0.2, 0.8, 0.0, 0.0, -0.0, -0.0, 0.0, -0.0, -0.0, -0.0, -0.2, 0.8, -0.2, 0.8, -0.2,
            0.8, -0.0, -0.2, -0.0, -0.2, 0.8, 0.8, -0.2, -0.2, -0.0, -0.2, 0.0, -0.0, -0.0, -0.0,
            0.0, -0.0, 0.8, -0.2, -0.0, -0.2, -0.2, -0.2, -0.2, -0.0, -0.2, -0.0, -0.0, -0.2, -0.0,
            -0.0, -0.2, -0.2, -0.0, -0.2, 0.0, -0.0, -0.2, 0.0, -0.2, -0.2, -0.2, 0.0, -0.2, 0.8,
            -0.0, -0.2, -0.2, -0.2, 0.0, 0.8, -0.0, -0.0, -0.0, -0.2, 0.8, -0.2, -0.2, -0.0, 0.0,
            -0.2, 0.0, -0.2, -0.2, -0.2, 0.8, -0.2, -0.2, -0.2, -0.2, -0.0, -0.0, -0.2, -0.2, -0.0,
            0.0, -0.0, -0.0, -0.2, 0.0, -0.2, -0.0, -0.0, -0.0, -0.2, -0.0, 0.8, -0.2, -0.2, -0.2,
            0.0, -0.2, -0.2, -0.0, -0.2, -0.2, -0.0, -0.2, -0.0, 0.0, 0.0, -0.0, 0.0, 0.0, -0.0,
            -0.2, -0.0, -0.0, -0.2, -0.0, -0.2, -0.2, -0.2, -0.2, -0.0, -0.0, -0.0, -0.0, 0.8,
            -0.0, -0.0, -0.0, -0.0, 0.8, -0.0, 0.0, -0.2, -0.0, -0.0, -0.2, -0.2, -0.2, -0.2, 0.0,
            -0.2, -0.0, -0.0, 0.8, -0.2, -0.0, -0.2, -0.2, 0.0, -0.0, -0.2, -0.0, -0.2, -0.0, -0.2,
            -0.0,
        ];
        assert_eq!(pairwise_sum(&values)?, -0.9999999999999991);
        assert_eq!(pairwise_sum(&[])?, 0.);
        assert_eq!(pairwise_sum(&[1.; 7])?, 7.);
        assert_eq!(pairwise_sum(&[1.; 128])?, 128.);
        assert!(pairwise_sum(&[f64::NAN]).is_err());
        Ok(())
    }
}

// Match NumPy's eight-lane reduction so boundary decisions keep their sealed rounding.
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
