#![forbid(unsafe_code)]
#![deny(
    clippy::indexing_slicing,
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic
)]
//! REQ-V849-AI2SCIENCE-RUST-2: checked float64 scoring without panic operations.

#[cfg(test)]
mod tests {
    use super::*;

    // SCENARIO-V849-AI2SCIENCE-RUST-2: malformed operands return errors.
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

    // REQ-V849-AI2SCIENCE-RUST-3: test exact and empty risk boundaries.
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
        if cdf > 0.05 {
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

fn calibrate(p: &[f64], y: &[f64], cuts: &[f64], all_p: &[f64], recipe: &Value) -> Result<Value> {
    ensure(
        p.len() == 240
            && y.len() == 240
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
            let mut ordered = losses.clone();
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

fn evaluate(input: &Value) -> Result<Value> {
    let heads = field(input, "heads")?.as_object().ok_or("head map")?;
    let features = array(field(input, "rows")?)?;
    let y = numbers(field(input, "cal_losses")?)?;
    let recipe = field(input, "recipes")?;
    ensure(
        heads.len() == 26
            && features.len() == 900
            && y.len() == 240
            && y.iter().all(|v| *v == 0. || *v == 1.),
        "population or loss drift",
    )?;
    validate_recipe(recipe)?;
    let mut ids = BTreeSet::new();
    for (i, row) in features.iter().enumerate() {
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
            "row identity drift",
        )?;
    }
    let mut diagnostics = Map::new();
    let mut bank = Map::new();
    for (name, head) in heads {
        eprintln!(
            "[exp10079] phase=rust_head_{name} timestamp={:?}",
            std::time::SystemTime::now()
        );
        let cal = field(head, "calibration")?;
        let temperature = num(cal, "temperature")?;
        ensure(temperature > 0., "calibration temperature")?;
        let slope = match cal.get("platt_slope") {
            Some(v) => number(v)?,
            None => 1.,
        };
        let intercept = match cal.get("platt_intercept") {
            Some(v) => number(v)?,
            None => 0.,
        };
        let mut raw_scores = Vec::new();
        let mut p = Vec::new();
        for row in features {
            let score = raw(head, row, 0)?;
            raw_scores.push(score);
            p.push(sigmoid(slope * score / temperature + intercept)?);
        }
        let cuts = numbers(field(
            field(field(input, "choices")?, name)?,
            "threshold_sequence",
        )?)?;
        let cp = p.get(360..600).ok_or("CAL range")?;
        let policy = calibrate(cp, &y, &cuts, &p, recipe)?;
        let cut = threshold(field(field(&policy, "fst_cp")?, "0.1")?)?;
        let q = num(field(&policy, "bcea")?, "residual_quantile")?;
        let mut requests = BTreeSet::new();
        for (lo, hi) in [(0, 360), (360, 600), (600, 900)] {
            let span = p.get(lo..hi).ok_or("BCEA range")?;
            let mut unresolved: Vec<(usize, f64)> = span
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
        let mut predictions = Vec::new();
        let slice = numbers(field(field(&policy, "slice")?, "marginal_evalues")?)?;
        for (i, score) in p.iter().enumerate() {
            let mut accepts = Map::new();
            for lane in ["fst_cp", "scrc_i", "ctrc", "bb_crc", "rbwa_crc", "ecrc"] {
                let control = match lane {
                    "scrc_i" | "ctrc" => field(field(&policy, lane)?, "targets")?,
                    "bb_crc" | "rbwa_crc" => field(field(&policy, "bbcrc")?, lane)?,
                    _ => field(&policy, lane)?,
                };
                let mut decisions = Map::new();
                for alpha in ["0.1", "0.2", "0.4"] {
                    decisions.insert(
                        alpha.into(),
                        json!(selected(*score, threshold(field(control, alpha)?)?)),
                    );
                }
                accepts.insert(lane.into(), Value::Object(decisions));
            }
            let action = if selected(*score, cut) {
                "accept"
            } else if requests.contains(&i) {
                "escalate_evidence"
            } else {
                "abstain"
            };
            predictions.push(json!({"probability":score,"raw_score":at(&raw_scores, i)?,"accepts":accepts,
                "bcea":{"action":action,"confidence":1. - score,"lower":(score - q).max(0.),
                    "upper":(score + q).min(1.),"evidence_acquired":false},"slice_evalue":at(&slice, i)?}));
        }
        bank.insert(name.clone(), Value::Array(predictions));
        diagnostics.insert(name.clone(), policy);
    }
    let mut rows = Vec::new();
    for (i, row) in features.iter().enumerate() {
        let mut arms = Map::new();
        for (name, predictions) in &bank {
            arms.insert(name.clone(), at(array(predictions)?, i)?.clone());
        }
        rows.push(json!({"item_id":field(row,"item_id")?,"static_role":field(row,"static_role")?,"arms":arms}));
    }
    Ok(json!({"rows":rows,"diagnostics":diagnostics}))
}

fn main() -> Result<()> {
    let args: Vec<std::path::PathBuf> = env::args_os().skip(1).map(Into::into).collect();
    ensure(
        args.len() == 2,
        "usage: contrastive_energy_10079 INPUT OUTPUT",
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
        "[exp10079] phase=rust_complete elapsed_s={}",
        began.elapsed().as_secs_f64()
    );
    Ok(())
}

#[cfg(test)]
mod boundary_tests {
    use super::*;

    fn recipe() -> Value {
        let indices: Vec<usize> = (0..240).collect();
        let batches: Vec<_> = indices.chunks(10).collect();
        let pairs: Vec<_> = indices.chunks(2).collect();
        let orders: std::collections::BTreeMap<String, Value> = (0..=240)
            .map(|n| (n.to_string(), json!(vec![(0..n).collect::<Vec<_>>(); 20])))
            .collect();
        json!({"batches":batches,"pairs":pairs,"orders":orders,
            "bootstrap":vec![vec![(0..10).collect::<Vec<_>>();32];24],
            "weights":vec![vec![0.1;10];24]})
    }

    // SCENARIO-V849-AI2SCIENCE-RUST-3: cover safe, failed, and empty certificates.
    #[test]
    fn calibration_boundaries() -> Result<()> {
        let recipe = recipe();
        validate_recipe(&recipe)?;
        for (score, loss, certified) in [(0., 0., true), (0., 1., false), (1., 0., false)] {
            let policy = calibrate(
                &vec![score; 240],
                &vec![loss; 240],
                &[0., 0.5],
                &vec![score; 900],
                &recipe,
            )?;
            let target = field(field(&policy, "ecrc")?, "0.1")?;
            assert_eq!(threshold(target)?.is_some(), certified);
            let target = field(field(&policy, "fst_cp")?, "0.1")?;
            assert_eq!(threshold(target)?.is_some(), certified);
        }
        assert!(calibrate(&[], &[], &[], &[], &recipe).is_err());
        assert!(validate_recipe(&json!({"batches":[],"bootstrap":[],"weights":[]})).is_err());
        assert!(betting(&[0.5], &[], 0.1, &recipe).is_err());
        assert!(add(usize::MAX, 1).is_err());
        assert!(integer(&json!(-1)).is_err());
        Ok(())
    }

    // SCENARIO-V849-AI2SCIENCE-RUST-2: malformed heads cannot reach unchecked access.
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
