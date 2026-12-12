#![forbid(unsafe_code)]
#![deny(
    clippy::indexing_slicing,
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic
)]
//! REQ-V855-MUSR-RUST-2: checked bounds prevent malformed inputs from causing panics.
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

fn cp_upper_delta(k: usize, n: usize, delta: f64) -> Result<Value> {
    ensure(k <= n && n <= 90, "binomial counts")?;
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

fn threshold(lane: &Value) -> Result<Option<f64>> {
    let value = field(lane, "threshold")?;
    if value.is_null() {
        Ok(None)
    } else {
        Ok(Some(number(value)?))
    }
}
fn selected(p: f64, cut: Option<f64>) -> bool {
    cut.is_some_and(|t| p <= t)
}
fn decisions(values: &[f64], cut: Option<f64>) -> Vec<bool> {
    values.iter().map(|p| selected(*p, cut)).collect()
}
fn linear_quantile(values: &[f64], q: f64) -> Result<f64> {
    ensure(
        !values.is_empty() && q.is_finite() && (0.0..=1.0).contains(&q),
        "quantile input",
    )?;
    let mut ordered = values.to_vec();
    ordered.sort_by(f64::total_cmp);
    let position = (ordered.len() - 1) as f64 * q;
    let lo = position.floor() as usize;
    let hi = position.ceil() as usize;
    let a = *at(&ordered, lo)?;
    let b = *at(&ordered, hi)?;
    let t = position - lo as f64;
    finite(if t < 0.5 {
        a + (b - a) * t
    } else {
        b - (b - a) * (1. - t)
    })
}
fn proxy(rows: &[Value], p: &[f64], choice: &Value) -> Result<Value> {
    ensure(rows.len() == p.len(), "proxy shape")?;
    let means = numbers(field(choice, "mean")?)?;
    let scales = numbers(field(choice, "std")?)?;
    ensure(
        means.len() == scales.len()
            && scales.iter().all(|s| *s > 0.)
            && num(choice, "margin_std")? > 0.,
        "proxy scales",
    )?;
    let mut geoca = Vec::new();
    let mut shift = Vec::new();
    let mut tecp = Vec::new();
    let mut scope = Vec::new();
    for (row, probability) in rows.iter().zip(p) {
        let features = field(row, "features")?;
        let mut x = numbers(field(features, "fes_proxy_energy")?)?;
        x.extend(numbers(field(features, "rank_gap_energy")?)?);
        ensure(x.len() == means.len() && !x.is_empty(), "proxy dimension")?;
        let squared: Vec<f64> = x
            .iter()
            .zip(&means)
            .zip(&scales)
            .map(|((v, m), s)| ((v - m) / s).powi(2))
            .collect();
        let distance = finite((pairwise_sum(&squared)? / x.len() as f64).sqrt())?;
        let logit =
            (probability.clamp(1e-15, 1. - 1e-15) / (1. - probability).clamp(1e-15, 1.)).ln();
        let consistency = *at(&numbers(field(features, "shift_jev_top1_consistency")?)?, 0)?;
        let margin = *at(&numbers(field(features, "shift_jev_margin_abs_delta")?)?, 0)?;
        shift.push(sigmoid(
            logit
                + 0.25 * (1. - consistency)
                + 0.25 * (margin - num(choice, "margin_mean")?) / num(choice, "margin_std")?,
        )?);
        geoca.push(sigmoid(logit + 0.25 * distance)?);
        tecp.push(*at(
            &numbers(field(features, "conditional_tecp_entropy")?)?,
            0,
        )?);
        let p = probability.clamp(1e-15, 1. - 1e-15);
        scope.push(finite(-(p * p.ln() + (1. - p) * (-p).ln_1p()))?);
    }
    Ok(json!({"fst_cp":p,"shift_jev":shift,"geoca":geoca,"tecp":tecp,"scope":scope}))
}
fn validate_recipe(recipe: &Value) -> Result<()> {
    let batches = array(field(recipe, "batches")?)?;
    let boot = array(field(recipe, "bootstrap")?)?;
    let pairs = array(field(recipe, "pairs")?)?;
    ensure(
        batches.len() == 9 && boot.len() == 9 && pairs.len() == 45,
        "recipe shape",
    )?;
    let mut all = Vec::new();
    for (batch, draws) in batches.iter().zip(boot) {
        let batch = integers(batch)?;
        ensure(batch.len() == 10, "batch shape")?;
        all.extend(batch);
        let draws = array(draws)?;
        ensure(draws.len() == 32, "bootstrap shape")?;
        for draw in draws {
            let draw = integers(draw)?;
            ensure(
                draw.len() == 10 && draw.iter().all(|i| *i < 10),
                "bootstrap bounds",
            )?;
        }
    }
    permutation(&all, 90)?;
    let mut all = Vec::new();
    for pair in pairs {
        let pair = integers(pair)?;
        ensure(pair.len() == 2, "pair shape")?;
        all.extend(pair);
    }
    permutation(&all, 90)
}
fn cascade(p: &[f64], ent: &[f64], y: &[f64], cuts: &Value) -> Result<Value> {
    let mut candidates = Vec::new();
    for q in [0.2, 0.4, 0.6, 0.8] {
        let cut = linear_quantile(&numbers(field(cuts, "fst_cp")?)?, q)?;
        let entropy = linear_quantile(&numbers(field(cuts, "tecp")?)?, q)?;
        let mut unresolved = 0.;
        let mut gain = 0.;
        for i in 120..150 {
            let first = *at(p, i)? <= cut;
            let second = !first && *at(ent, i)? <= entropy;
            unresolved += f64::from(!first);
            gain += f64::from(first || second) * (1. - at(y, i - 120)?);
        }
        let cost = finite((1. + 0.25 * unresolved / 30.) / (gain / 30.).max(1e-12))?;
        candidates.push(json!({"item_cut":cut,"entropy_cut":entropy,"cost_efficiency":cost}));
    }
    let mut index = 0;
    let mut best = num(at(&candidates, 0)?, "cost_efficiency")?;
    for (i, candidate) in candidates.iter().enumerate().skip(1) {
        let cost = num(candidate, "cost_efficiency")?;
        // Keep the first candidate when roundoff makes equal costs differ by a few ULPs.
        if cost < best && best - cost > 8. * f64::EPSILON * best.abs().max(cost.abs()) {
            index = i;
            best = cost;
        }
    }
    let chosen = at(&candidates, index)?;
    let cut = num(chosen, "item_cut")?;
    let entropy = num(chosen, "entropy_cut")?;
    let first: Vec<bool> = p.iter().map(|v| *v <= cut).collect();
    let second: Vec<bool> = first
        .iter()
        .zip(ent)
        .map(|(a, e)| !a && *e <= entropy)
        .collect();
    let mut stages = Vec::new();
    for (stage, mask, lo, hi) in [(1, &first, 30, 60), (2, &second, 60, 90)] {
        let mut errors = 0;
        for j in lo..hi {
            errors += usize::from(*at(mask, 120 + j)? && *at(y, j)? == 1.);
        }
        let risk = (errors + 1) as f64 / 31.;
        stages.push(json!({"stage":stage,"support":30,"errors":errors,
            "corrected_risk":risk,"local_budget":0.05,"passed":risk<=0.05}));
    }
    let certified = stages
        .iter()
        .all(|s| s.get("passed").and_then(Value::as_bool) == Some(true));
    let accepts: Vec<bool> = first
        .iter()
        .zip(second)
        .map(|(a, b)| (*a || b) && certified)
        .collect();
    Ok(
        json!({"selected_candidate":chosen,"candidate_grid":candidates,"selected_index":index,
        "stages":stages,"certified":certified,"accepts":accepts,
        "selection_indices":(0..30).collect::<Vec<_>>(),
        "stage_certification_indices":[(30..60).collect::<Vec<_>>(),(60..90).collect::<Vec<_>>()]}),
    )
}
fn actions(p: &[f64], cut: Option<f64>, q: f64) -> Result<Vec<Value>> {
    let mut result = Vec::new();
    for (lo, hi) in [(0, 120), (120, 210), (210, 300)] {
        let block = p.get(lo..hi).ok_or("BCEA shape")?;
        let mut order: Vec<_> = block
            .iter()
            .enumerate()
            .filter(|(_, v)| !selected(**v, cut))
            .map(|(i, v)| (i, (*v - 0.5).abs()))
            .collect();
        order.sort_by(|a, b| a.1.total_cmp(&b.1));
        let requested: BTreeSet<_> = order
            .iter()
            .take(block.len() / 5)
            .map(|(i, _)| *i)
            .collect();
        for (i, v) in block.iter().enumerate() {
            let action = if selected(*v, cut) {
                "accept"
            } else if requested.contains(&i) {
                "escalate_evidence"
            } else {
                "abstain"
            };
            result.push(
                json!({"action":action,"confidence":1.-v,"lower":(v-q).max(0.),
                "upper":(v+q).min(1.),"evidence_acquired":false}),
            );
        }
    }
    Ok(result)
}
fn calibrate(
    rows: &[Value],
    p: &[f64],
    y: &[f64],
    choice: &Value,
    recipe: &Value,
) -> Result<Value> {
    let cp = p.get(120..210).ok_or("CAL shape")?;
    let scores = proxy(rows, p, choice)?;
    let cuts = field(choice, "cuts")?;
    let mut result = Map::new();
    for lane in ["fst_cp", "shift_jev", "geoca", "cic"] {
        let key = if lane == "cic" { "fst_cp" } else { lane };
        let values = numbers(field(&scores, key)?)?;
        let candidates = numbers(field(cuts, key)?)?;
        ensure(
            !candidates.is_empty()
                && candidates.windows(2).all(|w| w.first() < w.last())
                && candidates.iter().all(|v| (0.0..=1.0).contains(v)),
            "candidate bounds",
        )?;
        let mut grid = Vec::new();
        for cut in &candidates {
            let mut count = 0;
            let mut errors = 0;
            for (v, label) in values.get(120..210).ok_or("CAL scores")?.iter().zip(y) {
                if v <= cut {
                    count += 1;
                    errors += usize::from(*label == 1.);
                }
            }
            let adjusted = if lane == "shift_jev" || lane == "cic" {
                0.05 / candidates.len() as f64
            } else {
                0.05
            };
            grid.push(
                json!({"threshold":cut,"accepted_count":count,"errors":errors,
                "cp_upper":cp_upper_delta(errors,count,adjusted)?}),
            );
        }
        let mut policy = prefix(&grid, 0.1, "cp_upper", 29)?;
        if lane == "shift_jev" || lane == "cic" {
            let minimum = if lane == "cic" { 1 } else { 29 };
            let mut chosen = None;
            for row in &grid {
                if integer(field(row, "accepted_count")?)? >= minimum
                    && !field(row, "cp_upper")?.is_null()
                    && num(row, "cp_upper")? <= 0.1
                {
                    chosen = Some(num(row, "threshold")?);
                }
            }
            policy = json!({"threshold":chosen,"grid":grid,"fixed_sequence":false});
        }
        let cut = threshold(&policy)?;
        let mut view = policy.as_object().ok_or("policy object")?.clone();
        if lane == "cic" {
            view.remove("fixed_sequence");
        }
        view.insert("accepts".into(), json!(decisions(&values, cut)));
        result.insert(lane.into(), Value::Object(view));
    }
    let ent = numbers(field(&scores, "tecp")?)?;
    let q = quantile(ent.get(120..210).ok_or("entropy CAL")?)?;
    result.insert(
        "tecp".into(),
        json!({"entropy_cutoff":q,"quantile_rank":82,"accepts":decisions(&ent,Some(q))}),
    );
    let groups: BTreeSet<_> = rows
        .iter()
        .map(|r| {
            field(r, "subtask")?
                .as_str()
                .ok_or_else(|| "subtask".into())
        })
        .collect::<Result<BTreeSet<&str>>>()?;
    let mut bounds = Map::new();
    let mut accepts = vec![false; 300];
    for group in groups {
        let mut residual = Vec::new();
        for ((row, v), label) in rows.get(120..210).ok_or("CPR CAL")?.iter().zip(cp).zip(y) {
            if field(row, "subtask")?.as_str() == Some(group) {
                residual.push(if *label == 1. { 1. - v } else { *v });
            }
        }
        let rank = ((residual.len() + 1) as f64 * 0.9).ceil() as usize;
        let q = if rank <= residual.len() {
            Some(quantile(&residual)?)
        } else {
            None
        };
        bounds.insert(
            group.into(),
            json!({"support":residual.len(),"cutoff":q,"quantile_rank":rank}),
        );
        for ((row, v), accept) in rows.iter().zip(p).zip(&mut accepts) {
            if field(row, "subtask")?.as_str() == Some(group) {
                *accept = q.is_some_and(|q| *v <= q && 1. - v > q);
            }
        }
    }
    result.insert("cpr".into(), json!({"groups":bounds,"accepts":accepts}));
    result.insert("compcrc".into(), cascade(p, &ent, y, cuts)?);
    let mut sorted = cp.to_vec();
    sorted.sort_by(f64::total_cmp);
    let stage = *at(&sorted, 72)?;
    let epsilon = (40_f64.ln() / 180.).sqrt();
    let lower = (cp.iter().filter(|v| **v <= stage).count() as f64 / 90. - epsilon).max(0.);
    ensure(lower > 0., "coverage lower bound")?;
    let mut scrc = Vec::new();
    let mut bbcrc = Vec::new();
    let mut betting = Vec::new();
    for cut in numbers(field(cuts, "fst_cp")?)? {
        let losses: Vec<f64> = cp
            .iter()
            .zip(y)
            .map(|(v, y)| if *v <= cut { *y } else { 0. })
            .collect();
        let count = cp.iter().filter(|v| **v <= cut).count();
        let errors = losses.iter().sum::<f64>() as usize;
        if cut <= stage {
            scrc.push(
                json!({"threshold":cut,"accepted_count":count,"errors":errors,
            "upper":((errors+1) as f64/(91.*lower)).min(1.)}),
            );
        }
        let mut boot = Vec::new();
        for (batch, draws) in array(field(recipe, "batches")?)?
            .iter()
            .zip(array(field(recipe, "bootstrap")?)?)
        {
            let batch = integers(batch)?;
            let mut sum = 0.;
            for draw in array(draws)? {
                for j in integers(draw)? {
                    sum += at(&losses, *at(&batch, j)?)?;
                }
            }
            boot.push(sum / 320.);
        }
        bbcrc.push(json!({"threshold":cut,"accepted_count":count,"errors":errors,"upper":(pairwise_sum(&boot)?+1.)/10.}));
        let ordered: Vec<f64> = cp
            .iter()
            .zip(y)
            .filter(|(v, _)| **v <= cut)
            .map(|(_, y)| *y)
            .collect();
        let mut logs = Vec::new();
        let mut accumulated = 0.;
        for (i, label) in ordered.iter().enumerate() {
            let stake = if i == 0 {
                0.
            } else {
                ((0.1 - accumulated / i as f64) / 0.09).clamp(0., 0.5)
            };
            logs.push((stake * (0.1 - label)).ln_1p());
            accumulated += label;
        }
        let wealth = pairwise_sum(&logs)?;
        betting.push(
            json!({"threshold":cut,"accepted_count":count,"errors":errors,
            "logwealth":wealth,"upper":if wealth>=20_f64.ln() {0.} else {1.}}),
        );
    }
    let scope = numbers(field(&scores, "scope")?)?;
    let mut scope_grid = Vec::new();
    for cut in numbers(field(cuts, "scope")?)? {
        let selected: Vec<bool> = scope
            .get(120..210)
            .ok_or("scope CAL")?
            .iter()
            .map(|v| *v <= cut)
            .collect();
        let terms: Vec<f64> = selected
            .iter()
            .zip(cp)
            .zip(y)
            .map(|((s, p), y)| f64::from(*s) * (f64::from((*p >= 0.5) != (*y == 1.)) - 0.1))
            .collect();
        let linear = pairwise_sum(&terms)?;
        scope_grid.push(
            json!({"threshold":cut,"accepted_count":selected.iter().filter(|v| **v).count(),
            "linear_sum":linear,"upper":if linear<=-1. {0.} else {1.}}),
        );
    }
    for (name, grid) in [
        ("scrc_i", scrc),
        ("bbcrc", bbcrc),
        ("betting_ecrc", betting),
        ("scope", scope_grid),
    ] {
        let mut lane = prefix(&grid, 0.1, "upper", 0)?
            .as_object()
            .ok_or("prefix object")?
            .clone();
        let cut = threshold(&Value::Object(lane.clone()))?;
        lane.insert(
            "accepts".into(),
            json!(decisions(if name == "scope" { &scope } else { p }, cut)),
        );
        if name == "scrc_i" {
            lane.insert("coverage_lcb".into(), json!(lower));
            lane.insert("dkw_half_width".into(), json!(epsilon));
            lane.insert("selection_threshold".into(), json!(stage));
        }
        result.insert(name.into(), Value::Object(lane));
    }
    let weights: Vec<f64> = p.iter().map(|v| (-4. * v).exp()).collect();
    let terms: Vec<f64> = y
        .iter()
        .zip(weights.get(120..210).ok_or("evalue CAL")?)
        .map(|(y, w)| y * w)
        .collect();
    let denominator = pairwise_sum(&terms)?;
    let evalues: Vec<f64> = weights
        .iter()
        .map(|w| 91. * w / (denominator + w))
        .collect();
    let mut ordered = evalues.get(210..).ok_or("evalue TEST")?.to_vec();
    ordered.sort_by(|a, b| b.total_cmp(a));
    let mut cut = None;
    for (i, v) in ordered.iter().enumerate() {
        let threshold = 90. / (0.1 * (i + 1) as f64);
        if *v >= threshold {
            cut = Some(threshold);
        }
    }
    let accepts: Vec<bool> = evalues
        .iter()
        .enumerate()
        .map(|(i, v)| i >= 210 && cut.is_some_and(|q| *v >= q))
        .collect();
    result.insert(
        "score".into(),
        json!({"generalized_evalues":evalues,"accepts":accepts}),
    );
    let residual: Vec<f64> = cp.iter().zip(y).map(|(p, y)| (y - p).abs()).collect();
    let residual_cut = quantile(&residual)?;
    let base = field(&Value::Object(result.clone()), "fst_cp")?.clone();
    result.insert("bcea".into(),json!({"residual_quantile":residual_cut,"actions":actions(p,threshold(&base)?,residual_cut)?}));
    let positive: Vec<f64> = residual.iter().map(|v| (4. * v).exp()).collect();
    let mut factors = Vec::new();
    for pair in array(field(recipe, "pairs")?)? {
        let indices = integers(pair)?;
        let a = *at(&positive, *at(&indices, 0)?)?;
        let b = *at(&positive, *at(&indices, 1)?)?;
        factors.push(2. * a / (a + b));
    }
    let logs: Vec<f64> = factors.iter().map(|v| v.ln()).collect();
    let total = pairwise_sum(&positive)?;
    let marginal: Vec<f64> = p
        .iter()
        .map(|v| {
            let value = (4. * v).exp();
            91. * value / (total + value)
        })
        .collect();
    result.insert("slice".into(),json!({"paired_factors":factors,"paired_final_logwealth":pairwise_sum(&logs)?,"marginal_evalues":marginal}));
    Ok(Value::Object(result))
}
fn evaluate(input: &Value) -> Result<Value> {
    let heads = field(input, "heads")?.as_object().ok_or("heads object")?;
    let rows = array(field(input, "rows")?)?;
    let y = numbers(field(input, "cal_losses")?)?;
    let recipe = field(input, "recipes")?;
    ensure(
        heads.len() == 31
            && heads.contains_key("hallufield_thermo_energy")
            && rows.len() == 300
            && y.len() == 90
            && y.iter().all(|v| *v == 0. || *v == 1.),
        "population drift",
    )?;
    let choices = field(input, "choices")?
        .as_object()
        .ok_or("choices object")?;
    ensure(heads.keys().eq(choices.keys()), "head choices drift")?;
    validate_recipe(recipe)?;
    let mut ids = BTreeSet::new();
    for (i, row) in rows.iter().enumerate() {
        let role = if i < 120 {
            "TRAIN120"
        } else if i < 210 {
            "CAL90"
        } else {
            "TEST90"
        };
        ensure(
            field(row, "static_role")?.as_str() == Some(role)
                && integer(field(row, "selection_order")?)? == i
                && row.get("label").is_none()
                && ids.insert(field(row, "item_id")?.as_str().ok_or("item id")?),
            "row identity",
        )?;
    }
    let mut predictions: Vec<Value> = rows
        .iter()
        .map(|row| {
            Ok(json!({"item_id":field(row,"item_id")?,
        "static_role":field(row,"static_role")?,"arms":{}}))
        })
        .collect::<Result<_>>()?;
    let mut diagnostics = Map::new();
    for (name, head) in heads {
        eprintln!(
            "[exp10160] phase=rust_head_{name} timestamp={:?}",
            std::time::SystemTime::now()
        );
        let p = rows
            .iter()
            .map(|r| probability(head, r))
            .collect::<Result<Vec<_>>>()?;
        let policy = calibrate(
            rows,
            &p,
            &y,
            field(input, "choices")?.get(name).ok_or("head choice")?,
            recipe,
        )?;
        for (i, (row, p)) in predictions.iter_mut().zip(p).enumerate() {
            let mut accepts = Map::new();
            for (lane, view) in policy.as_object().ok_or("policy object")? {
                if let Some(values) = view.get("accepts") {
                    accepts.insert(lane.clone(), at(array(values)?, i)?.clone());
                }
            }
            let arm = json!({"probability":p,"accepts":accepts,
                "bcea":at(array(field(field(&policy,"bcea")?,"actions")?)?,i)?,
                "slice_evalue":at(array(field(field(&policy,"slice")?,"marginal_evalues")?)?,i)?});
            row.get_mut("arms")
                .and_then(Value::as_object_mut)
                .ok_or("row arms")?
                .insert(name.clone(), arm);
        }
        diagnostics.insert(name.clone(), policy);
    }
    Ok(json!({"rows":predictions,"diagnostics":diagnostics}))
}
fn main() -> Result<()> {
    let args: Vec<std::path::PathBuf> = env::args_os().skip(1).map(Into::into).collect();
    ensure(
        args.len() == 2,
        "usage: contrastive_energy_10160 INPUT OUTPUT",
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
        "[exp10160] phase=rust_complete timestamp={:?} elapsed_s={}",
        std::time::SystemTime::now(),
        began.elapsed().as_secs_f64()
    );
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    // SCENARIO-V855-MUSR-RUST-2: bad inputs return errors without panics.
    #[test]
    fn checked_inputs() -> Result<()> {
        assert!(at::<f64>(&[], 0).is_err());
        assert!(add(usize::MAX, 1).is_err());
        assert!(finite(f64::NAN).is_err());
        assert!(number(&json!("bad")).is_err());
        assert!(field(&json!({}), "missing").is_err());
        assert!(array(&json!({})).is_err());
        assert!(integer(&json!(-1)).is_err());
        assert!(raw(&json!({"kind":"bad"}), &json!({}), 0).is_err());
        assert!(permutation(&[0, 0], 2).is_err());
        assert!(evaluate(&json!({})).is_err());
        assert!(quantile(&[]).is_err());
        assert!(linear_quantile(&[], 0.5).is_err());
        assert!(proxy(&[], &[0.], &json!({})).is_err());
        assert!(validate_recipe(&json!({})).is_err());
        assert!(cp_upper_delta(4, 3, 0.05).is_err());
        assert_eq!(cp_upper_delta(0, 0, 0.05)?, Value::Null);
        assert_eq!(cp_upper_delta(3, 3, 0.05)?, json!(1.));
        Ok(())
    }
    // SCENARIO-V855-MUSR-RUST-3: exact ties use inclusive thresholds and stable actions.
    #[test]
    fn ulp_boundaries() -> Result<()> {
        assert_eq!(sigmoid(0.)?, 0.5);
        assert!(sigmoid(-1000.)? < 1e-100);
        assert!(sigmoid(f64::INFINITY).is_err());
        assert_eq!(pairwise_sum(&[1.; 300])?, 300.);
        assert_eq!(pairwise_sum(&[])?, 0.);
        assert!(pairwise_sum(&[f64::NAN]).is_err());
        assert_eq!(quantile(&[0.5; 90])?, 0.5);
        assert!(selected(0.5, Some(0.5)));
        assert!(!selected(f64::from_bits(0.5_f64.to_bits() + 1), Some(0.5)));
        assert!(!selected(0.5, None));
        let actions = actions(&[0.5; 300], None, 0.5)?;
        assert_eq!(field(at(&actions, 0)?, "action")?, "escalate_evidence");
        assert_eq!(field(at(&actions, 24)?, "action")?, "abstain");
        assert_eq!(linear_quantile(&[0., 1.], 0.6)?, 0.6);
        Ok(())
    }
}
