"""REQ-REPORT-9731-V822: add durable raw telemetry around the frozen learner.

Logical event clocks survive process death exactly. Wall clocks belong to the
external child receipts, so recovery comparison never depends on elapsed time.
"""

from __future__ import annotations

from copy import deepcopy
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
from scipy.special import expit

from carnot.memory import human_online_9099 as learner
from carnot.reporting.current_work_receipt import canonical_hash

Json = dict[str, Any]


def snapshot(state: Json, request: Json, stage: str, group: int) -> Json:
    """Store original matrix products; inverting clipped probabilities loses scale."""
    logits = {}
    for arm in learner.arms(request):
        print(f"[exp9731] before arm={arm} stage={stage} group={group}", flush=True)
        kind = "linear" if arm == "adaptive_linear" else "spline"
        scale = np.exp(-state["temperature"]["u"]) if arm == "temperature_only_spline" else 1
        logits[arm] = {
            role: (
                scale * (np.asarray(request[role + "_design"][kind]) @ state["coefficients"][arm])
            ).tolist()
            for role in ["online", "retention"]
        }
        print(f"[exp9731] after arm={arm} stage={stage} group={group}", flush=True)
    parameters = dict(
        coefficients=deepcopy(state["coefficients"]),
        accumulators=deepcopy(state["accumulators"]),
        temperature=deepcopy(state["temperature"]),
    )
    return dict(
        stage=stage,
        released_group=group,
        released_qid=request["online_qids"][group] if group >= 0 else None,
        logical_timestamp=len(state.get("events", [])),
        state_hash=canonical_hash(parameters),
        **parameters,
        logits=logits,
        probabilities={
            arm: {role: expit(np.asarray(z)).tolist() for role, z in roles.items()}
            for arm, roles in logits.items()
        },
    )


def apply(state: Json, request: Json, group: int, labels: list[int]) -> None:
    """Bracket the unchanged atomic update with label-free retained prediction drift."""
    before = snapshot(state, request, "pre_update", group)
    learner.feedback(state, request, group, labels)
    after = snapshot(state, request, "post_update", group)
    changes = {}
    for arm in learner.arms(request):
        p, q = [expit(np.asarray(z["logits"][arm]["retention"])) for z in [before, after]]
        shift = np.asarray(after["coefficients"][arm]) - before["coefficients"][arm]
        changes[arm] = dict(
            probability_change_ge_005=np.argwhere(np.abs(q - p) >= 0.05).tolist(),
            crossing_05=np.argwhere((p >= 0.5) != (q >= 0.5)).tolist(),
            mean_probability_drift=float(np.mean(np.abs(q - p))),
            spline_l2=float(np.linalg.norm(shift[8:])),
            bias_l2=float(abs(shift[0])),
            linear_l2=float(np.linalg.norm(shift[1:8])),
            temperature_shift=abs(after["temperature"]["u"] - before["temperature"]["u"])
            if arm == "temperature_only_spline"
            else 0.0,
        )
    after["label_free_changes"] = changes
    state["snapshots"].extend([before, after])
    state["events"].append(
        dict(
            kind="feedback",
            group=group,
            sealed_groups=state["query"],
            logical_timestamp=len(state["events"]),
            prediction_hash=canonical_hash(state["rows"]),
        )
    )


def drive(request: Json, directory: Path, labels: Path, *, crash: str = "") -> Json:
    """Persist all telemetry in the learner transaction so a retry has one effect."""
    learner.checked_request(request)
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    path = directory / "state.json"
    state = learner.initial(request)
    state["events"] = []
    state["snapshots"] = [snapshot(state, request, "initial", -1)]
    if path.exists():
        envelope = json.loads(path.read_bytes())
        state = envelope["state"]
        if envelope["sha256"] != canonical_hash(state) or state["request_hash"] != canonical_hash(
            request
        ):
            raise ValueError("resume_state")

    def hook(phase: str) -> None:
        """Use a real exit without Python cleanup at the three frozen boundaries."""
        if crash == phase and state["query"] == 3:
            print("[exp9731-child] hard_exit=" + phase, flush=True)
            os._exit(73)

    while state["phase"] != "done":
        if state["phase"] == "predict":
            state["rows"].extend(learner.predictions(state, request, "online", state["query"]))
            state["events"].append(
                dict(
                    kind="prediction",
                    group=state["query"],
                    sealed_groups=state["query"] + 1,
                    logical_timestamp=len(state["events"]),
                )
            )
            state["pending"].append(state["query"])
            state["query"] += 1
            state["phase"] = "release"
            learner.commit(path, state, hook, prediction=True)
            print(f"[exp9731-child] sealed={state['query']} pending={state['pending']}", flush=True)
        if state["phase"] == "release":
            group = state["query"] - 2
            if group in state["pending"]:
                ys = learner.release(state, request, labels, group)
                hook("after_feedback_receipt")
                apply(state, request, group, ys)
                learner.commit(path, state, hook)
            state["phase"] = "predict" if state["query"] < 5 else "drain"
            learner.commit(path, state, hook)
        if state["phase"] == "drain":
            if 4 in state["pending"]:
                apply(state, request, 4, learner.release(state, request, labels, 4))
            state["retention_rows"] = [
                r for g in range(100) for r in learner.predictions(state, request, "retention", g)
            ]
            state["phase"] = "done"
            learner.commit(path, state, hook)
    return state
