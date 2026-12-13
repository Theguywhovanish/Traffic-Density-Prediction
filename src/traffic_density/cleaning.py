"""Causal flow-only cleaning with optional explicitly verified junctions.

The repository's distance.csv is a neighbor graph, not road topology, so it is
never used for flow conservation. Without a verified junction file, missing
flow uses bounded last-observation carry-forward; occupancy and speed stay
missing. Internal arrays may contain NaN, but event serialization uses null.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import numpy as np


@dataclass
class CleanResult:
    values: np.ndarray
    observed_mask: np.ndarray
    provenance: list[dict[str, Any]]

    def event_observations(self, sensor_ids: list[int] | None = None) -> list[dict[str, Any]]:
        ids = sensor_ids if sensor_ids is not None else list(range(len(self.values)))
        rows = []
        for sid in ids:
            row: dict[str, Any] = {"sensor_id": int(sid)}
            for channel, name in enumerate(("flow", "occupancy", "speed")):
                value = float(self.values[sid, channel])
                row[name] = value if np.isfinite(value) else None
                row[f"{name}_observed"] = bool(self.observed_mask[sid, channel])
            rows.append(row)
        return rows


class VerifiedTopology(list[dict[str, Any]]):
    def __init__(self, junctions: list[dict[str, Any]], source: str):
        super().__init__(junctions)
        self.source = source


def load_verified_topology(path: str | Path | None, sensors: int) -> VerifiedTopology:
    """Load user-verified junction constraints; arbitrary distance edges are rejected."""
    if path is None:
        return VerifiedTopology([], "")
    path = Path(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("verified") is not True or not payload.get("source"):
        raise ValueError("topology must declare verified=true and cite its source")
    junctions = payload.get("junctions")
    if not isinstance(junctions, list):
        raise ValueError("topology requires a junctions list")
    normalized = []
    for junction in junctions:
        incoming = junction.get("incoming", [])
        outgoing = junction.get("outgoing", [])
        members = incoming + outgoing
        if (not junction.get("id") or not incoming or not outgoing
                or any(not isinstance(node, int) or not 0 <= node < sensors for node in members)
                or len(set(members)) != len(members)):
            raise ValueError(f"invalid junction definition: {junction!r}")
        normalized.append({"id": str(junction["id"]), "incoming": incoming, "outgoing": outgoing})
    return VerifiedTopology(normalized, str(payload["source"]))


def _last_valid_prior(history_flow: np.ndarray, history_steps: np.ndarray,
                      tick: int, max_age: int) -> tuple[np.ndarray, np.ndarray]:
    sensors = history_flow.shape[1]
    prior = np.full(sensors, np.nan, dtype=np.float64)
    source_step = np.full(sensors, -1, dtype=np.int64)
    if history_flow.size == 0:
        return prior, source_step
    for sid in range(sensors):
        valid = np.flatnonzero(np.isfinite(history_flow[:, sid]) & (history_steps < tick))
        if valid.size:
            ix = int(valid[-1])
            age = tick - int(history_steps[ix])
            if 0 < age <= max_age:
                prior[sid] = max(0.0, float(history_flow[ix, sid]))
                source_step[sid] = int(history_steps[ix])
    return prior, source_step


def _historical_split_share(junction: dict[str, Any], history_flow: np.ndarray,
                            history_steps: np.ndarray, tick: int) -> np.ndarray | None:
    incoming, outgoing = junction["incoming"], junction["outgoing"]
    if len(incoming) != 1 or len(outgoing) < 2 or history_flow.size == 0:
        return None
    valid_rows = np.flatnonzero(history_steps < tick)
    shares = []
    for ix in valid_rows:
        values = history_flow[ix]
        branch = values[outgoing]
        total = float(np.sum(branch))
        if (np.isfinite(values[incoming[0]]) and values[incoming[0]] > 0
                and np.isfinite(branch).all() and total > 0):
            shares.append(branch / total)
    if not shares:
        return None
    result = np.median(np.stack(shares), axis=0)
    total = result.sum()
    return result / total if total > 0 else None


def clean_tick(raw: np.ndarray, tick: int, history_flow: np.ndarray,
               history_steps: np.ndarray, topology: VerifiedTopology | None = None,
               max_age_steps: int = 6, regularization: float = 1.0,
               residual_tolerance: float = 0.35, *,
               junction_flows: dict[str, np.ndarray] | None = None,
               junction_residuals: dict[str, float] | None = None,
               target_sensor_count: int | None = None) -> CleanResult:
    """Impute missing flow causally; retain observed zeros and other true values.

    Graph equations are solved simultaneously for all eligible missing nodes.
    Any unstable/inconsistent solve falls back to a bounded causal prior.
    """
    raw = np.asarray(raw, dtype=np.float64)
    history_flow = np.asarray(history_flow, dtype=np.float64)
    history_steps = np.asarray(history_steps, dtype=np.int64)
    if raw.ndim != 2 or raw.shape[1] != 3:
        raise ValueError("raw tick must have shape [sensor,3]")
    if history_flow.ndim != 2 or history_flow.shape[1] != raw.shape[0] or len(history_flow) != len(history_steps):
        raise ValueError("history flow and step dimensions do not match the current tick")
    if np.any(history_steps >= tick):
        raise ValueError("cleaner history must contain only ticks strictly before the current tick")
    if topology is not None and not isinstance(topology, VerifiedTopology):
        raise ValueError("junction constraints must come from load_verified_topology()")
    result = raw.copy()
    observed = np.isfinite(raw)
    target_count = len(raw) if target_sensor_count is None else target_sensor_count
    missing = np.flatnonzero(~observed[:target_count, 0])
    provenance: list[dict[str, Any]] = []
    if not len(missing):
        return CleanResult(result, observed, provenance)

    prior, source_steps = _last_valid_prior(history_flow, history_steps, tick, max_age_steps)
    eligible = np.isfinite(prior)
    prior_values = prior.copy()
    junctions = topology or []

    # Estimate branch shares exclusively from earlier complete split samples.
    for junction in junctions:
        known_flow = (junction_flows or {}).get(junction["id"], raw[:, 0])
        share = _historical_split_share(junction, history_flow, history_steps, tick)
        if share is None:
            continue
        entry = junction["incoming"][0]
        branches = junction["outgoing"]
        if np.isfinite(known_flow[entry]):
            for branch, ratio in zip(branches, share):
                if branch in missing and not eligible[branch]:
                    prior_values[branch] = max(0.0, float(known_flow[entry]) * float(ratio))
                    eligible[branch] = True

    # Only sensors in reviewed equations participate in the solve.
    members_in_graph = {sid for j in junctions for sid in j["incoming"] + j["outgoing"]}
    solve_nodes = [sid for sid in missing if sid in members_in_graph]
    solved = False
    solved_nodes: set[int] = set()
    junction_sources: dict[int, set[str]] = {}
    if len(solve_nodes) and junctions:
        node_ix = {int(sid): ix for ix, sid in enumerate(solve_nodes)}
        equations: list[np.ndarray] = []
        rhs: list[float] = []
        for junction in junctions:
            known_flow = (junction_flows or {}).get(junction["id"], raw[:, 0])
            row = np.zeros(len(solve_nodes), dtype=np.float64)
            known_sum = 0.0
            members = [(sid, 1.0) for sid in junction["incoming"]] + [(sid, -1.0) for sid in junction["outgoing"]]
            for sid, coeff in members:
                if sid in node_ix:
                    row[node_ix[sid]] += coeff
                elif np.isfinite(known_flow[sid]):
                    known_sum += coeff * float(known_flow[sid])
                else:
                    row = np.zeros(len(solve_nodes), dtype=np.float64)
                    break
            if np.any(row):
                equations.append(row)
                rhs.append((junction_residuals or {}).get(junction["id"], 0.0) - known_sum)
                for sid, coeff in members:
                    if coeff and sid in node_ix:
                        junction_sources.setdefault(sid, set()).add(junction["id"])
        if equations:
            matrix = np.stack(equations)
            target = np.asarray(rhs)
            prior_vector = np.nan_to_num(prior_values[solve_nodes], nan=0.0)
            # Missing history is not evidence of zero flow. Penalize deviations
            # only from actual priors and leave non-identifiable flows unknown.
            penalties = np.sqrt(regularization) * eligible[solve_nodes]
            augmented = np.vstack((matrix, np.diag(penalties)))
            augmented_target = np.concatenate((target, penalties * prior_vector))
            null_projector = np.eye(len(solve_nodes)) - np.linalg.pinv(augmented) @ augmented
            identifiable = np.linalg.norm(null_projector, axis=1) < 1e-8
            # Solve the regularized nonnegative least-squares objective by
            # projected gradient descent; clipping an unconstrained solution
            # would not in general solve the constrained problem.
            gram = augmented.T @ augmented
            vector = augmented.T @ augmented_target
            lipschitz = max(float(np.linalg.norm(gram, ord=2)), 1e-9)
            candidate = prior_vector.copy()
            converged = False
            for _ in range(500):
                updated = np.maximum(0.0, candidate - (gram @ candidate - vector) / lipschitz)
                if np.linalg.norm(updated - candidate) <= 1e-7 * (1.0 + np.linalg.norm(candidate)):
                    candidate = updated
                    converged = True
                    break
                candidate = updated
            residual = np.linalg.norm(matrix @ candidate - target) / max(np.linalg.norm(target), 1.0)
            if converged and np.isfinite(candidate).all() and residual <= residual_tolerance:
                solved_nodes = {int(sid) for ix, sid in enumerate(solve_nodes)
                                if identifiable[ix] and np.any(np.abs(matrix[:, ix]) > 0)}
                if solved_nodes:
                    solved = True
                    for ix, sid in enumerate(solve_nodes):
                        if int(sid) in solved_nodes:
                            result[sid, 0] = np.float32(candidate[ix])

    for sid in missing:
        method = "junction_constrained_nnls" if solved and int(sid) in solved_nodes else "causal_last_observation"
        value = result[sid, 0]
        if not np.isfinite(value) and eligible[sid]:
            result[sid, 0] = prior_values[sid]
            value = result[sid, 0]
        if np.isfinite(value):
            source = int(source_steps[sid]) if source_steps[sid] >= 0 else None
            source_junctions = sorted(junction_sources.get(int(sid), set())) if method.startswith("junction") else []
            source_sensors = sorted({node for junction in junctions if junction["id"] in source_junctions
                                     for node in junction["incoming"] + junction["outgoing"]})
            if not source_sensors and source is not None:
                source_sensors = [int(sid)]
            provenance.append({"sensor_id": int(sid), "tick": int(tick), "channel": "flow",
                               "value": float(value), "method": method,
                               "junction_ids": source_junctions,
                               "source_sensors": source_sensors,
                               "source_tick": source,
                               "prior_age_steps": int(tick - source) if source is not None else None,
                               "fallback": method == "causal_last_observation"})
        # Occupancy/speed remain missing. Do not manufacture density from them.
    return CleanResult(result.astype(np.float32), observed, provenance)


def clean_event(event: dict[str, Any], history_flow: np.ndarray,
                history_steps: np.ndarray, topology: VerifiedTopology | None = None,
                max_age_steps: int = 6) -> dict[str, Any]:
    """Clean a nullable v2 (or complete v1) tick before feature extraction.

    The returned event is schema v2, preserves nulls for missing occupancy and
    speed, and includes observed masks plus per-imputation provenance.
    """
    from traffic_density.deploy.contracts import tick_to_partial_array

    raw, _ = tick_to_partial_array(event)
    result = clean_tick(raw, int(event["step"]), history_flow, history_steps,
                        topology=topology, max_age_steps=max_age_steps)
    cleaned = dict(event)
    cleaned["version"] = 2
    cleaned["observations"] = result.event_observations()
    cleaned["imputation_provenance"] = result.provenance
    return cleaned


def audit_case(flow: np.ndarray, incoming: list[int], outgoing: list[int], target: int,
               val_start: int, test_start: int) -> dict[str, float | int]:
    """Hide target[t] independently at each t. All other branches must be observed."""
    if not 0 < val_start < test_start < len(flow):
        raise ValueError("Expected nonempty chronological splits")
    if target in outgoing:
        positive, negative = incoming, outgoing
    elif target in incoming:
        positive, negative = outgoing, incoming
    else:
        raise ValueError("Target is outside this junction")
    # Balance equation assumes negligible storage change over one tick.
    others = [i for i in negative if i != target]
    balance = flow[:, positive].sum(axis=1) - flow[:, others].sum(axis=1)
    truth = flow[val_start:, target]
    prior = flow[val_start - 1:-1, target]
    estimate = balance[val_start:]
    n_val = test_start - val_start

    def errors(weight):
        blended = np.maximum(0, prior + weight * (estimate - prior))
        return np.abs(blended - truth)

    # Minimize validation MAE, breaking ties in favor of the temporal prior.
    weight = min(np.linspace(0, 1, 21), key=lambda w: errors(w)[:n_val].mean())
    return {
        "target": target, "test_ticks": len(truth) - n_val,
        "prior_mae": errors(0)[n_val:].mean(),
        "balance_mae": errors(1)[n_val:].mean(),
        "validation_weight": weight,
        "blend_mae": errors(weight)[n_val:].mean(),
        "negative_balance_fraction": (estimate[n_val:] < 0).mean(),
    }
