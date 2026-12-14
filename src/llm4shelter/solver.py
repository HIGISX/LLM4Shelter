"""Exact facility-location projection with lazily separated assignment cuts.

For binary opening decisions, nearest-facility assignment is represented by
theta_i >= alpha - sum_j max(alpha-d_ij, 0) x_j. Separation at each integer
incumbent makes this equivalent to the uncapacitated assignment formulation.
"""
from __future__ import annotations

import math
import os
import threading
import time

import gurobipy as gp
import numpy as np
import psutil
from gurobipy import GRB

ENV = None


def environment():
    global ENV
    if ENV is None:
        ENV = gp.Env(empty=True)
        ENV.setParam("OutputFlag", 0)
        ENV.start()
    return ENV


def evaluate(D, selected, w):
    if not len(selected):
        return {"cost_m": None, "p90_m": None, "max_m": None}
    distance = D[:, np.asarray(selected, int)].min(axis=1)
    order = np.argsort(distance, kind="stable")
    index = min(np.searchsorted(np.cumsum(w[order]), .9), len(w) - 1)
    return {"cost_m": float(w @ distance), "p90_m": float(distance[order[index]]),
            "max_m": float(distance.max())}


def greedy(D, w, p, allowed, reference=None, k=None, required=None):
    """Construct a feasible MIP start without determining final outcomes."""
    allowed = np.asarray(allowed, int)
    reference = set(reference or [])
    required = sorted(set(required or []))
    selected = required + [j for j in sorted(reference.intersection(allowed)) if j not in required]
    if len(selected) > p:
        selected = selected[:p]
    current = D[:, selected].min(axis=1) if selected else np.full(len(w), np.inf)
    while len(selected) < p:
        pool = np.asarray([j for j in allowed if j not in selected], int)
        if k is not None and len(set(selected) - reference) >= k:
            pool = np.asarray([j for j in pool if j in reference], int)
        if not len(pool):
            return []
        scores = w @ np.minimum(current[:, None], D[:, pool])
        new = int(pool[int(np.argmin(scores))])
        selected.append(new)
        current = np.minimum(current, D[:, new])
    return selected


def solve(D, w, p, allowed, *, reference=None, k=None, ceiling=None,
          minimize_replacements=False, start=None, time_limit=180, gap=.001, log_path=None,
          required=None):
    started = time.perf_counter()
    allowed = np.asarray(sorted(allowed), dtype=int)
    reference = set(reference or [])
    required = set(required or [])
    base = {"status": "INFEASIBLE", "has_solution": False, "selected": [], "cost_m": None,
            "p90_m": None, "max_m": None, "objective": None, "bound": None,
            "mip_gap": None, "replacements": None, "minimum_replacements_proven": False,
            "runtime_s": 0.0, "build_s": 0.0, "total_s": 0.0, "num_vars": 0,
            "num_constraints": 0, "lazy_cuts": 0, "user_cuts": 0, "peak_rss_mb": None}
    if (len(allowed) < p or len(required) > p or not required <= set(allowed)
            or (k is not None and max(p - len(reference.intersection(allowed)), len(required-reference)) > k)):
        return {**base, "status": "INFEASIBLE_CARDINALITY", "total_s": time.perf_counter() - started}
    if minimize_replacements and (not reference or ceiling is None):
        raise ValueError("Minimum-change optimization requires a reference and a distance ceiling")
    w = np.asarray(w, float)
    assert (w >= 0).all() and abs(w.sum() - 1) < 1e-10
    distances = np.asarray(D[:, allowed], float)
    n, m = distances.shape
    model = gp.Model("shelter_planning", env=environment())
    model.Params.OutputFlag = 0
    model.Params.Threads = 1
    model.Params.Seed = 0
    model.Params.ConcurrentMIP = 1
    model.Params.TimeLimit = time_limit
    model.Params.MIPGap = 1e-9 if minimize_replacements else gap
    model.Params.LazyConstraints = 1
    model.Params.PreCrush = 1
    model.Params.SoftMemLimit = 1.2
    if log_path is not None:
        model.Params.LogFile = os.path.relpath(log_path)
    x = model.addMVar(m, vtype=GRB.BINARY, name="open")
    theta = model.addMVar(n, lb=distances.min(axis=1), name="distance")
    model.addConstr(x.sum() == p, name="facility_count")
    local_index = {int(j): index for index, j in enumerate(allowed)}
    for j in sorted(required):
        model.addConstr(x[local_index[j]] == 1, name=f"required_{j}")
    replacements_coeff = np.asarray([int(j not in reference) for j in allowed], float)
    replacements = replacements_coeff @ x
    if k is not None:
        model.addConstr(replacements <= k, name="replacement_limit")
    if ceiling is not None:
        model.addConstr(w @ theta <= ceiling + 1e-6, name="distance_ceiling")
    model.setObjective(replacements if minimize_replacements else w @ theta, GRB.MINIMIZE)
    model.update()
    xv, tv = x.tolist(), theta.tolist()
    sorted_j = np.argsort(distances, axis=1, kind="stable")
    sorted_d = np.take_along_axis(distances, sorted_j, axis=1)
    previous_cuts = set()
    stats = {"lazy": 0, "user": 0, "root_rounds": 0}

    def cut(i, alpha):
        end = int(np.searchsorted(sorted_d[i], alpha - 1e-9, side="left"))
        js = sorted_j[i, :end]
        coeff = (alpha - distances[i, js]).tolist()
        return tv[i] + gp.LinExpr(coeff, [xv[j] for j in js]) >= float(alpha)

    # Valid initial cuts at low distance ranks strengthen the relaxation.
    for rank in sorted(set(min(m - 1, r) for r in (1, 3, 7, 15, 31))):
        for i in range(n):
            model.addConstr(cut(i, sorted_d[i, rank]))
            previous_cuts.add((i, float(sorted_d[i, rank])))
    initial = list(start or [])
    if (len(initial) != p or not set(initial) <= set(allowed) or not required <= set(initial)
            or (k is not None and len(set(initial) - reference) > k)):
        initial = greedy(D, w, p, allowed, reference, k, required)
    if initial and (ceiling is None or evaluate(D, initial, w)["cost_m"] <= ceiling + 1e-6):
        local = np.isin(allowed, initial)
        x.Start = local.astype(float)
        theta.Start = distances[:, local].min(axis=1)
    errors = []

    def callback(cbmodel, where):
        try:
            if where == GRB.Callback.MIPSOL:
                values = np.asarray(cbmodel.cbGetSolution(xv))
                theta_values = np.asarray(cbmodel.cbGetSolution(tv))
                chosen = np.flatnonzero(values > .5)
                if len(chosen) != p:
                    return
                actual = distances[:, chosen].min(axis=1)
                violated = np.flatnonzero(theta_values < actual - 1e-7)
                for i in violated:
                    cbmodel.cbLazy(cut(int(i), actual[i]))
                    stats["lazy"] += 1
            elif where == GRB.Callback.MIPNODE and stats["root_rounds"] < 5:
                if cbmodel.cbGet(GRB.Callback.MIPNODE_NODCNT) != 0 or cbmodel.cbGet(GRB.Callback.MIPNODE_STATUS) != GRB.OPTIMAL:
                    return
                stats["root_rounds"] += 1
                values = np.asarray(cbmodel.cbGetNodeRel(xv))
                theta_values = np.asarray(cbmodel.cbGetNodeRel(tv))
                sums = np.cumsum(values[sorted_j], axis=1)
                ranks = np.argmax(sums >= 1 - 1e-8, axis=1)
                for i, rank in enumerate(ranks):
                    alpha = float(sorted_d[i, rank])
                    end = int(rank)
                    ids = sorted_j[i, :end]
                    dual = alpha - float((alpha - distances[i, ids]) @ values[ids])
                    if theta_values[i] < dual - 1e-6:
                        cbmodel.cbCut(cut(i, alpha))
                        stats["user"] += 1
        except Exception as exc:
            errors.append(repr(exc))
            cbmodel.terminate()

    process = psutil.Process()
    peak = [process.memory_info().rss]
    done = threading.Event()

    def sample_memory():
        while not done.wait(.05):
            peak[0] = max(peak[0], process.memory_info().rss)

    sampler = threading.Thread(target=sample_memory, daemon=True)
    sampler.start()
    build_s = time.perf_counter() - started
    try:
        model.optimize(callback)
        if errors:
            raise RuntimeError("Assignment cut separation failed: " + "; ".join(errors))
        status = {2: "OPTIMAL", 3: "INFEASIBLE", 9: "TIME_LIMIT", 17: "MEM_LIMIT"}.get(model.Status, str(model.Status))
        has = model.SolCount > 0
        selected = allowed[np.asarray(x.X) > .5].tolist() if has else []
        bound = float(model.ObjBound) if abs(model.ObjBound) < 1e50 else None
        result = {**base, "status": status, "has_solution": has, "selected": selected,
                  "objective": float(model.ObjVal) if has else None, "bound": bound,
                  "mip_gap": float(model.MIPGap) if has and model.MIPGap < 1e50 else None,
                  "runtime_s": float(model.Runtime), "build_s": build_s,
                  "num_vars": int(model.NumVars), "num_constraints": int(model.NumConstrs),
                  "lazy_cuts": stats["lazy"], "user_cuts": stats["user"]}
        if has:
            assert len(selected) == p and set(selected) <= set(allowed)
            assert required <= set(selected)
            result.update(evaluate(D, selected, w))
            r = len(set(selected) - reference) if reference else None
            result["replacements"] = r
            assert k is None or r <= k
            assert ceiling is None or result["cost_m"] <= ceiling + 5e-5
            if not minimize_replacements:
                # A gap-terminated incumbent may retain theta values above
                # the nearest-facility distances. Reassignment tightens its
                # valid upper bound without changing the selected facilities.
                assert result["cost_m"] <= result["objective"] + 5e-5
                assert bound is None or bound <= result["cost_m"] + 5e-5
                result["distance_objective_overestimate_m"] = max(0., result["objective"] - result["cost_m"])
                result["certified_distance_gap"] = (max(0., result["cost_m"] - bound) / result["cost_m"]
                                                    if bound is not None and result["cost_m"] > 0 else None)
            elif bound is not None:
                result["minimum_replacements_proven"] = math.ceil(bound - 1e-6) == r
        return result
    finally:
        done.set()
        sampler.join()
        peak[0] = max(peak[0], process.memory_info().rss)
        base["peak_rss_mb"] = peak[0] / 1024 ** 2
        if "result" in locals():
            result["peak_rss_mb"] = base["peak_rss_mb"]
            result["total_s"] = time.perf_counter() - started
        model.dispose()
