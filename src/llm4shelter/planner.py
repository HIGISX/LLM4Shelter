"""Plan from a user-supplied walking-distance matrix and a shelter request."""
from itertools import combinations
from math import comb

import numpy as np

from . import language, rule


def _city(distances, demand, eligible):
    matrix = np.asarray(distances, dtype=float)
    if matrix.ndim != 2 or not matrix.size or not np.isfinite(matrix).all() or (matrix < 0).any():
        raise ValueError("Expected a non-empty matrix of finite, nonnegative distances")
    n, m = matrix.shape
    profiles = np.asarray(demand, dtype=float)
    if profiles.shape == (n,):
        profiles = np.broadcast_to(profiles, (3, n))
    if profiles.shape != (3, n) or not np.isfinite(profiles).all() or (profiles < 0).any():
        raise ValueError("Supply one demand vector or three period-specific vectors")
    totals = profiles.sum(axis=1, keepdims=True)
    if not np.isfinite(totals).all() or (totals <= 0).any():
        raise ValueError("Demand must have a positive finite sum in each period")
    mask = np.asarray(eligible)
    if mask.shape != (3, m) or not np.isin(mask, [0, 1]).all():
        raise ValueError("Supply three binary eligibility masks with one entry per site")
    return {"D": matrix, "profiles": profiles / totals, "available": mask.astype(bool),
            "metadata": {"m": m, "instance_id": "local"}}


def _enumerate(city, conditions, references):
    mask = city["available"][language.HAZARDS[conditions["hazard_scenario"]]]
    eligible = set(np.flatnonzero(mask)) - set(language.indices(conditions["closed_facility_ids"]))
    required = set(language.indices(conditions["required_facility_ids"]))
    budget = conditions["max_replacements"]
    reference = set()
    if budget is not None:
        reference = set(language.indices(references[conditions["reference_plan_id"]]["selected"]))
    weights = city["profiles"][language.TIMES.index(conditions["time_scenario"])]
    pool = sorted(eligible - required)
    count = conditions["facility_count"] - len(required)
    if comb(len(pool), count) > 1_000_000:
        raise ValueError("Use the Gurobi solver for more than one million combinations")
    best = None
    for extra in combinations(pool, count):
        sites = required.union(extra)
        if budget is not None and len(sites - reference) > budget:
            continue
        ordered = sorted(sites)
        cost = float(weights @ city["D"][:, ordered].min(axis=1))
        if best is None or (cost, ordered) < best:
            best = (cost, ordered)
    if best is None:
        return {"status": "INFEASIBLE", "selected": []}
    return {"status": "OPTIMAL", "selected": [language.facility_id(i) for i in best[1]],
            "weighted_mean_distance_m": best[0]}


def plan(distances, demand, eligible, text="", *, current=None, references=None,
         model=None, solver="enumerate"):
    """Interpret an optional update, validate all fields and choose eligible sites."""
    if solver not in ("enumerate", "gurobi"):
        raise ValueError("Unknown solver")
    city = _city(distances, demand, eligible)
    valid = {language.facility_id(i) for i in range(city["D"].shape[1])}
    refs = {}
    for name, selected in (references or {}).items():
        if (not isinstance(name, str) or not name or not isinstance(selected, list)
                or not set(selected) <= valid or len(set(selected)) != len(selected)):
            raise ValueError("A reference needs a name and a list of distinct known sites")
        refs[name] = {"dataset_id": "local", "selected": selected}
    fields = dict(dataset_id="local", time_scenario=None, hazard_scenario=None,
                  facility_count=None, required_facility_ids=[], closed_facility_ids=[],
                  reference_plan_id=None, max_replacements=None, objective="weighted_p_median")
    fields.update(current or {})
    fields = language.canonical(fields)
    public = {"reference_plans": refs, "candidate_count": len(valid)}
    if model:
        task = {"public": public, "current": {k: v for k, v in fields.items() if k != "dataset_id"},
                "user": text}
        parsed = language.decode_response(language.infer(task, model), "local")
    else:
        parsed = rule.parse_rule(text, fields, public)
    decision = language.validate(text, parsed, fields, public, refs, city)
    if parsed:
        decision["conditions"] = parsed["conditions"]
    if decision["action"] == "execute":
        select = language.solve_request if solver == "gurobi" else _enumerate
        decision.update(select(city, parsed["conditions"], refs))
    return decision
