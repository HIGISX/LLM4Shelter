"""Interpret a shelter request and check it against the current plan."""
import http.client
import json
from copy import deepcopy

import numpy as np

from . import rule
from .parser import parse_json_response

TIMES = ("Morning", "Evening", "Night")
FIELDS = ("dataset_id", "time_scenario", "hazard_scenario", "facility_count",
          "required_facility_ids", "closed_facility_ids", "reference_plan_id",
          "max_replacements", "objective")
HAZARDS = {"baseline": 0, "moderate": 1, "strict": 2}


def canonical(value):
    if not isinstance(value, dict) or set(value) != set(FIELDS):
        raise ValueError("Condition fields do not match the planning schema")
    result = {key: deepcopy(value[key]) for key in FIELDS}
    for key in ("required_facility_ids", "closed_facility_ids"):
        if not isinstance(result[key], list) or not all(isinstance(item, str) for item in result[key]):
            raise ValueError("Facility lists must contain string identifiers")
        result[key] = sorted(set(result[key]))
    return result


def facility_id(index):
    return f"S{int(index):05d}"


def indices(identifiers):
    return [int(identifier[1:]) for identifier in identifiers]


def check(conditions, refs, city):
    try:
        c = canonical(conditions)
    except (ValueError, TypeError):
        return ["SCHEMA_INVALID"]
    errors = []
    for key in ("dataset_id", "time_scenario", "hazard_scenario", "facility_count"):
        if c[key] is None:
            errors.append("MISSING_" + key)
    if c["dataset_id"] is not None and c["dataset_id"] != city["metadata"]["instance_id"]:
        errors.append("UNKNOWN_DATASET")
    if c["time_scenario"] is not None and c["time_scenario"] not in TIMES:
        errors.append("UNSUPPORTED_TIME")
    if c["hazard_scenario"] is not None and c["hazard_scenario"] not in tuple(HAZARDS):
        errors.append("UNSUPPORTED_HAZARD")
    p, k = c["facility_count"], c["max_replacements"]
    if p is not None and (type(p) is not int or p <= 0):
        errors.append("COUNT_INVALID")
    if k is not None and (type(k) is not int or k < 0):
        errors.append("REPLACEMENT_LIMIT_INVALID")
    if c["objective"] != "weighted_p_median":
        errors.append("OBJECTIVE_UNSUPPORTED")
    if errors:
        return errors
    d = city
    m = d["metadata"]["m"]
    required, closed = set(c["required_facility_ids"]), set(c["closed_facility_ids"])
    valid_ids = {facility_id(j) for j in range(m)}
    if (required | closed) - valid_ids:
        errors.append("UNKNOWN_FACILITY")
    if p > m or (k is not None and k > p):
        errors.append("COUNT_OR_LIMIT_OUT_OF_RANGE")
    if errors:
        return errors
    allowed = {facility_id(j) for j in np.flatnonzero(d["available"][HAZARDS[c["hazard_scenario"]]])} - closed
    if required & closed:
        errors.append("REQUIRED_CLOSED_CONFLICT")
    if required - allowed:
        errors.append("REQUIRED_INELIGIBLE")
    if len(required) > p or len(allowed) < p:
        errors.append("INSUFFICIENT_CANDIDATES")
    rid = c["reference_plan_id"]
    if rid is not None:
        if not isinstance(rid, str) or rid not in refs:
            errors.append("UNKNOWN_REFERENCE")
        elif refs[rid]["dataset_id"] != c["dataset_id"]:
            errors.append("REFERENCE_DATASET_MISMATCH")
        else:
            reference = set(refs[rid]["selected"])
            if len(reference) != p:
                errors.append("REFERENCE_SIZE_MISMATCH")
            elif k is not None and max(p - len(reference & allowed), len(required - reference)) > k:
                errors.append("INSUFFICIENT_REPLACEMENT_BUDGET")
    elif k is not None:
        errors.append("REFERENCE_REQUIRED")
    return errors


def validate(text, parsed, current, public, refs, city):
    if not isinstance(parsed, dict) or parsed.get("action") not in ("execute", "clarify", "conflict"):
        return {"action": "clarify", "errors": ["PARSE_FAILURE"]}
    try:
        conditions = canonical(parsed.get("conditions"))
    except (ValueError, TypeError):
        return {"action": "clarify", "errors": ["SCHEMA_INVALID"]}
    interpreted = rule.parse_rule(text, canonical(current), public)
    expected = interpreted["conditions"]
    adjusted = []
    for field in interpreted.get("bound", []):
        if conditions[field] != expected[field]:
            conditions[field] = expected[field]
            adjusted.append(field)
    errors = check(conditions, refs, city)
    errors.extend("SEMANTIC_MISMATCH_" + field for field in FIELDS
                  if conditions[field] != expected[field])
    if interpreted["action"] == "conflict":
        errors.append("EXPLICIT_CONFLICT")
    elif interpreted["action"] == "clarify" and not errors:
        errors.append("SEMANTIC_CLARIFICATION_REQUIRED")
    hard = [e for e in errors if not e.startswith(("MISSING_", "SEMANTIC_"))]
    if hard or parsed["action"] == "conflict":
        action = "conflict"
    elif errors or (parsed["action"] == "clarify" and not interpreted.get("bound")):
        action = "clarify"
    else:
        action = "execute"
        if parsed["action"] == "clarify":
            adjusted.append("action")
    decision = {"action": action, "errors": errors, "conditions": conditions}
    if adjusted:
        decision["adjusted_fields"] = adjusted
    return decision


def decode_response(raw, city_id):
    parsed, error = parse_json_response(raw)
    if error or not isinstance(parsed, dict) or not isinstance(parsed.get("conditions"), dict):
        return None
    if set(parsed["conditions"]) != set(FIELDS[1:]):
        return None
    try:
        conditions = canonical({"dataset_id": city_id, **parsed["conditions"]})
    except (TypeError, ValueError):
        return None
    return {**parsed, "conditions": conditions}


def infer(task, model, timeout=180):
    """Request a structured interpretation from a local Ollama model."""
    fields = {
        "time_scenario": {"type": ["string", "null"], "enum": [*TIMES, None]},
        "hazard_scenario": {"type": ["string", "null"], "enum": [*HAZARDS, None]},
        "facility_count": {"type": ["integer", "null"]},
        "required_facility_ids": {"type": "array", "items": {"type": "string"}},
        "closed_facility_ids": {"type": "array", "items": {"type": "string"}},
        "reference_plan_id": {"type": ["string", "null"]},
        "max_replacements": {"type": ["integer", "null"]},
        "objective": {"type": "string", "enum": ["weighted_p_median"]},
    }
    schema = {
        "type": "object",
        "properties": {
            "conditions": {"type": "object", "properties": fields,
                           "required": list(fields), "additionalProperties": False},
            "action": {"enum": ["execute", "clarify", "conflict"]},
        },
        "required": ["conditions", "action"],
        "additionalProperties": False,
    }
    instruction = (
        "You are a shelter dispatcher. Return the updated planning state as JSON. "
        "Start with current. Apply only the changes requested in user. Do not select sites.\n"
        "Use Morning, Evening or Night and map H0, H1, H2 to baseline, moderate, strict. "
        "Convert English numbers to integers. 'Open five shelters' sets facility_count to 5. "
        "Never change facility_count for closures, reopenings or replacement limits.\n"
        "Keep prior closures, add newly closed sites and remove reopened sites. "
        "Keep mandatory sites unless explicitly released. A reference site is not automatically mandatory. "
        "Use site IDs in S00000 format. Preserve the reference plan name unless explicitly changed.\n"
        "max_replacements counts total changes from the reference plan. Backfill only sets the limit "
        "to the number of closed reference sites. Add any extra allowance to that number. "
        "For a retention floor subtract the minimum retained count from the reference size. "
        "For example, if 2 of 5 reference sites are closed and one extra change is allowed, "
        "facility_count stays 5, the two sites stay closed and max_replacements is 3.\n"
        "Use execute when period, policy and count are known. Optional fields may be null or empty. "
        "Use clarify for missing information and conflict for contradictions."
    )
    messages = [{"role": "system", "content": instruction},
                {"role": "user", "content": json.dumps(task, ensure_ascii=False)}]
    body = {"model": model, "messages": messages, "stream": False, "format": schema,
            "options": {"temperature": 0, "seed": 42, "num_ctx": 4096, "num_predict": 256}}
    if model.lower().startswith("qwen"):
        body["think"] = False
    connection = http.client.HTTPConnection("127.0.0.1", 11434, timeout=timeout)
    try:
        connection.request("POST", "/api/chat", body=json.dumps(body).encode(),
                           headers={"Content-Type": "application/json"})
        response = connection.getresponse()
        payload = json.load(response)
        if response.status != 200:
            raise RuntimeError(f"Ollama returned HTTP {response.status}: {payload.get('error')}")
        if payload.get("prompt_eval_count", 0) + payload.get("eval_count", 0) >= body["options"]["num_ctx"] - 64:
            raise ValueError("Model context limit reached")
        return payload["message"]["content"]
    finally:
        connection.close()


def solve_request(city, conditions, refs, *, time_limit=180):
    from .solver import solve
    errors = check(conditions, refs, city)
    if errors:
        raise ValueError(", ".join(errors))
    c = conditions
    available = np.flatnonzero(city["available"][HAZARDS[c["hazard_scenario"]]])
    allowed = np.setdiff1d(available, indices(c["closed_facility_ids"]))
    reference = refs[c["reference_plan_id"]]["selected"] if c["reference_plan_id"] else []
    w = city["profiles"][TIMES.index(c["time_scenario"])]
    result = solve(city["D"], w, c["facility_count"], allowed, reference=indices(reference),
                   required=indices(c["required_facility_ids"]), k=c["max_replacements"],
                   time_limit=time_limit, gap=1e-9)
    return {"status": result["status"], "selected": [facility_id(i) for i in result["selected"]],
            "weighted_mean_distance_m": result["cost_m"], "relative_mip_gap": result["mip_gap"]}
