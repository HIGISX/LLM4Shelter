"""Interpret English planning instructions and updates to an existing plan."""
from copy import deepcopy
import re

ID = r"\bS[0-9]{5}\b"
IDS = rf"{ID}(?:(?:\s*,\s*(?:and\s+)?|\s+(?:and\s+)?){ID})*"
WORDS = "zero one two three four five six seven eight nine ten eleven twelve".split()
NUMBER = r"\b(?:[0-9]+|" + "|".join(WORDS) + r")\b"
SITE = r"(?:shelters?|sites?|facilit(?:y|ies)|locations?)"
ALIASES = {
    "time_scenario": {
        "Morning": r"morning|am peak",
        "Evening": r"evening|pm peak",
        "Night": r"night|overnight|midnight",
    },
    "hazard_scenario": {
        "baseline": r"baseline|h0",
        "moderate": r"moderate|h1",
        "strict": r"strict|h2",
    },
}


def integer(text):
    return int(text) if text.isdigit() else WORDS.index(text.lower())


def named_text(text, public):
    names = {}
    for row in (public or {}).get("facility_catalogue", []):
        name, identifier = row.get("name"), row.get("id", row.get("candidate_id"))
        if name and identifier:
            names.setdefault(name, set()).add(identifier)
    for name in sorted(names, key=len, reverse=True):
        if len(names[name]) == 1:
            text = re.sub(rf"(?<!\w){re.escape(name)}(?!\w)", next(iter(names[name])), text, flags=re.I)
    text = re.sub(r"\bSCH_([0-9]{4,5})\b", lambda m: f"S{int(m[1]):05d}", text, flags=re.I)
    return re.sub(ID, lambda m: m[0].upper(), text, flags=re.I)


def site_updates(text, state):
    """Apply list edits in order. Match negated statements before their positive forms."""
    operations = []
    occupied = []

    def collect(field, action, pattern):
        for m in re.finditer(pattern, text, re.I):
            if any(m.start() < end and start < m.end() for start, end in occupied):
                continue
            operations.append((m.start(), field, action, set(re.findall(ID, m[0]))))
            occupied.append(m.span())

    closed, required = "closed_facility_ids", "required_facility_ids"
    for field, label in [(closed, r"closures|closure list|closed sites|closed_facility_ids"),
                         (required, r"requirements|mandatory sites|required sites|required_facility_ids")]:
        collect(field, "set", rf"\b(?:clear|reset|cancel) (?:all |the )?(?:{label})\b")
        collect(field, "set", rf"\b(?:{label})\s*(?:=|:|are|to)\s*(?:\[\s*\]|\[?\s*{IDS})")

    collect(required, "remove", rf"{IDS}\s+(?:is |are )?(?:no longer|not) (?:required|mandatory)")
    collect(required, "remove", rf"\b(?:stop requiring|drop the requirement for)\s+{IDS}")
    release = (rf"(?:reopen|restore) {IDS}|clear {IDS} for use|"
               rf"(?:remove|take) {IDS} (?:from|off) the (?:closure list|list of closed sites)|"
               rf"(?:put|return) {IDS} (?:on|to) the (?:active roster|list of eligible locations)")
    collect(closed, "add", rf"\bdo not (?:{release})")
    collect(closed, "add", rf"\bno (?:shelter )?service is available at {IDS}")
    collect(closed, "add", rf"\bremove {IDS} from the active roster")
    collect(closed, "add", rf"{IDS} (?:cannot be used|will not be taking guests|is no longer available)\b")
    collect(closed, "add", rf"{IDS}\s+(?:has |have |is |are )?(?:still )?not (?:yet )?(?:been )?"
                          r"(?:open|reopened|available|cleared (?:to reopen|for use))\b")
    collect(closed, "remove", rf"\b(?:cancel|withdraw|lift|rescind) (?:the )?(?:earlier )?"
                             rf"closure(?: notice| order)? (?:for|at|of)\s+{IDS}")
    collect(closed, "remove", rf"\bclosure(?: notice| order)? (?:for|at|of) {IDS} "
                             r"(?:(?:has been|is|was) )?(?:withdrawn|cancelled|canceled|lifted|rescinded)\b")
    collect(closed, "remove", rf"\b(?:{release}|do not close {IDS})")
    collect(closed, "remove", rf"{IDS} (?:was |were |has been |have been )?reported closed in error\b")
    collect(closed, "remove", rf"{IDS} (?:has |have |is |are )?(?:now )?"
                             r"(?:reopened|available|open again|no longer closed|back in service|"
                             r"resumed intake|cleared for use)\b")
    collect(closed, "add", rf"\b(?:close|exclude|suspend use of|new closure at)\s*:?\s*{IDS}")
    collect(closed, "add", rf"{IDS}\s+(?:(?:is|are|remains?|stay|stays|must be|will be)\s+)?"
                          r"(?:(?:still|temporarily|also)\s+)*(?:closed|unavailable|out of service)\b")
    collect(required, "add", rf"\b(?:require|must include|include|mandatory sites?)\s*:?\s*{IDS}")
    collect(required, "add", rf"\bkeep\s+{IDS}\s+open\b")
    collect(required, "add", rf"{IDS}\s+(?:(?:is|are)\s+)?(?:required|mandatory|must (?:stay|remain|be) open)\b")
    mentioned = set()
    for _, field, action, values in sorted(operations):
        previous = set(state[field])
        state[field] = sorted(values if action == "set" else
                              previous - values if action == "remove" else previous | values)
        mentioned.update(values)
    return {field for _, field, _, _ in operations}, set(re.findall(ID, text)) - mentioned


def replacement_caps(text, state, public):
    """Translate a total cap, a retention floor or an extra allowance to a total cap."""
    name = state.get("reference_plan_id")
    references = (public or {}).get("reference_plans", {})
    reference = references.get(name, {}) if isinstance(name, str) else {}
    original = set(reference.get("selected", []))
    lost = len(original.intersection(state["closed_facility_ids"]))
    caps = set()
    if re.search(r"\b(?:remove the replacement limit|no replacement limit|unlimited replacements)\b", text, re.I):
        caps.add(None)
    if re.search(r"\bno (?:replacements|swaps|site changes)\b", text, re.I):
        caps.add(0)
    if re.search(rf"\bdo not (?:change|move|replace) (?:the |any )?(?:other|remaining) "
                 rf"(?:operating )?{SITE}\b", text, re.I):
        caps.add(lost)
    if re.search(r"\b(?:backfill (?:the closures? )?only|only (?:fill|backfill) (?:the )?(?:gaps?|vacanc(?:y|ies))|"
                 r"replace (?:the )?(?:closed|unavailable) sites only|"
                 r"no (?:extra|additional|other) (?:site )?(?:changes|swaps|replacements))\b", text, re.I):
        caps.add(lost)
    for m in re.finditer(rf"\b(?:retain|keep) (?:at least )?({NUMBER}) (?:of the )?"
                         rf"(?:original|existing|reference) {SITE}\b", text, re.I):
        caps.add(len(original) - integer(m[1]))
    for m in re.finditer(rf"({NUMBER})\s+(?:(extra|additional|more)\s+)?(?:site\s+)?"
                         rf"(?:replacements?|changes?|swaps?|{SITE} (?:may |to )?be replaced)\b", text, re.I):
        caps.add(integer(m[1]) + (lost if m[2] else 0))
    for m in re.finditer(r"\b(?:max_replacements|replacement (?:limit|cap|budget)|"
                         r"limit (?:replacements|changes|swaps)|replace|swap)\b"
                         rf"\s*(?:=|:|is|of|to|at most|up to|no more than)?\s*({NUMBER})"
                         r"(?:\s+(extra|additional|more)\b)?", text, re.I):
        caps.add(integer(m[1]) + (lost if m[2] else 0))
    return caps


def parse_rule(text, current, public=None):
    state = deepcopy(current)
    for field in ("required_facility_ids", "closed_facility_ids"):
        state[field] = sorted({site.upper() for site in state.get(field, [])})
    text = " ".join(named_text(text, public).split())
    conflict = False
    recognized = False
    for field, aliases in ALIASES.items():
        matches = sorted((m.start(), value) for value, pattern in aliases.items()
                         for m in re.finditer(rf"\b(?:{pattern})\b", text, re.I))
        if matches:
            recognized = True
            start, value = matches[-1]
            if len({v for _, v in matches}) > 1 and not re.search(
                    r"\b(?:switch|change|update|move|from)\b[^.;]*\bto (?:the )?$", text[:start], re.I):
                conflict = True
            else:
                state[field] = value

    bound = set()
    counts = set()
    for pattern in (rf"\b(?:facility_count|shelter count|site count)\s*(?:=|:|is|to)?\s*({NUMBER})",
                    rf"\b(?:open|select|choose|deploy|operate|staff|keep|plan(?: for)?|need|use|activate)\s+({NUMBER})\s+"
                    rf"(?:(?:open|active|operating|emergency|staffed)\s+)?{SITE}\b",
                    rf"({NUMBER})\s+{SITE}\s+(?:in total|in all|must be open)\b"):
        counts.update(integer(m[1]) for m in re.finditer(pattern, text, re.I))
    if counts:
        recognized = True
        if len(counts) == 1:
            state["facility_count"] = counts.pop()
            bound.add("facility_count")
        else:
            conflict = True

    reference = re.search(r"\b(?:reference_plan_id|reference plan)"
                          r"(?:\s*[=:]\s*|\s+(?:(?:is|to) )?)([A-Za-z][\w-]*)", text, re.I)
    if re.search(r"\b(?:clear|remove|drop) (?:the )?reference plan\b", text, re.I):
        state["reference_plan_id"] = None
        recognized = True
    elif reference:
        state["reference_plan_id"] = reference[1]
        recognized = True

    edited, unresolved = site_updates(text, state)
    if "closed_facility_ids" in edited:
        bound.add("closed_facility_ids")
    caps = replacement_caps(text, state, public)
    if len(caps) == 1:
        state["max_replacements"] = caps.pop()
        bound.add("max_replacements")
        recognized = True
    elif caps:
        conflict = True

    if re.search(r"\b(?:maximize coverage|minimize (?:the )?maximum distance)\b", text, re.I):
        state["objective"] = "unsupported"
        conflict = True
    if conflict or set(state["required_facility_ids"]) & set(state["closed_facility_ids"]):
        return {"action": "conflict", "conditions": state, "message": "Conflicting planning requirements."}
    missing = any(state.get(k) is None for k in ("time_scenario", "hazard_scenario", "facility_count"))
    malformed = re.search(r"\b(?:S|SCH_)\d+\b", re.sub(ID, "", text), re.I)
    if missing or unresolved or malformed or (text and not (recognized or edited)):
        return {"action": "clarify", "conditions": state, "message": "Please clarify the planning request."}
    # Closures and replacement allowances do not resize a fixed reference plan.
    if state.get("reference_plan_id") and (edited or "max_replacements" in bound):
        bound.add("facility_count")
    return {"action": "execute", "conditions": state, "bound": sorted(bound),
            "message": "Planning conditions are complete."}
