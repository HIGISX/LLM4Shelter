# LLM4Shelter

Python tools for interpreting shelter requests, checking site constraints and minimizing demand-weighted walking distance.

## Usage

Install from the repository root with Python 3.10 or later.

```powershell
python -m pip install .
llm4shelter request.json
```

Supply a UTF-8 JSON object with the following fields.

| Field | Format |
| --- | --- |
| `distances` | Walking distances in metres, one row per demand location and one column per candidate site. Site identifiers start at `S00000`. |
| `demand` | One nonnegative vector over demand locations, or three vectors in morning, evening and night order. |
| `eligible` | Three binary rows over sites for H0, H1 and H2, respectively. |
| `text` | Optional Chinese planning instruction or update. |
| `current` | Optional planning conditions. Use `time_scenario` (`Morning`, `Evening`, `Night`), `hazard_scenario` (`baseline`, `moderate`, `strict`) and `facility_count`. Optional constraints include `required_facility_ids`, `closed_facility_ids`, `reference_plan_id` and `max_replacements`. |
| `references` | Optional object mapping reference plan names to lists of site identifiers. |

The default command uses rule-based interpretation and enumerates eligible sets. Add `--model MODEL` to use a local Ollama model. For larger instances, install `python -m pip install ".[solve]"` and use `--solver gurobi` with a suitable Gurobi license.

The command returns a JSON decision. For a follow-up request, pass the returned `conditions` as `current`.
