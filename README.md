# LLM4Shelter

LLM4Shelter turns English shelter requests into planning constraints and selects eligible sites to minimize demand-weighted mean walking distance. Each demand location is served by its nearest selected site.

## Quick start

Install from the repository root with Python 3.10 or later.

```powershell
python -m pip install .
```

Save this example as `request.json`.

```json
{
  "distances": [[100, 300, 600], [500, 200, 100]],
  "demand": [2, 1],
  "eligible": [[1, 1, 1], [1, 1, 1], [1, 1, 1]],
  "text": "Select two shelters for the morning under H2. Keep S00000 open."
}
```

Run the built-in English rules, or use Qwen3.5:9B with a local Ollama server.

```powershell
llm4shelter request.json
```

```powershell
ollama pull qwen3.5:9b
llm4shelter request.json --model qwen3.5:9b
```

The model proposes conditions. The validator checks them against the request and the supplied data. The validator can resolve the shelter count, closure list and replacement limit from the instruction and the reference plan. If these checks resolve a request for clarification, planning proceeds. The response lists any corrected fields or action in `adjusted_fields`. The JSON response gives an `action` of `execute`, `clarify` or `conflict`. For an executed plan, check `status`, `selected` and `weighted_mean_distance_m`.

## Inputs

| Field | Format |
| --- | --- |
| `distances` | Matrix in metres, with demand locations in rows and candidate sites in columns. Column 0 is `S00000`, column 1 is `S00001`, and so on. In the text, `SCH_0001` also refers to `S00001`. |
| `demand` | One nonnegative vector over demand locations, or three vectors in morning, evening and night order. Each vector must have a positive sum. |
| `eligible` | Three binary rows over sites for H0 (baseline), H1 (moderate) and H2 (strict). |
| `text` | Optional English instruction or update. Use site IDs and state the service period, hazard policy and shelter count unless already set in `current`. |
| `current` | Optional planning state with `time_scenario` (`Morning`, `Evening`, `Night`), `hazard_scenario` (`baseline`, `moderate`, `strict`) and `facility_count`. Optional fields include `required_facility_ids`, `closed_facility_ids`, `reference_plan_id` and `max_replacements`. |
| `references` | Optional mapping from plan names to lists of distinct site IDs. Each reference used must contain the requested number of shelters. |

## Updating a plan

Pass the returned `conditions` as `current` and keep the spatial inputs. For a replacement limit, store the original `selected` list under a name in `references` and set `current.reference_plan_id` to that name. Keep that reference fixed across updates.

- `Close S00002. Backfill only.` permits replacements for closed reference sites.
- `Allow one additional replacement.` permits one more change beyond those vacancies.
- `Reopen S00002. Allow at most one replacement.` removes that closure and sets a total cap of one.

The solver counts each selected site outside the reference plan as one replacement. The returned `max_replacements` is a total cap. Restate an extra allowance when the number of closures changes.

The default solver enumerates small candidate sets. For larger requests, install `python -m pip install ".[solve]"` and use `--solver gurobi` with a suitable Gurobi license.
