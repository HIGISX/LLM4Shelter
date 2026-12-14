"""Read a local JSON request and return one planning decision."""
import argparse
import json
from pathlib import Path

from .planner import plan


def main():
    parser = argparse.ArgumentParser(prog="llm4shelter", description=__doc__)
    parser.add_argument("request", type=Path, help="UTF-8 JSON file with distances, demand and eligible masks")
    parser.add_argument("--model", help="local Ollama model for interpreting the text field")
    parser.add_argument("--solver", choices=["enumerate", "gurobi"], default="enumerate")
    args = parser.parse_args()
    try:
        request = json.loads(args.request.read_text(encoding="utf-8-sig"))
        result = plan(**request, model=args.model, solver=args.solver)
    except ModuleNotFoundError as exc:
        if exc.name in ("gurobipy", "psutil"):
            parser.error('Install solver dependencies with python -m pip install ".[solve]"')
        raise
    except (OSError, ValueError, TypeError, RuntimeError, AttributeError, KeyError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
