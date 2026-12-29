import argparse
import json
import os
import sys
from pathlib import Path

from . import demo_models, score
from .cluster import cluster, load_logs, representatives
from .draft import ClaudeDrafter, TemplateDrafter, draft_cases
from .schema import EvalCase

DATA = Path(__file__).resolve().parents[1] / "data"
CASES, DB = DATA / "cases.jsonl", DATA / "evals.duckdb"


def read_cases():
    return [EvalCase.model_validate_json(line) for line in CASES.read_text(encoding="utf-8").splitlines()]


def write_cases(cases):
    CASES.write_text("".join(c.model_dump_json() + "\n" for c in cases), encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="evalgen")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("build", help="logs -> clusters -> draft cases")
    sub.add_parser("approve-all", help="demo shortcut; review in the app for real use")
    run_cmd = sub.add_parser("run")
    run_cmd.add_argument("version", choices=["v1", "v2"])
    gate = sub.add_parser("gate")
    gate.add_argument("baseline")
    gate.add_argument("candidate")
    args = parser.parse_args(argv)

    if args.command == "build":
        prompts = load_logs(DATA / "production_logs.csv")
        labels = cluster(prompts)
        drafter = ClaudeDrafter() if os.getenv("ANTHROPIC_API_KEY") else TemplateDrafter()
        cases = draft_cases(representatives(prompts, labels), drafter)
        write_cases(cases)
        print(f"{len(prompts)} distinct prompts, {len(set(labels))} clusters, {len(cases)} draft cases")
    elif args.command == "approve-all":
        cases = [c.model_copy(update={"approved": c.must_include != ["NEEDS REVIEW"]}) for c in read_cases()]
        write_cases(cases)
        print(f"approved {sum(c.approved for c in cases)} of {len(cases)}")
    elif args.command == "run":
        print(json.dumps(score.run(read_cases(), getattr(demo_models, args.version), args.version, DB)))
    else:
        failed = score.regressions(DB, args.baseline, args.candidate)
        for row in failed:
            print(f"REGRESSION {row['case_id']} ({row['traffic']} requests): {row['prompt']!r} -> {row['after']}")
        print(f"{len(failed)} regressions")
        sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
