"""Run the configurations on the frozen evaluation set, one incident at a time.

Example: python scripts/evaluate.py --configs system gemini_alone --runs 3
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import pandas as pd

from var_assistant.evaluation import load_eval_set, score
from var_assistant.factory import build_assistant

CONFIGS = {
    "system": "Full system (classifier v2 + TF-IDF + Gemini + full Laws + verifier)",
    "no_classifier": "Ablation: no classifier",
    "gemini_alone": "Baseline: Gemini alone",
    "gemini_laws": "Baseline: Gemini + full Laws 1-17",
}


def run_config(config: str, eval_df: pd.DataFrame, cache_dir: Path) -> tuple[dict, Counter]:
    assistant = build_assistant(use_classifier=(config == "system"), cache_dir=cache_dir)
    decisions, models = {}, Counter()
    for case in eval_df.itertuples():
        if config in ("system", "no_classifier"):
            result = assistant.run(case.incident)
        else:
            result = assistant.run_baseline(case.incident, include_laws=(config == "gemini_laws"))
        decisions[int(case.id)] = result.decision
        models.update(result.models)
        print(f"  case {case.id:>2}: {result.decision.behaviour:<8} {result.decision.reason}")
    return decisions, models


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--eval", type=Path, default=Path("data/eval_set_frozen.csv"))
    parser.add_argument("--configs", nargs="+", choices=CONFIGS, default=list(CONFIGS))
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()

    eval_df = load_eval_set(args.eval)
    args.out.mkdir(parents=True, exist_ok=True)
    summaries, per_case_frames = [], []
    for run in range(1, args.runs + 1):
        for config in args.configs:
            print(f"\n[run {run}] {CONFIGS[config]}")
            decisions, models = run_config(config, eval_df, args.out / "cache" / f"run{run}")
            per_case, summary = score(decisions, eval_df)
            per_case.insert(0, "config", config)
            per_case.insert(1, "run", run)
            per_case_frames.append(per_case)
            summaries.append({"config": config, "run": run, **summary, "models": json.dumps(dict(models))})

    summary_df = pd.DataFrame(summaries)
    pd.concat(per_case_frames).to_csv(args.out / "per_case.csv", index=False)
    summary_df.to_csv(args.out / "summary.csv", index=False)
    print("\n" + summary_df.to_string(index=False))
    print(f"\nSaved {args.out / 'summary.csv'} and {args.out / 'per_case.csv'}")


if __name__ == "__main__":
    main()
