"""Record the SHA-256 of the evaluation set. Run it once; afterwards every evaluation checks it."""

import argparse
from pathlib import Path

import pandas as pd

from var_assistant.evaluation import check_eval_set, sha256_file


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, nargs="?", default=Path("data/eval_set_frozen.csv"))
    args = parser.parse_args()

    hash_file = args.csv.with_name(args.csv.name + ".sha256")
    if hash_file.exists():
        raise SystemExit(f"{hash_file} already exists: the set is frozen and must not be re-frozen.")
    problems = check_eval_set(pd.read_csv(args.csv))
    if problems:
        raise SystemExit("Fix the set before freezing it:\n" + "\n".join(problems))
    hash_file.write_text(f"{sha256_file(args.csv)}  {args.csv.name}\n")
    print(f"Frozen: {hash_file}")


if __name__ == "__main__":
    main()
