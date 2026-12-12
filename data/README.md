# Data

- `eval_set_frozen.csv`: 30 test incidents with the expected decision and PDF page, written before the system was built. Its SHA-256 is in `eval_set_frozen.csv.sha256` and the evaluation refuses to run if the file changes.
- `train_set_v2.csv`: 210 synthetic training incidents for the classifier, checked by hand. None is closer than 0.6 (difflib ratio) to a test incident.

Both files are invented incidents with no personal data, under CC BY 4.0.

`laws_pages.json` is not in the repo: `scripts/build_corpus.py` creates it from the IFAB PDF.
